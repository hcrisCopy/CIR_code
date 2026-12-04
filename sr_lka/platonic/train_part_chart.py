"""Train and test a local tangent chart on the original legal CIR galleries."""
import argparse
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from tqdm import tqdm

from metrics import rank_query, scope_signature, summarize
from runtime import digest_file, distributed, read_json, save_tensor, stage_directory, write_json
from sr_lka.experiments.plot_location_evidence import effects
from sr_lka.gallery_objective import GalleryObjective
from sr_lka.platonic import part_chart, shared_parts
from sr_lka.platonic.edit_assignment import alternatives
from sr_lka.platonic.paired_patch_grid import directory
from sr_lka.platonic.prompt_agreement import legal_rows
from sr_lka.platonic.task_edit_head import holdout
from sr_lka.platonic.train_moment_rotation import prepare
from sr_lka.platonic.train_region_transport import mine
from sr_lka.train import plot_loss


ARMS = ("aligned","retrieval","qwen","point")


def views(bank,arm):
    if arm in ("qwen","dino"):
        return bank[arm],bank[arm+"_shuffled"]
    return bank["aligned"],bank["shuffled"]


def target_basis(image,ref,target):
    chords = F.normalize(image[target]-image[ref],dim=1)
    chords = chords-chords.mean(0)
    return torch.linalg.eigh((chords.T@chords).double())[1][:,-96:].float()


def conditional_decoy(net,data,task,bank,arm,gt,pair,base):
    valid = pair>=0
    if not valid.any():
        return torch.full_like(base,-torch.inf)
    partner = pair[valid]
    own_target = gt[valid]
    image = data.gallery[0]
    true,false = views(bank,arm)
    center,edit = net.query(task[partner],image[data.refs[partner]])
    def score(field):
        chart = net.gallery(image[own_target],field[own_target])
        return net.score(center,edit,image[own_target],chart).diagonal()
    # Positive minus this logit is a difference in differences with image identity held constant.
    out = torch.full_like(base,-torch.inf)
    out[valid] = base[valid]+score(true)-score(false)
    return out


def minibatch(net,data,task,obj,negative,ix,bank,arm):
    image = data.gallery[0]
    gt = obj.target[ix]
    candidates,inverse = torch.cat((gt,negative[ix].flatten())).unique(return_inverse=True)
    correct = inverse[:len(ix)]
    true,false = views(bank,arm)
    center,edit = net.query(task[ix],image[data.refs[ix]])
    chart = net.gallery(image[candidates],true[candidates]) if arm!="point" else None
    scores = net.score(center,edit,image[candidates],chart,point=arm=="point")
    scores = scores.masked_fill(~legal_rows(obj,ix)[:,candidates],-torch.inf)
    swapped = net.gallery(image[gt],false[gt]) if arm!="point" else None
    decoy = net.score(center,edit,image[gt],swapped,point=arm=="point").diagonal()
    match = scores.gather(1,correct[:,None]).squeeze(1)
    hard = scores.gather(1,inverse[len(ix):].reshape(len(ix),-1))
    return scores,correct,decoy,match,hard


def fit(args,out,data,task,bank,device):
    image = data.gallery[0]
    obj = GalleryObjective(data.bench,data.bench.queries,data.names,image)
    rows = torch.arange(len(task),device=device)
    keep,held = holdout(data.refs)
    if args.stage=="pilot":
        gen = torch.Generator().manual_seed(42)
        rows = keep[torch.randperm(len(keep),generator=gen)[:args.limit or len(keep)].to(device)]
        held = held[torch.randperm(len(held),generator=gen)[:1024].to(device)]
    elif args.limit:
        rows = rows[:args.limit]
    active = torch.cat((rows,held)).unique() if args.stage=="pilot" else rows
    neg = mine(task,image,obj,active)
    basis = target_basis(image,data.refs[rows],obj.target[rows])
    if args.paired:
        partners = alternatives(data)[2]
        allowed = torch.zeros(len(task),dtype=torch.bool,device=device)
        allowed[rows] = True
        partners = partners.masked_fill(~allowed[partners.clamp_min(0)],-1)
        # Keep a reproducible eligible partner even when earlier partners were held out.
        pair = partners.max(1).values
    for arm in args.arms:
        dst = out/arm
        if (dst/"complete.json").is_file():
            continue
        torch.manual_seed(42)
        net = part_chart.PartChart(basis).to(device)
        opt = torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.02)
        history = []
        checkpoint = dst/"last.pt"
        if checkpoint.is_file():
            state = torch.load(checkpoint,map_location=device,weights_only=True)
            net.load_state_dict(state["net"])
            opt.load_state_dict(state["optimizer"])
            history = state["history"]
        for ep in range(len(history),args.epochs):
            start = time.monotonic()
            total = 0.
            order = torch.randperm(len(rows),generator=torch.Generator().manual_seed(42+ep)).to(device)
            for ix in tqdm(rows[order].split(96),desc=f"{arm} {ep+1}"):
                logits,gt,decoy,_,_ = minibatch(net,data,task,obj,neg,ix,bank,arm)
                if arm in ("aligned","qwen","dino"):
                    if args.paired:
                        decoy = conditional_decoy(net,data,task,bank,arm,obj.target[ix],pair[ix],decoy)
                    logits = torch.cat((logits,decoy[:,None]),dim=1)
                loss = F.cross_entropy(logits/.035,gt)
                if not loss.isfinite():
                    raise ValueError("Nonfinite gallery training loss")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
                opt.step()
                total += loss.item()*len(ix)
            history.append(dict(epoch=ep+1,loss=total/len(rows),seconds=time.monotonic()-start))
            save_tensor(checkpoint,dict(history=history,net=net.state_dict(),optimizer=opt.state_dict()))
        save_tensor(dst/"weights.pt",net.state_dict())
        plot_loss(history,dst/"loss.png")
        result = dict(parameters=sum(p.numel() for p in net.parameters()),rows=len(rows),
                      cosine_error=verify_score(net,task,image,views(bank,arm)[0]),
                      weights=digest_file(dst/"weights.pt"),history=history)
        if args.paired:
            result["paired_rows"] = int((pair[rows]>=0).sum())
        if args.stage=="pilot":
            diagnostic = []
            with torch.inference_mode():
                for ix in held.split(96):
                    _,_,decoy,match,hard = minibatch(net,data,task,obj,neg,ix,bank,arm)
                    diagnostic.append(torch.stack((match-decoy,(match[:,None]>hard).float().mean(1),
                                                   (match>hard.max(1).values).float()),1))
            result["held"] = diagnostics(torch.cat(diagnostic))
        write_json(dst/"complete.json",result)
        print(arm,result,flush=True)


def diagnostics(value):
    return dict(n=len(value),binding_win=float((value[:,0]>1e-6).float().mean()),
                binding_tie=float((value[:,0].abs()<=1e-6).float().mean()),
                binding_margin=float(value[:,0].mean()),beats_hard=float(value[:,1].mean()),
                top1_of_17=float(value[:,2].mean()))


@torch.no_grad()
def verify_score(net,task,image,measured):
    query,edit = net.query(task[:8],image[:8])
    chart = net.gallery(image[:8],measured[:8])
    axes = chart[0]
    local = torch.einsum("bi,bki,bkj->bj",edit,axes,axes) @ net.basis.T
    moved = F.normalize(image[:8]+local-(local*image[:8]).sum(1,keepdim=True)*image[:8],dim=1)
    explicit = (query*moved).sum(1)
    fast = net.score(query,edit,image[:8],chart).diagonal()
    error = float((explicit-fast).abs().max())
    if error>2e-5:
        raise ValueError(f"Factorized and explicit spherical cosine disagree: {error}")
    return error


@torch.inference_mode()
def evaluate(args,out,training,data,task,bank,device):
    image = data.gallery[0]
    ids = {name:i for i,name in enumerate(data.names)}
    short_dir = args.runs/args.dataset/"sr_lka_short_readout/eval/short_readout/val/all/rankings"
    short = [r for path in sorted(short_dir.glob("*.json")) for r in read_json(path)]
    if [r["key"] for r in short]!=[q.key for q in data.bench.queries]:
        raise ValueError("Baseline ordering differs from the benchmark")
    for arm in args.arms:
        dst = out/arm
        path = training/arm/"weights.pt"
        if digest_file(path)!=read_json(path.parent/"complete.json")["weights"]:
            raise ValueError("Mismatched learned chart weights")
        with stage_directory(dst,dict(weights=digest_file(path)),False,0):
            if (dst/"complete.json").is_file():
                continue
            st = torch.load(path,map_location=device,weights_only=True)
            net = part_chart.PartChart(st["basis"]).to(device).eval()
            net.load_state_dict(st)
            true,false = views(bank,arm)
            charts = {}
            if arm!="point":
                for label,measured in (("aligned",true),("shuffled",false)):
                    blocks = [net.gallery(image[ix],measured[ix]) for ix in torch.arange(len(image),device=device).split(512)]
                    charts[label] = tuple(torch.cat(items) for items in zip(*blocks,strict=True))
            center,edit = net.query(task,image[data.refs])
            labels = list(charts) if charts else ["point"]
            records = {k:[None]*len(task) for k in labels}
            binding = []
            start = time.monotonic()
            for cat,names in data.bench.galleries.items():
                cols = [ids[n] for n in names]
                index = {n:i for i,n in enumerate(names)}
                scaled = {k:tuple(x[cols] for x in packed) for k,packed in charts.items()}
                rows = [i for i,q in enumerate(data.bench.queries) if q.category==cat]
                for ix in tqdm(torch.tensor(rows,device=device).split(64),desc=f"{arm}/{cat}"):
                    part = dst/"parts"/f"{int(ix[0]):08d}.json"
                    if part.is_file():
                        block = read_json(part)
                    else:
                        block = dict(rows=ix.tolist(),records={})
                        matched = {}
                        for k in labels:
                            s = net.score(center[ix],edit[ix],image[cols],scaled.get(k),point=arm=="point")
                            block["records"][k] = [rank_query(data.bench.queries[i],names,v,index)
                                                   for i,v in zip(ix.tolist(),s.cpu().numpy(),strict=True)]
                            gt = [index[data.bench.queries[i].target] for i in ix.tolist()]
                            matched[k] = s[torch.arange(len(ix),device=device),gt]
                        block["margin"] = (matched["aligned"]-matched["shuffled"]).tolist() if charts else []
                        write_json(part,block)
                    if block["rows"]!=ix.tolist():
                        raise ValueError("Interrupted evaluation shard has different rows")
                    binding.extend(block["margin"])
                    for k in labels:
                        for i,r in zip(ix.tolist(),block["records"][k],strict=True):
                            records[k][i] = r
            result = dict(metrics={k:summarize(args.dataset,v)["metrics"] for k,v in records.items()},
                          vs_short=effects(data.bench,records[labels[0]],short),ranking_seconds=time.monotonic()-start)
            if binding:
                value = torch.tensor(binding)
                result.update(binding_margin=float(value.mean()),binding_win=float((value>1e-6).float().mean()),
                              aligned_minus_shuffled=effects(data.bench,records["aligned"],records["shuffled"]))
                result["swapped_instruction"] = check_instruction(data,center,edit,image,net,charts,ids)
            write_json(dst/"complete.json",result)
            print(arm,result,flush=True)


def check_instruction(data,center,edit,image,net,charts,ids):
    # Compare the same labeled target and its scrambled version before and after replacing its edit.
    groups = {}
    for i,q in enumerate(data.bench.queries):
        groups.setdefault(q.reference,[]).append(i)
    lhs,rhs = [],[]
    for rows in groups.values():
        for i in rows:
            partner = next((j for j in rows if data.bench.queries[j].target!=data.bench.queries[i].target
                            and data.bench.queries[j].caption!=data.bench.queries[i].caption),None)
            if partner is not None:
                lhs.append(i)
                rhs.append(partner)
    if not lhs:
        return dict(n=0)
    change = []
    for start in range(0,len(lhs),64):
        own,other = lhs[start:start+64],rhs[start:start+64]
        gt = [ids[data.bench.queries[i].target] for i in own]
        margin = {}
        for k,indices in (("own",own),("other",other)):
            scores = [net.score(center[indices],edit[indices],image[gt],tuple(x[gt] for x in charts[t])).diagonal()
                      for t in ("aligned","shuffled")]
            margin[k] = scores[0]-scores[1]
        change.append(margin["own"]-margin["other"])
    x = torch.cat(change)
    return dict(n=len(x),mean_difference=float(x.mean()),own_wins=float((x>1e-6).float().mean()))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",required=True,choices=("fashioniq","cirr"))
    p.add_argument("--source",choices=("fashioniq","cirr"))
    p.add_argument("--stage",required=True,choices=("pilot","train","val"))
    p.add_argument("--epochs",type=int,default=6)
    p.add_argument("--limit",type=int,default=0)
    p.add_argument("--geometry",choices=("dino","shared"),default="dino")
    p.add_argument("--paired",action="store_true",help="Cancel instruction-independent local authenticity in the loss")
    p.add_argument("--arms",nargs="+",choices=(*ARMS,"dino"))
    p.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    p.add_argument("--model-path",type=Path,default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    p.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    p.add_argument("--clean",action="store_true")
    args = p.parse_args()
    if args.arms is None:
        args.arms = list(ARMS)+(["dino"] if args.geometry=="shared" else [])
    if args.geometry=="dino" and "dino" in args.arms:
        p.error("The dino control is already the aligned arm for --geometry dino")
    if args.epochs<1 or args.limit<0 or (args.source and args.stage!="val"):
        p.error("Invalid training scope")
    args.split = "val" if args.stage=="val" else "train"
    run = "sr_lka_shared_parts" if args.geometry=="shared" else "sr_lka_part_chart"
    if args.paired:
        run += "_paired"
    root = args.runs/(args.source or args.dataset)/run/(f"first-{args.limit}" if args.limit else "all")
    out = root/"eval"/args.dataset if args.stage=="val" else root/args.stage
    with distributed() as (_,world,device):
        if world!=1:
            p.error("Use one GPU per dataset")
        data,task,q,d,_ = prepare(args,device)
        cfg = dict(scope=scope_signature(data.bench),model=digest_file(Path(part_chart.__file__)),
                   trainer=digest_file(Path(__file__)),epochs=args.epochs,seed=42,
                   inputs=[digest_file(directory(args,s)/"complete.json") for s in (args.split,args.split+"-gallery")])
        if args.geometry=="shared":
            cfg["geometry"] = digest_file(Path(shared_parts.__file__))
        with stage_directory(out,cfg,args.clean,0):
            if args.geometry=="shared":
                bank,relations = shared_parts.build(q,d)
                write_json(out/"spatial_alignment.json",relations)
            else:
                bank = part_chart.build(q,d)
            if args.stage=="val":
                evaluate(args,out,root/"train",data,task,bank,device)
            else:
                fit(args,out,data,task,bank,device)
