"""Learn a local edit from both observed endpoints, then fit one shared angular retrieval chart."""
import argparse
from pathlib import Path
from types import SimpleNamespace
import time

import torch
from torch.nn import functional as F
from tqdm import tqdm

from metrics import PROTOCOL, scope_signature, summarize
from runtime import digest_file, distributed, read_json, save_tensor, stage_directory, write_json
from sr_lka.experiments.plot_location_evidence import effects
from sr_lka.features import load_tensor
from sr_lka.gallery_objective import GalleryObjective
from sr_lka.platonic import local_rotation as local
from sr_lka.platonic import moment_rotation as mr
from sr_lka.platonic.intent_composer import intent
from sr_lka.platonic.kernel_target import load_frozen
from sr_lka.platonic.paired_patch_grid import directory,load_grid
from sr_lka.platonic.prompt_agreement import legal_rows
from sr_lka.platonic.shared_rotation import edit_axes
from sr_lka.platonic.train_local_rotation import rankings
from sr_lka.platonic.train_region_transport import mine
from sr_lka.train import plot_loss


MODES = ("rotation","permuted","rigid","qwen","identity")


def location(args,ds):
    return args.runs/ds/"sr_lka_moment_rotation"/(f"first-{args.limit}" if args.limit else "all")


def prepare(args,device):
    frozen = load_frozen(args,args.split,device)
    task = F.normalize(intent(args,frozen,device),dim=1)
    bench = frozen.bench
    refs = [q.reference for q in bench.queries]
    required = set(frozen.names) if args.split=="train" else {n for pool in bench.galleries.values() for n in pool}
    first,q1,d1 = load_grid(args,args.split,refs)
    last,q2,d2 = load_grid(args,args.split+"-gallery",required-set(refs))
    lookup = {n:i for i,n in enumerate(first+last)}
    names = [n for n in frozen.names if n in required]
    if len(lookup)!=len(first)+len(last) or set(names)!=set(lookup):
        raise ValueError("Paired local features do not cover the benchmark gallery exactly")
    original = {n:i for i,n in enumerate(frozen.names)}
    ix = [original[n] for n in names]
    by_name = {n:i for i,n in enumerate(names)}
    data = SimpleNamespace(bench=bench,names=names,gallery=tuple(x[ix] for x in frozen.gallery),text=frozen.keys[1],
                           refs=torch.tensor([by_name[n] for n in refs],device=device))
    reorder = torch.tensor([lookup[n] for n in names])
    q,d = torch.cat((q1,q2))[reorder].to(device),torch.cat((d1,d2))[reorder].to(device)
    valid = torch.tensor([bool(r.caption.strip()) for r in bench.queries],device=device)
    return data,task,q,d,valid


def fields(q,d,frame):
    blocks = []
    for a,b in zip(q.split(256),d.split(256),strict=True):
        x,y = local.coordinates(a,b,frame)
        blocks.append((F.normalize(x@frame["top"],dim=-1).half(),F.normalize(y@frame["top"],dim=-1).half(),
                       F.normalize(x@frame["qtop"],dim=-1).half()))
    q,d,only = [torch.cat(v) for v in zip(*blocks,strict=True)]
    perm = torch.rand(d.shape[:2],generator=torch.Generator().manual_seed(42)).argsort(1).to(d.device)
    return q,d,d.gather(1,perm[:,:,None].expand_as(d)),only


def views(values,mode):
    q,d,p,only = values
    if mode=="qwen":
        return only,only
    return q,p if mode=="permuted" else d


def observed(q,d):
    return torch.cat([mr.packed(mr.moment(a.float(),b.float())) for a,b in zip(q.split(256),d.split(256),strict=True)])


def standardized(z,stats):
    return F.normalize((z-stats["mean"])/stats["std"],dim=1)


def prediction(op,mode,data,task,q,d,rows,valid):
    ref = data.refs[rows]
    if mode=="identity":
        return mr.packed(mr.moment(q[ref].float(),d[ref].float()))
    return op(task[rows],data.gallery[0][ref],q[ref].float(),d[ref].float(),valid[rows],mode)


def fit_frame(q,d,data,obj,rows):
    pool = torch.cat((data.refs[rows],obj.target[rows])).unique()
    rng = torch.Generator().manual_seed(42)
    sample = pool[torch.randperm(len(pool),generator=rng)[:1024].to(q.device)]
    frame = local.bridge(q[sample],d[sample])
    x,y = local.coordinates(q[sample],d[sample],frame)
    x,y = x.flatten(0,1),y.flatten(0,1)
    cross = x.T@y
    frame["top"] = torch.linalg.eigh((cross+cross.T).double())[1][:,-mr.WIDTH:].float()
    frame["qtop"] = torch.linalg.eigh((x.T@x).double())[1][:,-mr.WIDTH:].float()
    frame["shared"],frame["single"] = edit_axes(*data.gallery,data.refs[rows],obj.target[rows])
    return frame


def train(args,device):
    data,task,q,d,valid = prepare(args,device)
    rows = torch.arange(len(task),device=device)[:args.limit or len(task)]
    obj = GalleryObjective(data.bench,data.bench.queries,data.names,data.gallery[0])
    root = location(args,args.dataset)/"train"
    cfg = dict(scope=scope_signature(data.bench),source=digest_file(Path(mr.__file__)),trainer=digest_file(Path(__file__)),
               grids=[digest_file(directory(args,s)/"complete.json") for s in ("train","train-gallery")],
               seed=42,epochs=args.epochs,limit=args.limit)
    with stage_directory(root,cfg,args.clean,0):
        if not (root/"frame.pt").exists():
            frame = fit_frame(q,d,data,obj,rows)
            save_tensor(root/"frame.pt",{k:v.cpu() for k,v in frame.items()})
        frame = {k:v.to(device) for k,v in load_tensor(root/"frame.pt").items()}
        bank = fields(q,d,frame)
        del q,d
        neg = mine(task,data.gallery[0],obj,rows)
        for mode in args.modes:
            out = root/mode
            if (out/"complete.json").exists():
                continue
            torch.manual_seed(42)
            q,d = views(bank,mode)
            raw = observed(q,d)
            seen = torch.cat((data.refs[rows],obj.target[rows])).unique()
            stats = dict(mean=raw[seen].mean(0),std=raw[seen].std(0).clamp_min(.001))
            z = standardized(raw,stats)
            op = mr.FieldEdit().to(device)
            chart = mr.Chart(frame["single" if mode=="qwen" else "shared"]).to(device)
            for stage,net in (("operator",op),("chart",chart)):
                if mode=="identity" and stage=="operator":
                    continue
                path = out/f"{stage}.pt"
                optim = torch.optim.AdamW(net.parameters(),lr=.0007,weight_decay=.02)
                hist = []
                if path.exists():
                    state = torch.load(path,map_location=device,weights_only=True)
                    net.load_state_dict(state["net"])
                    optim.load_state_dict(state["optim"])
                    hist = state["history"]
                for ep in range(len(hist),args.epochs):
                    start = time.monotonic()
                    rng = torch.Generator().manual_seed(42+ep)
                    total = 0.
                    for ix in tqdm(rows[torch.randperm(len(rows),generator=rng).to(device)].split(128),
                                   desc=f"{mode}/{stage} {ep+1}"):
                        candidates,inv = torch.cat((obj.target[ix],neg[ix].flatten())).unique(return_inverse=True)
                        allowed = legal_rows(obj,ix)[:,candidates]
                        optim.zero_grad(set_to_none=True)
                        with torch.set_grad_enabled(stage=="operator"):
                            target = standardized(prediction(op,mode,data,task,q,d,ix,valid),stats)
                        if stage=="operator":
                            # The operator sees measured target moments, never validation labels.
                            query,gallery = target,z[candidates]
                        else:
                            query = chart(task[ix],target)
                            gallery = chart(data.gallery[0][candidates],z[candidates])
                        logits = (query@gallery.T)/.035
                        loss = F.cross_entropy(logits.masked_fill(~allowed,-torch.inf),inv[:len(ix)])
                        if not loss.isfinite():
                            raise ValueError("Invalid moment retrieval loss")
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
                        optim.step()
                        total += float(loss.detach())*len(ix)
                    hist.append(dict(epoch=ep+1,loss=total/len(rows),seconds=time.monotonic()-start))
                    save_tensor(path,dict(net=net.state_dict(),optim=optim.state_dict(),history=hist))
                plot_loss(hist,out/f"{stage}.png")
            save_tensor(out/"weights.pt",dict(op=op.state_dict(),chart=chart.state_dict(),stats=stats))
            write_json(out/"complete.json",dict(parameters=sum(p.numel() for p in chart.parameters())+
                (0 if mode=="identity" else sum(p.numel() for p in op.parameters())),
                weights=digest_file(out/"weights.pt"),fraction=float(chart.fraction.sigmoid().detach())))


@torch.inference_mode()
def evaluate(args,device):
    source_ds = args.source or args.dataset
    root = location(args,source_ds)/"train"
    out = location(args,source_ds)/"eval"/args.dataset
    data,task,q,d,valid = prepare(args,device)
    frame = {k:v.to(device) for k,v in load_tensor(root/"frame.pt").items()}
    bank = fields(q,d,frame)
    source = args.runs/args.dataset/"sr_lka_short_readout/eval/short_readout/val/all"
    short = [r for f in sorted((source/"rankings").glob("*.json")) for r in read_json(f)]
    if [r["key"] for r in short]!=[q.key for q in data.bench.queries]:
        raise ValueError("Short baseline does not cover the evaluation queries")
    cfg = dict(scope=scope_signature(data.bench),source_dataset=source_ds,protocol=PROTOCOL,
               frame=digest_file(root/"frame.pt"),model=digest_file(Path(mr.__file__)))
    with stage_directory(out,cfg,args.clean,0):
        base = rankings(data,task)
        report = dict(n=len(task),base=summarize(args.dataset,base)["metrics"],short=summarize(args.dataset,short)["metrics"],models={})
        ids = {n:i for i,n in enumerate(data.names)}
        gt = torch.tensor([ids[q.target] for q in data.bench.queries],device=device)
        for mode in args.modes:
            q,d = views(bank,mode)
            path = root/mode/"weights.pt"
            if digest_file(path)!=read_json(root/mode/"complete.json")["weights"]:
                raise ValueError("Operator and chart weights differ from their training run")
            weights = torch.load(path,map_location=device,weights_only=True)
            op = mr.FieldEdit().to(device).eval()
            op.load_state_dict(weights["op"])
            chart = mr.Chart(frame["single" if mode=="qwen" else "shared"]).to(device).eval()
            chart.load_state_dict(weights["chart"])
            z = standardized(observed(q,d),weights["stats"])
            pred = torch.cat([standardized(prediction(op,mode,data,task,q,d,ix,valid),weights["stats"])
                              for ix in torch.arange(len(task),device=device).split(128)])
            gallery = chart(data.gallery[0],z)
            query = chart(task,pred)
            if max((gallery.norm(dim=1)-1).abs().max(),(query.norm(dim=1)-1).abs().max())>2e-4:
                raise ValueError("Two-endpoint chart lost unit norm")
            corrected = SimpleNamespace(bench=data.bench,names=data.names,gallery=(gallery,))
            records = rankings(corrected,query)
            write_json(out/f"{mode}.json",records)
            report["models"][mode] = dict(metrics=summarize(args.dataset,records)["metrics"],
                   vs_task=effects(data.bench,records,base),vs_short=effects(data.bench,records,short),
                   target_moment_cosine=float((pred*z[gt]).sum(1).mean()),
                   reference_moment_cosine=float((z[data.refs]*z[gt]).sum(1).mean()))
        if "rotation" in report["models"]:
            new = read_json(out/"rotation.json")
            for k,v in report["models"].items():
                v["rotation_minus_model"] = effects(data.bench,new,read_json(out/f"{k}.json"))
        write_json(out/"complete.json",report)
        print(source_ds,args.dataset,report,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=("fashioniq","cirr"),required=True)
    p.add_argument("--source",choices=("fashioniq","cirr"))
    p.add_argument("--split",choices=("train","val"),required=True)
    p.add_argument("--epochs",type=int,default=8)
    p.add_argument("--limit",type=int,default=0)
    p.add_argument("--modes",nargs="+",choices=MODES,default=list(MODES))
    p.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    p.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    p.add_argument("--model-path",type=Path,default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    p.add_argument("--clean",action="store_true")
    args=p.parse_args()
    if args.epochs<1 or args.limit<0 or (args.source and args.split=="train"):
        p.error("Invalid training settings")
    with distributed() as (_,world,device):
        if world!=1:
            p.error("Use one GPU per source dataset")
        (train if args.split=="train" else evaluate)(args,device)
