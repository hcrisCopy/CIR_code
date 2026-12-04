"""Train one shared target embedding on frozen Qwen edits and native DINO regions."""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F
from tqdm import tqdm

from metrics import PROTOCOL, scope_signature
from runtime import digest_file, distributed, read_json, save_tensor, stage_directory, write_json
from sr_lka.features import load_tensor
from sr_lka.gallery_objective import GalleryObjective
from sr_lka.platonic import region_transport as rt
from sr_lka.platonic.patch_constraints import dictionary
from sr_lka.platonic.prompt_agreement import legal_rows
from sr_lka.platonic.task_edit_head import holdout, load_inputs
from sr_lka.platonic.train_patch_constraints import patch_bank
from sr_lka.train import plot_loss


def output(args):
    root = args.runs / args.dataset / "sr_lka_region_transport"
    return root / (f"debug-{args.limit}" if args.limit else "train") / args.mode


@torch.no_grad()
def mine(task, images, obj, rows):
    negatives = torch.empty((len(task),16),device=task.device,dtype=torch.long)
    for ix in tqdm(rows.split(128),desc="Mine same-category competitors from the frozen query"):
        allowed = legal_rows(obj,ix)
        allowed.scatter_(1,obj.target[ix,None],False)
        scores = (task[ix] @ images.T).masked_fill(~allowed,-torch.inf)
        values,ids = scores.topk(16,dim=1)
        if not values.isfinite().all():
            raise ValueError("Insufficient legal training competitors")
        negatives[ix] = ids
    return negatives


def groups_for_holdout(data, held):
    if data.bench.dataset != "cirr":
        return None
    ids = {n:i for i,n in enumerate(data.names)}
    group = [[ids[n] for n in data.bench.queries[r].group if n in ids and n!=data.bench.queries[r].reference]
             for r in held.tolist()]
    return torch.nn.utils.rnn.pad_sequence([torch.tensor(g) for g in group],batch_first=True,padding_value=-1).to(held.device)


def encode_query(net, data, task, tokens, shared, observed, ix):
    refs = data.refs[ix]
    return net.query(task[ix],data.gallery[0][refs],shared[refs],observed[refs],*tokens.batch(ix))


@torch.no_grad()
def check_epoch(net,data,task,tokens,shared,observed,obj,held,group):
    net.eval()
    image = data.gallery[0]
    gallery = torch.cat([net.gallery(image[ix],observed[ix]) for ix in
                         torch.arange(len(image),device=image.device).split(512)])
    hits = []
    for pos in torch.arange(len(held),device=image.device).split(128):
        ix = held[pos]
        q = encode_query(net,data,task,tokens,shared,observed,ix)
        s = (q @ gallery.T).masked_fill(~legal_rows(obj,ix),-torch.inf)
        gt = obj.target[ix,None]
        win = s > s.gather(1,gt)
        rank = 1 + win.sum(1)
        if group is None:
            hits.append(torch.stack((rank<=10,rank<=50),1))
        else:
            g = group[pos]
            group_rank = 1 + (win.gather(1,g.clamp_min(0)) & (g>=0)).sum(1)
            hits.append(torch.stack((rank<=5,group_rank==1),1))
    rates = torch.cat(hits).float()
    return float(torch.stack([rates[obj.category[held]==c].mean() for c in obj.category[held].unique()]).mean()*100)


def phase(args,dest,data,task,tokens,shared,observed,obj,negative,rows,epochs,held=None):
    directory = dest/("reference_holdout" if held is not None else "full_fit")
    device = rows.device
    torch.manual_seed(42)
    net = rt.Transport(tokens.early.size(1)).to(device)
    optim = torch.optim.AdamW(net.parameters(),lr=.0004,weight_decay=.03)
    group = groups_for_holdout(data,held) if held is not None else None
    history = []
    path = directory/"last.pt"
    if path.is_file():
        prior = load_tensor(path)
        net.load_state_dict(prior["net"])
        optim.load_state_dict(prior["optim"])
        history = prior["history"]
    for e in range(len(history),epochs):
        rng = torch.Generator().manual_seed(42+e)
        torch.manual_seed(42+e)
        order = rows[torch.randperm(len(rows),generator=rng).to(device)]
        total = 0.
        net.train()
        for ix in tqdm(order.split(192),desc=f"{args.mode} {directory.name} epoch {e+1}"):
            target = obj.target[ix]
            # The union of in-batch positives and mined negatives is a single gallery;
            # each image appears once and retains the benchmark's per-query exclusion mask.
            candidates,inv = torch.cat((target,negative[ix].flatten())).unique(return_inverse=True)
            allowed = legal_rows(obj,ix)[:,candidates]
            optim.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                q = encode_query(net,data,task,tokens,shared,observed,ix)
                g = net.gallery(data.gallery[0][candidates],observed[candidates])
                s = (q @ g.T).float() / .035
                loss = F.cross_entropy(s.masked_fill(~allowed,-torch.inf),inv[:len(ix)])
            if not loss.isfinite():
                raise ValueError("Non-finite retrieval training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            optim.step()
            total += float(loss.detach())*len(ix)
        item = dict(epoch=e+1,loss=total/len(rows))
        if held is not None:
            item["held_metric"] = check_epoch(net,data,task,tokens,shared,observed,obj,held,group)
        history.append(item)
        save_tensor(path,dict(net=net.state_dict(),optim=optim.state_dict(),history=history))
        write_json(directory/"history.json",history)
        print(args.dataset,args.mode,directory.name,item,flush=True)
    plot_loss(history,directory/"loss.png")
    return net,history


def run(args,device):
    data,task,tokens = load_inputs(args,"train",device)
    images = data.gallery[0]
    obj = GalleryObjective(data.bench,data.bench.queries,data.names,images)
    keep,held = holdout(data.refs)
    full = torch.arange(len(task),device=device)
    if args.limit:
        keep,held = keep[:args.limit],held[:args.limit]
        full = torch.cat((keep,held)).sort().values
    dest = output(args)
    root = args.runs/"_checks"
    cfg = dict(dataset=args.dataset,mode=args.mode,epochs=args.epochs,limit=args.limit,seed=42,protocol=PROTOCOL,
               scope=scope_signature(data.bench),model=digest_file(Path(rt.__file__)),trainer=digest_file(Path(__file__)),
               patch=digest_file(root/"platonic_native_patches"/args.dataset/"train/complete.json"),
               tokens=digest_file(root/"platonic_task_edit_tokens"/args.dataset/"train/complete.json"),
               projection=tokens.projection_sha256)
    with stage_directory(dest,cfg,args.clean,0):
        if (dest/"complete.json").is_file():
            return
        patches,basis = patch_bank(args,data.bench,data.names)
        seen = torch.cat((data.refs[keep],obj.target[keep])).unique()
        centers = dictionary(patches,seen,device)
        region = rt.region_table(patches,centers)
        neg = mine(task,images,obj,full)
        frame = rt.bridge(images,region,seen)
        shared,observed = rt.fields(images,region,frame,args.mode)
        _,history = phase(args,dest,data,task,tokens,shared,observed,obj,neg,keep,args.epochs,held)
        best = max(history,key=lambda r:r["held_metric"])
        seen = torch.cat((data.refs[full],obj.target[full])).unique()
        frame = rt.bridge(images,region,seen)
        shared,observed = rt.fields(images,region,frame,args.mode)
        net,_ = phase(args,dest,data,task,tokens,shared,observed,obj,neg,full,best["epoch"])
        save_tensor(dest/"head.pt",dict(network=net.state_dict(),frame=frame,centers=centers,basis=basis,
                                        projection=tokens.projection_sha256,mode=args.mode))
        write_json(dest/"complete.json",dict(selected=best,fit_queries=len(full),held_queries=len(held),
                   parameters=sum(p.numel() for p in net.parameters()),sha256=digest_file(dest/"head.pt")))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",required=True,choices=("fashioniq","cirr"))
    p.add_argument("--mode",choices=("dense","shared"),default="dense")
    p.add_argument("--epochs",type=int,default=10)
    p.add_argument("--limit",type=int,default=0)
    p.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    p.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    p.add_argument("--model-path",type=Path,default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    p.add_argument("--clean",action="store_true")
    args=p.parse_args()
    if args.limit<0 or args.epochs<1:
        p.error("Use positive epochs and a nonnegative sample limit")
    with distributed() as (_,world,device):
        if world!=1:
            p.error("Use one GPU per independent dataset fit.")
        run(args,device)
