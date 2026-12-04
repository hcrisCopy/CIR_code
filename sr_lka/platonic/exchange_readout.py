"""Restrict a compositional query update to directions identified by real part exchanges."""
import argparse
from pathlib import Path
import time
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm

from metrics import scope_signature, summarize
from runtime import digest_file, distributed, read_json, save_tensor, stage_directory, write_json
from sr_lka.experiments.plot_location_evidence import effects
from sr_lka.features import load_tensor
from sr_lka.gallery_objective import GalleryObjective
from sr_lka.platonic.paired_patch_grid import directory
from sr_lka.platonic.train_local_rotation import rankings
from sr_lka.platonic.train_moment_rotation import prepare
from sr_lka.platonic.transfer import load_native, native_stage
from sr_lka.train import plot_loss


ARMS = ("shared","qwen","shuffled","global","no_binding")


@torch.no_grad()
def endpoint(args,data):
    native = load_native(args,args.split)
    if [q.key for q in native.replay.bench.queries] != [q.key for q in data.bench.queries]:
        raise ValueError("Default and edited query orders differ")
    index = {n:i for i,n in enumerate(native.replay.names)}
    indices = [index[n] for n in data.names]
    image = native.base_gallery[indices]
    width = data.gallery[0].size(1)
    if (F.normalize(image[:,:width],dim=1)*data.gallery[0]).sum(1).min() < .995:
        raise ValueError("Replay and original images disagree")
    view = image[:,width:]
    pad = (1-view.square().sum(1,keepdim=True)).clamp_min(0).sqrt()
    gallery = F.normalize(torch.cat((image,pad),dim=1),dim=1)
    packed = load_tensor(native_stage(args)/"adapter.pt")
    basis = packed["weights"]["basis"]["native"].to(image.device)
    query = native.base_query.clone()
    query[:,:width] += native.location @ basis.T
    query = F.normalize(F.pad(query,(0,1)),dim=1)
    # Absorbing the location intercept only removes a query-specific constant.
    ids = torch.arange(min(4,len(query)),device=query.device)
    replay_scores = native.scores(ids)[:,indices]
    measured = query[ids] @ gallery.T
    def centered(x):
        return F.normalize(x-x.mean(1,keepdim=True),dim=1)
    if (centered(measured)*centered(replay_scores)).sum(1).min() < .99999:
        raise ValueError("The unit-vector endpoint must reproduce the frozen ranking head")
    return query,gallery


class EditStep(nn.Module):
    def __init__(self,rank):
        super().__init__()
        self.task = nn.Linear(2048,64,bias=False)
        self.map = nn.Sequential(nn.LayerNorm(64+4*rank),nn.Linear(64+4*rank,96),nn.GELU(),
                                 nn.Linear(96,rank,bias=False))
        nn.init.zeros_(self.map[-1].weight)

    def forward(self,base,task,local,basis):
        x = torch.cat((self.task(task)*task.size(1)**.5,local),dim=1)
        move = self.map(x) @ basis.T
        move = F.pad(move,(0,base.size(1)-move.size(1)))
        tangent = move-(move*base).sum(1,keepdim=True)*base
        return F.normalize(base+tangent,dim=1)


@torch.no_grad()
def coordinates(data,task,q,d,w,arm,rank):
    # Only outputs of the pixel-exchange operator are available as edit directions.
    _,_,vh = torch.linalg.svd(w.double(),full_matrices=False)
    basis = vh[:rank].T.float().contiguous()
    mapping = w @ basis
    out = []
    for ix in torch.arange(len(task),device=task.device).split(256):
        src = data.refs[ix]
        reference = data.gallery[0][src]
        channels = [F.normalize(q[src].float(),dim=-1)]
        if arm!="qwen":
            channels.append(F.normalize(d[src].float(),dim=-1))
        parts = torch.cat(channels,dim=-1) @ mapping
        mean = parts.mean(1)
        delta = (task[ix]-(task[ix]*reference).sum(1,keepdim=True)*reference) @ basis
        focus = (F.normalize(parts-mean[:,None],dim=-1)*F.normalize(delta,dim=1)[:,None]).sum(2)
        evidence = (focus.div(.15).softmax(1)[:,:,None]*parts).sum(1)-mean
        if arm=="global":
            evidence = torch.zeros_like(evidence)
        out.append(torch.cat([F.normalize(v,dim=1) for v in (task[ix] @ basis,reference @ basis,mean,evidence)],1))
    return torch.cat(out),basis


def train(args,net,base,task,local,basis,data,gallery,dest,records,arm):
    obj = GalleryObjective(data.bench,data.bench.queries,data.names,gallery)
    device = task.device
    opt = torch.optim.AdamW(net.parameters(),lr=.0004,weight_decay=.02)
    history = []
    if (dest/"last.pt").is_file():
        state = torch.load(dest/"last.pt",map_location=device,weights_only=True)
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"])
        history = state["history"]
    pairs = torch.tensor([r["rows"] for r in records],device=device)
    response = torch.stack([r["y"] for r in records]).to(device)
    observed = (response*(task[pairs[:,0]]-task[pairs[:,1]])[:,None]).sum(2)
    scale = observed.square().mean().sqrt().clamp_min(1e-5)
    target = (observed/scale).softmax(1)
    n = min(args.limit or len(task),len(task))
    eligible = (pairs<n).all(1).nonzero().flatten()
    if not len(eligible):
        raise ValueError("The requested training prefix contains no measured edit pairs")
    for epoch in range(len(history),args.epochs):
        start = time.monotonic()
        rng = torch.Generator().manual_seed(42+epoch)
        total = 0.
        for ids in tqdm(torch.randperm(n,generator=rng).to(device).split(128),desc=f"Learn exchange directions {epoch+1}"):
            pred = net(base[ids],task[ids],local[ids],basis)
            retrieval = obj.loss_from_scores(pred @ gallery.T,ids,.05)/len(ids)
            ix = eligible[torch.randint(len(eligible),(32,),generator=rng).to(device)]
            pair = pairs[ix]
            qo = net(base[pair.flatten()],task[pair.flatten()],local[pair.flatten()],basis).reshape(len(ix),2,-1)
            gap = qo[:,0,:task.size(1)]-qo[:,1,:task.size(1)]
            logits = (response[ix]*gap[:,None]).sum(2)/scale
            binding = F.kl_div(logits.log_softmax(1),target[ix],reduction="batchmean")
            loss = retrieval if arm=="no_binding" else retrieval + .1*binding
            if not loss.isfinite():
                raise ValueError("Non-finite retrieval or exchange supervision")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += len(ids)*float(loss.detach())
        history.append(dict(epoch=epoch+1,loss=total/n,seconds=time.monotonic()-start))
        save_tensor(dest/"last.pt",dict(net=net.state_dict(),opt=opt.state_dict(),history=history))
    save_tensor(dest/"weights.pt",net.state_dict())
    plot_loss(history,dest/"loss.png")
    write_json(dest/"complete.json",dict(history=history,weights=digest_file(dest/"weights.pt"),
               parameters=sum(p.numel() for p in net.parameters()),training_queries=n,measured_pairs=len(eligible)))


def run(args,device):
    data,task,q,d,_ = prepare(args,device)
    base,gallery = endpoint(args,data)
    teacher = args.runs/args.dataset/"sr_lka_part_exchange"/f"paired-fit-{args.fit}-held-{args.held}"
    info = read_json(teacher/"complete.json")
    if (args.fit,args.held,args.rank)!=(info["fit"],info["held"],info["rank"]):
        raise ValueError("Pixel exchange supervision rank or scope differs")
    weights = torch.load(teacher/"weights.pt",weights_only=True,map_location=device)
    data_root = args.runs/args.dataset/"sr_lka_exchange_readout"/(f"first-{args.limit}" if args.limit else "all")
    bench = SimpleNamespace(bench=data.bench,names=data.names,gallery=(gallery,))
    records = [torch.load(teacher/"fit"/f"{i:05d}.pt",weights_only=True) for i in range(args.fit)] if args.split=="train" else []
    config = dict(source=digest_file(Path(__file__)),teacher=digest_file(teacher/"weights.pt"),
                  parent=digest_file(native_stage(args)/"adapter.pt"),scope=scope_signature(data.bench),
                  epochs=args.epochs,grids=[digest_file(directory(args,s)/"complete.json")
                  for s in (args.split,args.split+"-gallery")])
    if args.split=="val":
        short_dir = args.runs/args.dataset/"sr_lka_short_readout/eval/short_readout/val/all/rankings"
        short_rows = [row for file in sorted(short_dir.glob("*.json")) for row in read_json(file)]
        if [r["key"] for r in short_rows] != [r.key for r in data.bench.queries]:
            raise ValueError("Short baseline does not cover the same validation queries")
        with stage_directory(data_root/"val/parent",config,args.clean,0) as dest:
            parent_rows = rankings(bench,base)
            write_json(dest/"rows.json",parent_rows)
            write_json(dest/"complete.json",summarize(args.dataset,parent_rows))
    for arm in args.arms:
        dest = data_root/args.split/arm
        trained = data_root/"train"/arm
        cfg = dict(config,arm=arm)
        if args.split=="val":
            cfg["trained"] = digest_file(trained/"weights.pt")
        with stage_directory(dest,cfg,args.clean,0):
            if (dest/"complete.json").exists():
                continue
            torch.manual_seed(42)
            local,basis = coordinates(data,task,q,d,weights["shared" if arm in ("global","no_binding") else arm],arm,args.rank)
            net = EditStep(args.rank).to(device)
            if args.split=="train":
                train(args,net,base,task,local,basis,data,gallery,dest,records,arm)
            else:
                net.load_state_dict(torch.load(trained/"weights.pt",weights_only=True,map_location=device))
                with torch.inference_mode():
                    net.eval()
                    pred = torch.cat([net(base[ix],task[ix],local[ix],basis) for ix in
                                      torch.arange(len(task),device=device).split(256)])
                    rows = rankings(bench,pred)
                report = summarize(args.dataset,rows)
                report.update(vs_parent=effects(data.bench,rows,parent_rows),vs_short=effects(data.bench,rows,short_rows))
                write_json(dest/"rows.json",rows)
                write_json(dest/"complete.json",report)
                print(args.dataset,arm,report["metrics"],flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=("fashioniq","cirr"),required=True)
    p.add_argument("--split",choices=("train","val"),required=True)
    p.add_argument("--arms",nargs="+",choices=ARMS,default=list(ARMS))
    p.add_argument("--limit",type=int,default=0)
    p.add_argument("--epochs",type=int,default=4)
    p.add_argument("--fit",type=int,default=256)
    p.add_argument("--held",type=int,default=64)
    p.add_argument("--rank",type=int,default=32)
    p.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    p.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    p.add_argument("--model-path",type=Path,default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    p.add_argument("--clean",action="store_true")
    args = p.parse_args()
    with distributed() as (_,world,device):
        if world!=1 or args.limit<0 or args.epochs<1:
            p.error("Use one GPU per dataset and a valid training budget")
        run(args,device)
