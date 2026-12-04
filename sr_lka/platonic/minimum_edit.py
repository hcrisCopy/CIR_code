"""Train a reference-conditioned query on minimum corrections toward natural competitors."""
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
from sr_lka.gallery_objective import GalleryObjective
from sr_lka.platonic.exchange_readout import coordinates, endpoint
from sr_lka.platonic.prompt_agreement import legal_rows
from sr_lka.platonic.train_local_rotation import rankings
from sr_lka.platonic.train_moment_rotation import prepare
from sr_lka.platonic.transfer import native_stage
from sr_lka.train import plot_loss


@torch.no_grad()
def corrections(base,gallery,basis,obj):
    targets,active = [],[]
    for ix in tqdm(torch.arange(len(base),device=base.device).split(128),desc="Solve minimum training edits"):
        b = base[ix]
        allowed = legal_rows(obj,ix)
        gold = obj.target[ix]
        allowed.scatter_(1,gold[:,None],False)
        hard = (b @ gallery.T).masked_fill(~allowed,-torch.inf).topk(8,dim=1).indices
        diff = gallery[gold,None]-gallery[hard]
        margin = (b[:,None]*diff).sum(2)
        e = b[:,:basis.size(0)] @ basis
        c = diff[:,:,:basis.size(0)] @ basis-margin[:,:,None]*e[:,None]
        # In this chart B, tangent length uses Gram I-ee'. Squared slack permits
        # irreducible violations, including distinct gallery IDs with identical pixels.
        remainder = 1-e.square().sum(1,keepdim=True)
        if remainder.min()<1e-5:
            raise ValueError("Training chart is tangent-rank deficient")
        ginv = c+e[:,None]*(c*e[:,None]).sum(2,keepdim=True)/remainder[:,None]
        length2 = (ginv*c).sum(2)
        z = (-margin).clamp_min(0)[:,:,None]*ginv/(length2[:,:,None]+.0001)
        # Nearest point to the set of eight individual minimum corrections in squared distance.
        targets.append(z.mean(1))
        active.append((margin<0).sum(1))
    return torch.cat(targets),torch.cat(active)


class Direction(nn.Module):
    def __init__(self,rank):
        super().__init__()
        self.text = nn.Linear(2048,64,bias=False)
        self.composed = nn.Linear(2048,64,bias=False)
        self.output = nn.Sequential(nn.LayerNorm(128+4*rank),nn.Linear(128+4*rank,96),nn.GELU(),
                                    nn.Linear(96,rank,bias=False))
        nn.init.zeros_(self.output[-1].weight)

    def forward(self,task,text,local):
        scale = task.size(1)**.5
        return self.output(torch.cat((self.composed(task)*scale,self.text(text)*scale,local),dim=1))


def fit(args,net,task,text,local,base,gallery,basis,data,dest):
    obj = GalleryObjective(data.bench,data.bench.queries,data.names,gallery)
    truth,active = corrections(base,gallery,basis,obj)
    n = min(args.limit or len(task),len(task))
    scale = truth[:n].square().mean().sqrt()
    if not scale.isfinite() or scale<=0:
        raise ValueError("No nonzero supervised minimum corrections")
    opt = torch.optim.AdamW(net.parameters(),lr=.0004,weight_decay=.02)
    history = []
    if (dest/"last.pt").exists():
        saved=torch.load(dest/"last.pt",weights_only=True,map_location=task.device)
        net.load_state_dict(saved["net"])
        opt.load_state_dict(saved["opt"])
        history=saved["history"]
    for epoch in range(len(history),args.epochs):
        start=time.monotonic()
        total=0.
        for ix in tqdm(torch.randperm(n,generator=torch.Generator().manual_seed(42+epoch)).to(task.device).split(128),
                       desc=f"Predict minimum edit {epoch+1}"):
            pred = net(task[ix],text[ix],local[ix])
            loss = F.smooth_l1_loss(pred,truth[ix]/scale)
            if not loss.isfinite():
                raise ValueError("Invalid minimum-edit loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total+=len(ix)*float(loss.detach())
        history.append(dict(epoch=epoch+1,loss=total/n,seconds=time.monotonic()-start))
        save_tensor(dest/"last.pt",dict(net=net.state_dict(),opt=opt.state_dict(),history=history))
    save_tensor(dest/"weights.pt",dict(net=net.state_dict(),scale=scale.cpu()))
    plot_loss(history,dest/"loss.png")
    write_json(dest/"complete.json",dict(history=history,scale=float(scale),training=n,
              mean_violations=float(active[:n].float().mean()),unchanged=int((active[:n]==0).sum())))


def run(args,device):
    root=args.runs/args.dataset
    teacher=root/"sr_lka_part_exchange/paired-fit-256-held-64/weights.pt"
    models=torch.load(teacher,weights_only=True,map_location=device)
    data,task,q,d,_=prepare(args,device)
    base,gallery=endpoint(args,data)
    bench=SimpleNamespace(bench=data.bench,names=data.names,gallery=(gallery,))
    experiment=root/"sr_lka_minimum_edit"/(f"first-{args.limit}" if args.limit else "all")
    cfg=dict(source=digest_file(Path(__file__)),endpoint=digest_file(native_stage(args)/"adapter.pt"),
             teacher=digest_file(teacher),scope=scope_signature(data.bench),epochs=args.epochs,
             support=8,squared_slack=.0001,seed=42)
    if args.split=="val":
        parent=read_json(root/"sr_lka_exchange_readout/all/val/parent/rows.json")
        short_dir=root/"sr_lka_short_readout/eval/short_readout/val/all/rankings"
        short=[row for file in sorted(short_dir.glob("*.json")) for row in read_json(file)]
    for arm in args.arms:
        dest=experiment/args.split/arm
        trained=experiment/"train"/arm/"weights.pt"
        spec=dict(cfg,arm=arm)
        if args.split=="val":
            spec["trained"]=digest_file(trained)
        with stage_directory(dest,spec,args.clean,0):
            if (dest/"complete.json").is_file():
                continue
            if arm=="dino":
                # The existing single-stream coordinate builder treats its first input as the only stream.
                local,basis=coordinates(data,task,d,d,models["dino"],"qwen",32)
            else:
                local,basis=coordinates(data,task,q,d,models[arm],arm,32)
            torch.manual_seed(42)
            net=Direction(32).to(device)
            if args.split=="train":
                fit(args,net,task,data.text,local,base,gallery,basis,data,dest)
            else:
                state=torch.load(trained,weights_only=True,map_location=device)
                net.load_state_dict(state["net"])
                with torch.inference_mode():
                    z=net.eval()(task,data.text,local)*state["scale"]
                    v=F.pad(z@basis.T,(0,base.size(1)-basis.size(0)))
                    velocity=v-(v*base).sum(1,keepdim=True)*base
                    query=F.normalize(base+velocity,dim=1)
                    rows=rankings(bench,query)
                    angle=velocity.norm(dim=1).atan().rad2deg()
                report=summarize(args.dataset,rows)
                report.update(vs_parent=effects(data.bench,rows,parent),vs_short=effects(data.bench,rows,short),
                              median_degrees=float(angle.median()))
                write_json(dest/"rows.json",rows)
                write_json(dest/"complete.json",report)
                print(args.dataset,arm,report["metrics"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=("fashioniq","cirr"),required=True)
    p.add_argument("--split",choices=("train","val"),required=True)
    p.add_argument("--arms",nargs="+",choices=("shared","qwen","dino","shuffled"),default=["shared","qwen","dino","shuffled"])
    p.add_argument("--epochs",type=int,default=4)
    p.add_argument("--limit",type=int,default=0)
    p.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    p.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    p.add_argument("--model-path",type=Path,default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    p.add_argument("--clean",action="store_true")
    args=p.parse_args()
    with distributed() as (_,world,device):
        if world!=1 or args.epochs<1 or args.limit<0:
            p.error("Use one GPU per dataset and a valid training budget")
        run(args,device)
