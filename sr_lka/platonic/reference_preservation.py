"""Identify the target when two similar edits are applied to different reference images."""
import argparse
import math
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm

from metrics import scope_signature, summarize
from runtime import digest_file, distributed, read_json, save_tensor, stage_directory, write_json
from sr_lka.experiments.plot_location_evidence import effects
from sr_lka.gallery_objective import GalleryObjective
from sr_lka.platonic.edit_correspondence import token_inputs
from sr_lka.platonic.paired_patch_grid import directory
from sr_lka.platonic.train_local_rotation import rankings
from sr_lka.platonic.train_moment_rotation import prepare
from sr_lka.train import plot_loss


ARMS = ("shared","qwen","global","no_pair")


def neighbors(text,obj,rows):
    text = F.normalize(text[rows],dim=1)
    choices, similarities = [], []
    # Both cross assignments must be legal non-positives in the original annotation.
    blocked = obj.blocked
    for ids in tqdm(torch.arange(len(rows),device=rows.device).split(128),desc="Pair similar edit texts"):
        ix = rows[ids]
        scores = text[ids] @ text.T
        eligible = (obj.category[ix,None]==obj.category[rows]) & (obj.ref[ix,None]!=obj.ref[rows])
        eligible &= obj.target[ix,None]!=obj.target[rows]
        scores.masked_fill_(~eligible,-torch.inf)
        depth = min(32,len(rows))
        while True:
            values,cols = scores.topk(depth)
            partners = rows[cols]
            legal = torch.isfinite(values)
            legal &= (blocked[ix,None,:]!=obj.target[partners][:,:,None]).all(2)
            legal &= (blocked[partners]!=obj.target[ix,None,None]).all(2)
            if legal.any(1).all():
                break
            if depth==len(rows):
                raise ValueError("A training query has no legal cross-reference partner")
            depth = min(depth*2,len(rows))
        selected = legal.long().argmax(1,keepdim=True)
        choices.append(partners.gather(1,selected).flatten())
        similarities.append(values.gather(1,selected).flatten())
    return torch.cat(choices),torch.cat(similarities)


def covariances(q,d,refs,arm):
    unique,inverse = refs.unique(return_inverse=True)
    if arm=="global":
        return q.new_zeros((1,96,96)),torch.zeros_like(refs)
    matrices = []
    eye = torch.eye(49,device=q.device)
    for ids in tqdm(unique.split(192),desc="Measure coherent visual variation"):
        x = F.normalize(q[ids].float(),dim=-1)
        z = x if arm=="qwen" else F.normalize(d[ids].float(),dim=-1)
        def logits(field):
            weights = (field@field.transpose(1,2))/.07
            return weights.masked_fill(eye.bool(),-torch.inf)
        # Row-wise normalizing constants cancel in the product-of-experts transition.
        edge = (.5*(logits(x)+logits(z))).softmax(2)
        edge = .5*(edge+edge.transpose(1,2))
        lap = torch.diag_embed(edge.sum(2))-edge
        x = x-x.mean(1,keepdim=True)
        cov = x.transpose(1,2) @ torch.linalg.solve(eye+lap,x)
        matrices.append((cov/cov.diagonal(dim1=1,dim2=2).sum(1)[:,None,None].clamp_min(1e-8)).half())
    return torch.cat(matrices),inverse


class Preservation(nn.Module):
    def __init__(self,word_width):
        super().__init__()
        self.semantic = nn.Linear(2048,192,bias=False)
        self.visual = nn.Linear(2048,192,bias=False)
        self.words = nn.Linear(word_width,192,bias=False)
        self.address = nn.Linear(192,96,bias=False)
        self.bound = nn.Sequential(nn.LayerNorm(480),nn.Linear(480,384),nn.GELU(),nn.Linear(384,2048,bias=False))
        nn.init.zeros_(self.bound[-1].weight)

    def forward(self,task,source,words,cov):
        edit = F.gelu(self.semantic((task-source)*math.sqrt(2048))+self.words(words*math.sqrt(words.size(1))))
        reference = F.gelu(self.visual(source*math.sqrt(2048)))
        local = F.normalize((cov.float()@self.address(edit)[:,:,None]).squeeze(2),dim=1)
        raw = self.bound(torch.cat((edit,reference,local*math.sqrt(96)),dim=1))
        tangent = raw-(raw*task).sum(1,keepdim=True)*task
        size = tangent.norm(dim=1,keepdim=True)
        # Exponential map with an angle below one radian, continuous at a zero initialization.
        angle = size/(1+size)
        return task*angle.cos()+tangent*torch.sinc(angle/math.pi)/(1+size)


def train(net,query,obj,rows,peer,epochs,out,paired):
    opt = torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.04)
    hist = []
    if (out/"last.pt").exists():
        state = torch.load(out/"last.pt",map_location=rows.device,weights_only=True)
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["optimizer"])
        hist = state["history"]
    gallery = obj.gallery
    for ep in range(len(hist),epochs):
        order = torch.randperm(len(rows),generator=torch.Generator().manual_seed(42+ep)).to(rows.device)
        start = time.monotonic()
        total = 0.
        for sub in tqdm(order.split(192),desc=f"Preserve reference {ep+1}"):
            ix,jx = rows[sub],peer[sub]
            a,b = query(torch.cat((ix,jx))).chunk(2)
            loss = obj.loss_sum(a,ix,.04)/len(ix)
            if paired:
                delta = gallery[obj.target[ix]]-gallery[obj.target[jx]]
                loss = loss+F.softplus(-((a-b)*delta).sum(1)/.04).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            total += float(loss.detach())*len(ix)
        hist.append(dict(epoch=ep+1,loss=total/len(rows),seconds=time.monotonic()-start))
        save_tensor(out/"last.pt",dict(net=net.state_dict(),optimizer=opt.state_dict(),history=hist))
    plot_loss(hist,out/"loss.png")
    save_tensor(out/"weights.pt",net.state_dict())
    write_json(out/"complete.json",dict(weights=digest_file(out/"weights.pt"),history=hist,
               parameters=sum(p.numel() for p in net.parameters())))


def run(args,device):
    data,task,q,d,_ = prepare(args,device)
    token = token_inputs(args,data,task,device)
    words = []
    for ix in torch.arange(len(task),device=device).split(256):
        late,early,valid = token.batch(ix)
        words.append(F.normalize(((late.float()+early.float())*valid[:,:,None]).sum(1),dim=1))
    words = torch.cat(words)
    root = args.runs/args.dataset/"sr_lka_reference_preservation"/(f"first-{args.limit}" if args.limit else "all")
    fitting = args.split=="train"
    cfg = dict(scope=scope_signature(data.bench),source=digest_file(Path(__file__)),epochs=args.epochs,
               grid=digest_file(directory(args,args.split)/"complete.json"),seed=42,limit=args.limit)
    with stage_directory(root/args.split,cfg,args.clean,0):
        if fitting:
            obj = GalleryObjective(data.bench,data.bench.queries,data.names,data.gallery[0])
            rows = torch.arange(len(task),device=device)[:args.limit or None]
            peer,sim = neighbors(data.text,obj,rows)
            save_tensor(root/"train/text_pairs.pt",dict(query=rows.cpu(),partner=peer.cpu(),cosine=sim.cpu()))
        else:
            base = args.runs/args.dataset/"sr_lka_short_readout/eval/short_readout/val/all/rankings"
            short = [r for part in sorted(base.glob("*.json")) for r in read_json(part)]
            if [r["key"] for r in short]!=[r.key for r in data.bench.queries]:
                raise ValueError("Strong validation baseline covers a different scope")
        for arm in args.arms:
            out = root/args.split/arm
            weights = root/"train"/arm/"weights.pt"
            if (out/"complete.json").exists() and fitting:
                if digest_file(weights)!=read_json(out/"complete.json")["weights"]:
                    raise ValueError("Unverified training checkpoint")
                continue
            cov,idx = covariances(q,d,data.refs,arm)
            torch.manual_seed(42)
            net = Preservation(words.size(1)).to(device)
            def query(ix):
                return net(task[ix],data.gallery[0][data.refs[ix]],words[ix],cov[idx[ix]])
            if fitting:
                train(net,query,obj,rows,peer,args.epochs,out,arm!="no_pair")
            else:
                if digest_file(weights)!=read_json(weights.parent/"complete.json")["weights"]:
                    raise ValueError("Validation checkpoint differs from training")
                net.load_state_dict(torch.load(weights,map_location=device,weights_only=True))
                net.eval()
                with torch.inference_mode():
                    vec = torch.cat([query(ix) for ix in torch.arange(len(task),device=device).split(192)])
                    if (vec.norm(dim=1)-1).abs().max()>1e-4:
                        raise ValueError("Spherical update changed the query norm")
                    rec = rankings(data,vec)
                write_json(out/"ranks.json",rec)
                result = dict(metrics=summarize(args.dataset,rec)["metrics"],vs_short=effects(data.bench,rec,short),
                              weights=digest_file(weights))
                write_json(out/"complete.json",result)
                print(arm,result,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=("fashioniq","cirr"),required=True)
    p.add_argument("--split",choices=("train","val"),required=True)
    p.add_argument("--limit",type=int,default=0)
    p.add_argument("--epochs",type=int,default=6)
    p.add_argument("--arms",nargs="+",choices=ARMS,default=list(ARMS))
    p.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    p.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    p.add_argument("--model-path",type=Path,default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    p.add_argument("--clean",action="store_true")
    args=p.parse_args()
    if args.limit<0 or args.epochs<1:
        p.error("Invalid training size")
    with distributed() as (_,world,device):
        if world!=1:
            p.error("Run one dataset per GPU")
        run(args,device)
