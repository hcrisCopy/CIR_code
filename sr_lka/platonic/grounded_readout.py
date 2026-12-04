"""Compose a single spherical descriptor from contextual edit words and their localized visual evidence."""
import argparse
import math
import time
from pathlib import Path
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
from sr_lka.platonic.edit_correspondence import WordSelector, token_inputs
from sr_lka.platonic.paired_patch_grid import directory
from sr_lka.platonic.prompt_agreement import legal_rows
from sr_lka.platonic.train_local_rotation import rankings
from sr_lka.platonic.train_moment_rotation import prepare
from sr_lka.train import plot_loss


ARMS = ("shared","permuted","global","qwen")
WIDTH = 256


@torch.no_grad()
def evidence(net,data,bank,tokens,mode):
    words,local,permuted = [],[],[]
    generator = torch.Generator().manual_seed(42)
    for ix in torch.arange(len(data.refs),device=data.refs.device).split(192):
        a,b = [F.normalize(x[data.refs[ix]].float(),dim=-1) for x in bank]
        if mode=="qwen":
            b=a
        late,early,valid = tokens.batch(ix)
        text = torch.cat((late,early),dim=-1).float()
        weights = net.salience(text).squeeze(-1)*math.sqrt(text.size(-1))
        weights = weights.masked_fill(~valid,-1e4).log_softmax(1)
        raw = torch.cat((a,b),dim=-1)
        key = F.normalize(net.key(raw),dim=-1)
        addr = F.normalize(net.word(text),dim=-1)
        logjoint = key@addr.transpose(1,2)/.12+weights[:,None,:]
        focus = logjoint.logsumexp(2).softmax(1)
        conditional = logjoint.softmax(2) @ addr
        # Read the local deviation from the image-wide content together with the matched word.
        value = torch.cat((raw-raw.mean(1,keepdim=True),key*conditional),dim=-1)
        perm = torch.rand(focus.shape,generator=generator).argsort(1).to(focus.device)
        active = valid.any(1,keepdim=True)
        local.append(F.normalize((focus[:,:,None]*value).sum(1),dim=1)*active)
        permuted.append(F.normalize((focus.gather(1,perm)[:,:,None]*value).sum(1),dim=1)*active)
        words.append(F.normalize((text*valid[:,:,None]).sum(1),dim=1))
    return torch.cat(words),torch.cat(local),torch.cat(permuted)


class Readout(nn.Module):
    def __init__(self, word_width, local_width):
        super().__init__()
        self.read = nn.Sequential(nn.LayerNorm(2*WIDTH+word_width+local_width),
                                  nn.Linear(2*WIDTH+word_width+local_width,384),nn.GELU(),
                                  nn.Linear(384,WIDTH,bias=False))
        self.image = nn.Linear(WIDTH,WIDTH,bias=False)
        nn.init.zeros_(self.read[-1].weight)
        nn.init.zeros_(self.image.weight)

    def query(self,task,source,word,local):
        z = torch.cat((task,source,F.normalize(word,dim=1),local),dim=1)
        return self.read(z)


def local_values(features,arm,shuffle=False):
    _,actual,wrong = features
    if arm=="global":
        return torch.zeros_like(actual)
    return wrong if shuffle or arm=="permuted" else actual


def basis_from(images):
    center = images-images.mean(0)
    return torch.linalg.eigh((center.T@center).double())[1][:,-WIDTH:].float()


def fit(args,net,basis,data,task,features,arm,out):
    image = data.gallery[0]
    obj = GalleryObjective(data.bench,data.bench.queries,data.names,image)
    rows = torch.arange(len(task),device=task.device)[:args.limit or len(task)]
    task_coord, image_coord = task@basis,image@basis
    local = local_values(features,arm)
    # The unchanged orthogonal complement is cached. The loss is exact full-gallery cross entropy.
    fixed = task@image.T-task_coord@image_coord.T
    task_remainder = (1-task_coord.square().sum(1)).clamp_min(0)
    image_remainder = (1-image_coord.square().sum(1)).clamp_min(0)
    opt = torch.optim.AdamW(net.parameters(),lr=.0004,weight_decay=.05)
    hist = []
    path = out/"last.pt"
    if path.is_file():
        state = torch.load(path,map_location=task.device,weights_only=True)
        hist=state["history"]
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["optimizer"])
    for ep in range(len(hist),args.epochs):
        order = torch.randperm(len(rows),generator=torch.Generator().manual_seed(42+ep)).to(task.device)
        start=time.monotonic()
        total=0.
        for ix in tqdm(rows[order].split(256),desc=f"{arm} {ep+1}"):
            q = task_coord[ix]+net.query(task_coord[ix],image_coord[data.refs[ix]],features[0][ix],local[ix])
            g = image_coord+net.image(image_coord)
            denom = (task_remainder[ix]+q.square().sum(1)).sqrt()[:,None]*(image_remainder+g.square().sum(1)).sqrt()
            logits = (fixed[ix]+q@g.T)/denom/.04
            loss = F.cross_entropy(logits.masked_fill(~legal_rows(obj,ix),-torch.inf),obj.target[ix])
            if not loss.isfinite():
                raise ValueError("Invalid full-gallery retrieval objective")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            total += loss.item()*len(ix)
        hist.append(dict(epoch=ep+1,loss=total/len(rows),seconds=time.monotonic()-start))
        save_tensor(path,dict(net=net.state_dict(),optimizer=opt.state_dict(),history=hist))
    save_tensor(out/"weights.pt",net.state_dict())
    plot_loss(hist,out/"loss.png")
    write_json(out/"complete.json",dict(weights=digest_file(out/"weights.pt"),history=hist,
               parameters=sum(p.numel() for p in net.parameters()),train_rows=len(rows)))


@torch.inference_mode()
def evaluate(args,net,basis,data,task,features,arm,out,short):
    image = data.gallery[0]
    ci,ct = image@basis,task@basis
    gallery = F.normalize(image+net.image(ci)@basis.T,dim=1)
    bench = SimpleNamespace(bench=data.bench,names=data.names,gallery=(gallery,))
    result = {}
    records = {}
    for label in (("predicted","swapped_positions") if arm in ("shared","qwen") else ("predicted",)):
        loc = local_values(features,arm,label=="swapped_positions")
        dq = net.query(ct,ci[data.refs],features[0],loc)
        query = F.normalize(task+dq@basis.T,dim=1)
        start=time.monotonic()
        rows=rankings(bench,query)
        result[label] = dict(metrics=summarize(args.dataset,rows)["metrics"],vs_short=effects(data.bench,rows,short),
                             ranking_seconds=time.monotonic()-start)
        write_json(out/f"{label}.json",rows)
        records[label]=rows
    if "swapped_positions" in records:
        result["local_effect"]=effects(data.bench,records["predicted"],records["swapped_positions"])
    write_json(out/"complete.json",result)
    print(arm,result,flush=True)


def run(args,device):
    source = args.source or args.dataset
    root = args.runs/source/"sr_lka_grounded_readout"/(f"first-{args.limit}" if args.limit else "all")
    train = args.split=="train"
    dest = root/"train" if train else root/"eval"/args.dataset
    data,task,q,d,_=prepare(args,device)
    tokens=token_inputs(args,data,task,device)
    selectors=args.runs/source/"sr_lka_edit_correspondence/all/selector"
    cfg = dict(source=source,scope=scope_signature(data.bench),epochs=args.epochs,method=digest_file(Path(__file__)),
               grids=[digest_file(directory(args,s)/"complete.json") for s in (args.split,args.split+"-gallery")])
    with stage_directory(dest,cfg,args.clean,0):
        basis_path=root/"train/basis.pt"
        if train and not basis_path.is_file():
            ids=torch.arange(len(task),device=device)[:args.limit or len(task)]
            by_name={n:i for i,n in enumerate(data.names)}
            endpoints=data.refs[ids].tolist()+[by_name[data.bench.queries[i].target] for i in ids.tolist()]
            save_tensor(basis_path,basis_from(data.gallery[0][sorted(set(endpoints))]).cpu())
        basis=load_tensor(basis_path).to(device)
        if not train:
            path=args.runs/args.dataset/"sr_lka_short_readout/eval/short_readout/val/all/rankings"
            short=[row for f in sorted(path.glob("*.json")) for row in read_json(f)]
            if [r["key"] for r in short]!=[r.key for r in data.bench.queries]:
                raise ValueError("Short readout and evaluation scopes differ")
        cache={}
        for arm in args.arms:
            mode="qwen" if arm=="qwen" else "shared"
            selector_weight=selectors/mode/"weights.pt"
            identity=dict(selector=digest_file(selector_weight),basis=digest_file(basis_path))
            if identity["selector"]!=read_json(selector_weight.parent/"complete.json")["weights"]:
                raise ValueError("Fitted selector changed")
            weights=root/"train"/arm/"weights.pt"
            if not train:
                identity["net"]=digest_file(weights)
                if identity["net"]!=read_json(weights.parent/"complete.json")["weights"]:
                    raise ValueError("Fitted readout changed")
            with stage_directory(dest/arm,identity,False,0):
                if (dest/arm/"complete.json").is_file():
                    continue
                if mode not in cache:
                    selector=WordSelector(tokens.late.size(1)).to(device)
                    selector.load_state_dict(torch.load(selector_weight,weights_only=True,map_location=device))
                    cache[mode]=evidence(selector,data,(q,d),tokens,mode)
                features=cache[mode]
                torch.manual_seed(42)
                net=Readout(features[0].size(1),features[1].size(1)).to(device)
                if train:
                    fit(args,net,basis,data,task,features,arm,dest/arm)
                else:
                    net.load_state_dict(torch.load(weights,weights_only=True,map_location=device))
                    evaluate(args,net,basis,data,task,features,arm,dest/arm,short)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",required=True,choices=("fashioniq","cirr"))
    p.add_argument("--source",choices=("fashioniq","cirr"))
    p.add_argument("--split",required=True,choices=("train","val"))
    p.add_argument("--epochs",type=int,default=6)
    p.add_argument("--limit",type=int,default=0)
    p.add_argument("--arms",nargs="+",choices=ARMS,default=list(ARMS))
    p.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    p.add_argument("--model-path",type=Path,default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    p.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    p.add_argument("--clean",action="store_true")
    args=p.parse_args()
    if args.epochs<1 or args.limit<0 or (args.source and args.split=="train"):
        p.error("Invalid training scope")
    with distributed() as (_,world,device):
        if world!=1:
            p.error("Use one device per dataset")
        run(args,device)
