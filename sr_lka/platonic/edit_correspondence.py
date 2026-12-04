"""Learn the reference regions that distinguish two observed outcomes of the same image."""
import argparse
import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm

from metrics import scope_signature
from runtime import digest_file, distributed, read_json, save_tensor, stage_directory, write_json
from sr_lka.platonic.edit_assignment import alternatives
from sr_lka.platonic.paired_patch_grid import directory
from sr_lka.platonic.task_edit_head import holdout, token_path
from sr_lka.platonic.task_edit_tokens import load_task_edit_tokens
from sr_lka.platonic.train_moment_rotation import prepare
from sr_lka.train import plot_loss


ARMS = ("shared","qwen","dino")


def centered(x):
    return F.normalize(x-x.mean(1,keepdim=True),dim=1)


def retention(reference,target):
    sim = F.normalize(reference.float(),dim=-1) @ F.normalize(target.float(),dim=-1).transpose(1,2)
    logit = sim/.07
    # The diagonal of the round-trip patch transition is a probability of returning to the source.
    return torch.logsumexp(logit.log_softmax(2)+logit.log_softmax(1),dim=2)


class WordSelector(nn.Module):
    def __init__(self,word_width,visual_width=96):
        super().__init__()
        self.word = nn.Linear(2*word_width,96,bias=False)
        self.key = nn.Linear(2*visual_width,96,bias=False)
        self.salience = nn.Linear(2*word_width,1,bias=False)

    def forward(self,q,d,words):
        late,early,valid = words
        token = torch.cat((late,early),dim=-1).float()
        value = torch.cat((F.normalize(q.float(),dim=-1),F.normalize(d.float(),dim=-1)),dim=-1)
        key = F.normalize(self.key(value),dim=-1)
        address = F.normalize(self.word(token),dim=-1)
        weights = self.salience(token).squeeze(-1)*math.sqrt(token.size(-1))
        weights = weights.masked_fill(~valid,-1e4).log_softmax(1)
        score = ((key@address.transpose(1,2))/.12+weights[:,None]).logsumexp(-1)
        return score*valid.any(1,keepdim=True)


def token_inputs(args,data,task,device):
    path = token_path(args,args.split)
    tokens = load_task_edit_tokens(path,[r.key for r in data.bench.queries],device)
    if (tokens.terminal*task).sum(1).min()<.9999:
        raise ValueError("The word states and composed queries must be from the same forward")
    return tokens


def positions(net,data,bank,tokens,ix,arm):
    q,d = [field[data.refs[ix]] for field in bank]
    if arm=="qwen":
        d=q
    elif arm=="dino":
        q=d
    return net(q,d,tokens.batch(ix))


def differences(fields,left,right):
    # More retained by the other target means more changed by the current target.
    a,b = [centered(f[right]-f[left]) for f in fields]
    return a,b,F.normalize(a+b,dim=1)


def group_mean(values,refs):
    unique,idx = refs.unique(return_inverse=True)
    weights = torch.bincount(idx).float().reciprocal()[idx]
    return float((values*weights).sum()/len(unique))


@torch.no_grad()
def audit(net,data,bank,fields,tokens,pairs,arm):
    rows = torch.unique(pairs)
    maps = torch.empty((len(data.refs),bank[0].size(1)),device=rows.device)
    for ix in rows.split(128):
        maps[ix] = positions(net,data,bank,tokens,ix,arm)
    a,b = pairs
    q,d,target = differences(fields,a,b)
    pred = centered(maps[a]-maps[b])
    ref = data.refs[a]
    perm = torch.rand(d.shape,generator=torch.Generator().manual_seed(42)).argsort(1).to(d.device)
    dot = lambda u,v:(u*v).sum(1)
    value = dot(pred,target)
    return dict(pairs=len(a),references=len(ref.unique()),teacher_agreement=group_mean(dot(q,d),ref),
                teacher_shuffled=group_mean(dot(q,d.gather(1,perm)),ref),word_agreement=group_mean(value,ref),
                own_instruction_wins=group_mean((value>0).float(),ref),
                word_vs_qwen=group_mean(dot(pred,q),ref),word_vs_dino=group_mean(dot(pred,d),ref))


def fit(args,data,task,bank,device,out):
    ids = {n:i for i,n in enumerate(data.names)}
    gt = torch.tensor([ids[q.target] for q in data.bench.queries],device=device)
    fields = [torch.cat([retention(x[data.refs[ix]],x[gt[ix]]) for ix in
                       tqdm(torch.arange(len(gt),device=device).split(128),desc="Observe training edits")]) for x in bank]
    tokens = token_inputs(args,data,task,device)
    pairs,_,_ = alternatives(data)
    keep,held = holdout(data.refs)
    train = pairs[:,torch.isin(pairs[0],keep)]
    test = pairs[:,torch.isin(pairs[0],held)]
    if torch.isin(data.refs[train[0]],data.refs[test[0]]).any():
        raise ValueError("Training and diagnostic pairs share references")
    if args.limit:
        perm = torch.randperm(train.size(1),generator=torch.Generator().manual_seed(42))[:args.limit]
        train = train[:,perm.to(device)]
    for arm in args.arms:
        dst = out/arm
        if (dst/"complete.json").is_file():
            continue
        torch.manual_seed(42)
        net = WordSelector(tokens.late.size(1)).to(device)
        opt = torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.02)
        hist = []
        path = dst/"last.pt"
        if path.exists():
            state = torch.load(path,map_location=device,weights_only=True)
            net.load_state_dict(state["net"])
            opt.load_state_dict(state["optimizer"])
            hist = state["history"]
        for ep in range(len(hist),args.epochs):
            start = time.monotonic()
            order = torch.randperm(train.size(1),generator=torch.Generator().manual_seed(42+ep)).to(device)
            total = 0.
            for ix in tqdm(order.split(128),desc=f"{arm} {ep+1}"):
                a,b = train[:,ix]
                pred = centered(positions(net,data,bank,tokens,a,arm)-positions(net,data,bank,tokens,b,arm))
                q,d,joint = differences(fields,a,b)
                target = {"qwen":q,"dino":d,"shared":joint}[arm]
                loss = 1-(pred*target).sum(1).mean()
                if not loss.isfinite():
                    raise ValueError("Invalid map prediction loss")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                total += loss.item()*len(ix)
            hist.append(dict(epoch=ep+1,loss=total/train.size(1),seconds=time.monotonic()-start))
            save_tensor(path,dict(net=net.state_dict(),optimizer=opt.state_dict(),history=hist))
        plot_loss(hist,dst/"loss.png")
        save_tensor(dst/"weights.pt",net.state_dict())
        report = dict(arm=arm,fit_pairs=train.size(1),fit_references=len(data.refs[train[0]].unique()),
                      weights=digest_file(dst/"weights.pt"),parameters=sum(p.numel() for p in net.parameters()),
                      held=audit(net,data,bank,fields,tokens,test,arm),history=hist)
        write_json(dst/"complete.json",report)
        print(arm,report["held"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=("fashioniq","cirr"),required=True)
    p.add_argument("--epochs",type=int,default=8)
    p.add_argument("--limit",type=int,default=0)
    p.add_argument("--arms",nargs="+",choices=ARMS,default=list(ARMS))
    p.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    p.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    p.add_argument("--model-path",type=Path,default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    p.add_argument("--clean",action="store_true")
    p.set_defaults(split="train")
    args=p.parse_args()
    if args.limit<0 or args.epochs<1:
        p.error("Invalid experiment size")
    with distributed() as (_,world,device):
        if world!=1:
            p.error("Use one GPU per dataset")
        data,task,q,d,_ = prepare(args,device)
        dst = args.runs/args.dataset/"sr_lka_edit_correspondence"/(f"first-{args.limit}" if args.limit else "all")/"selector"
        cfg = dict(scope=scope_signature(data.bench),seed=42,epochs=args.epochs,source=digest_file(Path(__file__)),
                   grids=[digest_file(directory(args,s)/"complete.json") for s in ("train","train-gallery")],
                   words=digest_file(token_path(args,"train")/"complete.json"))
        with stage_directory(dst,cfg,args.clean,0):
            fit(args,data,task,(q,d),device,dst)
