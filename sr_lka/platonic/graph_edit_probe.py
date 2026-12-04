"""Test directed patch-graph changes on sibling edits and naturally retrieved training candidates."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm

from runtime import digest_file, distributed, read_json, save_tensor, stage_directory, write_json
from sr_lka.features import load_tensor
from sr_lka.gallery_objective import GalleryObjective
from sr_lka.platonic import short_readout
from sr_lka.platonic.dual_readout import task_vectors
from sr_lka.platonic.edit_assignment import alternatives
from sr_lka.platonic.prompt_agreement import fit_weight, legal_rows
from sr_lka.platonic.task_edit_head import holdout, load_inputs
from sr_lka.platonic.train_patch_constraints import patch_bank


ARMS = ("appearance","node","graph","shuffled_graph")
TOP = 64


def signatures(r,c):
    # Transport each node through soft appearance correspondence, then compare within-image
    # Gram relations. This evaluates a fixed correspondence, without optimizing a GW coupling.
    # Xu et al., ICML 2019: https://proceedings.mlr.press/v97/xu19b.html
    sim = r @ c.transpose(1,2)
    forward,reverse = (sim/.08).softmax(2),(sim.transpose(1,2)/.08).softmax(2)
    def endpoints(p,mapped):
        node = 1-(p*mapped).sum(-1)
        gram = p@p.transpose(1,2)
        edge = (gram-mapped@mapped.transpose(1,2)).square().mean(2)
        def pool(weights):
            # Subtracting the uniform pool isolates which nodes experienced the change.
            w = weights / weights.sum(1,keepdim=True).clamp_min(1.e-8)
            return ((w-1/p.size(1))[:,:,None]*p).sum(1)
        return p.mean(1),pool(node),pool(edge),pool(edge.roll(17,1))
    a,b = endpoints(r,forward@c),endpoints(c,reverse@r)
    blocks = [torch.cat((-left,right),1) for left,right in zip(a,b,strict=True)]
    return dict(appearance=blocks[0],node=blocks[1],graph=blocks[2],shuffled_graph=blocks[3])


def match(patches,refs,targets):
    values = {k:[] for k in ARMS}
    for ix in torch.arange(len(refs),device=refs.device).split(192):
        result = signatures(patches[refs[ix]],patches[targets[ix]])
        for k in ARMS:
            values[k].append(result[k])
    return {k:torch.cat(v) for k,v in values.items()}


def metric_fit(x,y,i,j,weights):
    # Reference-level paired differences eliminate reference-only offsets and per-reference means.
    # Shrink both empirical covariances before learning a language-to-visual discriminant.
    mass = (weights/weights.sum()).sqrt()[:,None]
    dx,dy = (x[i]-x[j])*mass,(y[i]-y[j])*mass
    xx,yy = dx.T@dx,dy.T@dy
    xx.diagonal().add_(xx.diagonal().mean())
    yy.diagonal().add_(yy.diagonal().mean())
    return torch.linalg.solve(yy,torch.linalg.solve(xx,dx.T@dy).T).T


def interval(v,cat):
    rng = np.random.default_rng(42)
    v,cat = v.cpu().numpy()*100,cat.cpu().numpy()
    groups = [v[cat==c] for c in np.unique(cat)]
    boot = np.stack([g[rng.integers(len(g),size=(3000,len(g)))].mean(1) for g in groups]).mean(0)
    return dict(delta_pp=float(np.mean([g.mean() for g in groups])),ci95=np.quantile(boot,[.025,.975]).tolist())


def run(args,device):
    data,task,tokens = load_inputs(args,"train",device)
    obj = GalleryObjective(data.bench,data.bench.queries,data.names,data.gallery[0])
    keep,held = holdout(data.refs)
    root = args.runs/"_checks"
    dual = root/"platonic_dual_readout"/args.dataset
    head = root/"platonic_task_edit_head"/args.dataset
    short = root/"platonic_short_readout"/args.dataset
    archive = load_tensor(dual/"native_fold.pt")
    if not torch.equal(archive["fit"],keep.cpu()) or not torch.equal(archive["held"],held.cpu()):
        raise ValueError("Training parent fold differs")
    args.references = 2048
    ids,vectors,_ = short_readout.calibration_queries(args,short,data.bench,held,0,1)
    if args.limit:
        ids,vectors = ids[:args.limit],vectors[:args.limit]
    rows = torch.tensor(ids,device=device)
    if len(data.refs[rows].unique())!=len(rows):
        raise ValueError("Use one natural query per held reference")
    dest = root/"platonic_graph_edit_probe"/args.dataset/(f"first-{args.limit}" if args.limit else "all")
    cfg = dict(dataset=args.dataset,split="train",source=digest_file(Path(__file__)),references=len(rows),
               patch=digest_file(root/"platonic_native_patches"/args.dataset/"train/complete.json"),
               short_calibration=digest_file(short/"calibration.json"),native=digest_file(dual/"native_fold.pt"),
               top=TOP,seed=42)
    with stage_directory(dest,cfg,args.clean,0):
        if (dest/"summary.json").is_file():
            return
        patches,_ = patch_bank(args,data.bench,data.names)
        small = []
        for block in tqdm(patches.split(256),desc="Coarsen native token grid to seven by seven"):
            side = block.to(device).float().reshape(-1,7,2,7,2,block.size(-1)).mean((2,4))
            small.append(F.normalize(side.flatten(1,2),dim=2))
        p = torch.cat(small)
        x = task-task[keep].mean(0)
        pairs,weight,_ = alternatives(data)
        fit = torch.isin(pairs[0],keep)
        audit = torch.isin(pairs[0],held)
        if not torch.equal(fit,torch.isin(pairs[1],keep)) or not (fit|audit).all():
            raise ValueError("Sibling edits crossed training folds")
        true = match(p,data.refs,obj.target)
        maps = {k:metric_fit(x,y,*pairs[:,fit],weight[fit]) for k,y in true.items()}
        i,j = pairs[:,audit]
        matched = {}
        for arm in ARMS:
            m = (((x[i]-x[j])@maps[arm])*(true[arm][i]-true[arm][j])).sum(1)
            matched[arm] = float((weight[audit]*(m.gt(0).float()+.5*m.eq(0))).sum()/weight[audit].sum()*100)
        pos = {r:i for i,r in enumerate(held.tolist())}
        nq = F.normalize(archive["query"][[pos[r] for r in ids]].to(device),dim=1)
        ng = F.normalize(archive["gallery"].to(device),dim=1)
        tq,tg = task_vectors(head,data,task,tokens,rows,keep,"calibration_fit")
        mix = read_json(short/"calibration.json")
        direction = (vectors.to(device)-task[rows])/tq.norm(dim=1,keepdim=True)
        tq = F.normalize(tq,dim=1)
        tq[:,:2048] += mix["short_fraction"]*direction
        tg = F.normalize(tg,dim=1)
        w = mix["task_weight"]
        scores,cols,ranks,subset_before,group_flags = [],[],[],[],[]
        name_index = {n:k for k,n in enumerate(data.names)}
        for ix in torch.arange(len(rows),device=device).split(32):
            s = ((1-w)*(nq[ix]@ng.T)+w*(tq[ix]@tg.T)).masked_fill(~legal_rows(obj,rows[ix]),-torch.inf)
            order = s.argsort(dim=1,descending=True,stable=True)
            target = obj.target[rows[ix]]
            inv = order.argsort(1)
            ranks.extend((inv.gather(1,target[:,None]).squeeze(1)+1).tolist())
            c = order[:,:TOP]
            cols.append(c)
            scores.append(s.gather(1,c))
            for j,r in enumerate(rows[ix].tolist()):
                members = [name_index[n] for n in data.bench.queries[r].group if n in name_index and n!=data.bench.queries[r].reference]
                group = torch.tensor(members,device=device,dtype=torch.long)
                subset_before.append(1+int((inv[j,group]<inv[j,target[j]]).sum()))
                group_flags.append(torch.isin(c[j],group))
        cols,base = torch.cat(cols),torch.cat(scores)
        ranks = torch.tensor(ranks,device=device)
        sub = torch.tensor(subset_before,device=device)
        flags = torch.stack(group_flags)
        v = match(p,data.refs[rows].repeat_interleave(TOP),cols.flatten())
        folds = torch.randperm(len(rows),generator=torch.Generator().manual_seed(42)).to(device)%3
        inside = ranks<=TOP
        ct = obj.category[rows]
        report = dict(dataset=args.dataset,split="train",fit_pairs=int(fit.sum()),held_pairs=int(audit.sum()),
                      natural_references=len(rows),reachable=int(inside.sum()),paired_assignment_percent=matched,
                      calibration="Reference-disjoint three-fold likelihood among reachable natural targets; outside ranks fixed.",
                      criterion="Continue if graph beats shuffled relations on sibling assignment and improves both datasets' natural primary metrics.",
                      natural={})
        per_query = dict(keys=[data.bench.queries[r].key for r in ids],parent_rank=ranks.tolist(),parent_subset=sub.tolist())
        for arm in ARMS:
            aux = ((x[rows]@maps[arm])[:,None]*v[arm].reshape(len(rows),TOP,-1)).sum(-1)
            rr,rs = ranks.clone(),sub.clone()
            fractions = []
            for k in range(3):
                train = (folds!=k)&inside
                test = (folds==k)&inside
                gt = ranks[train,None]-1
                l,h = [(s[train]-s[train].gather(1,gt))/.05 for s in (base,aux)]
                gain = l.square().mean().sqrt()/h.square().mean().sqrt()
                alpha,_ = fit_weight((l,gain*h,torch.ones_like(l,dtype=torch.bool)),torch.ones(len(l),dtype=torch.bool))
                fractions.append(alpha)
                score = (1-alpha)*base[test]+alpha*gain*aux[test]
                order = score.argsort(dim=1,descending=True,stable=True)
                winning = order.argsort(1)<order.argsort(1).gather(1,ranks[test,None]-1)
                rr[test] = 1+winning.sum(1)
                rs[test] = 1+(winning&flags[test]).sum(1)
            if args.dataset=="cirr":
                changes = ((rr<=5).float()-(ranks<=5).float()+(rs==1).float()-(sub==1).float())*.5
            else:
                changes = ((rr<=10).float()-(ranks<=10).float()+(rr<=50).float()-(ranks<=50).float())*.5
            report["natural"][arm] = dict(primary=interval(changes,ct),fractions=fractions,
                       improved=int((changes>0).sum()),harmed=int((changes<0).sum()))
            per_query[arm] = dict(global_rank=rr.tolist(),subset_rank=rs.tolist())
        save_tensor(dest/"maps.pt",maps)
        write_json(dest/"natural_ranks.json",per_query)
        write_json(dest/"summary.json",report)
        print(report,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",required=True,choices=("fashioniq","cirr"))
    p.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    p.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    p.add_argument("--model-path",type=Path,default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    p.add_argument("--limit",type=int,default=0)
    p.add_argument("--clean",action="store_true")
    args=p.parse_args()
    if args.limit and args.limit<12:
        p.error("Use --limit 0 or at least 12 natural references")
    with distributed() as (_,world,device),torch.inference_mode():
        if world!=1:
            p.error("Use one GPU per dataset.")
        run(args,device)
