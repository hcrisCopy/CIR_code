"""Controlled train-only test of language-conditioned edits that commute with a visual bridge."""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F
from tqdm import tqdm

from runtime import digest_file, distributed, read_json, save_tensor, stage_directory, write_json
from sr_lka.features import load_tensor
from sr_lka.gallery_objective import GalleryObjective
from sr_lka.platonic import region_transport as regions
from sr_lka.platonic import short_readout
from sr_lka.platonic.dual_readout import task_vectors
from sr_lka.platonic.graph_edit_probe import interval
from sr_lka.platonic.prompt_agreement import legal_rows
from sr_lka.platonic.task_edit_head import holdout, load_inputs
from sr_lka.platonic.train_patch_constraints import patch_bank


def pca(x,rows,width):
    # Whitening is fitted only on the training side of the reference holdout.
    center = x[rows].mean(0)
    train = x[rows]-center
    cov = train.T@train / len(train)
    eigen,axes = torch.linalg.eigh(cov.double())
    scale = eigen[-width:].clamp_min(.01*eigen[-1]).rsqrt()
    return (x-center)@(axes[:,-width:]*scale).float()


def design(cue,z):
    # Coordinate-wise affine edit: A(z,h) = z + b(h) + z*g(h).
    plain = cue[None].expand(z.size(1),-1,-1)
    return torch.cat((plain,z.T[:,:,None]*plain),2)


def fit_maps(q,d,cue,rho,refs,target,rows,penalty):
    maps = []
    counts = refs[rows].bincount()[refs[rows]].float()
    mass = counts.rsqrt()[None,:,None]
    for k in range(0,q.size(1),4):
        s = slice(k,k+4)
        qr,dr = q[refs[rows],s],d[refs[rows],s]
        dx,dy = design(cue[rows],qr)*mass,design(cue[rows],dr)*mass
        tq = (q[target[rows],s]-qr).T[:,:,None]*mass
        td = (d[target[rows],s]-dr).T[:,:,None]*mass
        n = dx.size(-1)
        xx,yy = dx.transpose(1,2)@dx,dy.transpose(1,2)@dy
        gram = xx.new_zeros(len(xx),2*n,2*n)
        gram[:,:n,:n],gram[:,n:,n:] = xx,yy
        ridge = .15*gram.diagonal(dim1=1,dim2=2).mean(1,keepdim=True)
        gram.diagonal(dim1=1,dim2=2).add_(ridge)
        rhs = torch.cat((dx.transpose(1,2)@tq,dy.transpose(1,2)@td),1)
        # Path 1 edits Q and transports by W. Path 2 transports the same Q source and edits in D.
        # The two identity terms cancel. Both observed target displacements still supervise the fit.
        w = rho[s]
        difference = torch.cat((w[:,None,None]*dx,-design(cue[rows],qr*w)*mass),2)
        gram += penalty*(difference.transpose(1,2)@difference)
        maps.append(torch.linalg.solve(gram.double(),rhs.double()).float().squeeze(2))
    return torch.cat(maps).chunk(2,dim=1)


def apply_edit(z,cue,weights):
    b,g = weights.chunk(2,dim=1)
    return z + cue@b.T + z*(cue@g.T)


def short_parent(args,data,task,tokens,keep,held,device):
    root = args.runs/"_checks"
    dual,head,short = [root/k/args.dataset for k in ("platonic_dual_readout","platonic_task_edit_head","platonic_short_readout")]
    fold = load_tensor(dual/"native_fold.pt")
    if not torch.equal(fold["fit"],keep.cpu()) or not torch.equal(fold["held"],held.cpu()):
        raise ValueError("Mismatched reference holdout")
    ids,short_q,_ = short_readout.calibration_queries(args,short,data.bench,held,0,1)
    if args.limit:
        ids,short_q = ids[:args.limit],short_q[:args.limit]
    rows = torch.tensor(ids,device=device)
    pos = {r:i for i,r in enumerate(held.tolist())}
    nq = F.normalize(fold["query"][[pos[r] for r in ids]].to(device),dim=1)
    ng = F.normalize(fold["gallery"].to(device),dim=1)
    tq,tg = task_vectors(head,data,task,tokens,rows,keep,"calibration_fit")
    c = read_json(short/"calibration.json")
    delta = (short_q.to(device)-task[rows])/tq.norm(dim=1,keepdim=True)
    tq = F.normalize(tq,dim=1)
    tq[:,:2048] += c["short_fraction"]*delta
    return rows,(1-c["task_weight"])*(nq@ng.T)+c["task_weight"]*(tq@F.normalize(tg,dim=1).T)


def performance(dataset,s,target,groups):
    intervals = torch.arange(s.size(1),device=s.device)
    hit = s.gather(1,target[:,None])
    wins = (s>hit)|((s==hit)&(intervals<target[:,None]))
    rank = 1+wins.sum(1)
    if dataset=="fashioniq":
        return .5*((rank<=10).float()+(rank<=50).float())
    return .5*((rank<=5).float()+((wins&groups).sum(1)==0).float())


def calibrate(data,obj,rows,base,score):
    # The standalone editor and its increment over the short parent are independent questions.
    legal = legal_rows(obj,rows)
    target = obj.target[rows]
    groups = torch.zeros_like(legal)
    by_name = {n:j for j,n in enumerate(data.names)}
    for i,r in enumerate(rows.tolist()):
        groups[i,[by_name[n] for n in data.bench.queries[r].group if n in by_name]] = True
    def std(x):
        count = legal.sum(1,keepdim=True)
        avg = (legal*x).sum(1,keepdim=True)/count
        return ((legal*(x-avg).square()).sum(1,keepdim=True)/count).sqrt()
    scaled = score*(std(base)/std(score))
    grid = [0.,.05,.15,.30,.5,1.]
    value = torch.stack([performance(data.bench.dataset,torch.lerp(base,scaled,t).masked_fill(~legal,-torch.inf),
                                     target,groups) for t in grid],dim=1)
    folds = torch.randperm(len(rows),generator=torch.Generator().manual_seed(42)).to(rows.device)%3
    oof = torch.empty_like(value[:,0])
    steps = []
    category = obj.category[rows]
    for k in range(3):
        fit = folds!=k
        best = torch.stack([value[fit&(category==c)].mean(0) for c in category.unique()]).mean(0).argmax()
        steps.append(grid[best])
        oof[~fit] = value[~fit,best]
    return dict(fold_steps=steps,parent=interval(value[:,0],category),standalone=interval(value[:,-1],category),
                paired=interval(oof-value[:,0],category)),oof


def run(args,device):
    data,task,tokens = load_inputs(args,"train",device)
    keep,held = holdout(data.refs)
    args.references = 2048
    rows,base = short_parent(args,data,task,tokens,keep,held,device)
    if len(data.refs[rows].unique())!=len(rows):
        raise ValueError("Each calibration row must have an independent reference")
    if args.limit:
        keep = keep[:args.limit]
    x = data.gallery[0]
    obj = GalleryObjective(data.bench,data.bench.queries,data.names,x)
    seen = torch.cat((data.refs[keep],obj.target[keep])).unique()
    checkpoint = args.runs/args.dataset/"sr_lka_region_transport/train/dense/head.pt"
    dest = args.runs/"_checks/platonic_commuting_edits"/args.dataset/(f"first-{args.limit}" if args.limit else "all")
    cfg = dict(dataset=args.dataset,split="train",source=digest_file(Path(__file__)),width=48,cue=32,
               seed=42,limit=args.limit,region_dictionary=digest_file(checkpoint),
               short_calibration=digest_file(args.runs/"_checks/platonic_short_readout"/args.dataset/"calibration.json"))
    with stage_directory(dest,cfg,args.clean,0):
        if (dest/"summary.json").is_file():
            return
        ckpt = load_tensor(checkpoint)
        patches,basis = patch_bank(args,data.bench,data.names)
        if basis!=ckpt["basis"]:
            raise ValueError("Region dictionary uses a different patch basis")
        # Only the original training-fold dictionary is reused, never its supervised full-fit model.
        table = regions.region_table(patches,ckpt["centers"].to(device)).flatten(1)
        q0,d0 = pca(x,seen,48),pca(table,seen,48)
        u,rho,vh = torch.linalg.svd(q0[seen].T@d0[seen]/len(seen))
        q,d = q0@u,d0@vh.T
        cue = F.pad(pca(task-x[data.refs],keep,32),(0,1),value=1.)
        tgt = obj.target
        report = dict(training_queries=len(keep),held_queries=len(held),calibration_references=len(rows),
                      paired_axes_mean_correlation=float(rho.mean()),models={})
        outcomes = []
        for coupling in tqdm((0.,1.),desc="Fit matched independent and commuting editors"):
            mq,md = fit_maps(q,d,cue,rho,data.refs,tgt,keep,coupling)
            rq,rd = q[data.refs[held]],d[data.refs[held]]
            eq,ed = apply_edit(rq,cue[held],mq),apply_edit(rd,cue[held],md)
            gap = (eq*rho-apply_edit(rq*rho,cue[held],md)).square().mean()
            fq = apply_edit(q[data.refs[rows]],cue[rows],mq)
            fd = apply_edit(d[data.refs[rows]],cue[rows],md)
            score = 2*(fq@q.T+fd@d.T)-(q.square().sum(1)+d.square().sum(1))
            stats,oof = calibrate(data,obj,rows,base,score)
            report["models"][str(coupling)] = dict(commutator_mse=float(gap),qwen_target_mse=float((eq-q[tgt[held]]).square().mean()),
                    dino_target_mse=float((ed-d[tgt[held]]).square().mean()),natural=stats)
            outcomes.append(oof)
        report["coupled_minus_independent"] = interval(outcomes[1]-outcomes[0],obj.category[rows])
        write_json(dest/"summary.json",report)
        print(args.dataset,report,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",required=True,choices=("fashioniq","cirr"))
    p.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    p.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    p.add_argument("--model-path",type=Path,default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    p.add_argument("--limit",type=int,default=0)
    p.add_argument("--clean",action="store_true")
    args=p.parse_args()
    if args.limit and args.limit<96:
        p.error("At least 96 examples are needed for the covariance fit")
    with distributed() as (_,world,device),torch.inference_mode():
        if world!=1:
            p.error("Use one GPU per dataset.")
        run(args,device)
