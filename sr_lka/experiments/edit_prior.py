"""Estimate edit-independent preferences from nearby training references and test their removal."""
import argparse
from pathlib import Path

import torch
from torch.nn import functional as F
from tqdm import tqdm

from gallery_cache import shard_file
from metrics import rank_query, scope_signature, summarize
from runtime import digest_file, distributed, read_json, save_tensor, stage_directory, write_json
from sr_lka.experiments.evidence_order import primary
from sr_lka.experiments.full_gallery_conditions import record
from sr_lka.features import load_tensor
from sr_lka.gallery_objective import GalleryObjective
from sr_lka.platonic.commuting_edits import short_parent
from sr_lka.platonic.eval_patch_constraints import features, score_groups
from sr_lka.platonic.graph_edit_probe import interval
from sr_lka.platonic.kernel_target import load_frozen
from sr_lka.platonic.prompt_agreement import legal_rows
from sr_lka.platonic.region_transport import region_table
from sr_lka.platonic.task_edit_head import holdout,load_inputs
from sr_lka.platonic.train_patch_constraints import patch_bank


MODES = ("dino","qwen","category","reference")
STEPS = (0.,.125,.25,.5,1.)


def local_features(args,data,device):
    patches,basis = patch_bank(args,data.bench,data.names)
    d = load_tensor(args.runs/args.dataset/"sr_lka_region_transport/train/dense/head.pt")
    if basis!=d["basis"]:
        raise ValueError("Patch coordinates differ from fitted visual words")
    return F.normalize(region_table(patches,d["centers"].to(device)).flatten(1),dim=1)


def train_bank(data,task,visual,rows):
    bank = {}
    for category in data.bench.galleries:
        ids = [i for i in rows.tolist() if data.bench.queries[i].category==category]
        ref,inv = data.refs[ids].unique(return_inverse=True)
        sums = torch.zeros(len(ref),task.size(1),device=task.device)
        sums.index_add_(0,inv,task[ids])
        means = sums/inv.bincount()[:,None]
        bank[category] = dict(dino=visual[ref].cpu(),qwen=data.gallery[0][ref].cpu(),means=means.cpu(),
                              ids=[data.names[i] for i in ref.tolist()])
    return bank


def conditional_means(bank,visual,image):
    means = bank["means"]
    out = {}
    for mode,x in (("dino",visual),("qwen",image)):
        near = (x @ bank[mode].T).topk(min(32,len(means)),dim=1).indices
        out[mode] = means[near].mean(1)
    out.update(category=means.mean(0).expand(len(image),-1),reference=image)
    return out


def run(args,device):
    root = args.runs/"_checks/edit_prior"/args.dataset
    folder,training = root/args.split,root/"train"
    if args.split=="train":
        data,task,tokens = load_inputs(args,"train",device)
        fit,held = holdout(data.refs)
        rows,base = short_parent(args,data,task,tokens,fit,held,device)
        obj = GalleryObjective(data.bench,data.bench.queries,data.names,data.gallery[0])
        legal = legal_rows(obj,rows)
    else:
        data = load_frozen(args,"val",device)
        f = features(args,data.bench,device,0,1)
    bench = data.bench
    cfg = dict(scope=scope_signature(bench),source=digest_file(Path(__file__)),neighbors=32)
    if args.split=="val":
        cfg.update(bank=digest_file(training/"bank.pt"),lock=digest_file(training/"summary.json"))
    with stage_directory(folder,cfg,args.clean,0):
        visual = local_features(args,data,device)
        if args.split=="train" and not (training/"bank.pt").exists():
            save_tensor(training/"bank.pt",train_bank(data,task,visual,fit))
        raw = load_tensor(training/"bank.pt")
        bank = {c:{k:v.to(device) for k,v in values.items() if k!="ids"} for c,values in raw.items()}
        if args.split=="val":
            blocked = {q.reference for q in bench.queries}
            for cat,values in raw.items():
                # FashionIQ contains some image IDs shared across splits/categories. An identical
                # validation reference must never count as a background training neighbor.
                ok = [i for i,n in enumerate(values["ids"]) if n not in blocked]
                bank[cat] = {k:v[ok] for k,v in bank[cat].items()}
        grid = {m:STEPS if args.split=="train" else (0.,read_json(training/"summary.json")["models"][m]["step"])
                for m in MODES}
        results = {m:[[] for _ in grid[m]] for m in MODES}
        ids = {n:i for i,n in enumerate(data.names)}
        if args.split=="train":
            def groups():
                for j,row in enumerate(rows.tolist()):
                    cols = torch.where(legal[j])[0]
                    yield [row],cols,base[j:j+1,cols],None
        else:
            def groups():
                for a,b,queries,blocks in score_groups(f,bench,0,1):
                    prev = read_json(shard_file(f.run/"eval/short_readout/val/all/rankings",a,b,"json"))
                    for cat,ix,cols,index,s in blocks:
                        if any(rank_query(queries[i],bench.galleries[cat],v,index)!=prev[i] for i,v in zip(ix,s,strict=True)):
                            raise ValueError("Parent parity failed")
                        yield [a+i for i in ix],torch.tensor(cols,device=device),torch.from_numpy(s).to(device),index
        for batch,cols,s,index in tqdm(groups(),desc="全库编辑先验校正"):
            qs = [bench.queries[i] for i in batch]
            ref = data.refs[batch]
            nulls = conditional_means(bank[qs[0].category],visual[ref],data.gallery[0][ref])
            for m in MODES:
                bias = nulls[m] @ data.gallery[0][cols].T
                # Put estimated background logits into the same units as the parent.
                # Query-independent constants disappear when ranking candidates.
                bias = bias*(s.std(1,keepdim=True)/bias.std(1,keepdim=True).clamp_min(1e-6))
                for j,step in enumerate(grid[m]):
                    scores = s if step==0 else s-step*bias
                    if index is None:
                        order = cols[torch.argsort(scores[0],descending=True,stable=True)].cpu().numpy()
                        records = [record(qs[0],data.names,ids,order)]
                    else:
                        records = [rank_query(q,bench.galleries[q.category],v,index)
                                   for q,v in zip(qs,scores.cpu().numpy(),strict=True)]
                    results[m][j].extend(records)
        keys = [q.key for q in bench.queries] if args.split=="val" else [bench.queries[i].key for i in rows.tolist()]
        position = {k:i for i,k in enumerate(keys)}
        for lists in results.values():
            for rs in lists:
                rs.sort(key=lambda r:position[r["key"]])
                if [r["key"] for r in rs]!=keys:
                    raise ValueError("Calibration and scoring query orders differ")
        cats = [r["category"] for r in results[MODES[0]][0]]
        cat = torch.tensor([sorted(set(cats)).index(x) for x in cats])
        report = dict(n=len(keys),parent=summarize(args.dataset,results[MODES[0]][0])["metrics"],models={})
        for m,lists in results.items():
            v = torch.stack([primary(args.dataset,r) for r in lists],dim=1)
            def choose(mask):
                return int(torch.stack([v[mask&(cat==c)].mean(0) for c in cat.unique()]).mean(0).argmax())
            best = choose(torch.ones_like(cat,dtype=torch.bool)) if args.split=="train" else 1
            entry = dict(step=grid[m][best],metrics=summarize(args.dataset,lists[best])["metrics"],
                         delta=interval(v[:,best]-v[:,0],cat))
            if args.split=="train":
                folds = torch.randperm(len(cat),generator=torch.Generator().manual_seed(42))%3
                out = v[:,0].clone()
                for k in range(3):
                    out[folds==k] = v[folds==k,choose(folds!=k)]
                entry["oof"] = interval(out-v[:,0],cat)
            report["models"][m] = entry
            write_json(folder/f"{m}.json",lists[best])
        write_json(folder/"summary.json",report)
        print(args.dataset,report,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",required=True,choices=("cirr","fashioniq"))
    p.add_argument("--split",required=True,choices=("train","val"))
    p.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    p.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    p.add_argument("--model-path",type=Path,default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    p.add_argument("--dino-model",type=Path,default=Path("../DINO/dinov3-vitl16-pretrain-lvd1689m"))
    p.add_argument("--clean",action="store_true")
    p.set_defaults(references=2048,limit=0,workers=4,clean_queries=False)
    args=p.parse_args()
    with distributed() as (_,world,device),torch.inference_mode():
        if world!=1:
            p.error("Use one GPU per dataset")
        run(args,device)
