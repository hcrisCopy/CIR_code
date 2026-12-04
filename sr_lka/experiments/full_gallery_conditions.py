"""Nominate images from the entire gallery by their weakest observed condition."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm

from data import load_split
from gallery_cache import shard_file
from metrics import rank_query, scope_signature, summarize
from runtime import digest_file, distributed, read_json, stage_directory, write_json
from sr_lka.experiments.evidence_order import primary
from sr_lka.experiments.part_color import project
from sr_lka.features import load_tensor
from sr_lka.gallery_objective import GalleryObjective
from sr_lka.platonic.commuting_edits import short_parent
from sr_lka.platonic.eval_patch_constraints import features, score_groups
from sr_lka.platonic.graph_edit_probe import interval
from sr_lka.platonic.intent_composer import intent
from sr_lka.platonic.kernel_target import load_frozen
from sr_lka.platonic.patch_constraints import linear
from sr_lka.platonic.prompt_agreement import legal_rows
from sr_lka.platonic.task_edit_head import holdout, load_inputs


MODES = ("clauses","binding","shuffled")
STRIDES = (None,4,8,16)
DEPTH = 128


def nominations(parent,challenger,stride):
    if stride is None:
        return parent
    top = []
    chosen = set()
    p,c = iter(parent),iter(challenger)
    for j in range(min(DEPTH,len(parent))):
        stream = c if (j+1)%stride==0 else p
        new = next(n for n in stream if n not in chosen)
        chosen.add(new)
        top.append(new)
    return np.r_[top,parent[~np.isin(parent,top)]]


def train_orders(args,device):
    data,task,tokens = load_inputs(args,"train",device)
    fit,held = holdout(data.refs)
    rows,base = short_parent(args,data,task,tokens,fit,held,device)
    obj = GalleryObjective(data.bench,data.bench.queries,data.names,data.gallery[0])
    allowed = legal_rows(obj,rows)
    def iterator():
        for row,s,ok in zip(rows.tolist(),base,allowed,strict=True):
            order = torch.argsort(s,descending=True,stable=True)
            yield row,order[ok[order]].cpu().numpy()
    return data,task,iterator()


def val_orders(args,device):
    bench = load_split(args.data_root,args.dataset,"val")
    f = features(args,bench,device,0,1)
    data = load_frozen(args,"val",device)
    if data.names!=list(bench.image_paths):
        raise ValueError("Frozen gallery and official gallery disagree")
    def iterator():
        for a,b,queries,groups in score_groups(f,bench,0,1):
            block = [None]*len(queries)
            old = read_json(shard_file(f.run/"eval/short_readout/val/all/rankings",a,b,"json"))
            for cat,ix,columns,index,scores in groups:
                for i,s in zip(ix,scores,strict=True):
                    q = queries[i]
                    if rank_query(q,bench.galleries[cat],s,index)!=old[i]:
                        raise ValueError("Formal parent ranking mismatch")
                    s = s.copy()
                    s[index[q.reference]] = -1e11
                    order = np.argsort(-s)
                    block[i] = (a+i,np.asarray(columns)[order[order!=index[q.reference]]])
            yield from block
    return data,intent(args,data,device),iterator()


def record(q,names,ids,order):
    inv = np.empty(len(names),dtype=np.int32)
    inv.fill(-1)
    inv[order] = np.arange(1,len(order)+1)
    rank = int(inv[ids[q.target]])
    if rank<=0:
        raise ValueError("Annotated target is missing from the legal gallery")
    out = dict(key=q.key,category=q.category,global_rank=rank,global_top1=names[order[0]])
    if q.category=="cirr":
        group = [inv[ids[n]] for n in q.group if n in ids]
        out["subset_rank"] = 1+sum(bool(0<r<rank) for r in group)
    return out


def run(args,device):
    root = args.runs/"_checks"
    clauses = root/"clause_dominance"/args.dataset/args.split/"clauses"
    vectors = {}
    for file in sorted(clauses.glob("*.pt")):
        part = load_tensor(file)
        for (key,_),x in zip(part["labels"],part["vectors"],strict=True):
            vectors.setdefault(key,[]).append(x)
    data,task,orders = train_orders(args,device) if args.split=="train" else val_orders(args,device)
    ids = {n:i for i,n in enumerate(data.names)}
    source = root/"part_color"/args.dataset
    fit = source/"train/fit.pt"
    state = torch.load(fit,map_location=device,weights_only=True)
    bank = load_tensor(source/args.split/"features.pt")
    if bank["names"]!=data.names:
        raise ValueError("Attribute bank order differs")
    h = project(task-data.gallery[0][data.refs],state["cue"])
    z,reader = {},{}
    for mode in MODES[1:]:
        m = state[mode]
        z[mode] = project(bank[mode].to(device),m["basis"])
        reader[mode] = linear(torch.cat((h,z[mode][data.refs]),dim=1),m["diff"]) @ m["precision"]
    folder = root/"full_gallery_conditions"/args.dataset/args.split
    cfg = dict(implementation=digest_file(Path(__file__)),fit=digest_file(fit),scope=scope_signature(data.bench),
               clauses=[digest_file(p) for p in sorted(clauses.glob("*.pt"))],depth=DEPTH)
    train = folder.parent/"train"/"summary.json"
    if args.split=="val":
        cfg["lock"] = digest_file(train)
    grid = {m:STRIDES if args.split=="train" else (None,read_json(train)["models"][m]["stride"]) for m in MODES}
    with stage_directory(folder,cfg,args.clean,0):
        results = {m:[[] for _ in grid[m]] for m in MODES}
        coverage = {m:[] for m in MODES}
        for row,p in tqdm(orders,total=len(vectors),desc="全库寻找满足所有条件的候选"):
            q = data.bench.queries[row]
            x = F.normalize(torch.stack(vectors[q.key]).to(device),dim=1)
            gallery = torch.as_tensor(p,device=device)
            def ranks(scores):
                return scores.argsort(descending=True,stable=True,dim=-1).argsort(dim=-1)
            part = ranks(x @ data.gallery[0][gallery].T).amax(0)
            for m in MODES:
                # Percentile ranks share the same full legal gallery. Worst rank counts the least supported condition.
                worst = part if m=="clauses" else torch.maximum(part,ranks(z[m][gallery] @ reader[m][row]))
                alt = p[worst.argsort(stable=True).cpu().numpy()]
                target = ids[q.target]
                coverage[m].append([target in p[:64],target in alt[:64],target in p[:128],
                                    target in np.r_[p[:64],alt[:64]],target in np.r_[p[:128],alt[:128]]])
                for j,stride in enumerate(grid[m]):
                    results[m][j].append(record(q,data.names,ids,nominations(p,alt,stride)))
        cats = [r["category"] for r in results["clauses"][0]]
        if len(cats)!=len(vectors):
            raise ValueError("Clause query coverage does not match parent")
        cat = torch.tensor([sorted(set(cats)).index(x) for x in cats])
        report = dict(n=len(cat),parent=summarize(args.dataset,results["clauses"][0])["metrics"],models={})
        for m in MODES:
            scores = torch.stack([primary(args.dataset,rs) for rs in results[m]],dim=1)
            def choose(mask):
                return int(torch.stack([scores[mask&(cat==c)].mean(0) for c in cat.unique()]).mean(0).argmax())
            best = choose(torch.ones_like(cat,dtype=torch.bool)) if args.split=="train" else 1
            cv = np.array(coverage[m])
            item = dict(stride=grid[m][best],metrics=summarize(args.dataset,results[m][best])["metrics"],
                        delta=interval(scores[:,best]-scores[:,0],cat),outside64_added_by_alt64=int((cv[:,1]&~cv[:,0]).sum()),
                        coverage={k:float(np.mean([cv[cat.numpy()==c,j].mean() for c in cat.unique().tolist()])*100)
                                  for j,k in enumerate(("parent64","alt64","parent128","union64","union128"))})
            if args.split=="train":
                folds = torch.randperm(len(cat),generator=torch.Generator().manual_seed(42))%3
                held = scores[:,0].clone()
                for k in range(3):
                    held[folds==k] = scores[folds==k,choose(folds!=k)]
                item["oof"] = interval(held-scores[:,0],cat)
            report["models"][m] = item
            write_json(folder/f"{m}.json",results[m][best])
        write_json(folder/"summary.json",report)
        print(args.dataset,report,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=("cirr","fashioniq"),required=True)
    p.add_argument("--split",choices=("train","val"),required=True)
    p.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    p.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    p.add_argument("--model-path",type=Path,default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    p.add_argument("--dino-model",type=Path,default=Path("../DINO/dinov3-vitl16-pretrain-lvd1689m"))
    p.add_argument("--clean",action="store_true")
    p.set_defaults(workers=4,clean_queries=False,references=2048,limit=0)
    args=p.parse_args()
    with distributed() as (_,world,device),torch.inference_mode():
        if world!=1:
            p.error("Use one GPU per dataset")
        run(args,device)
