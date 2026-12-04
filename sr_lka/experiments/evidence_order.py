"""Apply only supported precedence constraints to an unlabeled retrieval shortlist."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from tqdm import tqdm

from data import load_split
from metrics import rank_query, scope_signature, summarize
from runtime import digest_file, distributed, model_signature, read_json, stage_directory, write_json
from sr_lka.experiments.rival_regions import SIDE, WINDOW, tile
from sr_lka.gallery_objective import GalleryObjective
from sr_lka.platonic.commuting_edits import short_parent
from sr_lka.platonic.eval_patch_constraints import features, score_groups
from sr_lka.platonic.graph_edit_probe import interval
from sr_lka.platonic.prompt_agreement import legal_rows
from sr_lka.platonic.task_edit_head import holdout, load_inputs
from sr_lka.platonic.teacher_cache import INSTRUCTION, official_model, score_pairs
from sr_lka.platonic.train_patch_constraints import patch_bank


PROMPT = INSTRUCTION + " The document shows the candidate on the left and a second view of it on the right."
MARGINS = (None, 0, 1, 2, 4, 8)


def precedence(logits, margin):
    # An image may precede all remaining candidates if none defeats it by more
    # than the margin. Among those admissible images retain the parent's order.
    if margin is None:
        return list(range(len(logits)))
    remaining = np.asarray(logits).copy()
    result = []
    for _ in logits:
        first = int(np.flatnonzero(remaining >= remaining.max()-margin)[0])
        remaining[first] = -np.inf
        result.append(first)
    return result


def train_lists(args, device):
    data, task, tokens = load_inputs(args, "train", device)
    fit, held = holdout(data.refs)
    rows, parent = short_parent(args, data, task, tokens, fit, held, device)
    obj = GalleryObjective(data.bench, data.bench.queries, data.names, data.gallery[0])
    parent = parent.masked_fill(~legal_rows(obj, rows), -torch.inf)
    ids = torch.argsort(parent, dim=1, descending=True, stable=True)
    cases = []
    for j, row in enumerate(rows.tolist()):
        q = data.bench.queries[row]
        ordered = ids[j]
        ordered = ordered[parent[j,ordered].isfinite()].tolist()
        top = [data.names[i] for i in ordered[:args.depth]]
        # Labels are read only for the metrics, after nomination.
        rank = ordered.index(int(obj.target[row]))+1
        group = set(q.group)
        sub = 1 + sum(data.names[i] in group for i in ordered[:rank-1])
        cases.append(dict(row=row, key=q.key, top=top, rank=rank, subset=sub))
    return data.bench, data.names, cases


def val_lists(args, device):
    bench = load_split(args.data_root,args.dataset,"val")
    f = features(args,bench,device,0,1)
    records = []
    archive = f.run/"eval/short_readout/val/all/rankings"
    from gallery_cache import shard_file
    for a,b,queries,groups in score_groups(f,bench,0,1):
        old = read_json(shard_file(archive,a,b,"json"))
        block = [None]*len(queries)
        for cat,ix,_,index,scores in groups:
            names = bench.galleries[cat]
            for i,s in zip(ix,scores,strict=True):
                q = queries[i]
                r = rank_query(q,names,s,index)
                if r!=old[i]:
                    raise ValueError(f"Original ranking differs for {q.key}")
                s = s.copy()
                s[index[q.reference]] = -1e11
                top = [names[j] for j in np.argsort(-s)[:args.depth]]
                block[i] = dict(row=a+i,key=q.key,top=top,rank=r["global_rank"],subset=r.get("subset_rank",1))
        records.extend(block)
    return bench,list(bench.image_paths),records


def verifier_inputs(paths, top, bank, index, mode, device):
    if mode == "difference":
        patch = F.normalize(bank[[index[n] for n in top]].to(device).float(),dim=-1)
        # Nominate the visually nearest other candidate without access to the edit or target.
        mean = F.normalize(patch.mean(1),dim=-1)
        rival = (mean @ mean.T).fill_diagonal_(-torch.inf).argmax(1)
        matching = patch @ patch[rival].transpose(1,2)
        dist = (1-matching.amax(2)).reshape(-1,1,14,14)
        windows = F.avg_pool2d(dist,WINDOW,stride=1).flatten(1).argmax(1).tolist()
    result = []
    for i,name in enumerate(top):
        with Image.open(paths[name]) as raw:
            img = raw.convert("RGB")
        full = tile(img)
        detail = full
        if mode == "difference":
            y,x = divmod(windows[i],15-WINDOW)
            box = tuple(round(v*s/14) for v,s in zip((x,y,x+WINDOW,y+WINDOW),img.size*2))
            detail = tile(img.crop(box))
        canvas = Image.new("RGB",(2*SIDE,SIDE))
        canvas.paste(full,(0,0))
        canvas.paste(detail,(SIDE,0))
        result.append(canvas)
    return result


def ranking(case,q,order):
    top = [case["top"][j] for j in order]
    rank, sub = case["rank"],case["subset"]
    if q.target in top:
        rank = top.index(q.target)+1
        sub = 1+sum(n in q.group for n in top[:rank-1])
    record = dict(key=q.key,category=q.category,global_rank=rank,global_top1=top[0])
    if q.category=="cirr":
        record["subset_rank"] = sub
    return record


def primary(dataset, records):
    if dataset=="cirr":
        return torch.tensor([.5*((r["global_rank"]<=5)+(r["subset_rank"]==1)) for r in records])
    return torch.tensor([.5*((r["global_rank"]<=10)+(r["global_rank"]<=50)) for r in records])


def compare(args, bench, cases, logits, directory):
    thresholds = list(MARGINS)
    if args.split=="val":
        locked = read_json(directory.parent/"train"/"summary.json")["margin"]
        thresholds = [None] if locked is None else [None, locked]
    records = [[ranking(c,bench.queries[c["row"]],precedence(x,m)) for c,x in zip(cases,logits,strict=True)]
               for m in thresholds]
    categories = [r["category"] for r in records[0]]
    cat = torch.tensor([sorted(set(categories)).index(c) for c in categories])
    scores = torch.stack([primary(args.dataset,r) for r in records],dim=1)
    def choose(mask):
        return int(torch.stack([scores[mask&(cat==c)].mean(0) for c in cat.unique()]).mean(0).argmax())
    best = choose(torch.ones_like(cat,dtype=torch.bool)) if args.split=="train" else len(thresholds)-1
    report = dict(n=len(cases), margin=thresholds[best], parent=summarize(args.dataset,records[0]),
                  proposed=summarize(args.dataset,records[best]),
                  change=interval(scores[:,best]-scores[:,0],cat))
    if args.split=="train":
        folds = torch.randperm(len(cases),generator=torch.Generator().manual_seed(42))%3
        out = scores[:,0].clone()
        margins = []
        for k in range(3):
            use = choose(folds!=k)
            margins.append(thresholds[use])
            out[folds==k] = scores[folds==k,use]
        report.update(oof=interval(out-scores[:,0],cat), fold_margins=margins)
    write_json(directory/"rankings.json",records[best])
    write_json(directory/"summary.json",report)
    print(args.dataset,args.mode,report,flush=True)


def run(args,device):
    bench,names,cases = train_lists(args,device) if args.split=="train" else val_lists(args,device)
    bank,basis = patch_bank(args,bench,names) if args.mode=="difference" else (None,None)
    index = {n:i for i,n in enumerate(names)}
    directory = args.runs/"_checks/evidence_order"/args.dataset/f"{args.mode}-top{args.depth}"/args.split
    teacher = None
    cfg = dict(source=digest_file(Path(__file__)),scope=scope_signature(bench),width=args.depth,basis=basis,
               reader=model_signature(args.teacher_path),mode=args.mode,ids=[c["key"] for c in cases])
    if args.split=="val":
        cfg["lock"] = digest_file(directory.parent/"train"/"summary.json")
    with stage_directory(directory,cfg,args.clean,0):
        logits = []
        for i,case in enumerate(tqdm(cases,desc=f"自然候选 {args.dataset}/{args.mode}")):
            file = directory/"rows"/f"{i:05d}.json"
            if not file.exists():
                if teacher is None:
                    torch.cuda.empty_cache()
                    teacher = official_model(args.teacher_path)
                q = bench.queries[case["row"]]
                docs = verifier_inputs(bench.image_paths,case["top"],bank,index,args.mode,device)
                with Image.open(bench.image_paths[q.reference]) as raw:
                    ref = tile(raw.convert("RGB"))
                pairs = [teacher.format_mm_instruction(q.caption,ref,None,None,doc,None,instruction=PROMPT) for doc in docs]
                value = torch.cat([score_pairs(teacher,pairs[j:j+args.batch]) for j in range(0,len(docs),args.batch)])
                write_json(file,dict(key=q.key,top=case["top"],logits=value.tolist()))
            row = read_json(file)
            if row["key"]!=case["key"] or row["top"]!=case["top"]:
                raise ValueError("Shortlist changed")
            logits.append(row["logits"])
        compare(args,bench,cases,logits,directory)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=("cirr","fashioniq"),required=True)
    p.add_argument("--split",choices=("train","val"),required=True)
    p.add_argument("--mode",choices=("whole","difference"),required=True)
    p.add_argument("--depth",type=int,required=True)
    p.add_argument("--batch",type=int,default=16)
    p.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    p.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    p.add_argument("--model-path",type=Path,default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    p.add_argument("--teacher-path",type=Path,default=Path("../Qwen/Qwen3-VL-Reranker-2B"))
    p.add_argument("--dino-model",type=Path,default=Path("../DINO/dinov3-vitl16-pretrain-lvd1689m"))
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--clean",action="store_true")
    p.set_defaults(references=2048,limit=0,clean_queries=False)
    args=p.parse_args()
    if args.batch<1 or args.depth<2:
        p.error("Use a positive batch and at least two candidates")
    with distributed() as (_,world,device),torch.inference_mode():
        if world!=1:
            p.error("Use one GPU per dataset")
        run(args,device)
