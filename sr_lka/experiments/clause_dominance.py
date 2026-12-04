"""Test non-compensatory preferences between visual neighbors on natural shortlists."""

import argparse
from dataclasses import replace
from pathlib import Path
import re
import runpy

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm

from data import PUNCTUATION_SPACES, _dataset_directory
from metrics import scope_signature, summarize
from runtime import digest_file, distributed, read_json, save_tensor, stage_directory, write_json
from sr_lka.experiments.evidence_order import primary, ranking, train_lists, val_lists
from sr_lka.features import load_tensor
from sr_lka.platonic.graph_edit_probe import interval
from sr_lka.platonic.intent_composer import intent
from sr_lka.platonic.kernel_target import load_frozen
from sr_lka.platonic.region_transport import region_table
from sr_lka.platonic.target_intent import encode
from sr_lka.platonic.train_patch_constraints import patch_bank


MODES = ("local_clauses","all_clauses","local_mean","local_full")
MARGINS = (None, 0., .75, 1.5, 3.)
BOUNDARY = re.compile(r"\s*(?:,\s*(?:and\s+)?|\band\s+)(?=(?:has|have|is|are|wears|wearing|holds|holding|"
                      r"shows|showing|with|without|there|it|they|the|another|more|less|fewer|instead)\b)",re.I)


def clauses(args,bench):
    if bench.dataset=="cirr":
        result = {}
        for q in bench.queries:
            parts = [s.strip() for s in BOUNDARY.split(q.caption)]
            result[q.key] = parts if 1<len(parts)<=3 and all(len(s.split())>=3 for s in parts) else [q.caption]
        return result
    root = _dataset_directory(args.data_root,"FashionIQ","fashionIQ_dataset")/"captions"
    result = {}
    for cat in bench.galleries:
        raw = read_json(root/f"cap.{cat}.{bench.split}.json")
        corr = read_json(root/f"correction_dict_{cat}.json") if bench.split!="train" else None
        for i,r in enumerate(raw):
            parts = r["captions"]
            if corr is not None:
                parts = [" ".join(corr.get(w,w) for w in s.lower().translate(PUNCTUATION_SPACES).split()) for s in parts]
            else:
                parts = [s.strip(" \r\t\n.?,") for s in parts]
            result[f"{cat}/{i}"] = parts
    for q in bench.queries:
        parts = result[q.key]
        joined = " and ".join(parts if bench.split!="train" else filter(None,parts))
        if joined!=q.caption:
            raise ValueError(f"Clause boundaries do not reproduce {q.key}")
        result[q.key] = [p for p in parts if p] or [q.caption]
    return result


def encode_parts(args,bench,cases,parts,full,dest):
    vectors = []
    model = None
    for a in tqdm(range(0,len(cases),32),desc="缓存独立修改条件"):
        block = cases[a:a+32]
        path = dest/"clauses"/f"{a:06d}.pt"
        labels = [(c["key"],s) for c in block for s in parts[c["key"]]]
        if not path.exists():
            inputs, embeddings, slots = [], [], []
            for c in block:
                q = bench.queries[c["row"]]
                for s in parts[q.key]:
                    if s==q.caption:
                        embeddings.append(full[c["row"]].cpu())
                    else:
                        slots.append(len(embeddings))
                        embeddings.append(None)
                        inputs.append(replace(q,caption=s))
            if inputs:
                if model is None:
                    cls = runpy.run_path(str(args.model_path/"scripts/qwen3_vl_embedding.py"))["Qwen3VLEmbedder"]
                    model = cls(str(args.model_path),local_files_only=True,dtype=torch.bfloat16,attn_implementation="sdpa")
                vals = torch.cat([encode(model,bench,inputs[i:i+4]).cpu() for i in range(0,len(inputs),4)])
                for j,v in zip(slots,vals,strict=True):
                    embeddings[j] = v
            save_tensor(path,dict(labels=labels,vectors=torch.stack(embeddings)))
        cached = load_tensor(path)
        if cached["labels"]!=labels:
            raise ValueError("Clause cache belongs to different inputs")
        vectors.extend(cached["vectors"].split([len(parts[c["key"]]) for c in block]))
    return vectors


def edges(scores,neighbors):
    # A candidate must be at least as good on every measured requirement. This defines
    # an acyclic partial order even after restriction to a symmetric visual neighborhood.
    scores = (scores-scores.mean(1,keepdims=True))/scores.std(1,keepdims=True).clip(min=1e-5)
    delta = scores[:,:,None]-scores[:,None,:]
    margin = delta.max(0)
    return np.where((delta.min(0)>=0)&(margin>0)&neighbors,margin,-np.inf)


def order_by_edges(edge,margin):
    count = len(edge)
    if margin is None:
        return list(range(count))
    active = edge>=margin
    incoming = active.sum(0)
    result = []
    for _ in range(count):
        free = np.flatnonzero(incoming==0)
        if not len(free):
            raise RuntimeError("Cyclic dominance relation")
        j = int(free[0])
        result.append(j)
        incoming[j] = -1
        incoming -= active[j]
    return result


def run(args,device):
    bench,names,cases = train_lists(args,device) if args.split=="train" else val_lists(args,device)
    data = load_frozen(args,args.split,device)
    if data.names!=names:
        raise ValueError("Gallery order mismatch")
    full = intent(args,data,device)
    patch,basis = patch_bank(args,bench,names)
    dictionary = args.runs/args.dataset/"sr_lka_region_transport/train/dense/head.pt"
    ckpt = load_tensor(dictionary)
    if ckpt["basis"]!=basis:
        raise ValueError("DINO dictionary does not match the patch basis")
    visual = F.normalize(region_table(patch,ckpt["centers"].to(device)).flatten(1),dim=1)
    positions = {name:i for i,name in enumerate(names)}
    parts = clauses(args,bench)
    cat = [bench.queries[c["row"]].category for c in cases]
    cats = torch.tensor([sorted(set(cat)).index(x) for x in cat])
    directory = args.runs/"_checks/clause_dominance"/args.dataset/args.split
    cfg = dict(scope=scope_signature(bench),source=digest_file(Path(__file__)),basis=basis,
               dictionary=digest_file(dictionary),depth=args.depth,neighbors=4)
    if args.split=="val":
        lock = directory.parent/"train"/"summary.json"
        cfg["lock"] = digest_file(lock)
    with stage_directory(directory,cfg,args.clean,0):
        vectors = encode_parts(args,bench,cases,parts,full,directory)
        grid = {m:list(MARGINS) for m in MODES} if args.split=="train" else {
            m:[None,read_json(lock)["models"][m]["margin"]] for m in MODES}
        results = {m:[[] for _ in grid[m]] for m in MODES}
        for c,qs in tqdm(zip(cases,vectors,strict=True),total=len(cases),desc="检验逐条件偏序"):
            q = bench.queries[c["row"]]
            ix = [positions[n] for n in c["top"]]
            loc = visual[ix]
            sim = (loc @ loc.T).fill_diagonal_(-torch.inf)
            near = torch.zeros_like(sim,dtype=torch.bool).scatter_(1,sim.topk(4,dim=1).indices,True)
            near = (near|near.T).cpu().numpy()
            gallery = data.gallery[0][ix]
            scores = (F.normalize(qs.to(device).float(),dim=1) @ gallery.T).cpu().numpy()
            whole = (full[c["row"]:c["row"]+1] @ gallery.T).cpu().numpy()
            potentials = (edges(scores,near),edges(scores,True),edges(scores.mean(0,keepdims=True),near),edges(whole,near))
            for mode,graph in zip(MODES,potentials,strict=True):
                for j,margin in enumerate(grid[mode]):
                    results[mode][j].append(ranking(c,q,order_by_edges(graph,margin)))
        report = dict(n=len(cases),multi_clause=sum(len(parts[c["key"]])>1 for c in cases),models={})
        for mode,by_margin in results.items():
            values = torch.stack([primary(args.dataset,r) for r in by_margin],dim=1)
            def choose(mask):
                return int(torch.stack([values[mask&(cats==x)].mean(0) for x in cats.unique()]).mean(0).argmax())
            best = choose(torch.ones_like(cats,dtype=torch.bool)) if args.split=="train" else 1
            detail = dict(margin=grid[mode][best],metrics=summarize(args.dataset,by_margin[best])["metrics"],
                          delta=interval(values[:,best]-values[:,0],cats))
            if args.split=="train":
                folds = torch.randperm(len(cases),generator=torch.Generator().manual_seed(42))%3
                out = values[:,0].clone()
                for k in range(3):
                    out[folds==k] = values[folds==k,choose(folds!=k)]
                detail["oof"] = interval(out-values[:,0],cats)
            report["models"][mode] = detail
            write_json(directory/f"{mode}.json",by_margin[best])
        report["parent"] = summarize(args.dataset,results[MODES[0]][0])["metrics"]
        write_json(directory/"summary.json",report)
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
    args.depth = 64 if args.dataset=="fashioniq" else 16
    with distributed() as (_,world,device),torch.inference_mode():
        if world!=1:
            p.error("Use one GPU per dataset")
        run(args,device)
