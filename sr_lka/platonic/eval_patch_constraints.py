"""Evaluate locked training-split patch predictors against the exact short-readout ranking."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm

from data import load_split
from evaluate import write_results
from gallery_cache import shard_file, shards
from metrics import PROTOCOL, normalized_features, rank_query, scope_signature, summarize
from runtime import digest_file, distributed, inputs_signature, model_signature, read_json, stage_directory, synchronize, write_json
from sr_lka.experiments.plot_location_evidence import effects
from sr_lka.features import load_tensor
from sr_lka.platonic import patch_constraints as pc
from sr_lka.platonic import short_inference as parent
from sr_lka.platonic.assignment_inference import verified_test_exports
from sr_lka.platonic.train_patch_constraints import MODES, patch_bank


def prepare_test_patches(args, bench, rank, world, device):
    from transformers import AutoImageProcessor, AutoModel
    from sr_lka.platonic import native_patches as native

    root = args.runs / "_checks/platonic_native_patches" / args.dataset
    cfg = read_json(root/"train/config.json")
    basis = load_tensor(root/"basis/projection.pt")
    sha = digest_file(root/"basis/projection.pt")
    if cfg["model"] != model_signature(args.dino_model) or cfg["basis_sha256"] != sha:
        raise ValueError("Blind extraction requires the certified training PCA basis and DINO checkpoint")
    if (root/"test1/complete.json").is_file():
        return
    processor = AutoImageProcessor.from_pretrained(args.dino_model, local_files_only=True, use_fast=True)
    model = AutoModel.from_pretrained(args.dino_model, local_files_only=True, dtype=torch.float32,
                                      attn_implementation="sdpa").to(device).eval()
    opts = SimpleNamespace(workers=args.workers, batch_size=cfg["batch_size"], width=cfg["width"], clean=False)
    config = dict(cfg, inputs=inputs_signature(args,bench))
    projection = (basis["center"].to(device),basis["axes"].to(device),sha)
    native.cache_split(opts,bench,list(bench.image_paths),processor,model,projection,root/"test1",config,rank,world,device)


def to_device(model, device):
    return {k: tuple(v.to(device) for v in values) for k, values in model.items()}


def features(args, bench, device, rank, world):
    run = args.runs / args.dataset / parent.RUN
    weights, m = parent.package(args, run, rank)
    spec = m["parent"]
    formal, cfg, ctx, ng, cache, identity = parent.native(args, run, weights, spec, bench, rank, world, device)
    tokens, task, certificate = parent.dual.terminal_evidence(args, bench, cfg, spec, rank, world, device)
    images = F.normalize(ng[:, :2048].to(device), dim=1)
    visual = parent.dino(args, bench, images, spec["dino"], rank, world, device)
    order = {n:i for i,n in enumerate(bench.image_paths)}
    refs = torch.tensor([order[q.reference] for q in bench.queries], device=device)
    data = SimpleNamespace(gallery=(images, visual), refs=refs)
    tq, tg = parent.dual_readout.task_vectors(weights, data, task, tokens, torch.arange(len(refs), device=device),
                                              torch.arange(spec["train_rows"]), "full_fit")
    if all(v==0 for v in spec["task_scales"].values()):
        tg = ng[:, :2048]
    short, short_hash = parent.short_queries(args, run, m, bench, rank, world)
    tq = tq.cpu()
    norm = np.asarray([np.linalg.norm(q) for q in tq.numpy()], dtype=np.float32)[:,None]
    delta = (short-task.cpu()).numpy()/norm
    stamp = dict(native=identity, task=certificate, short=short_hash, manifest=digest_file(weights/"manifest.json"))
    return SimpleNamespace(images=images, refs=refs, task=task, tq=tq, tg=tg.cpu(), ng=ng, delta=delta,
                           w=spec["task_weight"], alpha=m["short_fraction"], cache=cache, stamp=stamp,
                           batch=cfg["batch_size"], ctx=ctx, run=run)


def score_groups(f, bench, rank, world):
    pos = {n:i for i,n in enumerate(bench.image_paths)}
    tables = {}
    for cat, names in bench.galleries.items():
        ix = [pos[n] for n in names]
        tables[cat] = normalized_features(f.ng[ix]),normalized_features(f.tg[ix]),ix,{n:i for i,n in enumerate(names)}
    for a,b in tqdm(list(shards(len(bench.queries), f.batch, rank, world)), desc="Rank the original galleries", disable=rank!=0):
        queries = bench.queries[a:b]
        part = load_tensor(shard_file(f.cache, a,b,"pt"))
        if part["ids"] != [q.key for q in queries]:
            raise ValueError("Native query order changed")
        nq, qt = normalized_features(part["features"]), normalized_features(f.tq[a:b])
        groups = []
        for cat in dict.fromkeys(q.category for q in queries):
            ix = [i for i,q in enumerate(queries) if q.category==cat]
            n,t,cols,index = tables[cat]
            left,right = nq[ix]@n.T,qt[ix]@t.T
            s = left if f.w==0 else right if f.w==1 else np.float32(1-f.w)*left + np.float32(f.w)*right
            if f.w*f.alpha:
                s += np.float32(f.w*f.alpha)*(f.delta[a:b][ix]@t[:,:2048].T)
            groups.append((cat,ix,cols,index,s))
        yield a,b,queries,groups


def run(args, rank, world, device):
    bench = load_split(args.data_root, args.dataset, args.split)
    training = args.runs / args.dataset / "sr_lka_patch_constraints/train/sr_lka"
    f = features(args,bench,device,rank,world)
    cfg = read_json(training/"config.json")
    if cfg["implementation"] != digest_file(Path(pc.__file__)) or cfg["inputs"][-1] != f.stamp["manifest"]:
        raise ValueError("Patch model or the original short scorer changed")
    if args.split == "test1":
        modes = ("dense",)
    else:
        modes = MODES
    z, predicted, steps = {}, {}, {}
    if args.split == "test1":
        prepare_test_patches(args,bench,rank,world,device)
    patches,basis = patch_bank(args,bench,list(bench.image_paths))
    hist, centers = None,None
    for name in modes:
        ckpt = load_tensor(training/f"{name}.pt")
        if ckpt["basis"] != basis or ckpt["mode"] != name:
            raise ValueError("Training patch basis or model mode differs")
        if hist is None:
            centers = ckpt["centers"]
            hist = pc.histograms(patches, centers.to(device))
        elif not torch.equal(centers,ckpt["centers"]):
            raise ValueError("Ablations must use the same visual words")
        model = to_device(ckpt["model"],device)
        z[name] = pc.coordinates(f.images,hist,model,name)
        x = pc.design(f.task,f.images,f.refs,z[name])
        predicted[name] = pc.linear(x,model["predictor"])
        steps[name] = ckpt["step"]
    dest = training.parents[1]/"eval"/args.split/"all"
    stamp = dict(parent=f.stamp, scope=scope_signature(bench), protocol=PROTOCOL, source=digest_file(Path(__file__)),
                 weights={n:digest_file(training/f"{n}.pt") for n in modes})
    archived = f.run/"eval/short_readout"/args.split/"all"
    if read_json(archived/"complete.json")["scope"] != stamp["scope"]:
        raise ValueError("Archived parent rankings belong to another benchmark")
    with stage_directory(dest,stamp,args.clean,rank):
        for a,b,queries,groups in score_groups(f,bench,rank,world):
            path = shard_file(dest/"comparisons",a,b,"json")
            if path.exists():
                continue
            rows = {n:[None]*len(queries) for n in ("parent",*modes)}
            for cat,ix,cols,index,s in groups:
                names = bench.galleries[cat]
                base = torch.from_numpy(s).to(device)
                legal = torch.ones_like(base,dtype=torch.bool)
                legal[torch.arange(len(ix)),[index[queries[i].reference] for i in ix]] = False
                for j,i in enumerate(ix):
                    rows["parent"][i] = rank_query(queries[i],names,s[j],index)
                for name in modes:
                    update,_ = pc.direction(base,legal,z[name][cols],predicted[name][[a+i for i in ix]])
                    scores = (base + steps[name]*update).cpu().numpy()
                    for j,i in enumerate(ix):
                        rows[name][i] = rank_query(queries[i],names,scores[j],index)
            if rows["parent"] != read_json(shard_file(archived/"rankings",a,b,"json")):
                raise ValueError(f"Parent parity failed at rows {a}:{b}")
            write_json(path,rows)
        synchronize()
        if rank==0:
            records = {n:[] for n in ("parent",*modes)}
            for a,b in shards(len(bench.queries),f.batch):
                block = read_json(shard_file(dest/"comparisons",a,b,"json"))
                for n in records:
                    if [v["key"] for v in block[n]] != [q.key for q in bench.queries[a:b]]:
                        raise ValueError("Incomplete patch ranking shard")
                    records[n].extend(block[n])
            result = dict(scope=stamp["scope"],queries=len(bench.queries),parent_parity=True,steps=steps)
            if args.split=="val":
                result["metrics"] = {n:summarize(args.dataset,r)["metrics"] for n,r in records.items()}
                result["paired"] = {n:effects(bench,records[n],records["parent"]) for n in modes}
            else:
                write_results(bench,"sr_lka",records["dense"],dest,dict(f.ctx,method_label="SR-LKA patch constraints"),None)
                result["submission_sha256"] = verified_test_exports(bench,dest,f.batch,result,records["dense"])
            write_json(dest/"complete.json",result)
            print(args.dataset,result,flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",required=True,choices=("fashioniq","cirr"))
    p.add_argument("--split",default="val",choices=("val","test1"))
    p.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    p.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    p.add_argument("--model-path",type=Path,default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    p.add_argument("--dino-model",type=Path,default=Path("../DINO/dinov3-vitl16-pretrain-lvd1689m"))
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--clean",action="store_true")
    p.set_defaults(clean_queries=False)
    args = p.parse_args()
    if args.split=="test1" and args.dataset!="cirr":
        p.error("Blind test1 is available for CIRR.")
    with distributed() as setup, torch.inference_mode():
        run(args,*setup)
