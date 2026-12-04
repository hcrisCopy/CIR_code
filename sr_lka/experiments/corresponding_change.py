"""Measure changes of corresponding parts in one trained retrieval space."""
import argparse
from collections import defaultdict
from pathlib import Path
import runpy

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm

from runtime import digest_file, distributed, model_signature, read_json, save_tensor, stage_directory, write_json
from sr_lka.experiments.candidate_response import encode
from sr_lka.experiments.target_description import load_image, partition
from sr_lka.experiments.transported_views import hit
from sr_lka.platonic.paired_patch_grid import directory
from sr_lka.platonic.train_moment_rotation import prepare


def tangent(base, vector):
    return vector - (base * vector).sum(-1, keepdim=True) * base


def parallel(source, dest, vector):
    # Parallel transport on the unit sphere along the shortest geodesic.
    denominator = 1 + (source * dest).sum(-1, keepdim=True)
    if denominator.min() < 1e-5:
        raise ValueError("Antipodal image embeddings have no unique shortest path")
    return vector - (vector * dest).sum(-1, keepdim=True) / denominator * (source + dest)


def coupling(q, d, src, ids):
    logs = []
    for grid in (q, d):
        candidate = F.normalize(grid[ids].float(), dim=-1)
        reference = F.normalize(grid[src].float(), dim=-1)
        logs.append(candidate @ reference.T)
    log_mass = (torch.stack(logs).mean(0) / .07).double()
    for _ in range(80):
        log_mass -= log_mass.logsumexp(2, keepdim=True)
        log_mass -= log_mass.logsumexp(1, keepdim=True)
    mass = log_mass.exp().float()
    if (mass.sum(2)-1).abs().max() > .015 or (mass.sum(1)-1).abs().max() > .015:
        raise ValueError("Patch correspondence failed its marginal check")
    return mass


def region_weights(mass, target_labels, source_labels):
    target = F.one_hot(target_labels.flatten(1), 4).float()
    source = F.one_hot(source_labels.flatten(), 4).float()
    weights = target.transpose(1, 2) @ mass @ source
    return weights / weights.sum(2, keepdim=True)


def apply_change(parent, query, g, changes, direction):
    selected = (changes * direction[:, None]).sum(2).abs().argmax(1)
    v = changes[torch.arange(len(g), device=g.device), selected]
    angle = v.norm(dim=1, keepdim=True)
    endpoint = g * angle.cos() + v * torch.sinc(angle/torch.pi)
    image, rest = parent.split((g.size(1), parent.size(1)-g.size(1)), dim=1)
    moved = torch.cat((endpoint * image.norm(dim=1, keepdim=True), rest), dim=1)
    if (moved.norm(dim=1)-1).abs().max() > 2e-5:
        raise ValueError("Part intervention changed the gallery norm")
    return (moved @ query).argsort(descending=True, stable=True).tolist()


def summary(rows, arms):
    groups = defaultdict(list)
    for r in rows:
        if all(r["metrics"].get(a) is not None for a in arms):
            groups[r["category"]].append([r["metrics"][a] for a in arms])
    if not groups:
        return dict(n=0)
    arrays = [torch.tensor(v, dtype=torch.float32) for v in groups.values()]
    avg = 100 * torch.stack([x.mean(0) for x in arrays]).mean(0)
    rng = torch.Generator().manual_seed(42)
    draws = 100 * torch.stack([x[torch.randint(len(x), (3000, len(x)), generator=rng), :, 0].mean(1)
                               for x in arrays]).mean(0)
    index = arms.index("aligned")
    contrasts = {}
    for j, arm in enumerate(arms):
        if j != index:
            interval = torch.quantile(draws[:, index]-draws[:, j], torch.tensor([.025, .975]))
            contrasts[arm] = dict(pp=float(avg[index, 0]-avg[j, 0]), ci95=interval.tolist())
    return dict(n=sum(map(len, arrays)), per_category={k:len(v) for k,v in groups.items()},
                metrics=dict(zip(arms, avg.tolist(), strict=True)), aligned_minus=contrasts)


def run(args, device):
    data, task, q, d, _ = prepare(args, device)
    folder = args.runs/args.dataset
    plan = folder/"sr_lka_transported_views/held-64-top64/plan.json"
    cases = read_json(plan)
    if len(cases) != 64 or any(len(c["names"]) != 64 for c in cases):
        raise ValueError("Expected 64 independent reference images and fixed natural shortlists")
    names = {n:i for i,n in enumerate(data.names)}
    root = folder/"sr_lka_corresponding_change/held-64"
    script = args.model_path/"scripts/qwen3_vl_embedding.py"
    geometry = root/"geometry"
    cfg = dict(plan=digest_file(plan), grids=[digest_file(directory(args,s)/"complete.json")
               for s in ("train","train-gallery")], model=model_signature(args.model_path), wrapper=digest_file(script),
               partition=digest_file(Path(__file__).with_name("target_description.py")),
               occlusion=digest_file(Path(__file__).with_name("candidate_response.py")), batch=args.batch)
    if args.stage == "prepare":
        with stage_directory(geometry,cfg,args.clean,0):
            ids = sorted({names[n] for c in cases for n in [c["ref"], *c["names"]]})
            labels_path = geometry/"labels.pt"
            if not labels_path.is_file():
                labels = np.stack([partition(q[i],d[i]) for i in tqdm(ids,desc="Resolve corresponding part masks")])
                save_tensor(labels_path, dict(ids=ids, labels=torch.from_numpy(labels).byte()))
            labels = torch.load(labels_path, weights_only=True)
            lookup = dict(zip(labels["ids"], labels["labels"], strict=True))
            model = None
            parity = []
            for c in tqdm(cases,desc="Measure source part responses"):
                src = names[c["ref"]]
                path = geometry/"sources"/f"{src:06d}.pt"
                if not path.is_file():
                    if model is None:
                        cls = runpy.run_path(str(script))["Qwen3VLEmbedder"]
                        model = cls(str(args.model_path),dtype=torch.bfloat16,attn_implementation="sdpa",local_files_only=True)
                    original = load_image(data.bench.image_paths[c["ref"]])
                    v = encode(model,original,lookup[src].numpy(),args.batch)
                    similarity = float(v[0] @ data.gallery[0][src])
                    if similarity < .995:
                        raise ValueError(f"Reference failed native gallery parity: {c['ref']} {similarity}")
                    save_tensor(path,dict(name=c["ref"],v=v.half().cpu(),parity=similarity))
                saved = torch.load(path,weights_only=True)
                if saved["name"] != c["ref"]:
                    raise ValueError("Reference image cache IDs changed")
                parity.append(saved["parity"])
            write_json(geometry/"complete.json", dict(images=len(ids), references=len(cases), min_parity=min(parity)))
        return
    if read_json(geometry/"config.json") != cfg:
        raise ValueError("Reference and candidate measurements use different geometry")
    response = folder/"sr_lka_candidate_response"
    fold_path = args.runs/"_checks/platonic_dual_readout"/args.dataset/"native_fold.pt"
    spec = dict(geometry=digest_file(geometry/"complete.json"), labels=digest_file(geometry/"labels.pt"),
                candidate=digest_file(response/"first-64/complete.json"),fold=digest_file(fold_path),
                cfg=cfg,code=digest_file(Path(__file__)))
    with stage_directory(root/"retrieval",spec,args.clean,0):
        fold = torch.load(fold_path,weights_only=True,map_location=device)
        gallery = F.normalize(fold["gallery"],dim=1)
        queries = F.normalize(fold["query"],dim=1)
        held = {v:i for i,v in enumerate(fold["held"].tolist())}
        keys = {row.key:i for i,row in enumerate(data.bench.queries)}
        siblings = defaultdict(list)
        for i in held:
            siblings[data.bench.queries[i].reference].append(i)
        labels = torch.load(geometry/"labels.pt",weights_only=True)
        label_order = {x:i for i,x in enumerate(labels["ids"])}
        grids = labels["labels"].to(device=device,dtype=torch.long)
        saved_vectors = {}
        rows = []
        for case in tqdm(cases,desc="Compare evidence changes on matched parts"):
            row = keys[case["key"]]
            src = names[case["ref"]]
            ids = [names[n] for n in case["names"]]
            p = gallery[ids]
            query = queries[held[row]]
            parent_scores = p @ query
            if (parent_scores[1:]-parent_scores[:-1]).max() > 2e-6:
                raise ValueError("Frozen head no longer reproduces the natural shortlist order")
            for name,i in zip(case["names"],ids,strict=True):
                if i not in saved_vectors:
                    record = torch.load(response/"images/vectors"/f"{i:06d}.pt",weights_only=True,map_location=device)
                    if name != record["name"] or record["parity"] < .995:
                        raise ValueError("Candidate does not match the measured gallery")
                    saved_vectors[i] = F.normalize(record["v"][:5].float(),dim=1)
            vectors = torch.stack([saved_vectors[i] for i in ids])
            g = F.normalize(p[:,:task.size(1)],dim=1)
            absolute = tangent(g[:,None], vectors[:,:1]-vectors[:,1:])
            record = torch.load(geometry/"sources"/f"{src:06d}.pt",weights_only=True,map_location=device)
            rv = F.normalize(record["v"][:5].float(),dim=1)
            r = data.gallery[0][src]
            source = tangent(r,rv[:1]-rv[1:])
            mass = coupling(q,d,src,ids)
            target_labels = grids[[label_order[i] for i in ids]]
            source_labels = grids[label_order[src]]
            direction = parallel(r,g,tangent(r,task[row]))
            orders = dict(parent=list(range(len(ids))),absolute=apply_change(p,query,g,absolute,direction))
            for arm, sl in (("aligned",source_labels),("shifted",source_labels.roll((3,3),(0,1)))):
                weights = region_weights(mass,target_labels,sl)
                field = absolute - parallel(r,g[:,None],weights @ source)
                orders[arm] = apply_change(p,query,g,field,direction)
                if arm == "aligned":
                    others = [v for v in siblings[case["ref"]] if data.bench.queries[v].caption.strip().casefold()
                              != case["caption"].strip().casefold()]
                    if others:
                        alt = parallel(r,g,tangent(r,task[min(others)]))
                        orders["swapped"] = apply_change(p,query,g,field,alt)
            rows.append(dict(key=case["key"],category=case["category"],orders=orders,
                             metrics={a:hit(case,o,args.dataset) for a,o in orders.items()}))
        report = dict(main=summary(rows,["parent","absolute","shifted","aligned"]),
                      swap=summary(rows,["parent","swapped","aligned"]))
        write_json(root/"retrieval/rows.json",rows)
        write_json(root/"retrieval/complete.json",report)
        print(args.dataset,report,flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=("fashioniq","cirr"),required=True)
    p.add_argument("--stage",choices=("prepare","eval"),required=True)
    p.add_argument("--batch",type=int,default=5)
    p.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    p.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    p.add_argument("--model-path",type=Path,default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    p.add_argument("--clean",action="store_true")
    p.set_defaults(split="train")
    args = p.parse_args()
    with distributed() as (_,world,device), torch.inference_mode():
        if world != 1 or args.batch < 1:
            p.error("Use one GPU and a positive batch size")
        run(args,device)
