"""Evaluate a trained region editor with one target vector and one vector per gallery image."""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F
from tqdm import tqdm

from data import load_split
from evaluate import write_results
from gallery_cache import shard_file, shards
from metrics import PROTOCOL, normalized_features, rank_query, scope_signature, summarize
from runtime import digest_file, distributed, read_json, stage_directory, synchronize, write_json
from sr_lka.experiments.plot_location_evidence import effects
from sr_lka.features import load_tensor
from sr_lka.platonic import region_transport as rt
from sr_lka.platonic import short_inference as short
from sr_lka.platonic.assignment_inference import verified_test_exports
from sr_lka.platonic.eval_patch_constraints import prepare_test_patches
from sr_lka.platonic.train_patch_constraints import patch_bank


@torch.inference_mode()
def run(args,rank,world,device):
    bench = load_split(args.data_root,args.dataset,args.split)
    root = args.runs/args.dataset/"sr_lka_region_transport"
    weight = root/"train"/args.mode
    checkpoint = weight/"head.pt"
    receipt = read_json(weight/"complete.json")
    config = read_json(weight/"config.json")
    if receipt["sha256"]!=digest_file(checkpoint) or config["model"]!=digest_file(Path(rt.__file__)):
        raise ValueError("The trained region head or its definition changed")
    ckpt = load_tensor(checkpoint)
    parent_run = args.runs/args.dataset/short.RUN
    original, manifest = short.package(args,parent_run,rank)
    spec = manifest["parent"]
    # Reuse the exact gallery image channels and the certified single detailed-prompt edit cache.
    # The native query logits, short prompt, and dual-readout scores do not enter the new embedding.
    formal,cfg,context,raw,_,_ = short.native(args,parent_run,original,spec,bench,rank,world,device)
    tokens,task,source = short.dual.terminal_evidence(args,bench,cfg,spec,rank,world,device)
    if ckpt["projection"]!=tokens.projection_sha256 or ckpt["mode"]!=args.mode:
        raise ValueError("Qwen token basis or visual intervention differs from training")
    if args.split=="test1":
        prepare_test_patches(args,bench,rank,world,device)
    names = list(bench.image_paths)
    patches,basis = patch_bank(args,bench,names)
    if basis!=ckpt["basis"]:
        raise ValueError("The DINO training basis differs")
    frame = ckpt["frame"]
    frame = dict(avg=frame["avg"].to(device),scale=frame["scale"].to(device),
                 ridge=tuple(v.to(device) for v in frame["ridge"]))
    image = F.normalize(raw[:,:2048].to(device),dim=1)
    regions = rt.region_table(patches,ckpt["centers"].to(device))
    shared,observed = rt.fields(image,regions,frame,args.mode)
    net = rt.Transport(tokens.early.size(1)).to(device).eval()
    net.load_state_dict(ckpt["network"])
    g = torch.cat([net.gallery(image[i],observed[i]).cpu() for i in torch.arange(len(image),device=device).split(512)])
    lookup = {n:i for i,n in enumerate(names)}
    refs = torch.tensor([lookup[q.reference] for q in bench.queries],device=device)
    tables = {cat:(normalized_features(g[[lookup[n] for n in pool]]),{n:i for i,n in enumerate(pool)})
              for cat,pool in bench.galleries.items()}
    dest = root/"eval"/args.mode/args.split/"all"
    batch = 64
    base = parent_run/"eval/short_readout"/args.split/"all"
    stamp = dict(dataset=args.dataset,split=args.split,scope=scope_signature(bench),protocol=PROTOCOL,
                 weights=receipt["sha256"],implementation=digest_file(Path(__file__)),tokens=source,
                 gallery_config=digest_file(formal/"config.json"),patch_basis=basis,rank_batch=batch)
    with stage_directory(dest,stamp,args.clean,rank):
        for a,b in tqdm(list(shards(len(refs),batch,rank,world)),desc="Rank region-edit embeddings",disable=rank!=0):
            path = shard_file(dest/"rankings",a,b,"json")
            if path.exists():
                continue
            ix = torch.arange(a,b,device=device)
            r = refs[ix]
            q = normalized_features(net.query(task[ix],image[r],shared[r],observed[r],*tokens.batch(ix)))
            selected = bench.queries[a:b]
            result = [None]*len(selected)
            for cat in dict.fromkeys(row.category for row in selected):
                active = [i for i,row in enumerate(selected) if row.category==cat]
                gallery,index = tables[cat]
                score = q[active] @ gallery.T
                for j,i in enumerate(active):
                    result[i] = rank_query(selected[i],bench.galleries[cat],score[j],index)
            write_json(path,result)
        synchronize()
        if rank==0:
            rows = [v for a,b in shards(len(refs),batch) for v in read_json(shard_file(dest/"rankings",a,b,"json"))]
            keys = [q.key for q in bench.queries]
            if [r["key"] for r in rows]!=keys:
                raise ValueError("Region retrieval did not cover the original complete split")
            result = dict(scope=stamp["scope"],queries=len(rows),fit=receipt)
            if args.split=="val":
                parent = [v for a,b in shards(len(refs),cfg["batch_size"])
                          for v in read_json(shard_file(base/"rankings",a,b,"json"))]
                if [r["key"] for r in parent]!=keys or read_json(base/"complete.json")["scope"]!=stamp["scope"]:
                    raise ValueError("Short-readout comparison uses another validation scope")
                result.update(metrics=summarize(args.dataset,rows)["metrics"],paired=effects(bench,rows,parent))
            else:
                write_results(bench,"sr_lka",rows,dest,dict(context,method_label="SR-LKA region transport"),None)
                result["submission_sha256"] = verified_test_exports(bench,dest,batch,result,rows)
            write_json(dest/"complete.json",result)
            print(args.dataset,args.mode,result,flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",required=True,choices=("fashioniq","cirr"))
    p.add_argument("--mode",default="dense",choices=("dense","shared"))
    p.add_argument("--split",default="val",choices=("val","test1"))
    p.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    p.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    p.add_argument("--model-path",type=Path,default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    p.add_argument("--dino-model",type=Path,default=Path("../DINO/dinov3-vitl16-pretrain-lvd1689m"))
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--clean",action="store_true")
    p.set_defaults(clean_queries=False)
    args=p.parse_args()
    if args.dataset!="cirr" and args.split=="test1":
        p.error("Blind test1 is available for CIRR.")
    with distributed() as setup:
        run(args,*setup)
