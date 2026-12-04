"""Resume the identical native candidate measurements across independent GPUs."""
import argparse
from pathlib import Path
import runpy
import time

import torch
from tqdm import tqdm

from runtime import digest_file, distributed, model_signature, read_json, save_tensor, stage_directory
from sr_lka.experiments import candidate_response
from sr_lka.experiments.target_description import load_image, partition
from sr_lka.platonic.paired_patch_grid import directory
from sr_lka.platonic.train_moment_rotation import prepare


def run(args,rank,world,device):
    data,_,q,d,_ = prepare(args,device)
    folder = args.runs/args.dataset
    plan = folder/"sr_lka_transported_views/held-64-top64/plan.json"
    cases = read_json(plan)
    if len(cases)!=64 or any(len(c["names"])!=64 for c in cases):
        raise ValueError("Expected the held-64 natural gallery experiment")
    names = sorted({name for case in cases for name in case["names"]})
    ids = {n:i for i,n in enumerate(data.names)}
    script = args.model_path/"scripts/qwen3_vl_embedding.py"
    source = Path(candidate_response.__file__)
    cfg = dict(source=digest_file(source),partition=digest_file(source.with_name("target_description.py")),
               model=model_signature(args.model_path),script=digest_file(script),plan=digest_file(plan),batch=args.batch,
               grids=[digest_file(directory(args,s)/"complete.json") for s in ("train","train-gallery")])
    dest = folder/"sr_lka_candidate_response/images"
    if read_json(dest/"config.json") != cfg:
        raise ValueError("The requested run differs from the original single-GPU cache")
    with stage_directory(dest,cfg,False,rank):
        wrapper = None
        for name in tqdm(names[rank::world],desc=f"Complete candidate cache on rank {rank}",position=rank):
            i = ids[name]
            path = dest/"vectors"/f"{i:06d}.pt"
            if path.is_file():
                continue
            if wrapper is None:
                cls = runpy.run_path(str(script))["Qwen3VLEmbedder"]
                wrapper = cls(str(args.model_path),dtype=torch.bfloat16,attn_implementation="sdpa",local_files_only=True)
            labels = partition(q[i],d[i])
            start = time.monotonic()
            vec = candidate_response.encode(wrapper,load_image(data.bench.image_paths[name]),labels,args.batch)
            parity = float(vec[0]@data.gallery[0][i])
            if parity < .995:
                raise ValueError(f"Original candidate {name} does not reproduce the native gallery: {parity}")
            save_tensor(path,dict(name=name,v=vec.half().cpu(),parity=parity,seconds=time.monotonic()-start))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=("fashioniq","cirr"),required=True)
    p.add_argument("--batch",type=int,default=5)
    p.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    p.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    p.add_argument("--model-path",type=Path,default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    p.set_defaults(split="train")
    args = p.parse_args()
    with distributed() as (rank,world,device),torch.inference_mode():
        run(args,rank,world,device)
