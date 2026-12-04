"""Use a second GPU to fill the tail of an existing native part-attention extraction."""
import argparse
import os
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional as F
from tqdm import tqdm

from data import load_split
from gallery_cache import shard_file, shards
from metrics import scope_signature
from runtime import digest_file, distributed, model_signature, read_json, save_tensor
from sr_lka.platonic import terminal_attention as attention
from sr_lka.platonic.dense_parts import directory, load_parts, summarize_field
from sr_lka.platonic.paired_patch_grid import load_grid


@torch.inference_mode()
def run(args,device):
    family = args.runs/args.dataset/"sr_lka_attention_binding"
    cache = family/"val_statistics" if args.split=="val" else family/f"fit-{args.fit}-held-{args.held}"/"cache"
    config = read_json(cache/"config.json")
    bench = load_split(args.data_root,args.dataset,args.split,show_progress=False)
    script = args.model_path/"scripts/qwen3_vl_embedding.py"
    if (config["scope"]!=scope_signature(bench) or config["wrapper"]!=digest_file(script)
            or config["reader"]!=digest_file(Path(attention.__file__)) or config["model"]!=model_signature(args.model_path)
            or config["dense"]!=digest_file(directory(args,args.split)/"complete.json")):
        raise ValueError("The companion GPU must reproduce the original extraction")
    lookup = {q.key:q for q in bench.queries}
    ordered = [lookup[k] for k in config["keys"]] if args.split=="train" else bench.queries
    spans = list(shards(len(ordered),config["batch"]))
    if all(shard_file(cache/"features",a,b,"pt").exists() for a,b in spans):
        return
    unique = list(dict.fromkeys(r.reference for r in ordered))
    index = {n:i for i,n in enumerate(unique)}
    _,foot,mass = load_parts(args,args.split,unique,device)
    names,q,_ = load_grid(args,args.split,{r.reference for r in bench.queries})
    source = {n:i for i,n in enumerate(names)}
    q = q[[source[n] for n in unique]]
    own = [summarize_field(F.normalize(x.to(device).float(),dim=-1).reshape(len(x),7,7,-1)) for x in q.split(128)]
    qfoot,qmass = [torch.cat([v[k] for v in own]).to(device) for k in ("footprint","mass")]
    cls = runpy.run_path(str(script))["Qwen3VLEmbedder"]
    wrapper = cls(str(args.model_path),dtype=torch.bfloat16,attn_implementation="sdpa",local_files_only=True)
    def encode(a,b):
        rows = ordered[a:b]
        ids = [index[q.reference] for q in rows]
        areas = dict(aligned=(foot[ids],mass[ids]),qwen=(qfoot[ids],qmass[ids]))
        stats = attention.extract(wrapper,[bench.image_paths[q.reference] for q in rows],[q.caption for q in rows],areas)
        return dict(keys=[q.key for q in rows],stats=stats)
    a,b = spans[0]
    original = torch.load(shard_file(cache/"features",a,b,"pt"),map_location="cpu",weights_only=True)
    replay = encode(a,b)
    if replay["keys"]!=original["keys"]:
        raise ValueError("The companion reader selected different query IDs")
    for k in replay["stats"]:
        torch.testing.assert_close(replay["stats"][k],original["stats"][k],atol=0.,rtol=0.)
    written = 0
    with TemporaryDirectory(dir=cache,prefix=".worker-") as work:
        temp = Path(work)/"batch.pt"
        for a,b in tqdm(reversed(spans),total=len(spans),desc=f"Fill {args.dataset} {args.split} from the tail"):
            path = shard_file(cache/"features",a,b,"pt")
            if path.exists():
                continue
            save_tensor(temp,encode(a,b))
            try:
                os.link(temp,path)
                written += 1
            except FileExistsError:
                pass  # The original reader completed the same complete, atomically published batch.
            temp.unlink()
    print(f"{args.dataset} {args.split}: exact first-shard replay; {written} companion batches",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",required=True,choices=("fashioniq","cirr"))
    p.add_argument("--split",required=True,choices=("train","val"))
    p.add_argument("--fit",type=int,default=0)
    p.add_argument("--held",type=int,default=256)
    p.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    p.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    p.add_argument("--model-path",type=Path,default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    p.set_defaults(pixels=448)
    args=p.parse_args()
    with distributed() as (_,world,device):
        if world!=1:
            p.error("Select one companion GPU")
        run(args,device)
