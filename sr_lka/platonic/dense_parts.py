"""Compress full-channel DINO fields into local parts while retaining their soft footprints."""
import argparse
from functools import partial
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel

from data import load_split
from gallery_cache import shard_file, shards
from runtime import digest_file, distributed, inputs_signature, model_signature, read_json, save_tensor, stage_directory, synchronize, write_json
from sr_lka.experiments.target_description import load_image
from sr_lka.features import image_names
from sr_lka.platonic.dense_cache import patch_grid


def directory(args,split):
    return args.runs/args.dataset/"sr_lka_dense_parts"/f"pixels-{args.pixels}"/split


def summarize_field(field):
    n,h,w,_=field.shape
    if h!=w or h%7:
        raise ValueError("The native field cannot align with the Qwen grid")
    x=field.flatten(1,2)
    axis=(torch.arange(h,device=x.device)+.5)/h
    coords=torch.stack(torch.meshgrid(axis,axis,indexing="ij"),dim=-1).flatten(0,1)
    centers=(torch.arange(3,device=x.device)+.5)/3
    seeds=torch.stack(torch.meshgrid(centers,centers,indexing="ij"),dim=-1).flatten(0,1)
    # Soft k-means in all 1024 native channels; fixed spatial anchors keep disconnected
    # instances from merging solely because they share an appearance.
    locality=-(torch.cdist(coords,seeds).square()/(2*(1/3)**2))
    mu=F.normalize(F.adaptive_avg_pool2d(field.permute(0,3,1,2),(3,3)).flatten(2).transpose(1,2),dim=-1)
    for _ in range(4):
        assignment=(x@mu.transpose(1,2)/.07+locality).softmax(2)
        prob=assignment.transpose(1,2)
        weight=prob/prob.sum(2,keepdim=True)
        mu=F.normalize(weight@x,dim=-1)
    footprint=F.avg_pool2d(weight.reshape(n,9,h,w),h//7).flatten(2)*(h//7)**2
    mass=prob.mean(2)
    if (footprint.sum(2)-1).abs().max()>1e-4 or (mass.sum(1)-1).abs().max()>1e-4:
        raise ValueError("Part mass was lost during pooling")
    return dict(keys=mu.half().cpu(),footprint=footprint.half().cpu(),mass=mass.cpu())


def collate(paths,proc):
    return proc(images=[load_image(path) for path in paths],return_tensors="pt").pixel_values


def run(args,rank,world,device):
    sig=model_signature(args.dino_model)
    proc=AutoImageProcessor.from_pretrained(args.dino_model,local_files_only=True,use_fast=True,
                                           size=dict(height=args.pixels,width=args.pixels))
    if getattr(proc,"do_center_crop",False):
        raise ValueError("Dense visual correspondence needs an uncropped image")
    model=AutoModel.from_pretrained(args.dino_model,local_files_only=True,dtype=torch.float32,
                                    attn_implementation="sdpa").eval().to(device)
    for split in args.split:
        bench=load_split(args.data_root,args.dataset,split,show_progress=False)
        names=image_names(bench.queries) if split=="train" else list(bench.image_paths)
        cfg=dict(dataset=args.dataset,split=split,pixels=args.pixels,batch=args.batch,
                 source=digest_file(Path(__file__)),model=sig,inputs=inputs_signature(args,bench),names=names)
        dest=directory(args,split)
        with stage_directory(dest,cfg,args.clean,rank):
            spans=[(a,b) for a,b in shards(len(names),args.batch,rank,world) if not shard_file(dest/"parts",a,b,"pt").exists()]
            loader=DataLoader([bench.image_paths[n] for n in names],batch_sampler=[range(a,b) for a,b in spans],
                              num_workers=args.workers,pin_memory=True,collate_fn=partial(collate,proc=proc))
            for (a,b),pixels in tqdm(zip(spans,loader,strict=True),total=len(spans),desc=f"DINO parts {split}",disable=rank!=0):
                if pixels.shape[-2:]!=(args.pixels,args.pixels):
                    raise ValueError("Unexpected processor resolution")
                fields=patch_grid(model,pixels,device)
                save_tensor(shard_file(dest/"parts",a,b,"pt"),dict(names=names[a:b],**summarize_field(fields)))
            synchronize()
            if rank==0:
                hashes={}
                for a,b in shards(len(names),args.batch):
                    path=shard_file(dest/"parts",a,b,"pt")
                    part=torch.load(path,map_location="cpu",weights_only=True)
                    if part["names"]!=names[a:b] or part["keys"].shape!=(b-a,9,1024):
                        raise ValueError("Incomplete dense gallery shard")
                    hashes[path.name]=digest_file(path)
                write_json(dest/"complete.json",dict(images=len(names),shards=hashes))


def load_parts(args,split,names,device):
    dest=directory(args,split)
    config=read_json(dest/"config.json")
    report=read_json(dest/"complete.json")
    ordered=config["names"]
    if config["pixels"]!=args.pixels or report["images"]!=len(ordered):
        raise ValueError("Wrong dense collection")
    fields=[]
    for a,b in shards(len(ordered),config["batch"]):
        path=shard_file(dest/"parts",a,b,"pt")
        if digest_file(path)!=report["shards"][path.name]:
            raise ValueError("Dense gallery shard changed")
        fields.append(torch.load(path,weights_only=True,map_location="cpu"))
    index={name:i for i,name in enumerate(ordered)}
    ids=[index[n] for n in names]
    return tuple(torch.cat([r[k] for r in fields])[ids].to(device) for k in ("keys","footprint","mass"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=("fashioniq","cirr"),required=True)
    p.add_argument("--split",nargs="+",choices=("train","val"),default=["train","val"])
    p.add_argument("--pixels",type=int,choices=(224,448),default=448)
    p.add_argument("--batch",type=int,default=16)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--dino-model",type=Path,default=Path("../DINO/dinov3-vitl16-pretrain-lvd1689m"))
    p.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    p.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    p.add_argument("--clean",action="store_true")
    args=p.parse_args()
    with distributed() as (rank,world,device),torch.inference_mode():
        if args.batch<1 or args.workers<0:
            p.error("Invalid loader settings")
        run(args,rank,world,device)
