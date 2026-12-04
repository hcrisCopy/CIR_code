"""Check what pooling and sketching discard in the blind part-correspondence experiment."""
import argparse
from pathlib import Path

import torch
from torch.nn import functional as F
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel

from data import load_split
from runtime import digest_file, distributed, model_signature, read_json, stage_directory, write_json
from sr_lka.experiments.candidate_witness import plan,root
from sr_lka.experiments.target_description import load_image
from sr_lka.experiments.witness_transport import coupling, describe, transport
from sr_lka.platonic.dense_cache import patch_grid
from sr_lka.platonic.paired_patch_grid import projection


def inside(box,grid,device):
    bounds=torch.tensor(box,device=device)/100
    x=torch.arange(grid,device=device)/grid
    overlap=(torch.minimum(x[:,None]+1/grid,bounds[2:])-torch.maximum(x[:,None],bounds[:2])).clamp_min(0)*grid
    return (overlap[:,1,None]*overlap[:,0]).flatten()


def measure(p,src,dst,side):
    mass=inside(src,side,p.device) @ p
    mass=mass/mass.sum()
    line=(torch.arange(side,device=p.device)+.5)/side
    y,x=torch.meshgrid(line,line,indexing="ij")
    position=mass@torch.stack((x.flatten(),y.flatten()),dim=1)
    box=torch.tensor(dst,device=p.device)/100
    return dict(distance=float((position-(box[:2]+box[2:])/2).norm()),
                in_box=float(mass @ inside(dst,side,p.device)),xy=position.tolist())


def run(args,device):
    bench=load_split(args.data_root,args.dataset,"train",show_progress=False)
    cases=plan(args)
    path=root(args)/"blind_review.json"
    reviews=read_json(path)
    dest=root(args)/"native_resolution"
    cfg=dict(model=model_signature(args.dino_model),review=digest_file(path),cases=cases,source=digest_file(Path(__file__)))
    with stage_directory(dest,cfg,args.clean,0):
        proc=AutoImageProcessor.from_pretrained(args.dino_model,local_files_only=True,use_fast=True)
        if getattr(proc,"do_center_crop",False):
            raise ValueError("Bounding boxes require an uncropped view")
        model=AutoModel.from_pretrained(args.dino_model,local_files_only=True,dtype=torch.float32,
                                        attn_implementation="sdpa").eval().to(device)
        rng=torch.Generator().manual_seed(42)
        projection(2048,rng,device)  # The paired-grid cache draws its Qwen sketch before its DINO sketch.
        frame=projection(1024,rng,device)
        records=[]
        for i,(c,r) in enumerate(tqdm(zip(cases,reviews,strict=True),total=len(cases),desc="Compare dense DINO resolutions")):
            if r["id"]!=i+1:
                raise ValueError("Review order changed")
            if r["a"] is None and r["b"] is None:
                continue
            file=dest/"rows"/f"{i+1:03d}.json"
            if not file.is_file():
                images=[load_image(bench.image_paths[n]) for n in c["pair"]]
                result={}
                for pixels in (224,448):
                    batch=proc(images=images,size=dict(height=pixels,width=pixels),return_tensors="pt").pixel_values
                    field=patch_grid(model,batch,device)
                    fields={"native":field.flatten(1,2)}
                    if pixels==224:
                        pooled=F.avg_pool2d(field.permute(0,3,1,2),2).flatten(2).transpose(1,2)
                        fields.update(pooled=pooled,sketch=pooled@frame)
                    for variant,grids in fields.items():
                        side=int(grids.size(1)**.5)
                        a,b=grids
                        p=coupling(transport(a,b))
                        result[f"{pixels}_{variant}"]=[measure(p,r["a"],r["b"],side),measure(p.T,r["b"],r["a"],side)]
                write_json(file,dict(key=c["key"],metrics=result))
            rec=read_json(file)
            if rec["key"]!=c["key"]:
                raise ValueError("Cached query changed")
            records.append(rec)
        per={}
        for arm in records[0]["metrics"]:
            per[arm]={k:torch.tensor([sum(v[k] for v in r["metrics"][arm])/2 for r in records])
                      for k in ("distance","in_box")}
        result={arm:{k:describe(x.tolist()) for k,x in m.items()} for arm,m in per.items()}
        for after,before in (("224_pooled","224_sketch"),("224_native","224_pooled"),("448_native","224_native")):
            result[after+"_minus_"+before]={k:describe((per[after][k]-per[before][k]).tolist()) for k in per[after]}
        write_json(dest/"complete.json",result)
        print(args.dataset,result,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=("fashioniq","cirr"),required=True)
    p.add_argument("--samples",type=int,default=24)
    p.add_argument("--dino-model",type=Path,default=Path("../DINO/dinov3-vitl16-pretrain-lvd1689m"))
    p.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    p.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    p.add_argument("--clean",action="store_true")
    args=p.parse_args()
    with distributed() as (_,world,device),torch.inference_mode():
        if world!=1:
            p.error("Use one GPU per dataset")
        run(args,device)
