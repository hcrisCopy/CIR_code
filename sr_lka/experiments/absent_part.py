"""Test whether dense correspondence can abstain after the annotated instance pixels disappear."""
import argparse
from pathlib import Path

from PIL import Image
import torch
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel

from data import load_split
from runtime import digest_file, distributed, model_signature, read_json, stage_directory, write_json
from sr_lka.experiments.attribute_exchange import cut, shifted
from sr_lka.experiments.candidate_witness import plan,root
from sr_lka.experiments.native_part_resolution import inside
from sr_lka.experiments.target_description import load_image
from sr_lka.experiments.witness_transport import describe,transport
from sr_lka.platonic.dense_cache import patch_grid


def erase(image,box):
    result=image.copy()
    window=cut(image,box)
    result.paste(Image.new("RGB",(window[2]-window[0],window[3]-window[1]),(127,127,127)),window)
    control=image.copy()
    control.paste(result.crop(window),shifted(window,image.size))
    return result,control


def unassigned(logit):
    # An extra state on both sides can absorb a full image. The cosine cost of
    # assigning to it is fixed across datasets and intervention conditions.
    n=logit.size(0)
    joint=logit.new_full((n+1,n+1),.5/.07,dtype=torch.float64)
    joint[:n,:n]=logit
    marginal=joint.new_ones(n+1)
    marginal[-1]=n
    log_m=marginal.log()
    for _ in range(100):
        joint+=log_m[:,None]-joint.logsumexp(1,keepdim=True)
        joint+=log_m[None]-joint.logsumexp(0,keepdim=True)
    prob=joint.exp()
    if ((prob.sum(1)-marginal).abs()/marginal).max()>.015:
        raise ValueError("Partial transport did not meet its mass constraints")
    return prob[:n,-1].float()


def run(args,device):
    bench=load_split(args.data_root,args.dataset,"train",show_progress=False)
    cases=plan(args)
    review=root(args)/"blind_review.json"
    labels=read_json(review)
    dest=root(args)/"absent_part"
    cfg=dict(cases=cases,review=digest_file(review),model=model_signature(args.dino_model),
             source=digest_file(Path(__file__)),size=448,null_cosine=.5)
    with stage_directory(dest,cfg,args.clean,0):
        proc=AutoImageProcessor.from_pretrained(args.dino_model,local_files_only=True,use_fast=True)
        model=AutoModel.from_pretrained(args.dino_model,local_files_only=True,dtype=torch.float32,
                                        attn_implementation="sdpa").eval().to(device)
        records=[]
        for i,(c,r) in enumerate(tqdm(zip(cases,labels,strict=True),total=len(cases),desc="Intervene on matched instances")):
            if i+1!=r["id"]:
                raise ValueError("Changed blind review order")
            if r["a"] is None and r["b"] is None:
                continue
            path=dest/"rows"/f"{i+1:03d}.json"
            if not path.exists():
                ims=[load_image(bench.image_paths[n]) for n in c["pair"]]
                boxes=[r["a"],r["b"]]
                observations=[]
                for j in (0,1):
                    source,target=ims[j],ims[1-j]
                    deleted,wrong=erase(target,boxes[1-j])
                    batch=proc(images=[source,target,deleted,wrong],size=dict(height=448,width=448),
                               return_tensors="pt").pixel_values
                    values=patch_grid(model,batch,device).flatten(1,2)
                    anchor=inside(boxes[j],28,device)
                    anchor/=anchor.sum()
                    scores={}
                    for arm,field in zip(("intact","deleted","wrong"),values[1:],strict=True):
                        sim=transport(values[0],field)
                        scores[arm]=dict(null=float(anchor@unassigned(sim)),
                                         nearest_deficit=float(anchor@(1-.07*sim.amax(1))))
                    observations.append(scores)
                write_json(path,dict(key=c["key"],directions=observations))
            record=read_json(path)
            if record["key"]!=c["key"]:
                raise ValueError("Wrong cached pair")
            records.append(record)
        report={}
        for readout in ("null","nearest_deficit"):
            values={a:torch.tensor([sum(d[a][readout] for d in r["directions"])/2 for r in records])
                    for a in ("intact","deleted","wrong")}
            net=values["deleted"]-values["wrong"]
            report[readout]=dict(levels={a:describe(v.tolist()) for a,v in values.items()},
                                 deleted_minus_wrong=describe(net.tolist()),
                                 detects_marked_site=describe(((1+net.sign())/2).tolist()))
        write_json(dest/"complete.json",report)
        print(args.dataset,report,flush=True)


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
