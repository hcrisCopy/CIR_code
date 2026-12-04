"""Measure native gallery responses to masking shared regions on natural shortlists."""
import argparse
from collections import defaultdict
from pathlib import Path
import runpy
import time

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm

from runtime import digest_file, distributed, model_signature, read_json, save_tensor, stage_directory, write_json
from sr_lka.experiments.target_description import load_image, partition, suppressed
from sr_lka.experiments.transported_views import hit
from sr_lka.platonic.paired_patch_grid import directory
from sr_lka.platonic.train_moment_rotation import prepare


ARMS = ("parent","native","largest","smallest","shifted")


def encode(model,img,labels,batch):
    views = [img]
    for shifted in (False,True):
        grid = np.roll(labels,(3,3),axis=(0,1)) if shifted else labels
        views.extend(suppressed(img,grid==i) for i in range(4))
    result = []
    for k in range(0,len(views),batch):
        chats = [model.format_model_input(image=im) for im in views[k:k+batch]]
        inputs = model._preprocess_inputs(chats)
        cfg = model.model.config
        expected = inputs.image_grid_thw.prod(1)//cfg.vision_config.spatial_merge_size**2
        if len(expected)!=len(chats) or not torch.equal(inputs.input_ids.eq(cfg.image_token_id).sum(1),expected):
            raise ValueError("Qwen dropped an intervened candidate")
        out = model.forward(inputs.to(model.model.device))
        z = model._pooling_last(out["last_hidden_state"],out["attention_mask"])
        result.append(F.normalize(F.normalize(z,dim=1).float(),dim=1))
    return torch.cat(result)


def compare(cases,ranks,ds):
    grouped = defaultdict(list)
    for case,item in zip(cases,ranks,strict=True):
        values = [hit(case,item[a],ds) for a in ARMS]
        if values[0] is not None:
            grouped[case["category"]].append(values)
    if not grouped:
        raise ValueError("No complete held group")
    by_cat = [torch.tensor(x,dtype=torch.float32) for x in grouped.values()]
    metrics = 100*torch.stack([x.mean(0) for x in by_cat]).mean(0)
    rng = torch.Generator().manual_seed(42)
    draws = 100*torch.stack([x[torch.randint(len(x),(3000,len(x)),generator=rng)].mean(1)[:,:,0] for x in by_cat]).mean(0)
    diffs = {}
    for j in (0,1,3,4):
        diffs["largest_minus_"+ARMS[j]] = dict(pp=float(metrics[2,0]-metrics[j,0]),
            ci95=torch.quantile(draws[:,2]-draws[:,j],torch.tensor([.025,.975])).tolist())
    return dict(eligible=sum(map(len,by_cat)),references=len(cases),metrics=dict(zip(ARMS,metrics.tolist())),contrasts=diffs)


def run(args,device):
    data,task,q,d,_ = prepare(args,device)
    plan = args.runs/args.dataset/"sr_lka_transported_views/held-64-top64/plan.json"
    cases = read_json(plan)
    if len(cases)!=64 or any(len(c["names"])!=64 for c in cases):
        raise ValueError("Expected the previously fixed natural top-64 plan")
    cases=cases[:args.samples]
    root = args.runs/args.dataset/"sr_lka_candidate_response"
    dest = root/f"first-{len(cases)}"
    ix = {n:i for i,n in enumerate(data.names)}
    by_key = {r.key:i for i,r in enumerate(data.bench.queries)}
    names = sorted({n for c in cases for n in c["names"]})
    script = args.model_path/"scripts/qwen3_vl_embedding.py"
    cfg=dict(source=digest_file(Path(__file__)),partition=digest_file(Path(__file__).with_name("target_description.py")),
             model=model_signature(args.model_path),script=digest_file(script),plan=digest_file(plan),batch=args.batch,
             grids=[digest_file(directory(args,s)/"complete.json") for s in ("train","train-gallery")])
    with stage_directory(root/"images",cfg,args.clean,0):
        model = None
        for name in tqdm(names,desc="Measure native candidate region responses"):
            pos=ix[name]
            path=root/"images/vectors"/f"{pos:06d}.pt"
            if path.is_file():
                continue
            if model is None:
                cls = runpy.run_path(str(script))["Qwen3VLEmbedder"]
                model=cls(str(args.model_path),dtype=torch.bfloat16,attn_implementation="sdpa",local_files_only=True)
            labels=partition(q[pos],d[pos])
            start=time.monotonic()
            vec=encode(model,load_image(data.bench.image_paths[name]),labels,args.batch)
            parity=float(vec[0]@data.gallery[0][pos])
            if parity<.995:
                raise ValueError(f"Original candidate {name} does not reproduce the native gallery: {parity}")
            save_tensor(path,dict(name=name,v=vec.half().cpu(),parity=parity,seconds=time.monotonic()-start))
    with stage_directory(dest,dict(cache=digest_file(root/"images/config.json"),keys=[c["key"] for c in cases]),args.clean,0):
        vectors={}
        for name in names:
            part=torch.load(root/"images/vectors"/f"{ix[name]:06d}.pt",map_location=device,weights_only=True)
            if part["name"]!=name:
                raise ValueError("Candidate ID changed")
            vectors[name]=F.normalize(part["v"].float(),dim=1)
        orders=[]
        for c in cases:
            row=by_key[c["key"]]
            query=task[row]
            ref=data.gallery[0][data.refs[row]]
            edit=query-(query@ref)*ref
            vec=torch.stack([vectors[n] for n in c["names"]])
            g=vec[:,0]
            raw=g[:,None]-vec[:,1:]
            tangent=raw-(raw*g[:,None]).sum(2,keepdim=True)*g[:,None]
            scores={"native":g@query}
            for arm in ("largest","smallest","shifted"):
                field=tangent[:,4:] if arm=="shifted" else tangent[:,:4]
                strength=(field@edit).abs()
                choose=strength.argmin(1) if arm=="smallest" else strength.argmax(1)
                v=field[torch.arange(len(g),device=device),choose]
                angle=v.norm(dim=1,keepdim=True)
                candidate=g*angle.cos()+v*torch.sinc(angle/torch.pi)
                scores[arm]=candidate@query
            orders.append(dict(parent=list(range(len(g))),**{a:v.argsort(descending=True,stable=True).tolist() for a,v in scores.items()}))
        result=compare(cases,orders,args.dataset)
        result["images"]=len(names)
        write_json(dest/"orders.json",orders)
        write_json(dest/"complete.json",result)
        print(args.dataset,result,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",required=True,choices=("fashioniq","cirr"))
    p.add_argument("--samples",type=int,default=64)
    p.add_argument("--batch",type=int,default=5)
    p.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    p.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    p.add_argument("--model-path",type=Path,default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    p.add_argument("--clean",action="store_true")
    p.set_defaults(split="train")
    args=p.parse_args()
    if not 1<=args.samples<=64 or args.batch<1:
        p.error("Invalid candidate experiment size")
    with distributed() as (_,world,device),torch.inference_mode():
        if world!=1:
            p.error("Use one GPU per dataset")
        run(args,device)
