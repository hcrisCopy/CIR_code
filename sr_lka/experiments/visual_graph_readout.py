"""Intervene on native visual tokens using patch relationships shared by DINO and Qwen."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import runpy

import torch
from torch.nn import functional as F
from tqdm import tqdm

from metrics import scope_signature
from runtime import digest_file, distributed, model_signature, read_json, stage_directory, write_json
from sr_lka.experiments.edit_intervention import interval, sample_pairs
from sr_lka.gallery_objective import GalleryObjective
from sr_lka.platonic.paired_patch_grid import directory
from sr_lka.platonic.patch_alignment import overlap_weights
from sr_lka.platonic.prompt_agreement import legal_rows
from sr_lka.platonic.target_intent import encode
from sr_lka.platonic.train_moment_rotation import prepare


ARMS = ("native","identity","qwen","permuted","shared")


def affinity(x):
    unit = F.normalize(x.float(),dim=1)
    logits = (unit@unit.T)/.07
    return logits.fill_diagonal_(-torch.inf).log_softmax(1)


def smoothers(q,d,perm):
    left,right = affinity(q),affinity(d)
    identity = torch.eye(len(q),device=q.device)
    result = {"identity":identity}
    for arm,other in (("qwen",left),("permuted",right[perm][:,perm]),("shared",right)):
        edge = ((left+other)*.5).softmax(1)
        edge = (edge+edge.T)*.5
        laplacian = torch.diag(edge.sum(1))-edge
        result[arm] = torch.linalg.solve(identity+laplacian,identity)
    return result


def mapped_delta(hidden, h, w, filters, arm):
    # The area overlap integrates to a row-stochastic pool; its rescaled transpose lifts constants.
    ph,pw = [overlap_weights(n).to(hidden.device) for n in (h,w)]
    pool = torch.kron(ph,pw)
    lift = pool.T * (h*w/49)
    coarse = pool @ hidden.float()
    centered = coarse-coarse.mean(0)
    raw = lift @ centered
    delta = lift @ (filters[arm] @ centered)
    # All graph and no-graph arms inject the same image-specific RMS energy.
    return .5 * raw.norm() * delta / delta.norm().clamp_min(1e-8)


def encode_views(wrapper, bench, rows, modes, filters):
    batch = [row for _ in modes for row in rows]
    config = wrapper.model.config
    spans = []
    def locate(_module,_args,kwargs):
        image = kwargs["input_ids"].eq(config.image_token_id)
        merge = config.vision_config.spatial_merge_size
        for mask,(t,hh,ww) in zip(image,kwargs["image_grid_thw"].tolist(),strict=True):
            h,w = hh//merge,ww//merge
            if t!=1 or mask.sum()!=h*w:
                raise ValueError("Native image tokens and the registered grid differ")
            spans.append((mask,h,w))
    def intervene(_module,args):
        hidden = args[0]
        if hidden.dtype!=torch.bfloat16 or len(spans)!=len(batch):
            raise ValueError("Unexpected decoder input for paired graph intervention")
        changed = hidden.clone()
        for i,(mask,h,w) in enumerate(spans):
            arm = modes[i//len(rows)]
            if arm!="native":
                value = hidden[i,mask]
                delta = mapped_delta(value,h,w,filters,arm)
                changed[i,mask] = (value.float()+delta).to(hidden.dtype)
        return (changed,*args[1:])
    with ExitStack() as hooks:
        hooks.enter_context(wrapper.model.register_forward_pre_hook(locate,with_kwargs=True))
        hooks.enter_context(wrapper.model.language_model.layers[14].register_forward_pre_hook(intervene))
        return encode(wrapper,bench,batch).reshape(len(modes),len(rows),-1)


def summarize(records):
    rr = torch.tensor([r["ranks"] for r in records]).float().reciprocal().mean(2)
    margins = torch.tensor([r["margins"] for r in records])
    boot = torch.randint(len(rr),(3000,len(rr)),generator=torch.Generator().manual_seed(42))
    return dict(references=len(rr),mrr={a:interval(rr[:,i],boot) for i,a in enumerate(ARMS)},
                shared_minus={a:interval(rr[:,-1]-rr[:,i],boot) for i,a in enumerate(ARMS[:-1])},
                assignment_pct={a:float((margins[:,i]>0).float().mean()*100) for i,a in enumerate(ARMS)})


def run(args,device):
    data,task,q,d,_ = prepare(args,device)
    pairs = sample_pairs(data,args.samples)
    obj = GalleryObjective(data.bench,data.bench.queries,data.names,data.gallery[0])
    root = args.runs/args.dataset/"sr_lka_visual_graph"/f"held-{args.samples or 'all'}"
    script = args.model_path/"scripts/qwen3_vl_embedding.py"
    cfg = dict(scope=scope_signature(data.bench),pairs=pairs,layer=14,gain=.5,seed=42,
               model=model_signature(args.model_path),wrapper=digest_file(script),source=digest_file(Path(__file__)),
               arms=list(ARMS),groups=args.groups,grid=digest_file(directory(args,"train")/"complete.json"))
    with stage_directory(root,cfg,args.clean,0):
        wrapper = None
        rows_out = []
        generator = torch.Generator().manual_seed(42)
        for n,pair in enumerate(tqdm(pairs,desc="Read shared visual structure in the frozen decoder")):
            perm = torch.randperm(49,generator=generator).to(device)
            file = root/"rows"/f"{n:05d}.json"
            rows = [data.bench.queries[i] for i in pair]
            keys = [r.key for r in rows]
            if not file.exists():
                if wrapper is None:
                    cls = runpy.run_path(str(script))["Qwen3VLEmbedder"]
                    wrapper = cls(str(args.model_path),dtype=torch.bfloat16,attn_implementation="sdpa",local_files_only=True)
                ix = torch.tensor(pair,device=device)
                src = data.refs[ix[0]]
                filters = smoothers(q[src],d[src],perm)
                vectors = torch.cat([encode_views(wrapper,data.bench,rows,ARMS[k:k+args.groups],filters)
                                     for k in range(0,len(ARMS),args.groups)]).to(device)
                parity = (vectors[0]*task[ix]).sum(1)
                if parity.min()<.995:
                    raise ValueError(f"Intact Qwen forward differs from cache: {parity.tolist()}")
                target = obj.target[ix]
                scores = vectors @ data.gallery[0].T
                gold = scores[:,torch.arange(2,device=device),target]
                tied = scores.eq(gold[:,:,None]) & (torch.arange(scores.size(2),device=device)<target[:,None])
                ranks = 1+((scores.gt(gold[:,:,None])|tied)&legal_rows(obj,ix)).sum(2)
                margin = (vectors[:,0]-vectors[:,1]) @ (data.gallery[0][target[0]]-data.gallery[0][target[1]])
                write_json(file,dict(keys=keys,reference=rows[0].reference,parity=parity.tolist(),
                                     ranks=ranks.tolist(),margins=margin.tolist()))
            record = read_json(file)
            if record["keys"]!=keys:
                raise ValueError("Incomplete or misaligned held edit pairs")
            rows_out.append(record)
        result = summarize(rows_out)
        write_json(root/"complete.json",result)
        print(args.dataset,result,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=("fashioniq","cirr"),required=True)
    p.add_argument("--samples",type=int,default=192)
    p.add_argument("--groups",type=int,default=3,help="Number of intervention modes per two-query microbatch")
    p.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    p.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    p.add_argument("--model-path",type=Path,default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    p.add_argument("--clean",action="store_true")
    p.set_defaults(split="train")
    args=p.parse_args()
    if args.samples<0 or args.groups<1:
        p.error("Invalid graph intervention size")
    with distributed() as (_,world,device),torch.inference_mode():
        if world!=1:
            p.error("Use one GPU per dataset")
        run(args,device)
