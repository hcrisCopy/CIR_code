"""Learn local visual changes from reciprocal pixel exchanges between two edited targets."""
import argparse
import itertools
from pathlib import Path
import runpy

import numpy as np
from PIL import Image, ImageChops
import torch
from torch.nn import functional as F
from tqdm import tqdm

from runtime import digest_file, distributed, model_signature, save_tensor, stage_directory, write_json
from sr_lka.experiments.corresponding_change import coupling
from sr_lka.experiments.target_description import load_image, masks, partition
from sr_lka.experiments.witness_transport import describe
from sr_lka.platonic.edit_assignment import alternatives
from sr_lka.platonic.paired_patch_grid import directory
from sr_lka.platonic.task_edit_head import holdout
from sr_lka.platonic.train_moment_rotation import prepare


def select(data,count_fit,count_test):
    pairs,_,_ = alternatives(data)
    fit,held = holdout(data.refs)
    seen = set()
    output = {}
    rng = torch.Generator().manual_seed(42)
    for split,ids,count in (("held",held,count_test),("fit",fit,count_fit)):
        pool = pairs[:,torch.isin(pairs[0],ids)].T.cpu()
        kept = []
        for k in torch.randperm(len(pool),generator=rng):
            a,b = pool[k].tolist()
            first,second = (data.bench.queries[j] for j in (a,b))
            names = {first.reference,first.target,second.target}
            if first.reference != second.reference or len(names)!=3:
                raise ValueError("Expected two different edited targets for one reference")
            if seen.isdisjoint(names):
                kept.append([a,b])
                seen.update(names)
                if len(kept)==count:
                    break
        if len(kept)!=count:
            raise ValueError(f"Only {len(kept)} disjoint {split} triples")
        output[split] = kept
    return output


def match(q,d,ids,labels):
    # Both cluster IDs are arbitrary. Match the four parts by normalized transported mass.
    mass = coupling(q,d,ids[1],[ids[0]])[0]
    memberships = [F.one_hot(torch.as_tensor(x,device=q.device).long().flatten(),4).float() for x in labels]
    a,b = memberships
    overlap = (a.T @ mass @ b)/(a.sum(0)[:,None]*b.sum(0)).sqrt()
    perms = torch.tensor(list(itertools.permutations(range(4))),device=q.device)
    score = overlap[torch.arange(4,device=q.device),perms].sum(1)
    order = perms[score.argmax()]
    features = []
    for i,m in zip(ids,memberships,strict=True):
        features.append(torch.cat([m.T@F.normalize(grid[i].float(),dim=-1)/m.sum(0)[:,None] for grid in (q,d)],1))
    return features[0]-features[1][order],order.tolist()


def transplant(base,other,mask,other_mask):
    dest = mask.getbbox()
    source = other_mask.getbbox()
    size = (dest[2]-dest[0],dest[3]-dest[1])
    resized = other.crop(source).resize(size,Image.Resampling.BILINEAR)
    visible = ImageChops.multiply(mask.crop(dest),other_mask.crop(source).resize(size,Image.Resampling.NEAREST))
    out = base.copy()
    out.paste(resized,dest,visible)
    area = float(np.asarray(visible).sum(dtype=np.float64)/(255*base.width*base.height))
    return out,area


def observe(data,task,q,d,ids,rows,wrapper):
    targets = [data.bench.queries[i].target for i in rows]
    cols = [ids[n] for n in targets]
    labels = [partition(q[i],d[i]) for i in cols]
    desc,align = match(q,d,cols,labels)
    ims = [load_image(data.bench.image_paths[n]) for n in targets]
    slots = [masks(l,im.size) for l,im in zip(labels,ims,strict=True)]
    views,area = [],[]
    aligned_masks = [slots[0], [slots[1][j] for j in align]]
    for i in (0,1):
        parts = [transplant(ims[i],ims[1-i],left,right) for left,right in
                 zip(aligned_masks[i],aligned_masks[1-i],strict=True)]
        views.append([ims[i],*(im for im,_ in parts)])
        area.append([f for _,f in parts])
    # Each pair of original and exchanged views uses exactly the same two image layouts.
    # Batching one target with its four copies can change BF16 attention output measurably.
    vec = torch.stack([F.normalize(wrapper.process([dict(image=im) for im in pair]).float(),dim=1)
                       for pair in zip(*views,strict=True)])
    parity = (vec[0]*data.gallery[0][cols]).sum(1)
    if parity.min() < .995:
        raise ValueError(f"Native target parity failed for {targets}: {parity.tolist()}")
    delta = ((vec[:1,0]-vec[1:,0])-(vec[:1,1]-vec[1:,1]))/2
    area_scale = torch.tensor(area).mean(0)[:,None]
    return dict(rows=rows, targets=targets, x=desc.cpu()*area_scale, y=delta.cpu(), area=area,
                query_difference=(task[rows[0]]-task[rows[1]]).cpu(), permutation=align,parity=parity.cpu())


def coords(records,arm):
    x = torch.stack([r["x"] for r in records])
    if arm == "qwen":
        x = x[:,:,:x.size(-1)//2]
    if arm == "dino":
        x = x[:,:,x.size(-1)//2:]
    return x


def fit_model(train,test,budget):
    weights,report = {},{}
    truth = torch.stack([r["y"] for r in train])
    observed = torch.stack([r["y"] for r in test])
    edits = torch.stack([r["query_difference"] for r in test])
    actual = (observed*edits[:,None]).sum(2)
    ar = torch.arange(len(test))
    prediction = {}
    for arm in ("shared","qwen","dino","shuffled"):
        x = coords(train,arm).flatten(0,1).double()
        y = truth if arm != "shuffled" else truth.roll(1,dims=1)
        y = y.flatten(0,1).double()
        # Equal effective rank and regularization across model variants.
        _,sing,vh = torch.linalg.svd(x,full_matrices=False)
        basis = vh[:budget].T
        design = x@basis
        ridge = .05*sing[:budget].square().mean()
        weights[arm] = (basis @ torch.linalg.solve(design.T@design+ridge*torch.eye(budget,dtype=x.dtype),
                                                    design.T@y)).float()
        pred = coords(test,arm)@weights[arm]
        agreement = F.cosine_similarity(pred,observed,dim=2).mean(1)
        margin = (pred*edits[:,None]).sum(2)
        selection = margin.argmax(1)
        benefit = actual[ar,selection]-actual.mean(1)
        report[arm] = dict(direction_cosine=describe(agreement.tolist()),selected_minus_average=describe(benefit.tolist()),
                           largest_effect_top1=describe(selection.eq(actual.argmax(1)).float().tolist()))
        prediction[arm] = dict(direction=agreement,benefit=benefit,selected=selection)
    for metric in ("direction","benefit"):
        report["shared_minus_"+metric] = {a:describe((prediction["shared"][metric]-prediction[a][metric]).tolist())
                                           for a in ("qwen","dino","shuffled")}
    return weights,report,prediction


def run(args,device):
    data,task,q,d,_ = prepare(args,device)
    rows = select(data,args.fit,args.held)
    dest = args.runs/args.dataset/"sr_lka_part_exchange"/f"paired-fit-{args.fit}-held-{args.held}"
    script = args.model_path/"scripts/qwen3_vl_embedding.py"
    config = dict(rows=rows,rank=args.rank,code=digest_file(Path(__file__)),model=model_signature(args.model_path),
                  wrapper=digest_file(script),grids=[digest_file(directory(args,s)/"complete.json")
                  for s in ("train","train-gallery")],seed=42)
    with stage_directory(dest,config,args.clean,0):
        ids = {n:i for i,n in enumerate(data.names)}
        wrapper = None
        records = {}
        for split in ("fit","held"):
            records[split] = []
            for i,pair in enumerate(tqdm(rows[split],desc=f"Exchange target parts ({split})")):
                path = dest/split/f"{i:05d}.pt"
                if not path.exists():
                    if wrapper is None:
                        cls = runpy.run_path(str(script))["Qwen3VLEmbedder"]
                        wrapper = cls(str(args.model_path),dtype=torch.bfloat16,attn_implementation="sdpa",local_files_only=True)
                    save_tensor(path,observe(data,task,q,d,ids,pair,wrapper))
                record = torch.load(path,weights_only=True)
                if record["rows"] != pair:
                    raise ValueError("Cached edited pair IDs changed")
                records[split].append(record)
        weights,report,pred = fit_model(records["fit"],records["held"],args.rank)
        save_tensor(dest/"weights.pt",weights)
        save_tensor(dest/"held_predictions.pt",pred)
        write_json(dest/"complete.json",dict(fit=args.fit,held=args.held,rank=args.rank,metrics=report))
        print(args.dataset,report["shared"],flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",required=True,choices=("fashioniq","cirr"))
    p.add_argument("--fit",type=int,default=256)
    p.add_argument("--held",type=int,default=64)
    p.add_argument("--rank",type=int,default=32)
    p.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    p.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    p.add_argument("--model-path",type=Path,default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    p.add_argument("--clean",action="store_true")
    p.set_defaults(split="train")
    args = p.parse_args()
    with distributed() as (_,world,device),torch.inference_mode():
        if world != 1 or min(args.fit,args.held,args.rank)<1 or args.rank>min(args.fit*4,96):
            p.error("Use one GPU and a supported exchange budget")
        run(args,device)
