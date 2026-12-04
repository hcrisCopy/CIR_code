"""Distinguish insufficient angular reach from choosing the wrong edit direction."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm

from runtime import digest_file, distributed, read_json, stage_directory, write_json
from sr_lka.platonic.exchange_readout import EditStep, coordinates, endpoint
from sr_lka.platonic.train_moment_rotation import prepare


def competitors(data,base,gallery,previous):
    # Follow rank_query's NumPy sort and reference masking for the original candidate order.
    ids = {name:i for i,name in enumerate(data.names)}
    pairs = defaultdict(list)
    for category,names in data.bench.galleries.items():
        positions = {n:i for i,n in enumerate(names)}
        pool = [ids[n] for n in names]
        rows = [i for i,r in enumerate(data.bench.queries) if r.category==category]
        for chunk in tqdm(torch.tensor(rows,device=base.device).split(128),desc=f"Locate {category} cutoffs"):
            scores = (base[chunk] @ gallery[pool].T).cpu().numpy()
            for i,s in zip(chunk.tolist(),scores,strict=True):
                row = data.bench.queries[i]
                src,gt = positions[row.reference],positions[row.target]
                s[src] = -10e10
                order = np.argsort(-s)
                order = order[order!=src]
                group = [positions[n] for n in row.group if n!=row.reference] if category=="cirr" else []
                cutoffs = (("R5",5,order),("Rs1",1,order[np.isin(order,group)])) if group else (
                          ("R10",10,order),("R50",50,order))
                for label,k,ranked in cutoffs:
                    rank = int(np.flatnonzero(ranked==gt)[0])+1
                    old = previous[i]["subset_rank" if label=="Rs1" else "global_rank"]
                    if old!=rank:
                        raise ValueError("The diagnosed cutoff disagrees with the scored parent")
                    if rank>k:
                        pairs[label].append([i,pool[gt],pool[int(ranked[k-1])]])
    return pairs


def reachable(base,diff,margin,basis):
    # (I-bb')B has Gram I-ee' with e=B'b. Sherman-Morrison gives exact projection length.
    e = base[:,:basis.size(0)] @ basis
    c = diff[:,:basis.size(0)] @ basis-margin[:,None]*e
    remainder = 1-e.square().sum(1)
    if remainder.min()<1e-5:
        raise ValueError("Tangent basis is rank deficient")
    length = (c.square().sum(1)+(e*c).sum(1).square()/remainder).sqrt()
    return torch.atan2(-margin,length),length


def run(args,device):
    folder = args.runs/args.dataset
    root = folder/"sr_lka_exchange_readout/all"
    teach = folder/"sr_lka_part_exchange/paired-fit-256-held-64/weights.pt"
    fitted = root/"train/shared/weights.pt"
    old_file = root/"val/parent/rows.json"
    old = read_json(old_file)
    new_file = root/"val/shared/rows.json"
    new = read_json(new_file)
    cfg = dict(model=digest_file(fitted),teacher=digest_file(teach),rankings=digest_file(old_file),
               changed=digest_file(new_file),code=digest_file(Path(__file__)))
    with stage_directory(root/"boundary",cfg,args.clean,0) as dest:
        data,task,q,d,_ = prepare(args,device)
        keys = [r.key for r in data.bench.queries]
        if any([r["key"] for r in rows]!=keys for rows in (old,new)):
            raise ValueError("The trained evaluation does not match the validation split")
        base,gallery = endpoint(args,data)
        weights = torch.load(teach,map_location=device,weights_only=True)
        local,basis = coordinates(data,task,q,d,weights["shared"],"shared",32)
        net = EditStep(32).to(device).eval()
        net.load_state_dict(torch.load(fitted,map_location=device,weights_only=True))
        predicted = torch.cat([net(base[ix],task[ix],local[ix],basis) for ix in torch.arange(len(base),device=device).split(128)])
        budget = torch.atan2((predicted-(predicted*base).sum(1,keepdim=True)*base).norm(dim=1),
                             (predicted*base).sum(1))
        bases = {"shared":basis}
        for arm in ("qwen","dino","shuffled"):
            bases[arm] = torch.linalg.svd(weights[arm].double(),full_matrices=False)[2][:32].T.float()
        rng = torch.Generator().manual_seed(42)
        bases["random"] = torch.linalg.qr(torch.randn(task.size(1),32,generator=rng)).Q.to(device)
        result,details = {},{}
        for label,triples in competitors(data,base,gallery,old).items():
            ix,gt,neg = torch.tensor(triples,device=device).T
            b = base[ix]
            diff = gallery[gt]-gallery[neg]
            margin = (b*diff).sum(1)
            after = (predicted[ix]*diff).sum(1)
            actual = budget[ix]
            if margin.max()>1e-5:
                raise ValueError("An original miss has strictly positive boundary margin")
            step = F.normalize(predicted[ix]-(predicted[ix]*b).sum(1,keepdim=True)*b,dim=1)
            arm_stats,angles = {},{}
            for name,frame in bases.items():
                threshold,length = reachable(b,diff,margin,frame)
                angles[name] = threshold.rad2deg().tolist()
                arm_stats[name] = dict(pair_reachable=float((threshold<=actual).float().mean()),
                                       median_required_degrees=float(threshold.median().rad2deg()))
                if name=="shared":
                    arm_stats[name]["mean_direction_alignment"] = float(((step*diff).sum(1)/length.clamp_min(1e-8)).mean())
            rank_name = "subset_rank" if label=="Rs1" else "global_rank"
            k = int(label.lstrip("Rs"))
            recovered = [new[i][rank_name]<=k for i in ix.tolist()]
            result[label] = dict(misses=len(ix),median_actual_degrees=float(actual.median().rad2deg()),
                                 pair_overtaken=float((after>0).float().mean()),actual_recall_recovery=float(np.mean(recovered)),
                                 subspaces=arm_stats)
            details[label] = dict(triples=triples,angle=actual.rad2deg().tolist(),minimum_angles=angles,
                                  before=margin.tolist(),after=after.tolist(),recovered=recovered)
        write_json(dest/"rows.json",details)
        write_json(dest/"complete.json",result)
        print(args.dataset,result,flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",required=True,choices=("fashioniq","cirr"))
    p.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    p.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    p.add_argument("--model-path",type=Path,default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    p.add_argument("--clean",action="store_true")
    p.set_defaults(split="val")
    args=p.parse_args()
    with distributed() as (_,world,device),torch.inference_mode():
        if world!=1:
            p.error("Use one GPU per dataset")
        run(args,device)
