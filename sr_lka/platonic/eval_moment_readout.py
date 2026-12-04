"""Apply the frozen moment chart to native Qwen coordinates in the section 3 readout."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from gallery_cache import shard_file
from metrics import normalized_features, rank_query, summarize
from runtime import digest_file, distributed, read_json, write_json
from sr_lka.experiments.plot_location_evidence import effects
from sr_lka.features import load_tensor
from sr_lka.platonic import moment_rotation as mr
from sr_lka.platonic import train_moment_rotation as train
from sr_lka.platonic.eval_patch_constraints import features, score_groups


class AngularAction:
    def __init__(self, chart, anchor, moment):
        self.basis = chart.basis
        self.start = F.normalize(anchor @ self.basis, dim=1)
        dest = F.normalize(chart.axis(moment), dim=1)
        cosine = (self.start * dest).sum(1, keepdim=True).clamp(-1, 1)
        self.tangent = F.normalize(dest - cosine * self.start, dim=1)
        angle = chart.fraction.sigmoid() * cosine.acos()
        self.cosine = angle.cos()
        self.sine = angle.sin()

    def apply(self, values, rows):
        # Every native carrier of the same image or query is acted on by the same rotation.
        raw = torch.as_tensor(values, device=self.basis.device).float()
        coord = raw[:, :2048] @ self.basis
        start, tangent = self.start[rows], self.tangent[rows]
        a = (coord * start).sum(1, keepdim=True)
        b = (coord * tangent).sum(1, keepdim=True)
        c, s = self.cosine[rows] - 1, self.sine[rows]
        update = ((c*a-s*b)*start + (s*a+c*b)*tangent) @ self.basis.T
        return torch.cat((raw[:, :2048]+update, raw[:, 2048:]), dim=1).cpu()


@torch.inference_mode()
def evaluate(args, device):
    data, task, q, d, valid = train.prepare(args, device)
    root = train.location(args, args.source or args.dataset)
    path = root / "train" / args.mode / "weights.pt"
    if digest_file(path) != read_json(path.parent/"complete.json")["weights"]:
        raise ValueError("Source model checkpoint changed")
    state = torch.load(path, map_location=device, weights_only=True)
    frame = {k:v.to(device) for k,v in load_tensor(root/"train/frame.pt").items()}
    q, d = train.views(train.fields(q,d,frame), args.mode)
    op = mr.FieldEdit().to(device).eval()
    op.load_state_dict(state["op"])
    chart = mr.Chart(state["chart"]["basis"]).to(device).eval()
    chart.load_state_dict(state["chart"])
    def standard(z):
        return train.standardized(z,state["stats"])
    observed = standard(train.observed(q,d))
    predicted = torch.cat([standard(train.prediction(op,args.mode,data,task,q,d,rows,valid))
                           for rows in torch.arange(len(task),device=device).split(128)])
    query = AngularAction(chart,task,predicted)
    candidate = AngularAction(chart,data.gallery[0],observed)
    if not torch.allclose(query.apply(task,slice(None)).to(device),chart(task,predicted),atol=2e-5):
        raise ValueError("Rotation does not recover the learned spherical chart")

    result, records = score_readout(args, data, device, query, candidate)
    result.update(source=args.source or args.dataset, mode=args.mode, weights=digest_file(path))
    out = root/"eval_readout"/args.dataset/args.mode
    write_json(out/"rankings.json",records)
    write_json(out/"complete.json",result)
    print(result,flush=True)


def score_readout(args, data, device, query, candidate=None):
    bench = data.bench
    f = features(args,bench,device,0,1)
    parent_dir = f.run/"eval/short_readout/val/all/rankings"
    order = {name:i for i,name in enumerate(bench.image_paths)}
    observed_order = {name:i for i,name in enumerate(data.names)}
    tables = {}
    for cat,names in bench.galleries.items():
        cols = [order[n] for n in names]
        rows = [observed_order[n] for n in names]
        def gallery(v):
            return normalized_features(v[cols] if candidate is None else candidate.apply(v[cols],rows))
        tables[cat] = gallery(f.ng), gallery(f.tg)
    records, baseline = [None]*len(bench.queries), [None]*len(bench.queries)
    for a,b,queries,groups in score_groups(f,bench,0,1):
        native = load_tensor(shard_file(f.cache,a,b,"pt"))["features"]
        nq = normalized_features(query.apply(native,slice(a,b)))
        tq = normalized_features(query.apply(f.tq[a:b],slice(a,b)))
        delta = query.apply(f.delta[a:b],slice(a,b)).numpy()
        for cat,ix,_,index,parent_scores in groups:
            ng,tg = tables[cat]
            scores = np.float32(1-f.w)*(nq[ix]@ng.T) + np.float32(f.w)*(tq[ix]@tg.T)
            if f.w*f.alpha:
                scores += np.float32(f.w*f.alpha)*(delta[ix]@tg[:,:2048].T)
            for j,i in enumerate(ix):
                names = bench.galleries[cat]
                baseline[a+i] = rank_query(queries[i],names,parent_scores[j],index)
                records[a+i] = rank_query(queries[i],names,scores[j],index)
        if baseline[a:b] != read_json(shard_file(parent_dir,a,b,"json")):
            raise ValueError("Section 3 parent rankings differ from archive")
    result = dict(dataset=args.dataset, inputs=f.stamp, parent_parity=True,
                  metrics=summarize(args.dataset,records)["metrics"],
                  baseline=summarize(args.dataset,baseline)["metrics"],effect=effects(bench,records,baseline))
    return result,records


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=("fashioniq","cirr"),required=True)
    p.add_argument("--source",choices=("fashioniq","cirr"))
    p.add_argument("--mode",choices=train.MODES,default="rotation")
    p.add_argument("--model-path",type=Path,default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    p.add_argument("--dino-model",type=Path,default=Path("../DINO/dinov3-vitl16-pretrain-lvd1689m"))
    p.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    p.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    p.set_defaults(clean=False,clean_queries=False,workers=4,limit=0,split="val")
    with distributed() as (_,world,device):
        if world!=1:
            p.error("Run one GPU per dataset")
        evaluate(p.parse_args(),device)
