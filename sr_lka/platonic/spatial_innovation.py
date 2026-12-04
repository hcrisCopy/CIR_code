"""Predict the part of a spherical target displacement explained by spatial cross-view moments."""
import argparse
import math
from pathlib import Path

import torch
from torch.nn import functional as F
from tqdm import tqdm

from metrics import scope_signature, summarize
from runtime import digest_file, distributed, read_json, save_tensor, stage_directory, write_json
from sr_lka.experiments.plot_location_evidence import effects
from sr_lka.features import load_tensor
from sr_lka.platonic import train_moment_rotation as moments
from sr_lka.platonic.eval_moment_readout import score_readout
from sr_lka.platonic.train_local_rotation import rankings


MODES = ("layout", "pooled", "permuted", "qwen")


def spatial_features(q, d, mode):
    # The four functions span constant, horizontal, vertical and diagonal variation on the grid.
    axis = torch.linspace(-1, 1, 7, device=q.device)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    patterns = torch.stack((torch.ones_like(x), x, y, x*y)).flatten(1)
    patterns = F.normalize(patterns, dim=1)
    if mode == "pooled":
        patterns = patterns[:1]
    i, j = torch.triu_indices(q.size(-1), q.size(-1), device=q.device)
    scale = torch.where(i == j, 1., math.sqrt(2.))
    parts = []
    for a, b in zip(q.split(192), d.split(192), strict=True):
        cross = torch.einsum("kp,bpi,bpj->bkij", patterns, a.float(), b.float())
        sym = (cross + cross.transpose(-1, -2)) * .5
        parts.append((sym[:, :, i, j] * scale).flatten(1))
    return torch.cat(parts)


def statistics(x):
    return x.mean(0), x.std(0).clamp_min(1e-4)


def scale(x, stats):
    mean, std = stats
    return (x-mean)/std


def ridge(x, y):
    # Unit-variance columns. A shared penalty for all modes and both datasets.
    cov = x.T @ x
    cov.diagonal().add_(.1 * len(x))
    return torch.cholesky_solve(x.T @ y, torch.linalg.cholesky(cov))


def spherical_log(start, end):
    dot = (start*end).sum(1,keepdim=True).clamp(-1,1)
    delta = end-dot*start
    return F.normalize(delta, dim=1)*dot.acos()


class Edit:
    def __init__(self, start, velocity):
        self.start = start
        tangent = velocity - (start*velocity).sum(1,keepdim=True)*start
        angle = tangent.norm(dim=1,keepdim=True)
        self.tangent = F.normalize(tangent,dim=1)
        self.cosine, self.sine = angle.cos(), angle.sin()

    def apply(self, values, rows):
        value = torch.as_tensor(values,device=self.start.device).float()
        u, v = self.start[rows], self.tangent[rows]
        a = (value[:,:2048]*u).sum(1,keepdim=True)
        b = (value[:,:2048]*v).sum(1,keepdim=True)
        c, s = self.cosine[rows]-1, self.sine[rows]
        native = value[:,:2048]+(c*a-s*b)*u+(s*a+c*b)*v
        return torch.cat((native,value[:,2048:]),dim=1).cpu()


def predictors(task, ref, field, basis, state, fit):
    query, image = task@basis, ref@basis
    global_features = torch.cat((query, image, query*image), dim=1)
    observation = field
    if fit:
        state["global_stats"] = statistics(global_features)
        state["field_stats"] = statistics(observation)
        generator = torch.Generator().manual_seed(42)
        state["visual_sketch"] = (torch.randn(field.size(1),384,generator=generator)
                                  / math.sqrt(field.size(1))).to(task.device)
        state["edit_sketch"] = (torch.randn(basis.size(1),384,generator=generator)
                                / math.sqrt(basis.size(1))).to(task.device)
        state["edit_stats"] = statistics(query-image)
    u = scale(global_features,state["global_stats"])
    obs = scale(observation,state["field_stats"])
    cue = scale(query-image,state["edit_stats"]) @ state["edit_sketch"]
    z = torch.cat((obs, (obs @ state["visual_sketch"]) * cue),dim=1)
    if fit:
        state["zstats"] = statistics(z)
    return u,scale(z,state["zstats"])


@torch.inference_mode()
def run(args, device):
    source = args.source or args.dataset
    data, task, q, d, _ = moments.prepare(args,device)
    fit = args.split == "train"
    base = args.runs/source/"sr_lka_moment_rotation/all/train/frame.pt"
    frame = {k:v.to(device) for k,v in load_tensor(base).items()}
    bank = moments.fields(q,d,frame)
    del q,d
    scope = "all" if not args.limit else f"first-{args.limit}"
    root = args.runs/source/"sr_lka_spatial_innovation"/scope
    dest = root/"train" if fit else root/"eval"/args.dataset
    stamp = dict(source=source, frame=digest_file(base), method=digest_file(Path(__file__)),
                 scope=scope_signature(data.bench),limit=args.limit)
    names = {n:i for i,n in enumerate(data.names)}
    rows = torch.arange(len(task),device=device)
    if fit and args.limit:
        rows = rows[:args.limit]
    ref = data.gallery[0][data.refs[rows]]
    gt = torch.tensor([names[data.bench.queries[i].target] for i in rows.tolist()],device=device)
    target = spherical_log(task[rows],data.gallery[0][gt])
    with stage_directory(dest,stamp,args.clean,0):
        if not fit:
            parent = rankings(data,task)
        for mode in tqdm(MODES,desc="空间矩与编辑位移"):
            done = dest/mode/"complete.json"
            if done.is_file():
                continue
            q,d = moments.views(bank,mode)
            field = spatial_features(q,d,mode)[data.refs[rows]]
            basis = frame["single" if mode=="qwen" else "shared"]
            path = root/"train"/mode/"weights.pt"
            if not fit and read_json(path.parent/"complete.json")["sha256"] != digest_file(path):
                raise ValueError("Spatial regression weights differ from fitted source")
            state = {} if fit else torch.load(path,weights_only=True,map_location=device)
            u,z = predictors(task[rows],ref,field,basis,state,fit)
            if fit:
                observed = target@basis
                state["global_to_visual"] = ridge(u,z)
                residual = z-u@state["global_to_visual"]
                # Remove the part explained by the native global predictors from the response as well.
                centered = observed-observed.mean(0)
                label = centered-u@ridge(u,centered)
                state["local_to_edit"] = ridge(residual,label)
                save_tensor(path,state)
                write_json(done,dict(sha256=digest_file(path),training_queries=len(rows),
                                     coefficients=sum(state[k].numel() for k in ("global_to_visual","local_to_edit"))))
                continue
            velocity = ((z-u@state["global_to_visual"]) @ state["local_to_edit"]) @ basis.T
            edit = Edit(task,velocity)
            query = edit.apply(task,slice(None)).to(device)
            if (query.norm(dim=1)-1).abs().max()>2e-5:
                raise ValueError("Native spherical edit lost normalization")
            records = rankings(data,query)
            result = dict(metrics=summarize(args.dataset,records)["metrics"],effect=effects(data.bench,records,parent),
                          mean_degrees=float(edit.cosine.clamp(-1,1).acos().mean().rad2deg()),
                          tangent_cosine=float(F.cosine_similarity(velocity-(velocity*task).sum(1,keepdim=True)*task,target).mean()))
            if mode=="layout":
                result["readout"],strong = score_readout(args,data,device,edit)
                write_json(done.parent/"readout_rankings.json",strong)
            write_json(done.parent/"rankings.json",records)
            write_json(done,result)
            print(mode,result,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=("fashioniq","cirr"),required=True)
    p.add_argument("--source",choices=("fashioniq","cirr"))
    p.add_argument("--split",choices=("train","val"),required=True)
    p.add_argument("--limit",type=int,default=0)
    p.add_argument("--clean",action="store_true")
    p.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    p.add_argument("--model-path",type=Path,default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    p.add_argument("--dino-model",type=Path,default=Path("../DINO/dinov3-vitl16-pretrain-lvd1689m"))
    p.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    p.set_defaults(clean_queries=False,workers=4)
    args = p.parse_args()
    if args.limit<0 or (args.split=="train" and args.source):
        p.error("Invalid source training scope")
    with distributed() as (_,world,device):
        if world!=1:
            p.error("Use one GPU per dataset")
        run(args,device)
