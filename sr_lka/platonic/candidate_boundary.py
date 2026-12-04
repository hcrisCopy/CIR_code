"""Learn a candidate-wise score boundary from reference-disjoint predictions of the two CIR heads.

The five coordinates describe two query readings and preservation of reference appearance. A
second-order score can express that the value of resemblance depends on support for the edit.
Pairwise logistic ranking follows Burges et al. (ICML 2005), with a fixed ridge penalty and
the published dual readout as the origin of the correction. Every gallery image is scored.
"""

import argparse
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm

from data import load_split
from evaluate import write_results
from gallery_cache import shard_file, shards
from metrics import PROTOCOL, normalized_features, rank_query, scope_signature, summarize
from runtime import digest_file, distributed, read_json, save_tensor, stage_directory, synchronize, write_json
from sr_lka.experiments.gallery_metric import paired_cutoffs
from sr_lka.experiments.plot_location_evidence import effects
from sr_lka.features import load_tensor
from sr_lka.gallery_objective import GalleryObjective
from sr_lka.platonic import dual_inference as portable
from sr_lka.platonic.dual_readout import CUTOFFS, TEMPERATURE, task_vectors
from sr_lka.platonic.prompt_agreement import legal_rows
from sr_lka.platonic.task_edit_head import holdout, load_inputs
from sr_lka.platonic.transfer import dino_cache


COORDS = ("dual_score", "task_minus_native", "reference_qwen", "reference_dino_cls", "local_minus_cls")
RIDGE = .10
TRIANGLE = torch.triu_indices(len(COORDS), len(COORDS))


def regions(args, split, names, device):
    # load_inputs / dino_images already verified the digest and input scope of this archive.
    v = load_tensor(dino_cache(args, split))
    index = {n: j for j, n in enumerate(v["ids"])}
    value = v["regions"]
    if (set(index) != set(names) or len(index) != len(v["ids"]) or value.shape != (len(index), 4, 1024)):
        raise ValueError("Expected four frozen DINO regions for each original gallery image")
    value = value[[index[n] for n in names]].to(device, dtype=torch.float32)
    if not value.isfinite().all() or value.norm(dim=2).min() <= 0:
        raise ValueError("Invalid DINO region vectors")
    return F.normalize(value, dim=2)


def image_scores(reference, candidate):
    q, d, r = reference
    x, v, patches = candidate
    keep, cls = q @ x.T, d @ v.T
    # Averaging both directions also rewards coverage of the second image's regions.
    sims = (r.flatten(0, 1) @ patches.flatten(0, 1).T).reshape(len(q), 4, len(x), 4)
    local = .5 * (sims.amax(1).mean(-1) + sims.amax(3).mean(1))
    return keep, cls, local


def coordinates(parent, native, edited, keep, cls, local):
    return torch.stack([parent, edited-native, keep, cls, local-cls], -1)


def polynomial(x, center, scale):
    z = ((x - center) / scale).clamp(-3, 3)
    i, j = TRIANGLE.to(z.device)
    return torch.cat((z, z[..., i]*z[..., j]), dim=-1)


@torch.no_grad()
def examples(args, dest, root, task_dir, weight, rank, world, device):
    data, task, tokens = load_inputs(args, "train", device)
    keep, held = holdout(data.refs)
    archive = load_tensor(root / "native_fold.pt")
    if (not torch.equal(archive["fit"], keep.cpu()) or not torch.equal(archive["held"], held.cpu())
            or not torch.equal(load_tensor(task_dir / "gallery.pt")["held_rows"], held.cpu())
            or torch.isin(data.refs[keep], data.refs[held]).any()):
        raise ValueError("Both training readouts must exclude the same calibration references and their sibling queries")
    nq, ng = [F.normalize(archive[k].to(device), dim=1) for k in ("query", "gallery")]
    tq, tg = [F.normalize(v, dim=1) for v in task_vectors(task_dir, data, task, tokens, held, keep, "calibration_fit")]
    if len(nq) != len(held) or len(ng) != len(data.names):
        raise ValueError("Misaligned out-of-training native score vectors")
    x, d = data.gallery
    gallery = (F.normalize(x,dim=1), F.normalize(d,dim=1), regions(args,"train",data.names,device))
    obj = GalleryObjective(data.bench, [data.bench.queries[i] for i in held.tolist()],data.names,x)
    if not torch.equal(obj.ref, data.refs[held]):
        raise ValueError("Reference or gallery identity changed")
    cuts = torch.tensor(CUTOFFS, device=device)-1
    noise = torch.rand(len(x), generator=torch.Generator().manual_seed(42)).to(device)
    for a,b in tqdm(list(shards(len(held), 32, rank, world)), desc="Mine reference-disjoint training pairs", disable=rank!=0):
        path = shard_file(dest/"pairs",a,b,"pt")
        if path.is_file():
            continue
        ix = torch.arange(a,b,device=device)
        n, t = nq[ix]@ng.T, tq[ix]@tg.T
        parent = (1-weight)*n + weight*t
        appearance = image_scores(tuple(v[obj.ref[ix]] for v in gallery), gallery)
        xy = coordinates(parent, n, t, *appearance)
        allowed = legal_rows(obj,ix)
        pos = obj.target[ix,None]
        if not allowed.gather(1,pos).all():
            raise ValueError("Cannot train with an ineligible target")
        allowed.scatter_(1,pos,False)
        if allowed.sum(1).min() < max(CUTOFFS):
            raise ValueError("A training query lacks enough legal alternatives")
        negative = []
        for scores in (parent, n, t, *appearance):
            negative.append(scores.masked_fill(~allowed,-torch.inf).topk(max(CUTOFFS),1).indices[:,cuts])
        shifted = torch.stack([noise.roll(ref) for ref in obj.ref[ix].tolist()])
        negative.append(shifted.masked_fill(~allowed,-torch.inf).topk(16,1).indices)
        neg = torch.cat(negative,1).sort(dim=1).values
        valid = torch.ones_like(neg,dtype=torch.bool)
        valid[:,1:] = neg[:,1:] != neg[:,:-1]
        selected = torch.cat((pos,neg),1)
        pairs = xy.gather(1, selected[:,:,None].expand(-1,-1,len(COORDS)))
        if not pairs.isfinite().all() or not allowed.gather(1,neg).all():
            raise ValueError("Invalid training pair features or candidate identity")
        save_tensor(path,dict(rows=held[ix].cpu(), refs=obj.ref[ix].cpu(), pairs=pairs.cpu(), valid=valid.cpu()))
    synchronize()
    return held.cpu()


def fit(dest, held, device):
    chunks = [load_tensor(shard_file(dest/"pairs",a,b,"pt")) for a,b in shards(len(held),32)]
    if not torch.equal(torch.cat([v["rows"] for v in chunks]),held):
        raise ValueError("Incomplete or out-of-order training samples")
    x = torch.cat([v["pairs"] for v in chunks]).to(device).double()
    valid = torch.cat([v["valid"] for v in chunks]).to(device)
    refs = torch.cat([v["refs"] for v in chunks]).to(device)
    unique, inverse, counts = refs.unique(return_inverse=True, return_counts=True)
    mass = counts[inverse].double().reciprocal() / len(unique)
    neg_mass = mass[:,None] * valid / valid.sum(1,keepdim=True)
    draw = torch.cat([mass[:,None],neg_mass],1) * .5
    center = (x*draw[:,:,None]).sum((0,1))
    scale = ((x-center).square()*draw[:,:,None]).sum((0,1)).sqrt()
    if scale.min() <= 1.e-8:
        raise ValueError("An evidence axis is constant in training")
    phi = polynomial(x,center,scale)
    diffs = phi[:,1:]-phi[:,:1]
    base = (x[:,1:,0]-x[:,:1,0]) / TEMPERATURE
    weight = torch.zeros(phi.size(-1), device=device, dtype=torch.float64, requires_grad=True)
    optim = torch.optim.LBFGS([weight], max_iter=75, tolerance_grad=1.e-8, line_search_fn="strong_wolfe")
    trace = []
    def closure():
        optim.zero_grad()
        loss = (F.softplus(base + diffs @ weight)*neg_mass).sum() + .5*RIDGE*weight.square().sum()
        loss.backward()
        trace.append(float(loss.detach()))
        return loss
    optim.step(closure)
    if not weight.isfinite().all() or trace[-1] > trace[0] + 1.e-8:
        raise ValueError("Nonfinite or unconverged score boundary")
    save_tensor(dest/"boundary.pt",dict(center=center.cpu(),scale=scale.cpu(),weight=weight.detach().cpu()))
    write_json(dest/"fit.json",dict(coordinates=COORDS,parameters=weight.numel(),training_refs=len(unique),
               training_queries=len(held),unique_pairs=int(valid.sum()),ridge=RIDGE,loss_trace=trace,
               linear_then_upper_triangle=weight.detach().cpu().tolist(),
               selection="Both heads exclude these training references. Existing task and fusion scales also use them. "
                         "These are optimization data; the evaluation set is separate."))
    from matplotlib import pyplot as plt
    from runtime import atomic_file
    fig, ax = plt.subplots(figsize=(4,2.5),layout="constrained")
    ax.plot(range(len(trace)),trace)
    ax.set(xlabel="Optimizer evaluation",ylabel="Regularized pairwise loss")
    with atomic_file(dest/"fit.png","wb") as h:
        fig.savefig(h,format="png",dpi=180)
    plt.close(fig)


@torch.inference_mode()
def evaluate_boundary(args, dest, state, fused_root, weights, manifest, rank, world, device):
    bench = load_split(args.data_root,args.dataset,args.split)
    _,cfg,context,cache,native_source,ng = portable.native_inputs(args,bench,weights,manifest,rank,world,device)
    tokens,task,task_source = portable.terminal_evidence(args,bench,cfg,manifest,rank,world,device)
    x = ng[:,:2048]
    image = F.normalize(x.to(device),dim=1)
    names = list(bench.image_paths)
    index = {n:i for i,n in enumerate(names)}
    refs = torch.tensor([index[q.reference] for q in bench.queries], device=device)
    dino = portable.dino_images(args,bench,image,manifest["dino"],rank,world,device)
    gallery = image, dino, regions(args,args.split,names,device)
    data = SimpleNamespace(gallery=(image,dino),refs=refs)
    tq,tg = task_vectors(weights,data,task,tokens,torch.arange(len(refs),device=device),
                         torch.arange(manifest["train_rows"]),"full_fit")
    if all(v==0 for v in manifest["task_scales"].values()):
        tg = x
    tq,tg = tq.cpu(),tg.cpu()
    cats = {}
    for cat, ids in bench.galleries.items():
        ix = [index[n] for n in ids]
        cats[cat] = (normalized_features(ng[ix]), normalized_features(tg[ix]),tuple(v[ix] for v in gallery),
                     {n:i for i,n in enumerate(ids)})
    w, batch = manifest["task_weight"], cfg["batch_size"]
    published = (fused_root if args.split=="val" else portable.run_root(args,args.dataset)/"eval/dual_readout/test1/all")
    config = dict(dataset=args.dataset,split=args.split,scope=scope_signature(bench),protocol=PROTOCOL,
                  weights=digest_file(weights/"manifest.json"),boundary=digest_file(dest.parent/"fit/boundary.pt"),
                  native_queries=native_source,task_queries=task_source,
                  upstream=digest_file(published/("summary.json" if args.split=="val" else "complete.json")),
                  dino=digest_file(dino_cache(args,args.split).parent/"complete.json"), code=digest_file(Path(__file__)))
    with stage_directory(dest,config,args.clean,rank):
        for a,b in tqdm(list(shards(len(refs),batch,rank,world)), desc="Score complete original galleries",disable=rank!=0):
            path = shard_file(dest/"rankings",a,b,"json")
            proof = shard_file(dest/"parent_scores_sha256",a,b,"json")
            if path.exists() and proof.exists():
                continue
            rows = bench.queries[a:b]
            part = load_tensor(shard_file(cache,a,b,"pt"))
            if part["ids"] != [q.key for q in rows]:
                raise ValueError("Native query order changed")
            nq,qt = normalized_features(part["features"]),normalized_features(tq[a:b])
            parents = read_json(shard_file(published/"rankings",a,b,"json"))
            if bench.split=="val":
                parents = parents["fused"]
            output = [None]*len(rows)
            checksums = [None]*len(rows)
            for c in dict.fromkeys(q.category for q in rows):
                take = [i for i,q in enumerate(rows) if q.category==c]
                gn,gt,g,order = cats[c]
                n,t = nq[take]@gn.T,qt[take]@gt.T
                parent = n if w==0 else t if w==1 else np.float32(1-w)*n+np.float32(w)*t
                p,ns,ts = (torch.from_numpy(v).to(device) for v in (parent,n,t))
                look = image_scores(tuple(v[refs[a:b][take]] for v in gallery),g)
                xy = coordinates(p,ns,ts,*look)
                change = polynomial(xy,state["center"],state["scale"]) @ state["weight"]
                scores = (p+TEMPERATURE*change).cpu().numpy()
                for j,i in enumerate(take):
                    original = rank_query(rows[i],bench.galleries[c],parent[j],order)
                    if original != parents[i]:
                        raise ValueError(f"Parent rank differs for original official query {rows[i].key}")
                    checksums[i] = [rows[i].key,sha256(parent[j].tobytes(order="C")).hexdigest()]
                    output[i] = rank_query(rows[i],bench.galleries[c],scores[j],order)
            write_json(path,output)
            write_json(proof,checksums)
        synchronize()
        if rank==0:
            old,new = [],[]
            for a,b in shards(len(refs),batch):
                previous = read_json(shard_file(published/"rankings",a,b,"json"))
                old.extend(previous["fused"] if bench.split=="val" else previous)
                new.extend(read_json(shard_file(dest/"rankings",a,b,"json")))
            if [r["key"] for r in new] != [q.key for q in bench.queries]:
                raise ValueError("Incomplete final rankings")
            result = dict(scope=config["scope"],queries=len(new),parent_exact_rows=len(new),protocol=PROTOCOL)
            if bench.split=="val":
                parent_metric = summarize(args.dataset,old)["metrics"]
                if parent_metric != read_json(published/"summary.json")["metrics"]["fused"]:
                    raise ValueError("Parent aggregate no longer matches its published result")
                result.update(parent=parent_metric,metrics=summarize(args.dataset,new)["metrics"],
                              paired=effects(bench,new,old),cutoffs=paired_cutoffs(args.dataset,old,new))
            else:
                write_results(bench,"sr_lka",new,dest,dict(context,method_label="SR-LKA candidate boundary"),None)
                result["submission_sha256"] = portable.verified_test_exports(bench,dest,batch,result,new)
            write_json(dest/"summary.json",result)
            print(result,flush=True)


def run(args, rank, world, device):
    base = args.runs/"_checks"
    root, task = (base/key/args.dataset for key in ("platonic_dual_readout","platonic_task_edit_head"))
    dest = base/"platonic_candidate_boundary"/args.dataset
    weights, manifest = portable.package(args,rank)
    setup = dict(dataset=args.dataset,seed=42,ridge=RIDGE,temperature=TEMPERATURE,source=digest_file(Path(__file__)),
                 task_fold=digest_file(task/"calibration_fit/head.pt"),native_fold=digest_file(root/"native_fold.pt"),
                 task_frame=digest_file(task/"gallery.pt"),dual_calibration=digest_file(root/"calibration.json"),
                 native_model=manifest["files"]["adapter.pt"],dino=digest_file(dino_cache(args,"train").parent/"complete.json"))
    training = dest/"fit"
    with stage_directory(training,setup,args.clean,rank):
        if not (training/"fit.png").exists() or not (training/"fit.json").exists() or not (training/"boundary.pt").exists():
            held = examples(args,training,root,task,manifest["task_weight"],rank,world,device)
            if rank==0:
                fit(training,held,device)
    state = {k:v.to(device,dtype=torch.float32) for k,v in load_tensor(training/"boundary.pt").items()}
    evaluate_boundary(args,dest/args.split,state,root,weights,manifest,rank,world,device)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=("fashioniq","cirr"),required=True)
    p.add_argument("--split",choices=("val","test1"),default="val")
    p.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    p.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    p.add_argument("--model-path",type=Path,default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    p.add_argument("--dino-model",type=Path,default=Path("../DINO/dinov3-vitl16-pretrain-lvd1689m"))
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--clean",action="store_true")
    p.set_defaults(native_batch=8,clean_queries=False)
    args=p.parse_args()
    if args.split=="test1" and args.dataset!="cirr":
        p.error("CIRR alone has blind test1 inputs")
    with distributed() as runtime:
        run(args,*runtime)
