"""Fuse complete default- and task-instruction scores with one training-reference-calibrated weight."""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from tqdm import tqdm

from gallery_cache import shard_file, shards
from metrics import PROTOCOL, normalized_features, rank_query, scope_signature, summarize
from runtime import digest_file, distributed, read_json, save_tensor, stage_directory, synchronize, write_json
from sr_lka.dual_view import TextViewHead
from sr_lka.experiments.gallery_metric import paired_cutoffs
from sr_lka.experiments.plot_location_evidence import effects
from sr_lka.features import load_tensor
from sr_lka.gallery_objective import GalleryObjective
from sr_lka.location import TargetLocation
from sr_lka.model import WeightedPlane
from sr_lka.platonic.assignment_inference import prepare_native
from sr_lka.platonic.raw_verify import official_gallery, query_cache
from sr_lka.platonic.requery_words import train_stage
from sr_lka.platonic.target_prior import token_inputs
from sr_lka.platonic.task_edit_head import EditReadout, correction, holdout, load_inputs, locations
from sr_lka.platonic.transfer import native_stage, whiten


CUTOFFS = (1, 2, 4, 8, 16, 32, 64)
GRID = tuple(i / 50 for i in range(51))
TEMPERATURE = .05


def native_query(words, view, location, f, image, text, refs, projected, basis, z, rows, p):
    ref = refs[rows]
    q0 = f.query[rows]
    w = words.pool_edit(q0, image[ref], *f.batch(rows))
    q = F.normalize(words.plane(q0, image[ref], w), dim=1)
    unit = F.normalize(w, dim=1)
    v = p["beta"] * view.weights(unit, text[rows], projected[ref])
    loc = (p["weight"] / math.sqrt(p["width"])) * location(unit, text[rows], z[ref])
    return torch.cat((q + loc @ basis.T, v, torch.zeros_like(v[:, :1])), 1)


def native_fold(args, dest, data, f, keep, held, rank, world, device):
    # Refit the native endpoint with the original three training stages and the exact task-head fit IDs.
    image, text = data.gallery[0], data.keys[1]
    p = load_tensor(native_stage(args)/"adapter.pt")["model_args"]
    obj = GalleryObjective(data.bench, [data.bench.queries[i] for i in keep.tolist()], data.names, image)
    if not torch.equal(data.refs[keep], obj.ref):
        raise ValueError("Native refit and task head use different reference IDs")
    torch.manual_seed(42)
    words = WeightedPlane(2048, p["dim"], p["score_width"]).to(device)
    def score_words(local):
        ix = keep[local]
        return words(f.query[ix], image[obj.ref[local]], *f.batch(ix)) @ image.T
    train_stage(words, score_words, obj, dest/"words", "global", rank, world)
    with torch.no_grad():
        qs, edits = [], []
        for ix in keep.split(128):
            ref = image[data.refs[ix]]
            w = words.pool_edit(f.query[ix], ref, *f.batch(ix))
            qs.append(F.normalize(words.plane(f.query[ix], ref, w), dim=1))
            edits.append(F.normalize(w, dim=1))
        q, edit = torch.cat(qs), torch.cat(edits)
    torch.manual_seed(42)
    view = TextViewHead(2048, p["rank"]).to(device)
    def score_views(local):
        v = view.visual(image)
        h = p["beta"] * view.weights(edit[local], text[keep[local]], v[obj.ref[local]])
        return q[local] @ image.T + h @ v.T
    train_stage(view, score_views, obj, dest/"views", "view", rank, world)
    with torch.no_grad():
        v = view.visual(image)
        h = p["beta"] * view.weights(edit, text[keep], v[obj.ref])
        qbase, gbase = torch.cat((q, h), 1), torch.cat((image, v), 1)
        center, basis = whiten(image, p["width"])
        z = image @ basis - center @ basis
    torch.manual_seed(42)
    loc = TargetLocation(2048, p["width"]).to(device)
    def score_location(local):
        h = (p["weight"] / math.sqrt(p["width"])) * loc(edit[local], text[keep[local]], z[obj.ref[local]])
        return qbase[local] @ gbase.T + h @ z.T
    train_stage(loc, score_location, obj, dest/"location", "view", rank, world)
    with torch.no_grad():
        vectors = torch.cat([native_query(words, view, loc, f, image, text, data.refs, v, basis, z, ix, p)
                             for ix in held.split(128)])
        pad = (1 - v.square().sum(1, keepdim=True)).clamp_min(0).sqrt()
        gallery = torch.cat((image, v, pad), 1)
        if rank == 0:
            save_tensor(dest/"native_fold.pt", dict(fit=keep.cpu(), held=held.cpu(),
                        query=vectors.cpu(), gallery=gallery.cpu()))
    synchronize()


@torch.no_grad()
def task_vectors(parent, data, task, tokens, rows, model_rows, split):
    frame = load_tensor(parent/"gallery.pt")
    if frame["projection"] != tokens.projection_sha256:
        raise ValueError("The task-word projection no longer matches its fitted coordinates")
    state = load_tensor(parent/split/"head.pt")
    if not torch.equal(state["rows"], model_rows.cpu()):
        raise ValueError("Incorrect training partition for the task-instruction head")
    mix = read_json(parent/"calibration.json")
    a, b = mix["qwen"], mix["location"]
    x = data.gallery[0]
    if a == 0 and b == 0:
        return task[rows], x
    z = locations(data.gallery, frame["pca"])
    head = EditReadout(*state["spec"]).to(x.device).eval()
    head.load_state_dict(state["weights"])
    vectors = []
    for ix in rows.split(128):
        dq, dz = correction(head, task, tokens, data, z, ix)
        vectors.append(torch.cat((task[ix] + a*dq, b*dz), 1))
    return torch.cat(vectors), torch.cat((x, z), 1)


def calibrate(args, dest, parent, rank, world, device):
    data, task, tokens = load_inputs(args, "train", device)
    keep, held = holdout(data.refs)
    if (not torch.equal(load_tensor(parent/"gallery.pt")["held_rows"], held.cpu())
            or torch.isin(data.refs[keep], data.refs[held]).any()):
        raise ValueError("Both heads must exclude the same held-out reference images and all their edits")
    fold = dest/"native_fold.pt"
    if not fold.is_file():
        native_fold(args, dest, data, token_inputs(args,data,"train"), keep, held, rank, world, device)
    old = load_tensor(fold)
    if not torch.equal(old["fit"],keep.cpu()) or not torch.equal(old["held"],held.cpu()):
        raise ValueError("Native fold has different fit or held-out rows")
    q0, x0 = (F.normalize(old[k].to(device),dim=1) for k in ("query","gallery"))
    qt, xt = (F.normalize(v,dim=1) for v in task_vectors(parent,data,task,tokens,held,keep,"calibration_fit"))
    obj = GalleryObjective(data.bench, [data.bench.queries[i] for i in held.tolist()], data.names, data.gallery[0])
    refs, inv, counts = obj.ref.unique(return_inverse=True,return_counts=True)
    mass = counts[inv].double().reciprocal() / len(refs)
    ks = torch.tensor(CUTOFFS,device=device)
    losses = torch.zeros(len(GRID), dtype=torch.float64, device=device)
    ranks = torch.zeros(len(GRID),len(held), dtype=torch.int32, device=device)
    cols = torch.arange(len(data.names),device=device)
    for a,b in tqdm(list(shards(len(held),32,rank,world)), desc="Calibrate on held training references",disable=rank!=0):
        ix = torch.arange(a,b,device=device)
        native, edited = q0[ix] @ x0.T, qt[ix] @ xt.T
        legal = obj.allowed[obj.category[ix]]
        banned = obj.blocked[ix]
        r,c = torch.where(banned >= 0)
        legal[r,banned[r,c]] = False
        gt = obj.target[ix,None]
        if not legal.gather(1,gt).all():
            raise ValueError("Calibration target is excluded by the training protocol")
        legal.scatter_(1,gt,False)
        if legal.sum(1).min() < max(CUTOFFS):
            raise ValueError("The calibration gallery must contain at least 64 legal negatives per query")
        for i,w in enumerate(GRID):
            s = (1-w)*native + w*edited
            positive = s.gather(1,gt)
            negative = s.masked_fill(~legal,-torch.inf)
            hardest = negative.topk(max(CUTOFFS),dim=1).values[:,ks-1]
            # Patel et al. (CVPR 2022) motivate rank-aware training. This is a distinct
            # multi-cutoff margin, using the exact kth legal negative at each weight.
            # https://openaccess.thecvf.com/content/CVPR2022/html/Patel_Recallk_Surrogate_Loss_With_Large_Batches_and_Similarity_Mixup_CVPR_2022_paper.html
            loss = F.softplus((hardest-positive)/TEMPERATURE).mean(1)
            losses[i] += (mass[ix] * loss).sum()
            ranks[i,ix] = (1 + (negative>positive).sum(1)
                             + ((negative==positive) & (cols[None,:] < gt)).sum(1)).int()
    if world > 1:
        dist.all_reduce(losses)
        dist.all_reduce(ranks)
    if rank == 0:
        if not losses.isfinite().all() or ranks.min() < 1:
            raise ValueError("Incomplete held-out calibration scores")
        best = int(losses.argmin())
        rr = ranks.cpu()
        save_tensor(dest/"heldout_ranks.pt",dict(rows=held.cpu(),refs=obj.ref.cpu(),weights=GRID,ranks=rr))
        reports = [dict(task_weight=w,loss=float(losses[i]),recall={
            str(k):float(100*((ranks[i] <= k)*mass).sum()) for k in CUTOFFS}) for i,w in enumerate(GRID)]
        write_json(dest/"calibration.json",dict(task_weight=GRID[best],loss=float(losses[best]),grid=reports,
                   train_rows=len(data.refs), held_rows=len(held), held_references=len(refs), cutoffs=CUTOFFS,
                   task_scales={k:read_json(parent/"calibration.json")[k] for k in ("qwen","location")},
                   note="Both prediction heads exclude these references; the existing task correction scales and this mixing weight share this training calibration set. Held-out ranks describe fitting, not independent test performance."))
    synchronize()


@torch.inference_mode()
def validate(args, dest, parent, rank, world, device):
    data, task, tokens = load_inputs(args,"val",device)
    bench = data.bench
    formal, cfg, context = prepare_native(args,bench,native_stage(args),rank,world,device)
    published = read_json(parent/"summary.json")
    if not published["native_parity"] or published["scope"] != scope_signature(bench) or published["protocol"] != PROTOCOL:
        raise ValueError("Task-head results must cover the original full validation protocol")
    native_cache = args.runs/"../assets/qwen/native_queries"/args.dataset/"queries"
    adapter = native_stage(args)/"adapter.pt"
    query_cache(args,bench,cfg,adapter,native_cache,rank,world,device)
    width = load_tensor(adapter)["model_args"]["rank"]
    native_gallery = official_gallery(bench,formal.parent/"gallery_cache",cfg,2048+width+1)
    x = native_gallery[:,:2048]
    data.gallery = (F.normalize(x.to(device),dim=1),data.gallery[1])
    fit = read_json(dest/"calibration.json")
    w = fit["task_weight"]
    qt, gt = task_vectors(parent,data,task,tokens,torch.arange(len(task),device=device),
                          torch.arange(fit["train_rows"]), "full_fit")
    if all(v == 0 for v in fit["task_scales"].values()):
        gt = x  # Match the task head's direct single-block path and original normalization.
    qt,gt = qt.cpu(),gt.cpu()
    positions = {n:i for i,n in enumerate(data.names)}
    cols = {c:[positions[n] for n in names] for c,names in bench.galleries.items()}
    indices = {c:{n:i for i,n in enumerate(names)} for c,names in bench.galleries.items()}
    galleries = {c:(normalized_features(native_gallery[ix]),normalized_features(gt[ix])) for c,ix in cols.items()}
    batch = cfg["batch_size"]
    for a,b in tqdm(list(shards(len(task),batch,rank,world)),desc="Rank native, task and fused scores",disable=rank!=0):
        out = shard_file(dest/"rankings",a,b,"json")
        if out.is_file():
            continue
        queries = bench.queries[a:b]
        part = load_tensor(shard_file(native_cache,a,b,"pt"))
        if part["ids"] != [q.key for q in queries]:
            raise ValueError(f"Native query shard differs at {a}")
        left, right = normalized_features(part["features"]), normalized_features(qt[a:b])
        results = {k:[None]*len(queries) for k in ("native","task","fused")}
        for c in dict.fromkeys(q.category for q in queries):
            ix = [i for i,q in enumerate(queries) if q.category==c]
            nscore, tscore = left[ix] @ galleries[c][0].T, right[ix] @ galleries[c][1].T
            fused = nscore if w==0 else tscore if w==1 else np.float32(1-w)*nscore + np.float32(w)*tscore
            for key, scores in (("native",nscore),("task",tscore),("fused",fused)):
                for j,s in zip(ix,scores,strict=True):
                    results[key][j] = rank_query(queries[j],bench.galleries[c],s,indices[c])
        write_json(out,results)
    synchronize()
    if rank == 0:
        all_ranks = {k:[] for k in ("native","task","fused")}
        for a,b in shards(len(task),batch):
            part = read_json(shard_file(dest/"rankings",a,b,"json"))
            for k, archive in (("native",formal),("task",parent)):
                if part[k] != read_json(shard_file(archive/"rankings",a,b,"json")):
                    raise ValueError(f"Published {k} per-query parity failed at {a}:{b}")
            if [r["key"] for r in part["fused"]] != [q.key for q in bench.queries[a:b]]:
                raise ValueError(f"Fused query identities differ at {a}:{b}")
            for k in all_ranks:
                all_ranks[k].extend(part[k])
        metrics = {k:summarize(args.dataset,v)["metrics"] for k,v in all_ranks.items()}
        if metrics["native"] != published["native"] or metrics["task"] != published["metrics"]:
            raise ValueError("Recomputed score endpoints differ from published validation metrics")
        comparisons = {k:dict(paired=effects(bench,all_ranks["fused"],all_ranks[k]),
                           cutoffs=paired_cutoffs(args.dataset,all_ranks[k],all_ranks["fused"])) for k in ("native","task")}
        report = dict(protocol=PROTOCOL,scope=context["scope_sha256"],queries=len(task),task_weight=w,
                      native_parity=True,task_parity=True,metrics=metrics,comparisons=comparisons)
        write_json(dest/"summary.json", report)
        print(args.dataset,report,flush=True)


def run(args, rank, world, device):
    parent = args.runs/"_checks/platonic_task_edit_head"/args.dataset
    dest = args.runs/"_checks/platonic_dual_readout"/args.dataset
    cfg = {}
    if rank == 0:
        cfg = dict(dataset=args.dataset,protocol=PROTOCOL,seed=42,cutoffs=list(CUTOFFS),temperature=TEMPERATURE,
                   weights=list(GRID),source=digest_file(Path(__file__)),native=digest_file(native_stage(args)/"adapter.pt"),
                   task={f:digest_file(parent/f) for f in ("config.json","gallery.pt","calibration_fit/head.pt",
                         "full_fit/head.pt","calibration.json","summary.json")})
        trained = read_json(parent/"config.json")
        if trained["dataset"] != args.dataset or trained["native"] != cfg["native"] or trained["train_limit"] != 0:
            raise ValueError("Expected the published full-data task head and corresponding native model")
    with stage_directory(dest,cfg,args.clean,rank):
        if (dest/"summary.json").is_file():
            if rank == 0:
                print(read_json(dest/"summary.json"),flush=True)
            return
        if not (dest/"calibration.json").is_file():
            calibrate(args,dest,parent,rank,world,device)
        validate(args,dest,parent,rank,world,device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",required=True,choices=("fashioniq","cirr"))
    parser.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    parser.add_argument("--model-path",type=Path,default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    parser.add_argument("--clean",action="store_true")
    parser.set_defaults(split="val",clean_queries=False)
    args = parser.parse_args()
    with distributed() as setup:
        run(args,*setup)
