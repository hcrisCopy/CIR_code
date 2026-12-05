"""Calibrate how much of the dual readout's global task prompt can be replaced by a shorter instruction."""

import argparse
from collections import defaultdict
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm

from data import load_split
from gallery_cache import shard_file, shards
from metrics import PROTOCOL, normalized_features, rank_query, scope_signature, summarize
from runtime import atomic_file, digest_file, distributed, read_json, save_tensor, stage_directory, synchronize, write_json
from sr_lka.experiments.gallery_metric import paired_cutoffs
from sr_lka.experiments.plot_location_evidence import effects
from sr_lka.features import load_tensor
from sr_lka.gallery_objective import GalleryObjective
from sr_lka.platonic import prompt_agreement as prompts
from sr_lka.platonic.assignment_inference import prepare_native
from sr_lka.platonic.dual_readout import task_vectors
from sr_lka.platonic.intent_examples import check_vectors
from sr_lka.platonic.kernel_target import group_folds
from sr_lka.platonic.raw_verify import official_gallery
from sr_lka.platonic.target_intent import read_vectors
from sr_lka.platonic.task_edit_head import holdout, load_inputs
from sr_lka.platonic.transfer import native_stage


MIN_OVERLAP = 128


def read_short(args, bench):
    long, short, _ = prompts.paths(args, bench.dataset, bench.split)
    cfg = read_json(short / "config.json")
    source = read_json(long / "config.json")
    all_rows, positions = prompts.selection(bench, args.references)
    rows = [all_rows[i] for i in positions]
    if (cfg["prompt"] != prompts.SHORT or cfg["rows"] != rows or cfg["original"] != source
            or source["split"] != bench.split or source["dataset"] != bench.dataset
            or source["scope"] != scope_signature(bench)
            or source["model"] != read_json(native_stage(args) / "config.json")["base_model"]):
        raise ValueError("Short and long prompts must use identical original pixels, queries and checkpoint")
    vectors = read_vectors(short, bench, rows)
    check_vectors(vectors, len(rows), short)
    return rows, vectors


def calibration_queries(args, dest, bench, held, rank, world):
    available, values = read_short(args, bench)
    by_row = {r: v for r, v in zip(available, values, strict=True)}
    matched = sorted(set(held.tolist()).intersection(by_row))
    if len({bench.queries[i].reference for i in matched}) != len(matched):
        raise ValueError("Training pilot must have exactly one edit per reference")
    if len(matched) >= MIN_OVERLAP:
        return matched, torch.stack([by_row[i] for i in matched]), len(matched)
    # For a smaller pilot, complete exactly one row per held reference. Reuse every matching row.
    groups = defaultdict(list)
    for i in held.tolist():
        groups[bench.queries[i].reference].append(i)
    known = {bench.queries[i].reference for i in matched}
    rng = torch.Generator().manual_seed(42)
    missing = sorted(v[int(torch.randint(len(v), (), generator=rng))]
                     for name, v in sorted(groups.items()) if name not in known)
    packed = dest / "supplement"
    script = args.model_path / "scripts/qwen3_vl_embedding.py"
    long, _, _ = prompts.paths(args, bench.dataset, "train")
    cfg = read_json(long / "config.json")
    if digest_file(script) != cfg["official_wrapper"]:
        raise ValueError("The short-prompt supplement must use the published pilot's Qwen wrapper")
    model = None
    for a,b in tqdm(list(shards(len(missing),32,rank,world)), desc="Complete held training prompts", disable=rank!=0):
        out = shard_file(packed,a,b,"pt")
        if out.exists():
            continue
        if model is None:
            cls = runpy.run_path(str(script))["Qwen3VLEmbedder"]
            model = cls(str(args.model_path), local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa")
        sample = [bench.queries[i] for i in missing[a:b]]
        vectors = torch.cat([prompts.encode_short(model,bench,sample[u:v]) for u,v in shards(len(sample), cfg["batch"])])
        save_tensor(out, dict(rows=missing[a:b], keys=[q.key for q in sample], vectors=vectors))
    synchronize()
    for a,b in shards(len(missing),32):
        out = shard_file(packed,a,b,"pt")
        p = load_tensor(out)
        if p["rows"] != missing[a:b] or p["keys"] != [bench.queries[i].key for i in missing[a:b]]:
            raise ValueError(f"Wrong supplementary short-prompt rows at {out}")
        check_vectors(p["vectors"], b-a, out)
        by_row.update(zip(missing[a:b], p["vectors"], strict=True))
    rows = sorted(matched + missing)
    return rows, torch.stack([by_row[i] for i in rows]), len(matched)


def restrict_margins(left, right, legal, target):
    # The union of both endpoints' hardest legal negatives keeps the calibration focused on retrievable confusions.
    gt = target[:,None]
    if not legal.gather(1,gt).all():
        raise ValueError("Held-out training target masked from its own pool")
    legal.scatter_(1,gt,False)
    if legal.sum(1).min() < prompts.HARD:
        raise ValueError("Too few legal training negatives")
    negatives = torch.cat([s.masked_fill(~legal,-torch.inf).topk(prompts.HARD,dim=1).indices for s in (left,right)],1)
    ids = negatives.sort(1).values
    unique = F.pad(ids[:,1:] != ids[:,:-1], (1,0), value=True)
    return [F.pad((s.gather(1,ids) - s.gather(1,gt)) / prompts.TEMP, (1,0)).cpu() for s in (left,right)] + [
        F.pad(unique, (1,0), value=True).cpu()]


def calibrate(args, dest, dual, head, rank, world, device):
    data, task, tokens = load_inputs(args, "train", device)
    keep, held = holdout(data.refs)
    fold = load_tensor(dual / "native_fold.pt")
    if (not torch.equal(fold["fit"],keep.cpu()) or not torch.equal(fold["held"],held.cpu())
            or not torch.equal(load_tensor(head/"gallery.pt")["held_rows"],held.cpu())
            or torch.isin(data.refs[keep],data.refs[held]).any()):
        raise ValueError("The two fitted heads must exclude every calibration reference and all its edits")
    rows, short, overlap = calibration_queries(args,dest,data.bench,held,rank,world)
    if rank != 0:
        return
    pos = {int(r):i for i,r in enumerate(held.tolist())}
    r = torch.tensor(rows,device=device)
    qn = F.normalize(fold["query"][[pos[i] for i in rows]].to(device),dim=1)
    gn = F.normalize(fold["gallery"].to(device),dim=1)
    qt, gt = task_vectors(head,data,task,tokens,r,keep,"calibration_fit")
    gallery = F.normalize(gt,dim=1)
    corrected_words = F.normalize(qt,dim=1)
    # Replace only q_long in the numerator. Freeze the original cosine divisor, native score and trained word terms.
    # At zero replacement the original dual-readout score is exactly recovered for every candidate.
    direction = (short.to(device) - task[r]) / qt.norm(dim=1,keepdim=True)
    w = read_json(dual/"calibration.json")["task_weight"]
    obj = GalleryObjective(data.bench,[data.bench.queries[i] for i in rows],data.names,data.gallery[0])
    records = []
    for ix in tqdm(torch.arange(len(rows),device=device).split(32),desc="Calibrate short-prompt evidence on training refs"):
        base = (1-w) * (qn[ix] @ gn.T) + w * (corrected_words[ix] @ gallery.T)
        short_prior = base + w * (direction[ix] @ gallery[:,:2048].T)
        records.append(restrict_margins(base,short_prior,prompts.legal_rows(obj,ix),obj.target[ix]))
    margins = tuple(torch.cat(x) for x in zip(*records,strict=True))
    parent_m, short_m, mask = margins
    def estimate(which):
        if not (parent_m[which] != short_m[which]).any():
            return 0., [(0.,float(parent_m[which].masked_fill(~mask[which],-torch.inf).logsumexp(1).mean()))]
        return prompts.fit_weight(margins,which)
    folds = group_folds(obj.ref).cpu()
    all_rows = torch.ones(len(rows),dtype=torch.bool)
    alpha, trace = estimate(all_rows)
    held_weights = torch.empty(len(rows))
    fold_weights = []
    for k in range(3):
        est, _ = estimate(folds!=k)
        held_weights[folds==k] = est
        fold_weights.append(est)
    def nll(values):
        return float(values.masked_fill(~mask,-torch.inf).logsumexp(1).mean())
    report = dict(short_fraction=alpha, task_weight=w, references=len(rows), pilot_overlap=overlap,
                  supplement=len(rows)-overlap, held_references_total=int(data.refs[held].unique().numel()),
                  fold_short_fractions=fold_weights, nll_parent=nll(parent_m),
                  nll_new_crossfit=nll(torch.lerp(parent_m,short_m,held_weights[:,None])),
                  nll_fit=nll(torch.lerp(parent_m,short_m,alpha)), nll_full_replacement=nll(short_m),
                  scope="Both heads exclude all these training references. Parent mixing/scales used the original "
                        "training holdout. Only the additional short fraction is cross-fitted here.")
    save_tensor(dest/"calibration_rows.pt",dict(rows=r.cpu(),keys=[data.bench.queries[i].key for i in rows],
                folds=folds,held_short_weights=held_weights,margins=margins))
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    fig, ax = plt.subplots(figsize=(5,3),layout="constrained")
    x,y = zip(*sorted(trace))
    ax.plot(x,y,".-")
    ax.set(xlabel="Fraction of global long-prompt evidence replaced",ylabel="Training candidate NLL")
    with atomic_file(dest/"calibration.png","wb") as stream:
        fig.savefig(stream,format="png",dpi=140)
    plt.close(fig)
    write_json(dest/"calibration.json",report)
    print("Training calibration",report,flush=True)


def validate(args, dest, dual, head, rank, world, device):
    data, task, tokens = load_inputs(args,"val",device)
    bench = data.bench
    short_dir = prompts.paths(args,args.dataset,"val")[1]
    if not (short_dir/"complete.json").is_file():
        prompts.cache(SimpleNamespace(**{**vars(args),"clean":False}),bench,rank,world)
    rows, short = read_short(args,bench)
    official, cfg, context = prepare_native(args,bench,native_stage(args),rank,world,device)
    report = read_json(dual/"summary.json")
    if (report["protocol"] != PROTOCOL or report["scope"] != scope_signature(bench)
            or not report["native_parity"] or not report["task_parity"] or context["partial"]
            or rows != list(range(bench.total_queries)) or data.names != list(bench.image_paths)):
        raise ValueError("Validation requires the original complete ranked dual readout and gallery order")
    raw = args.runs/"../assets/qwen/native_queries"/args.dataset/"queries"
    width = load_tensor(native_stage(args)/"adapter.pt")["model_args"]["rank"]
    gn = official_gallery(bench,official.parent/"gallery_cache",cfg,2048+width+1)
    x = gn[:,:2048]
    data.gallery = (F.normalize(x.to(device),dim=1),data.gallery[1])
    old = read_json(dual/"calibration.json")
    qt, gt = task_vectors(head,data,task,tokens,torch.arange(len(task),device=device),
                          torch.arange(old["train_rows"]),"full_fit")
    if all(v==0 for v in old["task_scales"].values()):
        gt = x
    qt, gt = qt.cpu(), gt.cpu()
    pos = {n:i for i,n in enumerate(data.names)}
    cols = {c:[pos[n] for n in names] for c,names in bench.galleries.items()}
    index = {c:{n:i for i,n in enumerate(names)} for c,names in bench.galleries.items()}
    tables = {c:(normalized_features(gn[ix]),normalized_features(gt[ix])) for c,ix in cols.items()}
    norms = np.asarray([np.linalg.norm(q) for q in qt.numpy()],dtype=np.float32)[:,None]
    dq = (short-task.cpu()).numpy() / norms
    calibration = read_json(dest/"calibration.json")
    w, alpha = old["task_weight"], calibration["short_fraction"]
    if w != calibration["task_weight"] or w != report["task_weight"]:
        raise ValueError("The original dual-readout calibration coefficient changed")
    result_dir = dest/"val"
    stamp = dict(scope=report["scope"],protocol=PROTOCOL,short=digest_file(short_dir/"complete.json"),
                 parent=digest_file(dual/"summary.json"),calibration=digest_file(dest/"calibration.json"))
    with stage_directory(result_dir,stamp,False,rank):
        batch = cfg["batch_size"]
        for a,b in tqdm(list(shards(len(rows),batch,rank,world)),desc="Rank full original validation galleries",disable=rank!=0):
            path = shard_file(result_dir/"rankings",a,b,"json")
            if path.exists():
                continue
            queries = bench.queries[a:b]
            source = load_tensor(shard_file(raw,a,b,"pt"))
            if source["ids"] != [q.key for q in queries]:
                raise ValueError(f"Native query shard identities differ at {a}")
            qn, qw = normalized_features(source["features"]), normalized_features(qt[a:b])
            parent_rows, new_rows = [None]*(b-a), [None]*(b-a)
            for c in dict.fromkeys(q.category for q in queries):
                ix = [i for i,q in enumerate(queries) if q.category==c]
                n, t = tables[c]
                left, right = qn[ix] @ n.T, qw[ix] @ t.T
                parent = left if w==0 else right if w==1 else np.float32(1-w)*left + np.float32(w)*right
                new = parent if alpha*w==0 else parent + np.float32(alpha*w) * (dq[a:b][ix] @ t[:,:2048].T)
                for j, i in enumerate(ix):
                    parent_rows[i] = rank_query(queries[i],bench.galleries[c],parent[j],index[c])
                    new_rows[i] = rank_query(queries[i],bench.galleries[c],new[j],index[c])
            archive = read_json(shard_file(dual/"rankings",a,b,"json"))["fused"]
            if parent_rows != archive:
                raise ValueError(f"Complete parent per-query ranks do not reproduce at {a}:{b}")
            write_json(path,dict(parent=parent_rows,new=new_rows))
        synchronize()
        if rank==0:
            parents, fresh = [], []
            for a,b in shards(len(rows),batch):
                part = read_json(shard_file(result_dir/"rankings",a,b,"json"))
                archived = read_json(shard_file(dual/"rankings",a,b,"json"))["fused"]
                if part["parent"] != archived or [r["key"] for r in part["new"]] != [q.key for q in bench.queries[a:b]]:
                    raise ValueError(f"Saved ranked rows disagree at {a}:{b}")
                parents.extend(archived)
                fresh.extend(part["new"])
            baseline = summarize(args.dataset,parents)["metrics"]
            if baseline != report["metrics"]["fused"]:
                raise ValueError("Original validation metrics do not reproduce")
            result = dict(dataset=args.dataset,split="val",protocol=PROTOCOL,scope=report["scope"],queries=len(rows),
                          short_fraction=alpha,task_weight=w,parent_parity=True,parent=baseline,
                          metrics=summarize(args.dataset,fresh)["metrics"],paired=effects(bench,fresh,parents),
                          changes=paired_cutoffs(args.dataset,parents,fresh))
            write_json(dest/"summary.json",result)
            print(args.dataset,result,flush=True)


@torch.inference_mode()
def run(args, rank, world, device):
    root = args.runs/"_checks"
    dual = root/"platonic_dual_readout"/args.dataset
    head = root/"platonic_task_edit_head"/args.dataset
    dest = root/"platonic_short_readout"/args.dataset
    paths = [d for d in (root/"platonic_prompt_agreement/short_queries"/args.dataset).glob("references-*")
             if (d/"complete.json").is_file()]
    if not paths:
        raise FileNotFoundError("Complete the training short-prompt pilot before calibrating the dual readout")
    args.references = max(int(d.name.split("-")[-1]) for d in paths)
    pilot = prompts.paths(args,args.dataset,"train")[1]
    config = {}
    if rank==0:
        parent = read_json(dual/"config.json")
        ckpts = {p:digest_file(head/p) for p in parent["task"]}
        if (ckpts!=parent["task"] or parent["native"]!=digest_file(native_stage(args)/"adapter.pt")
                or read_json(head/"config.json")["train_limit"] != 0):
            raise ValueError("The archived dual readout and original task/native endpoints differ")
        config = dict(dataset=args.dataset,protocol=PROTOCOL,source=digest_file(Path(__file__)),parent=parent,
                      native_fold=digest_file(dual/"native_fold.pt"),mix=digest_file(dual/"calibration.json"),
                      pilot=digest_file(pilot/"complete.json"),pilot_config=digest_file(pilot/"config.json"),
                      min_overlap=MIN_OVERLAP,hard=prompts.HARD,temperature=prompts.TEMP,seed=42)
    with stage_directory(dest,config,args.clean,rank):
        if (dest/"summary.json").is_file():
            if rank==0:
                print(read_json(dest/"summary.json"),flush=True)
            return
        if not (dest/"calibration.json").is_file():
            calibrate(args,dest,dual,head,rank,world,device)
        synchronize()
        validate(args,dest,dual,head,rank,world,device)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset",required=True,choices=("fashioniq","cirr"))
    cli.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    cli.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    cli.add_argument("--model-path",type=Path,default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    cli.add_argument("--clean",action="store_true")
    cli.set_defaults(split="val")
    args = cli.parse_args()
    with distributed() as runtime:
        run(args,*runtime)
