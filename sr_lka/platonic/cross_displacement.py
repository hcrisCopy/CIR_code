"""Test whether cross-system displacement consistency carries retrieval signal.

Plato's representation hypothesis, read as a statement about *changes* rather than
content: if V(x) ~ W D(x) for images x, then V(t) - V(r) ~ W (D(t) - D(r)) for a
reference/target pair. The previous audit established that this holds across folds
(cos 0.65 vs a 0.004 shuffle baseline), but it also established that displacements
are high-dimensional and cannot be quantised into prototypes.

This module asks the question that decides whether the relation is usable at all:
does a candidate's *own* consistency,

    csd(c) = cos( W (D(c) - D(r)) , V(c) - V(r) )

rank the target higher than the rest of the gallery, without any text, any
training, and without consulting the target? A candidate whose displacement
reproduces across two independent representations is moving for a reason; one
whose displacement only exists in the language-aligned space is an artefact.

Controls are mandatory here, because a consistency score can be trivially high for
candidates that simply moved a lot. Every arm is therefore scored alongside the
raw move magnitude, a shuffled-fit W, and the two single-system displacements.
"""

import argparse
import zlib
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm

from data import load_split
from metrics import rank_query, summarize
from runtime import distributed, write_json
from sr_lka.features import load_tensor
from sr_lka.platonic.assignment_inference import prepare_native
from sr_lka.platonic.raw_verify import official_gallery
from sr_lka.platonic.transfer import dino_cache, native_stage


FOLDS = 5
RIDGE = 1e-2
# Below this squared chord a displacement is numerically absent; scores there are the
# neutral 0 rather than the ratio of two vanishing quantities.
DEGENERATE = 1e-6
ARMS = ("csd", "csd_perm", "move", "qwen_dir_target", "dino_dir_target")
# Strata for the move-matched control: a consistency score that merely restates "this
# candidate barely moved" shows no profile inside a stratum, because the magnitude is
# held constant there.
STRATA = 5


def ridge(x, y, lam):
    mx, my = x.mean(0), y.mean(0)
    xc, yc = x - mx, y - my
    w = np.linalg.solve(xc.T @ xc + lam * np.eye(x.shape[1]), xc.T @ yc)
    return w.astype(np.float32), mx.astype(np.float32), my.astype(np.float32)


def cross_scores(src_base, src_ref, dst_base, dst_ref):
    """cos(src_x - src_r, dst_x - dst_r) for every candidate of every query.

    src_base, dst_base: (N, d) candidate features.
    src_ref, dst_ref:   (n, d) reference features, one row per query.
    Returns (N, n). Expanding the numerator keeps the candidate axis intact, so a
    whole category is scored with a handful of matrix products instead of an
    (n, N, d) intermediate.

    The reference image is itself a candidate, and for it both displacements are the
    zero vector, so the angle is undefined. Such candidates receive the neutral score
    0 instead of letting the vanishing denominator promote them to rank one.
    """
    num = ((src_base * dst_base).sum(1)[:, None]
           - src_base @ dst_ref.T
           - dst_base @ src_ref.T
           + (src_ref * dst_ref).sum(1)[None])
    src_sq = (src_base ** 2).sum(1)[:, None] - 2 * (src_base @ src_ref.T) + (src_ref ** 2).sum(1)[None]
    dst_sq = (dst_base ** 2).sum(1)[:, None] - 2 * (dst_base @ dst_ref.T) + (dst_ref ** 2).sum(1)[None]
    den = torch.sqrt(src_sq.clamp_min(0)) * torch.sqrt(dst_sq.clamp_min(0))
    return torch.where(den > DEGENERATE, num / den.clamp_min(DEGENERATE), torch.zeros_like(num))


def direction_scores(base, ref, target):
    """cos(base_x - ref, target - ref): does this candidate move the requested way."""
    num = (base @ target.T
           - base @ ref.T
           - (ref * target).sum(1)[None]
           + (ref * ref).sum(1)[None])
    chord = torch.sqrt((2 - 2 * (base @ ref.T)).clamp_min(0))
    reach = torch.sqrt((2 - 2 * (ref * target).sum(1)).clamp_min(0))[None]
    den = chord * reach
    return torch.where(den > DEGENERATE, num / den.clamp_min(DEGENERATE), torch.zeros_like(num))


def move_scores(base, ref):
    """Negative chord from the reference: a candidate that barely moves cannot help."""
    return -torch.sqrt((2 - 2 * (base @ ref.T)).clamp_min(0))


def stratified_percentile(move, scores, truth):
    """Percentile of the target within strata of equal move magnitude.

    Within a stratum the chord from the reference is roughly constant, so a score that
    only traces that chord produces 0.5 here. Values above 0.5 mean the score carries
    information the magnitude does not.
    """
    parts = torch.tensor_split(torch.argsort(move), STRATA)
    anchor = scores[truth]
    out = []
    for part in parts:
        rank = int((scores[part] > anchor).sum())
        out.append(1.0 - rank / max(len(part) - 1, 1))
    return out


def load_views(args, device):
    bench = load_split(args.data_root, args.dataset, args.split)
    official, cfg, ctx = prepare_native(args, bench, native_stage(args), 0, 1, device)
    width = load_tensor(native_stage(args) / "adapter.pt")["model_args"]["rank"]
    gallery = official_gallery(bench, official.parent / "gallery_cache", cfg, 2048 + width + 1)
    v = F.normalize(gallery[:, :2048].float().to(device), dim=1)
    dino = load_tensor(dino_cache(args, args.split))
    order = {n: i for i, n in enumerate(dino["ids"])}
    missing = [n for n in bench.image_paths if n not in order]
    if missing:
        raise ValueError(f"DINO cache misses {len(missing)} of {len(bench.image_paths)} images, first {missing[0]}")
    whole = F.normalize(dino["cls"].float(), dim=1)
    d = whole[torch.tensor([order[n] for n in bench.image_paths])].to(device)
    return bench, v, d, cfg


def run(args, device):
    bench, v, d, cfg = load_views(args, device)
    pos = {n: i for i, n in enumerate(bench.image_paths)}
    # A query whose reference is already the answer has no displacement, so every view
    # here is undefined for it. Excluding them is reported, never silent.
    static = {i for i, q in enumerate(bench.queries) if q.target is None or q.target == q.reference}
    evaluated = [i for i in range(len(bench.queries)) if i not in static]
    if not evaluated:
        raise ValueError("Every query is static; the displacement views are undefined")
    print(args.dataset, f"queries={len(bench.queries)} static={len(static)} evaluated={len(evaluated)}",
          flush=True)
    rr = torch.tensor([pos[q.reference] for q in bench.queries], device=device)
    keep_idx = np.array(evaluated)
    tt_keep = torch.tensor([pos[bench.queries[i].target] for i in evaluated], device=device)
    # The displacement pair is measured from the image features only, so the fit never
    # sees a text encoder and the folds are split by reference image, not by query.
    a = (v[tt_keep] - v[rr[torch.tensor(evaluated, device=device)]]).cpu().numpy()
    b = (d[tt_keep] - d[rr[torch.tensor(evaluated, device=device)]]).cpu().numpy()
    folds = np.array([zlib.crc32(bench.queries[i].reference.encode()) % FOLDS for i in evaluated])
    cols = {c: torch.tensor([pos[n] for n in names], device=device) for c, names in bench.galleries.items()}
    index = {c: {n: i for i, n in enumerate(names)} for c, names in bench.galleries.items()}
    rows = {arm: [None] * len(bench.queries) for arm in ARMS}
    strata = {"csd": [], "csd_perm": []}
    fold_cos, fold_shuffle = [], []
    for k in range(FOLDS):
        tr, te = folds != k, folds == k
        w, mx, my = ridge(b[tr], a[tr], RIDGE)
        pred = (b[te] - mx) @ w + my
        fold_cos.append(float(((pred * a[te]).sum(1)
                               / (np.linalg.norm(pred, axis=1) * np.linalg.norm(a[te], axis=1) + 1e-9)).mean()))
        # Shuffle the training pairs before fitting: the resulting W keeps the output
        # distribution but destroys the correspondence, so any signal from csd_perm is
        # unrelated to the cross-system relation.
        perm_tr = np.random.default_rng(7 + k).permutation(int(tr.sum()))
        shuffled = (b[tr][perm_tr] - mx) @ w + my
        fold_shuffle.append(float(((shuffled * a[tr]).sum(1)
                                   / (np.linalg.norm(shuffled, axis=1) * np.linalg.norm(a[tr], axis=1) + 1e-9)).mean()))
        dw = d @ torch.tensor(w, device=device)
        ids = keep_idx[te]
        for s in tqdm(list(range(0, len(ids), cfg["batch_size"])), desc=f"{args.dataset} fold {k}", leave=False):
            batch = ids[s:s + cfg["batch_size"]]
            queries = [bench.queries[i] for i in batch]
            for c in dict.fromkeys(q.category for q in queries):
                local = [j for j, q in enumerate(queries) if q.category == c]
                cand = cols[c]
                refs = torch.tensor([pos[queries[j].reference] for j in local], device=device)
                tgts = torch.tensor([pos[queries[j].target] for j in local], device=device)
                base_v, base_d = v[cand], d[cand]
                mv = move_scores(base_v, v[refs])
                views = {
                    "csd": cross_scores(dw[cand], dw[refs], base_v, v[refs]),
                    "move": mv,
                    "qwen_dir_target": direction_scores(base_v, v[refs], v[tgts]),
                    "dino_dir_target": direction_scores(base_d, d[refs], d[tgts]),
                }
                for arm, scores in views.items():
                    for col, qi in enumerate(local):
                        rows[arm][batch[qi]] = rank_query(queries[qi], bench.galleries[c], scores[:, col], index[c])
                for col, qi in enumerate(local):
                    truth = index[c][queries[qi].target]
                    strata["csd"].append(stratified_percentile(mv[:, col], views["csd"][:, col], truth))
    # The permuted fit needs the same evaluation rounds, so it is scored in a second pass
    # over the same folds to keep the two fits from sharing any per-batch state.
    for k in range(FOLDS):
        tr, te = folds != k, folds == k
        perm_tr = np.random.default_rng(7 + k).permutation(int(tr.sum()))
        perm_w, _, _ = ridge(b[tr][perm_tr], a[tr], RIDGE)
        dw_perm = d @ torch.tensor(perm_w, device=device)
        ids = keep_idx[te]
        for s in tqdm(list(range(0, len(ids), cfg["batch_size"])), desc=f"{args.dataset} perm {k}", leave=False):
            batch = ids[s:s + cfg["batch_size"]]
            queries = [bench.queries[i] for i in batch]
            for c in dict.fromkeys(q.category for q in queries):
                local = [j for j, q in enumerate(queries) if q.category == c]
                cand = cols[c]
                refs = torch.tensor([pos[queries[j].reference] for j in local], device=device)
                mv = move_scores(v[cand], v[refs])
                scores = cross_scores(dw_perm[cand], dw_perm[refs], v[cand], v[refs])
                for col, qi in enumerate(local):
                    rows["csd_perm"][batch[qi]] = rank_query(queries[qi], bench.galleries[c], scores[:, col], index[c])
                for col, qi in enumerate(local):
                    truth = index[c][queries[qi].target]
                    strata["csd_perm"].append(stratified_percentile(mv[:, col], scores[:, col], truth))
    # A consistency score must beat the move magnitude it is built on, otherwise the
    # "cross-system" part is decoration on top of "this candidate moved a lot".
    summary, auc = {}, {}
    for arm in ARMS:
        scored = [rows[arm][i] for i in evaluated]
        if any(r is None for r in scored):
            raise ValueError(f"Arm {arm} missed {sum(1 for r in scored if r is None)} evaluated queries")
        summary[arm] = summarize(args.dataset, scored)["metrics"]
        hits = [1.0 - (rec["global_rank"] - 1) / max(len(bench.galleries[bench.queries[i].category]) - 1, 1)
                for rec, i in zip(scored, evaluated)]
        auc[arm] = float(np.mean(hits))
        print(args.dataset, arm, summary[arm], f"auc={auc[arm]:.4f}", flush=True)
    print(args.dataset, f"ridge {RIDGE:g} displacement cross-cos={np.mean(fold_cos):.4f} "
                        f"shuffled={np.mean(fold_shuffle):.4f}", flush=True)
    # The move-matched profile is the decisive control: 0.5 means the consistency score
    # is fully explained by how far the candidate sits from the reference.
    profile = {}
    for arm, values in strata.items():
        flat = np.array([v for row in values for v in row], dtype=np.float64)
        per_stratum = np.array(values, dtype=np.float64).mean(0)
        profile[arm] = dict(mean=float(flat.mean()), per_stratum=per_stratum.tolist())
        print(args.dataset, f"{arm} move-matched percentile mean={flat.mean():.4f} "
                            f"per_stratum={np.round(per_stratum, 4).tolist()}", flush=True)
    group_top1 = {}
    if bench.dataset == "cirr":
        for arm in ARMS:
            inside = [rows[arm][i]["subset_rank"] for i in evaluated]
            if any(r is None for r in inside):
                raise ValueError(f"Arm {arm} lacks subset ranks")
            group_top1[arm] = float(np.mean([r == 1 for r in inside]))
            note = "  [oracle: query direction is the target displacement]" if arm.endswith("_target") else ""
            print(args.dataset, arm, f"group top1={group_top1[arm]:.4f}{note}", flush=True)
    dest = args.runs / "_checks" / "platonic_cross_displacement" / args.dataset
    dest.mkdir(parents=True, exist_ok=True)
    write_json(dest / "summary.json", dict(dataset=args.dataset, split=args.split, folds=FOLDS,
                                           ridge=RIDGE, metrics=summary, accuracy=auc,
                                           group_top1=group_top1, move_matched=profile,
                                           displacement_cross_cos=float(np.mean(fold_cos)),
                                           displacement_shuffled=float(np.mean(fold_shuffle)),
                                           queries=len(bench.queries), static=len(static),
                                           evaluated=len(evaluated)))
    print("written", dest / "summary.json", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True, choices=("fashioniq", "cirr"))
    p.add_argument("--split", default="val", choices=("train", "val"))
    p.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    p.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    p.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    args = p.parse_args()
    with distributed() as (rank, world, device):
        if rank == 0 and world == 1:
            run(args, device)
