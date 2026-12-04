"""Fit and cross-check dense visual constraints on reference-disjoint training queries."""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F
from tqdm import tqdm

from metrics import PROTOCOL, scope_signature
from runtime import digest_file, distributed, inputs_signature, read_json, save_tensor, stage_directory, write_json
from sr_lka.features import load_tensor
from sr_lka.gallery_objective import GalleryObjective
from sr_lka.platonic import patch_constraints as pc
from sr_lka.platonic import short_readout
from sr_lka.platonic.dual_readout import task_vectors
from sr_lka.platonic.native_patches import load_native_patches
from sr_lka.platonic.prompt_agreement import legal_rows
from sr_lka.platonic.task_edit_head import holdout, load_inputs


MODES = ("dense", "shared", "private")
STEPS = (0., .125, .25, .5, 1.)


def patch_bank(args, bench, names):
    path = args.runs / "_checks/platonic_native_patches" / args.dataset / bench.split
    cfg = read_json(path / "config.json")
    if (cfg["dataset"] != bench.dataset or cfg["split"] != bench.split or cfg["limit_images"]
            or cfg["inputs"] != inputs_signature(args, bench)):
        raise ValueError("DINO patch input scope differs from active benchmark")
    return load_native_patches(path, names, verify=True)


def choose(loss, rows):
    return int(loss[rows].mean(0).argmin())


def calibration(scores, correction, allowed, target):
    loss, ranks = [], []
    for size in STEPS:
        logits = ((scores + size * correction) / .05).masked_fill(~allowed, -torch.inf)
        loss.append(F.cross_entropy(logits, target, reduction="none"))
        pos = logits.gather(1, target[:, None])
        ranks.append(1 + (logits > pos).sum(1) + ((logits == pos) &
                     (torch.arange(logits.size(1), device=logits.device) < target[:, None])).sum(1))
    return torch.stack(loss, 1), torch.stack(ranks, 1)


def fit_partition(args, data, task, tokens, dest, device):
    base = args.runs / "_checks"
    dual = base / "platonic_dual_readout" / args.dataset
    head = base / "platonic_task_edit_head" / args.dataset
    short = base / "platonic_short_readout" / args.dataset
    keep, held = holdout(data.refs)
    fold = load_tensor(dual / "native_fold.pt")
    if not torch.equal(keep.cpu(), fold["fit"]) or not torch.equal(held.cpu(), fold["held"]):
        raise ValueError("Native and dense probes use different training folds")
    args.references = 2048
    ids, vectors, _ = short_readout.calibration_queries(args, short, data.bench, held, 0, 1)
    if args.limit:
        ids, vectors = ids[:args.limit], vectors[:args.limit]
        keep = keep[:args.limit]
    rows = torch.tensor(ids, device=device)
    if len(rows) < 12 or torch.isin(data.refs[keep], data.refs[rows]).any():
        raise ValueError("Need at least twelve independent training references")
    pos = {v: i for i, v in enumerate(held.tolist())}
    nq = F.normalize(fold["query"][[pos[v] for v in ids]].to(device), dim=1)
    ng = F.normalize(fold["gallery"].to(device), dim=1)
    tq, tg = task_vectors(head, data, task, tokens, rows, fold["fit"], "calibration_fit")
    mix = read_json(short / "calibration.json")
    direction = (vectors.to(device) - task[rows]) / tq.norm(dim=1, keepdim=True)
    tq = F.normalize(tq, dim=1)
    tq[:, :2048] += mix["short_fraction"] * direction
    tg = F.normalize(tg, dim=1)
    w = mix["task_weight"]
    images = data.gallery[0]
    obj = GalleryObjective(data.bench, data.bench.queries, data.names, images)
    patches, basis = patch_bank(args, data.bench, data.names)
    seen = torch.cat((data.refs[keep], obj.target[keep])).unique()
    centers = pc.dictionary(patches, seen, device)
    hist = pc.histograms(patches, centers)
    report = dict(split="train", references=len(rows), fit_queries=len(keep), keys=[data.bench.queries[r].key for r in ids],
                  selection="Three held reference folds. The published short parent calibrated on these same references.",
                  modes={})
    folds = torch.randperm(len(rows), generator=torch.Generator().manual_seed(42)).to(device) % 3
    indices = torch.arange(len(rows), device=device)
    for mode in MODES:
        model = pc.fit(task, images, data.refs, obj.target, hist, keep, mode)
        z = pc.coordinates(images, hist, model, mode)
        prediction = pc.linear(pc.design(task[rows], images, data.refs[rows], z), model["predictor"])
        losses, ranks, errors = [], [], []
        for ix in tqdm(indices.split(16), desc=f"Test {mode} on held training references"):
            scores = (1-w) * (nq[ix] @ ng.T) + w * (tq[ix] @ tg.T)
            legal = legal_rows(obj, rows[ix])
            gt = obj.target[rows[ix]]
            correction, expected = pc.direction(scores, legal, z, prediction[ix])
            loss, rank = calibration(scores, correction, legal, gt)
            losses.append(loss)
            ranks.append(rank)
            errors.append(torch.stack([(p-z[gt]).square().mean(1) for p in
                          (expected, prediction[ix], prediction[indices.roll(1)[ix]])], 1))
        loss, rank, error = map(torch.cat, (losses, ranks, errors))
        picked = [choose(loss, folds != k) for k in range(3)]
        held_choice = torch.tensor(picked, device=device)[folds]
        best = choose(loss, indices)
        oof = rank[indices, held_choice]
        report["modes"][mode] = dict(step=STEPS[best], fold_steps=[STEPS[i] for i in picked],
              nll=loss.mean(0).tolist(), oof_nll_delta=float((loss[indices,held_choice]-loss[:,0]).mean()),
              mse_prior_prediction_shuffled=error.mean(0).tolist(),
              rank_change={str(k):dict(gained=int(((oof<=k)&(rank[:,0]>k)).sum()),
                              lost=int(((oof>k)&(rank[:,0]<=k)).sum())) for k in (1,5,10,50)})
        print(args.dataset, mode, report["modes"][mode], flush=True)
        # Refit on all available training queries, with the same dictionary and the locked step.
        full = keep if args.limit else torch.arange(len(task), device=device)
        final = pc.fit(task, images, data.refs, obj.target, hist, full, mode)
        save_tensor(dest / f"{mode}.pt", dict(model=final, centers=centers, basis=basis, step=STEPS[best], mode=mode))
    write_json(dest / "fit.json", report)


def settings(args):
    root = args.runs / args.dataset / "sr_lka_patch_constraints"
    return root / (f"debug-{args.limit}" if args.limit else "train") / "sr_lka"


def main(args, device):
    data, task, tokens = load_inputs(args, "train", device)
    root = args.runs / "_checks"
    receipts = [root / "platonic_native_patches" / args.dataset / "train/complete.json",
                root / "platonic_task_edit_tokens" / args.dataset / "train/complete.json",
                root / "platonic_dual_readout" / args.dataset / "native_fold.pt",
                args.runs / args.dataset / "sr_lka_short_readout/train/sr_lka/manifest.json"]
    cfg = dict(dataset=args.dataset, scope=scope_signature(data.bench), protocol=PROTOCOL, limit=args.limit,
               inputs=[digest_file(p) for p in receipts], implementation=digest_file(Path(pc.__file__)),
               trainer=digest_file(Path(__file__)), seed=42, steps=list(STEPS))
    dest = settings(args)
    with stage_directory(dest, cfg, args.clean, 0):
        if not (dest / "fit.json").is_file():
            fit_partition(args, data, task, tokens, dest, device)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True, choices=("fashioniq","cirr"))
    p.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    p.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    p.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--clean", action="store_true")
    args = p.parse_args()
    if args.limit and args.limit < 12:
        p.error("Use --limit 0 or at least 12 training examples.")
    with distributed() as (_, world, device), torch.inference_mode():
        if world != 1:
            p.error("Run one fit per GPU, one dataset per process.")
        main(args, device)
