"""Factor readout: one score, both datasets, trained in the same backward as the adapters.

The arm ladder this file implements, all sharing one optimiser and one backward pass:

    --lambda-ti 0    --lambda-gate 0   --lambda-orth 0    B1  factor readout alone
    --lambda-ti 1                                       B2  + reconstruct the target's coarse cells
    --lambda-gate 0.1 --lambda-orth 0.05                B3  + self-supervised gate and decoupling

The only difference from the pooled baseline (`cir2/train.py`) is how the score is formed: a mean
over F per-factor cosines instead of one cosine of two pooled vectors. Nothing else changes, so a
difference between B0 and B1 is attributable to the factor decomposition itself.

Why the gate target needs no annotation: the reference and the positive target are both images, so
"how much did factor f change" is measurable directly as 1 - cos(z_f(ref), z_f(target)). That is
the attribute-level supervision the group structure of CIRR would have provided, obtained without
any group and therefore usable on FashionIQ too.
"""

import argparse
import csv
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import model as qwen_model
from cir2.factors import FactorComposer, FactorDecoder
from cir2.terms import TermEncoder, pool_to_bins
from cir2.budget import check_budget
from cir2.train import category_split, chunks
from data import load_split
from metrics import rank_query, summarize
from runtime import write_json


BINS = 16


def training_pool(bench, category):
    """Queries and gallery to train on. `all` keeps every category, with its own negatives only.

    A dress query must never be scored against shirt images: those are trivially separable and the
    loss would be paid on a decision the metric never asks for. So the category is returned as an id
    and used to mask cross-category columns.
    """
    if category != "all":
        queries, names = category_split(bench, category)
        return queries, names, None
    queries = list(bench.queries)
    names = list(bench.image_paths)
    order = {name: position for position, name in enumerate(sorted(bench.galleries))}
    ids = torch.tensor([order[q.category] for q in queries], dtype=torch.long)
    return queries, names, ids


def number(parts, name):
    """Log a loss term that may be absent in this arm without touching its graph."""
    value = parts.get(name)
    return 0.0 if value is None else float(value.detach())


def factor_losses(composer, decoder, reference, target, args, same=None):
    """All losses of the factor readout, from the terms of two forward passes."""
    z_ref = composer.image_factors(reference["visual"], reference["visual_mask"])
    z_cand = composer.image_factors(target["visual"], target["visual_mask"])
    edit = composer.text_factors(reference["edit"], reference["edit_mask"])
    state, gate, proposal = composer.compose(z_ref, edit)
    if args.score == "factor":
        scores = composer.score(state, z_cand)
    else:
        # Residual on the pretrained joint embedding. Re-composing the query from factor states
        # loses about 23 points at equal budget, because the frozen model's joint [EOS] vector has
        # already composed image and text through 28 attention layers. So the factors are only
        # allowed to say *how to move*, never to rebuild the representation.
        moved = (gate[..., None] * (proposal - z_ref)).sum(1)
        delta = composer.edit_direction(moved)
        query = torch.nn.functional.normalize(reference["pooled"] + delta, dim=-1)
        scores = query @ target["pooled"].T
    if scores.shape[0] != scores.shape[1]:
        raise ValueError("in-batch score matrix must be square")
    if same is not None:
        # Rows whose whole batch shares their category keep every column; mixed batches drop the
        # cross-category ones, which are not negatives the metric ever ranks.
        scores = scores.masked_fill(~same, torch.finfo(scores.dtype).min)
    retrieval = F.cross_entropy(scores / args.temperature,
                                torch.arange(scores.shape[0], device=scores.device))
    parts = {"retrieval": retrieval}

    if args.lambda_ti:
        bins = pool_to_bins(target["visual"], target["visual_mask"], BINS)
        predicted = decoder(state)
        parts["imagine"] = (1.0 - F.cosine_similarity(predicted, bins.detach(), dim=-1)).mean()

    if args.lambda_gate:
        # Both sides are image factors, so the change is measurable without any label.
        with torch.no_grad():
            moved = (1.0 - (z_ref * z_cand).sum(-1)) * 0.5
        parts["gate"] = F.binary_cross_entropy(gate.clamp(1e-6, 1 - 1e-6), moved.clamp(0.0, 1.0))

    if args.lambda_orth:
        # The kept direction and the edit direction must not describe the same axis: an edit that
        # only says "more of the reference" carries no attribute.
        delta = proposal - z_ref
        parts["orth"] = (gate * (z_ref * delta).sum(-1)).abs().mean()

    total = parts["retrieval"]
    total = total + args.lambda_ti * parts.get("imagine", 0.0)
    total = total + args.lambda_gate * parts.get("gate", 0.0)
    total = total + args.lambda_orth * parts.get("orth", 0.0)
    return total, parts, dict(gate=gate.detach().mean(), scores=scores.detach())


@torch.inference_mode()
def evaluate(encoder, composer, bench, queries, names, batch, device, dataset, score):
    """Rank each query against the whole category gallery with the same score used in training."""
    index = {name: position for position, name in enumerate(names)}
    gallery = []
    for start, stop in chunks(len(names), batch):
        terms = encoder.encode_terms([bench.image_paths[name] for name in names[start:stop]])
        if score == "factor":
            gallery.append(composer.image_factors(terms["visual"], terms["visual_mask"]))
        else:
            gallery.append(terms["pooled"])
    gallery = torch.cat(gallery)
    expected = (len(names), composer.factors, composer.hidden) if score == "factor" \
        else (len(names), composer.hidden)
    if gallery.shape != expected:
        raise ValueError(f"gallery {tuple(gallery.shape)} does not match {len(names)} images")
    records = []
    for start, stop in chunks(len(queries), batch):
        rows = queries[start:stop]
        terms = encoder.encode_terms([bench.image_paths[q.reference] for q in rows],
                                     [q.caption for q in rows])
        edit = composer.text_factors(terms["edit"], terms["edit_mask"])
        reference = composer.image_factors(terms["visual"], terms["visual_mask"])
        state, gate, proposal = composer.compose(reference, edit)
        if score == "factor":
            values = composer.score(state, gallery)
        else:
            moved = (gate[..., None] * (proposal - reference)).sum(1)
            query = torch.nn.functional.normalize(terms["pooled"] + composer.edit_direction(moved),
                                                  dim=-1)
            values = query @ gallery.T
        for offset, query_row in enumerate(rows):
            records.append(rank_query(query_row, names, values[offset].float().cpu(), index))
    return summarize(dataset, records)


def evaluate_every_category(encoder, composer, bench, args, device):
    """One pass per category: each query is ranked inside its own gallery, then macro-averaged."""
    per, macro = {}, None
    for category in sorted(bench.galleries):
        queries = [q for q in bench.queries if q.category == category]
        result = evaluate(encoder, composer, bench, queries, list(bench.galleries[category]),
                          args.batch, device, args.dataset, args.score)
        per[category] = result["metrics"]
        print(f"  {category:8s} { {k: round(v, 2) for k, v in result['metrics'].items()} }",
              flush=True)
    keys = next(iter(per.values())).keys()
    macro = {key: sum(per[c][key] for c in per) / len(per) for key in keys}
    print(f"  {'macro':8s} { {k: round(v, 2) for k, v in macro.items()} }", flush=True)
    return per, macro


def run(args):
    device = torch.device("cuda", 0)
    if not torch.cuda.is_available():
        raise RuntimeError("this entry trains, a CUDA device is required")
    if args.max_pixels < 256:
        raise ValueError("--max-pixels counts 32x32 image tokens; 256 is the floor")
    qwen_model.MAX_PIXELS = int(args.max_pixels) * 32 ** 2

    bench = load_split(args.data_root, args.dataset, "train")
    queries, names, category_ids = training_pool(bench, args.category)
    check_budget(bench, names, args.batch, qwen_model.MAX_PIXELS,
                 f"{args.dataset}/{args.category}")
    if args.limit:
        queries = queries[:args.limit]

    encoder = TermEncoder(args.model_path, blocks=args.blocks, rank=args.rank,
                          alpha=args.alpha).to(device)
    encoder.train()
    composer = FactorComposer(hidden=encoder.hidden_size, factors=args.factors,
                              width=args.width).to(device)
    decoder = FactorDecoder(hidden=encoder.hidden_size, factors=args.factors, bins=BINS,
                            width=args.width).to(device) if args.lambda_ti else None
    modules = [encoder, composer] + ([decoder] if decoder is not None else [])
    trainable = [p for module in modules for p in module.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError("no trainable parameter")
    print(encoder.describe(), flush=True)
    print(f"factor readout: {composer.count():,} parameters, F={args.factors}"
          + (f", decoder {sum(p.numel() for p in decoder.parameters()):,}" if decoder else ""),
          flush=True)

    destination = args.runs / "cir2" / f"{args.dataset}_{args.category}" / args.run
    destination.mkdir(parents=True, exist_ok=True)
    state_path = destination / "state.pt"
    groups = [{"params": encoder.trainable_parameters(), "lr": args.lr, "initial_lr": args.lr},
              {"params": composer.parameters(), "lr": args.head_lr, "initial_lr": args.head_lr}]
    if decoder is not None:
        groups.append({"params": decoder.parameters(), "lr": args.head_lr,
                       "initial_lr": args.head_lr})
    optimizer = torch.optim.AdamW(groups, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(queries) / args.batch)
    total = steps_per_epoch * args.epochs
    warmup = max(1, int(total * args.warmup_ratio))
    start_epoch, start_step, history = 0, 0, []
    if state_path.is_file() and not args.clean:
        saved = torch.load(state_path, map_location="cpu", weights_only=False)
        encoder.load_adapter_state(saved["encoder"])
        composer.load_state_dict(saved["composer"])
        if decoder is not None and saved.get("decoder") is not None:
            decoder.load_state_dict(saved["decoder"])
        optimizer.load_state_dict(saved["optimizer"])
        start_epoch, start_step, history = saved["epoch"], saved["step"], saved["history"]
        print(f"resumed from epoch {start_epoch} step {start_step}", flush=True)

    log = (destination / "log.csv").open("a", newline="")
    writer = csv.writer(log)
    if log.tell() == 0:
        writer.writerow(["step", "epoch", "total", "retrieval", "imagine", "gate", "orth", "seconds"])
    best = {}
    for epoch in range(start_epoch, args.epochs):
        order = torch.randperm(len(queries), generator=torch.Generator().manual_seed(42 + epoch)).tolist()
        ordered = [queries[i] for i in order]
        ordered_ids = [int(category_ids[i]) for i in order] if category_ids is not None else None
        started = time.time()
        for step in range(start_step if epoch == start_epoch else 0, steps_per_epoch):
            rows = ordered[step * args.batch:(step + 1) * args.batch]
            if len(rows) < 2:
                continue
            fraction = (epoch * steps_per_epoch + step) / max(1, total)
            if step < warmup:
                scale = (step + 1) / warmup
            else:
                scale = 0.5 * (1.0 + math.cos(math.pi * (fraction - args.warmup_ratio) /
                                              max(1e-6, 1.0 - args.warmup_ratio)))
            for group in optimizer.param_groups:
                group["lr"] = group["initial_lr"] * scale
            reference = encoder.encode_terms([bench.image_paths[q.reference] for q in rows],
                                             [q.caption for q in rows])
            target = encoder.encode_terms([bench.image_paths[q.target] for q in rows])
            same = None
            if ordered_ids is not None:
                block = torch.tensor(ordered_ids[step * args.batch:(step + 1) * args.batch],
                                     device=device)
                same = block[:, None].eq(block[None, :])
            loss, parts, extra = factor_losses(composer, decoder, reference, target, args, same)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at epoch {epoch} step {step}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            history.append(float(loss.detach()))
            writer.writerow([epoch * steps_per_epoch + step, epoch, f"{float(loss.detach()):.5f}",
                             f"{float(parts['retrieval'].detach()):.5f}",
                             f"{number(parts, 'imagine'):.5f}",
                             f"{number(parts, 'gate'):.5f}",
                             f"{number(parts, 'orth'):.5f}",
                             f"{time.time() - started:.1f}"])
            if step % 25 == 0:
                print(f"epoch {epoch} step {step}/{steps_per_epoch} "
                      f"loss={float(loss.detach()):.4f} ret={float(parts['retrieval'].detach()):.4f} "
                      f"gate_mean={float(extra['gate'].mean()):.3f}", flush=True)
            if args.save_every and step and step % args.save_every == 0:
                save(state_path, encoder, composer, decoder, optimizer, epoch, step + 1, history)
        start_step = 0
        save(state_path, encoder, composer, decoder, optimizer, epoch + 1, 0, history)
        log.flush()
        encoder.eval()
        composer.eval()
        val = load_split(args.data_root, args.dataset, "val")
        encoder.train()
        composer.train()
        if args.category == "all":
            per, macro = evaluate_every_category(encoder, composer, val, args, device)
            best = macro
            write_json(destination / f"eval_epoch{epoch}.json", dict(metrics=macro, per_category=per))
        else:
            val_queries, val_names, _ = training_pool(val, args.category)
            metrics = evaluate(encoder, composer, val, val_queries, val_names, args.batch, device,
                               args.dataset, args.score)
            best = metrics["metrics"]
            write_json(destination / f"eval_epoch{epoch}.json",
                       dict(metrics=best, queries=metrics["queries"]))
        encoder.train()
        composer.train()
        print(f"epoch {epoch} end | val {args.category}: "
              f"{ {k: round(v, 2) for k, v in best.items()} }", flush=True)
    trainable_total = sum(p.numel() for p in trainable)
    write_json(destination / "summary.json",
               dict(arm="factor", blocks=args.blocks, rank=args.rank, factors=args.factors,
                    width=args.width, score=args.score, trainable=trainable_total,
                    readout=composer.count(),
                    decoder=sum(p.numel() for p in decoder.parameters()) if decoder else 0,
                    batch=args.batch, epochs=args.epochs, max_pixels=args.max_pixels,
                    lr=args.lr, head_lr=args.head_lr, lambda_ti=args.lambda_ti,
                    lambda_gate=args.lambda_gate, lambda_orth=args.lambda_orth,
                    metrics=best, steps=len(history)))
    log.close()


def save(path, encoder, composer, decoder, optimizer, epoch, step, history):
    torch.save(dict(encoder=encoder.adapter_state(), composer=composer.state_dict(),
                    decoder=decoder.state_dict() if decoder is not None else None,
                    optimizer=optimizer.state_dict(), epoch=epoch, step=step, history=history),
               path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="fashioniq", choices=("fashioniq", "cirr"))
    parser.add_argument("--category", default="dress")
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    parser.add_argument("--run", default="f1")
    parser.add_argument("--blocks", type=int, default=14)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=int, default=16)
    parser.add_argument("--factors", type=int, default=16)
    parser.add_argument("--score", default="factor", choices=("factor", "residual"),
                        help="factor: score by per-factor states; residual: correct the pooled query")
    parser.add_argument("--width", type=int, default=256,
                        help="bottleneck width inside every 2048->2048 map of the readout")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--head-lr", type=float, default=5e-4)
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--lambda-ti", type=float, default=0.0)
    parser.add_argument("--lambda-gate", type=float, default=0.0)
    parser.add_argument("--lambda-orth", type=float, default=0.0)
    parser.add_argument("--max-pixels", type=int, default=1024)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.warmup_ratio < 1:
        parser.error("--warmup-ratio must be in [0, 1)")
    if args.batch < 2:
        parser.error("--batch must be at least 2")
    if args.factors < 1:
        parser.error("--factors must be positive")
    if not 16 <= args.width <= 2048:
        parser.error("--width must be in [16, 2048]; wider than the hidden size is meaningless")
    run(args)


if __name__ == "__main__":
    main()
