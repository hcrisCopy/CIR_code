"""Evaluate a trained single-tower CIR checkpoint with exact Bidirectional Gibbs dual scoring.

Defaults to evaluating `<output-root>/<dataset>/<run>/train/best.pt`.
For Bidirectional Gibbs variants (`ours`, `gibbs_only`), exact zero-free-parameter dual
log-partition scoring is enabled by default:
    s*(q, v_j) = q^T v_j - (1 / (2 * tau_train)) * (logsumexp(tau_train * B_train v_j) - log |B_train|)
where tau_train is read directly from the checkpoint's learned temperature and B_train is
sampled strictly from the training split (seed=42, zero val/test leakage).

Supports single-GPU and single-node multi-GPU DDP, resumable sharded evaluation, and `--clean`.
"""

import argparse
import json
import math
from pathlib import Path
import shutil
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from backbone import ClipTower
from data import load_split
from dataset import OnlineImageDataset
from metrics import PROTOCOL, circo_submission, cirr_submission, rank_query, scope_signature, summarize
from model import CIRModel, VARIANTS
from runtime import distributed, experiment_dir, synchronize, write_json


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", required=True, choices=["fashioniq", "cirr", "shoes", "circo"])
    parser.add_argument("--split", required=True, choices=["val", "test1", "test", "both"])
    parser.add_argument("--run", required=True, help="Run name under <output-root>/<dataset>/.")
    parser.add_argument("--tag", default="dual", help="Output tag under eval/.")
    parser.add_argument("--checkpoint", type=Path, help="Defaults to <run>/train/best.pt.")
    parser.add_argument(
        "--protocol",
        choices=["both", "standard", "combiner"],
        default="both",
        help="FashionIQ gallery protocol (ignored on CIRR/Shoes/CIRCO).",
    )
    parser.add_argument(
        "--no-dual-scoring",
        action="store_true",
        help="Disable exact dual log-partition scoring (raw cosine ablation).",
    )
    parser.add_argument(
        "--bank-size",
        type=int,
        default=4096,
        help="Max training queries per gallery pool for offline log-partition estimation (seed=42).",
    )
    parser.add_argument(
        "--bank-dataset",
        choices=["fashioniq", "cirr", "shoes"],
        default=None,
        help="Source training split for dual log-partition bank (defaults to checkpoint dataset).",
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--block", type=int, default=256, help="Queries per resumable shard.")
    parser.add_argument("--limit", type=int, default=0, help="Limit queries for debug (0 = all).")
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument(
        "--clip-path",
        type=Path,
        default=Path("../CIR_data/pretrained/CLIP-ViT-H-14-laion2B-s32B-b79K"),
    )
    parser.add_argument("--clean", action="store_true")
    return parser.parse_args()


def active_protocols(dataset, requested):
    if dataset == "cirr":
        return [("cirr", True)]
    if dataset == "shoes":
        return [("shoes", True)]
    if dataset == "circo":
        return [("circo", False)]
    if requested == "both":
        return [("standard", False), ("combiner", True)]
    if requested == "standard":
        return [("standard", False)]
    return [("combiner", True)]


def build_model(clip, variant, meta):
    if variant not in VARIANTS:
        raise ValueError(f"Unsupported variant {variant!r}; choose from {sorted(VARIANTS)}.")
    return CIRModel(
        clip,
        variant=variant,
        unfreeze_vision_layers=meta.get("unfreeze_vision_layers", 16),
        grad_checkpoint=meta.get("grad_checkpoint", False),
        dropout=meta.get("dropout", 0.45),
        patch_drop=meta.get("patch_drop", 0.20),
        label_smoothing=meta.get("label_smoothing", 0.05),
        rel_weight=meta.get("rel_weight", 1.0),
        rel_temp=meta.get("rel_temp", 0.1),
        decorr_weight=meta.get("decorr_weight", 0.05),
        decorr_margin=meta.get("decorr_margin", 0.30),
        use_ref_neg=meta.get("use_ref_neg", None),
        use_reverse_contrast=meta.get("use_reverse_contrast", None),
    )


def load_checkpoint(ckpt_path, clip_path, device):
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    meta = payload["meta"]
    variant = meta["variant"]
    clip = ClipTower(clip_path, need_text=True, need_vision=True).to(device)
    model = build_model(clip, variant, meta)
    model.load_exported_state(payload["weights"])
    model.to(device).eval()
    return model, meta


@torch.inference_mode()
def encode_unique_gallery(model, image_paths, gallery_dict, device,
                          batch_size=256, num_workers=8, show_progress=False):
    unique_ids = sorted({name for names in gallery_dict.values() for name in names})
    id_to_pos = {name: i for i, name in enumerate(unique_ids)}

    ds = OnlineImageDataset(image_paths, unique_ids)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    vecs = []
    for px in tqdm(loader, desc="Encoding gallery", disable=not show_progress, leave=False):
        px = px.to(device, dtype=torch.bfloat16, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            emb = model.encode_gallery_batch(px)
        vecs.append(F.normalize(emb.float(), dim=-1).cpu())
    all_vecs = torch.cat(vecs, dim=0)

    cache = {}
    for cat, names in gallery_dict.items():
        take = torch.tensor([id_to_pos[n] for n in names], dtype=torch.long)
        cache[cat] = {
            "names": names,
            "pos": {n: i for i, n in enumerate(names)},
            "vec": all_vecs[take].to(device),
        }
    return cache


@torch.inference_mode()
def encode_queries(model, image_paths, queries, device,
                   batch_size=256, num_workers=8, show_progress=False):
    ref_ids = [q.reference for q in queries]
    ds = OnlineImageDataset(image_paths, ref_ids)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    q_vecs = []
    offset = 0
    for px in tqdm(loader, desc="Encoding queries", disable=not show_progress, leave=False):
        bs = px.shape[0]
        caps = [queries[offset + i].caption for i in range(bs)]
        offset += bs
        px = px.to(device, dtype=torch.bfloat16, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            qv = model.encode_query_batch(caps, px)
        q_vecs.append(F.normalize(qv.float(), dim=-1).cpu())
    return torch.cat(q_vecs, dim=0)


@torch.inference_mode()
def evaluate_in_memory(model, bench, device, protocol="both",
                       batch_size=256, num_workers=8, show_progress=False):
    """Fast raw-cosine in-memory validation run by train.py at the end of every epoch."""
    model.eval()
    t0 = time.perf_counter()
    q_all = encode_queries(
        model, bench.image_paths, bench.queries, device, batch_size, num_workers, show_progress
    )
    union_gal = (
        bench.index_galleries
        if (bench.dataset == "fashioniq" and bench.index_galleries)
        else bench.galleries
    )
    gal_union = encode_unique_gallery(
        model, bench.image_paths, union_gal, device, batch_size, num_workers, show_progress
    )

    summary = {}
    for pname, mask_ref in active_protocols(bench.dataset, protocol):
        g_dict = (
            bench.index_galleries
            if (bench.dataset == "fashioniq" and pname == "standard")
            else bench.galleries
        )
        records = []
        for cat in dict.fromkeys(q.category for q in bench.queries):
            q_idx = [i for i, q in enumerate(bench.queries) if q.category == cat]
            names = g_dict[cat]
            pos = {n: i for i, n in enumerate(names)}
            if g_dict is union_gal:
                g_vec = gal_union[cat]["vec"]
            else:
                take = torch.tensor(
                    [gal_union[cat]["pos"][n] for n in names], dtype=torch.long, device=device
                )
                g_vec = gal_union[cat]["vec"][take]

            for s in range(0, len(q_idx), batch_size):
                sub = q_idx[s : s + batch_size]
                qv = q_all[sub].to(device)
                scores = (qv.float() @ g_vec.float().t()).cpu()
                for local_i, qi in enumerate(sub):
                    records.append(
                        rank_query(bench.queries[qi], names, scores[local_i], pos, mask_reference=mask_ref)
                    )
        report = summarize(bench.dataset, records)
        report["gallery_sizes"] = {k: len(v) for k, v in g_dict.items()}
        report["mask_reference"] = mask_ref
        summary[pname] = report
    return summary, time.perf_counter() - t0


@torch.inference_mode()
def compute_dual_log_partition_biases(
    model, data_root, dataset, gal_union, device, tau_train,
    batch_size=256, num_workers=8, bank_size=4096,
    show_progress=False, bank_dataset=None, use_dict=False,
):
    """Precompute exact offline log-partition bias (1/tau_train)*log E[exp(tau_train q'^T v_j)]."""
    src_dataset = bank_dataset or dataset
    tr_bench = load_split(data_root, src_dataset, "train", 0, show_progress=False, combiner_text=use_dict)
    rng = np.random.default_rng(42)

    pool_idx_by_cat = {}
    chosen = set()
    for cat in sorted(gal_union.keys()):
        if src_dataset == dataset:
            c_all = [i for i, q in enumerate(tr_bench.queries) if q.category == cat]
        else:
            c_all = list(range(len(tr_bench.queries)))
        if not c_all:
            raise ValueError(f"No train queries found for category {cat!r} in {src_dataset}.")
        n_c = min(int(bank_size), len(c_all))
        picked = rng.choice(c_all, size=n_c, replace=False).tolist()
        pool_idx_by_cat[cat] = picked
        chosen.update(picked)

    unique_idx = sorted(chosen)
    pos_map = {orig_i: pos for pos, orig_i in enumerate(unique_idx)}
    sub_queries = [tr_bench.queries[i] for i in unique_idx]
    bank_q = encode_queries(
        model, tr_bench.image_paths, sub_queries, device, batch_size, num_workers, show_progress
    ).to(device)

    col_chunk = 16384
    for cat, g in gal_union.items():
        pos = torch.tensor([pos_map[i] for i in pool_idx_by_cat[cat]], dtype=torch.long, device=device)
        b_q = bank_q[pos].float()
        n_b = b_q.shape[0]
        g_vec = g["vec"].float()
        parts = []
        for s in range(0, g_vec.shape[0], col_chunk):
            sim = b_q @ g_vec[s : s + col_chunk].t()
            parts.append((torch.logsumexp(sim * float(tau_train), dim=0) - math.log(n_b)) / float(tau_train))
        g["dual_bias"] = torch.cat(parts, dim=0)
    return {cat: len(v) for cat, v in pool_idx_by_cat.items()}


def main():
    args = parse_args()
    run_dir = experiment_dir(args)
    if args.tag in {"", ".", ".."} or Path(args.tag).name != args.tag:
        raise ValueError("--tag must be a single directory name.")
    if args.split == "both" and args.dataset != "circo":
        raise ValueError("--split both is only supported for --dataset circo.")

    ckpt = args.checkpoint or (run_dir / "train" / "best.pt")
    eval_splits = ["val", "test"] if args.split == "both" else [args.split]

    with distributed() as runtime:
        rank, world, device = runtime
        model, meta = load_checkpoint(ckpt, args.clip_path, device)
        tau_train = float(model.scale.detach().float().item())
        use_dual = bool(model.bi_gibbs) and (not bool(args.no_dual_scoring))
        use_dict = bool(meta.get("use_dict", False))
        bank_dataset = args.bank_dataset or meta.get("dataset", args.dataset)

        benches = [
            load_split(args.data_root, args.dataset, sp, args.limit,
                       show_progress=(rank == 0), combiner_text=use_dict)
            for sp in eval_splits
        ]
        proto_list = active_protocols(args.dataset, args.protocol)

        ref_bench = benches[0]
        union_gal = (
            ref_bench.index_galleries
            if (ref_bench.dataset == "fashioniq" and ref_bench.index_galleries)
            else ref_bench.galleries
        )
        gal_union = encode_unique_gallery(
            model, ref_bench.image_paths, union_gal, device,
            args.batch_size, args.num_workers, show_progress=(rank == 0),
        )

        bank_sizes = None
        if use_dual:
            bank_sizes = compute_dual_log_partition_biases(
                model, args.data_root, args.dataset, gal_union, device, tau_train,
                batch_size=args.batch_size, num_workers=args.num_workers,
                bank_size=args.bank_size, show_progress=(rank == 0),
                bank_dataset=bank_dataset, use_dict=use_dict,
            )

        for bench in benches:
            output = (
                run_dir / "eval" / args.tag / bench.split
                / (f"first-{args.limit}" if args.limit else "all")
            )
            if rank == 0:
                dual_str = (
                    f"dual=ON(beta=0.5, tau={tau_train:.2f}, bank={bank_dataset}:{bank_sizes})"
                    if use_dual
                    else "dual=OFF(raw_cosine)"
                )
                print(
                    f"评测启动 | {bench.dataset}/{bench.split} | variant={model.variant} | "
                    f"queries={len(bench.queries)} | ep={meta.get('epoch', '?')} | {dual_str} | {output}",
                    flush=True,
                )
                if args.clean and output.exists():
                    shutil.rmtree(output)
                output.mkdir(parents=True, exist_ok=True)
            synchronize()

            summary_all = {}
            for pname, mask_ref in proto_list:
                g_dict = (
                    bench.index_galleries
                    if (bench.dataset == "fashioniq" and pname == "standard")
                    else bench.galleries
                )
                if g_dict is union_gal or (
                    bench.dataset == "circo" and list(g_dict.keys()) == list(union_gal.keys())
                ):
                    g_cache = gal_union
                else:
                    g_cache = {}
                    for cat, names in g_dict.items():
                        take = torch.tensor(
                            [gal_union[cat]["pos"][n] for n in names], dtype=torch.long, device=device
                        )
                        g_cache[cat] = {
                            "names": names,
                            "pos": {n: i for i, n in enumerate(names)},
                            "vec": gal_union[cat]["vec"][take],
                            "dual_bias": (
                                gal_union[cat]["dual_bias"][take]
                                if "dual_bias" in gal_union[cat]
                                else None
                            ),
                        }

                shard_dir = output / f"rankings_{pname}"
                n_blocks = (len(bench.queries) + args.block - 1) // args.block
                my_blocks = [b for b in range(n_blocks) if b % world == rank]
                elapsed = 0.0
                scored_queries = 0

                for b in tqdm(
                    my_blocks, desc=f"{bench.split}/{pname}", unit="block", disable=(rank != 0)
                ):
                    start = b * args.block
                    end = min(start + args.block, len(bench.queries))
                    shard = shard_dir / f"{start:06d}-{end:06d}.json"
                    sub_queries = bench.queries[start:end]
                    expected = [q.key for q in sub_queries]
                    if shard.is_file() and not args.clean:
                        with shard.open(encoding="utf-8") as handle:
                            if [r["key"] for r in json.load(handle)] != expected:
                                raise ValueError(f"{shard} has mismatched queries; re-run with --clean.")
                        continue

                    t0 = time.perf_counter()
                    q_sub = encode_queries(
                        model, bench.image_paths, sub_queries, device,
                        args.batch_size, num_workers=0, show_progress=False,
                    )
                    recs = []
                    for cat in dict.fromkeys(q.category for q in sub_queries):
                        idx = [i for i, q in enumerate(sub_queries) if q.category == cat]
                        g = g_cache[cat]
                        qv = q_sub[idx].to(device)
                        scores = qv.float() @ g["vec"].float().t()
                        if use_dual and g.get("dual_bias") is not None:
                            scores = scores - 0.5 * g["dual_bias"].float().unsqueeze(0)
                        scores_cpu = scores.cpu()
                        for local_i, qi in enumerate(idx):
                            recs.append(
                                rank_query(
                                    sub_queries[qi], g["names"], scores_cpu[local_i],
                                    g["pos"], mask_reference=mask_ref,
                                )
                            )
                    elapsed += time.perf_counter() - t0
                    scored_queries += len(sub_queries)
                    write_json(shard, recs)
                synchronize()

                if rank != 0:
                    continue

                records = []
                for b in range(n_blocks):
                    start = b * args.block
                    end = min(start + args.block, len(bench.queries))
                    with (shard_dir / f"{start:06d}-{end:06d}.json").open(encoding="utf-8") as handle:
                        records.extend(json.load(handle))

                ms_per_q = (1e3 * elapsed / scored_queries) if scored_queries > 0 else 0.0
                if bench.split == "val":
                    report = summarize(bench.dataset, records)
                    report["ms_per_query"] = round(ms_per_q, 2)
                    report["gallery_sizes"] = {k: len(v) for k, v in g_dict.items()}
                    report["mask_reference"] = mask_ref
                    summary_all[pname] = report
                    brief = " | ".join(f"{k}={v:.2f}" for k, v in report["metrics"].items())
                    print(f"[{bench.dataset}/{pname}] ({ms_per_q:.2f} ms/q) {brief}", flush=True)
                elif bench.dataset == "cirr":
                    g_sub, s_sub = cirr_submission(records)
                    write_json(output / "recall.json", g_sub)
                    write_json(output / "recall_subset.json", s_sub)
                    print(
                        f"已生成 CIRR test1 提交包: {output / 'recall.json'} & {output / 'recall_subset.json'}",
                        flush=True,
                    )
                elif bench.dataset == "circo":
                    c_sub = circo_submission(records)
                    write_json(output / "circo_submission.json", c_sub)
                    print(
                        f"已生成 CIRCO test 提交包: {output / 'circo_submission.json'} ({len(c_sub)} queries)",
                        flush=True,
                    )
                else:
                    raise ValueError(f"Unsupported unlabeled export for {bench.dataset}/{bench.split}.")

            if rank == 0 and bench.split == "val":
                payload = {
                    "dataset": bench.dataset,
                    "split": bench.split,
                    "variant": model.variant,
                    "checkpoint": str(ckpt),
                    "epoch": meta.get("epoch"),
                    "use_dict": use_dict,
                    "dual_scoring": use_dual,
                    "tau_train": round(tau_train, 4),
                    "bank_dataset": bank_dataset if use_dual else None,
                    "bank_sizes": bank_sizes,
                    "protocol_ref": PROTOCOL,
                    "scope_sha256": scope_signature(bench),
                    "results": summary_all,
                }
                write_json(output / "metrics.json", payload)
                print(f"结果已保存: {output / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
