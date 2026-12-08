"""Evaluate a trained checkpoint (or zero-shot CLIP baseline) on FashionIQ and CIRR.

FashionIQ dual-protocol support from the exact same extracted val assets:
  --protocol standard   Full per-category split (~15.4k images), reference NOT masked.
                        Matches TME / REBIND / RGCC / FactEmbed / CLIP4Cir.
  --protocol combiner   Caption-only val gallery (~8.6k images), reference masked.
                        Matches COMBINER (IEEE TIP'26, 72.77 mean).
  --protocol both       Evaluates both protocols in a single pass (default for FashionIQ).

CIRR always evaluates on the full gallery with reference masked, writing metrics.json on val
and official submission payloads (recall.json, recall_subset.json) on test1.

Examples (run from CIR_code/):
  python evaluate.py --dataset fashioniq --split val --run ours-b4 --tag b4
  python evaluate.py --dataset cirr --split val --run ours-b4 --tag b4
  python evaluate.py --dataset cirr --split test1 --run ours-b4 --tag b4
"""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

import assets
from backbone import ClipTower
from data import load_split
from datapool import FeaturePool, load_hub
from method import CIRModel, VARIANT_FLAGS
from metrics import PROTOCOL, cirr_submission, rank_query, scope_signature, summarize
from runtime import distributed, experiment_dir, synchronize, write_json


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=["fashioniq", "cirr"])
    parser.add_argument("--split", required=True, choices=["val", "test1"])
    parser.add_argument("--run", default="ours-b4")
    parser.add_argument("--tag", default="ours", help="Subfolder under eval/.")
    parser.add_argument("--checkpoint", type=Path, help="Defaults to <run>/train/last.pt.")
    parser.add_argument("--protocol", choices=["both", "standard", "combiner"], default="both",
                        help="FashionIQ gallery protocol (ignored on CIRR).")
    parser.add_argument("--baseline", choices=["none", "add", "image", "text"], default="none",
                        help="Zero-shot CLIP-H baseline instead of a trained checkpoint.")
    parser.add_argument("--baseline-scale", type=float, default=1.0)
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--assets-root", type=Path, default=assets.DEFAULT_ASSETS)
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--clip-path", type=Path,
                        default=Path("../CIR_data/pretrained/CLIP-ViT-H-14-laion2B-s32B-b79K"))
    parser.add_argument("--basis", choices=["displacement", "static"], default=None,
                        help="Override hub basis (defaults to checkpoint meta).")
    parser.add_argument("--topk", type=int, default=100, help="Top-K candidates for local rerank.")
    parser.add_argument("--no-local", action="store_true", help="Disable local rerank at eval.")
    parser.add_argument("--block", type=int, default=256, help="Queries per resumable shard.")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--clean", action="store_true")
    return parser.parse_args()


class ZeroShotCLIP:
    """Zero-shot CLIP-H query scorer sharing the same interface as CIRModel."""

    def __init__(self, clip, mode, scale):
        self.clip = clip.eval()
        self.mode = mode
        self.scale = float(scale)
        self.variant = f"zs-{mode}"
        self.flags = dict(gate=False, phi=False, calibrate=False,
                          complement=False, keep_gate=False, local=False)

    def encode_text(self, captions, device):
        return self.clip.encode_text(captions, device)

    def gallery_vectors(self, clip_global, dino_cls):
        return F.normalize(clip_global.float(), dim=-1)

    def encode_query(self, ref_clip, ref_dino, ref_values, word, word_mask, text_eos):
        ref = F.normalize(ref_clip.float(), dim=-1)
        txt = F.normalize(text_eos.float(), dim=-1)
        if self.mode == "text":
            target = txt
        elif self.mode == "image":
            target = ref
        else:
            target = F.normalize(ref + self.scale * txt, dim=-1)
        return {"reference": ref, "target": target}

    def score_first(self, query, gallery_vec, gal_dino=None, ref_dino=None):
        return query["target"] @ gallery_vec.t()


def load_eval_model(args, run_dir, device):
    clip = ClipTower(args.clip_path, need_text=True, need_vision=False).to(device)
    if args.baseline != "none":
        return ZeroShotCLIP(clip, args.baseline, args.baseline_scale), "displacement"

    ckpt = args.checkpoint or (run_dir / "train" / "last.pt")
    if not ckpt.is_file():
        raise FileNotFoundError(f"Missing checkpoint {ckpt}. Train first or pass --baseline.")
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    meta = payload["meta"]
    variant = meta["variant"]
    basis = args.basis or meta.get("basis", "displacement")
    hub = load_hub(args.assets_root, args.dataset, basis) if VARIANT_FLAGS[variant]["complement"] else None

    model = CIRModel(clip, hub=hub, variant=variant)
    lora_cfg = meta.get("lora")
    if lora_cfg is not None:
        model.enable_text_lora(lora_cfg["rank"], lora_cfg["alpha"], dropout=lora_cfg.get("dropout", 0.0))
    model.load_trainable_state(payload["weights"])
    model.to(device).eval()
    return model, basis


@torch.inference_mode()
def build_static_galleries(model, pool, gallery_dict, need_hub):
    """Precompute static gallery vectors v~_j (and hub terms) ONCE per category."""
    rows_by_cat, pos_by_cat = pool.gallery_index(gallery_dict)
    cache = {}
    for cat, g_rows in rows_by_cat.items():
        g_vec = model.gallery_vectors(
            pool.clip_global[g_rows].to(pool.device),
            pool.dino_cls[g_rows].to(pool.device),
        )
        gal_dino = pool.dino_hub_of(g_rows) if need_hub else None
        cache[cat] = {
            "rows": g_rows,
            "names": gallery_dict[cat],
            "pos": pos_by_cat[cat],
            "vec": g_vec,
            "dino": gal_dino,
        }
    return cache


@torch.inference_mode()
def score_block(model, pool, rows, gallery_cache, mask_ref, use_local, topk):
    """Score one block of queries against cached static galleries + Top-K local rerank."""
    device = pool.device
    ref_rows = pool.rows([q.reference for q in rows])
    word, word_mask, text_eos = model.encode_text([q.caption for q in rows], device)
    ref_vals = pool.values_of(ref_rows) if model.flags["gate"] else None
    query = model.encode_query(
        pool.clip_global[ref_rows].to(device),
        pool.dino_cls[ref_rows].to(device),
        ref_vals, word, word_mask, text_eos,
    )

    records = []
    for cat in dict.fromkeys(q.category for q in rows):
        idx = [i for i, q in enumerate(rows) if q.category == cat]
        g = gallery_cache[cat]
        sub_q = {k: v[idx] for k, v in query.items()}
        ref_dino = pool.dino_hub_of(ref_rows[idx]) if model.flags["complement"] else None
        s1 = model.score_first(sub_q, g["vec"], gal_dino=g["dino"], ref_dino=ref_dino)

        for local_i, q_i in enumerate(idx):
            item = rows[q_i]
            row_score = s1[local_i]
            if use_local and topk > 1:
                take = min(topk, row_score.numel())
                top_pos = torch.topk(row_score, take).indices
                top_asset_rows = g["rows"][top_pos.cpu()]
                u_c, u_d = pool.modes_of(top_asset_rows)
                spaces = model.local_subspaces(u_c, u_d).unsqueeze(0)        # [1, take, d, k]
                one_q = {k: v[local_i:local_i + 1] for k, v in sub_q.items()}
                bonus = model.score_local(one_q, spaces)[0]                  # [take]
                row_score = row_score.clone()
                row_score[top_pos] = row_score[top_pos] + bonus
            records.append(rank_query(item, g["names"], row_score.cpu(), g["pos"], mask_reference=mask_ref))
    return records


def active_protocols(dataset, requested):
    if dataset == "cirr":
        return [("cirr", False)]
    if requested == "both":
        return [("standard", False), ("combiner", True)]
    if requested == "standard":
        return [("standard", False)]
    return [("combiner", True)]


def main():
    args = parse_args()
    run_dir = experiment_dir(args)
    if args.tag in {"", ".", ".."} or Path(args.tag).name != args.tag:
        raise ValueError("--tag must be a single directory name.")

    label = args.tag if args.baseline == "none" else f"zs-{args.baseline}"
    if args.baseline != "none" and args.baseline_scale != 1.0:
        label = f"{label}-s{args.baseline_scale:g}"
    output = run_dir / "eval" / label / args.split / (f"first-{args.limit}" if args.limit else "all")

    with distributed() as runtime:
        rank, world, device = runtime
        bench = load_split(args.data_root, args.dataset, args.split, args.limit, rank == 0)
        model, basis = load_eval_model(args, run_dir, device)
        use_local = bool(model.flags["local"]) and not args.no_local

        pool = FeaturePool(
            args.assets_root, bench, device,
            basis=basis,
            need_hub=model.flags["complement"],
            need_values=model.flags["gate"],
            need_modes=use_local,
        )

        proto_list = active_protocols(bench.dataset, args.protocol)
        if rank == 0:
            print(
                f"Eval | {bench.dataset}/{bench.split} | {len(bench.queries)} queries | "
                f"{model.variant} | local={'on' if use_local else 'off'} (top-{args.topk}) | "
                f"protocols={[p for p, _ in proto_list]} | {output}",
                flush=True,
            )
            output.mkdir(parents=True, exist_ok=True)
        synchronize()

        summary_all = {}
        for proto_name, mask_ref in proto_list:
            if bench.dataset == "fashioniq" and proto_name == "standard":
                gallery_dict = bench.index_galleries
            else:
                gallery_dict = bench.galleries
                if bench.dataset == "cirr":
                    mask_ref = True

            g_cache = build_static_galleries(model, pool, gallery_dict, model.flags["complement"])
            shard_dir = output / f"rankings_{proto_name}"
            n_blocks = (len(bench.queries) + args.block - 1) // args.block
            my_blocks = [b for b in range(n_blocks) if b % world == rank]

            elapsed = 0.0
            for b in tqdm(my_blocks, desc=f"{proto_name} (rank 0)", unit="block", disable=rank != 0):
                start, end = b * args.block, min((b + 1) * args.block, len(bench.queries))
                shard = shard_dir / f"{start:06d}-{end:06d}.json"
                expected = [q.key for q in bench.queries[start:end]]
                if shard.is_file() and not args.clean:
                    with shard.open(encoding="utf-8") as handle:
                        if [r["key"] for r in json.load(handle)] != expected:
                            raise ValueError(f"{shard} has mismatched queries; re-run with --clean.")
                    continue
                t0 = time.perf_counter()
                recs = score_block(model, pool, bench.queries[start:end], g_cache, mask_ref,
                                   use_local, args.topk)
                elapsed += time.perf_counter() - t0
                write_json(shard, recs)
            synchronize()

            if rank != 0:
                continue

            records = []
            for b in range(n_blocks):
                start, end = b * args.block, min((b + 1) * args.block, len(bench.queries))
                with (shard_dir / f"{start:06d}-{end:06d}.json").open(encoding="utf-8") as handle:
                    records.extend(json.load(handle))

            ms_per_q = 1e3 * elapsed / max(1, len(bench.queries))
            if bench.split == "val":
                report = summarize(bench.dataset, records)
                report["ms_per_query"] = round(ms_per_q, 2)
                report["gallery_sizes"] = {k: len(v) for k, v in gallery_dict.items()}
                report["mask_reference"] = mask_ref
                summary_all[proto_name] = report
                print(f"\n=== Protocol: {proto_name} (mask_ref={mask_ref}, {ms_per_q:.2f} ms/q) ===")
                print(json.dumps(report["metrics"], indent=2), flush=True)
            else:
                g_sub, s_sub = cirr_submission(records)
                write_json(output / "recall.json", g_sub)
                write_json(output / "recall_subset.json", s_sub)
                print(f"Wrote CIRR test1 submission: {output}/recall.json & recall_subset.json", flush=True)

        if rank == 0 and bench.split == "val":
            payload = {
                "dataset": bench.dataset,
                "split": bench.split,
                "variant": model.variant,
                "basis": basis,
                "topk": args.topk,
                "local": use_local,
                "protocol_ref": PROTOCOL,
                "scope_sha256": scope_signature(bench),
                "results": summary_all,
            }
            write_json(output / "metrics.json", payload)
            print(f"Saved metrics: {output / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
