"""Evaluate a trained CIR V2 checkpoint on FashionIQ (dual protocol) and CIRR (val / test1).

Defaults to evaluating `<output-root>/<dataset>/<run>/train/best.pt`.
Supports single-GPU and single-node multi-GPU DDP (`torchrun --standalone --nproc_per_node=8`),
resumable sharded ranking, and `--clean` reset.

Examples (run from CIR_code/):
  python eval_v2.py --dataset fashioniq --split val --run fiq-v2-base
  python eval_v2.py --dataset cirr --split val --run cirr-v2-ours
  python eval_v2.py --dataset cirr --split test1 --run cirr-v2-ours
"""

import argparse
import json
import shutil
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

import assets
from backbone import ClipTower
from data import load_split
from data_v2 import ImageRowDataset, OnlineImageRowDataset, V2SplitStore
from metrics import PROTOCOL, cirr_submission, rank_query, scope_signature, summarize
from model_v2 import CIRModelV2, VARIANT_CONFIG
from model_v21 import CIRModelV21, VARIANT_CONFIG_V21
from runtime import distributed, experiment_dir, synchronize, write_json

ALL_VARIANTS = {**VARIANT_CONFIG, **VARIANT_CONFIG_V21}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=["fashioniq", "cirr"])
    parser.add_argument("--split", required=True, choices=["val", "test1"])
    parser.add_argument("--run", required=True, help="Experiment run name under runs_v2/<dataset>/.")
    parser.add_argument("--tag", default="best", help="Output subfolder under eval/.")
    parser.add_argument("--checkpoint", type=Path, help="Defaults to <run>/train/best.pt.")
    parser.add_argument("--protocol", choices=["both", "standard", "combiner"], default="both",
                        help="FashionIQ gallery protocol (ignored on CIRR).")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--block", type=int, default=256, help="Queries per resumable shard.")
    parser.add_argument("--limit", type=int, default=0, help="Limit queries for debug (0 = all).")
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--assets-root", type=Path, default=assets.DEFAULT_ASSETS)
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/runs_v2"))
    parser.add_argument("--clip-path", type=Path,
                        default=Path("../CIR_data/pretrained/CLIP-ViT-H-14-laion2B-s32B-b79K"))
    parser.add_argument("--clean", action="store_true")
    return parser.parse_args()


def active_protocols(dataset, requested):
    if dataset == "cirr":
        return [("cirr", True)]
    if requested == "both":
        return [("standard", False), ("combiner", True)]
    if requested == "standard":
        return [("standard", False)]
    return [("combiner", True)]


@torch.inference_mode()
def encode_unique_gallery(model, store, gallery_dict, device, batch_size=256, num_workers=4,
                          show_progress=False, image_paths=None):
    """Precompute static gallery embeddings ONCE across all unique images in gallery_dict."""
    unique_rows = sorted({store.row_of[name] for names in gallery_dict.values() for name in names})
    row_to_pos = {r: i for i, r in enumerate(unique_rows)}

    online = bool(getattr(model, "online_vision", False))
    if online:
        if image_paths is None:
            raise ValueError("online_vision evaluation requires image_paths.")
        ds = OnlineImageRowDataset(store, image_paths, unique_rows)
    else:
        ds = ImageRowDataset(store, unique_rows)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=True)
    vecs, dino_vecs = [], []
    use_dino_proto = model.flags["dino_proto"]
    for batch in tqdm(loader, desc="Encoding gallery", disable=not show_progress, leave=False):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            d_cls = batch["dino_cls"].to(device, dtype=torch.bfloat16, non_blocking=True) if use_dino_proto else None
            d_mod = batch["dino_modes"].to(device, dtype=torch.bfloat16, non_blocking=True) if use_dino_proto else None
            if online:
                px = batch["pixel"].to(device, dtype=torch.bfloat16, non_blocking=True)
                emb, _ = model.encode_gallery_batch(dino_cls=d_cls, dino_modes=d_mod, pixel_values=px)
            else:
                g = batch["global"].to(device, dtype=torch.bfloat16, non_blocking=True)
                p = batch["patch"].to(device, dtype=torch.bfloat16, non_blocking=True)
                v = batch["value"].to(device, dtype=torch.bfloat16, non_blocking=True)
                emb, _ = model.encode_gallery_batch(g, p, v, d_cls, d_mod)
        if isinstance(emb, tuple):
            vecs.append(F.normalize(emb[0].float(), dim=-1).cpu())
            dino_vecs.append(F.normalize(emb[1].float(), dim=-1).cpu())
        else:
            vecs.append(F.normalize(emb.float(), dim=-1).cpu())
    all_vecs = torch.cat(vecs, dim=0)  # [N_unique, D]
    all_dino = torch.cat(dino_vecs, dim=0) if dino_vecs else None

    cache = {}
    need_hub = model.flags["hub_phi"]
    for cat, names in gallery_dict.items():
        cat_rows = [store.row_of[n] for n in names]
        take = torch.tensor([row_to_pos[r] for r in cat_rows], dtype=torch.long)
        g_vec = all_vecs[take].to(device)
        g_dino = all_dino[take].to(device) if all_dino is not None else None
        g_hub = store.hub_slice(cat_rows, device) if need_hub else None
        cache[cat] = {
            "names": names,
            "pos": {n: i for i, n in enumerate(names)},
            "rows": cat_rows,
            "vec": g_vec,
            "dino": g_dino,
            "hub": g_hub,
        }
    return cache


@torch.inference_mode()
def encode_all_queries(model, store, queries, device, batch_size=256, num_workers=4,
                       show_progress=False, image_paths=None):
    """Encode all query embeddings (and optional Space-2 / hub gates) in batches."""
    ref_rows = [store.row_of[q.reference] for q in queries]
    online = bool(getattr(model, "online_vision", False))
    if online:
        if image_paths is None:
            raise ValueError("online_vision evaluation requires image_paths.")
        ds = OnlineImageRowDataset(store, image_paths, ref_rows)
    else:
        ds = ImageRowDataset(store, ref_rows)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=True)

    q_vecs, aux_chunks = [], []
    use_dino_proto = model.flags["dino_proto"]
    use_dino_comp = model.flags.get("dino_comp", False)
    offset = 0
    for batch in tqdm(loader, desc="Encoding queries", disable=not show_progress, leave=False):
        bs = batch["pixel"].shape[0] if online else batch["global"].shape[0]
        caps = [queries[offset + i].caption for i in range(bs)]
        offset += bs
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            d_cls = batch["dino_cls"].to(device, dtype=torch.bfloat16, non_blocking=True) if use_dino_proto else None
            d_mod = batch["dino_modes"].to(device, dtype=torch.bfloat16, non_blocking=True) if use_dino_proto else None
            c_mod = batch["clip_modes"].to(device, dtype=torch.bfloat16, non_blocking=True) if use_dino_comp else None
            if online:
                px = batch["pixel"].to(device, dtype=torch.bfloat16, non_blocking=True)
                qv, aux = model.encode_query_batch(
                    caps, ref_dino_cls=d_cls, ref_dino_modes=d_mod, ref_clip_modes=c_mod, ref_pixel=px,
                )
            else:
                g = batch["global"].to(device, dtype=torch.bfloat16, non_blocking=True)
                p = batch["patch"].to(device, dtype=torch.bfloat16, non_blocking=True)
                v = batch["value"].to(device, dtype=torch.bfloat16, non_blocking=True)
                if use_dino_comp:
                    qv, aux = model.encode_query_batch(caps, g, p, v, d_cls, d_mod, c_mod)
                else:
                    qv, aux = model.encode_query_batch(caps, g, p, v, d_cls, d_mod)
        q_vecs.append(F.normalize(qv.float(), dim=-1).cpu())
        if aux is not None:
            if isinstance(aux, dict):
                aux_chunks.append({
                    k: (F.normalize(val.float(), dim=-1).cpu() if k == "q_d" else val.float().cpu())
                    for k, val in aux.items()
                })
            else:
                aux_chunks.append(aux.float().cpu())

    q_all = torch.cat(q_vecs, dim=0)
    if not aux_chunks:
        g_all = None
    elif isinstance(aux_chunks[0], dict):
        g_all = {k: torch.cat([c[k] for c in aux_chunks], dim=0) for k in aux_chunks[0]}
    else:
        g_all = torch.cat(aux_chunks, dim=0)
    return q_all, g_all, ref_rows


@torch.inference_mode()
def evaluate_in_memory(model, bench, store, device, protocol="both",
                       batch_size=256, num_workers=4, show_progress=False):
    """Fast in-memory evaluation used by train_v2.py at the end of every epoch (rank 0)."""
    model.eval()
    t0 = time.perf_counter()
    q_all, g_all, ref_rows = encode_all_queries(
        model, store, bench.queries, device, batch_size, num_workers,
        show_progress=show_progress, image_paths=bench.image_paths,
    )

    proto_list = active_protocols(bench.dataset, protocol)
    # Encode union of all protocol galleries once (FashionIQ combiner gallery is subset of standard).
    union_gal = bench.index_galleries if (bench.dataset == "fashioniq" and bench.index_galleries) else bench.galleries
    gal_union = encode_unique_gallery(
        model, store, union_gal, device, batch_size, num_workers,
        show_progress=show_progress, image_paths=bench.image_paths,
    )

    summary = {}
    need_hub = model.flags["hub_phi"]
    for pname, mask_ref in proto_list:
        g_dict = bench.index_galleries if (bench.dataset == "fashioniq" and pname == "standard") else bench.galleries
        # Slice precomputed embeddings for this protocol gallery without re-running the network.
        if g_dict is union_gal:
            g_cache = gal_union
        else:
            g_cache = {}
            for cat, names in g_dict.items():
                u_pos = gal_union[cat]["pos"]
                take = torch.tensor([u_pos[n] for n in names], dtype=torch.long)
                cat_rows = [store.row_of[n] for n in names]
                g_cache[cat] = {
                    "names": names,
                    "pos": {n: i for i, n in enumerate(names)},
                    "rows": cat_rows,
                    "vec": gal_union[cat]["vec"][take.to(device)],
                    "dino": (
                        gal_union[cat]["dino"][take.to(device)]
                        if gal_union[cat]["dino"] is not None else None
                    ),
                    "hub": store.hub_slice(cat_rows, device) if need_hub else None,
                }

        records = []
        for cat in dict.fromkeys(q.category for q in bench.queries):
            q_idx = [i for i, q in enumerate(bench.queries) if q.category == cat]
            g = g_cache[cat]
            for s in range(0, len(q_idx), batch_size):
                sub = q_idx[s:s + batch_size]
                qv = q_all[sub].to(device)
                if g_all is None:
                    aux_sub = None
                elif isinstance(g_all, dict):
                    aux_sub = {k: val[sub].to(device) for k, val in g_all.items()}
                else:
                    aux_sub = g_all[sub].to(device)
                sub_ref_rows = [ref_rows[i] for i in sub]
                rhub = store.hub_slice(sub_ref_rows, device) if need_hub else None
                if isinstance(model, CIRModelV21):
                    scores = model.score_queries(
                        qv, g["vec"], aux=aux_sub, ref_hub=rhub, gal_hub=g["hub"],
                        ref_rows=sub_ref_rows, gal_rows=g["rows"], gal_dino=g["dino"],
                    ).cpu()
                else:
                    scores = model.score_queries(qv, g["vec"], gamma=aux_sub, ref_hub=rhub, gal_hub=g["hub"]).cpu()
                for local_i, qi in enumerate(sub):
                    records.append(rank_query(bench.queries[qi], g["names"], scores[local_i],
                                              g["pos"], mask_reference=mask_ref))
        report = summarize(bench.dataset, records)
        report["gallery_sizes"] = {k: len(v) for k, v in g_dict.items()}
        report["mask_reference"] = mask_ref
        summary[pname] = report

    elapsed = time.perf_counter() - t0
    return summary, elapsed


def build_v2_model(clip, variant, meta):
    """Unified factory supporting both V2.0 (`v2_*`) and V2.1 (`v21_*`) variants."""
    if variant in VARIANT_CONFIG_V21:
        return CIRModelV21(
            clip,
            variant=variant,
            dropout=meta.get("dropout", 0.5),
            patch_drop=meta.get("patch_drop", 0.4),
            feat_noise=meta.get("feat_noise", 0.25),
            label_smoothing=meta.get("label_smoothing", 0.05),
            kl_temp=meta.get("kl_temp", 0.1),
            kl_weight=meta.get("kl_weight", 1.0),
            dino_kl_weight=meta.get("dino_kl_weight", 0.35),
            dino_alpha_max=meta.get("dino_alpha_max", 0.25),
            hub_gamma_max=meta.get("hub_gamma_max", 0.18),
            ref_margin=meta.get("ref_margin", 0.0),
            dino_aux_weight=meta.get("dino_aux_weight", 0.3),
            online_vision=meta.get("online_vision", False),
            unfreeze_vision_layers=meta.get("unfreeze_vision_layers", 0),
            unfreeze_text_layers=meta.get("unfreeze_text_layers", 0),
            grad_checkpoint=meta.get("grad_checkpoint", False),
            clip_dropout=meta.get("clip_dropout", 0.0),
            tangent_edit=meta.get("tangent_edit", False),
            free_skips=meta.get("free_skips", False),
            mrc_weight=meta.get("mrc_weight", 0.0),
            gate_topk=meta.get("gate_topk", 0),
        )
    if variant in VARIANT_CONFIG:
        return CIRModelV2(
            clip,
            variant=variant,
            dropout=meta.get("dropout", 0.5),
            patch_drop=meta.get("patch_drop", 0.4),
            feat_noise=meta.get("feat_noise", 0.1),
            label_smoothing=meta.get("label_smoothing", 0.05),
            kl_temp=meta.get("kl_temp", 0.1),
            kl_weight=meta.get("kl_weight", 1.0),
            dino_kl_weight=meta.get("dino_kl_weight", 0.35),
            dino_alpha_max=meta.get("dino_alpha_max", 0.15),
            hub_gamma_max=meta.get("hub_gamma_max", 0.15),
            phi_weight=meta.get("phi_weight", 0.2),
        )
    raise ValueError(f"Unsupported variant {variant!r}; choose from {sorted(ALL_VARIANTS)}.")


def load_v2_checkpoint(ckpt_path, clip_path, device):
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing V2 checkpoint: {ckpt_path}")
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    meta = payload["meta"]
    variant = meta["variant"]
    if variant not in ALL_VARIANTS:
        raise ValueError(f"Unsupported variant {variant!r} in {ckpt_path}.")

    need_vision = bool(meta.get("online_vision", False))
    clip = ClipTower(clip_path, need_text=True, need_vision=need_vision).to(device)
    model = build_v2_model(clip, variant, meta)
    model.load_exported_state(payload["weights"])
    model.to(device).eval()
    return model, meta


def main():
    args = parse_args()
    run_dir = experiment_dir(args)
    if args.tag in {"", ".", ".."} or Path(args.tag).name != args.tag:
        raise ValueError("--tag must be a single directory name.")
    ckpt = args.checkpoint or (run_dir / "train" / "best.pt")
    output = run_dir / "eval" / args.tag / args.split / (f"first-{args.limit}" if args.limit else "all")

    with distributed() as runtime:
        rank, world, device = runtime
        bench = load_split(args.data_root, args.dataset, args.split, args.limit,
                           show_progress=(rank == 0), combiner_training=True)
        model, meta = load_v2_checkpoint(ckpt, args.clip_path, device)
        flags = model.flags

        online = bool(getattr(model, "online_vision", False))
        store = V2SplitStore(
            args.assets_root, args.dataset, args.split,
            need_clip_cache=not online,
            need_dino_cls=(flags["dual_kl"] or flags["dino_proto"] or flags["hub_phi"]),
            need_dino_modes=flags["dino_proto"],
            need_clip_modes=flags.get("dino_comp", False),
            need_hub=flags["hub_phi"],
            basis=meta.get("basis", "static"),
        )
        proto_list = active_protocols(bench.dataset, args.protocol)

        if rank == 0:
            print(
                f"Eval V2 | {bench.dataset}/{bench.split} | {len(bench.queries)} queries | "
                f"variant={model.variant} | online_vis={online} | ckpt={ckpt.name} (ep={meta.get('epoch', '?')}) | "
                f"protocols={[p for p, _ in proto_list]} | {output}",
                flush=True,
            )
            if args.clean and output.exists():
                shutil.rmtree(output)
            output.mkdir(parents=True, exist_ok=True)
        synchronize()

        union_gal = bench.index_galleries if (bench.dataset == "fashioniq" and bench.index_galleries) else bench.galleries
        gal_union = encode_unique_gallery(
            model, store, union_gal, device, args.batch_size, args.num_workers,
            show_progress=(rank == 0), image_paths=bench.image_paths,
        )

        summary_all = {}
        need_hub = flags["hub_phi"]
        for pname, mask_ref in proto_list:
            g_dict = bench.index_galleries if (bench.dataset == "fashioniq" and pname == "standard") else bench.galleries
            if g_dict is union_gal:
                g_cache = gal_union
            else:
                g_cache = {}
                for cat, names in g_dict.items():
                    u_pos = gal_union[cat]["pos"]
                    take = torch.tensor([u_pos[n] for n in names], dtype=torch.long)
                    cat_rows = [store.row_of[n] for n in names]
                    g_cache[cat] = {
                        "names": names,
                        "pos": {n: i for i, n in enumerate(names)},
                        "rows": cat_rows,
                        "vec": gal_union[cat]["vec"][take.to(device)],
                        "dino": (
                            gal_union[cat]["dino"][take.to(device)]
                            if gal_union[cat]["dino"] is not None else None
                        ),
                        "hub": store.hub_slice(cat_rows, device) if need_hub else None,
                    }

            shard_dir = output / f"rankings_{pname}"
            n_blocks = (len(bench.queries) + args.block - 1) // args.block
            my_blocks = [b for b in range(n_blocks) if b % world == rank]
            elapsed = 0.0

            for b in tqdm(my_blocks, desc=f"{pname} (rank 0)", unit="block", disable=(rank != 0)):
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
                q_all, g_all, ref_rows = encode_all_queries(
                    model, store, sub_queries, device, args.batch_size, num_workers=0,
                    show_progress=False, image_paths=bench.image_paths,
                )
                recs = []
                for cat in dict.fromkeys(q.category for q in sub_queries):
                    idx = [i for i, q in enumerate(sub_queries) if q.category == cat]
                    g = g_cache[cat]
                    qv = q_all[idx].to(device)
                    if g_all is None:
                        aux_sub = None
                    elif isinstance(g_all, dict):
                        aux_sub = {k: val[idx].to(device) for k, val in g_all.items()}
                    else:
                        aux_sub = g_all[idx].to(device)
                    sub_ref_rows = [ref_rows[i] for i in idx]
                    rhub = store.hub_slice(sub_ref_rows, device) if need_hub else None
                    if isinstance(model, CIRModelV21):
                        scores = model.score_queries(
                            qv, g["vec"], aux=aux_sub, ref_hub=rhub, gal_hub=g["hub"],
                            ref_rows=sub_ref_rows, gal_rows=g["rows"], gal_dino=g["dino"],
                        ).cpu()
                    else:
                        scores = model.score_queries(qv, g["vec"], gamma=aux_sub, ref_hub=rhub, gal_hub=g["hub"]).cpu()
                    for local_i, qi in enumerate(idx):
                        recs.append(rank_query(sub_queries[qi], g["names"], scores[local_i],
                                               g["pos"], mask_reference=mask_ref))
                elapsed += time.perf_counter() - t0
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

            ms_per_q = 1e3 * elapsed / max(1, len(bench.queries))
            if bench.split == "val":
                report = summarize(bench.dataset, records)
                report["ms_per_query"] = round(ms_per_q, 2)
                report["gallery_sizes"] = {k: len(v) for k, v in g_dict.items()}
                report["mask_reference"] = mask_ref
                summary_all[pname] = report
                print(f"\n=== Protocol: {pname} (mask_ref={mask_ref}, {ms_per_q:.2f} ms/q) ===")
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
                "checkpoint": str(ckpt),
                "epoch": meta.get("epoch"),
                "protocol_ref": PROTOCOL,
                "scope_sha256": scope_signature(bench),
                "results": summary_all,
            }
            write_json(output / "metrics.json", payload)
            print(f"Saved metrics: {output / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
