"""Mechanistic diagnostic probe for arbitrary trained runs on a given dataset.

Reuses the exact metrics from `probe_mechanism_2x2.py` (unmasked ref@1, ref>tgt,
target-minus-ref margin, same-ref different-edit separation, top-1 error anatomy,
hubness gap, and CIRCUS human-validated true-composition subset) across any list of
ablation runs under `<runs-root>/<dataset>/<run>/train/best.pt`.

Outputs strictly to `../CIR_data/analysis/lbg_ablation_probe/<dataset>/` with resume & `--clean`.
Run from CIR_code/:
  python probes/probe_ablation_runs.py --dataset cirr \
    --runs cirr-ab-no-refneg,cirr-ab-no-nb,cirr-ab-no-rev,cirr-ab-no-rel,cirr-ab-no-mm,cirr-ab-euc-mm,cirr-ab-nb-ref
"""

import argparse
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import load_split
from eval import (
    active_protocols,
    compute_dual_log_partition_biases,
    encode_queries,
    encode_unique_gallery,
    load_checkpoint,
)
from probe_mechanism_2x2 import load_circus_keys, score_and_analyze_mode
from runtime import write_json


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", required=True, choices=["cirr", "fashioniq", "shoes"])
    parser.add_argument("--runs", required=True, help="Comma-separated run names under <runs-root>/<dataset>/.")
    parser.add_argument("--bank-size", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--runs-root", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument(
        "--circus-csv",
        type=Path,
        default=Path("../CIR_data/analysis/circus_v31_20261218/validated_ranks.csv"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("../CIR_data/analysis/lbg_ablation_probe"),
    )
    parser.add_argument(
        "--clip-path",
        type=Path,
        default=Path("../CIR_data/pretrained/CLIP-ViT-H-14-laion2B-s32B-b79K"),
    )
    parser.add_argument("--clean", action="store_true")
    return parser.parse_args()


def probe_single_run(dataset, run_name, args, circus_map, device):
    t0 = time.perf_counter()
    ckpt_path = args.runs_root / dataset / run_name / "train" / "best.pt"
    model, meta = load_checkpoint(ckpt_path, args.clip_path, device)
    tau_train = float(model.scale.detach().float().item())
    use_dict = bool(meta.get("use_dict", False))

    bench = load_split(
        args.data_root, dataset, "val", 0, show_progress=False, combiner_text=use_dict
    )
    proto_list = active_protocols(dataset, "both")
    union_gal = (
        bench.index_galleries
        if (dataset == "fashioniq" and bench.index_galleries)
        else bench.galleries
    )
    gal_union = encode_unique_gallery(
        model,
        bench.image_paths,
        union_gal,
        device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        show_progress=False,
    )
    q_vecs = encode_queries(
        model,
        bench.image_paths,
        bench.queries,
        device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        show_progress=False,
    )
    bank_sizes = compute_dual_log_partition_biases(
        model,
        args.data_root,
        dataset,
        gal_union,
        device,
        tau_train,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        bank_size=args.bank_size,
        show_progress=False,
        bank_dataset=dataset,
        use_dict=use_dict,
    )

    modes = {
        "raw": score_and_analyze_mode(
            dataset, bench, q_vecs, gal_union, proto_list, circus_map, use_dual=False, device=device
        )
    }
    if bool(model.bi_gibbs):
        modes["dual"] = score_and_analyze_mode(
            dataset, bench, q_vecs, gal_union, proto_list, circus_map, use_dual=True, device=device
        )

    del model, gal_union, q_vecs
    torch.cuda.empty_cache()

    return {
        "dataset": dataset,
        "run": run_name,
        "variant": meta.get("variant"),
        "epoch": meta.get("epoch"),
        "tau_train": round(tau_train, 4),
        "meta_flags": {
            "use_ref_neg": meta.get("use_ref_neg"),
            "use_reverse_contrast": meta.get("use_reverse_contrast"),
            "rel_weight": meta.get("rel_weight"),
            "neighborhood_size": meta.get("neighborhood_size"),
            "neighborhood_by": meta.get("neighborhood_by"),
            "minimax_rho": meta.get("minimax_rho"),
            "minimax_metric": meta.get("minimax_metric"),
        },
        "bank_sizes": bank_sizes,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "modes": modes,
    }


def main():
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required to run probe_ablation_runs.py.")
    device = torch.device("cuda")

    out_dir = args.output_root / args.dataset
    if args.clean and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    circus_map = load_circus_keys(args.circus_csv)
    runs = [r.strip() for r in args.runs.split(",") if r.strip()]
    if not runs:
        raise ValueError("--runs must contain at least one run name.")

    summary = {}
    bar = tqdm(runs, desc=f"Ablation Probe ({args.dataset})")
    for run_name in bar:
        bar.set_postfix(run=run_name)
        cache_file = out_dir / f"{run_name}.json"
        if cache_file.is_file() and not args.clean:
            with cache_file.open(encoding="utf-8") as handle:
                rep = json.load(handle)
        else:
            rep = probe_single_run(args.dataset, run_name, args, circus_map, device)
            write_json(cache_file, rep)
        summary[run_name] = rep

    write_json(out_dir / "summary.json", summary)

    p_key = "standard" if args.dataset == "fashioniq" else args.dataset
    print(f"\n================ 拆解消融机制诊断 ({args.dataset.upper()}) ================")
    header = (
        f"{'Run':<20} {'Mode':<5} {'Primary':>8} {'ref@1%':>8} {'ref>tgt%':>9} "
        f"{'margin':>8} {'q·vref':>7} {'sameR_cos':>10} {'crossAcc%':>10} {'wHubGap':>8} {'CIRCUS':>7}"
    )
    print(header)
    print("-" * len(header))
    for rname, rep in summary.items():
        for mname in ("raw", "dual"):
            if mname not in rep["modes"]:
                continue
            m = rep["modes"][mname]
            prim = m["protocols"][p_key]["primary"]
            ur = m["unmasked_ref"]
            pe = m["paired_same_ref_edit"]
            ea = m["error_anatomy"]
            circ = m["circus"][p_key]["all"]["primary"] if p_key in m["circus"] else 0.0
            print(
                f"{rname:<20} {mname:<5} {prim:>8.2f} {ur['ref_top1_pct']:>8.2f} "
                f"{ur['ref_beats_tgt_pct']:>9.2f} {ur['mean_margin_tgt_minus_ref']:>+8.4f} "
                f"{ur['mean_cos_q_vref']:>7.4f} {pe['mean_cos_same_ref_diff_edit']:>10.4f} "
                f"{pe['cross_edit_acc_pct']:>10.2f} {ea['mean_wrong_minus_tgt_hubness']:>+8.4f} "
                f"{circ:>7.2f}"
            )
    print(f"\n结果已保存: {out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
