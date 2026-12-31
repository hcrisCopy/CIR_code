"""Mechanistic diagnostic probe across the 2x2 ablation variants (plain, local_only, gibbs_only, ours).

Evaluates trained checkpoints strictly in inference mode (zero retraining) to test:
  1. Unmasked reference self-retrieval (`unmasked ref@1`, `ref_beats_tgt`, `tgt_beats_ref`,
     and target-vs-reference similarity margin) -- isolating whether pre-pooling local basis
     reading amplifies reference-copying under standard one-way random-batch training.
  2. Same-reference, different-edit query separation (`mean_cos_same_ref_diff_edit` and
     paired cross-edit discrimination accuracy) -- testing whether queries respond to the
     modification text instead of sticking to the reference image.
  3. Top-1 error anatomy (visual-proximity trap vs. gallery hubness bias).
  4. CIRCUS human-validated true-composition subset performance (CIRR 303q, FashionIQ 586q).

Outputs strictly to `../CIR_data/analysis/lbg_mechanism_probe/` with per-model resume and `--clean`.
Run from CIR_code/:
  python probes/probe_mechanism_2x2.py --datasets cirr,fashioniq,shoes --batch-size 256 --num-workers 8
"""

import argparse
from collections import defaultdict
import csv
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data import load_split
from eval import (
    active_protocols,
    compute_dual_log_partition_biases,
    encode_queries,
    encode_unique_gallery,
    load_checkpoint,
)
from metrics import rank_query, summarize
from runtime import write_json


RUN_PREFIX = {"cirr": "cirr", "fashioniq": "fiq", "shoes": "shoes"}
VARIANT_SPECS = [
    ("plain", "plain"),
    ("local_only", "local"),
    ("gibbs_only", "gibbs"),
    ("ours", "ours"),
]


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--datasets", default="cirr,fashioniq,shoes")
    parser.add_argument("--variants", default="plain,local_only,gibbs_only,ours")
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
        default=Path("../CIR_data/analysis/lbg_mechanism_probe"),
    )
    parser.add_argument(
        "--clip-path",
        type=Path,
        default=Path("../CIR_data/pretrained/CLIP-ViT-H-14-laion2B-s32B-b79K"),
    )
    parser.add_argument("--clean", action="store_true")
    return parser.parse_args()


def load_circus_keys(csv_path: Path):
    """Load validated CIRCUS query keys grouped by dataset and split (solved/unsolved)."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing CIRCUS validated subset CSV: {csv_path}")
    by_ds = defaultdict(lambda: {"all": set(), "solved": set(), "unsolved": set()})
    with csv_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            ds = row["dataset"].strip()
            key = row["query_key"].strip()
            split = row["circus_split"].strip()
            if split not in {"solved", "unsolved"}:
                raise ValueError(f"Unexpected circus_split {split!r} for {ds}/{key}.")
            by_ds[ds]["all"].add(key)
            by_ds[ds][split].add(key)
    return by_ds


def primary_value(dataset, metrics_dict):
    if dataset == "cirr":
        return float(metrics_dict["mean(R@5,Rs@1)"])
    if dataset == "fashioniq":
        return float(metrics_dict["mean(R@10,R@50)"])
    return float(metrics_dict["mean(R@1,R@10,R@50)"])


def score_and_analyze_mode(
    dataset,
    bench,
    q_vecs,
    gal_union,
    proto_list,
    circus_map,
    use_dual,
    device,
):
    """Compute official metrics, unmasked ref metrics, paired edit separation, and CIRCUS subsets."""
    # Precompute full score matrices per category on the union gallery.
    scores_by_cat = {}
    q_indices_by_cat = {}
    for cat in dict.fromkeys(q.category for q in bench.queries):
        q_idx = [i for i, q in enumerate(bench.queries) if q.category == cat]
        q_indices_by_cat[cat] = q_idx
        g = gal_union[cat]
        qv = q_vecs[q_idx].to(device).float()
        mat = qv @ g["vec"].float().t()
        if use_dual:
            if g.get("dual_bias") is None:
                raise RuntimeError(f"Dual bias requested for {dataset}/{cat} but not computed.")
            mat = mat - 0.5 * g["dual_bias"].float().unsqueeze(0)
        scores_by_cat[cat] = mat.cpu().numpy()

    # 1. Official protocols + CIRCUS subset slices.
    protocol_reports = {}
    circus_reports = {}
    records_by_proto = {}
    for pname, mask_ref in proto_list:
        g_dict = (
            bench.index_galleries
            if (dataset == "fashioniq" and pname == "standard")
            else bench.galleries
        )
        records = []
        for cat, q_idx in q_indices_by_cat.items():
            names = g_dict[cat]
            pos = {n: i for i, n in enumerate(names)}
            full_mat = scores_by_cat[cat]
            if g_dict is (
                bench.index_galleries
                if (dataset == "fashioniq" and bench.index_galleries)
                else bench.galleries
            ):
                mat = full_mat
            else:
                take = np.array([gal_union[cat]["pos"][n] for n in names], dtype=np.int64)
                mat = full_mat[:, take]
            for local_i, qi in enumerate(q_idx):
                records.append(
                    rank_query(
                        bench.queries[qi],
                        names,
                        mat[local_i],
                        pos,
                        mask_reference=mask_ref,
                    )
                )
        records_by_proto[pname] = records
        rep = summarize(dataset, records)
        protocol_reports[pname] = {
            "primary": round(primary_value(dataset, rep["metrics"]), 2),
            "metrics": {k: round(float(v), 2) for k, v in rep["metrics"].items()},
        }

        if dataset in circus_map:
            c_slices = {}
            for sname in ("all", "solved", "unsolved"):
                kset = circus_map[dataset][sname]
                sub_recs = [r for r in records if r["key"] in kset]
                if not sub_recs:
                    raise ValueError(f"Zero matched CIRCUS records for {dataset}/{pname}/{sname}.")
                s_rep = summarize(dataset, sub_recs)
                c_slices[sname] = {
                    "n": len(sub_recs),
                    "primary": round(primary_value(dataset, s_rep["metrics"]), 2),
                    "metrics": {k: round(float(v), 2) for k, v in s_rep["metrics"].items()},
                }
            # Non-CIRCUS remainder for direct contrast.
            rest_recs = [r for r in records if r["key"] not in circus_map[dataset]["all"]]
            r_rep = summarize(dataset, rest_recs)
            c_slices["non_circus"] = {
                "n": len(rest_recs),
                "primary": round(primary_value(dataset, r_rep["metrics"]), 2),
            }
            circus_reports[pname] = c_slices

    # 2. Unmasked reference self-retrieval & margin diagnostics on the complete union gallery.
    n_valid = 0
    ref_top1 = 0
    ref_beats_tgt = 0
    tgt_top1_unmasked = 0
    margins_tgt_ref = []
    cos_q_vref = []
    cos_q_vtgt = []

    # CIRR unmasked 6-image subset checks.
    cirr_sub_valid = 0
    cirr_sub_ref_top1 = 0
    cirr_sub_tgt_top1_unmasked = 0

    # Top-1 error anatomy (under primary masked/unmasked gallery).
    n_top1_miss = 0
    wrong_closer_to_ref = 0
    wrong_hub_gaps = []

    # Group queries by (category, reference) for paired same-ref different-edit diagnostics.
    by_ref = defaultdict(list)

    for cat, q_idx in q_indices_by_cat.items():
        g = gal_union[cat]
        pos = g["pos"]
        g_vec_cpu = g["vec"].detach().float().cpu().numpy()
        g_bias_cpu = (
            g["dual_bias"].detach().float().cpu().numpy()
            if g.get("dual_bias") is not None
            else None
        )
        mat = scores_by_cat[cat]
        top1_unmasked = mat.argmax(axis=1)

        # Also compute masked top-1 for error anatomy when reference is excluded.
        mat_masked = mat.copy()
        for local_i, qi in enumerate(q_idx):
            q = bench.queries[qi]
            r_pos = pos[q.reference]
            t_pos = pos[q.target]
            if q.reference == q.target:
                continue
            n_valid += 1
            s_ref = float(mat[local_i, r_pos])
            s_tgt = float(mat[local_i, t_pos])
            margins_tgt_ref.append(s_tgt - s_ref)

            qv_np = q_vecs[qi].float().numpy()
            cos_q_vref.append(float(np.dot(qv_np, g_vec_cpu[r_pos])))
            cos_q_vtgt.append(float(np.dot(qv_np, g_vec_cpu[t_pos])))

            if int(top1_unmasked[local_i]) == r_pos:
                ref_top1 += 1
            if int(top1_unmasked[local_i]) == t_pos:
                tgt_top1_unmasked += 1
            if s_ref > s_tgt:
                ref_beats_tgt += 1

            by_ref[(cat, q.reference)].append((qi, local_i, t_pos))

            if dataset == "cirr":
                grp_pos = [pos[m] for m in q.group]
                grp_scores = mat[local_i, grp_pos]
                best_m = grp_pos[int(np.argmax(grp_scores))]
                cirr_sub_valid += 1
                if best_m == r_pos:
                    cirr_sub_ref_top1 += 1
                if best_m == t_pos:
                    cirr_sub_tgt_top1_unmasked += 1

            # Top-1 error anatomy (mask reference so we inspect non-reference distractors).
            mat_masked[local_i, r_pos] = -1e9
            w_pos = int(np.argmax(mat_masked[local_i]))
            if w_pos != t_pos:
                n_top1_miss += 1
                sim_r_w = float(np.dot(g_vec_cpu[r_pos], g_vec_cpu[w_pos]))
                sim_r_t = float(np.dot(g_vec_cpu[r_pos], g_vec_cpu[t_pos]))
                if sim_r_w > sim_r_t:
                    wrong_closer_to_ref += 1
                if g_bias_cpu is not None:
                    wrong_hub_gaps.append(float(g_bias_cpu[w_pos] - g_bias_cpu[t_pos]))

    # 3. Same-reference, different-edit paired tests.
    pair_cos = []
    cross_correct = 0
    cross_total = 0
    for (cat, _ref), items in by_ref.items():
        if len(items) < 2:
            continue
        mat = scores_by_cat[cat]
        for a in range(len(items)):
            qi_a, li_a, tp_a = items[a]
            qa_vec = q_vecs[qi_a].float().numpy()
            for b in range(a + 1, len(items)):
                qi_b, li_b, tp_b = items[b]
                if tp_a == tp_b:
                    continue
                qb_vec = q_vecs[qi_b].float().numpy()
                pair_cos.append(float(np.dot(qa_vec, qb_vec)))
                # Directional cross-edit discrimination: does q_a prefer t_a over t_b, and vice versa?
                cross_total += 2
                if float(mat[li_a, tp_a]) > float(mat[li_a, tp_b]):
                    cross_correct += 1
                if float(mat[li_b, tp_b]) > float(mat[li_b, tp_a]):
                    cross_correct += 1

    unmasked_stats = {
        "n_valid": n_valid,
        "ref_top1_pct": round(100.0 * ref_top1 / max(1, n_valid), 2),
        "ref_beats_tgt_pct": round(100.0 * ref_beats_tgt / max(1, n_valid), 2),
        "tgt_beats_ref_pct": round(100.0 * (n_valid - ref_beats_tgt) / max(1, n_valid), 2),
        "tgt_top1_unmasked_pct": round(100.0 * tgt_top1_unmasked / max(1, n_valid), 2),
        "mean_margin_tgt_minus_ref": round(float(np.mean(margins_tgt_ref)), 4),
        "mean_cos_q_vref": round(float(np.mean(cos_q_vref)), 4),
        "mean_cos_q_vtgt": round(float(np.mean(cos_q_vtgt)), 4),
    }
    if dataset == "cirr":
        unmasked_stats["cirr_subset_unmasked_ref_top1_pct"] = round(
            100.0 * cirr_sub_ref_top1 / max(1, cirr_sub_valid), 2
        )
        unmasked_stats["cirr_subset_unmasked_rs1_pct"] = round(
            100.0 * cirr_sub_tgt_top1_unmasked / max(1, cirr_sub_valid), 2
        )

    paired_edit_stats = {
        "n_pairs": len(pair_cos),
        "mean_cos_same_ref_diff_edit": round(float(np.mean(pair_cos)), 4) if pair_cos else None,
        "cross_edit_acc_pct": round(100.0 * cross_correct / max(1, cross_total), 2)
        if cross_total
        else None,
    }

    error_anatomy = {
        "n_top1_miss": n_top1_miss,
        "wrong_closer_to_ref_pct": round(100.0 * wrong_closer_to_ref / max(1, n_top1_miss), 2),
        "mean_wrong_minus_tgt_hubness": round(float(np.mean(wrong_hub_gaps)), 4)
        if wrong_hub_gaps
        else None,
    }

    return {
        "protocols": protocol_reports,
        "unmasked_ref": unmasked_stats,
        "paired_same_ref_edit": paired_edit_stats,
        "error_anatomy": error_anatomy,
        "circus": circus_reports,
    }


def evaluate_checkpoint(dataset, variant_name, run_suffix, args, circus_map, device):
    """Run all mechanistic diagnostics for one (dataset, variant) checkpoint."""
    t0 = time.perf_counter()
    run_name = f"{RUN_PREFIX[dataset]}-{run_suffix}"
    ckpt_path = args.runs_root / dataset / run_name / "train" / "best.pt"
    model, meta = load_checkpoint(ckpt_path, args.clip_path, device)
    if meta["variant"] != variant_name:
        raise ValueError(
            f"Checkpoint {ckpt_path} has variant={meta['variant']!r}, expected {variant_name!r}."
        )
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

    # Always compute training-bank hubness bias so error anatomy has comparable hubness metrics
    # across all 4 variants, and `bi_gibbs` variants can also report exact dual scoring.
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

    modes = {}
    modes["raw"] = score_and_analyze_mode(
        dataset, bench, q_vecs, gal_union, proto_list, circus_map, use_dual=False, device=device
    )
    if bool(model.bi_gibbs):
        modes["dual"] = score_and_analyze_mode(
            dataset, bench, q_vecs, gal_union, proto_list, circus_map, use_dual=True, device=device
        )

    del model, gal_union, q_vecs
    torch.cuda.empty_cache()

    return {
        "dataset": dataset,
        "variant": variant_name,
        "run": run_name,
        "checkpoint": str(ckpt_path),
        "epoch": meta.get("epoch"),
        "tau_train": round(tau_train, 4),
        "use_dict": use_dict,
        "bank_sizes": bank_sizes,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "modes": modes,
    }


def print_summary_table(summary):
    print("\n================ 2x2 机制诊断汇总 (RAW 原始余弦同口径) ================")
    for ds, vmap in summary.items():
        print(f"\n[{ds.upper()}]")
        header = (
            f"{'Variant':<12} {'Mode':<5} {'Primary':>8} {'ref@1%':>8} {'ref>tgt%':>9} "
            f"{'margin':>8} {'q·vref':>7} {'sameR_cos':>10} {'crossAcc%':>10} {'wNearR%':>8}"
        )
        print(header)
        print("-" * len(header))
        p_key = "standard" if ds == "fashioniq" else ds
        for vname, rep in vmap.items():
            for mname in ("raw", "dual"):
                if mname not in rep["modes"]:
                    continue
                m = rep["modes"][mname]
                prim = m["protocols"][p_key]["primary"]
                ur = m["unmasked_ref"]
                pe = m["paired_same_ref_edit"]
                ea = m["error_anatomy"]
                print(
                    f"{vname:<12} {mname:<5} {prim:>8.2f} {ur['ref_top1_pct']:>8.2f} "
                    f"{ur['ref_beats_tgt_pct']:>9.2f} {ur['mean_margin_tgt_minus_ref']:>+8.4f} "
                    f"{ur['mean_cos_q_vref']:>7.4f} {pe['mean_cos_same_ref_diff_edit']:>10.4f} "
                    f"{pe['cross_edit_acc_pct']:>10.2f} {ea['wrong_closer_to_ref_pct']:>8.2f}"
                )
        if ds in ("cirr", "fashioniq"):
            print(f"  -- CIRCUS 人审真组合子集 ({ds}) --")
            for vname, rep in vmap.items():
                for mname in ("raw", "dual"):
                    if mname not in rep["modes"]:
                        continue
                    c = rep["modes"][mname]["circus"][p_key]
                    print(
                        f"  {vname:<12} {mname:<5} | all({c['all']['n']})={c['all']['primary']:.2f} "
                        f"| solved({c['solved']['n']})={c['solved']['primary']:.2f} "
                        f"| unsolved({c['unsolved']['n']})={c['unsolved']['primary']:.2f} "
                        f"| rest({c['non_circus']['n']})={c['non_circus']['primary']:.2f}"
                    )


def main():
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required to run probe_mechanism_2x2.py.")
    device = torch.device("cuda")

    if args.clean and args.output_root.exists():
        shutil.rmtree(args.output_root)
    args.output_root.mkdir(parents=True, exist_ok=True)

    circus_map = load_circus_keys(args.circus_csv)
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    wanted_variants = {v.strip() for v in args.variants.split(",") if v.strip()}
    specs = [(v, suf) for v, suf in VARIANT_SPECS if v in wanted_variants]

    jobs = [(ds, v, suf) for ds in datasets for v, suf in specs]
    summary = {ds: {} for ds in datasets}

    bar = tqdm(jobs, desc="2x2 Mechanism Probe")
    for ds, vname, suf in bar:
        bar.set_postfix(dataset=ds, variant=vname)
        cache_file = args.output_root / f"{ds}_{vname}.json"
        if cache_file.is_file() and not args.clean:
            import json

            with cache_file.open(encoding="utf-8") as handle:
                rep = json.load(handle)
        else:
            rep = evaluate_checkpoint(ds, vname, suf, args, circus_map, device)
            write_json(cache_file, rep)
        summary[ds][vname] = rep

    write_json(args.output_root / "summary.json", summary)
    print_summary_table(summary)
    print(f"\n诊断结果已保存: {args.output_root / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
