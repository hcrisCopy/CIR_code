"""Controlled Edit-Execution vs. Visual-Preservation diagnostic probe across 2x2 variants.

Uses an independent, 100% frozen CLIP-ViT-H/14 reference oracle (both global [CLS] and
pre-pooling `cpatch_mean` visual similarity, plus frozen text-to-image similarity) to
construct controlled candidate tests without circular model self-evaluation:

  A. Visual-Preservation Test under Satisfied Text Edit (`txt_satisfied_preserve`):
     Restricts distractors to candidates that match the edit text at least as well as the
     ground-truth target (frozen s_txt(T, j) >= s_txt(T, tgt)) yet preserve less reference
     visual appearance (frozen s_vis(ref, j) < s_vis(ref, tgt)). Tests whether each variant
     ranks the true target above these "text-matches-but-loses-reference-details" distractors.

  B. Edit-Execution Test under High Visual Similarity (`vis_similar_edit`):
     Mirror test restricting distractors to candidates visually closer to the reference than
     the target (frozen s_vis(ref, j) >= s_vis(ref, tgt)) yet weaker on the edit text
     (frozen s_txt(T, j) < s_txt(T, tgt)). Tests whether each variant overcomes visual copying.

  C. Symmetric Top-1 Error Quadrant Anatomy (both % of misses and absolute % of all queries):
     Categorizes every masked Top-1 miss into:
       - `txt_only_trap`: wrong candidate matches text better, loses reference visual similarity.
       - `vis_only_trap`: wrong candidate matches reference better, misses text edit.
       - `both_trap`    : wrong candidate beats target on both frozen visual and text scores.
       - `neither`      : wrong candidate is weaker on both.

All 4 variants (`plain`, `local_only`, `gibbs_only`, `ours`) are evaluated in raw cosine mode
(excluding post-hoc dual scoring) to isolate pure representation & training supervision effects.

Outputs strictly to `../CIR_data/analysis/lbg_edit_vs_preserve/` with resume and `--clean`.
Run from CIR_code/:
  python probes/probe_edit_vs_preserve.py --datasets cirr,fashioniq,shoes --batch-size 256 --num-workers 8
"""

import argparse
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backbone import ClipTower
from data import load_split
from dataset import OnlineImageDataset
from eval import encode_queries, encode_unique_gallery, load_checkpoint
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
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--runs-root", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("../CIR_data/analysis/lbg_edit_vs_preserve"),
    )
    parser.add_argument(
        "--clip-path",
        type=Path,
        default=Path("../CIR_data/pretrained/CLIP-ViT-H-14-laion2B-s32B-b79K"),
    )
    parser.add_argument("--clean", action="store_true")
    return parser.parse_args()


@torch.inference_mode()
def compute_frozen_oracle(dataset, bench, clip_path, batch_size, num_workers, device):
    """Extract independent frozen CLIP [CLS], pre-pooling cpatch_mean, and text EOS features."""
    clip = ClipTower(clip_path, need_text=True, need_vision=True).to(device).eval()
    union_gal = (
        bench.index_galleries
        if (dataset == "fashioniq" and bench.index_galleries)
        else bench.galleries
    )
    unique_ids = sorted(
        {n for names in union_gal.values() for n in names} | {q.reference for q in bench.queries}
    )
    id_to_pos = {n: i for i, n in enumerate(unique_ids)}

    ds = OnlineImageDataset(bench.image_paths, unique_ids)
    loader = DataLoader(
        ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
    )
    cls_l, patch_l = [], []
    for px in tqdm(loader, desc=f"Frozen oracle images ({dataset})", leave=False):
        px = px.to(device, dtype=torch.bfloat16, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            g_cls, g_patch, _ = clip.encode_images_online(px, need_tokens=True)
            p_mean = F.normalize(g_patch.float().mean(dim=1), dim=-1)
        cls_l.append(g_cls.float().cpu())
        patch_l.append(p_mean.cpu())
    cls_all = torch.cat(cls_l, dim=0)
    patch_all = torch.cat(patch_l, dim=0)

    txt_l = []
    caps = [q.caption for q in bench.queries]
    for s in range(0, len(caps), batch_size):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, _, eos = clip.encode_text(caps[s : s + batch_size], device)
        txt_l.append(F.normalize(eos.float(), dim=-1).cpu())
    txt_all = torch.cat(txt_l, dim=0)

    del clip
    torch.cuda.empty_cache()

    # Precompute oracle similarity matrices per category on the union gallery.
    oracle_by_cat = {}
    for cat in dict.fromkeys(q.category for q in bench.queries):
        q_idx = [i for i, q in enumerate(bench.queries) if q.category == cat]
        names = union_gal[cat]
        pos = {n: i for i, n in enumerate(names)}
        g_take = torch.tensor([id_to_pos[n] for n in names], dtype=torch.long)
        r_take = torch.tensor([id_to_pos[bench.queries[i].reference] for i in q_idx], dtype=torch.long)

        g_cls = cls_all[g_take].to(device)
        g_patch = patch_all[g_take].to(device)
        r_cls = cls_all[r_take].to(device)
        r_patch = patch_all[r_take].to(device)
        t_eos = txt_all[q_idx].to(device)

        s_txt = (t_eos @ g_cls.t()).cpu().numpy()
        s_vis_cls = (r_cls @ g_cls.t()).cpu().numpy()
        s_vis_patch = (r_patch @ g_patch.t()).cpu().numpy()

        oracle_by_cat[cat] = {
            "q_idx": q_idx,
            "names": names,
            "pos": pos,
            "s_txt": s_txt,
            "s_vis_cls": s_vis_cls,
            "s_vis_patch": s_vis_patch,
        }
    return oracle_by_cat


def analyze_against_oracle(bench, scores_by_cat, oracle_by_cat, vis_key):
    """Run controlled preserve-under-text-match, edit-under-vis-sim, and Top-1 miss anatomy."""
    n_valid = 0
    n_top1_hit = 0
    n_miss = 0
    miss_txt_only = 0
    miss_vis_only = 0
    miss_both = 0
    miss_neither = 0

    # Controlled Test A: distractors that satisfy text >= target, but lose reference visual similarity.
    pres_n_q = 0
    pres_top1_hit = 0
    pres_pair_wins = 0
    pres_pair_total = 0
    pres_margins = []

    # Controlled Test A2 (top-20 text-matched pool): among top-20 frozen text matches (+ target),
    # measure how often the model ranks the true target #1 (directly testing visual retention).
    txt20_n_q = 0
    txt20_top1_hit = 0
    txt20_ranks = []

    # Controlled Test B: mirror test -- distractors visually >= target to reference, weaker on text.
    edit_n_q = 0
    edit_top1_hit = 0
    edit_pair_wins = 0
    edit_pair_total = 0
    edit_margins = []

    # Controlled Test B2 (top-20 visually similar pool): among top-20 frozen visual neighbors of ref
    # (+ target, excluding ref), measure how often the model ranks the true target #1.
    vis20_n_q = 0
    vis20_top1_hit = 0
    vis20_ranks = []

    for cat, oc in oracle_by_cat.items():
        q_idx = oc["q_idx"]
        pos = oc["pos"]
        s_txt = oc["s_txt"]
        s_vis = oc[vis_key]
        m_scores = scores_by_cat[cat]
        n_gal = m_scores.shape[1]

        for li, qi in enumerate(q_idx):
            q = bench.queries[qi]
            r_pos = pos[q.reference]
            t_pos = pos[q.target]
            if r_pos == t_pos:
                continue
            n_valid += 1

            sc = m_scores[li].copy()
            sc[r_pos] = -1e9
            st = float(sc[t_pos])

            # Masked Top-1 error anatomy.
            w_pos = int(np.argmax(sc))
            if w_pos == t_pos:
                n_top1_hit += 1
            else:
                n_miss += 1
                w_better_txt = float(s_txt[li, w_pos]) > float(s_txt[li, t_pos])
                w_better_vis = float(s_vis[li, w_pos]) > float(s_vis[li, t_pos])
                if w_better_txt and not w_better_vis:
                    miss_txt_only += 1
                elif w_better_vis and not w_better_txt:
                    miss_vis_only += 1
                elif w_better_txt and w_better_vis:
                    miss_both += 1
                else:
                    miss_neither += 1

            # Build boolean masks excluding reference and target.
            valid_neg = np.ones(n_gal, dtype=bool)
            valid_neg[r_pos] = False
            valid_neg[t_pos] = False

            t_txt = float(s_txt[li, t_pos])
            t_vis = float(s_vis[li, t_pos])

            # Controlled Test A: text satisfied (>= target), visual preservation weaker (< target).
            # Cap to top-50 hardest by text match if huge, to keep margins well-conditioned.
            mask_a = valid_neg & (s_txt[li] >= t_txt) & (s_vis[li] < t_vis)
            idx_a = np.flatnonzero(mask_a)
            if idx_a.size > 0:
                pres_n_q += 1
                neg_sc = sc[idx_a]
                if st > float(neg_sc.max()):
                    pres_top1_hit += 1
                pres_pair_wins += int((st > neg_sc).sum())
                pres_pair_total += int(idx_a.size)
                pres_margins.append(st - float(neg_sc.max()))

            # Controlled Test A2: fixed top-20 frozen text-matched pool (+ target, excluding ref).
            stxt_row = s_txt[li].copy()
            stxt_row[r_pos] = -1e9
            stxt_row[t_pos] = -1e9
            k = min(20, n_gal - 2)
            top_txt_negs = np.argpartition(-stxt_row, k - 1)[:k]
            txt20_n_q += 1
            neg_sc_20 = sc[top_txt_negs]
            rank_in_20 = 1 + int((neg_sc_20 > st).sum())
            txt20_ranks.append(rank_in_20)
            if rank_in_20 == 1:
                txt20_top1_hit += 1

            # Controlled Test B: visually closer to ref (>= target), text weaker (< target).
            mask_b = valid_neg & (s_vis[li] >= t_vis) & (s_txt[li] < t_txt)
            idx_b = np.flatnonzero(mask_b)
            if idx_b.size > 0:
                edit_n_q += 1
                neg_sc = sc[idx_b]
                if st > float(neg_sc.max()):
                    edit_top1_hit += 1
                edit_pair_wins += int((st > neg_sc).sum())
                edit_pair_total += int(idx_b.size)
                edit_margins.append(st - float(neg_sc.max()))

            # Controlled Test B2: fixed top-20 frozen visual neighbors of ref (+ target, excluding ref).
            svis_row = s_vis[li].copy()
            svis_row[r_pos] = -1e9
            svis_row[t_pos] = -1e9
            top_vis_negs = np.argpartition(-svis_row, k - 1)[:k]
            vis20_n_q += 1
            neg_sc_v20 = sc[top_vis_negs]
            rank_in_v20 = 1 + int((neg_sc_v20 > st).sum())
            vis20_ranks.append(rank_in_v20)
            if rank_in_v20 == 1:
                vis20_top1_hit += 1

    return {
        "n_valid": n_valid,
        "masked_top1_pct": round(100.0 * n_top1_hit / max(1, n_valid), 2),
        "test_A_preserve_under_txt_satisfied": {
            "n_queries": pres_n_q,
            "top1_pct": round(100.0 * pres_top1_hit / max(1, pres_n_q), 2),
            "pairwise_win_pct": round(100.0 * pres_pair_wins / max(1, pres_pair_total), 2),
            "mean_margin_vs_hardest": round(float(np.mean(pres_margins)), 4) if pres_margins else None,
        },
        "test_A2_top20_text_pool_preserve": {
            "n_queries": txt20_n_q,
            "top1_pct": round(100.0 * txt20_top1_hit / max(1, txt20_n_q), 2),
            "mean_rank": round(float(np.mean(txt20_ranks)), 3),
        },
        "test_B_edit_under_vis_similar": {
            "n_queries": edit_n_q,
            "top1_pct": round(100.0 * edit_top1_hit / max(1, edit_n_q), 2),
            "pairwise_win_pct": round(100.0 * edit_pair_wins / max(1, edit_pair_total), 2),
            "mean_margin_vs_hardest": round(float(np.mean(edit_margins)), 4) if edit_margins else None,
        },
        "test_B2_top20_vis_pool_edit": {
            "n_queries": vis20_n_q,
            "top1_pct": round(100.0 * vis20_top1_hit / max(1, vis20_n_q), 2),
            "mean_rank": round(float(np.mean(vis20_ranks)), 3),
        },
        "miss_quadrant_pct_of_misses": {
            "n_miss": n_miss,
            "txt_only_trap_pct": round(100.0 * miss_txt_only / max(1, n_miss), 2),
            "vis_only_trap_pct": round(100.0 * miss_vis_only / max(1, n_miss), 2),
            "both_trap_pct": round(100.0 * miss_both / max(1, n_miss), 2),
            "neither_pct": round(100.0 * miss_neither / max(1, n_miss), 2),
        },
        "miss_quadrant_pct_of_all_queries": {
            "txt_only_trap_rate": round(100.0 * miss_txt_only / max(1, n_valid), 2),
            "vis_only_trap_rate": round(100.0 * miss_vis_only / max(1, n_valid), 2),
            "both_trap_rate": round(100.0 * miss_both / max(1, n_valid), 2),
            "neither_rate": round(100.0 * miss_neither / max(1, n_valid), 2),
        },
    }


def run_dataset(dataset, args, device):
    t0 = time.perf_counter()
    use_dict = False if dataset == "fashioniq" else True
    bench = load_split(
        args.data_root, dataset, "val", 0, show_progress=False, combiner_text=use_dict
    )
    oracle_by_cat = compute_frozen_oracle(
        dataset, bench, args.clip_path, args.batch_size, args.num_workers, device
    )
    union_gal = (
        bench.index_galleries
        if (dataset == "fashioniq" and bench.index_galleries)
        else bench.galleries
    )

    out = {"dataset": dataset, "variants": {}}
    for vname, suf in tqdm(VARIANT_SPECS, desc=f"Edit-vs-Preserve ({dataset})", leave=False):
        run_name = f"{RUN_PREFIX[dataset]}-{suf}"
        ckpt_path = args.runs_root / dataset / run_name / "train" / "best.pt"
        model, meta = load_checkpoint(ckpt_path, args.clip_path, device)
        if meta["variant"] != vname:
            raise ValueError(f"Checkpoint {ckpt_path} variant mismatch: {meta['variant']} != {vname}")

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

        scores_by_cat = {}
        for cat, oc in oracle_by_cat.items():
            q_idx = oc["q_idx"]
            qv = q_vecs[q_idx].to(device).float()
            gv = gal_union[cat]["vec"].float()
            scores_by_cat[cat] = (qv @ gv.t()).cpu().numpy()

        out["variants"][vname] = {
            "run": run_name,
            "epoch": meta.get("epoch"),
            "oracle_cls": analyze_against_oracle(bench, scores_by_cat, oracle_by_cat, "s_vis_cls"),
            "oracle_cpatch": analyze_against_oracle(bench, scores_by_cat, oracle_by_cat, "s_vis_patch"),
        }
        del model, gal_union, q_vecs, scores_by_cat
        torch.cuda.empty_cache()

    out["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    return out


def print_report(summary):
    for oracle_name in ("oracle_cls", "oracle_cpatch"):
        print(f"\n================ 受控「修改 vs 保留」诊断 ({oracle_name}, RAW 原始余弦) ================")
        for ds, drep in summary.items():
            print(f"\n[{ds.upper()}]")
            header = (
                f"{'Variant':<11} {'Top1%':>6} | {'A:PresTop1':>10} {'A2:Txt20':>9} | "
                f"{'B:EditTop1':>10} {'B2:Vis20':>9} | {'TxtTrap%All':>11} {'VisTrap%All':>11} "
                f"{'TxtTrap%Mis':>11} {'VisTrap%Mis':>11}"
            )
            print(header)
            print("-" * len(header))
            for vname, _ in VARIANT_SPECS:
                r = drep["variants"][vname][oracle_name]
                a = r["test_A_preserve_under_txt_satisfied"]
                a2 = r["test_A2_top20_text_pool_preserve"]
                b = r["test_B_edit_under_vis_similar"]
                b2 = r["test_B2_top20_vis_pool_edit"]
                qa = r["miss_quadrant_pct_of_all_queries"]
                qm = r["miss_quadrant_pct_of_misses"]
                print(
                    f"{vname:<11} {r['masked_top1_pct']:>6.2f} | {a['top1_pct']:>10.2f} {a2['top1_pct']:>9.2f} | "
                    f"{b['top1_pct']:>10.2f} {b2['top1_pct']:>9.2f} | {qa['txt_only_trap_rate']:>11.2f} "
                    f"{qa['vis_only_trap_rate']:>11.2f} {qm['txt_only_trap_pct']:>11.2f} {qm['vis_only_trap_pct']:>11.2f}"
                )


def main():
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required to run probe_edit_vs_preserve.py.")
    device = torch.device("cuda")

    if args.clean and args.output_root.exists():
        shutil.rmtree(args.output_root)
    args.output_root.mkdir(parents=True, exist_ok=True)

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    summary = {}
    for ds in datasets:
        cache_file = args.output_root / f"{ds}.json"
        if cache_file.is_file() and not args.clean:
            with cache_file.open(encoding="utf-8") as handle:
                rep = json.load(handle)
        else:
            rep = run_dataset(ds, args, device)
            write_json(cache_file, rep)
        summary[ds] = rep

    write_json(args.output_root / "summary.json", summary)
    print_report(summary)
    print(f"\n结果已保存: {args.output_root / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
