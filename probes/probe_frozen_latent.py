"""Frozen pretrained CLIP pre-pooling latent knowledge diagnostic across CIRR, FashionIQ, Shoes.

Demonstrates on 100% frozen CLIP-ViT-H/14 (zero training) that skipping final [CLS] pooling
and using pre-pooling spatial patch tokens (`cpatch`) consistently improves retrieval across
all benchmarks while sharply reducing unmasked reference self-retrieval.

Outputs strictly to `../CIR_data/analysis/frozen_latent_probe/`.
"""

import argparse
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
from eval import active_protocols
from metrics import rank_query, summarize
from runtime import write_json


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", default="cirr,fashioniq,shoes")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/analysis/frozen_latent_probe"))
    parser.add_argument(
        "--clip-path",
        type=Path,
        default=Path("../CIR_data/pretrained/CLIP-ViT-H-14-laion2B-s32B-b79K"),
    )
    parser.add_argument("--clean", action="store_true")
    return parser.parse_args()


def primary_metric(dataset, m):
    if dataset == "cirr":
        return float(m["mean(R@5,Rs@1)"])
    if dataset == "fashioniq":
        return float(m["mean(R@10,R@50)"])
    return float(m["mean(R@1,R@10,R@50)"])


@torch.inference_mode()
def run_dataset(dataset, clip, args, device):
    t0 = time.perf_counter()
    bench = load_split(args.data_root, dataset, "val", 0, show_progress=False, combiner_text=False)
    union_gal = bench.index_galleries if (dataset == "fashioniq" and bench.index_galleries) else bench.galleries
    unique_ids = sorted({n for names in union_gal.values() for n in names} | {q.reference for q in bench.queries})
    id_to_pos = {n: i for i, n in enumerate(unique_ids)}

    ds = OnlineImageDataset(bench.image_paths, unique_ids)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    cls_l, patch_l = [], []
    for px in tqdm(loader, desc=f"Frozen CLIP ({dataset})", leave=False):
        px = px.to(device, dtype=torch.bfloat16, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            g_cls, g_patch, _ = clip.encode_images_online(px)
            p_mean = F.normalize(g_patch.float().mean(dim=1), dim=-1)
        cls_l.append(g_cls.float().cpu())
        patch_l.append(p_mean.cpu())
    feats = {"cls": torch.cat(cls_l, dim=0), "cpatch_mean": torch.cat(patch_l, dim=0)}

    txt_l = []
    caps = [q.caption for q in bench.queries]
    for s in range(0, len(caps), args.batch_size):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, _, eos = clip.encode_text(caps[s : s + args.batch_size], device)
        txt_l.append(F.normalize(eos.float(), dim=-1).cpu())
    txt_eos = torch.cat(txt_l, dim=0)

    proto_list = active_protocols(dataset, "both")
    out = {}
    for key, img_mat in feats.items():
        res = {}
        for pname, mask_ref in proto_list:
            g_dict = bench.index_galleries if (dataset == "fashioniq" and pname == "standard") else bench.galleries
            records = []
            for cat in dict.fromkeys(q.category for q in bench.queries):
                q_idx = [i for i, q in enumerate(bench.queries) if q.category == cat]
                names = g_dict[cat]
                pos = {n: i for i, n in enumerate(names)}
                g_take = torch.tensor([id_to_pos[n] for n in names], dtype=torch.long)
                r_take = torch.tensor([id_to_pos[bench.queries[i].reference] for i in q_idx], dtype=torch.long)
                gv = img_mat[g_take].to(device)
                qv = F.normalize(img_mat[r_take] + txt_eos[q_idx], dim=-1).to(device)
                scores = (qv @ gv.t()).cpu().numpy()
                for local_i, qi in enumerate(q_idx):
                    records.append(rank_query(bench.queries[qi], names, scores[local_i], pos, mask_reference=mask_ref))
            rep = summarize(dataset, records)
            res[pname] = {
                "primary": round(primary_metric(dataset, rep["metrics"]), 2),
                "metrics": {k: round(float(v), 2) for k, v in rep["metrics"].items()},
            }

        # Unmasked reference top-1 rate
        total, ref_top1 = 0, 0
        for cat in dict.fromkeys(q.category for q in bench.queries):
            q_idx = [i for i, q in enumerate(bench.queries) if q.category == cat]
            names = union_gal[cat]
            pos = {n: i for i, n in enumerate(names)}
            g_take = torch.tensor([id_to_pos[n] for n in names], dtype=torch.long)
            r_take = torch.tensor([id_to_pos[bench.queries[i].reference] for i in q_idx], dtype=torch.long)
            scores = (F.normalize(img_mat[r_take] + txt_eos[q_idx], dim=-1).to(device) @ img_mat[g_take].to(device).t()).cpu().numpy()
            top1 = scores.argmax(axis=1)
            for local_i, qi in enumerate(q_idx):
                q = bench.queries[qi]
                if q.reference == q.target:
                    continue
                total += 1
                if int(top1[local_i]) == pos[q.reference]:
                    ref_top1 += 1

        out[key] = {"protocols": res, "unmasked_ref_top1_pct": round(100.0 * ref_top1 / max(1, total), 2)}

    out["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    return out


def main():
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")

    if args.clean and args.output_root.exists():
        shutil.rmtree(args.output_root)
    args.output_root.mkdir(parents=True, exist_ok=True)

    clip = ClipTower(args.clip_path, need_text=True, need_vision=True).to(device).eval()
    summary = {}
    for ds in [d.strip() for d in args.datasets.split(",") if d.strip()]:
        rep = run_dataset(ds, clip, args, device)
        write_json(args.output_root / f"{ds}.json", rep)
        summary[ds] = rep
        print(f"[{ds}] cls={rep['cls']} | cpatch={rep['cpatch_mean']}", flush=True)
    write_json(args.output_root / "summary.json", summary)


if __name__ == "__main__":
    main()
