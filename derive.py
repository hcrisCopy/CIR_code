"""Derive the light caches the method consumes from assets already on disk.

Four products, all of them cheap because no vision tower runs more than the pooling that
`extract.py` already did:

  --what hub      Innovation 2 step A. Fit regularised whitening of CLIP `global` (H) and DINOv3
                  `cls` (D) on the train split, then the top-K SVD of the train *triplet
                  displacement* cross-covariance  E[(h_t - h_r)(d_t - d_r)^T].  The static
                  cross-covariance E[h d^T] is fitted alongside so Probe 1 can compare the two.
                  Writes ../CIR_data/assets/<dataset>/derived/hub_svd.pt (+ .json summary).
                  CPU, under a minute.

  --what coords   Innovation 2 step C. For one split, store z_j = U_D^T d_j (K numbers per
                  image) and ||d_j||^2, which is all the O(K) masked-cosine needs. Writes
                  ../CIR_data/assets/<dataset>/derived/dino_hub_coords_<split>.pt. CPU, seconds.

  --what modes    Innovation 3 step A. For every image of one split: align DINOv3 `dpatch_last`
                  (21x21) to the CLIP 16x16 grid, take the top-k eigenvectors E of the joint
                  uncentred spatial Gram  C C^T + D D^T  (C = CLIP `value` tokens), and store
                  umode_c = E^T C and umode_d = E^T D (k x 1024 each, fp16). Eigenvalues are
                  dropped on purpose (EigenLI: an unweighted top-k subspace approximates
                  MaxSim). Writes ../CIR_data/assets/<dataset>/derived/<split>/. GPU,
                  resumable per block, --clean redoes the split.

  --what neighbors  Optional. For every train reference image, its 2 nearest neighbours among
                  the same-category train targets by frozen CLIP cosine, used as extra static
                  hard negatives for FashionIQ (CIRR ships its own `group`). CPU, seconds.

Examples (run from CIR_code/):
  python derive.py --dataset fashioniq --what hub
  python derive.py --dataset fashioniq --what coords --split val
  python derive.py --dataset fashioniq --what modes  --split train
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import assets
from data import load_split
from extract import prepare, run_blocks
from runtime import distributed, synchronize, write_json
from spec import CLIP_GRID, CLIP_DIM, DINO_GRID, HUB_EPS, HUB_RANK, LOCAL_MODES


def derived_dir(root, dataset):
    return Path(root) / dataset / "derived"


def hub_path(assets_root, dataset):
    return derived_dir(assets_root, dataset) / "hub_svd.pt"


def coords_path(assets_root, dataset, split):
    return derived_dir(assets_root, dataset) / f"dino_hub_coords_{split}.pt"


def neighbors_path(assets_root, dataset):
    return derived_dir(assets_root, dataset) / "static_nn_train.npy"


def file_sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


# ---------------------------------------------------------------------------------- hub
def whitening(x, eps):
    """Regularised ZCA whitening: W = (Sigma + eps * mean_eig * I)^(-1/2).

    eps is relative to the mean eigenvalue so it means the same thing for unit-norm features
    (whose per-dimension variance is ~1e-3) as for unnormalised ones.
    """
    mean = x.mean(0)
    centred = x - mean
    cov = centred.T @ centred / (len(x) - 1)
    evals, evecs = torch.linalg.eigh(cov)
    evals = evals.clamp_min(0.0)
    shrink = eps * float(evals.mean())
    matrix = evecs @ torch.diag((evals + shrink).rsqrt()) @ evecs.T
    return mean, matrix, evals


def basis_from(cross, rank):
    """Top-`rank` singular pairs of a cross-covariance (rows: CLIP side, cols: DINOv3 side)."""
    u, s, vh = torch.linalg.svd(cross, full_matrices=False)
    energy = (s ** 2).cumsum(0) / (s ** 2).sum()
    return {"U_H": u[:, :rank], "U_D": vh[:rank].t(), "sigma": s[:rank],
            "energy_at_rank": float(energy[rank - 1])}


def single_basis(displacement, rank):
    """Top-`rank` principal directions of the train edit displacement inside one space.

    Only used by Probe 1, as the control that tells "remove the edit directions" apart from
    "remove the directions the two spaces agree on". Singular values play the role of sigma.
    `displacement` must be [n, d] rows (one per train triplet). Eigen-decomposition of the
    d x d Gram matrix is used instead of torch.linalg.svd because that call interprets a
    trailing non-square block as a batch, and n > d here.
    """
    rows = displacement.reshape(len(displacement), -1).double()
    covariance = rows.t() @ rows / max(1, len(rows) - 1)
    evals, evecs = torch.linalg.eigh(covariance)
    evals, evecs = evals.flip(0).clamp_min(0.0), evecs.flip(1)
    sigma = evals.sqrt()
    energy = (sigma ** 2).cumsum(0) / (sigma ** 2).sum()
    return {"U": evecs[:, :rank].float(), "sigma": sigma[:rank].float(),
            "energy_at_rank": float(energy[rank - 1])}


def activation_median(displacement_h, w_h, basis):
    """Median of a_k = sigma_k^2 <u_H,k, unit(W_H dh)>^2 over train triplets: init of tau_0."""
    delta = F.normalize(displacement_h @ w_h, dim=-1)
    sigma = basis["sigma"].to(device=delta.device, dtype=delta.dtype)
    a = sigma.unsqueeze(0) ** 2 * (delta @ basis["U_H"].to(delta.dtype)) ** 2
    return float(a.median())


def fit_hub(args):
    bench = load_split(args.data_root, args.dataset, "train", 0, True, combiner_training=True)
    directory = assets.split_dir(args.assets_root, args.dataset, "global", "train")
    ids = assets.read_index(directory)
    row = assets.row_of(ids)
    h = F.normalize(torch.from_numpy(
        assets.open_rows(directory, "global", len(ids))[...].astype(np.float64)), dim=-1)
    d = F.normalize(torch.from_numpy(
        assets.open_rows(directory, "cls", len(ids))[...].astype(np.float64)), dim=-1)
    queries = [q for q in bench.queries if q.target is not None]
    ref = torch.tensor([row[q.reference] for q in queries])
    tgt = torch.tensor([row[q.target] for q in queries])
    print(f"Hub | {args.dataset}/train | {len(ids)} images | {len(queries)} triplets | "
          f"K={args.rank} | eps={args.eps}", flush=True)

    mu_h, w_h, evals_h = whitening(h, args.eps)
    mu_d, w_d, evals_d = whitening(d, args.eps)
    white_h = (h - mu_h) @ w_h
    white_d = (d - mu_d) @ w_d

    # Displacement cross-covariance: what moves in CLIP together with what moves in DINOv3.
    disp_h = white_h[tgt] - white_h[ref]
    disp_d = white_d[tgt] - white_d[ref]
    displacement = basis_from(disp_h.t() @ disp_d / len(queries), args.rank)
    # Static cross-covariance (Probe 1 compares the two).
    static = basis_from(white_h.t() @ white_d / (len(ids) - 1), args.rank)
    raw_disp = h[tgt] - h[ref]
    for basis in (displacement, static):
        basis["tau0"] = activation_median(raw_disp, w_h, basis)
    # Single-space controls for Probe 1: principal edit directions of each tower alone, with
    # each side's *own* displacement as the activation probe.
    raw_disp_d = d[tgt] - d[ref]
    single_h = single_basis(disp_h, args.rank)
    single_d = single_basis(disp_d, args.rank)
    single_h["tau0"] = activation_median(raw_disp, w_h, {"sigma": single_h["sigma"],
                                                         "U_H": single_h["U"]})
    single_d["tau0"] = activation_median(raw_disp_d, w_d, {"sigma": single_d["sigma"],
                                                           "U_H": single_d["U"]})

    payload = {"mu_H": mu_h.float(), "W_H": w_h.float(), "mu_D": mu_d.float(),
               "W_D": w_d.float(),
               "displacement": {k: (v.float() if torch.is_tensor(v) else v)
                                for k, v in displacement.items()},
               "static": {k: (v.float() if torch.is_tensor(v) else v)
                          for k, v in static.items()},
               "edit_clip": {k: (v.float() if torch.is_tensor(v) else v)
                             for k, v in single_h.items()},
               "edit_dino": {k: (v.float() if torch.is_tensor(v) else v)
                             for k, v in single_d.items()},
               "config": {"dataset": args.dataset, "split": "train", "rank": args.rank,
                          "eps": args.eps, "eps_mode": "relative to mean eigenvalue",
                          "images": len(ids), "triplets": len(queries), "seed": 42,
                          "global_config_sha256": file_sha256(directory / "config.json")}}
    path = hub_path(args.assets_root, args.dataset)
    if path.exists() and not args.clean:
        raise FileExistsError(f"{path} exists. Pass --clean to refit it (any checkpoint trained "
                              "on the old file will then refuse to load).")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    summary = {**payload["config"],
               "whitening_condition_H": float(evals_h.max() / evals_h.clamp_min(1e-12).min()),
               "whitening_condition_D": float(evals_d.max() / evals_d.clamp_min(1e-12).min())}
    for name, basis in (("displacement", displacement), ("static", static)):
        summary[name] = {"sigma_top8": [round(float(x), 4) for x in basis["sigma"][:8]],
                         "sigma_at_K": round(float(basis["sigma"][-1]), 5),
                         "energy_at_K": round(basis["energy_at_rank"], 4),
                         "tau0_init": basis["tau0"]}
    write_json(path.with_suffix(".json"), summary)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Written: {path}", flush=True)


# ------------------------------------------------------------------------------- coords
def load_hub(assets_root, dataset, prefer):
    path = hub_path(assets_root, dataset)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run derive.py --what hub first.")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if prefer not in payload:
        raise KeyError(f"{path} has no basis {prefer!r}; rebuild it.")
    return payload, payload[prefer]


def build_coords(args):
    hub_ds = args.hub_dataset or args.dataset
    payload, basis = load_hub(args.assets_root, hub_ds, args.basis)
    directory = assets.split_dir(args.assets_root, args.dataset, "global", args.split)
    ids = assets.read_index(directory)
    d = F.normalize(torch.from_numpy(
        assets.open_rows(directory, "cls", len(ids))[...].astype(np.float32)), dim=-1)
    white = (d - payload["mu_D"]) @ payload["W_D"]
    z = white @ basis["U_D"]
    norm_sq = white.square().sum(-1)
    out = coords_path(args.assets_root, args.dataset, args.split)
    if out.exists() and not args.clean:
        raise FileExistsError(f"{out} exists. Pass --clean to rebuild it.")
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"ids": ids, "z": z.half(), "norm_sq": norm_sq,
                "config": {"dataset": args.dataset, "hub_dataset": hub_ds,
                           "split": args.split, "basis": args.basis,
                           "rank": int(basis["U_D"].shape[1]), "seed": 42}}, out)
    print(f"Coords | {args.dataset}/{args.split} (hub={hub_ds}) | {len(ids)} images | K="
          f"{basis['U_D'].shape[1]} | {out}", flush=True)


# -------------------------------------------------------------------------------- modes
def dino_to_clip_grid(dpatch):
    """[n, 441, 1024] DINOv3 tokens -> [n, 256, 1024] on the CLIP 16x16 grid (area pooling)."""
    n, _, width = dpatch.shape
    grid = dpatch.reshape(n, DINO_GRID, DINO_GRID, width).permute(0, 3, 1, 2)
    grid = F.adaptive_avg_pool2d(grid, CLIP_GRID)
    return F.normalize(grid.permute(0, 2, 3, 1).reshape(n, CLIP_GRID * CLIP_GRID, width), dim=-1)


@torch.no_grad()
def spatial_modes(cvalue, dpatch, clip_global, k):
    """Top-k eigenvectors of C C^T + D D^T, projected back onto both token sets.

    Eigenvector signs are arbitrary; each mode is flipped so its CLIP row has a non-negative
    inner product with the image's CLIP global vector, which makes the cache deterministic.
    """
    c = F.normalize(cvalue, dim=-1)
    d = dino_to_clip_grid(dpatch)
    gram = c @ c.transpose(1, 2) + d @ d.transpose(1, 2)
    _, evecs = torch.linalg.eigh(gram)                      # ascending eigenvalues
    e = evecs[..., -k:].flip(-1)                            # [n, 256, k], leading mode first
    u_c = e.transpose(1, 2) @ c                             # [n, k, 1024]
    u_d = e.transpose(1, 2) @ d
    sign = torch.sign((u_c * clip_global[:, None, :]).sum(-1))
    sign[sign == 0] = 1.0
    return u_c * sign[..., None], u_d * sign[..., None]


def run_modes(args, rank, world, device):
    value_dir = assets.split_dir(args.assets_root, args.dataset, "value", args.split)
    raw_dir = assets.split_dir(args.assets_root, args.dataset, "raw", args.split)
    global_dir = assets.split_dir(args.assets_root, args.dataset, "global", args.split)
    ids = assets.read_index(value_dir)
    for other in (raw_dir, global_dir):
        if assets.read_index(other) != ids:
            raise ValueError(f"{other}/index.json lists different images than {value_dir}. "
                             "Re-extract so value, raw and global share one index.")
    with (value_dir / "config.json").open(encoding="utf-8") as handle:
        value_config = json.load(handle)
    with (raw_dir / "config.json").open(encoding="utf-8") as handle:
        raw_config = json.load(handle)
    config = {"dataset": args.dataset, "split": args.split, "stage": "derived",
              "count": len(ids), "local_modes": LOCAL_MODES,
              "gram": "C C^T + D D^T (uncentred, unit tokens)",
              "dino_grid": f"dpatch_last adaptive_avg_pool {DINO_GRID}->{CLIP_GRID}",
              "sign": "<umode_c, clip global> >= 0", "value": value_config, "raw": raw_config,
              "seed": 42}
    directory = assets.split_dir(args.assets_root, args.dataset, "derived", args.split)
    prepare(directory, ids, config, args, rank)
    if rank == 0:
        blocks = (len(ids) + args.block - 1) // args.block
        print(f"Derive modes | {args.dataset}/{args.split} | {len(ids)} images in {blocks} "
              f"blocks | k={LOCAL_MODES} | {world} GPU(s) | {directory}", flush=True)

    cvalue = assets.open_rows(value_dir, "cvalue", len(ids))
    dpatch = assets.open_rows(raw_dir, "dpatch_last", len(ids))
    clip_global = assets.open_rows(global_dir, "global", len(ids))
    tables = {name: assets.open_rows(directory, name, len(ids), mode="r+")
              for name in assets.shapes_for("derived")}

    def handle(start, end):
        for offset in range(start, end, args.batch_size):
            stop = min(offset + args.batch_size, end)
            c = torch.from_numpy(np.array(cvalue[offset:stop])).to(device).float()
            d = torch.from_numpy(np.array(dpatch[offset:stop])).to(device).float()
            g = F.normalize(torch.from_numpy(np.array(clip_global[offset:stop])).to(device).float(),
                            dim=-1)
            u_c, u_d = spatial_modes(c, d, g, LOCAL_MODES)
            tables["umode_c"][offset:stop] = u_c.cpu().numpy().astype(np.float16)
            tables["umode_d"][offset:stop] = u_d.cpu().numpy().astype(np.float16)
        for table in tables.values():
            table.flush()

    run_blocks(directory, ids, args, rank, world, handle)
    for table in tables.values():
        table.flush()
    synchronize()
    if rank == 0:
        print(f"Done: {directory}", flush=True)


# ---------------------------------------------------------------------------- neighbors
def build_neighbors(args):
    """Top-`count` frozen-CLIP neighbours of each reference among its category's train images.

    Batched per category on GPU when available so 18k FashionIQ queries finish in ~1 second.
    """
    bench = load_split(args.data_root, args.dataset, "train", 0, True, combiner_training=True)
    directory = assets.split_dir(args.assets_root, args.dataset, "global", "train")
    ids = assets.read_index(directory)
    row = assets.row_of(ids)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    global_matrix = F.normalize(torch.from_numpy(
        np.array(assets.open_rows(directory, "global", len(ids)), dtype=np.float32)), dim=-1).to(dev)

    matrix = np.empty((len(bench.queries), args.count), dtype=np.int32)
    for category, names in bench.galleries.items():
        q_pos = [i for i, q in enumerate(bench.queries) if q.category == category]
        if not q_pos:
            continue
        gal_rows = torch.tensor([row[n] for n in names], dtype=torch.long)
        gal_mat = global_matrix[gal_rows.to(dev)]
        ref_rows = torch.tensor([row[bench.queries[i].reference] for i in q_pos], dtype=torch.long)
        tgt_rows = torch.tensor([row[bench.queries[i].target] for i in q_pos], dtype=torch.long)
        for start in range(0, len(q_pos), 512):
            end = min(start + 512, len(q_pos))
            r_chunk = ref_rows[start:end]
            t_chunk = tgt_rows[start:end]
            sim = global_matrix[r_chunk.to(dev)] @ gal_mat.t()
            # Exclude both the reference itself and the ground-truth target.
            exclude = (gal_rows.unsqueeze(0) == r_chunk.unsqueeze(1)) | (gal_rows.unsqueeze(0) == t_chunk.unsqueeze(1))
            sim = sim.masked_fill(exclude.to(dev), -2.0)
            top = torch.topk(sim, args.count, dim=1).indices.cpu()
            matrix[q_pos[start:end]] = gal_rows[top].numpy().astype(np.int32)

    out = neighbors_path(args.assets_root, args.dataset)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, matrix)
    print(f"Neighbors | {args.dataset}/train | {matrix.shape[0]} references x {args.count} "
          f"| {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=["fashioniq", "cirr", "shoes", "circo"])
    parser.add_argument("--what", required=True, choices=["hub", "coords", "modes", "neighbors"])
    parser.add_argument("--split", choices=["train", "val", "test1", "test", "gallery"],
                        help="Required for --what modes and --what coords.")
    parser.add_argument("--hub-dataset", choices=["fashioniq", "cirr", "shoes"], default=None,
                        help="Source dataset whose train hub_svd.pt is used for --what coords "
                             "(default: same as --dataset; set to 'cirr' for zero-shot CIRCO).")
    parser.add_argument("--basis", choices=["displacement", "static"], default="static",
                        help="Which cross-covariance basis the coords table uses (Probe 1 "
                             "showed static beats displacement on 4/5 pools).")
    parser.add_argument("--count", type=int, default=2, help="Neighbours per reference.")
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--assets-root", type=Path, default=assets.DEFAULT_ASSETS)
    parser.add_argument("--rank", type=int, default=HUB_RANK, help="K of the shared basis.")
    parser.add_argument("--eps", type=float, default=HUB_EPS,
                        help="Whitening ridge, relative to the mean eigenvalue.")
    parser.add_argument("--batch-size", type=int, default=128, help="Images per GPU chunk.")
    parser.add_argument("--block", type=int, default=512, help="Images per resumable block.")
    parser.add_argument("--clean", action="store_true", help="Redo this output.")
    args = parser.parse_args()

    if args.what == "hub":
        if args.split not in (None, "train"):
            raise ValueError("The hub basis is fitted on train only; drop --split.")
        fit_hub(args)
        return
    if args.what == "neighbors":
        build_neighbors(args)
        return
    if args.split is None:
        raise ValueError(f"--what {args.what} needs --split.")
    if args.what == "coords":
        build_coords(args)
        return
    args.stage = "derived"   # extract.prepare / run_blocks read these two fields
    with distributed() as runtime:
        run_modes(args, *runtime)


if __name__ == "__main__":
    main()
