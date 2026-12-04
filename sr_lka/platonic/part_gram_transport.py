"""Change native visual tokens by the smallest displacement that realizes the DINO part Gram matrix."""
import argparse
from pathlib import Path
import runpy

import torch
from torch.nn import functional as F
from tqdm import tqdm

from data import load_split
from gallery_cache import shard_file, shards
from runtime import digest_file, distributed, model_signature, read_json, save_tensor, stage_directory, write_json
from sr_lka.experiments.transported_views import summarize_cases
from sr_lka.platonic.dense_parts import directory, load_parts
from sr_lka.platonic.patch_alignment import overlap_weights
from sr_lka.platonic.target_intent import PROMPT


def local_coordinates(keys, footprint, mass, height, width):
    # Bayes' rule converts each part's footprint into part probabilities at each cell.
    mixture = (mass[:, None] * footprint.float()).T.double()
    mixture = mixture / mixture.sum(1, keepdim=True)
    lift = torch.kron(overlap_weights(height), overlap_weights(width)).T.to(mixture)
    mixture = (height * width / 49) * lift @ mixture
    centered = mixture - mixture.mean(0)
    u, s, _ = torch.linalg.svd(centered, full_matrices=False)
    u = u[:, s > s[0] * 1e-4]
    if not u.size(1) or u.size(1) >= 9:
        raise ValueError("Invalid rank for the centered region memberships")
    return u, u.T @ centered, keys.double()


def closest_factor(z, descriptors):
    # Orthogonal Procrustes on a Gram factor (Bhatia, Jain & Lim, 2019).
    # Among factors with the required Gram matrix, this one is nearest to z.
    target = descriptors @ descriptors.T
    target = target * (z.square().sum() / target.trace())
    values, vectors = torch.linalg.eigh(target)
    root = (vectors * values.clamp_min(0).sqrt()) @ vectors.T
    axes, triangular = torch.linalg.qr(z.T, mode="reduced")
    left, _, right = torch.linalg.svd(root @ triangular.T, full_matrices=False)
    result = ((root @ left) @ right) @ axes.T
    err = (result @ result.T - target).norm() / target.norm()
    if not err.isfinite() or err > 1e-6:
        raise ValueError("Did not realize the target local Gram matrix")
    return result


def displacement(hidden, field, permutation, mode):
    u, memberships, keys = field
    z = u.T @ hidden.double()
    delta = closest_factor(z, memberships @ keys) - z
    if mode == "permuted":
        control = closest_factor(z, memberships @ keys[permutation]) - z
        delta = control * (delta.norm() / control.norm().clamp_min(1e-12))
    return (u @ delta).to(torch.float32)


def encode(wrapper, items, fields, permutations):
    chats = [wrapper.format_model_input(**item) for item in items]
    inp = wrapper._preprocess_inputs(chats).to(wrapper.model.device)
    cfg = wrapper.model.config
    masks = inp.input_ids.eq(cfg.image_token_id)
    merge = cfg.vision_config.spatial_merge_size
    charts = []
    for mask, (t, h, w), field in zip(masks, inp.image_grid_thw.tolist(), fields, strict=True):
        if t != 1 or mask.sum() != h * w // merge**2:
            raise ValueError("Visual token alignment failed")
        charts.append(local_coordinates(*field, h//merge, w//merge))
    states = []
    for mode in ("native", "aligned", "permuted"):
        def intervene(_module, args):
            hidden = args[0]
            output = hidden.clone()
            for i, (mask, chart, perm) in enumerate(zip(masks, charts, permutations, strict=True)):
                v = hidden[i, mask]
                delta = displacement(v, chart, perm, mode)
                output[i, mask] = (v.float() + .5 * delta).to(v.dtype)
            return (output, *args[1:])
        handle = None if mode == "native" else wrapper.model.language_model.layers[14].register_forward_pre_hook(intervene)
        try:
            out = wrapper.forward(inp)
            pooled = wrapper._pooling_last(out["last_hidden_state"], out["attention_mask"])
            states.append(F.normalize(F.normalize(pooled, dim=-1).float(), dim=-1))
        finally:
            if handle is not None:
                handle.remove()
    return torch.stack(states, dim=1).cpu()


def run(args, device):
    bench = load_split(args.data_root, args.dataset, "train", show_progress=False)
    root = args.runs / args.dataset
    plan = root / "sr_lka_transported_views/held-64-top64/plan.json"
    cases = read_json(plan)[:args.samples]
    if len(cases) != args.samples or any(len(c["names"]) != 64 for c in cases):
        raise ValueError("Natural top-64 study scope changed")
    names = sorted({n for c in cases for n in [c["ref"], *c["names"]]})
    index = {n:i for i,n in enumerate(names)}
    fields = load_parts(args, "train", names, device)
    perm = torch.rand((len(names), 9), generator=torch.Generator().manual_seed(42)).argsort(1).to(device)
    script = args.model_path / "scripts/qwen3_vl_embedding.py"
    dest = root / "sr_lka_gram_transport" / f"held-{args.samples}"
    cfg = dict(model=model_signature(args.model_path), wrapper=digest_file(script), plan=digest_file(plan),
               dense=digest_file(directory(args, "train") / "complete.json"), source=digest_file(Path(__file__)),
               keys=[c["key"] for c in cases], batch=args.batch, layer=14, step=.5)
    with stage_directory(dest, cfg, args.clean, 0):
        if (dest / "complete.json").exists():
            return
        wrapper = None
        vectors = {}
        for view in ("query", "gallery"):
            ids = [c["ref"] for c in cases] if view == "query" else names
            blocks = []
            spans = list(shards(len(ids), args.batch))
            for a,b in tqdm(spans, desc=f"Transport native {view} token geometry"):
                file = shard_file(dest / view, a, b, "pt")
                if not file.is_file():
                    if wrapper is None:
                        cls = runpy.run_path(str(script))["Qwen3VLEmbedder"]
                        wrapper = cls(str(args.model_path), dtype=torch.bfloat16, attn_implementation="sdpa",
                                      local_files_only=True)
                    items = [dict(image=str(bench.image_paths[n].resolve())) for n in ids[a:b]]
                    if view == "query":
                        for item, c in zip(items, cases[a:b], strict=True):
                            item.update(text=c["caption"], instruction=PROMPT)
                    ix = [index[n] for n in ids[a:b]]
                    block = encode(wrapper, items, [tuple(x[j] for x in fields) for j in ix], perm[ix])
                    if a == 0:
                        official = F.normalize(wrapper.process(items).float(), dim=1).cpu()
                        if (official * block[:, 0]).sum(1).min() < .999:
                            raise ValueError("Native arm and official wrapper differ on the same batch")
                    save_tensor(file, dict(ids=ids[a:b], vectors=block))
                data = torch.load(file, weights_only=True, map_location="cpu")
                if data["ids"] != ids[a:b] or data["vectors"].shape != (b-a, 3, 2048):
                    raise ValueError("Incomplete latent intervention")
                blocks.append(data["vectors"])
            vectors[view] = torch.cat(blocks)
        gallery = vectors["gallery"]
        scores = []
        for query, case in zip(vectors["query"], cases, strict=True):
            g = gallery[[index[n] for n in case["names"]]]
            scores.append({m:(g[:, b] @ query[a]).tolist() for m,(a,b) in dict(
                native=(0,0), query_only=(1,0), gallery_only=(0,1), aligned=(1,1), permuted=(2,2)).items()})
        result = {}
        for arm in ("query_only", "gallery_only", "aligned", "permuted"):
            comparisons = [dict(whole=s["native"], transport=s[arm]) for s in scores]
            result[arm] = summarize_cases(cases, comparisons, args.dataset)
        comparisons = [dict(whole=s["permuted"], transport=s["aligned"]) for s in scores]
        result["aligned_vs_permuted"] = summarize_cases(cases, comparisons, args.dataset)["transport_vs_whole"]
        write_json(dest / "scores.json", scores)
        write_json(dest / "complete.json", result)
        print(args.dataset, result["aligned"], result["aligned_vs_permuted"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=("fashioniq","cirr"), required=True)
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--pixels", type=int, choices=(448,), default=448)
    p.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    p.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    p.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    p.add_argument("--clean", action="store_true")
    args = p.parse_args()
    with distributed() as (_, world, device), torch.inference_mode():
        if world != 1 or not 1 <= args.samples <= 64 or args.batch < 1:
            p.error("Use one GPU per dataset and the natural shortlist")
        run(args, device)
