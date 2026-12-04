"""Separate attention to the image from attention to positions inside the image."""
import argparse
from pathlib import Path
import runpy

import torch
from tqdm import tqdm

from gallery_cache import shard_file, shards
from runtime import digest_file, distributed, read_json, save_tensor, stage_directory, write_json
from sr_lka.experiments.witness_transport import describe
from sr_lka.gallery_objective import GalleryObjective
from sr_lka.platonic.attention_binding import ranks, selection
from sr_lka.platonic.attention_influence import features, slope, tilt
from sr_lka.platonic.kernel_target import load_frozen
from sr_lka.platonic.terminal_attention import read


def split_gate(p, gates):
    # Natural coordinates of a Bernoulli image event and its conditional part distribution.
    conditional = p[:, :, 1:] / p[:, :, 1:].sum(-1, keepdim=True)
    image = (conditional.log() + gates).logsumexp(-1, keepdim=True)
    spatial = gates - image
    torch.testing.assert_close((conditional * spatial.exp()).sum(-1),
                               torch.ones_like(image[:, :, 0]), atol=3e-5, rtol=3e-5)
    torch.testing.assert_close(image + spatial, gates, atol=3e-5, rtol=3e-5)
    return image, spatial


def read_held(root, config, start, rows, device):
    blocks = []
    for a, b in shards(len(rows), config["batch"]):
        if b <= start:
            continue
        item = torch.load(shard_file(root/"cache/features", a, b, "pt"), map_location="cpu", weights_only=True)
        if item["keys"] != config["keys"][a:b]:
            raise ValueError("Unexpected query order in the terminal attention cache")
        blocks.append({k: v[max(0, start-a):] for k, v in item["stats"].items()})
    return {k: torch.cat([block[k] for block in blocks]).to(device) for k in blocks[0]}


def run(args, device):
    root = args.runs/args.dataset/"sr_lka_attention_binding"/f"fit-{args.fit}-held-{args.held}"
    src = root/"influence"
    cache = read_json(root/"cache/config.json")
    data = load_frozen(args, "train", device)
    fit, held = selection(data.refs, args.fit, args.held)
    rows = fit + held
    if cache["keys"] != [data.bench.queries[i].key for i in rows]:
        raise ValueError("Reference holdout differs from the fitted direction predictor")
    script = args.model_path/"scripts/qwen3_vl_embedding.py"
    if digest_file(script) != cache["wrapper"]:
        raise ValueError("Unexpected frozen model wrapper")
    cfg = dict(cache=digest_file(root/"cache/config.json"), weights=digest_file(src/"map.pt"),
               direction=digest_file(src/"complete.json"), source=digest_file(Path(__file__)))
    dest = root/"mass_and_position"
    with stage_directory(dest, cfg, args.clean, 0):
        if (dest/"complete.json").is_file():
            return
        cls = runpy.run_path(str(script))["Qwen3VLEmbedder"]
        wrapper = cls(str(args.model_path), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True)
        wrapper.model.eval().requires_grad_(False)
        decoder = wrapper.model.language_model
        stats = read_held(root, cache, len(fit), rows, device)
        ids = torch.tensor(held, device=device)
        obj = GalleryObjective(data.bench, data.bench.queries, data.names, data.gallery[0])
        mapping = torch.load(src/"map.pt", map_location=device, weights_only=True)
        x = features(stats["native"], data.keys[1][ids], data.gallery[0][data.refs[ids]])
        pred = x @ mapping["weight"] @ mapping["basis"].T
        gold = []
        for i in torch.arange(len(ids), device=device).split(64):
            derivative, _ = slope(decoder, stats["residual"][i], obj, ids[i], data.keys[1][ids[i]])
            gold.append(derivative)
        grad = torch.cat(gold)
        results, saved = {}, {}
        initial = ranks(obj, stats["native"], ids)
        prior = torch.load(src/"ranks.pt", map_location=device, weights_only=True)
        if not torch.equal(prior["rows"], ids) or not torch.equal(prior["native"], initial):
            raise ValueError("Influence baseline ranks differ")
        for geom in tqdm(("dino", "qwen"), desc="Hold image attention or position fixed"):
            name = "aligned" if geom == "dino" else geom
            p, v = stats[name+"_p"], stats[name+"_v"]
            parts = {}
            for key, direction in (("predicted", pred), ("label_aware", grad)):
                gates, _ = tilt(p, v, direction, geom)
                parts[key] = split_gate(p, gates)
            parts["native"] = (torch.zeros_like(parts["predicted"][0]), torch.zeros_like(parts["predicted"][1]))
            reciprocal = {}
            for mass, (image, _) in parts.items():
                for position, (_, spatial) in parts.items():
                    with torch.no_grad():
                        updated = read(decoder, stats["residual"], p, v, image + spatial)
                        after = ranks(obj, updated, ids)
                    if mass == position == "native":
                        torch.testing.assert_close((updated * stats["native"]).sum(1), torch.ones_like(ids).float(),
                                                   atol=1e-4, rtol=0.)
                        results[geom+"_identity_rank_changes"] = int((initial != after).sum())
                    key = mass + "_mass__" + position + "_position"
                    reciprocal[mass, position] = after.float().reciprocal()
                    saved[geom+"_"+key] = after.cpu()
                    results[geom+"_"+key] = describe((reciprocal[mass, position]-initial.float().reciprocal()).tolist())
            for key in ("predicted", "label_aware"):
                spatial_gain = reciprocal[key,key] - reciprocal[key,"native"]
                results[geom+"_"+key+"_position_at_same_mass"] = describe(spatial_gain.tolist())
        save_tensor(dest/"ranks.pt", dict(rows=ids.cpu(), native=initial.cpu(), methods=saved))
        write_json(dest/"complete.json", results)
        print(args.dataset, results["dino_label_aware_position_at_same_mass"],
              results["dino_predicted_position_at_same_mass"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("fashioniq", "cirr"), required=True)
    parser.add_argument("--fit", type=int, default=2048)
    parser.add_argument("--held", type=int, default=256)
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    with distributed() as (_, world, device):
        if world != 1:
            parser.error("Assign one GPU to each dataset")
        run(args, device)
