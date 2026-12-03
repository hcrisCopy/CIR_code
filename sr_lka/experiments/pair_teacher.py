"""Test a frozen ordered-pair embedding as a teacher on pre-existing CIR validation pairs."""

import argparse
import random
from pathlib import Path

import torch
from qwen_vl_utils import process_vision_info
from torch.nn import functional as F
from tqdm import tqdm

from gallery_cache import shard_file, shards
from metrics import scope_signature
from model import CIRModel, MAX_PIXELS, MIN_PIXELS
from runtime import digest_file, model_signature, read_json, save_tensor, stage_directory, write_json
from sr_lka.experiments.replay import load_replay
from sr_lka.experiments.text_view import frozen_text
from sr_lka.features import load_tensor


PROMPT = ("Represent the visual changes needed to transform the first image into the second image. "
          "Encode what changes and how it changes, in that order.")


def encode_pairs(model, pairs):
    # The official convenience formatter accepts one image. Its underlying Qwen3-VL
    # processor supports multiple ordered image content blocks in the same user turn.
    chats = []
    for paths in pairs:
        images = [dict(type="image", image=str(path), min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS) for path in paths]
        chats.append([dict(role="system", content=[dict(type="text", text=PROMPT)]),
                      dict(role="user", content=images)])
    prompts = model.processor.apply_chat_template(chats, tokenize=False, add_generation_prompt=True)
    images, _ = process_vision_info(chats, image_patch_size=16)
    batch = model.processor(text=prompts, images=images, padding=True, truncation=False, do_resize=False,
                            return_tensors="pt")
    cfg = model.backbone.config
    ids = batch.input_ids
    if ids.size(1) > 8192 or batch.image_grid_thw.size(0) != 2 * len(pairs):
        raise ValueError("Two images per row and at most 8192 tokens are required")
    sizes = batch.image_grid_thw.prod(1).reshape(-1, 2) // cfg.vision_config.spatial_merge_size**2
    for row, (tokens, expected) in enumerate(zip(ids, sizes, strict=True)):
        starts = torch.where(tokens == cfg.vision_start_token_id)[0]
        ends = torch.where(tokens == cfg.vision_end_token_id)[0]
        if (len(starts) != 2 or len(ends) != 2 or not torch.equal(ends - starts - 1, expected)
                or not all(tokens[a+1:b].eq(cfg.image_token_id).all() for a, b in zip(starts, ends, strict=True))):
            raise ValueError(f"Incorrect per-image token layout in row {row}")
    batch = batch.to(model.backbone.device)
    output = model.backbone(**batch, use_cache=False, return_dict=True)
    terminal = batch.attention_mask.size(1) - 1 - batch.attention_mask.flip([1]).argmax(1)
    pooled = output.last_hidden_state[torch.arange(len(pairs), device=terminal.device), terminal]
    return F.normalize(F.normalize(pooled, dim=1).float(), dim=1)


def margins(scores):
    return torch.stack((scores[:, 0, 0] - scores[:, 0, 1], scores[:, 1, 1] - scores[:, 1, 0]), dim=1)


def summary(current, old):
    wins, previous = current > 0, old > 0
    groups, old_groups = wins.all(1), previous.all(1)
    return dict(query_wins=int(wins.sum()), both_correct=int(groups.sum()),
                assignment_correct=int(current.sum(1).gt(0).sum()), mean_margin=float(current.mean()),
                directions_gained=int((wins & ~previous).sum()), directions_lost=int((~wins & previous).sum()),
                groups_gained=int((groups & ~old_groups).sum()), groups_lost=int((~groups & old_groups).sum()),
                ties=int(current.eq(0).sum()))


@torch.inference_mode()
def run(args):
    root = args.runs / args.dataset
    device = torch.device("cuda:0")
    archive = args.runs / "archive/math_1203/gallery_visual_diagnostic/val_rank_and_pair_evidence.json"
    dataset = read_json(archive)["datasets"][args.dataset]
    old_sha = digest_file(root / "sr_lka_tokens/train/sr_lka/adapter.pt")
    if old_sha != dataset["sources"]["adapter_sha256"]:
        raise ValueError("Archived score margins correspond to a different checkpoint")
    source = dataset["paired_records"]
    if len(source) != 512 or len({p["reference"] for p in source}) != 512:
        raise ValueError("Expected the 512 preselected, distinct reference images")
    selected = random.Random(42).sample(source, args.groups)
    signature = model_signature(args.model_path)
    dest = args.runs / "_checks/upgrade_pair_teacher" / args.dataset / f"groups-{args.groups}"
    conf = dict(dataset=args.dataset, source=digest_file(Path(__file__)), protocol="two labeled targets per reference",
                subset_seed=42, archive_sha256=digest_file(archive), old_sha256=old_sha, prompt=PROMPT,
                source_count=512, groups=args.groups, base_model=signature, batch_size=args.batch_size)
    with stage_directory(dest, conf, args.clean, 0):
        if (dest / "results.json").exists():
            print(read_json(dest / "results.json"), flush=True)
            return
        val = load_replay(args.dataset, "val", args.runs, args.data_root, device)
        bench = val.bench
        index = {q.key: i for i, q in enumerate(bench.queries)}
        gallery = {name: i for i, name in enumerate(val.names)}
        rows = torch.tensor([[index[k] for k in p["query_ids"]] for p in selected], device=device)
        cols = torch.tensor([[gallery[n] for n in p["targets"]] for p in selected], device=device)
        pair_ids = []
        for pair in selected:
            qs = [bench.queries[index[k]] for k in pair["query_ids"]]
            if (len({q.reference for q in qs}) != 1 or qs[0].reference != pair["reference"]
                    or [q.target for q in qs] != pair["targets"] or len(set(pair["targets"])) != 2
                    or qs[0].caption == qs[1].caption or qs[0].category != qs[1].category):
                raise ValueError("Pair IDs do not match two edits of the same reference")
            for target in pair["targets"]:
                pair_ids.extend([(pair["reference"], target), (target, pair["reference"])])
        pair_ids = list(dict.fromkeys(pair_ids))
        text_dir = args.runs / "_checks/upgrade_text_view" / args.dataset / "text_cache/val"
        text = frozen_text(args.model_path, bench, text_dir, signature, device)[rows]
        gallery_rows = val.images[cols]
        matrices = dict(old_head=val.queries[rows] @ gallery_rows.transpose(1, 2),
                        single_image=text @ gallery_rows.transpose(1, 2))
        del val, gallery_rows
        positions = {k: i for i, k in enumerate(pair_ids)}
        forward = torch.tensor([[positions[p["reference"], t] for t in p["targets"]] for p in selected], device=device)
        reverse = torch.tensor([[positions[t, p["reference"]] for t in p["targets"]] for p in selected], device=device)
        pieces, model = [], None
        for a, b in tqdm(shards(len(pair_ids), args.batch_size), desc=f"Ordered pairs {args.dataset}"):
            keys = [list(pair) for pair in pair_ids[a:b]]
            path = shard_file(dest / "pairs", a, b, "pt")
            if not path.exists():
                if model is None:
                    model = CIRModel(args.model_path).to(device).eval()
                paths = [(bench.image_paths[ref], bench.image_paths[target]) for ref, target in keys]
                save_tensor(path, dict(keys=keys, vectors=encode_pairs(model, paths).cpu()))
            part = load_tensor(path)
            vectors = part["vectors"]
            if (part["keys"] != keys or vectors.shape != (b-a, text.size(-1)) or not vectors.isfinite().all()
                    or not (vectors.norm(dim=1) - 1.).abs().lt(.001).all()):
                raise ValueError(f"Invalid ordered pair cache: {path}")
            pieces.append(vectors)
        pairs = torch.cat(pieces).to(device)
        directional = pairs[forward] - pairs[reverse]
        matrices["forward_image_pair"] = text @ pairs[forward].transpose(1, 2)
        matrices["reversed_image_pair"] = text @ pairs[reverse].transpose(1, 2)
        matrices["order_difference"] = text @ F.normalize(directional, dim=2).transpose(1, 2)
        matrices["equal_cosine_sum"] = matrices["old_head"] + matrices["order_difference"]
        all_margins = {k: margins(v) for k, v in matrices.items()}
        all_margins["archived_local"] = text.new_tensor([p["local_l28_calibrated_margin"] for p in selected])
        archived_old = text.new_tensor([p["global_replay_margin"] for p in selected])
        old = all_margins["old_head"]
        metrics = {k: summary(v, old) for k, v in all_margins.items()}
        records = []
        for i, p in enumerate(selected):
            records.append(dict(reference=p["reference"], targets=p["targets"], query_ids=p["query_ids"],
                                scores={k: v[i].tolist() for k, v in matrices.items()},
                                margins={k: v[i].tolist() for k, v in all_margins.items()}))
        write_json(dest / "pair_scores.json", records)
        report = dict(groups=len(selected), directions=2*len(selected), val_scope=scope_signature(bench),
                      old_archive_sign_disagreements=int(((archived_old > 0) != (old > 0)).sum()),
                      max_abs_old_archive_margin_difference=float((archived_old-old).abs().max()),
                      min_forward_minus_reverse_norm=float(directional.norm(dim=2).min()), methods=metrics)
        write_json(dest / "results.json", report)
        print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=["fashioniq", "cirr"])
    parser.add_argument("--groups", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=2, help="Ordered image pairs per model forward")
    parser.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    if not 0 < args.groups <= 128 or args.batch_size < 1:
        parser.error("Use between 1 and 128 groups and a positive batch size")
    run(args)
