"""Encode DQU-CIR's published single-image captions for the labeled training targets."""

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import runpy

import torch
from torch.nn import functional as F
from tqdm import tqdm

from data import FASHION_CATEGORIES, load_split
from gallery_cache import shards
from metrics import scope_signature
from runtime import (digest_file, distributed, model_signature, read_json, save_tensor,
                     stage_directory, synchronize, write_json)
from sr_lka.features import load_tensor


SHARD_ROWS = 256
DQU_REVISION = "49f53992447a9a84b897d9b2e2f2c91dd2cc8788"


def signature(strings):
    h = hashlib.sha256()
    for value in strings:
        h.update(json.dumps(value, ensure_ascii=False).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def training_captions(directory, bench):
    revision = (directory / "source_revision.txt").read_text(encoding="utf-8").strip()
    if bench.split != "train" or revision != DQU_REVISION:
        raise ValueError(f"Expected training targets and published DQU-CIR revision {DQU_REVISION}")
    categories = FASHION_CATEGORIES if bench.dataset == "fashioniq" else ("cirr",)
    targets = {q.target for q in bench.queries}
    if None in targets or not targets.issubset(bench.image_paths):
        raise ValueError("Each labeled training target must identify a training image")
    alternatives, files = {}, {}
    for category in categories:
        name = f"image_captions_{category}_train.json"
        paths = list(directory.rglob(name))
        if len(paths) != 1:
            raise FileNotFoundError(f"Expected one official {name} under {directory}")
        files[name] = digest_file(paths[0])
        records = read_json(paths[0])
        if not isinstance(records, dict):
            raise ValueError(f"Expected an image ID to caption mapping in {paths[0]}")
        for target in targets.intersection(records):
            caption = records[target]
            if not isinstance(caption, str) or not caption.strip():
                raise ValueError(f"Invalid caption for training image {target} in {name}")
            alternatives.setdefault(target, set()).add(caption.strip())
    missing = targets.difference(alternatives)
    if missing:
        raise ValueError(f"Published DQU files lack {len(missing)} training target IDs, e.g. {min(missing)}")
    return {name: sorted(variants) for name, variants in alternatives.items()}, files


def check_vectors(x, count):
    if (x.shape != (count, 2048) or x.dtype != torch.float32 or not x.isfinite().all()
            or not (x.norm(dim=1) - 1.).abs().lt(1.e-5).all()):
        raise ValueError("Expected one finite FP32 unit Qwen vector per caption")


def cached_text(dest, sentences, start):
    path = dest / "text_embeddings" / f"{start:06d}.pt"
    if not path.exists():
        return path, torch.empty(0, 2048)
    part = load_tensor(path)
    x = part["vectors"]
    check_vectors(x, len(part["sentences"]))
    if (not 0 < len(x) <= SHARD_ROWS or part["sentences"] != sentences[start:start+len(x)]
            or part["text_sha256"] != signature(part["sentences"])):
        raise ValueError(f"Published caption texts differ from cached vectors at {path}")
    return path, x


@torch.inference_mode()
def encode(args, dest, sentences, count, rank, world):
    # Qwen's official wrapper formats a pure-text conversation, pools the last
    # non-padding token and applies L2 normalization.
    model = None
    for start, end in tqdm(list(shards(count, SHARD_ROWS, rank, world)), desc="Distinct training captions",
                           disable=rank != 0):
        path, prior = cached_text(dest, sentences, start)
        if len(prior) >= end - start:
            continue
        if model is None:
            script = args.model_path / "scripts/qwen3_vl_embedding.py"
            cls = runpy.run_path(str(script))["Qwen3VLEmbedder"]
            model = cls(str(args.model_path), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True)
        texts = sentences[start:end]
        new = texts[len(prior):]
        pieces = [prior]
        for a, b in shards(len(new), args.embed_batch):
            x = model.process([{"text": text} for text in new[a:b]], normalize=True).float().cpu()
            x = F.normalize(x, dim=1)
            check_vectors(x, b-a)
            pieces.append(x)
        save_tensor(path, dict(sentences=texts, text_sha256=signature(texts), vectors=torch.cat(pieces)))


def snapshot_path(dest, count):
    return dest / f"targets-{count}.pt"


def mark_complete(dest, receipt):
    latest = dest / "complete.json"
    if not latest.exists() or receipt["count"] >= read_json(latest)["count"]:
        write_json(latest, receipt)


def publish(dest, names, texts, sentences, count, n_sentences):
    pieces = []
    for a, b in shards(n_sentences, SHARD_ROWS):
        path, x = cached_text(dest, sentences, a)
        if len(x) < b-a:
            raise ValueError(f"Incomplete text embeddings at {path}")
        pieces.append(x[:b-a])
    table = torch.cat(pieces)
    positions = {text: i for i, text in enumerate(sentences[:n_sentences])}
    groups = [texts[name] for name in names[:count]]
    # Give each distinct published wording the same vote for the same image.
    vectors = torch.stack([table[[positions[s] for s in group]].mean(0) for group in groups])
    vectors = F.normalize(vectors, dim=1)
    check_vectors(vectors, count)
    path = snapshot_path(dest, count)
    save_tensor(path, dict(ids=names[:count], caption_sets=groups, vectors=vectors))
    receipt = dict(count=count, unique_sentences=n_sentences, sha256=digest_file(path),
                   config_sha256=digest_file(dest/"config.json"))
    write_json(path.with_suffix(".json"), receipt)
    mark_complete(dest, receipt)


def load_caption_targets(directory, count=0, *, all_phrasings=False):
    """Return IDs, captions and FP32 unit vectors. Zero selects the complete training target set."""
    directory = Path(directory)
    config = read_json(directory / "config.json")
    count = count or config["total_targets"]
    path = snapshot_path(directory, count)
    receipt = read_json(path.with_suffix(".json"))
    if (config["split"] != "train" or config["source"] != "dqu" or config["revision"] != DQU_REVISION
            or receipt["count"] != count or receipt["sha256"] != digest_file(path)
            or receipt["config_sha256"] != digest_file(directory/"config.json")):
        raise ValueError(f"Invalid training target caption snapshot at {path}")
    data = load_tensor(path)
    ids, groups, vectors = data["ids"], data["caption_sets"], data["vectors"]
    if (len(ids) != count or len(set(ids)) != count or len(groups) != count
            or not all(isinstance(g, list) and g and all(isinstance(s, str) and s.strip() for s in g)
                       and sorted(set(g)) == g for g in groups)):
        raise ValueError(f"Invalid training image IDs or captions at {path}")
    check_vectors(vectors, count)
    return ids, groups if all_phrasings else ["\n".join(g) for g in groups], vectors


def run(args, rank, world):
    bench = load_split(args.data_root, args.dataset, "train")
    texts, files = training_captions(args.dqu_root, bench)
    ordered = sorted(texts)
    count = args.limit or len(ordered)
    if not 0 < count <= len(ordered):
        raise ValueError(f"Requested {count} distinct labeled targets, dataset contains {len(ordered)}")
    order = torch.randperm(len(ordered), generator=torch.Generator().manual_seed(42)).tolist()
    names = [ordered[i] for i in order]
    # Prefix-stable order lets a small smoke run expand without re-embedding duplicate sentences.
    sentences = list(dict.fromkeys(s for name in names for s in texts[name]))
    n_sentences = len({s for name in names[:count] for s in texts[name]})
    dest = args.runs / "_checks/platonic_caption_targets" / "dqu" / args.dataset / "train"
    config = {}
    if rank == 0:
        script = args.model_path / "scripts/qwen3_vl_embedding.py"
        config = dict(dataset=args.dataset, split="train", source="dqu", seed=42,
                      repository="https://github.com/iLearn-Lab/SIGIR24-DQU-CIR", revision=DQU_REVISION,
                      files=files, covered_targets=len(ordered), total_targets=len(ordered),
                      multiple_captions=sum(len(s)>1 for s in texts.values()), unique_sentences=len(sentences),
                      target_order=signature(names), text_order=signature(sentences), scope=scope_signature(bench),
                      aggregation="equal mean of distinct unit caption embeddings followed by L2 normalization",
                      model=model_signature(args.model_path), wrapper=digest_file(script), embed_batch=args.embed_batch,
                      code=digest_file(Path(__file__)), packages={k:version(k) for k in ("torch","transformers","qwen-vl-utils")})
    with stage_directory(dest, config, args.clean, rank):
        index = snapshot_path(dest, count).with_suffix(".json")
        if index.is_file():
            if rank == 0:
                ids, _, _ = load_caption_targets(dest, count)
                if ids != names[:count]:
                    raise ValueError("Published training targets differ from the selected image order")
                mark_complete(dest, read_json(index))
            return
        encode(args, dest, sentences, n_sentences, rank, world)
        synchronize()
        if rank == 0:
            publish(dest, names, texts, sentences, count, n_sentences)
            print(f"{args.dataset}: {count}/{len(names)} training targets, {n_sentences} distinct captions", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset", choices=("fashioniq","cirr"), required=True)
    cli.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    cli.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    cli.add_argument("--caption-source", choices=("dqu",), default="dqu")
    cli.add_argument("--dqu-root", type=Path, default=Path("../CIR_data/auxiliary/dqu_train_image_captions"))
    cli.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    cli.add_argument("--limit", type=int, default=0, help="Distinct training target images, 0 = all")
    cli.add_argument("--embed-batch", type=int, default=64)
    cli.add_argument("--clean", action="store_true")
    args = cli.parse_args()
    if args.limit < 0 or args.embed_batch < 1:
        cli.error("Invalid target limit or encoding batch size")
    with distributed() as (rank, world, _):
        run(args, rank, world)
