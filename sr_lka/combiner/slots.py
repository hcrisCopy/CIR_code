"""Pool each image's layer-14 tokens into a fixed set of attribute slots.

COMBINER reads a CLIP image as a set of learned attribute prototypes and composes reference and
modification at that level. The frozen Qwen3-VL token sequence carries the same kind of local
evidence, but every readout in this project collapses it to one pooled vector, so a head can only
rescale pooled vectors. This module keeps the attribute structure: tokens are softly assigned to a
shared codebook of `--slots` attribute directions fitted on training tokens, and each direction
pools the tokens that belong to it. One image becomes `--slots` slot vectors.

Outputs (relative to --runs):
    ../assets/qwen/attribute_slots/{dataset}/codebook.pt        shared attribute directions [slots, 2048]
    ../assets/qwen/attribute_slots/{dataset}/{split}/slots.pt   ids plus [images, slots, 2048] fp16
"""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F
from tqdm import tqdm

from runtime import digest_file, read_json, save_tensor, write_json
from sr_lka.features import load_tensor


SAMPLE_TOKENS = 200_000
SHARD_IMAGES = 512


def normalised(tokens):
    return F.normalize(tokens.float(), p=2, dim=-1)


def fit_codebook(tokens, k, iterations, seed):
    """Spherical k-means on a token sample. The codebook is the only fitted object in this stage."""
    generator = torch.Generator(device=tokens.device).manual_seed(seed)
    picks = torch.randperm(tokens.shape[0], generator=generator, device=tokens.device)[:k]
    centres = tokens[picks].clone()
    for _ in range(iterations):
        nearest = (tokens @ centres.T).argmax(dim=1)
        counts = torch.zeros(k, device=tokens.device)
        sums = torch.zeros_like(centres)
        sums.index_add_(0, nearest, tokens)
        counts.index_add_(0, nearest, torch.ones_like(nearest, dtype=tokens.dtype))
        if (counts == 0).any():
            raise ValueError(f"{int((counts == 0).sum())} attribute slots received no token; lower --slots")
        centres = F.normalize(sums / counts[:, None], p=2, dim=-1)
    return centres


def image_slots(tokens, lengths, codebook, temperature):
    """Soft assignment keeps a token usable by several attributes instead of forcing a hard split."""
    device = codebook.device
    tokens, lengths = tokens.to(device), lengths.to(device)
    offsets = torch.cat((torch.zeros(1, dtype=torch.long, device=device), lengths.cumsum(0)))
    out = torch.empty((len(lengths), codebook.shape[0], tokens.shape[1]), dtype=torch.float16)
    block = 128
    for start in range(0, len(lengths), block):
        stop = min(start + block, len(lengths))
        width = int(lengths[start:stop].max())
        padded = torch.zeros((stop - start, width, tokens.shape[1]), dtype=tokens.dtype, device=device)
        mask = torch.zeros((stop - start, width), dtype=torch.bool, device=device)
        for row in range(start, stop):
            span = tokens[int(offsets[row]):int(offsets[row + 1])]
            padded[row - start, :span.shape[0]] = span
            mask[row - start, :span.shape[0]] = True
        weight = torch.softmax(normalised(padded) @ codebook.T / temperature, dim=1)
        weight = weight * mask[:, :, None]
        weight = weight / weight.sum(1, keepdim=True).clamp_min(1e-6)
        out[start:stop] = torch.einsum("bnk,bnd->bkd", weight, padded.float()).half()
    return out


def chunks(args):
    """Yield (ids, tokens, lengths) per stored shard without ever holding every shard at once."""
    if args.split == "train":
        ids = read_json(args.runs / "../assets/dino/patches" / args.dataset
                        / "train/complete.json")["ids"]
        directory = args.runs / "../assets/qwen/visual_patches" / args.dataset / "train"
        cursor = 0
        for path in sorted(directory.glob(f"*.layer-{args.layer}.pt")):
            part = load_tensor(path)
            count = part["lengths"].shape[0]
            if count != min(SHARD_IMAGES, len(ids) - cursor):
                raise ValueError(f"Shard {path.name} does not hold the expected image count")
            yield ids[cursor:cursor + count], part["tokens"], part["lengths"]
            cursor += count
        if cursor != len(ids):
            raise ValueError(f"Shards cover {cursor} images but the reference order lists {len(ids)}")
        return
    source = args.runs / "../assets/qwen/visual_patches" / args.dataset / args.split
    ids = read_json(source / "config.json")["images"]
    tokens, lengths = load_tensor(source / f"layer-{args.layer}.pt"), load_tensor(source / "lengths.pt")
    if lengths.shape[0] != len(ids):
        raise ValueError("Patch lengths do not match the cached image list")
    yield ids, tokens, lengths


def run(args):
    dest = args.runs / "../assets/qwen/attribute_slots" / args.dataset
    device = torch.device("cuda", 0)
    codebook_path = dest / "codebook.pt"
    if not codebook_path.is_file():
        sample, kept = [], 0
        for _, tokens, _ in tqdm(chunks(argparse.Namespace(**vars(args) | {"split": "train"})),
                                 desc="Sample training tokens", disable=True):
            # A fixed stride spreads the sample over every shard instead of taking whole images.
            stride = max(1, tokens.shape[0] // 4000)
            take = tokens[::stride][:SAMPLE_TOKENS - kept].to(device)
            sample.append(normalised(take))
            kept += take.shape[0]
            if kept >= SAMPLE_TOKENS:
                break
        codebook = fit_codebook(torch.cat(sample), args.slots, args.iterations, 42)
        dest.mkdir(parents=True, exist_ok=True)
        save_tensor(codebook_path, dict(codebook=codebook.cpu()))
        print(f"Fitted {args.slots} attribute slots from {kept} training tokens", flush=True)
        del sample
    codebook = load_tensor(codebook_path)["codebook"].to(device)
    pieces, ids = [], []
    for names, tokens, lengths in tqdm(chunks(args), desc=f"Pool {args.dataset}/{args.split}",
                                       disable=False):
        pieces.append(image_slots(tokens, lengths, codebook, args.temperature))
        ids.extend(names)
    slots = torch.cat(pieces)
    if slots.shape[0] != len(ids):
        raise ValueError("Slot count does not match the image list")
    out = dest / args.split
    out.mkdir(parents=True, exist_ok=True)
    save_tensor(out / "slots.pt", dict(ids=ids, slots=slots, codebook=digest_file(codebook_path),
                                       source=digest_file(Path(__file__)), layer=args.layer,
                                       slots_per_image=args.slots, temperature=args.temperature))
    write_json(out / "config.json", dict(dataset=args.dataset, split=args.split, images=len(ids),
                                         layer=args.layer, slots=args.slots, temperature=args.temperature,
                                         codebook=digest_file(codebook_path), source=digest_file(Path(__file__))))
    print(f"Wrote {tuple(slots.shape)} slots for {len(ids)} {args.dataset}/{args.split} images", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="cirr", choices=("cirr",))
    parser.add_argument("--split", default="val", choices=("train", "val"))
    parser.add_argument("--layer", type=int, default=14, choices=(14, 7))
    parser.add_argument("--slots", type=int, default=32)
    parser.add_argument("--iterations", type=int, default=12)
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    run(parser.parse_args())
