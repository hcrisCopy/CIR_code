"""Train-only edit directions and candidate-side residuals for the joint retrieval head."""

import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm

from gallery_cache import shard_file, shards
from metrics import scope_signature
from runtime import digest_file, read_json, save_tensor, stage_directory, synchronize


VISUAL_TEMPERATURE = .10
MAX_CLUSTER_TOKENS = 32768
CLUSTER_STEPS = 12
RIDGE = .01


def _load(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def edit_directions(late, factors, device):
    """Fit spherical k-means to a deterministic sample of frozen L28 edit positions."""
    if len(late) < factors:
        raise ValueError(f"Need at least {factors} training edit tokens; found {len(late)}. "
                         "Increase --limit or decrease --factors.")
    order = torch.randperm(len(late), generator=torch.Generator().manual_seed(42))
    indices = order[:max(MAX_CLUSTER_TOKENS, factors)].to(late.device)
    sample = F.normalize(late[indices].to(device, dtype=torch.float32), dim=1)
    if not torch.isfinite(sample).all() or sample.norm(dim=1).lt(.99).any():
        raise ValueError("Invalid frozen edit token in spherical k-means")
    centers = sample[:factors].clone()
    for _ in tqdm(range(CLUSTER_STEPS), desc="Fit training edit directions"):
        best, assignments = (sample @ centers.T).max(dim=1)
        membership = F.one_hot(assignments, factors).to(sample.dtype)
        sums = membership.T @ sample
        empty = sums.norm(dim=1) < 1e-8
        if empty.any():
            # Reseed empty clusters with the least represented training tokens.
            sums[empty] = sample[best.argsort(stable=True)[:int(empty.sum())]]
        centers = F.normalize(sums, dim=1)
    return centers


def visual_responses(visual, mask, directions, temperature=VISUAL_TEMPERATURE):
    """Length-normalized smooth maximum of direction-to-patch cosine similarities."""
    count = mask.sum(dim=1, keepdim=True)
    if count.eq(0).any():
        raise ValueError("A gallery image has no valid visual tokens")
    logits = (F.normalize(visual.float(), dim=-1) @ directions.T) / temperature
    logits = logits.masked_fill(~mask.unsqueeze(-1), -torch.inf)
    return temperature * (logits.logsumexp(dim=1) - count.float().log())


def _subtract_prediction(responses, images, weight, bias):
    delta = responses - (F.normalize(images.float(), dim=1) @ weight + bias)
    return delta / delta.norm(dim=1, keepdim=True).clamp_min(1.)


def visual_residuals(visual, mask, images, calibration, temperature=VISUAL_TEMPERATURE):
    responses = visual_responses(visual, mask, calibration["directions"], temperature)
    return _subtract_prediction(responses, images, calibration["weight"], calibration["bias"])


def _ridge(images, responses):
    x = F.normalize(images.float(), dim=1).double()
    y = responses.double()
    x_mean, y_mean = x.mean(dim=0), y.mean(dim=0)
    x, y = x - x_mean, y - y_mean
    penalty = RIDGE * x.square().sum() / min(x.shape)
    if not torch.isfinite(penalty) or penalty <= 0:
        raise ValueError("Calibrating local evidence requires distinct finite training image vectors")
    # Use the smaller Gram matrix for limited smoke runs and for full training.
    if x.size(0) < x.size(1):
        gram = x @ x.T
        gram.diagonal().add_(penalty)
        weight = x.T @ torch.linalg.solve(gram, y)
    else:
        gram = x.T @ x
        gram.diagonal().add_(penalty)
        weight = torch.linalg.solve(gram, x.T @ y)
    return weight.float(), (y_mean - x_mean @ weight).float()


def _archived_responses(raw, directory, names, features, centers, width, rank, world, device):
    # The original frozen-HS writer restarted its microbatches at every 32 images.
    ranges = [(a, min(a + width, end)) for start, end in shards(len(names), 32)
              for a in range(start, end, width)]
    for a, b in tqdm(ranges[rank::world], desc="Read training gallery visual tokens", disable=rank != 0):
        path = shard_file(directory / "responses", a, b, "pt")
        if path.is_file():
            continue
        part = _load(shard_file(raw / "raw/images", a, b, "pt"))
        tokens, offsets = part["visual"], part["visual_offsets"]
        if (part["ids"] != names[a:b] or tokens.ndim != 2 or tokens.size(1) != centers.size(1)
                or tokens.dtype != torch.bfloat16 or offsets.dtype != torch.long
                or offsets.shape != (b - a + 1,) or offsets[0] != 0 or offsets[-1] != len(tokens)
                or offsets.diff().lt(1).any() or not torch.equal(part["q0"], features.images[a:b].cpu())):
            raise ValueError(f"Archived gallery tokens do not match the training images at offset {a}")
        lengths = offsets.diff().to(device)
        packed = tokens.to(device).split(offsets.diff().tolist())
        padded = pad_sequence(packed, batch_first=True)
        mask = torch.arange(padded.size(1), device=device)[None, :] < lengths[:, None]
        response = visual_responses(padded, mask, centers)
        save_tensor(path, dict(ids=names[a:b], responses=response.cpu()))
    synchronize()
    if rank == 0:
        values = torch.empty(len(names), len(centers), dtype=torch.float32, device=device)
        for a, b in tqdm(ranges, desc="Collect gallery responses"):
            part = _load(shard_file(directory / "responses", a, b, "pt"))
            if part["ids"] != names[a:b] or part["responses"].shape != (b - a, len(centers)):
                raise ValueError(f"Gallery response rows disagree at offset {a}")
            values[a:b] = part["responses"]
        return values


@torch.no_grad()
def training_visual_features(args, bench, names, features, inputs, signature, rank, world, device):
    """Return bounded residuals in training-gallery order and the fixed inference calibration."""
    if bench.split != "train":
        raise ValueError("Visual calibration requires training data")
    dataset_dir = args.output_root / args.dataset
    raw = dataset_dir / "main/cache/sr_lka/layer-28/all"
    config = dict(dataset=args.dataset, scope=scope_signature(bench), inputs=inputs, model=signature,
                  factors=args.factors, seed=42, temperature=VISUAL_TEMPERATURE, ridge=RIDGE,
                  source={name: digest_file(Path(__file__).with_name(name))
                          for name in ("visual_cache.py", "features.py", "encoder.py")})
    archived = features.directions is None
    if archived:
        raw_cfg = read_json(raw / "config.json")
        if ((raw_cfg["kind"], raw_cfg["layer"], raw_cfg["base_model"], raw_cfg["inputs"])
                != ("sr_lka_raw", 28, signature, inputs) or raw_cfg["batch_size"] < 1):
            raise ValueError(f"Training visual HS do not match the Base model or training inputs: {raw}")
        config["raw_sha256"] = digest_file(raw / "config.json")
    else:
        config["cold_batch_size"] = args.cache_batch_size
    key = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
    scope = f"first-{args.limit}" if args.limit else "all"
    directory = dataset_dir / "cache/sr_lka/joint_visual/train" / scope / key
    with stage_directory(directory, config, False, rank):
        result = directory / "calibration.pt"
        if not result.is_file():
            centers, responses = features.directions, features.responses
            if archived:
                center_path = directory / "directions.pt"
                if rank == 0 and not center_path.is_file():
                    save_tensor(center_path, edit_directions(features.late, args.factors, device).cpu())
                synchronize()
                centers = _load(center_path).to(device)
                responses = _archived_responses(raw, directory, names, features, centers,
                                                raw_cfg["batch_size"], rank, world, device)
            if rank == 0:
                if not responses.isfinite().all():
                    raise ValueError("Nonfinite training gallery responses")
                weight, bias = _ridge(features.images, responses)
                residuals = _subtract_prediction(responses, features.images, weight, bias)
                save_tensor(result, dict(ids=names, residuals=residuals.cpu(), weight=weight.cpu(),
                                         bias=bias.cpu(), directions=centers.cpu()))
        synchronize()
        part = _load(result)
        hidden = features.images.size(1)
        expected = dict(residuals=(len(names), args.factors), directions=(args.factors, hidden),
                        weight=(hidden, args.factors), bias=(args.factors,))
        if (part["ids"] != names or any(part[k].shape != shape or part[k].dtype != torch.float32
                                        or not part[k].isfinite().all() for k, shape in expected.items())):
            raise ValueError(f"Invalid training visual calibration: {result}")
        calib = {k: part[k].to(device) for k in ("directions", "weight", "bias")}
        return part["residuals"].to(device), calib
