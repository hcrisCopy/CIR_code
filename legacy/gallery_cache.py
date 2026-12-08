"""Share verified gallery embeddings across query scopes in the same evaluation."""

from contextlib import nullcontext
import hashlib
from importlib.metadata import version
import json

from filelock import FileLock
import torch
from tqdm import tqdm

from runtime import digest_file, read_json, save_tensor, synchronize, write_json


def shards(count, width, rank=0, world=1):
    """Stable global boundaries; rank ownership may change between launches."""
    for start in range(rank * width, count, world * width):
        yield start, min(start + width, count)


def shard_file(directory, start, end, extension):
    return directory / f"{start:06d}-{end:06d}.{extension}"


def gallery_inputs(bench, data_root):
    """Fingerprint gallery order, category memberships and actual image bytes."""
    digest = hashlib.sha256()

    def record(value):
        digest.update(json.dumps(value, separators=(",", ":")).encode())
        digest.update(b"\n")

    for category, names in bench.galleries.items():
        record([category, names])
    for name, path in tqdm(bench.image_paths.items(), desc="Check gallery identity", unit="img"):
        record([name, str(path.relative_to(data_root)), digest_file(path)])
    return digest.hexdigest()


def gallery_config(config, image_signature, device):
    identity = {key: config[key] for key in ("dataset", "split", "mode", "batch_size", "base_model",
                                             "torch", "packages", "seed")}
    identity.update(images=image_signature, adapter_sha256=config.get("adapter_sha256"),
                    cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device),
                    image_packages={name: version(name) for name in ("Pillow", "torchvision", "tokenizers")},
                    source={key: config["source"][key] for key in ("model.py", "method.py", "gallery_cache.py")})
    return identity


@torch.inference_mode()
def _load_or_encode(bench, model, device, directory, batch, rank, world):
    ids = list(bench.image_paths)
    width = max(32, batch)
    local = list(shards(len(ids), width, rank, world))
    with tqdm(total=sum(end - start for start, end in local), desc="Gallery (rank 0 share)",
              unit="img", disable=rank != 0) as bar:
        for start, end in local:
            path = shard_file(directory, start, end, "pt")
            if not path.exists():
                parts = []
                for offset in range(start, end, batch):
                    names = ids[offset:min(offset + batch, end)]
                    features = model.encode_gallery([bench.image_paths[name] for name in names])
                    parts.append(features.float().cpu())
                save_tensor(path, {"ids": ids[start:end], "features": torch.cat(parts)})
            bar.update(end - start)
    synchronize()
    parts = []
    for start, end in shards(len(ids), width):
        path = shard_file(directory, start, end, "pt")
        item = torch.load(path, weights_only=True, map_location="cpu")
        features = item["features"]
        if (item["ids"] != ids[start:end] or features.shape != (end - start, model.hidden_size)
                or features.dtype != torch.float32 or not torch.isfinite(features).all()):
            raise ValueError(f"Invalid gallery shard {path}. Rebuild it with --clean-gallery.")
        parts.append(features)
    matrix = torch.cat(parts).to(device)
    locations = {name: i for i, name in enumerate(ids)}
    galleries = {}
    for category, names in bench.galleries.items():
        if names == ids:
            galleries[category] = matrix
        else:
            indices = torch.tensor([locations[name] for name in names], device=device)
            galleries[category] = matrix.index_select(0, indices)
    return galleries


def shared_gallery(bench, model, device, root, identity, clean, rank, world):
    key = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    directory = root / key
    if rank == 0:
        root.mkdir(parents=True, exist_ok=True)
        lock = FileLock(root / f".{key}.lock")
    else:
        lock = nullcontext()
    with lock:
        if rank == 0:
            if directory.is_symlink():
                raise ValueError(f"Refusing a symlinked gallery cache: {directory}")
            directory.mkdir(exist_ok=True)
            for partial in directory.glob(".cir-partial-*"):
                partial.unlink()
            manifest = directory / "config.json"
            if manifest.exists():
                if read_json(manifest) != identity:
                    raise ValueError(f"Gallery cache manifest does not match its identity: {manifest}")
            elif any(directory.iterdir()):
                raise ValueError(f"Gallery cache is missing its manifest: {directory}")
            else:
                write_json(manifest, identity)
            width = max(32, identity["batch_size"])
            files = [shard_file(directory, a, b, "pt") for a, b in shards(len(bench.image_paths), width)]
            if clean:
                for path in files:
                    path.unlink(missing_ok=True)
            available = sum(path.is_file() for path in files)
            print(f"Shared gallery cache: {available}/{len(files)} shards available | {directory}", flush=True)
        synchronize()
        galleries = _load_or_encode(bench, model, device, directory, identity["batch_size"], rank, world)
        # All ranks must finish reading before a concurrent cleanup can rebuild the cache.
        synchronize()
    return galleries
