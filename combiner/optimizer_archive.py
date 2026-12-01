"""Stream AdamW state tensors into a lossless byte-shuffled ZIP archive."""

from io import BytesIO
import sys
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

from runtime import atomic_file


FILENAME = "optimizer.zip"
BLOCK_BYTES = 1 << 20


def _write_tensor(stream, tensor, block_bytes):
    # AdamW's dense state is normally contiguous. Keep GPU-to-CPU transfers and
    # byte-plane copies bounded even for the CLIP token embedding matrix.
    flat = tensor.detach().reshape(-1)
    width = flat.element_size()
    count = max(1, block_bytes // width)
    for start in range(0, flat.numel(), count):
        chunk = flat[start:start + count].contiguous().cpu().view(torch.uint8)
        planes = chunk.numpy().reshape(-1, width).T
        stream.write(planes.tobytes())


def _read_tensor(stream, shape, dtype, block_bytes):
    tensor = torch.empty(shape, dtype=dtype, device="cpu")
    flat = tensor.reshape(-1)
    width = tensor.element_size()
    count = max(1, block_bytes // width)
    octets = flat.view(torch.uint8).numpy().reshape(-1, width)
    for start in range(0, flat.numel(), count):
        target = octets[start:start + count]
        data = stream.read(target.nbytes)
        if len(data) != target.nbytes:
            raise ValueError("Truncated optimizer tensor")
        target[:] = np.frombuffer(data, dtype=np.uint8).reshape(width, len(target)).T
    if stream.read(1):
        raise ValueError("Optimizer tensor exceeds its recorded shape")
    return tensor


def save_optimizer(path, payload):
    """Archive tensors separately so torch.save only sees scalar state and metadata."""
    optimizer = payload["optimizer"]
    stripped = {}
    specs = []
    with atomic_file(path, "wb") as target, ZipFile(target, "w", ZIP_DEFLATED, compresslevel=1) as archive:
        for parameter, entries in optimizer["state"].items():
            stripped[parameter] = {}
            for key, value in entries.items():
                if isinstance(value, torch.Tensor):
                    with archive.open(f"tensors/{len(specs)}", "w", force_zip64=True) as stream:
                        _write_tensor(stream, value, BLOCK_BYTES)
                    specs.append((parameter, key, tuple(value.shape), value.dtype))
                else:
                    stripped[parameter][key] = value
        metadata = dict(payload, optimizer=dict(optimizer, state=stripped))
        header = dict(version=1, byteorder=sys.byteorder, block_bytes=BLOCK_BYTES, payload=metadata, tensors=specs)
        small_state = BytesIO()
        torch.save(header, small_state)
        archive.writestr("metadata.pt", small_state.getbuffer())


def load_optimizer(path):
    with ZipFile(path) as archive:
        header = torch.load(BytesIO(archive.read("metadata.pt")), map_location="cpu", weights_only=True)
        if header["version"] != 1 or header["byteorder"] != sys.byteorder:
            raise ValueError("Unsupported optimizer archive version or byte order")
        block_bytes = header["block_bytes"]
        if not isinstance(block_bytes, int) or block_bytes < 1:
            raise ValueError("Invalid optimizer archive block size")
        payload = header["payload"]
        states = payload["optimizer"]["state"]
        for index, (parameter, key, shape, dtype) in enumerate(header["tensors"]):
            with archive.open(f"tensors/{index}") as stream:
                states[parameter][key] = _read_tensor(stream, shape, dtype, block_bytes)
    return payload
