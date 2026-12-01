"""Prepare the pinned COMBINER source, FashionIQ dictionaries and OpenCLIP weight link."""

import argparse
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path
from urllib.request import urlopen


REPOSITORY = "https://github.com/iLearn-Lab/TIP26-COMBINER.git"
REVISION = "4feab4c9af99c4db6f0c24bcba4a32990806fc95"
SOURCE = Path(__file__).resolve().parent / "upstream"
DICT_REVISION = "7d7bc9b116f594a65ac22457491edf28a88d3c3e"
DICT_ROOT = f"https://raw.githubusercontent.com/iLearn-Lab/TPAMI24-LIMN/{DICT_REVISION}/correct_files"
DICTIONARIES = {
    "dress": "9e4a59877098fe26036b70759387be589990eb4068692427e890113dcba2edda",
    "shirt": "ca29e29e23c0a1987d6b121219d9580bdae9872df0ea219c5aea870ee2f8567e",
    "toptee": "3dfbf15fa6d3a30dc0f5cf7e2908ca36d1775e42aa6598f1dba7899267dc1b71",
}
CLIP_SHA256 = "9a78ef8e8c73fd0df621682e7a8e8eb36c6916cb3c16b291a082ecd52ab79cc4"
CLIP_ENTRY = SOURCE.parent / "Pretrain_Model/CLIP-ViT-H-14-laion2B-s32B-b79K/open_clip_pytorch_model.bin"


def check_digest(path, expected):
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: expected {expected}, found {digest}")


def prepare_dictionaries(root):
    captions = root / "fashionIQ_dataset" / "captions"
    if not captions.is_dir():
        raise FileNotFoundError(f"Missing FashionIQ captions directory: {captions}")
    for category, expected in DICTIONARIES.items():
        path = captions / f"correction_dict_{category}.json"
        if not path.exists() and not path.is_symlink():
            with urlopen(f"{DICT_ROOT}/{path.name}", timeout=60) as response:
                payload = response.read()
            if hashlib.sha256(payload).hexdigest() != expected:
                raise ValueError(f"Downloaded dictionary failed SHA-256 verification: {path.name}")
            with tempfile.TemporaryDirectory(dir=captions) as temporary:
                staged = Path(temporary) / path.name
                staged.write_bytes(payload)
                try:
                    # Publish only the complete verified file. Another process may have won.
                    os.link(staged, path)
                except FileExistsError:
                    pass
        check_digest(path, expected)
        print(f"FashionIQ {category} dictionary verified: {path}", flush=True)


def prepare_clip(path):
    path = path.resolve(strict=True)
    check_digest(path, CLIP_SHA256)
    CLIP_ENTRY.parent.mkdir(parents=True, exist_ok=True)
    if not CLIP_ENTRY.exists() and not CLIP_ENTRY.is_symlink():
        try:
            CLIP_ENTRY.symlink_to(os.path.relpath(path, CLIP_ENTRY.parent))
        except FileExistsError:
            pass
    # An existing identical file or a directory-level symlink also satisfies the upstream layout.
    if not CLIP_ENTRY.samefile(path):
        check_digest(CLIP_ENTRY, CLIP_SHA256)
    print(f"OpenCLIP weight verified: {CLIP_ENTRY} -> {CLIP_ENTRY.resolve()}", flush=True)


def verify():
    if not (SOURCE / ".git").is_dir():
        raise FileNotFoundError("Install COMBINER first with python -m combiner.prepare")
    revision = subprocess.check_output(["git", "-C", str(SOURCE), "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        raise ValueError(f"Expected COMBINER {REVISION}, found {revision} in {SOURCE}")
    subprocess.run(["git", "-C", str(SOURCE), "diff", "--quiet", "HEAD", "--"], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, help="Dataset root containing fashionIQ_dataset/captions.")
    parser.add_argument("--clip-path", type=Path, help="Downloaded open_clip_pytorch_model.bin on the data volume.")
    args = parser.parse_args()
    if not SOURCE.exists():
        with tempfile.TemporaryDirectory(dir=SOURCE.parent) as temporary:
            checkout = Path(temporary) / "upstream"
            subprocess.run(["git", "clone", "--no-checkout", REPOSITORY, str(checkout)], check=True)
            subprocess.run(["git", "-C", str(checkout), "checkout", "--detach", REVISION], check=True)
            if not SOURCE.exists():
                checkout.rename(SOURCE)
    verify()
    print(f"COMBINER source ready: {SOURCE} ({REVISION})")
    if args.data_root is not None:
        prepare_dictionaries(args.data_root)
    if args.clip_path is not None:
        prepare_clip(args.clip_path)


if __name__ == "__main__":
    main()
