"""Extract the split-listed images from the BUAADreamer/cir_dataset archives."""

import argparse
import gzip
import json
import tarfile
import zipfile
from pathlib import Path, PurePosixPath

from filelock import FileLock
from tqdm import tqdm

from data import FASHION_CATEGORIES


def expected_members(root: Path, dataset: str) -> set[str]:
    members = set()
    if dataset == "cirr":
        for split in ("train", "val", "test1"):
            path = root / "cirr" / "image_splits" / f"split.rc2.{split}.json"
            with path.open(encoding="utf-8") as handle:
                members.update(PurePosixPath(p).as_posix() for p in json.load(handle).values())
    else:
        for category in FASHION_CATEGORIES:
            for split in ("train", "val", "test"):
                path = root / "image_splits" / f"split.{category}.{split}.json"
                with path.open(encoding="utf-8") as handle:
                    members.update(f"images/{name}.png" for name in json.load(handle))
    if not members:
        raise ValueError(f"Empty image manifest for {dataset} in {root}.")
    return members


def archived_images(root: Path, dataset: str, required: set[str]):
    if dataset == "fashioniq":
        with zipfile.ZipFile(root / "images.zip") as archive:
            for member in archive.infolist():
                name = PurePosixPath(member.filename).as_posix()
                if name in required:
                    # ZipFile.read checks the member's CRC before returning bytes.
                    yield name, archive.read(member)
        return

    with gzip.open(root / "images.tar.gz", "rb") as stream:
        with tarfile.open(fileobj=stream, mode="r|") as archive:
            for member in archive:
                name = PurePosixPath(member.name).as_posix()
                if name in required:
                    if not member.isfile():
                        raise ValueError(f"Expected a regular image in the CIRR archive: {name}")
                    with archive.extractfile(member) as image:
                        content = image.read()
                    if len(content) != member.size:
                        raise ValueError(f"Incomplete CIRR archive member: {name}")
                    yield name, content
        # TAR may stop at its end blocks before gzip has verified its trailer.
        while stream.read(1024 * 1024):
            pass


def install_image(root: Path, name: str, content: bytes, clean: bool) -> bool:
    path = root / name
    if not path.resolve().is_relative_to(root) or path.is_symlink():
        raise ValueError(f"Unsafe image path {name!r} for {root}")
    if path.exists() and not clean:
        if path.stat().st_size == len(content) and path.read_bytes() == content:
            return False
        raise ValueError(f"Image differs from the archive: {path}. Use --clean to replace extracted images.")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    # One preparer holds the dataset lock. A killed process can only leave this partial file.
    temporary.unlink(missing_ok=True)
    try:
        with temporary.open("xb") as handle:
            handle.write(content)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return True


def prepare(data_root: Path, dataset: str, clean: bool) -> None:
    directory = "cirr_dataset" if dataset == "cirr" else "fashionIQ_dataset"
    root = (data_root / directory).resolve(strict=True)
    required = expected_members(root, dataset)
    written = 0
    seen = set()
    with FileLock(root / ".prepare.lock", timeout=0):
        with tqdm(total=len(required), unit="img", desc=f"Verify/extract {dataset}") as bar:
            for name, content in archived_images(root, dataset, required):
                if name in seen:
                    raise ValueError(f"Duplicate archive member {name!r}.")
                written += install_image(root, name, content, clean)
                seen.add(name)
                bar.update()
    missing = required - seen
    if missing:
        raise ValueError(f"{dataset} archive lacks {len(missing)} split-listed images, e.g. {min(missing)}")
    print(f"{dataset}: {len(seen)} images verified, {written} written, {len(seen) - written} reused.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--dataset", choices=("cirr", "fashioniq", "both"), default="both")
    parser.add_argument("--clean", action="store_true", help="Replace each split-listed image with its archive version.")
    args = parser.parse_args()
    for dataset in (("cirr", "fashioniq") if args.dataset == "both" else (args.dataset,)):
        prepare(args.data_root, dataset, args.clean)
