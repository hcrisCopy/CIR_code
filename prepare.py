"""Install the BUAADreamer/cir_dataset download into CIRR/ and FashionIQ/."""

import argparse
import errno
import gzip
import hashlib
import json
import re
import tarfile
import zipfile
from collections import defaultdict
from io import BytesIO
from pathlib import Path, PurePosixPath

from filelock import FileLock
from PIL import Image
from tqdm import tqdm

from data import FASHION_CATEGORIES


DATASETS = {
    "cirr": ("cirr_dataset", "CIRR", "images.tar.gz"),
    "fashioniq": ("fashionIQ_dataset", "FashionIQ", "images.zip"),
}
RECEIPT = ".prepare-sha256.json"


def checked_path(root, relative):
    path = root / relative
    if not path.is_relative_to(root) or path != path.resolve():
        raise ValueError(f"Unsafe dataset path: {path}")
    return path


def atomic_write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    # The data-root lock allows a resumed run to reclaim its incomplete write.
    staged = checked_path(path.parent, path.name + ".prepare.part")
    staged.unlink(missing_ok=True)
    try:
        with staged.open("xb") as handle:
            handle.write(payload)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_directory(base, name, archive):
    # Also accept the former --local-dir pointing directly to datasets/.
    candidates = [checked_path(base, Path("cir_dataset") / name), checked_path(base, name)]
    present = [folder for folder in candidates if (folder / archive).is_file()]
    if len(present) > 1:
        raise ValueError(f"Two downloads contain {archive}: {present}. Select one before preparing.")
    if present:
        return present[0]
    return next((folder for folder in candidates if folder.is_dir()), candidates[0])


def merge_json(source, target, relative, transfers):
    incoming = checked_path(source, relative)
    outgoing = checked_path(target, relative)
    if incoming.is_file():
        payload = incoming.read_bytes()
        value = json.loads(payload)
        if outgoing.exists():
            if json.loads(outgoing.read_bytes()) != value:
                raise ValueError(f"Conflicting annotations: {incoming} and {outgoing}")
        else:
            atomic_write(outgoing, payload)
        transfers.append((incoming, outgoing))
        return value
    return json.loads(outgoing.read_bytes())


def prepare_annotations(source, target, fashion, transfers):
    paths = defaultdict(list)
    files = []
    categories = FASHION_CATEGORIES if fashion else ("rc2",)
    prefix = Path() if fashion else Path("cirr")
    for category in categories:
        splits = ("train", "val", "test") if fashion else ("train", "val", "test1")
        for split in splits:
            suffix = f"{category}.{split}.json"
            split_path = prefix / "image_splits" / f"split.{suffix}"
            caption_path = prefix / "captions" / f"cap.{suffix}"
            gallery = merge_json(source, target, split_path, transfers)
            captions = merge_json(source, target, caption_path, transfers)
            files.extend([split_path.as_posix(), caption_path.as_posix()])
            if not isinstance(gallery, list if fashion else dict) or not gallery or not captions:
                raise ValueError(f"Empty or invalid gallery/captions for {suffix}")
            ids = set(gallery)
            if len(ids) != len(gallery):
                raise ValueError(f"Duplicate image IDs in {split_path}")
            for row in captions:
                if fashion:
                    references = [row["candidate"]]
                    if split != "test":
                        references.append(row["target"])
                else:
                    references = [row["reference"], *row["img_set"]["members"]]
                    if split != "test1":
                        references.append(row["target_hard"])
                if not ids.issuperset(references):
                    raise ValueError(f"Caption references an image outside {split_path}: {references}")
            for name in gallery:
                if fashion:
                    if not re.fullmatch(r"[A-Za-z0-9]+", name):
                        raise ValueError(f"Invalid FashionIQ image ID: {name!r}")
                    member = f"images/{name}.png"
                    destination = f"{category}/{name}.jpg"
                else:
                    rel = PurePosixPath(gallery[name])
                    folder = {"train": "train", "val": "dev", "test1": "test1"}[split]
                    if (not rel.parts or rel.parts[0] != folder or ".." in rel.parts
                            or "\\" in str(rel) or ":" in str(rel) or rel.suffix != ".png"):
                        raise ValueError(f"Invalid CIRR image path in {split_path}: {rel}")
                    member = destination = rel.as_posix()
                if destination not in paths[member]:
                    paths[member].append(destination)
        if fashion:
            correction = prefix / "captions" / f"correction_dict_{category}.json"
            if (source / correction).exists():
                merge_json(source, target, correction, transfers)
    return paths, files


def archived_images(path, required, fashion):
    if fashion:
        with zipfile.ZipFile(path) as archive:
            for item in archive.infolist():
                name = PurePosixPath(item.filename).as_posix()
                if name in required:
                    yield name, archive.read(item)  # Includes ZIP CRC verification.
        return
    with gzip.open(path, "rb") as stream:
        with tarfile.open(fileobj=stream, mode="r|") as archive:
            for item in archive:
                name = PurePosixPath(item.name).as_posix()
                if name in required:
                    if not item.isfile():
                        raise ValueError(f"Expected a regular image: {name}")
                    with archive.extractfile(item) as image:
                        yield name, image.read()
        # Force gzip to verify its trailer after TAR's end-of-archive blocks.
        while stream.read(1024 * 1024):
            pass


def image_payload(raw, fashion):
    with Image.open(BytesIO(raw)) as image:
        image.load()
        if fashion and image.format != "JPEG":
            encoded = BytesIO()
            image.convert("RGB").save(encoded, format="JPEG", quality=95, subsampling=0)
            return encoded.getvalue()
    return raw


def extract(archive, target, paths, fashion, clean):
    digests = {}
    seen = set()
    with tqdm(total=len(paths), desc=f"Extract {target.name}", unit="img") as bar:
        for name, raw in archived_images(archive, paths, fashion):
            if name in seen:
                raise ValueError(f"Duplicate archive member: {name}")
            seen.add(name)
            try:
                payload = image_payload(raw, fashion)
            except (OSError, ValueError) as error:
                raise ValueError(f"Cannot decode {name} in {archive}: {error}") from error
            digest = hashlib.sha256(payload).hexdigest()
            for relative in paths[name]:
                path = checked_path(target, relative)
                if not path.exists():
                    atomic_write(path, payload)
                elif file_hash(path) != digest:
                    if not clean:
                        raise ValueError(f"Different image already exists: {path}. Use --clean to replace it.")
                    atomic_write(path, payload)
                digests[relative] = digest
            bar.update()
    missing = paths.keys() - seen
    if missing:
        raise ValueError(f"{archive} lacks {len(missing)} images, e.g. {min(missing)}")
    return digests


def prepare(base, dataset, clean, transfers):
    name, layout, filename = DATASETS[dataset]
    source = source_directory(base, name, filename)
    target = checked_path(base, layout)
    archive = checked_path(source, filename)
    receipt = checked_path(target, RECEIPT)
    if not archive.is_file() and not receipt.is_file():
        raise FileNotFoundError(f"Missing {archive}. Expected a downloaded archive or a verified {receipt}.")
    print(f"{dataset}: {source} -> {target}", flush=True)
    fashion = dataset == "fashioniq"
    paths, annotations = prepare_annotations(source, target, fashion, transfers)
    stamp = None
    if archive.is_file():
        stamp = archive.stat()
        digests = extract(archive, target, paths, fashion, clean)
        for relative in annotations:
            digests[relative] = file_hash(target / relative)
    else:
        digests = json.loads(receipt.read_bytes())
        expected = set(annotations).union(path for group in paths.values() for path in group)
        if expected != digests.keys():
            raise ValueError(f"Current split paths do not match {receipt}")

    for relative, digest in tqdm(digests.items(), desc=f"Verify {layout}", unit="file"):
        path = checked_path(target, relative)
        if file_hash(path) != digest:
            raise ValueError(f"SHA-256 mismatch: {path}")
    if stamp is not None:
        atomic_write(receipt, json.dumps(digests, sort_keys=True).encode())
    count = sum(map(len, paths.values()))
    print(f"{layout}: verified {len(annotations)} annotation files and {count:,} image paths.", flush=True)
    return archive, stamp


def clean_sources(base, transfers, archives):
    for incoming, outgoing in transfers:
        if json.loads(incoming.read_bytes()) != json.loads(outgoing.read_bytes()):
            raise ValueError(f"Annotation changed during preparation: {incoming}")
    for path, stamp in archives:
        current = path.stat()
        if (current.st_ino, current.st_size, current.st_mtime_ns) != (
                stamp.st_ino, stamp.st_size, stamp.st_mtime_ns):
            raise ValueError(f"Archive changed during preparation: {path}")

    removed = [incoming for incoming, _ in transfers]
    for path in removed:
        path.unlink()
    for path, _ in archives:
        path.unlink()
        removed.append(path)
        print(f"Removed verified archive: {path}", flush=True)

    # Remove only empty source directories. Leave HF metadata and unrelated files in place.
    folders = set()
    for path in removed:
        for folder in path.parents:
            if folder == base:
                break
            folders.add(folder)
    for folder in sorted(folders, key=lambda item: len(item.parts), reverse=True):
        try:
            folder.rmdir()
        except OSError as error:
            if error.errno not in (errno.ENOTEMPTY, errno.EEXIST):
                raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--dataset", choices=(*DATASETS, "both"), default="both")
    parser.add_argument("--clean", action="store_true", help="Replace conflicting target images from the archive.")
    args = parser.parse_args()
    base = args.data_root.resolve(strict=True)
    selected = DATASETS if args.dataset == "both" else (args.dataset,)
    transfers = []
    with FileLock(checked_path(base, ".prepare.lock"), timeout=0):
        archives = []
        for dataset in selected:
            path, stamp = prepare(base, dataset, args.clean, transfers)
            if stamp is not None:
                archives.append((path, stamp))
        clean_sources(base, transfers, archives)


if __name__ == "__main__":
    main()
