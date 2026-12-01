"""Original CIRR rc2 and FashionIQ layouts used in ABaldrati/CLIP4Cir."""

import json
from dataclasses import dataclass
from itertools import islice, zip_longest
from pathlib import Path

from tqdm import tqdm


FASHION_CATEGORIES = ("dress", "shirt", "toptee")


@dataclass(frozen=True)
class Query:
    key: str
    reference: str
    target: str | None
    caption: str
    category: str
    group: tuple[str, ...] = ()


@dataclass
class Benchmark:
    dataset: str
    split: str
    queries: list[Query]
    image_paths: dict[str, Path]
    galleries: dict[str, list[str]]
    total_queries: int


def _json(path: Path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _cirr(root: Path, split: str, show_progress: bool) -> Benchmark:
    if split not in {"train", "val", "test1"}:
        raise ValueError(f"Unsupported CIRR split {split!r}; use train, val or test1.")
    annotations = root / "cirr"
    files = _json(annotations / "image_splits" / f"split.rc2.{split}.json")
    image_paths = {name: root / path for name, path in files.items()}
    rows = _json(annotations / "captions" / f"cap.rc2.{split}.json")
    queries = []
    for row in tqdm(rows, desc=f"CIRR {split} annotations", disable=not show_progress):
        key = str(row["pairid"])
        group = tuple(row["img_set"]["members"])
        reference = row["reference"]
        target = None if split == "test1" else row["target_hard"]
        if len(set(group)) != len(group) or reference not in group or not all(i in files for i in group):
            raise ValueError(f"CIRR {split} pair {key} has an invalid image set: {group!r}")
        if target is not None and (target not in group or target == reference):
            raise ValueError(f"CIRR {split} pair {key} has an invalid target: {target!r}")
        # The published test1 set contains one whitespace-only edit (pair 27098).
        queries.append(Query(key, reference, target, row["caption"].strip(), "cirr", group))
    return Benchmark("cirr", split, queries, image_paths, {"cirr": list(files)}, len(queries))


def _fashioniq(root: Path, split: str, show_progress: bool) -> Benchmark:
    if split not in {"train", "val"}:
        raise ValueError(f"Use FashionIQ train or val for labeled retrieval, received {split!r}.")
    gallery_by_category = {}
    image_ids = {}
    queries = []
    for category in FASHION_CATEGORIES:
        gallery = _json(root / "image_splits" / f"split.{category}.{split}.json")
        category_ids = set(gallery)
        if len(category_ids) != len(gallery):
            raise ValueError(f"Duplicate gallery ID in FashionIQ {category}/{split}.")
        gallery_by_category[category] = gallery
        image_ids.update(dict.fromkeys(gallery))
        rows = _json(root / "captions" / f"cap.{category}.{split}.json")
        for i, row in enumerate(tqdm(rows, desc=f"{category} {split} annotations", disable=not show_progress)):
            key = f"{category}/{i}"
            reference, target = row["candidate"], row["target"]
            if reference not in category_ids or target not in category_ids:
                raise ValueError(f"FashionIQ {split} pair {key} references an ID outside its category.")
            parts = row["captions"]
            if not isinstance(parts, list) or len(parts) != 2 or not all(isinstance(p, str) for p in parts):
                raise ValueError(f"Expected two caption strings in FashionIQ {split} pair {key}.")
            # A few published pairs have one blank field. Preserve the available instruction.
            cleaned = [part.strip(" \t\r\n.?,") for part in parts]
            caption = " and ".join(part for part in cleaned if part)
            if not caption:
                raise ValueError(f"Both captions are empty in FashionIQ {split} pair {key}.")
            queries.append(Query(key, reference, target, caption, category))

    image_paths = {}
    image_dir = root / "images"
    for path in image_dir.iterdir():
        if path.suffix.lower() in {".png", ".jpg", ".jpeg"} and path.stem in image_ids:
            if path.stem in image_paths:
                raise ValueError(f"Multiple files for FashionIQ image {path.stem}: {image_paths[path.stem]}, {path}")
            image_paths[path.stem] = path
    missing = image_ids.keys() - image_paths.keys()
    if missing:
        raise FileNotFoundError(f"{len(missing)} FashionIQ {split} images missing in {image_dir}, e.g. {min(missing)}")
    # Some IDs occur in two categories. Keep one path and both gallery memberships.
    ordered_paths = {name: image_paths[name] for name in image_ids}
    return Benchmark("fashioniq", split, queries, ordered_paths, gallery_by_category, len(queries))


def load_split(data_root: str | Path, dataset: str, split: str, limit: int = 0,
               show_progress: bool = False) -> Benchmark:
    """Limit query count for debugging while preserving every candidate in each gallery."""
    if limit < 0:
        raise ValueError("limit must be non-negative (0 means all queries).")
    root = Path(data_root)
    if dataset == "cirr":
        result = _cirr(root / "cirr_dataset", split, show_progress)
    elif dataset == "fashioniq":
        result = _fashioniq(root / "fashionIQ_dataset", split, show_progress)
    else:
        raise ValueError(f"Unknown dataset {dataset!r}; use cirr or fashioniq.")
    if not result.queries or len({q.key for q in result.queries}) != len(result.queries):
        raise ValueError(f"Empty or duplicate query IDs in {dataset}/{split}.")
    if 0 < limit < len(result.queries):
        # Round robin keeps FashionIQ debug queries from being exclusive to the first category.
        per_category = [[q for q in result.queries if q.category == c] for c in result.galleries]
        ordered = (q for row in zip_longest(*per_category) for q in row if q is not None)
        result.queries = list(islice(ordered, limit))
    return result
