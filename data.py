"""Read original benchmark files using the TIP 2026 COMBINER query and gallery definitions."""

import filecmp
import json
import os
import string
from dataclasses import dataclass
from itertools import islice, zip_longest
from pathlib import Path

from tqdm import tqdm


FASHION_CATEGORIES = ("dress", "shirt", "toptee")
PUNCTUATION_SPACES = str.maketrans(dict.fromkeys(string.punctuation, " "))


@dataclass(frozen=True)
class Query:
    key: str
    reference: str
    target: str | None
    caption: str
    category: str
    group: tuple[str, ...] = ()
    gt_targets: tuple[str, ...] = ()
    semantic_aspects: tuple[str, ...] = ()


@dataclass
class Benchmark:
    dataset: str
    split: str
    queries: list[Query]
    image_paths: dict[str, Path]
    galleries: dict[str, list[str]]
    total_queries: int
    # The old and new experiments can share image embeddings for the complete split.
    index_galleries: dict[str, list[str]] | None = None


def _json(path: Path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _dataset_directory(root: Path, prepared: str, legacy: str) -> Path:
    if not (root / prepared).exists() and (root / legacy).is_dir():
        return root / legacy
    return root / prepared


def _fashion_image_paths(root: Path, galleries: dict[str, list[str]]) -> dict[str, Path]:
    if root.name == "FashionIQ":
        paths = {}
        for category, names in galleries.items():
            for name in names:
                path = root / category / f"{name}.jpg"
                if not path.is_file():
                    raise FileNotFoundError(f"Missing FashionIQ image: {path}")
                # The HF archive stores one image per ASIN, including ASINs shared by categories.
                previous = paths.setdefault(name, path)
                if previous != path and not filecmp.cmp(previous, path, shallow=False):
                    raise ValueError(f"Conflicting copies of FashionIQ image {name}: {previous}, {path}")
        return paths

    # Previously prepared HF datasets keep all images in a single directory.
    ids = dict.fromkeys(name for names in galleries.values() for name in names)
    paths = {}
    image_dir = root / "images"
    for path in image_dir.iterdir():
        if path.suffix.lower() in {".png", ".jpg", ".jpeg"} and path.stem in ids:
            if path.stem in paths:
                raise ValueError(f"Multiple files for FashionIQ image {path.stem}: {paths[path.stem]}, {path}")
            paths[path.stem] = path
    missing = ids.keys() - paths.keys()
    if missing:
        raise FileNotFoundError(f"{len(missing)} FashionIQ images missing in {image_dir}, e.g. {min(missing)}")
    return {name: paths[name] for name in ids}


def _cirr(root: Path, split: str, show_progress: bool, combiner_text: bool) -> Benchmark:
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
        caption = row["caption"] if combiner_text else row["caption"].strip()
        queries.append(Query(key, reference, target, caption, "cirr", group))
    return Benchmark("cirr", split, queries, image_paths, {"cirr": list(files)}, len(queries))


def _fashioniq(root: Path, split: str, show_progress: bool, combiner_text: bool) -> Benchmark:
    if split not in {"train", "val"}:
        raise ValueError(f"Use FashionIQ train or val for labeled retrieval, received {split!r}.")
    gallery_by_category = {}
    index_galleries = {}
    queries = []
    for category in FASHION_CATEGORIES:
        gallery = _json(root / "image_splits" / f"split.{category}.{split}.json")
        category_ids = set(gallery)
        if len(category_ids) != len(gallery):
            raise ValueError(f"Duplicate gallery ID in FashionIQ {category}/{split}.")
        index_galleries[category] = gallery
        rows = _json(root / "captions" / f"cap.{category}.{split}.json")
        corrections = _json(root / "captions" / f"correction_dict_{category}.json") if combiner_text else None
        # datasets_openclip.FashionIQ.get_test_data visits source then target per query.
        used = {}
        for i, row in enumerate(tqdm(rows, desc=f"{category} {split} annotations", disable=not show_progress)):
            key = f"{category}/{i}"
            reference, target = row["candidate"], row["target"]
            if reference not in category_ids or target not in category_ids:
                raise ValueError(f"FashionIQ {split} pair {key} references an ID outside its category.")
            parts = row["captions"]
            if not isinstance(parts, list) or len(parts) != 2 or not all(isinstance(p, str) for p in parts):
                raise ValueError(f"Expected two caption strings in FashionIQ {split} pair {key}.")
            if corrections is not None:
                cleaned = []
                for part in parts:
                    words = part.lower().translate(PUNCTUATION_SPACES).split()
                    cleaned.append(" ".join(corrections.get(word, word) for word in words))
                caption = " and ".join(cleaned)
            else:
                cleaned = [part.strip(" \t\r\n.?,") for part in parts]
                caption = " and ".join(part for part in cleaned if part)
                if not caption:
                    raise ValueError(f"Both captions are empty in FashionIQ {split} pair {key}.")
            queries.append(Query(key, reference, target, caption, category))
            used[reference] = None
            used[target] = None
        gallery_by_category[category] = list(used) if split == "val" else gallery

    paths = _fashion_image_paths(root, index_galleries)
    return Benchmark("fashioniq", split, queries, paths, gallery_by_category, len(queries), index_galleries)


def _shoes(root: Path, split: str, show_progress: bool) -> Benchmark:
    """Load the official Guo et al. Shoes benchmark (10,000 train / 4,658 eval images)."""
    if split not in {"train", "val"}:
        raise ValueError(f"Unsupported Shoes split {split!r}; use train or val.")
    train_names = [line.strip() for line in (root / "train_im_names.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
    eval_names = [line.strip() for line in (root / "eval_im_names.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
    if not train_names or not eval_names:
        raise ValueError(f"Empty Shoes split name list under {root}.")
    if len(set(train_names)) != len(train_names) or len(set(eval_names)) != len(eval_names):
        raise ValueError(f"Duplicate image names in Shoes train/eval split files under {root}.")
    if set(train_names) & set(eval_names):
        raise ValueError(f"Train/eval image overlap detected in Shoes split files under {root}.")

    image_root = root / "images"
    if not image_root.is_dir():
        raise FileNotFoundError(f"Missing Shoes images directory: {image_root}")
    path_by_name = {}
    for path in image_root.rglob("*.jpg"):
        if path.name in path_by_name:
            raise ValueError(f"Duplicate Shoes image filename {path.name}: {path_by_name[path.name]} vs {path}")
        path_by_name[path.name] = path

    gallery = train_names if split == "train" else eval_names
    gallery_set = set(gallery)
    missing = sorted(gallery_set - path_by_name.keys())
    if missing:
        raise FileNotFoundError(f"{len(missing)} Shoes {split} images missing under {image_root}, e.g. {missing[:3]}")
    image_paths = {name: path_by_name[name] for name in gallery}

    train_set, eval_set = set(train_names), set(eval_names)
    rows = _json(root / "relative_captions_shoes.json")
    queries = []
    for i, row in enumerate(tqdm(rows, desc=f"Shoes {split} annotations", disable=not show_progress)):
        ref = row["ReferenceImageName"].strip()
        tgt = row["ImageName"].strip()
        in_train = (ref in train_set) and (tgt in train_set)
        in_eval = (ref in eval_set) and (tgt in eval_set)
        if not (in_train or in_eval):
            raise ValueError(f"Shoes triplet {i} ({ref} -> {tgt}) crosses splits or references unknown images.")
        if (split == "train" and not in_train) or (split == "val" and not in_eval):
            continue
        caption = row["RelativeCaption"].strip()
        if not caption:
            raise ValueError(f"Empty caption in Shoes {split} triplet {i}.")
        queries.append(Query(f"shoes/{i}", ref, tgt, caption, "shoes"))
    return Benchmark("shoes", split, queries, image_paths, {"shoes": gallery}, len(queries))


def _circo_image_dir(root: Path) -> Path:
    coco_root = root / "COCO2017_unlabeled"
    for candidate in (coco_root / "unlabeled2017", coco_root / "data"):
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(
        f"Missing CIRCO COCO2017_unlabeled image directory under {coco_root} "
        "(expected unlabeled2017/ or data/)."
    )


def _circo(root: Path, split: str, show_progress: bool) -> Benchmark:
    """Load official CIRCO (ICCV 2023) val/test queries over the shared 123,403 COCO gallery."""
    if split not in {"val", "test", "gallery"}:
        raise ValueError(f"Unsupported CIRCO split {split!r}; use val, test, or gallery.")
    img_dir = _circo_image_dir(root)
    info_path = root / "COCO2017_unlabeled" / "annotations" / "image_info_unlabeled2017.json"
    info = _json(info_path)
    present = {entry.name for entry in os.scandir(img_dir) if entry.is_file()}

    gallery = []
    image_paths = {}
    for item in info["images"]:
        img_id = str(int(item["id"]))
        fname = item["file_name"]
        if fname not in present:
            raise FileNotFoundError(f"Missing CIRCO gallery image: {img_dir / fname}")
        if img_id in image_paths:
            raise ValueError(f"Duplicate CIRCO image id {img_id} in {info_path}.")
        gallery.append(img_id)
        image_paths[img_id] = img_dir / fname

    if split == "gallery":
        return Benchmark("circo", "gallery", [], image_paths, {"circo": gallery}, 0)

    rows = _json(root / "annotations" / f"{split}.json")
    queries = []
    for row in tqdm(rows, desc=f"CIRCO {split} annotations", disable=not show_progress):
        key = str(int(row["id"]))
        ref = str(int(row["reference_img_id"]))
        if ref not in image_paths:
            raise ValueError(f"CIRCO {split} query {key} references unknown image id {ref}.")
        caption = row["relative_caption"].strip()
        if not caption:
            raise ValueError(f"Empty relative_caption in CIRCO {split} query {key}.")
        if split == "val":
            tgt = str(int(row["target_img_id"]))
            gts = tuple(str(int(x)) for x in row["gt_img_ids"])
            if not gts or tgt != gts[0] or any(x not in image_paths for x in gts):
                raise ValueError(f"CIRCO val query {key} has invalid target/gt_img_ids.")
            aspects = tuple(str(a) for a in row.get("semantic_aspects", ()))
            queries.append(Query(key, ref, tgt, caption, "circo", gt_targets=gts, semantic_aspects=aspects))
        else:
            queries.append(Query(key, ref, None, caption, "circo"))
    return Benchmark("circo", split, queries, image_paths, {"circo": gallery}, len(queries))


def load_split(data_root: str | Path, dataset: str, split: str, limit: int = 0,
               show_progress: bool = False, *, combiner_training: bool = False,
               combiner_text: bool | None = None) -> Benchmark:
    """Limit query count for debugging while preserving every candidate in each gallery."""
    if limit < 0:
        raise ValueError("limit must be non-negative (0 means all queries).")
    root = Path(data_root)
    # Explicit combiner_text overrides default (legacy callers keep val=True, train=combiner_training).
    use_combiner_text = (
        (split != "train" or combiner_training) if combiner_text is None else bool(combiner_text)
    )
    if dataset == "cirr":
        directory = _dataset_directory(root, "CIRR", "cirr_dataset")
        result = _cirr(directory, split, show_progress, use_combiner_text)
    elif dataset == "fashioniq":
        directory = _dataset_directory(root, "FashionIQ", "fashionIQ_dataset")
        result = _fashioniq(directory, split, show_progress, use_combiner_text)
    elif dataset == "shoes":
        directory = _dataset_directory(root, "shoes", "Shoes")
        result = _shoes(directory, split, show_progress)
    elif dataset == "circo":
        directory = _dataset_directory(root, "circo", "CIRCO")
        result = _circo(directory, split, show_progress)
    else:
        raise ValueError(f"Unknown dataset {dataset!r}; use cirr, fashioniq, shoes, or circo.")
    if split == "gallery":
        return result
    if not result.queries or len({q.key for q in result.queries}) != len(result.queries):
        raise ValueError(f"Empty or duplicate query IDs in {dataset}/{split}.")
    if 0 < limit < len(result.queries):
        # Round robin keeps FashionIQ debug queries from being exclusive to the first category.
        per_category = [[q for q in result.queries if q.category == c] for c in result.galleries]
        ordered = (q for row in zip_longest(*per_category) for q in row if q is not None)
        result.queries = list(islice(ordered, limit))
    return result
