"""Exercise prepare.py against temporary HF-style ZIP and TAR downloads."""

import base64
import io
import json
import struct
import subprocess
import sys
import tarfile
import tempfile
import unittest
import zipfile
import zlib
from pathlib import Path

from data import load_split


# A 2-by-2 JPEG, saved with quality 63 to detect accidental re-encoding.
JPEG = base64.b64decode(
    "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAwICQoJBwwKCgoNDQwOEh4TEhAQEiQaGxUe"
    "KyYtLComKSkvNUQ6LzJAMykpO1E8QEZJTE1MLjlUWlNKWURLTEn/2wBDAQ0NDRIQEiMTEy"
    "NJMSkxSUlJSUlJSUlJSUlJSUlJSUlJSUlJSUlJSUlJSUlJSUlJSUlJSUlJSUlJSUlJSUlJ"
    "SUn/wAARCAACAAIDASIAAhEBAxEB/8QAFQABAQAAAAAAAAAAAAAAAAAAAAX/xAAUEAEAAAAAAAAA"
    "AAAAAAAAAAAA/8QAFAEBAAAAAAAAAAAAAAAAAAAABv/EABQRAQAAAAAAAAAAAAAAAAAAAAD/2gAM"
    "AwEAAhEDEQA/AI4BsNP/2Q=="
)


def sample_png():
    def chunk(kind, data):
        checksum = zlib.crc32(kind + data)
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", checksum)

    header = struct.pack(">IIBBBBB", 2, 2, 8, 2, 0, 0, 0)
    pixels = (b"\0" + b"\x33\x66\x99" * 2) * 2
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
            + chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b""))


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


class PrepareTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "datasets"
        source = self.root / "cir_dataset"
        self.fashion = source / "fashionIQ_dataset"
        self.cirr = source / "cirr_dataset"
        self.png = sample_png()

        self.asins = []
        for number, split in enumerate(("train", "val", "test")):
            pair = [f"B{number:09d}", f"C{number:09d}"]
            self.asins.extend(pair)
            query = {"candidate": pair[0], "captions": ["more blue", "shorter"]}
            if split != "test":
                query["target"] = pair[1]
            for category in ("dress", "shirt", "toptee"):
                write_json(self.fashion / "image_splits" / f"split.{category}.{split}.json", pair)
                write_json(self.fashion / "captions" / f"cap.{category}.{split}.json", [query])
        self.zip_path = self.fashion / "images.zip"
        self.write_zip(self.asins)

        self.tar_path = self.cirr / "images.tar.gz"
        self.cirr.mkdir(parents=True)
        with tarfile.open(self.tar_path, "w:gz") as archive:
            for split, folder in (("train", "train/0"), ("val", "dev"), ("test1", "test1")):
                prefix = folder.split("/")[0]
                names = [f"{prefix}-0-0-img0", f"{prefix}-0-0-img1"]
                paths = {name: f"./{folder}/{name}.png" for name in names}
                annotation = {"pairid": 1, "reference": names[0], "caption": "more blue",
                              "img_set": {"members": names}}
                if split != "test1":
                    annotation["target_hard"] = names[1]
                metadata = self.cirr / "cirr"
                write_json(metadata / "image_splits" / f"split.rc2.{split}.json", paths)
                write_json(metadata / "captions" / f"cap.rc2.{split}.json", [annotation])
                for path in paths.values():
                    info = tarfile.TarInfo(path)
                    info.size = len(self.png)
                    archive.addfile(info, io.BytesIO(self.png))

    def write_zip(self, asins):
        with zipfile.ZipFile(self.zip_path, "w") as archive:
            for asin in asins:
                # The HF ZIP uses a .png suffix even for JPEG-encoded members.
                payload = JPEG if asin == self.asins[0] else self.png
                archive.writestr(f"images/{asin}.png", payload)

    def prepare(self, dataset, *, success=True):
        result = subprocess.run(
            [sys.executable, "prepare.py", "--dataset", dataset, "--data-root", str(self.root)],
            cwd=Path(__file__).resolve().parent, capture_output=True,
            encoding="utf-8", errors="replace", timeout=60,
        )
        self.assertEqual(result.returncode == 0, success, msg=result.stdout + result.stderr)

    def test_both_datasets_and_restart_after_archive_cleanup(self):
        # Simulate interruption after one image had already reached its destination.
        existing = self.root / "CIRR/train/0/train-0-0-img0.png"
        existing.parent.mkdir(parents=True)
        existing.write_bytes(self.png)
        category_root = self.root / "FashionIQ"
        split_path = Path("image_splits/split.dress.val.json")
        split_data = json.loads((self.fashion / split_path).read_bytes())
        existing_split = category_root / split_path
        existing_split.parent.mkdir(parents=True)
        existing_split.write_text(json.dumps(split_data, indent=2), encoding="utf-8")
        split_before = existing_split.read_bytes()

        self.prepare("both")
        self.assertFalse(self.tar_path.exists())
        self.assertFalse(self.zip_path.exists())
        self.assertTrue((self.root / "CIRR/cirr/captions/cap.rc2.val.json").is_file())
        self.assertTrue((self.root / "CIRR/cirr/image_splits/split.rc2.train.json").is_file())
        self.assertEqual((self.root / "CIRR/test1/test1-0-0-img1.png").read_bytes(), self.png)
        self.assertEqual(existing_split.read_bytes(), split_before)
        self.assertFalse((self.fashion / split_path).exists())
        self.assertFalse((self.cirr / "cirr/captions/cap.rc2.val.json").exists())
        for category in ("dress", "shirt", "toptee"):
            self.assertTrue((category_root / "captions" / f"cap.{category}.val.json").is_file())
            self.assertTrue((category_root / "image_splits" / f"split.{category}.train.json").is_file())
            images = list((category_root / category).glob("*.jpg"))
            self.assertEqual({p.stem for p in images}, set(self.asins))
            for image in images:
                self.assertEqual(image.read_bytes()[:2], b"\xff\xd8", msg=str(image))
            self.assertEqual((category_root / category / f"{self.asins[0]}.jpg").read_bytes(), JPEG)
            write_json(category_root / "captions" / f"correction_dict_{category}.json", {})

        fashion_split = load_split(self.root, "fashioniq", "val")
        self.assertEqual(set(fashion_split.image_paths), set(split_data))
        self.assertEqual({q.category for q in fashion_split.queries}, {"dress", "shirt", "toptee"})
        self.assertEqual(fashion_split.galleries, dict.fromkeys(("dress", "shirt", "toptee"), split_data))
        cirr_split = load_split(self.root, "cirr", "val")
        self.assertEqual(cirr_split.image_paths["dev-0-0-img1"], self.root / "CIRR/dev/dev-0-0-img1.png")
        self.assertEqual(cirr_split.queries[0].target, "dev-0-0-img1")

        self.prepare("both")
        existing.write_bytes(self.png + b"changed after archive deletion")
        self.prepare("cirr", success=False)

    def test_missing_zip_member_retains_both_archives_and_can_resume(self):
        self.write_zip(self.asins[:-1])
        self.prepare("both", success=False)
        self.assertTrue(self.zip_path.is_file())
        self.assertTrue(self.tar_path.is_file())
        self.write_zip(self.asins)
        self.prepare("both")
        self.assertFalse(self.zip_path.exists())
        self.assertFalse(self.tar_path.exists())

    def test_conflicting_destination_retains_archive_and_existing_file(self):
        conflict = self.root / "CIRR/dev/dev-0-0-img0.png"
        conflict.parent.mkdir(parents=True)
        conflict.write_bytes(b"existing, different image")
        self.prepare("cirr", success=False)
        self.assertEqual(conflict.read_bytes(), b"existing, different image")
        self.assertTrue(self.tar_path.is_file())


if __name__ == "__main__":
    unittest.main()
