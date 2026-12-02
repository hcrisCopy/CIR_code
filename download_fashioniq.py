"""Download the FashionIQ URL release into the original COMBINER image layout."""

import argparse
import csv
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import local

import requests
from PIL import Image
from tqdm import tqdm


# Source: https://github.com/hongwang600/fashion-iq-metadata/tree/master/image_url
REVISION = "3bb39d7d9a024d92f1b0fd0929b38d73dff24a0a"
METADATA = f"https://raw.githubusercontent.com/hongwang600/fashion-iq-metadata/{REVISION}/image_url"
CATEGORY_COUNTS = {"dress": 19087, "shirt": 31728, "toptee": 26868}
# The publisher supplies these files directly in image_url/broken_links/.
PUBLISHED_REPAIRS = {
    "B008583YKC", "B009H3SDPK", "B00A885VUI", "B00AKQBDKU", "B00AZGHX7M",
    "B00AZJJE1C", "B00AZJJER6", "B00AZJJGDS", "B00AZJJYBM", "B00BTDROGU",
    "B00BTDS338", "B00C621JPK", "B00CM2RZ3E",
}
LOCAL = local()


def fetch(url, timeout, retries):
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
    for attempt in range(retries + 1):
        try:
            with LOCAL.session.get(url, timeout=timeout) as response:
                response.raise_for_status()
                return response.content
        except requests.HTTPError as error:
            status = error.response.status_code
            if status not in (408, 429) and status < 500:
                raise
            if attempt == retries:
                raise
        except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError):
            if attempt == retries:
                raise
        time.sleep(min(2 ** attempt, 10))


def load_urls(category, timeout, retries):
    text = fetch(f"{METADATA}/asin2url.{category}.txt", timeout, retries).decode("utf-8")
    urls = {}
    for number, line in enumerate(text.splitlines(), 1):
        asin, url = line.split()
        if not re.fullmatch(r"[A-Za-z0-9]+", asin) or asin in urls:
            raise ValueError(f"{category}, line {number}: invalid or duplicate ASIN {asin!r}")
        if asin in PUBLISHED_REPAIRS:
            url = f"{METADATA}/broken_links/{asin}.jpg"
        else:
            # Preserve the released host, path, percent escapes and image size suffix.
            url = url.replace("http://", "https://", 1)
        urls[asin] = url
    if len(urls) != CATEGORY_COUNTS[category]:
        raise ValueError(f"{category}: expected {CATEGORY_COUNTS[category]} URLs, got {len(urls)}")
    return list(urls.items())


def check_image(source):
    with Image.open(source) as image:
        image.load()
        if min(image.size) <= 1:
            raise ValueError(f"Placeholder image: {image.size}")


def download_image(directory, asin, url, args):
    target = directory / f"{asin}.jpg"
    if target.is_file() and not args.refresh:
        with target.open("rb") as existing:
            try:
                check_image(existing)
                return "existing", ""
            except (OSError, ValueError):
                pass  # Replace a damaged image only after its new copy has been validated.
    try:
        data = fetch(url, args.timeout, args.retries)
        check_image(BytesIO(data))
    except (requests.RequestException, OSError, ValueError) as error:
        return "failed", str(error)

    # Keep the original bytes. Readers only see complete files, even after interruption.
    output = NamedTemporaryFile(dir=directory, suffix=".part", delete=False)
    temporary = Path(output.name)
    try:
        with output:
            output.write(data)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return "downloaded", ""


def download_category(pool, category, items, args, report):
    directory = args.output_dir / "resized_image" / category
    directory.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    writer = csv.writer(report)
    # Bound queued work so Ctrl+C does not wait for the entire dataset.
    batch_size = args.workers * 4
    with tqdm(total=len(items), desc=category, unit="img") as progress:
        for start in range(0, len(items), batch_size):
            pending = {
                pool.submit(download_image, directory, asin, url, args): (asin, url)
                for asin, url in items[start:start + batch_size]
            }
            for future in as_completed(pending):
                status, reason = future.result()
                counts[status] += 1
                if status == "failed":
                    asin, url = pending[future]
                    writer.writerow([category, asin, url, reason])
                    report.flush()
                progress.set_postfix(failed=counts["failed"], refresh=False)
                progress.update()
    print(f"{category}: {counts['downloaded']} downloaded, {counts['existing']} existing, "
          f"{counts['failed']} failed / {len(items)}")
    return counts["failed"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True, help="FashionIQ dataset root")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--timeout", type=int, default=20, help="HTTP timeout in seconds")
    parser.add_argument("--retries", type=int, default=2, help="Retries after a transient failure")
    parser.add_argument("--limit-per-category", type=int, default=0, help="0 downloads all images")
    parser.add_argument("--refresh", action="store_true", help="Re-download validated images too")
    args = parser.parse_args()
    if min(args.workers, args.timeout) < 1 or min(args.retries, args.limit_per_category) < 0:
        parser.error("workers and timeout must be positive; retries and limit must be nonnegative")

    print("Reading the three FashionIQ URL lists...", flush=True)
    manifests = {}
    for category in CATEGORY_COUNTS:
        items = load_urls(category, args.timeout, args.retries)
        manifests[category] = items[:args.limit_per_category] if args.limit_per_category else items
    print(f"Destination: {args.output_dir.resolve() / 'resized_image'}", flush=True)
    print(" | ".join(f"{name}: {len(items):,}" for name, items in manifests.items()), flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_sample_{args.limit_per_category}" if args.limit_per_category else ""
    report_path = args.output_dir / f"download_failures{suffix}.csv"
    failures = 0
    with report_path.open("w", encoding="utf-8-sig", newline="") as report:
        csv.writer(report).writerow(["category", "asin", "url", "error"])
        pool = ThreadPoolExecutor(max_workers=args.workers)
        try:
            for category, items in manifests.items():
                failures += download_category(pool, category, items, args, report)
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
    if failures:
        print(f"{failures} failed. See {report_path}. Re-run the same command to retry.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
