"""Explicit batch/token budget guard.

CIRR and FashionIQ differ by more than an order of magnitude in image size, so a batch size that is
comfortable on one dataset overflows the card on the other. The numbers below come from measured runs
on a 32 GB card: 16 images x 150 tokens used about 12 GB, and 16 images x 1024 tokens overflowed.

The guard errors out with the batch size that would fit. It never silently reduces anything: a silent
change would make two runs incomparable and nobody would notice.
"""

import statistics

TOKEN_BUDGET = 6000


def image_token_count(size, max_pixels):
    """Approximate vision-token count after Qwen's smart resize (patch 16, merge 2)."""
    width, height = size
    area = min(width * height, max_pixels)
    return max(1, int(round(area / (32 * 32))))


def check_budget(bench, names, batch, max_pixels, label):
    """Refuse a batch that cannot fit, and say which batch would."""
    sample = list(names)
    if len(sample) > 200:
        step = max(1, len(sample) // 200)
        sample = sample[::step]
    counts = []
    from PIL import Image
    for name in sample:
        with Image.open(bench.image_paths[name]) as image:
            counts.append(image_token_count(image.size, max_pixels))
    mean = statistics.fmean(counts)
    worst = max(counts)
    # Padding makes a batch cost its longest row, not its average, so the check uses the peak.
    units = batch * worst
    print(f"[budget] {label}: tokens per image mean={mean:.0f} max={worst}; "
          f"batch {batch} -> {units:.0f} token-units", flush=True)
    if units > TOKEN_BUDGET:
        suggestion = max(2, int(TOKEN_BUDGET // worst))
        raise ValueError(f"batch {batch} needs {units:.0f} token-units on {label} but the card "
                         f"handles about {TOKEN_BUDGET}; use --batch {suggestion} or lower "
                         f"--max-pixels (padding makes the longest row set the cost)")
