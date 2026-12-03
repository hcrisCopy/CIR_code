"""Fingerprint the package files used by an experiment or evaluation."""

from pathlib import Path

from runtime import digest_file, read_json


def package_sources(*names):
    directory = Path(__file__).parent
    return {f"sr_lka/{name}": digest_file(directory / name) for name in names}


def compatible_batch_manifest(config, manifest):
    """Resume a reviewed batch-InfoNCE trainer only when all other sources, options and inputs match."""
    from sr_lka.recovery import LEGACY_TRAINER, TRAINER_WITH_RECOVERY

    trainer = "sr_lka/train.py"
    trainer_with_pairs = "dabd57bc6a06b738a1deaea58363f38cd9d5d60b52438aab7b02c3d2102f7e1b"
    gallery_trainer = "975fecf9fb48bbfb6ac28456d57dd7f21a3783b9d42257eb873d991fbe62db29"
    if config["source"][trainer] != gallery_trainer or "retrieval_loss" in config or not manifest.is_file():
        return config
    saved = read_json(manifest)
    old = saved.get("source", {}).get(trainer)
    reviewed = {trainer_with_pairs}
    if "pair_weight" not in config:
        reviewed.add(TRAINER_WITH_RECOVERY)
        if "mining_policy" not in config:
            reviewed.add(LEGACY_TRAINER)
    if old in reviewed and saved == {**config, "source": {**config["source"], trainer: old}}:
        return saved
    return config
