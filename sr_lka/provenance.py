"""Fingerprint the package files used by an experiment or evaluation."""

from pathlib import Path

from runtime import digest_file, read_json


def package_sources(*names):
    directory = Path(__file__).parent
    return {f"sr_lka/{name}": digest_file(directory / name) for name in names}


def compatible_unpaired_manifest(config, manifest):
    """Resume a reviewed pre-pair revision only with identical settings, other sources and inputs."""
    from sr_lka.recovery import LEGACY_TRAINER, TRAINER_WITH_RECOVERY

    trainer = "sr_lka/train.py"
    trainer_with_pairs = "dabd57bc6a06b738a1deaea58363f38cd9d5d60b52438aab7b02c3d2102f7e1b"
    if config["source"][trainer] != trainer_with_pairs or "pair_weight" in config or not manifest.is_file():
        return config
    saved = read_json(manifest)
    old = saved.get("source", {}).get(trainer)
    reviewed = (TRAINER_WITH_RECOVERY,) if "mining_policy" in config else (LEGACY_TRAINER, TRAINER_WITH_RECOVERY)
    if old in reviewed and saved == {**config, "source": {**config["source"], trainer: old}}:
        return saved
    return config
