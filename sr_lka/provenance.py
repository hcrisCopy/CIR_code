"""Fingerprint the package files used by an experiment or evaluation."""

from pathlib import Path

from runtime import digest_file


def package_sources(*names):
    directory = Path(__file__).parent
    return {f"sr_lka/{name}": digest_file(directory / name) for name in names}
