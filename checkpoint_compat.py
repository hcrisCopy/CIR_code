"""Identify equivalent four-projection code revisions in existing experiment manifests."""

from runtime import read_json


ATTENTION_ADAPTER_REVISIONS = (
    "9b0be52133e28141de026d1029ef4ab62dd74a81cc990a600b6f11fb5f13854a",
    "35938a26fbc2d0d4d72406c93dafffe56d74de0c8584070eb994a4fc757e629c",
)


def compatible_training_config(current, manifest):
    if current.get("lora_targets") == "all-linear":
        return current
    # Only these two reviewed revisions preserve the old attention/optimizer parameter order.
    # A later training or model edit must pass the normal stage identity check.
    compatible = {
        "train.py": ("8eec348ac784bb6974f56e78c22d1148204fe7f6ee9189830f4fe8f74dcdd46a",
                     "44bebfb69b10d5811c3c4f14b066919f2b2cbcac8ef62238bdae0db2f4a24585"),
        "plain_lora.py": ATTENTION_ADAPTER_REVISIONS,
    }
    legacy = current.copy()
    legacy.pop("lora_targets", None)
    source = current["source"].copy()
    for name, (old_hash, new_hash) in compatible.items():
        if name in source:
            if source[name] != new_hash:
                return current
            source[name] = old_hash
    legacy["source"] = source
    return legacy if read_json(manifest) == legacy else current
