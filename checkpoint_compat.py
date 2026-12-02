"""Recognize reviewed LoRA training revisions in existing experiment manifests."""

from runtime import read_json


ATTENTION_ADAPTER_REVISIONS = (
    "9b0be52133e28141de026d1029ef4ab62dd74a81cc990a600b6f11fb5f13854a",
    "35938a26fbc2d0d4d72406c93dafffe56d74de0c8584070eb994a4fc757e629c",
)
TRAIN_BEFORE_DISPATCH = "44bebfb69b10d5811c3c4f14b066919f2b2cbcac8ef62238bdae0db2f4a24585"
LORA_TRAIN_REVISIONS = {
    TRAIN_BEFORE_DISPATCH,
    "178d94c577ea041e2dd393bf0a0e92cc4e4e02cfba0b117a2dffa61d2edc85f8",
    "e4f49d8b39f482bbb0c82d38ceae4af2807e0a87b43adf4a2a9eeaab390e8961",
}


def compatible_training_config(current, manifest):
    saved = read_json(manifest)
    source = current["source"].copy()
    if source["train.py"] in LORA_TRAIN_REVISIONS:
        # Only the non-LoRA dispatch changed among these reviewed trainer revisions.
        previous = saved.get("source", {}).get("train.py")
        if previous in LORA_TRAIN_REVISIONS and saved == {**current, "source": {**source, "train.py": previous}}:
            return saved
        source["train.py"] = TRAIN_BEFORE_DISPATCH
    if current.get("lora_targets") == "all-linear":
        return current
    # Older attention-only checkpoints predate the explicit projection selector.
    compatible = {
        "train.py": ("8eec348ac784bb6974f56e78c22d1148204fe7f6ee9189830f4fe8f74dcdd46a",
                     TRAIN_BEFORE_DISPATCH),
        "plain_lora.py": ATTENTION_ADAPTER_REVISIONS,
    }
    legacy = current.copy()
    legacy.pop("lora_targets", None)
    for name, (old_hash, new_hash) in compatible.items():
        if name in source:
            if source[name] != new_hash:
                return current
            source[name] = old_hash
    legacy["source"] = source
    return saved if saved == legacy else current
