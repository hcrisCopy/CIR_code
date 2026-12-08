"""Shapes and resolutions shared by extraction, derivation, training and evaluation.

CLIP runs at its native 224 (ViT-H/14), DINOv3 at 336 for a finer part grid. Every consumer
reads these numbers instead of hard-coding them, and every stage asserts the real token /
image counts against them, so a wrong checkpoint resolution fails loudly.
"""

CLIP_RESOLUTION = 224
CLIP_GRID = 16                 # 224 / 14
CLIP_TOKENS = CLIP_GRID ** 2   # 256
# Joint embedding width of the CLIP checkpoint: ViT-H/14 projects to 1024, ViT-L/14 to 768.
# Switching backbones means changing this one number and re-extracting every stage.
CLIP_DIM = 1024

DINO_RESOLUTION = 336
DINO_GRID = 21                 # 336 / 16
DINO_TOKENS = DINO_GRID ** 2   # 441
MID_DEPTH = 18                 # 0.75 * 24 layers


# ---------------------------------------------------------------- innovation 2 (global layer)
# Rank of the shared CLIP <-> DINOv3 spectral basis (derive.py --what hub).
HUB_RANK = 256
# Ridge of the regularised whitening, relative to the mean eigenvalue (derive.py --what hub).
HUB_EPS = 1e-2


# ----------------------------------------------------------------- innovation 3 (local layer)
# Every image is summarised by its top-k local orthogonal directions (derive.py --what modes).
LOCAL_MODES = 12
# M slots of the positive / negative local attribute queries.
LOCAL_SLOTS = 4


# ------------------------------------------------------------------------------- the method
# Hidden width of the zero-initialised cross-space SwiGLU gate (innovation 1 + shadow of 3).
GATE_HIDDEN = 512
# Residual scale alpha at step 0: the gate output is exactly zero anyway (W_out zero-init), so
# this only sets the size of the very first gradient step away from pure CLIP-H.
GATE_ALPHA = 0.1
# Rank of the LoRA adapter on the CLIP text tower.
TEXT_LORA_RANK = 16
TEXT_LORA_ALPHA = 32

# Batch and candidate-pool bookkeeping shared by train.py and evaluate.py.
POOL_PER_QUERY = 32            # online hard-negative rerank pool (always contains target + ref)
