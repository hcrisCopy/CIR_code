"""Shapes and resolutions shared by extraction, training and evaluation.

CLIP runs at its native 224 (ViT-H/14), DINOv3 at 336 for the finer part grid. Every
consumer reads these numbers instead of hard-coding them, and extraction asserts the real
token counts against them, so a wrong checkpoint resolution fails loudly.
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
MID_DEPTH = 18                 # 0.75 * 24 layers, see README section 3

PARTS = 8
MIN_PART = 4                   # smallest part, in patches
