"""Shared CLIP-ViT-H/14 geometry constants for extraction, training, and evaluation.

Every consumer reads these values instead of hard-coding shapes, and every stage asserts
real token counts and embedding dimensions loudly on mismatch.
"""

CLIP_RESOLUTION = 224
CLIP_GRID = 16                 # 224 / 14
CLIP_TOKENS = CLIP_GRID ** 2   # 256 spatial patch tokens
CLIP_DIM = 1024                # Joint projection width of CLIP-ViT-H/14
