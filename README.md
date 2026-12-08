# CIR_code

Frozen dual-vision Composed Image Retrieval (`CLIP-ViT-H-14` + `DINOv3-ViT-L/16`) with single-stage end-to-end training and dual-protocol evaluation on **FashionIQ** (15.5k standard & 8.6k COMBINER) and **CIRR** (`val` & `test1`).

## Directory Layout

- Root (`CIR_code/`): main pipeline (`extract.py`, `derive.py`, `method.py`, `datapool.py`, `train.py`, `evaluate.py`, `data.py`, `assets.py`, `backbone.py`, `metrics.py`, `runtime.py`, `spec.py`).
- `probes/`: lightweight diagnostics and unit tests (`probes/probe_geometry.py`, `probes/selftest.py`).
- `../CIR_data/assets/`: offline frozen backbone features (`global`, `value`, `raw`) and lightweight derived caches (`derived`).
- `../CIR_data/analysis/`: probe reports and diagnostic plots (separated from formal runs).
- `../CIR_data/runs/`: formal training checkpoints, loss curves, and evaluation metrics.

All commands below assume working directory `CIR_code/` and active conda environment `cir`.

## 1. Self-Test & Probe 1 (< 2 min)

```bash
python probes/selftest.py
python probes/probe_geometry.py --dataset fashioniq --split val --pool all
python probes/probe_geometry.py --dataset cirr --split val --pool all
```

## 2. Offline Assets & Derived Caches

Only run missing stages; every stage supports resume and `--clean`:

```bash
# Backbone value tokens (needed for train & CIRR test1 if not yet extracted)
python extract.py --dataset fashioniq --split train --stage value --batch-size 64
python extract.py --dataset cirr --split train --stage value --batch-size 64
python extract.py --dataset cirr --split test1 --stage value --batch-size 64

# Lightweight derived caches (seconds per split, zero ViT forward)
python derive.py --dataset fashioniq --what hub
python derive.py --dataset fashioniq --what coords --split train
python derive.py --dataset fashioniq --what coords --split val
python derive.py --dataset fashioniq --what modes --split train
python derive.py --dataset fashioniq --what modes --split val
python derive.py --dataset fashioniq --what neighbors

python derive.py --dataset cirr --what hub
python derive.py --dataset cirr --what coords --split train
python derive.py --dataset cirr --what coords --split val
python derive.py --dataset cirr --what coords --split test1
python derive.py --dataset cirr --what modes --split train
python derive.py --dataset cirr --what modes --split val
python derive.py --dataset cirr --what modes --split test1
```

## 3. Single-Stage End-to-End Training (`B0` -> `B4`)

Single GPU:

```bash
python train.py --dataset fashioniq --variant B4 --run fiq-b4 --epochs 10 --batch-size 128
python train.py --dataset cirr --variant B4 --run cirr-b4 --epochs 10 --batch-size 128
```

8-GPU DDP (identical arguments, per-GPU batch size):

```bash
python -m torch.distributed.run --standalone --nproc_per_node=8 -- train.py \
  --dataset fashioniq --variant B4 --run fiq-b4 --epochs 10 --batch-size 64
```

## 4. Evaluation (Dual-Protocol FashionIQ & CIRR)

```bash
# FashionIQ: evaluates BOTH standard (15.4k/15.5k) and combiner (8.6k) protocols in one pass
python evaluate.py --dataset fashioniq --split val --run fiq-b4 --tag b4 --protocol both

# CIRR val and official test1 submission
python evaluate.py --dataset cirr --split val --run cirr-b4 --tag b4
python evaluate.py --dataset cirr --split test1 --run cirr-b4 --tag b4
```
