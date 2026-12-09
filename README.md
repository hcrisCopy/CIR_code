# CIR_code (V2)

Frozen dual-vision Composed Image Retrieval (**CLIP-ViT-H-14** + **DINOv3-ViT-L/16**) addressing the dual representation collapse (*intra-modal spatial collapse* + *inter-modal linguistic-anchor collapse*) in CIR via symmetric multi-grain prototype composition, dual-space relational KL distillation, and geometry-preserving DINOv3 complementary subspaces.

All commands below assume working directory `CIR_code/` and active conda environment `cir`.

## Directory Layout

- `CIR_code/`: main pipeline (`model_v21.py`, `model_v2.py`, `data_v2.py`, `train_v2.py`, `eval_v2.py`) plus shared data/asset/metric base (`extract.py`, `derive.py`, `data.py`, `assets.py`, `backbone.py`, `metrics.py`, `runtime.py`, `spec.py`).
- `CIR_code/probes/`: unit tests and diagnostic probes (`probes/selftest_v21.py`, `probes/selftest_v2.py`, `probes/probe_geometry.py`, `probes/probe_keep_edit.py`, `probes/probe_pperp_rerank.py`).
- `../CIR_data/assets/`: offline frozen features (`global`, `raw`, `value`, `derived`).
- `../CIR_data/analysis/`: probe outputs (strictly separated from formal runs).
- `../CIR_data/runs_v2/`: formal V2 checkpoints (`best.pt`, `last.pt`), `history.json`, `curves.png`, and eval metrics.

## 1. Environment Setup

```bash
conda create -n cir python=3.11 -y
conda activate cir
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

## 2. Pretrained Checkpoints & Offline Assets

Download pretrained backbones directly into `../CIR_data/pretrained/` (run from `CIR_code/`):

```bash
hf download laion/CLIP-ViT-H-14-laion2B-s32B-b79K \
  --include "config.json" "model.safetensors" "preprocessor_config.json" \
            "tokenizer_config.json" "tokenizer.json" "vocab.json" \
            "merges.txt" "special_tokens_map.json" \
  --local-dir ../CIR_data/pretrained/CLIP-ViT-H-14-laion2B-s32B-b79K

hf download facebook/dinov3-vitl16-pretrain-lvd1689m \
  --local-dir ../CIR_data/pretrained/dinov3-vitl16-pretrain-lvd1689m
```

If offline assets under `../CIR_data/assets/` are not yet extracted (all stages support resume and `--clean`):

```bash
# Outputs: ../CIR_data/assets/<dataset>/{global,raw,value}/<split>/
python extract.py --dataset fashioniq --split train --stage global --batch-size 64
python extract.py --dataset fashioniq --split val   --stage global --batch-size 64
python extract.py --dataset fashioniq --split train --stage raw    --batch-size 32
python extract.py --dataset fashioniq --split val   --stage raw    --batch-size 32
python extract.py --dataset fashioniq --split train --stage value  --batch-size 64
python extract.py --dataset fashioniq --split val   --stage value  --batch-size 64

# Derived static cross-covariance hub & local modes -> ../CIR_data/assets/<dataset>/derived/
python derive.py --dataset fashioniq --what hub
python derive.py --dataset fashioniq --what coords --split train
python derive.py --dataset fashioniq --what coords --split val
python derive.py --dataset fashioniq --what modes  --split train
python derive.py --dataset fashioniq --what modes  --split val
```

(Replace `--dataset fashioniq` with `--dataset cirr` and include `--split test1` for CIRR.)

## 3. Unit Test & Probes (< 5 min)

```bash
python probes/selftest_v21.py
python probes/probe_geometry.py --dataset fashioniq --split val --pool all
python probes/probe_keep_edit.py --dataset cirr
python probes/probe_pperp_rerank.py --dataset fashioniq --run fiq-v2-base-reg
```

Outputs: `../CIR_data/analysis/probe_geometry/`, `../CIR_data/analysis/probe_keep_edit/`, and `../CIR_data/analysis/probe_pperp_rerank/`.

## 4. Formal Training (V2.1, Single GPU & 8-GPU DDP)

Four clean ablation variants via `--variant`:
- `v21_base`: V2.0-anchored symmetric multi-grain prototypes + zero-init Text-Guided 256-Patch CrossAttn residual + decoupled Query skip (`[0.0, 0.8]`) + ConText-CIR bidirectional `[targets|refs]` InfoNCE + calm `logit_scale` (`init=14, clamp 20`) + CLIP `L_klp` (100% frozen CLIP-ViT-H).
- `v21_dino_comp`: `v21_base` + decoupled DINOv3 visual-preservation space (`ComplementDinoSpaceHead`, zero CLIP drift, trained with auxiliary `L_dino`).
- `v21_dual_kl`: `v21_dino_comp` + dual-space (`CLIP + DINOv3`) soft relational teacher `L_klp`.
- `v21_ours`: `v21_dual_kl` + bug-fixed static Hub `P_perp` preservation scorer (candidate targets only).

Outputs: `../CIR_data/runs_v2/<dataset>/<run>/train/{best.pt, last.pt, history.json, curves.png}`.  
Pass `--limit 256 --val-limit 256 --epochs 2 --batch-size 32` for quick debug; omit `--clean` to resume from `last.pt`.

### Single GPU

```bash
# FashionIQ (step 1: V2.1 base; step 2: full V2.1 ours)
python train_v2.py --dataset fashioniq --variant v21_base --run fiq-v21-base \
  --epochs 10 --batch-size 128 --text-lr 3e-6 --head-lr 1e-4 --weight-decay 5e-2 \
  --dropout 0.5 --patch-drop 0.4 --feat-noise 0.25 --label-smoothing 0.05 \
  --ref-margin 0.0 --hard-cluster-size 0 --kl-weight 1.0 --wrf-rho 0.03 \
  --warmup-epochs 1 --limit 0 --val-limit 0

python train_v2.py --dataset fashioniq --variant v21_ours --run fiq-v21-ours \
  --epochs 10 --batch-size 128 --text-lr 3e-6 --head-lr 1e-4 --weight-decay 5e-2 \
  --dropout 0.5 --patch-drop 0.4 --feat-noise 0.25 --label-smoothing 0.05 \
  --ref-margin 0.0 --hard-cluster-size 0 --kl-weight 1.0 --dino-kl-weight 0.35 \
  --dino-alpha-max 0.25 --dino-aux-weight 0.3 --hub-gamma-max 0.18 --wrf-rho 0.03 \
  --warmup-epochs 1 --limit 0 --val-limit 0

# CIRR (identical algorithm & hyperparameters)
python train_v2.py --dataset cirr --variant v21_base --run cirr-v21-base \
  --epochs 10 --batch-size 128 --text-lr 3e-6 --head-lr 1e-4 --weight-decay 5e-2 \
  --dropout 0.5 --patch-drop 0.4 --feat-noise 0.25 --label-smoothing 0.05 \
  --ref-margin 0.0 --hard-cluster-size 0 --kl-weight 1.0 --wrf-rho 0.03 \
  --warmup-epochs 1 --limit 0 --val-limit 0

python train_v2.py --dataset cirr --variant v21_ours --run cirr-v21-ours \
  --epochs 10 --batch-size 128 --text-lr 3e-6 --head-lr 1e-4 --weight-decay 5e-2 \
  --dropout 0.5 --patch-drop 0.4 --feat-noise 0.25 --label-smoothing 0.05 \
  --ref-margin 0.0 --hard-cluster-size 0 --kl-weight 1.0 --dino-kl-weight 0.35 \
  --dino-alpha-max 0.25 --dino-aux-weight 0.3 --hub-gamma-max 0.18 --wrf-rho 0.03 \
  --warmup-epochs 1 --limit 0 --val-limit 0
```

### Online Top-K Vision Adaptation (Recommended for SOTA — 75% ViT-H Frozen + 100% Frozen DINOv3)

Unfreezes top-8 ViT-H blocks (`--unfreeze-vision-layers 8`, or `32 --grad-checkpoint` for full fine-tuning) with online `RandomResizedCrop` augmentation while keeping 336px DINOv3 100% frozen offline:

```bash
# FashionIQ (online top-8 ViT-H + 100% frozen DINOv3 decoupled dual-space)
python train_v2.py --dataset fashioniq --variant v21_ours --run fiq-v21-top8-ours-clean \
  --online-vision --unfreeze-vision-layers 8 --epochs 8 --batch-size 64 \
  --vision-lr 1e-5 --text-lr 5e-6 --head-lr 1e-4 --weight-decay 2e-2 \
  --dropout 0.3 --patch-drop 0.15 --feat-noise 0.0 --label-smoothing 0.05 \
  --ref-margin 0.0 --hard-cluster-size 0 --kl-weight 0.5 --dino-kl-weight 0.35 \
  --dino-alpha-max 0.12 --dino-aux-weight 0.3 --hub-gamma-max 0.15 --wrf-rho 0.0 \
  --warmup-epochs 1 --num-workers 8 --limit 0 --val-limit 0

# CIRR (identical algorithm & hyperparameters)
python train_v2.py --dataset cirr --variant v21_ours --run cirr-v21-top8-ours-clean \
  --online-vision --unfreeze-vision-layers 8 --epochs 8 --batch-size 64 \
  --vision-lr 1e-5 --text-lr 5e-6 --head-lr 1e-4 --weight-decay 2e-2 \
  --dropout 0.3 --patch-drop 0.15 --feat-noise 0.0 --label-smoothing 0.05 \
  --ref-margin 0.0 --hard-cluster-size 0 --kl-weight 0.5 --dino-kl-weight 0.35 \
  --dino-alpha-max 0.12 --dino-aux-weight 0.3 --hub-gamma-max 0.15 --wrf-rho 0.0 \
  --warmup-epochs 1 --num-workers 8 --limit 0 --val-limit 0
```

### Single-Node 8-GPU DDP (identical logic; change `8` to `1` for 1-GPU debug)

```bash
python -m torch.distributed.run --standalone --nproc_per_node=8 -- train_v2.py \
  --dataset fashioniq --variant v21_ours --run fiq-v21-ours \
  --epochs 10 --batch-size 64 --text-lr 3e-6 --head-lr 1e-4 --weight-decay 5e-2 \
  --dropout 0.5 --patch-drop 0.4 --feat-noise 0.25 --label-smoothing 0.05 \
  --ref-margin 0.0 --hard-cluster-size 0 --kl-weight 1.0 --dino-kl-weight 0.35 \
  --dino-alpha-max 0.25 --dino-aux-weight 0.3 --hub-gamma-max 0.18 --wrf-rho 0.03 \
  --warmup-epochs 1 --limit 0 --val-limit 0
```

## 5. Formal Evaluation

Evaluates `best.pt` by default (outputs: `../CIR_data/runs_v2/<dataset>/<run>/eval/<tag>/<split>/all/`):

```bash
# FashionIQ (both 15.4k standard and 8.6k combiner protocols in one pass)
python eval_v2.py --dataset fashioniq --split val --run fiq-v21-ours --tag best --protocol both --limit 0

# CIRR val and official test1 submission (recall.json + recall_subset.json)
python eval_v2.py --dataset cirr --split val   --run cirr-v21-ours --tag best --limit 0
python eval_v2.py --dataset cirr --split test1 --run cirr-v21-ours --tag best --limit 0
```
