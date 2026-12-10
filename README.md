# CIR_code (V2.2)

解耦双空间正交组合图像检索（**CLIP-ViT-H-14** + **DINOv3-ViT-L/16 @ 336px**）：
- **空间 1（CLIP 局部编辑空间）**：CLIP 视觉编码器仅解冻顶层 16/32 层（50%）+ 文本编码器全量微调，单次前向在线抽取末层全局特征、256 格 FFN 后空间特征与 256 格末层 Attention Value 特征，文本交叉注意力直读修改区域。
- **空间 2（冻结 DINOv3 连续谱正交保留空间）**：DINOv3 全程 100% 冻结，离线仅缓存末层 `[CLS]`（1024d）与训练集 SVD 正交投影矩阵，在打分层零漂移叠加纯非语言视觉残差并经难边界 Top-K 文本门控自适应加权。
- **双空间拓扑软关系蒸馏**：训练期联合 CLIP 多原型与冻结 DINOv3 目标相似度做 KL 蒸馏，推理期完全移除、零延迟开销。
- **严格统一**：FashionIQ 与 CIRR 使用 100% 相同代码与超参，零外部训练数据。

以下所有命令默认在 `CIR_code/` 目录下、激活 `cir` 环境后执行，全部采用相对路径。

## 目录结构

- `CIR_code/`：主流程（`train_v2.py`, `eval_v2.py`, `model_v21.py`, `model_v2.py`, `data_v2.py`）与数据/特征/评测基础模块（`extract.py`, `derive.py`, `data.py`, `assets.py`, `backbone.py`, `metrics.py`, `runtime.py`, `spec.py`, `prepare.py`）。
- `CIR_code/probes/`：单元测试与小实验探针（`selftest_v21.py`, `probe_geometry.py`, `probe_keep_edit.py`, `probe_pperp_rerank.py` 等）。
- `../CIR_data/pretrained/`：预训练权重目录。
- `../CIR_data/datasets/`：FashionIQ 与 CIRR 原始数据集目录。
- `../CIR_data/assets/`：离线特征与训练集 SVD 投影产物（`global/`, `derived/`）。
- `../CIR_data/analysis/`：小实验与探针输出产物（与正式实验隔离）。
- `../CIR_data/runs_v2/`：正式训练权重（`best.pt`, `last.pt`）、`history.json`、`curves.png` 与评测结果。

## 1. 环境配置

```bash
conda create -n cir python=3.11 -y
conda activate cir
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

## 2. 预训练权重与离线特征准备

在 `CIR_code/` 下直接用 `hf download` 下载预训练模型（不用镜像），输出到 `../CIR_data/pretrained/`：

```bash
hf download laion/CLIP-ViT-H-14-laion2B-s32B-b79K \
  --include "config.json" "model.safetensors" "preprocessor_config.json" \
            "tokenizer_config.json" "tokenizer.json" "vocab.json" \
            "merges.txt" "special_tokens_map.json" \
  --local-dir ../CIR_data/pretrained/CLIP-ViT-H-14-laion2B-s32B-b79K

hf download facebook/dinov3-vitl16-pretrain-lvd1689m \
  --local-dir ../CIR_data/pretrained/dinov3-vitl16-pretrain-lvd1689m
```

正式主方法（`v22_ours --online-vision`）**只需极轻的离线资产**：冻结 DINOv3 末层 `[CLS]`（及训练集冻结 CLIP `global` 用于拟合 SVD 与视觉邻域采样），**无需抽取 `raw` / `value` / `modes` 局部缓存**。所有步骤支持断点续跑，加 `--clean` 清理重跑。

```bash
# Step 2.1 抽取全局向量 -> ../CIR_data/assets/<dataset>/global/<split>/{global.f16, cls.f16}
python extract.py --dataset fashioniq --split train --stage global --batch-size 64
python extract.py --dataset fashioniq --split val   --stage global --batch-size 64

python extract.py --dataset cirr --split train --stage global --batch-size 64
python extract.py --dataset cirr --split val   --stage global --batch-size 64
python extract.py --dataset cirr --split test1 --stage global --batch-size 64

# Step 2.2 仅在 train 集拟合白化与 SVD 正交投影，再投影各 split 坐标 -> ../CIR_data/assets/<dataset>/derived/
python derive.py --dataset fashioniq --what hub
python derive.py --dataset fashioniq --what coords --split train
python derive.py --dataset fashioniq --what coords --split val

python derive.py --dataset cirr --what hub
python derive.py --dataset cirr --what coords --split train
python derive.py --dataset cirr --what coords --split val
python derive.py --dataset cirr --what coords --split test1
```

### 可选：全冻结视觉消融 / 局部探针离线缓存（主方法 `--online-vision` 无需执行）

仅在跑全冻结视觉消融（不加 `--online-vision`）或局部探针（`probe_keep_edit.py` 等）时抽取；输出至 `../CIR_data/assets/<dataset>/{raw,value,derived}/<split>/`：

```bash
# FashionIQ 局部 patch / value 与联合模态缓存
python extract.py --dataset fashioniq --split train --stage raw   --batch-size 32
python extract.py --dataset fashioniq --split val   --stage raw   --batch-size 32
python extract.py --dataset fashioniq --split train --stage value --batch-size 64
python extract.py --dataset fashioniq --split val   --stage value --batch-size 64
python derive.py  --dataset fashioniq --what modes  --split train
python derive.py  --dataset fashioniq --what modes  --split val

# CIRR 局部 patch / value 与联合模态缓存
python extract.py --dataset cirr --split train --stage raw   --batch-size 32
python extract.py --dataset cirr --split val   --stage raw   --batch-size 32
python extract.py --dataset cirr --split test1 --stage raw   --batch-size 32
python extract.py --dataset cirr --split train --stage value --batch-size 64
python extract.py --dataset cirr --split val   --stage value --batch-size 64
python extract.py --dataset cirr --split test1 --stage value --batch-size 64
python derive.py  --dataset cirr --what modes  --split train
python derive.py  --dataset cirr --what modes  --split val
python derive.py  --dataset cirr --what modes  --split test1
```

## 3. 单元测试与诊断探针（可选）

输出产物保存在 `../CIR_data/analysis/`：

```bash
python probes/selftest_v21.py
python probes/probe_geometry.py --dataset fashioniq --split val --pool all
python probes/probe_keep_edit.py --dataset cirr
```

## 4. 正式训练（V2.2 统一配置）

四个主消融变体通过 `--variant` 切换：
- `v22_base`：仅空间 1（CLIP 顶 16 层在线双粒度局部编辑 + 双向 InfoNCE + CLIP 软关系 KL）。
- `v22_pperp`：`v22_base` + 空间 2（冻结 DINOv3 连续谱正交补 $P_\perp^{\text{soft}}$ + 难边界 Top-8 文本门控）。
- `v22_dual_kl`：`v22_base` + 双空间（CLIP + 冻结 DINOv3）拓扑软关系蒸馏。
- `v22_ours`：**完整最终方法**（空间 1 + 空间 2 + 双空间软关系蒸馏）。

输出产物：`../CIR_data/runs_v2/<dataset>/<run>/train/{best.pt, last.pt, history.json, curves.png}`。  
说明：
- `--limit 0 --val-limit 0` 表示全量数据；小样本快速调试可改为 `--limit 256 --val-limit 256 --epochs 2 --batch-size 32`。
- 默认从 `last.pt` 断点续跑；需要清空旧产物从头训练时在命令末尾加 `--clean`。

### 单卡正式训练（RTX 4080 32GB 实测配置）

```bash
# FashionIQ 主实验（fiq-v22-final）
python train_v2.py \
  --dataset fashioniq --variant v22_ours --run fiq-v22-final \
  --online-vision --unfreeze-vision-layers 16 --unfreeze-text-layers 0 \
  --grad-checkpoint --clip-dropout 0.0 --free-skips --hard-cluster-size 8 \
  --gate-topk 8 --epochs 5 --batch-size 64 \
  --vision-lr 1e-5 --text-lr 4e-6 --head-lr 5e-5 --llrd 0.90 \
  --weight-decay 5e-2 --dropout 0.45 --patch-drop 0.20 --feat-noise 0.0 \
  --label-smoothing 0.05 --kl-weight 1.0 --dino-kl-weight 0.35 --hub-gamma-max 0.18 \
  --wrf-rho 0.03 --ema-decay 0.995 --warmup-epochs 1 \
  --num-workers 8 --limit 0 --val-limit 0

# CIRR 主实验（cirr-v22-final，与 FashionIQ 100% 同超参）
python train_v2.py \
  --dataset cirr --variant v22_ours --run cirr-v22-final \
  --online-vision --unfreeze-vision-layers 16 --unfreeze-text-layers 0 \
  --grad-checkpoint --clip-dropout 0.0 --free-skips --hard-cluster-size 8 \
  --gate-topk 8 --epochs 5 --batch-size 64 \
  --vision-lr 1e-5 --text-lr 4e-6 --head-lr 5e-5 --llrd 0.90 \
  --weight-decay 5e-2 --dropout 0.45 --patch-drop 0.20 --feat-noise 0.0 \
  --label-smoothing 0.05 --kl-weight 1.0 --dino-kl-weight 0.35 --hub-gamma-max 0.18 \
  --wrf-rho 0.03 --ema-decay 0.995 --warmup-epochs 1 \
  --num-workers 8 --limit 0 --val-limit 0
```

### 单机八卡 DDP（把 `8` 改为 `1` 即可单卡调试，训练逻辑完全一致）

```bash
python -m torch.distributed.run --standalone --nproc_per_node=8 -- train_v2.py \
  --dataset fashioniq --variant v22_ours --run fiq-v22-final \
  --online-vision --unfreeze-vision-layers 16 --unfreeze-text-layers 0 \
  --grad-checkpoint --clip-dropout 0.0 --free-skips --hard-cluster-size 8 \
  --gate-topk 8 --epochs 5 --batch-size 64 \
  --vision-lr 1e-5 --text-lr 4e-6 --head-lr 5e-5 --llrd 0.90 \
  --weight-decay 5e-2 --dropout 0.45 --patch-drop 0.20 --feat-noise 0.0 \
  --label-smoothing 0.05 --kl-weight 1.0 --dino-kl-weight 0.35 --hub-gamma-max 0.18 \
  --wrf-rho 0.03 --ema-decay 0.995 --warmup-epochs 1 \
  --num-workers 8 --limit 0 --val-limit 0
```

## 5. 正式评测

默认评测 `<run>/train/best.pt`，输出到 `../CIR_data/runs_v2/<dataset>/<run>/eval/<tag>/<split>/all/`（支持断点续跑，加 `--clean` 重跑；支持单机八卡 `python -m torch.distributed.run --standalone --nproc_per_node=8 -- eval_v2.py ...`）：

```bash
# FashionIQ val（一次同时输出 15.4k Standard 与 8.6k COMBINER 双协议指标）
python eval_v2.py --dataset fashioniq --split val --run fiq-v22-final --tag best --protocol both --batch-size 256 --num-workers 8 --limit 0

# CIRR val 评测与 test1 官方提交文件（输出 recall.json 与 recall_subset.json）
python eval_v2.py --dataset cirr --split val   --run cirr-v22-final --tag best --batch-size 256 --num-workers 8 --limit 0
python eval_v2.py --dataset cirr --split test1 --run cirr-v22-final --tag best --batch-size 256 --num-workers 8 --limit 0
```
