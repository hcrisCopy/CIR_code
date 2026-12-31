# CIR_code

纯单塔 `CLIP-ViT-H/14` 组合图像检索（CIR）训练与评测代码。零外挂视觉模型、零二阶段重排、离线图库单向量索引，在 CIRR、FashionIQ (`--no-dict`)、Shoes 上统一超参。

## 核心方法（1 个问题 → 2 个模块）

针对 CIR 中**参考图局部邻域条件歧义**问题，拆成两个可独立开关的模块（对应 `2x2` 消融变体）：

1. **Pre-Pooling Local Basis Transport**（`local_basis=True`）：保留 CLIP 池化前的空间局部特征 `[global; cpatch; cvalue]`，经去相关正交基编码为 12 个单位球面局部基，结合词级交互、256-Patch 空间重定位与对称单向量聚合完成条件编辑。
2. **Local-Neighborhood Symmetric Gibbs Framework**（`bi_gibbs=True`）：
   - 训练集球面 Voronoi 视觉邻域分批（`--neighborhood-size 8`）
   - 双向 `[targets | refs]` Gibbs 对比能量 + 局部目标关系一致性 KL
   - 步长度量局部邻域 Minimax 优化（`--minimax-rho 0.035`，按优化器步长度量 $M_p = \sqrt{\eta_p / \eta_{\text{vis}}}$ 沿 Gibbs 能量做最坏扰动）
   - 零自由参数对偶配分打分（推理期用 `best.pt` 学到的 $\tau_{\text{train}}$ 和训练集离线对数配分偏置做 $\beta=0.5$ 校准）

四种 `2x2` 变体（`--variant`）：
- `plain`：全局 `[CLS]+[EOS]` 残差 MLP + 单向随机批 InfoNCE 基线
- `local_only`：仅开模块 1（`local_basis=True, bi_gibbs=False`）
- `gibbs_only`：仅开模块 2（`local_basis=False, bi_gibbs=True`）
- `ours`：完整主方法（`local_basis=True, bi_gibbs=True`）

## 目录结构

> 所有命令默认在 `CIR_code/` 目录下执行，统一使用相对路径。

- `CIR_code/`：主方法代码（`train.py`, `eval.py`, `model.py`, `dataset.py`, `backbone.py`, `extract.py`, `data.py`, `metrics.py`, `assets.py`, `runtime.py`, `spec.py`）
- `CIR_code/probes/`：自检与诊断脚本（`selftest.py`, `probe_frozen_latent.py`, `probe_mechanism_2x2.py`），分析产物写入 `../CIR_data/analysis/`
- `../CIR_data/pretrained/`：预训练 `CLIP-ViT-H/14` 权重
- `../CIR_data/datasets/`：CIRR / FashionIQ / Shoes / CIRCO 数据集
- `../CIR_data/assets/`：训练集离线冻结 CLIP 全局特征（仅视觉邻域分批用）
- `../CIR_data/runs/`：正式训练权重（`best.pt`, `last.pt`）、`history.json`、`curves.png` 与评测 `metrics.json`

## 1. 环境配置

```bash
conda create -n cir python=3.11 -y
conda activate cir
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

## 2. 权重与训练集邻域特征准备

在 `CIR_code/` 下直接下载 `CLIP-ViT-H/14` 至 `../CIR_data/pretrained/CLIP-ViT-H-14-laion2B-s32B-b79K`：

```bash
hf download laion/CLIP-ViT-H-14-laion2B-s32B-b79K \
  --include "config.json" "model.safetensors" "preprocessor_config.json" \
            "tokenizer_config.json" "tokenizer.json" "vocab.json" \
            "merges.txt" "special_tokens_map.json" \
  --local-dir ../CIR_data/pretrained/CLIP-ViT-H-14-laion2B-s32B-b79K
```

仅需对 `train` 划分抽取一次冻结 CLIP 全局向量用于视觉邻域分批（输出至 `../CIR_data/assets/<dataset>/global/train/global.f16`；若此前已存在则直接复用，支持断点续跑和 `--clean`）：

```bash
python extract.py --dataset shoes     --split train --batch-size 128 --num-workers 8 --limit 0
python extract.py --dataset fashioniq --split train --batch-size 64  --num-workers 8 --limit 0
python extract.py --dataset cirr      --split train --batch-size 64  --num-workers 8 --limit 0
```

## 3. 正式训练与评测

- 训练产物：`../CIR_data/runs/<dataset>/<run>/train/{best.pt, last.pt, history.json, curves.png}`
- 评测产物：`../CIR_data/runs/<dataset>/<run>/eval/<tag>/<split>/all/metrics.json`（CIRR `test1` 额外生成 `recall.json` 与 `recall_subset.json`）
- 断点续跑：中断后重新执行同一命令自动续跑；重头跑加 `--clean`
- 小样本调试：将 `--limit 0 --val-limit 0` 改为具体条数（如 `--limit 256 --val-limit 256`）

### 3.1 单卡主方法训练 + 对偶打分评测（32GB 显存需加 `--grad-checkpoint`）

```bash
# Shoes
python train.py --dataset shoes --variant ours --run shoes-ours --seed 42 \
  --epochs 5 --warmup-epochs 1 --batch-size 64 --neighborhood-size 8 \
  --unfreeze-vision-layers 16 --text-lr 4e-6 --vision-lr 1e-5 --head-lr 5e-5 --llrd 0.90 \
  --weight-decay 0.05 --ema-decay 0.995 --grad-clip 1.0 --dropout 0.45 --patch-drop 0.20 \
  --label-smoothing 0.05 --rel-weight 1.0 --rel-temp 0.1 --decorr-weight 0.05 --decorr-margin 0.30 \
  --minimax-rho 0.035 --grad-checkpoint \
  --num-workers 8 --val-batch-size 256 --limit 0 --val-limit 0 && \
python eval.py --dataset shoes --split val --run shoes-ours --tag dual \
  --bank-size 4096 --batch-size 256 --num-workers 8 --limit 0

# FashionIQ (--no-dict, 一次输出 15.4k Standard 与 8.6k COMBINER 双协议)
python train.py --dataset fashioniq --variant ours --run fiq-ours --no-dict --seed 42 \
  --epochs 5 --warmup-epochs 1 --batch-size 64 --neighborhood-size 8 \
  --unfreeze-vision-layers 16 --text-lr 4e-6 --vision-lr 1e-5 --head-lr 5e-5 --llrd 0.90 \
  --weight-decay 0.05 --ema-decay 0.995 --grad-clip 1.0 --dropout 0.45 --patch-drop 0.20 \
  --label-smoothing 0.05 --rel-weight 1.0 --rel-temp 0.1 --decorr-weight 0.05 --decorr-margin 0.30 \
  --minimax-rho 0.035 --grad-checkpoint \
  --num-workers 8 --val-batch-size 256 --limit 0 --val-limit 0 && \
python eval.py --dataset fashioniq --split val --run fiq-ours --tag dual --protocol both \
  --bank-size 4096 --batch-size 256 --num-workers 8 --limit 0

# CIRR (val 评测 + test1 提交包)
python train.py --dataset cirr --variant ours --run cirr-ours --seed 42 \
  --epochs 5 --warmup-epochs 1 --batch-size 64 --neighborhood-size 8 \
  --unfreeze-vision-layers 16 --text-lr 4e-6 --vision-lr 1e-5 --head-lr 5e-5 --llrd 0.90 \
  --weight-decay 0.05 --ema-decay 0.995 --grad-clip 1.0 --dropout 0.45 --patch-drop 0.20 \
  --label-smoothing 0.05 --rel-weight 1.0 --rel-temp 0.1 --decorr-weight 0.05 --decorr-margin 0.30 \
  --minimax-rho 0.035 --grad-checkpoint \
  --num-workers 8 --val-batch-size 256 --limit 0 --val-limit 0 && \
python eval.py --dataset cirr --split val --run cirr-ours --tag dual \
  --bank-size 4096 --batch-size 256 --num-workers 8 --limit 0 && \
python eval.py --dataset cirr --split test1 --run cirr-ours --tag dual \
  --bank-size 4096 --batch-size 256 --num-workers 8 --limit 0
```

### 3.2 2x2 消融实验

将上方 `--variant ours --run <ds>-ours` 替换为：
- `--variant plain --run <ds>-plain`（评测自动关闭对偶打分）
- `--variant local_only --run <ds>-local`（评测自动关闭对偶打分）
- `--variant gibbs_only --run <ds>-gibbs`（评测自动开启对偶打分；加 `--no-dual-scoring --tag raw` 可测原始余弦消融）

### 3.3 LNSG 内部逐项剥离消融（固定 PLBT，在 `ours` 上每次仅去掉一项）

产物路径：`../CIR_data/runs/<dataset>/<run>/train/` 与 `eval/{raw,dual}/val/all/metrics.json`。在 3.1 的 `ours` 命令基础上，仅修改 `--run` 与对应消融开关（调试时将 `--limit 0 --val-limit 0` 改为如 `256`）：
- **w/o 视觉邻域分批（改随机采样）**：`--neighborhood-size 0 --run <ds>-ab-no-nb`
- **对照按参考图邻域分批**：`--neighborhood-size 8 --neighborhood-by reference --run <ds>-ab-nb-ref`
- **w/o 参考图显式负例**：`--no-ref-neg --run <ds>-ab-no-refneg`
- **w/o 反向对比 `t->q`**：`--no-reverse-contrast --run <ds>-ab-no-rev`
- **w/o 目标关系 KL**：`--rel-weight 0.0 --run <ds>-ab-no-rel`
- **w/o 步长度量 Minimax**：`--minimax-rho 0.0 --run <ds>-ab-no-mm`
- **对照各向同性欧氏 Minimax**：`--minimax-rho 0.035 --minimax-metric euclidean --run <ds>-ab-euc-mm`

每组训练完成后同时跑 `raw` 与 `dual` 评测（例如 CIRR）：
```bash
python eval.py --dataset cirr --split val --run <run> --tag raw  --no-dual-scoring --batch-size 256 --num-workers 8 --limit 0 && \
python eval.py --dataset cirr --split val --run <run> --tag dual --bank-size 4096 --batch-size 256 --num-workers 8 --limit 0
```

### 3.4 多种子稳定性（Seed 43 / 44）

将 3.1 中 `--seed 42 --run <ds>-ours` 分别替换为 `--seed 43 --run <ds>-ours-s43` 与 `--seed 44 --run <ds>-ours-s44`（其余超参保持完全一致），输出至 `../CIR_data/runs/<dataset>/<ds>-ours-s{43,44}/`。

### 3.5 单机八卡 DDP（将 `nproc_per_node=8` 改为 `1` 即单卡同配置运行）

```bash
torchrun --standalone --nproc_per_node=8 train.py \
  --dataset cirr --variant ours --run cirr-ours --seed 42 \
  --epochs 5 --warmup-epochs 1 --batch-size 64 --neighborhood-size 8 --neighborhood-by target \
  --unfreeze-vision-layers 16 --text-lr 4e-6 --vision-lr 1e-5 --head-lr 5e-5 --llrd 0.90 \
  --weight-decay 0.05 --ema-decay 0.995 --grad-clip 1.0 --dropout 0.45 --patch-drop 0.20 \
  --label-smoothing 0.05 --rel-weight 1.0 --rel-temp 0.1 --decorr-weight 0.05 --decorr-margin 0.30 \
  --minimax-rho 0.035 --minimax-metric step \
  --num-workers 8 --val-batch-size 256 --limit 0 --val-limit 0 && \
torchrun --standalone --nproc_per_node=8 eval.py \
  --dataset cirr --split val --run cirr-ours --tag dual \
  --bank-size 4096 --batch-size 256 --num-workers 8 --limit 0
```

## 4. 自检与机制诊断

```bash
# 4 变体 + 5 项 LNSG 消融开关的梯度 / DDP / Minimax 自检（< 30s）
python probes/selftest.py

# 100% 冻结 CLIP 池化前潜知识诊断（输出至 ../CIR_data/analysis/frozen_latent_probe/）
python probes/probe_frozen_latent.py --datasets cirr,fashioniq,shoes --batch-size 256 --num-workers 8

# 2x2 变体全量机制诊断：未屏蔽 ref@1、同图多指令分离、枢纽偏置与 CIRCUS 真组合子集（输出至 ../CIR_data/analysis/lbg_mechanism_probe/）
python probes/probe_mechanism_2x2.py --datasets cirr,fashioniq,shoes --batch-size 256 --num-workers 8
```
