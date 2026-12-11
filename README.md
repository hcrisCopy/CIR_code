# CIR_code (V3.1 — SDP-CIR)

**解耦双空间对称净化组合图像检索（Symmetric Dual-Space Purification CIR）**，底座为 **CLIP-ViT-H-14** + **100% 冻结离线 DINOv3-ViT-L/16 @ 336px**：

- **支柱一：纯净显式编辑空间（CLIP 轴）**
  - **编码端**：CLIP 视觉编码器仅解冻顶层 16/32 层（50%）+ 文本编码器全量微调，单次前向在线抽取 `global + cpatch + cvalue`（256 格）；采用**去坍塌增删双向组合器**（零初始化有符号 Add-and-Erase 门控 + 12 槽正交去坍塌正则 + 单位球面池化归一化 `--norm-proto-pool`），将 12 槽有效秩从 `1.70` 解放至 `4.57`。
  - **索引端**：建库时离线仅用训练集查询流形预计算每张库图的静态 Hubness 标量偏置（`QB-Norm LSE`，`N=4096, τ=14, β=0.50`），推理零额外矩阵乘、严格单查询独立、零验证/测试集泄漏。
- **支柱二：纯净隐式保留空间（冻结 DINOv3 轴）**
  - **全局端**：DINOv3 全程 100% 冻结并离线缓存 `[CLS]`（1024d），按训练集跨协方差 SVD 典则相关谱 $O(K)$ 软剥离共享语义，计算纯非语言视觉保真分 $s_\perp^{\text{soft}}$。
  - **局部端**：训练期用 Stop-Grad Top-8 难负例自动校准跨域门控 $\gamma(e_T)$（无需任何数据集特判，自动收敛到 CIRR `0.033` vs FashionIQ `0.096`），检索期叠加无阈值**双生幂退火** $(1 - \max(0, v_{c,r}^\top v_{c,j})^4)$ 抑制未编辑克隆双生图。
- **严格统一**：FashionIQ 与 CIRR 使用 **100% 相同代码与超参**，零外部训练数据，单卡 32GB 可完整复现，原生兼容单机八卡 DDP。

> 以下所有命令默认在 `CIR_code/` 目录下、激活 `cir` 环境后执行，全部采用相对路径。

## 目录结构

- `CIR_code/`：主流程（`train_v2.py`, `eval_v2.py`, `model_v21.py`, `model_v2.py`, `data_v2.py`）与数据/特征/评测基础模块（`extract.py`, `derive.py`, `data.py`, `assets.py`, `backbone.py`, `metrics.py`, `runtime.py`, `spec.py`, `prepare.py`）。
- `CIR_code/probes/`：单元测试与诊断探针（`selftest_v21.py`, `probe_big_gaps_autopsy.py`, `probe_v3_qb_anneal_synergy.py`, `probe_v3_evidence_anneal.py` 等）。
- `../CIR_data/pretrained/`：预训练权重目录。
- `../CIR_data/datasets/`：FashionIQ 与 CIRR 原始数据集目录。
- `../CIR_data/assets/`：离线特征与训练集 SVD 投影产物（`global/`, `derived/`）。
- `../CIR_data/analysis/`：小实验与诊断探针输出目录（与正式训练完全隔离）。
- `../CIR_data/runs_v2/`：正式训练权重（`best.pt`, `last.pt`）、`history.json`、`curves.png` 与评测结果。

## 1. 环境配置

```bash
conda create -n cir python=3.11 -y
conda activate cir
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

## 2. 预训练权重与离线特征准备

在 `CIR_code/` 下直接用 `hf download` 下载预训练权重（不用镜像），保存至 `../CIR_data/pretrained/`：

```bash
hf download laion/CLIP-ViT-H-14-laion2B-s32B-b79K \
  --include "config.json" "model.safetensors" "preprocessor_config.json" \
            "tokenizer_config.json" "tokenizer.json" "vocab.json" \
            "merges.txt" "special_tokens_map.json" \
  --local-dir ../CIR_data/pretrained/CLIP-ViT-H-14-laion2B-s32B-b79K

hf download facebook/dinov3-vitl16-pretrain-lvd1689m \
  --local-dir ../CIR_data/pretrained/dinov3-vitl16-pretrain-lvd1689m
```

主方法（`v3_ours --online-vision`）**只需极轻离线资产**：冻结 DINOv3 末层 `[CLS]` 及训练集冻结 CLIP `global`（用于拟合 SVD 基底与视觉邻域批采样），**无需抽取 `raw` / `value` / `modes` 局部缓存**。所有步骤均支持断点续跑，加 `--clean` 清理重跑。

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

## 3. 正式训练（V3.1 统一配置，双数据集 100% 同超参）

主要变体（`--variant`）：
- `v22_base`：仅空间 1（V2.2 纯正向组合 + CLIP 软关系 KL）。
- `v22_ours`：V2.2 完整基线（空间 1 + $P_\perp^{\text{soft}}$ + 双空间 KL）。
- `v3_base`：V3 仅编码端（去坍塌 Add-and-Erase 双向组合）。
- `v3_anneal`：V2.2 + 检索期无阈值双生幂退火。
- `v3_ours`：**V3.1 完整主方法**（需配合 `--norm-proto-pool` 启用单位球面多槽池化归一化）。

输出产物：`../CIR_data/runs_v2/<dataset>/<run>/train/{best.pt, last.pt, history.json, curves.png}`。  
说明：
- `--limit 0 --val-limit 0` 表示全量数据；小样本快速调试可改为 `--limit 64 --val-limit 64 --epochs 2 --batch-size 32`。
- 默认从 `last.pt` 自动断点续跑；从头重训时在末尾加 `--clean`。

### 单卡正式训练（RTX 4080 32GB 实测配置）

```bash
# CIRR 主实验（cirr-v31-final）
python train_v2.py \
  --dataset cirr --variant v3_ours --run cirr-v31-final \
  --epochs 5 --warmup-epochs 1 --batch-size 64 \
  --text-lr 4e-6 --vision-lr 1e-5 --llrd 0.90 --head-lr 5e-5 --ema-decay 0.995 \
  --online-vision --unfreeze-vision-layers 16 --unfreeze-text-layers 0 \
  --free-skips --norm-proto-pool --grad-checkpoint --clip-dropout 0.0 \
  --weight-decay 0.05 --dropout 0.45 --patch-drop 0.20 --feat-noise 0.0 --label-smoothing 0.05 \
  --kl-temp 0.1 --kl-weight 1.0 --dino-kl-weight 0.35 --hub-gamma-max 0.18 --gate-topk 8 \
  --twin-anneal-k 4.0 --slot-ortho-weight 0.05 --slot-ortho-margin 0.30 \
  --hard-cluster-size 8 --wrf-rho 0.03 --grad-clip 1.0 \
  --num-workers 8 --val-batch-size 256 --limit 0 --val-limit 0

# FashionIQ 主实验（fiq-v31-final，与 CIRR 100% 同超参）
python train_v2.py \
  --dataset fashioniq --variant v3_ours --run fiq-v31-final \
  --epochs 5 --warmup-epochs 1 --batch-size 64 \
  --text-lr 4e-6 --vision-lr 1e-5 --llrd 0.90 --head-lr 5e-5 --ema-decay 0.995 \
  --online-vision --unfreeze-vision-layers 16 --unfreeze-text-layers 0 \
  --free-skips --norm-proto-pool --grad-checkpoint --clip-dropout 0.0 \
  --weight-decay 0.05 --dropout 0.45 --patch-drop 0.20 --feat-noise 0.0 --label-smoothing 0.05 \
  --kl-temp 0.1 --kl-weight 1.0 --dino-kl-weight 0.35 --hub-gamma-max 0.18 --gate-topk 8 \
  --twin-anneal-k 4.0 --slot-ortho-weight 0.05 --slot-ortho-margin 0.30 \
  --hard-cluster-size 8 --wrf-rho 0.03 --grad-clip 1.0 \
  --num-workers 8 --val-batch-size 256 --limit 0 --val-limit 0
```

### 单机八卡 DDP（把 `8` 改为 `1` 即可单卡调试，训练逻辑完全一致）

```bash
python -m torch.distributed.run --standalone --nproc_per_node=8 -- train_v2.py \
  --dataset fashioniq --variant v3_ours --run fiq-v31-final \
  --epochs 5 --warmup-epochs 1 --batch-size 64 \
  --text-lr 4e-6 --vision-lr 1e-5 --llrd 0.90 --head-lr 5e-5 --ema-decay 0.995 \
  --online-vision --unfreeze-vision-layers 16 --unfreeze-text-layers 0 \
  --free-skips --norm-proto-pool --grad-checkpoint --clip-dropout 0.0 \
  --weight-decay 0.05 --dropout 0.45 --patch-drop 0.20 --feat-noise 0.0 --label-smoothing 0.05 \
  --kl-temp 0.1 --kl-weight 1.0 --dino-kl-weight 0.35 --hub-gamma-max 0.18 --gate-topk 8 \
  --twin-anneal-k 4.0 --slot-ortho-weight 0.05 --slot-ortho-margin 0.30 \
  --hard-cluster-size 8 --wrf-rho 0.03 --grad-clip 1.0 \
  --num-workers 8 --val-batch-size 256 --limit 0 --val-limit 0
```

## 4. 正式评测（含双生幂退火 + 静态训练集 QB-Norm 校准）

默认评测 `<run>/train/best.pt`，输出至 `../CIR_data/runs_v2/<dataset>/<run>/eval/<tag>/<split>/all/`（支持断点续跑、加 `--clean` 重跑；支持单机八卡 `python -m torch.distributed.run --standalone --nproc_per_node=8 -- eval_v2.py ...`；若要评测 0-QB 纯模型版，把 `--qb-beta 0.50` 改为 `--qb-beta 0.0` 即可）：

```bash
# FashionIQ val（一次同时输出 15.4k Standard 与 8.6k COMBINER 双协议 -> metrics.json）
python eval_v2.py \
  --dataset fashioniq --split val --run fiq-v31-final --tag best_qb --protocol both \
  --twin-anneal-k 4.0 --qb-beta 0.50 --qb-tau 14.0 --qb-size 4096 --qb-mode lse \
  --batch-size 256 --num-workers 8 --limit 0

# CIRR val 评测 -> metrics.json
python eval_v2.py \
  --dataset cirr --split val --run cirr-v31-final --tag best_qb \
  --twin-anneal-k 4.0 --qb-beta 0.50 --qb-tau 14.0 --qb-size 4096 --qb-mode lse \
  --batch-size 256 --num-workers 8 --limit 0

# CIRR test1 官方提交包导出 -> recall.json & recall_subset.json
python eval_v2.py \
  --dataset cirr --split test1 --run cirr-v31-final --tag best_qb \
  --twin-anneal-k 4.0 --qb-beta 0.50 --qb-tau 14.0 --qb-size 4096 --qb-mode lse \
  --batch-size 256 --num-workers 8 --limit 0
```

## 4.5 扩展数据集：Shoes（有监督同参）与 CIRCO（CIRR 跨库零样本）

### Shoes（10,000 训 / 4,658 测，`R@1 / R@10 / R@50 / Mean`）

```bash
# 1) 抽取离线冻结全局特征 -> ../CIR_data/assets/shoes/global/{train,val}/
python extract.py --dataset shoes --split train --stage global --batch-size 128 --num-workers 8 --limit 0
python extract.py --dataset shoes --split val   --stage global --batch-size 128 --num-workers 8 --limit 0

# 2) 拟合训练集正交补 SVD 与各 split 坐标 -> ../CIR_data/assets/shoes/derived/
python derive.py --dataset shoes --what hub --basis static
python derive.py --dataset shoes --what coords --split train --basis static
python derive.py --dataset shoes --what coords --split val   --basis static

# 3) 单阶段端到端训练（与 FIQ/CIRR 100% 同超参）-> ../CIR_data/runs_v2/shoes/shoes-v31-final/
python train_v2.py \
  --dataset shoes --variant v3_ours --run shoes-v31-final \
  --online-vision --unfreeze-vision-layers 16 --unfreeze-text-layers 0 \
  --grad-checkpoint --clip-dropout 0.10 --llrd 0.90 --ema-decay 0.995 \
  --epochs 5 --batch-size 128 --hard-cluster-size 32 \
  --text-lr 3e-6 --vision-lr 1.5e-5 --head-lr 1e-4 \
  --wrf-rho 0.03 --gate-topk 8 --hub-gamma-max 0.18 \
  --twin-anneal-k 4.0 --slot-ortho-weight 0.05 --slot-ortho-margin 0.30 \
  --norm-proto-pool --num-workers 8 --val-batch-size 256 --limit 0 --val-limit 0

# 4) 正式评测（对比 qb=0 与 qb=0.50）-> ../CIR_data/runs_v2/shoes/shoes-v31-final/eval/
python eval_v2.py \
  --dataset shoes --split val --run shoes-v31-final --tag best_noqb \
  --twin-anneal-k 4.0 --qb-beta 0.0 --batch-size 256 --num-workers 8 --limit 0
python eval_v2.py \
  --dataset shoes --split val --run shoes-v31-final --tag best_qb \
  --twin-anneal-k 4.0 --qb-beta 0.50 --qb-tau 14.0 --qb-size 4096 --qb-mode lse \
  --batch-size 256 --num-workers 8 --limit 0
```

### CIRCO（123,403 COCO 图库，免重训直接复用 `cirr-v31-final`）

```bash
# 1) 一次性抽取 123,403 共享图库全局特征 -> ../CIR_data/assets/circo/global/gallery/
python extract.py --dataset circo --split gallery --stage global --batch-size 128 --num-workers 8 --limit 0

# 2) 用 CIRR 训练集拟合的 hub_svd.pt 投影 CIRCO 图库 -> ../CIR_data/assets/circo/derived/dino_hub_coords_gallery.pt
python derive.py --dataset circo --what coords --split gallery --hub-dataset cirr --basis static

# 3) 跨库零样本评测（--split both 仅编码一次 123k 图库，同时出 val mAP 与 test 官方提交 json）
#    输出 -> ../CIR_data/runs_v2/circo/cirr-v31-final/eval/{best_noqb,best_qb}/{val,test}/all/
python eval_v2.py \
  --dataset circo --split both --run cirr-v31-final --tag best_noqb \
  --checkpoint ../CIR_data/runs_v2/cirr/cirr-v31-final/train/best.pt \
  --hub-dataset cirr --twin-anneal-k 4.0 --qb-beta 0.0 \
  --batch-size 256 --num-workers 8 --limit 0
python eval_v2.py \
  --dataset circo --split both --run cirr-v31-final --tag best_qb \
  --checkpoint ../CIR_data/runs_v2/cirr/cirr-v31-final/train/best.pt \
  --hub-dataset cirr --qb-dataset cirr \
  --twin-anneal-k 4.0 --qb-beta 0.50 --qb-tau 14.0 --qb-size 4096 --qb-mode lse \
  --batch-size 256 --num-workers 8 --limit 0
```

## 5. 已复现实测成绩（RTX 4080 32GB，双数据集 100% 同超参）

| 数据集 / 协议 | V2.2 (`best`) | V3.1 纯模型 (`qb=0`) | **V3.1 完整版 (`best_qb`)** |
|---|---:|---:|---:|
| **FashionIQ 15.4k Standard** (`R@10 / R@50 / Mean`) | `57.99 / 78.17 / 68.08` | `58.37 / 77.94 / 68.16` | **`60.05 / 78.53 / 69.29`** |
| **FashionIQ 8.6k COMBINER** (`R@10 / R@50 / Mean`) | `64.87 / 83.37 / 74.12` | `65.54 / 83.72 / 74.63` | **`66.61 / 84.29 / 75.45`** |
| **CIRR `val`** (`R@1 / R@5 / Rs@1 / Mean`) | `55.03 / 85.24 / 79.65 / 82.44` | `56.30 / 85.46 / 80.29 / 82.87` | **`56.25 / 85.82 / 80.46 / 83.14`** |
| **CIRR `test1` 官方服务器** (`R@1 / R@5 / Rs@1 / Avg`) | `54.96 / 84.36 / 80.51 / 82.43` | — | **`55.47 / 84.58 / 80.84 / 82.71`** |

## 6. 诊断探针（可选，输出至 `../CIR_data/analysis/`）

```bash
python probes/selftest_v21.py
python probes/probe_big_gaps_autopsy.py --dataset cirr --run cirr-v31-final --clean
python probes/probe_v3_qb_anneal_synergy.py --dataset fashioniq --run fiq-v31-final --clean
```
