# CIR_code (V4.1 — PPDS-CIR)

**球面近邻单位分解双空间组合图像检索（Proximity-Partitioned Dual-Space CIR）**，底座为 **CLIP-ViT-H-14** + **100% 冻结离线单向量 SSL（默认 DINOv3-ViT-L/16，可一键替换 DINOv2-ViT-L/14）**：

- **空间一（纯净显式编辑轴 · CLIP）**：解冻 CLIP 视觉顶层 16/32 层 + 全量微调文本塔，配合去坍塌 12 槽双向 Add-and-Erase 组合器（`--norm-proto-pool`）与离线训练集静态 `QB-Norm LSE`（$\beta=0.50, \tau=14, N=4096$），完全无跨空间特征耦合污染。
- **空间二（冻结隐式保真轴 · 单向量 ZCA-SSL）**：完全移除跨模态正交补 `W_perp`，仅用训练集冻结 SSL `[CLS]` 拟合正规化 ZCA 白化（$\varepsilon=0.05$，自动缓存于 `derived/zca_<field>_e0p05.pt`，零 val/test 泄漏）；训练期由严格梯度隔离（`text_eos.detach()`）的 Top-8 难负例门控自动校准逐查询保真权重 $\gamma(T)$；推理期按超球面平方弦距权重 $(1-\pi(r,j)) = \frac{1}{2}\|v_j - v_r\|_2^2$ 抑制远距视觉漂移。
- **近邻互补编辑验证（零参数 $B(T)$ 通道）**：仅由指令 token 基底 $B(T)$（秩 $\le 8$）投影出单位编辑方向 $\hat{d}_T(q)$，利用正交投影幂等性以 $O(1)$ 内积计算位移得分 $S_E^{B(T)}(q,r,j) = \hat{d}_T^\top v_j - \hat{d}_T^\top v_r$（在 $v_j=v_r$ 处严格为零），并以与空间二构成严格单位分解 $(1-\pi)+\pi\equiv 1$ 的局部邻近度权重 $\alpha_E \cdot \pi(r,j)$ 压制未编辑双胞胎。
- **彻底统一**：CIRR / FashionIQ / Shoes **100% 同一套单阶段训练与推理超参**（$\alpha_E=0.25, k=1, \beta=0.50$），原生支持 `--no-dict`、`--seed`、`--ssl-field` 骨干替换，单卡 32GB 可完整复现，兼容单机八卡 DDP。

> 以下所有命令默认在 `CIR_code/` 目录下、激活 `cir` 环境后执行，全部使用相对路径。

## 目录结构

- `CIR_code/`：主流程（`train_v2.py`, `eval_v2.py`, `model_v21.py`, `model_v2.py`, `data_v2.py`）与数据/特征/评测基础模块（`extract.py`, `derive.py`, `data.py`, `assets.py`, `backbone.py`, `metrics.py`, `runtime.py`, `spec.py`, `prepare.py`）。
- `CIR_code/probes/`：单元测试、诊断探针与反事实审计脚本（结果统一写入 `../CIR_data/analysis/`）。
- `../CIR_data/pretrained/`：预训练权重目录。
- `../CIR_data/datasets/`：CIRR / FashionIQ / Shoes / CIRCO 原始数据集目录。
- `../CIR_data/assets/`：离线单向量全局资产（`global/`）与自动缓存的训练集 ZCA 白化参数（`derived/`）。
- `../CIR_data/analysis/`：小实验与诊断探针输出目录（与正式训练隔离）。
- `../CIR_data/runs_v2/`：正式训练权重（`best.pt`, `last.pt`）、`history.json`、`curves.png` 与评测结果。

## 1. 环境配置

```bash
conda create -n cir python=3.11 -y
conda activate cir
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

## 2. 预训练权重与离线单向量特征准备

在 `CIR_code/` 下直接下载权重至 `../CIR_data/pretrained/`（AutoDL 若遇网络限制可按需加 `HF_ENDPOINT=https://hf-mirror.com`）：

```bash
hf download laion/CLIP-ViT-H-14-laion2B-s32B-b79K \
  --include "config.json" "model.safetensors" "preprocessor_config.json" \
            "tokenizer_config.json" "tokenizer.json" "vocab.json" \
            "merges.txt" "special_tokens_map.json" \
  --local-dir ../CIR_data/pretrained/CLIP-ViT-H-14-laion2B-s32B-b79K

hf download facebook/dinov3-vitl16-pretrain-lvd1689m \
  --local-dir ../CIR_data/pretrained/dinov3-vitl16-pretrain-lvd1689m
```

V4.1 (`v4_* --online-vision`) **仅需极轻单向量离线资产**（`global/<split>/{global.f16, cls.f16}`），**无需运行 `derive.py`，无需抽取局部 patch/modes 缓存**；训练集 ZCA 白化会在训练/评测首步自动计算（<0.5s）并缓存。所有步骤支持断点续跑，加 `--clean` 重跑：

```bash
# 抽取单向量全局资产 -> ../CIR_data/assets/<dataset>/global/<split>/{global.f16, cls.f16}
python extract.py --dataset cirr      --split train   --stage global --batch-size 64
python extract.py --dataset cirr      --split val     --stage global --batch-size 64
python extract.py --dataset cirr      --split test1   --stage global --batch-size 64

python extract.py --dataset fashioniq --split train   --stage global --batch-size 64
python extract.py --dataset fashioniq --split val     --stage global --batch-size 64

python extract.py --dataset shoes     --split train   --stage global --batch-size 128 --num-workers 8
python extract.py --dataset shoes     --split val     --stage global --batch-size 128 --num-workers 8

python extract.py --dataset circo     --split gallery --stage global --batch-size 128 --num-workers 8
```

## 3. V4.1 正式训练（CIRR / FashionIQ / Shoes 100% 统一超参）

主要变体（`--variant`）：
- `v4_base`：纯 CLIP 显式编辑底座（无任何冻结 SSL）。
- `v4_ours`：**V4.1 PPDS-CIR 完整主方法**（纯净 Space 1 + 梯度隔离 ZCA-SSL 门控 `(1 - pi)` + 零参数近邻 $B(T)$ 验证 `pi * S_E`，严格单位分解 `(1 - pi) + pi == 1`）。
- 向后兼容旧版权重评测：`v3_ours`, `v3_base`, `v22_*`, `v21_*`, `v2_*`。

输出：`../CIR_data/runs_v2/<dataset>/<run>/train/{best.pt, last.pt, history.json, curves.png}`。  
支持自动断点续跑（重训加 `--clean`），多随机种子加 `--seed 43` / `--seed 44`，FashionIQ 零词典洁净版加 `--no-dict`。

### 单卡正式训练（RTX 4080 32GB）

```bash
# 1) CIRR 正式训练（cirr-v41-ours）
python train_v2.py \
  --dataset cirr --variant v4_ours --run cirr-v41-ours --seed 42 \
  --epochs 5 --warmup-epochs 1 --batch-size 64 --hard-cluster-size 8 \
  --text-lr 4e-6 --vision-lr 1e-5 --llrd 0.90 --head-lr 5e-5 --ema-decay 0.995 \
  --online-vision --unfreeze-vision-layers 16 --unfreeze-text-layers 0 \
  --free-skips --norm-proto-pool --grad-checkpoint --clip-dropout 0.0 \
  --weight-decay 0.05 --dropout 0.45 --patch-drop 0.20 --feat-noise 0.0 --label-smoothing 0.05 \
  --kl-temp 0.1 --kl-weight 1.0 --hub-gamma-max 0.18 --gate-topk 8 \
  --twin-anneal-k 1.0 --zca-eps 0.05 --edit-alpha 0.25 --edit-rank 8 \
  --slot-ortho-weight 0.05 --slot-ortho-margin 0.30 --wrf-rho 0.03 --grad-clip 1.0 \
  --num-workers 8 --val-batch-size 256 --limit 0 --val-limit 0

# 2) FashionIQ 零词典洁净版正式训练（fiq-v41-ours-nodict，与 CIRR 100% 同超参）
#    如需与 COMBINER 词典口径逐项对齐，去掉 --no-dict 并改 --run fiq-v41-ours-dict 即可
python train_v2.py \
  --dataset fashioniq --variant v4_ours --run fiq-v41-ours-nodict --no-dict --seed 42 \
  --epochs 5 --warmup-epochs 1 --batch-size 64 --hard-cluster-size 8 \
  --text-lr 4e-6 --vision-lr 1e-5 --llrd 0.90 --head-lr 5e-5 --ema-decay 0.995 \
  --online-vision --unfreeze-vision-layers 16 --unfreeze-text-layers 0 \
  --free-skips --norm-proto-pool --grad-checkpoint --clip-dropout 0.0 \
  --weight-decay 0.05 --dropout 0.45 --patch-drop 0.20 --feat-noise 0.0 --label-smoothing 0.05 \
  --kl-temp 0.1 --kl-weight 1.0 --hub-gamma-max 0.18 --gate-topk 8 \
  --twin-anneal-k 1.0 --zca-eps 0.05 --edit-alpha 0.25 --edit-rank 8 \
  --slot-ortho-weight 0.05 --slot-ortho-margin 0.30 --wrf-rho 0.03 --grad-clip 1.0 \
  --num-workers 8 --val-batch-size 256 --limit 0 --val-limit 0

# 3) Shoes 正式训练（shoes-v41-ours，与 CIRR / FashionIQ 100% 同超参）
python train_v2.py \
  --dataset shoes --variant v4_ours --run shoes-v41-ours --seed 42 \
  --epochs 5 --warmup-epochs 1 --batch-size 64 --hard-cluster-size 8 \
  --text-lr 4e-6 --vision-lr 1e-5 --llrd 0.90 --head-lr 5e-5 --ema-decay 0.995 \
  --online-vision --unfreeze-vision-layers 16 --unfreeze-text-layers 0 \
  --free-skips --norm-proto-pool --grad-checkpoint --clip-dropout 0.0 \
  --weight-decay 0.05 --dropout 0.45 --patch-drop 0.20 --feat-noise 0.0 --label-smoothing 0.05 \
  --kl-temp 0.1 --kl-weight 1.0 --hub-gamma-max 0.18 --gate-topk 8 \
  --twin-anneal-k 1.0 --zca-eps 0.05 --edit-alpha 0.25 --edit-rank 8 \
  --slot-ortho-weight 0.05 --slot-ortho-margin 0.30 --wrf-rho 0.03 --grad-clip 1.0 \
  --num-workers 8 --val-batch-size 256 --limit 0 --val-limit 0
```

### 单机八卡 DDP（`nproc_per_node=8`，改 `1` 即单卡调试）

```bash
python -m torch.distributed.run --standalone --nproc_per_node=8 -- train_v2.py \
  --dataset cirr --variant v4_ours --run cirr-v41-ours --seed 42 \
  --epochs 5 --warmup-epochs 1 --batch-size 64 --hard-cluster-size 8 \
  --text-lr 4e-6 --vision-lr 1e-5 --llrd 0.90 --head-lr 5e-5 --ema-decay 0.995 \
  --online-vision --unfreeze-vision-layers 16 --unfreeze-text-layers 0 \
  --free-skips --norm-proto-pool --grad-checkpoint --clip-dropout 0.0 \
  --weight-decay 0.05 --dropout 0.45 --patch-drop 0.20 --feat-noise 0.0 --label-smoothing 0.05 \
  --kl-temp 0.1 --kl-weight 1.0 --hub-gamma-max 0.18 --gate-topk 8 \
  --twin-anneal-k 1.0 --zca-eps 0.05 --edit-alpha 0.25 --edit-rank 8 \
  --slot-ortho-weight 0.05 --slot-ortho-margin 0.30 --wrf-rho 0.03 --grad-clip 1.0 \
  --num-workers 8 --val-batch-size 256 --limit 0 --val-limit 0
```

## 4. 正式评测与零样本迁移（统一 $\beta=0.50, k=1, \alpha_E=0.25, r=8$）

`eval_v2.py` 自动从 checkpoint 读取 `variant / use_dict / zca_eps / ssl_field / edit_alpha / twin_anneal_k`；支持 `--edit-alpha 0`、`--no-ssl-score` 快速推理消融，以及 `--qb-beta 0.0` 评测无 QB-Norm 纯模型版：

```bash
# CIRR val & 官方 test1 提交包 -> metrics.json / recall.json & recall_subset.json
python eval_v2.py --dataset cirr --split val   --run cirr-v41-ours --tag best_qb \
  --qb-beta 0.50 --qb-tau 14.0 --qb-size 4096 --qb-mode lse --batch-size 256 --num-workers 8
python eval_v2.py --dataset cirr --split test1 --run cirr-v41-ours --tag best_qb \
  --qb-beta 0.50 --qb-tau 14.0 --qb-size 4096 --qb-mode lse --batch-size 256 --num-workers 8

# FashionIQ val（一次同时输出 15.4k Standard 与 8.6k COMBINER 双协议）
python eval_v2.py --dataset fashioniq --split val --run fiq-v41-ours-nodict --tag best_qb --protocol both \
  --qb-beta 0.50 --qb-tau 14.0 --qb-size 4096 --qb-mode lse --batch-size 256 --num-workers 8

# Shoes val
python eval_v2.py --dataset shoes --split val --run shoes-v41-ours --tag best_qb \
  --qb-beta 0.50 --qb-tau 14.0 --qb-size 4096 --qb-mode lse --batch-size 256 --num-workers 8

# CIRCO 跨库零样本（免重训直接复用 cirr-v41-ours，--split both 一次编码 123k 图库同时出 val mAP 与 test 提交 json）
python eval_v2.py --dataset circo --split both --run cirr-v41-ours --tag best_qb \
  --checkpoint ../CIR_data/runs_v2/cirr/cirr-v41-ours/train/best.pt \
  --zca-dataset cirr --qb-dataset cirr \
  --qb-beta 0.50 --qb-tau 14.0 --qb-size 4096 --qb-mode lse --batch-size 256 --num-workers 8
```

## 5. 已复现 V4.1 正式实测成绩（RTX 4080 32GB，单阶段 + 全库 100% 同超参）

### 5.1 主结果与多骨干 / 多随机种子稳健性（$\beta=0.50, k=1, \alpha_E=0.25$）

| 数据集 / 协议 | 纯 CLIP 底座 (`v4_base`) | V4.0 上一版 | **V4.1 PPDS-CIR (`seed=42`, DINOv3)** | **V4.1 3-Seed 均值±标准差 (`42/43/44`)** | **V4.1 + DINOv2-ViT-L/14** |
|---|---:|---:|---:|---:|---:|
| **CIRR `val`** (`R@1 / R@5 / Rs@1 / Avg`) | `56.59 / 85.94 / 81.32 / 83.63` | `57.14 / 85.91 / 80.99 / 83.45` | **`57.28 / 86.08 / 81.58 / 83.83`** | **`83.82 ± 0.01`** (`R@5 86.05±0.06, Rs@1 81.60±0.04`) | **`57.59 / 85.98 / 81.51 / 83.75`** |
| **CIRR `test1` 官方盲测** (`R@1 / R@5 / Rs@1 / Avg`) | — | `56.10 / 85.01 / 81.04 / 83.02` | **`56.53 / 85.18 / 81.54 / 83.36`** | — | — |
| **FashionIQ `15.4k Standard`** (`--no-dict`) | `59.72 / 78.36 / 69.04` | `59.87 / 79.01 / 69.44` | **`59.93 / 79.14 / 69.54`** | **`69.40 ± 0.13`** (`59.89±0.09 / 78.90±0.19`) | **`59.92 / 78.94 / 69.43`** |
| **FashionIQ `8.6k COMBINER`** (`--no-dict`) | `66.46 / 83.98 / 75.22` | `66.65 / 84.57 / 75.61` | **`66.72 / 84.24 / 75.48`** | **`75.36 ± 0.09`** (`66.60±0.09 / 84.12±0.09`) | **`66.70 / 84.19 / 75.44`** |
| **FashionIQ 词典对齐版** (`use_dict=True`, `15.4k / 8.6k`) | — | — | `69.46 / 75.45` *(无词典版反超)* | — | — |
| **Shoes `val`** (`R@1 / R@10 / R@50 / Mean`) | `33.90 / 72.06 / 90.01 / 65.32` | `34.30 / 71.83 / 89.55 / 65.23` | **`34.64 / 72.17 / 89.55 / 65.46`** | **`65.26 ± 0.24`** (`R@50 89.80±0.18`) | **`34.70 / 72.17 / 89.55 / 65.47`** |

- 门控自校准 $\bar{\gamma}$ 跨全部 9 次独立随机种子与双 SSL 骨干稳定保持 **CIRR (`0.051–0.055`) < Shoes (`0.059–0.069`) < FashionIQ (`0.114–0.119`)**；额外推理延迟 `< 1 ms/query`。

### 5.2 无 QB-Norm 纯模型组件消融（`--qb-beta 0.0`，同 `v41-ours` 权重）

| 组件配置（零 QB-Norm） | **CIRR `val`** (`Avg`) | **FIQ `15.4k`** (`--no-dict`) | **FIQ `8.6k`** (`--no-dict`) | **Shoes `val`** (`Mean`) |
|---|---:|---:|---:|---:|
| `ab_clip`（仅 Space 1 纯 CLIP） | `83.38` (`R@1 56.66`) | `67.90` | `74.44` | `65.15` |
| `+ ZCA-SSL (1 - π)`（`ab_zca`） | `83.28` | `68.30` (`+0.40`) | `74.55` (`+0.11`) | `65.28` (`+0.13`) |
| `+ B(T) (π · S_E)`（`ab_edit`） | `83.66` (`+0.28`) | `68.38` (`+0.48`) | `74.49` (`+0.05`) | `65.00` |
| **完整 PPDS-CIR（无 QB-Norm）** | **`83.52` (`+0.14`, `R@1 +0.38`)** | **`68.45` (`+0.55`)** | **`74.60` (`+0.16`)** | **`65.34` (`+0.19`)** |
| **+ 训练集静态 QB-Norm（$\beta=0.50$）** | **`83.83` (`+0.31`)** | **`69.54` (`+1.09`)** | **`75.48` (`+0.88`)** | **`65.46` (`+0.12`)** |

## 6. 核心消融、DINOv2 骨干替换与 8 维反事实审计

```bash
# 1) 推理期组件拆分（同一权重免重训）：纯 CLIP / +ZCA / +B(T) / 完整 PPDS-CIR
python eval_v2.py --dataset cirr --split val --run cirr-v41-ours --tag ab_clip --no-ssl-score --edit-alpha 0 --qb-beta 0.50
python eval_v2.py --dataset cirr --split val --run cirr-v41-ours --tag ab_zca  --edit-alpha 0 --qb-beta 0.50
python eval_v2.py --dataset cirr --split val --run cirr-v41-ours --tag ab_edit --no-ssl-score --qb-beta 0.50

# 2) 单向量 DINOv2-ViT-L/14 骨干替换（@336px，空间二 ZCA-SSL 与门控全链路切换）
python probes/extract_ssl_cls.py --dataset cirr --split train --field dinov2_cls --model-path ../CIR_data/pretrained/dinov2-large --resolution 336 --batch-size 128
python probes/extract_ssl_cls.py --dataset cirr --split val   --field dinov2_cls --model-path ../CIR_data/pretrained/dinov2-large --resolution 336 --batch-size 128
# 然后在 train_v2.py 中追加 --ssl-field dinov2_cls --run cirr-v41-dinov2 即可（eval_v2.py 自动读取 checkpoint 元信息）

# 3) 正式 8 维反事实因果审计 + alpha_E 敏感性曲线 + 邻近度分布统计（输出至 ../CIR_data/analysis/v4_formal_audit/）
python probes/selftest_v21.py
python probes/probe_v4_formal_audit.py --dataset cirr      --run cirr-v41-ours       --clean
python probes/probe_v4_formal_audit.py --dataset fashioniq --run fiq-v41-ours-nodict --clean
python probes/probe_v4_formal_audit.py --dataset shoes     --run shoes-v41-ours      --clean
```
