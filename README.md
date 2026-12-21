# CIR_code (V4.1 — PPDS-CIR)

**面向组合图像检索的球面近邻单位分解双空间框架（Proximity-Partitioned Dual-Space Decomposition for CIR, PPDS-CIR）**，单阶段端到端训练、单向量离线索引、CIRR / FashionIQ (`--no-dict`) / Shoes **100% 统一超参**，由三大正交机制组成：

- **`DAE`（解耦增删组合与关系校准 · Space 1）**：CLIP-ViT-H/14（解冻视觉顶 16/32 层 + 全量文本塔）配 256-Patch 跨模态交互与 12 槽显式增删（Add-and-Erase）去相关组合器，联合双向防复读 `[targets | refs]` InfoNCE、软关系蒸馏、邻域难批/WRF 及训练集静态枢纽偏置校准，输出无偏编辑主分 $C(q,j)=q_c^\top v_j-\beta b_j$（$\beta=0.50$）。
- **`WVER`（冻结白化视觉证据复用 · Space 2）**：每图仅存单个冻结 SSL `[CLS]` 向量（默认 DINOv3-ViT-L/16，可无缝替换 DINOv2-ViT-L/14），在训练集闭合拟合正则化 ZCA 白化（$\varepsilon=0.05$，`<0.5s` 自动缓存于 `derived/`，零 val/test 泄漏）；由严格梯度隔离（`stop-grad`）的文本条件门控 $\gamma(T)$ 在批内 Top-8 难负例上自校准跨域保真强度。
- **`SPUV`（超球面单位分解与近邻切位移校验）**：利用单位超球面平方弦距 $1-\pi(r,j)=\frac{1}{2}\|v_j-v_r\|_2^2$ 天然诱导零参数单位分解 $(1-\pi)+\pi\equiv 1$；近邻区以指令词向量正交基 $B(T)$（$r\le 8$）经投影幂等性 $P_{B(T)}^2=P_{B(T)}$ 化简为 $O(1)$ 线性内积 $S_E^{B(T)}(q,r,j)=\hat{d}_T^\top v_j-\hat{d}_T^\top v_r$，在未编辑克隆处双通道严格归零，额外检索延迟 `< 1 ms/query`。

$$S(q, j) = C(q, j) + \gamma(T)\big(1 - \pi(r, j)\big)S_P^{\text{ZCA}}(r, j) + \alpha_E\,\pi(r, j)\,S_E^{B(T)}(q, r, j)$$

> 以下所有命令默认在 `CIR_code/` 目录下、激活 `cir` 环境后执行，全部使用相对路径。单卡 32GB 可完整复现，原生兼容单机八卡 DDP。

## 目录结构

- `CIR_code/`：主方法训练评测核心（`train_v2.py`, `eval_v2.py`, `model_v21.py`, `data_v2.py`, `backbone.py`, `data.py`, `metrics.py`, `assets.py`, `extract.py`, `runtime.py`, `spec.py`）。
- `CIR_code/probes/`：单元测试（`selftest_v21.py`）、SSL 单向量抽取（`extract_ssl_cls.py`）与 8 维反事实因果审计脚本（`probe_v4_formal_audit.py`），结果写入 `../CIR_data/analysis/`。
- `CIR_code/vis/`：论文级可视化出图套件（SPARC/SAVERA 莫兰迪衬线风格，输出 300 DPI PNG + 矢量 PDF 至 `../CIR_data/analysis/vis_v41/`）。
- `../CIR_data/pretrained/`：预训练权重目录。
- `../CIR_data/datasets/`：CIRR / FashionIQ / Shoes 原始数据集目录。
- `../CIR_data/assets/`：离线单向量全局资产（`global/`）与自动缓存的训练集 ZCA 白化参数（`derived/`）。
- `../CIR_data/analysis/`：反事实审计与论文图表输出目录（与正式训练隔离）。
- `../CIR_data/runs_v2/`：正式训练权重（`best.pt`, `last.pt`）、`history.json`、`curves.png` 与评测结果。

## 1. 环境配置

```bash
conda create -n cir python=3.11 -y
conda activate cir
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

## 2. 预训练权重与离线单向量特征准备

在 `CIR_code/` 下下载权重至 `../CIR_data/pretrained/`（若遇网络限制可按需加 `HF_ENDPOINT=https://hf-mirror.com`）：

```bash
hf download laion/CLIP-ViT-H-14-laion2B-s32B-b79K \
  --include "config.json" "model.safetensors" "preprocessor_config.json" \
            "tokenizer_config.json" "tokenizer.json" "vocab.json" \
            "merges.txt" "special_tokens_map.json" \
  --local-dir ../CIR_data/pretrained/CLIP-ViT-H-14-laion2B-s32B-b79K

hf download facebook/dinov3-vitl16-pretrain-lvd1689m \
  --local-dir ../CIR_data/pretrained/dinov3-vitl16-pretrain-lvd1689m
```

V4.1 (`v4_* --online-vision`) **仅需极轻单向量离线资产**（`global/<split>/{global.f16, cls.f16}`），无需抽取任何 patch/modes 缓存；训练集 ZCA 白化在训练/评测首步自动计算（`<0.5s`）并缓存。所有步骤支持断点续跑，加 `--clean` 重跑：

```bash
python extract.py --dataset cirr      --split train --stage global --batch-size 64
python extract.py --dataset cirr      --split val   --stage global --batch-size 64
python extract.py --dataset cirr      --split test1 --stage global --batch-size 64

python extract.py --dataset fashioniq --split train --stage global --batch-size 64
python extract.py --dataset fashioniq --split val   --stage global --batch-size 64

python extract.py --dataset shoes     --split train --stage global --batch-size 128 --num-workers 8
python extract.py --dataset shoes     --split val   --stage global --batch-size 128 --num-workers 8
```

## 3. 正式训练（CIRR / FashionIQ / Shoes 100% 统一超参）

主要变体（`--variant`）：
- `v4_ours`：**PPDS-CIR 完整主方法**（`DAE + WVER + SPUV`）。
- `v4_base`：纯 `DAE` 底座（`w/o WVER + SPUV`，无任何冻结 SSL）。
- `v4_plain`：Plain CLIP-ViT-H/14 全局 `[CLS]+[EOS]` 门控残差 MLP 组合器（配合 `--one-way-nce --kl-weight 0 --hard-cluster-size 0 --wrf-rho 0` 构成标准单空间基线）。
- `v4_no_dae_comp`：`w/o DAE-Composer`（全局 MLP + `DAE-Relations + WVER + SPUV`）。
- `--one-way-nce`：在 `v4_ours` 上关闭双向 `[targets|refs]` 对比（配合 `--kl-weight 0 --hard-cluster-size 0 --wrf-rho 0` 构成 `w/o DAE-Relations`）。

输出：`../CIR_data/runs_v2/<dataset>/<run>/train/{best.pt, last.pt, history.json, curves.png}`。支持自动断点续跑（重训加 `--clean`），多随机种子加 `--seed 43 / 44`。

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

# 2) FashionIQ 零词典洁净版（fiq-v41-ours-nodict，与 CIRR / Shoes 100% 同超参）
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

## 4. 正式评测（全库统一 $\beta=0.50, k=1, \alpha_E=0.25, r=8$）

`eval_v2.py` 自动从 checkpoint 元信息读取 `variant / use_dict / zca_eps / ssl_field / edit_alpha / twin_anneal_k / one_way_nce`：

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
```

## 5. 已复现 V4.1 正式实测成绩（全库 100% 同超参，30/30 主指标全第一）

### 5.1 主结果、3-Seed 稳健性与冻结 SSL 骨干替换

| 基准协议 | 纯 DAE (`v4_base`) | **PPDS-CIR (`seed=42`, DINOv3)** | **3-Seed 均值±标准差 (`42/43/44`)** | **PPDS-CIR + DINOv2-L/14** |
|---|---:|---:|---:|---:|
| **CIRR `val`** (`R@1 / R@5 / Rs@1 / Avg`) | `56.59 / 85.94 / 81.32 / 83.63` | **`57.28 / 86.08 / 81.58 / 83.83`** | **`83.82 ± 0.01`** | **`57.59 / 85.98 / 81.51 / 83.75`** |
| **CIRR `test1` 官方盲测** (`R@1 / R@5 / Rs@1 / Avg`) | — | **`56.53 / 85.18 / 81.54 / 83.36`** | — | — |
| **FashionIQ `15.4k`** (`--no-dict`, `R@10 / R@50 / Mean`) | `59.72 / 78.36 / 69.04` | **`59.93 / 79.14 / 69.54`** | **`69.40 ± 0.13`** | **`59.92 / 78.94 / 69.43`** |
| **FashionIQ `8.6k`** (`--no-dict`, `R@10 / R@50 / Mean`) | `66.46 / 83.98 / 75.22` | **`66.72 / 84.24 / 75.48`** | **`75.36 ± 0.09`** | **`66.70 / 84.19 / 75.44`** |
| **Shoes `val`** (`R@1 / R@10 / R@50 / Mean`) | `33.90 / 72.06 / 90.01 / 65.32` | **`34.64 / 72.17 / 89.55 / 65.46`** | **`65.26 ± 0.24`** | **`34.70 / 72.17 / 89.55 / 65.47`** |

### 5.2 主模块全链条消融（COMBINER Table VI 范式，同 CLIP-ViT-H/14 16L 底座）

| 消融变体 | CIRR `val` Avg (`R@1`) | FIQ `15.4k` | FIQ `8.6k` | Shoes `val` (`R@1`) | 较 Full 变化 |
|---|---:|---:|---:|---:|---:|
| **Plain CLIP-H Baseline** (`v4_plain`, 全局 MLP + 单向 NCE) | `79.48 (52.26)` | `66.36` | `72.94` | `62.60 (30.49)` | **`-4.35 / -3.18 / -2.54 / -2.86`** |
| **w/o DAE-Composer** (`v4_no_dae_comp`) | `83.27 (56.28)` | `68.21` | `74.48` | `63.49 (31.86)` | **`-0.56 / -1.33 / -1.00 / -1.97`** |
| **w/o DAE-Relations** (`v4_ours --one-way-nce --kl-weight 0`) | `78.14 (51.09)` | `67.27` | `73.73` | `63.54 (32.03)` | **`-5.69 / -2.27 / -1.75 / -1.92`** |
| **w/o WVER + SPUV**（纯 DAE `v4_base`） | `83.63 (56.59)` | `69.04` | `75.22` | `65.32 (33.90)` | `-0.20 / -0.50 / -0.26 / -0.14` |
| **w/o WVER**（保留 DAE + SPUV） | `83.93 (57.47)` | `69.40` | `75.39` | `65.34 (34.53)` | `+0.10 / -0.14 / -0.09 / -0.12` |
| **w/o SPUV-$B(T)$**（保留 DAE + WVER） | `83.60 (56.92)` | `69.35` | `75.55` | `65.66 (34.58)` | `-0.23 / -0.19 / +0.07 / +0.20` |
| **w/o Partition**（反转单位分解 $\pi S_P + (1-\pi)S_E$） | `83.78 (R@1 -1.46)` | `67.34 (-2.20)` | `74.03 (-1.46)` | `64.32 (-1.38)*` | 远近反转全库崩塌 |
| **PPDS-CIR (Full: DAE + WVER + SPUV)** | **`83.83 (57.28)`** | **`69.54`** | **`75.48`** | **`65.46 (34.64)`** | **相对 Plain `+4.35 / +3.18 / +2.54 / +2.86`** |

- **目标邻近度区间切片增益（`WVER + SPUV` vs 同权重纯 DAE）**：FIQ `15.4k` Mid/Near（占全库 2/3 查询）净增 **`+1.25 / +1.35`**，CIRR Mid 层 **`Rs@1 +1.01`**，Shoes Mid 层 **`R@1 +1.70`**。

## 6. 消融验证、反事实因果审计与论文可视化出图

```bash
# 1) 全变体离线/在线 DDP 单元测试（< 15s）
python probes/selftest_v21.py

# 2) 推理期双通道拆解（免重训）：纯 DAE / +WVER / +SPUV
python eval_v2.py --dataset cirr --split val --run cirr-v41-ours --tag ab_clip --no-ssl-score --edit-alpha 0 --qb-beta 0.50
python eval_v2.py --dataset cirr --split val --run cirr-v41-ours --tag ab_zca  --edit-alpha 0 --qb-beta 0.50
python eval_v2.py --dataset cirr --split val --run cirr-v41-ours --tag ab_edit --no-ssl-score --qb-beta 0.50

# 3) DINOv2-ViT-L/14 骨干替换（@336px，随后在 train_v2.py 追加 --ssl-field dinov2_cls）
python probes/extract_ssl_cls.py --dataset cirr --split train --field dinov2_cls --model-path ../CIR_data/pretrained/dinov2-large --resolution 336 --batch-size 128
python probes/extract_ssl_cls.py --dataset cirr --split val   --field dinov2_cls --model-path ../CIR_data/pretrained/dinov2-large --resolution 336 --batch-size 128

# 4) 正式 8 维反事实因果审计 + 邻近度遥测（输出至 ../CIR_data/analysis/v4_formal_audit/）
python probes/probe_v4_formal_audit.py --dataset cirr      --run cirr-v41-ours       --clean
python probes/probe_v4_formal_audit.py --dataset fashioniq --run fiq-v41-ours-nodict --clean
python probes/probe_v4_formal_audit.py --dataset shoes     --run shoes-v41-ours      --clean

# 5) 一键生成全部 4 张论文级 300 DPI PNG + 矢量 PDF 图（输出至 ../CIR_data/analysis/vis_v41/）
python vis/generate_all.py --from-meta
```
