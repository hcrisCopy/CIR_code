# CIR_code (V4.1 — PPDS-CIR)

**面向组合图像检索的近邻分区双空间框架（Proximity-Partitioned Dual-Space Decomposition for CIR, PPDS-CIR）**：单阶段端到端训练、静态双向量离线图库索引（零逐候选交叉编码、零二阶段重排）、CIRR / FashionIQ (`--no-dict`) / Shoes **100% 统一超参**。

核心由三部分组成：
- **`DAE`（主分空间 · 解耦有符号重加权与静态枢纽校准）**：CLIP-ViT-H/14（解冻视觉顶 16/32 层 + 全文本塔）配 256-Patch 文本交互与 12 个带去相关正则的槽（$w_r f + (w_m + \delta_m - e_r \frac{f^\top m}{\|m\|^2})m$），联合防复读双向 `[targets | refs]` InfoNCE、软关系 KL 蒸馏、视觉邻域难批/WRF，并在建库期用训练集查询流形预计算静态枢纽偏置，输出经静态枢纽偏置校准的语义编辑主分 $C(q,j)=q_c^\top v_j-\beta b_j$（$\beta=0.50$）。
- **`WVER`（第二路锚点 · 冻结视觉特征 ZCA 白化）**：在微调前单向量冻结视觉特征（默认 `DINOv3-ViT-L/16`，可复用同一 `best.pt` 检查点在推理期零重训切换为微调前 `Frozen CLIP-ViT-H/14` 或 `DINOv2-ViT-L/14`）上用训练集闭合拟合正则 ZCA 白化（$\varepsilon=0.05$，耗时 `<0.5s`，自动缓存至 `derived/`，零 val/test 泄漏）；由 `stop-grad` 文本门控 $\gamma(T)$ 在批内 Top-8 难负例上自校准保真强度（训练期门控用 DINO）。
- **`SPUV`（逐候选近邻加权与相对位移）**：定义候选与参考图的相似度 $p_j=\mathrm{clip}(v_r^\top v_j, 0, 1)$ 及两套端点分 $U_j=C_j+\gamma(T)P_j$、$V_j=C_j+\alpha_E E_j$，最终打分 $S_j=(1-p_j)U_j+p_j V_j$。对目标 $t$ 与竞争者 $f$ 有精确分差分解 $\Delta S = [(1-\bar{p})\Delta U + \bar{p}\Delta V] + \Delta p(\bar{V}-\bar{U})$。借 $P_{B(T)}^2=P_{B(T)}$，位移项化简为单向量点积 $E_j=\hat{d}_T^\top v_j-\hat{d}_T^\top v_r$（注：去掉 SVD 仅用秩-1 `EOS-only` 的 3-Seed 均值为 `83.78 / 69.40 / 75.36 / 65.32`，与 SVD 版几乎一致）。

$$S(q, j) = (1 - p_j)U_j + p_j V_j = C(q, j) + \gamma(T)(1 - p_j)S_P^{\text{ZCA}}(r, j) + \alpha_E\,p_j\,S_E^{B(T)}(q, r, j)$$

**实测推理与存储成本（RTX 4080, `batch_size=256`，每库首个类别 `2,297 / 3,817 / 4,658` 图，参考特征已缓存，10 轮编码/SVD、20 轮打分中位数）**：
- 离线图库 FP16 存储预算为 **`4,100 B/图`**（`FP16 CLIP 2048B + FP16 ZCA 2048B + FP32 QB 4B`；计时运行时图库张量为 FP32），无逐候选交叉编码、无二阶段重排。
- 查询编码（CLIP-H + DAE）：`5.05–5.44 ms/q`；查询端 $B(T)$ CPU SVD：`1.36–2.13 ms/q`（改用 `EOS-only` 免 SVD）；图库打分 `C` `0.3–0.6 μs/q` → `Full` `1.2–2.0 μs/q`（每条查询摊销增量打分约 **`~1 μs/q`**）；若新参考图未缓存，需额外计算一次冻结 DINOv3（`~3.5 ms/img @ bs=64`）或冻结 CLIP 视觉前向。

> 以下所有命令默认在 `CIR_code/` 目录下、激活 `cir` 环境后执行，全部使用相对路径。单卡 32GB 可完整复现，原生兼容单机八卡 DDP。

## 目录结构

- `CIR_code/`：主方法训练评测核心（`train_v2.py`, `eval_v2.py`, `model_v21.py`, `data_v2.py`, `backbone.py`, `data.py`, `metrics.py`, `assets.py`, `extract.py`, `runtime.py`, `spec.py`）。
- `CIR_code/probes/`：单元测试（`selftest_v21.py`）、冻结 SSL 单向量抽取（`extract_ssl_cls.py`）、官方口径 3-Seed 全量严审（`probe_v41_rigorous_audit.py`）与二审折外 CV / `U/V/S` 翻转分析（`probe_v41_round2_addon.py`），产物写入 `../CIR_data/analysis/`。
- `CIR_code/vis/`：论文可视化出图套件（`generate_all.py`, `plot_fig1..4.py`，输出 300 DPI PNG + 矢量 PDF 至 `../CIR_data/analysis/vis_v41/`）。
- `../CIR_data/pretrained/`：预训练权重目录。
- `../CIR_data/datasets/`：CIRR / FashionIQ / Shoes 原始数据集目录。
- `../CIR_data/assets/`：离线单向量全局资产（`global/`）与自动缓存的训练集 ZCA 白化参数（`derived/`）。
- `../CIR_data/analysis/`：严审 JSON 与论文图表输出目录（与正式训练隔离）。
- `../CIR_data/runs_v2/`：正式训练权重（`best.pt`, `last.pt`）、`history.json`、`curves.png` 与评测结果。

## 1. 环境配置

```bash
conda create -n cir python=3.11 -y
conda activate cir
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

## 2. 预训练权重与离线单向量特征准备

在 `CIR_code/` 下直接下载权重至 `../CIR_data/pretrained/`：

```bash
hf download laion/CLIP-ViT-H-14-laion2B-s32B-b79K \
  --include "config.json" "model.safetensors" "preprocessor_config.json" \
            "tokenizer_config.json" "tokenizer.json" "vocab.json" \
            "merges.txt" "special_tokens_map.json" \
  --local-dir ../CIR_data/pretrained/CLIP-ViT-H-14-laion2B-s32B-b79K

hf download facebook/dinov3-vitl16-pretrain-lvd1689m \
  --local-dir ../CIR_data/pretrained/dinov3-vitl16-pretrain-lvd1689m
```

V4.1 仅需单向量离线资产（输出至 `../CIR_data/assets/<dataset>/global/<split>/{global.f16, cls.f16}`），无需抽取 patch 缓存；训练集 ZCA 白化会在训练或评测首步自动计算（`<0.5s`）并缓存。所有步骤支持断点续跑，加 `--clean` 清理重跑：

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
- `v4_base`：纯 `DAE` 底座（`w/o WVER + SPUV`，不使用任何额外视觉锚点）。
- `v4_plain`：Plain CLIP-ViT-H/14 全局 `[CLS]+[EOS]` 门控残差 MLP 基线（配合 `--one-way-nce --kl-weight 0 --hard-cluster-size 0 --wrf-rho 0`）。
- `v4_no_dae_comp`：`w/o DAE-Composer`（全局 MLP + `DAE-Relations + WVER + SPUV`）。
- `--one-way-nce`：关闭双向 `[targets|refs]` 对比（配合 `--kl-weight 0 --hard-cluster-size 0 --wrf-rho 0` 且评测 `--qb-beta 0` 构成整套关系配方消融 `w/o DAE-Relations`）。

输出目录：`../CIR_data/runs_v2/<dataset>/<run>/train/{best.pt, last.pt, history.json, curves.png}`。支持断点续跑（加 `--clean` 重训），多随机种子改 `--seed 43 / 44`，小样本调试将 `--limit 0 --val-limit 0` 改为正整数（如 `256`）。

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

# 2) FashionIQ 零词典版（fiq-v41-ours-nodict，与 CIRR / Shoes 100% 同超参）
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

# 3) Shoes 正式训练（shoes-v41-ours，与 CIRR / FashionIQ 100% 同超参；注：Shoes 按公开 eval 集选 best.pt）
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

### 单机八卡 DDP（`nproc_per_node=8`，改为 `1` 即单卡调试）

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

`eval_v2.py` 输出至 `../CIR_data/runs_v2/<dataset>/<run>/eval/<tag>/<split>/all/`（含 `metrics.json` 及 CIRR 提交用 `recall.json` / `recall_subset.json`），默认自动读取 checkpoint 元信息；加 `--ssl-field global` 可复用同一 `best.pt` 检查点在推理期零重训切换为微调前 `Frozen CLIP-ZCA` 视觉锚点：

```bash
# 1) CIRR val & 官方 test1 提交包（DINOv3-ZCA 主方法）
python eval_v2.py --dataset cirr --split val   --run cirr-v41-ours --tag best_qb \
  --qb-beta 0.50 --qb-tau 14.0 --qb-size 4096 --qb-mode lse --batch-size 256 --num-workers 8 --limit 0
python eval_v2.py --dataset cirr --split test1 --run cirr-v41-ours --tag best_qb \
  --qb-beta 0.50 --qb-tau 14.0 --qb-size 4096 --qb-mode lse --batch-size 256 --num-workers 8 --limit 0

# 2) CIRR val & test1 推理替换为微调前 Frozen CLIP-ZCA（复用同一 best.pt 检查点，零重训）
python eval_v2.py --dataset cirr --split val   --run cirr-v41-ours --tag best_qb_clipzca \
  --ssl-field global --qb-beta 0.50 --qb-tau 14.0 --qb-size 4096 --qb-mode lse --batch-size 256 --num-workers 8 --limit 0
python eval_v2.py --dataset cirr --split test1 --run cirr-v41-ours --tag best_qb_clipzca \
  --ssl-field global --qb-beta 0.50 --qb-tau 14.0 --qb-size 4096 --qb-mode lse --batch-size 256 --num-workers 8 --limit 0

# 3) FashionIQ val（一次同时输出 15.4k Standard 与 8.6k COMBINER 双协议）
python eval_v2.py --dataset fashioniq --split val --run fiq-v41-ours-nodict --tag best_qb --protocol both \
  --qb-beta 0.50 --qb-tau 14.0 --qb-size 4096 --qb-mode lse --batch-size 256 --num-workers 8 --limit 0

# 4) Shoes val
python eval_v2.py --dataset shoes --split val --run shoes-v41-ours --tag best_qb \
  --qb-beta 0.50 --qb-tau 14.0 --qb-size 4096 --qb-mode lse --batch-size 256 --num-workers 8 --limit 0
```

## 5. 已复现 V4.1 正式实测成绩（100% 官方 `metrics.py` 零误差口径）

### 5.1 四大协议主结果、3-Seed 稳健性与视觉锚点替换

| 基准协议 | 纯 DAE (`v4_base`) | **PPDS-CIR (`s42`, DINOv3-ZCA)** | **3-Seed 均值±样本标准差 (`42/43/44`)** | **复用同检查点 · 推理换 `Frozen CLIP-ZCA`** | **DINOv2-L/14 (独立训练)** |
|---|---:|---:|---:|---:|---:|
| **CIRR `val`** (`R@1 / R@5 / Rs@1 / Avg`) | `56.59 / 85.94 / 81.32 / 83.63` | **`57.28 / 86.08 / 81.58 / 83.83`** | **`83.82 ± 0.01`** | `84.07` (3-seed `83.93 ± 0.12`) | `57.59 / 85.98 / 81.51 / 83.75` |
| **CIRR `test1` 官方盲测** (`R@1 / R@5 / Rs@1 / Avg`) | — | **`56.53 / 85.18 / 81.54 / 83.36`** | — | **`56.10 / 85.08 / 81.47 / 83.28`** | — |
| **FashionIQ `15.4k`** (`15,536`图, 留参考图, 6,016q) | `59.72 / 78.36 / 69.04` | **`59.93 / 79.14 / 69.54`** | **`69.40 ± 0.16`** | `69.80` (3-seed `69.56 ± 0.22`) | `59.92 / 78.94 / 69.43` |
| **FashionIQ `8.6k`** (`8,619`图, 掩参考图, 同6,016q) | `66.46 / 83.98 / 75.22` | **`66.72 / 84.24 / 75.48`** | **`75.36 ± 0.11`** | `75.55` (3-seed `75.55 ± 0.02`) | `66.70 / 84.19 / 75.44` |
| **Shoes `val`** (`4,658`图, 1,761q, 同分查询 147/148/146) | `33.90 / 72.06 / 90.01 / 65.32` | **`34.64 / 72.17 / 89.55 / 65.46`** | **`65.26 ± 0.29`** | `65.28` (3-seed RMS `65.25 ± 0.28`) | `34.70 / 72.17 / 89.55 / 65.47` |

- **CIRR `test1` 公开对手对比**：`DINOv3-ZCA`（`83.36`）领先 `MAPNet (ICCV'25, BLIP-2 ViT-G, 83.04)` `+0.32`、领先 `WRF4CIR (ACM MM'26, BLIP-2 ViT-G, 82.96)` `+0.40`（全库 `R@5 -0.27`，同组 `Rs@1 +1.06`）；复用同一 `best.pt` 推理换为微调前 `Frozen CLIP-ZCA`（`83.28`）同样高于两者。

### 5.2 系统消融与同权重 3-Seed 严格反事实对照（官方 `metrics.py` 口径）

| 实验组 | CIRR `val` Avg | FIQ `15.4k` | FIQ `8.6k` | Shoes `val` | 说明 |
|---|---:|---:|---:|---:|---|
| **Plain CLIP-H Baseline** (`v4_plain`, `s42`) | `79.48` | `66.36` | `72.94` | `62.60` | 全局 MLP + 单向 NCE（2×2 消融 `Base`） |
| **Base + Pillar B** (`*-v41-base-b`, `s42`) | `79.56` | `66.69` | `72.78` | `63.43` | 仅开支柱二（同权重 `ab_plain→best`: `+0.37 / +0.59 / +0.12 / +0.62`；R@1/R@10 涨 `+1.15 / +1.05 / +1.59`） |
| **Base + Pillar A** (`v4_base`, `s42`) | `83.63` | `69.04` | `75.22` | `65.32` | 仅开支柱一（`+4.15 / +2.68 / +2.28 / +2.73`） |
| **w/o DAE-Composer** (`v4_no_dae_comp`, `s42`) | `83.27` | `68.21` | `74.48` | `63.49` | 去 12 槽增删组合器 |
| **w/o DAE-Relations** (`s42`) | `78.14` | `67.27` | `73.73` | `63.54` | 整套关系配方消融（单向 NCE + 无 KL/难批/WRF/QB） |
| **Same-ckpt `C`（仅主分, 3-seed）** | `83.70 ± 0.01` | `68.94 ± 0.11` | `75.08 ± 0.11` | `65.28 ± 0.32` | 同权重固定 `QB=0.50` |
| **Same-ckpt `C + P_raw`（全域视觉, 3-seed）** | `83.15 ± 0.10` | `69.33 ± 0.13` | `75.43 ± 0.19` | `65.24 ± 0.31` | CIRR 暴跌 `-0.55` |
| **Same-ckpt `C + E_raw`（全域编辑, 3-seed）** | `84.07 ± 0.16` | `67.93 ± 0.10` | `74.25 ± 0.16` | `64.22 ± 0.26` | FIQ/Shoes 暴跌 `-1.01 ~ -1.06` |
| **Train-Sel Query-Shared Const (3-seed)** | `83.59 ± 0.32` | `69.18 ± 0.24` | `75.28 ± 0.28` | `65.28 ± 0.32` | 训练集选 $(a,b)$，$C+a\gamma P+bE$ |
| **Equal-RMS Query-Shared Const (3-seed)** | `83.32 ± 0.09` | `69.23 ± 0.21` | `75.36 ± 0.22` | `65.25 ± 0.43` | 等 RMS 共享权重（CIRR `Full +0.51`, 3/3 排除零） |
| **Grouped 5-Fold CV (`C+aγP+bE`, 3-seed)** | `84.04 ± 0.33` | `69.28 ± 0.04` | `75.43 ± 0.17` | `65.18 ± 0.36` | CIRR 牺牲全库 `R@1 -1.34`；FIQ/Shoes 选相反区 |
| **Grouped 5-Fold CV (`+c·p`, 3-seed)** | `84.13 ± 0.11` | `69.23 ± 0.11` | `75.43 ± 0.11` | `65.63 ± 0.34` | 显式线性邻近控制：`Full` 胜 FIQ 15.4k，Shoes `+c·p` 更优 |
| **`EOS-only`（秩-1 免 SVD, 3-seed）** | `83.78 ± 0.10` | `69.40 ± 0.12` | `75.36 ± 0.05` | `65.32 ± 0.28` | 与 SVD 版几乎一致，可免去 SVD 延迟 |
| **`TRUE_INVERT_BOTH`（真双端互换, RMS, 3-seed）** | `82.61 ± 0.12` | `69.08 ± 0.08` | `75.19 ± 0.20` | `65.11 ± 0.30` | 4/4 全降（Raw: `83.69 / 67.50 / 73.91 / 64.30`） |
| **`PERM_p_IN_QUERY`（未缩放 Raw 5×, 3-seed）** | `83.18 ± 0.09` | `68.93 ± 0.04` | `75.08 ± 0.12` | `64.86 ± 0.34` | 4/4 全降，避开 RMS 分母争议 |
| **PPDS-CIR Full (`3-seed` / `s42`)** | **`83.82` (`83.83`)** | **`69.40` (`69.54`)** | **`75.36` (`75.48`)** | **`65.26` (`65.46`)** | 统一公式跨库稳健（FIQ 15.4k `Full−C=+0.455`, 3/3 排除零） |

- **3-Seed 额外核验**：
  - **CIRCUS 人审筛选子集（原图库评估）**：CIRR (303q) `54.79 → 56.27 (+1.48)`；FIQ 15.4k (586q) `74.52 → 75.21 (+0.69)`；FIQ 8.6k (586q) `80.58 → 81.16 (+0.58)`。
  - **FIQ 严格零训练/ZCA 重叠子集（`5,545q`）**：`15.4k 69.02 → 69.48 (+0.46)`，`8.6k 75.24 → 75.53 (+0.29)`。
  - **严格 `SameRef_DiffCap_DiffTgt`（零全局回退）**：CIRR (`67.9%`) `+0.46`、FIQ 15.4k (`47.8%`) `+0.30`、FIQ 8.6k `+0.18`、Shoes (`38.1%`) `+0.30`（4/4 全正）。
  - **对称两端不可达 R@1 净胜**：CIRR `26.3 vs 14.0 (+12.3)`、FIQ 15.4k `36.0 vs 31.7 (+4.3)`、FIQ 8.6k `38.3 vs 33.3 (+5.0)`、Shoes `6.7 vs 4.7 (+2.0)`（4/4 净正）。

## 6. 单元测试、3-Seed 严审、二审折外 CV 与论文出图

```bash
# 1) 全变体离线/在线 DDP 单元测试（< 15s）
python probes/selftest_v21.py

# 2) 官方 metrics.py 零误差 3-Seed 全量严审（输出至 ../CIR_data/analysis/v41_rigorous_audit/）
python probes/probe_v41_rigorous_audit.py --dataset cirr      --runs cirr-v41-ours,cirr-v41-ours-s43,cirr-v41-ours-s44 --clean
python probes/probe_v41_rigorous_audit.py --dataset fashioniq --runs fiq-v41-ours-nodict,fiq-v41-ours-nodict-s43,fiq-v41-ours-nodict-s44 --clean
python probes/probe_v41_rigorous_audit.py --dataset shoes     --runs shoes-v41-ours,shoes-v41-ours-s43,shoes-v41-ours-s44 --clean

# 3) 二审折外 5-Fold CV（含 +c·p）、真正跨阈 U/V/S 分解、对称正反例与严去重叠核验（输出至 ../CIR_data/analysis/v41_round2_addon/）
python probes/probe_v41_round2_addon.py --dataset cirr      --runs cirr-v41-ours,cirr-v41-ours-s43,cirr-v41-ours-s44 --clean
python probes/probe_v41_round2_addon.py --dataset fashioniq --runs fiq-v41-ours-nodict,fiq-v41-ours-nodict-s43,fiq-v41-ours-nodict-s44 --clean
python probes/probe_v41_round2_addon.py --dataset shoes     --runs shoes-v41-ours,shoes-v41-ours-s43,shoes-v41-ours-s44 --clean

# 4) DINOv2-ViT-L/14 单向量特征抽取（@336px，训练或评测传入 --ssl-field dinov2_cls）
python probes/extract_ssl_cls.py --dataset cirr --split train --field dinov2_cls --model-path ../CIR_data/pretrained/dinov2-large --resolution 336 --batch-size 128
python probes/extract_ssl_cls.py --dataset cirr --split val   --field dinov2_cls --model-path ../CIR_data/pretrained/dinov2-large --resolution 336 --batch-size 128

# 5) 一键生成全部 4 张论文图（300 DPI PNG + 矢量 PDF -> ../CIR_data/analysis/vis_v41/）
python vis/generate_all.py --from-meta
```
