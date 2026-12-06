# CIR · SR-LKA

SR-LKA 冻结 Qwen3-VL-Embedding-2B，根据参考图和修改文字预测目标图的表示。FashionIQ 与 CIRR 使用同一套方法和超参数，各自在训练集拟合。图文输入和末位向量的读取沿用 [Qwen 官方实现](https://github.com/QwenLM/Qwen3-VL-Embedding/blob/main/src/models/qwen3_vl_embedding.py)。

## 环境与模型

本项目的命令在服务器的 `CIR_code/` 下执行。Qwen 权重放到 `../Qwen/`，数据和实验产物放到 `../CIR_data/`。

已部署的 AutoDL 实例可从登录目录直接进入：

```bash
cd autodl-tmp/CIR_code
conda activate cir
source /etc/network_turbo
git pull --ff-only
```

首次部署时安装依赖并下载模型。

```bash
conda create -n cir python=3.12 -y
conda activate cir
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt

hf download Qwen/Qwen3-VL-Embedding-2B --local-dir ../Qwen/Qwen3-VL-Embedding-2B
```

第 3 节还需要 DINOv3 权重。首次部署且已获得模型访问权限时，运行以下命令。

```bash
hf download facebook/dinov3-vitl16-pretrain-lvd1689m --local-dir ../DINO/dinov3-vitl16-pretrain-lvd1689m
```

仅复现历史候选核验和目标描述实验时，额外下载以下两个模型。

```bash
hf download Qwen/Qwen3-VL-Reranker-2B --local-dir ../Qwen/Qwen3-VL-Reranker-2B
hf download Qwen/Qwen3-VL-4B-Instruct --local-dir ../Qwen/Qwen3-VL-4B-Instruct
```

### 原版 COMBINER 的 CLIP 权重

复现 COMBINER 时，在**作者仓库根目录**（原版 `train.py` 所在目录）执行。FashionIQ 和 CIRR 共用这份 OpenCLIP ViT-H/14 初始权重。[原版加载代码](https://github.com/iLearn-Lab/TIP26-COMBINER/blob/4feab4c9af99c4db6f0c24bcba4a32990806fc95/train.py#L96)

```bash
hf download laion/CLIP-ViT-H-14-laion2B-s32B-b79K open_clip_pytorch_model.bin \
  --local-dir ./Pretrain_Model/CLIP-ViT-H-14-laion2B-s32B-b79K
```

## 数据准备

在 `CIR_code/` 下执行。HF 已下载到 `../CIR_data/datasets/cir_dataset/` 时，只运行第二行。

```bash
hf download BUAADreamer/cir_dataset --repo-type dataset --local-dir ../CIR_data/datasets/cir_dataset
python prepare.py --dataset both --data-root ../CIR_data/datasets
```

脚本将标注和图片整理到下列目录。两个数据集均通过 SHA-256 核对后，删除源压缩包。中断后重跑第二行即可。

```text
CIR_data/datasets/
├── FashionIQ/
│   ├── captions/
│   │   ├── cap.dress.[train | val | test].json
│   │   ├── cap.toptee.[train | val | test].json
│   │   └── cap.shirt.[train | val | test].json
│   ├── image_splits/
│   │   ├── split.dress.[train | val | test].json
│   │   ├── split.toptee.[train | val | test].json
│   │   └── split.shirt.[train | val | test].json
│   ├── dress/
│   │   └── B000ALGQSY.jpg, B000AY2892.jpg, …
│   ├── shirt/
│   │   └── B00006M009.jpg, B00006M00B.jpg, …
│   └── toptee/
│       └── B0000DZQD6.jpg, B000A33FTU.jpg, …
└── CIRR/
    ├── train/
    │   └── [0 | 1 | 2 | …]/
    │       └── train-10108-0-img0.png, train-10108-0-img1.png, …
    ├── dev/
    │   └── dev-0-0-img0.png, dev-0-0-img1.png, …
    ├── test1/
    │   └── test1-0-0-img0.png, test1-0-0-img1.png, …
    └── cirr/
        ├── captions/
        │   └── cap.rc2.[train | val | test1].json
        └── image_splits/
            └── split.rc2.[train | val | test1].json
```

## 运行

首次部署可用两条训练样本核对官方模型、项目基线和完整方法初始化时的向量。终端打印最大绝对误差和余弦相似度。

```bash
python check_model.py --dataset cirr --data-root ../CIR_data/datasets --model-path ../Qwen/Qwen3-VL-Embedding-2B
```

每个阶段分别给出 FashionIQ 和 CIRR 命令，默认八卡、全量。单卡将 `--nproc_per_node=8` 改为 `--nproc_per_node=1`。小样本调试可用 `--run debug --limit 96`。CIRR 官网提交用 `--split test1 --limit 0`，覆盖全部 4,148 条查询。

### 1. 评测原始 2B 模型

```bash
python -m torch.distributed.run --standalone --nproc_per_node=8 -- evaluate.py \
  --dataset fashioniq --split val --mode base --run main --limit 0 --batch-size 8 \
  --model-path ../Qwen/Qwen3-VL-Embedding-2B --data-root ../CIR_data/datasets --output-root ../CIR_data/runs

python -m torch.distributed.run --standalone --nproc_per_node=8 -- evaluate.py \
  --dataset cirr --split test1 --mode base --run main --limit 0 --batch-size 8 \
  --model-path ../Qwen/Qwen3-VL-Embedding-2B --data-root ../CIR_data/datasets --output-root ../CIR_data/runs
```

FashionIQ 验证分数保存在 `../CIR_data/runs/fashioniq/main/eval/base/val/all/metrics.json`。CIRR 在 `../CIR_data/runs/cirr/main/eval/base/test1/all/` 生成 `recall.json`（全库）和 `recall_subset.json`（组内）。将这两个文件下载到本地，分别提交到 [CIRR 官网](https://cirr.zheyuanliu.me/how-to) 获取原始模型的测试分数。

### 2. 普通 LoRA + InfoNCE 微调

在 `CIR_code/` 下运行。默认给语言解码器全部 28 层的 Q/K/V/O 和 Gate/Up/Down 加 LoRA，共 196 处，秩 8、alpha 16，训练 8,716,288 个参数。视觉编码器和原始权重冻结。查询和图库共享 LoRA，每步用全局 32 对样本计算查询到目标图的 InfoNCE。两个数据集分别训练 3 轮。[ms-swift 同系列 embedding 微调示例](https://github.com/modelscope/ms-swift/blob/main/examples/train/embedding/qwen3/qwen3_vl_emb.sh)

**FashionIQ**　训练完成后评测 val，与步骤 1 的 base 比较。

```bash
python -m torch.distributed.run --standalone --nproc_per_node=8 -- train.py \
  --dataset fashioniq --mode plain_lora --lora-targets all-linear --run main --limit 0 --epochs 3 --global-batch 32 --encoder-microbatch 4 \
  --lora-rank 8 --lora-alpha 16 --lora-lr 2e-5 --temperature 0.05 --warmup-ratio 0.05 --save-every 50 \
  --model-path ../Qwen/Qwen3-VL-Embedding-2B --data-root ../CIR_data/datasets --output-root ../CIR_data/runs

python -m torch.distributed.run --standalone --nproc_per_node=8 -- evaluate.py \
  --dataset fashioniq --split val --mode plain_lora --lora-targets all-linear --run main --limit 0 --batch-size 8 \
  --model-path ../Qwen/Qwen3-VL-Embedding-2B --data-root ../CIR_data/datasets --output-root ../CIR_data/runs
```

看 `../CIR_data/runs/fashioniq/main/eval/plain_lora_all_linear/val/all/comparison.md`。同一 `main` 下已有匹配的 base 结果时，`Run − native (pp)` 逐列给出 Dress、Shirt、Tops & Tees 和三类平均 R@10、R@50 的变化（百分点）。

**CIRR**　训练时开启解码层激活重算，保留全局 32 对样本计算 InfoNCE。训练完成后导出 test1。

```bash
python -m torch.distributed.run --standalone --nproc_per_node=8 -- train.py \
  --dataset cirr --mode plain_lora --lora-targets all-linear --run main --limit 0 --epochs 3 --global-batch 32 --encoder-microbatch 4 --checkpoint-decoder \
  --lora-rank 8 --lora-alpha 16 --lora-lr 2e-5 --temperature 0.05 --warmup-ratio 0.05 --save-every 50 \
  --model-path ../Qwen/Qwen3-VL-Embedding-2B --data-root ../CIR_data/datasets --output-root ../CIR_data/runs

python -m torch.distributed.run --standalone --nproc_per_node=8 -- evaluate.py \
  --dataset cirr --split test1 --mode plain_lora --lora-targets all-linear --run main --limit 0 --batch-size 8 \
  --model-path ../Qwen/Qwen3-VL-Embedding-2B --data-root ../CIR_data/datasets --output-root ../CIR_data/runs
```

从 `../CIR_data/runs/cirr/main/eval/plain_lora_all_linear/test1/all/` 下载 `recall.json` 和 `recall_subset.json`，手动提交 CIRR 官网。按步骤 5 登记返回的分数后，查看同目录的 `comparison.md`。

权重、续训断点和 InfoNCE 曲线在 `../CIR_data/runs/<dataset>/main/train/plain_lora_all_linear/`。中断后重跑原命令即可。若要训练或评测旧的全 28 层四投影配置，把训练、评测命令都改为 `--lora-targets attention`，产物沿用原 `plain_lora/` 目录。

单卡把进程数改为 1，保持全局 batch 为 32。FashionIQ 显存紧张时也可加 `--checkpoint-decoder`。开启重算后若仍超显存，把 `--encoder-microbatch` 从 4 调到 2。

### 3. 训练与评测 SR-LKA（短指令版）

这是两库均有正式成绩的最佳 SR-LKA 版本。冻结 Qwen3-VL-Embedding-2B 和 DINOv3-L/16，分别在两库训练检索头。归档权重在 FashionIQ val 的宏 R@10 / R@50 为 **59.00 / 79.30**，CIRR val 的 Avg 为 **79.42**，CIRR 官方 test1 的 Avg 为 **78.362**。

**直接评测。** 在 `CIR_code/` 运行。准备原始数据、上面两个主干的权重，以及对应数据集的完整权重目录 `../CIR_data/runs/<dataset>/sr_lka_short_readout/train/sr_lka/`。以下命令依次评测两个验证集，并生成 CIRR 盲测提交文件。

```bash
python -m torch.distributed.run --standalone --nproc_per_node=2 --module sr_lka.platonic.short_inference --dataset fashioniq --split val --runs ../CIR_data/runs
python -m torch.distributed.run --standalone --nproc_per_node=2 --module sr_lka.platonic.short_inference --dataset cirr --split val --runs ../CIR_data/runs
python -m torch.distributed.run --standalone --nproc_per_node=2 --module sr_lka.platonic.short_inference --dataset cirr --split test1 --runs ../CIR_data/runs
```

结果在 `../CIR_data/runs/<dataset>/sr_lka_short_readout/eval/short_readout/`。验证指标见 `val/all/complete.json`。CIRR 的 `test1/all/recall.json` 和 `recall_subset.json` 分别用于官网全库和组内评测。

**从头训练。** 已有上述权重可跳过。两条命令分别重建各库的训练缓存、检索头与权重包。单卡把训练的 `--gpus 2` 和评测的 `--nproc_per_node=2` 都改为 1。

```bash
python -m sr_lka.train_readout --dataset fashioniq --method short --gpus 2 --runs ../CIR_data/runs
python -m sr_lka.train_readout --dataset cirr --method short --gpus 2 --runs ../CIR_data/runs
```

**可复用资产（先看这张表，已经有的不要重抽）。** 所有大块中间产物都放在 `../CIR_data/assets/`，按主干分两棵树；`{库}` 取 `cirr` 或 `fashioniq`。历史脚本里写的 `runs/_checks/platonic_*` 现在都是指向这里的符号链接，不用改代码也能继续跑。

Qwen3-VL-Embedding-2B 的 hidden states（`assets/qwen/`，合计约 150 G）。视觉和文本都按位置取，不池化。

| 内容 | 位置 | 格式 | 备注 |
|---|---|---|---|
| 视觉 28 层（末层） | `final_state/{库}/`（`images/`、`queries/`） | bf16 / 2048 | CIRR 91 G、FIQ 24 G |
| 视觉 14 层，训练 | `visual_patches/{库}/train/` | fp16 / 2048，分片 | CIRR 67 G / FIQ 13 G，均已完成 |
| 视觉 14 层，验证 | `visual_patches/{库}/val/layer-14.pt` | fp16 / 2048 | 带 `lengths.pt` |
| 视觉 7 层 | `visual_patches/{库}/val/layer-7.pt` | fp16 / 2048 | 训练侧只有 CIRR |
| 文本 28 层 | `text_layer28/{库}/{train,val}/packed.pt` | bf16 / 2048 | — |
| 文本 14 层 | `text_layer14/{库}/{train,val}/all/queries/` | bf16 / 2048 | — |
| 文本 7 层 | — | — | **缺** |
| 任务指令双层词 token | `edit_tokens/{库}/{train,val}/` | fp16 / **192** | 已投影，词头按 192 接 |
| 任务指令查询向量 | `task_intent/{库}/{train,val}/vectors.pt` | fp32 / 2048 | — |
| 短指令查询向量 | `prompt_agreement/short_queries/{库}/` | fp32 / 2048 | — |
| 原生查询向量 | `native_queries/{库}/queries/` | fp32 / 2113 | 2048 + 64 + 1 |
| 属性槽码本与槽 | `attribute_slots/{库}/` | fp16 / 2048 × 32 | 仅 CIRR |

DINOv3 ViT-L/16（`assets/dino/`，合计约 4.9 G）。原生 patch 是 224×224 正方形缩放的 14×14 网格，已投到训练集 PCA-192。

| 内容 | 位置 | 格式 | 备注 |
|---|---|---|---|
| 稠密 patch | `patches/{库}/{train,val}/patches.f16` | fp16 / PCA-192 | 每图 196 个，配 `complete.json` 影像序 |
| PCA 基 | `patches/{库}/basis/projection.pt` | fp32 | 只在训练集拟合 |
| CLS 与区域向量 | `regions/{库}/` | fp32 | — |

**还缺一项。**

**第 7 层文本 token**（两库 train+val，约 3 G）。`scope_patches` 目前只落视觉，抽它要在同一次图文联合 forward 里顺带存 `text`。视觉侧四个划分（两库 × train/val）都已抽完，合计约 105 G，逐图网格已与缓存 token 数对账通过（`python -m scver.check_grid --dataset {库} --split {划分}`）。

**抽取命令。** 抽的是冻结 Qwen3-VL-Embedding-2B 第 7、14 个 block 的完整视觉 token，不截断、不池化、全 2048 维，**fp16** 落盘（`values.half()`，比全精度省一半字节，读出训练与评测直接按 fp16 读回）。产物落到 `assets/qwen/visual_patches/<dataset>/train/`（旧路径 `runs/_checks/platonic_scope_patches/<dataset>/train/` 是指向它的符号链接），512 图一片，中断重跑自动跳过已有分片。图序取自 `assets/dino/patches/<dataset>/train/complete.json`，先有它才能抽。

```bash
# CIRR 训练集：16,742 图，7+14 两层共 67 G（已完成）
python -m torch.distributed.run --standalone --nproc_per_node=2 --module sr_lka.platonic.scope_patches --dataset cirr --split train --runs ../CIR_data/runs
# FashionIQ 训练集：25,136 图，只抽 14 层约 13 G（已完成）
python -m torch.distributed.run --standalone --nproc_per_node=1 --module sr_lka.platonic.scope_patches --dataset fashioniq --split train --layers 14 --images-from native --runs ../CIR_data/runs
```

FashionIQ 这里必须用 `--images-from native`（抽整个训练图库），不能用 `--images-from refs`：SCVER 的候选侧需要正例和自然负例的视觉证据，只抽参考图会让候选缺证据。

末层不在这里抽：训练集末层 patch 已存在 `../CIR_data/runs/<dataset>/main/cache/sr_lka/layer-28/all/raw/`，确需在末层训练才加 `--final`。验证集三层（7/14/final，27 G）在 `_checks/platonic_val_patches/`，不需要重抽。

训练校准曲线在 `../CIR_data/runs/_checks/platonic_short_readout/<dataset>/calibration.png`。历次方法、分项指标和分析目录见项目工作区的 `../CIR_research/record/SR-LKA实验交接.md`。

### 4. 评测 SR-LKA

```bash
python -m torch.distributed.run --standalone --nproc_per_node=8 -- evaluate.py \
  --dataset fashioniq --split val --mode sr_lka --run sr_lka_native_location --limit 0 --batch-size 8 \
  --model-path ../Qwen/Qwen3-VL-Embedding-2B --data-root ../CIR_data/datasets --output-root ../CIR_data/runs

python -m torch.distributed.run --standalone --nproc_per_node=8 -- evaluate.py \
  --dataset cirr --split test1 --mode sr_lka --run sr_lka_native_location --limit 0 --batch-size 8 \
  --model-path ../Qwen/Qwen3-VL-Embedding-2B --data-root ../CIR_data/datasets --output-root ../CIR_data/runs
```

FashionIQ 的 `eval/sr_lka/val/all/` 保存 `metrics.json`、`comparison.md` 和检索示例。CIRR 的 `eval/sr_lka/test1/all/` 保存提交官网的 `recall.json` 与 `recall_subset.json`。评测的 `--limit` 只限制查询数，候选图库按原协议保留。首次评测用冻结的 Qwen 编码该划分的图库，并缓存每张图的 2,113 维检索向量。相同权重可复用图库缓存。

**查看 CIRR 验证集错例**　用同一份 SR-LKA 权重评测 `val`。4,181 条查询都有标注目标，可以检查全图库和组内排名。

```bash
python -m torch.distributed.run --standalone --nproc_per_node=8 -- evaluate.py \
  --dataset cirr --split val --mode sr_lka --run sr_lka_native_location --limit 0 --batch-size 8 \
  --model-path ../Qwen/Qwen3-VL-Embedding-2B --data-root ../CIR_data/datasets --output-root ../CIR_data/runs

python -m sr_lka.review_val --run-dir ../CIR_data/runs/cirr/sr_lka_native_location/eval/sr_lka/val/all \
  --data-root ../CIR_data/datasets
```

分数在 `../CIR_data/runs/cirr/sr_lka_native_location/eval/sr_lka/val/all/metrics.json`。下载同目录的 `error_review/index.html`，可离线按排名、指令或查询 ID 筛选，并排查看参考图、模型第一名和标注目标。

### 5. 登记 CIRR 官网分数

拿到官网分数后，在 `CIR_code/` 下把对应命令中的占位符换成该模型的百分数。每次登记会在对应目录写入 `official_metrics.json` 并更新 `comparison.md`。

```bash
python report.py --run-dir ../CIR_data/runs/cirr/main/eval/base/test1/all \
  --global-recall R1 R5 R10 R50 --subset-recall RS1 RS2 RS3

python report.py --run-dir ../CIR_data/runs/cirr/main/eval/plain_lora_all_linear/test1/all \
  --global-recall R1 R5 R10 R50 --subset-recall RS1 RS2 RS3

python report.py --run-dir ../CIR_data/runs/cirr/sr_lka_native_location/eval/sr_lka/test1/all \
  --global-recall R1 R5 R10 R50 --subset-recall RS1 RS2 RS3
```

### 6. 端到端轻 LoRA（`cir2/`，当前主线）

上面 1–5 是冻结主干那条线（现在是对账用的参照系）。`cir2/` 是当前主线：**尾部若干层 attention 加 LoRA，前段 detach 以省掉反向与激活**，单卡可训；读出模块与 LoRA 同一次反向，不分阶段。

```bash
cd CIR_code && conda activate cir
python -m cir2.selftest    # 纯 CPU，40 秒

# 池化基线（尾部 14 层、1.6M 参数）
python -m cir2.train --dataset fashioniq --category dress --run b14_e3 \
  --blocks 14 --batch 16 --epochs 3 --max-pixels 1024 --queue 0 --save-every 0

# 残差位移（direction 零初始化，起点精确等于上面的基线）
python -m cir2.train_factor --dataset fashioniq --category dress --run f_r3 \
  --blocks 14 --batch 16 --epochs 3 --max-pixels 1024 --score residual --width 512 \
  --lambda-gate 0.1 --lambda-orth 0.05 --lambda-ti 1.0 --save-every 0
```

`--category all` 三类联合训练，评测按类各自排名后取宏平均（跨类候选在损失里屏蔽）。产物在 `../CIR_data/runs/cir2/{数据集}_{类别}/{run}/`。

FashionIQ **dress 单类**实测（R@10 / R@50）：

| 配置 | 层 | 参数量 | R@10 | R@50 |
|---|---|---:|---:|---:|
| 冻结 + 朴素读出 | — | 0 | 29.85 | 51.76 |
| 池化，3 epoch | 14 | 1.6M | 48.19 | 71.54 |
| 池化，6 epoch | 14 | 1.6M | 49.83 | 72.48 |
| 池化，3 epoch | 28 | 3.2M | 49.58 | 72.29 |
| 残差位移，3 epoch | 14 | 6.4M | 48.54 | 71.94 |
| 因子读出替换池化 | 14 | 9.0M | 25.53 | 52.60 |

三条已经测死的路：负例规模（31 → 527 只差 0.55）、从零重建表示（−23 点，更宽更差）、继续加 LoRA 层（14 → 28 无增益）。细节和六个复现坑见[实验交接](../CIR_research/record/SR-LKA实验交接.md)的「2026-12-06 深夜」一节。

`--max-pixels` 的单位是 32×32 的图像块数，且 `cir2/budget.py` 会按**峰值行**估算显存并直接拒绝过大的 batch：FashionIQ 图像中位 143k 像素，CIRR 中位 347k、最大 21M，同一个 `batch 16 + 1024` 在前者是 12 G、在后者约需 80 G。

## 诊断入口（不训练，只用已有缓存）

三个脚本，产物都在 `../CIR_data/runs/_checks/`。都不改评测口径（`metrics.PROTOCOL`）。

```bash
# 组内自适应融合 + 恒定抬升对照（CIRR）
python -m sr_lka.verify.gate --dataset cirr --switch

# 参考图恒等项：有符号扫描 / 短名单重排 / 逐查询自适应 / 恒等邻域重排（两库）
python -m sr_lka.verify.locality --dataset cirr
python -m sr_lka.verify.locality --dataset fashioniq

# 错例分层：同参考图兄弟图 vs 别的参考图、目标可达名次、分数差（两库）
python -m sr_lka.verify.failure_profile --dataset cirr
python -m sr_lka.verify.failure_profile --dataset fashioniq
```

三条已经定下来的结论（细节见 `../CIR_research/record/2026.12.05_身份污染与候选池泄露.md`）：

1. **别用候选池**。CIRR 的标注保证答案在"与参考图同组的 6 张"里，把这 6 张整体等量抬分，R@1 从 51.4 涨到 75.2、Rs@1 一动不动。任何"整组抬升 / 整组换分"的规则（z 融合、歧义切换）涨的都是这个，不是检索能力，FashionIQ 上也没有对应结构。
2. **可用的是逐查询身份去污染**：`s - gamma * <q_native, x_r> * <x_c, x_r>`，γ=0.2 时 CIRR R@1 51.40→52.55、R@5 持平、Rs@1 76.70→78.69、Avg 79.40→80.39。FashionIQ 无效（无组结构），不能当两库通用方法。
3. **两库错例性质相反**：CIRR 97.7% 的目标在前 50 名内（纯排序问题，但错例里 75.5% 是被别的参考图的图压住）；FashionIQ 20.7% 的目标在前 50 名外（召回问题，Dress 最差 25.6%），top-K 重排碰不到这部分。

## 双判决读出（在已发布短读出之上，零训练）

归档的 `rankings` 只有目标的全局名次和 top1，**没有候选分数矩阵**，所以任何"在父排序之上重排"都无从下手。`short_inference --export` 把查询侧三路向量与图库矩阵一并落盘，父排序于是可以精确写成一次内积：

```
s(c) = ⟨[(1−w)·nq, w·qt, αw·dq], [n_c, t_c, x_c]⟩      w = task_weight, α = short_fraction
```

有了这个式子，全库判决和组内判决可以各用各的读法：

- **全库**：`s − γ⟨nq,n_r⟩⟨x_c,x_r⟩`，压掉"与参考图自身最像"的那部分（参考图不可能是答案）。
- **组内**：`q⊥ = q − β⟨q,c_r⟩c_r/‖c_r‖²`，6 张同组图里身份项退化为常数，只留变化量。

```bash
# 1) 导出父排序（CIRR 若原生查询缓存已丢，加 --clean-queries --accept-reference-drift；
#    FashionIQ 的缓存完好，不要加，否则会失去 exact_validation_rows 的对账）
python -m sr_lka.platonic.short_inference --dataset cirr --split val --clean \
  --export ../CIR_data/runs/scver/parent_export/cirr
python -m sr_lka.platonic.short_inference --dataset fashioniq --split val --clean \
  --export ../CIR_data/runs/scver/parent_export/fashioniq

# 2) 还原校验：全局名次必须与归档逐条一致，指标必须逐项相等，否则后面的数都不算
python -m scver.layered --dataset cirr --stage check

# 3) 参数扫描与交叉拟合（三折按参考图分组，两个判决各自独立选参，只报外折）
python -m scver.layered --dataset cirr --stage decontam --gamma 0.5
python -m scver.layered --dataset cirr --stage orth --mode native --beta 1.0
python -m scver.layered --dataset cirr --stage crossfit2 --select rk
```

CIRR val 结果（4181 条，整库 2297）：父排序锚点 `51.33 / 82.09 / 76.61 / 79.35`，交叉拟合后 `52.26 / 82.13 / 80.53 / 81.33`（R@1 / R@5 / Rs@1 / Avg）。全程零训练、主干冻结。细节与机制读数见 `../CIR_research/record/2026.12.06_父排序还原与双判决读出.md`。

两个实现约束：`layered` 必须按类别批量做矩阵乘（逐查询会把 59MB 候选矩阵重读 4181 次，一轮二十多分钟）；备份 `_checks` 下的符号链接要用 `cp -rL`。

## 组合器模块（仅 CIRR，槽位缓存已完成）

现有链路的"方法"是一个池化向量加三个拟合标量，没有组合模块。COMBINER 用的是属性原型（SAA 聚合）+ 槽位门控融合。这条线把冻结主干第 14 层的 token 按共享属性码本聚成 32 个槽，组合在槽层面做。

```bash
python -m sr_lka.combiner.slots --dataset cirr --split train --slots 32
python -m sr_lka.combiner.slots --dataset cirr --split val   --slots 32
```

产物：`../CIR_data/runs/_checks/combiner_slots/cirr/{codebook.pt,train/slots.pt,val/slots.pt}`。当前只到槽位缓存，组合器与训练还没接；FashionIQ 训练集缺 7/14 层视觉 patch，暂不支持。

## COMBINER 官方代码复现

以下命令均在 **`TIP26-COMBINER/`** 下执行，数据和结果放在同级的 `../CIR_data/`。[作者仓库](https://github.com/iLearn-Lab/TIP26-COMBINER)

**环境**　使用已装好 PyTorch 的 `combiner_env` 和前文准备的 OpenCLIP 权重。其余依赖首次运行时安装一次。

```bash
conda activate combiner_env

python -m pip install \
  "transformers==4.30.2" "open_clip_torch==2.24.0" "timm==0.9.12" \
  "faiss-cpu==1.7.4" "numpy==1.24.4" "Pillow==10.4.0" \
  "ftfy==6.1.3" tqdm setproctitle "git+https://github.com/openai/CLIP.git" \
  -i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn
```

**FashionIQ 训练前**，下载以下三个 JSON，保留原文件名，放入 `../CIR_data/datasets/FashionIQ/captions/`。[correction_dict_dress.json](https://raw.githubusercontent.com/iLearn-Lab/TPAMI24-LIMN/7d7bc9b116f594a65ac22457491edf28a88d3c3e/correct_files/correction_dict_dress.json) · [correction_dict_shirt.json](https://raw.githubusercontent.com/iLearn-Lab/TPAMI24-LIMN/7d7bc9b116f594a65ac22457491edf28a88d3c3e/correct_files/correction_dict_shirt.json) · [correction_dict_toptee.json](https://raw.githubusercontent.com/iLearn-Lab/TPAMI24-LIMN/7d7bc9b116f594a65ac22457491edf28a88d3c3e/correct_files/correction_dict_toptee.json)

若图片由本项目的 `prepare.py` 放在 `FashionIQ/{dress,shirt,toptee}/`，执行一次以下命令。图片已在 `resized_image/<类别>/` 时直接训练。

```bash
(
  cd ../CIR_data/datasets/FashionIQ || exit 1
  mkdir -p resized_image
  for c in dress shirt toptee; do
    [ -d "resized_image/$c" ] || ln -s "../$c" "resized_image/$c"
  done
)
```

**训练与验证**　首次创建输出目录用 `mkdir -p ../CIR_data/runs/{fashioniq,cirr}/combiner/train`。数据路径保留末尾的 `/`。

```bash
python train.py --dataset fashioniq --fashioniq_path ../CIR_data/datasets/FashionIQ/ \
  --model_dir ../CIR_data/runs/fashioniq/combiner/train

python train.py --dataset cirr --cirr_path ../CIR_data/datasets/CIRR/ \
  --model_dir ../CIR_data/runs/cirr/combiner/train
```

**FashionIQ 验证结果（val）**　训练时每轮自动评测 dress、shirt、toptee，按三类平均 R@10 选最佳轮。训练结束后，在 `TIP26-COMBINER/` 下直接查看该轮各类别的 R@1、R@10 和 R@50。

```bash
python -m json.tool ../CIR_data/runs/fashioniq/combiner/train/metrics_best.json
```

**CIRR 测试（test1）**　CIRR 训练完成后，在 `TIP26-COMBINER/` 用作者的脚本生成官网提交文件。

```bash
python cirr_test_submission.py ../CIR_data/runs/cirr/combiner/train
```

脚本离线为每个权重导出两份 JSON，保存在 `../CIR_data/runs/cirr/combiner/train/`。按 `train.log` 中验证集七项召回之和选最佳轮（文件编号 `N` 从 0 开始）。只下载该轮的两个文件到本地，手动提交到 [CIRR 官网](https://cirr.zheyuanliu.me/how-to)。

| 下载文件 | 官网指标 |
| --- | --- |
| `CIRR_pred_ranks_recallmodel_epoch_N.json` | `recall`（全库） |
| `CIRR_pred_ranks_recall_subsetmodel_epoch_N.json` | `recall_subset`（组内） |

<details>
<summary>CIRR 数据路径排查</summary>

- CIRR 训练从 `CIRR/captions/` 和 `CIRR/image_splits/` 读标注。若两者位于 `CIRR/cirr/`，执行 `ln -sr -t ../CIR_data/datasets/CIRR ../CIR_data/datasets/CIRR/cirr/{captions,image_splits}`。
- CIRR 测试脚本固定从 `./data/CIR_data/cirr_data/CIRR/` 取数据。若该入口缺失，执行 `mkdir -p data/CIR_data/cirr_data` 和 `ln -srT ../CIR_data/datasets/CIRR data/CIR_data/cirr_data/CIRR`。

</details>
