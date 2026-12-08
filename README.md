# CIR · 评测基线

评测链路走官方 CIRR / FashionIQ 协议。本文方法（冻结 CLIP + 冻结 DINOv3，粗排 + 部件级精排）见第 3 节；历史方法的训练代码已移除，可从 git 历史取回。

目录约定：命令都在 `CIR_code/` 下执行；模型权重放 `../Qwen/`，数据和实验产物放 `../CIR_data/`。

## 环境与模型

已部署的 AutoDL 实例可从登录目录直接进入。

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

`requirements.txt` 只覆盖这条 Qwen 评测链路（transformers / qwen-vl-utils / peft / Pillow 等）。历史实验用过的 DINOv3、Qwen3-VL-Reranker-2B、Qwen3-VL-4B-Instruct 不再需要。

### 评测入口

`evaluate.py` 支持两种模式：`base`（冻结的 Qwen3-VL-Embedding-2B）和 `plain_lora`（在该主干上训过 LoRA 的检查点）。冻结模型跑两个数据集：

```bash
# FashionIQ 验证集
python -m torch.distributed.run --standalone --nproc_per_node=8 -- evaluate.py \
  --dataset fashioniq --split val --mode base --run main --limit 0 --batch-size 8 \
  --model-path ../Qwen/Qwen3-VL-Embedding-2B --data-root ../CIR_data/datasets --output-root ../CIR_data/runs

# CIRR test1（产物就是官网提交文件）
python -m torch.distributed.run --standalone --nproc_per_node=8 -- evaluate.py \
  --dataset cirr --split test1 --mode base --run main --limit 0 --batch-size 8 \
  --model-path ../Qwen/Qwen3-VL-Embedding-2B --data-root ../CIR_data/datasets --output-root ../CIR_data/runs
```

产物位置：

- FashionIQ：`../CIR_data/runs/fashioniq/main/eval/base/val/all/metrics.json`，另有 `comparison.md` 与检索示例图。
- CIRR：`../CIR_data/runs/cirr/main/eval/base/test1/all/` 下的 `recall.json`（全库）与 `recall_subset.json`（组内），把这两个提交到 [CIRR 官网](https://cirr.zheyuanli.me/how-to) 取测试分数。

`--limit` 只限制查询数，候选图库始终按协议保留。首次评测会编码该划分的整个图库并缓存每张图的 2,113 维检索向量，同权重可复用。

`plain_lora` 模式用于评测训过的 LoRA 检查点，额外需要 `--lora-targets`：

```bash
python -m torch.distributed.run --standalone --nproc_per_node=8 -- evaluate.py \
  --dataset fashioniq --split val --mode plain_lora --lora-targets all-linear --run main --limit 0 --batch-size 8 \
  --model-path ../Qwen/Qwen3-VL-Embedding-2B --data-root ../CIR_data/datasets --output-root ../CIR_data/runs
```

拿到官网回执后登记，会写入 `official_metrics.json` 并更新 `comparison.md`：

```bash
python report.py --run-dir ../CIR_data/runs/cirr/main/eval/base/test1/all \
  --global-recall R1 R5 R10 R50 --subset-recall RS1 RS2 RS3
```

FashionIQ 目录下的 `test_queries_*.pkl` / `test_targets_*.pkl`（约 12 G）是别的仓库留下的中间产物，本仓库不读，可以删。

## 数据准备

在 `CIR_code/` 下执行。HF 已下载到 `../CIR_data/datasets/cir_dataset/` 时，只跑第二条命令。

```bash
hf download BUAADreamer/cir_dataset --repo-type dataset --local-dir ../CIR_data/datasets/cir_dataset
python prepare.py --dataset both --data-root ../CIR_data/datasets
```

只补一个数据集时用 `--dataset cirr` 或 `--dataset fashioniq`。脚本逐张核对 SHA-256，**只写缺失的文件**：已存在且一致就跳过，不一致直接报错（不会静默覆盖）。中断后重跑第二条即可续上。

整理后的目录与 COMBINER 官方 README 要求的完全一致，可以直接作为 `--cirr_path` / `--fashioniq_path`：

```text
CIR_data/datasets/
├── FashionIQ/
│   ├── captions/cap.{dress,shirt,toptee}.{train,val,test}.json
│   ├── image_splits/split.{dress,shirt,toptee}.{train,val,test}.json
│   ├── dress/B000ALGQSY.jpg, …
│   ├── shirt/B00006M009.jpg, …
│   └── toptee/B0000DZQD6.jpg, …
└── CIRR/
    ├── train/[0 | 1 | 2 | …]/train-10108-0-img{0,1}.png
    ├── dev/dev-0-0-img{0,1}.png
    ├── test1/test1-0-0-img{0,1}.png
    └── cirr/
        ├── captions/cap.rc2.{train,val,test1}.json
        └── image_splits/split.rc2.{train,val,test1}.json
```

验收（数字对不上就是没装对）：

```bash
python - <<'PY'
from data import load_split
for ds, sp in (("cirr", "train"), ("cirr", "val"), ("fashioniq", "train"), ("fashioniq", "val")):
    b = load_split("../CIR_data/datasets", ds, sp)
    print(f"{ds:10s} {sp:5s} queries={len(b.queries):6d} images={len(b.image_paths):6d} "
          f"galleries={ {k: len(v) for k, v in b.galleries.items()} }")
PY
```

期望：`cirr train 28225 / 16939`、`cirr val 4181 / 2297`、`fashioniq train 18000 / 45429`、`fashioniq val 6016 / 8619`。

## 本文方法：冻结 CLIP + 冻结 DINOv3

一句话：**粗排**用一张图一个向量把前 K 张捞出来；**精排**只对这 K 张，按 DINOv3 切出的部件核对"这句话指的那块改了没有"。视觉塔全不动，图库特征全部离线算好，训练只跑文本塔和三个小头。

### 下载模型

```bash
hf download openai/clip-vit-large-patch14-336 --local-dir ../CLIP/clip-vit-large-patch14-336
hf download facebook/dinov3-vitl16-pretrain-lvd1689m --local-dir ../DINO/dinov3-vitl16-pretrain-lvd1689m
```

DINOv3 是自定义商用许可，代码要开源就换 DINOv2（`facebook/dinov2-large`），代价只体现在部件边界精度上。

### 第 1 步：抽特征（离线一次）

抽两样东西，都落在 `../CIR_data/assets/`，按 `<dataset>/<stage>/<split>/` 分目录：

| stage | 内容 | 大小 | 用途 |
|---|---|---|---|
| `global` | CLIP 整图向量 768 + DINOv3 CLS 1024 | 3.5 KB/图 | 粗排全库内积、挖短名单、近重复检查 |
| `part` | 8 个部件 token（8×768，CLIP 空间）+ 8 个部件描述子（8×1024，DINOv3 空间） | 28 KB/图 | 精排的部件匹配与部件路由 |

**不落原始 patch 特征**（CLIP 576×768、DINOv3 441×1024，约 0.9 MB/图，30 倍空间）。它们在抽取脚本里用一次就丢。

```bash
# 训练集先抽 global 全量；part 等第 2 步出了短名单再抽
python -m torch.distributed.run --standalone --nproc_per_node=8 -- extract.py \
  --dataset fashioniq --split train --stage global

# 验证集 / 测试集两个 stage 都要全量（精排会碰到任意候选）
python -m torch.distributed.run --standalone --nproc_per_node=8 -- extract.py \
  --dataset fashioniq --split val --stage global
python -m torch.distributed.run --standalone --nproc_per_node=8 -- extract.py \
  --dataset fashioniq --split val --stage part
```

`--dataset cirr` 时把 `--split` 换成 `train` / `val` / `test1`。中断后重跑同一条命令即可续上（按 512 张一块记完成标记）；改了抽取参数会直接报错，要求 `--clean`。

### 第 2 步：挖训练短名单

训练时不做在线检索。每条查询用 `unit(参考图) + unit(文本)` 这个代理查询，从同类别图库里挖 16 个难负例，存成 JSON；第 1 步的 `part` 只抽这些 id。

```bash
python -m torch.distributed.run --standalone --nproc_per_node=8 -- shortlist.py \
  --dataset fashioniq --negatives 16
```

产物 `../CIR_data/shortlists/fashioniq/train.json`（含 `ids` 字段）。接着只抽这些图的 part：

```bash
python -m torch.distributed.run --standalone --nproc_per_node=8 -- extract.py \
  --dataset fashioniq --split train --stage part \
  --ids-from ../CIR_data/shortlists/fashioniq/train.json
```

### 第 3 步：训练

只训文本塔 + 三个小头（组合器、幅度头、部件精化），视觉塔和图库全部冻结。两个损失：短名单上的 listwise 交叉熵、全库上的粗排 InfoNCE。

```bash
python -m torch.distributed.run --standalone --nproc_per_node=8 -- train_method.py \
  --dataset fashioniq --run ours --trainable text --epochs 10 --batch-size 16
```

产物 `../CIR_data/runs/fashioniq/ours/train/last.pt` 与 `loss.png`。中断重跑会从 `last.pt` 续；`--trainable heads` 只训小头（最省的消融基线）。

### 第 4 步：评测

```bash
# FashionIQ 验证集
python -m torch.distributed.run --standalone --nproc_per_node=8 -- evaluate_method.py \
  --dataset fashioniq --split val --run ours --topk 100 --rerank-weight 1.0

# CIRR test1（产物就是官网提交文件）
python -m torch.distributed.run --standalone --nproc_per_node=8 -- evaluate_method.py \
  --dataset cirr --split test1 --run ours --topk 100 --rerank-weight 1.0
```

产物：

- FashionIQ：`../CIR_data/runs/fashioniq/ours/eval/ours/val/all/metrics.json`
- CIRR：`../CIR_data/runs/cirr/ours/eval/ours/test1/all/` 下的 `recall.json` 与 `recall_subset.json`，按第 1 节评测入口的说明提交官网取分。

消融只改参数：`--topk 1` 等于关掉精排（只剩粗排），`--rerank-weight 0` 等于精排不加权，`--trainable heads` 是冻结文本塔。三个数放在一起就是"粗排 / +幅度 / +精排"的阶梯。

## COMBINER 官方代码复现

仓库：[iLearn-Lab/TIP26-COMBINER](https://github.com/iLearn-Lab/TIP26-COMBINER)。主干是 OpenCLIP ViT-H/14 全参微调，FashionIQ test1 为本领域第一（63.26 / 82.27）。

```bash
git clone https://github.com/iLearn-Lab/TIP26-COMBINER.git
cd COMBINER

conda create -n combiner_env python=3.8.10 -y
conda activate combiner_env
pip install torch==2.0.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

官方 README 没有写 `open_clip` / `timm` 的版本，按仓库实际 import 装。装不上时先看 `datasets_openclip.py` 和 `model.py` 的导入语句。

```bash
pip install open_clip_torch timm
```

预训练权重用 ViT-H/14 的 laion2B 版本，FashionIQ 和 CIRR 共用。**在作者仓库根目录**（原版 `train.py` 所在目录）执行：

```bash
hf download laion/CLIP-ViT-H-14-laion2B-s32B-b79K open_clip_pytorch_model.bin \
  --local-dir ./Pretrain_Model/CLIP-ViT-H-14-laion2B-s32B-b79K
```

官方仓库的核心文件（README 只列了这些，没有完整目录树）：

```text
COMBINER/
├── train.py                 训练入口
├── test.py                  评测入口
├── model.py                 模型与 forward
├── datasets_openclip.py     数据加载与预处理
├── utils.py                 指标与工具
└── cirr_test_submission.py  CIRR 提交文件生成
```

训练（数据路径直接指到本仓库准备好的目录）：

```bash
python3 train.py \
  --model_dir ./checkpoints/ \
  --dataset fashioniq \
  --cirr_path ../CIR_data/datasets/CIRR \
  --fashioniq_path ../CIR_data/datasets/FashionIQ
```

CIRR 官网提交文件：

```bash
python cirr_test_submission.py model_path
```

三点注意：

1. **默认超参（batch size / lr / epochs）官方 README 没给**，全在 `train.py` 的 argparse 里。复现前先读出来记下，否则和论文数字对不上时分不清是超参还是实现差异。
2. 官方 README 的测试命令写的是 `src/cirr_test_submission.py`，但结构树里该文件在根目录，以仓库实际路径为准。
3. 我们的 `CIR_data/datasets/` 已按官方要求摆好（见第 2 节），不需要再整理。
