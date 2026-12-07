# CIR · 评测基线

本仓库只保留**评测**：官方 CIRR / FashionIQ 协议、两个主干的评测入口、CIRR 官网提交文件生成。历史方法的训练代码已全部移除（可从未删除的 git 历史取回）。新方法在 COMBINER 官方仓库上做，见第 3 节。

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
