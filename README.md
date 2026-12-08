# CIR · 评测基线

评测链路走官方 CIRR / FashionIQ 协议。本文方法（冻结 CLIP + 冻结 DINOv3，粗排 + 部件级精排）见第 3 节；历史方法的训练代码已移除，可从 git 历史取回。

目录约定：命令都在 `CIR_code/` 下执行；模型权重放 `../Qwen/`（旧评测）或 `../CIR_data/pretrained/`（本文方法），数据和实验产物放 `../CIR_data/`。

本文方法的所有命令都写成**单卡**；有多卡就把 `--nproc_per_node=1` 改成 `8`，其余参数不用动。`--standalone` 已经等价于 `--nnodes=1 --node_rank=0`，不要再额外加 `--nnodes`（torchrun 会报互斥）。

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
python -m torch.distributed.run --standalone --nproc_per_node=1 -- evaluate.py \
  --dataset fashioniq --split val --mode base --run main --limit 0 --batch-size 8 \
  --model-path ../Qwen/Qwen3-VL-Embedding-2B --data-root ../CIR_data/datasets --output-root ../CIR_data/runs

# CIRR test1（产物就是官网提交文件）
python -m torch.distributed.run --standalone --nproc_per_node=1 -- evaluate.py \
  --dataset cirr --split test1 --mode base --run main --limit 0 --batch-size 8 \
  --model-path ../Qwen/Qwen3-VL-Embedding-2B --data-root ../CIR_data/datasets --output-root ../CIR_data/runs
```

产物位置：

- FashionIQ：`../CIR_data/runs/fashioniq/main/eval/base/val/all/metrics.json`，另有 `comparison.md` 与检索示例图。
- CIRR：`../CIR_data/runs/cirr/main/eval/base/test1/all/` 下的 `recall.json`（全库）与 `recall_subset.json`（组内），把这两个提交到 [CIRR 官网](https://cirr.zheyuanli.me/how-to) 取测试分数。

`--limit` 只限制查询数，候选图库始终按协议保留。首次评测会编码该划分的整个图库并缓存每张图的 2,113 维检索向量，同权重可复用。

`plain_lora` 模式用于评测训过的 LoRA 检查点，额外需要 `--lora-targets`：

```bash
python -m torch.distributed.run --standalone --nproc_per_node=1 -- evaluate.py \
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

一句话：**粗排**用一张图一个向量把前 K 张捞出来；**精排**只对这 K 张，先用带垃圾箱的部分匹配分出"哪些部件活下来了、哪些没有对应物"，再用一个 8 节点的小图模块预测"这次编辑该波及哪几块"，最后核对两者是否一致。视觉塔和 DINOv3 全冻结，图像特征全部离线算好，训练只跑文本塔和几个小头。

产物分两处，互不覆盖：

| 目录 | 放什么 |
|---|---|
| `../CIR_data/runs/<dataset>/<run>/` | 主实验：训练 checkpoint、loss 曲线、评测指标 |
| `../CIR_data/analysis/<probe>/<dataset>/<split>/` | 小实验与分析：探针报告、可视化 |

### 模型放哪

`../CIR_data/pretrained/`，一个模型一个目录：

```bash
hf download laion/CLIP-ViT-H-14-laion2B-s32B-b79K --include "config.json" "model.safetensors" "preprocessor_config.json" "tokenizer_config.json" "tokenizer.json" "vocab.json" "merges.txt" "special_tokens_map.json" --local-dir ../CIR_data/pretrained/CLIP-ViT-H-14-laion2B-s32B-b79K
hf download facebook/dinov3-vitl16-pretrain-lvd1689m --local-dir ../CIR_data/pretrained/dinov3-vitl16-pretrain-lvd1689m
```

那个仓库同时发布了 open_clip 和 transformers 两套权重，**我们只要 transformers 这套**（`config.json` + `model.safetensors`）。原因：本方法要逐 token 的文本隐状态（幅度头按词读参考图、精排按词匹配部件），`CLIPTextModelWithProjection` 直接给，而 open_clip 的 `encode_text` 只返回池化向量。目录里缺这几个文件时，`backbone.py` 会把上面这条下载命令打出来。

分辨率：CLIP 走原生 **224**（16×16=256 个 patch），DINOv3 走 **336**（21×21=441 个 patch）。DINO 更细是因为切部件需要它。

DINOv3 是自定义商用许可，代码要开源就换 DINOv2（`facebook/dinov2-large`），代价只体现在部件边界精度上。

### 第 1 步：抽特征（离线一次）

三档资产，都落在 `../CIR_data/assets/<dataset>/<stage>/<split>/`：

| stage | 内容 | 大小/图 | 需要 GPU |
|---|---|---|---|
| `global` | CLIP 整图向量 1024 + DINOv3 CLS 1024 | 4 KB | 是 |
| `raw` | CLIP 末层 patch 256×1024 + DINOv3 patch（第 18 层、末层）441×1024 | 2.5 MB | 是 |
| `part` | 8 个部件 token（8×1024）+ 8 个部件描述子（8×1024） | 32 KB | **否**，纯 CPU 派生 |

`part` 从 `raw` 算出来，不跑 backbone，所以换切法只是几分钟的 CPU 重算。全量抽约 200 G（FashionIQ train 的 raw 约 115 G、val 约 22 G，CIRR 三个 split 合计约 60 G）。

每条命令单独一行，按顺序跑：

```bash
python -m torch.distributed.run --standalone --nproc_per_node=1 -- extract.py --dataset fashioniq --split train --stage global
python -m torch.distributed.run --standalone --nproc_per_node=1 -- extract.py --dataset fashioniq --split train --stage raw
python -m torch.distributed.run --standalone --nproc_per_node=1 -- extract.py --dataset fashioniq --split train --stage part
python -m torch.distributed.run --standalone --nproc_per_node=1 -- extract.py --dataset fashioniq --split val --stage global
python -m torch.distributed.run --standalone --nproc_per_node=1 -- extract.py --dataset fashioniq --split val --stage raw
python -m torch.distributed.run --standalone --nproc_per_node=1 -- extract.py --dataset fashioniq --split val --stage part
python -m torch.distributed.run --standalone --nproc_per_node=1 -- extract.py --dataset cirr --split train --stage global
python -m torch.distributed.run --standalone --nproc_per_node=1 -- extract.py --dataset cirr --split train --stage raw
python -m torch.distributed.run --standalone --nproc_per_node=1 -- extract.py --dataset cirr --split train --stage part
python -m torch.distributed.run --standalone --nproc_per_node=1 -- extract.py --dataset cirr --split val --stage global
python -m torch.distributed.run --standalone --nproc_per_node=1 -- extract.py --dataset cirr --split val --stage raw
python -m torch.distributed.run --standalone --nproc_per_node=1 -- extract.py --dataset cirr --split val --stage part
python -m torch.distributed.run --standalone --nproc_per_node=1 -- extract.py --dataset cirr --split test1 --stage global
python -m torch.distributed.run --standalone --nproc_per_node=1 -- extract.py --dataset cirr --split test1 --stage raw
python -m torch.distributed.run --standalone --nproc_per_node=1 -- extract.py --dataset cirr --split test1 --stage part
```

中断后重跑同一条命令即可续上（按 512 张一块记完成标记）；改了抽取参数会直接报错，要求加 `--clean`（只清该 stage 该 split 的目录）。

### 第 2 步：先探针，再训练

这一步决定方法成不成立，别跳过。它只读 `part` 和 `global` 资产，不加载主干、不训练：

```bash
python analysis/probe_edit.py --dataset fashioniq --split val --queries 200 --distractors 8
python analysis/probe_edit.py --dataset cirr --split val --queries 200 --distractors 8
```

产物 `../CIR_data/analysis/probe_edit/<dataset>/<split>/`：`report.json` 与 `probe.png`。两个判据：

- `auc.keep`（部件存活率区分 target 与干扰项）**≥ 0.65** 才做；
- `change_rank.cumulative_explained[2]`（目标侧变化前 3 维解释的方差）**≥ 0.60** 才保留传导模块。

任一不达标：AUC 不够就关掉精排，传导不够就删掉 `M`（`--propagation off` 就是那个基线）。

### 第 3 步：挖训练短名单

短名单只决定训练时每条查询看哪些负例，跟抽特征无关——放在抽完之后，随时可以重建。

```bash
python -m torch.distributed.run --standalone --nproc_per_node=1 -- shortlist.py --dataset fashioniq --negatives 16
python -m torch.distributed.run --standalone --nproc_per_node=1 -- shortlist.py --dataset cirr --negatives 16
```

产物 `../CIR_data/shortlists/<dataset>/train.json`：每条查询一条正例 + 16 个用 `unit(参考图)+unit(文本)` 挖出来的难负例。

### 第 4 步：训练

只训文本塔 + 组合器 + 幅度头 + 编辑预测器，视觉塔和 DINOv3 全冻结，图库特征全缓存。四个损失：短名单 listwise（粗排+精排一起回传）、全类目图库 InfoNCE（保召回）、budget 回归、propagation 回归——后两个用目标图的**实测**逐部件变化量当标签，零标注。

```bash
python -m torch.distributed.run --standalone --nproc_per_node=1 -- train_method.py --dataset fashioniq --run ours --trainable text --epochs 10 --batch-size 16
python -m torch.distributed.run --standalone --nproc_per_node=1 -- train_method.py --dataset cirr --run ours --trainable text --epochs 10 --batch-size 16
```

产物 `../CIR_data/runs/<dataset>/ours/train/last.pt` 与 `loss.png`（四个损失的曲线）。中断重跑从 `last.pt` 续；`--trainable heads` 只训小头，是冻结文本塔的基线。

### 第 5 步：零-shot CLIP 基线

主表需要一行"什么都不训"的数。`evaluate_baseline.py` 给三种，协议与主评测完全一致：

| mode | 查询 | 用途 |
|---|---|---|
| `add` | `unit(x_r + e_t)` | CLIP4Cir 的加性假设，标准零-shot 基线 |
| `text` | `unit(e_t)` | 只用指令，等价纯文搜图 |
| `image` | `unit(x_r)` | 只用参考图，捷径的上界参照 |

```bash
python -m torch.distributed.run --standalone --nproc_per_node=1 -- evaluate_baseline.py --dataset fashioniq --split val --mode add
python -m torch.distributed.run --standalone --nproc_per_node=1 -- evaluate_baseline.py --dataset cirr --split test1 --mode add
python -m torch.distributed.run --standalone --nproc_per_node=1 -- evaluate_baseline.py --dataset fashioniq --split val --mode image
```

产物在 `../CIR_data/runs/<dataset>/clip_baseline/<mode>/<split>/`，与 `ours/` 分开，不会互相覆盖。

### 第 6 步：评测

```bash
python -m torch.distributed.run --standalone --nproc_per_node=1 -- evaluate_method.py --dataset fashioniq --split val --run ours --topk 100 --rerank-weight 1.0
python -m torch.distributed.run --standalone --nproc_per_node=1 -- evaluate_method.py --dataset cirr --split test1 --run ours --topk 100 --rerank-weight 1.0
```

产物：

- FashionIQ：`../CIR_data/runs/fashioniq/ours/eval/ours/val/all/metrics.json`
- CIRR：`../CIR_data/runs/cirr/ours/eval/ours/test1/all/` 下的 `recall.json` 与 `recall_subset.json`，按第 1 节评测入口的说明提交官网取分。

**消融全是参数**，不用改代码：

| 想要什么 | 加什么 |
|---|---|
| 只有粗排 | `--topk 1` |
| 精排算但不用 | `--rerank-weight 0` |
| 关掉传导 | `--propagation off` |
| 硬 Sinkhorn 代替垃圾箱 | `--assignment hard` |
| 叠加 PACT 的 Chord 项 | `--chord-weight 0.5` |
| 冻结文本塔 | `--trainable heads` |

`余弦 / +Chord / +Chord+精排` 三行放在一起，就是主表要的那张阶梯。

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
