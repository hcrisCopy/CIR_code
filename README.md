# CIR · SR-LKA

用冻结的 Qwen3-VL-Embedding-2B 做组合图像检索。参考图里的某个对象可能帮助理解修改词，也可能是目标图应当删除的内容。SR-LKA 学习这些视觉信息应该怎样影响最终检索分数。FashionIQ 与 CIRR 共用一套方法，各自只使用本数据集的训练集拟合。

1. 修改词读取参考图的视觉 token，经过一次词间注意力，用原生查询向量汇聚出修改条件。
2. 用训练图像的视觉均值和原生图库向量拟合无截距岭回归。将当前参考图的视觉 token 映射到图库空间，取最多 32 个正交方向。Adapter 分别更新这些方向上的查询分量和正交补分量，合成为一个 2048 维查询向量。
3. 用 InfoNCE 训练检索。对筛过的训练候选，另外按“目标减候选”在两个空间的能量分配排序监督。推理时每条查询跑一次 Qwen；图库使用 Base 的纯图向量。

代码在 `sr_lka/`。图文输入与池化沿用 [Qwen 官方实现](https://github.com/QwenLM/Qwen3-VL-Embedding/blob/main/src/models/qwen3_vl_embedding.py)。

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

### 3. 训练 SR-LKA

在 `CIR_code/` 下运行。以下命令默认全量、八卡。按可见 GPU 数设置进程数，单卡填 1，双卡填 2。小样本可在抽取和训练两步都设 `--limit 96 --run smoke`，训练用 `--epochs 1`。

**抽取原始 HS**　保存第 28 层原始 2048 维 BF16 视觉、修改文本和末位 token，以及原生查询、纯图向量。纯图按训练三元组中的图像 ID 去重。中断后重跑同一条命令。

```bash
python -m torch.distributed.run --standalone --nproc_per_node=8 -- train.py \
  --dataset fashioniq --run main --limit 0 --layer 28 --cache-batch-size 4 --cache-only

python -m torch.distributed.run --standalone --nproc_per_node=8 -- train.py \
  --dataset cirr --run main --limit 0 --layer 28 --cache-batch-size 4 --cache-only
```

缓存位于 `../CIR_data/runs/<dataset>/<run>/cache/sr_lka/`。已有上一版的原始 HS 时，在同一 run 下会自动识别默认目录；也可以用 `--raw-cache` 指向含 `config.json` 和 `raw/` 的旧样本范围目录。会核对训练样本、权重、层和分片 ID。同一文件系统使用硬链接，已有原始 HS 可以直接复用。

**训练**　先在训练图像上拟合校准矩阵、缓存参考基底，再从训练图库挖掘候选。直接运行训练命令也会补齐缺少的原始 HS。

```bash
python -m torch.distributed.run --standalone --nproc_per_node=8 -- train.py \
  --dataset fashioniq --mode sr_lka --run main --limit 0 --epochs 3 --global-batch 32 \
  --layer 28 --dim 256 --basis-rank 32 --ridge 0.01 --cache-batch-size 4 \
  --mine-top-k 64 --negatives 4 --positive-gap 0.02 --edit-gap 0.02 --duplicate-cos 0.95 \
  --negative-loss split --margin 0.1 --dsc-weight 0.2 --lr 1e-4 --temperature 0.05 --warmup-ratio 0.05 --save-every 50 \
  --model-path ../Qwen/Qwen3-VL-Embedding-2B --data-root ../CIR_data/datasets --output-root ../CIR_data/runs

python -m torch.distributed.run --standalone --nproc_per_node=8 -- train.py \
  --dataset cirr --mode sr_lka --run main --limit 0 --epochs 3 --global-batch 32 \
  --layer 28 --dim 256 --basis-rank 32 --ridge 0.01 --cache-batch-size 4 \
  --mine-top-k 64 --negatives 4 --positive-gap 0.02 --edit-gap 0.02 --duplicate-cos 0.95 \
  --negative-loss split --margin 0.1 --dsc-weight 0.2 --lr 1e-4 --temperature 0.05 --warmup-ratio 0.05 --save-every 50 \
  --model-path ../Qwen/Qwen3-VL-Embedding-2B --data-root ../CIR_data/datasets --output-root ../CIR_data/runs
```

候选池来自本次选中训练三元组里的图像。即使设置了 `--limit`，也会查完整训练划分，排除同一参考图的所有已标注目标，同时排除参考图和目标近重复图。Base 图文查询须更偏好真实目标，加上修改指令后，目标相对候选的分差还须比纯参考图更大。日志报告通过筛选的查询与候选数。没有合格候选的样本只算 InfoNCE。候选是否存在语义冲突仍需人工抽查。

**消融**　训练和评测使用相同的 `--mode`。全方法与普通 Adapter 默认都有 5,242,880 个可训练参数。

| 模式 | 训练内容 |
|---|---|
| `sr_lka_plain` | 原生查询向量 + 同参数量的普通残差 Adapter |
| `sr_lka_context` | 图文上下文 + 自由残差 |
| `sr_lka_subspace` | 图文上下文 + 参考图双空间更新，只用 InfoNCE |
| `sr_lka` | 双空间更新 + 按候选差异能量加权的分支排序 |
| `sr_lka_random` | 相同训练目标，对各图基底做固定随机坐标置换与符号翻转 |

要单独检验分支监督，用 `--mode sr_lka --negative-loss global --run global_margin`，其余设置与完整方法相同。实验权重、断点、损失曲线、有效候选数和运行计时保存在 `../CIR_data/runs/<dataset>/<run>/train/<mode>/`。重跑原命令续训；`--clean` 重训这一模式，`--clean-cache` 重建当前样本范围的 HS 与基底。

**冻结 Base 的训练对照**　两套数据集用同一套参数，各自训练。新实验用独立的 `--run` 保存权重，`--cache-run main` 复用对应数据集的训练 HS。以下用 CIRR 举例，FashionIQ 将 `--dataset` 改为 `fashioniq`。验证时沿用第 4 节的入口，使用相同的 `--mode` 和 `--run`，选择 `--split val`。

| 想检验的问题 | 加在第 3 节训练命令上的选项（替换原 run） |
|---|---|
| 保持原版训练头，用完整训练图库代替批内候选 | `--mode sr_lka --run lk_gallery --cache-run main --retrieval-loss gallery` |
| 补入 Base 仍排错的候选有帮助吗？文字必须已缩小正确目标的落后分差，每条查询最多补两张 | `--mode sr_lka --run lk_recovery --cache-run main --mining-policy edit-recovery` |
| 改善来自候选选择还是监督数量？逐查询保持原版的候选数 | `--mode sr_lka --run lk_matched --cache-run main --mining-policy edit-recovery-matched` |
| 两条修改指令能否区分各自的标注目标？同参考图配对，额外读取至多四分之一批次的查询 | `--mode sr_lka --run lk_paired --cache-run main --pair-weight 0.2 --pair-fraction 0.25` |
| 基底方向与图库坐标的对应有多重要？保持参数量和训练目标，随机打乱基底坐标 | `--mode sr_lka_random --run lk_random --cache-run main` |
| 保留参考图双空间，把训练头从 524 万参数缩到 111 万会损失多少召回？ | `--mode sr_lka --run lk_compact --cache-run main --dim 64` |

训练缓存还能回答两个机制问题。第一条比较真实参考图基底和打乱基底对目标排名分差的贡献。第二条在训练集内按参考图留出，检验给定 Base 查询向量和纯参考图向量后，第 28 层修改文字 token 是否还能改善检索。两者的 JSON 均写入 `../CIR_data/runs/<dataset>/main/analysis/sr_lka/`。

```bash
python -m sr_lka.probe_geometry --dataset cirr --sample 512 --candidates 8
python -m sr_lka.probe_readout --dataset cirr --fit 4096 --heldout 1024 --rank 32 --ridge 1
```

在同参考图的两条验证指令上，直接比较各自目标与交换目标的得分。先完成原版单卡对照 `lk_control` 和双指令训练 `lk_paired`，用已有验证图库运行。逐对得分和汇总保存在 `lk_paired/analysis/sr_lka/val-edit-pairs-n512/`。

```bash
python -m sr_lka.train --dataset cirr --run lk_control --cache-run main --mode sr_lka --limit 0 --epochs 3 --global-batch 32
python evaluate.py --dataset cirr --run lk_control --mode sr_lka --split val --limit 0 --batch-size 8
python -m sr_lka.probe_edit_pairs --dataset cirr --control-run lk_control --paired-run lk_paired --sample 512 --batch-size 8
```

**比较数学方法**　五种方法分别用条件降秩回归、广义特征分解、对比 PCA、局部核岭回归和球面平行移动产生查询向量。先在训练集内按参考图留出，再在完整验证集按原协议评分。两库使用相同的命令和参数。

```bash
python -m sr_lka.compare_math --dataset cirr --scope train-holdout --fit 4096 --heldout 1024 --rank 32 --ridge 1 --device cuda
python -m sr_lka.math_val_cache --dataset cirr
python -m sr_lka.compare_math --dataset cirr --scope val --fit-all --rank 32 --ridge 1 --device cuda
python -m sr_lka.probe_transport --dataset cirr --sample 128 --max-tokens 32 --epsilon 0.07 --attention-temperature 0.1 --device cpu
```

完整验证缓存只抽取一次，复用 `lk_control` 已核验的冻结图库。各方法的排名、指标与配对区间在 `main/analysis/sr_lka/math-directions/`。最后一条用第 28 层视觉 token 做局部最优传输诊断，结果在 `main/analysis/sr_lka/transport-*.json`。

**训练冻结 Base 的检索头**　两库使用相同公式和超参数，各自在训练集拟合，验证复用上一步的完整图库。以下命令在 Bash 中运行，把 `ds` 换成 `fashioniq` 即可复现另一库。

```bash
ds=cirr
common=(--dataset "$ds" --limit 0 --width 256 --batch-size 256 --lr 0.0003 --temperature 0.05)
python -m sr_lka.train_math_head "${common[@]}" --structure plane --objective gallery --epochs 12

python -m sr_lka.math_token_cache --dataset "$ds" --split both
for pool in attention uniform; do
  python -m sr_lka.train_token_head "${common[@]}" --pool "$pool" --objective gallery --epochs 24
done

python -m sr_lka.patch_mean_cache --dataset "$ds" --device cuda
for teacher in real permute; do
  python -m sr_lka.train_patch_teacher "${common[@]}" --teacher "$teacher" --teacher-weight 0.5 --epochs 12
  python -m sr_lka.train_relational "${common[@]}" --teacher "$teacher" --neighbors 32 --relational-weight 0.5 --teacher-temperature 0.05 --epochs 12
done

for panel in visual random; do
  python -m sr_lka.train_competition "${common[@]}" --panel "$panel" --panel-size 32 --local-weight 0.5 --epochs 12
done
for weights in real permute; do
  python -m sr_lka.train_adaptive_competition "${common[@]}" --weights "$weights" --panel-size 32 --local-weight 0.5 --epochs 12
done
for loss in bottleneck assignment; do
  python -m sr_lka.train_pair_margin "${common[@]}" --pair-loss "$loss" --pair-weight 0.2 --epochs 12
done
python -m sr_lka.probe_pooled_pairs --dataset "$ds"
```

第一条训练平面头 `math_plane_gallery`。用 `--structure free` 比较自由残差，用 `--objective batch` 比较批内候选。

| 实验 | 两次训练只替换的部分 |
|---|---|
| 修改词汇聚 | 同一批文字 token 按注意力或均匀加权 |
| 局部视觉监督 | 训练时预测参考图到目标图的 patch 分布差，或在训练类别内打乱该监督 |
| 目标图的邻居 | 学习目标图与 32 张训练近邻的相似程度，或将同一组概率分给随机图片 |
| 固定候选 | 按参考图相似度选近邻，或为每条查询抽等数量的随机图 |
| 自适应权重 | 在同一近邻面板上按“文字缩小了目标差距但仍落后”的程度分配训练权重，或在同类别、同面板大小的样本间打乱权重 |
| 同图双指令 | 分别约束两条修改选对各自的目标，或只约束两条指令的合计分差。在相同的 512 对验证指令上比较修对和改错数量。 |

权重和损失曲线在对应 run 的 `train/`，验证排名在 `eval/`。运行 `python -m sr_lka.compare_heads --draws 2000`，在 `../CIR_data/runs/math_exploration_1203/heads.md` 查看两库各项 Recall、均分、相对匹配对照和平面头的差值及按参考图重采样的 95% 区间。

汇总后，运行 `python -m sr_lka.review_shared_errors`，打开 `../CIR_data/runs/math_exploration_1203/shared_errors/index.html` 查看三个头共同漏掉的验证样本。

**比较第 14 层与第 28 层**　输入仍是参考图和修改文字。额外缓存 LLM 第 14 层每个修改文字 token 的向量和模板末位向量。训练和验证沿用各自已有的第 28 层单图图库。以下以 CIRR 为例，FashionIQ 换 `ds=fashioniq`。

```bash
ds=cirr
for split in train val; do
  python -m torch.distributed.run --standalone --nproc_per_node=2 --module sr_lka.cache_layer_edits --dataset "$ds" --split "$split" --layer 14 --limit 0 --reserve-gib 8
done
python -m sr_lka.probe_two_layer_geometry --dataset "$ds" --fit 4096 --heldout 1024 --rank 32 --ridge 1 --device cuda
for arm in plain28 only14 repeat28 concat14 innovation shuffled; do
  python -m sr_lka.train_two_layers --dataset "$ds" --arm "$arm" --epochs 12 --width 256 --batch-size 256 --lr 0.0003 --temperature 0.05 --ridge 0.01 --limit 0
done
python -m sr_lka.train_two_layers --dataset "$ds" --compare --draws 2000
python -m sr_lka.analyze_two_layer_errors --dataset "$ds" --draws 2000
for arm in late aligned shifted; do
  python -m sr_lka.train_layer_token_pool --dataset "$ds" --arm "$arm" --epochs 12 --width 256 --score-width 32 --batch-size 256 --limit 0
done
python -m sr_lka.train_layer_token_pool --dataset "$ds" --compare --draws 2000
python -m sr_lka.cache_pair_visual_layers --dataset "$ds"
python -m sr_lka.probe_pair_local_layers --dataset "$ds" --tau 0.10 --draws 2000 --device cuda
python -m sr_lka.analyze_pair_bias --dataset "$ds" --draws 2000
python -m sr_lka.plot_pair_bias_case --dataset "$ds" --with-plain28
python -m sr_lka.probe_layer_querybank --dataset "$ds" --device cuda
python -m sr_lka.probe_train_query_center --dataset "$ds" --draws 2000 --threads 4
```

前六组比较两层的文字均值、投影拼接和末层预测不了的中层成分，分数在 `../CIR_data/runs/math_exploration_1203/two_layers/all/`。逐词实验比较用末层词、同位置中层词、错开位置的中层词来决定词权重，三组最终都对第 28 层词向量加权。

局部匹配和错例分析使用每库固定的 512 对同参考图指令。最后两条用 64 条独立训练指令估计候选图的平均得分，分别检验局部匹配和全图库余弦检索。结果在 `../CIR_data/runs/two_layers_14_28/`。两库完成后用 `python -m sr_lka.plot_two_layers` 画完整验证分差，加 `--querybank` 画两图诊断的校准效果。

### 4. 用 Base 图库评测

```bash
python -m torch.distributed.run --standalone --nproc_per_node=8 -- evaluate.py \
  --dataset fashioniq --split val --mode sr_lka --run main --limit 0 --batch-size 8 \
  --model-path ../Qwen/Qwen3-VL-Embedding-2B --data-root ../CIR_data/datasets --output-root ../CIR_data/runs

python -m torch.distributed.run --standalone --nproc_per_node=8 -- evaluate.py \
  --dataset cirr --split test1 --mode sr_lka --run main --limit 0 --batch-size 8 \
  --model-path ../Qwen/Qwen3-VL-Embedding-2B --data-root ../CIR_data/datasets --output-root ../CIR_data/runs
```

FashionIQ 的 `eval/sr_lka/val/all/` 保存 `metrics.json`、`comparison.md` 和检索示例。CIRR 的 `eval/sr_lka/test1/all/` 保存提交官网的 `recall.json` 与 `recall_subset.json`。评测的 `--limit` 只限制查询数，候选图库按原协议保留。已有相同模型、数据和编码设置的 Base 图库时直接复用。

**查看 CIRR 验证集错例**　用同一份 SR-LKA 权重评测 `val`。4,181 条查询都有标注目标，可以检查全图库和组内排名。

```bash
python -m torch.distributed.run --standalone --nproc_per_node=8 -- evaluate.py \
  --dataset cirr --split val --mode sr_lka --run main --limit 0 --batch-size 8 \
  --model-path ../Qwen/Qwen3-VL-Embedding-2B --data-root ../CIR_data/datasets --output-root ../CIR_data/runs

python -m sr_lka.review_val --run-dir ../CIR_data/runs/cirr/main/eval/sr_lka/val/all \
  --data-root ../CIR_data/datasets
```

分数在 `../CIR_data/runs/cirr/main/eval/sr_lka/val/all/metrics.json`。下载同目录的 `error_review/index.html`，可离线按排名、指令或查询 ID 筛选，并排查看参考图、模型第一名和标注目标。

### 5. 登记 CIRR 官网分数

拿到官网分数后，在 `CIR_code/` 下把对应命令中的占位符换成该模型的百分数。每次登记会在对应目录写入 `official_metrics.json` 并更新 `comparison.md`。

```bash
python report.py --run-dir ../CIR_data/runs/cirr/main/eval/base/test1/all \
  --global-recall R1 R5 R10 R50 --subset-recall RS1 RS2 RS3

python report.py --run-dir ../CIR_data/runs/cirr/main/eval/plain_lora_all_linear/test1/all \
  --global-recall R1 R5 R10 R50 --subset-recall RS1 RS2 RS3

python report.py --run-dir ../CIR_data/runs/cirr/main/eval/sr_lka/test1/all \
  --global-recall R1 R5 R10 R50 --subset-recall RS1 RS2 RS3
```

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
