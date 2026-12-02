# CIR · 语义变化学习

用 Qwen3-VL-Embedding-2B 在 FashionIQ、CIRR 上比较 Base、普通 LoRA、普通 Adapter 和语义变化学习。每个数据集单独训练。新方法冻结 Qwen，用训练三元组学习哪些视觉变化与指令有关，最后只改查询向量。图库沿用 Base 的纯图向量。

1. **缓存特征**　每条训练查询编码一次，保存第 28 层视觉、修改词和末位 token 的原始 2048 维 BF16 隐藏状态（HS）。参考图和目标图按 ID 去重后再单独编码，保存纯图视觉和末位 HS。同一次前向还保存固定正交投影（seed 42）得到的 256 维训练特征和原生检索向量。
2. **拟合变化方向**　在训练集上，分别从语言特征和目标减参考的视觉差中回归掉参考图特征，对两组残差的交叉协方差做 SVD，取 64 个视觉方向。
3. **训练查询 Adapter**　8 个意图槽读取修改词和图像区域，在固定方向上预测有符号的改变量。每个槽还可以在基底外补充一个小残差，范数上限是基底内改变量的 10%。汇聚后更新原查询向量。默认训练 1,019,264 个参数，损失包含 InfoNCE、语言加权的变化回归，以及同参考图异指令的配对监督。推理每条查询只调用一次 Qwen。

图文输入和末位有效 token 池化沿用 [Qwen 官方实现](https://github.com/QwenLM/Qwen3-VL-Embedding/blob/main/src/models/qwen3_vl_embedding.py)。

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

### 3. 训练语义变化 Adapter

在 `CIR_code/` 下运行。单卡把进程数改为 1。下面先抽取训练 HS，再训练 Adapter。小样本请在两步中都设 `--run smoke --limit 96`，训练可设 `--epochs 1`。

**抽取 HS**　默认同时保留原始与投影特征。一个读取层的两个全量训练集合计约 122 GiB。只需训练特征时，两步均可设 `--cache-format projected`，合计约 9.2 GiB。

```bash
python -m torch.distributed.run --standalone --nproc_per_node=8 -- train.py \
  --dataset fashioniq --run main --limit 0 --layer 28 --visual-dim 256 --cache-batch-size 4 \
  --cache-format raw-and-projected --cache-only

python -m torch.distributed.run --standalone --nproc_per_node=8 -- train.py \
  --dataset cirr --run main --limit 0 --layer 28 --visual-dim 256 --cache-batch-size 4 \
  --cache-format raw-and-projected --cache-only
```

**训练 Adapter**　直接读取同一 `--run` 下匹配的缓存。也可以直接运行训练命令，脚本会先补齐缺少的分片。

```bash
python -m torch.distributed.run --standalone --nproc_per_node=8 -- train.py \
  --dataset fashioniq --mode semantic_change --run main --limit 0 --epochs 3 --global-batch 32 \
  --layer 28 --visual-dim 256 --change-rank 64 --slots 8 --ridge 0.01 --cache-batch-size 4 --cache-format raw-and-projected \
  --lr 1e-4 --temperature 0.05 --warmup-ratio 0.05 --trans-weight 1 --pair-weight 0.2 \
  --diff-weight 0.2 --confidence-margin 0.02 --pair-margin 0.1 --save-every 50 \
  --model-path ../Qwen/Qwen3-VL-Embedding-2B --data-root ../CIR_data/datasets --output-root ../CIR_data/runs

python -m torch.distributed.run --standalone --nproc_per_node=8 -- train.py \
  --dataset cirr --mode semantic_change --run main --limit 0 --epochs 3 --global-batch 32 \
  --layer 28 --visual-dim 256 --change-rank 64 --slots 8 --ridge 0.01 --cache-batch-size 4 --cache-format raw-and-projected \
  --lr 1e-4 --temperature 0.05 --warmup-ratio 0.05 --trans-weight 1 --pair-weight 0.2 \
  --diff-weight 0.2 --confidence-margin 0.02 --pair-margin 0.1 --save-every 50 \
  --model-path ../Qwen/Qwen3-VL-Embedding-2B --data-root ../CIR_data/datasets --output-root ../CIR_data/runs
```

两套数据使用同一条训练配对规则。固定参考图，取不同指令和不同目标 A、B。只有当查询 A 更偏好目标 A、查询 B 更偏好目标 B，且两次余弦分差都超过 `--confidence-margin`，才对这两条指令施加交换配对损失。筛选只读训练三元组和冻结 Base 向量。日志打印合格配对数。

实验目录是 `../CIR_data/runs/<dataset>/<run>/`。缓存分片位于 `cache/semantic_features/`，原始 HS 在对应缓存的 `raw/queries/` 和 `raw/images/` 下。提取完成后释放 Qwen，后续训练轮次只读投影特征。`train/semantic_change/` 保存 `adapter.pt`、固定基底与配对清单 `supervision.pt`、续训断点、`history.json` 和 `loss.png`。中断后重跑原命令。`--clean` 重训当前 Adapter，`--clean-cache` 重建对应的训练缓存。

普通 Adapter 对照将训练和评测命令都改为 `--mode frozen_adapter`。它在原查询向量上训练一个 256 维瓶颈，只用 InfoNCE，与主方法共享缓存及组批方式。层消融可以把 `--layer` 改为 14 或 20，并使用单独的 `--run`。

### 4. 用 Base 图库评测

```bash
python -m torch.distributed.run --standalone --nproc_per_node=8 -- evaluate.py \
  --dataset fashioniq --split val --mode semantic_change --run main --limit 0 --batch-size 8 \
  --model-path ../Qwen/Qwen3-VL-Embedding-2B --data-root ../CIR_data/datasets --output-root ../CIR_data/runs

python -m torch.distributed.run --standalone --nproc_per_node=8 -- evaluate.py \
  --dataset cirr --split test1 --mode semantic_change --run main --limit 0 --batch-size 8 \
  --model-path ../Qwen/Qwen3-VL-Embedding-2B --data-root ../CIR_data/datasets --output-root ../CIR_data/runs
```

FashionIQ 的 `eval/semantic_change/val/all/` 保存 `metrics.json`、`comparison.md` 和检索示例。CIRR 的 `eval/semantic_change/test1/all/` 保存提交官网的 `recall.json` 与 `recall_subset.json`。评测的 `--limit` 只限制查询数，候选图库按原协议保留。已有相同模型、数据和编码设置的 Base 图库时直接复用。

### 5. 登记 CIRR 官网分数

拿到官网分数后，在 `CIR_code/` 下把对应命令中的占位符换成该模型的百分数。每次登记会在对应目录写入 `official_metrics.json` 并更新 `comparison.md`。

```bash
python report.py --run-dir ../CIR_data/runs/cirr/main/eval/base/test1/all \
  --global-recall R1 R5 R10 R50 --subset-recall RS1 RS2 RS3

python report.py --run-dir ../CIR_data/runs/cirr/main/eval/plain_lora_all_linear/test1/all \
  --global-recall R1 R5 R10 R50 --subset-recall RS1 RS2 RS3

python report.py --run-dir ../CIR_data/runs/cirr/main/eval/semantic_change/test1/all \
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
