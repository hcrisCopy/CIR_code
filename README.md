# CIR · 意图指导的视觉特征变换

用 Qwen3-VL-Embedding-2B 分别在 FashionIQ、CIRR 上做三个阶段的实验：原始模型评测、LoRA 与三个模块联合训练、微调后评测。查询输入是参考图和修改文本，图库每张图片只编码一次。

| 模块 | 默认实现 |
| --- | --- |
| ① 读修改意图 | 在第 14 个解码块结束后，用末位有效 token 对修改文本和自身的上下文状态做注意力汇聚，得到意图向量。 |
| ② 变换视觉特征 | 将同层视觉 token 投到固定的 256 维正交坐标系。意图产生秩 16 的残差变换系数、偏置和逐维门控，初始残差为零。 |
| ③ 监督目标并写回 | 训练时，预测 token 与真实目标图的同层 token 使用同一投影，按双向软匹配计算视觉损失。查询末位 token 再对预测特征做交叉注意力，残差写回后继续走第 15–28 层。图库走原生池化路径。 |

前 14 层的 Q/K/V/O 使用共享 LoRA。总损失为查询到图库的 InfoNCE 加上 `0.1 × 视觉损失`。真实目标的视觉监督停止梯度，图库向量仍通过检索损失训练。日志会打印实际解码层数、hidden state 层级数、干预层、首批图像和修改文本的 token 数、池化位置及可训练参数量。[Qwen 官方实现](https://github.com/QwenLM/Qwen3-VL-Embedding/blob/main/src/models/qwen3_vl_embedding.py) · [数据与评测参考](https://github.com/ABaldrati/CLIP4Cir)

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

每个阶段分别给出 FashionIQ 和 CIRR 命令，默认八卡、全量。单卡将 `--nproc_per_node=8` 改为 `--nproc_per_node=1`。小样本调试把各阶段的 `--run main --limit 0` 改为 `--run debug --limit 96`，评测仍搜索完整图库。

### 1. 评测原始 2B 模型

```bash
python -m torch.distributed.run --standalone --nproc_per_node=8 -- evaluate.py \
  --dataset fashioniq --split val --mode base --run main --limit 0 --batch-size 8 \
  --model-path ../Qwen/Qwen3-VL-Embedding-2B --data-root ../CIR_data/datasets --output-root ../CIR_data/runs

python -m torch.distributed.run --standalone --nproc_per_node=8 -- evaluate.py \
  --dataset cirr --split val --mode base --run main --limit 0 --batch-size 8 \
  --model-path ../Qwen/Qwen3-VL-Embedding-2B --data-root ../CIR_data/datasets --output-root ../CIR_data/runs
```

两个数据集的运行目录分别是 `../CIR_data/runs/fashioniq/main/` 和 `../CIR_data/runs/cirr/main/`。原始 Qwen 的指标保存在各自的 `eval/base/val/all/metrics.json`。

### 2. 训练 LoRA 和三个模块

```bash
python -m torch.distributed.run --standalone --nproc_per_node=8 -- train.py \
  --dataset fashioniq --mode full --run main --limit 0 --epochs 3 --global-batch 32 --encoder-microbatch 0 \
  --layer 14 --visual-dim 256 --rank 16 --lora-rank 8 --lora-alpha 16 \
  --lora-lr 2e-5 --editor-lr 1e-4 --warmup-ratio 0.05 --temperature 0.05 --align-weight 0.1 \
  --save-every 50 \
  --model-path ../Qwen/Qwen3-VL-Embedding-2B --data-root ../CIR_data/datasets --output-root ../CIR_data/runs

python -m torch.distributed.run --standalone --nproc_per_node=8 -- train.py \
  --dataset cirr --mode full --run main --limit 0 --epochs 3 --global-batch 32 --encoder-microbatch 0 \
  --layer 14 --visual-dim 256 --rank 16 --lora-rank 8 --lora-alpha 16 \
  --lora-lr 2e-5 --editor-lr 1e-4 --warmup-ratio 0.05 --temperature 0.05 --align-weight 0.1 \
  --save-every 50 \
  --model-path ../Qwen/Qwen3-VL-Embedding-2B --data-root ../CIR_data/datasets --output-root ../CIR_data/runs
```

全局 batch 为 32，跨卡共享候选，重复目标共享概率质量。24 GB 单卡训练时加 `--checkpoint-decoder`。FashionIQ 使用 `--encoder-microbatch 0`，CIRR 改为 `--encoder-microbatch 4`。后者每次编码 4 对，使用全部 32 个候选计算一次 InfoNCE，随后分块回传梯度。启动日志列出重算层、干预层和每卡编码对数。[GradCache 实现](https://github.com/luyug/GradCache)

`train/full/` 保存权重、断点、`history.json` 和损失曲线 `loss.png`。`mechanism.png` 在同一批样本上比较原始视觉特征与变换后特征到目标的匹配损失，并显示相对改变量。正的匹配增益表示这一批预测特征更接近目标。

### 3. 评测微调后的模型

以下命令会自动读取同数据集 `combiner/eval/val/metrics.json`。复现结果就绪且查询、候选图库与评测协议一致时，终端连续打印 Ours 和 COMBINER 两行实测值。基线尚未生成或查询范围不同，复现行显示待测。

```bash
python -m torch.distributed.run --standalone --nproc_per_node=8 -- evaluate.py \
  --dataset fashioniq --split val --mode full --run main --limit 0 --batch-size 8 \
  --model-path ../Qwen/Qwen3-VL-Embedding-2B --data-root ../CIR_data/datasets --output-root ../CIR_data/runs

python -m torch.distributed.run --standalone --nproc_per_node=8 -- evaluate.py \
  --dataset cirr --split val --mode full --run main --limit 0 --batch-size 8 \
  --model-path ../Qwen/Qwen3-VL-Embedding-2B --data-root ../CIR_data/datasets --output-root ../CIR_data/runs
```

各数据集的 `eval/full/val/all/` 保存 Ours 的 `metrics.json`、`comparison.md` 和 `retrieval_examples.png`。样例图展示固定查询的参考图、修改文本、目标图、检索第一名和目标名次。有同设置基线时，图中并排列出微调前后的第一名。

使用其他目录的复现结果时，在对应评测命令末尾加 `--combiner-metrics 路径/metrics.json`。显式指定的文件必须存在并匹配本次评测。

仅 LoRA 对照将步骤 2、3 的 `--mode full` 改为 `--mode lora`。消融视觉监督时，两步均用 `--run no_alignment`，训练时设 `--align-weight 0`。中断后重跑原命令即可续跑。同一实验仅调整评测 `--limit` 时复用已编码的完整图库。`--clean` 重建当前查询结果，`--clean-gallery` 同时重建对应的图库缓存。

### 4. 导出本方法的 CIRR 测试结果

在 `CIR_code/` 下执行。将输出目录中的 `recall.json` 和 `recall_subset.json` 分别提交到 CIRR 官网，拿到分数后用第二条命令登记。[CIRR 官方评测](https://cirr.zheyuanliu.me/how-to)

```bash
python -m torch.distributed.run --standalone --nproc_per_node=8 -- evaluate.py \
  --dataset cirr --split test1 --mode full --run main --limit 0 --batch-size 8 \
  --model-path ../Qwen/Qwen3-VL-Embedding-2B --data-root ../CIR_data/datasets --output-root ../CIR_data/runs

python report.py --run-dir ../CIR_data/runs/cirr/main/eval/full/test1/all \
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

**FashionIQ 测试（val）**　作者每轮自动评测 dress、shirt、toptee，按三类平均 R@10 选最佳轮。用下面的命令查看该轮分数。

```bash
python -m json.tool ../CIR_data/runs/fashioniq/combiner/train/metrics_best.json
```

要从权重重新评测，在 `TIP26-COMBINER/` 执行下面的命令，直接调用作者的 `test()`。本次最佳是第 3 轮，对应 `model_epoch_2.pt`（编号从 0 开始）。作者在训练结束时才写入 `best_model.pt`，其中是最后一轮的参数。

```bash
python - --dataset fashioniq --fashioniq_path ../CIR_data/datasets/FashionIQ/ \
  --restore_file ../CIR_data/runs/fashioniq/combiner/train/model_epoch_2.pt --batch_size 32 <<'PY'
import torch
from train import args, load_dataset
from test import test

torch.backends.cuda.enable_flash_sdp(False)
data = load_dataset()
model = torch.load(args.restore_file, map_location="cuda")
categories = ("dress", "shirt", "toptee")
scores = {}
for category in categories:
    scores.update(test(args, model, data, category))

print("Category    R@10   R@50")
for category in categories:
    print(f"{category:8}  {scores[category + '_r10']:5.2f}  {scores[category + '_r50']:5.2f}")
averages = [sum(scores[f"{c}_r{k}"] for c in categories) / len(categories) for k in (10, 50)]
print(f"Average   {averages[0]:5.2f}  {averages[1]:5.2f}")
PY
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
