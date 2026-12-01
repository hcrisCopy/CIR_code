# CIR · 意图指导的视觉特征变换

用 Qwen3-VL-Embedding-2B 分别在 FashionIQ、CIRR 上做三个阶段的实验：原始模型评测、LoRA 与三个模块联合训练、微调后评测。查询输入是参考图和修改文本，图库每张图片只编码一次。

| 模块 | 默认实现 |
| --- | --- |
| ① 读修改意图 | 在第 14 个解码块结束后，用末位有效 token 对修改文本和自身的上下文状态做注意力汇聚，得到意图向量。 |
| ② 变换视觉特征 | 将同层视觉 token 投到固定的 256 维正交坐标系。意图产生秩 16 的残差变换系数、偏置和逐维门控，初始残差为零。 |
| ③ 监督目标并写回 | 训练时，预测 token 与真实目标图的同层 token 使用同一投影，按双向软匹配计算视觉损失。查询末位 token 再对预测特征做交叉注意力，残差写回后继续走第 15–28 层。图库走原生池化路径。 |

前 14 层的 Q/K/V/O 使用共享 LoRA。总损失为查询到图库的 InfoNCE 加上 `0.1 × 视觉损失`。真实目标的视觉监督停止梯度，图库向量仍通过检索损失训练。日志会打印实际解码层数、hidden state 层级数、干预层、首批图像和修改文本的 token 数、池化位置及可训练参数量。[Qwen 官方实现](https://github.com/QwenLM/Qwen3-VL-Embedding/blob/main/src/models/qwen3_vl_embedding.py) · [数据与评测参考](https://github.com/ABaldrati/CLIP4Cir)

## 准备

在服务器的 `CIR_code/` 下执行。模型放到 `../Qwen/`，数据和实验产物放到 `../CIR_data/`。

```bash
conda create -n cir python=3.12 -y
conda activate cir
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt

MODEL=../Qwen/Qwen3-VL-Embedding-2B
DATA=../CIR_data/datasets
OUT=../CIR_data/runs
hf download Qwen/Qwen3-VL-Embedding-2B --local-dir "$MODEL"
hf download BUAADreamer/cir_dataset --repo-type dataset --local-dir "$DATA"
python prepare.py --dataset both --data-root "$DATA"
```

准备脚本核对图包并解压到 `$DATA/fashionIQ_dataset/images/` 和 `$DATA/cirr_dataset/{train,dev,test1}/`。已有完整解压目录可直接进入评测。[图包](https://huggingface.co/datasets/BUAADreamer/cir_dataset) · [PyTorch 安装版本](https://pytorch.org/get-started/previous-versions/)

首次部署可在单卡上取两条真实训练样本，核对官方代码、项目基线和完整方法初始化时的查询与图库向量。终端打印最大绝对误差和余弦相似度。

```bash
python check_model.py --dataset cirr --data-root "$DATA" --model-path "$MODEL"
```

## 运行

以下命令在同一个 Bash 会话中执行。正式实验用 `GPUS=8 RUN=main LIMIT=0`。单卡只改 `GPUS=1`。小样本联调用 `RUN=debug LIMIT=96`，评测仍搜索完整图库。

```bash
GPUS=8
RUN=main
LIMIT=0
MODE=full

(
set -e
# 1. Evaluate the unmodified 2B checkpoint.
for d in fashioniq cirr; do
  python -m torch.distributed.run --standalone --nproc_per_node="$GPUS" evaluate.py \
    --dataset "$d" --split val --mode base --run "$RUN" --limit "$LIMIT" --batch-size 8 \
    --model-path "$MODEL" --data-root "$DATA" --output-root "$OUT"
done

# 2. Train one adapter per dataset.
for d in fashioniq cirr; do
  python -m torch.distributed.run --standalone --nproc_per_node="$GPUS" train.py \
    --dataset "$d" --mode "$MODE" --run "$RUN" --limit "$LIMIT" --epochs 3 --global-batch 32 \
    --layer 14 --visual-dim 256 --rank 16 --lora-rank 8 --lora-alpha 16 \
    --lora-lr 2e-5 --editor-lr 1e-4 --warmup-ratio 0.05 --temperature 0.05 --align-weight 0.1 \
    --save-every 50 --model-path "$MODEL" --data-root "$DATA" --output-root "$OUT"
done

# 3. Evaluate the trained adapters on the same validation queries and galleries.
for d in fashioniq cirr; do
  python -m torch.distributed.run --standalone --nproc_per_node="$GPUS" evaluate.py \
    --dataset "$d" --split val --mode "$MODE" --run "$RUN" --limit "$LIMIT" --batch-size 8 \
    --model-path "$MODEL" --data-root "$DATA" --output-root "$OUT"
done
)
```

训练的全局 batch 固定为 32，跨卡共享候选，同一目标图在 batch 中重复出现时合并其概率质量。用 `MODE=lora` 重跑步骤 2、3，可以按相同训练预算比较三个模块的贡献。单独检验视觉监督时，换一个 `RUN`，保留 `MODE=full` 并设 `--align-weight 0`。

每个实验保存在 `$OUT/<dataset>/$RUN/`。训练目录 `train/<mode>/` 含 `adapter.pt`、断点、逐步损失和 `loss.png`。评测目录 `eval/<mode>/val/all/` 含 `metrics.json` 与终端同款 `comparison.md`。中断后重跑原命令，训练从最近保存的步继续，评测复用已完成的分片。`--clean` 重建当前阶段的产物。

## 对照论文

终端前两行是本次实测与 **Factorized MLLM (FactEmbed, paper)**。同一设置已有原始 2B 实测值时，第三行列出基线。完整同划分才打印百分点差。[Factorized MLLM 表 2、表 3](https://arxiv.org/html/2611.05193v1)

- **FashionIQ · 表 3**。分别在 Dress、Shirt、Top&Tee 的完整类别图库排序，保留参考图。打印各类的 R@10/50 和三类宏平均。
- **CIRR · 表 2**。排除参考图，打印全库 R@1/5/10/50、组内 R@1/2/3 和 Avg. = (R@5 + Rs@1) / 2。论文行来自 test1，val 实测值单独标明。

```bash
python -m torch.distributed.run --standalone --nproc_per_node="$GPUS" evaluate.py \
  --dataset cirr --split test1 --mode "$MODE" --run "$RUN" --limit 0 --batch-size 8 \
  --model-path "$MODEL" --data-root "$DATA" --output-root "$OUT"

TEST_DIR="$OUT/cirr/$RUN/eval/$MODE/test1/all"
# Enter the percentages from the two official submissions, in the displayed order.
read -rp "Global R@1 R@5 R@10 R@50: " r1 r5 r10 r50
read -rp "Subset R@1 R@2 R@3: " s1 s2 s3
python report.py --run-dir "$TEST_DIR" --global-recall "$r1" "$r5" "$r10" "$r50" \
  --subset-recall "$s1" "$s2" "$s3"
```

先将 `$TEST_DIR/recall.json` 和 `$TEST_DIR/recall_subset.json` 分别送交官方评测，再录入返回的百分数。`report.py` 把分数和对照表写回同目录。[CIRR 官方提交流程](https://cirr.zheyuanliu.me/how-to)
