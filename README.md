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

复现第 3 节的候选核验和目标描述实验时，额外下载两个冻结模型。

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

### 3. 训练与评测 SR-LKA

#### 两个冻结模型是否看到了相同的部件

<details>
<summary>复现 2B 末层注意力与 DINOv3 对应部位对照</summary>

沿用本节的训练与验证缓存，在两个终端分别设置 `ds=fashioniq`、`CUDA_VISIBLE_DEVICES=0` 和 `ds=cirr`、`CUDA_VISIBLE_DEVICES=1`，导出显卡变量后运行。

```bash
python -m sr_lka.platonic.dense_parts --dataset "$ds"
python -m sr_lka.platonic.attention_binding --dataset "$ds"
python -m sr_lka.platonic.eval_attention_binding --dataset "$ds"
python -m sr_lka.platonic.attention_influence --dataset "$ds"
python -m sr_lka.platonic.attention_mass --dataset "$ds"
```

第三条对完整验证图库排序。最后两条在留出参考图上分别检验检索方向、关注整张图与关注具体部位的贡献。结果在 `../CIR_data/runs/<数据集>/sr_lka_attention_binding/fit-2048-held-256/`。名称含 `label_aware` 的对照使用正确目标，只供诊断。

</details>

用柏拉图式表征假说检验同一张图内的局部关系。Qwen 与 DINOv3 分别计算图块关系，取两者都支持的空间方向，为每张候选图建立局部切空间。检索时根据参考图和修改文字在候选切空间内移动，用一个余弦排序。需要本节的两库训练特征及下方的 `paired_patch_grid` 参考图和图库缓存。

```bash
export CUDA_VISIBLE_DEVICES=0
ds=fashioniq
python -m sr_lka.platonic.train_part_chart --dataset "$ds" --geometry shared --stage train --epochs 6 --limit 0
python -m sr_lka.platonic.train_part_chart --dataset "$ds" --geometry shared --stage val --epochs 6 --limit 0
```

另一终端将数据集改为 `cirr`、GPU 改为 1。验证指标、图内子空间重叠度和换指令对照在 `../CIR_data/runs/<训练库>/sr_lka_shared_parts/all/eval/<验证库>/`。验证命令加 `--source <训练库> --arms aligned` 可测冻结迁移。两库完整 val 主指标为 **61.95 / 74.75**，低于本节原检索头 **69.15 / 79.42**。

<details>
<summary>用同一参考图的两个真实目标训练词定位器</summary>

沿用上方的 `ds` 和显卡设置。训练定位器时分别在两个冻结模型中测图块的参考图→目标图→参考图往返对应，真实目标只用于产生监督。检索时输入参考图和原指令，图库每张图保留一个向量。

```bash
python -m sr_lka.platonic.edit_correspondence --dataset "$ds" --limit 0 --epochs 8
python -m sr_lka.platonic.grounded_readout --dataset "$ds" --split train --limit 0 --epochs 6
python -m sr_lka.platonic.grounded_readout --dataset "$ds" --split val --limit 0 --epochs 6
python -m sr_lka.experiments.edit_intervention --dataset "$ds" --samples 192 --batch 8
```

定位结果在 `../CIR_data/runs/<数据集>/sr_lka_edit_correspondence/all/selector/`，检索结果在同库的 `sr_lka_grounded_readout/all/eval/`。完整 val 主指标为 **65.64 / 74.04**，相同预算只读全局与词为 **65.79 / 74.71**。

最后一条命令在训练留出参考图上逐块抹平纹理，测量两条指令选对各自目标所依赖的位置。配对间隔和逐图结果在同库的 `sr_lka_edit_intervention/held-192/`。

在相似编辑指令下检验参考图的作用，两个库使用同一组参数。先测量冻结模型对共享视觉结构的响应，再训练单向量检索头、评测完整 val 并检查配对难度。

```bash
python -m sr_lka.experiments.visual_graph_readout --dataset "$ds" --samples 192 --groups 3
python -m sr_lka.platonic.reference_preservation --dataset "$ds" --split train --limit 0 --epochs 6
python -m sr_lka.platonic.reference_preservation --dataset "$ds" --split val --limit 0 --epochs 6
python -m sr_lka.experiments.paired_source_swap --dataset "$ds" --samples 192
```

干预结果在同库的 `sr_lka_visual_graph/held-192/`。训练曲线、消融和完整排名在 `sr_lka_reference_preservation/all/`。最后一条命令交叉互换两张参考图和两条相似指令，配对与自然负例对照在 `sr_lka_paired_source_swap/held-192/`。

</details>

<details>
<summary>检验定位到的部位是否改变检索结果</summary>

沿用上面的 GPU 和 `ds`。先从训练集留出查询生成匿名图册，每条展示参考图、编辑指令和两个自然召回的候选。原始盲读记录在 `../CIR_data/runs/<数据集>/sr_lka_candidate_witness/held-24/blind_review.json`。

```bash
python -m sr_lka.experiments.candidate_witness --dataset "$ds" --samples 24 --mode sheets
python -m sr_lka.experiments.candidate_witness --dataset "$ds" --samples 24 --mode verify
python -m sr_lka.experiments.witness_transport --dataset "$ds" --samples 24
python -m sr_lka.experiments.attribute_exchange --dataset "$ds" --samples 24
python -m sr_lka.experiments.explicit_verifier --dataset "$ds" --samples 24
```

后三条读取盲读记录，分别测跨图部位对应误差、交换候选局部颜色或纹理后的偏好变化，以及调换左右顺序后的语义判断。结果保存在同一个 `held-24/` 目录。

如需复核 DINO 分辨率，运行 `python -m sr_lka.experiments.native_part_resolution --dataset "$ds" --samples 24`。同一组盲标框下的 7×7、14×14 和 28×28 对应误差在 `held-24/native_resolution/`。

用同一参考图的两个真实编辑目标互换对应部位，训练轻量读出预测换图前后的向量差。权重和独立图像上的审计结果在 `../CIR_data/runs/<数据集>/sr_lka_part_exchange/`。

```bash
python -m sr_lka.platonic.part_exchange --dataset "$ds" --fit 256 --held 64 --rank 32
python -m sr_lka.platonic.exchange_readout --dataset "$ds" --split train --epochs 4 --limit 0
python -m sr_lka.platonic.exchange_readout --dataset "$ds" --split val --epochs 4 --limit 0
```

后两条只沿实测交换产生的方向更新原检索头的查询向量。整库指标、训练曲线及对照在同库的 `sr_lka_exchange_readout/all/`。

下列对照先诊断真实漏检离榜单边界有多远，再用训练集上越过自然竞争图所需的最小改动监督查询。结果在同库的 `sr_lka_exchange_readout/all/boundary/` 和 `sr_lka_minimum_edit/all/`。

```bash
python -m sr_lka.experiments.exchange_boundary --dataset "$ds"
python -m sr_lka.platonic.minimum_edit --dataset "$ds" --split train --epochs 4 --limit 0
python -m sr_lka.platonic.minimum_edit --dataset "$ds" --split val --epochs 4 --limit 0
```

图库侧检验遮住哪个部位会改变候选向量。查询侧检验把原指令和参考图写成目标描述后，淡化被替换的部位能否提高目标排名。

```bash
python -m sr_lka.experiments.transported_views --dataset "$ds" --samples 64 --depth 64 --batch 16
python -m sr_lka.experiments.candidate_response --dataset "$ds" --samples 64 --batch 5
python -m sr_lka.experiments.corresponding_change --dataset "$ds" --stage prepare --batch 5
python -m sr_lka.experiments.corresponding_change --dataset "$ds" --stage eval --batch 5
python -m sr_lka.experiments.target_description --dataset "$ds" --split train --samples 64
```

候选遮挡响应在同库的 `sr_lka_candidate_response/`，参考图与候选图对应部位的变化及错位对照在 `sr_lka_corresponding_change/`，目标描述与逐查询排名在 `sr_lka_target_description/`。64 条均为训练留出查询。

</details>

#### DINOv3 局部旋转实验

把 Qwen 和 DINOv3 冻结图块放到同一张 7×7 网格。用训练图对齐同位置的特征，学习指令对哪些图块施加多大的旋转。训练时让旋转后的参考图预测真实目标图的局部二阶矩。检索时，查询和候选图各生成一个 2,048 维向量，只算一次余弦。下方保留当前最好成绩的复现入口。

在服务器已有的 SR-LKA 特征缓存下，从 `CIR_code/` 运行。每库占一张卡。另一个终端将 `ds` 改为 `cirr`、GPU 改为 1。

```bash
export CUDA_VISIBLE_DEVICES=0
ds=fashioniq
for split in train val; do
  python -m sr_lka.platonic.paired_patch_grid --dataset "$ds" --split "$split"
  python -m sr_lka.platonic.paired_patch_grid --dataset "$ds" --split "$split" --complement
done
python -m sr_lka.platonic.train_moment_rotation --dataset "$ds" --split train --epochs 8 --limit 0
python -m sr_lka.platonic.train_moment_rotation --dataset "$ds" --split val --limit 0
python -m sr_lka.platonic.eval_moment_readout --dataset "$ds" --mode rotation
```

训练命令默认同时跑完整模型、打乱同图位置、整图统一转角、只用 Qwen 和取消旋转五种设置。两库均已训练后，给验证命令加 `--source cirr` 或 `--source fashioniq` 可冻结源库权重做迁移。图块缓存位于 `../CIR_data/runs/_checks/paired_patch_grid/`。权重和损失曲线在 `../CIR_data/runs/<源库>/sr_lka_moment_rotation/all/train/`，单向量和原检索头的验证结果分别在同级的 `eval/` 和 `eval_readout/`。

如需复核位置信息的作用，下列实验用横向、纵向及对角分布预测目标图在单位球面上的编辑位移。复用上一步训练集的对齐矩阵。权重及逐查询结果在 `../CIR_data/runs/<源库>/sr_lka_spatial_innovation/all/`。

```bash
python -m sr_lka.platonic.spatial_innovation --dataset "$ds" --split train --limit 0
python -m sr_lka.platonic.spatial_innovation --dataset "$ds" --split val --limit 0
```

两库完整 val 上，二阶矩旋转的单向量结果为 **58.61 / 68.20**（FashionIQ / CIRR）。将空间位移用于第三节原检索头为 **69.00 / 79.35**，原检索头为 **69.15 / 79.42**。

#### 当前最强基线（短指令版）

同一张参考图与同一句修改文字交给冻结的 Qwen。默认指令和详细的检索指令各产生一路分数，两路都读取语言主干第 14、28 层的修改词，详细指令这一路还使用 Qwen 和 DINOv3 的单图向量。短指令版再让 Qwen 用一句简短的检索指令读一遍，只取最后一个有效 token 的向量，修正详细指令对候选图整体外观的打分。两处融合权重均由训练集留出的参考图确定，两库共用同一套训练流程。

**已有权重，直接评测。** 在 `CIR_code/` 下运行。准备原始数据、`../Qwen/Qwen3-VL-Embedding-2B/`、`../DINO/dinov3-vitl16-pretrain-lvd1689m/`，以及对应数据集的完整权重目录 `../CIR_data/runs/<dataset>/sr_lka_short_readout/train/sr_lka/`。迁移到另一台机器时复制整个权重目录，里面也包含逐条验证排名的核对记录。

```bash
python -m torch.distributed.run --standalone --nproc_per_node=2 --module sr_lka.platonic.short_inference \
  --dataset fashioniq --split val --runs ../CIR_data/runs

python -m torch.distributed.run --standalone --nproc_per_node=2 --module sr_lka.platonic.short_inference \
  --dataset cirr --split val --runs ../CIR_data/runs

python -m torch.distributed.run --standalone --nproc_per_node=2 --module sr_lka.platonic.short_inference \
  --dataset cirr --split test1 --runs ../CIR_data/runs
```

结果在 `../CIR_data/runs/<dataset>/sr_lka_short_readout/eval/short_readout/`。验证指标在 `val/all/complete.json`。CIRR 盲测的 `test1/all/recall.json` 和 `test1/all/recall_subset.json` 分别提交到官网的全库和组内检索入口。

| 已归档权重的原图验证结果 | 查询数 | 指标 |
| --- | ---: | --- |
| FashionIQ val | 6,016 | R@10 **59.00**，R@50 **79.30**，两者均值 **69.15** |
| CIRR val | 4,181 | R@1 **51.38**，R@5 **82.13**，Rs@1 **76.70**，后两项均值 **79.42** |

**从头训练。** 准备上述两个冻结模型和原始数据，以下命令会抽取缓存、训练检索头、校准两处融合权重、打包并复核原图验证排名。重新运行会复用缓存和断点。单卡把 `--gpus 2` 改为 `--gpus 1`。

```bash
python -m sr_lka.train_readout --dataset fashioniq --method short --gpus 2 --runs ../CIR_data/runs
python -m sr_lka.train_readout --dataset cirr --method short --gpus 2 --runs ../CIR_data/runs
```

短指令的训练校准曲线在 `<runs>/_checks/platonic_short_readout/<dataset>/calibration.png`。需要对照上一版双读模型时，训练参数改为 `--method dual`，验证模块改为 `sr_lka.platonic.dual_inference` 并加 `--weights-only`。第 4 节单独评测默认指令头。

<details>
<summary>DINOv3 稠密特征实验与复核</summary>

两库完整 val 上，短指令版的主指标为 **69.15 / 79.42**（FashionIQ / CIRR）。用修改指令预测目标图块分布得到 **67.87 / 73.62**，用修改词编辑参考图的局部特征再做单向量检索得到 **64.49 / 74.77**。第三节默认使用上面的短指令权重。

以下命令使用实验服务器已有的 SR-LKA 训练缓存、训练留出权重和原生 DINO 图块缓存。每库占一张卡。以 FashionIQ 为例，CIRR 将数据集改为 `cirr`，将 GPU 改为 1。在各自终端运行。

```bash
export CUDA_VISIBLE_DEVICES=0
python -m sr_lka.platonic.train_patch_constraints --dataset fashioniq --limit 0
python -m sr_lka.platonic.eval_patch_constraints --dataset fashioniq --split val
python -m sr_lka.platonic.train_region_transport --dataset fashioniq --mode dense --epochs 10 --limit 0
python -m sr_lka.platonic.eval_region_transport --dataset fashioniq --mode dense --split val
```

第一组的三种对照在 `../CIR_data/runs/<dataset>/sr_lka_patch_constraints/eval/val/all/complete.json`。第二组把两条命令的 `--mode dense` 都换成 `--mode shared`，可检验 Qwen 能预测的局部成分。对应结果在 `sr_lka_region_transport/eval/<mode>/val/all/complete.json`，训练曲线在同一运行目录的 `train/<mode>/reference_holdout/loss.png`。

关系图与跨空间编辑算子只做了训练留出检验。后者使用上面 `dense` 训练得到的视觉词典。两项结果分别在 `../CIR_data/runs/_checks/platonic_graph_edit_probe/<dataset>/all/` 和 `platonic_commuting_edits/<dataset>/all/`。

```bash
python -m sr_lka.platonic.graph_edit_probe --dataset fashioniq --limit 0
python -m sr_lka.platonic.commuting_edits --dataset fashioniq --limit 0
```

</details>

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
