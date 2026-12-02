# COMBINER（TIP 2026）复现

在 `CIR_code/` 执行。模型、损失和独立召回校验使用 [作者的固定版本](https://github.com/iLearn-Lab/TIP26-COMBINER/tree/4feab4c9af99c4db6f0c24bcba4a32990806fc95)。训练参数取自[论文 §IV-A](https://arxiv.org/html/2606.04604v1)，CIRR 和 FashionIQ 各训一套权重。

### 为作者原版 COMBINER 下载 FashionIQ 图片

在本机的 `CIR_code/` 下执行，普通 Python 3.9+ 环境即可。

```bash
python -m pip install requests Pillow tqdm
python download_fashioniq.py --output-dir ../CIR_data/datasets/FashionIQ --workers 8 --timeout 20 --retries 2 --limit-per-category 0
```

图片按发布链接原样保存到 `FashionIQ/resized_image/{dress,shirt,toptee}/<ASIN>.jpg`。`--limit-per-category 3` 可先试每类 3 张。重跑会校验已有图片并补缺，失败项写入 `FashionIQ/download_failures.csv`。[图片链接及作者补图](https://github.com/hongwang600/fashion-iq-metadata/tree/3bb39d7d9a024d92f1b0fd0929b38d73dff24a0a/image_url) · [原版图片加载代码](https://github.com/iLearn-Lab/TIP26-COMBINER/blob/4feab4c9af99c4db6f0c24bcba4a32990806fc95/datasets_openclip.py#L101)

### 准备

已部署服务器进入 `CIR_code/` 后激活独立环境。

```bash
conda activate combiner
```

新机器从 `CIR_code/` 执行以下命令。数据使用已有的 `../CIR_data/datasets/`。

```bash
conda create -n combiner python=3.12 -y
conda activate combiner
source /etc/network_turbo
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r combiner/requirements.txt
hf download laion/CLIP-ViT-H-14-laion2B-s32B-b79K open_clip_pytorch_model.bin \
  --revision 1c2b8495b28150b8a4922ee1c8edee224c284c0c \
  --local-dir ../CIR_data/checkpoints/combiner/CLIP-ViT-H-14-laion2B-s32B-b79K
python -m combiner.prepare --data-root ../CIR_data/datasets \
  --clip-path ../CIR_data/checkpoints/combiner/CLIP-ViT-H-14-laion2B-s32B-b79K/open_clip_pytorch_model.bin
```

准备脚本固定 `combiner/upstream/` 的作者代码，校验骨干权重的 SHA-256 并将它链接到 `combiner/Pretrain_Model/CLIP-ViT-H-14-laion2B-s32B-b79K/`。三份拼写词典会补齐并校验到 `../CIR_data/datasets/fashionIQ_dataset/captions/`。作者发布的是初始化骨干，训练后每个数据集各自生成 `best.pt`。[骨干权重](https://huggingface.co/laion/CLIP-ViT-H-14-laion2B-s32B-b79K) · [拼写词典](https://github.com/iLearn-Lab/TPAMI24-LIMN/tree/7d7bc9b116f594a65ac22457491edf28a88d3c3e/correct_files)

### 单卡 24 GB 训练

```bash
python -m combiner.train --dataset cirr --data-root ../CIR_data/datasets \
  --clip-path combiner/Pretrain_Model/CLIP-ViT-H-14-laion2B-s32B-b79K/open_clip_pytorch_model.bin \
  --output-dir ../CIR_data/runs/cirr/combiner/train --epochs 10 --batch-size 32 \
  --encoder-microbatch 0 --checkpoint-encoder --eval-batch-size 16 --workers 4 \
  --clusters 1900 --global-tokens 4 --local-tokens 4 --lr 1e-4 --clip-lr 1e-6 \
  --temperature 0.1 --rho 1.6 --kappa 0.5 --mu 0.5 --limit 0 --val-limit 0 --save-restart

python -m combiner.train --dataset fashioniq --data-root ../CIR_data/datasets \
  --clip-path combiner/Pretrain_Model/CLIP-ViT-H-14-laion2B-s32B-b79K/open_clip_pytorch_model.bin \
  --output-dir ../CIR_data/runs/fashioniq/combiner/train --epochs 10 --batch-size 32 \
  --encoder-microbatch 0 --checkpoint-encoder --eval-batch-size 16 --workers 4 \
  --clusters 1900 --global-tokens 4 --local-tokens 4 --lr 1e-4 --clip-lr 1e-6 \
  --temperature 0.1 --rho 1.6 --kappa 0.5 --mu 0.5 --limit 0 --val-limit 0 --save-restart
```

`--encoder-microbatch 0` 让单卡一次编码全部 32 对样本，`--checkpoint-encoder` 在反向传播时重算编码器激活。RTX 4090 上用这套设置完成了两次 AdamW 更新，实测峰值显存为 15.57 GiB。

八卡使用 `python -m torch.distributed.run --standalone --nproc_per_node=8 --module combiner.train` 替换训练命令开头的 `python -m combiner.train`。验证入口同样支持八卡。

项目按作者发布代码保留聚类与训练的两次独立打乱、丢弃尾批，以及按批次位置读取聚类标签的行为。第一轮只计算样本级损失，从第二轮开始使用 FAISS 聚类。若只调试 1 个 epoch，可设 `--limit 96 --epochs 1`；验证仍覆盖所选协议的整个图库。

每轮在 `validation/epoch-N/` 保存指标与对照表。CIRR 按七项召回之和、FashionIQ 按三类 R@10 之和选择 `best.pt`。训练目录内还有 `history.json` 和 `loss.png`。

`--save-restart` 保存逐位无损压缩的 AdamW 状态，日志打印压缩前后大小。写入新一轮时需要同时容纳新旧断点。中断后重跑原命令可从上一完整 epoch 续训，旧版 `optimizer.pt` 也可读取。只保留最佳权重时用 `--no-save-restart`，重建阶段用 `--clean`。

### 验证和测试

```bash
python -m combiner.evaluate --dataset cirr --split val --data-root ../CIR_data/datasets \
  --clip-path combiner/Pretrain_Model/CLIP-ViT-H-14-laion2B-s32B-b79K/open_clip_pytorch_model.bin \
  --checkpoint ../CIR_data/runs/cirr/combiner/train/best.pt \
  --output-dir ../CIR_data/runs/cirr/combiner/eval/val --batch-size 16 --workers 4 --limit 0

python -m combiner.evaluate --dataset cirr --split test1 --data-root ../CIR_data/datasets \
  --clip-path combiner/Pretrain_Model/CLIP-ViT-H-14-laion2B-s32B-b79K/open_clip_pytorch_model.bin \
  --checkpoint ../CIR_data/runs/cirr/combiner/train/best.pt \
  --output-dir ../CIR_data/runs/cirr/combiner/eval/test1 --batch-size 16 --workers 4 --limit 0

python -m combiner.evaluate --dataset fashioniq --split val --data-root ../CIR_data/datasets \
  --clip-path combiner/Pretrain_Model/CLIP-ViT-H-14-laion2B-s32B-b79K/open_clip_pytorch_model.bin \
  --checkpoint ../CIR_data/runs/fashioniq/combiner/train/best.pt \
  --output-dir ../CIR_data/runs/fashioniq/combiner/eval/val --batch-size 16 --workers 4 --limit 0
```

验证结果为 `metrics.json` 和 `comparison.md`。相同向量会交给作者原版 `test.py` 核对每个召回率。CIRR `test1/` 输出 `recall.json` 和 `recall_subset.json`，分别提交至[官方评测站](https://cirr.zheyuanliu.me/evaluate)。
