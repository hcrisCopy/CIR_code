# 小实验与分析

这里放**不进入主实验表**的东西：探针、统计、可视化。它们不训练、不改 checkpoint，产物
写到 `../CIR_data/analysis/`，与 `../CIR_data/runs/` 严格分开。

主实验（训练、评测、消融跑分）在 `../train_method.py` 与 `../evaluate_method.py`，
产物在 `../CIR_data/runs/<dataset>/<run>/`。

## probe_edit.py

回答三个问题，只读 `part` / `global` 资产，CPU 上几分钟：

| 输出 | 含义 | 判据 |
|---|---|---|
| `auc.keep` | 部件存活率能不能把 target 和同类别干扰项分开 | ≥ 0.65 才做精排 |
| `auc.moved` | 变化量（取负）的区分度 | 同上，作为交叉验证 |
| `change_rank.cumulative_explained` | 目标侧 8 维变化的前 k 维解释方差 | 前 3 维 ≥ 0.60 才保留传导模块 |
| `probe.png` | 平均指派矩阵 + 逐部件变化曲线 | 看图确认外点是否集中 |

```bash
python analysis/probe_edit.py --dataset fashioniq --split val --queries 200 --distractors 8
python analysis/probe_edit.py --dataset cirr --split val --queries 200 --distractors 8
```

产物：`../CIR_data/analysis/probe_edit/<dataset>/<split>/{report.json, probe.png}`。

## probe_rerank.py

检验最后一个重排候选：**文本条件化**的受限匹配。分数只算"词与（被路由到的）候选部件"
的相似度，从不比较候选与参考的距离，所以理论上不沾"离参考近"的捷径。

| 输出 | 含义 |
|---|---|
| `auc.route` | 词 → 参考部件归属 → DINO 路由 → 候选部件的匹配度 |
| `auc.maxsim` | 不路由，词对候选所有部件取最大（≈ ColPali） |
| `auc.noroute` | 不路由，词对候选部件取平均 |

`route` 必须同时高于 `maxsim` 与 `noroute`，否则路由这一步没价值。

```bash
python analysis/probe_rerank.py --dataset cirr --split val --mining similar
```

## probe_adjacency.py

检验"序"而不是"距离"：参考图的部件邻接图，在目标里是否比在难干扰项里更完整。
分数是 kNN 图的 Jaccard，用部件质心算，不需要主干、不需要文本。

**需要先重抽 `part`**（新版多存了 `cent` 表）：

```bash
python -m torch.distributed.run --standalone --nproc_per_node=1 -- extract.py --dataset cirr --split val --stage part --clean
```

## probe_dense.py

在 **patch 原生分辨率**上做编辑验证，直接读 `raw`（不经过部件、不经过池化）：

| 统计量 | 含义 | 判据 |
|---|---|---|
| `keep_0.1/0.2/0.3` | 参考 patch 里还有对应物、且残差小的比例（分母是全部 patch） | 最像干扰项下 AUC ≥ 0.70 |
| `concentration` | 外点落在最密 3×3 区域里的比例 | 明显高于 1/49 才说明"改在一处" |
| `residual_mean` | 互相匹配上的那些 patch 的平均残差 | 辅助参考 |

`--space dino` 与 `--space clip` 各跑一次，就是"DINO 空间 vs CLIP 空间"那条消融。

```bash
python analysis/probe_dense.py --dataset cirr --split val --space dino --mining similar
python analysis/probe_dense.py --dataset cirr --split val --space clip --mining similar
```

只读 `raw`，不用重抽任何东西。

## overfit_reader.py

回答一个问题：**可学的读出模块能不能在 200 条三元组上过拟合。**

冻结 DINOv3 与文本塔，只训 `reader.CoReader`（先读参考、再带着参考读候选、最后用文本判决）。
如果训练集 AUC 拉不到 0.9，架构或损失就是错的，加数据没用；拉得上去，剩下的才是泛化问题。

```bash
python analysis/overfit_reader.py --dataset cirr --queries 200 --steps 400
python analysis/overfit_reader.py --dataset fashioniq --queries 200 --steps 400
```

产物 `../CIR_data/analysis/overfit_reader/<dataset>/{summary.json, overfit.png}`。

## 约定

- 每个脚本都必须有 `--output-root`，默认 `../CIR_data/analysis`，不允许写进 `runs/`；
- 不加载主干、不写 checkpoint、不改资产；
- 结论写进 `CIR_research/notes/`，脚本只负责出数。
