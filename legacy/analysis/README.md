# 小实验与分析

这里放**不进入主实验表**的东西：诊断、统计、可视化。不训练主模型、不改 checkpoint，
产物写到 `../CIR_data/analysis/`，与 `../CIR_data/runs/` 严格分开。

主流程（抽特征 / 短名单 / 训练 / 评测）在 `../README.md`。

## 仍在使用的

`overfit_reader.py`——门禁测试，唯一还在主流程里的脚本：

```bash
python analysis/overfit_reader.py --dataset cirr --queries 200 --steps 400
```

训练 AUC ≥ 0.90 才值得上全量训练；0.70–0.90 先调结构；≈0.55 说明结构学不动。

## 已归档：结论已定，不必再跑

| 脚本 | 结论 |
|---|---|
| `probe_edit.py` | 部件级变化量（垃圾箱质量）在"与参考最像的"干扰项上 AUC 从 0.91 掉到 0.48，FIQ 反向到 0.29。它测的是"离参考多远"，不是"改对没有"。**不作为打分项。** |
| `probe_dense.py` | 提到 patch 级（441 个样本 + 互最近邻）也没救回来：CIRR `keep_0.2` 的 AUC 0.54，FIQ 反向 0.36。根因是 `1−cos` 测的是像素级同一性，近重复图天然占优。 |
| `probe_rerank.py` | 文本条件化的部件匹配 `route` 没有超过不路由的 `maxsim`（CIRR 0.5665 对 0.5655，FIQ 0.6118 对 0.5703）。**DINO 的 8×8 路由作为索引没有价值。** |
| `probe_adjacency.py` | 未跑。需要 `part` 阶段重抽一次以生成 `cent` 表；这是 DINO 唯一还没被否掉的用法（序结构而非距离）。 |

三份诊断指向同一个失效模式：**任何"与参考的相似/距离"类信号，在真正的决策边界上都在
奖励"离参考更近"。** 换编码器（CLIP→DINO）、换粒度（8→441）、换统计量（均值→内点率）
都不改变结论。

## 约定

- 每个脚本都必须有 `--output-root`，默认 `../CIR_data/analysis`，不允许写进 `runs/`；
- 不加载主干做训练、不写 checkpoint、不改资产；
- 新结论写进 `CIR_research/notes/`，脚本只负责出数。
