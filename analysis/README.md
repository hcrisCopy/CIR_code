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

## 约定

- 每个脚本都必须有 `--output-root`，默认 `../CIR_data/analysis`，不允许写进 `runs/`；
- 不加载主干、不写 checkpoint、不改资产；
- 结论写进 `CIR_research/notes/`，脚本只负责出数。
