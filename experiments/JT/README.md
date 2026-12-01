# JT — 跨孕期共享 Encoder 联合训练（Fold 0）

Version: `jt-fold0-v1.0`
Status: Fold 0 三组各 300/300 Epoch 完成；正式评价与配对统计完成。

一个共享 encoder（来自 E1-pre 中孕预训练）+ 独立 early(7类)/mid(9类) decoder。
一个 early batch 配对一个 mid batch，**每对只做一次 `optimizer.step()`**。Early loader 决定 epoch 长度。

| Arm | 中孕分支 | 总 Loss |
|---|---|---|
| JT-C（阴性对照） | 存在但不更新 | `L_early` |
| JT-J | 更新 | `L_early + 1.00 · L_mid` |
| JT-J-Balanced | 更新 | `L_early + 0.37 · L_mid` |

三组共用：fold_0、300 epoch、同一初始化快照（SHA256 `0a31e862…82a3`）、
相同 early batch 数/更新次数/优化器/LR/GT/几何/UID 映射。

## 结论（仅 Fold 0，125 例内部验证）

- Full Angle MAE：**JT-C 3.580 / JT-J 3.725 / JT-J-Balanced 3.763**。
- **所有全队列配对 Bootstrap 95% CI 均跨 0** —— 三组不可区分，点估计偏向 JT-C。
- 0.37 降权未改变早孕任务结果；组间差异主因是**单一 ID1（胸椎）分割失败病例**，
  排除后三组所有指标差距 ≤ 0.17°。
- **联合训练在 Fold 0 未带来临床测量收益。仅单折，不构成五折或泛化结论。**

## 内容

| 文件 | 内容 |
|---|---|
| `report.md` | 设计与假设、架构、训练配置、三组指标、配对 Bootstrap、Ne/Po 分层、ID1 失败机制、结论与下一步 |
| `config.json` | 实际使用的完整配置、三组完成状态、checkpoint SHA256、分层结果、Bootstrap 参数及其核验 |
| `metrics/fold0_headline.csv` | 三组主指标（MAE/MedAE/P90/P95、Card/Ref、Dice/IoU/HD95、ID1/ID6 Dice） |
| `metrics/metric_comparison.csv` | 三组×各指标的均值与分位数 |
| `metrics/paired_bootstrap.csv` | 配对 Bootstrap（ALL / Ne / Po） |
| `metrics/paired_bootstrap_excl_outlier.csv` | 排除单一 ID1 失败病例的敏感性分析（n=124） |
| `metrics/stratified_metrics.csv` | Ne / Po 分层 |
| `metrics/hd95_by_label.csv` | 各标签 HD95 |
| `checkpoints_sha256/fold_0.sha256.csv` | 三组 best/final 权重 SHA256 与共享初始化 SHA |
| `jt_unet.py` `jt_trainer.py` `jt_init.py` `jt_loss.py` `jt_labels.py` `jt_dataloader.py` | 网络、Trainer、初始化、Loss、标签重映射、配对 DataLoader |
| `scripts/` | 初始化快照生成、两组 smoke test、三组正式训练脚本 |
| `tests/` | CPU 单元测试（标签重映射、Loss、初始化、Trainer 装配、网络） |

## Bootstrap 参数

配对 Bootstrap：**10 000 次重采样、seed 42、`numpy.random.default_rng(42)`、95% 百分位 CI、按病例配对**。

这两个参数**不在源 `summary.json` / `comparison_summary.json` 中**，取自此前评价记录；
归档时已用病例级数据只读复现：`paired_bootstrap.csv` 的 36/36 行、`paired_bootstrap_excl_outlier.csv` 的 12/12 行 CI 均逐位精确一致。
未重新计算或修改任何指标。

## 隐私

权重、图像、Mask、预测、训练日志与含 UID 的病例级 CSV **全部保留在 `local/`**，未进入 Git。
`local/phase0/jt_formal/`、`local/phase0/jt_eval_best/` 为原始产物，未被本归档修改。
