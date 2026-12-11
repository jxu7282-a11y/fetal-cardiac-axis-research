# 早孕期 ID6-only 场级异常识别（F1）v1

**日期：** 2026-12-06  
**脚本：** `scripts/43_id6_f1_anomaly_detection.py`  
**输入：** 已完成的 `local/id6_f0/` 场级与组件级统计；不重跑 F0  
**范围：** 纯 CPU、只读；未训练、未推理、未修改 Mask/GT/Manifest/Fold/checkpoint  
**病例级结果：** `local/id6_f1/`（不入 Git）

## 1. 结论

ID6-only 组合异常分数具有**明确的队列内排序能力**：Retrospective ROC-AUC 为 0.993–0.998，Multicenter 为 0.960–0.961。但固定 Q99 操作点在三队列的报警率分别是 0.81%–1.77%、10.86%–11.99%、0.49%–0.97%，显示明显分布移位；Multicenter 虽检出 5/5 已知严重病例，同时产生 44–49 例 FP，Precision 仅 0.075–0.094。

因此，结论是：**ID6-only 异常识别有诊断/筛查价值，尚不具备跨队列稳定的可部署操作点价值；不应仅凭 F1 进入 G2。** 外部与前瞻队列结果没有参与阈值、特征或公式选择。

## 2. 冻结协议与校准修正

- 固定 7 个特征：`total_area_norm`、`component_count`、`largest_component_share`、`top2_component_share`、`top2_centroid_distance_norm`、`spatial_dispersion_norm`、`bbox_occupancy`。
- 每个特征用参考分布做双侧经验尾部检验，转换为 `-log10(p)`；7 个分数取最大值作为案例级组合分数，`score_driver` 记录最大项。
- 阳性标签沿用 F0 冻结定义：`maxcc_selection_wrong_id6` 或 `centroid_shift_id6 > 50 px`。GT 只用于事后评价。
- Retrospective 检测使用五折交叉拟合：每个 Fold 的案例相对其余四折评分；阈值同样只用其余四折建立。
- 校准修正：原脚本的阈值分数将每个参考案例也纳入其自身经验分布，存在轻微乐观偏差。本次仅将**校准分数的参考集**改为 Leave-One-Out（LOO）；检测样本评分公式、7 特征、Q99 和报警规则未改。
- Multicenter 与 Prospective 使用全部 Retrospective 621 例建立的固定 LOO-Q99；未用外部队列调阈值。
- 校准审计显示，LOO 与原始内样本 Q99 的差异最大为 0.476 分，出现在 n≈497 的单折；固定 621 例阈值为 **A/B/C 均为 2.315970**。

## 3. 五折阈值与内部报警

| 方法 | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | 全 621 固定 |
|---|---:|---:|---:|---:|---:|---:|
| A | 2.218360 | 2.219235 | 2.219235 | 2.219235 | 2.696356 | 2.315970 |
| B | 2.218360 | 2.219235 | 2.219235 | 2.219235 | 2.238320 | 2.315970 |
| C | 2.242216 | 2.238320 | 2.238320 | 2.238320 | 2.696356 | 2.315970 |

Retrospective 的内部报警数分别为 A 11/621、B 10/621、C 5/621；报警率 1.77%、1.61%、0.81%。

## 4. 检出结果

`positive_N` 为冻结 F0 严重标签数；`known` 为 F0 已知严重病例行数。Prospective 在冻结标签下无阳性病例，因此 Sensitivity、Precision、F1、AUC 不定义。

| 队列 | 方法 | N | 阳性 | 报警数 | 报警率 | 已知病例命中 | Sens | Spec | Precision | F1 | ROC-AUC | FP | FN |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| Retrospective | A | 621 | 2 | 11 | 1.77% | 2/2 | 1.000 | 0.985 | 0.182 | 0.308 | 0.994 | 9 | 0 |
| Retrospective | B | 621 | 2 | 10 | 1.61% | 2/2 | 1.000 | 0.987 | 0.200 | 0.333 | 0.998 | 8 | 0 |
| Retrospective | C | 621 | 2 | 5 | 0.81% | 1/2 | 0.500 | 0.994 | 0.200 | 0.286 | 0.993 | 4 | 1 |
| Multicenter | A | 442 | 5 | 53 | 11.99% | 5/5 | 1.000 | 0.890 | 0.094 | 0.172 | 0.960 | 48 | 0 |
| Multicenter | B | 442 | 4 | 48 | 10.86% | 5/5 | 1.000 | 0.900 | 0.083 | 0.154 | 0.960 | 44 | 0 |
| Multicenter | C | 442 | 4 | 53 | 11.99% | 5/5 | 1.000 | 0.888 | 0.075 | 0.140 | 0.961 | 49 | 0 |
| Prospective | A | 411 | 0 | 4 | 0.97% | 0/0 | — | 0.990 | — | — | — | 4 | 0 |
| Prospective | B | 411 | 0 | 2 | 0.49% | 0/0 | — | 0.995 | — | — | — | 2 | 0 |
| Prospective | C | 411 | 0 | 3 | 0.73% | 0/0 | — | 0.993 | — | — | — | 3 | 0 |

已知 F0 严重病例的命中：Retrospective A/B 为 2/2，C 为 1/2；Multicenter A/B/C 均为 5/5。Multicenter 的 B/C 仅 4 个冻结阳性案例，但第 5 个 F0 已知严重案例仍触发，故显示 5/5。

## 5. 特征与误差结构

- 已知 Multicenter 严重病例的最大驱动特征在三方法下均为 `component_count`；报警集合的驱动更分散，主要是 `bbox_occupancy`、`component_count`、`largest_component_share` 和 `top2_centroid_distance_norm`。
- 各队列单变量 AUC 的方向不一致：Retrospective 的 `component_count`、`largest_component_share`、`top2_component_share` 等有强分离；Multicenter 则以 `largest_component_share`、`component_count`、`spatial_dispersion_norm` 为强分离项。该现象与 F0 发现的“远端 FP 累积/最大组件排序错误”的队列特异性一致。
- Multicenter 大量 FP 说明：对目标机制具有高排序能力，并不等于 Q99 在跨队列时具有低误报率。不能用该队列结果回调 Q99。

## 6. 跨队列价值与 G2

- **跨队列价值：** 有。异常分数能稳定把已知严重病例排在队列高分端，AUC 支持其作为筛查/诊断信号。
- **可部署价值：** 暂未成立。外部报警率约 11%，Precision 约 8%–9%，无法直接作为自动门控；Retrospective C 还漏检 1/2 阳性。
- **G2 决策：** **暂不进入 G2。** G2 是 ID1 空间锚定修复，须先有可接受的跨队列异常识别操作点；当前 FP 负担过高，且 Prospective 没有可评价的冻结严重标签。若用户要求，下一步只能另行预注册“异常分数的队列校准/报警预算”研究，并用独立数据验证；不得在 Multicenter/Prospective 上调阈值。

## 7. 产物

- `local/id6_f1/protocol_frozen.json`、`protocol_frozen.md`：实际执行的冻结协议。
- `thresholds.csv`、`calibration_audit.csv`：五折与固定阈值，以及 LOO/内样本 Q99 审计。
- `detection_summary.csv`、`report_table.csv`：三队列 × A/B/C 检出指标。
- `known_severe_detection.csv`、`false_negatives.csv`、`false_positives.csv`：病例级交付（不入 Git）。
- `roc_curves.csv`、`pr_curves.csv`、`univariate_auc.csv`：排序与单变量统计。
- `case_scores_compact.csv`、`features.csv`、`metadata.json`、`analysis.log`：可复核评分与运行记录。

## 8. 执行说明

首次完整运行在生成紧凑表时因重复列合并名（`_x`/`_y`）报 `KeyError`，已停止重试。已完成的 `case_scores.csv` 和检测汇总没有丢失；仅从该评分表恢复紧凑表、已知病例、FP/FN 和元数据，未重算特征或评分。脚本已最小修正列名映射，后续完整重跑可直接完成。
