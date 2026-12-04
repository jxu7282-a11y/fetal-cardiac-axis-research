# Card Axis / Reference Axis 与 Full Angle 评价体系重构 v1

**日期：** 2026-12-04
**性质：** 结果审计与统计整理。**未训练、未推理、未读取图像或重新计算几何、未修改 GT/Fold/Manifest/checkpoint。**
**产物目录：** `local/phase13/card_axis_evaluation_rebuild/`

## 1. 结论摘要

1. **Card Axis、Reference Axis、Full Angle 是三个不同对象。** Card/Reference 是单轴 180° 周期方向误差；Full Angle 是两轴之间的锐角，只能与 `manual_full_angle` 比较。三者不能互相替代，也不能把同一参考下的 MAE 放进同一个优劣排序。
2. **E0 的 621 例内部结果确实是 OOF。** 每折的 `eval_E0_fold{k}_cases.csv` 只含该折 validation 病例，合并后 621 例各出现一次。项目中没有折内训练集预测，因此 **Train 行保留 NA**，未用 OOF 冒充。
3. **医生只有 Full Angle，没有 Card/Reference 单轴语义。** 历史九医生缓存只保存两条手绘线的锐角；Gold 辅助的 Card/Reference 分配没有应用到医生标注上。因此医生 Card/Reference 单轴误差**不可计算**，本重构不推测。
4. **A/B 两套结果均与既有冻结汇总逐位一致。** Val Card/Ref 3.088°/2.575°、External 2.906°/2.701°，OOF/External Full MAE 3.639°/3.739°。

## 2. 数据来源审计

### 2.1 A 类：Card / Reference

| 项目 | 实际内容 |
|---|---|
| 参考角 | `fixed_gt_v1.csv` 的 `manual_card_axis`、`manual_ref_axis` |
| AI 预测 | `eval_E0_5fold_pooled_cases_withfold.csv`（内部 OOF）、`e0_external_all_metrics_cases.csv`（外部） |
| 角度公式 | `abs((pred - manual + 90) % 180 - 90)`，范围 [0°,90°] |
| 样本键 | UID；1474 例正式样本，重复病例保留 |

### 2.2 B 类：Full Angle

| 项目 | 实际内容 |
|---|---|
| 参考角 | `manual_full_angle`，两条人工线之间的锐角 |
| AI | `pred_full_angle` = `acute_angle_between_lines(pred_card_axis, pred_ref_axis)` |
| 医生 | `local/doctor_audit/doctor_full_angle_png_only.csv`：PNG 版 TAR，两条线锐角；三线删最短；不分配 Card/Reference |
| 样本 | AI：内部 621 + 外部 853；医生：外部 853 × 9 = 7677 条 |

### 2.3 预测来源

- **Retrospective Train：** 没有折内训练集预测。`e0_table_fivefold.csv` 与 `eval_E0_fold{k}_cases.csv` 都是各折 validation 输出，不是 in-sample。Train 行标 NA。
- **Retrospective Val：** 五折 validation 预测拼成 OOF，621 例。
- **Multicenter / Prospective：** 五折 ensemble，`checkpoint_best.pth`，TTA 关闭，853 例。
- **E0 外部 ensemble 不是新模型。** 它是同一五折 E0 权重对外部数据的一次性推理，不能反过来用于模型选择。

## 3. A 类：Card Axis / Reference Axis

### 3.1 E0 Pred Mask

| Dataset | n | Card MAE | Card Acc<5° | Card Acc<7° | Ref MAE | Ref Acc<5° | Ref Acc<7° |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train (Retrospective) | NA | NA | NA | NA | NA | NA | NA |
| Val (Retrospective, OOF) | 621 | 3.088 | 84.38% | 92.75% | 2.575 | 90.18% | 97.42% |
| Test (Multicenter) | 442 | 3.205 | 79.64% | 92.31% | 2.856 | 84.16% | 95.93% |
| Prospective | 411 | 2.585 | 86.37% | 96.59% | 2.534 | 91.48% | 98.54% |

### 3.2 GT Mask 几何基线（独立文件，不与 Pred 混表）

| Dataset | n | Card MAE | Card Acc<5° | Ref MAE | Ref Acc<5° |
|---|---:|---:|---:|---:|---:|
| Retrospective | 621 | 2.839 | 86.15% | 2.502 | 89.69% |
| Multicenter | 442 | 3.370 | 75.79% | 2.774 | 89.82% |
| Prospective | 411 | 2.818 | 84.18% | 2.793 | 88.08% |

GT Mask 是同一几何规则的“上限参考”，不是模型输出。它说明单轴误差存在约 2.5–3.4° 的几何地板，且 Pred 并不必然更差。

## 4. B 类：Full Angle

### 4.1 总体

| Dataset | n | MAE | MedAE | Acc<5° | Acc<7° |
|---|---:|---:|---:|---:|---:|
| Retrospective OOF | 621 | 3.639 | 2.665 | 76.49% | 88.57% |
| Multicenter | 442 | 4.088 | 3.304 | 68.78% | 82.58% |
| Prospective | 411 | 3.365 | 2.888 | 78.59% | 91.24% |
| External total | 853 | 3.739 | 3.077 | 73.51% | 86.75% |

### 4.2 Ne / Po

| Dataset | Class | n | MAE | MedAE | Acc<5° |
|---|---|---:|---:|---:|---:|
| Retrospective OOF | Ne | 571 | 3.290 | 2.605 | 78.81% |
| Retrospective OOF | Po | 50 | 7.619 | 5.035 | 50.00% |
| Multicenter | Ne | 434 | 4.034 | 3.304 | 68.89% |
| Multicenter | Po | 8 | 7.000 | 3.640 | 62.50% |
| Prospective | Ne | 400 | 3.313 | 2.855 | 79.50% |
| Prospective | Po | 11 | 5.231 | 5.320 | 45.45% |

Po 的 n=8/11 属于探索性；不能用这些点估计宣称稳定优劣。

### 4.3 医生：个体平均与组共识（两种口径分开）

**个体平均**：先算每位医生 MAE，再对三位医生取算术平均。

| Cohort | Class | Low | Mid | High |
|---|---|---:|---:|---:|
| Multicenter | Ne (434) | 8.096 | 4.804 | 3.556 |
| Multicenter | Po (8) | 8.636 | 8.486 | 5.477 |
| Prospective | Ne (400) | 7.926 | 4.594 | 3.311 |
| Prospective | Po (11) | 9.019 | 5.171 | 7.287 |

**组共识**：先对每例三位医生的 Full Angle 取 180° 圆均值，再与 `manual_full_angle` 比较。

| Cohort | Class | Low | Mid | High |
|---|---|---:|---:|---:|
| Multicenter | Ne (434) | 6.268 | 4.243 | 2.898 |
| Multicenter | Po (8) | 6.521 | 7.039 | 4.897 |
| Prospective | Ne (400) | 6.212 | 3.931 | 2.747 |
| Prospective | Po (11) | 6.773 | 4.044 | 6.924 |

两者不可互换。个体平均回答“典型医生有多准”，组共识回答“三位医生合并后的方向有多准”。Prospective Po 的高年资组点估计变差，是 11 例小样本的波动，不应解释为高年资能力下降。

### 4.4 ICC(2,1)

医生 Full Angle 的组内一致性，使用历史实现，2,000 次病例级 bootstrap，seed 20261124，180° 逐例展开。

| Cohort | Class | Low | Mid | High | All nine |
|---|---|---:|---:|---:|---:|
| Multicenter | Ne | 0.514 | 0.841 | 0.832 | 0.641 |
| Multicenter | Po | 0.865 | 0.781 | 0.947 | 0.848 |
| Prospective | Ne | 0.504 | 0.838 | 0.882 | 0.652 |
| Prospective | Po | 0.540 | 0.923 | 0.935 | 0.725 |

Po 的置信区间很宽，ICC 仅作描述。AI 是单一算法，主表 ICC 为 NA。

## 5. 为什么此前数值“看起来对不上”

此前 `local/doctor_audit` 与 B2 final_tables 的差距，来自两个独立问题：

1. **测量对象不同。** `doctor_audit` 是 Full Angle；B2 final_tables 的一部分是医生 Card Axis。Full Angle 与 Card Axis 逐例相差的锐角中位数约 45.43°，因此数值不可能相同。
2. **聚合方式不同。** `doctor_audit` 早期分组表先对每例三位医生取角度均值再算误差（case_mean），本重构的个体平均是先算每位医生 MAE 再平均。即使同为 Full Angle，两者也有差异。

本重构以**指标定义**为分界线：A 类只用单轴参考；B 类只用 `manual_full_angle`；医生 Full Angle 只从 PNG TAR 缓存读取，不把 Card Axis 冒充 Full Angle。

## 6. 不可计算 / 缺失项目

| 项目 | 状态 | 原因 |
|---|---|---|
| Train (Retrospective) 预测 | NA | 没有折内训练集预测；OOF 不能冒充 |
| 医生 Card/Reference 单轴误差 | 不可计算 | 历史医生缓存只有 Full Angle，未做 Gold 辅助 C/R 分配 |
| Retrospective 医生 Full Angle | 缺失 | 九医生标注只覆盖外部 853 例 |
| AI ICC | NA | 单一算法不构成组内评价者 |
| Po 稳定推断 | 不成立 | n=8/11；仅探索性 |

## 7. 产物

`local/phase13/card_axis_evaluation_rebuild/`：

- `run_rebuild.py`：只读重建脚本
- `axis_evaluation.csv` / `.md` / `.tex`：A 类 Pred 表
- `axis_gt_mask_baseline.csv`：A 类 GT Mask 基线（独立）
- `full_angle_overall.csv`、`full_angle_by_class.csv`、`full_angle_by_cohort.csv`、`full_angle_by_cohort_class.csv`
- `full_angle_nine_doctors.csv`：D01–D09 逐人
- `full_angle_seniority_groups.csv`：个体平均
- `full_angle_seniority_consensus.csv`：组共识
- `full_angle_seniority_icc.csv`：ICC(2,1)
- `full_angle_tables.tex`：论文 LaTeX 表
- `metadata.json`：来源、样本、缺失与缓存覆盖

## 8. 边界声明

- 本报告只重构评价，不改变任何历史实验定义或结果。
- 不将 GT Mask 基线宣称为模型性能。
- 不将 Full Angle 与 Card/Reference 单轴误差放在同一优劣比较中。
- 不因外部/前瞻结果回头选择模型或参数。
