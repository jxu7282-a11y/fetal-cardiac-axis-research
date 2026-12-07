# B1：λ-MST 与 TLS 的 Card 单轴配对评价 v1

日期：2026-12-07
范围：Fold 0 全部 125 例 E0 Pred Mask（Ne 115、Po 10，均为回顾性）
GT：`local/phase0/fixed_gt_v1.csv::manual_card_axis`
预测：`local/b1_lambda_mst/case_level.csv::lambda_theta_deg`、`tls_theta_deg`
本轮只做固定预测结果的配对评价；未训练、未推理、未调参、未按误差删除病例。

## 1. 结论

125 例全部完成一对一读取与配对，λ-MST 和 TLS 均无缺测。Card MAE 分别为 **2.513°** 和 **2.452°**；λ-MST 相对 TLS 的配对差 **ΔMAE = +0.061°（95% CI −0.117° 至 +0.241°）**，方向为 λ-MST 略差但区间跨 0，不能认为两者在 Fold 0 有可区分的平均 Card 误差。逐例看，λ-MST 误差更小的有 59 例，更大的有 66 例，没有阈值内的完全相等病例。

这与 B1-0 的几何结论一致：λ-MST 与 TLS 来自同一 Skeleton-mid 中段路径，几何方向高度重合，因此 Card 轴评价未显示 λ-MST 带来独立的方向增益。R 未用于筛选或解释临床准确性。

## 2. 数据与口径

| 项目 | 定义 |
|---|---|
| 病例集合 | `fold_v2.csv` 中 `fold==0` 的 125 个唯一 UID |
| GT 字段 | `manual_card_axis`（TAR 两条人工线经 Gold Mask 固定几何语义分配后的 Card 单轴） |
| 预测字段 | B1 `lambda_theta_deg`、`tls_theta_deg` |
| 合并 | 仅按 `uid`，B1→Fold→GT 分别为 `one_to_one` |
| 角度误差 | `abs((pred − manual_card_axis + 90) mod 180 − 90)`，范围 0°–90° |
| 配对差 | `err_lambda − err_tls`；负值表示 λ-MST 更接近 Card GT |
| Bootstrap | 10,000 次，seed=42，按 `case_id` 聚类重采样；Fold 0 的 125 个 `case_id` 均唯一 |

未读取 `manual_full_angle`，也未使用 GT Mask 方向替代 E0 Pred Mask 预测。

### 2.1 输入核验

| 检查 | 结果 |
|---|---:|
| B1 行数 / 唯一 UID | 125 / 125 |
| Fold 0 行数 / 唯一 UID | 125 / 125 |
| B1 UID 集合等于 Fold 0 | 是 |
| 合并后行数 / 唯一 UID / 唯一 case_id | 125 / 125 / 125 |
| `manual_card_axis` 有限值 | 125/125 |
| λ-MST、TLS 角度有限值 | 125/125 |
| λ-MST 可用 | 125/125 |
| B1 TLS 与 Phase 12 `pred_skel_mid_angle` 最大轴向差 | 0.0° |

最后一项确认本轮 TLS 与 Phase 12 正式评价使用的是同一冻结定义；因此 TLS Card MAE 2.452° 与 Phase 12 Fold 0 Pred Skeleton-mid MAE 2.4518° 一致。

## 3. 评价结果

### 3.1 方法各自的结果

| 方法 | n_valid / 总例数 | 覆盖率 | MAE | MedAE | P95 | Acc@5° | Acc@7° | 最大误差 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| λ-MST | 125/125 | 100% | 2.513° | 1.978° | 5.791° | 91.2% | 98.4% | 13.763° |
| TLS | 125/125 | 100% | 2.452° | 1.886° | 6.347° | 87.2% | 96.0% | 12.009° |

`Acc@5°` 和 `Acc@7°` 均采用严格小于（`error < 5°`、`error < 7°`），与 Phase 12 的 `Acc@5°` 计算口径一致。P95 使用 NumPy `percentile(error, 95)`。两方法均有 125 个有效病例，因此各自指标与配对分析使用相同的分母。

### 3.2 配对差与 Bootstrap

| 指标 | 结果 |
|---|---:|
| 配对病例数 | 125 |
| Bootstrap 聚类数 | 125 |
| ΔMAE = λ-MST − TLS | +0.061° |
| 95% CI | −0.117° 至 +0.241° |
| λ-MST 改善（Δ < 0） | 59 例 |
| λ-MST 变差（Δ > 0） | 66 例 |
| 误差相同（Δ = 0） | 0 例 |

配对差的中位数为 +0.050°，四分位区间 −0.723° 至 +0.794°，范围 −2.254° 至 +3.538°。区间跨 0，且改善与变差病例数接近，不支持 λ-MST 在平均 Card 误差上系统性优于 TLS。

## 4. 病例级观察

| CASE | 分层 | λ-MST 误差 | TLS 误差 | Δ（λ−TLS） |
|---:|---|---:|---:|---:|
| 116 | Po | 13.763° | 12.009° | +1.755° |
| 119 | Po | 11.340° | 11.963° | −0.623° |
| 039 | Ne | 6.632° | 5.137° | +1.495° |
| 121 | Po | 6.251° | 8.359° | −2.108° |
| 104 | Ne | 6.188° | 7.571° | −1.382° |

误差 >10° 的病例为 CASE 116 和 119，λ-MST 与 TLS 在这两例上误差同属高位，但排序并不一致；这不是新增失败或删除病例。Fold 0 的 Ne/Po 分层仅有 115/10 例，Po 样本过小，本报告不据此推断分层效应，也不将 R 低解释为方向误差。

## 5. 解释边界

- 结果为与既有单医生 `manual_card_axis` 的一致性评价，不表示算法优于医生，也不表示临床准确性。
- 这是固定 125 例、单一 Fold、单一预测 Mask 来源的描述性结果；没有外部队列或前瞻队列重复。
- λ-MST 与 TLS 使用同一 Skeleton-mid 路径，二者并非独立方向源；不能把小幅差异解释为新的信息通道。
- 未计算 Full Angle、Card 候选分层或医生间一致性；`manual_full_angle` 未被读取。
- 保留全部 125 例，不按 R、误差或病例类型筛选；没有调整任何算法或评价参数。

## 6. 交付物与复现

- 评价脚本：`scripts/card_axis_lambda_mst_b1_card_evaluation.py`
- 病例级结果：`local/b1_lambda_mst/card_evaluation_case_level.csv`
- 本报告

脚本直接加载 Phase 12 的 `axial`、`describe` 和 `bootstrap_delta`，只补充严格的 `Acc@7°`；不复制其主程序，不修改历史评价文件。病例级 CSV 含 UID、匿名 CASE、分层、GT、两种预测角、两种 Card 误差和配对差。

本轮未保存额外 JSON、图片、日志或配置，未修改历史文件，也未执行 Git 写操作。
