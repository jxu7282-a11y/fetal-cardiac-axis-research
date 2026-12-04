# Card Axis Full Angle 阳性病例失败机制分析 v1

**日期：** 2026-12-04
**范围：** Phase 14，只读冻结缓存；不训练、不推理、不修改历史结果
**病例级产物：** `local/phase14/card_axis_full_angle_positive_failure_analysis/`（不进入本报告）

## 1. 结论摘要

在完全冻结 Reference Axis、使用同一病例和同一 Full Angle 公式的条件下，Skeleton-mid Card 相对 OBB Card 在全体 1474 例中带来小幅但一致的 Full Angle MAE 改善：**3.70° → 3.14°，配对 ΔMAE = −0.56°（95% CI −0.70 至 −0.42）**。改善主要见于 Ne、回顾性和多中心；前瞻性 Po 的平均值因单个骨架方向异常而反向，不能据此认为 Skeleton-mid 在 Po 中稳定优于 OBB。

69 例 Po 的总体改善为 **7.17° → 6.28°，ΔMAE = −0.89°（95% CI −2.42 至 +1.08）**，方向有利但未达统计显著；中位配对差为 −0.76°，43/69 例改善、26/69 例变差。外部 19 例 Po 的中位差为 −1.53°，但均值差仅 −0.31°（95% CI −4.63 至 +5.93），说明结果受少数高杠杆病例影响，不能外推为稳定疗效。

外部 Po 九医生比较中，两种 AI 方法均优于**医生个体平均**，但均未优于**九医生组共识**：OBB 5.98°、Skeleton 5.67°，个体平均 7.32°，共识 4.75°。因此“AI 超过平均医生”与“AI 达到组共识”必须分开表述；本研究的证据只支持前者。

失败并非单纯分割 Dice 问题。Po 中 AI Full Angle 误差与 Card 方向几何误差、ID5 分割质量和九医生分歧同时相关；高误差病例的 ID5 Dice 更低、预测/GT 几何差更大、九医生分歧更大。OBB 与 Skeleton 的失败模式不同：OBB 更直接受 Card 区域方向偏差影响，Skeleton 对走廊骨架的局部断裂或异常走向更敏感。

## 2. 数据、冻结规则与有效样本

| 队列 | Ne | Po | 合计 |
|---|---:|---:|---:|
| Retrospective OOF | 571 | 50 | 621 |
| Multicenter（外部） | 434 | 8 | 442 |
| Prospective（前瞻） | 400 | 11 | 411 |
| **合计** | **1405** | **69** | **1474** |

- 正式病例与队列数量和合同一致；1474 个 `uid` 唯一。
- 两种方法使用完全相同的病例、`manual_full_angle` 和 `pred_ref_axis`。
- Reference 未重算、未替换、未重新拟合；`pred_full_angle` 与原冻结 `acute(pred_card_axis, pred_ref_axis)` 的最大差为 `5.7e-14°`，可视为浮点零。
- 原 OBB Card 与冻结 `pred_obb_angle` 完全一致（最大差 0°）。
- Skeleton-mid 在 1474/1474 例可用；Reference 缺失 0 例；无无效病例。
- Full Angle 公式固定为 `acute_angle_between_lines(card_axis, fixed_reference_axis)`；误差为 `abs(pred_full_angle − manual_full_angle)`。
- `retrospective` 只使用现有五折 OOF；`multicenter` 与 `prospective` 均作为冻结外部评价，不参与任何模型或阈值选择。

**数据合同位置说明：** 项目根目录没有 `cardiac_axis_data_contract_v1.yaml`；实际可读合同位于 `docs/original_specs/cardiac_axis_data_contract_v1.yaml`。本次以其队列角色、Full Angle 定义和 Reference 冻结条款为准，未修改任何合同或数据。

## 3. 两种 Card 方法的配对 Full Angle 比较

Δ = Skeleton-mid 误差 − OBB 误差；负值表示 Skeleton-mid 更好。

| 范围 | N | OBB MAE | Skeleton MAE | ΔMAE（95% CI） | 改善/变差 | >10°（OBB→Skeleton） |
|---|---:|---:|---:|---:|---:|---:|
| 全体 Ne | 1405 | 3.53° | 2.98° | **−0.54°（−0.66 至 −0.43）** | 829/576 | 48→22 |
| 全体 Po | 69 | 7.17° | 6.28° | −0.89°（−2.42 至 +1.08） | 43/26 | 16→11 |
| 全体合计 | 1474 | 3.70° | 3.14° | **−0.56°（−0.70 至 −0.42）** | 872/602 | 64→33 |
| 回顾性 Ne | 571 | 3.29° | 2.71° | **−0.58°（−0.75 至 −0.41）** | 349/222 | 18→9 |
| 回顾性 Po | 50 | 7.62° | 6.51° | **−1.11°（−2.37 至 −0.01）** | 28/22 | 13→10 |
| 多中心 Ne | 434 | 4.03° | 3.38° | **−0.66°（−0.90 至 −0.44）** | 247/187 | 25→11 |
| 多中心 Po | 8 | 7.00° | 2.04° | **−4.96°（−9.08 至 −1.54）** | 7/1 | 2→0 |
| 前瞻 Ne | 400 | 3.31° | 2.95° | **−0.36°（−0.57 至 −0.14）** | 233/167 | 5→2 |
| 前瞻 Po | 11 | 5.23° | 8.31° | +3.08°（−2.34 至 +12.70） | 8/3 | 1→1 |
| 外部 Ne | 834 | 3.69° | 3.17° | **−0.52°（−0.67 至 −0.36）** | 480/354 | 30→13 |
| 外部 Po | 19 | 5.98° | 5.67° | −0.31°（−4.63 至 +5.93） | 15/4 | 3→1 |

### 3.1 解读

1. **全体与 Ne：** Skeleton-mid 的改善虽小，但配对置信区间不跨 0，且 >10° 大误差例数约减半，说明方向不是随机噪声。
2. **Po：** 总体均值改善但区间跨 0；中位数仍小幅改善。Po 的异质性远高于 Ne，不能把全体结果直接外推为 Po 的稳定收益。
3. **多中心 Po：** 8 例中出现强改善（7/8），但样本极小；该结果只能提供机制线索，不能作为外部疗效结论。
4. **前瞻 Po：** 均值反向且区间极宽，中位数仅小幅有利。该队列被单个 Skeleton 灾难性方向异常显著拉高；没有证据表明 Skeleton-mid 在前瞻 Po 中稳健。
5. **外部合并仅作描述：** 19 例合并只用于描述性分析，不用于模型选择；多中心与前瞻仍分别报告。

## 4. 外部 Po 19 例：AI 与九医生、低/中/高年资组

### 4.1 两种评价定义

- **Individual-reader average：** 每位医生各自与该例人工 Full Angle 计算误差，再在医生间取平均；不是把 57 条读数混合后平均。
- **Group consensus：** 同一组医生在该例的 Full Angle 做 180° 周期圆均值，再与人工 Full Angle 比较；不是个体误差的平均。

### 4.2 结果

| 对照 | N | 个体平均 MAE | 组共识 MAE | OBB MAE | Skeleton MAE | OBB−个体平均 | Skeleton−个体平均 | OBB−组共识 | Skeleton−组共识 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 九医生全体 | 19 | 7.32° | 4.75° | 5.98° | 5.67° | −1.34° | −1.65° | +1.22° | +0.92° |
| 低年资 | 19 | 8.86° | 6.67° | 5.98° | 5.67° | −2.88° | −3.19° | −0.69° | −1.00° |
| 中年资 | 19 | 6.57° | 5.30° | 5.98° | 5.67° | −0.59° | −0.90° | +0.67° | +0.37° |
| 高年资 | 19 | 6.52° | 6.07° | 5.98° | 5.67° | −0.55° | −0.85° | −0.09° | −0.40° |

负值表示 AI 误差更小。组共识差的置信区间均较宽，尤其 Skeleton−九医生共识为 +0.92°（95% CI −3.04 至 +6.78），不能宣称 AI 已达到或超过组共识。

### 4.3 医生层解释

- 两种 AI 方法相对低年资个体平均有明显优势，但相对低年资组共识仅小幅有利。
- 相对中年资和高年资，AI 优于个体平均，但未稳定优于组共识。
- 高年资组共识误差（6.07°）并未低于中年资组（5.30°），说明在本 19 例中“年资更高”不等于“组共识更准”；不能把高年资组当作无误差参考。
- 九医生个体平均 7.32° 与九医生共识 4.75° 的差距，量化了病例层面的医生分歧；AI 与个体平均、AI 与组共识的结论方向不同，必须分开报告。

## 5. 分割、几何、医生分歧与 AI 误差的关联

以下为 Spearman 相关系数，仅作机制线索，不作因果结论。完整表见 `v2_po_factor_association.csv`。

### 5.1 全体 69 例 Po

| 因素 | OBB Full Angle 误差 | Skeleton Full Angle 误差 |
|---|---:|---:|
| ID5 Dice | −0.59 | −0.56 |
| 平均可见类 Dice | −0.34 | −0.21 |
| 预测 Card 与 GT Card 几何差 | **+0.78** | +0.59 |
| 预测 Card 几何与 GT 对应几何差 | +0.55 | +0.51 |
| Reference 方向差 | +0.28 | +0.27 |
| 九医生 Full Angle 极差 | +0.46 | **+0.63** |
| 高年资三人 Full Angle 极差 | +0.14 | +0.00 |

### 5.2 外部 19 例 Po

| 因素 | OBB Full Angle 误差 | Skeleton Full Angle 误差 |
|---|---:|---:|
| ID5 Dice | −0.45 | −0.31 |
| 平均可见类 Dice | −0.06 | +0.13 |
| 预测 Card 与 GT Card 几何差 | **+0.57** | +0.21 |
| 预测 Card 几何与 GT 对应几何差 | +0.55 | +0.20 |
| Reference 方向差 | +0.27 | +0.27 |
| 九医生 Full Angle 极差 | +0.46 | **+0.63** |
| 高年资三人 Full Angle 极差 | +0.14 | +0.00 |

### 5.3 高误差与低误差病例的对照

以 Full Angle 误差 >10° 为高误差：

- 全体 Po 中，OBB 高误差 16 例、Skeleton 高误差 11 例。
- OBB 高误差病例的 ID5 Dice 中位更低（0.77 对 0.96）、预测/GT OBB 几何差更大（16.10° 对 1.39°）、九医生极差更大（29.36° 对 20.22°）。
- Skeleton 高误差病例同样表现为更低 ID5 Dice（0.77 对 0.96）、更大 Skeleton 几何差（20.67° 对 1.52°）和更大九医生极差（36.71° 对 20.22°）。
- 外部 Po 仅 3 例 OBB 高误差、1 例 Skeleton 高误差，分层结果不稳定，不能单独据此下结论。

### 5.4 机制判断

1. **分割质量是上游风险因素，但不能充分解释全部误差。** ID5 Dice 与 Po Full Angle 误差中度相关；但 Dice 较高时仍可出现大角度误差，说明区域形状、方向可辨识性和几何后处理同样关键。
2. **OBB 的失败主要来自 Card 区域方向偏差。** OBB 误差与“预测 Card 对人工 Card”的相关最高（全体 Po ρ=0.78），说明 OBB 长轴一旦被不对称轮廓、尾部或缺失区域带偏，Full Angle 会直接受损。
3. **Skeleton-mid 的失败主要来自走廊骨架的局部不稳定性。** Skeleton 误差与 Skeleton 几何差、九医生分歧相关，前瞻 Po 中还存在骨架方向灾难性偏移；其均值因此对个别病例敏感。
4. **医生分歧与 AI 误差共享病例难度。** 九医生极差与两种 AI 误差均正相关，高误差病例的九医生分歧更大。但高年资三人内部极差与 AI 误差几乎无关，说明不能仅用高年资组内部一致性替代全体病例难度。
5. **Reference 冻结后仍有残余参考方向误差**，但其与 Full Angle 误差的相关弱于 Card 几何误差；当前失败主轴仍是 Card，而不是 Reference。

## 6. 匿名典型病例

仅保存在本地，不把患者图像或病例级数值写入本报告：

- `E06_skeleton_gain.png`：OBB Card 明显偏离，Skeleton-mid 将其纠正；用于展示 Skeleton-mid 的潜在收益来源。
- `E07_skeleton_harm.png`：Skeleton-mid 出现灾难性方向偏移，而高年资组内部极差反而较小；用于展示“医生一致性不能保证 AI 几何正确”。
- `E08_reader_disagreement.png`：两种 Card 方法接近，但九医生 Full Angle 分歧大；用于区分“AI 自洽”与“临床共识困难”。

图中仅显示匿名编号、队列、亚组和角度/误差数值，不显示姓名、原始文件名或其他患者标识；Reference 在两种方法中完全相同。详细路径见第 8 节。

## 7. 限制与解释边界

- 外部 Po 仅 19 例，分组后每组 8/11 例，置信区间宽；所有外部 Po 结论均为描述性，不用于模型选择。
- 多中心 Po 8 例、前瞻 Po 11 例，均不足以稳定估计亚组疗效；多中心强改善、前瞻均值反向都不能单独作为方法结论。
- Skeleton-mid 在本项目历史决策中并非已确立的正式 Card 方法；本次只作为冻结缓存上的诊断性对照，不代表批准替换 OBB 或改变正式方案。
- 医生数据只覆盖 multicenter + prospective 的 853 例，回顾性 Po 50 例没有九医生对照，因此医生分歧分析不能覆盖全部 69 例 Po。
- 相关性不是因果；分割、几何、医生分歧和 AI 误差可能共同受图像质量、解剖形态和病例难度驱动。
- 本报告未重新读取原始 TAR 线、未重算分割指标、未训练或推理；所有数值来自现有冻结缓存。

## 8. 产物与完成状态

### 公开报告

- `reports/card_axis_full_angle_positive_failure_analysis_v1.md`

### 详细表（local，病例级，不进入公开报告）

- `local/phase14/card_axis_full_angle_positive_failure_analysis/v2_method_paired_case_level.csv`
- `local/phase14/card_axis_full_angle_positive_failure_analysis/v2_method_summary.csv`
- `local/phase14/card_axis_full_angle_positive_failure_analysis/v2_po_subgroup_method_summary.csv`
- `local/phase14/card_axis_full_angle_positive_failure_analysis/v2_external_po_reader_summary.csv`
- `local/phase14/card_axis_full_angle_positive_failure_analysis/v2_external_po_method_reader_case_level.csv`
- `local/phase14/card_axis_full_angle_positive_failure_analysis/v2_external_po_doctor_summary.csv`
- `local/phase14/card_axis_full_angle_positive_failure_analysis/v2_po_factor_association.csv`
- `local/phase14/card_axis_full_angle_positive_failure_analysis/v2_po_high_error_contrast.csv`
- `local/phase14/card_axis_full_angle_positive_failure_analysis/v2_audit.json`
- `local/phase14/card_axis_full_angle_positive_failure_analysis/v2_typical_examples.csv`

### 匿名图（local）

- `local/phase14/card_axis_full_angle_positive_failure_analysis/figures/E06_skeleton_gain.png`
- `local/phase14/card_axis_full_angle_positive_failure_analysis/figures/E07_skeleton_harm.png`
- `local/phase14/card_axis_full_angle_positive_failure_analysis/figures/E08_reader_disagreement.png`

### 阶段日志

- `local/phase14/card_axis_full_angle_positive_failure_analysis/logs/v2_tables.log`
- `local/phase14/card_axis_full_angle_positive_failure_analysis/logs/v2_association.log`
- `local/phase14/card_axis_full_angle_positive_failure_analysis/logs/v2_figures.log`

### 完成与未完成

- 已完成：OBB 与 Skeleton-mid 的配对 Full Angle 比较；Reference 冻结校验；Ne/Po、回顾性、多中心、前瞻性分层；外部 Po 九医生个体平均与组共识分离；分割/几何/医生分歧关联；3 张匿名典型图；公开报告。
- 未完成/待外部确认：根目录缺失 `cardiac_axis_data_contract_v1.yaml`，本次改用 `docs/original_specs/cardiac_axis_data_contract_v1.yaml`；不改变任何分析结论。没有新增训练、推理或历史结果改写。
