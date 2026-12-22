# Reference Axis：高年资医生共识与正式 GT 历史结果审计 v1

**日期：** 2026-12-20
**性质：** 只读历史审计。未训练、未推理、未使用 GPU、未修改 GT / 医生标注 / Fold / Manifest / checkpoint / 历史报告；未执行 Git 操作。**未做任何新计算。**
**唯一新增文件：** 本报告。
**审计问题：** 项目历史是否已计算「高年资医生平均标注（High consensus）与正式 GT（`manual_ref_axis`）的 Reference Axis 一致性/误差比较」。

---

## 1. Executive Summary

1. **结论：从未计算过 High consensus vs GT 的 Reference Axis 单轴 MAE。** 医生缓存**只有 Full Angle**，没有 Card/Reference 单轴语义（`reports/doctor_annotation_audit.md` §234/§275；`reports/card_axis_reference_full_angle_evaluation_rebuild_v1.md` §11/§135；`reports/card_reference_axis_gap_attribution_v1.md` §87–91）。
2. **所有"高年资医生 vs GT"的历史结果都是 Full Angle 口径**，不是 Reference 单轴。可用数值仅存在于 `full_angle_seniority_consensus.csv` 与 `doctor_ai_agreement_analysis.md`。
3. **医生原始标注是"两条无标签线"。** 两位医生的线在角度域等价于 Full Angle，**无法一一映射为 Card / Reference**；历史明确拒绝把 Full Angle 拆成两轴。
4. **不存在 High consensus vs GT 的逐数据集/逐阴阳性 Reference 结果。** 现有分层结果全部为 Full Angle，且覆盖范围只有 **External 853**（Multicenter 442 + Prospective 411）；**Internal 621 无医生数据**。
5. **医生群体只覆盖外部队列**：853 例 = Multicenter 442 + Prospective 411；与 Retrospective 621 交集为 0。因此任何"Reference 单轴医生一致性"在内部队列上**数据不可得**。
6. **存在一套可复用的 Full Angle 共识结果**，但它是"锐角"而非 Reference 单轴；把它当作 Reference Axis 验证会构成对象混淆。
7. **判定：历史未完成 Reference Axis 单轴医生一致性验证。** 本轮按任务书停止，不进行新计算；下方列出缺失数据与下一步最小工作。

---

## 2. 必须核实的标注信息（核实结果）

| 核实项 | 结果 | 来源 |
|---|---|---|
| 高年资医生是谁 | **D7、D8、D9**（每组 3 人；高/中/低各 3 人，共 9 位匿名医生） | `doctor_annotation_audit.md` §1；`doctor_ai_agreement_analysis.md` §0 |
| 是否有每位医生独立的 Reference Axis 标注 | **否**。每位医生只有 2 条无标签线（PNG+TAR），无 Card/Reference 语义 | `doctor_annotation_audit.md` §234 |
| 是否已有高年资医生共识结果 | **有，但仅 Full Angle**（`full_angle_seniority_consensus.csv`、`full_angle_seniority_icc.csv`） | `local/phase13/card_axis_evaluation_rebuild/` |
| 正式 GT Reference Axis 来源 | `fixed_gt_v1.csv::manual_ref_axis`，来自**独立"已标心轴"JPG 底图**上的 TAR 两线，经 Gold Mask 几何分配得到 Card/Reference 语义 | `doctor_ai_agreement_analysis.md` §0；`card_axis_reference_full_angle_evaluation_rebuild_v1.md` §2 |
| 医生原始双线能否区分 Card / Reference | **不能**。两条线无标签；在 Mask 坐标系之外，几何分配规则从未应用到医生标注上 | `doctor_annotation_audit.md` §234/§263/§275 |
| 医生覆盖的队列 | **仅 External 853**（Multicenter 442 + Prospective 411）；Internal 621 无医生数据 | `doctor_annotation_audit.md` §1；`card_reference_axis_gap_attribution_v1.md` §57 |

**关键边界：** 医生 GT 与正式 GT 是**两套独立测量**（不同底图、不同标注者；19 例底图逐字节相同者端点仍相差中位 240 px，已确认无拷贝关系，`doctor_ai_agreement_analysis.md` §0）。**不得把医生 Full Angle 直接拆分为 Card 与 Reference 两个单轴**。

---

## 3. 按数据集与阴阳性整理（真实存在队列）

阴阳性语义核实（`docs/project/01_DATA_SPEC.md` §2）：**Ne = 阴性/正常，Po = 阳性/病理**（Retro 571/50、Multicenter 434/8、Prospective 400/11）。

| 数据集 | 阴阳性 | N | 有医生标注? | GT Ref 有效 | High Ref 有效 |
|---|---|---:|---|---|---|
| Internal (Retro) | 阴性 Ne | 571 | **否** | 571 | **0（无医生数据）** |
| Internal (Retro) | 阳性 Po | 50 | **否** | 50 | **0** |
| Multicenter | 阴性 Ne | 434 | 是（Full Angle） | 434 | 434（仅 Full） |
| Multicenter | 阳性 Po | 8 | 是（Full Angle） | 8 | 8（仅 Full） |
| Prospective | 阴性 Ne | 400 | 是（Full Angle） | 400 | 400（仅 Full） |
| Prospective | 阳性 Po | 11 | 是（Full Angle） | 11 | 11（仅 Full） |
| **External 合计** | 阴性 Ne | 834 | 是（Full Angle） | 834 | 834（仅 Full） |
| **External 合计** | 阳性 Po | 19 | 是（Full Angle） | 19 | 19（仅 Full） |

说明：医生标注覆盖 External 853（834 Ne + 19 Po）。**Reference 单轴层面，High 有效数在所有队列均为 0**（医生无单轴标注）；表中"High 有效"仅在 Full Angle 口径成立。Internal 621 完全无医生数据。

---

## 4. 历史已存在的结果（按指标分类）

### A. 高年资医生之间的 Reference Axis 一致性
**NOT FOUND（Reference 单轴）。** 已有的组间一致性只针对 **Full Angle**：

| 组 | ICC(2,1) [95% CI] | ICC(2,3) [95% CI] | n |
|---|---|---|---|
| High (D7–D9) | **0.8652** [0.8476, 0.8811] | **0.9506** [0.9431, 0.957] | 853 |
| Mid (D1–D3) | 0.8445 [0.8229, 0.8631] | 0.9422 [0.9331, 0.9497] | 853 |
| Low (D4–D6) | 0.5234 [0.4795, 0.5639] | 0.7671 [0.7314, 0.7964] | 853 |
| All nine | 0.6583 [0.6288, 0.6856] | ICC(2,9)=0.9455 [0.9384, 0.9513] | 853 |

来源：`local/doctor_audit/interobserver_icc.csv`、`full_angle_seniority_icc.csv`、`reports/doctor_ai_agreement_analysis.md` §2.2。**评价对象 = Full Angle（两线锐角），非 Reference 单轴。**

### B. 每位高年资医生与正式 GT 的 Reference Axis 误差
**NOT FOUND（Reference 单轴）。** 现有"医生 vs 独立 GT"是 **Full Angle** 误差：

| 医生 | 组 | Full MAE | MedAE | P95 | Bias | CCC [95% CI] |
|---|---|---:|---:|---:|---:|---|
| D7 | High | 3.55 | 3.07 | 8.25 | +0.78 | 0.870 [0.852, 0.886] |
| D8 | High | 3.47 | 2.89 | 8.62 | +0.88 | 0.867 [0.848, 0.885] |
| D9 | High | 3.50 | 2.87 | 9.09 | +1.17 | 0.866 [0.845, 0.883] |

来源：`reports/doctor_ai_agreement_analysis.md` §3；`local/doctor_audit/doctor_ai_accuracy_vs_gt.csv`。**参考对象 = `manual_full_angle`，非 `manual_ref_axis`。**

### C. 高年资医生平均共识与正式 GT 的配对误差
**NOT FOUND（Reference 单轴）。** 已有"High 三人平均 vs `manual_full_angle`"结果（Full Angle 口径）：

| 队列 | 阴阳性 | n | High MAE | MedAE | Acc<5° |
|---|---|---:|---:|---:|---:|
| Multicenter | Ne | 434 | **2.898** | 2.698 | 84.79% |
| Multicenter | Po | 8 | 4.897 | 5.180 | 50.0% |
| Prospective | Ne | 400 | **2.747** | 2.488 | 89.0% |
| Prospective | Po | 11 | 6.924 | 5.886 | 36.36% |

来源：`local/phase13/card_axis_evaluation_rebuild/full_angle_seniority_consensus.csv`；`reports/het_m3_multiscale_vs_high_senior_v1.md` §1。**口径 = 每例先取 3 位高年资医生 Full Angle 算术平均，再对 `manual_full_angle` 求绝对误差。** 非 Reference 单轴；无配对 95% CI（现有报告仅提供 AI−High 的配对 CI，不提供 High−GT 的 CI）。

### D. 高年资医生共识与 GT 的轴向偏差及病例级差异
**NOT FOUND（Reference 单轴）。** 现有病例级差异均为 **Full Angle**：`local/phase12/card_axis_latent_corridor_pred_validation/case_level.csv::doctor_High_full_error`、`local/doctor_audit/per_case_full_angle.csv`。**无 Reference 单轴病例级差异文件。**

### E. 医生作为"第 10 个测量者"的 ICC
存在但**不可作准确性指标**：ICC(2,1)=0.666 [0.636, 0.692]（GT 当第 10 位测量者），加入 AI 后 0.667。来源：`doctor_ai_agreement_analysis.md` §1.4。此为 Full Angle 口径，且原文已声明不可解读为准确性。

---

## 5. 特别注意项核实

- **External 853 医生一致性 ICC(2,1)=0.865 / ICC(2,3)=0.951（High）**：已核实，**评价对象是 Full Angle**（`interobserver_icc.csv` 明确标注 scope=high, k=3, n=853，与 `doctor_full_angle_png_only.csv` 同源）。**不能据此认定 Reference Axis 已完成医生一致性验证。**
- **AI vs High consensus 的 ICC**：历史报告的 AI vs 医生一致性（CCC 0.846、ICC(2,1)=0.666）**全部是 Full Angle 口径**，参考对象是 `manual_full_angle` 或医生共识锐角，**不涉及 Reference 单轴**。
- **分层一致性**：`full_angle_seniority_icc.csv` 提供了逐队列（Multicenter/Prospective）×逐阴阳性（Ne/Po）×逐组的 **Full Angle** ICC，但同样不是 Reference 单轴。

---

## 6. 最终回答

1. **以前是否计算过 High consensus vs GT 的 Reference Axis MAE？**
   **没有。** 医生缓存只有 Full Angle，无 Card/Reference 单轴语义；所有历史"医生 vs GT"结果均为 Full Angle 口径。

2. **是否存在逐数据集、逐阴阳性的结果？**
   存在，但**全部是 Full Angle**：`full_angle_seniority_consensus.csv` 与 `full_angle_seniority_icc.csv` 覆盖 Multicenter/Prospective × Ne/Po。**Reference 单轴的逐数据集/逐阴阳性结果 NOT FOUND**；且 Internal 621 无医生数据。

3. **高年资医生共识是否比正式 GT 更接近医生群体共识？**
   **无法回答**——该问题需要 Reference 单轴，而单轴数据不存在。Full Angle 口径下，High 三人平均对 `manual_full_angle` 的 MAE（Multicenter Ne 2.898°、Prospective Ne 2.747°）小于中/低组，但这是**锐角口径**，不能外推为 Reference 单轴结论。

4. **哪些结果已完成，哪些只是 Full Angle 结果？**
   - 已完成：医生之间 Full Angle 一致性（ICC）、每位医生 Full Angle 对 GT 误差、High 三人平均 Full Angle 对 GT 误差、逐队列/逐阴阳性 Full Angle ICC 与共识。
   - 仅是 Full Angle、**未做 Reference 单轴**：以上全部；另有 AI vs 医生 Full Angle 配对比较。

5. **是否有足够数据支持重新审查正式 GT？**
   **当前不足。** 医生标注是"两条无标签线 + 无 Mask 坐标系"，无法直接给出 Reference 单轴；若要比较 High consensus 与 `manual_ref_axis`，必须先完成医生线的 Card/Reference 几何分配（依赖 Gold Mask，分配规则需人工确认，`doctor_annotation_audit.md` §263）。该分配**历史上从未执行**。

**缺失的数据（明确列出）：**
- 医生线的 Card/Reference 单轴语义（需一次 Gold 辅助几何分配，规则未确认）。
- 医生单轴参考角（`manual_ref_axis` 的医生对应量）。
- Internal 621 的医生标注（完全缺失）。

**下一步最小工作（不在本轮执行）：**
1. 确认医生线 Card/Reference 几何分配规则（能否借用同病例 Gold Mask；`doctor_annotation_audit.md` §9 问题 5 尚未回答）。
2. 若规则确认，仅在 **External 853** 上一次性做 High consensus（三人轴向平均）vs `manual_ref_axis` 的单轴 MAE/MedAE/P95/带符号 bias/配对 95% CI，按队列与 Ne/Po 分层。
3. 该单轴结果需与现有 Full Angle 结果并列报告，**不可互相替代**。

---

## 7. 关键证据文件索引

| 主题 | 文件 |
|---|---|
| 医生数据结构与"无 Card/Reference 语义" | `reports/doctor_annotation_audit.md`（§1、§234、§263、§275） |
| 医生 Full Angle 计算规则 | `reports/doctor_full_angle_processing.md` |
| 医生间一致性 ICC | `local/doctor_audit/interobserver_icc.csv`；`reports/doctor_ai_agreement_analysis.md` §2 |
| 医生 vs GT Full Angle 误差 | `local/doctor_audit/doctor_ai_accuracy_vs_gt.csv`；`reports/doctor_ai_agreement_analysis.md` §3 |
| High 共识 vs GT（Full Angle） | `local/phase13/card_axis_evaluation_rebuild/full_angle_seniority_consensus.csv` |
| 分层 Full Angle ICC | `local/phase13/card_axis_evaluation_rebuild/full_angle_seniority_icc.csv` |
| AI vs High 配对（Full Angle） | `reports/het_m3_multiscale_vs_high_senior_v1.md` §1 |
| "不拆 Full Angle 为两轴"的明确声明 | `reports/card_axis_reference_full_angle_evaluation_rebuild_v1.md` §11/§135；`reports/card_reference_axis_gap_attribution_v1.md` §87–91 |
| Reference 单轴基线与质心分析 | `reports/reference_axis_retro_audit_v1.md`；`reports/reference_axis_gt_pred_centroid_analysis_v1.md` |

**边界声明：** 本报告只做历史审计，不重新计算任何指标；对无法从仓库确认的数值标记 NOT FOUND；不把 Full Angle 结果解释为 Reference 单轴结论；不推测医生线的语义；不修改任何历史文件。
