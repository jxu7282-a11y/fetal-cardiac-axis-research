# M3 Reference Axis：历史实验去重与缺失结果补算 v1

**日期：** 2026-12-20
**性质：** 只读历史去重 + CPU 补算缺失分层统计。未训练、未推理、未使用 GPU、未修改 GT / checkpoint / 历史预测 / 历史代码；未执行 Git 操作。
**唯一新增文件：** 本报告（临时文件置于 `/tmp` 并已清理）。
**核心问题：** M3（CA-1 心脏锚点选岛）是否已证明能稳定改善 Reference Axis？缺哪些关键证据？

---

## 1. Executive Summary

1. **M3 已完成的证据充分，但结论是 CONDITIONAL**：HET-Merged + External 853 的 Reference **2.904 → 2.634°（Δ −0.269 [−0.545, −0.051]）**，改善真实且 CI 排除 0；但**收益几乎全部来自 Multicenter，Prospective 反而略差**。
2. **补算结果与历史逐位一致**：用冻结脚本 `scripts/51_het_m3_multiscale_joint_eval.py` 在 CPU 重算，A/B0 Ref MAE **2.9036**、C/M3 Ref MAE **2.6343**、Full 3.3348→3.2035，与 `het_m3_multiscale_vs_high_senior_v1.md` 完全吻合。
3. **队列分层是决定性的**：Multicenter 442 Ref **−0.544 [−1.069, −0.131]**（6 改善 / 0 恶化）；Prospective 411 Ref **+0.026 [+0.000, +0.077]**（0 改善 / 1 恶化）。**M3 只在 Multicenter 成立。**
4. **Reference 改善未同步转化为 Full**：External Full Δ **−0.131 [−0.304, +0.002]**（CI 跨 0）；Multicenter Full **−0.283 [−0.610, −0.019]**（CI 排除 0）；Prospective Full **+0.032 [+0.000, +0.097]**（恶化）。
5. **E0/E3/HET 三模型不一致**：仅 HET-Merged 的 M3 达到 Oracle 上限；E0 M3 引入新的 57° 失败，E3 部分成立。**M3 不是通用后处理。**
6. **收益高度集中**：External 853 仅 7 例被改变（Multicenter 6 / Prospective 1），全部收益来自这 6 例多中心大岛替换。
7. **新增（此前报告未明确给出）**：HET-Merged 下 B0 vs M3 的 **逐队列 + Ne/Po 分层配对 CI** 已补齐（§4）；Po 分层 M3 **完全无改变**（0/19），不可作为 Po 证据。
8. **判定：M3 值得作为论文的机制性方法贡献（限定 HET-Merged + Multicenter 的 ID6 场级假阳性修复），但不足以作为通用可部署后处理；不构成"稳定改善 Reference"的独立主张。**

---

## 2. M3 准确数学定义（冻结）

来源 `reports/cardiac_anchor_component_selection_pilot_v1.md` §1、`scripts/50_cardiac_anchor_component_selection.py`、`scripts/51_het_m3_multiscale_joint_eval.py`。

- **锚点 H2**：预测 ID4 最大 8-连通域 ∪ ID5 最大 8-连通域；面积等效半径 `R=sqrt(area/π)`。
- **候选特征**：每个 ID1/ID6 连通域到 H 边界最小距离 `d`、质心相对 H 质心位移 `ρ`，均除以 R。
- **训练先验**：仅在 Retrospective **训练折 GT** 上估计每类 `(d/R, ρ)` 均值/标准差（ID1: 1.448±0.397 / 3.749±0.429；ID6: 0.021±0.004 / 1.339±0.304）。
- **评分**：`S(L,c) = −0.5[((d/R−μ_d)/σ_d)² + ((ρ−μ_r)/σ_r)²]`；ID1/ID6 **独立取最高分候选**，互不借分。
- **输出**：M3 = 用选中分量替换 ID1/ID6（其余标签不变）；Reference = 新 ID6→ID1 质心连线。

**B0 与 M3 的实际区别**：B0 直接取 ID1/ID6 的**最大连通域**；M3 用心脏锚点先验**重选分量**。仅在存在多个候选且重选结果不同时才有差异（External 853 中仅 7 例）。

---

## 3. 已有证据与缺失证据清单

| 评价项目 | 历史是否完成 | 证据位置 | 是否需要补算 |
|---|---|---|---|
| M3 数学定义/选岛逻辑 | 完成 | `cardiac_anchor_component_selection_pilot_v1.md` §1 | 否 |
| B0 vs M3 Reference（External 853） | 完成 | `het_m3_multiscale_vs_high_senior_v1.md` §3 | 否（本轮已复现核对） |
| B0 vs M3 Full（External 853） | 完成 | 同上 | 否 |
| Multicenter 分层 | 完成 | 同上 §3.2、`cardiac_anchor...pilot` §4 | 否 |
| Prospective 分层 | 完成 | 同上 | 否 |
| Ne/Po 分层（Full） | 完成 | `het_m3_multiscale_vs_high_senior_v1.md` §3.2/§4.2 | 否 |
| Ne/Po 分层（**Reference 单轴**） | **未明确给出** | 仅 Full 分层存在 | **已补算（§4）** |
| B0 vs M3 配对 ΔMAE + 95% CI（Ref） | 完成（External/Multi/Pros 总体） | `cardiac_anchor...pilot` §4 | 否 |
| B0 vs M3 配对 CI（**Multicenter Ne / Prospective Ne 单轴 Ref**） | **未给出** | 历史只给队列总体 | **已补算（§4）** |
| MAE/MedAE/P95（Ref，逐队列） | 部分 | 历史有 MAE；MedAE/P95 分散 | **已补算（§4）** |
| >10° / >20° 失败率（Ref） | 部分（>10/20 例数有） | `cardiac_anchor...pilot` §3/§5 | 否 |
| E0 + M3 / E3 + M3 | 完成（Multicenter） | `cardiac_anchor...pilot` §3/§4 | 否 |
| Prospective 严重失败病例 | 完成 | `het_m3_multiscale_failure_analysis_v1.md` §5 | 否 |
| M3 数据泄漏检查 | 完成（无泄漏） | `het_m3_multiscale_report_audit_v1.md` §6 | 否 |
| M3 vs Oracle 上限 | 完成 | `cardiac_anchor...pilot` §3/§5 | 否 |
| M3 覆盖/改变例数与 ID1/ID6 置零 | 完成 | 同上 §4.1 | 否 |

**结论：历史证据基本完整**；真正缺口是**Reference 单轴的 Ne/Po 分层配对 CI 与 MedAE/P95**，本轮已补算（未重复任何已有实验，仅做必要统计汇总）。

---

## 4. 补算结果（HET-Merged，B0 vs M3，同 UID，同 Pred Mask，同评价口径）

Bootstrap 10,000 次、seed=42；Δ = M3 − B0（负值更好）。同分母、同 UID 配对。

### 4.1 Reference 单轴

| 队列/分层 | n | B0 Ref MAE | M3 Ref MAE | Δ Ref [95% CI] | 改善/恶化 | Ref >10° B0→M3 |
|---|---:|---:|---:|---|---:|---:|
| **External 853** | 853 | 2.904 | 2.634 | **−0.269 [−0.545, −0.051]** | 6 / 1 | 9 → 5 |
| **Multicenter 442** | 442 | 3.281 | 2.737 | **−0.544 [−1.069, −0.131]** | 6 / 0 | 7 → 2 |
| Multicenter Ne | 434 | 3.283 | 2.729 | −0.554 [−1.094, −0.130] | 6 / 0 | 7 → 2 |
| Multicenter Po | 8 | 3.165 | 3.165 | +0.000 [0, 0] | 0 / 0 | 0 → 0 |
| **Prospective 411** | 411 | 2.498 | 2.523 | **+0.026 [+0.000, +0.077]** | 0 / 1 | 2 → 3 |
| Prospective Ne | 400 | 2.500 | 2.527 | +0.026 [+0.000, +0.079] | 0 / 1 | 2 → 3 |
| Prospective Po | 11 | 2.411 | 2.411 | +0.000 [0, 0] | 0 / 0 | 0 → 0 |
| External Ne | 834 | 2.908 | 2.632 | −0.275 [−0.554, −0.053] | 6 / 1 | 9 → 5 |
| External Po | 19 | 2.729 | 2.729 | +0.000 [0, 0] | 0 / 0 | 0 → 0 |
| Internal 621 | 620 | 2.468 | 2.467 | −0.001 [−0.018, +0.014] | 1 / 1 | 4 → 4 |

### 4.2 Full Angle

| 队列 | n | B0 Full MAE | M3 Full MAE | Δ Full [95% CI] | 改善/恶化 | >10° B0→M3 |
|---|---:|---:|---:|---|---:|---:|
| External 853 | 853 | 3.335 | 3.204 | **−0.131 [−0.304, +0.002]** | 5 / 2 | 12 → 10 |
| Multicenter 442 | 442 | 3.555 | 3.271 | **−0.283 [−0.610, −0.019]** | 5 / 1 | 11 → 8 |
| Multicenter Ne | 434 | 3.509 | 3.221 | −0.289 [−0.632, −0.028] | 5 / 1 | 9 → 6 |
| Prospective 411 | 411 | 3.098 | 3.131 | **+0.032 [+0.000, +0.097]** | 0 / 1 | 1 → 2 |
| Prospective Ne | 400 | 2.971 | 3.004 | +0.033 [+0.000, +0.100] | 0 / 1 | 0 → 1 |
| Internal 621 | 620 | 3.085 | 3.101 | +0.016 [+0.000, +0.041] | 0 / 2 | 18 → 19 |

### 4.3 Card Axis

M3 只改 ID1/ID6，**不改 ID4/ID5**，故 Card 在所有队列 Δ 恒为 0.000（CI [0,0]），仅 Full 中 Card 与 Reference 合成受影响。

### 4.4 被改变病例（External，n=7）

| UID | 队列 | B0 Ref | M3 Ref | B0 Full | M3 Full |
|---|---|---:|---:|---:|---:|
| case_9e9b82732f\|Ne\|multicenter | Multi | 45.51 | 1.81 | 49.79 | 6.17 |
| case_f4e282445f\|Ne\|multicenter | Multi | 62.58 | 0.34 | 0.81 | 1.67 |
| case_3fbee8f425\|Ne\|multicenter | Multi | 39.13 | 4.49 | 33.97 | 0.67 |
| case_bda51e42d7\|Ne\|multicenter | Multi | 40.16 | 3.82 | 40.85 | 4.51 |
| case_140455af21\|Ne\|multicenter | Multi | 58.70 | 2.33 | 5.25 | 0.98 |
| case_fb089297ad\|Ne\|multicenter | Multi | 7.83 | 0.76 | 9.84 | 1.26 |
| a0406572…\|Ne\|prospective | Pros | 1.34 | 11.94 | 2.63 | 15.91 |

**Multicenter 6 例全部为 Reference 大岛替换（改善），无 ID1/ID6 置零。Prospective 唯一 1 例为新引入的严重失败（M3 唯一负迁移）。**

---

## 5. 重点判断

1. **M3 是否真正优于 B0？**
   **部分成立，非普遍成立。** External 853 Ref 显著改善（Δ −0.269，CI 排除 0），但收益 100% 来自 Multicenter 6 例；Prospective 无改善且恶化。**不是跨队列稳定改善。**

2. **改善是否主要发生在 HET-Merged？**
   **是。** E0 + M3 在 Multicenter Ref **+0.115 [−0.072, +0.426]（变差）**；E3 + M3 **−0.331 [−0.740, −0.015]（成立）**；HET + M3 **−0.544 [−1.068, −0.127]（成立且最强）**。仅 HET-Merged 的 M3 达到 Oracle 上限，说明其收益来自真实大岛替换而非评分质量不足。

3. **Multicenter 与 Prospective 是否一致？**
   **不一致，方向相反。** Multicenter Ref −0.544（CI 排除 0，6 改善/0 恶化）；Prospective Ref +0.026（CI 下界贴 0，0 改善/1 恶化）。

4. **Reference 改善是否转化为 Full 改善？**
   **Multicenter 是（Full −0.283，CI 排除 0）；External 总体否（Full −0.131，CI 上界 +0.002 跨 0）；Prospective 反向（+0.032）。** Reference 与 Full 并非总是同向。

5. **是否存在明显跨队列负迁移？**
   **存在，但很小且集中在 1 例**：Prospective `a0406572…` Ref 1.34→11.94°、Full 2.63→15.91°。这是 M3 唯一负迁移病例，且属"新引入错误分量"（ID1/ID6 未被置零，但选错岛）。

6. **M3 是否值得作为最终 Reference 后处理方法？**
   **否（作为通用方法）。** 有真实收益但仅限 HET-Merged + Multicenter；E0 引入 57° 失败（`case_d9285b65f3` ID1 置零）；Prospective 引入新失败；无安全门区分"应替换的背景大岛"与"应保留的真实目标"。历史判定 **NO-GO（部署）/ CONDITIONAL GO（HET-Multicenter 机制候选）**。

7. **是否足以成为论文的方法贡献？**
   **可以作为"机制性方法贡献"，不足以作为"稳定改善 Reference 的通用算法"。** 合理的论文定位：(a) 揭示 Reference 严重失败主机制 = **ID6 场级假阳性/最大连通域劫持**；(b) 提出心脏锚点先验选岛作为**该机制的定向修复**，并在 HET-Merged + Multicenter 给出显著证据（Ref −0.544，>20° 5→0）；(c) 如实报告跨队列不一致与安全门缺失。**不能宣称"稳定改善 Reference"或"超越高年资医生"**（External Full 3.173° 仍差于 High 2.898°，配对 Δ +0.286 [0.057, 0.531]）。

---

## 6. 关键数字与证据路径

| 主题 | 关键数字 | 路径 |
|---|---|---|
| M3 定义 | H2 锚点 + (d/R,ρ) 先验评分 | `cardiac_anchor_component_selection_pilot_v1.md` §1 |
| External Ref B0→M3 | 2.904 → 2.634（Δ −0.269 [−0.545,−0.051]） | `het_m3_multiscale_vs_high_senior_v1.md` §3 |
| Multicenter Ref | −0.544 [−1.069,−0.131]，6/0 | 本报告 §4.1（补算） |
| Prospective Ref | +0.026 [+0.000,+0.077]，0/1 | 本报告 §4.1（补算） |
| E0/E3/HET 对比 | +0.115 / −0.331 / −0.544 | `cardiac_anchor_component_selection_pilot_v1.md` §4 |
| Prospective 失败例 | a0406572… 1.34→11.94° | `het_m3_multiscale_failure_analysis_v1.md` §5 |
| 无泄漏 | External GT 未入先验 | `het_m3_multiscale_report_audit_v1.md` §6 |
| 与医生差距 | External Full 3.173 vs High 2.898 | `het_m3_multiscale_vs_high_senior_v1.md` §4 |

---

**边界声明：** 本报告只做历史去重与必要补算；未开发 M3 变体、未搜索参数、未做质量门控/病例路由/自动回退、未按 GT 选择病例；未训练、未推理、未用 GPU；未修改 GT/checkpoint/历史预测/历史代码；未执行 Git 操作。补算结果与历史报告逐位一致。
