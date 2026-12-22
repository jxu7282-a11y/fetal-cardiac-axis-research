# Card Axis 组合式几何后处理：历史溯源与组合研究路线审计 V1

**日期：** 2026-12-14
**性质：** 只读历史溯源 + 组合重构 + 逐例证据核对。**未训练、未推理、未使用 GPU、未重跑历史实验、未改 GT/预测/Fold/checkpoint/Trainer/历史报告。未执行任何 Git 操作。**
**边界：** 与并行任务（Fixed Skeleton-mid 失效机制/稳定性/条件化修正）严格区分；本轮不重做 C 组失败分析、不重算骨架稳定性与 TLS 置信度、不依赖该任务未完成报告。

---

## 1. 结论先行

1. **当前"最接近医生"的方案 = 四层模块的串联：**
   `HET-Merged 预测 → M3-H2（只改 ID1/ID6 选岛，ID4/ID5 碎片不动）→ Fixed Skeleton-mid 骨架 → 用 M3 后 ID6→ID1 质心算 Reference → acute Full`。
   - **C 组（M3 + Fixed Skeleton-mid）**：External Full MAE **3.204°**，是新方法主基线。
   - **D 组（M3 + Multi-scale）**：External Full MAE **3.173°**（点估计最低），但 D−C = −0.012 [−0.044, +0.020]，**CI 跨 0**，Multi-scale 无显著独立增益。
   - 两者离 High 共识 2.898° 仍有 +0.28~0.31°（D 的 AI−High CI 下界贴 0）。
2. **真正救回病例的是 ID4/ID5 碎片清理（F）与 ID1 选岛（M3/C2）的"分量层"，不是 Multi-scale。** F−C External Full −0.090°、C2−F −0.017°，但 **88% 收益来自 2 例**（`CASE-772adb17bf` −48.7°、`case_371ea3fff6` −30.9°）；剔除后仅 −0.003°。
3. **分量层与骨架的"独立性"已被实验证明，但"互补性/交互作用"没有被单独测量**（C2+Multi-scale 从未作为独立臂运行）。见 §5。
4. **C1、C2 两条"新估计器"路线已于 2026-12-14 前置审计判定 NO-GO**（不重复提出）。见 §6。
5. **最值得做的两项 = 分量层内部的稳健选岛（替换最大分量规则），以及由并行任务主导的条件化骨架回退；本轮新增仅 1 条与并行任务不重叠的分量层组合路线。** 见 §6、§7。

---

## 2. 真实处理链与四组基线（核对源码，不凭报告）

| 层 | 实现 | 输入→输出 | 是否改 Mask |
|---|---|---|---|
| L0 预测 | HET-Merged `HET_pred_path`（1474 例共 1 份） | 图像→7 类预测 | — |
| L1 分量选岛 = **M3-H2** | `scripts/50::anchor_h2/score/selected_mask` | ID4/ID5 各取**最大分量**并集为锚点 H，`R=√(area/π)`；ID1、ID6 **各自按训练折 GT 先验 `score(d/R, ρ/R)` 选分量** | **改 ID1、ID6**；ID4/ID5 碎片**不删** |
| L2 骨架 = **Fixed Skeleton-mid** | `analyze_corridor.py`：走廊 `ID6∧D4≤18.78∧D5≤18.78`→skeletonize→5 轮修剪→最大骨架分量→两遍 BFS 最长路径→两端各裁 20%→中段 TLS | Mask→Card 角 | 否（只读） |
| L2′ 骨架 = **Multi-scale** | `scripts/37`：6 级半径 4.695–28.17，2px 匹配、≥50% 覆盖、≥3 级轨迹，二倍角加权 | Mask→Card 角 | 否 |
| L3 Reference | ID6 质心→ID1 质心 | Mask→Ref 角 | 否 |
| L4 Full | `acute_angle_between_lines(Card, Ref)` | 两角→[0,90] | — |

**四组基线（同一份 HET 预测，External 853，来源 `het_m3_multiscale_failure_analysis_v1` §2）：**

| 组 | M3 | Card | Card MAE | Ref MAE | Full MAE | Full P95 | >10° | >20° |
|---|---|---|---|---|---|---|---|---:|---:|
| A | 否 | Fixed | 2.532 | 2.904 | 3.335 | 7.384 | 1.41% | 0.59% |
| B | 否 | Multi-scale | 2.476 | 2.904 | 3.304 | 7.443 | 1.06% | 0.59% |
| **C** | **是** | Fixed | 2.532 | 2.634 | **3.204** | 7.342 | 1.17% | 0.23% |
| **D** | **是** | Multi-scale | 2.476 | 2.634 | **3.173** | 7.311 | 0.82% | 0.23% |

> ⚠ 路线报告 §6.1 把 A/B 写成"未过 M3"正确，但正文曾把 M3 归属写混；本表与 `c1_preflight_audit` §1 的更正口径一致：**A/B 未过 M3，C/D 过 M3**。A−B 与 C−D 的 Card 差（2.532→2.476）在 A/B/C/D 中**完全相同**，说明 Multi-scale 的作用只取决于 ID4/ID5（M3 不改 ID4/5），而 Reference 完全由 M3 决定。

---

## 3. 历史组合实验矩阵（完成状态按证据分级）

**状态定义：** DONE-正式=全队列 1474 且有逐例+Bootstrap；DONE-子集=Fold0/125 或 Pred 子集；IMPL=代码在、无正式数值；STOP=已定论终止；PLANNED=仅设计。

| 实验/臂 | Mask/分量处理 | 几何提取 | 路径/方向 | 状态 | 关键数值 |
|---|---|---|---|---|---|
| 原始 OBB | 无 | OBB(ID4/5 最大分量，面积×长宽比加权) | — | DONE | 1474 Pred Card 2.993° |
| CA-1 估计器族 | 无 | PCA/TrimPCA/Ellipse | — | DONE-子集 | 均劣于 OBB |
| **Fixed Skeleton-mid** | 无 | skeleton+tls | BFS 最长+中段 | DONE | 1474；Skel−OBB Card Internal −0.46 显著 |
| **Multi-scale** | 无 | 6 半径骨架 | 持久轨迹 | DONE | 1474；外部 Δ 不显著 |
| **M3-H2 + Fixed (=C)** | ID1/ID6 选岛 | skeleton | BFS | **DONE** | 见 §2 |
| **M3-H2 + Multi (=D)** | ID1/ID6 选岛 | 6 半径 | 持久 | **DONE** | 见 §2 |
| 最大分量清理 F | 删 ID4/5 碎片(锚点改用清理后) | 同 C | 同 C | DONE(1474) | F−C Full −0.090 |
| F + ID1 最大分量 = C2 | 删 ID4/5 碎片 + ID1 取最大 | 同 C | 同 C | DONE(1474) | C2−C −0.107（不显著） |
| C2 + 特例填孔 = C2S | C2 + `CASE-3e3570eb38` ID6 填孔 | 同 C | 同 C | DONE(单例) | 零效果 |
| **F/C2 + Multi-scale** | 分量处理 + 6 半径 | — | — | **NOT RUN** | 从未作为独立臂；`C2_D` 只是 §9 ICC 复算时的派生列，非原 pilot |
| λ-MST | 无 | 单路径 | 局部方向聚合 | DONE-子集 | 125；与 TLS 差 +0.061 ns |
| A1 路径选择 | 无 | skeleton 图 | 评分选择 | STOP | 冻结评分无区分能力 |
| 自适应半径 S2-1 | 无 | 可变走廊 | — | DONE | Card +0.090 显著更差 |
| Skeleton 图重建 P1 | 无 | 骨架图 | 结构审计 | DONE(无 MAE) | 末端不可信证据 |
| Union/WHM（CA-4）、GVD(P1)、共享边界(P0)、一致性(P2)、M04、M05、Fourier c2、Radon-argmax、Tensor Voting(M06-A) | — | 其他几何 | — | STOP | 均不优于/等价 OBB |
| M1/M1.1、DRAF、41/43、OLG 学习头 | — | 学习特征 | — | STOP | 显著劣于几何 |
| **C1 Axial-KDE** | — | 距离场梯度 | KDE-mode | **NO-GO**(2026-12-14) | 数学对象=边界切线≠Card 轴，且=M06-A 同源 |
| **C2 Medial-width min** | — | 中轴宽度剖面 | — | **NO-GO**(2026-12-14) | 极小点=位置≠方向；对称椭圆无中间极小点 |

---

## 4. 模块分类（功能视角，附实际输入/输出）

**A. 分量/Mask 处理**
- A1 M3-H2 **选岛**（只改 ID1/ID6，不动 ID4/5；用训练折 GT 先验）→ 输入 7 类 Mask，输出 ID1/ID6 各自一个分量。
- A2 最大分量清理（改 ID4/5/ID1，**删除**碎片）→ 已被证伪为普适规则（误删真实结构）。

**B. 几何提取**：skeletonize、距离变换（走廊）、OBB、PCA、GVD、Fourier 等。仅 skeleton 与走廊进入当前最佳链。

**C. 路径选择**：BFS 最长路径（Fixed/Multi 共用）、λ-MST、A1 评分（STOP）。

**D. 方向估计**：中段 TLS（Fixed）、多尺度二倍角加权（Multi）、OBB 加权（CA-1）、PCA/Ellipse（STOP）。

**E. 条件化/融合**：bounded-shape Fourier 融合（子集）、无正式回退门控。

---

## 5. 重点：互补性与交互作用（逐例证据）

### 5.1 分量层"救回"的到底是什么——Mask 修复还是方向变化？
- **F/C2 改变 ID6=0 例**（`changed_id6=0`），改的只有 ID1/ID4/ID5 的**分量选择**。因此 F/C2 的 Card 变化**完全来自 ID4/ID5 Mask→骨架输入改变**，Reference 变化**完全来自 ID1 选岛改变**。
- **M3（C−A）的收益在 Reference**：Ref −0.269 [−0.545,−0.051] 显著，Card 恒为 0（M3 不改 ID4/5）。即"连通域选岛救回的是 Reference 轴"。
- **F/C2 的收益在 Card 与少数 Ref**：External 中 F 只改 9 例、C2 合计 11 例，中位变化 0.000°。**属"病例级救回"，非系统性均值改善。**

**关键救援病例（External，逐例，来自 `het_largest_component_anchor_pilot_v1` §5–§6）：**

| 病例 | 机制 | 原→后 |
|---|---|---|
| `CASE-772adb17bf`(Pros/Po) | ID4/5 碎片清理修复 Card 骨架 | Full 52.2→3.5 |
| `case_371ea3fff6`(Multi/Ne) | ID4 0.71→0.85、ID5 0.52→0.81 修复骨架路径 | Full 41.2→10.3 |
| `CASE-3e3570eb38`(Pros/Ne) | 原 H2 选 107px 远端碎片，最大分量修复 | Full 15.9→2.6（但 Ref 亦变） |
| `case_f4e282445f`(Multi/Ne) | **反向**：ID1 最大分量取到对侧假阳性 | Ref 0.3→62.6，ID1 Dice 0.77→0 |
| `CASE-b2831ce684`(Multi/Po) | **反向**：ID4 0.05→0，最大分量是伪影 | Card 25.7→78.8 |
| `CASE-6685c50dda`(Int) | **反向**：真实 ID1 是第 2 大分量被删 | Ref 85.5→89.3 |

→ **结论：分量层是"双刃剑"，收益集中个案，风险也集中个案。最大分量≠真实解剖。**

### 5.2 骨架层内部：Fixed vs Multi
- D−C Full −0.012 [−0.044,+0.020]，Card −0.029 [ns]，**Multi-scale 在 Fixed 之上无显著增量**。二者输入同为 M3 后 Mask，差异只在"6 半径持久轨迹 vs 单一 18.78 走廊"。
- Skeleton−OBB 显著（Internal/HET Card −0.53），但**骨架是"局部纠错"，不是独立测量源**（与 OBB 轴差中位 ~1.3°，误差相关 0.494）。

### 5.3 交互作用：**NOT ESTABLISHED**
- **没有做过真正的 2×2**：{原始 vs 分量处理} × {Fixed vs Multi}。C 与 D 都有 M3，A 与 B 都无 M3，但 Multi-scale 不影响 Ref，M3 不影响 Card，故"分量 × 骨架"的两两交互**从未被单独测量**。
- 现有 `C2_D` 列（=C2+Multi）是上次 ICC 复算临时派生的，**不是原 pilot 的独立实验**，不足以当交互证据。
- 按 `component × skeleton` 可推断：F/C2 改变 Card 的少数病例，其收益与骨架方法**可能同向也可能抵消**（`CASE-b2831ce684` 是分量损坏骨架的实例）。**不得声称存在协同。**

### 5.4 统计汇总（External 853，同一 UID 配对）
| 比较 | Full Δ | 95% CI | 显著 | 改善/恶化例 |
|---|---|---|---|---|
| B−A（Multi 单独） | −0.013 | [−0.045,+0.019] | 否 | 表面 |
| C−A（M3 单独） | −0.131 | [−0.309,+0.004] | 否（Ref 分量显著） | 多中心为主 |
| D−C（M3 上加 Multi） | −0.012 | [−0.044,+0.020] | 否 | 等价 |
| F−C（碎片清理） | −0.090 | [−0.248,+0.014] | 否 | 8 好/3 坏，2 例贡献 88% |
| C2−F（ID1 最大） | −0.017 | [−0.049,0.000] | 否 | 1 例贡献 −13.3° |
| C2−C（合计） | −0.107 | [−0.267,+0.004] | 否 | `CASE-3e3570eb38` 贡献 −13.3° |

**判读：** 分量层的"改善"**几乎全部是病例级置换**（少数极端病例），不是稳定的平均收益；Multi-scale 与 M3 各自有"靠近但不显著"的点估计改善。**独立增益存在（分量救个案、骨架降均值），互补增益与交互作用 NOT ESTABLISHED。**

---

## 6. 新组合候选（去重后，最多 3 条）

> 前置去重：C1、C2 已 NO-GO；M3-H2 已是既定基线；全局最大分量已证伪；λ-MST/A1/自适应半径已 STOP；"条件化骨架回退"属**并行任务**，本轮不重复。

### 候选 N1（本轮最具依据）：**分量层"解剖先验选岛"替换最大分量规则**（仅 ID4/ID5/ID1，锚点同 M3，骨架用 Fixed）
- **模块/顺序**：在 M3 之后，对 ID4/ID5/ID1 增加"锚点打分选主分量"（复用 `scripts/50` 的 `score(d/R,ρ/R)` 先验），而不是取最大分量；随后接 **Fixed Skeleton-mid**（与 C 完全相同）。
- **数学原理**：M3 对 ID1/ID6 已用"锚点距离+方向"高斯先验选岛；本候选把**同一先验**推广到 ID4/ID5/ID1 的"选主分量"，避免"最大分量=伪影"（`case_f4e282445f`、`CASE-b2831ce684`、`ob_55` 三例反向）。
- **与历史区别**：历史 F/C2 用**最大分量**（无解剖先验）；本候选是**先验选岛**，非重跑最大分量。
- **预期修复机制**：ID4/ID5 碎片导致骨架路径错误（Card 尾部 38–52°）；ID1 选岛失败（Ref>20°）。
- **可能伤害**：若真实分量小于伪影（`CASE-0d52d3123084f6d7` 真实为第 2 大），先验也可能选错→需保留失败诊断，不删病例。
- **数据支持**：C2 的 4 例 ID1 改变中 2 例严重回归、1 例成功；ID4 误删 5 例直接证明"最大分量不可靠"。
- **参数**：0 个新阈值（沿用 M3 先验 σ 下限 1e-6）；分辨率依赖与 M3 相同（`d/R,ρ/R` 已归一化）。
- **最小验证**：Internal 621 OOF 上，仅对"存在多分量且最大分量≠GT 主分量"的少数病例做配对（预计 <20 例），比较 Card/Ref MAE 与 >20° 失败；**锁定后再 External 一次性确认**。
- **值得进入**：**CONDITIONAL GO**（收益已确认集中在少数病例，须证明先验选岛不引入新反向病例）。

### 候选 N2（与并行任务互补、非重复）：**骨架方法按 ID6 多分量条件切换（Fixed ↔ Multi）**
- **说明**：`analyze_corridor` 与 Multi 都取**最大骨架分量**；当 ID6 有 2 分量（`case_371ea3fff6`、`case_Prospective_Po_01` 类）时 Fixed 会选到错误分支。**并行任务已系统研究"骨架失效机制+条件化修正"**，本候选仅提出"以 ID6 分量数为门控、在 Fixed 无效时调用 Multi 或回退"，**需与并行任务合并，不单独重做其失败分析**。
- **裁定：DEFER 到并行任务结论**（避免重复）。

### 候选 N3（不建议）：**F/C2 + Multi-scale 的 2×2 交互**
- 可补齐"分量 × 骨架"的交互，但预期增量 ≤ D−C 量级（−0.012°），且 F/C2 只改 9–11 例，**统计功效不足**，易被单例驱动。**NO-GO（不值得作为独立主实验）**，可作 N1 的附带列。

---

## 7. 下一轮最小实验路线（最多 2 条）

**总原则**：固定 HET-Merged 预测、固定 M3-H2、固定 Reference、固定 Full 公式、固定 10000 次 seed=42 UID 配对 Bootstrap；先 Internal 621 OOF 筛选、锁定后再 External 853 一次性确认；不用 External 调参；不用 GT 为单病例选算法；不把 Oracle 当性能。

**路线 1（主）：N1 分量层先验选岛**
- 单模块改动：只把 ID4/ID5/ID1 的"最大分量"换成"锚点先验选岛"，骨架恒用 Fixed（=C 的骨架）。
- 对照：C（M3+Fixed）、C2（最大分量版）逐例配对。
- 主终点：Card MAE/MedAE/P95/>20%；次终点：Full、Ref。
- 判据：Internal 上"改变病例中改善≥恶化"且 >20° 不增；External CI 上界 < 0 才升格。
- 前置：先枚举"最大分量≠GT 主分量"病例数，若 <5 例则该路线**基本无空间**，直接降级为诊断记录。

**路线 2（辅，与并行任务合并）：N2 条件化骨架切换**
- 不重复并行任务的失败分析；只在其结论基础上，以"ID6 分量数 / 骨架有效性"为门控，复用 Multi 或回退。
- 若并行任务已给出门控规则，则本路线=一次 External 确认实验，不另立项。

**明确不做**：重做 C1/C2；全局最大分量；λ-MST/A1/自适应半径；"新猜测器"换名重跑；用 External 反复搜索。

---

## 8. 最终回答

1. **当前最佳方案构成**：HET-Merged → M3-H2 选岛（ID1/ID6）→ Fixed Skeleton-mid（骨架→Card）→ ID6→ID1 质心（Reference）→ acute Full；Multi-scale 为可选、无显著增量。
2. **连通域处理救回的病例**：主要 3 例（`CASE-772adb17bf`、`case_371ea3fff6`、`CASE-3e3570eb38`）；Ref 侧 M3 修 5 例多中心极端失败。
3. **改善来源**：M3 收益在 Reference（Card 不变）；F/C2 收益在 ID4/5 分量选择改变骨架输入（Card），少数在 ID1（Ref）。**两者机制不同，不混同。**
4. **真正互补性**：分量层负责"救个案极端失败"，骨架负责"降均值局部纠错"；**交互作用 NOT ESTABLISHED（2×2 未做）**。
5. **已做过、不能重复**：A/B/C/D、F/C2/C2S、Fixed/Multi、λ-MST、A1、自适应半径、C1/C2 前置审计（均 NO-GO）。
6. **只有表面收益**：C2−C（−0.107，CI 跨 0，单例主导）；F−C 剔除 2 例后 −0.003°。
7. **不同机制值得组合**：分量先验选岛（N1）。
8. **下一轮最值得做**：N1（分量层先验选岛）+ N2（与并行任务合并的条件化骨架切换）；N3 交互实验 NO-GO。

## 9. 本轮边界与未做
- 未训练/未推理/未用 GPU；未重跑历史；未改 GT/预测/Fold/checkpoint/Trainer/历史报告；未执行 Git。
- 与并行任务（Fixed Skeleton-mid 失效机制）不重叠：本轮只做历史组合溯源与组合设计。
- 未保存任何 CSV/PNG/脚本；无临时文件残留。

## 10. 参考资料
`het_merged_baseline_implementation_audit_v1`、`het_m3_multiscale_failure_analysis_v1`、`het_largest_component_anchor_pilot_v1`、`merged_skeleton_mid_reevaluation_v1`、`card_axis_geometric_research_synthesis_v1`、`card_axis_postprocessing_research_roadmap_v1`、`card_axis_c1_preflight_audit_v1`、`card_axis_c2_medial_width_preflight_v1`、`scripts/50`、`scripts/51`、`scripts/37`、`local/phase10/card_axis_latent_corridor/analyze_corridor.py`。
