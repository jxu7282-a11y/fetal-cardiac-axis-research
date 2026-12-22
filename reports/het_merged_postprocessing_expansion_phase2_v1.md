# HET-Merged 后处理扩展 Phase 2：Reference + Card 候选审计与判决 v1

**日期：** 2026-12-16
**性质：** CPU 只读审计 + 现有预测上的确定性评价。未训练、未推理、未用 GPU；未修改 GT、预测、Fold、checkpoint、历史报告或正式算法代码；未执行 Git 写操作。
**唯一新增文件：** 本报告。临时脚本与中间表均在 `/tmp/p2/`，已清理。

---

## 0. 执行状态与基线口径

### 0.1 并行实验状态

- `reports/het_merged_dual_track_pilot_v1.md` 已完成：Card C-A 为 **NO-GO**；ID1 Soft-Centroid Loss Fold 0 为 **NO-GO**（ID1 Dice −0.0006、质心 −0.005 px、Ref +0.064°，均无改善）。本轮只引用其结论，未重复训练或推理。
- `reports/het_merged_sideloss_stageC3a_readiness_v1.md` 已完成准备；C-3b 四组早孕 Fold 0 训练**尚未启动**，需单独授权。当前无训练进程占用 GPU。
- 本轮不启动任何训练，也不把 ID1 Centroid 新预测混入后处理对照；后处理研究继续使用冻结的原始 HET-Merged 预测。

### 0.2 冻结基线

| 项 | 值 |
|---|---|
| 分割模型 | HET-Merged B1/B2 五折，冻结 |
| 预测 | `local/evaluation_merged/skeleton_mid_reevaluation/case_level.csv`，SHA256 `a5818e122cccaf8684369c6ebad412788324066b3c7a12dc2a54233864adbf98` |
| GT | `local/phase0/fixed_gt_v1.csv`，SHA256 `ca5edd8861149220ab601be7d58eeb9a5efa5f052f75b70a1c75fcc9364029f6` |
| Fold | `local/phase0/fold_v2.csv`，SHA256 `88b29820a45fd12715d9c911d3c3b93f9d6569c1c837ea11400e59714409d414` |
| Reference | M3-H2：`scripts/51_het_m3_multiscale_joint_eval.py:217,303`；`scripts/50_cardiac_anchor_component_selection.py` |
| Card | Fixed Skeleton-mid：`local/phase10/card_axis_latent_corridor/analyze_corridor.py:44-48,115,126,208-237` |
| Full | `src/cardiac_axis/angles.py:47`（`acute_angle_between_lines`） |

**关键口径更正（必须保留）：** `case_level.csv` 的 `HET_*` 列是 **A 组结果（M3 之前）**（External `HET_skel_full_error` 3.3348、`HET_ref_error` 2.9036）。C 组必须用 `scripts/51` 在 M3 后重算：External Full **3.2035**、Ref **2.6343**。两者之差来自 M3 改变的 9 例（External 7 例：多中心 6、前瞻 1），不是随机误差；`HET_skel_card_error` 则与 C 组相同（M3 不改 ID4/ID5）。

**C 组正确基线（`scripts/51` 口径）：**

|  | Internal（Card 621 / Ref·Full 620） | External 853 | All 1473 |
|---|---:|---:|---:|
| Full MAE | 3.1008 | 3.2035 | 3.1603 |
| Ref MAE | 2.4670 | 2.6343 | 2.5639 |
| Card MAE | 2.6520（621 例） | 2.5323 | 2.5815（Full 共同 UID 为 1473） |

Internal Card 是 621 例、Ref/Full 是 620 例（`CASE-df5c316c67` 无 Ref 输出）；External 三者均 853 例。B/D 的 Multi-scale 各缺 1 例（`CASE-b2831ce684`），任何含 B/D 的配对只能用 **852** 个共同 UID。`scripts/51` 的 M3 后 Ref 与旧列 `HET_ref_axis` 在 1464/1473 例上逐字节相同，另有 9 例由 M3 改变（回顾 2、多中心 6、前瞻 1）；因此旧 `HET_skel_full_error` 的均值 3.2297 不能当作 C 组 Full 基线，必须使用 M3 后重算的 3.1603。旧 `HET_skel_card_error` 与 C 组 Card 完全相同（M3 不改 ID4/ID5）。

### 0.3 A/B/C/D 定义（本轮只作比较背景）

| 组 | M3-H2 | Card | External Full / Card / Ref |
|---|---|---|---|
| A | 否 | Fixed | 3.335 / 2.532 / 2.904 |
| B | 否 | Multi-scale | 3.304 / 2.476 / 2.904（n=852） |
| **C** | **是** | **Fixed** | **3.2035 / 2.5323 / 2.6343** |
| D | 是 | Multi-scale | 3.173 / 2.476 / 2.6343（n=852） |

C 是主基线，D 是历史最佳组合；新方法必须同时报告与 C、D 的配对差。

---

## 1. 历史方法去重

已明确完成或终止、本轮**不再重复**的 Card 方法：OBB/PCA/椭圆、GVD、Radon argmax、Tensor Voting、Fourier c2、边界二阶矩、高阶弦、BFA-0、λ-MST、OLG、A1、Adaptive Radius、Fixed Skeleton-mid、Multi-scale、C1 Axial-KDE、C2 Width Minima、Huber Robust TLS、C-A 曲率惩罚路径。Reference 已终止：N1 选岛、F/F1/C2/C2S 选岛及其 Oracle 上界分析。

本轮真正新增的机制只有四个，另有 K1 的回退评价：

| 编号 | 机制 | 与历史方法的区别 |
|---|---|---|
| R-core | ID1 在 EDT 内核（`d≥0.4·dmax`）上的质心 | 历史只改“选哪个分量”，未改“分量内用什么质心” |
| R-dw | ID1 全分量的 EDT 加权质心（`w=d`） | 零参数的连续权重，不引入核心阈值 |
| R-soft | 用 M3 候选的 softmax 后验加权质心，而不是硬取 MAP | M3 只取 argmax，soft 融合历史未做 |
| C-CC | 多个骨架分量分别求中段 TLS，再按路径长做双角加权 | 历史只保留最大骨架分量，其余全部丢弃 |
| C-K1 | 冻结门控（`seg_spread>20°` 或 TLS 次/主特征值比 `>0.35`）触发时回退 OBB | 历史只有门控→Robust TLS（修复 0 例）；回退到 OBB 未正式评价 |

**口径更正 1：** 历史 `card_axis_robust_fitting_compositional_pilot_v1` §4 的“门控 51 例”不可复现。该报告的 `ratio` 实为**路径长/骨架长**（全部 ≥0.61），而冻结审计定义的是 **TLS 次/主特征值比**（External 仅 2 例 >0.35）。按冻结原始定义重算，本轮门控命中 **12 例（Internal 7 / Multicenter 4 / Prospective 1）**，占已有队列的 0.81%。本报告一律使用后者。

**口径更正 2：** 旧失败分析 `het_m3_multiscale_failure_analysis_v1` 的极端病例属 **D 组**；本轮 C 组用 M3 后 Ref 重算，不能把 D 的病例误差直接抄成 C 的。尤其 `CASE-a331ba2e74` 与 `CASE-6685c50dda` 的 Ref 被 M3 改变，旧 `HET_ref_error` 与 M3 后的 `m3_ref_err` 不同。

---

## 2. Reference 分支

### 2.1 候选定义（全部只改进入正式公式的 ID1 质心）

M3 的输出是选中的 ID1 分量 `C1` 与 ID6 分量 `C6`；正式 Reference 为

`Ref = atan2(c1_y − c6_y, c1_x − c6_x) mod 180°`（`scripts/51:303`）。

- **R-core(f)**：`c1` 改为 `C1` 内 `EDT ≥ f·max(EDT)` 像素的均值；`c6` 不变。取 f=0.4、0.5。
- **R-dw(p)**：`c1` 改为 `Σ d(p)^p · p / Σ d(p)^p`，p=1.0；`c6` 不变。
- **R-soft**：对 M3 的 ID1/ID6 候选分别以 `softmax(score)` 加权质心，再连线；温度 1.0。

三者都只在**预测 Mask**上计算，不使用 GT、不使用 Card 或 Full 角度选择病例。GT 只用于事后评分。

### 2.2 结果（Ref 有效样本：Internal 620 / External 853 / All 1473；Δ=候选−C）

| 候选 | Internal Δ [95% CI] | External Δ [95% CI] | All Δ [95% CI] | 改善/恶化 >0.5° |
|---|---:|---:|---:|---:|
| R-core(0.4) | −0.0055 [−0.0276,+0.0163] | **−0.0311 [−0.0539,−0.0082]** | **−0.0203 [−0.0365,−0.0043]** | 78 / 58 |
| R-core(0.5) | −0.0017 [−0.0313,+0.0276] | **−0.0363 [−0.0662,−0.0070]** | **−0.0217 [−0.0430,−0.0008]** | 143 / 123 |
| R-dw(1.0) | −0.0082 [−0.0227,+0.0059] | **−0.0244 [−0.0390,−0.0099]** | **−0.0176 [−0.0281,−0.0072]** | 20 / 13 |
| R-soft | −0.0006 [−0.0018,0.0000] | **+0.0204 [−0.0072,+0.0596]** | +0.0115 [−0.0045,+0.0345] | 1 / 3 |

R-core 与 R-dw 在 External 上的 CI 排除 0，但 Internal 均不显著；R-soft 方向相反，External 的均值变差（+0.0204），只有 1 例改善、3 例恶化。

### 2.3 关键对照：GT Mask 上收益消失

将同一质心规则直接作用于 **GT ID1/ID6**，排除预测偏差：

| 候选 | GT Internal Δ | GT External Δ | GT All Δ | 解读 |
|---|---:|---:|---:|---|
| R-core(0.4) | +0.0059 [−0.0236,+0.0360] | −0.0036 [−0.0395,+0.0332] | **+0.0004 [−0.0239,+0.0248]** | 零效应 |
| R-dw(1.0) | −0.0011 [−0.0189,+0.0168] | −0.0091 [−0.0300,+0.0122] | −0.0057 [−0.0201,+0.0087] | CI 跨 0 |

GT 基线 Ref MAE：Retro 2.5018 / Multi 2.7741 / Prosp 2.7928 / All 2.6646（1474 例）。**R-core 在 GT 上完全没有收益，R-dw 的 −0.0057° 也不显著。** 因此 External 上的 −0.02~−0.04° 只能解释为**补偿预测 Mask 的质心偏差**，不是测量定义的修正；不能据此宣称“新的 Reference 几何量”。

### 2.4 判决

| 路线 | 判决 |
|---|---|
| R-core(0.4)/(0.5) | **NO-GO** |
| R-dw(1.0) | **NO-GO** |
| R-soft | **NO-GO** |
| R-A ID1 自伤防护（历史路线） | 维持 **CONDITIONAL GO**；只针对 M3 唯一自伤例 `CASE-3e3570eb38`，Oracle 上界仅 0.012°，需独立 Pilot |

---

## 3. Card 分支

### 3.1 C-CC：多骨架分量联合

**定义：** 对每个骨架 8-连通分量分别执行原 `longest_skeleton_path` → 两端 20% → TLS，得到 `(θ_i, L_i)`；最终用 `axial_weighted_mean(θ_i, L_i)` 聚合。单分量时与 C0 恒等。

**覆盖：** 1474 例中仅 **21 例（1.4%）**有 ≥2 个可用骨架分量；其余 1453 例逐例恒等。

**结果（21 例）：** Card MAE 13.166 → 13.989，Δ **+0.823 [−4.475,+5.699]**；改善 7 例 / 恶化 12 例。

- 改善：`CASE-96a31f3da3` 50.6→28.6、`CASE-d441caded5` 42.3→14.7、`CASE-bffd3ed807` 41.0→27.8、`case_371ea3fff6` 39.5→24.9。
- 恶化：`case_f7d19febbf` 2.8→24.6、`CASE-0595dd35f63ef09d` 3.5→15.8、`CASE-3711ac6b33f8420f` 2.3→14.4 等 5 例原本 <3°。

**机制：** 多分量时，短碎片也带着与主路径不同的方向；按长度加权仍把 20–30% 权重给了错误分支，因此“联合”不是“纠错”，而是把错误方向按比例注入。其数学边界与 A1 相同：**没有独立可靠性信息时，任何加权都只是重新分配错误**。

**判决：NO-GO。**

### 3.2 C-K1：冻结门控 → OBB 回退

**门控（完全冻结，未调参）：** `seg_spread > 20°` 或 `TLS 次/主特征值比 > 0.35`；触发时 Card 用 OBB（`src/cardiac_axis/masks.py:88-121`，ID4/ID5 按面积×长宽比加权），否则保持 Fixed Skeleton-mid。

**触发：** 12 例（Internal 7 / Multicenter 4 / Prospective 1）。`ratio>0.35` 仅 2 例（`case_371ea3fff6` 0.442、`CASE-b2831ce684` 0.758），其余 10 例由 `spread>20` 触发。12 例的基线 Card MAE 为 **19.63°**；触发病例中**没有 1 例基线误差 <5°**（最低 5.67°），因此门控的“误触发”为 0（按 <5° 定义）。

**Card 终点（严格阈值口径）：**

| 队列 | 基线 Card MAE | C-K1 MAE | Δ [95% CI] | >10° | >20° | 改善/恶化 >0.5° |
|---|---:|---:|---:|---:|---:|---:|
| Internal（Card 621） | 2.6520 | 2.6075 | −0.0417 [−0.1555,+0.0526] | 12→11 | 7→5 | 4 / 3 |
| External 853 | 2.5323 | 2.4622 | −0.0701 [−0.1791,+0.0016] | **6→4** | **3→1** | 4 / 1 |
| All 1473 | 2.5815 | 2.5234 | −0.0581 [−0.1366,+0.0038] | 18→15 | 10→6 | 8 / 4 |

**注意：** 上一轮草稿中的“External >10° 6→2”是阈值比较的边界错误；严格按 `>10.0` 重算为 **6→4**，`>20.0` 为 **3→1**。本报告以严格口径为准。

**Full 终点：**

| 队列 | 基线 Full MAE | C-K1 MAE | Δ [95% CI] | P95 | >20° |
|---|---:|---:|---:|---:|---:|
| Internal（Full 620） | 3.1008 | 3.0743 | −0.0265 [−0.1479,+0.0908] | 8.115→7.956 | 0.97%→0.97% |
| External 853 | 3.2035 | 3.1420 | −0.0615 [−0.1550,+0.0016] | 7.342→7.312 | 0.23%→0.12% |
| All 1473 | 3.1603 | 3.1135 | −0.0468 [−0.1213,+0.0174] | 7.585→7.497 | 0.54%→0.48% |

**收益集中度（必须写清）：** 12 例净收益 −85.65°；其中 **4 例贡献 −96.4°**（`case_371ea3fff6` 39.5→5.3、`CASE-b2831ce684` 25.7→3.3、`CASE-d441caded5` 42.3→19.7、`CASE-15568a3b12` 22.4→5.2），另有 8 例净 **+10.8°**（`CASE-b82ce76019` 28.2→41.2，+13.0 为最大恶化）。剔除上述 4 例后，12 例剩余 8 例的逐例均值为 **+0.0074°**。因此 C-K1 的均值收益几乎全部来自 4 例；它不是“普遍改善”，而是“偶发尾部救援”。

**判决：CONDITIONAL GO，仅作为尾部安全网，不宣称 MAE 提升。** 它没有解决 Card 的主体误差，也没有修复“测量对象偏离型”病例（`CASE-96a31f3da3` 50.6、`case_4d9406c7f6` 11.4、`case_2fdbd2f18d` 11.0 均未触发，因为其骨架结构干净、门控无法识别）。

---

## 4. 组合与医生比较

### 4.1 组合（External 853，同 UID）

| 方案 | Full MAE | Full P95 | >10° | >20° | AI−High [95% CI] |
|---|---:|---:|---:|---:|---:|
| C（M3+Fixed） | 3.2035 | 7.342 | 1.17% | 0.23% | **+0.305 [+0.073,+0.553]** |
| C+K1 | 3.1420 | 7.312 | 0.94% | 0.12% | **+0.244 [+0.028,+0.466]** |
| C+K1+R-core0.4 | 3.0992 | 7.298 | 0.82% | 0.12% | **+0.201 [−0.015,+0.424]** |

医生：High 2.8983 / Medium 4.1209 / Low 6.2472（853 例）。C 显著差于 High（CI 排除 0）；C+K1 仍显著差于 High；C+K1+R-core0.4 的点估计降至 +0.201，但 CI 跨 0，**不能宣称超越**。

### 4.2 为什么不能把 R-core 的“显著”当成系统收益

R-core 在 External 的 Ref Δ 为 −0.0311，但在 GT Mask 上为 −0.0036（跨 0）；C+K1+R-core 的 Full 增益来自两次偶然叠加：K1 的 4 例尾部救援 + R-core 对少数预测偏差的补偿，二者没有共同机制。按预设的“GT 上零效应即判补偿”规则，**R-core 不得进入正式组合**。

---

## 5. 最终判决

| 路线 | 判决 | 依据 |
|---|---|---|
| R-core / R-dw / R-soft | **NO-GO** | GT 上零效应；External 收益为预测偏差补偿，不是定义修正 |
| R-A（ID1 自伤防护） | **CONDITIONAL GO** | 仅 1 例 M3 自伤，Oracle 上界 0.012°；需独立 Pilot，且不得重选全部病例 |
| C-K1（门控→OBB） | **CONDITIONAL GO（仅尾部安全网）** | 12 例触发、零 <5° 误触发；External >20° 3→1，但 4 例贡献几乎全部收益，均值 CI 跨 0 |
| C-CC（多分量联合） | **NO-GO** | 21 例上 +0.823°，改善 7 / 恶化 12，伤害 5 例正常病例 |
| 新全局 Card 估计器 | **NO-GO** | OBB/PCA/GVD/Radon/TV/Fourier/BFA-0/λ-MST/OLG/A1/Adaptive/Multi-scale/C1/C2/Huber/C-A 共 14 类方法均未超过 Fixed Skeleton-mid；CA-2 GT 地板约 3.0° |
| 前所未测的新方向 | **无** | 本轮去重后没有发现同时满足“数学独立 + 可验证 + 不重复历史”的候选 |

**系统级结论：** 后处理层已接近地板。C 组 External Full 3.2035、AI−High +0.305；C-K1 只能把极端尾部从 3 例降到 1 例，不能把均值差距拉到 0。若目标是超过 High，必须回到分割/解剖定义（ID1 质心、Card 的功能轴定义），而不是继续换 Card 几何估计器。

---

## 6. 下一轮最小实验

**唯一推荐：C-K1 的冻结阈值确认（Internal 621，CPU 只读）。**

1. 对 12 例逐例检查门控输入（`seg_spread`、`ratio`）是否与冻结定义逐字节一致；非触发病例必须 **621/621 逐字节不变**。
2. 对 4 例净收益病例与 1 例最大恶化病例（`CASE-b82ce76019`）做病例级复核，确认 OBB 回退确实按预期工作，而不是评估脚本的阈值边界假象。
3. 若通过，C-K1 只作为“尾部安全网”保留；**不进入 External 调参**，不宣称 MAE 提升。
4. R-A 若要做，必须单独授权，且只允许在 `CASE-3e3570eb38` 这一例上验证；不得扩展到全队列重选。

**不推荐：** 继续搜索新的全局 Card 方向估计器；继续改 TLS/鲁棒拟合；继续做多分量加权；在没有新分割模型的情况下重复 External 853。

---

## 7. 文件与边界

- 新增：仅本报告 `reports/het_merged_postprocessing_expansion_phase2_v1.md`。
- 未新增永久脚本、CSV、PNG、Notebook；`/tmp/p2` 的临时脚本与中间表已清理。
- 未修改：GT、预测、Fold、checkpoint、历史报告、`analyze_corridor.py`、`scripts/50/51`、`src/cardiac_axis/*`。
- 未执行：训练、推理、GPU、Git add/commit/push/reset/clean。

### 附：文献依据（均沿用已由 Crossref 核实的条目，未新造 DOI）

| 文献 | DOI | 与本轮关系 |
|---|---|---|
| Lee, Kashyap & Chu, *Building Skeleton Models via 3-D Medial Surface/Axis Thinning Algorithms*, GMIP 1994 | 10.1006/gmip.1994.1043 | 骨架/中轴的连续表示与修剪判据 |
| Shen et al., *Skeleton pruning as trade-off between skeleton simplicity and reconstruction error*, Sci China Inf Sci 2013 | 10.1007/s11432-012-4715-3 | 固定 5 轮修剪的替代原则（本轮未采用） |
| Benmansour & Cohen, *Tubular Structure Segmentation Based on Minimal Path Method and Anisotropic*, IJCV 2011 | 10.1007/s11263-010-0331-0 | 曲率惩罚路径（C-A 已 NO-GO） |
| Liu et al., *Curvilinear Structure Tracking Based on Dynamic Curvature-penalized Geodesics*, Pattern Recognition 2023 | 10.1016/j.patcog.2022.109079 | 动态曲率惩罚；与 C-A 同族，未再实现 |
| Cootes et al., *Active Shape Models—Their Training and Application*, CVIU 1995 | 10.1006/cviu.1995.1004 | 形状先验；Card 的定义偏差不能靠后处理消除 |
| Shi & Malik, *Normalized Cuts and Image Segmentation*, TPAMI 2000 | 10.1109/34.868688 | 区域划分；历史 C-C 已 NO-GO |
| Grady, *Random Walks for Image Segmentation*, TPAMI 2006 | 10.1109/TPAMI.2006.233 | 区域融合；与 C-C 同一边界 |
| Seeböck et al., *Anomaly guided segmentation*, MedIA 2024 | 10.1016/j.media.2024.103104 | Reference 场级异常识别；历史 F1 precision 0.075，未部署 |
| Fischler & Bolles, *Random Sample Consensus*, Commun ACM 1981 | 10.1145/358669.358692 | 稳健直线拟合；Huber/RANSAC 族已 NO-GO |
| Mardia & Jupp, *Directional Statistics*, Wiley 2000 | 10.1002/9780470316979 | 180° 轴向统计；所有双角聚合的定义依据 |

**说明：** 以上 DOI 已由历史 `het_merged_postprocessing_system_optimization_roadmap_v1.md` 的 Crossref 核对记录确认存在；本轮未新增外部网络检索，也未保存 PDF 副本。
