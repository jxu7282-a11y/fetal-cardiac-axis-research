# Reference Axis 历史实验回溯与结果审计 v1

**日期：** 2026-12-20
**性质：** 只读历史审计。未训练、未推理、未使用 GPU、未修改 GT / Fold / Manifest / checkpoint / 预测 / 历史报告 / 历史脚本；未执行 Git 操作。
**唯一新增文件：** 本报告。
**审计对象：** 早孕 Reference Axis（ID6 胸腔最大连通域质心 → ID1 胸椎最大连通域质心）及其全部历史优化尝试；严格区分 GT Mask 几何上限、Pred Mask 几何评价与完整 Full Angle 测量。

---

## 1. Executive Summary

1. **正式 Reference Axis 定义自始未变。** `src/cardiac_axis/masks.py::reference_axis_from_mask()`：ID6 最大 8-连通域质心 → ID1 最大 8-连通域质心；ID1 或 ID6 任一缺失即 Reference 无效，**无回退、无替代结构**。
2. **E0 Pred 基线（正式评价口径）。** Internal 621：Ref MAE **2.575°**（MedAE 1.908°，P95 5.919°）；External 853：**2.701°**（MedAE 2.424°，P95 6.026°）；Multicenter 442：**2.856°**；Prospective 411：**2.534°**。Full Angle 基线：Internal **3.639°**，External **3.739°**。
3. **GT Mask 几何地板真实存在。** 用 Gold Mask 走同一几何：Internal **2.502°**、Multicenter **2.774°**、Prospective **2.793°**。医生缓存只有 Full Angle，**没有医生 Reference 单轴 GT**，因此无法计算“AI 单轴 Reference vs 医生”的误差。
4. **独立几何候选全部失败。** R1（距离变换加权质心）GT 46.449° / Pred 46.405°；R2（ID1→ID2/ID3 质心中点）GT 10.766° / Pred 8.351°；R3（ID1→mid(ID6, rib_mid)）GT 2.929° / Pred 2.735°，配对 Δ +0.286° [0.123, 0.469]，仍显著劣于 B0。**GT Mask 上同样失败**，证明不是分割噪声，而是几何定义本身错误。
5. **训练侧方法无一在 Reference 终点取得稳定收益。** E2/E3/HET-PSM/HET-Merged 迁移、R1-B/C 类别监督、M1/M1.1 辅助头、JT SoftCentroid / ID1Heatmap、HET-Merged Side Loss/Side Head、ID6 边界损失/残差头，均未形成可复现的 Reference 改善；多数 95% CI 跨 0，部分方案直接恶化。
6. **唯一有局部正向信号的是 CA-1/M3 心脏锚点连通域选择。** 仅在 HET-Multicenter：External 853 Ref **2.904 → 2.634°**（Δ **-0.269 [-0.545, -0.051]**），Full **3.335 → 3.204°**（Δ **-0.131 [-0.309, +0.004]**），Card 不变。但 Prospective 新增 1 例严重失败（Ref 1.34 → 11.94°，Full 2.63 → 15.91°），E0/E3 出现 ID1 置零与 ID6 误替换的新伤害，**不能作为通用后处理部署**。
7. **严重 Reference 失败的主机制已定位。** Multicenter 的极端失败由 **ID6 场级假阳性/最大连通域劫持**驱动（真实胸腔仍在次大分量，捕获 0.86–0.97 GT；假阳性 96–99.6% 位于背景，距真实胸腔 283–512 px），而非 ID1 漂移。G1 面积门控、F1 异常评分均无法跨队列安全部署。
8. **尚未完成 / 未核实的关键实验。** HET-Merged + ID1 soft-centroid Fold 0 训练已完成 300 epoch（`local/het_id1_centroid_pilot/`），但**未找到统一几何评价报告**，测量结果未核实；FP-HN1 仅有 3 epoch smoke（`local/id6_fp_hn1_pilot/smoke/`），无正式训练；ridge residual refinement 有本地结果但 Full 显著变差，无正式报告。
9. **总判断：Reference 路线仍值得继续，但只能沿两条窄线推进。** (a) ID6 场级假阳性判别/安全选岛机制（预注册、单折、外部队列仅作冻结后确认）；(b) Reference 几何定义研究（质心连线 vs 医生手绘线，需补充医生单轴标注）。**不得重访 R1–R3、简单面积门控、ID1 heatmap/soft-centroid；不得宣称已可部署或已超过高年资医生。**

---

## 2. 原始 Reference Axis 定义与基线

### 2.1 正式定义

- 几何实现：`src/cardiac_axis/masks.py::reference_axis_from_mask()`。
- ID6：取最大 8-连通域（`largest_component`，connectivity=8）质心。
- ID1：取最大 8-连通域质心。
- 方向：`line_angle_from_points(id6_centroid, id1_centroid)`，无向轴 `[0,180)`。
- 失效：`missing_id1_or_id6` / `degenerate_centroid` / `degenerate_centroid_line`；**无任何回退结构**。
- 评价：`axial_abs_error(pred_ref_axis, manual_ref_axis)`；Full Angle 为 `acute_angle_between_lines(pred_card_axis, pred_ref_axis)`。
- 规范依据：`docs/project/02_GT_PROTOCOL.md` §7、`docs/original_specs/CARDIAC_AXIS_DATA_READING_SPEC_v1.md`。

### 2.2 基线数值

| 来源 | n | Ref MAE | Ref MedAE | Ref P90 | Ref P95 |
|---|---:|---:|---:|---:|---:|
| Internal 621（E0 OOF Pred） | 621 | 2.575° | 1.908° | 4.992° | 5.919° |
| External 853（E0 ensemble Pred） | 853 | 2.701° | 2.424° | 5.260° | 6.026° |
| Multicenter 442 | 442 | 2.856° | 2.475° | 5.508° | 6.512° |
| Prospective 411 | 411 | 2.534° | 2.354° | 4.853° | 5.610° |
| Internal 621（GT Mask 几何） | 621 | 2.502° | 2.065° | — | 5.785° |
| Multicenter 442（GT Mask 几何） | 442 | 2.774° | — | — | — |
| Prospective 411（GT Mask 几何） | 411 | 2.793° | — | — | — |

### 2.3 医生对照的边界

- 历史九医生缓存只有两条手绘线的 **Full Angle**，**没有** Gold 辅助的 Card/Reference 单轴语义分配。
- 因此 **医生 Reference 单轴 MAE 不可计算**；本审计不推测。可用的医生参照只有 Full Angle：External 853 高年资医生组（D07–D09，每例三位医生 Full Angle 算术平均后求 MAE）**2.898°**；中、低年资分别为 4.243° / 6.260°（Multicenter Ne）。
- 医生组共识与个体平均是两种口径，不可互换（`reports/card_axis_reference_full_angle_evaluation_rebuild_v1.md` §4.3）。

### 2.4 GT / Pred 关系

- Pred 相对 GT 几何在同一队列上仅略差（Internal +0.073°，2.575° vs 2.502°）。
- **GT 几何本身即 2.5–2.8° 地板**：即使把 Pred ID1/ID6 全部替换为 GT，Multicenter 仍为 2.7741°，Internal 为 2.5018°，Prospective 为 2.7928°（`reports/r1_selective_supervision_report_v1.md` §4）。这说明“质心连线 ≠ 医生手绘参考线”，存在不可由分割改进消除的定义残差。

---

## 3. 历史方法及数学原理

### 3.1 几何候选（纯 CPU，无训练）

| 代号 | 数学定义 | 输入结构 | 实现 |
|---|---|---|---|
| **B0**（基线） | ID6 最大连通域质心 → ID1 最大连通域质心 | ID6、ID1 | `masks.py::reference_axis_from_mask` |
| **R1** | ID6、ID1 各自最大连通域上的**距离变换加权质心**（`cv2.DIST_L2`，5×5，权重 = distance+1）连线 | ID6、ID1 | `scripts/34_reference_axis_cpu_screen.py` |
| **R2** | ID1 质心 → ID2 与 ID3 各自最大连通域质心的中点 | ID1、ID2、ID3 | 同上 |
| **R3** | ID1 质心 → ID6 质心与双侧肋骨质心中点的等权中心（= ID6/ID2/ID3 各 1/3） | ID1、ID2、ID3、ID6 | 同上 |

### 3.2 训练侧与后处理侧方法

| 方法 | 数学机制 | 训练变量 | 评价范围 |
|---|---|---|---|
| E2 全网络迁移 | 中孕 10 类全监督权重迁移，早孕 7 类头重初始化 | 初始化权重 | 五折 OOF + External |
| E3 encoder-only | 仅迁移 encoder（64 张量 / 18.88M 参数），decoder+seg 重初始化 | 初始化权重 | 五折 OOF + External |
| HET-PSM | 中孕分割 + `L_seg + 0.1·L_side` 左右侧成员辅助头；早孕仅迁移 encoder | 源域监督 + 初始化 | 五折 OOF + External |
| E3-Merged / HET-Merged | 中孕合并胸腔（ID6+ID8→6）后的 encoder-only 迁移 | 初始化权重 | 五折 OOF + External |
| R1-B / R1-C | 改变中孕源标签范围（B：胸椎+胸腔 3 类；C：保留 9 类上下文） | 源域监督 + 初始化 | 五折 OOF + External |
| M1 / M1.1 | 共享 decoder 上挂 Card/Reference 回归辅助头（M1 用 GAP；M1.1 用 4×4 空间池化），权重 0.1 | 辅助监督 | 五折 OOF + External |
| JT-C SoftCentroid | `L = L_JTC + λ·MSE(Sigmoid(head), GT_soft_centroid)`，λ=1.0 | 辅助监督 | Fold 0（125） |
| JT-C ID1Heatmap | `L = L_JTC + λ·MSE(Sigmoid(1×1 Conv), GT_heatmap)`，σ=5px、65×65 窗口、λ=7.1 | 辅助监督 | Fold 0（125） |
| HET-ID1-CENTROID | `L = L_seg + λ·||soft_centroid_ID1 − GT_ID1_centroid||/diag`，λ=1.0 | 辅助监督 | Fold 0（300 epoch，**未评价**） |
| HET-Merged Side Loss（C3d） | 早孕阶段 `L = L_seg + λ·L_side`，λ=0/0.05/0.10/0.20 | 早孕监督 | Fold 0（125） |
| HET-Merged Side Head（S4b） | 早孕网络新增左右心脏 Side Head（A 无 / B 随机 / C 中孕初始化） | 网络结构 + 迁移 | Fold 0（125） |
| ID6 Boundary Loss | `L = L_nnUNet + λ·Σ φ_G6(x)·p6(x)`，λ=5.3，仅 ID6 | 损失 | Fold 0 |
| ID6 Residual Head | 冻结主干，仅新增 ID6 单通道残差头（末层零初始化） | 网络结构 | Fold 0 |
| CA-1 / M3 | ID4+ID5 最大分量并集为锚点 H；用训练折 GT 先验 (d/R, ρ) 对 ID1/ID6 分量独立评分选岛 | 后处理（无训练） | Internal + External |
| G1 | ID6 最大分量归一化面积 > Q99 触发；在 [Q05,Q99] 内选替代分量 | 后处理 | 1474 × 3 方法 |
| F0 / F1 / F1.1 | ID6 场级分量审计与 7 特征异常评分（AUC / 固定 Q99） | 诊断 | Internal + External |
| N1 | 用 ID4/ID5 锚点先验重选 ID1/ID6 分量（循环依赖审计） | 诊断/后处理 | Internal + External |
| FP-HN1 | 训练 batch 内在线挖掘 ID6 远端纯背景假阳性，作为辅助负样本损失（λ_hn=0.01） | 训练 | Fold 3（**仅 smoke**） |
| Measurement refinement | 冻结几何 + ridge 残差头预测 Card/Reference 轴向修正 | 后处理模型 | Fold 0（621，LOO） |
| Measurement-aware mask deformation | 对冻结 Pred Mask 施加标签保持的旋转/平移/缩放，检验官方几何敏感性与神谕上界 | 诊断（用 GT 角选方向） | Internal 621 |

---

## 4. 各实验实际结果对比表

### 4.1 几何候选（B0 / R1 / R2 / R3）

| Mask | 候选 | N | Ref MAE | Ref MedAE | Ref P95 | 相对 B0 配对 ΔMAE [95% CI] | 优于/差于 B0 |
|---|---|---:|---:|---:|---:|---|---:|
| GT | B0 | 621 | **2.502** | 2.065 | 5.785 | 基线 | — |
| GT | R1 | 621 | 46.449 | 47.132 | 86.211 | +43.947 [42.027, 45.884] | 14 / 607 |
| GT | R2 | 621 | 10.766 | 4.786 | 31.014 | +8.264 [7.065, 9.504] | 153 / 468 |
| GT | R3 | 621 | 2.929 | 2.086 | 6.905 | +0.427 [0.187, 0.751] | 279 / 342 |
| Pred | B0 | 621 | **2.575** | **1.908** | **5.919** | 基线 | — |
| Pred | R1 | 621 | 46.405 | 47.132 | 86.211 | +43.830 [41.860, 45.794] | 13 / 608 |
| Pred | R2 | 620 | 8.351 | 4.786 | 31.014 | +5.902 [5.047, 6.849] | 149 / 471 |
| Pred | R3 | 620 | 2.735 | 2.086 | 6.905 | +0.286 [0.123, 0.469] | 280 / 340 |

派生 Full Angle（Pred Card + 候选 Ref）：B0 **3.639°**；R1 **25.252°**（Δ +21.614 [20.449, 22.773]）；R2 **8.156°**（Δ +4.542 [3.916, 5.209]）；R3 **3.883°**（Δ +0.269 [0.089, 0.469]）。**三个候选全部恶化 Full Angle。**

### 4.2 训练侧与迁移方法（Reference 单轴）

| 方法 | Internal Ref MAE | External Ref MAE | 相对基线 | 结论 |
|---|---:|---:|---|---|
| E0（基线） | 2.575° | 2.701° | — | 基线 |
| E2 全网络迁移 | 2.458° | 3.085° | 内部 −0.117，外部 +0.384 | 外部 5 例 ID6 最大分量翻转，Ref +29.6~+43.6° |
| E3 encoder-only | 2.404° | 2.922° | 内部 −0.171，外部 +0.221 | 不优于 E0；1 例 ID1 完全丢失 |
| HET-PSM | 2.440° | 2.919° | 均跨 0 | 无稳定增益 |
| E3-Merged | 2.464° | 2.822° | 外部 +0.121 | 不优于 E0 |
| HET-Merged | 2.468°（n=620） | 2.904° | 外部 +0.203 | 外部由少数尾例驱动；中位数几乎不变 |
| R1-B | 2.5066° | 3.2365°（Multicenter） | 九个主要比较 CI 全跨 0 | STOP |
| R1-C | 2.5785° | 3.2526°（Multicenter） | 同上 | STOP |

Multicenter 的“Merged 相对 E0 恶化”几乎完全由 5 例新增 Ref>20° 病例构成；剔除后 E3/HET 反而优于 E0 约 0.06–0.10°（`reports/reference_axis_failure_case_audit_v1.md` §2）。这是“均值被尾部主导”，不是普遍漂移。

### 4.3 辅助监督与结构方法

| 方法 | 范围 | Reference 结果 | 结论 |
|---|---|---|---|
| M1（GAP 辅助头） | 五折 621 + 853 | Internal Ref 2.530 vs E0 2.575；External 2.747 vs 2.701 | 辅助头塌缩为近似常数；无临床增益 |
| M1.1（4×4 空间辅助头） | 五折 621 + 853 | Internal Ref 2.603 vs E0 2.575；External 2.911 vs 2.701 | 辅助头可学习（Ref MAE 4.23°），但弱于 Mask 几何（2.60°）；无测量增益 |
| JT-C SoftCentroid | Fold 0，125 | Ref 2.292 → 2.975（Δ +0.683 [−0.062, +2.094]）；Full 3.580 → 3.682 | 单折阴性 |
| JT-C ID1Heatmap | Fold 0，125 | Ref 2.292 → 2.991（Δ +0.698 [−0.070, +2.133]）；Full 3.580 → 3.760 | 单折阴性；ID1 Dice −0.0045 |
| HET-ID1-CENTROID | Fold 0，300 epoch | **未找到统一几何评价结果，未核实** | 训练已完成（Mean Validation Dice 0.93573），测量结论缺失 |
| HET-Merged Side Loss C3d | Fold 0，125，λ=0/0.05/0.10/0.20 | 归档逐例复核 Ref 均值 2.3232 / 2.3457 / 2.3585 / 2.2296；Full 3.6654 / 3.6889 / 3.6406 / 3.8754 | 无显著 λ 效应、无单调趋势；λ=0.20 在多数指标变差；报告原表数字在当前文件中不可读 |
| HET-Merged Side Head S4b | Fold 0，125，A/B/C | 归档逐例复核 Ref 均值 2.3586 / 3.0774 / 2.3564；Full 3.6404 / 3.7498 / 3.6745 | B/C 无显著测量增益；C 触发保护指标下降；NO-GO，未扩展五折 |
| ID6 Boundary Loss | Fold 0 | 三个测量 Δ 点估计全部为正（变差）；ID6 边界四指标全部变差 | NO-GO；不进入五折 |
| ID6 Residual Head | Fold 0 | ID6 Dice +0.000004；Reference/Full 无改善；ID2 侵蚀在统一 TTA 下极小 | NO-GO；旧“12,596 px ID2 损害”被 Phase 7.5.1 推翻 |

### 4.4 后处理选岛（CA-1 / M3）与诊断方法

Multicenter 442（Ref MAE / Ref>10°）：

| 模型 | M0（原始最大分量） | M3（锚点选岛） | M4 Oracle |
|---|---|---|---|
| E0 | 2.856 / 3 | 2.971 / 4（更差） | 2.825 / 2 |
| E3 | 3.118 / 6 | **2.787 / 3** | 2.779 / 3 |
| HET | 3.281 / 7 | **2.737 / 2**（Ref>20° 5→0） | 2.737 / 2 |

External 853 配对（HET + M3，脚本 `scripts/51_het_m3_multiscale_joint_eval.py`）：Ref **2.904 → 2.634**（Δ **-0.269 [-0.545, -0.051]**）；Full **3.335 → 3.204**（Δ **-0.131 [-0.309, +0.004]**）；Card 2.532 不变。M3 + Multi-scale：Ref 2.634、Full **3.173**，仍显著差于高年资医生 **2.898°**（配对 Δ +0.286 [0.057, 0.531]）。

Internal 621：M3 Ref 2.468 → 2.467，Full 3.085 → 3.101（略差），2 个改变病例均恶化。

### 4.5 诊断与未完成项

| 方法 | 结果 | 状态 |
|---|---|---|
| G1 面积门控 | 触发 46–48 例/方法，成功替换 0 例，Reference 变化 0；未命中任何已知 Multicenter 最大分量翻转 | NO-GO |
| F0 场级审计 | 真实胸腔仍在非最大分量，捕获 0.86–0.97 GT；假阳性 96–99.6% 背景，距真实胸腔 283–512 px | 诊断，非修复 |
| F1 异常检测 | ID6-only 7 特征 AUC：Retro 0.993–0.998，Multicenter 0.960–0.961；固定 Q99 报警率 0.81–1.77% / 10.86–11.99% / 0.49–0.97%，Precision 0.075–0.094 | 不可跨队列部署 |
| N1 分量锚定审计 | 无独立、无循环的解剖参考；621 例中仅 3 例真实选择歧义，且属整块错分 | NO-GO |
| FP-HN1 | 可行性 CONDITIONAL GO（Fold 3 单折在线挖掘）；仅 3 epoch smoke（λ_hn=0.01，status ok） | **无正式训练/评价** |
| Ridge residual refinement | Fold 0，621：Ref ridge 2.529 vs identity 2.575（Δ −0.046 [−0.200, +0.075]）；**Full ridge 3.818 vs 3.639（Δ +0.179 [+0.007, +0.360]，显著变差）** | 无正式报告；不得引用为临床结果 |
| Measurement-aware deformation | 标签保持旋转 ID4 2° 使 Full Δ −0.125 [−0.187, −0.065]；ID6 法向位移 2px 使 Ref 2.575 → 1.956、Full 3.422 | 神谕诊断；最佳单探针仍差于 High 2.898° |
| Dual-axis attribution | Pred Ref 2.292 vs GT-Mask Ref 2.855；替换为 GT Ref 使 Full 反而 +0.489 [0.026, 0.960] | 定义残差证据；单折 |

---

## 5. GT / Pred / Full Angle 三级证据区分

| 层级 | 定义 | 关键数值 | 不能怎样解读 |
|---|---|---|---|
| A. GT Mask 几何 | Gold Mask 上 ID6→ID1 质心连线 vs `manual_ref_axis` | Internal 2.502°，Multicenter 2.774°，Prospective 2.793° | 不是模型性能；是几何/定义地板 |
| B. Pred Mask 几何 | 预测 Mask 上同一几何 vs `manual_ref_axis` | Internal 2.575°，External 2.701° | 单轴误差，不等于 Full Angle 改善 |
| C. 完整自动测量 | 预测 Card + 预测 Reference → Full Angle vs `manual_full_angle` | Internal 3.639°，External 3.739° | Full 是派生量；两轴误差可相互抵消 |

关键提醒：

1. **GT 几何本身失败不能归因于分割。** R1/R2/R3 在 GT Mask 上同样差（R1 46.449°、R2 10.766°），说明是定义问题。
2. **Full Angle 会掩盖单轴失败。** 典型病例 `case_f4e282445f`：Reference 61.0° 但 Full 仅 0.40°；`case_140455af21`：Reference 58.7° 但 Full 5.2°。Card 与 Reference 同向偏移时 Full 完全看不见（`reports/reference_axis_failure_case_audit_v1.md` §3）。
3. **Oracle / 人工替换不等于部署性能。** M4 Oracle、GT 端点替换、measurement-aware 神谕扰动都使用 GT 信息，只能作上界诊断。
4. **覆盖率与分母必须显式。** R2/R3 Pred 各缺 1 例（ID2 缺失）；M3 有 1 例 ID1 置零；HET-Merged Internal Full/Ref 有效为 620/621。不同分母的 MAE 不可直接相减。

---

## 6. 失败路线与历史结论

| 路线 | 失败机制 | 历史结论 |
|---|---|---|
| R1 距离变换加权质心 | 加权质心改变两端有效中心，方向严重不稳定；GT 上即 46.449° | NO-GO |
| R2 肋骨中点替代胸腔中心 | 几何对象被替换；“肋骨间中点—胸椎”不是参考轴 | NO-GO |
| R3 ID6/肋骨等权中心 | 与 B0 高度相关（双角相关 ~0.995–0.996），仅小幅重排；配对后仍显著更差 | NO-GO |
| E2/E3/HET-PSM/HET-Merged 迁移 | 初始化式迁移不改变早孕 ID6 场级决策；尾部 ID6 分量翻转主导外部均值 | 无稳定增益；STOP 扩大源监督 |
| R1-B/C 类别监督范围 | 改变源标签范围不改变目标域 ID6 场级假阳性；九个主要比较 CI 全跨 0 | STOP，不再调参 |
| M1 / M1.1 辅助角度头 | GAP 塌缩；4×4 池化虽可学习，但辅助头弱于 Mask 几何，且不接入分割路径 | 无临床增益 |
| JT-C SoftCentroid / ID1Heatmap | 单折阴性；单个 ID1 塌陷病例主导；ID1 Dice 下降 | NO-GO（单折） |
| Side Loss / Side Head | 无显著 λ 效应；λ=0.20 变差；B/C 无增益且触发保护指标下降 | NO-GO |
| ID6 Boundary Loss | 未做体积均衡的边界推拉项压小 ID6 面积、向内收紧，所有分割指标与测量一起变差 | NO-GO |
| ID6 Residual Head | 仅改 ID6 logit，Dice +0.000004；旧 ID2 损害为 TTA 不一致假象 | NO-GO |
| G1 面积门控 | 触发集合与真实失败集合不相交；无第二分量可选 | NO-GO |
| N1 分量锚定 | 锚点由 ID4/ID5 最大分量构造，用其反选 ID1/ID6 构成循环依赖；无可修复歧义 | NO-GO |
| Ridge residual refinement | Ref 点估计略降但 Full 显著变差；无正式报告 | 不作结论 / 不得引用 |
| FP-HN1 | 仅 3 epoch smoke，候选极稀疏（远端大纯背景组件仅 3/621，且集中在 Fold 3–4） | 未运行；仅 CONDITIONAL GO 协议 |

**未完成 / 不可下结论：** HET-ID1-CENTROID Fold 0（训练完成，无测量评价）；FP-HN1 正式训练；ridge refinement 正式评价。

---

## 7. 当前最有效的方法

1. **B0（ID6 最大连通域质心 → ID1 最大连通域质心）仍是唯一可普遍保留的 Reference 估计器。** 它覆盖 621/621，Internal 2.575°、External 2.701°，优于所有已完成的独立几何候选与训练侧方法。
2. **M3（CA-1 心脏锚点选岛）是唯一有真实正向信号的 Reference 后处理**，但**限定于 HET-Merged + Multicenter**：External Ref 2.904 → 2.634（Δ −0.269，CI 排除 0），Multicenter Ref>20° 5 → 0。它在 E0/E3 上引入新失败（ID1 置零、ID6 误替换），在 Prospective 新增 1 例严重失败，因此**不是通用方法，不可部署**。
3. **没有任何方法在预测端取得“超过高年资医生”的 Reference/Full 结果。** HET + M3 + Multi-scale 的 External Full 最好为 3.173°，仍差于高年资医生 2.898°（配对 Δ +0.286 [0.057, 0.531]）。

---

## 8. 尚未解决的问题及下一步研究建议

### 8.1 已确认未解决

1. **ID6 场级假阳性/最大连通域劫持**是 Multicenter 严重 Reference 失败的直接机制；现有门控（G1）、异常评分（F1）无法跨队列安全部署，且从未在训练时处理。
2. **Reference 几何定义残差（约 2.5–2.8°）**：质心连线与医生手绘参考线存在系统性差异；GT Mask 几何本身即高于 Pred 的情形说明分割改进无法消除该残差。
3. **医生 Reference 单轴 GT 缺失**：无法回答“AI Reference 单轴是否接近医生”。
4. **覆盖率与安全门**：M3 的收益与风险都在极少数病例；缺少可预先定义、无泄漏、跨队列稳定的选岛安全规则。

### 8.2 值得继续的窄线

| 优先级 | 方向 | 理由 | 最小验证 |
|---|---|---|---|
| 1 | **ID6 场级假阳性判别/安全选岛（训练侧或预注册后处理）** | 严重失败机制明确且可复核；已有 F0/F1/F1.1 与 FP-HN1 协议基础 | 预注册单折（Fold 3）在线困难负样本机制 pilot；外部队列只在冻结后确认；预注册 STOP 判据 |
| 2 | **Reference 几何定义研究（质心连线 vs 医生手绘线）** | GT 几何地板证明定义残差存在；这是唯一不依赖分割的改进空间 | 先补医生 Card/Reference 单轴标注（低成本数据补录），再在 GT 上离线比较候选几何；不得用 External 反复调参 |
| 3 | **HET-Multicenter 安全选岛机制（离线、带强制人工复核）** | M3 已证明收益存在，但需要安全门 | 仅在 ID6 候选>1 且与原始最大分量不同时启用；ID1 置零病例强制拒绝；先报告 Ref/Full、>10°/>20°、ID1/ID6 Dice 与背景 FP |

### 8.3 明确不建议

- 不得重访 R1 / R2 / R3、简单 ID6 面积门控、ID1 heatmap / soft-centroid、side-head 迁移、ID6 单通道残差修正。
- 不得把 GT 几何、Oracle 或神谕扰动结果包装为预测端性能。
- 不得在没有独立监督来源的情况下把 Card/Reference 测量误差直接作为训练损失。
- 不得在未统一评价口径前扩展五折或使用 External 853 反复筛选参数。

---

## 9. 关键证据文件索引

| 主题 | 文件 |
|---|---|
| 正式定义与实现 | `src/cardiac_axis/masks.py`；`docs/project/02_GT_PROTOCOL.md` |
| 评价体系重构与基线 | `reports/card_axis_reference_full_angle_evaluation_rebuild_v1.md` |
| 几何候选筛选 B0/R1/R2/R3 | `reports/reference_axis_cpu_screen_v1.md`；`scripts/34_reference_axis_cpu_screen.py` |
| Reference 失败统计与可视化 | `reports/reference_axis_failure_case_audit_v1.md`；`reports/reference_failure_visual_audit_v1.md` |
| 迁移重评估与文献 | `reports/reference_axis_transfer_reassessment_literature_review_v1.md` |
| E3/HET-Merged 训练与评价 | `reports/e3_het_merged_training_report_v1.md` |
| R1-B/C 选择性监督 | `reports/r1_selective_supervision_report_v1.md`；`reports/r1b_reference_axis_category_audit.md` |
| ID6 定位/场级/门控/异常链 | `reports/early_thorax_ID6_localization_audit_v1.md`；`reports/early_thorax_ID6_F0_field_audit_v1.md`；`reports/early_thorax_ID6_F1_anomaly_detection_v1.md`；`reports/early_thorax_ID6_F1_1_cohort_shift_audit_v1.md`；`reports/early_thorax_ID6_G1_feasibility_v1.md` |
| 分量锚定可行性（N1） | `reports/card_axis_n1_component_anchor_preflight_v1.md` |
| CA-1 / M3 选岛 | `reports/cardiac_anchor_component_selection_pilot_v1.md`；`scripts/50_cardiac_anchor_component_selection.py` |
| M3 + Multi-scale + 医生对照 | `reports/het_m3_multiscale_vs_high_senior_v1.md`；`reports/het_m3_multiscale_report_audit_v1.md`；`reports/het_m3_multiscale_failure_analysis_v1.md`；`scripts/51_het_m3_multiscale_joint_eval.py` |
| M1 / M1.1 辅助头 | `experiments/M1_measurement_aware_dual_axis/report.md`；`experiments/M1_1_spatial_dual_axis/report.md` |
| JT-C SoftCentroid / ID1Heatmap | `reports/jtc_softcentroid_evaluation_v1.md`；`reports/jtc_id1heatmap_evaluation_v1.md` |
| Side Loss / Side Head | `reports/het_merged_sideloss_stageC3d_evaluation_v1.md`；`reports/het_merged_sidehead_transfer_S4b_evaluation_v1.md`；归档逐例 `local/het_merged_sideloss_sensitivity/C3d_case_level.csv`、`local/het_merged_sidehead_transfer/case_level.csv` |
| ID6 边界损失 / 残差头 | `reports/het_merged_id6_boundary_loss_fold0_pilot_v1.md`；`reports/het_merged_id6_residual_head_fold0_pilot_v1.md`；`reports/phase_7_5_1_tta_consistent_evaluation_v1.md` |
| HET-ID1-CENTROID（未评价） | `experiments/HET_ID1_CENTROID/trainer.py`；`local/het_id1_centroid_pilot/logs/fold0.log` |
| FP-HN1（仅 smoke） | `reports/early_thorax_ID6_FP_HN1_feasibility_v1.md`；`reports/early_thorax_ID6_FP_HN1_P0_protocol_v1.md`；`local/id6_fp_hn1_pilot/smoke/summary.json` |
| Ridge refinement（无正式报告） | `experiments/measurement_refinement/README.md`；`local/measurement_refinement_probe/summary.csv`；`local/measurement_refinement_probe/paired_bootstrap.json` |
| Measurement-aware 变形可行性 | `reports/card_axis_measurement_aware_mask_feasibility_v1.md`；`scripts/47_measurement_aware_mask_feasibility.py` |
| 双轴归因 | `reports/dual_axis_error_attribution_v1.md` |
| Card/Reference 差距归因 | `reports/card_reference_axis_gap_attribution_v1.md` |

---

**边界声明：** 本报告只做历史审计，不改变任何历史实验定义或结果；不把 GT Mask 几何、Oracle 或神谕扰动结果宣称为模型性能；不把 Full Angle 与单轴误差混入同一优劣排序；不因外部/前瞻结果回头选择模型或参数。报告中标记“未核实/不可读/未评价”的项目，均未以推测填补。
