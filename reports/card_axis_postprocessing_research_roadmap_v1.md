# Card Axis 后处理：历史去重、跨领域文献与新研究路线 v1

**日期：** 2026-12-14
**性质：** 只读研究与路线制定。未运行新实验、未训练、未推理；未修改 GT、预测、Fold、checkpoint、历史报告与脚本。本文件是唯一新增产物。
**前置基线文件：** `reports/het_merged_baseline_implementation_audit_v1.md`、`reports/het_m3_multiscale_failure_analysis_v1.md`、`reports/card_axis_historical_method_audit_v1.md`、`reports/card_axis_geometric_research_synthesis_v1.md`、`reports/card_axis_cross_domain_geometric_methods_literature_review_v1.md`

## 0. 本轮边界

本轮只做四件事：冻结 Card 基线（阶段 0 核对）、历史 Card 后处理实验去重（阶段 1）、跨领域文献检索与 DOI 核实（阶段 2）、新方法候选的数学正确性与下一轮实验路线设计（阶段 3–5）。未训练、未推理、未运行任何新算法、未读 GPU、未修改历史报告/GT/预测/Fold/checkpoint，未执行任何 Git 写操作。所有"是否运行过"的判断都来自实际报告与脚本，而非实验名称。

## 目录

1. 冻结基线（阶段 0）
2. 历史实验去重矩阵（阶段 1）
3. 历史实验的计分板与关键告知事项
4. 跨领域文献调研（阶段 2）
5. 新方法候选矩阵与数学审查（阶段 3–4）
6. 下一轮最小实验路线（阶段 5）
7. 决策与回答本轮的六个问题
8. 参考文献


EFERENCES@@
## 1. 冻结基线（阶段 0）

以下内容按 `het_merged_baseline_implementation_audit_v1.md` 冻结，后续任何 Card 方法只替换第 8 行"Card 估计"这一个环节，其余各行不得改动。

| # | 环节 | 冻结内容 | 依据 |
|---|---|---|---|
| 1 | 模型 | HET-Merged：B1 中孕预训练 `checkpoint_final`（SHA256 `6ef6e64089a8575a05625623a685c021709730b349e898e1d04a6e8ea01edeb6`）；B2 早孕五折 `checkpoint_best` | 基线审计 |
| 2 | 数据与 Fold | Dataset501；E0 原始五折；Internal 621 例 OOF；External 853 例（Multicenter 442、Prospective 411） | 基线审计 |
| 3 | 预测 Mask | `local/evaluation_merged/skeleton_mid_reevaluation/case_level.csv` 中的 `HET_pred_path`（A/B/C/D 同一份） | 联合失败分析 |
| 4 | 分量选择 M3-H2 | `scripts/50_cardiac_anchor_component_selection.py`：ID4/ID5 各取最大 8 连通分量作锚点（不删除碎片）；ID1/ID6 用训练折 GT 先验的高斯打分 `score(d/R, ρ/R)` 选分量；只改内存副本 | 基线审计 §3 |
| 5 | Reference Axis | M3 后 ID6→ID1 最大连通分量质心连线（ID6→ID1 方向在本轮不得改变） | 基线审计 |
| 6 | Full Angle | `acute_angle_between_lines(card, ref)`，周期 90° 无向 | `src/cardiac_axis/evaluate.py` |
| 7 | 评价口径 | GT 字段 `manual_card_axis` / `manual_ref_axis` / `manual_full_angle`；同一 UID 配对；Bootstrap 10000 次 seed=42，95% CI；Δ=前者−后者，负值更好 | 历史各报告一致 |
| 8 | **Card 估计（唯一可替换）** | 当前基线 A=Fixed Skeleton-mid，B=Multi-scale，D=C(M3+Fixed 换成 Multi-scale)，见 §3 | — |

**两个必须牢记的"量错了对象"约束：**

- 医生数据只有 Full Angle，**没有语义一致的 Card 单轴医生 GT**（`card_reference_axis_gap_attribution_v1.md` §"不计算、不推测医生 Card MAE"）。因此本轮及下一轮禁止构造"医生 Card MAE"。
- Card GT 是**无向直线**（θ≡θ+180°）。任何多方向融合都必须用双角表示（`src/cardiac_axis/angles.py::axial_weighted_mean`），普通角度平均在 0°/180° 附近会产生伪均值。

**后续研究边界（来自同一份冻结清单）：**

| 模块 | 是否冻结 |
|---|---|
| HET-Merged B1/B2 checkpoint、Dataset501、Fold | 冻结 |
| M3-H2 | 冻结（原则上） |
| Reference Axis（ID6→ID1 质心） | 冻结 |
| Full Angle 计算与评价病例/统计口径 | 冻结 |
| **Card 后处理** | **允许替换（唯一变量）** |

## 2. 历史实验去重矩阵（阶段 1）

**状态定义：** DONE=实验完成并有正式数值；IMPLEMENTED=代码存在但无正式运行证据；PARTIAL=只做部分/子集/诊断对照；STOP=已给出明确终止结论；PLANNED=只有设计；NOT FOUND=未找到实现或记录。
**"允许重做"** 一栏只回答"是否允许以同样定义再跑一遍换取不同结论"。**注意：以下多数研究的病例范围是 JT-C Fold 0 的 125 例（Ne115/Po10）或 Pred Mask，与当前 1474 例正式队列不可直接比较数字。**

### 2.1 几何估计器（一次性输出方向）

| 方法 | 实现位置 | 实验报告 | 是否真正运行 | 数据范围 | 结果 | 结论 | 是否允许重做 |
|---|---|---|---|---|---|---|---|
| OBB 单区域 / ID4、ID5 分别 OBB + 面积×长宽比加权 | `src/cardiac_axis/masks.py::card_axis_from_mask` | CA-1、`card_axis_geometry_v1.md`、全队列冻结 OBB | DONE | 125 GT；1474 Pred | Fold0 GT 3.34°；全队列 Pred MAE 2.99° | 历史最优基础估计器；Full 仍约 3.6° | 是（仅作基线，不再改进） |
| 面积加权（area only） | 同上融合项 | CA-1 | DONE | 125 GT | 劣于 area×aspect | 面积权重独占不足 | 否（已被更强权重替代） |
| 形状可靠性 / 长宽比加权、aspect 阈值 0.05 | 同上 | CA-1 敏感性、`card_axis_dual_geometry_mechanism_audit_v1.md` | DONE | 125 / 1474 | 与 OBB 几乎无差；两侧夹角才是 OBB 失败主因 | 调权重不是方向 | 否 |
| ID4/ID5 质心连线（及垂直方向） | `masks.py` 变体 | CA-1 | DONE | 125 GT | MAE 78.49°（荒谬） | 质心连线 ≠ Card 轴 | 否（STOP） |
| PCA / Trimmed PCA / Ellipse fitting | 历史 CA-1 脚本 | CA-1、`card_axis_geometry_v1.md` | DONE | 125 GT | PCA 3.60 / TrimPCA 3.75 / Ellipse 3.62 vs OBB 3.34 | 均不优于 OBB | 否（STOP） |
| Whole-heart morphology（Union OBB / Union PCA / Contour PCA / DT PCA） | 历史 WHM 脚本 | `card_axis_whole_heart_morphology_v1.md`（CA-4） | DONE | 125 GT | Union OBB 3.377（ns，r=0.804）；其余 28–55° | C 级终止，整体形态≠Card 轴 | 否（STOP） |
| Radon transform（固定 1° θ 网格 argmax） | `analyze_radon.py` | `card_axis_radon_transform_v1.md`（M01） | PARTIAL/DONE（argmax 版） | 125 GT | 联合方差 16.18°、峰值 22.06°；逐区域 3.027°（r≈0.999） | argmax 复现 OBB，独立信息≈0 | **仅允许"回归版"重做**（原论文监督回归从未实现，见 §3） |
| Reflection symmetry / Chamfer（含椭圆对照） | `scripts/45_card_axis_reflection_chamfer_p2.py` | P2 `card_axis_reflection_symmetry_p2_ellipse_control_v1.md` | PARTIAL（20 例、无 GT、未算 MAE） | 20 Pred | 多数与协方差椭圆轴高度一致；S08/S19 例外 | 二阶主导、非二阶完备；未做临床评价 | 允许（作为新方法的一部分，见 §5 C3） |
| Tensor voting（M06-A） | `m06a_tensor_voting.py` | `card_axis_M06_cross_domain_methods_v1.md` | DONE | 1474 Pred | MAE 3.722 vs OBB 2.993；r=0.997 | OBB 近邻，无独立增益 | 否（STOP） |
| AOF + Scale Axis Transform（M06-B） | 同上 | 同上 | DONE（实现失败） | Fold0 | 距离场脊线点状、无连续中轴 | 当前二维 Mask 不成立 | 否（STOP） |
| Dynamic-scale Ridge（M06-C）、SCF | 同上 | 同上 | DONE（信号不足） | Fold0 | coherence 不足，不输出方向 | 不成立 | 否（STOP） |
| Broken-shape Fourier c2 / 50-50 融合 | `card_axis_broken_shape_fourier*.py` | `card_axis_broken_shape_fourier(_validation)_v1.md`（M02） | DONE | 125 GT；496 Pred | c2 4.59 vs OBB 2.80；融合 2.885（ns）；**OBB>10° 的 11 例全改善** | 只能作尾部纠错，不能作整体估计器 | 允许（仅作条件融合，需先解决可识别性） |
| Component-resolved Fourier `c2_union=T4+T5+Ti` | `card_axis_component_resolved_fourier_v1.md` | 同上 | DONE（机制解释） | 125 | 恒等式残差 1e-12 | 机制解释，不是估计器 | 否 |
| 多组件边界二阶矩（M04 / Boundary PCA） | `analyze_multicomponent.py` | `card_axis_multicomponent_boundary_orientation_v1.md` | DONE | 125 GT | 3.458 vs 3.016（显著更差），r=0.982 | OBB 近邻 | 否（STOP） |
| 高阶弦投影（M05，N=1/2/Fu 弦） | 历史脚本 | `card_axis_higher_order_chord_projection_v1.md` | DONE | 125 GT | N=2 3.683、N=1 3.439 vs 3.016；N=1↔N=2 r=0.9994 | 与二阶同源 | 否（STOP） |
| GVD 等距轨迹（P1，含法线/全局 TLS） | 历史 GVD 脚本 | `card_axis_gvd_feasibility_v1.md` | DONE | 125 | 近中点切线 +0.245（ns）；全局 TLS +4.64（更差）；法线 82° | 稳定存在但不是估计器 | 否（STOP） |
| GVD 一致性作误差代理（P2） | 同上 | `card_axis_gvd_consistency_vs_error_v1.md` | DONE | 125 | 最佳 AUC 0.625 | 不可作质量代理 | 否（STOP） |
| ID4/ID5 共享边界（P0） | 同上 | `card_axis_shared_boundary_feasibility_v1.md` | DONE | 125 | 仅 2/125（1.6%），间距中位 9.39 px | 假设不成立 | 否（STOP） |
| BFA-0 边界相向切线 | `local/bfa0/scripts/bfa0.py` | `card_axis_bfa0_boundary_facing_feasibility_v1.md` | DONE | 1474 | BFA 2.82 / OBB 2.99 / Skeleton 2.67；前瞻反转 | 不如 Skeleton-mid | 否（STOP 作为主方法） |
| Local axial evidence aggregation（设计） | — | `card_axis_local_axial_evidence_aggregation_design_v1.md` | PLANNED | — | 方案 I 推荐最小原型 | 有设计但未运行 | 允许（仍未运行过） |
| Keypoint-free line parameter voting（设计） | — | `card_axis_keypoint_free_line_parameter_voting_feasibility_v1.md` | PLANNED | — | 需修改"局部方向必然决定目标直线"强假设；绝对 ρ 无合法 GT | 只是设计 | 允许（需重新设计为相对 ρ） |
| 特征适配 × 区域聚合（C/D 学习头） | `scripts/41_…py` | fold0 / multiseed / `card_axis_regional_fusion_controlled_5fold_v1.md` | DONE | 621 OOF | 五折 C 4.787 / D 5.680 / E 5.745 | 学习式区域融合远差于几何基线 | 否（STOP） |
| DRAF Fold0 最小原型 | `scripts/39_…py` | `card_axis_dual_region_axial_fusion_fold0_pilot_v1.md` | DONE | Fold0 | 最优学习头 11.39°，不如全局头 9.31° | 冻结特征无法读方向 | 否（STOP） |
| M1 / M1.1 角度监督辅助头 | 历史 M1 代码 | `card_axis_orthogonal_shapes_*`、失败分析 §`case_*` | DONE | 1474 / 621 | 辅助头塌缩；M1.1 Full 与所有基线无显著差异 | 不提供稳定临床收益 | 否（STOP） |
## 1. 冻结基线（阶段 0）

以下内容按 `het_merged_baseline_implementation_audit_v1.md` 冻结，后续任何 Card 方法只替换第 8 行"Card 估计"这一个环节，其余各行不得改动。

| # | 环节 | 冻结内容 | 依据 |
|---|---|---|---|
| 1 | 模型 | HET-Merged：B1 中孕预训练 `checkpoint_final`（SHA256 `6ef6e64089a8575a05625623a685c021709730b349e898e1d04a6e8ea01edeb6`）；B2 早孕五折 `checkpoint_best` | 基线审计 |
| 2 | 数据与 Fold | Dataset501；E0 原始五折；Internal 621 例 OOF；External 853 例（Multicenter 442、Prospective 411） | 基线审计 |
| 3 | 预测 Mask | `local/evaluation_merged/skeleton_mid_reevaluation/case_level.csv` 中的 `HET_pred_path`（A/B/C/D 同一份） | 联合失败分析 |
| 4 | 分量选择 M3-H2 | `scripts/50_cardiac_anchor_component_selection.py`：ID4/ID5 各取最大 8 连通分量作锚点（不删除碎片）；ID1/ID6 用训练折 GT 先验的高斯打分 `score(d/R, ρ/R)` 选分量；只改内存副本 | 基线审计 §3 |
| 5 | Reference Axis | M3 后 ID6→ID1 最大连通分量质心连线（ID6→ID1 方向在本轮不得改变） | 基线审计 |
| 6 | Full Angle | `acute_angle_between_lines(card, ref)`，周期 90° 无向 | `src/cardiac_axis/evaluate.py` |
| 7 | 评价口径 | GT 字段 `manual_card_axis` / `manual_ref_axis` / `manual_full_angle`；同一 UID 配对；Bootstrap 10000 次 seed=42，95% CI；Δ=前者−后者，负值更好 | 历史各报告一致 |
| 8 | **Card 估计（唯一可替换）** | 当前基线 A=Fixed Skeleton-mid，B=Multi-scale，D=C(M3+Fixed 换成 Multi-scale)，见 §3 | — |

**两个必须牢记的"量错了对象"约束：**

- 医生数据只有 Full Angle，**没有语义一致的 Card 单轴医生 GT**（`card_reference_axis_gap_attribution_v1.md` §"不计算、不推测医生 Card MAE"）。因此本轮及下一轮禁止构造"医生 Card MAE"。
- Card GT 是**无向直线**（θ≡θ+180°）。任何多方向融合都必须用双角表示（`src/cardiac_axis/angles.py::axial_weighted_mean`），普通角度平均在 0°/180° 附近会产生伪均值。

**后续研究边界（来自同一份冻结清单）：**

| 模块 | 是否冻结 |
|---|---|
| HET-Merged B1/B2 checkpoint、Dataset501、Fold | 冻结 |
| M3-H2 | 冻结（原则上） |
| Reference Axis（ID6→ID1 质心） | 冻结 |
| Full Angle 计算与评价病例/统计口径 | 冻结 |
| **Card 后处理** | **允许替换（唯一变量）** |

## 2. 历史实验去重矩阵（阶段 1）

**状态定义：** DONE=实验完成并有正式数值；IMPLEMENTED=代码存在但无正式运行证据；PARTIAL=只做部分/子集/诊断对照；STOP=已给出明确终止结论；PLANNED=只有设计；NOT FOUND=未找到实现或记录。
**"允许重做"** 一栏只回答"是否允许以同样定义再跑一遍换取不同结论"。**注意：以下多数研究的病例范围是 JT-C Fold 0 的 125 例（Ne115/Po10）或 Pred Mask，与当前 1474 例正式队列不可直接比较数字。**

### 2.1 几何估计器（一次性输出方向）

| 方法 | 实现位置 | 实验报告 | 是否真正运行 | 数据范围 | 结果 | 结论 | 是否允许重做 |
|---|---|---|---|---|---|---|---|
| OBB 单区域 / ID4、ID5 分别 OBB + 面积×长宽比加权 | `src/cardiac_axis/masks.py::card_axis_from_mask` | CA-1、`card_axis_geometry_v1.md`、全队列冻结 OBB | DONE | 125 GT；1474 Pred | Fold0 GT 3.34°；全队列 Pred MAE 2.99° | 历史最优基础估计器；Full 仍约 3.6° | 是（仅作基线，不再改进） |
| 面积加权（area only） | 同上融合项 | CA-1 | DONE | 125 GT | 劣于 area×aspect | 面积权重独占不足 | 否（已被更强权重替代） |
| 形状可靠性 / 长宽比加权、aspect 阈值 0.05 | 同上 | CA-1 敏感性、`card_axis_dual_geometry_mechanism_audit_v1.md` | DONE | 125 / 1474 | 与 OBB 几乎无差；两侧夹角才是 OBB 失败主因 | 调权重不是方向 | 否 |
| ID4/ID5 质心连线（及垂直方向） | `masks.py` 变体 | CA-1 | DONE | 125 GT | MAE 78.49°（荒谬） | 质心连线 ≠ Card 轴 | 否（STOP） |
| PCA / Trimmed PCA / Ellipse fitting | 历史 CA-1 脚本 | CA-1、`card_axis_geometry_v1.md` | DONE | 125 GT | PCA 3.60 / TrimPCA 3.75 / Ellipse 3.62 vs OBB 3.34 | 均不优于 OBB | 否（STOP） |
| Whole-heart morphology（Union OBB / Union PCA / Contour PCA / DT PCA） | 历史 WHM 脚本 | `card_axis_whole_heart_morphology_v1.md`（CA-4） | DONE | 125 GT | Union OBB 3.377（ns，r=0.804）；其余 28–55° | C 级终止，整体形态≠Card 轴 | 否（STOP） |
| Radon transform（固定 1° θ 网格 argmax） | `analyze_radon.py` | `card_axis_radon_transform_v1.md`（M01） | PARTIAL/DONE（argmax 版） | 125 GT | 联合方差 16.18°、峰值 22.06°；逐区域 3.027°（r≈0.999） | argmax 复现 OBB，独立信息≈0 | **仅允许"回归版"重做**（原论文监督回归从未实现，见 §3） |
| Reflection symmetry / Chamfer（含椭圆对照） | `scripts/45_card_axis_reflection_chamfer_p2.py` | P2 `card_axis_reflection_symmetry_p2_ellipse_control_v1.md` | PARTIAL（20 例、无 GT、未算 MAE） | 20 Pred | 多数与协方差椭圆轴高度一致；S08/S19 例外 | 二阶主导、非二阶完备；未做临床评价 | 允许（作为新方法的一部分，见 §5 C3） |
| Tensor voting（M06-A） | `m06a_tensor_voting.py` | `card_axis_M06_cross_domain_methods_v1.md` | DONE | 1474 Pred | MAE 3.722 vs OBB 2.993；r=0.997 | OBB 近邻，无独立增益 | 否（STOP） |
| AOF + Scale Axis Transform（M06-B） | 同上 | 同上 | DONE（实现失败） | Fold0 | 距离场脊线点状、无连续中轴 | 当前二维 Mask 不成立 | 否（STOP） |
| Dynamic-scale Ridge（M06-C）、SCF | 同上 | 同上 | DONE（信号不足） | Fold0 | coherence 不足，不输出方向 | 不成立 | 否（STOP） |
| Broken-shape Fourier c2 / 50-50 融合 | `card_axis_broken_shape_fourier*.py` | `card_axis_broken_shape_fourier(_validation)_v1.md`（M02） | DONE | 125 GT；496 Pred | c2 4.59 vs OBB 2.80；融合 2.885（ns）；**OBB>10° 的 11 例全改善** | 只能作尾部纠错，不能作整体估计器 | 允许（仅作条件融合，需先解决可识别性） |
| Component-resolved Fourier `c2_union=T4+T5+Ti` | `card_axis_component_resolved_fourier_v1.md` | 同上 | DONE（机制解释） | 125 | 恒等式残差 1e-12 | 机制解释，不是估计器 | 否 |
| 多组件边界二阶矩（M04 / Boundary PCA） | `analyze_multicomponent.py` | `card_axis_multicomponent_boundary_orientation_v1.md` | DONE | 125 GT | 3.458 vs 3.016（显著更差），r=0.982 | OBB 近邻 | 否（STOP） |
| 高阶弦投影（M05，N=1/2/Fu 弦） | 历史脚本 | `card_axis_higher_order_chord_projection_v1.md` | DONE | 125 GT | N=2 3.683、N=1 3.439 vs 3.016；N=1↔N=2 r=0.9994 | 与二阶同源 | 否（STOP） |
| GVD 等距轨迹（P1，含法线/全局 TLS） | 历史 GVD 脚本 | `card_axis_gvd_feasibility_v1.md` | DONE | 125 | 近中点切线 +0.245（ns）；全局 TLS +4.64（更差）；法线 82° | 稳定存在但不是估计器 | 否（STOP） |
| GVD 一致性作误差代理（P2） | 同上 | `card_axis_gvd_consistency_vs_error_v1.md` | DONE | 125 | 最佳 AUC 0.625 | 不可作质量代理 | 否（STOP） |
| ID4/ID5 共享边界（P0） | 同上 | `card_axis_shared_boundary_feasibility_v1.md` | DONE | 125 | 仅 2/125（1.6%），间距中位 9.39 px | 假设不成立 | 否（STOP） |
| BFA-0 边界相向切线 | `local/bfa0/scripts/bfa0.py` | `card_axis_bfa0_boundary_facing_feasibility_v1.md` | DONE | 1474 | BFA 2.82 / OBB 2.99 / Skeleton 2.67；前瞻反转 | 不如 Skeleton-mid | 否（STOP 作为主方法） |
| Local axial evidence aggregation（设计） | — | `card_axis_local_axial_evidence_aggregation_design_v1.md` | PLANNED | — | 方案 I 推荐最小原型 | 有设计但未运行 | 允许（仍未运行过） |
| Keypoint-free line parameter voting（设计） | — | `card_axis_keypoint_free_line_parameter_voting_feasibility_v1.md` | PLANNED | — | 需修改"局部方向必然决定目标直线"强假设；绝对 ρ 无合法 GT | 只是设计 | 允许（需重新设计为相对 ρ） |
| 特征适配 × 区域聚合（C/D 学习头） | `scripts/41_…py` | fold0 / multiseed / `card_axis_regional_fusion_controlled_5fold_v1.md` | DONE | 621 OOF | 五折 C 4.787 / D 5.680 / E 5.745 | 学习式区域融合远差于几何基线 | 否（STOP） |
| DRAF Fold0 最小原型 | `scripts/39_…py` | `card_axis_dual_region_axial_fusion_fold0_pilot_v1.md` | DONE | Fold0 | 最优学习头 11.39°，不如全局头 9.31° | 冻结特征无法读方向 | 否（STOP） |
| M1 / M1.1 角度监督辅助头 | 历史 M1 代码 | `card_axis_orthogonal_shapes_*`、失败分析 §`case_*` | DONE | 1474 / 621 | 辅助头塌缩；M1.1 Full 与所有基线无显著差异 | 不提供稳定临床收益 | 否（STOP） |
| Orientation-lifted geodesic（OLG-0） | `scripts/38_…py` | `card_axis_orientation_lifted_geodesic_feasibility_v1.md` | PARTIAL（20 例，未算 MAE） | 20 | 只是固定尺度切片上的二维走廊路径，方向贴近 Skeleton-mid | 科学机制不成立，不进 OLG-1 | 否（STOP） |
### 2.2 骨架 / 路径 / 方向恢复类

| 方法 | 实现位置 | 实验报告 | 是否真正运行 | 数据范围 | 结果 | 结论 | 是否允许重做 |
|---|---|---|---|---|---|---|---|
| Fixed Skeleton-mid（r=18.78, 5 轮修剪, BFS 最长路径, 两端 20%, TLS） | `local/phase10/card_axis_latent_corridor/analyze_corridor.py` | `card_axis_latent_corridor_feasibility_v1.md`、`..._validation_v1.md`、Phase 11/12 | DONE | 1474 | 独立回顾性 Fold 1–4：2.317 vs OBB 2.795（−0.478 [−0.704,−0.271]）；多中心 −0.360 [−0.584,−0.143]；57° 级碎片失败存在 | 局部纠错，非独立测量源 | 否（冻结基线 A） |
| 自适应走廊半径 S2-1 | `scripts/36_card_axis_adaptive_radius.py` | `card_axis_adaptive_radius_v1.md` | DONE | 611 配对 | 相对固定半径 Full +0.017 [−0.046,+0.083]，Card +0.090 显著更差；输出率 98.39% | 阴性，停止半径比例搜索 | 否（STOP） |
| Multi-scale persistence（6 级半径 4.695–28.17、2 px 匹配、≥50% 双向覆盖、≥3 级连续轨迹、二倍角加权） | `scripts/37_card_axis_multiscale_persistence.py` | `card_axis_multiscale_persistence_v1.md` | DONE | 1474 | 外部 Δ Full −0.018（ns）；M3 后 −0.012（ns）；Card −0.029 | 基本无害、基本无用 | 否（冻结基线 B） |
| λ-MST（局部方向聚合） | `scripts/card_axis_lambda_mst_b1*.py` | B1-0/B1-1/B1 Card 三份报告 | DONE | 125 Pred（Fold0） | 2.513 vs TLS 2.452，Δ +0.061（ns），与 TLS 高度重合 | 同一路径内无独立增益 | 否（STOP） |
| Skeleton 图重建（P1） | `scripts/card_axis_skeleton_graph_reconstruction_p1.py` | `card_axis_skeleton_graph_reconstruction_p1_v1.md` | DONE（结构审计，未算 MAE） | 125 | 52/未覆盖边中 50 条含 degree-1 端点；BFS 常舍弃短端部 | 提供"末端不可信"的结构证据 | 否（已用于设计与分析） |
| 路径段 / 路径候选 / 路径选择 A1（P2-A0/A1a/A1b/A1） | `scripts/card_axis_skeleton_path_*.py` | 4 份 p2a* 报告 | PARTIAL | 合成 / 125 | A1 结论："候选生成可运行，但冻结评分不具备选择更合理长路径的区分能力" | 评分不可用 | 允许（需新评分原则，见 §5） |
| 中孕形态先验 / CSAP-M0 | — | `card_axis_csap_m0_predictability_v1.md` | DONE（可预测性） | 中孕 | 记录先验可预测性 | 属于先验研究，不是 Card 估计器 | 视后续设计 |

### 2.3 训练 / 学习类

| 方法 | 实现位置 | 实验报告 | 是否真正运行 | 数据范围 | 结果 | 结论 | 是否允许重做 |
|---|---|---|---|---|---|---|---|
| Feature adaptation × regional aggregation（C/D） | `scripts/41_…py`、`scripts/43_…py` | `card_axis_regional_fusion_controlled_5fold_v1.md` | DONE | 621 OOF | C 4.787 / D 5.680 / E 5.745 | 远差于几何基线 | 否（STOP） |
| DRAF Fold0 最小原型 | `scripts/39_…py` | fold0 pilot | DONE | Fold0 125 | 11.39° | 冻结特征无方向可读性 | 否（STOP） |
| M1 / M1.1 辅助角度头 | 历史 M1 代码 | 失败分析 + M1 报告 | DONE | 1474 / 621 | 塌缩；M1.1 无差异 | 无稳定收益 | 否（STOP） |
| Measurement-aware mask 可行性（探针） | `scripts/47_measurement_aware_mask_feasibility.py` | `card_axis_measurement_aware_mask_feasibility_v1.md` | DONE（可行性） | 621 | 单探针 Card −0.17~−0.25°、Full −0.125~−0.167°；单区域神谕不能超医生共识 | 值得但收益小 | 允许（作为另一路线，非本轮 Card 后处理） |

### 2.4 其他历史线索

| 方法 / 文档 | 性质 | 与本轮关系 |
|---|---|---|
| `card_axis_oracle_v1.md` | Oracle 上限实验 | 提示 Card 误差中有一块与估计器无关 |
| `card_axis_full_angle_positive_failure_analysis_v1.md` | Full 阳性/阴性失败分析 | 说明 Full 掩盖单轴错误 |
| `card_axis_image_information_feasibility_v1.md`、`card_axis_id9_*`、`card_axis_lip_signature_literature_review_v1.md`、`card_axis_concavity_decomposition_literature_review_v1.md` | 文献/可行性 | C 级储备，不与本轮候选重复 |
| `card_axis_cross_domain_geometry_transfer_audit_v1.md` | P1–P4 迁移审计 | P3（反射轴 Hough/RANSAC）判定为"若只做切线平均则重复 BFA-0；若做垂直平分线投票则有数学差异" |
| `card_axis_research_opportunity_synthesis_v1.md` | 三方向排序 | 最高优先为"无关键点的直线参数投票"（PLANNED，未运行） |

### 2.5 必须区分的四类"方法"与它们的现状

1. **固定 Mask 几何估计器**（OBB、PCA、Ellipse、Union、GVD、Radon、Tensor Voting、Fourier、M04、M05）：全部 DONE 或 STOP，除 Radon 回归版外无新空间。
2. **Skeleton 路径类**（Skeleton-mid、Multi-scale、λ-MST、自适应半径、A1 路径选择）：两条已冻结为基线 A/B，其余 STOP 或"评分不可用"。
3. **学习式方向头**（M1/M1.1、DRAF、41/43、OLG）：DONE，均显著劣于几何基线；不属于"后处理"。
4. **仅设计未运行**（Local axial evidence aggregation、Keypoint-free line parameter voting、CSAP-M1）：允许，但必须先解决"局部方向 → 直线参数"的可识别性，且绝对 ρ 无合法 GT。

**历史搜索空间的结论：** 固定 Mask 几何估计器已密集覆盖；Skeleton 路径类只剩"路径/方向如何选"这一原则问题（A1 证明现有评分不可用）；学习式头在冻结特征上读不出方向。真正未运行且机制不同的空间只有两处：**(i) 局部方向 → axial 鲁棒聚合**（"鲁棒聚合器"从未被单独命名并评价，C1）；**(ii) 中轴宽度极小点**（直接替代 18.78 px 走廊，C2）。路径选择原则（A1）需新评分才可重做；反射对称性（C3）只有诊断对照、从无 Card 评价，但已有间接证据提示其对称假设不稳。

## 3. 历史实验的计分板与关键告知事项

### 3.1 计分板（只列可比性最好、可直接引用的数字）

| 场景 | n | 模型 / Mask | 方法 | Card MAE | Full MAE | 来源 |
|---|---|---|---|---|---|---|
| 125 GT | 125 | Gold ID4/ID5 | OBB | 3.34 →（GT ID4+ID5 替换后）3.016 | 3.58 → 3.414 | CA-1 / CA-2 |
| 496 OOF | 496 | E0 Pred | OBB | 2.795 | — | M02-V |
| 496 OOF | 496 | E0 Pred | Fourier c2 / 50-50 | 4.587 / 2.885 | — | M02-V |
| 1474 Pred | 1474 | E0 Pred | OBB / Tensor Voting / BFA-0 / Skeleton-mid | 2.993 / 3.722 / 2.82 / 2.67 | — | M06-A、BFA-0、Phase 11 |
| External 853 | 852 配对 | HET-Merged | **A / B / C / D** | A 2.532 / B 2.476 / C 2.532 / D 2.476 | A 3.335 / B 3.304 / C 3.204 / D **3.173** | 联合失败分析 |
| External 853 | 852 配对 | High 医生（三位 Full 平均） | — | 不可构造 | 2.898 | 同上 |

### 3.2 当前 D 组（HET-Merged + M3-H2 + Multi-scale）冻结数值

| 指标（D 组，各来源自身有效分母） | External 853 | Multicenter 442 | Prospective 411 |
|---|---|---|---|
| Card n / MAE | 852 / 2.476 | — | — |
| Reference n / MAE | 853 / 2.634 | — | — |
| Full n / MAE / MedAE / P95 | 852 / 3.173 / 2.766 / 7.311 | 3.229 | 3.113 |
| Full >10° / >20° | 0.82% / 0.23% | — | — |
| Ne / Po Full MAE | — | Ne 3.212 / Po 4.295 | Ne 2.983 / Po 7.842 |
| D − High（Full） | +0.286 [0.057, 0.531] | Multicenter Ne +0.314 [0.014, 0.628] | Prospective Ne +0.235 [−0.048, 0.520] |
| 配对增量（Full） | B−A −0.013（ns）；C−A −0.131；D−C −0.012（ns）；D−A −0.144 | A→D −0.291 [−0.629,−0.032] | A→D +0.015 [−0.059,+0.104]（ns） |

### 3.3 必须告知的六条"历史边界"

1. **Radon 的失败不代表 Radon 无效。** 历史 M01 只实现了固定 1° θ 网格上的 `argmax`，与原论文的监督回归不是同一方法；"Radon 联合方差 16°"只能说明 argmax 版复现了 OBB。
2. **CA-1/CA-2/P0–P2/M02/M04/M05 的主样本是 Fold 0 的 125 例 GT 或 Pred，不是 1474 例正式队列。** 它们不能当成当前 External 853 的结果。唯一全队列评价过的方法是 OBB、Skeleton-mid、Multi-scale、Tensor Voting、BFA-0、M06-A 以及 M3 后的 A–D 组。
3. **"换更好的估计器"路线已被 CA-1/CA-2 限幅在约 0.33°（GT 替换分割的增益）；"整体形态"路线已被 CA-4 终止；"区域间空间关系"已被 P0/P1/P2 否证。** 任何新方法必须能解释为什么它不落在这三条否证里。
4. **Skeleton-mid 不是独立测量源**（与 OBB 轴差中位约 1.3°、误差相关 0.494）。它的价值来自"局部纠错"，Multi-scale 也只是在 Skeleton-mid 路径上加边缘扰动（D−C 不显著）。
5. **A1 的核心负面结论是"冻结评分不具备选择更合理长路径的区分能力"**，不是"路径候选不存在"。任何新路径方法必须给出**新的选择原则**，否则等于换名重跑 A1。
6. **医生侧只有 Full Angle。** 本轮及下一轮不能构造医生 Card MAE；D−High 的 0.286° 只能按 Full Angle 解读，不能拆成 Card/Reference 分量。

## 4. 跨领域文献调研（阶段 2）

### 4.1 检索方法与覆盖面

以 Crossref 元数据核实每篇文献的标题、年份与 DOI（不凭记忆引用）。检索覆盖五个领域：(A) 医学图像与解剖形态方向、(B) 形状方向估计、(C) 图与路径优化、(D) 数学形态学、(E) 鲁棒统计与信号处理。**筛选标准**：只保留能改变"**如何在 180° 周期的无向直线空间里，从 ID4/ID5 预测 Mask 得到一条稳定直线**"的机制；排除仅讲解算法工程实现、或与本任务输入对象不匹配的论文。共保留 **14 篇**，每篇标注"原始任务 → 本项目改写 → 是否直接可用 / 丢失性质"。

### 4.2 文献清单与迁移分析

**F1. Sinkovskaya et al., 2015 — Fetal cardiac axis and congenital heart defects in early gestation. *Am J Obstet Gynecol*.** DOI [R1]
- 原始任务：早孕心脏轴与先心病关联的临床定义；测的是"四腔心视图中心脏长轴相对胸腔/胸壁的夹角"。
- 迁移：本项目 `manual_card_axis` 是该临床量的 Mask 几何代理。该文**没有**给出从 Mask 提取 Card 轴的算法，但它给出了 Card 轴的**解剖语义**（心脏长轴，而非心室/心房的局部姿态）。
- 结论：不能直接当算法；价值在于提醒"Card 轴是心脏整体长轴，ID4/ID5 只是其两端锚点"——这正是 CA-1/CA-4 约 3° 地板的可能机制来源（机制解释级别，未证实）。

**F2. Rosin, 2000 / Žunić 等形状方向族（rectangularity / squareness / squareness orientation）.** DOI 例：Rosin, *Measuring shape rectangularities* [R2]、Žunić 等 *Measuring Squareness and Orientation of Shapes* [R3]
- 原始任务：对任意二值形状估计"广义方度"和各向同性形状的主方向。
- 迁移：对 ID4/ID5 单独形状算方向（与 CA-1 的 OBB/PCA 同类）。数学上是**基于凸包/距离的矩形近似**。
- 结论：与 OBB 同源；**不可作为新方法**（CA-1 已覆盖）。列为"已否证"。

**F3.（概念性，不作引用编号）** 用鲁棒核加权替代二阶矩以抵抗离群轮廓点的思想（常见于形状方向的 M-estimator 文献；本轮 Crossref 未检索到可核实的原始条目，因此**不作为正式引用**，避免凭记忆引用）。该思想只作为 C1 鲁棒聚合的旁证，数学依据统一归于已核实的 Huber [R12] 与 axial 统计 [R15]。

**F4. Bigün & Granlund, 1987；Bigün, Granlund & Wiklund, 1991 — Optimal orientation detection / 线性对称. DOI [R4][R5]**
- 原始任务：局部图像/纹理的方向检测；用结构张量与复数矩在局部窗口估计主方向。
- 迁移：如果把"局部方向场"从 ID4/ID5 的**边界像素**或**距离场**中估计出来，再在 **180° 周期空间**聚合，可构成与 TLS 不同的估计器（TLS 只取全部点的联合协方差，失去局部结构）。
- 结论：机制**可迁移**，但需要数学改造（结构张量在二值 Mask 中要换成"边界法向/切线直方图"或"距离场梯度方向"）；改造会丢失"灰度纹理方向"的原始意义，只保留"局部方向一致性"。

**F5. Knutsson, 1989 — Representing local structure using tensors.** 原论文 IEEE 1989 会议（Crossref 只提供后续版本 [R6]）。
- 原始任务：把局部结构编码成二阶正定张量。
- 迁移：可用于"局部方向场 → 全局方向"的二次型聚合（与 M06-A Tensor Voting 的**线性**张量投票不同；这里是把局部结构张量做**轴向平均**）。但 M06-A 已证明切线张量投票与 OBB 相关 0.997，**若只换张量聚合方式仍是 OBB 近邻**。
- 结论：仅在"局部结构来源不是边界切线"时才有意义（例如 ID4/ID5 内部距离场）。

**F6. Hastie & Stuetzle, 1989 — Principal curves. DOI [R7]**
- 原始任务：对点云拟合一条非线性一维曲线（局部均值 + 投影交替）。
- 迁移：对 Skeleton-mid 的骨架路径做**主曲线平滑**，减少末端折钩和碎片对 TLS 的影响；或者把 ID4∪ID5 的点云用 principal curve 拟合，取中段切线。
- 极限：主曲线的方向**没有唯一性**（M06-C 与 Skeleton-mid 已暴露）；principal curve 仍是"均值-投影"，对两个分离团块会退化成连接线（CA-1 质心连线 78° 已否证）。
- 结论：仅在**单个区域的内部点云**上可用；对 ID4∪ID5 不可用。

**F7. Siddiqi & Pizer, 2008 — Medial Representations（中轴连续表示专著）[R9]；中轴变换的原始概念来自 Blum（1967，Crossref 无可核实 DOI，故不建条目）**
- 原始任务：Medial Axis Transform 作为形状的连续骨架，具有逆变换可重建性；M-rep 用中轴+径向函数表示。
- 迁移：Skeleton-mid 的骨架已经接近离散中轴；真正可迁移的是**中轴上的"径向函数/宽度"**——在两心之间，中轴宽度会从两侧各心逐渐收窄到"缝隙最窄处"，缝隙最窄处的法线方向与 Card 轴垂直（P1 的 GVD 法线 82° 已否证这个方向不能直接用；但**中轴宽度最小点的切向**才是 Card 方向）。
- 结论：可作为 C2（中轴 + 宽度最小点）的数学来源，但必须证明它**不是 GVD 的重新包装**（GVD 是两区域等距，中轴是单区域距离场骨架）。

**F8. Fischer & Bolles, 1981 — RANSAC. DOI [R10]**
- 原始任务：从含离群点的数据中拟合模型参数。
- 迁移：把 ID4/ID5 边界点两两连线视为"Card 候选假设"，用 RANSAC 找内点最多的候选方向。
- 极限：RANSAC 拟合的"模型"若仍是直线最小二乘，数学上就是 TLS + 离群点剔除 → **不是新方法**；只有在"候选假设生成规则"本身改变时才成立（例如每个点对连线垂直于局部切线，即 P3 反射轴投票，`card_axis_cross_domain_geometry_transfer_audit_v1.md` 已判定为"数学上不同但输入条件存疑"）。
- 结论：单独 RANSAC 不算新；作为 C3 的**聚合器**可以，但必须与 C3 的假设生成共同表述。

**F9. Rousseeuw, 1984 — Least Median of Squares. DOI [R11]**
- 原始任务：鲁棒回归，以**中位数**代替均值目标，具有 50% 崩溃点。
- 迁移：对 ID4/ID5 的全部点做 **LMedS 直线拟合**，或对局部方向集合做**轴向中位数**。
- 极限：LMedS 是 TLS 的鲁棒替代，但**仍假设单一线性对象**；若两个心腔方向冲突（OBB 失败的主因，见 `card_axis_dual_geometry_mechanism_audit_v1.md` 两侧夹角），单一 LMedS 方向会取"中间值"而非"正确值"。
- 结论：**单独 LMedS 仍属于 TLS 族**，不推荐作为独立候选；但与局部方向结合可作为聚合器（C1 的鲁棒聚合）。

**F10. Huber, 1964 — Robust estimation of a location parameter. DOI [R12]**
- 原始任务：用 ψ 函数抑制离群观测对位置估计的影响。
- 迁移：Huber M-estimator 用于**轴向核密度/平均**的迭代重加权（双角表示下的加权平均）。C1 用 Huber 而不是普通均值。
- 结论：**可迁移**，需与双角表示一起改写（普通 Huber 是 0–360° 有向均值，axial 要改成 0–180° 二倍角加权）。

**F11. Deans, 1983 — Radon transform.** Crossref 只提供后继版本 [R13]；**M01 已实现 argmax 版**。
- 结论：argmax 版已 DONE，**不可重复**；文献中的监督方向回归（把投影分布送入可学习回归器）**从未在本项目运行**，属于唯一允许的 Radon 重做方式；但需要训练数据与方向标签，会打破本轮"只做后处理"的边界，故本轮不推荐。

**F12. Loy & Zelinsky, 2003 — Fast radial symmetry transform. DOI [R13b] / 2002 版本 [R13c]**
- 原始任务：检测"每个像素向其径向对齐的方向累积投票"的兴趣点/中心。
- 迁移：对两个心腔区域，寻找"两侧边界朝向互相汇聚"的径向中心线——这本质上与 C3 反射轴同构（两者的数学对象都是"两侧界面的等距轴"）。
- 极限：原始方法以**点中心**为目标，Card 轴是**直线**，需改为"参数化直线"或"径向对称中心 + 切线"。与 BFA-0 的"接触点切线平均"区别在于：RST 是**全局径向累积**，BFA-0 是**局部接触点**。
- 结论：C3 的旁证文献；不建议单独实现，因为 BFA-0 已否证"接触点"路径。

**F13. Ballard, 1981 — Generalized Hough Transform. DOI [R14]**
- 原始任务：任意形状的参数空间投票。
- 迁移：对 ID4/ID5 的边界像素投票给直线 `(θ,ρ)`。
- 极限：ρ 无合法 GT（`card_axis_keypoint_free_line_parameter_voting_feasibility_v1.md`）；若只投 θ，等价于方向直方图（C1）；若投 (θ,ρ)，则需要"相对参考线"的弱监督。
- 结论：**仅作为 C1 的参数空间表述**，不作为独立候选。

**F14. Mardia & Jupp, 2000；Fisher, 1993 — Directional statistics (axial data).** DOI [R15][R16]
- 原始任务：圆柱/轴向数据的统计推断；axial data 是 θ 与 θ+180° 可识别的情形。
- 迁移：本项目所有 Card 方向都是 **axial**；C1 必须用 double-angle 表示（历史 `src/cardiac_axis/angles.py::axial_weighted_mean` 已是该形式）。KDE-mode 必须施加 **axial** 核（von Mises–Fisher 在 axial 上是 von Mises(2θ)）。
- 结论：**这是所有候选的数学基座**，不是候选本身；但它给出"检验方向多峰性"的合法工具，可用于判断"无向直线在退化情况下是否不唯一"。

### 4.3 文献层面的总体判断

| 领域 | 能提供的真正新机制 | 已被历史覆盖或否证的内容 |
|---|---|---|
| A 医学/解剖 | Card 轴的临床语义（心脏整体长轴） | 没有可用的 Mask→轴算法 |
| B 形状方向 | 局部方向场 + axial 统计 | OBB/PCA/Ellipse 已否证 |
| C 图与路径 | 中轴宽度/连续骨架作为路径族 | BFS 最长路径已试，A1 评分已否证 |
| D 形态学 | 中轴 + 径向函数（连续表示） | GVD 已否证、M06-B AOF 已不成立 |
| E 鲁棒统计 | **axial KDE-mode / M-estimator / LMedS 聚合** | TLS 已试；但**鲁棒聚合器从未单独命名并评价过** |

**对本项目最有信息量的文献发现：** 几乎所有"新方法"最终都会回到两个数学对象之一——**(i) 局部方向场在 180° 空间的鲁棒聚合；(ii) 两侧界面之间的轴对称结构**。因此，真正有价值的新候选必须在这两个对象上给出**历史未做的具体数学操作**，而不是换一个名词。§5 据此只保留 3 个候选。

## 5. 新方法候选矩阵与数学审查（阶段 3–4）

### 5.1 候选矩阵

| 方法 | 原始领域 | 与历史方法的区别 | 数学依据 | 参数数量 | 分辨率依赖 | 主要风险 | 推荐级别 |
|---|---|---|---|---|---|---|---|
| **C1 Axial-KDE 方向场聚合** | 方向统计 / 局部方向场 | TLS 只取"全部点的联合协方差"，丢失局部结构；C1 先取**局部方向场**，再在 axial 空间做 **KDE/鲁棒模式** | Bigün–Granlund 线性对称 [R4][R5]；Mardia–Jupp axial 统计 [R15]；Huber [R12] | 1 个无量纲带宽 + 1 个鲁棒核常数 | 否（带宽以局部末端到末端长度的中位数**自我归一化**，不用像素） | 局部方向来源若仍是边界切线 → 退化为 M06-A（已 DONE，r=0.997）；若取距离场梯度 → 新输入但需证明不是 OBB 的同源改写 | CONDITIONAL GO |
| **C2 中轴–宽度极小点（MAT-width minimum）** | 数学形态学 | Skeleton-mid 用固定 18.78 px 走廊截取中段，**人类参数**；C2 用**单区域距离场的局部宽度极小值**定义"两心之间的最窄点"，方向取该点处中轴切线 | Medial Representation [R9]；principal curve 的局限说明只在单区域点云成立 | 0 个像素参数（只有"极小值检测"的微分步长，自动按中轴弧长归一） | 弱依赖（用弧长归一化宽度） | 若宽度极小点落在碎片/末端 → 与 Skeleton-mid 同样的 57° 碎片失败；需先用 Skeleton-mid 已有的 5 轮修剪 | CONDITIONAL GO |
| **C3 反射轴投票（垂直平分线 + RANSAC/axial 中位数聚合）** | 反射对称 / 广义 Hough | BFA-0 只用"接触点"（P0 已否证接触点存在）；C3 使用两侧边界的**所有点对的垂直平分线**投票到 `(θ,ρ)`，在 axial 空间聚合 | Ballard GHT [R14]；Fischler–Bolles RANSAC [R10]；Loy–Zelinsky RST [R13b] 提供对称中心的可比机制；P2-1B 诊断对照说明"反射轴多数病例等于协方差椭圆轴" | 2 个（内点阈值 + 最少投票） | 是（阈值以点对距离中位数归一） | `ρ` 无合法 GT；分布可能多峰；对 ID4/ID5 形状不对称的病例（S08/S19 类）会退化 | NO-GO（作为主方法）/ 可作 C1 的**旁证** |

**只保留 3 个，不凑 5 个。** C3 的数学对象与 C1 有重叠（两者都依赖"局部方向场"），且 P2-1B 已提示"反射轴 ≈ 椭圆轴"，在 18/20 例上等价于 OBB 族。因此推荐 **1 主（C1）+ 1 备（C2）**，C3 仅作为 C1 的独立交叉检验（不作为独立估计器）。

### 5.2 逐项数学审查（10 项要求）

**C1 Axial-KDE 方向场聚合**

1. **输入**：ID4/ID5 的预测 Mask。**建议输入是"ID4、ID5 各自内部距离场梯度（等距线切线）"**，而不是边界切线——后者与 M06-A 同源。
2. **多连通分量**：逐分量计算局部方向，按分量**内部距离场面积**加权（不删除碎片；M3 的"不删碎片"原则延续）。
3. **局部异常区域**：Huber 重加权 + KDE-mode（不是均值），离群局部方向会落到旁峰而非拖动峰值。
4. **最终方向**：在 `2θ` 空间做 Gaussian KDE，取全局最大峰；用二次插值得到亚度精度。
5. **退化情况**：若前两峰的轴向距离 < 2° 且高度比 > 0.9，标记为"方向不唯一"并**不输出**（与 M01 的"方向不明确判定"同一原则，不计入改善病例）。
6. **复杂度**：O(P·K)，P 为采样点、K 为核求值次数；可在 CPU 批量跑完全部 1474 例。
7. **固定参数数**：1 个无量纲带宽（例如局部段长中位数的 0.5–1.0 倍）+ 1 个 Huber 常数（默认 1.345，无需调）。
8. **分辨率依赖**：带宽用量纲归一化，**不依赖像素**。这是相对 Skeleton-mid（18.78 px）与 Multi-scale（6 个固定半径）的明确优势。
9. **数据驱动训练**：否（无监督几何），符合"不训练"边界。
10. **临床解剖假设**：仅假设"心脏长轴与两心腔局部边界方向在统计上一致"，弱于"OBB 长轴即 Card 轴"。

**C2 中轴–宽度极小点**

1. **输入**：ID6 区域内，ID4/ID5 并集的距离场中轴（或 Skeleton-mid 骨架经 5 轮修剪后）。
2. **多连通分量**：先取最大骨架连通分量（与 Skeleton-mid 一致），其余分量**不删除**，作为备选路径。
3. **局部异常**：宽度极小点必须满足"两侧宽度对称性"（左右最近边界距离比在 [0.5, 2] 内），否则跳过到下一极小点。
4. **最终方向**：取极小点附近 ±10% 弧长内的中轴像素做 TLS；`2θ` 表示。
5. **退化情况**：若极小点落在骨架端部（弧长 < 20%）→ 用例无效，不输出；若极小点有多个 → 取宽度最小的唯一一个。
6. **复杂度**：骨架化 O(N) + 距离场 O(N)；与 Skeleton-mid 同量级。
7. **固定参数数**：0 个像素参数（"±10% 弧长"与"0.5–2 对称性"是所有几何方法都需要的最小保护，但可预先固定，不搜索）。
8. **分辨率依赖**：弱依赖（用弧长归一化）；比 18.78 px 走廊的依赖明显更弱。
9. **数据驱动训练**：否。
10. **临床假设**：假设"心腔在两心之间的最窄处切向 ≈ 心脏长轴"，这是 P1 GVD 的近中点切线**已提示存在**的行为（近中点切线 +0.245 ns）。

**C3 反射轴投票**

1. **输入**：ID4/ID5 边界点对。
2. **多连通分量**：只保留每个点对中"连线穿过 ID6"的对（BFA-0 的条件，已知仅部分满足）。
3. **局部异常**：RANSAC 内点判定。
4. **最终方向**：`(θ,ρ)` 参数空间的峰值对应直线的法向；Card 轴取法向的垂直方向。
5. **退化情况**：内点比例过低 → 不输出。
6. **复杂度**：O(P²)，在 1474 例上有压力。
7. **参数**：≥2，且其一为像素阈值。
8. **分辨率依赖**：是。
9. **训练**：否。
10. **临床假设**：ID4 与 ID5 关于 Card 轴对称——即"两侧界面互为镜像"。这与已观测的"ID4 与 ID5 各自轮廓方向高度同向、而非镜像反向"（`card_axis_component_resolved_fourier_v1.md` 中 `|T4+T5|/(|T4|+|T5|)` 中位 0.994）不一致：镜像对称要求两个区域的方向统计关于某条轴对称，而同向性说明它们在方向空间"平行"而不是"互为镜像"。**这是一条间接证据，提示 C3 的对称假设不稳健**（不能据此外推 C3 数学上必然失败）。

### 5.3 推荐级别裁定

| 候选 | 裁定 | 理由 |
|---|---|---|
| **C1** | **GO（主方法）** | 唯一同时满足：输入与历史方法不同（距离场梯度而非边界切线）、无像素依赖、参数最少、对碎片鲁棒；且不落入 CA-1/CA-2/CA-4/P0–P2 的否证区。 |
| **C2** | **CONDITIONAL GO（备选）** | 概念上直接替代 18.78 px 走廊，理论上最优；但"宽度极小点"能否稳定存在需先在 20 例 Pred Mask 上检查（不计算 MAE），否则会重演 A1 的"评分不可用"。 |
| **C3** | **NO-GO（主方法）** | 与"ID4/ID5 轮廓方向同向"的已观测量不一致；ρ 无合法 GT；像素依赖强。仅当 C1 失败时作为诊断工具（不是估计器）。 |
| Radon 回归版 | NO-GO（本轮） | 需要训练与方向标签，超出"后处理"边界；若未来进入学习阶段，应作为独立研究，不与本轮混跑。 |
| LMedS / RANSAC 直线 / principal curves on ID4∪ID5 | NO-GO | 均为 TLS/OBB 族或已由 CA-1 否证（质心连线 78°）。 |

## 6. 下一轮最小实验路线（阶段 5）

### 6.1 固定比较基线（所有新方法都必须在这套严格条件下评价）

| 基线 | 定义 | 用途 |
|---|---|---|
| **A** | HET-Merged + M3-H2 + Fixed Skeleton-mid | 直接对照（当前"局部纠错"上限） |
| **B** | HET-Merged + M3-H2 + Multi-scale | 当前 D 组的前身（Multi-scale 增量不显著） |
| **D** | HET-Merged + M3-H2 + Multi-scale | 当前最佳 External 结果（3.173°） |
| 新方法 | HET-Merged + M3-H2 + 新 Card 方法 | 只替换 Card；Reference 与 Full 公式不变 |

**所有方法必须使用同一份 `HET_pred_path` 与同一份 M3-H2 输出**。Reference 固定为 M3 后 ID6→ID1 质心；Full 使用正式 `acute_angle_between_lines`。

### 6.2 实验顺序（本轮不执行，只设计）

1. **数学与接口检查（离线，不读 GT）**：在 20 例已有 Pred Mask 上检查 C1/C2 的"输入形状-输出方向"是否无歧义；检查退化病例（碎片、单一分量、ID4 缺失）是否会被标记为"无输出"而不是静默输出错误值。
2. **内部 OOF 筛选（621 例）**：C1/C2 直接与 A/B 配对，主终点 Card MAE/MedAE/P95/>10°/>20%，次终点 Full。
3. **锁定参数**：C1 的带宽、C2 的弧长比例在内部 OOF 上一次锁定，**不再用 External / Prospective 回调**。
4. **External 853 确认（一次性）**：在同一 UID 集合上报告 Multicenter 442 / Prospective 411；Ne/Po 分层只作探索性（Po 仅 19 例）。
5. **只有 External 显著优于 A**（Card MAE 配对差 CI 上界 < 0，且 P95 与 >20° 失败率不恶化），才进入五折完整复核。

### 6.3 评价与统计口径

- 主终点：Card MAE、MedAE、P95、>10°、>20% 失败率。
- 次终点：Full MAE、Full MedAE、Full P95、>10°、>20% 失败率、有效输出率。
- 统计：按 UID 配对 Bootstrap（10000 次，seed=42），Δ = 新方法 − 基线，95% CI；**Δ 为负表示新方法更接近 GT**。
- 医生对照：**本路线不构造医生 Card 轴对照**（无合法医生 Card GT）；医生仅用于 Full Angle 的参照，不能与 Card 结果混淆。
- 失败病例必须保留：**所有病例都进入分母**；无输出、退化、"方向不唯一"都必须计入"未改善"或单列，不得由删除困难病例获得 MAE 改善。

### 6.4 成功 / 失败判据（预注册）

| 结果 | 判据 | 对应决策 |
|---|---|---|
| **GO** | External 853 上 Card MAE 配对差 95% CI 上界 < 0，且 Card P95 不恶化、Full MAE 不恶化 | C1 进入完整复核（可能升格为新的正式 Card 方法） |
| **CONDITIONAL GO** | 内部 OOF 显著改善，但 External 853 CI 跨 0 | 保留为"可能的案例级条件规则"，不做全局替换 |
| **NO-GO** | Card MAE 与 A 无显著差异，或有效输出率显著下降 | 停止该候选，**不回到参数搜索** |
| **NO-GO（机制）** | 与 A/B 的 Card 轴差中位 < 2° 且误差相关 > 0.95 | 判定为"A 的同源改写"，不计入新方法 |

### 6.5 为 C1 / C2 预先指出的"可能变差"的病例

| 病例类型 | 对 C1 的风险 | 对 C2 的风险 |
|---|---|---|
| ID6 有 2 个连通分量（`case_371ea3fff6`、`case_Prospective_Po_01`） | 局部方向场仍可能被 ID6 的第二分量污染 | 中轴宽度极小点可能落在错误的 ID6 分量中 |
| ID4 Dice 很低（`case_Multicenter_Po_02`，ID4 Dice 0.049） | 局部方向来源于缺失区域 → 需先识别"面积 < 阈值"并输出无效 | 距离场会退化；C2 应在 ID4/ID5 面积过小时拒绝输出 |
| 两侧方向冲突（OBB 失败主因） | KDE 多峰 → 若取最高峰，可能偏向错误一侧 | 宽度极小点若对应错误的一侧 → 需要对称性保护 |
| Multicenter（ID6 大面积缺失） | 局部方向场会被边界伪影主导 | 中轴宽度极小点可能位于伪影处 |

### 6.6 边界（下一轮不得越过）

- **不修改 M3-H2、Reference、Full Angle、模型权重、预测、GT、Fold。**
- **不使用 GT Mask 计算预测轴**；不使用医生标注入单病例选轴。
- **不搜索固定半径、不增加尺度数量**；C1/C2 的无量纲参数只在内部 OOF 上一次锁定。
- **不把 Radon argmax / TLS / OBB / RANSAC 直线当作新方法**；它们要么已 DONE，要么属 OBB/TLS 族。
- **不执行 git add / commit / push / reset / clean。**

## 7. 决策与回答本轮的六个问题

**Q1. 历史上到底已经做过哪些 Card 后处理？**
已做并已定论的（§2）：OBB 及其加权变体、PCA/Trimmed-PCA/Ellipse、质心连线、Union 整体形态、GVD 等距轨迹（及法线/全局 TLS）、共享边界、多组件边界二阶矩、高阶弦、Fourier c2、Radon argmax、Tensor Voting/AOF/Ridge/SCF、BFA-0、Fixed Skeleton-mid、Multi-scale、λ-MST、自适应半径、Skeleton 图重建与路径选择、OLG、M1/M1.1、DRAF/41/43 学习头、M06-A。**只有 Radon 回归版与"反射轴的正式 Card 评价"从未实现**；"路径选择的新原则"虽已试 A1 但评分不可用。

**Q2. 哪些方向已经失败，不应该再做？**
- 换更好的 Mask 几何估计器：CA-1（PCA/Ellipse/Union/质心）全部不优于 OBB。
- 换完美分割：CA-2 只带来约 0.33° 的 Card 改善，且 Full CI 跨 0。
- 区域间空间关系：P0（共享边界不存在）、P1（GVD 不是估计器）、P2（一致性不能做误差代理）。
- 整体形态：CA-4 终止。
- Skeleton 路径的**固定评分**：A1 已证明"不具备选择更合理长路径的区分能力"。
- 固定像素半径的变体（自适应半径 S2-1 阴性；把 6 个尺度改成 8 个也一样）。
- 任何"TLS 换名""OBB 换名""RANSAC 拟合同一条直线"。

**Q3. 哪些文献方法是真正的新方向？**
**C1 轴向 KDE 鲁棒聚合**（局部方向场 → axial KDE-mode，文献依据 Bigün–Granlund、Mardia–Jupp、Huber）与 **C2 中轴-宽度极小点**（Medial Axis Transform 的连续表示）。C3（反射轴投票）虽机制不同，但已观测的同向性间接提示其假设不稳健，且 ρ 无合法 GT，因此仅作诊断。

**Q4. 哪种方法最适合替代 Multi-scale Skeleton？**
**C1**。理由：Multi-scale 的 D−C 增量不显著（−0.012 [−0.044,+0.020]），它只是在 Skeleton-mid 路径上"加边缘扰动"；C1 改变的是"局部方向的来源与聚合方式"，不依赖固定半径，且其输入是距离场梯度（非边界切线，与 M06-A 不同源）。C2 是唯一直接替代 18.78 px 走廊的思路，但需先验证"宽度极小点是否存在"，否则会重演 A1。

**Q5. 如何确保新方法没有重复历史实验？**
三条硬门槛：**(i)** 报告与 A/B 的 **Card 轴差中位与误差相关**——若轴差中位 < 2° 且误差相关 > 0.95，判定为同源改写，不计入新方法（M06-A 就是被这条判定为 OBB 近邻）。**(ii)** 输入对象必须与历史不同（C1 用距离场梯度而非边界切线；C2 用宽度极小点而非固定半径）。**(iii)** 参数必须无量纲或自动归一，禁止把像素阈值作为主参数。

**Q6. 下一轮最小实验应该怎么安排？**
见 §6：**C1 为唯一主方法，C2 为备选**；先在 20 例做接口与退化检查，再在 Internal 621 OOF 筛选并锁定参数，最后在 External 853 一次性确认；主终点 Card MAE/P95/>20°，次终点 Full；医生只作 Full 参照；所有病例进入分母。**预计最小实现为 1 个评估脚本 + 1 份结果报告，不新增训练。**

### 7.1 最终裁定

| 候选 | 裁定 |
|---|---|
| C1 Axial-KDE | **GO** |
| C2 中轴-宽度极小点 | **CONDITIONAL GO**（先验证极小点存在） |
| C3 反射轴投票 | **NO-GO（主方法）** |
| Radon 回归版、principal curves、LMedS 直线 | **NO-GO** |

**一句话结论：** 历史已把"更好的 Mask 主轴估计"做到了极限（CA-1/CA-2），剩下的增益只可能来自"**如何从两个分离区域的局部方向中稳健地取一条无向直线**"。下一轮应以 **C1（轴向 KDE 鲁棒聚合）为主线**，C2 作为备选，严格禁止任何换名重跑。

## 8. 参考文献

编号与 §4 正文对应。所有 DOI 均经 Crossref 元数据查询核实存在；未获 Crossref 可核实条目的文献（F3 的 M-estimator 形状方向条目、Blum 1967 中轴原文）未建引用编号，正文以文字注明。

| 编号 | 文献 | DOI |
|---|---|---|
| R1 | Sinkovskaya E S, Chaoui R, Karl K, et al. Fetal cardiac axis and congenital heart defects in early gestation. *Am J Obstet Gynecol*, 2015. | 10.1097/AOG.0000000000000608 |
| R2 | Rosin P L. Measuring shape rectangularities（形状矩形度/方向族）. | 10.1109/ISSPIT.2011.6151590 |
| R3 | Žunić J, Rosin P L, Kopanja L. Measuring Squareness and Orientation of Shapes. *J Math Imaging Vis*, 2011. | 10.1007/s10851-010-0221-7 |
| R4 | Bigün J, Granlund G H. Optimal Orientation Detection of Linear Symmetry. ICCV 1987（后续版本：*Multidimensional orientation estimation with applications to texture analysis and optical flow*, IEEE TPAMI 1991）. | 10.1109/34.85668 |
| R5 | Bigün J, Granlund G H, Wiklund J. Multidimensional orientation estimation with applications to texture analysis and optical flow. *IEEE TPAMI*, 1991. | 10.1109/34.85668 |
| R6 | Knutsson H. Representing Local Structure Using Tensors II（后续版本）. *SCIA*, 2011. | 10.1007/978-3-642-21227-7_51 |
| R7 | Hastie T, Stuetzle W. Principal Curves. *J Am Stat Assoc*, 1989. | 10.1080/01621459.1989.10478797 |
| R9 | Siddiqi K, Pizer S M. Medial Representations: Mathematics, Algorithms and Applications. Springer, 2008（中轴连续表示）. | 10.1007/978-1-4020-8658-8 |
| R10 | Fischler M A, Bolles R C. Random Sample Consensus. *Commun ACM*, 1981. | 10.1145/358669.358692 |
| R11 | Rousseeuw P J. Least Median of Squares Regression. *J Am Stat Assoc*, 1984. | 10.1080/01621459.1984.10477105 |
| R12 | Huber P J. Robust Estimation of a Location Parameter. *Ann Math Stat*, 1964. | 10.1214/aoms/1177703732 |
| R13 | Deans S R. The Radon Transform and Its Applications（后续版本：*The Radon Transform and Some of Its Applications*. Wiley, 1983）. | 10.1201/b17670-24 |
| R13b | Loy G, Zelinsky A. Fast Radial Symmetry for Detecting Points of Interest. *IEEE TPAMI*, 2003. | 10.1109/TPAMI.2003.1217601 |
| R13c | Loy G, Zelinsky A. A Fast Radial Symmetry Transform for Detecting Points of Interest. ECCV 2002. | 10.1007/3-540-47969-4_24 |
| R14 | Ballard D H. Generalizing the Hough Transform to Detect Arbitrary Shapes. *Pattern Recognition*, 1981. | 10.1016/0031-3203(81)90009-1 |
| R15 | Mardia K V, Jupp P E. Directional Statistics. Wiley, 2000. | 10.1002/9780470316979 |
| R16 | Fisher N I. Statistical Analysis of Circular Data. Cambridge University Press, 1993. | 10.1017/CBO9780511564345 |

**核对状态说明：** 表中全部 DOI 均由 Crossref 查询返回。R4 与 R5 指向同一 DOI（原始 1987 会议版与后续期刊版），报告中已注明。R13 的 1983 原著未单独获得 DOI，正文引用时以"Deans 1983"表述，DOI 指向后继版本。Blum 1967（中轴原始概念）Crossref 无可核实条目，故未建引用编号，正文只在 F7 与本注释中以文字说明。

## 9. 边界与已核对文件

| 类别 | 文件 |
|---|---|
| 冻结基线 | `reports/het_merged_baseline_implementation_audit_v1.md`、`reports/het_m3_multiscale_failure_analysis_v1.md`、`reports/card_reference_axis_gap_attribution_v1.md` |
| 历史审计 | `reports/card_axis_historical_method_audit_v1.md`、`reports/card_axis_geometric_research_synthesis_v1.md`、`reports/card_axis_cross_domain_geometric_methods_literature_review_v1.md`、`reports/card_axis_cross_domain_problem_solving_review_v1.md`、`reports/card_axis_research_opportunity_synthesis_v1.md` |
| 历史报告（已逐份核验状态） | `card_axis_geometry_v1.md`、`card_axis_whole_heart_morphology_v1.md`、`card_axis_gvd_*.md`、`card_axis_shared_boundary_feasibility_v1.md`、`card_axis_radon_transform_v1.md`、`card_axis_broken_shape_fourier*.md`、`card_axis_component_resolved_fourier_v1.md`、`card_axis_multicomponent_boundary_orientation_v1.md`、`card_axis_higher_order_chord_projection_v1.md`、`card_axis_M06_cross_domain_methods_v1.md`、`card_axis_bfa0_boundary_facing_feasibility_v1.md`、`card_axis_adaptive_radius_v1.md`、`card_axis_multiscale_persistence_v1.md`、`card_axis_lambda_mst_b1_*.md`、`card_axis_skeleton_graph_reconstruction_p1_v1.md`、`card_axis_skeleton_path_*.md`、`card_axis_orientation_lifted_geodesic_feasibility_v1.md`、`card_axis_dual_region_axial_fusion_fold0_pilot_v1.md`、`card_axis_feature_adaptation_regional_aggregation*.md`、`card_axis_regional_fusion_controlled_5fold_v1.md`、`card_axis_reflection_symmetry_p2_ellipse_control_v1.md`、`card_axis_measurement_aware_mask_feasibility_v1.md`、`card_axis_keypoint_free_line_parameter_voting_feasibility_v1.md`、`card_axis_local_axial_evidence_aggregation_design_v1.md` |
| 代码 | `src/cardiac_axis/masks.py`、`src/cardiac_axis/angles.py`、`src/cardiac_axis/evaluate.py`、`scripts/36–50*.py`、`local/phase10/card_axis_latent_corridor/analyze_corridor.py` |

**本轮边界：** 仅新增本报告；未创建 CSV/PNG/PDF/Notebook/永久脚本；未修改任何历史报告、实验代码、GT、预测、Fold、checkpoint；未执行任何 Git 写操作。文献 PDF 副本未保存（只引用 Crossref 元数据）。




**结论：** 当前 Card 后处理的历史搜索已经非常密集。**尚未被正式运行、且机制与历史明确不同的空间只有两处：(i) 局部方向→axial 鲁棒聚合（本报告 C1，"鲁棒聚合器"从未被单独命名并评价）；(ii) 中轴宽度极小点（C2，直接替代 18.78 px 走廊）。路径选择原则（A1）已证明冻结评分不可用，需新原则才可重做；反射对称性（C3）仅有诊断对照、从无 Card 评价，但已有间接证据提示其假设不稳。**
EOF
