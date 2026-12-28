# Experiment Archive Index v1

**日期：** 2026-12-04（归档状态更新：2026-12-08）
**性质：** 历史实验归档索引，不是论文摘要，也不是下一阶段研究路线。
**当前阶段：** 历史实验归档；R1/ID6、测量后处理与 Skeleton-mid Next 前置审计已补入索引。
**范围：** 本索引只记录已完成、且本地已有公开 Markdown 报告的实验。`reports/` 中未逐项列出的文献综述、旧方法材料及仅设计文档不并入本索引；不以文件名推测未完成实验。

## 1. 阅读与状态口径

### 1.1 三类对象

| 对象 | 定义 | 本索引中的指标口径 |
|---|---|---|
| **单轴 Card** | 从 ID4/ID5 或候选几何结构得到的无向轴 | Card MAE / MedAE / P95；不能替代 Full Angle |
| **单轴 Reference** | 现行 ID6→ID1 质心连线，或独立参考轴候选 | Reference MAE / 偏差；不能替代 Full Angle |
| **派生 Full Angle** | `acute(pred_card_axis, pred_reference_axis)` 与人工 Full Angle 的差 | Full Angle MAE；主临床测量指标 |

Card、Reference 与 Full Angle 的分母和误差对象不同。Full Angle 是派生量，两轴误差可能抵消；单轴 Card 改善不自动等于 Full Angle 改善。不同实验的样本范围不同，不能把表中 MAE 直接合并成同一总体。

### 1.2 五种状态

| 状态 | 含义 |
|---|---|
| **成功** | 达到该实验预先定义的目标或评价条件，且有可复核结果 |
| **失败** | 方法或假设已得到否定结果，不能作为独立增益继续 |
| **停止** | 达到预设终止条件，或缺少继续所需的独立信息源 |
| **仅可行性验证** | 只检验数据结构、可实现性或定位机制，未证明可作为正式估计器 |
| **仅设计** | 只有研究设计，没有实验证据；本索引不把它列入已完成实验 |

## 2. 时间顺序总表

| 时间 | 编号 / 主题 | 科学问题 | 方法 | 数据范围 | 核心结果 | 状态 | 详细报告 |
|---|---|---|---|---|---|---|---|
| 2026-11-24 | E0 基线 | 早孕分割与几何测量基线是否可用 | nnUNetv2 五折 OOF；冻结 GT/Fold/后处理 | 回顾性 621；外部 853 | 内部 Full Angle MAE 3.639°，外部 3.739°；医生对照见 Phase 13 | 成功（基线） | `reports/card_axis_reference_full_angle_evaluation_rebuild_v1.md` |
| 2026-11-24 | 九医生标注与 Full Angle 整理 | 医生读数能否形成可复核的 Full Angle 对照 | PNG TAR；两线锐角；三线删最短 | 外部 853 × 9 医生 | 建立医生 Full Angle 缓存；医生缓存不含 Card/Reference 单轴语义 | 成功（数据整理） | `reports/doctor_annotation_audit.md`、`reports/doctor_full_angle_processing.md` |
| 2026-11-24 | 医生—AI 一致性与分层汇总 | AI 与不同年资医生的检查是否按对象分开 | 病例配对、ICC、亚组汇总 | 外部 853；医生 846–853 可配对 | AI 与医生比较必须区分个体平均与组共识；Full Angle 不能替代单轴 Card/Reference | 成功（评价方法） | `reports/doctor_ai_agreement_analysis.md`、`reports/doctor_ai_group_summary.md` |
| 2026-11-25 | E2 / 几何误差分析 | 中孕迁移后误差来自哪一轴 | 冻结预测与 GT Mask 的病例级分解 | 内部与外部既有评价 | Card 是主要误差轴；每例基础 Full Angle 约 3.6°；分割 Dice 与 Card 相关弱 | 仅可行性验证 / 诊断 | `reports/E2_case_level_analysis.md`、`reports/E2_geometry_error_analysis.md` |
| 2026-11-28 | HET-PSM | 中孕 side membership 监督能否改善早孕终点 | 中孕预训练 + encoder-only 迁移；五折微调 | 回顾性 621；外部 853 | Full Angle 数值略优但配对 CI 跨 0；记为阴性 | 失败（无效增益） | `experiments/HET_PSM/report.md` |
| 2026-12-01 | 双轴误差归因 | Card 与 Reference 谁是瓶颈 | 同一 125 例的四象限 Oracle 与医生对照 | JT-C Fold 0：125（Ne 115 / Po 10） | Card 3.341°、Reference 2.292°、Full 3.580°；GT Mask 的 Reference 反而 2.855°，说明质心连线≠医生手绘参考线 | 成功（归因） | `reports/dual_axis_error_attribution_v1.md` |
| 2026-12-01 | CA-1 | 换几何估计器能否降低 Card MAE | OBB / PCA / Trimmed-PCA / Ellipse / 质心连线 | GT Mask，Fold 0：125 | OBB 3.34° 最优；PCA 3.60°、Trimmed-PCA 3.75°、Ellipse 3.62°；质心连线 78.49° | 失败（估计器替代） | `reports/card_axis_geometry_v1.md` |
| 2026-12-01 | CA-2 | Card 误差是否来自 ID4/ID5 分割 | ID4/ID5 独立与联合 GT Oracle | GT Mask，Fold 0：125 | Card 3.341°→3.016°；Full Angle 各 Oracle 变化均不显著 | 仅可行性验证（分割上限） | `reports/card_axis_oracle_v1.md` |
| 2026-12-01 | P0 | ID4/ID5 是否存在真实共享边界 | 4 邻域接触统计 | Fold 0：125 | GT 仅 2/125、Pred 1/125，重合 0；特征不存在 | 停止 | `reports/card_axis_shared_boundary_feasibility_v1.md` |
| 2026-12-01 | P1 | 距离等距轨迹能否作为 Card 方向 | GVD + 局部切线 / 全局 TLS / 法线 | Fold 0：125 | 125/125 可提取；近中点切线相对 OBB +0.245°，CI 跨 0；全局 TLS 明显更差 | 停止（独立估计器） | `reports/card_axis_gvd_feasibility_v1.md` |
| 2026-12-01 | P2 | GVD GT–Pred 一致性能否作为误差代理 | 一致性指标与 Card 误差关联 | Fold 0：125 | 最佳 AUC 约 0.6，不能可靠预警 Card 大误差 | 停止（质量代理） | `reports/card_axis_gvd_consistency_vs_error_v1.md` |
| 2026-12-01 | JT Fold 0 | 共享 encoder 的联合训练是否改善早孕终点 | JT-C / JT-J / JT-J-Balanced；300 epoch | Fold 0：125 | Full Angle 3.580 / 3.725 / 3.763°，配对 CI 跨 0；仅单折 | 失败（联合训练增益） | `experiments/JT/report.md` |
| 2026-12-01 | JT-C-ScaleAug | 小目标尺度增广是否改善 Card 与 Full | 单折尺度增广 | Fold 0：125 | Full Angle Δ +0.300° [0.034, 0.610]，显著恶化 | 失败 / 停止 | `reports/JT-C_ScaleAug_fold0_evaluation.md` |
| 2026-12-02 | CA-3 | 几何路线为何反复撞在同一误差地板 | CA-1/CA-2/P0–P2 综合 | 五阶段共同 Fold 0：125 | 换估计器、换完美分割、区域空间关系均无稳定增益；约 3° 地板指向几何定义而非分割 | 成功（综合），路线停止 | `reports/card_axis_geometric_research_synthesis_v1.md` |
| 2026-12-02 | CA-4 | 整体心脏形态能否替代分区 OBB | Union OBB / Union PCA / Contour PCA / DT-weighted PCA | GT Mask，Fold 0：125 | Union OBB 3.377° 不显著；其余 28–55° 失败；不提供独立信息 | 失败（整体形态） | `reports/card_axis_whole_heart_morphology_v1.md` |
| 2026-12-02 | M01 | Radon 投影能否恢复 Card 方向 | 联合投影方差/峰值；逐区域 Radon | GT Mask，Fold 0：125 | 联合 16.177°/22.061°，显著更差；逐区域 3.027°≈OBB | 失败（无监督 argmax 近似） | `reports/card_axis_radon_transform_v1.md` |
| 2026-12-02 | M02 / M02-V | Broken-shape Fourier c2 是否改善 Card | 凸包凹陷深度的二阶谐波；独立验证 | Fold 0：125；Fold 1–4：496 | 4.445°，相对 OBB +1.429°；独立验证复现更差 | 失败 | `reports/card_axis_broken_shape_fourier_v1.md`、`reports/card_axis_broken_shape_fourier_validation_v1.md` |
| 2026-12-02 | M03 | 联合 c2 的失败由何机制产生 | 组件分解 Fourier；几何先落盘再读医生轴 | GT Mask，Fold 0：125 | 联合 c2 是两组件近反平行大项的残差，无可用可靠性判据 | 仅可行性验证（机制） | `reports/card_axis_component_resolved_fourier_v1.md` |
| 2026-12-02 | M04 | 多组件边界方向能否独立于 OBB | Rosin–Žunić 边界方向 | GT Mask，Fold 0：125 | 3.458°，相对 OBB +0.442°；与 Union OBB 相关 0.982 | 失败 / 停止 | `reports/card_axis_multicomponent_boundary_orientation_v1.md` |
| 2026-12-02 | M05 | 高阶弦投影能否产生新方向 | N=2 四阶复合投影；N=1 对照 | GT Mask，Fold 0：125 | N=2 3.683°，N=1 3.439°；双角相关 0.9994，不独立 | 失败 / 停止 | `reports/card_axis_higher_order_chord_projection_v1.md` |
| 2026-12-02 | M1 | 双轴角度辅助头能否改善 Full Angle | GAP 全局向量辅助头；五折 | 回顾性 621；外部 853 | 辅助头塌缩为近常量，Full Angle 内部显著变差 | 失败（架构） | `experiments/M1_measurement_aware_dual_axis/report.md` |
| 2026-12-02 | M1.1 | 4×4 空间池化能否修复辅助头并改善终点 | 仅改池化；五折 × 300 epoch | 回顾性 621；外部 853 | 辅助头 Card MAE 约 4.40°、r≈0.97；Full Angle 与 E0/E2/E3/M1 均无显著差异 | 失败（增益），机制成功 | `experiments/M1_1_spatial_dual_axis/report.md` |
| 2026-12-03 | R0-0 | 中孕 ID9 是否真的从未被监督 | 监督溯源与坐标完整性审计 | 中孕 890；早孕 1474 | ID9 已作独立分割类；真实缺口是“从未作几何/方向量”；坐标链未发现可测错误 | 成功（审计） | `reports/card_axis_id9_supervision_provenance_v1.md` |
| 2026-12-03 | R0-2 | ID9 是否有稳定单一方向 | PCA / OBB / 骨架 TLS；边界扰动 | 中孕 890 GT | 95.4% 三方法两两差 ≤5°；22% 末端折钩；OBB 对 2px 腐蚀最大偏移 13.05° | 仅可行性验证：位置/宽度先验 | `reports/card_axis_id9_geometry_stability_v1.md` |
| 2026-12-03 | R0-1 | ID6 有限宽度走廊能否形成潜在间隔带 | B_r 三档半径 × 四候选；预注册判据 | 早孕 GT，Fold 0：125 | 半径增大即沿外侧轮廓环绕；无一同时通过四条判据；r=18.78 候选 2.24° 但轴差中位 1.09° | 停止（H1 证伪） | `reports/card_axis_latent_corridor_feasibility_v1.md` |
| 2026-12-03 | Phase B1 | Skeleton-mid 的改善是否可独立复现 | 冻结 r=18.78、中段裁剪与 TLS | Fold 0：125；Fold 1–4：496；多中心 442；前瞻 411 | Fold 1–4 −0.478°、多中心 −0.360°、前瞻 +0.046°；与 OBB 轴差中位 1.335° | 停止（未跨队列复现，非独立源） | `reports/card_axis_latent_corridor_validation_v1.md` |
| 2026-12-04 | Phase 13 | Card / Reference / Full Angle 的评价口径是否一致 | 只读重建 A/B 两套表；OOF 与外部核对 | 回顾性 621；外部 853 | Card/Ref/Full 分开；OOF 3.639°、外部 3.739°；医生只有 Full Angle 单轴值不可计算 | 成功（评价体系重构） | `reports/card_axis_reference_full_angle_evaluation_rebuild_v1.md` |
| 2026-12-04 | Phase 14 | Skeleton-mid 在 Full Angle 上是否优于 OBB，Po 失败如何表现 | 冻结 Reference；同病例配对；Ne/Po 与队列分层 | 全部 1474 | Full 3.70°→3.14°，Δ −0.56° [−0.70,−0.42]；Po 7.17°→6.28°，CI 跨 0；前瞻 Po +3.08° | 仅可行性验证 / 诊断 | `reports/card_axis_full_angle_positive_failure_analysis_v1.md` |
| 2026-12-04 | Phase 15 | 前瞻 Po 的 Skeleton 恶化由什么造成 | 病例级拓扑、分割、几何与医生共识归因 | 前瞻 Po 11；外部 Po 19；外部 Ne 834 | 单例 +49.12° 贡献 +4.47° MAE；该例骨架 1→2 分量、分叉 2→6；移除后 −1.53° | 成功（失败归因），方法停止 | `reports/card_axis_skeleton_mid_failure_case_audit_v1.md` |
| 2026-12-04 | Phase 16 | Pred Mask 拓扑异常是否解释 Card 误差 | 全量 GT/Pred 拓扑审计；Po 分层 | 全部 1474 | Pred 多连通 38/1474；Po 25/69 综合异常；Po 多连通 Card OBB 20.82° vs 5.11°；新增分叉与误差无稳定关联 | 停止（控制层）；仅支持 Po 质量门假设 | `reports/card_axis_pred_mask_topological_quality_audit_v1.md` |
| 2026-12-04 | Phase 17 / M06 | 跨领域几何方法能否形成独立 Card 估计器 | M06-A Tensor Voting；M06-B AOF+SAT；M06-C Ridge；SCF 适用性 | GT 全部 1474；Fold 0 用于 A/B/C | M06-A 3.722° vs OBB 2.993°，相关 0.997；B 无连续中轴；C coherence 未达 0.30；SCF 未实施 | 失败 / 停止（无独立估计器） | `reports/card_axis_M06_cross_domain_methods_v1.md` |
| 2026-12-04 | DMA-01 | OBB 与 Skeleton-mid 的有效/失效机制及互补性 | 冻结双方法；两侧分解、四象限、骨架拓扑 | GT 1474；Pred 复用 Phase 14 | OBB 依赖两侧共同延展，主失败信号为两侧冲突；Skeleton 是局部纠错；误差相关 0.49、轴差 1.34°；A4 OBB 1.26° vs Skeleton 57.45° | 成功（机制审计），不支持互补 | `reports/card_axis_dual_geometry_mechanism_audit_v1.md` |
| 2026-12-04 | 历史方法审计 | 历史失败是“方法无效”还是“对象/实现错位” | 只读复核 CA/P/M/M1/Skeleton 证据 | 各原报告样本，不重跑 | 区分 A 实现错误、B 原论文不一致、C 对象不成立、D 局部价值、E 证据不足；不能统一归为“实现不好” | 成功（审计） | `reports/card_axis_historical_method_audit_v1.md` |
| 2026-12-04 | M-Bridge | 中孕 ID9 的哪些解剖信息可能迁移到早孕 | GT 仅用；ID9 空间/形状/方向与早孕构型比较 | 中孕 890；早孕 1474 | ID9 是位于两心室之间、沿单侧心室长轴延伸的条带；位置/形状可作弱先验，方向只能作次级假设 | 仅可行性验证 | `reports/card_axis_mid_to_early_anatomical_prior_v1.md` |
| 2026-12-04 | BFA-0 | 中孕 ID9 边界知识能否迁移为早孕相向边界方向 | 中孕两侧界面；早孕互近点对；冻结候选 | 中孕 890；早孕 1474 | 早孕相向片段覆盖中位约 7%、最大连续片段中位 2 px；BFA 2.82° vs OBB 2.99° vs Skeleton 2.67°；前瞻未改善 | 停止（边界知识不足以迁移） | `reports/card_axis_bfa0_boundary_facing_feasibility_v1.md` |
| 2026-12-05 | CSAP-A M0 | 中孕条件方向先验能否超过简单的一侧长轴平均 | A/B 相对坐标系；条件邻域模型；按图像哈希分组 CV | 中孕 890 | CSAP A 6.58°、B 4.89°；两侧 OBB 平均 A 4.35°、B 2.85°；Δ +2.23° / +2.03°，CI 不含 0 | 停止（未进入早孕迁移） | `reports/card_axis_csap_m0_predictability_v1.md` |
| 2026-12-29 | SEL-L Reference / ACRAN v1.1 | 冻结 SEL-L 特征能否在 B0 锚定下学习点对应偏差，改善 Reference 并保护 Card | 历史去重；v1 均匀投票偏置证伪后改为 B0 锚定 correspondence 偏差投票；GPU 1 五折训练与配对 Bootstrap 10,000 | Retrospective 621（五折 OOF；未访问外部队列） | Ref 2.4314° vs B0 2.5242°（Δ −0.0928 [−0.1698,−0.0155]）；Full 2.8729° vs 2.9392°（Δ −0.0663 [−0.1462,+0.0136]）；Card 2.4183° 不变；全局池化基线 16.1513° 失败 | 探索性五折阳性（Fold 0 参与 v1→v1.1 修复）；未启动第二候选 | `reports/sel_l_reference_exploration_v1.md` |

## 3. 关键实验的结论摘要

### 3.1 DMA-01

- OBB 的效能源于 ID4/ID5 两侧共同延展，而不是某一侧主导；融合轴比任一单侧轴更接近医生线。
- 两侧方向冲突是当前最强的 OBB 失败信号。
- Skeleton-mid 不是独立的新 Card 方向，而是在 OBB 附近做局部尾差修正；它既会改善 OBB 的明显失败，也会在骨架被外侧环劫持时产生 57° 级灾难。
- 两者误差相关约 0.49、轴差中位 1.34°，不构成互补信息源。

### 3.2 Phase 16

- 全队列 Pred ID4/ID5 多连通率只有 2.58%，三分量及以上仅 0.27%；GT 自身多连通率 4.14%，更高。
- Po 是拓扑异常集中层：Pred 多连通 11.59%、新增骨架断裂 13.04%、综合异常 36.23%；Ne 分别为 2.14%、1.07%、10.46%。
- Po 的 Pred 多连通为新发（GT 0/69），对应 Card OBB MAE 20.82°，非多连通组 5.11°。
- 新增分叉占综合异常的 74.4%，但与角度误差无稳定关联；区域碎片和骨架断裂/分量增加才是风险信号。
- 该结果支持 Po 的碎片/骨架质量门假设，不支持全局重训或当前数据上的阈值搜索。

### 3.3 Phase 17 / M06

- M06-A Tensor Voting 在 1474 例完成冻结评价，但与 OBB 相关 0.997，Card MAE 3.722° vs OBB 2.993°，配对差 +0.729°，不是独立估计器。
- M06-B 的二维 AOF 没有形成连续内中轴链，SAT 没有可用的方向输入；v1/v2 角度输出作废。
- M06-C 三档尺度的可用比例 29.6%/19.2%/12.0%，均未达到预注册 coherence≥0.30；按规则不输出方向。
- SCF 因自动端点定义不可辩护而未实施；本轮不能据此宣称这些数学方法普遍无效。

### 3.4 M-Bridge、CSAP-A 与 BFA-0

- M-Bridge：中孕 ID9 的主要价值是**位于两心室之间、沿单侧心室长轴延展的间隔条带**；空间位置最稳定，形状可作弱先验，方向只能作次级假设。中孕没有医生 Card 轴，因此不能证明“ID9 方向 = Card 轴”。
- CSAP-A M0：条件模型没有超过简单的两侧长轴平均。A 坐标系 CSAP 6.58° vs OBB 平均 4.35°，B 坐标系 4.89° vs 2.85°；配对 Δ +2.23° / +2.03°，95% CI 均不含 0。按预设标准，**CSAP-A 已在 M0 停止，不进入早孕迁移**。
- BFA-0：早孕虽有互近点对，但相向片段覆盖中位约 7%、最大连续片段中位仅 2 px，不构成稳定连续的双侧相向边界。冻结候选 BFA 2.82°、OBB 2.99°、Skeleton-mid 2.67°；前瞻性 BFA−OBB +0.17° [−0.06,+0.41]，无改善。按预设标准，**BFA-0 已停止，不进入后续算法开发**。

## 4. Card 与 Reference 的不对称

### 4.1 Card Axis

Card Axis 已有较多独立算法研究，覆盖几何估计器、GT Oracle、区域间空间结构、Radon/Fourier/弦投影、跨领域张量投票、Skeleton-mid、双机制审计、中孕解剖先验与相向边界迁移。当前证据反复指向：

- 换 OBB 邻域内的形态估计器不能突破约 3° 的 GT 几何地板；
- 分割质量提升只有很小、不能稳定转化为 Full Angle 的收益；
- 与 OBB 相关高于约 0.98 的新方法，通常只是改写，不是独立方向源。

这些是历史实验支持的事实，不等同于对尚未实现的 Card 方法的否证。

### 4.2 Reference Axis

Reference Axis 目前仍以固定的 **ID6 质心→ID1 质心连线**为主。已有研究只做了误差归因与评价体系重构：

- `dual_axis_error_attribution_v1.md` 显示 GT Mask 的 Reference 误差为 2.855°，反而高于预测 Mask 的 2.292°；这支持“质心连线与医生手绘参考线存在定义差异”，但不是独立 Reference 算法研究。
- Phase 13 将 Reference 单轴与 Full Angle 分开，并确认医生缓存没有 Reference 单轴语义。
- 尚未发现独立的 Reference Axis 方向估计器研究报告，也没有 Reference 候选的独立成功/失败实验序列。

因此，本索引明确区分：**Card 已有较多研究；Reference 尚缺少独立算法研究。** 这不表示 Reference 已达到目标，也不表示其固定几何应被替换；只记录当前证据分布。

### 4.3 Full Angle

Full Angle 是 Card 与 Reference 的派生锐角，单独报告它不能说明是哪一轴改善或失败。历史中曾出现“Card 改善但 Full Angle 无显著变化”“单轴误差相互抵消”“Full Angle 掩盖单轴失效”等情况。后续归档与报告应同时保留单轴 Card、单轴 Reference 和派生 Full Angle 的有效样本数与误差。

## 5. 归档边界与本地产物

### 5.1 已提交到 Git 的历史报告

Phase 13、Phase 14、Phase 15、Phase B1、CA-1～CA-4、P0～P2、M01～M05、R0-0/R0-1/R0-2、双轴误差归因、医生分析与既有迁移实验报告均已存在于当前 Git 历史。本索引不重复归档、不修改其数值。

### 5.2 本轮新增、等待提交的报告

- DMA-01：`reports/card_axis_dual_geometry_mechanism_audit_v1.md`
- Phase 16：`reports/card_axis_pred_mask_topological_quality_audit_v1.md`
- Phase 17 / M06：`reports/card_axis_M06_cross_domain_methods_v1.md`
- 历史方法审计：`reports/card_axis_historical_method_audit_v1.md`
- M-Bridge：`reports/card_axis_mid_to_early_anatomical_prior_v1.md`
- CSAP-A M0：`reports/card_axis_csap_m0_predictability_v1.md`
- BFA-0：`reports/card_axis_bfa0_boundary_facing_feasibility_v1.md`
- 本索引：`reports/experiment_archive_index_v1.md`
- DMA-01 公开复盘脚本：`scripts/analyze_dual_geometry_mechanisms.py`（仅含仓库相对路径与聚合流程；病例级 UID 仍只写入 `local/`）

### 5.2b 2026-12-08 归档补充

以下条目按主题补入归档索引；它们不改变既有实验结论，也不替代各自报告。

**R1 / ID6 定位机制**

- R1-B/R1-C：`reports/r1_selective_supervision_report_v1.md`；代码
  `experiments/R1_selective_supervision/`；DONE/STOP。
- ID6-R0：`reports/early_thorax_ID6_localization_audit_v1.md`；纯 CPU 审计。
- ID6-G1：`reports/early_thorax_ID6_G1_feasibility_v1.md`；无效，STOP。
- ID6-F0：`reports/early_thorax_ID6_F0_field_audit_v1.md`；场级假阳性/组件合并机制审计。
- ID6-F1：`reports/early_thorax_ID6_F1_anomaly_detection_v1.md`；筛查信号，暂不可部署。
- ID6-F1.1：`reports/early_thorax_ID6_F1_1_cohort_shift_audit_v1.md`；跨队列漂移审计。
- ID6-FP-HN1：可行性报告 `reports/early_thorax_ID6_FP_HN1_feasibility_v1.md`，
  冻结协议 `reports/early_thorax_ID6_FP_HN1_P0_protocol_v1.md`。实现
  `experiments/HN1/` 仅归档代码与 CPU 测试；P0 尚未获准正式训练，不列为完成实验。

**Measurement refinement / Skeleton-mid 路线**

- 测量后处理探针：代码 `experiments/measurement_refinement/` 与
  `scripts/46_measurement_refinement_probe.py`；本地产物在
  `local/measurement_refinement_probe/`。尚未形成正式报告，不录入科学结论。
- S2-1 自适应半径：`reports/card_axis_adaptive_radius_v1.md`；阴性，停止比例搜索。
- S2-2 多尺度持久性：`reports/card_axis_multiscale_persistence_v1.md`；覆盖率不达标，终止路线。
- A1-0 路径选择：`reports/card_axis_skeleton_path_selection_a1_feasibility_v1.md`。
- Skeleton-mid Next Phase 0/1：`reports/skeleton_mid_next_preflight_v1.md`、
  `reports/card_axis_skeleton_graph_reconstruction_p1_v1.md`。
- P2-A0/P2-A1a 路径段：`reports/card_axis_skeleton_path_segments_p2a0_v1.md`、
  `reports/card_axis_skeleton_path_segments_p2a1a_v1.md`。
- P2-1B 反射 Chamfer 椭圆对照：`reports/card_axis_reflection_symmetry_p2_ellipse_control_v1.md`。
- B1 λ-MST Card 评价：`reports/card_axis_lambda_mst_b1_card_evaluation_v1.md`；
  仅 Fold 0 125 例描述性结果，不重开 B1。

**设计与综述（不列为已完成实验）**

- 跨孕周 Inpainting：`reports/cross_gestational_inpainting_feasibility_v1.md`；可行性/设计判断。
- Reference 轴迁移复盘：`reports/reference_axis_transfer_reassessment_literature_review_v1.md`。
- Card Axis 跨领域问题综述：`reports/card_axis_cross_domain_problem_solving_review_v1.md`。
- 局部轴向证据聚合设计：`reports/card_axis_local_axial_evidence_aggregation_design_v1.md`。
- OBB 信息利用综述：`reports/card_axis_obb_information_utilization_review_v1.md`。
- 研究机会综合：`reports/card_axis_research_opportunity_synthesis_v1.md`。

### 5.3 不纳入本轮实验索引的文件

- `reports/card_axis_mid_to_early_new_method_design_codex_v1.md`：明确为纯设计与文献工作，未运行训练、推理、几何实验或参数搜索；属于“仅设计”，不是已完成实验。
- `local/` 下病例级 CSV、UID、Mask、图像、图、日志、checkpoint 与内部映射：仅本地保留。
- Phase 16 的本地产物：`local/phase16/pred_mask_topological_quality_audit/`，含病例级标识，不进入公开 GitHub。
- M-Bridge：`local/m_bridge/`；CSAP-A M0：`local/csap_m0/`；BFA-0：`local/bfa0/`；DMA-01：`local/dual_geometry_mechanism_audit/`。
- 如需核对 Phase 17 的本地产物路径，应以 `local/phase17/` 的实际内容为准；本索引只引用公开报告，不上传本地病例级文件。
- 根目录 `scripts/` 下 20–25 号脚本与已知 JT 归档重复，不因本索引再次归档。

## 6. 当前阶段

**历史实验归档，等待整体研究路线重构。**

本索引只整理已经完成的实验事实、停止条件与评价边界；不新增科学推断，不提出下一阶段实验计划，也不替代任何详细报告。后续路线由另一个对话负责。
