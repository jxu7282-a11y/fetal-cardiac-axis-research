# DARL：文献调研、历史排重与单折 Pilot 设计 v1

**日期：** 2027-01-01
**边界：** 仅研究/设计；GPU 0、无训练、无推理、External 853 封存。
**结论：** **CONDITIONAL GO**。DARL 有真实架构差异，但须先证明冻结 SEL-L 区域特征存在超越几何-only 基线的残差信号。

## 0. 仓库核验

- Branch `main`；HEAD = `origin/main` = `75c054de0c0c45d0520481aedaff28f395ed3feb`（`git fetch origin` 成功）。
- 原有 staged `M` 3 文件、`UU` `docs/project/README_项目文档索引.md` 及 `experiments/SEL_ENC/` 等未跟踪文件均未触碰；提交仅含本报告，使用独立临时 index，不 push。
- SEL-L 核验：早孕 2D `PlainConvUNet`（8 stage，32→512）；每例使用其 OOF fold 的 `checkpoint_best.pth`，不使用 HET-Merged 权重。E0 = SEL-L 预测 Mask 的固定 OBB Card + Hull Reference；621 内部 OOF：Ref `2.2677°`、Card `2.4183°`（616/621）、Full `2.7659°`（616/621）；outer Fold 1：Ref `2.0157°`、Card `2.4435°`、Full `2.7743°`（Ref 124/124，Card/Full 122/124）。
- 传递证据：2027-01-01 Reference→FullAngle 分析显示，Reference 改善病例中 25.9% Full 反而恶化；固定 Card 误差 `<1°` 时条件失败率 6.2%，`≥5°` 时升至 58.2%。这支持联合建模，但该报告建议的几何-only 联合细化器尚未实现，必须作为 DARL 对照。

## 1. 专项文献（8 篇）

| 方向 | 文献 | 核心机制 | 对 DARL 的意义 |
|---|---|---|---|
| A | Li 2020, ECCV [1] | 解剖 landmark 构图，自适应拓扑 + cascaded GCN，联合视觉与形状特征 | 支持结构间关系学习；但面向坐标点，不处理 180° 双轴 |
| A | Chen 2026, Med Phys [2] | 共享 encoder + 双 decoder；多尺度 ITFF 双向 channel attention；边界梯度约束 landmark | 最接近 DARL；**全文不可得，细节仅据正式摘要，内部实现 UNKNOWN** |
| B | Zhou 2020, IEEE TIP [3] | OM-Net：共享/任务专用参数，前序任务预测引导后序任务通道注意力 | 支持跨任务引导，但为**单向 coarse→fine** |
| B | Kim 2023, MICCAI-W [4] | CTAN：encoder cross-direction attention + bottleneck 双向 cross-task attention | 直接支持双向 query/key/value 任务交互，而非 concat+conv |
| B | Al Shafi 2026, arXiv [5] | BTI-Net：每个 decoder 层级双向 TIM；Seg↔Clf 门控交互；UPA 实例级门控 | 支持“双向交互 + gating 防污染”；预印本，任务为分割/分类 |
| C | Chen 2018, ICML [6] | GradNorm 动态平衡任务梯度范数/训练速度 | 解决量级失衡，不解决方向冲突 |
| C | Yu 2020, NeurIPS [7] | PCGrad 将冲突梯度投影到另一任务法平面 | 仅在实测到方向冲突时使用 |
| C | Liu 2021, NeurIPS [8] | CAGrad 最大化邻域内最差任务改善，平衡平均与单任务损失 | 可作为 PCGrad 后续备选 |

**综合：** 结构关系图、双向任务注意力和门控均有正式文献支持；但没有文献直接证明“胎儿心脏双轴 feature-level 双向交互”有效，故仅支持“值得检验”。

## 2. 历史机制排重

| 历史方法 | 已实现机制 | 与 DARL 的边界 |
|---|---|---|
| M1/M1.1 | 共享分割 Decoder 挂两个独立 Card/Reference 辅助头；推理忽略 | 无交互、无多尺度任务 Adapter/Hull 锚定；仅作 E1 对照 |
| ACRAN v1.1 | ID1↔ID6 双向 cross-attention，B0 锚定投票 | 交互仅在 Reference 内部两结构，无 Card 路径 |
| DAMR/AFR/PSF/REG/SCP | Reference-only 注意力、坐标帧、点集/概率模型，均 NO-GO | 无 Card 分支，不重复 |
| HAIL/HAIL-G | 原始 B-mode 局部窗 + Hull 锚定；五折仍近常数修正，NO-GO | Reference-only，不重复 |
| SideHead Spatial/MultiScale | HET-Merged 中孕左右成员辅助监督；五折/External 无显著增益 | 分割辅助监督，非双轴交互 |
| HET-Merged 双线/解耦 | 固定 SEL-L Card + HET-Merged Hull 离线组合 | 输出级组合，无联合特征学习；HET 不用于 DARL 初始化 |
| REF_AXIS_ANATOMY_TRANSFER P1–P3 | HET 关系蒸馏、七类 Token、ACRAN Adapter；全 NO-GO；P4 未启动 | Reference-only，无 Card 路径 |
| Reference→FullAngle 分析 | 建议几何-only 有界 Card–Reference 联合细化器；尚未实现 | 与 DARL 动机重叠，但无 SEL-L 特征 Adapter/双向 cross-attention；必须作为外部对照 |

**排重结论：全仓没有已实现的 Card↔Reference 双向特征交互。** 现有 cross-attention 只有 ACRAN 的 ID1↔ID6（均在 Reference 内）；双轴方法只有独立头或输出级组合。DARL 的 E2 有真实创新空间。

## 3. DARL 核心架构（冻结）

1. **输入与基线：** 冻结 SEL-L 五折 OOF 预测 Mask 与 Decoder Stage 3/4/5 特征（256/128/64 通道，96×96 网格，共 448 维；已有 `local/reference_transfer_v1/features_v1` 缓存）。`Card0` = SEL-L 固定 OBB Card 轴；`Ref0` = SEL-L Hull-centroid Reference 轴（E0 = SEL-L + Hull）。推理不使用 GT/医生输入，HET-Merged 不参与。
2. **任务专用表示：** 对 Card `{ID4,ID5}`、Reference `{ID1,ID6}` 分别做 mask-conditioned 2×2 区域池化；每结构每 Stage 4 Token，3 Stage 共 24 Token/任务。Token = Stage 特征 + 6 维空间几何（绝对位置、相对质心偏移、局部面积、归一化半径）+ Stage/结构 embedding。两任务使用独立 Stage-specific Adapter：`LN → Linear(C_s+6,128) → GELU → Linear(128,128)`。
3. **Gated Bidirectional Cross-Task Attention（GB-CTA）：** 1 层、4 heads、`d=128`；显式计算 Card→Reference 与 Reference→Card 两方向 cross-attention，并在 logits 中加入相对位置/距离/方向解剖关系 bias。每方向消息乘 Token 级 gate `sigmoid(MLP([self,message,mask_quality]))`（bias 初始 `-2`），随后 residual + LN + 任务专用 FFN，防止错误预测污染另一任务。
4. **输出与初始化：** 任务 attention pooling 得 128 维描述符，拼接基线双角向量与 10 维几何，经末层零初始化 MLP 输出有界残差 `Δ∈[-8°,+8°]`；`θ_C=wrap(Card0+Δ_C)`，`θ_R=wrap(Ref0+Δ_R)`，Full Angle 由官方几何函数计算。epoch 0 严格复现 E0。
5. **Full Angle 约束：** `fixed_gt_v1.csv` 1474 例中 `manual_full_angle` 与 `acute(manual_card_axis,manual_ref_axis)` 最大差 `6.4e-14°`，故 Full Angle 是派生标签，**不是独立监督**。E3 仅作为低权重几何一致性项，检验联合梯度是否改善传递。

## 4. 与 SEL-L 的关系及训练策略

- 冻结 SEL-L Encoder/Decoder/分割头、Card0、Hull Ref0 与输入缓存；仅训练新增 Adapter、GB-CTA、pooling 和双轴残差头。Adapter/cross-attention 随机初始化，残差头零初始化。
- Loss：`L_C=1-dot(u_C,u_C*)`、`L_R=1-dot(u_R,u_R*)`（双角向量，180° 周期）；`L_reg=0.01(Δ_C²+Δ_R²)`；E1/E2 为 `0.5(L_C+L_R)+L_reg`，E3 再加 `0.2 SmoothL1(F_pred,F_gt)`。
- AdamW lr `1e-3`、wd `0.01`、cosine、grad clip `1.0`、batch 16、seed 42、最多 80 epoch、patience 12。
- 首轮不用 PCGrad/CAGrad/GradNorm；记录共享 GB-CTA 参数上 `L_C/L_R` 梯度余弦，仅在实测明显方向冲突后再考虑 PCGrad/CAGrad。

## 5. 最小消融（4 组）

| 组别 | 设计 | 参数量 | 科学问题 |
|---|---|---:|---|
| E0 | SEL-L + Hull 固定基线 | 0 | 对照 |
| E1 | 独立 Card/Reference Adapter + 独立双轴残差头 | 259,202 | 任务解耦/区域特征本身是否有价值；E2 的 matched control |
| E2 | E1 + GB-CTA | 592,138 | 双向解剖关系交互是否有额外价值（核心新增） |
| E3 | E2 + Full Angle 几何一致性监督 | 592,138 | 冗余但耦合的几何目标是否改善联合优化 |

判定：E2>E1 才说明交互有价值；E1/E2 不优于 E0 则停止特征分支；E3≈E2 则删除 Full Angle 项；E2 还须优于几何-only 联合细化器，否则不能归因于特征级关系学习。

## 6. 单折 Pilot 预注册

- **划分：** outer Fold 1（124）、inner Fold 2（124）、train Fold 0/3/4（373）；outer 不参与选模，External 853 封存。
- **选模：** inner Fold 2 Full Angle MAE 为主、Reference MAE 为 tie-breaker；epoch 0 身份检查 `<1e-6°`。Ref 有效 124/124，Full 122/124（2 例冻结 Card 无效）。
- **评价：** Ref/Card/Full 的 MAE、MedAE、P95、>10°/>20°、有效率、改善/恶化数、配对 Bootstrap 10,000/seed 42；医生比较留待外部阶段按官方协议。
- **GO 门槛：** E2−E1、E2−E0 的 Full MAE 均 `≤-0.05°` 且 CI 上界 `<0`；Card/Ref Δ 上界 `<+0.05°`、>10°/>20° 不增加；E3−E2 Full `≤-0.05°` 且 CI 上界 `<0` 且单轴不退化；E2 优于几何-only 联合细化器、无额外无效病例。
- **限制：** 复用 SEL-L OOF 特征存在 frozen-OOF stacking；Pilot GO 后、扩五折前须审计或消除该依赖。

## 7. 决策门控

| 问题 | 结论 |
|---|---|
| A 与历史实质差异 | **是**：无 Card↔Reference 双向特征交互；E2 为新机制 |
| B 文献支持 | **部分支持**：结构关系、双向交互、门控有正式文献；无直接双轴角度证据 |
| C SEL-L 特征是否足够 | **是**：Stage 3/4/5 的 448 维特征 + 预测 Mask 足够 |
| D 双向 Cross-Attention 是否优于简单融合 | **值得检验但不可预设**：须由 E2−E1 直接归因，并加 gating |
| E Full Angle 是否提供额外信息 | **否**：非独立标签；仅可能提供耦合梯度，保留低权重 E3 消融 |
| F 保留几组 | **4 组：E0/E1/E2/E3** |
| G 是否进入 GPU Pilot | **CONDITIONAL GO**：先在 inner fold 完成冻结 SEL-L 区域特征残差探针，证明 Card/Reference 有超越 E0 与几何-only 基线的信号；通过后启动 E0–E3 单折 Pilot |

## 8. 参考文献

- [1] Li W, et al. Structured Landmark Detection via Topology-Adapting Deep Graph Learning. ECCV 2020, LNCS 266–283. DOI `10.1007/978-3-030-58545-7_16`; arXiv:2004.08190.
- [2] Chen H, Liu Z, Hu C. Joint segmentation and landmark detection for cardiac MRI with multi-scale inter-task feature fusion and gradient-bridged anatomical constraints. Medical Physics 2026. DOI `10.1002/mp.70726`. (Full text UNKNOWN)
- [3] Zhou C, et al. One-Pass Multi-Task Networks With Cross-Task Guided Attention for Brain Tumor Segmentation. IEEE TIP 29:4516–4529, 2020. DOI `10.1109/TIP.2020.2973510`; arXiv:1906.01796.
- [4] Kim S, Purdie TG, McIntosh C. Cross-Task Attention Network: Improving Multi-task Learning for Medical Imaging Applications. MICCAI 2023 Workshops, LNCS 119–128. DOI `10.1007/978-3-031-47401-9_12`; arXiv:2309.03837.
- [5] Al Shafi A, et al. BTI-Net: Bidirectional Decoder-Level Task Interaction via Uncertainty-Aware Gating for Multi-Task Medical Image Analysis. arXiv:2606.29102, 2026.
- [6] Chen Z, et al. GradNorm: Gradient Normalization for Adaptive Loss Balancing in Deep Multitask Networks. ICML 2018; arXiv:1711.02257.
- [7] Yu T, et al. Gradient Surgery for Multi-Task Learning. NeurIPS 2020; arXiv:2001.06782.
- [8] Liu B, et al. Conflict-Averse Gradient Descent for Multi-task Learning. NeurIPS 2021; arXiv:2110.14048.
