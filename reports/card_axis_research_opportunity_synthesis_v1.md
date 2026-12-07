# Card Axis 研究机会综合与下一阶段建议 v1

**日期：** 2026-12-05
**性质：** 文献综合、历史实验去重与研究机会排序；**未训练、未推理、未使用 GPU、未启动任何实验**。
**输入报告：** `reports/card_axis_obb_information_utilization_review_v1.md`、`reports/card_axis_cross_domain_problem_solving_review_v1.md`。
**历史依据：** `reports/experiment_archive_index_v1.md`、`reports/card_axis_historical_method_audit_v1.md`、`reports/card_axis_dual_geometry_mechanism_audit_v1.md`、`reports/card_axis_M06_cross_domain_methods_v1.md`、`reports/card_axis_radon_transform_v1.md`、`reports/card_axis_image_information_feasibility_v1.md`、`reports/card_axis_adaptive_radius_v1.md`、`reports/card_axis_multiscale_persistence_v1.md`、`reports/card_axis_orientation_lifted_geodesic_feasibility_v1.md`、`reports/card_axis_skeleton_mid_failure_case_audit_v1.md`。
**数据边界：** 不修改 GT、Pred、Fold、Manifest、checkpoint；不使用外部/前瞻测试选参；不把医生 GT 构造为推理输入。

---

## 0. 一句话结论

**历史实验真正否定的不是“所有新方向”，而是“仍在 OBB 邻域换形态估计器、把全局角度监督挂在旁支、或把单一骨架路径当成新方向源”。** 目前最值得继续的机制不是继续修 OBB，而是：

1. 用**局部方向证据对 Card 直线参数投票**（PVNet 思路），绕开端点/OBB 角点假设；
2. 用**跨 ID4/ID5 的有限支持场**学习分离区域之间的关系（PAF 思路），但监督必须是方向/支持带，不是医生端点；
3. 用**OBB 条件化的局部特征读取**（S²A-Net / RoI Transformer），把 Pred OBB 从后处理输入变成特征采样条件。

前两项直接针对“Card 轴几何定义与 OBB 长轴不一致”的约 3° 地板；第三项更偏表征改进，成本更高，优先级最低。

---

## 1. 历史证据的共同结构

### 1.1 已确认的事实

- **Card 是主要误差轴。** GT Mask 下 Card OBB 约 3.0°；即使把 ID4/ID5 替换为 GT，Full Angle 也没有显著改善。换 PCA/Ellipse/Trimmed-PCA/Union OBB/M04/M05 均未突破约 3°。
- **OBB 失败的主信号是两侧方向冲突，不是单侧权重。** DMA-01 显示 OBB 依赖 ID4/ID5 两侧共同延展；两侧长轴夹角与 OBB 误差相关，单侧权重份额与误差几乎无关。
- **Skeleton-mid 是 OBB 的局部纠错，不是独立方向源。** 它在回顾性/多中心有平均改善，但前瞻未复现；骨架断裂可导致 57.83° 级失败；与 OBB 轴差中位仅 1.34°。
- **M01 Radon 是无监督 argmax 近似，不是论文的监督回归。** 联合 Radon 在 125 例上 16.177°/22.061°，显著更差；逐区域 Radon 3.027° ≈ OBB。该结果不能外推为“所有 Hough/Radon 学习式方法无效”。
- **Phase 17/M06 的 Tensor Voting 与 OBB 相关 0.997，MAE 更差；AOF/Ridge/SCF 在当前二维数据和定义下没有形成可用方向输出。** 这否定了“在现有几何对象上继续增加传统投票/脊线算子”的路线，但没有否定“直接对直线参数做学习式投票”。
- **M1.1 证明角度可学，但全局角度辅助头不改变临床终点。** 方向监督必须进入空间化、可被几何后处理消费的中间表示，而不是旁支全局向量。
- **S2-1/S2-2 否定了半径比例搜索与多尺度骨架持久性作为主线；OLG-0 证明当前 4D 实现退化为固定尺度/固定方向的二维走廊路径。** 这些结果约束了新提案不能只是“再扫一个半径/尺度/路径”。
- **C1 原始图像结构张量直接估计或修正 OBB/Skeleton 均无增益。** 这约束了“用原始图像纹理直接回归 Card”的路线，但不等于“方向场监督 + 参数空间聚合”也无效。

### 1.2 历史失败的三种类型

| 类型 | 例子 | 新提案必须避免什么 |
|---|---|---|
| 几何对象选错 | Union OBB、质心连线、GVD 作为整体方向、Skeleton-mid 当作室间隔 | 不能把“两心之间的连线/中轴”直接当成 Card 轴 |
| 原论文机制被简化 | M01 Radon argmax、M02 旋转不变分类器改成保留相位 c2、Skeleton-mid 用 ID6 走廊代替室间隔 | 不能把“换实现形式”说成“新机制” |
| 有信息但只能局部使用 | M02/M04/M05/Skeleton-mid 与 OBB 高相关 | 必须先证明与 OBB 独立，再谈 MAE |

---

## 2. 五篇论文与历史实验的机制去重

### 2.1 DHT vs M01 Radon

**是否数学机制重叠：部分重叠于“参数空间方向响应”，但实质不同。**

- M01：二值 Mask → 固定 Radon 投影方差/峰值 → argmax；无监督、无参数空间上下文、无多尺度深度特征。
- DHT：CNN 深度特征 → 沿候选直线聚合到 `(θ,r)` → 参数空间卷积 → 高斯化 GT 参数图交叉熵 → 峰值反变换。
- **新信息表示：** DHT 引入 `C` 维参数空间特征场和可学习上下文；M01 只有一维标量响应曲线。
- **能否用现有 GT 监督：** 可以，但只能可靠监督 `θ`；`ρ` 对无方向 Card 线没有稳定解剖意义，必须边缘化或弱约束。
- **需要新增标注/假设：** 不需要端点；若强行监督 `ρ`，会引入“医生线位置有解剖意义”的不合理假设。
- **结论：** DHT 提供了 M01 尚未研究的“可学习参数空间聚合”，但只有在保留 `θ` 监督、避免 `ρ` 歧义时才是新机制；否则只是 Hough 版 argmax。

### 2.2 PAF vs OLG / Skeleton-mid / GVD

**是否数学机制重叠：不重叠。**

- PAF：肢体支持带内单位向量场 + 线积分关联分 + 二分匹配；学习“两个局部结构是否由同一方向连接”。
- OLG-0：在 `(x,y,s,θ)` 空间做 Fast Marching 路径；当前实现没有利用尺度/方向维，且路径与 Skeleton-mid 轴差中位 0.40°。
- Skeleton-mid：固定 ID6 走廊 → 骨架 → 中段 TLS；是单一空间路径。
- GVD：ID4/ID5 距离等值线；是几何轨迹。
- **新信息表示：** 迁移到 Card 后的“有限支持带方向场”是空间化、可学习的二维/四维中间表示；OLG/Skeleton/GVD 都不是学习式方向场。这里的支持带是对 PAF 肢体支持区域的 Card 重定义，不是原论文对象。
- **能否用现有 GT 监督：** 可以，但必须用 Card 方向构造有限支持带标签，不能用医生端点作为 PAF 的 `x_{j1},x_{j2}`。无方向直线要用双角/对称表示，避免 `±θ` 歧义。
- **需要新增标注/假设：** 不需要新医生标注；需要明确“支持带宽度/长度”是设计参数，不是解剖标注。若支持带设计成“连接两心质心”，会与历史质心连线错误同源。
- **结论：** PAF 是真正的新机制，但监督设计是最大风险；它应学习“方向一致性”，而不是“两心之间的连线”。

### 2.3 PVNet vs Tensor Voting / M01 / OBB

**是否数学机制重叠：与 Tensor Voting 不重叠；与 M01 的“方向直方图”有表面相似，但聚合方式不同。**

- PVNet：每像素预测到关键点的单位向量 → 随机两像素射线交点生成假设 → 所有像素投票 → 均值/协方差。
- Tensor Voting：局部张量/方向场扩散，强调连续性与曲率。
- M01：全局投影统计 + argmax。
- OBB：区域外接矩形长轴加权。
- **新信息表示：** PVNet 迁移后可改为“每像素方向 → 直线参数 `(θ,ρ)` 假设投票”，不需要关键点；这是历史没有的“参数假设聚合”。
- **能否用现有 GT 监督：** 可以只用病例级 Card 角做弱监督（所有 ID4/ID5 边缘像素赋同一轴向标签），或用可微 soft-argmax 端到端训练；不需要医生端点。
- **需要新增标注/假设：** 不需要关键点/端点；需要接受“像素方向弱标签”是派生监督，不是原始 GT。不能把 OBB 角点当解剖锚点。
- **结论：** 这是最接近“直接降低 Card MAE”的新机制，且可以用现有数据实现；主要风险是弱监督和无方向直线的峰歧义。

### 2.4 S²A-Net vs 已有几何后处理

**是否数学机制重叠：不重叠。**

- 历史 OBB 后处理：从 Mask 算 OBB 长轴，再做加权/融合/选择。
- S²A-Net 迁移：用 Pred OBB 决定网络在哪些位置采样特征；OBB 是**采样条件**，不是最终方向。
- **新信息表示：** 局部旋转坐标系中的深度特征；历史没有。
- **能否用现有 GT 监督：** 可以；分割监督来自 GT Mask，Card 监督来自正式 Card GT。训练/推理必须都用 Pred OBB 或对 GT OBB 加扰动，避免 condition shift。
- **需要新增标注/假设：** 不需要新标注；但需要接受“OBB 是心脏局部坐标的近似”，且心脏不是刚体。
- **结论：** 机制新，但若最终仍只回归 OBB 长轴，则只是更贵的 OBB 复现；必须让采样特征利用 OBB 之外的证据（边缘、ID6 中间区域、原始超声）。

### 2.5 RoI Transformer vs S²A-Net

**不能归为同一种方法。** S²A-Net 是单阶段、密集特征、解析 offset 的 AlignConv；RoI Transformer 是两阶段式 HRoI → RRoI → 旋转位置敏感 RoI Align，且后续回归绑定 RRoI 坐标系。前者适合“用 Pred OBB 条件化密集特征”，后者适合“为 ID4/ID5/ID6 建立局部旋转 RoI 特征”。两者都不直接解决 Card 轴定义问题，更多是表征改进。

### 2.6 去重总表

| 新机制 | 与历史最接近 | 是否只是换实现 | 是否引入新信息表示 | 现有 GT 可否直接监督 | 是否需要新标注/解剖假设 |
|---|---|---|---|---|---|
| DHT 可学习参数空间聚合 | M01 Radon | 若只做 Hough argmax，是；若保留参数空间监督/上下文，不是 | 是：`C` 维 `(θ,ρ)` 特征场 | `θ` 可以直接监督；`ρ` 不可靠 | 不需要端点；需避免 `ρ` 解剖假设 |
| PAF 跨区域支持场 | OLG/Skeleton/GVD | 否 | 是：支持带方向场 | 可用 Card 角构造双角支持带标签 | 不需新标注；支持带几何是设计假设 |
| PVNet 直线参数投票 | Tensor Voting/M01 | 否（若投 `(θ,ρ)` 假设）；是（若只做方向直方图） | 是：像素方向 → 参数假设 | 可用病例级角弱监督 | 不需关键点；需接受弱标签 |
| S²A-Net OBB 条件采样 | 现有 OBB 后处理 | 否 | 是：局部旋转坐标系特征 | 可以 | 不需新标注；OBB 是近似坐标 |
| RoI Transformer 旋转 RoI | 现有 OBB/区域特征 | 否 | 是：RRoI 特征 | 可以 | 不需新标注；需处理 HRoI/RRoI 匹配 |

---

## 3. 研究机会排序

排序依据：降低 Card MAE 的潜在价值、与历史实验的差异、现有数据和标注适配、可验证性、实施成本。以下只列三个方向，不启动实验。

### 方向 1：无关键点的 Card 直线参数投票（PVNet 机制）

**核心假设：** Card 轴误差的一部分来自“先分别估计 ID4/ID5 的 OBB 长轴，再加权融合”这一几何对象选择；如果让 ID4/ID5 的边缘/局部方向证据直接投票给无方向直线参数 `(θ,ρ)`，可以绕过 OBB 长轴与医生 Card 线之间的定义差异，降低 Card MAE 尾部。

**与历史实验的实质区别：**

- 不是再换一个 OBB/PCA/Ellipse 估计器；
- 不是 Tensor Voting 的张量扩散；
- 不是 M01 的全局投影 argmax；
- 不定义解剖端点或 OBB 角点，投票目标是直线参数/角度。

**对应原始论文：** PVNet（Peng et al., CVPR 2019），§3.1 像素级投票、Eq. (1)-(4)、Table 1 关键点选择/遮挡消融。

**数学/网络机制：** 对每个 ID4/ID5 边缘像素 `p`，预测轴向单位方向 `u(p)`（双角表示，避免 `±u` 歧义）；每个像素投票给经过 `p`、方向为 `u(p)` 的直线参数 `(θ,ρ=p·n(θ))`。在 `(θ,ρ)` 空间累积票数，用 RANSAC/峰值/均值-协方差聚合。可以只用 `θ` 直方图（边缘化 `ρ`）以降低位置歧义。

**现有数据是否足够：** 足够做单折可行性验证。Pred Mask 提供边缘，原始图像可选；正式 Card GT 提供病例级角监督。像素方向没有原始 GT，需用 Card 角构造弱标签或用可微投票端到端训练，必须在报告中明确这是派生监督。

**预期解决的误差来源：** OBB 两侧方向冲突导致的尾部误差；ID4/ID5 碎片/局部遮挡；OBB 长轴与医生 Card 线定义不一致的约 3° 地板；对单侧 OBB 错误的敏感性。

**最小验证实验：** Fold 0 训练/验证；冻结分割特征或轻量方向头；像素方向弱监督 + 参数空间投票；对照 OBB、M01、全局平均方向头、Tensor Voting。主指标 Card MAE；报告 Full Angle MAE、P95、Acc@5°、有效样本数、与 OBB 的双角相关。预注册：若 Card MAE 无显著改善或与 OBB 相关 >0.98，停止。

**主要失败风险：** 像素方向弱标签可能把 OBB 误差带入；`ρ` 峰可能被 ID6/胸腔边缘主导；RANSAC 成本高；无方向直线峰歧义；最终退化为全局方向统计。

**计算与开发成本：** 中等。可在冻结特征上做小头 + CPU/单卡投票原型；若端到端训练分割编码器，成本显著上升。建议先做冻结特征探针，不重训 nnUNetv2。

**优先级判断：** **最高。** 它最直接针对 Card MAE，且不依赖端点/OBB 角点；现有数据可支持；与历史 M01/Tensor Voting/OBB 有明确机制差异。

---

### 方向 2：ID4–ID5 有限支持带方向场（PAF 机制）

**核心假设：** ID4 与 ID5 是分离区域，但它们之间的有限支持带内存在可学习的局部方向一致性；用 PAF 式支持场和线积分可以比 OBB 加权更好地表达“两侧心肌共同定义的 Card 轴”，尤其能改善两侧方向冲突病例。

**与历史实验的实质区别：**

- OLG-0 是 4D 路径规划，PAF 是学习式二维方向场 + 线积分；
- Skeleton-mid 是单一骨架路径，PAF 是区域支持场；
- GVD 是距离等值线，PAF 是方向一致性；
- 不是 M1.1 的全局角度辅助头，因为输出是空间化支持场，参与最终几何聚合。

**对应原始论文：** OpenPose PAF（Cao et al., CVPR 2017），§2.2-2.4，Eq. (8)-(14)，Table 1/2。

**数学/网络机制：** 在 ID4/ID5 之间构造有限支持带；带内每像素预测轴向单位向量（双角表示）；用沿候选线段的积分/加权一致性得到跨区域关联分；最终由支持带方向场聚合 Card 角，或作为 OBB 的关系项。关键不是“连接两心质心”，而是“支持带内方向一致”。

**现有数据是否足够：** 足够做单折可行性验证。ID4/ID5 Mask 可定义支持带；Card GT 角可构造带内方向标签；不需要医生端点。支持带宽度/长度是设计参数，必须只用训练 Fold 选择。

**预期解决的误差来源：** 两侧 OBB 方向冲突；ID4/ID5 分离且共享边界不存在；局部遮挡/碎片；OBB 依赖单侧延展的尾部失败。

**最小验证实验：** Fold 0；用 GT Card 角构造双角支持带标签；训练轻量方向场头；推理用 Pred Mask 的支持带积分；对照 OBB、Skeleton-mid、无学习的支持带方向统计、PAF 不用跨区域支持带。主指标 Card MAE；报告 Full Angle、P95、Acc@5°、与 OBB 相关。预注册：支持带设计只在训练 Fold 选择；若与 OBB 相关 >0.98 或无显著改善，停止。

**主要失败风险：** 支持带设计可能把 ID6/背景误当证据；医生 Card 角与“两心连接方向”可能接近垂直；无方向符号歧义；若只输出全局角，退化为 M1.1；若支持带退化为单一路径，与 OLG/Skeleton 重叠。

**计算与开发成本：** 中等偏低。二维方向场头 + 支持带积分可在冻结特征上完成；不需要新标注；比方向 1 更容易实现，但潜在增益更依赖支持带设计。

**优先级判断：** **第二。** 机制新、数据适配好、成本可控；但监督构造风险高于方向 1，且历史 P0/P1 已证明“两区域之间”不是简单几何关系，必须用方向场而非质心连线。

---

### 方向 3：Pred OBB 条件化的局部特征读取（S²A-Net / RoI Transformer 机制）

**核心假设：** 现有 OBB 不必只用于最终角度融合；把 Pred OBB 作为 ID4/ID5/ID6 局部特征的采样坐标系，可以减少轴对齐卷积把相邻结构/背景混入，从而让方向头利用更干净的心肌边缘和 ID6 中间区域证据。

**与历史实验的实质区别：**

- 历史 OBB 后处理是“从 Mask 算方向”；这里是“用 OBB 决定网络在哪里读特征”；
- S²A-Net 的 AlignConv 是解析几何采样，不是可学习 deformable offset；
- RoI Transformer 是 RRoI 学习 + 旋转 RoI Align，不能与 S²A-Net 混为一谈；
- 不与 Skeleton-mid 重叠：后者是 ID6 走廊骨架，前者是区域局部坐标特征。

**对应原始论文：** S²A-Net（Han et al., IEEE TGRS 2021），§III-B，Eq. (3)-(4)，Table III/IV；RoI Transformer（Ding et al., CVPR 2019），§3.1-3.2，Eq. (1)-(4)，Table 1/4。

**数学/网络机制：** 用 Pred OBB `(x,y,w,h,θ)` 定义旋转采样网格；S²A-Net 式 AlignConv 直接算 `3×3` 采样偏移，或 RoI Transformer 式 RRoI + 旋转位置敏感 RoI Align 提取局部特征；再接方向头/几何后处理。

**现有数据是否足够：** 足够做冻结特征探针。Pred Mask 可计算 Pred OBB；原始图像/编码器特征可用；Card GT 可监督方向。训练/推理必须都用 Pred OBB 或对 GT OBB 加扰动，不能用 GT OBB 作为推理输入。

**预期解决的误差来源：** ID4/ID5 边缘被轴对齐卷积污染；ID6 中间区域方向关系被旋转混淆；小目标/碎片区域的局部特征不稳定。

**最小验证实验：** Fold 0；冻结现有分割编码器；在某一层加轻量 AlignConv 或旋转 RoI 读取分支；对照轴对齐 RoI、无 OBB 条件、同参数量方向头；主指标 Card MAE；报告 Full Angle、P95、Acc@5°、与 OBB 相关。预注册：若只复现 OBB 长轴或与 OBB 相关 >0.98，停止。

**主要失败风险：** Pred OBB 错误会放大采样误差；心脏非刚体，OBB 不能表达弯曲；旋转采样可能破坏预训练特征；最终仍只回归 OBB 长轴，成为更贵的 OBB 复现；计算/实现成本高于前两项。

**计算与开发成本：** 中高。需要改网络结构/训练流程；若重训分割编码器，成本显著。建议只做冻结特征探针，不替换 nnUNetv2 主干。

**优先级判断：** **第三。** 机制新，但更偏表征改进，离“降低 Card MAE”更远；历史已多次证明“新特征但最终仍落在 OBB 邻域”没有增益。它适合作为方向 1/2 的后备，而不是首选。

---

## 4. 三个方向的比较

| 维度 | 方向 1：直线参数投票 | 方向 2：支持带方向场 | 方向 3：OBB 条件特征 |
|---|---|---|---|
| 主要论文 | PVNet | PAF | S²A-Net / RoI Transformer |
| 直接针对 Card 定义地板 | 强 | 中强 | 弱到中 |
| 与 OBB 的独立性 | 高（不把 OBB 当目标） | 中高（支持带可独立于 OBB） | 低到中（OBB 是采样条件） |
| 现有 GT 直接监督 | 病例级角可弱监督 | 病例级角可构造支持带标签 | 病例级角 + 分割 GT |
| 需要新增端点 | 否 | 否 | 否 |
| 主要风险 | 弱监督/峰歧义 | 支持带设计/符号歧义 | OBB 误差放大/最终仍复现 OBB |
| 开发成本 | 中 | 中低 | 中高 |
| 推荐顺序 | 1 | 2 | 3 |

---

## 5. 下一阶段建议

### 5.1 先做什么

1. **先做方向 1 的“离线可行性审计”**：不训练网络，先用 Pred Mask 边缘 + GT Card 角构造像素方向弱标签，检查 `(θ,ρ)` 投票峰是否稳定、是否与 OBB 独立、是否在两侧冲突病例上有潜在优势。该审计只使用训练 Fold，评价 Fold 0 只作探索，不碰外部/前瞻。
2. **再做方向 2 的支持带几何审计**：检查支持带宽度/长度是否会把 ID6/背景纳入，是否与“两心质心连线”混淆；只用训练 Fold 选参数。
3. **方向 3 暂缓**：除非方向 1/2 证明“局部特征读取”是瓶颈，否则不建议先改网络结构。

### 5.2 不做什么

- 不再增加 OBB 修正器/PCA/Ellipse/Union OBB/M04/M05 变体；
- 不再搜索 Skeleton 半径/多尺度持久性/4D 路径参数；
- 不把 M1.1 式全局角度辅助头作为主方法；
- 不用医生端点构造推理输入；
- 不用外部/前瞻测试选参；
- 不因为“与 OBB 相关高但 MAE 略好”就宣称新机制。

### 5.3 预注册门槛

任何方向进入正式实验前，必须先满足：

1. **独立性：** 与冻结 OBB 的双角相关不能 >0.98；否则判为 OBB 改写。
2. **可复核性：** 输入只来自 Pred Mask/原始图像/训练 Fold 监督；医生 GT 只用于评价或训练监督，不作为推理输入。
3. **有效性：** Card MAE 的相对 OBB 配对差要有 95% CI；不能只看点估计。
4. **完整性：** 必须报告有效样本数、无效病例原因、Full Angle MAE、P95、Acc@5°；不能只报 Card 或只报均值。
5. **泛化边界：** 外部/前瞻只在方案冻结后评价一次；不参与方法选择。

---

## 6. 结论

历史实验已经把“在 OBB 邻域换几何估计器”“全局角度辅助头”“单一骨架路径”“传统张量/脊线算子”逐项排除。五篇论文中最值得迁移的不是“更多 OBB”，而是：

**用局部像素/区域方向证据直接投票或聚合到 Card 直线参数，让方向证据在空间上组织起来，并由正式 Card GT 监督。**

如果只允许选一个方向，选 **方向 1：无关键点的 Card 直线参数投票**。它最直接、最可用现有数据验证、与历史机制差异最大，也最符合“降低 Card MAE 而不是制造新的 OBB 修正方法”的原则。

**本轮只提出假设，不启动实验。**

---

## 7. 引用

1. Zhao K., Han Q., Zhang C.-B., Xu J., Cheng M.-M. *Deep Hough Transform for Semantic Line Detection.* IEEE TPAMI, 2021. DOI: `10.1109/TPAMI.2021.3077129`. arXiv: https://arxiv.org/abs/2003.04676. 官方代码: https://github.com/Hanqer/deep-hough-transform.
2. Cao Z., Simon T., Wei S.-E., Sheikh Y. *Realtime Multi-Person 2D Pose Estimation using Part Affinity Fields.* CVPR 2017. DOI: `10.1109/CVPR.2017.354`. arXiv: https://arxiv.org/abs/1611.08050. 官方代码: https://github.com/CMU-Perceptual-Computing-Lab/openpose.
3. Peng S., Liu Y., Huang Q., Zhou X., Bao H. *PVNet: Pixel-wise Voting Network for 6DoF Pose Estimation.* CVPR 2019. DOI: `10.1109/CVPR.2019.00404`. arXiv: https://arxiv.org/abs/1812.11703. 官方代码: https://github.com/zju3dv/PVNet.
4. Han J., Ding J., Li J., Xia G.-S. *Align Deep Features for Oriented Object Detection.* IEEE TGRS, 2021. DOI: `10.1109/TGRS.2020.3048274`. arXiv: https://arxiv.org/abs/2008.09397. 官方代码: https://github.com/csuhan/s2anet.
5. Ding J., Xue N., Long Y., Xia G.-S., Lu Q. *Learning RoI Transformer for Detecting Oriented Objects in Aerial Images.* CVPR 2019. DOI: `10.1109/CVPR.2019.00078`. arXiv: https://arxiv.org/abs/1812.00155. 官方代码: https://github.com/dingjiansw101/RoITransformer_DOTA.

**核验限制：** 本轮通过本地缓存的论文 PDF、官方仓库 README 和核心源码核对机制；由于运行环境网络受限，Crossref/部分在线页面未能实时访问。DOI 与官方代码链接均来自论文首页/官方 README；未把第三方复现称为官方实现。数据合同 `cardiac_axis_data_contract_v1.yaml` 在仓库根目录缺失，本报告未臆造其内容。
