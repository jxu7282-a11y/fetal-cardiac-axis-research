# 毕业论文后半部分研究设计：Single-source Domain Generalization 下的双轴条件解剖场反事实门控（DA-CFG）

**日期：** 2027-01-02  
**研究阶段：** 研究设计，未启动 GPU 训练  
**训练协议：** 仅 Retrospective 621 例；Single-source Domain Generalization（SSDG）  
**交付范围：** 本文件是唯一新增交付物；不新增代码、不复制历史结果、不修改既有实验  
**主要缩写：** DA-CFG = Dual-Axis-conditioned Counterfactual Field Gating

---

## 0. 结论先行

### 0.1 唯一推荐的主方案

推荐把毕业论文后半部分的主研究问题收缩为一个明确的机制问题：

> 在只能使用 Retrospective 621 例训练的条件下，能否通过在分割网络内部建立“胸腔应是一个由心脏、胸椎和肋骨共同支持且空间一致的解剖场”的先验，抑制多中心数据中局部纹理触发但解剖位置不合理的远端 ID6 假阳性，同时不牺牲 ID6 Recall 和 ID1–ID5？

为此提出唯一主方案 **DA-CFG（Dual-Axis-conditioned Counterfactual Field Gating）**。它不是再训练一个 SEL-L 变体，也不是增加一个角度辅助头，而是在 E0-R 2D `PlainConvUNet` 主分割通路上增加三个相互制约的机制：

1. **Leave-one-out 多类别解剖场先验：** 用 ID1、ID2、ID3、ID4、ID5 的预测语义和空间关系生成 ID6 解剖场先验，生成时不读取候选 ID6 证据，避免“ID6 自己证明自己”。
2. **单次、停梯度的双轴条件推理：** Card 轴由模型预测的 ID4/ID5 生成；Reference 先验轴由 ID1 与 leave-one-out 胸腔场先验生成；轴变量只用于条件化一次 ID6 场门控，最终 Reference 轴在门控之后计算，绝不回灌 ID6。推理时不输入医生 GT 角度。
3. **源域反事实困难负样本学习：** 只用训练折内部的 Retrospective 图像，合成“局部胸腔样外观、全局解剖位置错误”的反事实负区域，只监督场门控而不是像素分割头。它补足 Retrospective 621 中严格目标失败模式为 0/621、真实远端大块错误极少的监督缺口。

主方案以 **E0-R** 为合规主干：只用 Retrospective 621 从零训练。SEL-L 使用中孕期 HET-Merged Encoder Stage 0–2 初始化，按本轮“只允许 Retrospective 621 训练”的字面硬约束，SEL-L 不能作为新方法训练臂；只作为历史问题动机和冻结对照，不参与训练、超参数选择或本方法初始化。

### 0.2 唯一备选方案

若双轴条件推理分支没有增量，则退到 **CFH-FSG（Counterfactual Hard-negative Field Semantic Gating）**：

- 保留 leave-one-out 多类别解剖场先验；
- 保留源域反事实困难负样本学习；
- 删除 Card/Reference 双轴条件和双视图轴一致性项。

CFH-FSG 是 DA-CFG 的严格子集，不是新开一条平行路线。若 CFH-FSG 仍不能通过门槛，则停止本方向，不退回 HNBS、单原型/多原型、拓扑损失、ID6 Residual Head、局部上下文头或组件后处理换名路线。

---

## 1. 协议边界与不可违反约束

### 1.1 Single-source Domain Generalization 硬边界

| 项目 | 本轮允许 | 本轮禁止 |
|---|---|---|
| 源域训练 | Retrospective 621，冻结五折 | Multicenter 442、Prospective 411 参与训练 |
| 中孕期数据 | 本新方法不使用 | 把中孕预训练、联合训练或中孕 Encoder 初始化混入“只允许 Retrospective 621”的主方案 |
| 目标域数据 | 完全封存 | 多中心/前瞻无标签图像、目标域统计、目标域伪标签、域适应、TTA |
| 模型选择 | Retrospective 训练折/内层验证或预先固定规则 | 任何 External GT、External 预测或外部病例指标 |
| 推理输入 | 超声图像和模型自身生成的中间结果 | 医生 GT 角度、手工人线端点、External GT、目标域病例元数据 |
| 最终外部评价 | 冻结方案后一次性推理评价 | 按 Multicenter 结果回调阈值、改结构或重选 checkpoint |

### 1.2 临床终点边界

- 分割只是中间层；最终层是 **Full Angle MAE**。
- 本报告把 **Full Angle MAE（冻结 OBB Card + 冻结 B0 Reference）** 作为临床主终点；Card/Reference 是机制分解终点。
- `Skeleton-mid + Hull` 是历史已建立的几何组合，只能作为冻结敏感性分析，不在本设计中重新包装为创新，也不依据其结果反向修改门控。
- 所有指标分别报告 `N_valid`、无效原因、Ne/Po 分层；不把队列总数当成角度指标有效数。
- 当前五折只能称 case_id 分组五折，不称患者级五折。

### 1.3 “只读历史证据”与“新方法使用数据”的区别

本报告引用了历史报告中的 Multicenter/Prospective 汇总值，用于说明问题和排重；这些历史数字只读引用，不参与新方法的训练、阈值、结构或 checkpoint 选择。新设计与新实验不得读取外部原始图像、预测 Mask 或 GT。

---

## 2. 第一阶段：历史研究去重

### 2.1 历史路线总表

| 历史路线 | 已有真实证据 | 有效/无效判断 | 本轮边界 |
|---|---|---|---|
| **E0（历史） / E0-R（matched control）** | 2D `PlainConvUNet`，46.3M 参数，768²、batch 5、300 ep；Retrospective OOF 621 | 合规 source-only 基线；历史 E0 Internal Full 3.639°、External 853 3.739°；E0-R 是 SEL-L 的 matched control（不同冻结几何/评价脚本口径不可混算） | 本轮主基线为 E0-R；不重训历史 checkpoint |
| **SEL-L** | 从 HET-Merged 迁移 Encoder Stage 0–2，五折与 External 已评；既有五折 OOF Full 3.135→2.939（CI 跨 0）；matched 外部报告 OBB+B0 3.634→3.707；Reference +0.129°（p=0.020，q=0.087） | 无稳定 Full 收益；Reference 有负迁移迹象；无任何指标通过 BH；本质是初始化选择，不改变 ID6 场级机制 | 上述 2.939 与 3.707 来自不同几何/评价口径，不可串成同一指标；不可作为严格 Retrospective-only 新训练初始化，仅作历史对照与失败动机 |
| **SEL-L + Skeleton-mid / Midpoint-TLS / Hull** | External 853 最优 `Skeleton-mid + Hull`：E0-R 3.110°，SEL-L 3.047°；SEL-L 相对 E0-R q=0.65；Hull 对 Reference 的改善更大 | 收益主要来自冻结几何后处理，不来自 SEL-L | 不重新包装几何后处理；只作为冻结评价敏感性分析 |
| **M3** | H2 心脏锚点 + `(d/R, ρ)` 训练折 GT 先验；External 仅改变 7 例；HET-Merged 下 Multicenter Reference −0.544°，Prospective 新引入 1 例 11.94° 失败 | 解剖锚点有真实机制信号，但硬组件选择不具通用性，且只在特定模型/多中心成立 | 保留“解剖锚定”思想；不重做组件选择阈值 |
| **Fixed Skeleton-mid** | Card 几何；Internal E0 Full 3.639→3.015；External 改善，但 Prospective Po 有骨架拓扑失败 | 诊断性/冻结几何对照；不是主学习模型 | 仅冻结敏感性分析 |
| **M1/M1.1 双轴辅助头** | M1.1 的 4×4 池化辅助头能学 Card 角（MAE≈4.40°），但与 E0/E2/E3 Full 差异 CI 全跨 0；辅助头不进入正式推理 | “角度可学”不推出“临床终点改善”；旁支输出不等于主任务约束 | 禁止再次实现 pooled angle head 或只挂辅助回归头 |
| **ID6 Residual / Boundary / Topology** | ID6 残差头 50 ep：ID6 Dice −0.00149，边界四指标恶化，ID2 Dice 显著下降；Boundary Loss 使 ID1–ID5 全线下降；Topology Loss 已 NO-GO | 冻结主干、只修 ID6 logit 或加单类几何压力不能解决；会扰动邻类边界 | 不重复同类残差头/边界/拓扑损失 |
| **ID6-ACM / HET_ID6_ANATOMY A/B/C** | 冻结 B2，只训局部上下文/解剖条件/多尺度全局/区域头；远端 FP 均未下降，部分略增；Reference 变化 CI 全跨 0 | 局部空洞上下文、全局池化或区域头不足以在冻结特征上区分远端岛 | 不重复局部上下文头或冻结主干轻量适配 |
| **ID6-HNFP（HNBS/FPR/PNE/Global）** | HNBS 虽使 Multicenter FP_bg −73%，但 ID6 Recall −6.42 pt、Dice −0.0127、ID1–ID5 全面下降，远端 FP 病例数不变；FPR/PNE 远端 FP 反而显著增加；Global 无效 | 简单 Hard Negative/Pool/原型/像素对比不足以覆盖目标机制；压制背景会先伤真实胸腔 | 不做现有错误池上的简单 HN 重加权 |
| **MSBNP** | Multicenter 远端 FP 病例 29→79，Prospective 2→12；External ID6 Recall −0.0039；ID1–ID5 全下降 | 多背景原型 + 释放末级 decoder 的副作用大于收益 | 不重复原型对比与解码器解冻组合 |
| **Retrospective 困难负样本审计** | 621 例 E0 OOF 中严格 Multicenter 型 A=0/621；远端纯背景大组件仅 3/621（Fold 3–4）；局部 B 型 21/621；整张 OOF 不能作为外层折无泄漏负样本池 | 现有错误样本不足以直接构造五折离线 HN；必须在线/内折或合成，且不能把 OOF 当训练负样本 | 采用源域合成反事实负样本，且只用外层训练折 |
| **DR-ULTRASOUND** | 已登记超声斑点、纵向/局部增益、声影三类 image-only 随机化；已有 Fold 0 预检/启动记录，快照内无完成后的正式疗效结论 | 超声声学 DR 是有依据的辅助正则，但尚无证据、且不能预先认定有效 | 不把普通/超声 DR 当主创新；作为共享层与可复用历史对照 |
| **DARL 设计** | 冻结 SEL-L OOF 特征，Builder+Adapter + Card/Reference 双向 cross-attention 残差；尚未训练 | 不属于 ID6 场级门控；其双向 cross-attention 与本项目新设计必须区分 | 不重复 frozen-feature 双轴 cross-attention 头部 |
| **Card 特征适配/区域聚合** | 已有 Fold 0 小样本正信号但落后 OBB/Skeleton；历史五折无稳定超越 | 已有机制，不能换名包装 | 不作为本轮新贡献 |

### 2.2 真正有效的组件与未被验证的假设

**已被真实实验支持的有效组件（但不能冒充新贡献）：**

1. Hull-centroid Reference 几何在 External 853 改善 Reference 与 Full，方向跨两个外部队列一致；属于冻结几何模块。
2. Fixed Skeleton-mid 对 Card 有真实收益，但受骨架拓扑失败影响；属于冻结几何诊断/对照。
3. M3 说明“心脏/胸椎解剖锚点能修复部分多中心大岛劫持”，但其收益只在特定模型/多中心成立，且出现前瞻新失败；说明需要的是可学习的场级安全决策，不是硬选最大岛。
4. SEL-L 的低层特征可读性有局部信号，但无法稳定传导到 Full Angle；说明仅改变初始化层不够。

**尚未验证、不能写成既有结论的假设：**

1. 全网络联合训练下，显式场级先验能否比冻结小头更好地抑制 ID6 远端 FP。
2. “局部胸腔样纹理 + 全局错误位置”的源域反事实负样本能否迁移到真实 Multicenter 远端假阳性。
3. 双轴条件是否提供增量，还是会被错误 Reference 污染。
4. DR-ULTRASOUND 是否降低 ID6 劫持率、Ref P95 或严重失败；当前没有正式完成的五折/外部结果。
5. 迁移模型为何更容易形成“最大分量劫持”；现有证据只支持“背景响应组织与解码器竞争改变”，尚未完成 Encoder/Decoder 因果互换。

### 2.3 必须避免的“换名重复”

以下项目均已有历史实现，不得重新包装：

- 再训练 SEL-L Stage 组合、Side Head、Split Encoder、Stage-wise Transfer；
- 只在冻结主干后加 ID6 小头、Residual Head、ACM、Global Context、局部注意力；
- HNBS / Top-1% 背景抑制、单原型/多原型 FPR、像素 InfoNCE、PNE；
- ID6 Boundary Loss、单类拓扑损失、最大连通域门控 G1；
- M1/M1.1 pooled dual-axis auxiliary head；
- 普通 Cross-Attention、普通拓扑图、普通风格增强或换一个名称的 MixStyle；
- 把 `Skeleton-mid`、`Midpoint-TLS`、`Hull`、`M3` 重命名为主学习方法。

---

## 3. 远端 ID6 错误的视觉机制与解剖机制

### 3.1 已确认的失败结构

以历史 ID6-F0/F0.1 审计为准：

1. 多中心严重失败并非真实胸腔碎成多片：最大面积预测 ID6 组件与 GT ID6 重叠为 0；另一组件通常捕获 0.86–0.97 的 GT 胸腔，常为面积 rank 2。
2. 严重病例的预测 ID6 总面积约为 GT 的 2.0–2.6 倍；96–99.6% 的 FP 位于 GT 背景，远端组件距真实胸腔的中位距离可达 283–512 px。
3. ID1 与 ID6 远距离大分量高度共定位：同时出现时绝大多数最近距离 ≤1 px；argmax 互斥说明同一背景纹理区被相邻地分给 ID1 和 ID6，而 ID6 更易形成大面积分量。
4. 解码器 Evidence：失败大岛内部点在高迁移模型中常达到 ≥0.98 的 ID6 概率；但 Encoder 的点特征相似度证据不稳定，且单点不代表整岛。当前更稳妥的解释是“局部背景纹理触发 + decoder 空间竞争放大”，而非“Encoder 已把背景编码成胸腔”的已证实因果链。
5. 迁移模型不一定增加大岛病例数，但会改变大岛的空间组织、连通碎片与最大分量归属；因此误差关键不是“有没有背景响应”，而是“背景响应能否被全局解剖结构约束”。

### 3.2 解剖机制

早孕 7 类语义中：

- ID1 胸椎、ID2/3 左右肋骨构成中线/骨性支架；
- ID4/5 左右心脏位于胸腔内；
- ID6 胸腔是一个围绕心脏、与胸椎和肋骨保持稳定相对位置与尺度的**单一连贯解剖场**。

因此，真正的胸腔 ID6 应满足：

1. **空间锚定：** 与 ID4/5 的心脏区域和 ID1/2/3 的骨性结构具有可学习的相对位置、尺度和方向关系；
2. **场一致性：** 主体应形成一个连贯胸腔场，而不是在远离心脏/脊柱处出现面积足以抢占最大分量的第二个大片场；
3. **外观不充分性：** 同样呈高回声/低回声的母体组织、羊水界面、图像边缘纹理可能局部像胸腔，但解剖位置使其不可能成为胸腔；
4. **非对称轴输出：** Card 轴理论上由 ID4/ID5 决定，ID6 错误不应改变 Card；Reference 轴依赖 ID6，故必须避免把最终 Reference 轴回灌到 ID6 证据中，否则错误 Reference 会强化错误 ID6。

### 3.3 设计推论

现有失败说明：

- 单纯提高分割 Dice 或在 ID6 像素上加大损失不能解决，因为模型对真实胸腔的局部 Recall 与远端岛的响应是耦合的；
- 单靠少量远端 HN 也不够，Retrospective 621 几乎不存在严格目标模式；
- 组件后处理只在“候选里已有正确胸腔”且规则能辨认时有效，M3 的前瞻反例证明硬选择不安全；
- 更有希望的归纳偏置是：**让 ID6 预测同时受“非 ID6 解剖上下文生成的场先验”和“外观-位置反事实负样本”约束**。

---

## 4. Retrospective 621 困难负样本可行性结论

### 4.1 可用的困难负样本额度不足

历史审计给出的关键数字：

- 严格 Multicenter 模式 A（最大 ID6 组件 100% GT 背景、另一组件捕获真实胸腔）：**0/621**；
- 至少一个远端纯背景非主组件且面积 ≥2% 预测场：**3/621**，仅位于 Fold 3–4；
- 最大组件仍正确但局部/场级扩展的 B 型：**21/621**，分布虽跨五折，但不是目标劫持模式；
- 三模型共同的 ID6 远端像素虽涉及 31 例，但大部分是小碎片或贴边区域，不等价于远端大岛劫持；
- 五折现有 OOF 表不能作为外层折的无泄漏负样本池；把整个 OOF 表当负样本会造成跨折泄漏。

**结论：** Retrospective 621 可以用于定义严格负样本规则、做描述性审计和内折在线挖掘，但**不能直接构成覆盖 Multicenter 失败模式的五折离线 Hard Negative Pool**。现有 3 个远端纯背景大组件样本不能支撑稳定训练。

### 4.2 可行替代

既然真实失败模式在源域稀疏，不应扩大权重强行拟合 3 个病例，而应采用两层策略：

1. **在线、外层训练折内挖掘：** 只从当前训练折的实时预测和 GT 中提取真实错误，验证折和任何 OOF 均不进入训练；
2. **源域反事实合成：** 用当前训练折内部图像构造“胸腔样局部外观出现在不可能成为胸腔的远端背景位置”的样本，专门训练场级辨别能力，不伪造器官标签，不依赖目标域。

---

## 5. 第二阶段：指定文献深度核验

> 核验原则：优先官方会议/期刊 PDF、官方摘要页和 DOI；无法取得全文的论文，只写可核实摘要，不把未读到的方法公式伪装成事实。全文核验状态在 §5.3 逐项列出。

### 5.1 文献事实对照表

| 文献 | 真实任务与数据协议 | 网络/结构 | 损失/学习目标 | 是否可在严格单源 SSDG 直接使用 |
|---|---|---|---|---|
| **ToMo-UDA**，Pu et al., ICML 2024，PMLR 235:41204–41220 | **UDA 检测**：FUSH2（两中心 1,978 Heart + 1,391 Head，16 结构；7:1:2 划分）、MMWHS、CardiacUDA；使用有标注源域 + **无标注目标域** | ResNet-101 特征提取 + FCOS 检测头；TKT：结构 centroid + memory bank + GNN 拓扑图；MKT：proposal/框内节点采样 + MAGNN 跨域图注意力 + numerical equilibrium | `L_sup + α L_TKT + β L_MKT`；TKT 用 Sinkhorn/最优传输对齐源/目标拓扑图；MKT 用节点分类 CE + 形状/特征分布对齐；最优 `α=β=0.1`；目标域依赖伪标签与目标域特征 | **不可**：核心 loss 依赖目标域图像、目标域伪标签和跨域最优传输；直接使用违反禁令 |
| **ToMo-UDA++**，Pu et al., IJCV 2026, 134:230 | **UDA 检测扩展**：FUSH2、跨设备 FUSSD3（4,654 图、6 结构、Samsung/Philips/GE）、FACD、MMWHS、AMD；22 组跨中心/设备/模态实验 | 官方实验配置为 ResNet-50 + Faster R-CNN；ATKT（拓扑知识转移 + 模板/不确定性对齐）、AMKT（解剖形态知识转移）、ANEL（辅助网络 + 多视图 ensemble/EMA 生成高质目标伪标签）；双向对齐 | `L_all = L_sup^s + L_sup^t + λ2 L_ATKT + λ3 L_AMKT + λ4 L_AKA`；`λ2=λ3=0.1`、`λ4=0.5`、EMA bank `λ=0.9996`；含目标域伪标签、模板对比/不确定度加权和双向 OT | **不可**：ANEL、target supervision、ATKT/AMKT 的目标域对齐均使用目标域信息；只能把“解剖关系先验”作为一般思想，不能照搬 |
| **KASM**，Guo et al., Neurocomputing 619:129143, 2025 | 胎儿超声解剖结构**检测**；公开摘要报告在 femoral、abdominal、thalamic 平面数据集上验证；全监督检测数据协议（全文受限，精确 split 未核实） | **KASM = key anatomical structure-aware module**，由 CRL（class-aware representation learning）与 TII（topological information interaction）组成；分析 proposal feature 间的拓扑约束关系后再进行结构识别；可嵌入 proposal-based detection framework | 全文付费墙，具体 loss/权重/backbone **未核实**；摘要只支持“结构关系约束 + 提案特征识别” | **不可直接使用**：依赖 bbox proposal/检测标签，且不是单源 DG 场级分割；其拓扑交互本身也是已有公开机制，不能包装成新创新 |
| **ARFU**，Ren et al., Expert Systems with Applications 298:129752, 2026 | **Single-source DG** 医学分割；官方摘要/索引确认单源 DG；精确数据集、backbone、loss 因全文付费墙**未核实** | 摘要明确：anatomical robust augmentation = **SRG（shape regularization-guided augmentation）** + **APG（anatomical prior-guided augmentation）**；另有 **FUL（feature-unbiased learning）** 模块；针对 appearance bias、organ shape bias、feature bias | 摘要只支持 SRG 保持全局解剖完整性、APG 学习合理形态分布并利用精确器官 mask、FUL 处理特征混淆；具体 loss 公式**未核实** | **思想合规，但不能当作本项目新创新**：单源 DG 的解剖保持增强已由该文公开；精确网络/损失需获取全文后再决定是否作为对照 |
| **Learning Semantic Directions for Feature Augmentation**，Wang et al., arXiv:2507.23326, 2025 | **多源 DG**：DG Prostate（6 domain，116 例）与 DG Fundus（4 domain）；leave-one-domain-out；非单源 | 2D U-Net；训练时 SDS（两层 conv + GAP + FC 输出 `d∈{0,1}^C`）+ SIS（从跨 source-domain covariance `Σ_k` 采样 `ξ`，再以可学习 `μ,σ` 得 `s`），`\tilde z = z + d⊙s`；仅一个 decoder | `L_sup = L_seg^ori + λ L_seg^aug`；SCL 只在 `L_seg^aug > L_seg^ori` 时惩罚；`L_total = L_seg + L_cons`；语义强度来自多源 covariance | **不可直接用于本协议**：多源 covariance 需要多个 source domain；改造成单源后只剩普通特征增强，不能作为论文核心创新 |
| **FSDA-DG**，Ye et al., Medical Image Analysis 2025，DOI 10.1016/j.media.2025.103704；arXiv:2311.02583v2 | **Single-source DG + 半监督**：同一源域内少量有标注 + 多数无标注源图像；无目标域；Kidney abdominal CT/MRI，Cardiac bSSFP/LGE；20/50/10% 等比例有标注 | U-Net 共享 encoder + 3 个不同上采样策略的独立 decoder（测试只用一个）；GA（全局 Bézier/灰度反转）+ FA（按类 mask/伪标签的局部区增强）+ SBA（梯度 saliency 混合 GA/FA）；多分支不确定度一致性 + 深度互学习 | `L_unsup = γ L_uec + (1−γ) L_wsm`，`L_total = μ L_sup + (1−μ) w_h L_unsup`；`L_uec` 含 sharpening、分支不确定度与按可靠度 `ω=e^{-U}` 加权的一致性；`L_wsm` 为分支预测 MSE；有监督项为 Dice | **思想上合规**（只用源域；若未来有源域无标签数据），但本项目 621 全有标注且不能把目标域当无标签；GA/FA/一致性并非新贡献 |
| **DCA-Det**，Gao et al., Information Fusion 2026，DOI 10.1016/j.inffus.2025.103614 | 多中心胎儿解剖结构**检测**；公开摘要/高亮明确是 **domain-continual learning**，跨多中心场景持续适应；不是 strict source-only DG | 基于预训练 MedSAM 的检测框架；两阶段训练；self-prompted decoder 将特征引导到解剖目标并降低噪声；dense fusion 增强细粒度与跨尺度交互 | 全文付费墙，精确 loss、顺序训练中心和目标域标注协议**未核实**；公开高亮支持 continual multi-center training、MedSAM、two-stage、self-prompt、dense fusion | **不可直接使用**：domain-continual 目标中心进入训练、MedSAM 外部预训练和跨中心持续适应均不符合本协议；其“细粒度跨尺度融合”不能当作新贡献 |

### 5.2 已被他人提出、不能包装为新创新的机制

1. 解剖结构之间的拓扑图、GNN、proposal/token 交互：ToMo-UDA、ToMo-UDA++、KASM 已公开。
2. 目标域伪标签、辅助网络、EMA teacher、multi-view ensemble、Sinkhorn/OT 对齐：ToMo-UDA/++ 已公开。
3. 解剖先验引导的增强、保持形状的增强、半监督源域一致性：ARFU、FSDA-DG 已公开。
4. 语义方向选择、covariance-based semantic intensity：Learning Semantic Directions 已公开。
5. MedSAM prompt decoder、dense fusion、domain-continual 多中心训练：DCA-Det 已公开。
6. 普通 Cross-Attention、普通 style mixing、普通阈值/gate：通用已有方法，不能单独作为核心创新。

### 5.3 本研究可能真实增加的内容

在不声称“世界首创”的前提下，当前仓内历史与上述已核实文献中，未找到与本项目完全同构的机制组合：

1. **反事实场级负样本：** 用源域图像构造“局部胸腔样外观、全局解剖位置错误且标签仍为背景/场负”的训练视图，并只训练场门控，不训练一个普通分类分支；
2. **Leave-one-out 场先验：** ID6 场先验生成器不读取候选 ID6，只读取非 ID6 解剖及空间几何，专门切断 ID6 自证循环；
3. **单次、停梯度、非循环的双轴条件：** Card 轴来自 ID4/ID5；Reference 先验来自 ID1 + leave-one-out 场；最终 Reference 在门控后生成，不回灌 ID6；
4. **针对“目标错误稀疏”的训练范式：** 不依赖 Retrospective 中几乎不存在的真实远端劫持，而是用源域反事实合成补偿；所有合成只发生在外层训练折内部。

这些内容的贡献边界是“特定失败机制下的数据/结构耦合设计”，不是“提出了一个新的图注意力”或“提出了一个新的 style augmentation”。

---

## 6. 推荐核心框架：DA-CFG

### 6.1 总体结构

```text
Input X (3×H×W)
   │
   ▼
E0-R PlainConvUNet backbone
   │  base logits Z⁰ ──► P⁰ = softmax(Z⁰)  [training: detached for gate context]
   │  decoder features F_s (s = 1/16, 1/8, 1/4)
   │
   ├──► Multi-class anatomical tokens from P⁰_1..P⁰_5
   │       (ID1, ID2, ID3, ID4, ID5; explicitly exclude ID6)
   │                    │
   │                    ▼
   │        Leave-one-out Thorax Field Prior Q_L
   │                    │
   ├──► Model-derived axes (no GT):
   │       • Card axis θ_C from ID4/ID5 soft masks
   │       • Reference-prior axis θ_R^prior from ID1 + centroid(Q_L)
   │       • double-angle [sin 2θ, cos 2θ], relative distances/scales
   │                    │
   │                    ▼
   │        Dual-Axis Reasoning R_axis(F_s, θ_C, θ_R^prior)
   │                    │
   ▼                    ▼
       Field gate logit g = h_s(Q_L, R_axis); G = σ(g)
                    │
                    ▼
         Z⁶_gated = Z⁶⁰ + α · Up(clip(g, -4, 4))
         Z⁰..5 unchanged
                    │
                    ▼
         Predicted mask / official geometry
```

### 6.2 组件 1：Leave-one-out 多类别解剖场先验（Q_L）

**输入：** 图像特征 `F_s`（在 1/16、1/8、1/4 三个粗尺度抽取）和基础分割预测 `P⁰` 的 ID1–ID5 通道。  
**明确禁止：** 不把 `P⁰_6`、`argmax` 后的 ID6 分量、GT Mask、医生角度或外部数据作为 `Q_L` 的输入。

每个非 ID6 类别 `c∈{1,...,5}` 形成一个小 token：

- 该类软 mask 下的特征均值；
- 归一化质心 `(x̄_c, ȳ_c)`、面积平方根、协方差/拉长度；
- 与心脏锚点（ID4∪ID5）和胸椎（ID1）的相对位置、归一化距离、双角方向。

之后只做**两层轻量 token interaction**（例如 6×6 token mixer，参数远小于主干），输出 coarse 场 logits `q_L`：

```text
q_L = FieldHead(TokenMix(tokens_1..5, global_context_feature))
Q_L = sigmoid(upsample(q_L, size=H×W))
```

这不被称为“新拓扑图网络”：它只是在 5 个已知类别 token 上做轻量的可能性交互；真正的约束是 **leave-one-out**（生成 ID6 场时不读取 ID6）以及把输出用于场级门控。

**为什么可能压远端假阳性：** 远端假阳性在局部可能像胸腔，但其位置不在由 ID4/ID5 + ID1/2/3 支持的胸腔场附近，因此 `Q_L` 可以在不降低真实胸腔内证据的前提下给出低场先验。

### 6.3 组件 2：单次、停梯度的双轴条件推理（DACR）

**模型自身生成轴，不使用医生 GT：**

1. **Card 轴 `θ_C`**：从模型预测的 ID4/ID5 软 mask 计算双角加权方向（与固定几何定义同源；训练时用可微/软几何，推理时用冻结官方几何）。它只依赖 ID4/ID5，不依赖 ID6，因此是“干净条件”。
2. **Reference 先验轴 `θ_R^prior`**：从 ID1 预测质心与 `Q_L` 的场质心生成，**不是**从候选 ID6 预测生成；它代表“非 ID6 解剖认为胸腔应在哪里”的方向先验。
3. 将 `θ_C`、`θ_R^prior`、二者夹角特征、ID4/5–ID1 相对距离与尺度作为双角向量 `[cos 2θ, sin 2θ]`，通过一个小型 MLP 生成 coarse 空间调制 `R_axis`。

**门控：**

```text
g = q_L + R_axis                 # coarse field logit；输出层零初始化
G = sigmoid(g)                   # 场级概率，用于监督和诊断
Z⁶_gated = Z⁶₀ + α · Up(clip(g, -4, 4))
```

这里使用**有符号场 logit**而不是只加概率：GT 胸腔内 `g>0` 增强 ID6，远端背景 `g<0` 可以真正压低远端假阳性的 ID6 logit；`clip(g,-4,4)` 是固定数值稳定措施，不是按验证集调的阈值。初始化时 `g≡0`，使网络在 epoch 0 与 E0-R 完全一致。`Z⁰..5` 完全不变；门控只作用于 ID6 logit。这样 Card/ID1–ID5 的保护是结构性的，而不是事后再修。

**避免 Reference 错误反向强化 ID6：**

1. **非循环：** `θ_R^prior` 从 `Q_L`（不含 ID6）和 ID1 得到，不读取候选 ID6；`G` 产生之后才计算最终 ID6 与最终 Reference。
2. **单次：** 推理只前向一次；最终 `Ref = axis(ID6_final, ID1)` 不回灌 `G`，没有迭代自强化。
3. **停梯度：** 用于条件化的软 mask/轴变量 `detach()`；不让“错误 Reference 梯度”去修改生成 Reference 的同一分支。
4. **退化保护：** 当 ID1 或 ID4/5 的结构置信度低、类别缺失或轴不可靠时，DACR 的调制权重按结构置信度缩小；宁可不施加门控，也不允许错误轴触发强门控。
5. **反事实约束：** Synthetic counterfactual view 中把胸腔样外观放到远端，但 field target 仍为背景；模型不能靠“看到某个纹理”同时提高该处的 Reference 和 ID6。

> Card/Reference 轴在这里是**模型预测的内部几何变量**，不是辅助角度头，不需要医生 GT 角度，也不在推理时读取 TAR。

### 6.4 组件 3：源域反事实困难负样本（CFHN）

#### 6.4.1 为什么不是普通 HN Pool

Retrospective 621 中严格目标模式为 0/621，直接挖掘现有错误会得到 0–3 个样本，且 OOF 池存在跨折泄漏。CFHN 不挖历史 OOF，而是在**当前外层训练折内部**构造缺失的失败模式。

#### 6.4.2 构造方式（预注册）

对每个训练折内样本，生成一条反事实视图 `X_cf`，步骤固定：

1. 选择 recipient 图像及其 GT；确认 GT ID6 存在。
2. 在 GT 背景 `label=0` 中选择一个远离所有前景（ID1–ID6）的矩形窗口，距离约束为该病例 ID6 等面积半径的至少 1.5 倍，且不接触图像边缘 5% 区域。
3. 从同一外层训练折的随机 donor 图像中裁取 GT ID6 内部、去边界、无其他类别的胸腔外观 patch；仅取图像像素，不取 donor 标签。
4. 以匹配 recipient 局部灰度均值/标准差的轻量强度校准，并用高斯羽化边界把它粘贴到 recipient 的远端 GT 背景窗口；默认不改变 recipient GT，故该窗口仍为背景 0。
5. 继续应用共享的 APDR（若开启）；`X_cf` 进入场门控分支，field target 为 `Q_L` 的 GT 场：真实胸腔区域为 1，粘贴窗口和其余背景为 0。

**训练分解：**

- 真实图像 `X`：`L_seg`（原 nnU-Net DC+CE+deep supervision）+ `L_field`；
- 反事实图像 `X_cf`：**不计算像素分割损失**，只计算场门控损失 `L_cf` 与双视图场一致性；
- 因此反事实 patch 不会污染主分割头的像素标签，只教会场门控“外观像胸腔 ≠ 位置就是胸腔”。

#### 6.4.3 约束与防捷径

- donor/recipient 只能在同一外层训练折中；
- 不使用 Multicenter/Prospective 图像或其统计量；
- 不对 synthetic patch 使用 GT ID6 正标签；
- 反事实样本不参与 ID4/ID5 Card 头训练；
- 随机选择位置/尺度/强度匹配，限制粘贴区域不覆盖其他类别与器官边界；
- 训练前做 CPU 可视化审计：至少检查 20 个训练折样本，人工确认无标签冲突、无明显拼贴边、统计上不是全黑/全白常数。

### 6.5 APDR 的定位与去重

不把 Anatomy-preserving Domain Randomization 作为论文主创新，原因：

1. 项目中已经有 DR-ULTRASOUND（`UltrasoundSpeckleTransform`、`DepthGainTransform`、`AcousticShadowTransform`），且已有预检/启动记录；
2. ARFU 与 FSDA-DG 已经公开解剖/形状引导增强与源域一致性；
3. 普通强度/对比度/Gamma/噪声增强本来就是 nnU-Net 默认能力。

因此本设计中 APDR 只作为**共享的基础条件**：复用/对照 DR-ULTRASOUND 的冻结参数和几何保持约束，提供一个 `A1 = E0-R + APDR/DR-ULTRASOUND` 对照，检验 DA-CFG 是否在 DR 之上仍有增量。APDR 不产生单独创新声明。

### 6.6 训练目标

```text
L_total = L_nnUNet_seg
        + λ_f · L_field
        + λ_cf · L_cf
        + λ_vc · L_view_consistency
```

其中：

- `L_nnUNet_seg`：原 nnU-Net DC+CE+deep supervision，在真实图像（含 APDR 视图）上计算；
- `L_field`：`Q_L` / `G` 与粗化 GT ID6 场的 Dice + BCE；
- `L_cf`：反事实视图中 `G` 对真实胸腔=1、远端贴片及背景=0 的 Dice + BCE；
- `L_view_consistency`：同一真实图像两个 APDR 视图之间，`G` 的 KL/BCE 一致项（只对 `G`，不在反事实目标位置产生假正）。

预注册固定初值（首轮不搜索）：`λ_f=0.2`、`λ_cf=0.2`、`λ_vc=0.05`、`α=1.0`。若训练不稳定，停止而不是在验证集上扫权重；只在训练折内部检查梯度/损失尺度后决定是否停止路线。

### 6.7 参数量与实现边界

- 主干沿用 E0-R `PlainConvUNet`（46.3M 参数）；
- `TokenMix + FieldHead + R_axis` 目标参数预算 **≤1.0M**（约为 E0 的 2%）；
- 场头只在粗尺度（1/16、1/8、1/4）计算，最后上采样到全分辨率，避免 768² 上的大 transformer/大卷积；
- 只修改最高分辨率 ID6 logit；ID0–ID5 和 deep supervision 其他尺度保持原样；
- 初始时门控 logit 输出层零初始化，确保 `g≡0`、初始化前输出与 E0-R 一致，便于做严格 initialization audit；
- 训练时**允许全网络联合优化**（这是与失败 ACM/HNFP 冻结主干小头的关键区别）；这要求 E0-R 基线、DR 对照和所有新臂采用相同初始化/预算/增强；
- 所有轴变量在推理时不使用 GT，不读取 TAR；训练时也不使用 manual TAR 角度作为监督，避免重复 M1.1。

### 6.8 为什么比普通 SEL-L 更有价值

1. **问题定向：** SEL-L 只决定“哪些中孕低层权重用于初始化”；DA-CFG 直接改变 ID6 的主输出路径，把“局部外观证据”与“全局胸腔场约束”分离。
2. **数据合规：** 主方案完全不依赖中孕数据或目标域，是严格 Retrospective 621 的单源 DG。
3. **不能只靠 Dice：** 门控的监督是场级先验与反事实位置，目标是远程假阳性的“位置错误”；同时以 ID6 Recall、ID1–ID5 和 Reference/Full 作为保护性终点。
4. **把既有失败当作边界：** 不重复冻结小头、原型/对比、残差/边界/拓扑损失；只在全网络联合训练中引入新的 field-level 约束。
5. **可证伪：** 预注册机制终点（场门控选择性与远端 FP）优于单纯看 Full MAE；如果只改善 Dice 或只改善门控合成指标但不改善 Reference/Full，则按规则停止。

### 6.9 与 KASM、ToMo-UDA++、M1.1 的明确区别

| 对比对象 | 它做什么 | DA-CFG 的不同点 |
|---|---|---|
| **KASM** | 全监督检测，CRL + TII，在 proposal feature 上做拓扑约束 | DA-CFG 是像素级分割的场级门控，不输入 bbox proposal，不做检测头分类；不用全监督检测标签替代分割 GT；不把拓扑图当新贡献 |
| **ToMo-UDA / ++** | 使用目标域图像、目标域伪标签、辅助网络/EMA、跨域最优传输/模板对齐 | DA-CFG 无目标域图像、无目标域伪标签、无 target OT、无 EMA teacher；只在源域内部做反事实合成与门控 |
| **M1.1** | 在 decoder 末端挂 4×4 pooled Card/Reference 角度辅助头，输出不进入主任务推理 | DA-CFG 没有独立的 pooled 角度回归头；轴由模型预测 mask/场确定性生成；轴只条件化 ID6 主分割门控，推理必须经过该门控，不能像 M1.1 那样成为被忽略的旁支；manual TAR 角度不参与训练或推理 |
| **ID6-ACM / Residual / HNFP / MSBNP** | 冻结主干 + 小头、单类上下文、原型/对比/背景抑制 | DA-CFG 是允许全网络联合训练的场级先验，生成 ID6 场时明确屏蔽 ID6 输入，采用源域反事实负样本，不是错误池 Top-1%/单原型/多原型 |
| **M3** | 推理后按心脏锚点硬选 ID6 分量 | DA-CFG 在分割网络内先生成解剖场先验并调制 ID6 logit；不依赖单分量硬选择；若推理后仍用官方 B0 几何，其作用是对预测 mask 的评价，不反向修改门控 |

---

## 7. 第四阶段：实验设计

### 7.1 数据、划分与实现冻结

- 唯一训练数据：Retrospective 621（Ne 571 / Po 50）。
- 唯一开发划分：`local/phase0/fold_v2.csv`（SHA256 `88b29820a45fd12715d9c911d3c3b93f9d6569c1c837ea11400e59714409d414`；Fold 0: 125，Fold 1–4: 各 124）；不得换成原 `fold.csv` 或重新生成。
- 外部：Multicenter 442、Prospective 411 封存，Only inference after complete freeze。
- 主干：E0-R，`PlainConvUNet`，46.3M 参数，输入 3×768×768，batch 5，nnU-Net default DC+CE + deep supervision，SGD `lr=1e-2`、momentum `0.99`、wd `3e-5`，300 epoch，seed 42 / batch seed 1042，`--disable_tta`。
- 主评估 checkpoint：统一使用 **epoch 300 的 `checkpoint_final.pth`**，避免在 held-out 上按 EMA 选 best 造成的选择偏差；历史 `checkpoint_best` 仅作为诊断性补表，不用于筛选。
- 所有新臂从同一初始化快照开始；新模块的中性初始化必须保证 epoch 0 与 E0-R logits 一致（误差 `<1e-6`）。
- 不修改既有实验目录；后续实现须新建独立目录与独立配置，不覆盖任何历史 checkpoint 或报告。

### 7.2 实验臂（Fold 0 Pilot）

| Arm | 训练构成 | 目的 |
|---|---|---|
| **A0** | E0-R 基线；优先复用已冻结 E0-R Fold 0 prediction，不重新训练；若要求完全相同 epoch 300 checkpoint，则用冻结 E0-R checkpoint | 合规基线、无新增机制 |
| **A1** | E0-R + APDR/DR-ULTRASOUND（复用现有 DR-ULTRASOUND；若 Fold 0 结果未完成则按相同预算训练一条） | 隔离 style/声学 DR 的贡献；不把 DR 当新创新 |
| **A2** | E0-R + APDR + `Q_L` leave-one-out 多类别场先验门控 | 检验场级解剖先验本身是否有效 |
| **A3** | A2 + 源域反事实困难负样本 `L_cf` | 检验反事实负样本是否提供增量 |
| **A4（主）** | A3 + 单次停梯度 DACR 双轴条件 + `L_view_consistency` | DA-CFG 完整主方案 |

> 若先只做最小单折：A1–A4 每条各一次，不做超参数扫描；若 DR-ULTRASOUND 已有合规 Fold 0 结果，直接复用 A1，减少 1 次训练。

### 7.3 单折 Pilot 方案（Fold 0）

**目的：** 只用约 496 个训练病例和 125 个 held-out 病例，快速验证机制是否存在，避免浪费五折 GPU 资源。

**固定流程：**

1. CPU 预检：UID/五折一致性；确认 gate 不读取 ID6；合成 patch 不覆盖前景；零初始化等价；所有损失有限；无外部路径。
2. Fold 0 训练：A1–A4 固定 300 epoch、seed 42、相同 dataloader；每个 arm 只跑一次，不在 Fold 0 调 `λ`、epoch、阈值、结构宽度或 dropout。
3. Fold 0 评价：使用 epoch 300 final checkpoint，`--disable_tta`；主终点 Full Angle MAE（OBB+B0）、Reference MAE、ID6 远程 FP/召回/TP，以及 ID1–ID5 Dice；同时报告 `Skeleton-mid+Hull` 敏感性。
4. 诊断：在 Fold 0 held-out 上，用**评价用 GT**构造固定反事实 probe，检查门控是否在错误远端位置给出低场先验、在真实胸腔给出高场先验；probe 不参与训练。
5. 决定：按 §7.6 的 Pilot GO/NO-GO 规则；只有 GO 才运行 Fold 1–4。

### 7.4 五折 OOF 方案

若 Fold 0 Pilot GO，冻结 A1–A4 代码、配置、权重、损失权重和反事实参数，再对 Fold 1–4 重复：

- 每例只使用其所属 fold 的 held-out 模型预测；
- 训练时反事实 donor/recipient 只来自当前外层训练折；
- 汇总 621 个 OOF 预测，统一计算 Full/Card/Reference/分割/远端 FP；
- 按预处理预注册做病例级配对 Bootstrap（10,000 次、seed=42），并报告 5 折方向、每折结果、Ne/Po 分层、有效 N；
- 五折 OOF 是开发验证，不是最终临床确认；Fold 0 已用于 Pilot 的事实必须披露，不能称完全预注册独立确认。

### 7.5 一次性外部评价协议

只有五折 OOF 达到 §7.6 的 GO 后允许解封：

1. 冻结模型：提交/记录 A0、A1、A4（以及必要 A2/A3）的完整配置、SHA256、数据清单、代码 commit、推理命令；不再更改 epoch/损失/门控。
2. 用 Retrospective 训练的五折 final checkpoint 对 Multicenter 442 和 Prospective 411 **各推理一次**，`--disable_tta`，形成五折 ensemble 或预注册的单一聚合方式（本设计固定为五折 final checkpoint ensemble，和 E0 对照一致；不得只挑某一 fold）。
3. 评价分开报告 Multicenter、Prospective、External 853（后两者只作汇总描述），以及 Ne/Po 分层。External GT 只用于计算指标，绝不进入训练、门控、阈值或实例选择。
4. 失败后不回调：若外部结果未过门槛，不基于外部病例修改 `λ`、臂宽、门控阈值、epoch 或组件选择；只保留失败报告和停止决策。
5. 声明历史暴露：External 853 已在过去被项目用于探索性分析，因此新方案只能称“新协议的冻结一次性评价”，不能宣称从未被研究者看过。

### 7.6 指标与统计

**临床主终点（预注册）：**

- Full Angle MAE（冻结 OBB Card + 冻结 B0 Reference；OBB/B0 均从预测 mask 计算）。
- 同时报告 Median [IQR]、P90、P95、`>10°` / `>20°`、无效 N 与原因。
- 不把 `Skeleton-mid+Hull` 的 Full Angle 取代主终点；它只作预注册敏感性结果。

**机制与安全终点：**

1. **Reference Axis MAE（B0）**：直接受 ID6 位置影响；
2. **ID6 remote FP：** 8-连通预测 ID6 中与 GT6 零重叠、非最大分量的总像素/病例数/最大单分量面积；
3. **strict hijack：** 最大面积 ID6 分量与 GT6 重叠为 0、且另一分量捕获 ≥0.8 GT6 的病例数（预测时不可用 GT，只作为评价量）；
4. **ID6 Recall/Precision/Dice、ID1–ID5 Dice**；
5. Fold 0 反事实 probe 的 gate selectivity：真实胸腔与远端反事实窗口的 `G` 差异、AUC；仅作为机制通过条件，不作临床终点。

**统计：**

- 相同 UID 配对，10,000 次病例级 Bootstrap，seed 42；报告 Δ、95% CI、改善/恶化/持平数；
- `Δ` 统一为“候选 − 对照”，负值代表误差下降；
- 主临床家族、分割安全家族分别做 BH；外部仅预注册少数主比较，不作探索性全表挑结果；
- 所有指标显式给出 N_valid；不把不同分母直接相减。

### 7.7 GO / NO-GO 标准

#### A. Fold 0 Pilot → 是否进入五折

满足以下**全部**才 GO；任一失败为 NO-GO：

1. **安全：** A4 相对 A0 的 ID6 Recall Δ ≥ −0.002；ID1–ID5 Dice Δ 均 ≥ −0.002；无效病例数不增加；不得出现新的 ID1 完全缺失或 ID6 完全缺失。
2. **机制：** 在 Fold 0 固定反事实 probe 上，A4 的 gate 对真实胸腔 vs 远端反事实场区分 AUC ≥0.90；A4 相对 A2 的远端反事实 gate 激活下降 ≥20%。
3. **临床方向：** A4 的 Full MAE 点估计不高于 A0，且 A4−A1 的 Full MAE 点估计 ≤0（即 DR 基础上无伤害）；同时至少一个机制相关测量指标（Reference MAE 或 Reference P95）优于 A0。
4. **无新尾部：** Full >10° 病例数不增加，且没有 A4 新产生的 Full >20° 病例。

> Fold 0 只有 125 例（且 Po 10 例）、严格远端劫持在 Retrospective 中原本就极少；Pilot 不要求外部目标模式已经出现。Pilot 主要筛查安全性和场门控机制，不能把 Fold 0 上的小幅 Full 数字当作最终临床疗效。

#### B. 五折 OOF → 是否解封 External

满足以下全部才 GO；任一失败为 NO-GO：

1. **临床主终点：** A4−A0 的 Full MAE `Δ ≤ −0.10°`，且 95% CI 上界 `<0`；A4−A1 的 Full MAE 点估计也优于 A1（理想 CI 上界 `<0`）。
2. **机制终点：** A4−A0 的 Reference MAE `Δ ≤ −0.05°` 且 95% CI 上界 `<0`；说明收益不是只来自 Card。
3. **保护：** ID6 Recall Δ ≥ −0.002；ID1–ID5 Dice Δ ≥ −0.002（同时报告 CI）；无效 N 不增加；Full >10° / >20° 不增加。
4. **折间一致：** 至少 4/5 个 Fold 的 Full Δ 方向有利，且没有单一 Fold 的 Full Δ > +0.15°。
5. **机制增量：** A4 的机制 gate 指标优于 A2/A3（至少门控选择性或 Reference MAE 有同向改善），否则不能把 A4 当作优于退化备选。

#### C. External 853 一次性确认

解封后一次性满足以下全部才允许作为最终阳性主结果：

1. **Multicenter 442：** A4−A0 的 Full MAE `Δ ≤ −0.10°`，95% CI 上界 `<0`；Reference MAE `Δ ≤ −0.05°`，95% CI 上界 `<0`。
2. **Prospective 411 安全性：** Full MAE `Δ ≤ +0.05°` 点估计且 95% CI 上界 `<+0.10°`（非劣）；Reference MAE 不出现显著恶化；不得新增 Full >10° / >20° 或无效病例。
3. **External 汇总 853：** Full MAE 相对 E0-R 的 95% CI 上界 `<0`；报告 Multicenter、Prospective 分开，不能只报合并值。
4. **分割保护：** ID6 Recall Δ ≥ −0.002；ID1–ID5 Dice 不下降超过 0.002；ID6 remote FP 病例数与面积不增加；若足够事件，strict hijack 病例数下降或至少不增加。
5. **统计：** 预先固定的配对 Bootstrap（10,000，seed 42）、BH 校正后主比较仍成立；不得用 External 调阈值或重选臂。

外部任一项失败：停止外部阳性主张；若只需报告真实阴性/边界结果，保留全部分层数字，不再追加“定向补丁”。

---

## 8. 计算资源预算

依据历史 H20-3e 实测和 300 epoch 配置，单折叠 E0 级训练约 1.5–4 GPU·h（历史 E0 约 1.6–1.8 h；共享/较慢环境曾达 ~7 h，因此预算取保守区间）。新模块仅粗尺度小头，增量显存/计算按 <10% 估计。

| 阶段 | 运行数量 | 单次估计 | GPU·h 总量 | 说明 |
|---|---:|---:|---:|---|
| CPU 预检、数据泄漏检查、门控/反事实单元测试 | 1 | 0 GPU·h | 0 | 必做，未通过不得上 GPU |
| Fold 0 Pilot（A1–A4；若 DR-ULTRASOUND 已有可复用 A1，则 3 条） | 3–4 | 2–4 h | **6–16 GPU·h** | 4 张安全 GPU 并行，壁钟约 1–4 h |
| 五折 OOF（A1–A4；A0 复用历史） | 15–20 | 2–4 h | **30–80 GPU·h** | 4 张 GPU 轮转，壁钟约 8–20 h |
| External 一次性推理（A0/A4，必要时 A1） | 2–3 arms × 853 | <1–2 h/arm | **约 2–6 GPU·h** | 只在冻结后运行 |
| **合计上限** | — | — | **约 38–102 GPU·h** | 不含其他并行任务；不抢占其他 GPU 进程 |

**存储与调度：**

- 建议最多使用 4 张当前空闲的 H20-3e；不共享显存紧张的 GPU、不终止其他任务；
- 仅保留每个 arm 的 `checkpoint_final`（主）和必要的 `checkpoint_best` 诊断副本；预计 20–40 GB 临时模型/预测空间；
- 病例级 UID/预测/日志写入 `local/` gitignored 目录，Git 只保存合成报告、配置、哈希和聚合结果；
- 不启动本设计的任何 GPU 任务，直到用户明确批准并完成新目录/脚本的独立 preflight。

---

## 9. 风险、已知限制与停止条件

### 9.1 主要风险

1. **源域目标模式缺失：** Retrospective 621 中严格 A 型劫持为 0；反事实合成是合理补偿，但不等价于真实 Multicenter 背景分布，可能无法完全迁移。
2. **反事实捷径：** 粘贴 patch 可能产生边缘/灰度不自然赝像；必须只用于门控分支、做羽化/强度匹配和 CPU 审计，且不将 synthetic patch 纳入像素分割损失。
3. **门控压制真实胸腔：** 如果 `Q_L` 学成“心脏中心附近的小圆”，可能降低 ID6 Recall；以 Recall、ID1–ID5、自然图像 field Dice 作为硬保护。
4. **轴先验错误：** ID1 或 ID4/5 预测缺失会让 `θ_R^prior` 失效；DACR 必须按结构置信度降权，不能把坏轴变成强门控。
5. **APDR 混入创新：** 本项目已有 DR-ULTRASOUND 且 ARFU/FSDA-DG 已公开解剖增强；因此不能把 APDR 单独宣传为新贡献，必须用 A1 对照隔离。
6. **文献核验缺口：** KASM、ARFU、DCA-Det 的全文为付费墙；本报告不编造它们的精确 backbone/loss/数据集细节，正式论文引用前应补充机构版权全文核验。
7. **外部历史暴露：** External 853 过去已被历史研究多次观察；本设计中“一次性”是新协议的冻结评价，不是从未被看过的绝对独立测试。

### 9.2 停止条件

- Fold 0 安全失败（ID6 Recall 或 ID1–ID5 Dice 超过容忍度、无效病例增加）→ 立即 NO-GO，不调参数重试；
- Fold 0 门控无反向选择能力（真实胸腔与反事实场无差异）→ 停止，不把责任归为“再多训几轮”；
- 五折 Full/Reference 无临床有意义改善，或只有合成指标改善 → 停止主方案；
- External Multicenter 改善但 Prospective 出现显著伤害 → 不宣称通用 DG；不以外部队列回调；
- 任何一步出现目标域数据进入训练、用外部队列调参、用医生 GT 角度作为推理输入、或把 ID6 输出回灌 Reference 的闭环 → 实验无效并停止。

---

## 10. 最终建议

### 10.1 唯一主方案

**DA-CFG（Dual-Axis-conditioned Counterfactual Field Gating）**：

> 在严格 Retrospective 621 单源训练下，使用 E0-R 联合训练；以非 ID6 多类别上下文构造 leave-one-out 胸腔场先验；以模型自身生成的 Card 轴与 Reference 先验轴做**单次、停梯度**场门控；以源域反事实困难负样本训练“胸腔样外观不等于胸腔位置”的判别能力；最终只评价冻结几何后的 Full Angle 与 ID6/ID1–ID5 保护指标。

### 10.2 唯一备选方案

**CFH-FSG（Counterfactual Hard-negative Field Semantic Gating）**：

- 如果 DACR 轴条件分支在 A4−A3 消融中无增量或导致退化，保留 A3；
- 仅保留 `Q_L`（非 ID6 类上下文）+ `L_cf`（源域反事实困难负样本）；
- 不再引入任何角度头、cross-attention 双轴残差或外部数据；
- 若 A3 仍不能通过五折/外部门槛，则本方向正式 NO-GO。

### 10.3 不建议的后续路线

- 不继续扩展 SEL-L Stage 搜索、SEL-LM、Side Head、Stage-wise Transfer；
- 不在冻结主干上继续堆叠 ACM、Global Context、Focal Loss、Boundary Loss、Topology Loss、ID6 Residual Head；
- 不使用 ToMo-UDA/ToMo-UDA++ 的目标域伪标签、目标域 OT、ANEL/EMA teacher 或 DCA-Det 的 domain-continual 训练；
- 不把 `Skeleton-mid`、`Hull`、M3 换名报告为新的深度学习创新；
- 不用 Retrospective 3 个远端样本或历史 OOF 表直接造五折离线负样本池；
- 不用 External GT 选择 λ、门控幅度、checkpoint 或任何病例。

---

## 11. 参考来源与核验状态

### 11.1 项目内权威与历史证据（只读）

- `docs/project/00_PROJECT_MASTER.md`—`docs/project/06_LABEL_SEMANTICS.md`、`docs/project/08_THESIS_RESEARCH_PRINCIPLES.md`、`docs/project/08_EVALUATION_PROTOCOL.md`
- `docs/original_specs/CARDIAC_AXIS_DATA_READING_SPEC_v1.md`、`docs/original_specs/CARDIAC_AXIS_METHOD_HISTORY.md`、`docs/original_specs/cardiac_axis_data_contract_v1.yaml`
- `reports/sel_l_external_dual_postprocessing_evaluation_v1.md`
- `reports/sel_l_hull_reference_external_evaluation_v1.md`
- `reports/sel_l_card_feature_space_audit_v1.md`
- `reports/reference_axis_M3_history_and_revalidation_v1.md`
- `reports/early_thorax_ID6_FP_HN1_feasibility_v1.md`、`reports/early_pregnancy_hard_negative_feasibility_v1.md`
- `reports/ID6_HNFP_parallel_experiments_v1.md`、`reports/ID6_MSBNP_fold0_evaluation_v1.md`
- `reports/ID6_anatomy_context_fold0_experiment_v1.md`、`reports/ID6_anatomy_parallel_experiments_v1.md`
- `reports/het_merged_id6_residual_head_fold0_pilot_v1.md`
- `reports/midgestation_migration_remote_fp_mechanism_v2.md`
- `reports/ID6_hard_negative_literature_dedup_v1.md`
- `reports/dr_ultrasound_fold0_preflight_v1.md`
- `reports/darl_literature_and_dedup_v1.md`
- `reports/next_round_experiment_campaign_v1.md`

### 11.2 文献（2027-01-02 核验）

1. Bin Pu et al. **Unsupervised Domain Adaptation for Anatomical Structure Detection in Ultrasound Images**（ToMo-UDA）. *ICML 2024*, PMLR 235:41204–41220. Official page: `https://proceedings.mlr.press/v235/pu24b.html`；官方 PDF `https://raw.githubusercontent.com/mlresearch/v235/main/assets/pu24b/pu24b.pdf`。**全文已核验**。
2. Bin Pu et al. **ToMo-UDA++: Unsupervised Domain Adaptation for Anatomical Structure Detection Using Enhanced Topology and Morphology Knowledge**. *International Journal of Computer Vision* 134:230 (2026). DOI `10.1007/s11263-025-02682-2`。**全文 PDF 已核验**。
3. Juncheng Guo et al. **Anatomical structures detection using topological constraint knowledge in fetal ultrasound**（KASM）. *Neurocomputing* 619:129143 (2025). DOI `10.1016/j.neucom.2024.129143`。**题名、作者、卷页、公开摘要/高亮已核验；全文付费墙，精确 loss/网络未核实**。
4. Bijuan Ren et al. **Anatomically-robust and feature-unbiased domain generalization for medical segmentation**（ARFU）. *Expert Systems with Applications* 298:129752 (2026 issue; online 2025). DOI `10.1016/j.eswa.2025.129752`。**题名、作者、DOI、公开摘要/高亮已核验；全文付费墙，精确 loss/网络未核实**。
5. Yingkai Wang et al. **Learning Semantic Directions for Feature Augmentation in Domain-Generalized Medical Segmentation**. arXiv:2507.23326v1 (2025). `https://arxiv.org/abs/2507.23326`。**全文 PDF 已核验**。
6. Zanting Ye et al. **FSDA-DG: Improving cross-domain generalizability of medical image segmentation with few source domain annotations**. *Medical Image Analysis* (2025). DOI `10.1016/j.media.2025.103704`；开放预印本 arXiv:2311.02583v2。**全文 PDF 已核验**。
7. Zhan Gao et al. **Domain-continual learning for multi-center anatomical detection via prompt-enhanced and densely-fused MedSAM**（DCA-Det）. *Information Fusion* (2026 issue; DOI online 2025). DOI `10.1016/j.inffus.2025.103614`。**题名、作者、DOI、公开摘要/高亮已核验；全文付费墙，精确 loss/数据顺序未核实**。

### 11.3 核验边界声明

本报告没有把付费墙论文的未读细节写成事实。KASM、ARFU、DCA-Det 的精确网络层数、loss 权重、数据划分与 baseline 数字在正式论文引用前需取得机构授权的全文再补；这不影响本报告的核心合规结论（ToMo/UDA 需要目标域、KASM 是全监督检测而非本项目像素级 SSDG、DCA-Det 是 domain-continual 而非 strict SSDG）。

---

**本报告的最终判断：** 在没有目标域图像、目标域伪标签和外部 GT 的严格条件下，最有希望且与历史失败路线实质不同的一条路线，是把问题从“再增强一个 ID6 局部头/困难负池”推进到 **非循环的解剖场先验 + 源域反事实困难负样本**。主方案 DA-CFG 值得进入一次 Fold 0 Pilot；备选 CFH-FSG 是其严格降级子集；若两者均不能通过预注册门槛，应停止本方向，而不是继续堆叠同机制模块。
