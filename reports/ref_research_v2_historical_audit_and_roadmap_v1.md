# REF Research V2：Reference 轴历史实验审计与下一阶段研究路线 v1

| 项目 | 内容 |
|---|---|
| 日期 | 2026-12-28 |
| 性质 | CPU-only 历史实验审计、失败机制分析、跨领域文献调研与下一阶段实验设计；**未训练、未推理、未使用 GPU、未修改 GT / Fold / Manifest / checkpoint / 历史预测 / 评价协议** |
| 新增文件 | 本报告（唯一） |
| 评价协议 | `docs/project/08_EVALUATION_PROTOCOL.md`（V2.1，未修改） |
| 标签语义权威 | `docs/project/06_LABEL_SEMANTICS.md`（v1.2，未修改） |
| GitHub 核验 | `git fetch origin` 成功；`origin/main = 8c8f52d`；本地 `main = 40d3e0a`（领先 1 个 REF-P0 提交，尚未 push）；工作区另有其他任务的未提交修改，本轮未触碰 |

> **总原则：** 先证明过去为什么失败，再决定未来做什么。本轮不预设中孕数据一定有用或一定无用；不为了凑齐论文三部分而强行制造 REF 正面结果。

---

## 0. Executive Summary

1. **Reference 误差的主导项是 B0 几何定义残差，不是分割定位。** B0（ID6 最大 8-连通域质心 → ID1 最大 8-连通域质心）在 **GT Mask** 上相对 `manual_ref_axis` 的 MAE 已达 **2.502° / 2.774° / 2.793°**（Retrospective / Multicenter / Prospective）。GT 地板与 Pred 误差几乎同量级（97%、97%、110%；Prospective 的 Pred 甚至低于 GT 地板）；把 Pred 质心换成 GT 质心，均值只差 **+0.073° / +0.082° / −0.259°**（前两者 CI 跨 0）。
2. **"质心越准 → Reference 越准"在本数据中不成立。** d6、d1 幅值与 Δe 的 Spearman ρ≈0，95% CI 全部跨 0；方向变化几乎完全由质心偏移的**垂直分量**决定（ρ = 0.983–0.989）。
3. **Reference 的尾部失败是"连通域身份错误"（hijack），不是边界精度。** Multicenter 全部 Reference >20° 病例都由 ID6 或 ID1 的最大连通域选错解释（0 例外）；远端纯背景 ID6 分量在 Multicenter 为 29–33 例/模型，Prospective 为 0，Retrospective 仅 1.7%–2.5%。
4. **中孕→早孕的深度特征迁移已被否证，但只否证了"当前纯 Encoder 深度特征迁移"这一方案。** REF-P0 五折 OOF 显示：中孕训练 Probe 在早孕 Thorax s6 AUROC 0.857、Vertebra s6 0.923，但**均不优于早孕 HET-Merged**（0.884 / 0.938）；跨域与目标域参考差距 0.07–0.17；Heart context 跨域 AUROC 仅 0.520；Local background 在深层反而比 Remote 更难。浅层 s0/s1 虽有相对优势，但绝对判别力仅 0.62–0.74。
5. **分割侧 Reference 优化的空间已被量化封顶：** 在非尾部病例上，即使把 Pred Mask 换成 GT Mask，均值也只能改善约 0.07–0.08°；真正的分割侧空间只在 Multicenter 的 5–7 例连通域劫持尾部（对 Multicenter 均值影响约 0.4°）。
6. **唯一有真实正向信号的方法族是"心脏锚点连通域选择"（M1/M3）。** HET-Merged + Multicenter：M1（仅选 ID6）Ref 3.281→2.878°、Ref>10° 7→3、Full 3.555→3.269°；M3（ID1+ID6）Ref→2.737°。但 M3 的**前瞻唯一新伤害来自 ID1 选错**（1.34°→11.94°）。ID6-only 是尚未被正式预注册评价的安全候选。
7. **没有独立医生单轴 Reference GT。** 医生缓存只有 Full Angle（External 853；Internal 621 无医生数据）。High consensus Full MAE = 2.898°，High individual MAE average = 3.507°；两者不可混用，也不能用于 Reference 单轴结论。
8. **下一项唯一推荐实验：REF-ID6-SAFE（CPU-only，无训练）。** 冻结 ID1 为 B0 最大连通域，仅对 ID6 做心脏锚点选岛，并加预注册安全门；在现有 E0/E3/HET-Merged 的 OOF 与外部 ensemble 预测上，对三队列与 Ne/Po 做配对 Bootstrap 评价。**不建议立即启动任何新训练。**

---

## 1. GitHub 与本地仓库核验

| 项目 | 结果 |
|---|---|
| 远端 | `origin/main = 8c8f52d`（`docs(sel-enc): audit SEL-L convergence and extension feasibility`） |
| 本地 HEAD | `40d3e0a`（`exp(REF-P0): audit cross-gestational encoder feature transferability`），领先 origin/main 1 个提交，**尚未 push** |
| 工作区分支 | `main` |
| 其他任务未提交文件 | `docs/project/03_EXPERIMENT_LOG.md`、`docs/project/README_项目文档索引.md`、`reports/experiment_archive_index_v1.md`、`docs/project/08_EVALUATION_PROTOCOL.md` 以及若干 SEL-ENC / 评价重构文件；**本轮保持原样，未修改、未暂存** |
| 禁止操作 | 未执行 `git pull / merge / rebase / reset / clean / stash`；未执行 `git push` |

**证据范围声明：** 远端核验已完成；文献 DOI 通过 Crossref / DataCite 在线核验（见 §6）。所有项目内数字均来自仓库既有报告与冻结产物，本轮未重算病例级指标。

---

## 2. 标签语义核验（最高优先级）

权威来源：`docs/project/06_LABEL_SEMANTICS.md`（v1.2）、`scripts/mid_label_id_codec.py`。

### 2.1 早孕期 Dataset501（7 类）

| ID | 语义 | Reference 相关角色 |
|---:|---|---|
| 0 | Background | 不参与几何 |
| 1 | 胸椎（Vertebra） | Reference 轴端点（ID6 质心 → ID1 质心） |
| 2 | 左侧肋骨 | 不参与当前几何 |
| 3 | 右侧肋骨 | 不参与当前几何 |
| 4 | 左侧心脏 | Card 轴 |
| 5 | 右侧心脏 | Card 轴 |
| 6 | 胸腔（Thorax） | Reference 轴另一端点 |

### 2.2 中孕期 Dataset503（原始 10 类）→ Dataset504（正式合并）→ Dataset506/507（nnU-Net 内部编码）

| 版本 | 标签集合与规则 |
|---|---|
| Dataset503 原始 | `0` 背景；`1–4` 心脏（左房/左室/右房/右室）；`5` 胸椎；`6` 胸腔；`7` 心内缘；`8` 胸腔的一部分；`9` 室间隔 |
| Dataset504 正式合并 | **仅执行 `8 → 6`**：正式 ID6 = 原始 ID6 + 原始 ID8；ID9 保持 9；ID0–5、ID7 不变 |
| Dataset506/507 内部编码 | 仅正式 ID9 → 内部 ID8；内部 `0–7` 不变；**内部 ID8 = 室间隔，不是胸腔** |

### 2.3 必须记住的三条结论

1. **早孕 ID1（胸椎）对应中孕 ID5（胸椎），不是中孕 ID1（左心房）。**
2. **中孕完整胸腔是原始 ID6 + ID8；内部 ID8 是室间隔。** 任何"中孕胸腔"监督必须明确写清是原始 ID6+ID8 合并后的正式/内部 ID6。
3. **相同数字 ≠ 相同解剖。** 唯一数字与概念都相同的是 ID0 背景；ID6 胸腔概念相同但标注体系/边界不同，仍需逐项核实。

### 2.4 历史实验语义核对

| 实验 | 中孕监督语义 | 核对结果 |
|---|---|---|
| E2 / E3 / E3-Merged / HET-Merged / HET-PSM | E3-Merged 起使用合并胸腔（ID6+ID8→6） | 语义正确；E1/E2 早期版本按当时 10 类输出头，未改历史权重 |
| R1-B / R1-C | 中孕胸腔 = ID6+ID8 合并 | 报告明确说明 |
| 跨孕周四路线（Binary/SDF/AWCL/Proto） | 中孕胸腔 ID6+ID8 合并 | 语义正确 |
| REF-P0 | 中孕 Thorax = ID6+ID8；Vertebra = ID5；Heart = ID1–ID4；早孕 Thorax = ID6；Vertebra = ID1 | 标签审计通过；Ignore 类别未混入 Background |
| 中孕内部 ID8 | 室间隔 | 未与原始 ID8 混淆 |

**结论：** 现有正式实验的标签语义未发现类别混淆；本轮不再重做标签映射，但后续任何新实验必须沿用同一语义表。

---

## 3. 历史实验去重矩阵

### 3.1 分割 / 迁移类

| 实验 | 数据来源 | 结构监督 | 架构 / 迁移方式 | 核心变量 | 主要结果（Reference 为主） | 失败原因 / 判定 | 是否值得复用 |
|---|---|---|---|---|---|---|---|
| E0 | 早孕 5 折 | 早孕 7 类 | nnU-Net v2 基线 | — | Internal 2.575°；External 2.701°（Multi 2.856 / Pros 2.534） | 基线，非失败 | **是（基线）** |
| E2 | 早孕 + 中孕 | 早孕 7 类 + 中孕 10 类 | 全网络迁移 | 迁移范围 | Internal 2.458°；External 3.085° | 外部 5 例 ID6 最大分量翻转，Ref +29.6~+43.6° | 否（NO-GO） |
| E3 | 早孕 + 中孕 | 同上 | Encoder-only | 迁移范围 | Internal 2.404°；External 2.922° | 外部 1 例 ID1 完全丢失；不优于 E0 | 否（NO-GO） |
| E3-Merged | 早孕 + 中孕合并 | 中孕 ID6+ID8→6 | Encoder-only | 中孕胸腔合并 | Internal 2.464°；External 2.822° | 外部 +0.121°，无稳定增益 | 否（NO-GO） |
| HET-PSM | 早孕 + 中孕 | 中孕合并 | 共享 Encoder + 多任务 | 多任务监督 | Internal 2.440°；External 2.919° | 均跨 0，无稳定增益 | 否（NO-GO） |
| HET-Merged | 早孕 + 中孕合并 | 中孕 ID6+ID8→6 | Encoder-only | 初始化来源 | Internal 2.468°（n=620）；External 2.904° | 外部由少数尾例驱动，中位数几乎不变 | 部分（当前最佳主干，但非 Reference 增益） |
| R1-B / R1-C | 早孕 + 中孕 | 中孕选择性监督范围 | Encoder-only | 源监督类别范围 | Internal 2.5066 / 2.5785°；Multi 3.2365 / 3.2526° | 9 个主要 Reference 比较 CI 全跨 0；退化集中在 4 例 Multicenter 分量翻转 | 否（STOP） |
| 四路线 Binary | 早孕 + 中孕 | 中孕胸腔 Binary | 早孕适配 | 迁移目标 | External Ref 2.905–2.980°；Multi 相对 E0 显著变差 | 未改变 ID6 场级假阳性；Multicenter Ref 变差 | 否（NO-GO） |
| 四路线 SDF | 同上 | 中孕胸腔 SDF | 早孕适配 | 迁移目标 | 同上 | 同上 | 否（NO-GO） |
| 四路线 AWCL | 同上 | 中孕解剖感知对比 | 早孕适配 | 迁移目标 | 同上 | 同上 | 否（NO-GO） |
| 四路线 Proto | 同上 | 中孕原型 | 早孕适配 | 迁移目标 | 同上 | 同上 | 否（NO-GO） |
| JT-J / JT-J-Balanced | 早孕 + 中孕 | 双孕周联合 | 双 Decoder 联合训练 | Loss 权重 | Fold 0 配对无显著差异 | 无稳定增益 | 否（NO-GO） |
| M1 / M1.1 辅助角度头 | 早孕 | 早孕 7 类 + 角度辅助 | GAP / 4×4 空间辅助头 | 辅助监督 | Internal 2.530 / 2.603°；External 2.747 / 2.911° | GAP 塌缩；4×4 可学习但弱于 Mask 几何，且不接入分割路径 | 否（NO-GO） |
| JT-C SoftCentroid | 早孕 Fold 0 | 早孕 7 类 + 质心损失 | 辅助监督 | 质心损失 | Ref 2.292→2.975°（+0.683 [−0.062,+2.094]） | 单折阴性；ID1 塌陷病例主导 | 否（NO-GO） |
| JT-C ID1Heatmap | 早孕 Fold 0 | 早孕 7 类 + ID1 热图 | 辅助监督 | 热图监督 | Ref 2.292→2.991°（+0.698） | 单折阴性；ID1 Dice −0.0045 | 否（NO-GO） |
| HET-ID1-CENTROID | 早孕 Fold 0 | 早孕 7 类 + ID1 质心 | 辅助监督（λ=1.0） | 质心监督 | ID1 Dice −0.0006；质心误差 −0.005 px；Ref B0 +0.087°、M3 +0.064° | 定位未改善，测量无增益 | 否（NO-GO） |
| HET Side Loss / Side Head | 早孕 Fold 0 | 早孕 7 类 + 侧输出 | 辅助头 / 辅助损失 | λ / 头结构 | 无显著 λ 效应；λ=0.20 变差；B/C 无增益 | 无测量收益 | 否（NO-GO） |
| ID6 Boundary Loss | 早孕 Fold 0 | 早孕 7 类 + ID6 边界 | 损失 | 边界推拉项 | 三个测量 Δ 点估计全部变差；ID6 边界四指标变差 | 体积均衡缺失，压小 ID6 | 否（NO-GO） |
| ID6 Residual Head | 早孕 Fold 0 | 早孕 7 类 + ID6 残差头 | 网络结构 | 冻结主干 | ID6 Dice +0.000004；Ref/Full 无改善 | 无增益；旧 ID2 损害为 TTA 口径假象 | 否（NO-GO） |
| ID6-ACM | 早孕 Fold 0 | 早孕 7 类 + ID6 解剖上下文 | 网络结构 | 上下文模块 | 所有队列 Ref Δ CI 跨 0；远端 FP 反而变差 | 未减少远端假阳性，未改善 Reference | 否（NO-GO） |
| ID6-HNFP（HNBS/FPR/PNE/Global） | 早孕 Fold 0 | 早孕 7 类 + 困难负样本/原型 | 4 条并行路线 | 负样本策略 | 四条全部 NO-GO；HNBS 使 Prospective Ref 显著恶化 +0.083° | 1% 困难负样本惩罚过强；其余无远端 FP 抑制 | 否（NO-GO） |
| ID6-MSBNP | 早孕 Fold 0 | 早孕 7 类 + 多尺度原型 | 网络结构 | 原型对比 | External Full +0.252 [+0.070,+0.436]；Ref +0.104（ns）；远端 FP 病例 91 vs 52 | 解冻末层 decoder 的原型对比引入漂移 | 否（NO-GO） |
| SEL-ENC（SEL-L） | 早孕 Fold 0/1 | 早孕 7 类 | 选择性 Encoder 迁移 | 迁移层 | Fold 1 Card +0.022°（未复现）；Ref −0.075°；Full −0.058° | Fold 1 未复现 Fold 0，Card 无支持 | 否（NO-GO） |
| REF-P0 | 早孕 5 折 OOF + 中孕 | 冻结 Encoder + Linear Probe | 特征迁移审计 | 冻结特征 | 中孕 Probe 早孕 Thorax s6 0.857 vs HET 0.884；Vertebra s6 0.923 vs 0.938；s7 0.809 vs 0.932；跨域-目标域差距 0.07–0.17 | 语义深层无优势；Heart context 跨域失败；Remote BG 无优势 | 否（纯深度特征迁移 NO-GO） |
| 跨孕周解剖关系 Pilot | GT 几何 | 关系监督 | 关系损失 | R1/R2 | 未启动训练 | R1 方向分量 ≡ Reference Axis（逐例 2.84×10⁻¹⁴），构成目标泄漏 | 否（STOP） |

### 3.2 几何 / 后处理类

| 实验 | 数据来源 | 结构监督 | 方法 | 核心变量 | 主要结果 | 失败原因 / 判定 | 是否值得复用 |
|---|---|---|---|---|---|---|---|
| B0 | GT / Pred | ID1、ID6 | ID6 最大 8-连通域质心 → ID1 最大 8-连通域质心 | — | GT 2.502 / 2.774 / 2.793°；Pred 2.575 / 2.856 / 2.534° | 唯一全覆盖、可普遍保留的 Reference 估计器 | **是（基线）** |
| R1 距离变换加权质心 | GT / Pred | ID1、ID6 | 距离变换加权质心 | 质心定义 | GT 46.449°；Pred 46.405° | 加权质心改变两端有效中心，方向严重不稳定 | 否（NO-GO） |
| R2 肋骨中点 | GT / Pred | ID1、ID2、ID3 | ID1 → 双肋骨质心中点 | 几何对象 | GT 10.766°；Pred 8.351° | 几何对象被替换，"肋骨间中点—胸椎"不是参考轴 | 否（NO-GO） |
| R3 ID6/肋骨等权中心 | GT / Pred | ID1、ID2、ID3、ID6 | ID1 → 等权中心 | 几何对象 | GT 2.929°；Pred 2.735°；配对 +0.286° [0.123,0.469] | 与 B0 高度相关（~0.995），仅小幅重排，配对后更差 | 否（NO-GO） |
| R4 全前景质心 | GT / Pred | ID1–ID6 | 全部前景质心 → ID1 | 几何对象 | GT Internal −0.352°、Pros −0.230°、Multi −0.040°（ns）；**Pred Multi +0.975° [+0.360,+1.700]** | GT 有真实信号，但 Pred 被 7 例远处小分量/假阳性拉扯（最大 +77.97°） | 仅诊断（定义有潜力，Pred 不稳健） |
| M1（CA-1 仅 ID6） | HET Pred | ID4+ID5 锚点 | 训练折 GT 先验 (d/R, ρ) 选 ID6 分量 | 是否重选 ID6 | Multi Ref 3.281→2.878°；Ref>10° 7→3；Full 3.555→3.269°；5 例改变 | 未做正式预注册、全队列配对 CI 与安全门 | **是（下一步候选）** |
| M2（CA-1 仅 ID1） | HET Pred | ID4+ID5 锚点 | 仅重选 ID1 | 是否重选 ID1 | Multi Ref 3.281→3.140°；Prospective 出现 1 例 1.34°→11.94° | ID1 候选与锚点几何关系弱，评分易偏好碎片 | 否（高风险） |
| M3（CA-1 ID1+ID6） | HET Pred | ID4+ID5 锚点 | 同时重选 ID1/ID6 | 双端选岛 | External Ref 2.904→2.634°（−0.269 [−0.545,−0.051]）；Multi −0.544；Pros +0.026；仅 7 例改变 | 收益全在 Multicenter；前瞻 1 例 ID1 新伤害；E0 引入 57° 新失败 | 条件复用（机制证据） |
| G1 面积门控 | Pred | ID6 | 面积 >Q99 触发，选替代分量 | 面积阈值 | 触发 46–48 例，成功替换 0 例 | 触发集合与真实失败集合不相交 | 否（NO-GO） |
| F0 / F1 / F1.1 场级审计 | GT + Pred | ID6 | 7 特征异常评分 | 诊断 | AUC 0.96–0.998；Q99 Precision 0.075–0.094 | 不可跨队列部署；仅诊断 | 是（诊断定义） |
| N1 分量锚定 | Pred | ID4/ID5 | 用心脏锚点反选 ID1/ID6 | 诊断 | 621 例中仅 3 例真实选择歧义 | 循环依赖；无独立解剖参考 | 否（NO-GO） |
| FP-HN1 | 早孕 | ID6 困难负样本 | 在线挖掘远端纯背景 FP | 负样本 | 仅 3 epoch smoke；0/621 严格模式；3/621 弱模式 | 训练折几乎无目标模式，无法支撑五折 | 仅 CONDITIONAL（在线/嵌套） |
| Ridge residual refinement | Fold 0 | 质心特征 | 岭回归残差修正 | 回归 | Ref −0.046 [−0.200,+0.075]；**Full +0.179 [+0.007,+0.360] 变差** | 无正式报告；不得引用 | 否 |
| Measurement-aware deformation | GT/Pred | ID4/ID6 | 神谕旋转/位移 | 诊断 | ID6 法向位移 2 px：Ref 2.575→1.956°；ID4 旋转 2°：Full −0.125° | 使用 GT 方向，仅上界诊断 | 否（Oracle） |

### 3.3 评价 / 医生类

| 实验 | 数据来源 | 方法 | 主要结果 | 结论 |
|---|---|---|---|---|
| 医生 Full Angle 整理 | External 853 × 9 医生 | PNG TAR，两线锐角 | 建立 `local/doctor_audit/doctor_full_angle_png_only.csv` | 医生缓存**无 Card/Reference 单轴语义** |
| 医生 AI 一致性 | External 853 | ICC / CCC / 分层 | AI vs High consensus Full CCC 0.846、ICC(2,1)=0.666 | 仅 Full Angle；不能用于 Reference 单轴 |
| 高年资共识审计 | External 853 | 三人逐例平均角 | High consensus 2.898°；High individual 3.507°；Internal 621 N/A | 两种口径必须分开报告 |
| 评价体系重构 | 1474 | A/B 两套表 | Card/Ref/Full 分开；OOF 3.639°、External 3.739° | 已确立四层评价 |

---

## 4. Reference 误差的真正来源（机制分析）

### 4.1 误差预算：定义残差主导

| 队列 | GT Mask B0 MAE | Pred B0 MAE | Pred − GT | GT 地板占 Pred 比例 |
|---|---:|---:|---:|---:|
| Internal 621 | 2.502° | 2.575° | +0.073° | 97.2% |
| Multicenter 442 | 2.774° | 2.856° | +0.082° | 97.1% |
| Prospective 411 | 2.793° | 2.534° | −0.259° | 110.2%（Pred 低于 GT 地板） |

- **GT 地板 = 质心连线与医生手绘参考线的系统性定义差异**，不是模型性能，也不能由任何分割改进消除。
- Prospective 的 Pred 低于 GT 地板，是因为 Pred 是 GT 的**衰减版本**（OLS 斜率 0.49 / 0.68 / 0.56），大误差被压小、小误差被放大；改善病例中 73%–83% 是"幅度收缩"，真正"跨越医生线"的只有 17%–26%。
- B0 相对医生线存在系统性带符号偏置：均值 **−0.32° / −0.05° / −0.37°**（中位 −0.42° / −0.38° / −0.49°）。

### 4.2 定位误差与测量误差解耦

| 指标 | 结果 |
|---|---|
| d6、d1 幅值 vs Δe | Spearman ρ≈0，95% CI 全跨 0 |
| 质心偏移垂直分量 vs 轴向变化 | ρ = 0.983 / 0.984 / 0.989 |
| 质心偏移平行分量 vs 轴向变化 | ρ = 0.25 / 0.06 / 0.13 |
| GT→Pred 轴向方向变化 MAE | 2.03° / 2.07° / 2.05° |
| 高 Dice 但 Ref >10° 病例 | 存在（如 Multicenter 3 例 Dice6 ≥0.95 且 Ref 10.0–11.8°，无劫持） |

**结论：** 方向只对"垂直于 B0 轴的质心错位"敏感；沿轴平移不改变方向。因此"把质心修得更准"与"把 Reference 修得更准"不是同一件事。

### 4.3 尾部失败：ID6 / ID1 连通域身份错误

- Multicenter 四路线中，全部 Reference >20° 病例都由 ID6 或 ID1 的连通域身份错误解释（0 例外）；中位误差：ID1 劫持 61.6°、ID6 劫持 44.5°、两者同时 22.3°。
- Multicenter ID6 分量数均值 1.43–2.05，显著高于 Prospective（1.00–1.01）与 Retrospective（1.02–1.05）。
- 远端纯背景 ID6 分量：Multicenter 29–33 例/模型；Prospective 0；Retrospective 1.7%–2.5%。
- 多中心有 35%–42% 的 ID6 FP 像素位于距 GT 胸腔 >50 px；Prospective 为 0。
- **Retrospective 中严格 Multicenter 模式（最大 ID6 分量 100% 为 GT 背景且真实胸腔在另一分量）为 0/621**；严重 ID6 定义 1/621；远端 ≥2% 纯背景分量 3/621（Fold 3–4）。

**机制结论：** 尾部失败是**目标域场级分布问题**，不是网络容量或 Dice 不足；它几乎只出现在 Multicenter，因此无法在 Retrospective 五折中通过监督学习获得足够正例。

### 4.4 为什么中孕特征迁移失败

REF-P0 五折 OOF 关键证据：

| 比较 | Stage | 结果 |
|---|---|---|
| MID-HET cross vs EARLY-HET cross（Thorax） | s6 | 0.857 vs 0.884（Δ −0.027 [−0.033,−0.021]，q<0.001，5/5 折为负） |
| MID-HET cross vs EARLY-HET cross（Vertebra） | s6 | 0.923 vs 0.938（Δ −0.015，q=0.001） |
| MID-HET cross vs EARLY-HET cross（Vertebra） | s7 | 0.809 vs 0.932（Δ −0.124，q<0.001） |
| 跨域 vs 目标域参考（同 Encoder） | s6 | Thorax 0.857 vs 0.962（Δ −0.105）；Vertebra 0.923 vs 0.991（Δ −0.068） |
| Heart context 跨域 AUROC | s6 | 0.520（目标域 0.994） |
| Local vs Remote background（MID-HET cross） | s6 | Thorax local 0.839 vs remote 0.923（local 更难） |
| 浅层 s0/s1 相对优势 | s0/s1 | 绝对判别力仅 0.62–0.74 |

**解释：** 中孕 Encoder 确实含有可线性读取的跨孕周胸腔/胸椎信号，但语义深层（s5–s7）不优于早孕 HET-Merged；跨域与目标域差距 0.07–0.17；心脏上下文几乎完全不可迁移；远端背景在深层并非主要混淆源（局部背景更难）。因此"直接复制中孕深层特征"被否证，但**不能外推为"中孕数据对 Reference 完全无价值"**。

### 4.5 为什么固定几何候选失败

- R1/R2 在 **GT Mask** 上即严重失败（46.449° / 10.766°），说明是几何定义问题，不是分割问题。
- R3 与 B0 高度相关（双角相关 ~0.995），仅小幅重排，配对后仍显著更差（+0.286°）。
- R4 在 GT 上 Internal −0.352°、Prospective −0.230°，说明**定义本身可能有改进空间**；但 Pred 上 Multicenter +0.975°，因为全前景质心会被远处假阳性/小分量拉扯。R4 是"定义有信号、Pred 不稳健"的典型混杂案例，不能简单判定"几何定义路线无效"。

### 4.6 为什么 M3 只在 Multicenter 成立

- M3 用训练折 GT 先验 `(d/R, ρ)` 给 ID1/ID6 候选分量打分；External 853 仅 7 例被改变（Multicenter 6 / Prospective 1），全部收益来自 6 例多中心大岛替换。
- Multicenter：Ref −0.544° [−1.069,−0.131]，Ref>20° 5→0；Prospective：Ref +0.026° [0.000,+0.077]，新增 1 例 ID1 选错（1.34°→11.94°）。
- E0 + M3 会引入 1 例 57° 新失败；E3 + M3 部分成立；只有 HET-Merged + M3 达到 Oracle 上限。
- **M3 不是通用后处理；ID1 重选是前瞻新伤害的来源。**

### 4.7 哪些结论仍然不能下

1. 不能因 REF-P0 NO-GO 就断定"中孕数据对 Reference 无价值"——只否证了当前纯 Encoder 深度特征迁移。
2. 不能因 R1–R3 失败就断定"所有替代几何定义都无效"——R4 在 GT 上有正信号，只是 Pred 不稳健。
3. 不能因 Dice 改善就推断 Reference 改善；也不能因 Full Angle 改善就推断两轴均改善（已有 Ref 严重错误但 Full 正常的病例）。
4. 不能把 GT 几何、Oracle、神谕扰动当作可部署性能。
5. 不能用 External 853 反复调参后再宣称外部验证。

---

## 5. 哪些已有结果可以继续利用

| 资产 | 用途 | 边界 |
|---|---|---|
| B0（`src/cardiac_axis/masks.py::reference_axis_from_mask`） | 唯一全覆盖、可普遍保留的 Reference 估计器 | 定义地板 2.5–2.8°，不可宣称高精度 |
| GT Mask B0 地板（2.502 / 2.774 / 2.793°） | 量化任何新方法的天花板 | 不是模型性能 |
| F0/F1 的远端 FP 与 hijack 定义 | 失败机制诊断、评价指标 | 诊断性，不是临床门控 |
| M1（仅 ID6）Multicenter 结果 | 下一步预注册实验的直接依据 | 尚未完成全队列配对 CI 与安全门 |
| M3 的 `(d/R, ρ)` 先验与 `scripts/50/51` | 可复用的冻结实现 | 只作机制证据，不作通用部署 |
| REF-P0 的 5 折 OOF Linear Probe 管线与 checkpoint SHA | 特征审计复现 | 结论为 NO-GO，不再扩展 |
| 四层评价协议（V2.1）与 10,000 次配对 Bootstrap（seed=42） | 所有后续统计 | 不得修改协议 |
| `local/phase0/fixed_gt_v1.csv` 的 `manual_card_axis / manual_ref_axis / manual_full_angle` | 冻结 GT | Gold-derived，不是独立医生单轴 GT |
| 冻结脚本 `scripts/34 / 50 / 51 / 72 / 74` | 复现与复用 | 不新增脚本副本 |

---

## 6. 跨领域文献调研

**核验方式：** 以下 5 篇核心文献的 DOI 均经 Crossref / DataCite 在线核验（作者、题名、venue、年份与 DOI 一致）。项目内既有综述报告（`reference_axis_transfer_reassessment_literature_review_v1.md`）已核验过的条目，本轮仅用于对照。

| # | 文献（作者 / 年份 / venue / DOI） | 原论文解决的底层问题 | 与本项目的相似性 | 原方法依赖的前提 | 我们的数据是否满足 | 需要的修改 | 主要风险 | 适用性判定 |
|---|---|---|---|---|---|---|---|---|
| 1 | Wang, Dai, Póczos, Carbonell. *Characterizing and Avoiding Negative Transfer*. CVPR 2019. DOI: 10.1109/CVPR.2019.01155 | 源任务/源数据可能损害目标任务；如何定义并避免负迁移 | E2/E3/HET 迁移在外部变差；REF-P0 深层特征无优势 | 可估计源-目标相关性；有验证信号 | 部分满足：可用训练折估计源相关性；但外部不可用于选择 | 只用于"预注册源筛选/停止规则"，不直接改网络 | 源相关性分数可能与终点循环 | **高（支持 NO-GO 与安全门）** |
| 2 | Siddiqi & Pizer (eds.). *Medial Representations: Mathematics, Algorithms and Applications*. Springer, 2008. DOI: 10.1007/978-1-4020-8658-8 | 用中轴/中面表示形状，替代单点质心 | Reference 轴是"胸腔—胸椎"方向，质心连线与医生线有 2.5–2.8° 残差 | 需要干净的二值 Mask；中轴对边界噪声敏感 | 满足（GT/Pred Mask 可用）；但缺独立医生单轴 GT | 用胸腔中轴/主轴方向替代 ID6 质心 | 对 ID6 远端 FP 同样敏感；可能过拟合 GT | **中（几何定义候选，需先补医生单轴标注）** |
| 3 | Tang, Medioni, Lee. *N-Dimensional Tensor Voting and Application to Epipolar Geometry Estimation*. IEEE TPAMI 2001. DOI: 10.1109/34.946987；Loss, Bebis, Parvin. *Iterative Tensor Voting for Perceptual Grouping of Ill-Defined Curvilinear Structures*. IEEE TMI 2011. DOI: 10.1109/TMI.2011.2129526 | 从不完整、含噪的局部结构中稳健推断整体方向/曲线 | 预测 Mask 常断裂、多分量、有远处假阳性 | 需要局部方向估计与尺度参数；计算量较高 | 满足 2D Mask；但参数需预注册 | 用张量投票从 ID1/ID6 多分量推断主轴 | 参数多、可解释性弱、易过拟合小样本 | **低–中（机制候选，优先级低于 M1）** |
| 4 | Ilse, Tomczak, Welling. *Attention-based Deep Multiple Instance Learning*. ICML 2018. arXiv:1802.04712. DOI: 10.48550/arXiv.1802.04712 | 从"包"中选择真正正例，只需包级标签 | 每个病例有多个 ID6 候选分量，只有一个是真胸腔；病例级 GT 已知 | 需要训练；包级标签充足 | 满足（621 例病例级标签）；但目标域劫持正例极少 | 把每个连通分量当 instance，用心腔/胸椎上下文做 attention 评分 | 训练可能退化为"选最大分量"；需五折 | **中（训练侧升级候选，须在 M1 之后）** |
| 5 | Oktay et al. *Anatomically Constrained Neural Networks (ACNNs)*. IEEE TMI 2018. DOI: 10.1109/TMI.2017.2743464 | 用学习到的解剖形状先验约束分割 | 胸腔/胸椎形状先验可约束场级输出 | 需要形状先验训练集；端到端训练 | 满足；但本项目已试过边界/拓扑/质心/侧头损失，均 NO-GO | 用形状先验替代像素损失 | 已有同类失败证据；增益可能只在 Dice | **低（已有间接否证）** |

### 6.1 已在本项目测试过的同类文献（不再作为新方向）

- **Fu et al., AWCL, MICCAI 2023（10.1007/978-3-031-25066-8_23）**：已作为四路线之一完成五折，External Ref 2.905–2.980°、Multicenter 显著变差 → **NO-GO**。
- **FTU-Seek（Biomedicines 2026, 10.3390/biomedicines14091935）**：困难负样本机制已在 ID6-HNFP（HNBS/FPR/PNE/Global）与 FP-HN1 中测试 → **NO-GO / CONDITIONAL**。
- **Clough et al., 拓扑损失（TPAMI 2020, 10.1109/TPAMI.2020.3013679）**：ID6 Boundary Loss 等结构约束已测试 → **NO-GO**。

### 6.2 文献综合判断

1. **负迁移文献支持"先筛选、再迁移、预设停止"**，与 REF-P0、四路线、R1-B/C 的阴性结果一致；但不能替代本项目自己的验证。
2. **中轴/形状表示是唯一与"2.5–2.8° 定义残差"直接对应的跨领域方法**；但其前提是能获得可信的医生单轴 Reference 标注，否则无法判断"更接近医生"。
3. **MIL 是唯一与"多连通域中选真胸腔"直接对应的学习范式**；它只需要病例级标签，理论上适合"训练集几乎没有劫持正例"的困境，但可能退化为选最大分量。
4. **张量投票**提供稳健方向推断的机制类比，但参数多、收益不确定，优先级低于 M1 与 MIL。
5. **ACNN/拓扑/困难负样本**已在本项目有间接或直接阴性证据，不再推荐。

---

## 7. 三个候选方向（A / B / C）比较与排序

### 7.1 方向定义

- **A. 早孕域内 Reference 优化**：只用早孕 ID1/ID6（及 ID4/ID5 锚点）标注。
  - A1：网络/监督设计（已大量测试：Side Head、Residual Head、ACM、HNFP、MSBNP、ID1 质心/热图、边界损失）→ 全部 NO-GO。
  - A2：连通域级 Reference 结构优化（M1/M3 族）→ 唯一有正信号、尚未正式预注册评价。
- **B. 中孕知识辅助迁移**：REF-P0（深度特征）NO-GO；四路线 NO-GO；R1-B/C NO-GO；仅浅层 s0/s1 有弱相对优势（绝对 AUROC 0.62–0.74）。
- **C. 跨孕周联合学习**：JT-J/JT-J-Balanced Fold 0 无显著差异；HET-PSM 无稳定增益；关系监督 Pilot 因目标泄漏在 Stage 0 停止。

### 7.2 候选方法（最多三个）

| 候选 | 方法 | 所属方向 | 科学依据 | 与历史失败路线的区别 | 可行性 | 额外成本 | 预期机制 | 可证伪性 | 论文贡献 |
|---|---|---|---|---|---|---|---|---|---|
| **C1（推荐）** | **REF-ID6-SAFE**：ID6-only 心脏锚点选岛 + 预注册安全门 | A2 | M1 Multicenter Ref −0.403°、Ref>10° 7→3；M3 前瞻伤害来自 ID1 | 不改 Encoder、不改像素损失；只做 ID6 分量选择；不重选 ID1 | **高**（CPU-only，复用 `scripts/50/51`） | 0 GPU；1–2 CPU 小时 | 用 ID4/ID5 锚点先验替换"背景大岛"为真实胸腔 | **高**（全队列配对 Bootstrap + 尾部计数） | Reference 部分的窄而真实的方法贡献 |
| **C2** | **MIL 胸椎/胸腔分量评分**：连通域为 instance，病例级标签训练 attention MIL | A2 / C | Ilse 2018；M1 证明"选岛"是机制瓶颈 | 不是像素级损失，不是固定几何先验，而是学习分量评分 | 中（需五折训练） | 1 次早孕五折训练（GPU） | 学习"胸腔应靠近心脏"的上下文评分，替代手工 `(d/R, ρ)` | 中（训练样本中劫持极少，可能退化为选最大分量） | 若成功，可升级为学习式组件选择 |
| **C3** | **形状感知 Reference 定义**：中轴/主轴方向替代质心连线 | A / 几何 | Siddiqi & Pizer 2008；R4 GT 有 −0.23~−0.35° 信号 | 不是质心变体（R1–R3），而是利用形状方向 | 中（需先补独立医生单轴 GT） | CPU 筛选 + 标注成本 | 降低 B0 的 2.5–2.8° 定义残差 | 高（GT 上即可否证） | 若成功，是 Reference 定义层面的贡献 |

### 7.3 排序结论

**C1 > C2 > C3**（按"当前证据 + 可行性 + 可证伪性"综合）：

- **C1** 有直接正向证据、成本最低、可立即预注册、且能堵住 M3 的前瞻伤害；
- **C2** 需要训练，且训练集几乎没有劫持正例，应在 C1 验证“选岛机制可安全成立”后再考虑；
- **C3** 的潜在天花板最高（2.5–2.8° 定义残差），但**缺少独立医生单轴 Reference GT**，无法判断"更接近医生"；应先作为数据需求推进，而不是现在训练。

**明确不建议：** B（中孕深度特征迁移）与 C（跨孕周联合学习）当前均无正向证据且已有大量阴性结果，不应继续投入；A1（像素/损失/辅助头）已穷尽，不应换名重做。

---

## 8. 唯一推荐实验：REF-ID6-SAFE

### 8.1 实验名称

**REF-ID6-SAFE：仅 ID6 心脏锚点连通域选择 + 预注册安全门（CPU-only，无训练）**

### 8.2 研究假设

> 在 HET-Merged 预测 Mask 上，Reference 尾部失败主要由 ID6 最大连通域被远端背景大岛劫持造成；仅对 ID6 做心脏锚点选岛（不重选 ID1）即可保留 Multicenter 的尾部收益，同时避免 M3 中 ID1 重选导致的前瞻新伤害。

### 8.3 历史证据

- HET-Merged + M1（仅 ID6）：Multicenter Ref 3.281→2.878°、Ref>10° 7→3、Full 3.555→3.269°（5 例改变）。
- HET-Merged + M3（ID1+ID6）：Multicenter Ref→2.737°，但 Prospective 出现 1 例 ID1 选错（1.34°→11.94°）。
- E0 + M1：Multicenter 2.856→2.845（几乎无变化）；E3 + M1：3.118→3.055。
- 远端纯背景 ID6 分量在 Multicenter 29–33 例/模型，Prospective 0，Retrospective 1.7%–2.5%。
- 0/621 Retrospective 病例满足严格 Multicenter 劫持模式 → 不能靠五折训练学习，只能做推理期选岛。

### 8.4 机制解释

- ID6 候选分量与心脏锚点 H2（ID4 最大分量 ∪ ID5 最大分量）的 `(d/R, ρ)` 分布，在训练折 GT 上高度稳定（ID6: 0.021±0.004 / 1.339±0.304）。
- 真正的胸腔应靠近心脏；远端纯背景大岛虽然面积大，但 `(d/R, ρ)` 远离先验，可被评分排除。
- ID1 胸椎小、候选碎片多、与心脏锚点关系弱，重选 ID1 风险显著高于收益 → 冻结 ID1 为 B0 最大连通域。

### 8.5 对照与实验组

| 组 | 定义 | 角色 |
|---|---|---|
| **ARM-0（对照）** | B0：ID6 最大 8-连通域 + ID1 最大 8-连通域 | 基线 |
| **ARM-1（实验）** | M1-ID6-only：ID6 用心脏锚点 `(d/R, ρ)` 评分选岛；ID1 固定为 B0 最大连通域 | 唯一主实验 |
| **ARM-2（对照）** | M3：ID1+ID6 均选岛 | 机制对照（验证 ID1 的增量与风险） |
| **ARM-3（诊断）** | M4 Oracle：用 GT 选与真实目标 IoU 最大的预测分量 | 仅诊断上界，不参与结论 |

**安全门（预注册，固定，不按结果调）：**
1. 仅当 ID6 候选数 >1 且选中分量 ≠ 原最大分量时，才允许替换；
2. 若选中 ID6 分量为空、或面积 < 原最大分量的 5%（该比例只由训练折 GT 分布确定，不得用外部队列调），拒绝替换；
3. ID1 永不重选；若 ID1 缺失，保持无效，不补值。

### 8.6 唯一主要变量

**是否仅对 ID6 做连通域选择（ID1 冻结 vs ID1 重选）**；其余几何（B0 质心连线）、评价口径、预测来源完全不变。

### 8.7 数据来源与标签语义

| 队列 | 来源 | 有效样本 | 标签语义 |
|---|---|---:|---|
| Retrospective | E0 / E3 / HET-Merged 五折 OOF 预测 | 621 | 早孕 ID1=胸椎、ID6=胸腔、ID4/ID5=心脏 |
| Multicenter | 五折 ensemble（`checkpoint_best.pth`，无 TTA） | 442 | 同上 |
| Prospective | 五折 ensemble（`checkpoint_best.pth`，无 TTA） | 411 | 同上 |
| External Combined | Multicenter + Prospective | 853 | 同上 |

- GT：`local/phase0/fixed_gt_v1.csv` 的 `manual_ref_axis`、`manual_full_angle`；Fold：既有正式五折。
- 训练折先验：仅用 Retrospective 训练折 GT 估计 ID6 的 `(d/R, ρ)` 均值/标准差（与 M3 相同），**不使用验证折、外部或前瞻 GT**。
- 标签语义严格遵守 `docs/project/06_LABEL_SEMANTICS.md`：早孕 ID1=胸椎、ID6=胸腔；中孕不参与本实验。

### 8.8 初始化、网络结构、Loss

- 初始化：无（不训练、不推理、不修改 checkpoint）。
- 网络结构：无修改。
- Loss：无。
- 预测来源：直接复用现有 E0 / E3 / HET-Merged OOF 与 ensemble 预测 Mask，不重新推理。

### 8.9 训练预算、随机种子、Fold

- **训练预算：0 GPU，0 epoch。**
- **随机种子：Bootstrap seed = 42；10,000 次病例级配对重采样。**
- **Fold：** Retrospective 使用既有五折 OOF；外部使用既有五折 ensemble；不做新折、不重训。

### 8.10 主要终点与次要终点

**主要终点（按 `08_EVALUATION_PROTOCOL.md` V2.1）：**
1. External Combined 853 的 **Reference MAE**（配对 Δ = ARM-1 − ARM-0，同 UID）；
2. External Combined 853 的 **Reference >10° / >20° 病例数**（尾部安全）。

**次要终点：**
- Multicenter 442 / Prospective 411 分别的 Reference MAE、MedAE、P95、>10°、>20°；
- Full Angle MAE、MedAE、P95、>10°、>20°（派生量，需同时报告）；
- Ne / Po 分层（Po 样本 8 / 11 / 19，标记探索性）；
- ID1 / ID6 Dice、连通域数量、改变例数、ID1/ID6 置零例数；
- 安全门敏感性（无门 vs 有门）。

### 8.11 统计方法

- 病例级配对 Bootstrap：10,000 次，seed=42，同一 UID 配对；95% percentile CI。
- Δ = 新方法 − 对照；负值表示改善。
- 多重比较：预先定义的主检验家族为 External Reference MAE + External Ref>10° + Multicenter Reference MAE + Prospective Reference MAE（4 项），BH 校正；其余为探索性，不作显著性宣称。
- 报告有效 N、改变例数、改善/恶化/持平病例数、缺失病例及原因；不同分母不得直接相减。

### 8.12 GO / NO-GO 判据（预注册）

**GO（可进入论文 Reference 部分）：** 同时满足：
1. External Combined 853 配对 Reference ΔMAE < 0，且 95% CI 上界 < 0；
2. Multicenter Reference >10° 病例数不增加，且 >20° 不增加；
3. Prospective Reference ΔMAE 的 95% CI 上界 < +0.05°（不出现系统性恶化），且无新增 ID1/ID6 置零；
4. Full Angle 不显著恶化（配对 ΔFull 的 95% CI 上界 < +0.05°）。

**CONDITIONAL GO：** 1–4 中仅 1 项不满足，但 Multicenter 尾部明确改善且 Prospective 无恶化 → 只作为限定于 HET-Merged + Multicenter 的机制性方法报告，不称通用方法。

**NO-GO：** External Reference ΔMAE 的 CI 跨 0，或 Prospective 出现新的严重失败，或安全门无法阻止 ID1/ID6 置零 → 停止 Reference 连通域选择路线，不再扩展 M3/M1，不进入 MIL 训练。

### 8.13 预计 GPU / 时间成本与 CPU-only 可行性

- **GPU：0。**
- **时间：** 约 1–2 CPU 小时（读取 3 个模型 × 1474 例 Mask，重算 ID6 分量与评分、Bootstrap）。
- **CPU-only 可行性测试：** 本实验本身就是 CPU-only；建议先在 20 例 Multicenter 改变病例上做 1 次 smoke（确认分量评分、安全门、分母一致），再跑全量。

### 8.14 是否需要先做 CPU-only 可行性测试

**是，且本实验就是 CPU-only。** 不需要任何训练或推理。

---

## 9. 明确 NO-GO 路线

| 路线 | 判定 | 依据 |
|---|---|---|
| 中孕全网络 / Encoder-only 初始化迁移（E2/E3/E3-Merged/HET-PSM/HET-Merged 扩展） | NO-GO | 外部 Reference 无稳定增益；尾部翻转主导 |
| 中孕选择性监督范围（R1-B/R1-C） | STOP | 9 个主要 Reference 比较 CI 全跨 0 |
| 中孕胸腔四路线（Binary/SDF/AWCL/Proto） | NO-GO | External Ref 2.905–2.980°；Multicenter 显著变差 |
| 中孕深度特征线性迁移（REF-P0 / CART-Ref 直接版） | NO-GO | 语义深层不优于 EARLY-HET；跨域-目标域差距 0.07–0.17；Heart context 失败 |
| 跨孕周联合训练（JT-J/JT-J-Balanced/HET-PSM） | NO-GO | Fold 0 无显著差异 |
| 中孕解剖关系监督（R1 关系） | STOP | R1 方向分量 ≡ Reference Axis，目标泄漏 |
| 固定几何候选 R1/R2/R3 | NO-GO | GT 上即失败或配对更差 |
| 简单面积门控 G1 | NO-GO | 触发集合与失败集合不相交 |
| ID1 热图 / SoftCentroid / ID1 质心监督 | NO-GO | Fold 0 阴性；ID1 Dice 未改善 |
| ID6 残差头 / 边界损失 / ACM / HNFP / MSBNP | NO-GO | 未减少远端 FP 或测量变差 |
| ID1 锚定（N1/G2） | NO-GO | 循环依赖；无独立解剖参考 |
| 通用 M3 后处理 | 不部署 | 仅 HET-Merged + Multicenter 成立；前瞻 1 例新伤害；E0 引入 57° 失败 |

---

## 10. 三部分论文框架的衔接

| 部分 | 当前定位 | 后续目标 | 与 Reference 的关系 |
|---|---|---|---|
| **Card** | 中孕辅助的心脏轴优化（ID4/ID5；SEL-ENC 等） | 获得稳定可复现的 Card 改善 | Card 与 Reference 不要求使用相同迁移策略、不要求相同孕周训练数据 |
| **Reference** | 胸腔与胸椎优化（ID1/ID6；B0 + M1/M3 + 几何定义） | 找到独立有效的 Reference 方法（当前最可行：REF-ID6-SAFE） | 本报告主体；M1 若 GO，可作为 Reference 部分的窄方法贡献 |
| **Geometry** | 双轴几何后处理（Fixed / Multi-scale Skeleton、TLS） | 证明独立于分割网络的额外收益 | 必须与 Reference 解耦：Reference 改善不能归因于 Card 几何，Card 改善也不能归因于 Reference |

**必须遵守：**
1. Card 和 Reference 不要求使用相同的迁移策略；
2. 两者不要求使用相同孕周作为训练数据；
3. Geometry 必须有独立消融证据；
4. 最终必须验证三部分组合后的完整系统；
5. 不能把三个独立实验的最好成绩直接拼接成最终结果；
6. Reference 单轴指标必须标注为 **Gold-derived**，不能称为独立医生单轴测量准确性。

---

## 11. 研究局限与数据需求

1. **没有独立医生单轴 Card/Reference GT。** 医生缓存只有 Full Angle（External 853；Internal 621 无医生数据）。因此：
   - 不能计算 AI 与医生的 Reference 单轴 MAE；
   - 不能判断新几何定义是否"更接近医生"；
   - 不能宣称 AI 的 Reference 优于高年资医生。
2. **Gold-derived 限制。** `manual_ref_axis` 由 TAR 两条人工线经 Gold Mask 语义分配得到，存在共享 Gold 锚点问题；只能称为 Gold-derived Reference Axis Error。
3. **外部队列已被多次分析。** Multicenter/Prospective 不能继续被称为"未触碰的独立测试集"；任何新方法的外部确认都需要新的锁定边界或独立队列。
4. **Po 样本极小。** Multicenter Po 8 例、Prospective Po 11 例、External Po 19 例；Po 结果只能作探索性描述。
5. **Retrospective 缺少目标域失败模式。** 0/621 严格劫持病例，使训练侧方法难以学习 Multicenter 尾部。
6. **中孕—早孕无配对胎儿。** 无法做病例级跨孕周特征对齐或配对迁移验证。

**后续数据需求（按优先级）：**
1. 为 External 853 补充**独立医生 Reference 单轴标注**（或至少对现有 TAR 两条线做不依赖 Gold Mask 的语义确认），用于验证几何定义；
2. 为 Retrospective 补充少量**多中心风格失败病例**（若可获得），用于训练侧组件选择；
3. 新的独立外部队列（锁定后不再用于选择）。

---

## 12. 关键证据文件索引

| 主题 | 文件 |
|---|---|
| 标签语义 | `docs/project/06_LABEL_SEMANTICS.md`；`scripts/mid_label_id_codec.py` |
| 评价协议 | `docs/project/08_EVALUATION_PROTOCOL.md` |
| 冻结 B0 实现 | `src/cardiac_axis/masks.py::reference_axis_from_mask` |
| Reference 总审计 | `reports/reference_axis_retro_audit_v1.md` |
| GT–Pred 质心与误差关系 | `reports/reference_axis_gt_pred_centroid_analysis_v1.md` |
| 失败病例统计 | `reports/reference_axis_failure_case_audit_v1.md` |
| 几何候选 R1–R3 | `reports/reference_axis_cpu_screen_v1.md`；`scripts/34_reference_axis_cpu_screen.py` |
| R4 全前景质心 | `reports/reference_axis_R4_all_foreground_centroid_v1.md` |
| M3 历史与补算 | `reports/reference_axis_M3_history_and_revalidation_v1.md` |
| CA-1 M0–M4 Pilot | `reports/cardiac_anchor_component_selection_pilot_v1.md`；`scripts/50_cardiac_anchor_component_selection.py`；`scripts/51_het_m3_multiscale_joint_eval.py` |
| 四路线与失败机制 | `reports/cross_gestational_thorax_four_route_evaluation_v1.md`；`reports/cross_gestational_thorax_reference_failure_mechanism_v1.md` |
| R1-B/C | `reports/r1_selective_supervision_report_v1.md`；`reports/r1b_reference_axis_category_audit.md` |
| ID6 场级审计 | `reports/early_thorax_ID6_F0_field_audit_v1.md`；`reports/early_thorax_ID6_F1_anomaly_detection_v1.md`；`reports/early_thorax_ID6_FP_HN1_feasibility_v1.md` |
| ID6 训练侧失败 | `reports/ID6_anatomy_context_fold0_experiment_v1.md`；`reports/ID6_HNFP_parallel_experiments_v1.md`；`reports/ID6_MSBNP_fold0_evaluation_v1.md` |
| ID1 质心 / 残差头 / 边界 | `reports/het_id1_centroid_fold0_evaluation_v1.md`；`reports/het_merged_id6_residual_head_fold0_pilot_v1.md`；`reports/het_merged_id6_boundary_loss_fold0_pilot_v1.md` |
| SEL-ENC | `reports/sel_enc_f0_training_evaluation_v1.md`；`reports/sel_enc_f1_replication_v1.md` |
| REF-P0 | `reports/ref_p0_feature_transfer_audit_v1.md`；`scripts/74_ref_p0_feature_transfer_audit.py` |
| 跨孕周关系 Pilot | `reports/cross_gestational_anatomy_relational_transfer_pilot_v1.md` |
| 医生 Full Angle | `reports/doctor_ai_agreement_analysis.md`；`reports/doctor_ai_group_summary.md`；`reports/reference_axis_senior_consensus_history_audit_v1.md` |
| 文献综述 | `reports/reference_axis_transfer_reassessment_literature_review_v1.md` |
| 归档索引 | `reports/experiment_archive_index_v1.md` |

---

## 13. 最终回答（对应任务问题）

1. **以前 REF 方向做过什么？** 迁移（E2/E3/E3-Merged/HET-PSM/HET-Merged、R1-B/C、四路线、JT、SEL-ENC、REF-P0）、辅助监督（M1/M1.1、SoftCentroid、ID1Heatmap、ID1-CENTROID、Side Head/Loss、Boundary、Residual Head）、场级模块（ACM、HNFP、MSBNP）、后处理（G1、N1、M1/M2/M3、FP-HN1）、几何候选（B0、R1–R4）、关系监督 Pilot、评价重构与医生审计。
2. **哪些已证明无效？** E2/E3/HET-PSM/HET-Merged 迁移扩展、R1-B/C、四路线、JT、REF-P0 深度特征、R1–R3、G1、ID1 热图/质心/SoftCentroid、Side Head/Loss、Boundary、Residual Head、ACM、HNFP、MSBNP、N1、通用 M3。
3. **哪些设计有问题、不能简单判定方法无效？** R4（GT 有正信号，Pred 被 7 例 FP 破坏）；M3（Multicenter 有效，Prospective 被 ID1 重选拖累）；REF-P0（只否证深层特征，浅层 s0/s1 有弱信号）；FP-HN1（仅 3 epoch smoke，未正式训练）；M1（尚未正式预注册评价）。
4. **哪些结果可以继续利用？** B0 基线、GT 地板、F0/F1 诊断定义、M1/M3 机制证据、REF-P0 管线、四层评价协议与 Bootstrap 参数、冻结脚本。
5. **早孕/中孕/联合哪种更值得继续？** **早孕域内**（A2：连通域级 Reference 优化）最值得；中孕辅助（B）与跨孕周联合（C）当前均无正向证据且已大量否定。
6. **哪些跨领域方法可迁移？** 负迁移筛选（Wang 2019）、中轴表示（Siddiqi & Pizer 2008）、张量投票（Tang 2001 / Loss 2011）、Attention MIL（Ilse 2018）、ACNN（Oktay 2018）；优先 C1（无需新方法），MIL 作为训练侧升级，中轴表示需先补医生单轴标注。
7. **下一项最值得做的 REF 实验？** **REF-ID6-SAFE**：仅 ID6 心脏锚点选岛 + 预注册安全门，CPU-only，三队列配对评价（见 §8）。**不建议立即开始训练。**
8. **是否建议开始训练？** **否。** 当前训练侧路线已有大量阴性证据，且 Retrospective 中 0/621 例包含目标失败模式；先完成 CPU-only 的 REF-ID6-SAFE 验证，再决定是否推进 MIL 训练。
9. **新增文件及用途？** 仅新增本报告 `reports/ref_research_v2_historical_audit_and_roadmap_v1.md`，用于 REF 历史去重、失败机制、文献适用性、候选排序与下一阶段实验协议；未新增脚本、CSV、JSON、图片或数据文件。
10. **是否使用 GPU？** **否。** 本轮全程 CPU-only：未训练、未推理、未运行任何模型。
11. **Git 状态？** 仅暂存并提交本报告；`origin/main = 8c8f52d`、本地 `main = 40d3e0a`（REF-P0 提交）之上新增 1 个 docs 提交，**未 push**；其他任务未提交文件保持原样。
12. **未完成事项？** REF-ID6-SAFE 尚未执行（本轮只做设计）；独立医生单轴 Reference 标注、Retrospective 的多中心风格失败病例、新的锁定外部队列仍待补；MIL 组件评分与形状感知几何定义均未启动。
