# REF-Component-Aware V1：外部域胸腔 ID6 误识别的训练方法研究与实验设计 v1

| 项目 | 内容 |
|---|---|
| 日期 | 2026-12-28 |
| 性质 | CPU-only 只读审计、历史去重、文献核验、数据可行性核验与下一阶段实验设计；**未训练、未推理、未使用 GPU** |
| 唯一新增文件 | 本报告 |
| 评价协议 | `docs/project/08_EVALUATION_PROTOCOL.md`（V2.1，未修改） |
| 标签语义 | `docs/project/06_LABEL_SEMANTICS.md`、`scripts/mid_label_id_codec.py`（未修改） |
| 本轮结论 | **CONDITIONAL GO**：只建议一个最小 Fold-3 训练可行性实验；不直接扩五折 |

## 0. 执行摘要

1. **外部域 Reference 失败的核心是 ID6 连通域身份错误，不是平均边界误差。** Multicenter 的 Reference 尾部失败由远端 ID6 假阳性分量劫持最大分量规则；在全部 Reference >20° 病例中，ID6 或 ID1 最大分量选错可解释其尾部（历史审计 0 例外）。B0 的 GT 定义地板约 2.50–2.79°，Pred 误差已接近该地板。
2. **当前 Retrospective 训练数据不具备该失败模式的自然监督。** 621 例 GT 中 ID6 基本只有 1 个有效大分量（≥1% 面积：620/621 单分量）；E0 OOF 与 HET-Merged OOF 中严格“最大分量 100% 为 GT 背景、另一个分量是真胸腔”的病例均为 **0/621**。远端大纯背景分量在 HET-Merged OOF 中亦为 **0/621**。
3. **纯粹的 GT 派生组件分类不可行。** 没有真实大负例时，组件分类器只会学习“选最大分量”或“丢弃微小碎屑”，不能学会外部域的“大背景岛 ≠ 胸腔”。必须先构造可控的错误结构，或保持推理期组件选择。
4. **历史训练侧 ID6 尝试已大面积 NO-GO。** 冻结主干 Residual Head、ACM、HNFP、MSBNP、Boundary、Side Head 均未减少远端 FP，部分损害 ID1–ID5 与 Card；跨孕周 encoder/feature 迁移亦无稳定 Reference 收益。
5. **唯一有真实正向信号的是 ID6 连通域选择族（M1/M3）。** HET-Merged + Multicenter：M1 仅选 ID6 使 Ref 3.281→2.878°，Ref>10° 7→3，Full 3.555→3.269°；M3 进一步至 2.737°，但 M3 的 Prospective 新伤害来自 ID1 重选。M1/M3 不是训练方法，也不是通用后处理。
6. **首选方向：REF-CARE（Anatomically Guided Component Repair），组件级、仅在 ID6 上工作的修复模块。** 冻结 HET-Merged 分割网络；以 Retrospective 训练折构造“真实胸腔 + 远处胸腔样假分量”的训练对；学习逐组件身份评分；推理时只保留得分最高的大分量并保护 <1% 小分量。ID1、ID4、ID5、Card 与像素轮廓不变。
7. **这不是历史路线的改名。** 它不训练 decoder 输出头、不优化像素 BCE、不做全图残差、不新增侧头，也不改变 ID1；它直接监督“候选分量集合中的正确身份”，并显式构造历史训练集缺失的最大分量劫持样本。
8. **备选与停止：** C（Single-source Domain Generalization）仅作外观鲁棒性补充，不能单独制造组件身份负例；D（跨孕周解剖知识蒸馏/直接特征迁移）明确停止，因无可靠跨孕周配对且 REF-P0 已否证当前深层特征迁移。
9. **最小实验矩阵：** HET-Merged 基线、固定 M1-ID6-only 对照、REF-CARE 主实验三臂；Fold 3 留出，外部 Multicenter/Prospective 仅作冻结评价，不做调参。只有通过预注册 Gate 才允许在 Fold 0/4 复现并进入五折。

## 1. 任务范围、资源边界与仓库状态

### 1.1 本轮明确执行与禁止项

| 项目 | 本轮状态 |
|---|---|
| 训练 / 微调 / 五折启动 | **未执行** |
| 模型前向推理 / 预测重生成 | **未执行** |
| GPU 使用 | **未使用**；全部为 CPU 只读统计 |
| CKA / 特征提取 / Linear Probe | **未执行** |
| GT、Fold、Manifest、checkpoint、预测、训练配置 | **未修改** |
| Fold 2–4 与 REF 其他任务文件 | **未触碰** |
| 新增脚本 / CSV / JSON / PNG / checkpoint 副本 | **无** |
| Git push | **未执行** |

本地进程检查未发现正在运行的 nnU-Net 训练或 Fold 2–4 任务；本轮未中断或修改任何训练进程。

### 1.2 GitHub 与历史状态核验

| 项目 | 结果 |
|---|---|
| 当前分支 | `main` |
| 本地 HEAD | `ab626df`（`docs(ref): audit reference-axis history and define REF-ID6-SAFE protocol`） |
| 本地记录的 `origin/main` | `8c8f52d`；本地领先 3 个提交 |
| `git fetch origin` | **失败**：`Error in the HTTP2 framing layer`；远端 main 本轮无法确认 |
| 在线 Crossref / DOI 查询 | **失败**：DNS 解析不可用；本轮不声称已独立在线核验新 DOI |
| 其他任务未提交文件 | `docs/project/03_EXPERIMENT_LOG.md`、`docs/project/README_项目文档索引.md`、`reports/experiment_archive_index_v1.md`、`docs/project/08_EVALUATION_PROTOCOL.md` 及若干 SEL-ENC / REF 文件；**均未触碰** |
| Git 禁止操作 | 未执行 `fetch` 成功后的 `pull`、`rebase`、`merge`、`reset`、`clean`、`stash`；未执行 `push` |

## 2. 历史实验去重

### 2.1 历史路线总表

| 历史路线 | 实际做了什么 | 主要结果 | 失败原因 / 证据状态 | 能否复用 |
|---|---|---|---|---|
| E0 | 早孕 7 类 nnU-Net 基线 | Internal Ref 2.575°；Multi 2.856°；Pros 2.534° | 当前分割基线；非失败 | 基线对照 |
| E2 / E3 / E3-Merged / HET-PSM / HET-Merged | 中孕全网络或 encoder-only 初始化迁移 | 内部有小幅 Reference 改善；外部 Reference 2.82–3.09°，部分尾例翻转 | 负迁移/尾例驱动；无稳定临床增益 | 当前主干 HET-Merged 可作冻结宿主；不再扩迁移 |
| R1-B / R1-C | 改变中孕源监督类别范围 | 9 个主要 Reference 比较 CI 全跨 0；4 例 Multicenter 分量翻转 | 源监督范围不解决目标域身份错误 | STOP |
| Binary / SDF / AWCL / Proto 四路线 | 中孕胸腔不同目标/任务迁移 | External Ref 2.905–2.980°；Multicenter 相对 E0 变差 | 未改变 ID6 场级假阳性；AWCL/Proto 已测试 | NO-GO，不再重复 |
| JT-C / JT-J / Balanced | 双孕周双 decoder 联合训练 | Fold 0 无稳定增益；mid/early 梯度冲突 | 只有单折；无 Reference 增益 | NO-GO |
| REF-P0 | 中孕与早孕 encoder 特征可迁移性审计 | 跨域 Thorax s6 AUROC 0.857 < 早孕 HET 0.884；Vertebra 0.923 < 0.938 | 仅否证深层纯特征迁移；浅层信号弱 | NO-GO；不能重启直接特征迁移 |
| M1/M1.1、SoftCentroid、ID1Heatmap、ID1-CENTROID、Side Head/Loss、Boundary | 早孕辅助监督/损失/头 | SoftCentroid、Heatmap、Centroid 无增益；Boundary 推小 ID6；Side Head 无稳定 λ 效应 | 像素/特征级辅助监督不能定位组件身份 | NO-GO |
| ID6 Residual / ACM / HNFP / MSBNP | 冻结主干上的 ID6 残差/上下文/困难负/原型 | ACM 远端 FP 变差；HNFP 四条仅 HNBS 压普通背景但 Recall 崩；MSBNP 远端 FP 29→79、2→12（该报告口径），ID1–ID5 与 Card 下滑 | 无组件级目标，未制造最大分量劫持训练对；改 decoder 引入副作用 | NO-GO；停止同类输出头 |
| G1 / N1 / R1–R4 | 面积门控、场级门控、几何定义候选 | G1 替换 0；R4 GT 有信号但 Pred 被 7 例 FP 拉坏 | 固定几何/门控不能稳定区分真胸腔与背景大岛 | 仅诊断，不作训练基线 |
| M1/M2/M3 组件选择 | 用 ID4+ID5 心脏锚点先验选 ID1/ID6 连通域 | HET Multi：M1 Ref 3.281→2.878°；M3 2.737°；M3 Oracle 一致 | M1 未正式预注册；M3 的 ID1 重选在 Prospective 造成 1.34°→11.94° 新伤害 | **机制证据可复用**；不直接部署 M3 |
| FP-HN1 | 在线挖掘远端纯背景 ID6 负样本，仅 3 epoch smoke | 0/621 严格 A；3/621 弱模式 | 训练折几乎无目标模式，不能支撑五折 | CONDITIONAL / 不重复离线负池 |

### 2.2 关键去重结论

- **已实际完成并评价：** E0–E3/HET、R1-B/C、四路线、JT、REF-P0、M1/M1.1、SoftCentroid、ID1Heatmap/Centroid、Side/Boundary、ID6 Residual/ACM/HNFP/MSBNP、G1/N1/R1–R4、M1/M2/M3；**只有设计/可行性：** REF-ID6-SAFE、本报告 REF-CARE、部分 MIL/跨孕周方案，未执行训练，不能当作已证事实。
- **评价设计有缺陷但不宜判方法彻底无效：** R4（GT 有信号、Pred 不稳定）、M3（只剩 ID1 重选风险）、FP-HN1（仅 smoke 且正例过少）。
- **不可再以新名称重复：** 冻结主干像素输出头、普通 Side Head、全图残差、像素级 hard-negative、全量中孕 encoder 迁移、AWCL/Proto 重跑。

## 3. 数据、标签语义与组件可行性核验

### 3.1 标签语义（以正式代码和文档为准）

| 体系 | 胸椎 | 左/右心 | 胸腔 | 其他关键变化 |
|---|---|---|---|---|
| 早孕 Dataset501 | ID1 | ID4 / ID5 | ID6 | 正式早孕 7 类 |
| 中孕原始 Dataset503 | ID5 | ID1–ID4（四腔） | ID6 + ID8 | ID8 = 胸腔一部分；ID9 = 室间隔 |
| 中孕正式 Dataset504 | ID5 | ID1–ID4 | **原始 ID6 + 原始 ID8** | 只执行 `8→6` |
| nnU-Net 内部 Dataset506/507 | ID5 | ID1–ID4 | 合并胸腔 ID6 | 正式 ID9 → 内部 ID8（室间隔）；内部 ID8 不是胸腔 |

本轮核验文件：`docs/project/06_LABEL_SEMANTICS.md`、`scripts/mid_label_id_codec.py`。结论：不得再次把中孕内部 ID8 当胸腔；本轮 REF 设计只使用早孕 ID1/ID4/ID5/ID6。

### 3.2 Retrospective 621 例 GT 组件统计

数据源：`local/phase0/fixed_gt_v1.csv`、`local/phase0/fold_v2.csv`、`local/phase0/manifest_local_v1.csv` 的 `label_gold_path`；8-连通与项目 `largest_component` 口径一致。五折为 125/124/124/124/124。

| 指标 | 结果（N=621） | 解释 |
|---|---|---|
| ID6 存在 / ID1 存在 | 621/621、621/621 | 两个 Reference 端点均在 GT 中 |
| ID6 原始分量数 | 1 分量 511；2 分量 62；3 分量 13；4 分量 10；5 分量 10；6 分量 6；7 分量 2；8 分量 3；9 分量 2；11 分量 1；19 分量 1 | 多数“多分量”是标注碎屑 |
| ID6 ≥5 px 分量 | 1 分量 587；2 分量 27；3 分量 3；4 分量 3；5 分量 1 | 去除极小碎屑后仍以单分量为主 |
| ID6 ≥20 px 分量 | 1 分量 609；2 分量 9；3 分量 3 | 有效胸腔大分量几乎唯一 |
| ID6 ≥1% 面积分量 | **1 分量 620；3 分量 1** | 以 1% 作为“大分量”门限的 GT 依据 |
| 额外分量面积占比 | 中位 0；P95 0；最大 4.94% | 额外分量通常不构成第二胸腔 |
| ID6 面积（px） | 中位 89,608；IQR 73,013–113,654；P95 151,528 | 形态尺度差异大，不宜硬编码固定面积 |
| 最大分量形状 | eccentricity 中位 0.405，P95 0.556；PCA aspect 中位 1.094，P95 1.203；solidity 中位 0.758，P95 0.811 | 形状较稳定但仍有病例间变异 |
| ID1 分量数 | 1 分量 594；2 分量 18；3 分量 5；4 分量 1；5 分量 2；6 分量 1 | ID1 也需避免误选，但 M3 已证明重选风险高 |

### 3.3 ID1–ID6 解剖关系

| 关系 | 结果 | 设计含义 |
|---|---|---|
| ID1 质心位于 ID6 最大分量 bbox 内 | 621/621（100%） | 强空间包含关系 |
| ID1 质心位于 hole-filled ID6 最大分量内 | 620/621（99.8%） | 可作为稳定上下文特征 |
| ≥90% ID1 像素位于 hole-filled ID6 最大分量内 | 99.8% | ID1 是胸腔内部/邻近锚点 |
| ID1 边界与 ID6 在 3×3 膨胀下接触 | 99.2% | 邻接关系稳定 |
| ID1–ID6 质心距离 | 中位 124.69 px；P5–P95 90.25–166.23 px | 距离尺度需按锚点半径归一化 |
| 距离 / ID6 等效半径 | 中位 0.736；P95 0.851 | 比绝对像素更可迁移 |
| ID1→ID6 方位角 | 轴向 circular resultant length 0.708；circular SD 约 47.6° | **不存在固定图像方向**；禁止硬编码“上/下”规则 |

**可行性判断：** 可以从 GT 稳定派生“候选分量—ID1/ID4/ID5 的包含、邻接、归一化距离”监督；不能把固定角度、固定绝对面积或“第二个分量必为假”当作解剖规则。GT 额外分量多为碎屑，不能把它们一律标为负例。

### 3.4 已有 OOF 预测的 ID6 组件审计

| 来源 | N | Pred ID6 多分量 | 严格 A：最大分量 100% GT 背景 | 任一纯背景额外分量 | 远端大纯背景分量（≥2% 场面积） |
|---|---:|---:|---:|---:|---:|
| E0 五折 OOF | 621 | 12 | **0** | 6 | 3（Fold 3：2；Fold 4：1） |
| HET-Merged 五折 OOF | 621 | 10 | **0** | 3 | **0** |
| HET-Merged OOF 分折（多分量 / 任一纯背景） | 125/124/124/124/124 | 1/1/0/5/3 | 0/0/0/0/0 | 0/0/0/2/1 | 0/0/0/0/0 |

定义：严格 A = 最大 8-连通 ID6 分量为 100% GT 背景，且另一分量覆盖真实胸腔；远端大纯背景分量 = 非最大纯背景分量面积至少为预测 ID6 场面积的 2%。E0 历史 `ID6_topology_component_audit_v1.md` 的 9/621 使用了不同的“与 GT 重叠”口径，不能与本表混比。

**不可回避的现实：** 在两类 OOF 中都找不到自然的最大分量劫持训练样本；HET-Merged OOF 甚至没有 ≥2% 的远端大纯背景分量。继续用既有 GT/预测做普通监督，无法学会外部域劫持。

## 4. 外部域 ID6 错误机制

### 4.1 已由历史实验验证的事实

- HET-Merged B2（TTA 口径，HNFP-1）：Multicenter Pred ID6 多分量 **42/442**，远端 FP（非最大分量且与 GT6 无重叠）**36/442**；Prospective 多分量 **1/411**、远端 FP **0/411**。该 TTA 基线的 Reference 数值为 3.7377°，不得与下一条另一预测口径的 3.281° 混比。
- 在 CA-1/M1/M3 冻结预测口径中，HET-Merged Multicenter B0 Reference MAE **3.281°**、Ref>10° **7 例**、Full **3.555°**；M1 仅选 ID6：Ref **2.878°**、Ref>10° **3 例**、Full **3.269°**；M3：Ref **2.737°**，Ref>20° 由 5 例降至 0。机制结论只比较同一报告内的配对差值。
- Multicenter 的严重病例通常存在一个或多个大面积、远离真实胸腔与心脏锚点的 ID6 假阳性分量；真实胸腔仍由另一分量捕获 86–97% GT 面积。GT 掩膜地板约 2.50–2.79°，非尾部替换为 GT Mask 仅改善 0.07–0.08°；**真正可训练的空间是少数尾部身份错误，不是全图平均 Dice。**

### 4.2 为什么 Card 指标必须作为保护终点

当前 Multicenter ID4/ID5 Dice 约 0.96、Card MAE 约 2.5–2.9°，并非当前 Tail 失败的主因。历史 MSBNP 为压制 ID6 而改动 decoder 后，External Card MAE **+0.224° [+0.092, +0.370]**、ID1–ID5 Dice 全部下降（−0.004～−0.013）。因此本轮任何新方法都必须满足：**ID1/ID4/ID5 与 Card/Mask 边界不变或不变差，只允许改变 ID6 组件选择。**

## 5. 文献调研与适用性

### 5.1 核验限制

本轮 `git fetch origin` 与 Crossref/curl 均失败（HTTP2/DNS），无法独立重新访问出版页。下表仅使用仓库既有已核验条目；不新增未经仓库核验的 DOI，不把文献摘要结论直接外推为本项目收益。任务提供的 Gao et al. 2023（Anatomically Guided Cross-Domain Repair and Screening for Ultrasound Fetal Biometry）、Lad et al. 2022、Ouyang et al. 2023 三条线索在仓库中未找到可核验原文/元数据，本轮不作为证据引用，也不据此声称其方法有效。

### 5.2 重点文献与适用边界

| 领域 | 文献（仓库已核验） | 核验号 | 原任务/方法 | 可借鉴 | 不能外推 |
|---|---|---|---|---|---|
| 迁移 | Yosinski et al., 2014, *How transferable are features in deep neural networks?* | arXiv:1411.1792 | 自然图像逐层迁移；层位置、任务距离、co-adaptation | 支持“不同层/不同监督的迁移价值不同” | 不能决定本项目哪个 Stage 或哪个 ID6 组件应迁移 |
| 负迁移 | Wang et al., 2019, *Characterizing and Avoiding Negative Transfer* | DOI 10.1109/CVPR.2019.01155 | 视觉迁移 benchmark；源-目标相关性与负迁移避免 | 支持预注册源筛选与停止规则 | 不是医学分割方法，不能直接给出组件修复结构 |
| 实例/组件 | Ilse et al., 2018, *Attention-based Deep Multiple Instance Learning* | arXiv:1802.04712 | 将包内实例作为候选，以包级标签学习注意力 | 支持“把 ID6 连通域当候选实例”的集合建模 | 纯 MIL 在训练集没有真实负例时可能退化为选最大分量；本项目需显式构造负例 |
| 解剖先验 | Oktay et al., 2018, *Anatomically Constrained Neural Networks (ACNNs)* | DOI 10.1109/TMI.2017.2743464 | 心脏图像的分割/增强；学习形状先验约束 | 支持将 ID1/ID4/ID5 作为解剖上下文约束 | 其形状先验强依赖配准/训练集；历史 Boundary/拓扑/质心监督已失败，不能照搬 |
| 胎儿超声解剖 | Fu et al., 2023, *Anatomy-Aware Contrastive Representation Learning for Fetal Ultrasound* | DOI 10.1007/978-3-031-25066-8_23 | 胎儿超声解剖感知对比预训练，跨域分割 | 支持“解剖结构感知”而非盲目整网迁移 | 本项目四路线已测试 AWCL 迁移并 NO-GO；不能重复 |
| 超声基础模型 | Jiao et al., 2024, *USFM: A universal ultrasound foundation model generalized to tasks and organs towards label efficient image analysis* | DOI 10.1016/j.media.2024.103202 | 大规模多器官、多设备超声自监督；掩码/频域建模 | 支持超声域表征的中长期价值 | 数据与算力规模不匹配本项目单折 feasibility；不能证明 ID6 远端假阳性可被修复 |
| 胎儿超声分布 | Pham et al., 2025, *Fetal-BCP: Addressing Empirical Distribution Gap in Semi-Supervised Fetal Ultrasound Segmentation* | DOI 10.1109/ISBI60581.2025.10980925 | 胎儿超声宫颈分割；Mean Teacher + 双向 Copy-Paste + 一致性 | 支持“图像一致的 Copy-Paste 可模拟分布差异”的机制 | 任务不是胸腔/心轴；没有 Reference 或 ID6 结果；仅作合成干扰设计的弱类比 |
| 拓扑 | Clough et al., 2020, *A Topological Loss Function for Deep-Learning Based Image Segmentation Using Persistent Homology* | DOI 10.1109/TPAMI.2020.3013679 | 可微 Betti 数拓扑损失 | 提示像素损失外可加结构约束 | GT ID6 常见小孔/碎屑；强制单连通/惩罚孔洞在解剖上错误，历史拓扑族 NO-GO |
| 边界 | Kervadec et al., 2021, *Boundary loss for highly unbalanced segmentation* | DOI 10.1016/j.media.2020.101851 | 距离图边界积分损失 | 对边界精度有效 | 本项目 Boundary 已压小 ID6 并 NO-GO；边界损失不解决组件身份 |
| 实例监督 | Zhou et al., 2022, *Semantic instance segmentation with discriminative deep supervision for medical images* | DOI 10.1016/j.media.2022.102626 | 医学图像语义实例分割的判别式深度监督 | 支持组件/实例级监督的可能价值 | 不是超声胸腔；需要任务特定的实例定义，不能直接替换本项目主干 |

### 5.3 文献综合判断

1. **直接可用的证据不存在，最接近的机制是“把连通域当实例”加“利用解剖上下文”。** 没有已核验论文在“早孕胎儿胸腔 ID6 远端分量劫持”任务上验证过方法；Ilse 的 MIL 与 Oktay 的解剖约束均未提供“训练集无正例时如何制造负例”的答案。
2. **困难负样本/像素级监督已有本地反证。** HNFP、MSBNP 证明在冻结 decoder 特征上做像素/原型对比不能减少远端 FP；因此本轮把监督对象改成**组件身份**，并把错误结构显式放入训练输入。
3. **超声基础模型与跨孕周迁移不适合作为首轮小实验。** USFM/AWCL 的成本与归因边界过大；REF-P0/四路线已经否证当前迁移形式。

## 6. 四条候选方向比较

| 方向 | 数据可行性 | 与失败机制的匹配 | 与历史去重 | 判定 |
|---|---|---|---|---|
| A. Component-aware Thorax Learning | GT 只有 1 个有效大分量，几乎无自然大负例；纯 GT 分类不可行 | 直接匹配“选哪个分量” | 历史未做组件集级监督，但不能无负例硬做 | **吸收进 B 的可控训练对；不单独启动** |
| B. Anatomically Guided Repair | 可用 Retrospective 图像+掩膜构造可控远端干扰；不使用外部 GT | 直接输入错误掩膜并输出组件选择，匹配最大分量劫持 | 与 Residual/ACM/HNFP/MSBNP 不同：独立 mask-space 组件修复，不改 decoder，不做像素损失 | **唯一首选** |
| C. Single-source Domain Generalization | 只用 Retrospective 图像增强可行；无需新标注 | 只能改变外观/纹理，不能凭空产生最大分量劫持监督 | 未做完整单源 DG，但 AWCL/Proto 等已失败；不能替代组件身份监督 | 备选；仅作外观鲁棒性 add-on |
| D. 跨孕周解剖知识利用 | 无配对病例；早孕/中孕尺度与标注体系不同 | 只能提供形态/关系先验，不能直接监督 ID6 分量身份 | REF-P0 深层特征迁移、四路线、R1-B/C 均无稳定收益 | **明确停止** |

### 6.1 方向 A 的具体可行性结论

- **如何从 GT 派生组件监督：** 可以定义每个 8-连通 ID6 分量的类别为“与 GT ID6 重叠 ≥50% 为正，否则为负”。但 Retrospective GT 中 620/621 只有一个 ≥1% 大分量；自然负例几乎全是 1–2 px 碎屑，不能支撑“大背景岛”判别。
- **如何构建候选区域：** 以基线和 GT 的 ID6 连通域为候选；远端候选只能由训练折数据人工合成，或从 OOF 错误中挖。HET-Merged OOF 只有 8/621 含任一纯背景额外分量、0/621 远端大纯背景分量，不足以五折训练。
- **如何避免真实解剖差异误标并独立于像素 BCE：** 负例必须满足“100% 位于 GT 背景、远离 H2 与真实胸腔、与 ID1/ID4/ID5 不重叠”；任何与 GT ID6 有重叠的分量及 GT 碎屑不得标负。对同一病例所有大分量做集合级排名/softmax，监督真实分量排第一，使目标直接作用于“身份排序”。

结论：A 的科学问题正确，但**没有可控合成负例就不能训练**；因此 A 作为 B 的监督内核实现，而不是单独重跑一个组件分类头。

### 6.2 方向 B、C、D 的取舍

- **B（首选）：** 输入原图、冻结 HET-Merged 掩膜、ID1/ID4/ID5/ID6 上下文；输出 ID6 组件身份。训练时用 Retrospective 训练折合成远端劫持；推理时只改 ID6，ID1/ID4/ID5 与边界不变。它直接区别于 M1/M3 的固定几何规则，也区别于历史冻结 decoder 输出头。
- **C（备选）：** 采用与观察机制对应的固定扰动（speckle、对比度/亮度、分辨率、acoustic shadow、局部遮挡、设备外观），但**不能**把图像增强当作组件身份监督。若 REF-CARE 有信号但外部仍有外观敏感的残余错误，再把它作为 HET-Merged 微调的 add-on；不作为首轮主实验。
- **D（停止）：** 无同一胎儿配对、无可靠中孕—早孕尺度对应；中孕内部 ID8 语义也易混淆；REF-P0 与四路线已否证当前深层特征迁移。除非出现新的配对数据或明确结构对应，否则不重启。

## 7. 唯一首选训练路线：REF-CARE

### 7.1 研究假设

**H1：** 当基线 ID6 同时包含真实胸腔和更大的远端背景样分量时，仅凭“大小”或固定几何距离不足以稳定选择；一个以 ID1/ID4/ID5 为上下文、以局部图像和组件形态为输入的学习式组件评分器，可以稳定地把真实胸腔排在前面。

**H0：** 真实胸腔的选择可完全由面积或固定 M1 几何先验解释；若 REF-CARE 不优于 M1-ID6-only，则不存在训练必要，应停止并退回固定规则。

### 7.2 输入、输出与网络边界

| 项目 | 设计 |
|---|---|
| 宿主基线 | 冻结的 HET-Merged 五折模型；不修改 encoder/decoder/seg head |
| 输入图像 | 原始 2D 超声图像（与基线相同预处理） |
| 输入掩膜 | 冻结基线的 7 类预测：ID1 胸椎、ID4/ID5 心脏、ID6 胸腔 |
| 候选集 | 对基线 ID6 做 8-连通分量，得到候选分量 `c_i` |
| 解剖上下文 | ID4+ID5 最大分量并集 H2；ID1 最大分量；候选到 H2 的归一化距离、与 ID1 的包含/邻接/重叠、相对面积、bbox/形态描述 |
| 图像上下文 | 以候选为中心的局部 crop + 全局下采样上下文；候选掩膜作为额外通道 |
| 输出 | 每个候选分量的 `s_i`（真实胸腔 / keep 评分）；不输出像素级残差 |
| 推理动作 | 仅当 ID6 有多个分量时启用：保留所有 <1% 场面积的小分量；对 ≥1% 的大分量，只保留 `s_i` 最高者，删除其余大分量 |
| 受保护对象 | ID1、ID4、ID5、Card 轴及所有分割边界均不改变；仅删除 ID6 大分量 |

**1% 大分量门限的依据：** Retrospective GT 中 620/621 例只有一个 ≥1% 的 ID6 大分量；只有 1 例出现 3 个 ≥1% 分量。该门限只来自训练数据统计，不来自 Multicenter/Prospective，固定后不在外部调参。小于 1% 的碎屑保留，避免误删真实小碎片；1 例多 ≥1% 分量形态作为预注册失败风险单列审计。

### 7.3 训练数据构造（只用 Retrospective）

1. 外折留出 **Fold 3**；训练使用 Folds 0/1/2/4 的 497 例及其 HET-Merged OOF 掩膜。Fold 3、Multicenter、Prospective 不参与任何训练样本、阈值或模型选择。
2. 对每个训练病例，以 GT ID6 重叠定义正分量：重叠 ≥50% 为正，完全不覆盖 GT6 的为负，部分重叠但 <50% 的歧义样本忽略；目标掩膜为保留正分量的 ID6 集合，不得把 GT 碎屑或真实小碎片一概标负。
3. 合成“最大分量劫持”样本：从同一训练折的**另一例**复制真实 ID6 区域（仅 ID6 掩膜及其邻域图像，不复制其他类别掩膜），经翻转/旋转/温和强度扰动后，粘贴到目标病例的 GT 背景中；要求与 H2 距离 ≥2.5×H2 等效半径、与真实 ID6/ID1/ID4/ID5 不重叠，缩放到真实 ID6 面积的 1.2–3.0 倍，并确保成为预测场最大分量。粘贴分量标为负，真实分量标为正。
4. 合成控制样本：无干扰（真实分量仍为正）、近邻干扰（1.0–2.0×H2 半径）、较小干扰（0.5–1.0 倍真实面积），以及训练折中真实存在的纯背景 OOF 分量。图像与掩膜必须一致地粘贴，避免“边缘不一致”捷径；若遮挡真实解剖或与锚点重叠则丢弃重采样。固定混合比例，不按外部结果调整。
5. 训练目标为组件级 BCE（`s_i` 对正/负）与集合级排名/softmax（在 ≥1% 大分量中要求真实分量得分最高）之和；不加入像素 BCE、不修改分割 loss。网络为共享权重的小型 2D CNN + 上下文 MLP，具体层数、seed、epoch、损失权重在训练前冻结，不做搜索。

### 7.4 为什么这不是历史路线的重复

| 对比对象 | 历史做法 | REF-CARE 的区别 |
|---|---|---|
| ID6 Residual / ACM / Anatomy | 冻结主干特征上的全图残差或局部上下文头 | 不修改 logit；在 mask-space 上对候选连通域评分，候选分量是独立 instance，使用 ID1/ID4/ID5 全局关系与集合排名 |
| HNFP / MSBNP | 像素级困难负样本、原型对比；会更新 decoder | 不优化像素背景或原型；使用合成最大分量劫持训练对；不改 decoder，不伤 ID1–ID5 |
| M1 / M3 | 固定 `(d/R, ρ)` 几何先验；M3 同时重选 ID1 | 学习图像+解剖上下文；固定 ID1 为基线最大分量，禁止 ID1 重选；仅对 ID6 组件身份做决策 |
| R1 / AWCL / Proto / REF-P0 | 跨孕周标签/特征/原型迁移 | 不使用中孕权重或中孕特征；只用早孕 Retrospective 图像与 GT 构造目标域监督 |

### 7.5 与 HET-Merged、E0、E3 的关系

- **HET-Merged 是首选宿主：** 其 Multicenter 尾部的 ID6 分量劫持最明确，且 M1/M3 已有正信号；M3 与 Oracle 一致，表明组件选择是有效上界。
- **E0 不进入首轮训练：** E0 外部尾例较少，M1/M3 对 E0 Multicenter 几乎无收益（M1 2.856→2.845，M3 2.971）；在 E0 上先做组件修复的机制检验力不足。
- **E3 只作后续对照：** E3 也有组件选择信号，但本报告不把 E3 与 HET-Merged 同时纳入首轮，避免多宿主、多样本量混淆归因。若 REF-CARE 在 HET-Merged 成立，再另立 E0/E3 复现方案。

## 8. 最小可行实验矩阵与变量冻结

### 8.1 最小实验矩阵

| 臂 | 基线/输入 | 训练 | 目的 |
|---|---|---|---|
| ARM-0 | HET-Merged 冻结基线；ID6 原始最大分量 B0 | 无 | 原始终点 |
| ARM-1 | HET-Merged + M1-ID6-only（固定训练折先验；不重选 ID1） | 无训练 | 机制对照：固定几何选择能解释多少 |
| ARM-2 | HET-Merged + REF-CARE（冻结基线掩膜 + 原图 + ID1/ID4/ID5 上下文） | 仅 Folds 0/1/2/4；REFCARE 小网络 | 唯一主训练实验 |

评价集：Retrospective Fold 3 OOF（N=124）、Multicenter（N=442）、Prospective（N=411）、External Combined（N=853）。Feasibility 阶段不报告全 621 OOF；五折扩展后才报告 621 OOF。

ARM-1 的内部先验只用非 Fold 3 训练折 GT；外部评价可使用完整 621 Retrospective GT 先验（不含任何外部 GT）。

### 8.2 为什么选择 Fold 3 而不是机械使用 Fold 0

HET-Merged 五折 OOF 审计显示：Fold 3 有 5 例多分量、2 例纯背景额外分量；Fold 0 只有 1 例多分量、0 例纯背景额外分量。Fold 3 是内部组件压力最高的折，Fold 0 更接近“全正常单分量”的安全折。选择 Fold 3 用于内部机制检查，**不是因为外部结果**；为避免只对一折过拟合：

- 所有训练/损失/阈值/合成参数在运行前冻结；不在 Fold 3 上做超参数搜索或早停选择；
- Fold 3 只作为留出评价；外部 Multicenter/Prospective 仅作冻结评价；
- 达到 Stage-1 GO 后，必须在 Fold 0 与 Fold 4 用完全相同的协议复现，再讨论五折；
- 如果 Fold 3 与 Fold 0/4 方向不一致，立即停止，不靠追加种子或改阈值挽救。

### 8.3 必须固定的变量

- 基线 checkpoint、预测来源、镜像 TTA/ensemble 开关、图像预处理和分辨率；
- ID1/ID4/ID5 始终固定；REF-CARE 不产生新像素，只选择/删除 ID6 大分量；
- 大分量阈值 1%、合成干扰距离/面积比例、混合比例、网络结构、seed、epoch、损失权重、评价代码、HD95 边界定义、配对 Bootstrap 10,000 次与 seed=42；任何外部队列不得用于训练、早停、阈值选择或模型选择。

## 9. 评价协议与 GO / NO-GO

### 9.1 必须报告的评价指标

严格按 `docs/project/08_EVALUATION_PROTOCOL.md` 报告，且区分 Gold-derived 几何与独立医生评价：

- **Level 1：** ID6 Dice、IoU、HD95；ID1 Dice、IoU、HD95；Mean Dice；逐类别有效 N 与无效原因。
- **Level 2/3/4：** Card MAE；Reference MAE；Full Angle MAE；Full MedAE、P95、>10° 与 >20°；改善/恶化病例数。
- **统计：** 相同 UID 配对，10,000 次病例级 Bootstrap，`seed=42`；报告 Δ 与 95% CI；Ne/Po 分层；失败病例审计。
- **机制终点：** Multicenter 远端非最大 ID6 分量（无 GT6 重叠，按历史定义）病例数/面积、严格 A 最大分量劫持率、ID6 Recall/Precision。
- 必须保留 Retrospective OOF、Multicenter、Prospective、External Combined 四类队列。Gold-derived 的 Card/Reference/Full 不得表述为独立医生轴级评价。

### 9.2 Stage-1 GO（只允许复现，不直接五折）

以下条件同时满足才可进入 Fold 0/4 复现：

1. Multicenter 的严格 A 最大分量劫持不增加（基线 >0 时须下降），远端非最大分量病例数/面积不增加；至少一项显著下降（配对 CI 方向明确），且无新增 ID6 分量被错误删除。
2. Multicenter Reference MAE 点估计改善（Δ<0），无新增 Ref>20° 病例；Full Angle MAE 的 Δ 点估计不升，且 95% CI 上界不超过 +0.02°。
3. ID6 Dice/Recall 与 ID1–ID5 Dice 的 Δ 均在 `−0.002` 保护容差内；无 ID1/ID6 缺失或空掩膜；Prospective 不得新增 Ref>10°，Card MAE 不恶化，Ne/Po 分层无一致性反向信号。
4. REF-CARE 相对固定 M1-ID6-only 至少在 Multicenter 远端 FP 或 Reference 尾部上提供增量；若 M1 已达到或超过 REF-CARE，则训练模块无必要，停止。

### 9.3 立即 NO-GO / STOP 条件

出现任一条即停止本路线，不追加 seed、不调阈值、不直接扩五折：

- Multicenter 严格 A 增加，或远端非最大分量 FP 病例/面积未下降，或最大分量劫持率上升；
- Multicenter Reference MAE 恶化，或 Full Angle MAE 恶化超过预注册容差；
- ID6 Recall 或任一 ID1–ID5 Dice 低于基线超过 `−0.002`，或出现新的 ID1/ID6 空掩膜；
- Prospective 新增 Ref>10° 或 Full 严重失败，或 Card MAE 方向恶化；
- 合成干扰实验显示模型只学到“面积最小/最大”或粘贴边界捷径，且外部表现不优于 M1-ID6-only；
- 任何外部 GT 被用于训练、阈值、早停或模型选择。

### 9.4 外部评价的适应性过拟合声明

Multicenter 与 Prospective 已在历史研究中被多次查看，不能包装为“未接触的独立确认集”。本轮 Feasibility 产生的外部结果是**项目内探索性证据**；任何最终临床声明都需要未参与模型开发的外部数据、或明确记录多次查看导致的适应性过拟合风险。

## 10. 资源、风险与不能得出的结论

### 10.1 资源需求（下一轮获批后）

- 不训练新的分割主干；只训练一个很小的组件修复网络（约 3 个卷积块 + 上下文 MLP，输入候选 crop，参数远小于 nnU-Net）。
- 输入数据：Retrospective 621 例（训练 497 + 留出 124）与既有 HET-Merged OOF/外部掩膜；无需新增 GT 或外部训练数据。
- 预计单 GPU 1–4 小时（取决于 crop 缓存与 epoch 数）；CPU 预处理与审计约 1 小时。该估算不是承诺，且不得因资源压缩而跳过外部配对 Bootstrap 与失败审计。
- 继续沿用 nnU-Net 的数据清单、Fold、归一化与评价脚本；**不修改 nnU-Net Trainer，也不在 nnU-Net 中新增 Side Head**。

### 10.2 主要风险

1. **合成分布不匹配与捷径学习：** 粘贴 patch 可能产生接缝/强度先验；模型可能依赖面积、位置或粘贴边缘而非 ID1/ID4/ID5 关系；需做面积/位置对照与失败病例审计。
2. **GT 碎屑误判与 ID1 上下文风险：** 1% 门限保护小分量，但形态变异仍可能被误删；ID1 本身在少数病例可严重错误，应报告 ID1 质量分层，不能把 ID1 当绝对真值。
3. **M1 已很强与外部适应性过拟合：** 若学习式模块不能超过固定 M1，应停止；历史多次查看外部队列，Fold 3 单折结果不能替代五折与独立确认。

### 10.3 本轮不能得出的结论

- 不能从 0/621 OOF 或 3/621 弱模式推断“训练集完全没有远端假阳性机制”；只能说当前 Retrospective 不能提供足够的自然最大分量劫持监督。
- 不能把 REF-CARE 的合成干扰结果等同于真实中孕或外部域解剖知识迁移；不能从少数尾例推断因果关系；不能把 Gold-derived 几何指标表述为独立医生轴级评价；不能在完成训练、推理与失败审计前声称 Full Angle 或 Reference 已改善。

## 11. 结论与待批准事项

**本轮决策：CONDITIONAL GO。** 只批准一个最小 Fold-3 REF-CARE 可行性实验的**设计**；不批准自动扩五折。

需要用户下一步明确批准的内容：

1. 是否允许下一轮实现小型组件修复网络和仅用 Retrospective 的合成干扰训练管线；
2. 是否同意 Fold 3 作为内部机制折、通过 Gate 后强制 Fold 0/4 复现，并将 M1-ID6-only 作为固定对照与停止条件；
3. 是否继续严格执行“无外部训练、无外部调参、不触碰 Fold 2–4 与 REF 其他任务”。

## 12. 复现信息与数据路径

| 用途 | 路径 |
|---|---|
| 正式 GT / Fold / Manifest / 映射 | `local/phase0/fixed_gt_v1.csv`、`local/phase0/fold_v2.csv`、`local/phase0/manifest_local_v1.csv`、`local/phase0/nnunet_case_map.csv` |
| HET-Merged 五折 checkpoint | `local/het_psm_merged/early_finetune/results_nnunet/Dataset501_EarlyRetroCardiac/nnUNetTrainer_HETPSMEarly__nnUNetPlans__2d/fold_{0..4}/checkpoint_best.pth` |
| HET-Merged OOF 掩膜 | 同上 `fold_{0..4}/validation/*.png` |
| E0 五折 checkpoint | `local/nnunet_results/Dataset501_EarlyRetroCardiac/nnUNetTrainer_300Epochs__nnUNetPlans__2d/fold_{0..4}/checkpoint_best.pth` |
| E0 外部预测量 | `local/phase0/e0_external_pred_ensemble/`（历史文件） |
| HET-Merged 外部预测量 | `local/evaluation_merged/het_merged/external_pred_ensemble/`（历史文件） |
| 评价协议 | `docs/project/08_EVALUATION_PROTOCOL.md` |
| 标签语义 | `docs/project/06_LABEL_SEMANTICS.md`、`scripts/mid_label_id_codec.py` |
| 历史机制证据 | `reports/ID6_topology_component_audit_v1.md`、`reports/early_thorax_ID6_F0_field_audit_v1.md`、`reports/early_thorax_ID6_FP_HN1_feasibility_v1.md`、`reports/cardiac_anchor_component_selection_pilot_v1.md` |

本轮未新增 CSV、JSON、PNG、Excel、分析脚本或 checkpoint 副本；未修改任何历史报告、评价协议或训练代码。所有统计仅使用 CPU 只读计算，临时命令未落盘。
