# 文献与研究方案报告 — 早孕期潜在室间隔方向推断（Septum-aware Latent Anatomical Direction Inference）

**版本:** v1.0
**日期:** 2026-12-02
**性质:** 纯研究与文档整理。**未训练任何模型、未推理、未重跑历史实验、未修改 GT / Manifest / Fold / checkpoint / 历史实验代码、未 commit / push。**
**定位:** 为研究方向 **S1（潜在室间隔方向推断）** 提供：临床定义、既有实验真实进度、文献依据、关键缺口、研究假设与候选方案，并给出 R0 的预注册方案。
**本报告不含任何实验结果**；凡属新假设，一律标注"未验证"。

> **文献核验说明:** 本报告的参考文献均通过 Crossref 逐条核验了标题、作者、期刊、年份、卷页与 DOI；核验记录见 §11 的表注。**凡未核验到原文 PDF 的论文，本报告只描述其公开的题目/摘要级方法与定位，不转述任何具体实验数值。** 个别条目（§11 中标注 †）为会议摘要（abstract），只能证明该研究方向存在，不能作为方法有效性的证据。

---

## 1. 临床问题与解剖学定义

### 1.1 医生实际在做什么

医生在早孕期四腔心切面上绘制的 **Card Axis** 是一条贯穿左右两个心脏区域的直线。其解剖学意图是：

1. 该线应**沿着室间隔（interventricular septum）的方向**；
2. 早孕期室间隔**体积小、回声弱、边界不连续**，直接勾画或自动分割都很困难；
3. 因此医生的操作实际是**综合左右两个心脏区域的视觉形态**（房室结构、心室腔的相对位置与延展、心尖朝向）判断方向，而不是"找到一条可见的室间隔边界再拟合"；
4. 最终形成一条**贯穿两个区域中间**的直线。

关键推论：**Card Axis 是一个"被解剖意图约束的、由可见形态推断出的方向"，而不是任何单一可见结构的几何量。**

### 1.2 必须守住的三条否定式定义

| 错误等价 | 为什么错 | 本项目已有证据 |
|---|---|---|
| Card Axis = 两区域几何中线 | 中线由"区域并集的形状"决定，与室间隔走向无必然关系 | CA-4：Union PCA 45.2°、Union Contour PCA 28.5°（MAE，OBB 为 3.02°） |
| Card Axis = GVD 中间轴 | 等距轨迹是距离场产物，其方向由两区域**间距与相对位置**决定 | P1：GVD 近中点切线 3.59°，与 OBB 无差异（+0.245°，CI 跨 0）；全局法线 82° |
| Card Axis = 两区域 OBB 方向 | OBB 测的是"团块自身形态主轴"，不是功能轴 | CA-1：OBB 已是最优形态法；CA-2：完美分割后仍有 3.016° 地板 |

### 1.3 本研究要问的问题

> **当早孕期室间隔难以直接识别或标注时，能否利用左右两个心脏区域的可见形态及其空间关系，恢复医生所定义的、具有室间隔解剖意义的方向？**

附加约束（必须写入任何后续实验的预注册）：

- **不预设**医生 Card 轴在每一例都与"真实室间隔方向"一致。医生测量本身有噪声、有习惯，也存在解剖变异（如心轴偏转的病理例）。
- 因此本研究的**可操作目标**是：估计一个"解剖上可解释的潜在室间隔方向"，并**检验它与医生 Card 轴的关系**；而不是宣布二者相等。

---

## 2. 项目已有实验：真实进度与失败路线

以下全部依据正式报告与代码核实，**不按实验名称推测内容**。

### 2.1 分层总览

| 实验族 | 实际内容 | 监督/标签 | 状态 | 与角度测量的关系 |
|---|---|---|---|---|
| **E0** | 早孕期 nnU-Net v2 2D 分割基线，五折 × 300 epoch | 分割 7 类 | **completed（5/5 折）** | 间接：分割→几何后处理→Full Angle |
| **E1-pre** | 中孕期 890 例全量预训练（fold=all） | 分割 10 类（中性占位标签名） | **completed** | 仅是预训练权重来源 |
| **E1** | 中孕预训练 → 早孕微调 | — | **planned（未启动）** | — |
| **E2** | 中孕全网络权重迁移到早孕五折 | 分割 | **completed，阴性** | 间接 |
| **E3** | 仅迁移 encoder（256 state_dict 项 / 18.88M 参数） | 分割 | **completed，阴性** | 间接 |
| **HET-PSM** | 中孕侧加左右侧成员辅助头（L_seg + 0.1·L_side），encoder-only 迁移 | 分割 + side | **completed，CI 跨 0** | 间接 |
| **JT-C / JT-J / JT-J-Balanced** | 共享 encoder + 独立 7/9 类 decoder 联合训练，中孕 loss 权重 0 / 1.0 / 0.37 | 分割 | **仅 Fold 0，completed** | 间接 |
| **JT-C-ScaleAug** | 仅改缩放范围（物体倍率 0.45–1.40） | 分割 | **仅 Fold 0，显著恶化 Full Angle** | 间接 |
| **JT-C-SoftCentroid / JT-C-ID1Heatmap** | 可微质心监督 / ID1 独立定位辅助头 | 分割 + 定位 | **单折归档** | 间接 |
| **M1** | 早孕从头训练 + 两个轴辅助头（GAP 池化） | 分割 + **医生双轴角度** | **completed（5/5 折），阴性** | **直接角度监督** |
| **M1.1** | 同 M1，仅把池化改为 4×4（唯一改动） | 同上 | **completed（5/5 折），阴性** | **直接角度监督** |
| **CA-1 ~ CA-4** | Card 几何估计器、Oracle、整体形态 | 无（离线几何） | **archived** | 直接 Card 几何 |
| **P0 ~ P2** | 共享边界、GVD、GT–Pred 一致性 | 无 | **archived** | 直接 Card 几何 |
| **M01 ~ M05** | Radon / Fourier c2 / 组件分解 / 多组件边界 / 高阶弦 | 无 | **archived** | 直接 Card 几何 |

**状态口径提醒:** E0/E2/E3/HET-PSM/M1/M1.1 为**五折**；JT 系列与 CA/P/M0x 的绝大多数结论为 **Fold 0 单折 125 例**，不可外推为五折或外部泛化。

### 2.2 E 系列：不是医生角度回归

E0–E3 与 HET-PSM 的**训练目标全部是分割**（Dice+CE），从不包含角度监督。角度只在**评价阶段**由固定的几何后处理（Card = ID4/ID5 OBB 双角加权；Reference = ID6→ID1 质心连线）导出。

因此：

- E 系列的**阴性结果**（迁移后 Full Angle 无统计显著改善）证明的是"**分割表征迁移本身不足以改变几何导出的角度**"，**不能**被解读为"角度监督无效"。
- 反过来，也不能用 E 系列的 Dice 稳定来推断解剖语义特征已经学到。

### 2.3 M1 / M1.1：唯一直接使用医生角度监督的实验

**架构（两者的共同部分）**

```
PlainConvUNet (E0 骨架，7 类分割，深监督)
        └─ 最终 decoder 特征 [B,32,H,W]
              ├─ Card head      → [B,2]  (cos2θ, sin2θ)
              └─ Reference head → [B,2]
L_total = L_seg + 0.1 · (L_card + L_ref)/2      L_axis = 1 − cos-similarity
推理契约：network(x) 只返回分割 logits；辅助头不参与推理与几何计算
```

**M1 的失败原因（已由实验确证，不是猜测）**

- M1 的两个辅助头使用 `AdaptiveAvgPool2d(1)` 全局平均池化 → 空间信息被完全抹平。
- 结果：辅助损失长期停在约 0.73–0.75，**恰等于"预测常量方向"的损失地板**；两个头都退化为数据集平均方向。
- 结论来自报告原文定性：**"这是架构失败，不是优化或 schedule 问题；更多 epoch 或更大 loss 权重都救不回池化已经丢掉的信息。"**

**M1.1 的修正与结果**

- 唯一改动：池化 1×1 → 4×4，辅助头参数量 66 → 1026/头。
- **修正成功**：辅助损失降到约 0.005，远低于常量地板；辅助头单独预测 Card 角的 **MAE 约 4.40°**（内部）/ 4.25°（外部），相关系数 r≈0.97–0.99，**证明辅助头确实学到了真实的每例轴方向**。
- **但临床终点不变**：M1.1 与 E0/E2/E3/M1 的 Full Angle MAE 差异**全部 95% CI 跨 0**。
- 机制解释（报告原文）：辅助头比 mask 几何**更差**（Card 差 +1.24°，Reference 差 +1.63°，Full 差 +1.90°），且权重仅 0.1，无法重定向分割路径；而临床 Full Angle 是用 **mask** 算的，不是用辅助头算的。
- **一条有价值的探索性观察**：在最难的 Po 亚组，辅助头的**尾部**（P95 15.1°）明显优于 mask 几何（P95 26.7°），但均值更差。n 很小，未验证。

**M1/M1.1 对新研究方向的真正启示（这是本轮最重要的一条分析）**

M1.1 已经证明：**一个 4×4 池化的轻量头，在只有 621 例、只有角度标签、没有任何结构标注的条件下，就能把 Card 角学到 4.4°**。这是一个**上界参考**：S1 若不能显著优于 4.4° 且不能优于 mask 几何的 3.16°，则没有存在价值。

同时它揭示了失败的结构性原因：**辅助头是"旁支"，与主任务之间只有 0.1 权重的软连接**。S1 必须解决"潜在结构表示如何成为主输出的一部分"，而不是再挂一个旁支。

### 2.4 ID9（室间隔）在本项目中的真实使用情况

这一条必须精确，因为任务书特别要求核实。经代码核实：

- 中孕 Dataset503 的原始标签为 0–9，**9 = 室间隔**（用户 2026-11-28 确认语义）。
- **E1-pre 全量预训练**：ID9 作为 10 类输出之一参与训练，但当时标签名是中性占位 `label_9`，**未使用解剖语义**。
- **JT 系列联合训练**：`experiments/JT/jt_labels.py` 显式执行
  ```
  raw 9 → training 8        # 室间隔被并入 8
  raw 8 → ignore (255)
  ```
  即中孕 decoder 只输出 9 类：raw ID8（未知区域）被忽略，raw 9（室间隔）完整保留为训练类 8。由于 ID9→8 先执行、raw 8→ignore 后执行，且原始 ID8 与 ID9 像素互不重叠，**训练类 8 恰好等于纯室间隔**。因此室间隔在 JT 中是作为独立分割类被监督的；**但没有任何一次训练把它当作几何/方向量使用。**
- **HET-PSM**：side 头只用 ID1,2→Left / ID3,4→Right，与 ID9 无关。
- **早孕侧**：Dataset501 只有 7 类（0–6），**没有室间隔类别**。

**结论：E1-pre 与 JT-J 都把室间隔当作独立分割类监督过（ID9 未被丢弃），但从未把它当作几何或方向量使用。真实的缺口不是“没有室间隔监督”，而是“室间隔监督只停留在像素分割层面、未转化为方向信息”——这仍是一个未被利用的方向资源。**

### 2.5 几何后处理路线：已终止的清单

CA-1 至 M05 构成一条完整的"换几何估计器"路线，其结论高度一致：

| 路线 | 结果 | 状态 |
|---|---|---|
| PCA / Trimmed-PCA / Ellipse（逐区域） | 均 ≥ OBB，部分显著更差 | **终止** |
| Union PCA / Contour PCA / DT-weighted PCA | 28.5–55.3°，显著更差 | **终止** |
| 质心连线 | 78.5°，近乎垂直于医生轴 | **终止** |
| 共享边界 | GT 仅 2/125（1.6%）存在 | **终止（特征不存在）** |
| GVD 中间轴 | 与 OBB 无差异，不能预警高误差 | **终止** |
| GT–Pred 几何一致性 | 最佳 AUC 0.625，不可作质量代理 | **终止** |
| Radon（投影方差/峰值） | 16.2° / 22.1°，显著更差；逐区域≈OBB | **终止** |
| Broken-shape Fourier c2 | 4.445°（独立验证 496 例仍更差） | **终止（作为估计器）** |
| 组件归因（M03） | c2 是"两大项相减的残差"，无可用可靠性判据 | **终止（机制结论保留）** |
| 多组件边界方向（M04） | 3.458°，与 OBB 双角相关 0.982 | **终止（无独立信息）** |
| 高阶弦投影 N=2（M05） | 3.683°，与 N=1 相关 0.9994 | **终止** |

**必须记住的共性机制:** 所有这些方法失败的原因**不是实现错误**，而是它们都在估计"**可见团块的形态方向**"。CA-2 已定量证明：即便把 ID4/ID5 换成完美金标准，Card 误差也只从 3.341° 降到 3.016°，**且 Full Angle 变化不显著**。所以任何"更好的团块形态主轴"必然撞在同一个约 3° 的地板上。

**这些路线都已关闭，S1 不得重做其中任何一项。**

---

## 3. 文献综述

按任务书五个方向组织。每条给出：题目 / 作者 / 年份 / 来源 / DOI / 核心方法 / 解决的问题 / 与本项目关联 / 是否值得借鉴。

### A. Amodal Anatomical Structure Completion（不完整/不可见结构的推断）

**A-1. Image amodal completion: A survey**
Ao J., Ke Q., Ehinger K. A. (2023). *Computer Vision and Image Understanding*, 229, 103661. DOI: `10.1016/j.cviu.2023.103661`

- **核心方法:** 系统综述"amodal completion"——在物体被遮挡或图像证据不完整时，推断其**完整形状（含不可见部分）**。归纳了形状先验、对称性/连续性先验、以及基于生成模型/扩散模型的两大类范式。
- **解决的问题:** 给"看不见的部分如何被推断"提供统一的问题形式化与评价口径。
- **与本项目关联:** **高度契合概念但不契合监督条件。** 早孕室间隔"不可见"并非"被遮挡"，而是"分辨率不足 + 无标注"；真正的 amodal 方法需要**完整形状的训练监督**，本项目没有早孕室间隔的完整形状，连部分形状都没有。
- **值得借鉴:** 借鉴其**问题形式化**（把"可见证据 → 潜在完整结构"写成显式的条件推断）与**评价纪律**（必须报告不确定度/多解），而不是其具体网络。

**A-2. EntityErasure: Erasing Entity Cleanly via Amodal Entity Segmentation and Completion**
Zhu Y., Zhang Q., Wang Y., Nie Y., Zheng W.-S. (2025). CVPR 2025, pp. 28274–28283. DOI: `10.1109/cvpr52734.2025.02633`

- **核心方法:** 把"实体分割"与"amodal 补全"联合起来，先得到实体级分割，再补全被遮挡部分。
- **与本项目关联:** 证明"分割 + 补全"可以端到端联合训练，且补全部分可参与下游任务。但其训练仍依赖**可见/完整配对**。
- **值得借鉴:** 其"**补全结果必须能被下游几何量消费**"的设计哲学，与 S1 需要的"潜在方向要能直接进入角度计算"一致。

**A-3. Shape prior-constrained deep learning network for medical image segmentation**
Zhang P., Cheng Y., Tamura S. (2024). *Computers in Biology and Medicine*, 180, 108932. DOI: `10.1016/j.compbiomed.2024.108932`

- **核心方法:** 在分割网络中引入**形状先验约束**（损失层面的形状一致性/统计形状模型），约束输出落在合理的解剖形状族内。
- **解决的问题:** 低对比度、边界模糊时，形状先验可显著稳定分割。
- **与本项目关联:** 早孕室间隔正是"边界模糊"的典型；但形状先验需要**目标结构的形状族**，而室间隔早孕形态变异大、样本少。
- **值得借鉴:** 把形状先验施加在**"潜在方向场"**而非"分割掩膜"上——即约束"预测的方向在解剖上合理（连续、不自交、贯穿两区域）"，这是一个比直接约束室间隔掩膜更可行的弱化版本。**这是我们的迁移设想，未验证。**

**小结（方向 A）:** amodal 完成的理论框架与本问题同构，但**直接使用需要早孕室间隔的完整形状监督，本项目不具备**。可借鉴的是问题形式化、不确定度报告与"补全结果供下游消费"的设计，以及把形状先验弱化为"方向场先验"的迁移思路。

### B. Spatial Configuration Learning（多结构空间约束）

**B-1. Integrating spatial configuration into heatmap regression based CNNs for landmark localization**
Payer C., Štern D., Bischof H., Urschler M. (2019). *Medical Image Analysis*, 54, 207–219. DOI: `10.1016/j.media.2019.03.007`

- **核心方法:** 提出 **SpatialConfiguration-Net**：在标准热图回归 CNN 之外，并联一个"局部外观"分支和一个"空间配置"分支，后者学习**关键点之间的相对空间关系**（不依赖精确坐标，只依赖彼此构型），两分支热图相加。
- **解决的问题:** 当某个关键点在图像上**外观证据很弱或缺失**时，仍能利用其它关键点的空间构型把它定位出来。
- **与本项目关联:** **这是与本问题结构最相似的一篇。** 室间隔在图像上"外观证据弱"，而 ID4/ID5/ID6 的相对构型强。SpatialConfiguration-Net 的"外观弱 → 靠构型补"正是本研究想要的机制。
- **重要限制:** 该方法的输出是**离散关键点**；Card Axis 是一条**方向线**，需要把"关键点对"转成"方向"，这会引入额外的几何假设。
- **值得借鉴:** **高。** 建议把"空间配置分支"改造为输出**方向场/轴向热图**，而不仅是关键点热图。

**B-2. Coarse to Fine Vertebrae Localization and Segmentation with SpatialConfiguration-Net and U-Net**
Payer C., Štern D., Feiner M., Huber H., Urschler M. (2020). Proceedings of VISAPP 2020. DOI: `10.5220/0008975201240133`

- **核心方法:** 同一思想在"局部定位 + 全局分割"的级联中应用，粗到细。
- **与本项目关联:** 提示了"**粗定位潜在结构 → 细化为分割/方向**"的级联范式，适合室间隔这种"大致位置可推断、精细边界不可得"的结构。
- **值得借鉴:** 中。可作为 R1 的架构模板。

**B-3. Lymph node detection and segmentation in chest CT data using discriminative learning and a spatial prior**
Feulner J., Zhou S. K., Hammon M., Hornegger J., Comaniciu D. (2013). *Medical Image Analysis*, 17(3), 254–270. DOI: `10.1016/j.media.2012.11.001`

- **核心方法:** 显式建模"器官-淋巴结"的空间先验（相对位置的概率分布），用它与外观分类器联合检测。
- **与本项目关联:** 提供"**用解剖邻域的相对位置概率去约束候选位置**"的经典范式，可直接迁移为"室间隔在 ID4/ID5/ID6 相对坐标系中的位置分布"。
- **值得借鉴:** 中高，且**统计上最容易实现**（只需在中孕数据上统计 ID9 相对 ID4/ID5/ID6 的位置分布）。

### C. Anatomy-aware Representation Learning

**C-1. Fetal cardiac ultrasound standard section detection model based on multitask learning and mixed attention mechanism**
He J., Yang L., Liang B., Li S., Xu C. (2024). *Neurocomputing*, 579, 127443. DOI: `10.1016/j.neucom.2024.127443`

- **核心方法:** 多任务学习（切面分类 + 相关辅助任务）+ 混合注意力，用于胎儿心脏标准切面检测。
- **与本项目关联:** 证明胎儿超声上"多任务 + 解剖相关辅助任务"是可行且常用的；但它做的是**切面级分类**，不是结构级方向。
- **值得借鉴:** 中（架构层面的多任务范式，不是方法核心）。

**C-2. Deep Medial Voxels: Learned Medial Axis Approximations for Anatomical Shape Modeling**
Pepe A., Schussnig R., Li J., Gsaxner C., Schmalstieg D., Egger J. (2025). *IEEE Transactions on Medical Imaging*, 44(11), 4775–4786. DOI: `10.1109/tmi.2025.3582587`

- **核心方法:** 用网络学习解剖形状的**中轴（medial axis）隐式表示**，作为形状建模的中间层。
- **与本项目关联:** 与"潜在结构"概念接近：学习一个**可微的、结构化的中间表示**，而非只输出掩膜。但中轴 ≠ 室间隔方向。
- **值得借鉴:** 中。借鉴"**学习一个显式的中间几何表示，再从中读出任务量**"这一思路。

**小结（方向 C）:** 解剖感知表征的文献充分，但**没有一篇把"中孕室间隔监督迁移为早孕方向推断"作为目标**。这一迁移是**本项目的原创设想，无先例可循**，因此必须以最小可行实验验证，而不能引用文献作为可行性依据。

### D. Cross-gestational Knowledge Transfer

**D-1. 本项目内部已验证的迁移范式（E2 / E3 / HET-PSM / JT 系列）**

这是本方向**最重要**的"文献"——因为它是唯一用本项目数据验证过的：

- 全网络迁移（E2）、encoder-only（E3）、side 辅助监督（HET-PSM）、联合训练（JT 系列）**全部未能在 Full Angle 上取得统计显著改善**。
- **所有这些迁移的目标都是"分割 Dice"**，而不是"解剖方向"。
- 因此**"通用分割特征的跨孕期迁移已被本项目自己否证**（至少在 Full Angle 终点上）"。

**D-2. 与任务相关的选择性迁移的证据缺口**

现有文献（含上述）中，我们未核验到任何"跨孕期、跨标签空间、以方向为终点"的迁移研究。这意味着：

- **不能引用文献声称"ID9 → 早孕方向"的迁移已被证明可行**；
- 但可以引用 E2/E3 的**阴性**结果作为"通用迁移不够"的**本项目内部证据**。

**D-3. 部分标签监督（Partial Label Supervision）**

本项目 JT 系列已经把中孕 10 类压缩为 9 类（ID9→8、ID8→ignore），本质上就是"部分标签 + 忽略"。其临床结果同样是阴性。这说明**仅做标签空间对齐与忽略，不足以产生方向收益**。

### E. Weakly-supervised Anatomical Direction Estimation

**E-1. M1 / M1.1（本项目，已完成）**

- 这已经是"只有角度标签、没有结构掩膜"的直接尝试，且是**本项目在该方向上的最强基线**。
- 关键量化结论（见 §2.3）：4×4 池化的辅助头可把 Card 角学到 4.4°，但仍比 mask 几何差 1.24°，且 Full Angle 无改善。
- 失败的结构性原因：**旁支结构 + 0.1 权重 + 全局池化后的低分辨率特征**。

**E-2. 热图回归范式（SpatialConfiguration-Net / 通用热图回归）**

- 见 B-1。热图回归的核心优势是**保留空间性**，且天然支持"多候选 + 置信度"。
- 相对 M1 的关键改进点：M1 输出的是**一个全局向量**；热图输出的是**每个位置的证据**，可以表达"室间隔可能在这里，也可能在那里"，从而支持不确定度与多解。

**E-3. 与 M1/M1.1 的本质区别要求**

任何新的弱监督方向方案必须满足以下至少一条，否则只是 M1 的重复：

1. **输出具有空间结构**（热图/方向场/距离场），而不仅是一个全局向量；
2. **潜在结构参与主输出**（如作为几何后处理的输入），而不是作为旁支；
3. **引入新的监督信号**（中孕 ID9 的解剖先验），而不仅复用角度标签。

---

## 4. 方法比较

| 维度 | 路线 1：空间关系潜在结构推断 | 路线 2：中孕 ID9 解剖表示迁移 | 路线 3：早孕角度弱监督结构定位 |
|---|---|---|---|
| 核心思想 | 用 ID4/ID5/ID6 的相对构型约束一个"潜在间隔带"的位置与方向 | 用中孕 ID9 的真实室间隔掩膜训练"室间隔表示"，再迁移/蒸馏到早孕 | 只用早孕医生角度标签，学一个空间化的方向场/热图 |
| 需要的监督 | 只需分割掩膜（已有） | 中孕 ID9（已有）+ 早孕角度（已有） | 仅早孕角度（已有） |
| 是否需要新标注 | 否 | 否 | 否 |
| 可解释性 | 高（构型可可视化） | 高（有真实室间隔对应） | 中（方向场可可视化，但语义弱） |
| 与本项目失败路线的重叠 | **低**（不估团块主轴） | **低**（引入新监督源） | **中**（与 M1.1 同源，必须做出结构性改进） |
| 主要风险 | 构型先验可能只是"另一种几何假设"，仍撞 3° 地板 | **跨孕期标签不可对齐**：中孕室间隔的形态/尺度与早孕差异巨大；早孕无对应监督，无法验证迁移是否正确 | 易退化为 M1.1 的重复；角度标签噪声会限制上限 |
| 可证伪性 | 强（若潜在带方向仍≈OBB，则构型信息无用） | 中（只能在中孕内部验证方向一致性；早孕端只能看是否改善角度） | 强（可直接与 M1.1 的 4.4° 和 mask 的 3.16° 比较） |
| 算力成本 | 低–中（可先纯几何/CPU） | 中–高（需训练 + 迁移） | 中（需训练） |

**重要的公平性判断:** 路线 2 存在一个**本项目独有的硬约束**——CA-3 已核查：**中孕侧没有医生 Card 轴测量数据**（annotation_info 只有 bbox/landmark/roi_box）。因此路线 2 **无法在中孕侧建立"室间隔方向 ↔ Card 轴"的监督闭环**，只能用"预测器自洽性 + 早孕端角度改善"作为间接证据。这使路线 2 的**可解释性优势难以兑现**，必须先补数据或降低期望。

---

## 5. 当前技术路线的关键缺口

### 5.1 科学缺口

1. **"潜在室间隔方向"从未被操作化定义。** 现有所有实验要么测"团块形态方向"，要么测"全局角度回归"。**没有一个实验把"一条贯穿两区域的、解剖上合理的线"作为显式的中间变量。**
2. **3° 地板的成因未被分解。** CA-2 证明它与分割质量无关；但"几何定义差异"与"医生测量噪声"各占多少，无数据可分离（需要同一病例的重复测量）。
3. **M1/M1.1 证明了"角度可学"，但没证明"结构可学"。** 辅助头学到的是**方向**，不是**位置**。这两者在解剖上不等价：知道方向不等于知道室间隔在哪。

### 5.2 数据缺口

| 缺口 | 影响 | 可否缓解 |
|---|---|---|
| 早孕无室间隔标注 | 无法直接监督早孕潜在结构 | 只能弱监督 / 迁移 |
| 中孕无 Card 轴测量线 | 无法在中孕侧验证"室间隔方向 = Card 轴" | 需补测，或退而求其次用 ID1–4 四腔心几何 |
| 中孕 annotation_info 的 landmark 坐标有 98/905 越界 | 不能用 landmark 直接当作可靠关键点 | 使用前必须清洗与核实 |
| 无同病例重复测量 | 无法分离医生测量噪声 | 需新数据 |

### 5.3 方法缺口

- **没有"空间化 + 可微 + 可被几何后处理消费"的中间表示。** M1.1 的辅助头是全局向量，无法给出"室间隔在何处"。
- **没有把中孕 ID9 当作几何/方向量使用过**（JT 虽把 ID9 保留为独立分割类，但未使用其方向）。

---

## 6. 新的研究假设

以下全部为**未验证假设**，每条都配可证伪条件。

**H1（空间可推断性）**
> 在早孕 GT Mask 上，ID4/ID5/ID6 的相对空间构型足以约束一条"潜在间隔带"的方向，且该方向比现行 OBB 更接近医生 Card 轴。

- **证伪条件:** 在 GT Mask 上，最优的构型约束方向与 OBB 的轴向差中位 <2°，或 Card MAE ≥3.0°（未优于 CA-2 的 3.016° 地板）。
- **注:** 这条假设**必须先在 GT Mask（无分割误差）上验证**，否则无法区分"构型无用"与"分割误差"。

**H2（解剖可迁移性）**
> 在中孕数据上学习到的"室间隔表示"（由 ID9 监督）能够迁移到早孕，使早孕预测的潜在间隔方向更接近医生 Card 轴。

- **证伪条件:** 迁移后的早孕 Card MAE 不优于"直接用早孕角度监督"的对照（M1.1 级别，4.4°），或不优于 mask 几何（3.16°）。
- **前置条件:** 必须先在中孕侧确认"ID9 方向"是稳定的、可复现的几何量（见 R0-2）。

**H3（弱监督空间化优于全局回归）**
> 在仅有早孕角度标签的条件下，输出空间化方向场（热图/方向场）比 M1.1 的全局向量更能改善 Full Angle。

- **证伪条件:** 与 M1.1 的 Full Angle 差异 95% CI 跨 0，或辅助方向场单独误差 ≥4.4°。

**H4（不确定性可用性）**
> 潜在方向的多解程度（如方向场熵、候选间角差）可用于识别医生 Card 轴与几何估计冲突的病例。

- **证伪条件:** 该不确定度与"Card 误差"的 Spearman |ρ| < 0.2，或预测高误差病例的 AUC < 0.6。
- **注:** 本项目在 P2、M01、M03 已三次在"几何量预测误差"上失败（最佳 AUC 0.625）。**这条假设的先验概率应当较低**，不应作为主线。

---

## 7. 候选技术方案与优缺点

### 方案 1（推荐先做）：GT Mask 上的"潜在间隔带"几何可辨识性实验

**做法:** 不使用任何网络。在早孕 GT Mask 上，把"潜在间隔带"定义为 ID4 与 ID5 之间、受 ID6 约束的一条带（宽度固定、沿某方向延展），用**可解释的几何目标**（如：带内前景占比最大 / 带两侧前景质量平衡 / 带的延展方向与两区域长轴的一致性）求解其方向。与 OBB（3.016°）配对比较。

**优点:** 纯 CPU、无训练、无泄漏、可在 1 天内完成；直接回答 H1；若失败则**整条路线可以立刻终止**，节省后续所有算力。
**缺点:** 仍然是一个"几何目标"，可能只是另一个形态主轴；成功也不保证可迁移到预测 Mask。
**关键设计约束:** 目标函数**不得**包含任何"两区域质心连线"或"跨区域求和"的成分（CA-1/P0/CA-4 已证否）；必须报告"带宽度"的敏感性，但**不得用医生误差选最优宽度**（宽度必须在看结果前固定，例如取 P0 实测的 ID4–ID5 中位间距 9 px 的 1×、2×、3× 三档全报）。

### 方案 2：中孕 ID9 的"室间隔几何"可复现性研究（R0-2）

**做法:** 在中孕 890 例 GT Mask 上，提取 ID9 的 OBB 长轴、以及"ID9 相对 ID1–4 四腔心的方向关系"，统计其**稳定性与变异**。不做迁移，不做早孕。

**优点:** 纯几何、无训练；**这是判断路线 2 是否有资格继续的唯一前置条件**——如果中孕室间隔方向本身高度不稳定（例如与四腔心轴的关系方差极大），那么"迁移它"就没有意义。
**缺点:** 不能直接回答早孕问题；需要先确认 ID9 掩膜质量（是否每例都有、是否碎片化）。

### 方案 3：SpatialConfiguration 风格的"方向场"网络（R1）

**做法:** 以 E0 为骨干，增加一个**空间保持**的解码头，输出"每个像素属于潜在间隔带的概率"或"局部方向场"；用医生角度标签做弱监督（可微地从方向场积分出全局方向），并可选地用中孕 ID9 做辅助蒸馏。

**优点:** 直接针对 M1 的两个失败点（GAP 抹平空间、旁支不参与主输出）；输出可解释、可出不确定度。
**缺点:** 需要训练；弱监督的"方向→空间"反传是病态的（一条线可以由无穷多组像素解释），必须加强正则（如"带必须连通且贯穿两区域"）；容易过拟合 125 例的评价集。

### 方案 4（不推荐现在做）：端到端 amodal 补全早孕室间隔

**做法:** 训练一个 amodal 补全网络，从早孕图像直接生成"室间隔掩膜"。

**不推荐理由:** 没有早孕室间隔的任何监督（连弱监督都没有）；amodal 方法需要完整形状训练数据；评价也无从做起（没有 GT）。**风险远高于收益。**

---

## 8. 推荐的实验顺序

| 阶段 | 内容 | 算力 | 中止条件 |
|---|---|---|---|
| **R0-1** | 方案 1：GT Mask 上"潜在间隔带"几何可辨识性（125 例，CPU） | 纯 CPU，无训练 | 若最优候选 Card MAE ≥3.0° 或与 OBB 轴向差中位 <2° → **H1 证伪，整条 S1 路线终止** |
| **R0-2** | 方案 2：中孕 ID9 几何稳定性（890 例，CPU） | 纯 CPU，无训练 | 若 ID9 方向与四腔心轴的关系方差过大（如 IQR >20°）→ **H2 不合格，路线 2 终止** |
| **R0-3** | 数据可行性审计：中孕 landmark 越界清洗、早孕角度标签噪声估计 | 纯 CPU | — |
| **R1** | 仅当 R0-1 **或** R0-2 通过时，才进入方案 3 的单折原型 | GPU，单折 | 与 M1.1（4.4°/3.16°）比较无改善即停 |
| **R2** | 五折 + 外部/前瞻验证 | GPU | 仅当 R1 有统计显著改善 |

**顺序理由:** R0-1 与 R0-2 都是纯 CPU、能在数小时内给出"是否值得继续"的答案，且分别对应两条最可能的技术路线。**先做最便宜、最能杀死假设的实验**，是本项目在 CA/P/M0x 系列中反复验证有效的策略（CA-3 原文："全部候选 MAE ≥3.0° → 说明假设在 GT 层面也不成立"，从而避免了大量无效训练）。

---

## 9. 预期创新点

1. **首次把"潜在室间隔方向"作为显式中间变量**，而不是直接从团块形态回归角度。这在本项目内是新的问题形式化。
2. **首次使用中孕 ID9 的解剖方向信息**（此前 ID9 只被当作分割类监督，其方向信息从未被使用）。
3. **对"3° 几何地板"给出可分解的解释**（如果 R0-1/R0-2 成功，可以把地板拆成"构型可解释部分"与"医生测量噪声部分"）。
4. **空间化弱监督**：把 M1.1 的全局向量升级为可解释的方向场/间隔带，并检验其是否真的带来 Full Angle 收益（M1.1 已证明"学到方向"不等于"改善终点"）。

**必须诚实前提:** 以上都是"可能的新颖性"，不是"已实现的贡献"。且本项目已有大量阴性结果，S1 的先验成功率并不高。

---

## 10. 风险、局限与可证伪条件

### 10.1 风险

| 风险 | 严重性 | 缓解 |
|---|---|---|
| 潜在间隔带仍是"另一种形态主轴"，撞 3° 地板 | **高** | R0-1 预先设定终止条件，失败即停 |
| 中孕 ID9 与早孕室间隔不是同一结构（尺度/形态差异） | **高** | R0-2 先验证中孕侧稳定性；早孕端只作为辅助，不作为唯一依赖 |
| 中孕无 Card 轴测量 → 无法闭环验证迁移正确性 | **高** | 明确降低路线 2 的期望；或补测中孕 Card 轴 |
| 弱监督方向→空间反传病态 | 中 | 强正则 + 最小可行原型 + 单折验证 |
| 125 例评价集过拟合 | 中 | R1 只做单折原型；任何结论需五折复核 |
| 医生角度标签本身有噪声 | 中 | 尽量估计其方差；不把 <1° 的差异当真实改进 |
| 与 M1.1 实质重复 | 中 | §3-E3 的三条硬性区别要求 |

### 10.2 可证伪条件（汇总，必须在 R0 之前写入预注册）

1. **H1:** GT Mask 上最优构型候选的 Card MAE ≥3.0°，或与 OBB 轴向差中位 <2°。
2. **H2:** 中孕 ID9 方向相对四腔心轴的关系 IQR >20°（不稳定），或迁移后早孕 Card MAE ≥3.16°（不优于 mask 几何）。
3. **H3:** 与 M1.1 的 Full Angle 差 95% CI 跨 0。
4. **H4:** 不确定度与 Card 误差 |ρ| <0.2 或 AUC <0.6。

### 10.3 本报告的局限

- 文献均为**公开元数据 + 题目/摘要级理解**，未获取全文；因此**不转述任何论文的具体数值结果**，也不声称"某论文证明了 X"。
- 标注 † 的条目是会议摘要，仅能证明方向存在。
- 本报告**未做任何新实验**，所有"预期/可能"均未验证。
- 中孕侧数据的实际质量（ID9 是否碎片化、landmark 越界的具体分布）**尚未核查**，是 R0-3 的内容。

---

## 11. 参考文献

**（全部经 Crossref 核验标题/作者/期刊/年份/卷页/DOI）**

1. Ao, J., Ke, Q., & Ehinger, K. A. (2023). Image amodal completion: A survey. *Computer Vision and Image Understanding*, 229, 103661. DOI: `10.1016/j.cviu.2023.103661`
2. Zhu, Y., Zhang, Q., Wang, Y., Nie, Y., & Zheng, W.-S. (2025). EntityErasure: Erasing Entity Cleanly via Amodal Entity Segmentation and Completion. *CVPR 2025*, 28274–28283. DOI: `10.1109/cvpr52734.2025.02633`
3. Zhang, P., Cheng, Y., & Tamura, S. (2024). Shape prior-constrained deep learning network for medical image segmentation. *Computers in Biology and Medicine*, 180, 108932. DOI: `10.1016/j.compbiomed.2024.108932`
4. Payer, C., Štern, D., Bischof, H., & Urschler, M. (2019). Integrating spatial configuration into heatmap regression based CNNs for landmark localization. *Medical Image Analysis*, 54, 207–219. DOI: `10.1016/j.media.2019.03.007`
5. Payer, C., Štern, D., Feiner, M., Huber, H., & Urschler, M. (2020). Coarse to Fine Vertebrae Localization and Segmentation with SpatialConfiguration-Net and U-Net. *VISAPP 2020*. DOI: `10.5220/0008975201240133`
6. Feulner, J., Zhou, S. K., Hammon, M., Hornegger, J., & Comaniciu, D. (2013). Lymph node detection and segmentation in chest CT data using discriminative learning and a spatial prior. *Medical Image Analysis*, 17(3), 254–270. DOI: `10.1016/j.media.2012.11.001`
7. He, J., Yang, L., Liang, B., Li, S., & Xu, C. (2024). Fetal cardiac ultrasound standard section detection model based on multitask learning and mixed attention mechanism. *Neurocomputing*, 579, 127443. DOI: `10.1016/j.neucom.2024.127443`
8. Pepe, A., Schussnig, R., Li, J., Gsaxner, C., Schmalstieg, D., & Egger, J. (2025). Deep Medial Voxels: Learned Medial Axis Approximations for Anatomical Shape Modeling. *IEEE Transactions on Medical Imaging*, 44(11), 4775–4786. DOI: `10.1109/tmi.2025.3582587`
9. Isensee, F., Jaeger, P. F., Kohl, S. A. A., Petersen, J., & Maier-Hein, K. H. (2020). nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation. *Nature Methods*, 18, 203–211. DOI: `10.1038/s41592-020-01008-z`

**胎儿心轴临床背景（用于定义"医生在测什么"）**

10. Sinkovskaya, E. S., Chaoui, R., Karl, K., Andreeva, E., Zhuchenko, L., & Abuhamad, A. Z. (2015). Fetal Cardiac Axis and Congenital Heart Defects in Early Gestation. *Obstetrics & Gynecology*, 125(2), 453–460. DOI: `10.1097/aog.0000000000000608`
11. Zhao, Y., Edington, S., Fleenor, J., Sinkovskaya, E., Porche, L., & Abuhamad, A. (2017). Fetal cardiac axis in tetralogy of Fallot: associations with prenatal findings, genetic anomalies and postnatal outcome. *Ultrasound in Obstetrics & Gynecology*, 50(1), 58–62. DOI: `10.1002/uog.15998`
12. Weichert, A., Gembicki, M., Weichert, J., Weber, S. C., & Koenigbauer, J. (2023). Semi-Automatic Measurement of Fetal Cardiac Axis in Fetuses with Congenital Heart Disease (CHD) with Fetal Intelligent Navigation Echocardiography (FINE). *Journal of Clinical Medicine*, 12(19), 6371. DOI: `10.3390/jcm12196371`
13. Ramirez Zegarra, R., & Ghi, T. (2023). Use of artificial intelligence and deep learning in fetal ultrasound imaging. *Ultrasound in Obstetrics & Gynecology*, 62(2), 185–194. DOI: `10.1002/uog.26130`
14. DeVore, G. R., Satou, G., & Sklansky, M. (2017). Area of the fetal heart's four-chamber view: a practical screening tool to improve detection of cardiac abnormalities in a low-risk population. *Prenatal Diagnosis*, 37(2), 151–155. DOI: `10.1002/pd.4980`

**会议摘要（† 仅证明方向存在，不作方法证据）**

15.† Sinkovskaya, E., Horton, S., Barkley, E. M., & Abuhamad, A. (2009). OP28.06: Fetal cardiac axis in the first and early second trimester of pregnancy. *Ultrasound in Obstetrics & Gynecology*, 34(S1), 153. DOI: `10.1002/uog.6932`

**本项目内部证据（非文献，但构成本报告的事实基础）**

- `reports/card_axis_geometry_v1.md`（CA-1）、`card_axis_oracle_v1.md`（CA-2）、`card_axis_geometric_research_synthesis_v1.md`（CA-3 综合）、`card_axis_whole_heart_morphology_v1.md`（CA-4）
- `card_axis_shared_boundary_feasibility_v1.md`（P0）、`card_axis_gvd_feasibility_v1.md`（P1）、`card_axis_gvd_consistency_vs_error_v1.md`（P2）
- `card_axis_radon_transform_v1.md`（M01）、`card_axis_broken_shape_fourier_v1.md` + `_validation_v1.md`（M02/M02-V）、`card_axis_component_resolved_fourier_v1.md`（M03）、`card_axis_multicomponent_boundary_orientation_v1.md`（M04）、`card_axis_higher_order_chord_projection_v1.md`（M05）
- `dual_axis_error_attribution_v1.md`
- `experiments/M1_measurement_aware_dual_axis/report.md`、`experiments/M1_1_spatial_dual_axis/report.md`
- `experiments/E2_mid_to_early_finetune/report.md`、`experiments/E3_encoder_only_transfer/report.md`、`experiments/HET_PSM/report.md`、`experiments/JT/report.md`、`experiments/JT/jt_labels.py`
- `docs/project/06_LABEL_SEMANTICS.md`

---

## 12. 边界声明

- 本报告**未训练、未推理、未重跑任何历史实验**；未修改 GT / Manifest / Fold / checkpoint / 历史实验代码。
- 未修改任何历史报告；仅新增本文件，并（按任务要求）最小限度更新 §7 所列的项目管理文档。
- 报告全文**不含病例 UID 与服务器绝对路径**。
- 所有新假设均标注"未验证"；所有文献均经 Crossref 核验元数据，未核验全文，故不转述论文实验数值。
