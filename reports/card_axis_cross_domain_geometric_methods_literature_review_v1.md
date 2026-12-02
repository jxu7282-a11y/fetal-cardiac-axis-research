# CA Literature Review
# Cross-domain Geometric Methods for Anatomical Axis Estimation

**版本：** v1.0  
**日期：** 2026-12-02  
**研究对象：** Early Fetal Card Axis  
**研究阶段：** CA-3 完成后，CA-4 与后续几何方法研究  
**用途：** 长期研究依据、后续实验设计和方法筛选

---

# 1. Executive Summary

## 1.1 研究问题

当前研究目标不是单纯寻找分割区域的最长方向，而是：

给定早孕 ID4、ID5 两个空间分离的心脏区域及其几何结构，如何估计医生人工标注的 Card Axis？

目前已有实验：

- CA-1：OBB 优于 PCA、Ellipse、质心连线等候选方法。
- CA-2：改善 ID4/ID5 分割能够改善 Card 单轴误差，但 Full Angle 收益不显著。
- P0：ID4/ID5 几乎不存在共同边界。
- P1：GVD 等距轨迹稳定存在，但方向不匹配医生 Card Axis。
- P2：GVD 的 GT–Pred 几何一致性不具备实用的误差判别能力。
- CA-3：初步将研究瓶颈定位到几何对象定义，而非单纯分割精度。

因此，后续研究不能继续局限于二阶矩、最小外接矩形和最近点关系。

## 1.2 本次调研的主要发现

其他领域存在至少五类与本任务具有实质联系的底层问题：

1. 不连通多个轮廓如何构成统一形状表示。
2. 如何从局部几何证据恢复整体方向或连续结构。
3. 如何从复杂、不规则轮廓提取具有任务意义的方向。
4. 如何从形状的非线性结构中恢复潜在中心曲线。
5. 如何利用群体形态和结构对应关系估计方向。

调研筛选出16种候选方法，按与本任务的相关程度分为三个优先级。

**最值得优先研究的方向：**

- Broken-shape Fourier Descriptors
- Radon Transform + Silhouette Orientation Regression
- Reflection Symmetry / Generalized Symmetry Transform
- Tensor Voting
- Principal Curves
- Multiscale Curvature / Integral Invariants

需要明确：文献证明的是这些方法在各自领域能够解决相关问题，不代表它们已经能够改善胎儿 Card Axis。

## 1.3 一个重要的研究转变

以前的思路：

从 Mask 直接计算一条几何主轴。

新的思路：

从 Mask 提取更丰富的结构表示，再根据结构表示恢复任务相关的方向。

这允许使用复杂的形状描述、局部几何投票、统计模型和方向回归，而不必要求每个算法直接输出一条传统意义上的中线。

---

# 2. Task Formulation：重新定义方向估计问题

设：

- \(M_4\)：早孕 ID4 区域。
- \(M_5\)：早孕 ID5 区域。
- \(M=M_4\cup M_5\)：两个区域的联合形状。
- \(\theta_{\mathrm{Card}}\)：医生人工标注的 Card Axis。

由于 Card Axis 是无方向的轴线，角度按照180°周期处理。

目标是构建：

\[
\hat{\theta}=f(M_4,M_5)
\]

其中 \(f\) 不再局限于协方差矩阵的特征向量。

## 2.1 必须区分的三种方法

**A. 几何方向提取**

从单个 Mask 或联合 Mask 直接提取方向。

例如 OBB、PCA、Radon、Symmetry Axis。

**B. 结构恢复**

从局部几何证据中恢复潜在曲线、对称关系或结构场。

例如 Tensor Voting、Principal Curves、Shock Graph。

**C. 形状到任务方向的映射**

先将 Mask 编码为形状描述，再估计医生定义的方向。

例如 Fourier Descriptor、Shape Context、Radon Regression、Statistical Shape Model。

这三类方法不能混为一谈。

尤其需要注意：形状描述符不一定直接输出方向，必须设计明确的方向解码机制。

---

# 3. 第一类：不连通形状的统一表示

## 3.1 Fourier Descriptors for Broken Shapes

**文献：**

Dalitz et al., 2013, Fourier Descriptors for Broken Shapes.

DOI: https://doi.org/10.1186/1687-6180-2013-161

原文：https://link.springer.com/article/10.1186/1687-6180-2013-161

### 底层问题

传统 Fourier Descriptor 通常要求输入是单个闭合轮廓。

多个互不连接的轮廓无法直接使用普通闭合曲线表示。

论文提出一种专门处理 broken shapes 的表示方法。

### 核心机制

首先计算整个形状的凸包。

对凸包上的每个采样点，计算其到实际形状的最近距离：

\[
d(t)=\min_{p\in M}\|h(t)-p\|
\]

其中 \(h(t)\) 是凸包边界上的采样点。

随后形成三维参数曲线：

\[
\Gamma(t)=(x(t),y(t),d(t))
\]

这样可以在不连接原始组件、不填充间隙的情况下，统一描述多个不连通区域。

再对该表示计算 Fourier Descriptors。

### 对本项目的价值

这是目前发现的与 ID4/ID5 结构最直接相关的论文之一。

它具备三个优势：

1. 不要求 ID4/ID5 接触。
2. 能够同时利用两个区域的外部空间分布。
3. 凸包到实际形状的距离能够保留部分凹凸和分离结构信息。

### 需要注意

论文主要研究形状识别，不是 Card Axis 估计。

其旋转不变描述符会丢失部分方向信息，因此不能直接将旋转不变的 Fourier 系数作为 Card Axis 预测输入。

后续应研究保留方向相位的版本，或通过方向参考恢复旋转角度。

可结合：

Sokić & Konjicija, 2016, Phase Preserving Fourier Descriptor for Shape-Based Image Retrieval.

https://doi.org/10.1016/j.image.2015.11.002

**优先级：A**

---

## 3.2 Shape Context

**文献：**

Belongie, Malik & Puzicha, 2002, Shape Matching and Object Recognition Using Shape Contexts.

https://doi.org/10.1109/34.993558

原始资料：https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/shape/pami.html

### 核心机制

Shape Context 不只研究轮廓某一点的局部形状，而是描述其他轮廓点相对于该点的空间分布。

通过对相对位置建立 log-polar histogram，获得局部参考点的全局形状描述。

可以通过点匹配和最优分配建立不同形状之间的对应关系。

### 对本项目的价值

两个分离的区域可以分别采样，也可以统一采样。

与简单最近点连线不同，它能够利用多个轮廓点之间的空间分布。

值得研究：

- ID4 与 ID5 的联合 Shape Context。
- 分区域 Shape Context。
- 以整体质心为参考的空间分布。
- 通过形状描述与医生 Card Axis 建立方向映射。

### 局限

Shape Context 本身是形状描述符，不是轴估计器。

直接采用形状匹配的目标函数不能保证得到正确 Card Axis。

**优先级：A**

---

# 4. 第二类：从轮廓信息直接估计方向

## 4.1 Radon Transform + Orientation Regression

**文献：**

Piérard & Van Droogenbroeck, 2012.

Estimation of Human Orientation Based on Silhouettes and Machine Learning Principles.

DOI: https://doi.org/10.5220/0003729800510060

全文：https://www.scitepress.org/PublishedPapers/2012/37298/

### 底层问题

如何只利用一个二值 Silhouette，估计物体的方向？

这与我们的任务非常接近。

### Radon Transform

Radon Transform 对不同方向的直线进行积分：

\[
R(\rho,\theta)=
\int_{-\infty}^{\infty}
M(\rho\cos\theta-t\sin\theta,
\rho\sin\theta+t\cos\theta)\,dt
\]

其中：

- \(\theta\)：积分直线方向。
- \(\rho\)：直线到原点的距离。

得到不同角度、不同位置的投影信息。

这不是简单地计算一个最长方向，而是获得整个形状在不同方向上的投影分布。

### 文献中的实际应用

Piérard 等比较了18种形状描述符。

包括：

- 原始 Silhouette 像素描述。
- 空间分区 Histogram。
- Hu Moments。
- Flusser Moments。
- 高阶 Central Moments。
- Radon Transform。
- Fourier 相关描述。
- 其他形状描述方法。

通过回归估计方向，最佳方法报告了5.24°的平均误差。

另一个相关研究使用 Radon 特征和 Shape Context 进行方向回归。

### 对本项目的价值

可以构建：

1. ID4 单独 Radon 表示。
2. ID5 单独 Radon 表示。
3. ID4∪ID5 联合 Radon 表示。
4. 不同方向下的投影分布特征。
5. 利用训练病例建立 Card Axis 回归模型。

这允许模型利用整体空间分布，而不是只取一个主轴。

### 重要限制

该论文估计的是人体方向，不是胎儿心脏内部的 Card Axis。

论文也证明单张 Silhouette 在某些情况下存在不可辨识的方向歧义。

因此不能直接迁移其5.24°结果。

此外，如果采用监督回归，必须使用独立训练数据，不能在 CA-1/CA-2 的125例评价病例上训练后再评价这125例。

**优先级：A**

---

## 4.2 Histograms of Tangent Directions

**文献：**

Köksal & Özuysal, 2019.

Curve Description by Histograms of Tangent Directions.

DOI: https://doi.org/10.1049/iet-cvi.2018.5613

### 核心机制

不是统计区域像素的分布，而是计算轮廓上局部切线方向的分布。

形成方向直方图：

\[
H(\theta)=\sum_i w_i
\delta(\theta-\theta_i)
\]

其中：

- \(\theta_i\)：局部轮廓切线方向。
- \(w_i\)：可以取轮廓弧长权重。

通过方向直方图的峰值寻找主要轮廓方向。

论文还将轮廓空间位置划分为多个区域，建立局部方向直方图。

### 对本项目的价值

可能识别：

- 两个区域共同具有的方向结构。
- 仅在某一局部区域存在的方向结构。
- 不同轮廓部分的方向组织。
- 不同局部方向之间的多峰关系。

与 PCA 相比，它能够保留局部方向分布。

### 关键实验设计

必须分别比较切线和法线。

不能提前认定哪一个对应 Card Axis。

同时报告方向直方图是否存在多个主要峰值。

**优先级：A**

---

## 4.3 Fourier Phase-Preserving Orientation

**文献：**

Sokić & Konjicija, 2016.

Phase Preserving Fourier Descriptor for Shape-Based Image Retrieval.

DOI: https://doi.org/10.1016/j.image.2015.11.002

### 核心机制

普通 Fourier Descriptor 经常舍弃 Fourier 系数的相位信息，以获得旋转不变性。

但相位中包含形状方向及起始位置相关信息。

作者利用 pseudomirror points 建立方向参考，从而保留相位信息。

### 对本项目的价值

如果需要从复杂轮廓恢复方向，过度使用旋转不变描述符可能反而损失关键信息。

应研究：

- 保留相位的方向描述。
- 多轮廓联合表示。
- 方向参考点的稳定性。
- Fourier 重建后的几何方向。

它可以与 Broken-shape Fourier 结合，但必须分别验证两篇论文的方法假设，不能简单拼接算法。

**优先级：A**

---

# 5. 第三类：局部几何结构投票与恢复

## 5.1 Tensor Voting

**代表文献：**

Tang, Medioni & Lee, 2001.

N-Dimensional Tensor Voting and Application to Epipolar Geometry Estimation.

DOI: https://doi.org/10.1109/34.946987

以及：

Loss, Bebis & Parvin, 2011.

Iterative Tensor Voting for Perceptual Grouping of Ill-Defined Curvilinear Structures.

DOI: https://doi.org/10.1109/TMI.2011.2129526

### 底层问题

局部结构可能不连续、不完整、存在噪声。

如何根据局部方向和空间关系推断整体结构？

这是 Tensor Voting 的核心问题。

### 核心机制

每个局部几何点可以用二阶张量表示：

\[
T=
\lambda_1 e_1e_1^T+
\lambda_2 e_2e_2^T
\]

其中：

- 特征向量表示局部方向。
- 特征值表示方向显著性。
- 邻近点通过投票影响彼此的结构估计。

投票过程考虑：

- 空间距离。
- 方向连续性。
- 局部曲率。
- 投票尺度。

最终得到一个结构显著性场。

### 对本项目的价值

可以从 ID4、ID5 的边界分别提取局部几何方向。

之后不再单独拟合各自主轴，而是利用局部方向之间的关联建立联合方向场。

需要特别说明：

这里不是要求两个区域之间必须存在共同边界，也不是人为连接最近点。

我们要利用的是局部方向组织和几何投票。

### 实验限制

Tensor Voting 的尺度参数会影响结果。

而且它可能产生多条显著结构，因此必须报告全部主要方向和结构，不允许根据医生 Card 误差选择最有利的结构。

**优先级：A**

---

## 5.2 Reflection Symmetry / Generalized Symmetry Transform

**代表文献：**

Yip, 2000.

A Hough Transform Technique for the Detection of Reflectional Symmetry and Skew-Symmetry.

DOI: https://doi.org/10.1016/S0167-8655(99)00138-5

Mitra et al., 2013.

Symmetry in 3D Geometry: Extraction and Applications.

DOI: https://doi.org/10.1111/cgf.12010

Nguyen et al., 2022.

Reflection Symmetry Detection of Shapes Based on Shape Signatures.

DOI: https://doi.org/10.1016/j.patcog.2022.108667

### 底层问题

一个复杂形状是否存在全局或局部的反射对称结构？

如果存在，对称轴是什么？

### 核心机制

利用轮廓点之间的对应关系，为可能的对称轴进行投票。

不同点对可以产生不同的轴线候选。

通过累计支持程度寻找高显著性对称轴。

部分方法使用 Hough Transform 建立对称轴参数空间。

### 对本项目的价值

ID4、ID5 是两个独立区域。

可以研究两者之间是否存在某种近似的反射结构，以及联合形状是否存在稳定的局部或全局对称轴。

这与 OBB、PCA 和 GVD 都不同。

它不要求两个区域接触，也不依赖两个区域最近点的连线。

### 重要限制

心脏天然不保证具有严格的镜像对称性。

医生 Card Axis 也不一定是几何对称轴。

因此，应该首先评价对称性本身是否存在。

如果对称性很弱，就不应强行输出一个对称轴。

**优先级：A**

---

## 5.3 Hough Transform for Geometric Orientation

**代表文献：**

Ballard, 1981.

Generalizing the Hough Transform to Detect Arbitrary Shapes.

DOI: https://doi.org/10.1016/0031-3203(81)90009-1

### 核心机制

轮廓上的局部点或边缘方向向参数空间投票。

通过参数空间中的峰值识别主要几何结构。

与直接对像素做 PCA 不同，Hough 方法可以积累多个局部证据。

### 对本项目的价值

可以探索：

- 轮廓局部切线投票。
- 方向一致的局部轮廓组合。
- 两个区域轮廓的联合投票。
- 多条候选方向及其支持程度。

但普通 Line Hough 主要寻找线结构，不一定适合复杂弯曲轮廓。

建议后续优先研究其与 Tensor Voting 的关系，不要重复实现一个简单的直线检测器。

**优先级：B**

---

# 6. 第四类：非线性曲线与多尺度形状

## 6.1 Principal Curves

**代表文献：**

Hastie & Stuetzle, 1989.

Principal Curves.

DOI: https://doi.org/10.1080/01621459.1989.10478797

### 核心机制

Principal Curve 是 PCA 的非线性推广。

它寻找一条经过数据分布内部的平滑曲线，使数据点能够投影到曲线上。

它与普通 PCA 的主要区别是：

- PCA 输出直线。
- Principal Curve 输出非线性曲线。

### 医学应用证据

Bowman et al., 2015.

Anatomical Curve Identification.

DOI: https://doi.org/10.1016/j.csda.2014.12.007

该研究利用 Principal Curves、P-splines 和 Change-point Detection 识别解剖曲线，并分析人体表面结构。

### 对本项目的价值

可以研究心脏联合轮廓是否存在比直线更稳定的非线性结构。

从曲线中提取：

- 全局方向。
- 中央局部切线。
- 曲率变化。
- 不同区段的方向贡献。

### 限制

Principal Curve 依赖平滑程度及数据分布。

对于两个不连通区域，直接拟合可能产生不合理的跨间隙连接。

不能简单把所有像素输入算法就认为得到了有解剖意义的中线。

**优先级：A**

---

## 6.2 Curvature Scale Space

**代表文献：**

Mokhtarian & Mackworth, 1986.

Scale-Based Description and Recognition of Planar Curves and Two-Dimensional Shapes.

DOI: https://doi.org/10.1109/TPAMI.1986.4767750

Mokhtarian & Mackworth, 1992.

A Theory of Multiscale, Curvature-Based Shape Representation for Planar Curves.

DOI: https://doi.org/10.1109/34.149591

### 核心机制

对轮廓进行不同尺度的 Gaussian 平滑，观察曲率随尺度变化的情况。

小尺度保留局部细节。

大尺度保留整体形态。

形成多尺度曲率表示：

\[
C(s,\sigma)=\kappa_\sigma(s)
\]

其中：

- \(s\)：轮廓弧长位置。
- \(\sigma\)：平滑尺度。
- \(\kappa_\sigma\)：对应尺度下的曲率。

### 对本项目的价值

可能识别：

- 稳定的轮廓转折位置。
- 局部凸凹结构。
- 不同尺度下方向变化。
- 主要形态结构与细小轮廓扰动的区别。

可以研究不同尺度下 Card Axis 候选方向是否稳定。

### 限制

曲率尺度空间是形状表示方法，不直接输出 Card Axis。

需要另外定义如何从稳定曲率结构中提取方向。

**优先级：B**

---

## 6.3 Integral Invariants

**代表文献：**

Manay et al., 2006.

Integral Invariants for Shape Matching.

DOI: https://doi.org/10.1109/TPAMI.2006.208

Hong & Soatto, 2015.

Shape Matching Using Multiscale Integral Invariants.

DOI: https://doi.org/10.1109/TPAMI.2014.2342215

### 核心机制

传统曲率等微分几何量容易受局部噪声影响。

Integral Invariants 利用局部区域上的积分操作描述形状。

例如在轮廓周围使用不同半径的圆形邻域，计算局部区域与形状之间的积分关系。

### 对本项目的价值

可以在多个尺度下描述轮廓局部形状。

相比单个边界像素的方向，局部积分信息通常更稳定。

可以进一步研究不同局部结构对 Card Axis 的贡献。

### 限制

原论文主要研究形状匹配，而不是方向估计。

需要建立从局部不变量到轴向方向的明确映射。

**优先级：B**

---

# 7. 第五类：稳健几何与高阶统计量

## 7.1 Robust Principal Axes：LMS + Forward Search

**文献：**

Liu & Ramani, 2009.

Robust Principal Axes Determination for Point-Based Shapes Using Least Median of Squares.

DOI: https://doi.org/10.1016/j.cad.2008.10.012

### 核心机制

将 PCA 看成最小二乘方向拟合问题。

通过 Least Median of Squares 识别主要结构点，再利用 Forward Search 逐步增加有效样本。

与普通 PCA 不同，它可以降低异常点和次要结构对方向估计的影响。

### 对本项目的价值

可以研究不同局部轮廓对整体方向的贡献。

但 CA-1 已经测试过 Trimmed PCA，因此不能把它简单视为全新方向。

真正值得研究的是：

- 基于残差的迭代筛选。
- 主体结构自动识别。
- 两个区域的共同结构贡献。
- 稳健性与样本保留率之间的关系。

### 风险

如果算法把 ID4 或 ID5 整体识别为异常部分，就可能丢失我们需要的联合信息。

**优先级：C**

---

## 7.2 Higher-order Moment Orientation

**文献：**

Tzimiropoulos et al., 2009.

A Unifying Approach to Moment-Based Shape Orientation and Symmetry Classification.

DOI: https://doi.org/10.1109/TIP.2008.2007050

以及：

Hu, 1962.

Visual Pattern Recognition by Moment Invariants.

### 核心机制

二阶矩只能描述整体分布的主要方向。

三阶及更高阶矩能够进一步描述形状的不对称性和高阶分布特征。

部分复数矩组合具有明确的旋转变换关系，可用于恢复方向。

### 对本项目的价值

可能发现：

- ID4/ID5 整体形状的偏斜结构。
- 左右区域分布的不对称性。
- 仅靠二阶矩无法表达的方向特征。

### 限制

高阶矩容易受局部极端区域和离散采样影响。

必须研究数值稳定性及方向歧义。

**优先级：B**

---

# 8. 第六类：统计形状与群体结构

## 8.1 Statistical Shape Models

**代表文献：**

Cootes et al., 1995.

Active Shape Models—Their Training and Application.

DOI: https://doi.org/10.1006/cviu.1995.1004

Heimann & Meinzer, 2009.

Statistical Shape Models for 3D Medical Image Segmentation: A Review.

DOI: https://doi.org/10.1016/j.media.2009.05.004

### 核心机制

传统方法独立分析每一个病例。

Statistical Shape Model 利用整个病例群体的形状对应关系，建立统计形状空间。

典型流程：

1. 选择形状表示。
2. 建立不同病例间的对应关系。
3. Procrustes 对齐。
4. 构建群体平均形状。
5. 使用 PCA 或其他统计方法描述形态变化。
6. 建立形态参数与任务变量的关系。

### 对本项目的价值

可以研究：

医生 Card Axis 是否与某些跨病例稳定的形态变化模式相关。

例如：

- 整体心脏的偏斜。
- 两区域相对形状变化。
- 不同形态亚型。
- 整体结构的群体变化方向。

这可能突破单病例局部几何方法的局限。

### 风险

必须解决病例之间的形状对应问题。

不能简单把所有病例的 Mask 放在相同像素坐标上直接 PCA。

如果使用医生 Card Axis 训练映射，必须严格遵守训练、验证、测试隔离。

**优先级：B**

---

## 8.2 Procrustes Analysis

**代表文献：**

Goodall, 1991.

Procrustes Methods in the Statistical Analysis of Shape.

DOI: https://doi.org/10.1111/j.2517-6161.1991.tb01825.x

### 核心机制

将多个形状通过平移、旋转和缩放进行对齐，研究其剩余形态差异。

### 对本项目的价值

可以建立群体形态模板。

比较：

- 每个病例的联合心脏形状。
- 群体平均形状。
- 医生 Card Axis 相对群体形态的变化。
- 个体形态偏差与 Card 误差的关系。

但它依赖可靠的对应点或对应结构。

**优先级：B**

---

# 9. 第七类：谱几何与拓扑结构

## 9.1 Laplace-Beltrami Spectral Geometry

**文献：**

Reuter et al., 2009.

Laplace-Beltrami Eigenvalues and Topological Features of Eigenfunctions for Statistical Shape Analysis.

DOI: https://doi.org/10.1016/j.cad.2009.02.007

### 核心机制

通过 Laplace-Beltrami 算子的特征值和特征函数描述形状内部的几何结构。

相比 PCA，它不是只分析坐标方差，而是研究形状空间中的谱结构。

可以利用：

- 特征值。
- 特征函数。
- Nodal Domains。
- Morse-Smale Complex。
- Reeb Graph。

### 对本项目的价值

有机会研究复杂形状内部的全局和局部空间组织。

尤其可以探索是否存在某种稳定的几何特征函数，其梯度结构与医生 Card Axis 有关系。

### 重要限制

这类方法主要用于形状描述和比较，不天然产生 Card Axis。

此外，ID4、ID5 是两个不连通区域。若直接对它们分别构建 Laplacian，再取并集，算子将呈块对角结构，无法自动表达跨组件关系。

因此必须明确如何建模两个区域之间的关系。

**优先级：C**

---

## 9.2 Functional Maps

**文献：**

Ovsjanikov et al., 2012.

Functional Maps: A Flexible Representation of Maps Between Shapes.

DOI: https://doi.org/10.1145/2185520.2185526

### 核心机制

通过函数空间中的线性映射描述不同形状之间的对应关系。

不再直接求解大量点到点匹配，而是在谱基底上表达形状对应。

### 对本项目的价值

可以用于跨病例形状对应，以及 ID4/ID5 的联合形态比较。

但它需要建立合理的形状对应关系，且目前主要应用于曲面几何。

对当前二维二值 Mask 来说，实现成本较高。

**优先级：C**

---

## 9.3 Medial Axis、Shock Graph 与 Bone Graph

**代表文献：**

Blum, 1967/1973：Medial Axis Transform。

Siddiqi et al., 1999：Shock Graphs。

Bone Graphs: Medial Shape Parsing and Abstraction, 2011.

### 核心机制

Medial Axis 是形状内部最大内切圆的圆心轨迹。

Shock Graph 进一步利用骨架分支及其局部变化构造拓扑结构表示。

Bone Graph 则尝试获得更加稳定的形状部件表示。

### 对本项目的价值

可能从 ID4、ID5 各自内部恢复更丰富的结构信息，而不只计算一个主轴。

但必须明确：

Medial Axis 不是两个分离区域之间的 GVD。

对不连通的 ID4、ID5，普通联合 Mask 的 Medial Axis 会分别产生组件内部骨架，不会自动形成跨越 ID6 的中间轴。

另外，Medial Axis 对边界扰动可能比较敏感，需要进行稳定性控制。

**优先级：C**

---

# 10. 第八类：多尺度径向结构

## 10.1 Multiscale Area Projection Transform

**文献：**

Giachetti & Lovato, 2012.

Radial Symmetry Detection and Shape Characterization with the Multiscale Area Projection Transform.

DOI: https://doi.org/10.1111/j.1467-8659.2012.03172.x

### 核心机制

通过不同半径下的局部面积投影，判断空间位置是否具有径向对称性。

可以检测近似球形、圆柱形等结构。

### 对本项目的价值

可能用于分析两个心脏区域的局部径向结构，研究其中心位置和多尺度形态组织。

### 限制

原始方法主要针对三维网格表面，不是直接针对二维二值 Mask 的 Card Axis 估计。

不建议作为第一批实验。

**优先级：C**

---

# 11. 方法候选总表

| 编号 | 方法 | 主要数学机制 | 是否直接输出方向 | 优先级 |
|---|---|---|---|---|
| M01 | Broken-shape Fourier | 不连通轮廓统一表示 | 需方向解码 | A |
| M02 | Radon Regression | 多角度投影分布 | 是 | A |
| M03 | Reflection Symmetry | 反射轴检测与投票 | 是 | A |
| M04 | Tensor Voting | 局部方向结构投票 | 可构造 | A |
| M05 | Principal Curves | 非线性中心结构 | 可构造 | A |
| M06 | Shape Context | 全局相对位置描述 | 需回归 | A |
| M07 | Phase-preserving Fourier | 保留轮廓方向信息 | 可构造 | A |
| M08 | Tangent Histograms | 轮廓局部方向分布 | 是/多峰 | A |
| M09 | Curvature Scale Space | 多尺度曲率 | 需解码 | B |
| M10 | Hough Transform | 参数空间投票 | 是 | B |
| M11 | Integral Invariants | 多尺度局部形状积分 | 需解码 | B |
| M12 | Higher-order Moments | 高阶统计量 | 是/存在歧义 | B |
| M13 | Statistical Shape Model | 群体形态统计 | 需映射 | B |
| M14 | Procrustes | 形状对齐与群体统计 | 需映射 | B |
| M15 | Laplace-Beltrami | 谱几何 | 需解码 | C |
| M16 | Functional Maps | 谱空间形状对应 | 否 | C |
| M17 | Shock Graph | 骨架拓扑结构 | 需解码 | C |
| M18 | Multiscale Area Projection | 多尺度径向结构 | 需解码 | C |
| M19 | Robust LMS Axes | 稳健主方向估计 | 是 | C |

优先级含义：

- A：值得优先进行方法迁移和可行性实验。
- B：有潜在价值，但需要先解决方向定义或数据对应问题。
- C：理论上有意义，但当前实施成本或与现有研究的重复度较高。
