# Card Axis OBB 信息利用综述 v1

**日期：** 2026-12-05
**性质：** 文献精读与研究迁移分析；未训练、未推理、未使用 GPU，未修改 GT、Pred、Fold、Manifest、checkpoint 或历史实验。
**范围：** S²A-Net、RoI Transformer，以及两者所代表的“将 OBB 作为特征采样/坐标系条件”的机制。本文不外推为新的 OBB 修正器。
**目标：** 判断现有 Pred OBB 能否从“几何后处理输入”升级为“局部特征提取条件”，并明确其与项目已有 OBB、Skeleton-mid 和几何后处理路线的差别。

---

## 0. 执行摘要

两篇论文都针对同一个底层问题：轴对齐卷积特征与任意朝向目标之间存在错位。它们给出的不是新的角度回归公式，而是**让特征采样格点服从目标几何**：

1. **S²A-Net** 先用轻量 anchor refinement 得到旋转 anchor，再由 anchor 的 `(x,y,w,h,θ)` 直接、解析地计算规则 `3×3` 采样点偏移；`AlignConv` 的偏移在官方实现中由 `@torch.no_grad()` 的 `get_offset()` 计算，不是可学习 deformable offset。
2. **RoI Transformer** 先从水平 RoI 特征回归旋转 RoI（RRoI），再用 RRoI 定义旋转位置敏感 RoI Align；后续回归目标绑定 RRoI 局部坐标系，使特征和偏移都具有旋转等变性/不变性设计。

两者对 Card Axis 的共同启示是：**Pred OBB 不必只用于最终融合角度，而可以在推理时作为 ID4、ID5、ID6 局部特征的采样坐标系**。这条路线与历史“换一种 OBB 长轴估计器”不同：它不改变 Card 角的定义，也不直接输出另一个 OBB 方向，而是改变网络在哪些位置读取证据。潜在收益是减少 ID4/ID5 边缘、ID6 中间区域和超声纹理被轴对齐卷积混入相邻结构的问题；潜在风险是 OBB 一旦错误，会把采样误差系统性放大，而且当前分割模型并非为旋转采样训练。

**本轮判断：** 值得作为一个“OBB-conditioned feature readout”最小可行性研究，但不应立即替换 nnUNetv2 主干；优先级低于跨区域关联场/直线投票路线。它最适合作为**分割编码器的辅助读取分支**，而不是新的 Card 几何后处理。

---

## 1. S²A-Net：Align Deep Features for Oriented Object Detection

### 1.1 论文与代码信息

- **完整论文名称：** Align Deep Features for Oriented Object Detection
- **作者与年份：** Jiaming Han, Jian Ding, Jie Li, Gui-Song Xia, 2021
- **期刊/会议：** IEEE Transactions on Geoscience and Remote Sensing (TGRS)
- **DOI：** `10.1109/TGRS.2020.3048274`（论文 arXiv 页面与官方 README 指向 IEEE Xplore；本轮在线 Crossref 核验受网络限制，DOI 以论文/官方 README 为准）
- **原始论文：** https://arxiv.org/abs/2008.09397
- **官方代码：** https://github.com/csuhan/s2anet
- **代码依据：** 官方仓库 `master` 的 `mmdet/models/dense_heads/s2anet_head.py` 中 `AlignConv.get_offset()` 与 `forward()`；本轮核查的是缓存的主分支代码，仓库树 SHA 为 `e463c2bb17e161a6909e3d83410b49697dce770a`。只核对核心模块，不声明已完整复现训练/评价脚本。

### 1.2 要解决的几何问题

论文 §I 与 Fig. 1(a) 指出：即使 anchor 与目标 IoU 很高，轴对齐卷积仍在固定网格采样，长条、斜置目标的特征会混入背景或相邻目标，导致分类置信度与定位精度不一致。S²A-Net 的解决路径分两步：

- **FAM（Feature Alignment Module）**：Anchor Refinement Network 把水平 anchor 精化为旋转 anchor；
- **ODM（Oriented Detection Module）**：用主动旋转滤波编码方向，并输出方向敏感/方向不变特征。

关键不是“多加一个角度回归头”，而是**采样位置随 anchor 几何改变**。

### 1.3 AlignConv 的精确数学形式

论文 §III-B 先写标准卷积：

\[
Y(p)=\sum_{r\in\mathcal R} W(r)\,X(p+r),
\]

再写带偏移的 AlignConv：

\[
Y(p)=\sum_{r\in\mathcal R} W(r)\,X(p+r+o_p(r)).
\]

对位置 `p` 和 anchor `(x,w,h,θ)`，论文 Eq. (3) 定义 anchor 条件采样位置：

\[
L_p^r=\frac{1}{S}\left[x+(w,h)\cdot r\cdot R^\top(\theta)\right],
\quad
R(\theta)=\begin{pmatrix}\cos\theta & -\sin\theta\\ \sin\theta & \cos\theta\end{pmatrix}^\top .
\]

偏移场为：

\[
O_p=\{L_p^r-p-r\}_{r\in\mathcal R}.
\]

对 `3×3` 卷积，`r` 遍历 9 个规则格点，每个格点有 `(Δx,Δy)`，因此输出 18 维偏移。其含义是：**用 anchor 的长宽和朝向定义一个旋转矩形采样网格，把普通卷积的规则网格映射到该矩形内部**。这与 Deformable Conv 的“从数据学习任意偏移”不同；论文 Fig. 4 也把 AlignConv 与 DeformConv、GA-DeformConv 分开比较。

官方实现进一步确认了这一点：`AlignConv.get_offset()` 带 `@torch.no_grad()`，由 `x_ctr,y_ctr,w,h,a` 直接计算 `x_anchor,y_anchor` 和 offset；`forward()` 只把这些 offset 送入 `DeformConv`，没有额外的 offset 预测卷积。因此论文称之为 “Alignment Convolution”，实际是**几何规则驱动的 deformable convolution 采样**，而不是学习式 offset 分支。这个区别对迁移很重要：OBB 质量直接决定采样是否正确，网络不能自行“纠正” OBB。

### 1.4 训练监督、推理流程与消融

- **监督：** anchor refinement 用旋转框回归与分类监督；ODM 也用分类与旋转框回归监督。论文 Eq. (7)-(8) 给出旋转框回归目标和多任务损失。没有单独的“方向场”监督，方向信息通过 anchor/RoI 几何进入采样。
- **推理：** 单阶段全卷积前向；先由 FAM 产生 refined anchors 和对齐特征，再由 ODM 输出分类和旋转框，最后 top-k + NMS。官方实现中 `forward_single()` 先 `bbox_decode(fam_bbox_pred.detach(), ...)` 得到 `refine_anchor`，再 `align_conv(x, refine_anchor, stride)`；也就是说，采样条件来自当前前向的 anchor 预测，而不是外部 GT。
- **消融：** 论文 Table III/IV 显示：去掉 ARN、ACL、ARF 后为 68.26% mAP；FAM/ODM 各层数组合中 `(2,2)` 最好，为 74.12% mAP；RetinaNet 基线 68.05%。Table IV 还比较 GFLOPs 和参数量，说明 AlignConv 的额外开销很小。论文 §IV 还指出，AlignConv 优于 DeformConv/GA-DeformConv（后者约 71% mAP），作者将差异归因于显式几何对齐比隐式学习偏移更可靠。
- **失败/局限：** 论文主要报告检测 mAP，不是方向角误差；没有证明“采样对齐”能改善细长结构的方向估计。对 OBB 回归错误、极端长宽比和训练/推理几何分布差异，论文没有给出角度级误差分析。对齐依赖 anchor 预测质量，错误 anchor 会把错误采样位置固定下来。

### 1.5 对 Card Axis 的迁移分析

**可借鉴的核心机制：** 用现有 Pred OBB（或分割网络当前预测的 OBB）作为 ID4/ID5/ID6 局部特征读取的几何条件；在 OBB 局部坐标系中采样，而不是在图像轴对齐网格上采样。

**对应输入/输出：**

- 输入：原始超声图像或分割编码器特征图；ID4/ID5/ID6 的 Pred Mask 及 Pred OBB；
- 输出：用于 Card 方向预测的局部特征，或用于辅助分割/方向回归的特征；
- 不要求输出新的 OBB；最终仍由几何后处理或方向头给出 Card Axis。

**监督：** 现有正式 Card GT 可以提供病例级角度监督；ID4/ID5/ID6 的 `label_gold` 可提供分割监督。若只做“OBB 条件采样 + 角度头”，不需要新增端点标注。若要做像素级方向场，则需要额外的方向监督或由 Mask 几何构造伪监督，后者必须与医生 GT 区分。

**现有数据是否足够：** 足够做最小验证。E0 Pred Mask、原始图像、ID4/ID5/ID6 和 Fold 体系均存在；Pred OBB 可在推理时由 Pred Mask 计算，不需要 GT。训练阶段可对训练 Fold 使用正式 GT 监督；不能用测试病例 GT 选采样参数。

**训练/推理信息一致性：** 需要特别设计。训练时若用 GT Mask 的 OBB 作为采样条件，而推理时用 Pred OBB，会形成 condition shift；更合理的做法是训练和推理都用“当前分割输出/预测 OBB”，或在训练时对 OBB 加扰动，模拟推理误差。不能把 GT OBB 当作推理输入。

**可能解决的历史失败：** ID4/ID5 是分离区域，轴对齐卷积容易把两心之间的 ID6 或背景混入单个区域特征；ID6 中间区域又可能包含与 Card 轴相关的空间关系。OBB 条件采样可以让网络在“每个心脏区域的局部坐标系”中读取边缘和纹理，而不是依赖固定图像坐标。

**最可能的失败：** (1) Pred OBB 在碎片化/小目标病例上不稳定，采样框会放大 OBB 误差；(2) 现有 nnUNetv2 编码器没有旋转等变训练，直接插入 AlignConv 可能破坏预训练特征；(3) 心脏区域不是刚体，OBB 只描述外接矩形，无法表达 ID4/ID5 的相对关系；(4) 若只把 OBB 当采样框，最终角度仍来自同一个 OBB，可能与历史 OBB 高度相关，难以产生独立增益。

**最小可行性实验（只设计，不执行）：**

1. 固定 E0 五折 OOF 的 Fold 0 训练/验证划分；不碰外部测试。
2. 在现有分割编码器的某一层后加入一个轻量 AlignConv 读取分支，采样条件为当前 Pred Mask 的 ID4/ID5 OBB；输出一个病例级方向向量或供几何后处理使用的局部特征。
3. 对照：同一骨干、同一训练预算、无 AlignConv 的方向头；以及“轴对齐 RoI + 同样参数量”的对照，排除只是增加容量的影响。
4. 评价：Card MAE 为主，同时报告 Full Angle MAE、P95、Acc@5°、有效样本数和失败原因；必须报告与冻结 OBB 基线的配对差。
5. 预注册停止条件：若 Card MAE 相对无 AlignConv 对照没有显著改善，或改善仅出现在与 OBB 相关 >0.98 的病例，则停止。

### 1.6 与已有几何后处理的区别

历史 CA-1/CA-4/M04/M05 是“从 Mask 再算一个方向，再与 OBB 比较/融合”；S²A-Net 迁移是“用 OBB 决定网络在哪里采样特征”。前者改变**几何估计器**，后者改变**特征读取方式**。这与已有 OBB 后处理不重叠，但只有在新读取方式能提供 OBB 之外的证据时才有价值；若最终仍只回归 OBB 长轴，则只是更贵的 OBB 复现。

---

## 2. RoI Transformer：Learning RoI Transformer for Oriented Object Detection in Aerial Images

### 2.1 论文与代码信息

- **完整论文名称：** Learning RoI Transformer for Detecting Oriented Objects in Aerial Images
- **作者与年份：** Jian Ding, Nan Xue, Yang Long, Gui-Song Xia, Qikai Lu, 2019
- **期刊/会议：** IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR 2019)
- **DOI：** `10.1109/CVPR.2019.00078`（以论文/官方仓库引用信息为准；本轮 Crossref 在线核验受网络限制）
- **原始论文：** https://arxiv.org/abs/1812.00155
- **官方代码：** https://github.com/dingjiansw101/RoITransformer_DOTA
- **代码依据：** 官方仓库的旋转 RoI 提取器 `RboxSingleRoIExtractor`（本轮缓存的 `rbox_single_level.py`）；该仓库是基于 mmdetection 的官方实现。论文 §3.1–3.2 给出 RRoI Learner 与 RPS RoI Align 的公式。本轮只核对了旋转 RoI 提取器，不声明已完整核对 RRoI Learner 训练脚本。

### 2.2 机制：从水平 RoI 到旋转 RoI，再到旋转特征

RoI Transformer 不是“在水平 RoI 上再加一个角度回归”，而是显式地把水平 RoI 变换为旋转 RoI：

1. **RRoI Learner：** 对每个水平 RoI `(x,y,w,h)` 提取特征 `F_i`，用全连接层 `G(F_i;Θ)` 回归偏移 `(t_x,t_y,t_w,t_h,t_θ)`；论文 Eq. (1) 定义相对偏移：

\[
t_x^*=\frac{1}{w_r}\left[(x^*-x_r)\cos\theta_r+(y^*-y_r)\sin\theta_r\right],
\]

\[
t_y^*=\frac{1}{h_r}\left[(y^*-y_r)\cos\theta_r-(x^*-x_r)\sin\theta_r\right],
\]

\[
t_w^*=\log\frac{w^*}{w_r},\quad t_h^*=\log\frac{h^*}{h_r},\quad
t_\theta^*=\frac{1}{2\pi}\left[(\theta^*-\theta_r)\bmod 2\pi\right].
\]

这组公式的关键是：偏移在**RRoI 自己的旋转坐标系**中定义，而不是图像坐标系。匹配时用的是 HRoI 与 GT 的外接框；一旦匹配，就写入 RRoI 的监督。

2. **RPS-RoIAlign：** 给定 RRoI `(x_r,y_r,w_r,h_r,θ_r)`，把旋转 RoI 分成 `K×K` 个 bin，在每个 bin 内采样，再用旋转矩阵 `T_θ` 把采样点变换到图像坐标：

\[
\begin{pmatrix}x'\\y'\end{pmatrix}
=\begin{pmatrix}\cos\theta & -\sin\theta\\ \sin\theta & \cos\theta\end{pmatrix}
\begin{pmatrix}x-w_r/2\\y-h_r/2\end{pmatrix}
+\begin{pmatrix}x_r\\y_r\end{pmatrix}.
\]

论文 Eq. (3) 用双线性插值实现。其输出是旋转不变的特征表达：同一目标旋转后，RoI 特征仍按目标自身的长短轴排列。

3. **后续回归：** 论文 §3.3 明确让后续 offset 也绑定 RRoI 坐标系，避免图像坐标系下的角度抖动。官方实现中 RRoI 用 `(x,y,w,h,angle)`，并可通过上下文扩边（`w_enlarge=1.2, h_enlarge=1.4`）保留背景信息。

### 2.3 训练监督、推理流程与消融

- **监督：** RRoI Learner 用 HRoI 特征回归 RRoI，监督来自 GT OBB；RPS-RoIAlign 本身无参数；后续检测头用分类与旋转框回归监督。没有像素级方向场监督。
- **推理：** 先由 RPN 产生 HRoI，再由 RRoI Learner 回归 RRoI，随后旋转 RoI Align + 检测头；不需要 GT OBB。
- **消融：** 论文 Table 1 以 Light-Head R-CNN OBB 为基线 58.3 mAP；加 RoI Transformer 后 63.17；加 light RRoI learner 63.39；再加 context region enlarge 66.25；去掉 RRoI 上的 NMS 67.74。Table 4 比较 deformable PS RoI pooling 与 RoI Transformer：前者比基线高 5.6 点，后者再高 3.85 点；作者把差异归因于 RRoI 坐标系下的回归目标和更好的几何建模。Table 4 还给出训练/测试速度与参数量，说明 RoI Transformer 有额外匹配与旋转对齐成本，但不是数量级开销。
- **失败/局限：** 依赖 HRoI 与 GT 的匹配质量；长条目标对角度抖动敏感，OBB IoU 在轻微角度误差下会骤降（论文 Fig. 5）；RRoI Learner 仍是数据驱动回归，若 HRoI 特征不足，旋转 RoI 可能落在错误位置。论文的消融主要看检测 mAP，不是方向角 MAE。

### 2.4 与 S²A-Net 的明确机制差异

| 维度 | S²A-Net | RoI Transformer |
|---|---|---|
| 旋转几何来源 | Anchor Refinement Network 预测旋转 anchor | RRoI Learner 从 HRoI 特征回归 RRoI |
| 特征对齐方式 | 在密集特征图上用 anchor 几何直接算 `3×3` 采样偏移，`AlignConv` 偏移无学习 | 先得到 RRoI，再做旋转位置敏感 RoI Align，采样网格由 RRoI 定义 |
| 是否两阶段 | 单阶段全卷积 | 两阶段式：HRoI → RRoI → 旋转 RoI 特征 |
| 监督重点 | 旋转 anchor 回归 + ODM 分类/回归 | RRoI 回归 + 后续旋转框分类/回归 |
| 计算特征 | 密集、轻量、可嵌入单阶段检测器 | RoI-wise、需要 HRoI 与匹配，计算更重 |
| 对 Card 的启示 | 适合把 Pred OBB 作为密集特征采样条件 | 适合为 ID4/ID5/ID6 建立局部旋转坐标系并读取 RoI 特征 |

两者不是同一种方法：S²A-Net 是“几何驱动的密集卷积采样”，RoI Transformer 是“学习旋转 RoI + RoI-wise 对齐”。迁移时不能把二者都简称为“OBB 对齐”。

### 2.5 对 Card Axis 的迁移分析

**可借鉴的核心机制：** 为每个心脏区域建立局部旋转坐标系，使“沿心脏长轴/短轴”的特征具有一致含义；ID4 与 ID5 可以各自用自己的 Pred OBB 作为局部坐标系，ID6 可以用其整体胸腔 OBB 或质心-胸椎方向作为参考坐标系。

**输入/输出：** 输入为原始图像/编码器特征、ID4/ID5/ID6 Pred Mask 和 Pred OBB；输出为局部旋转 RoI 特征或病例级 Card 方向。最终角度仍由正式几何规则或方向头给出。

**监督：** 现有 Card GT 可直接监督病例级角度；ID4/ID5/ID6 的 GT Mask 可监督分割/区域特征。若只用 RRoI 做特征读取，不需要新增端点标注；若要从局部坐标系回归角度，则角度监督来自正式 Card GT。

**数据是否足够：** 足够做单折可行性验证；但 RoI Transformer 需要 HRoI 和 RRoI 匹配，当前任务没有检测框标注。可以把 ID4/ID5 的最大连通域外接矩形作为 HRoI，把 Pred OBB 作为 RRoI 的初始化/监督，不需要新标注；但这会把问题变成“已知区域内的特征读取”，而不是通用检测。

**训练/推理一致性：** 训练时可用 GT Mask 的 OBB 作为 RRoI 监督，但推理时必须用 Pred OBB；应让训练阶段的 RRoI 输入也来自 Pred Mask 或对 GT OBB 加扰动，以避免 condition shift。不能把 GT Card 端点或 GT OBB 直接作为推理条件。

**可能解决的失败：** ID4/ID5 边缘被轴对齐卷积混入相邻结构；ID6 中间区域的方向关系在图像坐标系中被旋转混淆；Skeleton-mid 在骨架断裂时方向不稳定。局部旋转坐标可以把“沿室间隔/心肌长轴”的证据组织成固定轴向的特征。

**最可能失败：** 心脏区域并非刚体，单个 OBB 无法描述弯曲心肌；RRoI 回归会复制 OBB 误差；RoI 化会丢失 ID4 与 ID5 之间的全局空间关系；若只读取每个区域自己的 RoI，可能再次得到“逐区域 OBB 加权”，与历史 OBB 基线高度相关。

**最小可行性实验（只设计，不执行）：**

1. 在 Fold 0 上冻结现有分割预测，构造 ID4、ID5、ID6 的 Pred OBB；训练一个轻量旋转 RoI 特征读取器，输出病例级 Card 方向。
2. 对照 A：同样的 RoI 特征但用轴对齐 RoI；对照 B：直接 OBB 长轴融合；对照 C：同样参数量但不使用 OBB 条件。
3. 预注册评价：Card MAE 为主；报告与 OBB 基线的配对差、方向相关、Full Angle MAE、P95、Acc@5°；外部/前瞻不参与选参。
4. 关键诊断：比较新方向与 OBB 的双角相关；若 >0.98，判为 OBB 近似改写，不进入下一阶段。
5. 计算成本：旋转 RoI Align 可在 CPU/单卡小批量完成；若需要重训分割编码器，成本显著上升，应先做冻结特征的只读探针。

---

## 3. 两篇论文对“OBB 信息利用”的共同结论

1. **OBB 可以作为条件信息，而不是只能作为最终几何量。** 两篇论文都把 OBB/旋转框作为特征采样坐标系；这与项目历史“用 OBB 算角度”不同。
2. **采样条件必须在推理时可得。** 当前项目有 Pred Mask，因此可以由 Pred Mask 计算 Pred OBB；不需要 GT。训练时若用 GT OBB，必须做扰动或改用 Pred OBB，以避免信息泄漏。
3. **OBB 质量是上限。** 两篇论文都没有让网络从错误 OBB 中恢复正确几何；S²A-Net 的 offset 是解析的，RoI Transformer 的 RRoI 也是回归的。因此迁移后仍会继承 Pred OBB 的失败模式。
4. **最适合的方向是局部特征读取，不是新的 Card 融合器。** 若只是把 OBB 长轴再线性组合，仍属于历史 OBB 邻域；只有让 OBB 改变“读取哪些像素/特征”，才可能提供新信息。
5. **需要与 Skeleton-mid 区分。** Skeleton-mid 是在 ID6 走廊内找中段骨架，仍属于几何后处理；OBB 条件采样是在网络内部改变特征读取，二者可以组合，但不能互相替代。

---

## 4. 与历史实验的去重

| 历史路线 | 与 S²A/RoI Transformer 的关系 | 是否实质重叠 |
|---|---|---|
| CA-1 几何估计器替换（OBB/PCA/Ellipse） | 仍是从同一 Mask 算全局方向 | 不重叠；新路线改变特征读取，不换全局估计器 |
| CA-4 Union OBB / 整体形态 | 把 ID4/ID5 合并成一个形状 | 部分重叠于“用 OBB 描述整体”，但新路线可用分区 OBB 条件采样，不要求合并 |
| M04 多组件边界方向 | 用边界二阶矩构造方向 | 不重叠；M04 是几何统计量，新路线是网络采样 |
| Skeleton-mid | 在 ID6 走廊内提取骨架并做中段拟合 | 不重叠但可能互补；Skeleton-mid 依赖走廊几何，新路线依赖 OBB 采样 |
| 现有 OBB 后处理 | 用 Pred OBB 长轴加权得到 Card | 新路线若最终只回归 OBB 长轴则重叠；必须让采样特征参与方向预测，而不是只复算 OBB |

**需要明确的边界：** 如果最小实验最终只是“用 OBB 做 RoIAlign，再对 RoI 特征做 PCA/回归得到同一条 OBB 长轴”，它没有引入新信息，只是实现形式变化。只有证明新特征能利用 OBB 之外的像素证据（例如 ID4/ID5 边缘、ID6 中间区域、原始超声纹理），才构成新机制。

---

## 5. 结论与优先级

**S²A-Net** 提供的可迁移机制是：用解析的 OBB 几何定义规则采样格点，让卷积在目标局部坐标系内读取特征。它适合做轻量、单阶段、密集特征的 OBB 条件读取。

**RoI Transformer** 提供的可迁移机制是：先学习/给定旋转 RoI，再用旋转位置敏感 RoI Align 提取旋转不变特征，并让后续回归绑定局部坐标系。它适合做区域级、RoI-wise 的局部特征表达。

对 Card Axis，二者都不是“新的 OBB 修正方法”，而是“用 OBB 改变特征读取”的方法。建议将其排在跨区域关联场/直线投票之后，作为第三条研究机会的备选；若实施，应先做冻结分割特征的只读探针，不重训 nnUNetv2，不碰外部测试。

**本轮不启动任何实验。**

---

## 6. 引用与核验说明

1. Han J., Ding J., Li J., Xia G.-S. *Align Deep Features for Oriented Object Detection.* IEEE TGRS, 2021. DOI: `10.1109/TGRS.2020.3048274`. arXiv: https://arxiv.org/abs/2008.09397. 官方代码: https://github.com/csuhan/s2anet.
2. Ding J., Xue N., Long Y., Xia G.-S., Lu Q. *Learning RoI Transformer for Detecting Oriented Objects in Aerial Images.* CVPR 2019. DOI: `10.1109/CVPR.2019.00078`. arXiv: https://arxiv.org/abs/1812.00155. 官方代码: https://github.com/dingjiansw101/RoITransformer_DOTA.
3. 项目内部依据：`docs/project/02_GT_PROTOCOL.md`、`docs/original_specs/CARDIAC_AXIS_METHOD_HISTORY.md`、`reports/card_axis_geometry_v1.md`、`reports/card_axis_historical_method_audit_v1.md`、`reports/card_axis_dual_geometry_mechanism_audit_v1.md`。

**核验限制：** 本轮通过本地缓存的论文 PDF、官方仓库 README 和核心源码核对机制；由于运行环境网络受限，Crossref/部分在线页面未能实时访问。DOI 与官方代码链接均来自论文首页/官方 README，未把第三方复现称为官方实现。数据合同 `cardiac_axis_data_contract_v1.yaml` 在仓库根目录缺失，本报告未臆造其内容。
