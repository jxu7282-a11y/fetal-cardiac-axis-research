# HET-Merged Phase 6：历史图像辅助几何研究审计与下一阶段路线 v1

**日期：** 2026-12-17
**性质：** CPU 只读历史审计 + 数学/源码核实 + 少量 `/tmp/p6` 只读诊断 + 针对性文献整理。**未训练、未推理、未用 GPU；未修改 GT、预测、Fold、checkpoint、历史报告、正式后处理代码；未执行任何 Git 写操作。**
**唯一新增文件：** 本报告。临时脚本与中间表在 `/tmp/p6/`，已清理。
**当前正式基线不变：** `HET-Merged Pred → M3-H2（Reference）→ Fixed Skeleton-mid（Card）→ Full Angle`。

---

## 0. 一句话结论

历史上**真正把原始超声图像用于几何估计的正式研究只有两项**：Phase C1（灰度结构张量，2026-12-05，已终止）与 Phase 17 M06-C（动态尺度 Hessian 脊线，2026-12-04，信号不足不输出）。**两者都在 E0 预测 Mask 上完成且均为负结果；Reference 分支从未做过任何图像辅助研究；HET-Merged 预测上从未做过图像辅助研究。** 但本轮在 `/tmp/p6` 复核表明：M3-H2 已修复全部 5 例 ID6 最大分量劫持，图像灰度对这批病例**无区分度**（corr 0.033）；M3 后剩余 Reference 大误差（8 例 >10°）并非分量结构问题，而是 ID1 区域定位偏移——而图像灰度/梯度在 ID1 内的加权位移与真实偏移方向的余弦中位仅 0.09（≈随机）。**结论：目前没有证据支持新的图像辅助 Card 或 Reference 方法；建议暂缓，不强行构造候选。** 若未来恢复该方向，唯一有独立论证价值的备选是“ID1 局部高强度回声界面的有符号边界归因”，且必须先证明图像对当前误差有可测量的信息量。

---

## 1. 分类口径（五类）

| 类型 | 定义 | 本项目实例 |
|---|---|---|
| A | 仅预测 Mask 几何 | OBB/PCA/椭圆、GVD、Tensor Voting、Fourier c2、λ-MST、OLG、A1、Skeleton-mid、Skeleton+OBB、EDT²-PCA、走廊 PCA、C1 Axial-KDE、C2 Width Minima、Hessian Ridge(GT) 等（Phase 1–5 全部 Card 候选与 M3-H2 等 Reference 候选） |
| B | 图像灰度/梯度/边缘辅助几何 | **Phase C1**（`card_axis_image_information_feasibility_v1.md`）、**Phase 17 M06-C**（`card_axis_M06_cross_domain_methods_v1.md` §4） |
| C | 图像+Mask 联合提取结构 | 无独立实例（C1 的 H/B/G ROI 由 Mask 定义、图像只提供方向场，归 B；不构成联合结构提取） |
| D | CNN Encoder/Decoder 特征辅助测量 | DRAF Fold0（`card_axis_dual_region_axial_fusion_fold0_pilot_v1.md`）、特征适配×区域聚合 2×2 Fold0（`card_axis_feature_adaptation_regional_aggregation_fold0_v1.md` 及 multiseed 版）、五折受控 `card_axis_regional_fusion_controlled_5fold_v1.md` |
| E | 图像仅用于分割训练 | E0/E1/E2/E3/JT/HET 全系列（含 ID1 Centroid Loss、Side Loss 系列） |

**判定要点：** D 类用的是**模型内部特征**（`model.decoder.stages[3]`，256ch，1/8 分辨率），不是原始超声像素；E 类图像在训练阶段使用，不是推理时后处理。**因此不能把 D/E 混记为“图像辅助几何”已完成。**

---

## 2. 历史实验逐项审计（只保留实际存在记录者）

### 2.1 Phase C1：灰度结构张量作为 Card 方向源 / OBB·Skeleton 修正器（DONE，已终止）

| 项 | 记录 |
|---|---|
| 报告 | `reports/card_axis_image_information_feasibility_v1.md`（2026-12-05） |
| 脚本 | `scripts/35_image_information_feasibility.py`（ROI 常量 `MIN_ROI_PIXELS=200`、`CORRIDOR_RADIUS=18.78`、`COHERENCE_MIN`） |
| 数据 | **E0 五折 OOF，回顾性 621 例**；未用中孕 442、前瞻 411；未用 `axis_img` / TAR 端点 |
| 输入 | `manifest_local_v1.csv:img_path` 原始三通道 PNG → 灰度；ROI 来自 E0 Pred Mask：H=ID4∪ID5 内部，B=H 外 3px 边界带，G=ID6∧D4≤18.78∧D5≤18.78 走廊 |
| 数学机制 | 结构张量 `J=G_gσ*∇I ∇I^T`（Sobel 梯度，平滑 σ=2/4），主特征向量为方向，`coherence=(λ1−λ2)/(λ1+λ2)`，`coherence≥0.40` 门控，核宽 σ=4 高斯投票 |
| 结果（621 例 Full MAE） | OBB 3.639；Skeleton-mid 3.015；C1H 14.977（Card 21.270）；C1B 31.06；C1G 34.91；C1 pooled 19.67；C2(OBB 修正) 3.873，相对 OBB **+0.234 [0.143,0.322]**；C3(Skeleton 修正) 3.176，相对 Skeleton **+0.161 [0.085,0.237]** |
| 触发子集 | C2 触发 459 例中 280 例变差；C3 触发 295 例中 180 例变差；C3−B1 触发子集 +0.339 [+0.186,+0.489] |
| 分折 | C3−B1：F0 +0.121，F1–F4 +0.154/+0.294/+0.107/+0.130（方向一致全负） |
| 状态 | **DONE → NO-GO**，D-048 已归档；不进入 C2 模型开发 |

### 2.2 Phase 17 M06-C：Dynamic-scale Ridge（DONE 信号审计，信号不足不输出方向）

| 项 | 记录 |
|---|---|
| 报告 | `reports/card_axis_M06_cross_domain_methods_v1.md` §4；`local/phase17/card_axis_cross_domain_methods/metadata.json`（m06c） |
| 数据 | Fold 0，125 例（E0 预测） |
| 输入 | 原始灰度超声；两心外 12px 组织带；Hessian 脊线（σ=1/2/4px） |
| 预注册门控 | 带内脊线强度 > 全图低分位，且 **coherence ≥ 0.30** |
| 结果 | 可用比例 29.6%/19.2%/12.0%；coherence 中位 0.244/0.213/0.188，Q10 0.152/0.106/0.074；三档均未过门控 → **不输出方向，无 MAE** |
| 状态 | **DONE（信号审计）→ 不成立**；明确注明“未做 Pred Mask 补充验证” |

### 2.3 Phase 17 M06-A / M06-B（同报告）

- **M06-A Tensor Voting**：纯 GT Mask（1474 例），与 OBB 相关 **0.997**，MAE **3.722 vs OBB 2.993（+0.729）** —— 属 A 类，不采信为独立图像/几何机制。
- **M06-B AOF + Scale Axis Transform**：二维 AOF 候选集不连通、无 medial chain，**无有效方向估计器**（两个版本 invalid 归档）。
- **SCF（Stochastic Completion Fields）**：自动端点定义不可辩护，**未实施**（仅审计）。

### 2.4 D 类（模型内部特征，非原始图像）

| 报告 | 状态 | 核心结果 | 结论 |
|---|---|---|---|
| `card_axis_dual_region_axial_fusion_fold0_pilot_v1.md` | DONE Fold0（GPU，125 例，100ep） | 单区域头 B/C 与等权 D 均差于全局基线 A 9.31°；E 最优仍 11.39°，远差于 OBB 3.25°/Skeleton 2.45° | NO-GO |
| `card_axis_feature_adaptation_regional_aggregation_fold0_v1.md` | DONE Fold0（A/B/C/D 2×2） | C−A −7.34°；D−C −0.68°（CI 跨 0）；D 仍比 OBB +1.00°、比 Skeleton-mid +1.80° | 暂不进入五折 |
| `card_axis_feature_adaptation_regional_aggregation_multiseed_fold0_v1.md` | DONE 多种子复现 | 修正交互解释（见原文） | 不改变相对几何基线落后 |
| `card_axis_regional_fusion_controlled_5fold_v1.md` | DONE 五折受控 | pooled Card MAE **C 4.787 / D 5.680 / E 5.745**，均差于几何基线 2.65 | NO-GO（缩放特征≠原始图像） |

### 2.5 仅调研 / 设想 / 未运行

| 记录 | 状态 |
|---|---|
| `card_axis_latent_septum_inference_literature_review_v1.md`（S1 潜在室间隔方向推断） | **LITERATURE**；D-041 明确未训练、未推理 |
| `card_axis_id9_geometry_stability_v1.md`（R0-2） | DONE 但**仅 GT Mask**（中孕 ID9 几何稳定性），未用图像 |
| `card_axis_latent_corridor_feasibility_v1.md`（R0-1） | DONE，**mask-only，阴性**（D-047 终止） |
| `same_ga_cardiac_inpainting_prototype_v1.md` / `cross_gestational_inpainting_feasibility_v1.md` | 图像合成/训练增强，非测量后处理；CONDITIONAL NO-GO 或仅训练可行性 |
| `card_axis_keypoint_free_line_parameter_voting_feasibility_v1.md` | 纯 Mask 可行性与设计，未实现 |
| `scripts/46_measurement_refinement_probe.py`、`47_measurement_aware_mask_feasibility.py`、`38_card_axis_orientation_lifted_geodesic.py` 等 | 仅读 Mask（`cv2.imread(pred_path)`），不读原图 |

### 2.6 Phase 1–5 已终结的无图像方法（去重清单）

- **Card**：OBB、PCA、椭圆拟合、GVD、Radon argmax、Tensor Voting、Fourier c2、边界二阶矩、高阶弦、BFA-0、λ-MST、OLG、A1、Adaptive Radius、Fixed/Multi-scale Skeleton、C1 Axial-KDE、C2 Width Minima、Huber TLS、C-A、C-CC、C-MB、Hessian Ridge、走廊 PCA、EDT²-PCA、Feret、Skeleton⊕OBB、ID6 胸腔轴 —— 全部 NO-GO/对照。
- **Reference**：M3-H2、最大连通域系列（F/C2/C2S）、N1、R-core、R-dw、R-soft、R-GM、ID1 Centroid/Soft-Centroid、Fold-wise 常量位移补偿、联合像素 TLS、骨架质心连线 —— 全部 NO-GO。
- **Phase 5 边界**：Card oracle 选择 headroom 0.556°，但交叉拟合选择器 AUC=0.512（不可学习），集中于 18.7%（116/621）；结论“估计器空间（纯 Mask）已系统性穷尽”。
- **Phase 4 决定性事实**：GT Mask 上 External Full MAE 3.7109，**高于** AI C 组 3.2035，也高于 High 医生 2.8983；Internal GT-Mask 2.8046 < AI 3.1008。**瓶颈在测量定义本身，不在后处理或分割。**

---

## 3. 本轮 `/tmp/p6` 只读核实（用已有冻结预测，不是新算法）

### 3.1 M3-H2 已修复全部 5 例 ID6 最大分量劫持

直接调用冻结 `scripts/51_het_m3_multiscale_joint_eval.py::evaluate_job`，五例均为 `m3_changed=True`：

| UID | A_ref_error（M3 前） | C_ref_error（M3 后） | A_full | m3_changed |
|---|---:|---:|---:|---|
| case_fb089297ad | 7.83 | **0.76** | 9.84 | 1 |
| case_9e9b82732f | 45.51 | **1.81** | 49.79 | 1 |
| case_3fbee8f425 | 39.13 | **4.49** | 33.97 | 1 |
| case_bda51e42d7 | 40.16 | **3.82** | 40.85 | 1 |
| case_140455af21 | 58.70 | **2.33** | 5.25 | 1 |

**这条失败机制在 C 组已不复存在**；不能再以“ID6 分量劫持”为由提出图像/选岛候选。

### 3.2 图像灰度对这 5 例无区分度（Multicenter 442 例）

最大 ID6 分量内图像灰度统计与“是否这 5 例”的相关：

| 特征 | corr | 5 例中位 | 其余中位 |
|---|---:|---:|---:|
| 灰度均值 | **+0.033** | 118.0 | 88.5 |
| 灰度 std | +0.002 | 38.9 | 34.6 |
| 最大分量/GT 面积比 | +0.839 | 2.16 | 1.01 |

逐例看仅 2/5 落在暗区（case_fb089297ad 均值 37.6，case_140455af21 29.3），另 3 例反而更亮（119/162/118）。**不能靠“暗组织”规则识别 ID6 误选分量。**

### 3.3 M3 后剩余 Reference 大误差的真实形态（Top-25）

| 现象 | 数据 |
|---|---|
| M3 改善 >2° 的病例 | **7/25**（即 5 例多中心劫持 + 2 例结构修正，全部在 M3 后落回 ≤4.5°） |
| M3 后仍 >10° | **8/25**（回顾性 1 例 85.55°，前瞻 1 例 11.88°，多中心 6 例 11.66/11.16/10.83/9.77…） |
| M3 后仍 >5° | 19/25 |
| 最大残差病例 `CASE-6685c50dda` | M3 不改变（A=C=85.55）；ID1 面积 Pred 5175 vs GT 1505（**3.44×**），ID6 54346 vs 25997（2.09×）；`id1nc=5`（ID1 碎裂），dice_id1=0.000 |
| 其余高误差病例 | ID1 面积比多为 0.79–1.37（多数正常），即**误差来自质心定位而非面积膨胀**；`id1nc` 多为 1（单一分量） |
| 图像灰度 | 不能区分（GT ID1 灰度中位 90–135，预测 ID1 灰度中位 58–132，无单向关系） |

### 3.4 图像对 ID1 剩余偏移方向的独立信息量（训练折 620 例，只读诊断）

在预测 ID1 区域内计算两种图像加权质心：灰度加权、梯度幅值加权（Gaussian σ=2 + Sobel）。与“GT ID1 质心 − 预测 ID1 质心”真实偏移向量 `d` 比较：

| 指标 | 数值 |
|---|---|
| ID1 质心偏移中位 | 3.44 px |
| 灰度加权质心偏移中位 | 2.01 px；与真实偏移 cos 中位 **0.044**（均值 0.022） |
| 梯度加权质心偏移中位 | 3.37 px；与真实偏移 cos 中位 **0.094**（均值 0.039） |
| 偏移 >10px 的 81 例 | cos_g 中位 0.049；cos_i 中位 **−0.392**（反而反向） |
| 偏移 ≤3px 的 270 例 | cos_g 中位 0.093；cos_i 中位 0.077 |
| 图像加权移向 GT 的比例 | grad 53.2%；intensity 51.9%（≈随机） |
| corr(偏移量, ID1 Dice) | −0.925（偏移随 Dice 下降而增大，已知事实） |
| corr(偏移量, 梯度偏移量) | 0.015；corr(偏移量, 灰度偏移量) 0.100 |

**判断：** 在当前预测 ID1 内部，图像灰度/梯度相对预测质心的偏移方向与真实定位误差**无正向对齐**；对大偏移病例（>10px）灰度甚至轻微反向。**图像加权质心不能作为 ID1 偏移的独立校正信号。**

---

## 4. 历史去重与剩余空间判断

| 方向 | 历史状态 | 是否仍有未覆盖空间 |
|---|---|---|
| 灰度结构张量 → Card 方向 / 修正 OBB·Skeleton | Phase C1 DONE → NO-GO（D-048） | 否 |
| 多尺度 Hessian 脊线 → Card 方向 | M06-C DONE，信号不足 | 否 |
| Tensor Voting / AOF / SCF | M06-A/B/SCF DONE/不成立/未实施 | 否 |
| CNN 内部特征（decoder）→ Card | DRAF + 五折 DONE，均差于几何基线 | 否（D≈5.68 vs 2.65） |
| 图像用于分割训练 | E0/E1/E2/E3/JT/HET 系列（E） | 属于训练研究，不是后处理；本轮不做 |
| 图像辅助 **Reference 定位** | **从未研究**（C1 ROI 仅 ID4/ID5/ID6，不含 ID1） | 理论空白，但 §3.4 未发现可利用信号 |
| HET-Merged 预测上的图像辅助（任何分支） | **从未研究**（C1/M06-C 均用 E0） | 记录为空白，但 E0 上已负，且 C 组基线已换 |
| 图像识别 ID6 误选分量 | 隐含于 C1 G ROI，但 M3 已修复 5/5 | 否（机制已消失） |
| 图像与 Skeleton 方向互补 | C1 C3 直接检验过（+0.161 显著变差） | 否 |
| 图像与 OBB 方向互补 | C1 C2 直接检验过（+0.234 显著变差） | 否 |

**明确不再重复：** C1 任何 ROI/coherence 变体；M06-C 任何 σ/高斯核/增益变体；M06-A Tensor Voting；M06-B AOF；SCF；DRAF/decoder 特征；E 类训练数据增强/修补。

---

## 5. 针对性文献（6–10 篇，沿用历史已核实 DOI；本轮无网络，未做联网复核）

| # | 文献 | DOI | 数学机制 | 与本项目关系 | 迁移限制 |
|---|---|---|---|---|---|
| 1 | Bigün & Granlund, *Multidimensional orientation estimation for texture analysis and optical flow*, IEEE TPAMI 1991 | `10.1109/34.85668` | 结构张量本征分解 + coherence | Phase C1 的方法论来源 | 要求局部单一方向；本数据多界面叠加 → 低 coherence |
| 2 | Aylward & Bullitt, *Initialization, noise, singularities, and scale in height ridge traversal*, IEEE TMI 2002 | `10.1109/42.993136` | 尺度空间高度脊线 | M06-C 的理论来源；解释尺度敏感性 | 需单一显著宽度峰，胎儿组织带不满足 |
| 3 | Frangi et al., *Multiscale vessel enhancement filtering*, MICCAI 1998 | `10.1007/BFb0056195` | Hessian 本征值 + 多尺度响应 | 解释 σ 扫描下可用率下降 30%→12% | 血管管状假设不适用于双心室带状界面 |
| 4 | Lee, Kashyap & Chu, *Building Skeleton Models via 3-D Medial Surface/Axis Thinning*, GMIP 1994 | `10.1006/gmip.1994.1043` | Medial axis / 骨架 | Fixed Skeleton-mid 的理论基础 | 仅几何，不含图像 |
| 5 | Siddiqi & Pizer, *Medial Representations*, Springer 2008 | `10.1007/978-1-4020-8658-8` | 中轴 + 径向函数 | 宽度是局部属性，不能作长程方向判据 | 同上 |
| 6 | Shozu et al., *Automatic evaluation of the cardiothoracic area ratio and cardiac axis in fetal ultrasound using deep learning*, UOG 2021 | `10.1002/uog.24300` | 分割 + 几何（胸椎/胸腔） | 本领域最接近的 Card 几何测量 | 中孕、正常病例、测试仅 50 张；CA MAE 10.1°；非本文后处理路线 |
| 7 | Liang et al., *Automatic segmentation of 15 critical anatomical labels and measurements of cardiac axis and cardiothoracic ratio in fetal four chambers using nnU-NetV2*, BMC Med Inform Decis Mak 2024 | `10.1186/s12911-024-02527-x` | 分割 + 自动测量 | 证明“分割+几何”同域可行，但未做早孕/外部验证 | 不含后处理或图像融合；D 类 |
| 8 | Heimann & Meinzer, *Statistical shape models for 3D medical image segmentation: a review*, MedIA 2009 | `10.1016/j.media.2009.07.004` | 统计形状模型 | 图像+Mask 联合定位的经典框架 | 需大量配对 GT 且形变可预测；本项目残差为单例偏移 |
| 9 | Cootes et al., *Active Shape Models—Their Training and Application*, CVIU 1995 | `10.1006/cviu.1995.1004` | 点分布模型 + 局部灰度搜索 | 解释为何需要可泛化的形状先验 | 需可辨识轮廓点；超声界面不闭合 |
| 10 | Mardia & Jupp, *Directional Statistics*, Wiley 2000 | `10.1002/9780470316979` | 180° 轴向统计 | 统一误差/平均口径 | 方法学参考 |

> 说明：以上 DOI 均来自历史报告已核实记录，本轮无网络，未做联网 DOI 复查；若后续进入正式引用需再次确认。

---

## 6. 尚未覆盖的真实空白与候选筛选（最多 3 个）

经过上述去重，能列出“历史上确实没做过”的方向只有以下三个，但**均未达到 GO 门槛**：

### 候选 1：ID1 局部回声界面的有符号边界归因（Reference）—— NO-GO（本轮不实现）

1. 过去是否做过：**否**（Reference 分支从未用过图像）。
2. 与历史区别：C1 用结构张量在 ID4/ID5/ID6 内部直接给 Card 方向；本候选只把图像梯度当作预测 ID1 边界的“向外/向内”证据，修改的是区域质心，不是 Card 方向。
3. 图像信息：原始灰度在预测 ID1 边界 2–4px 邻域的梯度方向与符号（高回声壁→低回声腔）。
4. 独立信息：预测 Mask 的边界只给位置，不给“该边界是否为真实界面”的置信度；图像可给。
5. 数学机制：沿边界法向采样灰度剖面，构造有符号位移场 δ(p)，以 δ 加权修正质心：`c_new = c_pred + Σ w(p) δ(p) n(p) / Σ w(p)`。
6. 可能改善：ID1 质心偏移 >10px 的 8 例 Reference 残差。
7. 与 M3-H2 互补：M3 修的是 ID6 分量；本候选只动 ID1 边界，机制不重叠。
8. 参数：σ blur、采样带宽度（2–4px）、权重函数；至少 2–3 个尺度参数，非严格无量纲。
9. 最小 Pilot：Fold 0 125 例，比较 Reference MAE（配对 CI），要求改善 >0.05° 且不损正常病例。
10. 风险：**本轮 §3.4 已显示图像加权方向与真实偏移 cos 仅 0.09**——该机制成立的前提（图像在预测 ID1 内提供定位信息）尚未被证实。

**判定：NO-GO（先决条件不满足）。** 不在没有任何独立信息量证据的情况下实现。

### 候选 2：图像梯度边界一致性作为 ID1/ID6 区域质量的连续门控（Reference+Card 联合）—— NO-GO

1. 过去是否做过：**否**（C1 未做“图像-边界一致性”指标）。
2. 图像信息：预测 Mask 边界与图像梯度幅值的对齐度（沿边界积分 `|∇I·n|`）。
3. 数学机制：`Q = Σ_{∂M} |∇I·n| / Σ_{∂M} g_max` 作为 0–1 连续质量分；低 Q 病例启用更保守估计（如几何中位数）。
4. 参数：容忍带宽（px）一个；但 §3.4 的图像-方向相关性≈0，**门控本身无判别力**（同 Phase 5 AUC=0.512 的教训）。
5. 判定：**NO-GO**（同“不可学习选择器”已知结论）。

### 候选 3：无候选 —— 明确建议暂缓（推荐）

- 理由：唯一两个真正用图的正式研究（C1、M06-C）均负；Reference 分支图像方向信息量经本轮核实≈随机；ID6 分量机制已被 M3 修复；A 类纯 Mask 估计器空间已在 Phase 5 被判定穷尽；Phase 4 已证明瓶颈在测量定义而非后处理。
- **本轮没有达到数学审计+C1/M06-C 级前置证据门槛的新候选。** 不强行凑数。

---

## 7. 最终路线判决

| 路线 | 状态 | 依据 |
|---|---|---|
| 图像灰度/结构张量 → Card 方向 | **NO-GO（已终结）** | C1 D-048：C1H 21.27°，C2 +0.234，C3 +0.161 |
| 多尺度 Hessian 脊线 → Card 方向 | **NO-GO（已终结）** | M06-C：可用率 12–30%，coherence <0.30 |
| Tensor Voting / AOF / SCF | **NO-GO / 不适用** | M06-A +0.729 vs OBB；M06-B 无连续中轴；SCF 端点不可定义 |
| CNN decoder 特征 → Card | **NO-GO** | 五折 D 5.680 / E 5.745 vs 几何 2.65 |
| 图像辅助 Reference 定位 | **NO-GO（本轮新判）** | §3.4：图像加权与真实偏移 cos 0.09；无独立信号；仅理论空白 |
| 图像识别 ID6 错误分量 | **NO-GO（机制已消失）** | §3.1 M3 修复 5/5；§3.2 灰度 corr 0.033 |
| 图像辅助组合（图像×Skeleton 等） | **NO-GO** | C1 已直接检验互补性（C3）且显著变差 |
| 继续纯 Mask 几何后处理 | **NO-GO（已穷尽）** | Phase 5：oracle headroom 0.556°，选择器 AUC 0.512 |
| 重新审视测量语义定义（质心连线 vs 骨架中段 vs 医生人工线） | **唯一剩余有根据的方向** | Phase 4：GT Mask External Full 3.71 > AI 3.20 > High 2.90 |

**下一轮最小实验建议：** 不在本轮范围内启动任何计算。若人工批准，下一步应优先做“测量定义语义审计”（在 GT Mask 上量化 `质心连线 vs 骨架中段 vs 医生两条人工线` 的差异来源），而不是继续在图像或纯 Mask 后处理上寻找候选；因为 Phase 4 已证明即使完美分割（GT）External Full 仍 3.71°。

---

## 8. 回答任务要求的 7 个问题（摘要，供人工核对）

1. **之前究竟做过哪些图像辅助几何研究？** 两项正式：Phase C1（灰度结构张量，E0 621 例）与 M06-C（Hessian 脊线，Fold0 125 例）；另有 M06-A Tensor Voting（GT Mask）、M06-B AOF、SCF（未实施）；D 类 decoder 特征四项（DRAF/特征适配/两种子/五折）；其余为 E 类训练用图或纯设想。
2. **哪些真正运行过、结果怎样？** C1（DONE，已终止，C1H 21.27°/C2 +0.234/C3 +0.161）、M06-C（DONE，coherence 不足不输出）、M06-A（GT Mask，+0.729 vs OBB）、DRAF/区域融合（DONE，均差于几何基线）。全部负结果。
3. **哪些只是调研或设想？** S1 潜在室间隔推断（仅文献/D-041 未训练）、M06-B AOF（无有效实现）、SCF（未实施）、Inpainting 原型（训练增强，非测量）。
4. **原始超声图像是否还有尚未利用的有效信息？** 本轮未发现：C1/M06-C 已覆盖结构张量与脊线方向；本轮 620 例诊断显示 ID1 内图像加权偏移与真实误差方向 cos 仅 0.09；灰度对 M3 修复的 5 例无区分度（corr 0.033）。**不能断言绝对没有**，但当前没有可测量的独立信号支持任何新候选。
5. **下一步最值得研究的是什么？** 测量定义语义审计（GT Mask 上量化质心连线 vs 骨架中段 vs 医生人工线的差异），而非继续后处理/图像辅助。
6. **为什么不与历史实验重复？** 本轮没有提出新候选；列出的三个方向均被明确判定 NO-GO，未实现任何算法；C1§ROI、M06-C§σ、M06-A、DRAF、五折特征等均列入去重表。
7. **新增了哪些文件？** 仅本报告 `reports/het_merged_image_geometry_history_audit_v1.md`。

---

## 9. 文件与合规声明

- 新增文件：**仅** `reports/het_merged_image_geometry_history_audit_v1.md`。
- 未新增脚本、CSV、PNG、Notebook、checkpoint。
- `/tmp/p6` 临时文件已删除。
- 未修改 GT、预测、Fold、checkpoint、历史报告、正式后处理代码。
- 未执行训练、推理、GPU 计算；未执行 Git add/commit/push/reset/clean。
- 引用数值来源：`reports/card_axis_image_information_feasibility_v1.md`、`reports/card_axis_M06_cross_domain_methods_v1.md`、`reports/card_axis_regional_fusion_controlled_5fold_v1.md`、`reports/card_axis_feature_adaptation_regional_aggregation_fold0_v1.md`、`reports/het_merged_measurement_optimization_phase4_v1.md`、`reports/het_merged_postprocessing_phase5_v1.md`、`docs/project/04_DECISION_LOG.md`，以及本轮 `/tmp/p6` 对冻结 `scripts/51_het_m3_multiscale_joint_eval.py` 的只读调用。
