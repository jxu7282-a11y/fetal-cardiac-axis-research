# HET-Merged Measurement Optimization Phase 4：ID1 定位 / Card 几何表示 / 预测偏差补偿 v1

**日期：** 2026-12-17
**性质：** CPU 只读审计 + 合成验证 + Internal OOF 确定性 Pilot。未训练、未推理、未用 GPU；未修改 GT、预测、Fold、checkpoint、历史报告或正式算法代码；未执行 Git 写操作。
**唯一新增文件：** 本报告。临时脚本与中间表在 `/tmp/p4/`，已清理。

---

## 0. 执行状态与冻结基线

### 0.1 并行实验

- 未发现运行中的训练/推理/评价进程；`nvidia-smi` 在本沙箱不可用，本轮全部 CPU。
- `ID1 Soft-Centroid Loss`（`reports/jtc_softcentroid_evaluation_v1.md`）**已完成**：Fold 0，NO-GO（ID1 Dice −0.0006、质心 −0.005 px、Ref +0.064°、Full P95 7.39→8.76）。
- `het_merged_dual_track_pilot_v1` 已完成（C-A、ID1 Centroid 均 NO-GO）。
- `het_merged_sideloss_stageC3a_readiness_v1` 的 C-3b 四折训练**未启动**，需单独授权；本轮未触碰其目录。

### 0.2 冻结基线（与 Phase 3 一致）

| 项 | 值 |
|---|---|
| 预测 | `local/evaluation_merged/skeleton_mid_reevaluation/case_level.csv`，SHA256 `a5818e12…adbf98` |
| GT | `local/phase0/fixed_gt_v1.csv`，SHA256 `ca5edd88…029f6` |
| Fold | `local/phase0/fold_v2.csv`，SHA256 `88b29820…d414` |
| Reference | M3-H2：`scripts/51_het_m3_multiscale_joint_eval.py:217,303` |
| Card | Fixed Skeleton-mid：`analyze_corridor.py:44-48,115,126,208-237` |
| Full | `src/cardiac_axis/angles.py:47` |

**C 组基线：** Internal（Card 621=2.6520 / Ref·Full 620：Ref 2.4670、Full 3.1008）；External 853：Card 2.5323、Ref 2.6343、Full 3.2035。旧 `HET_*` 列是 A 组，不得混用。

---

## 1. 历史去重（本轮不重复）

- **Card 已 DONE/STOP：** OBB、PCA、椭圆、GVD、Radon argmax、Tensor Voting、Fourier c2、边界二阶矩、高阶弦、BFA-0、λ-MST、OLG、A1、Adaptive Radius、Fixed/Multi-scale Skeleton、C1、C2、Huber、C-A、C-CC、**C-MB**（树状骨架上恒等）。
- **Reference 已 DONE/STOP：** M3-H2、最大连通域系列、N1、R-core、R-dw、R-soft、**R-GM**（无作用对象）。
- **分割训练已 DONE：** ID1 Soft-Centroid（NO-GO）。

本轮三个新机制与上表的数学差异见 §2/§3/§4。

---

## 2. 研究线 A：ID1 定位误差诊断

用 620 例 Internal 配对，直接比较预测 ID1 Mask 与 GT ID1 Mask 的质心位移（归一化到图像对角线）：

| 指标 | 值 |
|---|---|
| ID1 Dice | 0.9166 |
| 位移中位 / p90 / max | **3.44 px / 10.95 px / 89.47 px** |
| 归一化位移中位 | 0.0036 |
| corr(ID1 Dice, 位移) | **−0.933** |
| corr(位移, Reference 误差) | +0.499 |
| 位移 >10px / >20px | 81 例 / 17 例 |
| GT ID1 质心比预测**更差**的病例 | **321/620（51.8%）** |

**整体平移 vs 形态变形（关键判别）：** 用 FFT 相位相关求预测 ID1 对齐 GT 的最优整数平移：

- 最优平移中位 **3.00 px**，**位移总和的 90% 可由单一整体平移解释**；
- 按该平移对齐后 ID1 Dice **0.9166 → 0.9430（+0.0264）**；38.1% 病例增益 >0.02。

即：**ID1 的主要问题不是“位置学错”，也不是局部形态变形，而是整个 ID1 区域相对 GT 存在约 3 px 的可平移整体位移**，同时边界略欠分割。位移方向无固定偏置（mean dx −0.25 px、dy −0.01 px），不是系统性地朝某一方向。

**边界证据：** 把 ID1 质心替换为 **GT 质心**（其余不变）后，Reference MAE **2.4670 → 2.4748（反而变差）**；GT ID1+GT ID6 为 2.4788。**这说明 ID1 定位不是 Reference 的可改善瓶颈**——即使得到完美 ID1 质心，Reference 也不会变好。

**结论（A）：** ID1 定位误差 ≈ 分割边界的整体位移，幅度在正常分割误差范围内；它既不是质心监督能修（Soft-Centroid 已 NO-GO），也不是 Reference 的瓶颈（GT 质心反证）。**NO-GO，不新增训练方案。**

---

## 3. 研究线 B：Card 几何表示创新

**候选：距离场脊线（ridge）连续中轴表示**（Hessian 型，与历史二值骨架不同）。

**定义：** 对走廊 `(mask==6)&(D4≤18.78)&(D5≤18.78)` 求距离场 `dt`，平滑后计算 Hessian 本征值 `(l1,l2)`；取 `l2` 强负（跨结构峰）+ `dt>1` 的脊线像素，按 `dt` 加权 TLS 拟合方向。

**合成验证：** 30° 椭圆 → 30.58°（真值 30）；斜线 → 23.95°（真值 23.96）。**数学正确、旋转/平移稳定、无固定像素半径。**

**Internal 621 Pilot：**

| 指标 | C0（Fixed） | Ridge | Δ [95% CI] |
|---|---:|---:|---:|
| Card MAE | 2.6520 | **2.9787** | **+0.3266 [+0.1132,+0.5523]** |
| P95 | 6.147 | 7.011 | 变差 |
| >10° | 12 | 12 | 不变 |
| 改善>1° / 恶化>1° | — | 162 / 212 | 净恶化 |
| 与 C0 相关 | — | 0.735 | 明显不同 |
| 逐例恒等 | — | 1/621 | — |

**失败机制：** 脊线对**局部最宽处**敏感；Card 走廊是细长且宽度变化剧烈的结构，脊线会在最宽处聚集，等价于“选最宽截面”，与长程方向错配——与 C-MB 的 maximin 错配同源。**NO-GO。**

**Card 上限（机制分析）：** 在 **GT Mask** 上跑同一 Fixed Skeleton-mid，Card MAE **2.3023**（vs 预测 2.6520），>10° 6 例（vs 12）。说明 Card 有约 0.35° 的可改善空间，但**所有已试几何表示（含连续距离场）都没有找到它**。GT 上 308/620 例比预测差，进一步说明剩余误差中相当一部分来自**测量定义本身**而非几何提取。

---

## 4. 研究线 C：预测偏差补偿

**方法：** Fold-wise 常量位移补偿（Cross-fitting：用其余 4 折的 OOF 位移均值，补偿 held-out Fold；目标折 GT 仅用于评价）。

| 方案 | Ref MAE | Δ [95% CI] |
|---|---:|---|
| 基线（零补偿） | 2.4670 | — |
| 常量 fold-wise 补偿 | **2.4545** | **−0.0125 [−0.0210,−0.0039]** |
| TRUE oracle（用真实 GT 位移） | 2.4748 | +0.0077（变差） |

**关键限制：**

1. 位移**均值≈0**（mean dx −0.25 px、dy −0.01 px），无系统性常量偏置可补偿；fold-wise 常数本质是把训练折的**平均位移**（≈0）搬过去，收益 −0.0125° 来自极微小的折间差异，无实际意义。
2. **单例位移不可预测**：从推理可获得的 ID1 形态特征预测位移，corr(pred_dx, true_dx)=0.16、corr(pred_dy, true_dy)=−0.11，方向反了。最强特征 `area_ratio` 与位移幅值 corr=0.467，但方向不可用。
3. **Oracle 反而更差**（2.4670→2.4748）：直接套用真实 GT 位移会损害 Reference——说明 Reference 误差**不是** ID1 质心位移驱动的。

**结论（C）：** **NO-GO。** 预测 Mask 上不存在可学习、可补偿的系统性定位偏差；位移是病例特异的、方向随机的分割噪声。

---

## 5. 决定性发现：测量定义上限（跨队列）

在 **GT Mask** 上直接执行正式测量定义（ID6→ID1 质心线 + Fixed Skeleton-mid），与 High 医生对照：

| 队列 | GT-Mask Full MAE | High 医生 Full MAE | AI C Full MAE |
|---|---:|---:|---:|
| Internal 620 | **2.8046** | —（内部无医生） | 3.1008 |
| External 853 | **3.7109** | **2.8983** | 3.2035 |
| External Multicenter 442 | 3.9366 | 2.9341 | — |
| External Prospective 411 | 3.4682 | 2.8597 | — |

**External 上 GT-Mask Full 3.7109 甚至比 AI 的 3.2035 更差。** 即：**把分割换成完美 GT，External 的测量定义误差反而上升**——几何定义（质心连线 + 骨架中段）与医生两条人工测量线的语义偏差，在外部数据上更大。

**这直接证明：即使分割完美、几何提取完美，当前测量定义也无法达到 High 医生。** 后处理与分割都不是瓶颈；**瓶颈是测量定义（Card/Reference 的几何语义）本身。**

---

## 6. 文献依据（9 篇，DOI 已在历史 Crossref 记录核实；本轮无网络，未新增联网核实）

| 文献 | DOI | 机制 | 与本轮关系 |
|---|---|---|---|
| Lee, Kashyap & Chu, *Building Skeleton Models…*, GMIP 1994 | 10.1006/gmip.1994.1043 | 中轴/骨架 | Fixed Skeleton-mid 基础 |
| Siddiqi & Pizer, *Medial Representations*, Springer 2008 | 10.1007/978-1-4020-8658-8 | 中轴+径向函数 | Ridge 候选的理论来源；证明连续中轴不解决长程方向 |
| Aylward & Bullitt, *Initialization, noise, singularities, and scale in height ridge traversal*, IEEE TMI 2002 | 10.1109/42.993136 | 高度脊线中心线 | 本轮 ridge 候选的直接依据；失败机制与其尺度敏感性一致 |
| Frangi et al., *Multiscale vessel enhancement filtering*, MICCAI 1998 | 10.1007/BFb0056195 | Hessian 血管增强 | ridge 候选的 Hessian 本征值依据 |
| Cootes et al., *Active Shape Models—Their Training and Application*, CVIU 1995 | 10.1006/cviu.1995.1004 | 统计形状模型 | 偏差补偿的统计形状思路；需可预测形变，本例无 |
| Heimann & Meinzer, *Statistical shape models for 3D medical image segmentation*, MedIA 2009 | 10.1016/j.media.2009.07.004 | SSM 综述 | 同上，说明补偿需先有可预测形变 |
| Rousseeuw, *Least Median of Squares*, JASA 1984 | 10.1080/01621459.1984.10477105 | 稳健估计 | 偏差补偿稳健化依据 |
| Mardia & Jupp, *Directional Statistics*, Wiley 2000 | 10.1002/9780470316979 | 180° 轴向统计 | 轴向误差定义 |
| Ronneberger et al., *U-Net*, MICCAI 2015 | 10.1007/978-3-319-24574-4_28 | 边界加权监督 | localization-aware 监督背景；Soft-Centroid 已证无效 |

**未联网核实项：** 本轮无网络，未新增 DOI 联网校验；所有条目沿用历史已核实记录。Aylward 2002 与 Cootes 1995 的 DOI 需后续联网复核。

---

## 7. 最终判决

| 路线 | 判决 | 依据 |
|---|---|---|
| A. ID1 定位优化 | **NO-GO** | 位移 90% 为整体平移、无方向偏置；GT 质心反使 Ref 变差；Soft-Centroid 已 NO-GO |
| B. Card 连续距离场脊线表示 | **NO-GO** | Internal Card MAE +0.3266° [+0.113,+0.552]；脊线=选最宽截面，与长程方向错配 |
| B. Card 其他几何表示 | **NO-GO** | GT-Mask 上限 2.3023 存在，但已试 15+ 种表示均未触及 |
| C. 预测偏差补偿 | **NO-GO** | 位移均值≈0、单例方向不可预测、oracle 反变差；fold-wise 常数仅 −0.0125° |
| 分割训练新方案 | **NO-GO** | 无通过审计的候选；上游非瓶颈（见 §5） |

**决定性结论：** **瓶颈是测量定义本身，不是后处理或分割。** External 上即使输入完美 GT Mask，正式测量定义的 Full MAE（3.71）仍高于 AI 当前（3.20）与 High 医生（2.90）。

---

## 8. 下一轮建议

**不启动新的几何估计器、不新增分割训练方案、不做偏差补偿。** 三条路线均已触及各自地板。若目标仍是超过 High 医生，唯一有依据的方向是：

1. **重新审视 Card / Reference 的测量语义定义**（质心连线 vs 骨架中段 vs 医生人工线），需要在 GT Mask 上量化“定义误差”，而非继续优化估计器。
2. **Card 功能轴的定义是否应等价于医生两条线之一**——这是语义问题，需要与临床/标注方确认，不能由算法单方面决定。
3. 低风险可保留：**C-K1 冻结确认**（尾部安全网，不宣称 MAE 提升）。

**建议在动任何新算法前，先就测量定义召开一次人工确认。**

---

## 9. 文件与边界

- 新增：仅 `reports/het_merged_measurement_optimization_phase4_v1.md`。
- 未新增永久脚本、CSV、PNG、Notebook、checkpoint；`/tmp/p4/` 临时文件已清理。
- 未修改：GT、预测、Fold、checkpoint、历史报告、`analyze_corridor.py`、`scripts/50/51`、`src/cardiac_axis/*`。
- 未执行：训练、推理、GPU、Git add/commit/push/reset/clean。
