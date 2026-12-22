# Card Axis 骨架实现审计 v1

**日期：** 2026-12-19  
**性质：** 只读代码与历史报告审计；未训练、未推理、未使用 GPU，未修改历史代码、GT、Manifest、Fold、checkpoint 或历史报告。  
**范围：** Fixed Skeleton-mid、Multi-scale Skeleton、OBB 基线、正式评价调用链、ID4/ID5/ID6 依赖、历史实验边界及后续几何改进方向。

---

## 1. 审计结论

1. 当前 Fixed Skeleton-mid 不是“对 ID4+ID5 直接做骨架”，而是对 **ID6 内的双侧邻近走廊** 做骨架：`B_r = (mask == 6) ∧ (D4 ≤ 18.78) ∧ (D5 ≤ 18.78)`。ID4/ID5 通过欧氏距离场限定走廊范围，ID6 提供走廊像素；最终只对走廊骨架拟合一条方向，**没有分别估计左右心各自几何轴**。
2. 核心骨架算法为：`skimage.morphology.skeletonize` → 5 轮 3×3 毛刺修剪 → 取最大骨架连通分量 → 8 邻域两遍 BFS 最长路径 → 弧长首尾各裁剪 20% → 中段点集 TLS（SVD 主轴）。没有距离变换加权、没有多分量合并、没有分支置信度筛选、没有显式直线/鲁棒拟合。
3. Multi-scale Skeleton 在 Fixed 之上只增加 **6 个固定走廊半径** `(4.695, 9.39, 14.085, 18.78, 23.475, 28.17)`，要求相邻尺度中段路径双向覆盖率 ≥0.50（2 px 容差），包含 18.78 px 基线且至少 3 个尺度，取最长连续轨迹的等权轴向平均。其平均收益很小（Card −0.045°、Full −0.075°），且覆盖率由 621/621 降至 617/621，因覆盖下降按预注册规则终止。
4. 正式官方评价入口 `src/cardiac_axis/evaluate.py::evaluate_mask_dir` 只使用固定 OBB 几何，不调用骨架；Skeleton-mid 是独立的后处理实验层，历史主基线为 `HET-Merged → M3-H2（只改 ID1/ID6 选岛，ID4/ID5 碎片不动）→ Fixed Skeleton-mid`。
5. ID4/ID5 通常不共享边界，中间存在 ID6；走廊方法本质上是“两心之间邻近胸腔带”的形态轴，存在被胸腔/ID6 形态或骨架断裂主导的风险。历史失败审计已确认极端失败主要来自骨架分量碎裂、分支增加与错误最长路径，而非单纯分割质量。
6. 历史已完成并否定的路线很多，但“显式左右心相对位置约束”、“碎片鲁棒的多分量骨架构造”和“置信度门控回退”仍是与历史实验有实质数学差异、值得做最小验证的三条路线。建议优先顺序：**路线1 双侧心脏独立几何 + 相对位置约束 > 路线2 多分量骨架主路径/拓扑修复 > 路线3 条件化门控回退**。

---

## 2. 现有正式实现与调用链

### 2.1 Fixed Skeleton-mid

**冻结核心实现：** `local/phase10/card_axis_latent_corridor/analyze_corridor.py`

- L44：`RADII = (9.39, 18.78, 28.17)`（R0-1 可行性阶段的三档半径；仅 18.78 后续成为正式基线）
- L47：`SPUR_ROUNDS = 5`
- L48：`MID_DROP = 0.20`
- L79 `pca_axis`：区域像素 SVD 主轴
- L90 `obb_axis`：区域最小外接旋转矩形长边
- L115 `_tls`：点集 SVD 主轴，输出 `atan2(vy, vx) % 180`；是普通正交最小二乘（TLS），**无权重、无鲁棒权重、非迭代**
- L126 `_prune`：5 轮 3×3 邻域 degree-1 端点删除
- L138 `_bfs_path` / L169 `longest_skeleton_path`：8 邻域 BFS 树直径（任取首像素→最远点 a，第二遍从 a→最远点 b），对角步长 1.4142
- L208 `skeleton_directions`：`skeletonize` → `_prune` → `connectedComponentsWithStats` 取最大骨架分量 → `longest_skeleton_path` → 按弧长 `s` 保留 `[0.20, 0.80]` 中段 → `_tls(P[m])` 返回 `skel_mid_angle`
- L238 `region_geometry`：R0-1 三档半径上的 PCA / OBB / Skeleton 比较

**固定走廊公式（多处实现一致）：**

```python
d4 = cv2.distanceTransform((mask != 4).astype(np.uint8), cv2.DIST_L2, 5)
d5 = cv2.distanceTransform((mask != 5).astype(np.uint8), cv2.DIST_L2, 5)
corridor = (mask == 6) & (d4 <= 18.78) & (d5 <= 18.78)
```

**正式调用实现：**

- `scripts/50_cardiac_anchor_component_selection.py` L36 `SKEL_RADIUS = 18.78`，L114-118 `skeleton_card()`：走廊→`frozen_skel.skeleton_directions(corridor)["skel_mid_angle"]`；L54-63 `anchor_h2()` 对 ID4/ID5 各取最大连通分量后取并集作为锚点。
- `scripts/51_het_m3_multiscale_joint_eval.py` L313-317 `fixed_card()`：同一走廊公式；L65-75 `anchor_h2`；L116-122 `selected_mask` 只替换 ID1/ID6 选中分量，不改 ID4/ID5；L239-244 对原始 pred 或 M3 后 Mask 调 `fixed_card`。
- `experiments/HET_PSM/scripts/evaluate_skeleton_reanalysis.py` L48 `SKEL_RADIUS = 18.78`，L149-159 `skeleton_card()` 复用冻结 `skeleton_directions`。
- 同公式亦可从 `scripts/36_card_axis_adaptive_radius.py`、`scripts/analyze_dual_geometry_mechanisms.py`、`scripts/38_card_axis_orientation_lifted_geodesic.py`、`scripts/51_het_largest_component_anchor_pilot.py` 复核：它们均导入冻结 `analyze_corridor.py`，没有第二套骨架算法。

18.78 px 的来源是 GT 上 ID4–ID5 最近像素间距中位数约 9.39 px 的 2 倍（R0-1 预注册），不是解剖学唯一的宽度定义。R0-1 报告也记录 18.78 走廊中仅约 55% 像素位于两心之间，增大半径会沿两心外侧轮廓环绕。

### 2.2 Multi-scale Skeleton

**正式实现：** `scripts/37_card_axis_multiscale_persistence.py`

- L44 `RADII = (4.695, 9.39, 14.085, 18.78, 23.475, 28.17)`
- L45 `BASE_INDEX = 3`（18.78 px），L46 `MATCH_TOL = 2.0`，L47 `MATCH_MIN = 0.50`，L48 `MIN_SCALES = 3`
- L63 `extract_mid_path`：每个尺度独立执行冻结流程（`skeletonize`→`_prune`→最大骨架分量→`longest_skeleton_path`→首尾 20% 裁剪→`TLS`），并保留中段点集 `path`
- L99 `directed_fraction` / L108 `path_overlap`：相邻尺度中段路径用 cKDTree 计算双向覆盖率，只有 `ab ≥ 0.50 ∧ ba ≥ 0.50` 才匹配
- L117 `eligible_trajectories`：从 18.78 基线向两侧扩展连续匹配段，少于 3 个尺度即无输出
- L141 `select_trajectory`：优先最长尺度范围，并列时比较与 18.78 基线路径的平均覆盖率，再并列取较小起始索引
- L243：最终 Card = 参与尺度 TLS 方向的等权轴向平均 `axial_weighted_mean(angles, np.ones(...))`

**复现/联合评价版：** `scripts/51_het_m3_multiscale_joint_eval.py` L32 `RADII`、L34-35 `DEFAULT_TOL=2.0`/`DEFAULT_MIN_SCALES=3`、L157-173 `multiscale_raw`、L175-206 `summarize_multiscale`，与 `scripts/37` 参数和逻辑一致，并支持 M3 选岛后重算。

### 2.3 OBB 基线

**正式实现：** `src/cardiac_axis/masks.py`

- L50 `largest_component`：8 连通最大分量
- L61 `_obb_long_axis`：`cv2.minAreaRect` 长边方向，返回 angle、面积、长宽比
- L88-122 `card_axis_from_mask`：对 ID4/ID5 各取最大分量；权重 `area * max(aspect - 1.0, 0.05)`；`axial_weighted_mean` 融合；无就绪时返回 NaN
- L131-154 `reference_axis_from_mask`：ID6 最大分量质心 → ID1 最大分量质心的连线角
- L157 `axes_from_mask`：组合 Card + Reference

OBB 只使用 ID4 与 ID5，不使用 ID6，也不使用骨架。

### 2.4 正式评价入口及调用链

- 官方统一入口：`src/cardiac_axis/evaluate.py` L18-66 `evaluate_mask_dir`：读取 GT `label_gold_path` 与预测 Mask；`segmentation_metrics`（`src/cardiac_axis/metrics.py` L24，ID1–6 Dice/IoU 与 `dice_mean_present`）；`axes_from_mask` 生成 OBB Card / Reference / Full；计算 `card_error`、`ref_error`、`full_error`；L70 `summarize` 聚合均值/中位/P95。
- 具体训练评价入口，例如 `scripts/56_evaluate_het_merged_sideloss_early_fold0.py` L109、L122，直接调用 `evaluate_mask_dir(gt, "", uid_map, LABEL_IDS)`；它**不包含骨架后处理**。
- 骨架后处理是在官方固定几何之外单独评价的实验层：`scripts/50`（M3-H2 选岛 + Fixed Skeleton-mid）及 `scripts/51_het_m3_multiscale_joint_eval.py` 直接组合预测 Mask、M3-H2、Fixed/Multi-scale，并用冻结 GT `fixed_gt_v1.csv` 计算角度误差。
- 历史后处理组合审计 `reports/card_axis_compositional_postprocessing_audit_v1.md` 记录主方案为 `HET-Merged → M3-H2 → Fixed Skeleton-mid`，其中 M3-H2 只改 ID1/ID6 选岛，ID4/ID5 保持不动；`C` 组 External Full MAE 3.204°，`D`（Multi-scale）3.173°，D−C = −0.012 [−0.044,+0.020]，CI 跨 0。

---

## 3. 技术问题逐项回答

### A. 骨架输入：ID4/ID5/ID6 的实际参与方式

1. **Fixed Skeleton-mid（r=18.78）**：输入是 `ID6 ∧ (距离到 ID4 ≤ 18.78) ∧ (距离到 ID5 ≤ 18.78)`。ID4 和 ID5 不直接作为骨架前景，而是定义到两侧心脏的距离场；ID6 提供候选像素。`ID4+ID5` 的并集**不**直接进入骨架；ID4+ID5+ID6 也不是把所有像素合并，而是限定在 ID6 走廊内。若 ID4 或 ID5 缺失，距离场退化，走廊定义失效。
2. **Multi-scale**：对上述同一公式使用 6 个半径，每个尺度分别得到 `B_r` 和独立骨架中段方向，再按路径持久性拼接。ID6 始终是候选像素来源，ID4/ID5 始终只通过距离场约束进入。
3. **M3-H2 + Fixed**：先对预测 Mask 的 ID1 和 ID6 做基于中孕先验的锚点选岛，仅替换 ID1/ID6（`scripts/51_het_m3_multiscale_joint_eval.py` L116-122）；ID4/ID5 不动；然后对更新后的 Mask 计算同一 ID6 走廊。M3 本身不用骨架。
4. **OBB 基线**：仅使用 ID4+ID5，各自取最大连通分量后 OBB；不使用 ID6。
5. **历史其他版本**：R0-1 可行性阶段评估过 `r=9.39/18.78/28.17` 三档及 PCA/OBB/Skeleton；S2-1 尝试病例级自适应半径 `r_i=2·g_i`（Card 显著变差 +0.090°，终止）；没有发现其他正式“ID4+ID5 合并骨架”版本。

### B. 骨架构建细节

1. **骨架提取算法**：`skimage.morphology.skeletonize`（形态学细化骨架）在二值走廊上运行。
2. **距离变换**：仅用于构建走廊（`cv2.distanceTransform` 对 `mask != 4/5` 求欧氏距离，`DIST_L2, mask=5`），**不用于**骨架内部加权、中心线代价或方向拟合。
3. **多连通域处理**：5 轮 `_prune` 后，用 `cv2.connectedComponentsWithStats(..., connectivity=8)` 统计骨架分量，**只保留面积最大的一个骨架连通分量**；其余分量直接丢弃，不做跨分量连接，不做合并排序。
4. **分支与端点处理**：仅做 5 轮 3×3 邻域度为 1 的毛刺删除；之后在最大分量内用两次 BFS 求“最长路径”（树直径近似），不评估分支置信度、不保留多条候选路径、不处理环结构；若骨架含环，BFS 树直径只是其中一条路径。
5. **`mid` 的定义**：不是几何中点，而是沿最长路径弧长 `s ∈ [0.20·s_max, 0.80·s_max]` 的像素集合，即**去掉首尾各 20%** 后保留的中间 60% 弧长（`analyze_corridor.py` L231-234）。首尾裁剪用于削弱端部与分叉的影响，但端部长度由最长路径而非解剖标志决定。
6. **从骨架得到 Card Angle**：对中段像素坐标做 SVD，取第一主成分方向 `v`，输出 `atan2(v_y, v_x) % 180°`。结果是轴向角，不做方向符号区分。
7. **直线拟合 / 加权 / 方向统计**：只有未加权的正交 TLS（SVD 主轴）；没有基于距离、骨架宽度、分支数或局部一致性的加权；没有鲁棒权重或迭代重加权；Multi-scale 才有尺度级等权轴向平均（不同尺度方向经轴向平均，权重全为 1）。历史 B1 λ-MST 用路径局部切线聚合，但与 TLS 高度一致 124/125 例差 ≤3°，未形成独立方向源。

### C. Multi-scale 与 Fixed 的区别

- **尺度**：6 个固定走廊半径 `(4.695, 9.39, 14.085, 18.78, 23.475, 28.17)` px；18.78 是基线。
- **融合**：相邻尺度中段路径在 2 px 容差下双向覆盖率均 ≥0.50 才算匹配；从 18.78 基线扩展连续匹配的轨迹，要求至少 3 个尺度；选择尺度范围最长的轨迹（并列看平均重叠、再取较小起始索引）；最终 Card 是参与尺度 TLS 方向的等权轴向平均。
- **尺度选择/稳定性筛选**：有，但只基于“尺度间路径持久性”，不是角度误差、分割质量或解剖一致性；无医生角度参与选择（预注册）。
- **收益与失败分析**：在 E0 621 例 OOF 中，617 例共同可输出，Card MAE Fixed 2.440 vs Multi 2.395（Δ −0.045°），Full MAE 2.925 vs 2.850（Δ −0.075°）；但 Multi 有 4 例无输出（3 Po/1 Ne，平均误差约 16.94°），覆盖率下降，按预注册标准终止。失败分析显示 4 例无输出并非所有尺度都失败，而是相邻尺度路径无法形成以 18.78 为基线的 ≥3 尺度连续双向匹配；说明 Multi 的稳定性门槛在困难病例上会直接失去输出。外部评价中 Multi vs Fixed 的 Full 差异也不显著（C1 预检/组成审计）。

### D. 解剖学关系与当前方法的几何含义

- 早孕标签 ID4=左侧心脏、ID5=右侧心脏、ID6=胸腔（或含参考结构区域）；ID4 与 ID5 通常不共享边界，中间被 ID6 隔开。历史 P0 显示 GT 上 ID4/ID5 4 邻域真正接触仅 2/200，最近距离中位约 9.39 px；这支持“两心之间存在 ID6 间隔”的解剖现实。
- **单独使用左右心的 OBB**：分别描述左心、右心的区域延展方向，融合后利用两侧长轴的共同约束；但在两侧方向冲突或单侧失真时，OBB 融合仍会偏离医生 Card 轴。
- **合并胸腔走廊**：`ID6 ∧ D4≤r ∧ D5≤r` 代表“两心之间及邻心缘的一段胸腔带”，其骨架中段方向并非左右心各自的轴，而是走廊整体的主延展方向。它利用了两心距离场来筛选走廊位置，但**没有显式建模左右心的相对质心向量、各自轴方向、相对角度或左右约束**；当前只从走廊中段得到一条轴。因此存在胸腔/ID6 形态主导 Card Axis 的风险：当 ID6 形状异常、走廊沿两心外侧环绕、或 ID6 预测碎片/分割错误时，骨架方向会偏离心脏功能轴。
- 历史证据也显示：在 OBB 误差高的病例中 Skeleton-mid 多数改善，在 OBB 已准确时 Skeleton-mid 多数略差；两者轴差中位约 1.34°，误差相关 0.44–0.54，Skeleton 是 OBB 尾差的局部修正而非独立方向源；前瞻 Po 最严重恶化例 +49.12° 来自预测走廊骨架裂成 2 分量、分叉 2→6，最长路径选中异常分支；另一类“骨架干净但测量对象偏离”的病例（如 50.6°）几何置信度无法识别。这些都说明当前方法不是真正的左右心相对几何模型。

---

## 4. 历史实验去重清单

基于 `reports/`、`scripts/`、`experiments/` 与本地历史产物核对；不重复已完整完成且无机制差异的实验。

| 方法 / 路线 | 是否做过 | 结果与状态 | 是否值得重新研究 |
|---|---|---|---|
| OBB 基线（ID4/ID5 分别最大分量 + area×aspect 加权） | 已完成 | 1474 例 Card MAE 2.993°；External 主基线一部分 | 否，作为固定基线 |
| CA-1 PCA / Trimmed-PCA / Ellipse（逐区域） | 已完成 125 例 | 均劣于 OBB；判断瓶颈不在估计器 | 否 |
| CA-2 ID4/ID5 独立 Oracle（GT 替换） | 已完成 | GT ID4+ID5 仅 3.341→3.016°，融合有效但约 3° 地板 | 否 |
| CA-4 整体 Union OBB / Contour PCA / PCA / DT-PCA | 已完成 125 例 | Union OBB 3.377，其余 28–55°；整体形态失败 | 否（但“分别几何 + 显式相对位置约束”未被否定） |
| P0 ID4/ID5 共享边界可行性 | 已完成 | 4 邻域接触仅 2/200；共享边界不成立 | 否 |
| P1 GVD 距离平分线中间轴 | 已完成 | GVD 路线不理想；未成为可用 Card 估计器 | 否 |
| P2 GVD 一致性 / 反射 Chamfer / 椭圆控制 | 已完成后段诊断 | 弱相关、不可用；局部高阶结构仅 2/20，无 Card MAE 结论；不升级为 Card 方法 | 否（椭圆反射路线不进入） |
| Fixed Skeleton-mid（r=18.78） | 已完成，正式基线 | Card 约 2.44°；相对 OBB 显著改善；失败主要是骨架路径与对象偏离 | 保留基线；其变体需有机制差异 |
| S2-1 自适应半径 `2·g_i` | 已完成 621 OOF | Card 显著变差 +0.090°，终止半径比例搜索 | 否 |
| S2-2 Multi-scale Skeleton | 已完成 621 OOF | Card −0.045°/Full −0.075°，但覆盖 617/621 下降，按预注册终止；外部不显著 | 不再重复同算法；可研究不同“路径持久性/跨分量”机制 |
| B1 λ-MST 与 TLS | 已完成 125 例 | λ-MST vs TLS 差 +0.061 ns，124/125 差 ≤3°，无独立增益 | 否 |
| A1-0 路径选择 | 已完成 125 例 | 22/125 路径改变、16 例短段替代，合格覆盖仅 64/125 | 否；失败机制可供重新设计路径构造 |
| Skeleton 图重建 P1 / P2-A0 / P2-A1a / P2-A1b | 部分完成 | P1 压缩图与拓扑审计完成；P2-A0 描述性分析；P2-A1a 合成验证；P2-A1b 候选生成脚本存在但无正式 Card/Full 评价 | 不重复已完成部分；“完整多分量/多候选路径表示”仍是未完成研究 |
| Skeleton-mid Next 预检（MAT、APP2、Curvature-Regularized Geodesic、Voronoi 等） | 仅审计/建议 | 未实现正式评价；`OLG-0` 20 例可行性显示方向-尺度峰值不稳定 | 作为路线2的候选技术池，需最小实现验证 |
| M01 Radon | 已完成 125 GT | 不优于 OBB | 否 |
| M02 Broken-shape Fourier / M03 component-resolved / M04 / M05 chord projection | 已完成 125 GT | 全撞约 3° 地板；M04/M05 与 OBB 高相关（0.982/0.9994） | 否 |
| M06-A Tensor Voting / M06-B AOF+SAT / M06-C Dynamic Ridge / SCF | M06-A 全量完成；B/C/SCF 可行性审计 | Tensor Voting 与 OBB 相关 0.997、MAE 3.722（更差）；B/C 无可用方向 | 否 |
| C1 Axial-KDE / C2 Medial-width min | 前置 NO-GO | 与 M06-A/GVD/Skeleton 同源或映射不成立 | 否 |
| 鲁棒方向拟合（Robust TLS / gated robust） | 已完成 621 OOF Pilot | Card 2.652→2.681（更差）；修复失败 0 例 | 否（但未否定“路径构造/分量层”的改变） |
| DRAF / 学习式区域融合 / 学习头 | 已完成 / STOP | 显著劣于几何基线 | 否 |
| 40/41/43/45 等 CA/迁移/区域融合相关历史脚本 | 已完成或 STOP | 见对应报告；不重复 | 否 |
| M3-H2 选岛（ID1/ID6） | 已完成 | 主要改善 Reference 与少数 Card；ID4/ID5 碎片不动 | 作为基线组合的一部分 |
| F / C2 分量清理（ID4/ID5 最大分量） | 已完成 1474 | F−C Full −0.090°，主要 2 例驱动 | 不作为新主线；说明“分量层”有真实影响 |
| **显式左右心相对位置/方向约束** | **未发现正式实验** | 现有 OBB 融合只用 area×aspect，未使用左右质心相对向量/轴差/约束；CA-2 仅做 Oracle，不设计相对几何 | **值得研究（路线1）** |
| **多分量骨架跨分量主路径/拓扑修复** | **未完成正式评价** | A1 失败、P1/P2 只有图结构/候选生成、无正式角度；没有“显式跨分量连接/多候选选择”完成实验 | **值得研究（路线2）** |
| **条件化骨架质量门控回退** | **未正式实验**（仅失败审计建议 K1） | 固定 Skeleton 失败审计建议高精度低召回门控，但未做正式 Pilot | **值得研究（路线3），但收益天花板低** |

---

## 5. 下一步研究建议（最多 3 条）

### 路线 1（优先级最高）：双侧心脏独立几何表达 + 显式相对位置约束

- **科学假设：** 医生 Card 轴对应左右心共同的功能轴；分别提取 ID4/ID5 的稳定几何（质心、主方向、轴向分布、区域延展），再以左侧/右侧的相对方向一致性、质心连线方向和两侧可信度构造约束融合，可能比纯走廊骨架更少受 ID6/胸腔形态主导，并改善 OBB 两侧方向冲突时的尾部病例。
- **与历史差异：** CA-1/CA-4 否定的是单独区域换估计器（PCA/Ellipse）及把 ID4∪ID5 当单一整体求主轴；CA-2 是 Oracle 替换；当前 OBB 只用 `area×aspect` 权重，没有质心相对向量、左右轴差、anatomical left/right asymmetry 或约束融合。本路线需要显式定义相对位置特征和约束（不是简单调 OBB 权重），且必须先在 GT Mask 上做可行性边界，不能直接用 GT 角度选规则。
- **预期收益与风险：** 可能修复 OBB 两侧方向冲突/单侧碎片导致的尾部错误，提供独立于 ID6 走廊的方向源；风险是两侧本身方向不一致时融合仍可能退化，或把“医生功能轴”简化成质心连线（GVD/中点类历史已部分否定），可能引入新失败。
- **最小验证实验：** 只读现有 E0 Fold 0/621 OOF Mask 与冻结 GT，冻结定义后比较 3 种候选（1）左右轴差加权融合，（2）左右质心连线与 OBB 方向的条件融合，（3）以预测质量/轴一致性加权的双侧约束；先做病例级误差关联与少数失败病例分析，不进行大规模网格搜索，不先改训练。

### 路线 2（优先级第二）：碎片/多分量鲁棒的骨架主路径与拓扑修复

- **科学假设：** 当前极端失败来自骨架碎裂为多分量后仅取最大分量、BFS 最长路径在分叉/弯曲结构上选错路径（前瞻 +49° 例）；在骨架图上显式处理多分量、分支和候选主路径（跨分量连接、完整路径覆盖资格、分支置信度，而非短端点评分）可以降低路径选择尾部失败。
- **与历史差异：** A1-0 的失败是“候选空间+端点短段评分”错位，不是证明路径构造无用；P1/P2-A0/P2-A1a/P2-A1b 只完成图重建、结构描述和候选生成，没有正式角度评价；Multi-scale 只是同尺度半径持久性，不是跨分量/多候选拓扑修复。新版本必须改变“骨架/路径生成”，而不是重复端点评分或同一走廊换拟合器。
- **预期收益与风险：** 可能减少碎片/弯曲导致的极端失败（尤其 Po/复杂形态），潜在提升 >10°/>20° 尾部；风险是连接规则和候选评分容易再次引入偏差，容易在正常病例上选到非主干路径，且实现与验证成本高。
- **最小验证实验：** 在固定走廊与现有骨架/压缩图上，先对历史失败病例（折叠内 +49° 及碎片例）定义预注册的跨分量连接与完整路径资格；在 Fold 0/小样本做只读诊断，检查选路是否命中已知失败、正常病例路径是否改变；未通过结构门槛前不进入全量 MAE 评价。

### 路线 3（优先级第三）：条件化质量门控回退（Skeleton-mid ↔ OBB/独立轴）

- **科学假设：** 在走廊骨架明显异常（多骨架分量、路径占比低、分叉激增、长度异常）时，Fixed Skeleton-mid 的误差风险显著升高；用预注册的高精度质量指标触发回退到 OBB 或标记弃答，可以改善极端尾部而不伤害大多数病例。
- **与历史差异：** Fixed 失败审计仅提出 K1 候选并未正式运行；历史置信度研究只做相关性，未做正式门控评价；它与路径重选/λ-MST/多尺度不同，改变的是“何时不使用 Skeleton-mid”，而非换一个骨架方向估计器。
- **预期收益与风险：** 可拦截少量可识别的碎裂/弯曲极端失败，改善 >20° 失败率；风险是收益天花板低（历史估计仅约 2/6 极端失败可救），无法识别“骨架干净但对象偏离”的病例，且门控阈值只能来自训练折/先验，不能从外部结果调参。
- **最小验证实验：** 在训练折（非外部）预先固定质量阈值，只读评估触发率、误报率、可救病例数和配对 MAE 变化；外部只做一次确认。若触发率极低且不能改善尾部，则按 NO-GO 终止。

**优先级依据：** 路线1 直接触及“ID4/ID5 相对解剖关系”这一当前方法最大的结构缺口，且与已否定的单区域 OBB/Union PCA 有明确区别；路线2 解决已证实的骨架路径失败机制但实现风险更高；路线3 成本最低但科学上限最低，适合作为后续小规模门控诊断而非主攻方向。

---

## 6. 关键源码索引

| 文件 | 关键位置 | 作用 |
|---|---|---|
| `local/phase10/card_axis_latent_corridor/analyze_corridor.py` | L44、L47-48、L79-136、L169-235、L238 | R0-1 冻结走廊/骨架/TLS 核心 |
| `scripts/50_cardiac_anchor_component_selection.py` | L36、L54-63、L114-118 | M3-H2 选岛 + Fixed Skeleton-mid Card |
| `scripts/51_het_m3_multiscale_joint_eval.py` | L32-35、L65-75、L116-122、L157-206、L239-244、L313-317 | HET-Merged M3 × Fixed/Multi 评价 |
| `scripts/37_card_axis_multiscale_persistence.py` | L44-48、L63-148、L208-250 | S2-2 Multi-scale 正式实现 |
| `experiments/HET_PSM/scripts/evaluate_skeleton_reanalysis.py` | L48、L149-159、L193-199 | HET-PSM 骨架复评实现 |
| `src/cardiac_axis/masks.py` | L50-122、L131-169 | OBB Card、Reference、统一几何 |
| `src/cardiac_axis/evaluate.py` | L18-66、L70 | 官方固定几何评价入口 |
| `src/cardiac_axis/metrics.py` | L24-41 | 分割 Dice/IoU 指标 |

**报告引用边界：** 所有历史数字均来自对应报告/代码，未做新实验；本报告不修改任何历史资产。
