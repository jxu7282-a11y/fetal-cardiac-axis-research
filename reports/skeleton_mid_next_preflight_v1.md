# Skeleton-mid Next 前置审计 v1

**日期：** 2026-12-07
**阶段：** Skeleton-mid Next / Phase 0
**性质：** 只读代码、报告、本地产物与依赖审计。未训练、未推理、未读取医生或 GT 角度、未计算 Card MAE / Full Angle MAE、未修改数据或历史结果。
**范围：** A1-0 实际实现与 125 例 Fold 0 本地产物；当前 Python/C++ 依赖；七类候选方法的迁移与去重判断。

---

## 0. 审计结论

1. **A1-0 有完整可追溯实现和本地结果。** 脚本为 `scripts/card_axis_skeleton_path_selection_a1.py`，本地结果在 `local/a1_path_selection/`（不入 Git）。报告 `reports/card_axis_skeleton_path_selection_a1_feasibility_v1.md` 的 22 例路径改变、16 例短片段替换、15/22 方向差 >45° 均可由 `case_level.csv` 复核。
2. **A1 的失败不是“长路径评分略差”，而是候选空间与评分目标错位。** 评分允许极短、端部符号正确但整体覆盖不足的端点段胜出；合格覆盖仅 64/125，且原始双 BFS 只从一个骨架分量生成。
3. **A1 没有解决完整主路径构造。** 它保留了固定走廊、固定 Skeletonize、固定 5 轮修剪、固定两次 BFS 主体，只增加“在同一分量内选端点对最短路”的选择层；对多分量、环和整体结构没有完成表示。
4. **当前环境可以支持第一批方法的二维图原型。** Python 的 NumPy/SciPy/OpenCV/scikit-image/NetworkX/pandas/psutil 可用；Shapely、GDAL/osgeo、netCDF4 缺失，但不是第一批方法的硬依赖。C++ 有 g++ 12.3 与 CMake 3.25；无系统 Boost/DGtal 库，但有 Boost 1.82 头和 DGtal 1.4.2 头文件快照，现有示例通过 `-fsyntax-only`。
5. **第一批建议只保留真正改变路径构造机制的方法：** Medial Axis Transform、APP2-inspired 层次路径、Curvature-Regularized Geodesic、Numgeo-inspired Voronoi 骨架。MHT-inspired 暂作第二阶段候选；Discrete Morse 与 Laplacian Contraction 不建议进入本轮原型。
6. **没有把任何方法写成原论文复现。** 除 A1 与固定 Skeleton-mid 外，本报告讨论的都是二维适配或概念迁移；文献细节以项目已有综述为边界，未新增下载或全文阅读。

---

## 1. A1-0 实际实现审计

### 1.1 代码与数据链

- **脚本：** `scripts/card_axis_skeleton_path_selection_a1.py`，609 行，SHA256 记录在本地 `metadata.json`。
- **输入：** E0 Fold 0 正式 OOF Pred Mask 125 例（Ne 115 / Po 10）；`local/phase0/fold_v2.csv`、`uid_to_file_E0_fold0.json`、`manifest_local_v1.csv`。
- **本地产物：** `local/a1_path_selection/case_level.csv`（125 行 × 55 列）、`summary.csv`、`metadata.json`、4 张匿名图。病例级文件不入 Git。
- **复用实现：** A1 通过导入 `local/phase10/card_axis_latent_corridor/analyze_corridor.py` 复用冻结的 `_prune`、`longest_skeleton_path`、`skeleton_directions`、`_tls`，没有复制另一套骨架/TLS。
- **未读取：** 医生角度、GT 角度；脚本不计算 Card MAE 或 Full Angle MAE。`metadata.json` 明确记录 `doctor_angles_read=false`、`card_or_full_mae_computed=false`。

### 1.2 骨架与路径表示

固定几何仍是：

```text
B_r = (mask == ID6) & (D4 <= 18.78) & (D5 <= 18.78)
skeletonize(B_r)
5 轮 3×3 degree-1 端点修剪
```

随后 A1 做八邻域图：

- 节点为骨架像素；正交边权 `1.0`，对角边权 `sqrt(2)`。
- 端点定义为图上的 degree-1 节点，不把环上的点人为当端点。
- 骨架连通分量按面积与首像素排序保留；不删除其他分量，但候选路径不跨分量连接。
- 原始路径沿用“两次 BFS 最长路径”：任取首像素 BFS 到最远点 a，再从 a BFS 到最远点 b，回溯 a→b。

### 1.3 候选生成

实际代码与实际元数据一致：

1. **仅对第一个骨架分量生成原始双 BFS 路径。** `original_comp_idx` 固定为 0，循环在 `ci == 0` 后 `break`；如果第一个分量不可生成，直接记录 `original_bfs_path_missing`，不会尝试后续分量。这与“最大骨架连通分量”的通常语义有差异，因为分量按 `cv2.connectedComponentsWithStats` 后的面积排序，但代码实现存在“首分量即原分量”的硬编码边界。
2. **对每个分量枚举 degree-1 端点对。** 每个端点对调用 NetworkX Dijkstra 最短路径；含环但没有 degree-1 端点的分量不会生成新路径。
3. **将原始双 BFS 路径作为候选加入。** 以正反向规范化后的像素序列去重。
4. **不跨分量连接。** 因此多分量病例不会形成“连接两个心脏主体”的完整路径，只在主分量内部选择。
5. **不搜索候选长度、覆盖率、曲率或分叉组合。** 候选生成是端点对最短路 + 原始路径的有限集合。

### 1.4 路径评分

对每条候选路径计算双侧距离比：

```text
q(x) = (D5(x) - D4(x)) / (D5(x) + D4(x) + eps)
t = 弧长 / 总弧长
m4 = median(q | t <= 0.20)
m5 = median(q | t >= 0.80)
M = max(0, -Spearman(t, q))
S = ((m4 - m5) / 2) * M * (L / Lmax)
```

选择规则是：先要求 `m4 > 0` 且 `m5 < 0`（或反向满足同一方向条件），再取 `S` 最大；同分优先原始 BFS；选中后首尾各裁剪 20%，再做 TLS。

评分包含三类因素：

- **端部方向正确性：** `m4 > 0`、`m5 < 0`，反映从 ID4 到 ID5 的端部距离顺序。
- **沿路径的单调性：** `-Spearman(t,q)`，奖励 q 随弧长总体下降。
- **路径长度归一化：** `L/Lmax`，只按当前候选集最长路径线性缩放，不设置最短覆盖比例。

### 1.5 为什么短路径会支配候选

短路径支配不是单一数值 bug，而是多个设计选择叠加：

1. **`L/Lmax` 是线性权重，不是资格门槛。** 极短路径即使只有 5–20 px，仍可获得正分；长度只影响幅度，不阻止入选。
2. **端部中位数只看首尾 20%。** 对极短端点段，20% 的窗口仍然落在局部端点附近，容易得到“端部符号正确”的 `m4`、`m5`，不需要覆盖完整两心之间的延展。
3. **`M` 只奖励 q 单调下降。** 短片段可以沿局部梯度形成较强的单调性，导致 `(m4-m5)/2 * M` 很大，足以抵消 `L/Lmax` 的线性折扣。
4. **候选集只有端点对最短路，没有“必须覆盖原始路径一定比例”的约束。** 一个分叉附近的短端点段和一个跨主体长路径具有同等的候选资格。
5. **TLS 对短路径不稳定。** 选中后 20% 裁剪使 13 px 路径的中段只剩几个像素；方向的抽样方差很大，容易产生 65°–83° 的跳变。

因此，“短路径支配”是**评分目标缺少整体覆盖约束**的直接结果，不是 A1 参数偶然选错。

### 1.6 22 例与 16 例的可复核性

**可以确认，不是从历史聊天补写。** 本次直接读取 `local/a1_path_selection/case_level.csv` 并用只读统计复核：

- `selected_path_changed == true`：**22/125**。
- 这 22 例中 `selected_path_len < 30 px`：**16 例**。
- 22 例的新路径长度中位 **13.28 px**，原路径长度中位 **105.46 px**。
- 22 例的新旧 TLS 绝对方向差中位 **65.23°**、P95 **83.03°**；绝对差 >45° 为 **15 例**。
- 全部 125 例中 `n_unique_paths` 中位 1、范围 1–7；`n_eligible_paths > 0` 为 **64 例**。
- 5 例 `n_endpoints == 1`，1 例骨架连通分量为 2，与报告一致。

报告的“16/22 把长路径替换成 <30 px 短段”在原始表中成立；但报告摘要写“90–159 px 的长路径”，原始表中 22 例原路径长度为 72.8–158.78 px，其中 16 例短替换对应的原路径范围应以逐例表为准。该措辞差异不影响核心结论，但正式引用时应使用“原路径中位约 105 px、范围 73–159 px”而非把所有改变病例都概括为 90–159 px。

### 1.7 A1 与 Skeleton-mid、B1、S2-2 的机制区别

| 方法 | 路径来源 | 改变的核心对象 | 是否解决多分量/环 | 主要失败 |
|---|---|---|---|---|
| 固定 Skeleton-mid | 固定走廊 → Skeletonize → 修剪 → 最大分量 → 两次 BFS | 无，仅提供基线 | 否，固定取最大分量 | 单一最长路径可能被外侧环/片段劫持 |
| A1-0 | 固定骨架 + 每分量 degree-1 端点最短路 + 原始 BFS | 只改“端点对选择” | 未解决；含环枚举不完整，不跨分量 | 短端点段替代长路径，端部符号不等于整体覆盖 |
| B1 λ-MST | 固定 Skeleton-mid 路径与中段索引不变 | 只改“中段切线估计/聚合” | 否 | 与 TLS 高度一致，未形成独立方向源 |
| S2-2 多尺度持久性 | 六个半径各自建骨架与路径，再做相邻尺度匹配和轨迹选择 | 改“半径集合 + 跨尺度轨迹” | 部分处理尺度偶然性，但不解决图拓扑 | 覆盖率下降，4 例无输出；轨迹选择依赖匹配门槛 |
| A1-0 的候选图 | 同一骨架的端点图 | 可提供“候选表示”基础 | 否 | 评分目标与路径完整性脱节 |

**关键区别：** A1 是“在已有骨架上选端点对”，B1 是“在已有路径上换切线估计”，S2-2 是“在多尺度路径之间选轨迹”。三者都没有重新定义骨架生成与完整主路径构造。Skeleton-mid Next 不能把 A1 换个评分函数重新启动，也不能把 B1 的 λ-MST 或 S2-2 的多尺度轨迹换名复用。

### 1.8 A1 已经解决与尚未解决的问题

**已解决/已确认：**

- 证明了固定 Skeleton-mid 的原始 BFS 路径在 A1 重算中逐例一致：路径长度差 0、中段 TLS 角差 0。
- 建立了可复现的八邻域骨架图、端点枚举、Dijkstra 最短路和双侧距离评分接口。
- 提供了“路径改变”“长度比”“新旧 TLS 跳变”“合格覆盖”等可审计的几何代理指标。
- 明确了 Pred Mask 上双侧距离顺序规则经常不成立：仅 64/125 有至少一条合格候选，原始路径自身合格仅 55/125。

**尚未解决：**

- 如何表示含分叉、环、多连通分量的完整骨架结构。
- 如何定义“覆盖两心之间整体延展”的路径资格，而不是局部端部符号。
- 如何在不读取医生角度的前提下，避免短片段和外侧环被高分选中。
- 如何把候选选择与最终临床 Card 方向评价分离，同时保持覆盖率。
- A1 没有正式角度评价，也没有进入 A1-1；其 Negative 结果不能被包装成路径选择有效性的证据。

---

## 2. 实验环境与依赖审计

### 2.1 Python

当前解释器：`/data1/ol/anaconda3/envs/xjx/bin/python`，Python **3.10.18**。只检查研究相关依赖，未执行完整 `pip freeze`。

| 依赖 | 状态 | 实测版本/说明 |
|---|---|---|
| numpy | 可用 | 2.2.5 |
| scipy | 可用 | 1.15.3 |
| opencv (`cv2`) | 可用 | 4.12.0 |
| scikit-image (`skimage`) | 可用 | 0.25.2 |
| networkx | 可用 | 3.4.2 |
| pandas | 可用 | 2.3.2 |
| shapely | **缺失** | `ModuleNotFoundError` |
| GDAL / osgeo | **缺失** | `ModuleNotFoundError` |
| psutil | 可用 | 7.1.3 |
| netCDF4 | **缺失** | `ModuleNotFoundError` |

**判断：** 第一批方法的二维图、距离变换、骨架化、Dijkstra、TLS、Voronoi 图都可由现有栈完成。Shapely 缺失会影响高-level 多边形几何/布尔运算；GDAL 与 netCDF4 不是本阶段必需。不得为此安装新包或下载大型仓库。

### 2.2 C++

| 依赖 | 状态 | 实测/说明 |
|---|---|---|
| g++ | 可用 | Ubuntu 12.3.0-1ubuntu1~22.04，C++17 可用 |
| CMake | 可用 | 3.25.0（Conda 环境内） |
| Boost | **系统头缺失，Conda 头可用** | `/data1/ol/anaconda3/include/boost/version.hpp`，BOOST_VERSION 1.82.0 |
| DGtal | **无系统安装，仅头文件快照** | `local/b1_lambda_mst/vendor/dgtal_headers/DGtal/base/Config.h` 记录 1.4.2；无 DGtal 库/CMake config |
| 现有 DGtal 工具 | 已编译 | `local/b1_lambda_mst/build/lmst2d_batch` 可执行；动态依赖只有 libstdc++/libm/libc，不是完整 DGtal 运行时 |
| 头文件语法检查 | 通过 | `g++ -std=c++17 -fsyntax-only -I vendor/dgtal_headers -I /data1/ol/anaconda3/include .../exampleLMST2D.cpp`，返回 0（有 Boost 弃用警告） |

**判断：** 当前 C++ 环境足以做 DGtal 头文件级原型和既有 LambdaMST 工具复现，但不是“安装了完整 DGtal 库”的环境。需要 DGtal 算法库、动态库或 CMake package 的方法不能假设可直接使用；也不应下载第三方项目。C++ 侧更适合做小规模几何核验，不适合本轮直接搭大规模新框架。

---

## 3. 七类方法迁移可行性

**统一边界：** 以下“可迁移”均指二维 Mask / Skeleton Graph 上的机制适配，不是原论文完整复现。项目已有文献综述提到的方法，不重复做全文综述；只判断与历史实验的实质重复性。

### 3.1 Medial Axis Transform

| 问题 | 判断 |
|---|---|
| 原始方法解决什么 | 用距离变换/最大内切圆中心轨迹描述形状内部中轴，保留半径与分支结构。 |
| 原始输入/依赖 | 二值形状或距离场；欧氏距离变换、边界/脊线提取；连续或离散中轴。 |
| 能否迁移到二维 Mask / Skeleton Graph | **可以，但必须作为“中轴表示”而非直接方向估计。** 对 ID6 走廊或 ID4/ID5 联合区域生成 medial axis，再用半径、分支显著性和路径段组织候选。 |
| 需要修改的核心机制 | 固定走廊上的 `skeletonize` 需替换为距离场中轴；增加边界噪声剪枝、分支显著性、环/多分量处理；不能把 medial axis 直接当 Card 轴。 |
| 当前环境能否直接实现 | **可以。** OpenCV distanceTransform + scikit-image/NetworkX 足够；不需要 Shapely/GDAL。 |
| 工程复杂度 | **中。** 距离场与骨架化接口简单，难点在中轴稳定性、分支剪枝和路径语义。 |
| 历史重复性 | **部分重复 M06-B 的二维 AOF/SAT。** M06-B 已在 GT 心腔掩膜上观察到中轴候选碎片化、无连续 medial chain；但它不是完整的 Medial Axis Transform，也没有在 ID6 走廊图上做多分支/多分量路径重建。 |
| 是否进入实验原型 | **是，但作为“中轴图 + 分层路径表示”的第一批，不是单独用 medial axis 输出方向。** 必须与 M06-B 的失败机制区分，并预注册“连续中轴链”成功条件。 |

### 3.2 APP2-inspired 层次化路径段与分支剪枝

| 问题 | 判断 |
|---|---|
| 原始方法解决什么 | 神经元追踪中，从局部图像块生成候选路径段，按层次组合、评分和剪枝，处理分支、交叉和长程连接。 |
| 原始输入/依赖 | 图像块/局部证据、候选段生成器、段间连接评分、分支剪枝策略；通常需要训练或手工特征。 |
| 能否迁移到二维 Mask / Skeleton Graph | **可以借鉴结构，不是复现。** 把骨架分解为 degree-2 路径段、分叉节点和环段，形成“段图”；在段级做覆盖、连续性和分支剪枝，而不是像素级端点最短路。 |
| 需要修改的核心机制 | 不用原始神经元图像网络；改为从 Skeleton Graph 压缩 degree-2 链，显式表示分叉/环；评分从局部图像证据改为 Mask 距离场/路径覆盖/曲率；保留层次化候选组合。 |
| 当前环境能否直接实现 | **可以。** NetworkX 图压缩与段级搜索足够；不需要 GPU 或深度学习框架。 |
| 工程复杂度 | **中。** 段图构造和剪枝规则需要设计，但可在合成图上验证。 |
| 历史重复性 | **低到中。** A1 有端点对候选，但没有 degree-2 路径压缩、段级层次组合和分支剪枝；S2-2 有跨尺度轨迹，但不是段图层次。不能把 A1 的端点枚举称为 APP2。 |
| 是否进入实验原型 | **是，优先级高。** 它直接对应“完整路径段表示”和“分叉/环处理”，与历史失败机制最匹配。 |

### 3.3 Curvature-Regularized Geodesic

| 问题 | 判断 |
|---|---|
| 原始方法解决什么 | 在测地线/最短路径目标中加入曲率或方向变化惩罚，避免路径穿过不合理的急弯或外轮廓。 |
| 原始输入/依赖 | 标量场/栅格图、边权、曲率或方向状态；常用 FMM、Dijkstra 或动态规划。 |
| 能否迁移到二维 Mask / Skeleton Graph | **可以。** 在骨架图或走廊栅格上增加“方向变化/曲率”状态，求带曲率惩罚的完整路径；不能只换 TLS。 |
| 需要修改的核心机制 | 从纯距离最短路改为带方向状态的路径搜索；需要定义曲率离散化、端点/起止条件、状态空间规模；必须避免退化为 OLG 的固定方向切片。 |
| 当前环境能否直接实现 | **Python 小规模可以**（NetworkX/NumPy/SciPy）；大规模需要 C++ FMM，当前只有头文件级 DGtal，完整库不可假设。 |
| 工程复杂度 | **中到高。** 二维状态图可控，但曲率离散与路径完整性验证复杂；若扩到方向提升空间则接近 OLG 的工程风险。 |
| 历史重复性 | **与 OLG-0 有实质相邻风险。** OLG-0 已在 `(x,y,θ,scale)` 做四维 FMM，当前实现退化为固定尺度/固定方向切片；若新方法只是给 Skeleton-mid 加曲率惩罚，需证明不是同一路径搜索的改名。 |
| 是否进入实验原型 | **有条件进入。** 先做二维骨架图上的曲率惩罚，不进入四维提升；必须先声明与 OLG-0 的差异（无尺度维、无方向提升、目标是骨架图路径而非图像测地线），否则不立新项目。 |

### 3.4 MHT-inspired 多假设路径

| 问题 | 判断 |
|---|---|
| 原始方法解决什么 | 多假设跟踪中维护多条候选轨迹，用证据累积、分支/剪枝和延迟决策处理歧义与漏检。 |
| 原始输入/依赖 | 观测序列/检测、运动模型、假设树、评分与剪枝；原始多为时序跟踪，不是单张静态 Mask。 |
| 能否迁移到二维 Mask / Skeleton Graph | **可以借鉴“保留多个完整路径假设”，但不是原算法复现。** 将骨架段图上的多条完整路径作为假设，按覆盖、连通、分叉/环一致性评分，最后做确定性选择或质量分层。 |
| 需要修改的核心机制 | 去掉时序运动模型；用静态骨架图的段连接与几何证据替代观测序列；必须固定假设数量/剪枝规则，避免用医生角度挑假设。 |
| 当前环境能否直接实现 | **可以。** NetworkX/NumPy 足够做小规模假设枚举和评分。 |
| 工程复杂度 | **中。** 假设组合可能爆炸，需要预注册上限和剪枝。 |
| 历史重复性 | **与 A1 的“多候选端点路径”表面相似，但机制不同。** A1 是单次端点对评分；MHT 强调多假设保留、证据累积和延迟决策。若只把 A1 的候选列表改名为假设，属于重复，不允许。 |
| 是否进入实验原型 | **第二批，不作为第一批首发。** 先完成段图和完整路径表示，再在其上做多假设；否则会重复 A1 的候选空间缺陷。 |

### 3.5 Numgeo-inspired Voronoi 骨架

| 问题 | 判断 |
|---|---|
| 原始方法解决什么 | 用 Voronoi 图/多边形中轴构造区域中心线，处理多边形内部结构和边界邻近关系。 |
| 原始输入/依赖 | 多边形/点集、Voronoi 图、几何谓词；常依赖计算几何库。 |
| 能否迁移到二维 Mask / Skeleton Graph | **可以。** 将 ID6 走廊或心脏区域边界离散为多边形，构造 Voronoi 图，取内部边作为中心线候选；再用图结构处理分叉/环。 |
| 需要修改的核心机制 | 从连续多边形 Voronoi 改为栅格/离散边界近似；处理边界采样、开口区域、非简单多边形；需与 GVD（两区域等距）区分。 |
| 当前环境能否直接实现 | **部分可以。** SciPy `Voronoi` 可用于点集；Shapely 缺失会影响多边形布尔/裁剪；可用 NumPy/OpenCV 做栅格近似，但精度与工程成本需验证。 |
| 工程复杂度 | **中。** 点集 Voronoi 简单，稳定多边形裁剪和内部边筛选较难。 |
| 历史重复性 | **与 P1/P2 的 GVD 有概念邻近但对象不同。** P1/P2 是 ID4/ID5 共享边界的等距轨迹/质量代理；Numgeo-inspired 是单区域/走廊边界的 Voronoi 中心线。若只重算 GVD，属于重复；必须明确输入是多边形边界而非两区域距离等值线。 |
| 是否进入实验原型 | **是，但排在 Medial Axis/APP2 之后。** 先用合成多边形验证 Voronoi 内部边与环处理，再考虑真实 Mask。 |

### 3.6 Discrete Morse

| 问题 | 判断 |
|---|---|
| 原始方法解决什么 | 用离散 Morse 理论简化复形上的梯度流，保留临界点/拓扑结构，去除噪声。 |
| 原始输入/依赖 | 离散复形/栅格、Morse 函数、梯度向量场、临界点配对；实现通常需要专门拓扑库。 |
| 能否迁移到二维 Mask / Skeleton Graph | **概念上可以，但当前不作为路径生成器。** 可用于简化骨架图的拓扑噪声，但不会自动给出 Card 中段路径。 |
| 需要修改的核心机制 | 需要构造 Morse 函数、离散梯度、临界点合并；与现有 8 邻域骨架图不直接兼容。 |
| 当前环境能否直接实现 | **不建议。** 无现成离散 Morse 库；DGtal 只有头文件快照，完整拓扑工具不可假设；自行实现复杂度高。 |
| 工程复杂度 | **高。** |
| 历史重复性 | **与 M06 的拓扑简化概念相邻，但没有已完成的 Discrete Morse 实现。** 不能因为“拓扑”二字就视为重复；但也不能把普通骨架修剪称为 Discrete Morse。 |
| 是否进入实验原型 | **否。** 当前价值主要是拓扑清理，不是完整路径构造；投入产出比低。 |

### 3.7 Laplacian Graph Contraction

| 问题 | 判断 |
|---|---|
| 原始方法解决什么 | 通过图拉普拉斯/谱聚类或边收缩，把稠密图压缩为更粗的结构，保留全局连接关系。 |
| 原始输入/依赖 | 图、拉普拉斯矩阵、特征分解或收缩规则；谱方法需要线性代数。 |
| 能否迁移到二维 Mask / Skeleton Graph | **可以用于骨架图压缩，但不能单独解决跨分量/环路径。** 可把 degree-2 链、短分支收缩为段图；方向仍需后续路径定义。 |
| 需要修改的核心机制 | 需要定义收缩代价、保留分叉/环、避免把两个心脏组件错误合并；谱方法对不连通图呈块对角，不能自动表达跨组件关系。 |
| 当前环境能否直接实现 | **可以。** SciPy/NumPy/NetworkX 可做小图收缩与谱分析。 |
| 工程复杂度 | **中。** |
| 历史重复性 | **与 A1 的图端点枚举不同，但与 M06 的谱几何概念邻近。** 历史综述已指出 ID4/ID5 不连通时 Laplacian 块对角、不能自动表达跨组件关系；没有已完成的 Laplacian 路径重建实现。 |
| 是否进入实验原型 | **否，至少不作为第一批。** 它更适合作为 Phase 1 的图压缩辅助工具，而不是独立 Card 路径方法；单独上线容易变成“图算法换名”。 |

---

## 4. 历史重复性审计

### 4.1 明确不得重启

以下历史路线在本轮只作为约束，不重新启动：

- CA-1～CA-4：双区域独立形态与联合形态。
- P0：ID4/ID5 共享边界不可行。
- P1/P2：GVD 等距轨迹与质量代理。
- M01～M05：Radon、Fourier、组件分解、高阶投影。
- M-Bridge、BFA-0、CSAP-M0：中孕解剖结构迁移与方向预测。
- S2-1：自适应半径。
- S2-2：多尺度持久性。
- B1：λ-MST 全局方向聚合，已终止。
- OLG-0：四维 FMM 工程可行性已验证，但未形成独立方向源。

### 4.2 与七类方法的边界

| 方法 | 历史关系 | 结论 |
|---|---|---|
| Medial Axis | M06-B 二维 AOF/SAT 观察到中轴碎片化；不是完整 MAT | 可做，但必须解决连续中轴链与分支表示；不能把 M06-B 的结果当成 MAT 已证伪 |
| APP2-inspired | 无已完成实现；A1 只有端点对枚举 | 可做，机制上是新的段图层次组织 |
| Curvature-Regularized Geodesic | OLG-0 是四维方向提升 FMM；S2-3 曾列为后续方向但未完成 | 可做二维骨架图版本；若进入四维或固定方向切片，需先证明与 OLG 不同 |
| MHT-inspired | A1 有多候选但无假设树/延迟决策 | 可做，但必须在 APP2/段图之后，避免重复 A1 候选空间 |
| Numgeo-inspired Voronoi | P1/P2 是 GVD；M06-B 是 AOF 中轴 | 可做单区域/多边形边界 Voronoi；不能重算 GVD 后改名 |
| Discrete Morse | 无已完成实现；M06 只有拓扑概念 | 概念上不重复，但当前不作为路径生成器 |
| Laplacian Contraction | 无已完成实现；M06 谱几何综述指出不连通限制 | 可做图压缩辅助，不作为独立主方法 |

---

## 5. 尚未解决的问题与限制

1. **A1 的原报告与原始表存在一处措辞差异：** 摘要写“90–159 px 长路径”，原始表显示 72.8–158.78 px。核心 22/16 结论不变，但正式引用应使用原始表范围。
2. **A1 原始双 BFS 只从一个分量生成：** 代码固定 `original_comp_idx=0` 并在该分量后 `break`，不是“遍历所有分量后取最大”的显式逻辑。该边界未在报告中单独强调，后续不能把 A1 当作多分量完整实现。
3. **A1 的 5 例单端点含环骨架未解决：** 当前只枚举 degree-1 端点对，环上的分支组合没有候选；新路线必须在 Phase 1 明确环表示。
4. **C++ DGtal 不是完整安装：** 只有头文件快照与既有可执行文件；若新方法依赖 DGtal 库/CMake package，当前环境不能直接假设可用。
5. **Shapely 缺失：** Numgeo-inspired 的多边形裁剪与鲁棒几何需要先做栅格近似或确认不依赖 Shapely；不得擅自安装。
6. **没有新的文献全文审计：** 本报告只复核项目已有综述和实验记录，未下载论文或代码；因此“原论文复现”标签一律不成立，具体实现细节需在原型前另行核对。
7. **A1 没有 Card MAE：** 本轮不能对 A1 的临床效果下结论；其失败是几何/候选机制失败，不是临床终点评价。

---

## 6. 建议的第一批优先级

| 优先级 | 方法 | 理由 | 进入条件 |
|---|---|---|---|
| P1 | APP2-inspired 段图层次路径 | 直接解决 A1 的端点空间缺陷；显式表示分叉/环/路径段 | 先在合成图验证段压缩与剪枝 |
| P1 | Medial Axis Transform | 改变骨架生成机制，提供半径/分支信息 | 先验证连续中轴链与稳定性 |
| P1 | Curvature-Regularized Geodesic | 用整体曲率约束替代短段局部评分 | 限二维骨架图，不进入四维 OLG 空间 |
| P2 | Numgeo-inspired Voronoi 骨架 | 提供不同中心线构造，适合多边形/边界输入 | 先做合成多边形与栅格近似 |
| P2 | MHT-inspired 多假设 | 在段图完成后保留多完整路径假设 | 必须有假设上限与预注册剪枝 |
| 不进入 | Discrete Morse | 工程复杂度高，主要解决拓扑清理而非路径构造 | 暂不立原型 |
| 不进入 | Laplacian Contraction | 可做图压缩辅助，但不是独立路径方法；不连通图有限制 | 仅作为 Phase 1 工具评估 |

**不迁移的方法：** Discrete Morse、Laplacian Graph Contraction 本轮不进入实验原型；Numgeo 与 MHT 不作为第一批首发，必须先有段图/合成图验证。所有方法均不得以“原论文复现”名义立项。

---

## 7. 证据索引

- `scripts/card_axis_skeleton_path_selection_a1.py`
- `local/a1_path_selection/case_level.csv`、`summary.csv`、`metadata.json`（local，不入 Git）
- `reports/card_axis_skeleton_path_selection_a1_feasibility_v1.md`
- `docs/project/03_EXPERIMENT_LOG.md`、`docs/project/04_DECISION_LOG.md`
- `reports/card_axis_historical_method_audit_v1.md`
- `reports/card_axis_skeleton_mid_failure_case_audit_v1.md`
- `reports/card_axis_pred_mask_topological_quality_audit_v1.md`
- `reports/card_axis_lambda_mst_b1_feasibility_v1.md`、`reports/card_axis_lambda_mst_b1_geometry_comparison_v1.md`
- `reports/card_axis_multiscale_persistence_v1.md`、`reports/card_axis_adaptive_radius_v1.md`
- `reports/card_axis_orientation_lifted_geodesic_feasibility_v1.md`
- `reports/card_axis_M06_cross_domain_methods_v1.md`
- `reports/card_axis_cross_domain_geometric_methods_literature_review_v1.md`
- `local/b1_lambda_mst/vendor/dgtal_headers/DGtal/base/Config.h`（local，不入 Git）
