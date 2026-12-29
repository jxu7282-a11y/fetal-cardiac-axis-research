# SEL-L + Hull Reference 外部评价（853 例）及 Skeleton-mid / Midpoint-TLS 组合评价 v1

**日期：** 2026-12-29
**范围：** 仅使用既有 External 853 预测（E0-R / SEL-L，五折 `checkpoint_best.pth` ensemble，`--disable_tta`）；不训练、不重新推理、不调参、不修改历史结果；CPU-only，GPU 使用 0。
**数据：** Multicenter 442 + Prospective 411 = External 853；Retrospective 621 仅用于实现一致性校验。
**主报告：** 本文件（`reports/sel_l_hull_reference_external_evaluation_v1.md`）
**脚本：** `scripts/86_eval_sel_l_hull_reference_external.py`（复用 `scripts/84_eval_sel_l_external_dual_postprocessing.py` 的冻结评价函数与既有 Card 结果）
**产物：** `local/sel_l_hull_reference_external_evaluation_v1/{summary.json, case_level_external_with_hull.csv, paired_bootstrap_hull.csv}`（gitignored）

---

## 0. Executive Summary（三个问题的直接回答）

1. **Hull 在 External 853 上是否优于 B0？——是。**
   - SEL-L：Reference MAE **2.812° → 2.582°**（Δ `−0.230°`，95% CI `[−0.314, −0.144]`，q=0.0003，改善 509 / 恶化 344）。
   - E0-R：`2.682° → 2.478°`（Δ `−0.204°`，CI `[−0.285, −0.121]`，q=0.0003）。
   - 分队列一致：Multicenter SEL-L `3.054→2.848`（−0.206），Prospective `2.551→2.297`（−0.255）。
2. **SEL-L + Hull 是否改善 Reference 和 Full Angle？——是，且在两队列方向一致。**
   - SEL-L Hull 相对 SEL-L B0 的全角改善：Skeleton-mid `−0.195°`（CI `[−0.283, −0.107]`，q=0.0006）、Midpoint-TLS `−0.273°`（CI `[−0.361, −0.183]`，q=0.0003）、OBB `−0.246°`（CI `[−0.333, −0.159]`，q=0.0003）。
   - 需注意：SEL-L 自身相对 E0-R 在 Reference 上仍是负迁移（Hull 下 `+0.104°`，CI `[−0.006, +0.274]`，q=0.318）；因此**增益来自 Hull，而非 SEL-L**。
3. **Hull 与 Skeleton-mid 还是 Midpoint-TLS 组合更好？——Skeleton-mid。**
   - SEL-L + Hull：Skeleton-mid Full MAE **3.047°** vs Midpoint-TLS **3.118°**，配对 Δ（SkeletonMid − TLS）`−0.109°`，CI `[−0.210, −0.012]`，q=0.047（E0-R 同样 −0.114°，q=0.047）。
   - 两队列均一致：Multicenter SEL-L 3.280 vs 3.306；Prospective SEL-L 2.796 vs 2.917。
   - **最终推荐组合：SEL-L (或 E0-R) + Skeleton-mid Card + Hull Reference = 最优 Full Angle（External 3.047° / E0-R 3.110°）。**

**与医生对照（External 853）：** SEL-L + Skeleton-mid + Hull 的 Full Angle 误差优于三位高年资医生个体（Δ=AI−医生 `−0.50/−0.43/−0.46°`，p≤0.0004），与三人组共识的差异为 `+0.149°`（CI `[−0.055, +0.354]`，p=0.154，**不再显著劣于共识**）；B0 版本对共识为 `+0.344°`（CI `[+0.133, +0.555]`，p=0.0008，显著更差）。Midpoint-TLS + Hull 对共识仍显著更差（`+0.230°`，p=0.032）。医生仅有 Full Angle，无医生单轴标注；**不得**据此宣称单轴（Card/Reference）优于医生。

---

## 1. 协议与实现一致性核查

| 项目 | 结论 |
|---|---|
| Hull 定义 | 冻结实现 `experiments/SEL_L_REFERENCE/geometry.py::anchor_candidates(...)["hull_centroid"]`：对最大 8-连通域取 `cv2.convexHull`，用 `cv2.moments` 的**凸包面积质心**（非顶点均值）；Reference 轴 = ID6 凸包质心 → ID1 凸包质心（`anchor_axis_from_points`），角度 ∈ [0°,180°) |
| Retrospective 621 一致性 | 复算 SEL-L Hull Reference MAE = **2.2677128642888302°**（冻结值 2.2677128642888307，差 <1e-15）；B0 = 2.5242° ✓ |
| 外部预测来源 | 复用 `local/sel_l_external_dual_postprocessing/external_preds/{E0R,SELL}_ensemble_best_notta/`（各 853 PNG；五折 `checkpoint_best` ensemble，`--disable_tta`） |
| 既有 Card 结果 | 直接复用 `local/sel_l_external_dual_postprocessing/evaluation/case_level_external.csv` 中冻结的 Skeleton-mid / Midpoint-TLS / OBB 轴，未重算、未改动 |
| 无效病例 | Hull 在 853 例上全部有效（0 缺失 ID1/ID6、0 退化）；无静默回退 B0。Midpoint-TLS 原有无效病例保留（E0-R 844/853；SEL-L 847/853） |
| 统计口径 | UID 配对 Bootstrap 10,000 次、seed 42、共同有效 UID、95% CI、原始 p 值、BH q 值；Acc@5/7 采用严格 `<5/<7` |
| 未触碰 | 无训练、无 GPU、无新推理、无外部调参；未修改历史预测/报告；未触碰其他任务的未提交文件与 UU 冲突 |

---

## 2. Reference Axis：B0 vs Hull（按队列）

有效 N：Hull 全部 853/853（无效率 0%）；B0 853/853。

| 队列 | 模型 | 方法 | MAE | MedAE | P90 | P95 | Acc@5 | Acc@7 | >5° | >10° | >20° |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Multicenter 442 | E0-R | B0 | 2.810 | 2.373 | 5.518 | 6.652 | 0.864 | 0.955 | 60 | 3 | 0 |
| Multicenter 442 | E0-R | **Hull** | **2.647** | 2.261 | 5.187 | 6.305 | 0.885 | 0.959 | 51 | 3 | 0 |
| Multicenter 442 | SEL-L | B0 | 3.054 | 2.591 | 5.609 | 7.224 | 0.857 | 0.948 | 63 | 5 | 1 |
| Multicenter 442 | SEL-L | **Hull** | **2.848** | 2.329 | 5.307 | 6.995 | 0.887 | 0.948 | 50 | 4 | 1 |
| Prospective 411 | E0-R | B0 | 2.545 | 2.413 | 4.750 | 5.562 | 0.917 | 0.983 | 34 | 2 | 0 |
| Prospective 411 | E0-R | **Hull** | **2.296** | 2.026 | 4.298 | 5.263 | 0.939 | 0.985 | 25 | 1 | 0 |
| Prospective 411 | SEL-L | B0 | 2.551 | 2.407 | 4.818 | 5.540 | 0.910 | 0.983 | 37 | 2 | 0 |
| Prospective 411 | SEL-L | **Hull** | **2.297** | 2.083 | 4.499 | 5.309 | 0.934 | 0.988 | 27 | 1 | 0 |
| External 853 | E0-R | B0 | 2.682 | 2.388 | 5.176 | 6.131 | 0.890 | 0.968 | 94 | 5 | 0 |
| External 853 | E0-R | **Hull** | **2.478** | 2.097 | 4.858 | 5.684 | 0.911 | 0.972 | 76 | 4 | 0 |
| External 853 | SEL-L | B0 | 2.812 | 2.454 | 5.252 | 6.285 | 0.883 | 0.965 | 100 | 7 | 1 |
| External 853 | SEL-L | **Hull** | **2.582** | 2.193 | 4.905 | 5.798 | 0.910 | 0.967 | 77 | 5 | 1 |

**配对（Hull − B0，Reference，负数=改善）：**

| 队列 | 模型 | Δ | 95% CI | p | q (BH) | 改善/恶化 |
|---|---|---:|---|---:|---:|---|
| Multicenter | E0-R | −0.163 | [−0.289, −0.036] | 0.0108 | 0.0123 | 257 / 185 |
| Multicenter | SEL-L | −0.206 | [−0.342, −0.073] | 0.0026 | 0.0033 | 259 / 183 |
| Prospective | E0-R | −0.249 | [−0.351, −0.147] | 0.0002 | 0.0003 | 247 / 164 |
| Prospective | SEL-L | −0.255 | [−0.356, −0.152] | 0.0002 | 0.0003 | 250 / 161 |
| External | E0-R | −0.204 | [−0.285, −0.121] | 0.0002 | 0.0003 | 504 / 349 |
| External | SEL-L | −0.230 | [−0.314, −0.144] | 0.0002 | 0.0003 | 509 / 344 |

---

## 3. Full Angle：8 组合矩阵（Card × Reference）

有效 N：Skeleton-mid 与 OBB 均为全量（442/411/853）；Midpoint-TLS 保留原有无效（Multicenter E0-R 435/442、SEL-L 437/442；Prospective E0-R 409/411、SEL-L 410/411；External E0-R 844/853、SEL-L 847/853），**无效病例保留在总分母并单独报告有效 N**。

### 3.1 Multicenter 442

| Card | Reference | E0-R MAE | SEL-L MAE | E0-R P95 | SEL-L P95 | E0-R Acc@5 | SEL-L Acc@5 | E0-R >10° | SEL-L >10° |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| OBB | B0 | 3.931 | 4.023 | 10.456 | 9.995 | 0.710 | 0.686 | 23 | 22 |
| OBB | Hull | 3.754 | 3.759 | 10.285 | 9.723 | 0.758 | 0.729 | 24 | 22 |
| Skeleton-mid | B0 | 3.526 | 3.466 | 8.859 | 8.588 | 0.769 | 0.765 | 11 | 14 |
| **Skeleton-mid** | **Hull** | **3.366** | **3.280** | 8.615 | 8.402 | 0.785 | 0.787 | 14 | 13 |
| Midpoint-TLS | B0 | 3.519 | 3.584 | 8.630 | 8.764 | 0.745 | 0.746 | 9 | 14 |
| Midpoint-TLS | Hull | 3.367 | 3.306 | 8.161 | 7.781 | 0.789 | 0.787 | 8 | 8 |

### 3.2 Prospective 411

| Card | Reference | E0-R MAE | SEL-L MAE | E0-R P95 | SEL-L P95 | E0-R Acc@5 | SEL-L Acc@5 | E0-R >10° | SEL-L >10° |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| OBB | B0 | 3.315 | 3.367 | 7.933 | 8.072 | 0.774 | 0.762 | 9 | 7 |
| OBB | Hull | 3.067 | 3.141 | 7.475 | 7.291 | 0.815 | 0.805 | 7 | 3 |
| Skeleton-mid | B0 | 3.035 | 3.002 | 6.858 | 6.873 | 0.803 | 0.813 | 2 | 1 |
| **Skeleton-mid** | **Hull** | **2.835** | **2.796** | 6.259 | 6.356 | 0.849 | 0.861 | 2 | 1 |
| Midpoint-TLS | B0 | 3.181 | 3.184 | 7.148 | 7.006 | 0.785 | 0.788 | 4 | 3 |
| Midpoint-TLS | Hull | 2.912 | 2.917 | 6.731 | 6.910 | 0.839 | 0.827 | 2 | 2 |

### 3.3 External 853

| Card | Reference | E0-R MAE | SEL-L MAE | E0-R P95 | SEL-L P95 | E0-R Acc@5 | SEL-L Acc@5 | E0-R >10° | SEL-L >10° |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| OBB | B0 | 3.634 | 3.707 | 9.079 | 8.935 | 0.741 | 0.722 | 32 | 29 |
| OBB | Hull | 3.423 | 3.461 | 8.913 | 8.515 | 0.785 | 0.766 | 31 | 25 |
| Skeleton-mid | B0 | 3.289 | 3.242 | 8.126 | 7.899 | 0.785 | 0.788 | 13 | 15 |
| **Skeleton-mid** | **Hull** | **3.110** | **3.047** | 7.498 | 7.155 | 0.816 | 0.823 | 16 | 14 |
| Midpoint-TLS | B0 | 3.355 | 3.390 | 8.086 | 7.880 | 0.764 | 0.766 | 13 | 17 |
| Midpoint-TLS | Hull | 3.146 | 3.118 | 7.425 | 7.416 | 0.813 | 0.806 | 10 | 10 |

### 3.4 Card Axis（参考，冻结结果，未改动）

| 队列 | 模型 | Skeleton-mid MAE | Midpoint-TLS MAE | Skeleton-mid 有效 | Midpoint-TLS 有效 |
|---|---|---:|---:|---:|---:|
| Multicenter 442 | E0-R | 2.913 | 2.758 | 442 | 435 |
| Multicenter 442 | SEL-L | 2.737 | 2.656 | 442 | 437 |
| Prospective 411 | E0-R | 2.448 | 2.453 | 411 | 409 |
| Prospective 411 | SEL-L | 2.377 | 2.504 | 411 | 410 |
| External 853 | E0-R | 2.689 | 2.610 | 853 | 844 |
| External 853 | SEL-L | 2.564 | 2.582 | 853 | 847 |

---

## 4. 配对统计（Bootstrap 10,000，seed 42，BH 校正）

### A. Hull vs B0（同模型、同 Card）

| 队列 | 模型 | 指标 | Δ (Hull−B0) | 95% CI | p | q | 改善/恶化 |
|---|---|---|---:|---|---:|---:|---|
| Multicenter | E0-R | Full SkeletonMid | −0.160 | [−0.291, −0.030] | 0.0164 | 0.0171 | 251 / 191 |
| Multicenter | SEL-L | Full SkeletonMid | −0.186 | [−0.320, −0.051] | 0.0070 | 0.0084 | 243 / 199 |
| Multicenter | SEL-L | Full MidpointTLS | −0.278 | [−0.415, −0.137] | 0.0004 | 0.0006 | 260 / 177 |
| Prospective | E0-R | Full SkeletonMid | −0.199 | [−0.314, −0.088] | 0.0006 | 0.0008 | 235 / 176 |
| Prospective | SEL-L | Full SkeletonMid | −0.206 | [−0.319, −0.097] | 0.0004 | 0.0006 | 239 / 172 |
| Prospective | SEL-L | Full MidpointTLS | −0.267 | [−0.378, −0.158] | 0.0002 | 0.0003 | 249 / 161 |
| External | E0-R | Full SkeletonMid | −0.179 | [−0.265, −0.093] | 0.0002 | 0.0003 | 486 / 367 |
| External | SEL-L | Full SkeletonMid | −0.195 | [−0.283, −0.107] | 0.0004 | 0.0006 | 482 / 371 |
| External | SEL-L | Full MidpointTLS | −0.273 | [−0.361, −0.183] | 0.0002 | 0.0003 | 509 / 338 |
| External | SEL-L | Full OBB | −0.246 | [−0.333, −0.159] | 0.0002 | 0.0003 | 509 / 344 |

（全部 A 类 24 项比较均通过 BH q<0.05；完整列表见 `paired_bootstrap_hull.csv`。）

### B. SEL-L vs E0-R（同 Card、同 Reference）

| 队列 | Reference | 指标 | Δ (SELL−E0R) | 95% CI | p | q | 改善/恶化 |
|---|---|---|---:|---|---:|---:|---|
| Multicenter | Hull | Reference | +0.201 | [−0.006, +0.527] | 0.066 | 0.311 | 210 / 232 |
| Prospective | Hull | Reference | +0.000 | [−0.050, +0.051] | 0.989 | 0.990 | 210 / 201 |
| External | Hull | Reference | +0.104 | [−0.006, +0.274] | 0.078 | 0.318 | 420 / 433 |
| External | Hull | Full SkeletonMid | −0.063 | [−0.183, +0.050] | 0.276 | 0.650 | 413 / 440 |
| External | Hull | Full MidpointTLS | −0.072 | [−0.172, +0.025] | 0.154 | 0.509 | 435 / 406 |
| External | Hull | Full OBB | +0.038 | [−0.085, +0.170] | 0.546 | 0.757 | 399 / 454 |
| External | B0 | Reference | +0.129 | [+0.015, +0.301] | 0.017 | 0.163 | 406 / 447 |

**结论：** SEL-L 在 Reference 上仍呈负迁移（B0 下 External `+0.129°` 显著；Hull 下 `+0.104°` 不显著）；在 Hull + Skeleton-mid 下 Full Angle 点估计 SEL-L 略优（`−0.063°`）但 CI 跨 0；**无任何 B 类比较通过 BH 校正（最小 q=0.163）**。不能宣称 SEL-L 优于 E0-R。

### C. Skeleton-mid vs Midpoint-TLS（同模型、同 Reference）

| 队列 | 模型 | Reference | Δ (SkeletonMid−TLS) | 95% CI | p | q | 改善/恶化 |
|---|---|---|---:|---|---:|---:|---|
| Multicenter | SEL-L | Hull | −0.097 | [−0.259, +0.051] | 0.215 | 0.215 | 209 / 228 |
| Prospective | SEL-L | Hull | −0.122 | [−0.241, −0.004] | 0.042 | 0.064 | 200 / 210 |
| External | E0-R | Hull | −0.114 | [−0.212, −0.013] | 0.026 | 0.047 | 436 / 408 |
| External | SEL-L | Hull | −0.109 | [−0.210, −0.012] | 0.027 | 0.047 | 409 / 438 |
| External | SEL-L | B0 | −0.183 | [−0.296, −0.080] | 0.0004 | 0.0048 | 437 / 410 |
| External | E0-R | B0 | −0.134 | [−0.235, −0.029] | 0.015 | 0.044 | 449 / 395 |

**结论：** 在 External 上 Skeleton-mid 显著优于 Midpoint-TLS（两种模型、两种 Reference，q<0.05）；Multicenter 方向一致但不显著；Prospective SEL-L+Hull 显著（p=0.042，q=0.064）。**推荐 Skeleton-mid。**

---

## 5. 与高年资医生的 Full Angle 对照（External 853）

医生：D7/D8/D9；`high_consensus` = 三人均值。Δ = AI − 医生（负值 = AI 误差更小）。医生无单轴标注，**不做医生 Card/Reference 比较**。

| AI 组合 | vs D7 | vs D8 | vs D9 | vs 三人个体均值 | vs 三人共识 |
|---|---|---|---|---|---|
| **SEL-L + Skeleton-mid + Hull** | −0.500 [−0.733,−0.266] p=0.0002 | −0.425 [−0.669,−0.184] p=0.0004 | −0.457 [−0.699,−0.219] p=0.0002 | −0.461 [−0.661,−0.262] p=0.0002 | **+0.149 [−0.055,+0.354] p=0.154（与共识持平）** |
| SEL-L + Midpoint-TLS + Hull | −0.418 [−0.660,−0.179] p=0.0004 | −0.335 [−0.587,−0.082] p=0.0094 | −0.390 [−0.631,−0.149] p=0.0024 | −0.381 [−0.584,−0.181] p=0.0008 | +0.230 [+0.019,+0.439] p=0.032（仍劣于共识） |
| SEL-L + Skeleton-mid + B0（对照） | −0.305 [−0.546,−0.066] p=0.0118 | −0.229 [−0.481,+0.018] p=0.070 | −0.261 [−0.514,−0.019] p=0.032 | −0.265 [−0.471,−0.061] p=0.0094 | +0.344 [+0.133,+0.555] p=0.0008（劣于共识） |
| E0-R + Skeleton-mid + Hull | −0.437 [−0.678,−0.191] p=0.0008 | −0.362 [−0.616,−0.110] p=0.0058 | −0.393 [−0.653,−0.142] p=0.0036 | −0.397 [−0.609,−0.184] p=0.0010 | +0.212 [−0.003,+0.433] p=0.054 |

**解读：** Hull 使 AI 与高年资医生共识的差距从 `+0.344°`（显著）缩小到 `+0.149°`（不显著），同时仍显著优于医生个体；Midpoint-TLS 未达到该水平。**不得外推为“AI 优于医生共识”。**

---

## 6. 解释与限制

1. **Hull 在两个外部队列均改善 Reference**（Multicenter −0.206°、Prospective −0.255°，SEL-L；全部 q<0.05）——与 Retrospective（2.5242→2.2677）方向一致，且这是**无需训练的几何估计器**。
2. **SEL-L + Hull 改善 Full Angle**（Skeleton-mid 下 −0.195°；Midpoint-TLS 下 −0.273°），两队列方向一致且均通过 BH。
3. **SEL-L 本身仍不是收益来源**：Reference 上呈负迁移（B0 `+0.129°`，Hull `+0.104°`），Full Angle 上 SEL-L 与 E0-R 在 Hull+Skeleton-mid 下无显著差异（q=0.65）。
4. **Skeleton-mid 比 Midpoint-TLS 更适合与 Hull 组合**（External −0.109°/−0.114°，q=0.047），且有效率更高（853/853 vs 847/853）。
5. **队列差异**：Multicenter 的绝对误差更高（Hull+Skeleton-mid SEL-L 3.280° vs Prospective 2.796°），但两份队列的 Hull 增益方向一致；Prospective 的 Midpoint-TLS 与 Skeleton-mid 差异更大（−0.122°，q=0.064）。
6. **限制：**
   - Hull 是固定的几何后处理，不是可学习模块；其 Reference 误差（External 2.582° SEL-L / 2.478° E0-R）仍高于 Retrospective 的 2.2677°，说明外部队列的几何残差更高。
   - Midpoint-TLS 有 6–9 例无效（保留在总分母），OBB/Skeleton-mid/Hull 无无效。
   - 医生对照仅有 Full Angle，且共识为三人均值（非独立金标准）；不能做医生单轴比较。
   - 本评价为外部回顾性评价（既有 853 预测），非前瞻性注册试验；SEL-L 的历史选择偏倚仍在。
   - 本轮未更新 `docs/project/03_EXPERIMENT_LOG.md` / `reports/experiment_archive_index_v1.md`：这两个文件存在其他任务尚未提交的修改（staged），为避免混入而未触碰。

---

## 7. 复现命令与文件

```bash
CUDA_VISIBLE_DEVICES='' PYTHONPATH=. python3 scripts/86_eval_sel_l_hull_reference_external.py
```

- 脚本：`scripts/86_eval_sel_l_hull_reference_external.py`
- 汇总：`local/sel_l_hull_reference_external_evaluation_v1/summary.json`
- 病例级：`local/sel_l_hull_reference_external_evaluation_v1/case_level_external_with_hull.csv`
- 配对表：`local/sel_l_hull_reference_external_evaluation_v1/paired_bootstrap_hull.csv`
- 输入（只读复用）：`local/sel_l_external_dual_postprocessing/external_preds/{E0R,SELL}_ensemble_best_notta/`（853×2）、`local/sel_l_external_dual_postprocessing/evaluation/case_level_external.csv`、`local/phase0/fixed_gt_v1.csv`、`local/doctor_audit/doctor_full_angle_png_only.csv`

**一致性校验：** Retrospective 621 SEL-L Hull Reference MAE 复算 `2.2677128642888302°`（冻结 `2.2677°`）与 B0 `2.5242°` 完全匹配；External 既有 B0/Card 数值与上一版报告逐项一致。
