# Skeleton-mid 替换 OBB 后处理的重评价报告

**日期：** 2026-12-08
**性质：** 仅对现有预测 Mask 做离线后处理与统计分析；未训练、未推理、未修改 GT/Fold/权重/历史结果
**主终点：** Full Angle MAE；Card、Reference 为单轴误差，用于归因
**共同评价集：** Internal 621 例 OOF；External 853 例五折集成预测（Multicenter 442 + Prospective 411）
**统计：** 按 UID 配对 Bootstrap，10000 次，seed=42，95% percentile CI；未删除失败病例

---

## 0. 结论摘要

1. **Skeleton-mid 整体显著优于 OBB，但收益主要来自 Card 单轴。** Internal / External 的 Full Angle 配对改善分别为 `+0.623° / +0.511°`（E0）、`+0.565° / +0.469°`（E3）、`+0.533° / +0.362°`（HET-PSM）；HET-PSM 的 Internal 为 `+0.533° [+0.242,+0.782]`、External 为 `+0.362° [+0.195,+0.520]`。Internal/External 各配对 CI 均排除 0。Reference 未改变，因此本轮的 Full 改善只能来自 Card 后处理。
2. **Skeleton 的收益在 Ne 中稳定，在 Po 中不稳定。** 外部 Ne 834 例三模型的 Card/Full 改善均显著；Po 19 例没有显著改善，HET-PSM 的 Full 点估计还变差（Skeleton `6.63°` vs OBB `5.00°`），由少数骨架拓扑失败病例放大。Multicenter Po 仅 8 例，E0 的显著改善不能外推到全部 Po。Skeleton 在 Po 上既有真实获益，也有灾难性失败，必须同时报告两侧尾部。
3. **Skeleton 没有让 HET-PSM 超过 E3 / E0。** Skeleton 下 HET-PSM vs E3：Internal `+0.025° [−0.154,+0.236]`、External `+0.062° [−0.066,+0.198]`、Multicenter `+0.011° [−0.223,+0.253]`，均不显著；Prospective `+0.116° [+0.039,+0.199]`，HET-PSM 显著更差。OBB→Skeleton 的 HET-PSM 改善幅度并不大于 E3，但三模型的基线差异决定排序不变。
4. **HET-PSM 原来在 Card 上的局部改善没有稳定转化为 Full Angle。** OBB 下 HET-PSM 对 E0 的 External Card 显著更好（`−0.177°`），但 Reference 显著更差（`+0.218°`），Full 不显著。Skeleton 下这条 Card 优势缩为 `−0.079° [−0.270,+0.099]`，仍不显著，Full 也不显著（`+0.058°`）。
5. **AI 已优于低、中年资医生平均，但仍差于高年资医生组。** External 853 例 Skeleton Full：HET-PSM `3.286°`、E3 `3.224°`、E0 `3.228°`；高年资医生组 `2.898°`。HET-PSM 对高年资组 Full `+0.388° [+0.131,+0.665]`，差距主要来自 Reference（`+0.875° [+0.615,+1.169]`），Card 已不显著更差（`−0.114° [−0.319,+0.107]`）。
6. **Skeleton 不能无条件部署。** 4419 个可配对 model-case 中，Skeleton 相对 OBB Full 恶化 >10° 的共 11 例（HET-PSM 5 例、E3 4 例、E0 2 例），改善 >10° 的有 18 例（HET-PSM 4 例、E3 8 例、E0 6 例）。恶化病例多数有骨架分叉/断裂。需要预注册的骨架拓扑质量门与 OBB 回退，而不是继续调半径。

---

## 1. 方法与可复现性

### 1.1 冻结后处理

- 直接导入 `local/phase10/card_axis_latent_corridor/analyze_corridor.py::skeleton_directions`。
- 走廊：`(mask == ID6) & (D4 <= 18.78) & (D5 <= 18.78)`。
- 固定参数：`r = 18.78 px`、5 轮端点修剪、最大连通分量、两次 BFS 最长路径、首尾各裁 20%、TLS 中段方向。
- 未搜索新半径、未调整修剪轮数、未用 GT 误差选路径。
- Card：OBB 或冻结 Skeleton-mid。
- Reference：始终使用原方法 `ID6 质心 → ID1 质心`，两种后处理完全共享。
- Full：`acute(pred_card, pred_ref)`；GT 仍为 `manual_card_axis`、`manual_ref_axis`、`manual_full_angle`。未用 GT Mask 计算预测轴，未混合人工 Card 与预测 Reference。

### 1.2 数据与一致性审计

- Internal 621：各 Fold 对应 OOF 预测，UID 集合与 Fold 文件逐折一致。
- External 853：现有五折集成预测；三模型 UID 集合一致。
- 共 `1474 × 3 = 4422` 条 case-model 记录。
- OBB 复算与历史逐例评价一致：六个 model-split 组 Card 最大差 `0.0`，Full 最大差 `3.55×10⁻¹⁵`，差异病例数均为 0（`obb_reproduction_audit.csv`）。
- 结果文件：`results/skeleton_reanalysis/summary.csv`、`summary_by_class.csv`、`paired_bootstrap.csv`、`summary_vs_seniority.csv`、`paired_vs_seniority.csv`、`failure_case_inventory.csv`、`case_level_anonymized.csv`。
- 原始含 UID 的病例表仅存 `local/het_psm/skeleton_reanalysis_raw/`，不进入 Git。

### 1.3 失败病例口径

- 主表 `N_cases` 为全队列；`N_full_available` 为实际可计算 Full 的例数；失败保留在分母。
- 配对 Bootstrap 只使用两种方法都有输出的病例，因此 `n_paired` 会小于全队列；成功率另列。
- “有输出但严重错误”不视为缺失，必须靠 MAE/P95/≥10% 与病例审计暴露，不能只看缺失数。

---

## 2. 总体结果

### 2.1 Internal 621 例

| 模型 | 方法 | Card MAE | Reference MAE | Full MAE | Full MedAE | Full P90 | Full P95 | Full ≥10° | Full 成功 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E0 | OBB | 3.088 | 2.575 | 3.639 | 2.665 | 7.606 | 9.923 | 4.99% | 621/621 |
| E0 | Skeleton-mid | **2.628** | 2.575 | **3.015** | 2.230 | 6.423 | 8.149 | 3.06% | 621/621 |
| E3 | OBB | 3.188 | 2.404 | 3.647 | 2.806 | 7.176 | 9.173 | 4.35% | 620/621 |
| E3 | Skeleton-mid | **2.604** | 2.404 | **3.082** | 2.056 | 6.231 | 8.267 | 2.90% | 620/621 |
| HET-PSM | OBB | 3.182 | 2.440 | 3.636 | 2.755 | 7.298 | 9.378 | 4.03% | 620/621 |
| HET-PSM | Skeleton-mid | **2.641** | 2.440 | **3.079** | 2.156 | 6.365 | 8.061 | 2.75% | 619/621 |

- Skeleton 让三个模型的 Full MAE 下降 `0.557–0.623°`（E0 `0.623`、E3 `0.565`、HET-PSM `0.557`）；三者配对改善 CI 均排除 0。
- Reference 不变；E0 的 Reference 反而最好（`2.575`），但 E3/HET-PSM 的 Card/Full 差距没有显著拉开。
- HET-PSM 在 Skeleton Full 上 `3.079`，与 E3 `3.082` 基本相同；E0 `3.015` 反而更低，HET-PSM 在该分层没有优于 E0 的证据。

### 2.2 External 853 例

| 模型 | 方法 | Card MAE | Reference MAE | Full MAE | Full MedAE | Full P90 | Full P95 | Full ≥10° | Full 成功 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E0 | OBB | 2.906 | 2.701 | 3.739 | 3.077 | 7.700 | 9.351 | 3.87% | 853/853 |
| E0 | Skeleton-mid | **2.544** | 2.701 | **3.228** | 2.680 | 6.653 | 7.951 | 1.64% | 853/853 |
| E3 | OBB | 2.768 | 2.922 | 3.693 | 3.004 | 7.342 | 8.848 | 2.81% | 853/853 |
| E3 | Skeleton-mid | **2.482** | 2.922 | **3.224** | 2.596 | 6.299 | 7.456 | 1.06% | 853/853 |
| HET-PSM | OBB | 2.729 | 2.919 | 3.648 | 3.014 | 7.144 | 9.224 | 2.93% | 853/853 |
| HET-PSM | Skeleton-mid | **2.466** | 2.919 | **3.286** | 2.705 | 6.345 | 7.448 | 1.17% | 853/853 |

- Skeleton 使 External Full MAE 下降 `0.36–0.51°`（E0 `0.511`、E3 `0.469`、HET-PSM `0.362`）；三模型配对改善 CI 均排除 0。
- HET-PSM 的 Card 最好（`2.466`），但 Reference 与 E3 基本相同（`2.919` vs `2.922`），Full 反而略差于 E3（`3.286` vs `3.224`）。
- HET-PSM 的 Full P95 `7.448` 与 E3 `7.456` 接近，且都优于 OBB `9.224`；尾部改善是 Skeleton 的主要价值之一。

### 2.3 队列分层（Skeleton-mid）

| 队列 | 模型 | Card MAE | Reference MAE | Full MAE | Full MedAE | Full P90 | Full P95 | Full ≥10° |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Multicenter 442 | E0 | 2.612 | 2.856 | 3.352 | 2.781 | 7.193 | 8.298 | 2.49% |
| Multicenter 442 | E3 | 2.658 | 3.311 | 3.525 | 2.679 | 6.695 | 8.216 | 2.04% |
| Multicenter 442 | HET-PSM | 2.590 | 3.281 | 3.536 | 2.803 | 6.626 | 7.681 | 2.26% |
| Prospective 411 | E0 | 2.472 | 2.534 | 3.095 | 2.625 | 5.950 | 6.928 | 0.73% |
| Prospective 411 | E3 | **2.292** | 2.504 | **2.901** | 2.532 | 5.921 | 6.728 | 0.00% |
| Prospective 411 | HET-PSM | 2.331 | 2.530 | 3.017 | 2.608 | 5.946 | 7.014 | 0.00% |

- Multicenter：HET-PSM Card 略好，但 Reference 明显差于 E0（`3.281` vs `2.856`），Full 没有优势。
- Prospective：E3 最好；HET-PSM 比 E3 Full 差 `0.116°`，且 CI 排除 0。
- Multicenter 的 Reference 是三模型中最大短板，HET-PSM（`3.281`）与 E3（`3.311`）都显著差于 E0（`2.856`）；Prospective 的 Reference 三模型接近。

### 2.4 阳性/阴性分层（OBB 与 Skeleton-mid 对照）

| 数据 | 模型 | 方法 | N | Card MAE | Reference MAE | Full MAE | Full MedAE | Full P95 | Full ≥10° |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Internal Ne | E0 | OBB | 571 | 2.712 | 2.569 | 3.290 | 2.605 | 8.849 | 3.15% |
| Internal Ne | E0 | Skeleton | 571 | 2.322 | 2.569 | 2.710 | 2.126 | 7.267 | 1.58% |
| Internal Ne | E3 | OBB | 571 | 2.824 | 2.399 | 3.407 | 2.667 | 8.465 | 3.16% |
| Internal Ne | E3 | Skeleton | 571 | 2.211 | 2.399 | 2.684 | 1.972 | 7.207 | 1.23% |
| Internal Ne | HET-PSM | OBB | 571 | 2.839 | 2.424 | 3.382 | 2.722 | 8.420 | 2.63% |
| Internal Ne | HET-PSM | Skeleton | 571 | 2.241 | 2.424 | **2.634** | 2.009 | 7.192 | 1.23% |
| Internal Po | E0 | OBB | 50 | 7.379 | 2.643 | 7.619 | 5.035 | 23.278 | 26.00% |
| Internal Po | E0 | Skeleton | 50 | 6.125 | 2.643 | **6.506** | 3.360 | 19.611 | 20.00% |
| Internal Po | E3 | OBB | 50 | 7.343 | 2.456 | 6.387 | 3.536 | 22.663 | 18.00% |
| Internal Po | E3 | Skeleton | 50 | 7.087 | 2.456 | 7.623 | 4.051 | 26.570 | 22.00% |
| Internal Po | HET-PSM | OBB | 50 | 7.096 | 2.620 | 6.535 | 3.995 | 23.918 | 20.00% |
| Internal Po | HET-PSM | Skeleton | 50 | 7.201 | 2.620 | 8.145 | 4.693 | 29.143 | 20.00% |
| External Ne | E0 | OBB | 834 | 2.841 | 2.697 | 3.689 | 3.059 | 9.191 | 3.60% |
| External Ne | E0 | Skeleton | 834 | 2.468 | 2.697 | 3.173 | 2.694 | 7.928 | 1.56% |
| External Ne | E3 | OBB | 834 | 2.670 | 2.920 | 3.670 | 3.008 | 8.762 | 2.64% |
| External Ne | E3 | Skeleton | 834 | **2.370** | 2.920 | **3.185** | 2.614 | 7.315 | 0.84% |
| External Ne | HET-PSM | OBB | 834 | 2.616 | 2.894 | 3.617 | 3.007 | 9.150 | 2.76% |
| External Ne | HET-PSM | Skeleton | 834 | 2.393 | 2.894 | 3.210 | 2.713 | 7.333 | 0.96% |
| External Po | E0 | OBB | 19 | 5.754 | 2.857 | 5.976 | 4.317 | 17.496 | 15.79% |
| External Po | E0 | Skeleton | 19 | 5.895 | 2.857 | **5.671** | 1.702 | 13.023 | 5.26% |
| External Po | E3 | OBB | 19 | 7.061 | 3.039 | 4.713 | 2.648 | 11.849 | 10.53% |
| External Po | E3 | Skeleton | 19 | 7.397 | 3.039 | 4.928 | 2.133 | 20.625 | 10.53% |
| External Po | HET-PSM | OBB | 19 | 7.676 | 4.014 | 5.004 | 4.168 | 12.012 | 10.53% |
| External Po | HET-PSM | Skeleton | 19 | 5.636 | 4.014 | 6.632 | 2.512 | 19.090 | 10.53% |

Multicenter/Prospective 的 Ne/Po 补充：

| 数据 | 模型 | 方法 | N | Card MAE | Reference MAE | Full MAE | Full MedAE | Full P95 | Full ≥10° |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Multicenter Ne | E0 | OBB | 434 | 3.102 | 2.855 | 4.034 | 3.304 | 10.309 | 5.76% |
| Multicenter Ne | E0 | Skeleton | 434 | 2.580 | 2.855 | 3.376 | 2.813 | 8.354 | 2.53% |
| Multicenter Ne | E3 | OBB | 434 | 2.790 | 3.297 | 4.013 | 3.155 | 9.514 | 3.69% |
| Multicenter Ne | E3 | Skeleton | 434 | 2.442 | 3.297 | 3.464 | 2.704 | 8.147 | 1.61% |
| Multicenter Ne | HET-PSM | OBB | 434 | 2.738 | 3.226 | 3.877 | 3.118 | 9.569 | 3.92% |
| Multicenter Ne | HET-PSM | Skeleton | 434 | 2.452 | 3.226 | 3.406 | 2.852 | 7.504 | 1.84% |
| Multicenter Po | E0 | OBB | 8 | 8.751 | 2.905 | 7.000 | 3.640 | 18.662 | 25.00% |
| Multicenter Po | E0 | Skeleton | 8 | 4.340 | 2.905 | **2.043** | 1.473 | 5.364 | 0.00% |
| Multicenter Po | E3 | OBB | 8 | 12.804 | 4.096 | 4.935 | 1.717 | 19.063 | 12.50% |
| Multicenter Po | E3 | Skeleton | 8 | 14.382 | 4.096 | 6.873 | 1.498 | 24.977 | 25.00% |
| Multicenter Po | HET-PSM | OBB | 8 | 13.804 | 6.233 | 5.600 | 1.686 | 19.850 | 12.50% |
| Multicenter Po | HET-PSM | Skeleton | 8 | 10.094 | 6.233 | 10.595 | 1.228 | 47.199 | 25.00% |
| Prospective Ne | E0 | OBB | 400 | 2.557 | 2.526 | 3.313 | 2.855 | 7.908 | 1.25% |
| Prospective Ne | E0 | Skeleton | 400 | 2.346 | 2.526 | 2.952 | 2.589 | 6.879 | 0.50% |
| Prospective Ne | E3 | OBB | 400 | 2.540 | 2.510 | 3.297 | 2.816 | 8.043 | 1.50% |
| Prospective Ne | E3 | Skeleton | 400 | 2.291 | 2.510 | **2.884** | 2.529 | 6.712 | 0.00% |
| Prospective Ne | HET-PSM | OBB | 400 | 2.484 | 2.533 | 3.336 | 2.864 | 7.655 | 1.50% |
| Prospective Ne | HET-PSM | Skeleton | 400 | 2.330 | 2.533 | 2.997 | 2.598 | 7.001 | 0.00% |
| Prospective Po | E0 | OBB | 11 | 3.574 | 2.822 | 5.231 | 5.320 | 9.673 | 9.09% |
| Prospective Po | E0 | Skeleton | 11 | 7.026 | 2.822 | 8.309 | 3.964 | 33.160 | 9.09% |
| Prospective Po | E3 | OBB | 11 | 2.884 | 2.270 | 4.552 | 5.159 | 9.186 | 9.09% |
| Prospective Po | E3 | Skeleton | 11 | 2.317 | 2.270 | 3.514 | 2.829 | 7.912 | 0.00% |
| Prospective Po | HET-PSM | OBB | 11 | 3.219 | 2.401 | 4.570 | 4.758 | 9.411 | 9.09% |
| Prospective Po | HET-PSM | Skeleton | 11 | 2.394 | 2.401 | 3.750 | 3.738 | 7.219 | 0.00% |

- **Internal Ne 是 HET-PSM 在 Skeleton Full 上唯一一个点估计优于 E3/E0 的分层**（`2.634` vs E3 `2.684`、E0 `2.710`），但配对 CI 仍跨 0；External Ne 并非如此。
- Internal Po 50 例：Skeleton 让 E0 改善（`7.619→6.506`），却让 E3 恶化（`6.387→7.623`）、HET-PSM 恶化（`6.535→8.145`）；HET-PSM 的 Card 平均也变差。
- External Ne 834 例：HET-PSM Card 点估计优于 E0（`2.393` vs `2.468`），但 Full 不如 E0/E3，Reference（`2.894`）是短板。
- External Po 19 例：HET-PSM Skeleton `6.632`，OBB `5.004`；差异由个别骨架失败病例主导，不能解释为 Skeleton 普遍不适合 Po。
- Multicenter Po 8 例、Prospective Po 11 例：样本极小且方向相反。HET-PSM Skeleton Full 在 Multicenter Po 为 `10.60°`、Prospective Po 为 `3.75°`；只能作为病例级探索，不能用于方法选择。

---

## 3. 配对 Bootstrap

### 3.1 HET-PSM vs E3（Skeleton-mid；HET − E3，负值更好）

| 队列 | n 配对 | Full Δ | 95% CI | 结论 |
|---|---:|---:|---|---|
| Internal | 619 | +0.025 | [−0.154, +0.236] | 不显著 |
| External | 853 | +0.062 | [−0.066, +0.198] | 不显著 |
| Multicenter | 442 | +0.011 | [−0.223, +0.253] | 不显著 |
| Prospective | 411 | +0.116 | [+0.039, +0.199] | **HET 显著更差** |
| External Ne | 834 | +0.024 | [−0.085, +0.111] | 不显著 |
| External Po | 19 | +1.703 | [−0.889, +6.053] | 不显著 |

Skeleton 下 HET-PSM 相对 E3 的 Card 差异也不显著（Internal `+0.051`、External `−0.016`、Multicenter `−0.067`、Prospective `+0.039`）。Prospective Full 显著更差来自 Reference 点估计（HET `2.530` vs E3 `2.504`）叠加 Card 略差，不是 Skeleton 特有效应。另注意：OBB→Skeleton 的 HET-PSM 改善幅度（Internal `+0.533`、External `+0.362`）与 E3（`+0.565`、`+0.469`）方向相同但不大，故不能把“Skeleton 未放大 HET 优势”解释为 HET 的 Mask 对骨架特别不利。

### 3.2 HET-PSM vs E0（Skeleton-mid；负值更好）

| 队列 | n 配对 | Full Δ | 95% CI | 结论 |
|---|---:|---:|---|---|
| Internal | 619 | +0.087 | [−0.099, +0.316] | 不显著 |
| External | 853 | +0.058 | [−0.185, +0.309] | 不显著 |
| Multicenter | 442 | +0.184 | [−0.142, +0.596] | 不显著 |
| Prospective | 411 | −0.078 | [−0.428, +0.163] | 不显著 |
| External Ne | 834 | +0.037 | [−0.115, +0.211] | 不显著 |
| External Po | 19 | +0.961 | [−7.667, +9.818] | 不显著 |

OBB 下 HET-PSM 对 E0 的 External Card 显著更好、Reference 显著更差；Skeleton 下 Card 优势缩为 `−0.079 [−0.270,+0.099]`，Reference 差 `+0.218 [+0.011,+0.481]`（方法无关），Full 仍不显著。

### 3.3 OBB vs Skeleton-mid（OBB − Skeleton；正数 = Skeleton 更好）

| 队列 | 模型 | n 配对 | Full Δ | 95% CI | 结论 |
|---|---|---:|---:|---|---|
| Internal | E0 | 621 | +0.623 | [+0.446, +0.805] | Skeleton 显著更好 |
| Internal | E3 | 620 | +0.565 | [+0.285, +0.825] | Skeleton 显著更好 |
| Internal | HET-PSM | 619 | +0.533 | [+0.242, +0.782] | Skeleton 显著更好 |
| External | E0 | 853 | +0.511 | [+0.302, +0.701] | Skeleton 显著更好 |
| External | E3 | 853 | +0.469 | [+0.319, +0.619] | Skeleton 显著更好 |
| External | HET-PSM | 853 | +0.362 | [+0.195, +0.520] | Skeleton 显著更好 |
| Prospective | E0 | 411 | +0.269 | [−0.082, +0.553] | 不显著 |
| Prospective | E3 | 411 | +0.430 | [+0.258, +0.606] | Skeleton 显著更好 |
| Prospective | HET-PSM | 411 | +0.352 | [+0.176, +0.532] | Skeleton 显著更好 |

External Card 的 OBB→Skeleton 改善同样显著：E0 `+0.362 [0.149,0.558]`、E3 `+0.287 [0.142,0.430]`、HET-PSM `+0.263 [0.115,0.412]`。Po 子组 OBB vs Skeleton 均不显著，且 19 例 CI 很宽，不能据此判断 Po 的方法优劣。

---

## 4. 单轴归因

### 4.1 Card 与 Reference 的方向

- Skeleton 只替换 Card，Reference 完全相同，因此：
  - Full 变化 ≈ Card 变化经 Reference 夹角投影后的结果；
  - 若 Card 改善而 Full 不改善，通常说明 Reference 误差或两轴耦合抵消。
- External 853：HET-PSM Card 从 `2.729` 降至 `2.466`，Reference 保持 `2.919`；Full 从 `3.648` 降至 `3.286`。
- E3 的 Card 改善更大（`2.768 → 2.482`），且 Reference 同为 `2.922`，所以 E3 的 Full 更好（`3.224`）。
- HET-PSM 对 E0 的 OBB Card 优势（`−0.177` 显著）在 Skeleton 下缩小并失去显著性（`−0.079`），说明 OBB 的几何估计方式确实没有充分利用 HET-PSM 的局部形态差异；但 Skeleton 也没有把这部分差异转化为稳定 Full 优势。

### 4.2 ID6 / ID1 对 Reference 的影响

- External ID6 HD95：E0 `17.945`、E3 `17.798`、HET-PSM `17.941`，基本持平。
- External ID1 HD95：E0 `25.531`、E3 `25.483`、HET-PSM `23.554`；HET-PSM 在 ID1 尾部略好，但 ID1 Dice 几乎相同（`0.8952/0.8958/0.8952`），Reference MAE 没有改善。
- Internal Reference 失败 1 例（E3/HET-PSM），原因是 ID1 或 ID6 缺失；该例 Full 为 NaN，已保留在分母。
- 结论：Reference 的队列差异（尤其 Multicenter HET/E3 显著差于 E0）不是 Skeleton 能修复的；Skeleton 只改 Card，不应期待 Reference 改善。

### 4.3 ID4 / ID5 的形态

External（均值）：

| 模型 | ID4 Dice | ID4 HD95 | ID5 Dice | ID5 HD95 |
|---|---:|---:|---:|---:|
| E0 | 0.9648 | 5.837 | 0.9604 | 6.380 |
| E3 | 0.9624 | 4.651 | 0.9583 | 7.969 |
| HET-PSM | 0.9630 | 4.688 | 0.9583 | **6.257** |

- HET-PSM 在 External ID5 HD95 上明显优于 E3（`6.257` vs `7.969`），也略优于 E0；但 ID5 Dice 三者几乎相同，说明改善主要在尾部形状/边界，而非主体重叠。
- Internal ID4/ID5 上，HET-PSM Dice 反而略低于 E0（`0.9652/0.9632` vs `0.9682/0.9667`），HD95 也不优于 E0；没有稳定的内部形态优势。
- ID4/ID5 的局部形态差异与 Card 指标方向部分一致，但不足以解释 Full 的队列差异。
- Skeleton-mid 通过 ID4/ID5/ID6 走廊提取方向，因此 ID4/ID5 的尾部形态变化可以影响 Card；但本轮没有做分割形态到角度误差的逐例因果分解。

---

## 5. 与医生年资的对照（External 853 例）

### 5.1 年资组平均

| 来源 | Card MAE | Card MedAE | Reference MAE | Full MAE | Full MedAE | Full P90 | Full P95 | Full ≥10° |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 低年资 D04–D06 | 4.359 | 3.603 | 4.126 | 6.247 | 5.361 | 12.787 | 15.112 | 20.52% |
| 中年资 D01–D03 | 3.355 | 2.771 | 2.647 | 4.121 | 3.352 | 8.670 | 10.531 | 6.10% |
| 高年资 D07–D09 | **2.579** | **2.197** | **2.044** | **2.898** | **2.636** | **5.516** | **6.609** | **0.94%** |
| E0 OBB | 2.906 | 2.279 | 2.701 | 3.739 | 3.077 | 7.700 | 9.351 | 3.87% |
| E0 Skeleton | 2.544 | 2.006 | 2.701 | 3.228 | 2.680 | 6.653 | 7.951 | 1.64% |
| E3 OBB | 2.768 | 2.115 | 2.922 | 3.693 | 3.004 | 7.342 | 8.848 | 2.81% |
| E3 Skeleton | 2.482 | 1.912 | 2.922 | 3.224 | 2.596 | 6.299 | 7.456 | 1.06% |
| HET-PSM OBB | 2.729 | 2.112 | 2.919 | 3.648 | 3.014 | 7.144 | 9.224 | 2.93% |
| HET-PSM Skeleton | 2.466 | 1.950 | 2.919 | 3.286 | 2.705 | 6.345 | 7.448 | 1.17% |

口径：医生 Card/Reference 为同轴角度的逐例圆均值；医生 Full 为 `[0,90]` 标量，用算术平均，与既有年资审计一致。这里报告的是“医生组内逐例平均”，不是“医生组共识”；两者在既往报告中方向可不同。Internal 没有九医生对照，因此年资比较只适用于 External 853。

### 5.2 AI 相对高年资医生组

| 模型 + 方法 | Card Δ | Reference Δ | Full Δ | 解释 |
|---|---:|---:|---:|---|
| E0 OBB | +0.327 [+0.121,+0.531] | +0.657 [+0.495,+0.821] | +0.841 [+0.612,+1.070] | 显著差于高年资 |
| E0 Skeleton | −0.035 [−0.254,+0.202] | +0.657 [+0.495,+0.821] | +0.330 [+0.098,+0.576] | Card 已不差，Reference 拖累 |
| E3 OBB | +0.189 [−0.050,+0.456] | +0.879 [+0.606,+1.192] | +0.795 [+0.529,+1.073] | 显著差于高年资 |
| E3 Skeleton | −0.098 [−0.326,+0.165] | +0.879 [+0.606,+1.192] | +0.326 [+0.079,+0.588] | Card 已不差，Reference 拖累 |
| HET-PSM OBB | +0.150 [−0.080,+0.419] | +0.875 [+0.615,+1.169] | +0.750 [+0.498,+1.015] | 显著差于高年资 |
| HET-PSM Skeleton | −0.114 [−0.319,+0.107] | +0.875 [+0.615,+1.169] | +0.388 [+0.131,+0.665] | Card 已不差，Reference 拖累 |

- Skeleton 后三模型的 Card 单轴对高年资医生组均不显著更差；AI 的 Full 差距主要来自 Reference 单轴。
- 相对低年资/中年资平均：Skeleton 下三模型 Full 均显著更好（对低年资约 `−2.96°` 至 `−3.02°`，对中年资约 `−0.83°` 至 `−0.90°`）。
- 因此“AI 超过低/中年资平均”成立；“AI 达到高年资组水平”不成立，至少 Reference 仍明显落后。

### 5.3 年资分层的解释边界

- 医生组内用了逐例圆均值/算术平均，不是“组共识”的全部统计口径；Po 亚组医生人数少、病例少，不能做稳定推断。
- 高年资组本身有误判病例；AI 在部分病例可优于该组，但总体差距仍显著。
- 医生数据仅覆盖 External 853；不能外推到 Internal 621。

---

## 6. 失败与灾难性病例

### 6.1 缺失与有效 N

- Internal E0：Card/Reference/Full 全部 621/621。
- Internal E3：Reference/Full 620/621；1 例缺 ID1/ID6。
- Internal HET-PSM：Reference 620/621；Skeleton Card 620/621；Skeleton Full 619/621。
- External 853 三模型：Card/Reference/Full 全部 853/853，无缺失。
- 因此 Internal Reference/Full 的微小样本差异不是随机删病例，而是几何缺失；主表保留全队列分母。

### 6.2 匿名失败形态

- `7ef4322c2840bfc2`（Internal Ne）：E3/HET 缺 ID1，Reference/Full 不可用；其 Card 仍可在 OBB/Skeleton 下计算，说明失败是参考轴而非 Card 轴。
- `96f40678c68c7e44`（Internal Ne）：HET 缺 ID4，走廊 `corridor_pixels=0`，Skeleton Card 失败；OBB Full 约 `19.10°`、OBB Card 误差约 `18.03°`、Reference 约 `1.07°`。该例说明 ID4 缺失会让 Skeleton 直接无输出，而 OBB 仍可能给出（甚至很差的）角度。
- External 无预测缺失，但“有输出但严重错误”仍存在。

### 6.3 Skeleton 灾难性恶化

| 队列 | 模型 | OBB Full | Skeleton Full | 骨架分量 | 匿名病例 |
|---|---|---:|---:|---:|---|
| Multicenter Po | HET-PSM | 25.34 | 65.09 | 3 | `d79c1f15daae146f` |
| Internal Po | HET-PSM | 16.63 | 65.52 | 6 | `e0f2bea81154d2e8` |
| Internal Po | HET-PSM | 0.44 | 31.52 | 2 | `bbb9debc5d354e85` |
| Internal Po | HET-PSM | 11.78 | 26.24 | 2 | `fcd526be88bce387` |
| Prospective Po | E0 | 9.21 | 58.33 | 2 | `c1e29f80e046b868` |

这些病例的 OBB 误差很小或中等，但骨架因分叉/断裂/多分量把中段方向拉偏。它们不是“分割 Dice 差”能提前发现的，必须依赖骨架拓扑质量门。

### 6.4 Skeleton 的典型真实获益

| 队列 | 模型 | OBB Full | Skeleton Full | 匿名病例 |
|---|---|---:|---:|---|
| Multicenter Po | E0 | 19.40 | 7.28 | `78bcd0a127225e7b` |
| Internal Ne | E3 | 16.56 | 2.28 | `cb3f8309055caaa1` |
| Internal Ne | E0 | 20.22 | 7.42 | `9cec8cd2dfe92407` |
| Internal Po | HET-PSM | 33.02 | 12.07 | `aeb061b105723af3` |

结论：Skeleton 不是“普遍安全”的替换；它在多数 Ne 病例上系统性降低 Card 误差，但在少数 Po/骨架异常病例上会放大错误。必须把“成功率 + 灾难例数 + 拓扑质量门”与 MAE 一起报告。

---

## 7. 核心问题回答

### A. Skeleton-mid 是否整体优于 OBB？

**是，但限于 Card 单轴与 Ne 主体。** Internal/External 三模型的 Full MAE 均显著改善（`+0.36°` 至 `+0.62°`）；Reference 不变说明收益来自 Card 后处理。P95 与 ≥10% 比例总体下降，但 External Po 的 HET-PSM ≥10% 比例不变，且 HET-PSM 在 External Po 的 Full P95 从 `12.012` 升至 `19.090`。Prospective 中 E0 的改善不显著。Po 子组没有稳定改善，HET-PSM 在 Internal/External Po 的点估计甚至变差，且由少数骨架失败病例主导；但 Multicenter Po 的 HET-PSM Card 单轴确实改善，说明局部收益存在，只是未转化为 Full。

### B. HET-PSM 在 Skeleton 下是否比 E3、E0 更有优势？

**没有稳定优势。** Skeleton 下 HET-PSM vs E3 在 Internal/External/Multicenter 均不显著，Prospective 显著更差（`+0.116°`）；vs E0 全部不显著。唯一局部亮点是 Internal Ne：HET-PSM Full `2.634°`，三模型最好；HET-PSM vs E3 为 `−0.019° [−0.124,+0.067]`、vs E0 为 `−0.050° [−0.143,+0.043]`，均不显著，不能作为稳定优势。

### C. HET-PSM 原来在 Card 上的改善是否因 OBB 未充分体现？

**部分成立。** OBB 下 HET-PSM 对 E0 的 External Card 显著更好（`−0.177°`，CI `[−0.320,−0.006]`），Skeleton 下仍有方向上的 Card 优势（`−0.079°`，CI `[−0.270,+0.099]`），但失去显著性。Skeleton 确实改变了 HET-PSM 的 Card 表现，但没有把局部 Card 收益转化为 Full 优势；Reference 的队列差异是已观察到的抵消因素，单 seed 波动则无法由本轮证据定量。

### D. Skeleton 是否同时改善 Card 并避免 Reference 负面影响？

**Card 改善成立，Reference 未被改善，但也没有被 Skeleton 额外破坏。** Reference 完全沿用原方法，因此其误差不变；HET-PSM 在 External 的 Reference 仍显著差于 E0（`+0.218°`，CI `[+0.011,+0.481]`），Multicenter 也显著更差（`+0.425°`，CI `[+0.031,+0.923]`）；Prospective 的 Reference 接近。Skeleton 不能修复 Reference，也不能把 Reference 的队列差异“平均掉”。相对高年资医生，Skeleton 把 Card 单轴差距压到不显著，但 Reference 仍显著落后。

### E. Skeleton 是否对某些队列或病例类型更有帮助？

**对 Ne、对 OBB 明显被轮廓拉偏的病例更有帮助；对 Po 和骨架拓扑异常病例风险更高。** External Ne 834 例三模型 Full 改善均显著（`+0.41°` 至 `+0.52°`）；Prospective Ne 同样显著（`+0.34°` 至 `+0.41°`）。External Po 19 例不显著，HET-PSM 的 Skeleton 点估计变差。Multicenter Po 8 例中 E0 显著改善；HET-PSM 的 Skeleton Card 单轴显著优于其 OBB Card（`OBB−Skeleton = +3.71°`，正值表示 Skeleton 的 Card 误差更低），但 Full 点估计变差（Reference 抵消），且该 8 例的 Full CI 极宽。Internal Po 50 例中 E0 显著改善，E3/HET 不显著且点估计恶化。Po 的收益高度依赖具体骨架形态，不能按“阳性/阴性”简单外推。

---

## 8. 最终三个问题

### 1. HET-PSM 的 Side Membership 监督到底有没有产生可迁移的解剖表征收益？

**目前证据最多支持“局部、非稳定的 Card/ID5 形态收益”，不支持“稳定、可迁移的解剖表征收益”。** Side 标签、Masked BCE、Loss 和反向传播路径均正确；但 Side Loss 后段权重极小，Side Head 位于最终 Decoder 而早孕只迁移 Encoder。HET-PSM 在 External OBB Card 对 E0 显著更好、External ID5 HD95 对 E3 更好，但这些收益没有稳定转化为 Full Angle；Skeleton 下也没有放大成跨队列优势。Encoder 内部保留多少 Side 表征，当前没有探针，无法证明。Card 单轴的局部收益有分割/几何证据支持，但不是 Side 监督的因果证明。

### 2. Skeleton-mid 是否比 OBB 更能发挥 HET-PSM 预测 Mask 的价值？

**Skeleton-mid 比 OBB 更能发挥所有模型（包括 HET-PSM）的 Card 信息，但没有让 HET-PSM 相对 E3/E0 更有价值。** Skeleton 在 Internal/External/Multicenter 显著降低三模型误差；Prospective 中 HET-PSM/E3 的 Full 改善显著、E0 的 Card/Full 改善不显著；HET-PSM 的 Card 单轴改善在 Prospective 也不显著。HET-PSM 的 Card 在 External 仍最好（`2.466°`），但 Reference 抵消后 Full 不如 E0/E3。Skeleton 的收益是“后处理层面的通用收益”，不是“HET-PSM 特有收益”。相对高年资医生，Skeleton 把三模型的 Card 单轴差距压到不显著，但 Reference 仍显著落后。

### 3. HET-PSM + Skeleton-mid 是否值得作为后续研究路线？

**不建议直接扩大 HET-PSM 训练。** 当前没有稳定 Full Angle 增益，Skeleton 下 Prospective 还显著差于 E3；Skeleton 也没有改变这一结论。值得保留的是两条更窄的路线：
- 把 Skeleton-mid 作为通用 Card 后处理，但必须加预注册的骨架拓扑质量门与 OBB 回退，不能无条件替换；
- 若继续 Side/结构监督，应直接约束心脏长轴、心内缘、室间隔或整体空间连续结构，并在扩大训练前做 Encoder 表征探针与重复 seed。

当前证据不足以支持“Side Membership 完全无效”，但也不足以支持“继续加大 HET-PSM 训练就能获得临床增益”。若后续继续，应先做 Encoder 表征探针与重复 seed，再决定是否扩大训练。

---

## 9. 产物

- 脚本：`experiments/HET_PSM/scripts/evaluate_skeleton_reanalysis.py`
- 汇总：`experiments/HET_PSM/results/skeleton_reanalysis/summary.csv`
- 分类汇总：`.../summary_by_class.csv`
- 分割逐类别：`.../segmentation_by_label.csv`
- 配对 Bootstrap：`.../paired_bootstrap.csv`
- 年资对照：`.../summary_vs_seniority.csv`、`.../paired_vs_seniority.csv`
- 失败清单（匿名，仅 Skeleton Full 不可用病例）：`.../failure_case_inventory.csv`
- OBB 复算审计：`.../obb_reproduction_audit.csv`
- 匿名病例级表：`.../case_level_anonymized.csv`
- 运行清单：`.../run_manifest.json`
- 原始含 UID 病例表：`local/het_psm/skeleton_reanalysis_raw/`（不入 Git）
- 复现命令：`python experiments/HET_PSM/scripts/evaluate_skeleton_reanalysis.py --merge local/het_psm/skeleton_reanalysis_raw/case_level_all.csv`
