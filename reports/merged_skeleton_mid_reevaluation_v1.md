# E0 / E3-Merged / HET-Merged：Fixed Skeleton-mid 统一重评 V1

**日期：** 2026-12-10
**范围：** 1474 例早孕数据（回顾性 621 OOF + 多中心 442 + 前瞻 411）× 3 个模型，OBB 与 Fixed Skeleton-mid 严格配对比较。
**性质：** 仅对既有预测 Mask 做离线后处理重评。未训练、未推理、未修改 GT/Fold/权重/历史结果。

---

## 1. 算法来源与版本（未做任何改动）

| 项目 | 内容 |
|---|---|
| 实现来源 | `local/phase10/card_axis_latent_corridor/analyze_corridor.py::skeleton_directions`，经 `experiments/HET_PSM/scripts/evaluate_skeleton_reanalysis.py` 引用 |
| 走廊 | `(mask == ID6) & (D4 ≤ 18.78) & (D5 ≤ 18.78)`，D4/D5 为到 ID4/ID5 的欧氏距离变换 |
| 半径 | **固定 18.78 px**，未搜索、未调参 |
| 骨架 | `skimage.morphology.skeletonize` + 冻结的 5 轮端点修剪 |
| 连通域 | 取最大 8 连通分量 |
| 路径 | 两次 BFS 最长路径 |
| 中段 | 首尾各裁 20%，对剩余点做 TLS 方向拟合 |
| 参考轴 | **始终** `ID6 质心 → ID1 质心`，与 Skeleton 完全解耦 |
| 回退 | **无 OBB 回退**；Skeleton 无效即记 NaN，保留在分母 |

**算法同一性验证：** 用本轮实现对历史 4422 行结果逐例对账，E0 的 OBB Card/Full、Skeleton Card/Full、Reference 五项指标最大差 **8.9×10⁻¹⁶**（浮点级），病例数 1474/1474 完全一致。E3/HET 与旧文件的差异来自本轮使用 Merged 模型而非旧 E3/HET-PSM，属预期。

---

## 2. 数据来源与有效样本

| 模型 | 内部 OOF | 外部 ensemble | 共 |
|---|---|---|---:|
| E0 | `local/nnunet_results/.../nnUNetTrainer_300Epochs__nnUNetPlans__2d/fold_0..4/validation` | `local/phase0/e0_external_pred_ensemble` | 1474 |
| E3-Merged | `local/e3_merged/results_nnunet/.../nnUNetTrainer_E3EncoderOnly__nnUNetPlans__2d/fold_0..4/validation` | `local/evaluation_merged/e3_merged/external_pred_ensemble` | 1474 |
| HET-Merged | `local/het_psm_merged/early_finetune/results_nnunet/.../nnUNetTrainer_HETPSMEarly__nnUNetPlans__2d/fold_0..4/validation` | `local/evaluation_merged/het_merged/external_pred_ensemble` | 1474 |

- 内部 621 严格按 UID 所属 Fold 取 held-out prediction，未使用 ensemble。
- 每折 UID 集合与 `fold_v2.csv` 逐折一致；三模型内部/外部 UID 集合完全相同。
- **Skeleton-mid 有效率：4422/4422（100%），回退 0 例。** 无病例被静默删除。
- 唯一不可计算 Reference 的是 HET 内部 `case_76f17a4a28|Ne|retrospective`（ID1 像素为 0），与历史记录一致，保留在分割分母。

---

## 3. 内部 621 例 OOF

### 3.1 全部病例

| 模型 | 方法 | N | Card MAE | Ref MAE | Full n | Full MAE | Full MedAE | Full P90 | Full P95 | >5° | >10° | >20° |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **E0** | OBB | 621 | 3.088 | 2.575 | 621 | 3.639 | 2.665 | 7.606 | 9.923 | 23.51% | 4.99% | 0.81% |
| **E0** | Skeleton-mid | 621 | 2.628 | 2.575 | 621 | 3.015 | 2.230 | 6.423 | 8.149 | 15.94% | 3.06% | 0.48% |
| **E3** | OBB | 621 | 3.042 | 2.464 | 621 | 3.612 | 2.673 | 7.451 | 9.661 | 22.06% | 4.51% | 0.64% |
| **E3** | Skeleton-mid | 621 | 2.740 | 2.464 | 621 | 3.143 | 2.152 | 6.060 | 8.783 | 16.75% | 3.38% | 0.64% |
| **HET** | OBB | 621 | 3.186 | 2.468 | 620 | 3.637 | 2.780 | 7.333 | 9.360 | 22.58% | 4.35% | 1.13% |
| **HET** | Skeleton-mid | 621 | 2.652 | 2.468 | 620 | 3.085 | 2.162 | 6.120 | 8.115 | 15.65% | 2.90% | 0.97% |

### 3.2 分层 Ne / Po

**Ne（阴性，571 例）**

| 模型 | 方法 | N | Card MAE | Ref MAE | Full n | Full MAE | Full MedAE | Full P90 | Full P95 | >5° | >10° | >20° |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **E0** | OBB | 571 | 2.712 | 2.569 | 571 | 3.290 | 2.605 | 6.897 | 8.849 | 21.19% | 3.15% | 0.18% |
| **E0** | Skeleton-mid | 571 | 2.322 | 2.569 | 571 | 2.710 | 2.126 | 5.715 | 7.267 | 13.84% | 1.58% | 0.00% |
| **E3** | OBB | 571 | 2.729 | 2.460 | 571 | 3.280 | 2.610 | 6.660 | 8.692 | 20.32% | 3.15% | 0.00% |
| **E3** | Skeleton-mid | 571 | 2.310 | 2.460 | 571 | 2.774 | 2.077 | 5.651 | 7.217 | 14.89% | 1.75% | 0.18% |
| **HET** | OBB | 571 | 2.820 | 2.462 | 570 | 3.361 | 2.698 | 6.964 | 8.479 | 20.88% | 2.98% | 0.35% |
| **HET** | Skeleton-mid | 571 | 2.266 | 2.462 | 570 | 2.664 | 2.073 | 5.545 | 7.196 | 13.16% | 1.23% | 0.00% |

**Po（阳性，50 例，探索性）**

| 模型 | 方法 | N | Card MAE | Ref MAE | Full n | Full MAE | Full MedAE | Full P90 | Full P95 | >5° | >10° | >20° |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **E0** | OBB | 50 | 7.379 | 2.643 | 50 | 7.619 | 5.035 | 16.267 | 23.278 | 50.00% | 26.00% | 8.00% |
| **E0** | Skeleton-mid | 50 | 6.125 | 2.643 | 50 | 6.506 | 3.360 | 15.675 | 19.611 | 40.00% | 20.00% | 6.00% |
| **E3** | OBB | 50 | 6.609 | 2.515 | 50 | 7.408 | 3.906 | 17.574 | 25.959 | 42.00% | 20.00% | 8.00% |
| **E3** | Skeleton-mid | 50 | 7.649 | 2.515 | 50 | 7.362 | 3.598 | 15.667 | 27.632 | 38.00% | 22.00% | 6.00% |
| **HET** | OBB | 50 | 7.360 | 2.537 | 50 | 6.784 | 3.720 | 17.932 | 22.982 | 42.00% | 20.00% | 10.00% |
| **HET** | Skeleton-mid | 50 | 7.055 | 2.537 | 50 | 7.887 | 4.200 | 22.675 | 29.511 | 44.00% | 22.00% | 12.00% |

**读数：**
- Skeleton 在内部使 Card MAE 下降 0.30–0.53°，Full MAE 下降 0.47–0.62°，三者 CI 均排除 0。
- Ne 上三模型 Full 均显著改善（−0.55 ~ −0.63°）；Po 上方向不一致，HET 的 Po Full 反而从 6.78° 升到 7.89°（50 例，探索性）。
- Skeleton 下三模型内部差异全部不显著：E3−E0 Full +0.128 [−0.068,+0.358]，HET−E0 +0.074 [−0.087,+0.253]，HET−E3 −0.047 [−0.258,+0.142]。

---

## 4. 外部 853 例

### 4.1 外部总体

| 模型 | 方法 | N | Card MAE | Ref MAE | Full n | Full MAE | Full MedAE | Full P90 | Full P95 | >5° | >10° | >20° |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **E0** | OBB | 853 | 2.906 | 2.701 | 853 | 3.739 | 3.077 | 7.700 | 9.351 | 26.49% | 3.87% | 0.12% |
| **E0** | Skeleton-mid | 853 | 2.544 | 2.701 | 853 | 3.228 | 2.680 | 6.653 | 7.951 | 19.93% | 1.64% | 0.23% |
| **E3** | OBB | 853 | 2.822 | 2.822 | 853 | 3.749 | 3.016 | 7.395 | 8.929 | 25.91% | 3.52% | 0.35% |
| **E3** | Skeleton-mid | 853 | 2.593 | 2.822 | 853 | 3.256 | 2.666 | 6.416 | 7.427 | 18.87% | 1.29% | 0.47% |
| **HET** | OBB | 853 | 2.713 | 2.904 | 853 | 3.723 | 3.039 | 7.410 | 8.624 | 26.26% | 2.93% | 0.35% |
| **HET** | Skeleton-mid | 853 | 2.532 | 2.904 | 853 | 3.335 | 2.709 | 6.265 | 7.384 | 19.70% | 1.41% | 0.59% |

**外部 Ne（834 例）**

| 模型 | 方法 | N | Card MAE | Ref MAE | Full n | Full MAE | Full MedAE | Full P90 | Full P95 | >5° | >10° | >20° |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **E0** | OBB | 834 | 2.841 | 2.697 | 834 | 3.689 | 3.059 | 7.526 | 9.191 | 26.02% | 3.60% | 0.12% |
| **E0** | Skeleton-mid | 834 | 2.468 | 2.697 | 834 | 3.173 | 2.694 | 6.617 | 7.928 | 19.78% | 1.56% | 0.12% |
| **E3** | OBB | 834 | 2.709 | 2.814 | 834 | 3.672 | 3.000 | 7.314 | 8.913 | 25.66% | 3.48% | 0.24% |
| **E3** | Skeleton-mid | 834 | 2.471 | 2.814 | 834 | 3.201 | 2.672 | 6.379 | 7.321 | 18.59% | 1.08% | 0.36% |
| **HET** | OBB | 834 | 2.689 | 2.908 | 834 | 3.708 | 3.035 | 7.313 | 8.588 | 26.02% | 3.00% | 0.36% |
| **HET** | Skeleton-mid | 834 | 2.434 | 2.908 | 834 | 3.251 | 2.708 | 6.237 | 7.341 | 19.54% | 1.08% | 0.48% |

**外部 Po（19 例，探索性）**

| 模型 | 方法 | N | Card MAE | Ref MAE | Full n | Full MAE | Full MedAE | Full P90 | Full P95 | >5° | >10° | >20° |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **E0** | OBB | 19 | 5.754 | 2.857 | 19 | 5.976 | 4.317 | 11.563 | 17.496 | 47.37% | 15.79% | 0.00% |
| **E0** | Skeleton-mid | 19 | 5.895 | 2.857 | 19 | 5.671 | 1.702 | 7.424 | 13.023 | 26.32% | 5.26% | 5.26% |
| **E3** | OBB | 19 | 7.781 | 3.150 | 19 | 7.104 | 4.682 | 8.743 | 13.887 | 36.84% | 5.26% | 5.26% |
| **E3** | Skeleton-mid | 19 | 7.954 | 3.150 | 19 | 5.646 | 2.135 | 10.385 | 15.223 | 31.58% | 10.53% | 5.26% |
| **HET** | OBB | 19 | 3.772 | 2.729 | 19 | 4.388 | 3.857 | 8.568 | 8.986 | 36.84% | 0.00% | 0.00% |
| **HET** | Skeleton-mid | 19 | 6.844 | 2.729 | 19 | 6.999 | 2.721 | 17.464 | 21.821 | 26.32% | 15.79% | 5.26% |

### 4.2 多中心 442 例

| 模型 | 方法 | N | Card MAE | Ref MAE | Full n | Full MAE | Full MedAE | Full P90 | Full P95 | >5° | >10° | >20° |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **E0** | OBB | 442 | 3.205 | 2.856 | 442 | 4.088 | 3.304 | 8.753 | 10.507 | 31.22% | 6.11% | 0.23% |
| **E0** | Skeleton-mid | 442 | 2.612 | 2.856 | 442 | 3.352 | 2.781 | 7.193 | 8.298 | 21.95% | 2.49% | 0.00% |
| **E3** | OBB | 442 | 3.026 | 3.118 | 442 | 4.092 | 3.190 | 7.861 | 10.097 | 28.73% | 5.20% | 0.68% |
| **E3** | Skeleton-mid | 442 | 2.767 | 3.118 | 442 | 3.425 | 2.819 | 6.704 | 8.004 | 20.14% | 2.26% | 0.68% |
| **HET** | OBB | 442 | 2.865 | 3.281 | 442 | 4.080 | 3.121 | 8.036 | 9.784 | 29.19% | 4.52% | 0.68% |
| **HET** | Skeleton-mid | 442 | 2.624 | 3.281 | 442 | 3.555 | 2.842 | 6.520 | 7.682 | 20.14% | 2.49% | 0.90% |

**多中心 Ne（434）**

| 模型 | 方法 | N | Card MAE | Ref MAE | Full n | Full MAE | Full MedAE | Full P90 | Full P95 | >5° | >10° | >20° |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **E0** | OBB | 434 | 3.102 | 2.855 | 434 | 4.034 | 3.304 | 8.507 | 10.309 | 31.11% | 5.76% | 0.23% |
| **E0** | Skeleton-mid | 434 | 2.580 | 2.855 | 434 | 3.376 | 2.813 | 7.191 | 8.354 | 22.12% | 2.53% | 0.00% |
| **E3** | OBB | 434 | 2.835 | 3.096 | 434 | 3.982 | 3.190 | 7.855 | 9.995 | 28.80% | 5.07% | 0.46% |
| **E3** | Skeleton-mid | 434 | 2.621 | 3.096 | 434 | 3.419 | 2.832 | 6.684 | 7.821 | 20.05% | 2.07% | 0.69% |
| **HET** | OBB | 434 | 2.836 | 3.283 | 434 | 4.090 | 3.121 | 8.012 | 9.826 | 29.49% | 4.61% | 0.69% |
| **HET** | Skeleton-mid | 434 | 2.542 | 3.283 | 434 | 3.509 | 2.850 | 6.429 | 7.677 | 20.05% | 2.07% | 0.92% |

**多中心 Po（8，探索性）**

| 模型 | 方法 | N | Card MAE | Ref MAE | Full n | Full MAE | Full MedAE | Full P90 | Full P95 | >5° | >10° | >20° |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **E0** | OBB | 8 | 8.751 | 2.905 | 8 | 7.000 | 3.640 | 17.920 | 18.662 | 37.50% | 25.00% | 0.00% |
| **E0** | Skeleton-mid | 8 | 4.340 | 2.905 | 8 | 2.043 | 1.473 | 3.445 | 5.364 | 12.50% | 0.00% | 0.00% |
| **E3** | OBB | 8 | 13.366 | 4.285 | 8 | 10.090 | 3.339 | 22.232 | 40.471 | 25.00% | 12.50% | 12.50% |
| **E3** | Skeleton-mid | 8 | 10.658 | 4.285 | 8 | 3.702 | 1.859 | 10.578 | 11.254 | 25.00% | 12.50% | 0.00% |
| **HET** | OBB | 8 | 4.439 | 3.165 | 8 | 3.552 | 3.044 | 5.995 | 7.482 | 12.50% | 0.00% | 0.00% |
| **HET** | Skeleton-mid | 8 | 7.101 | 3.165 | 8 | 6.002 | 2.572 | 17.587 | 18.016 | 25.00% | 25.00% | 0.00% |

### 4.3 前瞻 411 例

| 模型 | 方法 | N | Card MAE | Ref MAE | Full n | Full MAE | Full MedAE | Full P90 | Full P95 | >5° | >10° | >20° |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **E0** | OBB | 411 | 2.585 | 2.534 | 411 | 3.365 | 2.888 | 6.770 | 8.013 | 21.41% | 1.46% | 0.00% |
| **E0** | Skeleton-mid | 411 | 2.472 | 2.534 | 411 | 3.095 | 2.625 | 5.950 | 6.928 | 17.76% | 0.73% | 0.49% |
| **E3** | OBB | 411 | 2.604 | 2.503 | 411 | 3.379 | 2.975 | 6.737 | 8.222 | 22.87% | 1.70% | 0.00% |
| **E3** | Skeleton-mid | 411 | 2.407 | 2.503 | 411 | 3.074 | 2.518 | 6.017 | 6.902 | 17.52% | 0.24% | 0.24% |
| **HET** | OBB | 411 | 2.549 | 2.498 | 411 | 3.339 | 2.901 | 6.934 | 8.002 | 23.11% | 1.22% | 0.00% |
| **HET** | Skeleton-mid | 411 | 2.434 | 2.498 | 411 | 3.098 | 2.596 | 6.012 | 7.019 | 19.22% | 0.24% | 0.24% |

**前瞻 Ne（400）**

| 模型 | 方法 | N | Card MAE | Ref MAE | Full n | Full MAE | Full MedAE | Full P90 | Full P95 | >5° | >10° | >20° |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **E0** | OBB | 400 | 2.557 | 2.526 | 400 | 3.313 | 2.855 | 6.595 | 7.908 | 20.50% | 1.25% | 0.00% |
| **E0** | Skeleton-mid | 400 | 2.346 | 2.526 | 400 | 2.952 | 2.589 | 5.887 | 6.879 | 17.25% | 0.50% | 0.25% |
| **E3** | OBB | 400 | 2.573 | 2.508 | 400 | 3.336 | 2.942 | 6.686 | 8.008 | 22.25% | 1.75% | 0.00% |
| **E3** | Skeleton-mid | 400 | 2.308 | 2.508 | 400 | 2.964 | 2.515 | 6.007 | 6.821 | 17.00% | 0.00% | 0.00% |
| **HET** | OBB | 400 | 2.529 | 2.500 | 400 | 3.293 | 2.875 | 6.712 | 7.938 | 22.25% | 1.25% | 0.00% |
| **HET** | Skeleton-mid | 400 | 2.317 | 2.500 | 400 | 2.971 | 2.591 | 5.934 | 6.982 | 19.00% | 0.00% | 0.00% |

**前瞻 Po（11，探索性）**

| 模型 | 方法 | N | Card MAE | Ref MAE | Full n | Full MAE | Full MedAE | Full P90 | Full P95 | >5° | >10° | >20° |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **E0** | OBB | 11 | 3.574 | 2.822 | 11 | 5.231 | 5.320 | 9.214 | 9.673 | 54.55% | 9.09% | 0.00% |
| **E0** | Skeleton-mid | 11 | 7.026 | 2.822 | 11 | 8.309 | 3.964 | 7.989 | 33.160 | 36.36% | 9.09% | 9.09% |
| **E3** | OBB | 11 | 3.719 | 2.324 | 11 | 4.933 | 4.777 | 8.702 | 8.805 | 45.45% | 0.00% | 0.00% |
| **E3** | Skeleton-mid | 11 | 5.988 | 2.324 | 11 | 7.061 | 3.453 | 9.900 | 27.378 | 36.36% | 9.09% | 9.09% |
| **HET** | OBB | 11 | 3.287 | 2.411 | 11 | 4.995 | 5.154 | 8.468 | 8.808 | 54.55% | 0.00% | 0.00% |
| **HET** | Skeleton-mid | 11 | 6.658 | 2.411 | 11 | 7.724 | 3.712 | 8.646 | 30.423 | 27.27% | 9.09% | 9.09% |

### 4.4 队列读数

- **多中心是 Skeleton 收益最大的队列**：Full MAE 下降 E0 −0.736、E3 −0.668、HET −0.526，三者 CI 均排除 0。
- **前瞻收益小且不稳定**：E0 −0.269 [−0.553,+0.082]、E3 −0.305 [−0.529,−0.030]、HET −0.240 [−0.490,+0.067]，仅 E3 显著。
- **Card 单轴**：外部总体只有 E0 显著（−0.362），E3/HET 的 CI 含 0（−0.229、−0.181）。在多中心，E3/HET 的 Card 改善同样不显著。
- **Ne 与 Po 收益不同**：外部 Ne 的 Full 改善为 −0.52/−0.47/−0.46，均显著；Po 仅 19 例，方向不稳定（E0 −0.31、E3 −1.46、HET **+2.61**），不能下结论。
- 多中心 Po 仅 8 例，E0 从 7.00° 降到 2.04°，但 HET 从 3.55° 升到 6.00°，是明显的方向不一致，属探索性。

---

## 5. Skeleton − OBB 配对 Bootstrap（10000 次，seed 42）

| 队列 | 比较 | 指标 | n | ΔMAE | 95% CI | 显著 |
|---|---|---|---:|---:|---|---|
| Internal | E0 Skeleton-OBB | card | 621 | -0.460 | [-0.707, -0.192] | 是 |
| Internal | E3 Skeleton-OBB | card | 621 | -0.301 | [-0.562, -0.011] | 是 |
| Internal | HET Skeleton-OBB | card | 621 | -0.534 | [-0.784, -0.297] | 是 |
| Internal | E0 Skeleton-OBB | ref | 621 | +0.000 | [+0.000, +0.000] | 否 |
| Internal | E3 Skeleton-OBB | ref | 621 | +0.000 | [+0.000, +0.000] | 否 |
| Internal | HET Skeleton-OBB | ref | 620 | +0.000 | [+0.000, +0.000] | 否 |
| Internal | E0 Skeleton-OBB | full | 621 | -0.623 | [-0.809, -0.442] | 是 |
| Internal | E3 Skeleton-OBB | full | 621 | -0.469 | [-0.707, -0.212] | 是 |
| Internal | HET Skeleton-OBB | full | 620 | -0.552 | [-0.790, -0.310] | 是 |
| External | E0 Skeleton-OBB | card | 853 | -0.362 | [-0.558, -0.149] | 是 |
| External | E3 Skeleton-OBB | card | 853 | -0.229 | [-0.426, +0.005] | 否 |
| External | HET Skeleton-OBB | card | 853 | -0.181 | [-0.369, +0.030] | 否 |
| External | E0 Skeleton-OBB | ref | 853 | +0.000 | [+0.000, +0.000] | 否 |
| External | E3 Skeleton-OBB | ref | 853 | +0.000 | [+0.000, +0.000] | 否 |
| External | HET Skeleton-OBB | ref | 853 | +0.000 | [+0.000, +0.000] | 否 |
| External | E0 Skeleton-OBB | full | 853 | -0.511 | [-0.701, -0.302] | 是 |
| External | E3 Skeleton-OBB | full | 853 | -0.493 | [-0.704, -0.287] | 是 |
| External | HET Skeleton-OBB | full | 853 | -0.388 | [-0.571, -0.184] | 是 |
| Multicenter | E0 Skeleton-OBB | card | 442 | -0.593 | [-0.851, -0.340] | 是 |
| Multicenter | E3 Skeleton-OBB | card | 442 | -0.259 | [-0.567, +0.127] | 否 |
| Multicenter | HET Skeleton-OBB | card | 442 | -0.241 | [-0.512, +0.054] | 否 |
| Multicenter | E0 Skeleton-OBB | ref | 442 | +0.000 | [+0.000, +0.000] | 否 |
| Multicenter | E3 Skeleton-OBB | ref | 442 | +0.000 | [+0.000, +0.000] | 否 |
| Multicenter | HET Skeleton-OBB | ref | 442 | +0.000 | [+0.000, +0.000] | 否 |
| Multicenter | E0 Skeleton-OBB | full | 442 | -0.736 | [-0.979, -0.497] | 是 |
| Multicenter | E3 Skeleton-OBB | full | 442 | -0.668 | [-1.007, -0.362] | 是 |
| Multicenter | HET Skeleton-OBB | full | 442 | -0.526 | [-0.784, -0.246] | 是 |
| Prospective | E0 Skeleton-OBB | card | 411 | -0.113 | [-0.400, +0.243] | 否 |
| Prospective | E3 Skeleton-OBB | card | 411 | -0.197 | [-0.415, +0.065] | 否 |
| Prospective | HET Skeleton-OBB | card | 411 | -0.116 | [-0.355, +0.185] | 否 |
| Prospective | E0 Skeleton-OBB | ref | 411 | +0.000 | [+0.000, +0.000] | 否 |
| Prospective | E3 Skeleton-OBB | ref | 411 | +0.000 | [+0.000, +0.000] | 否 |
| Prospective | HET Skeleton-OBB | ref | 411 | +0.000 | [+0.000, +0.000] | 否 |
| Prospective | E0 Skeleton-OBB | full | 411 | -0.269 | [-0.553, +0.082] | 否 |
| Prospective | E3 Skeleton-OBB | full | 411 | -0.305 | [-0.529, -0.030] | 是 |
| Prospective | HET Skeleton-OBB | full | 411 | -0.240 | [-0.490, +0.067] | 否 |
| Multicenter_Ne | E0 Skeleton-OBB | card | 434 | -0.523 | [-0.773, -0.279] | 是 |
| Multicenter_Ne | E3 Skeleton-OBB | card | 434 | -0.214 | [-0.534, +0.177] | 否 |
| Multicenter_Ne | HET Skeleton-OBB | card | 434 | -0.294 | [-0.553, -0.021] | 是 |
| Multicenter_Ne | E0 Skeleton-OBB | ref | 434 | +0.000 | [+0.000, +0.000] | 否 |
| Multicenter_Ne | E3 Skeleton-OBB | ref | 434 | +0.000 | [+0.000, +0.000] | 否 |
| Multicenter_Ne | HET Skeleton-OBB | ref | 434 | +0.000 | [+0.000, +0.000] | 否 |
| Multicenter_Ne | E0 Skeleton-OBB | full | 434 | -0.658 | [-0.898, -0.436] | 是 |
| Multicenter_Ne | E3 Skeleton-OBB | full | 434 | -0.562 | [-0.821, -0.304] | 是 |
| Multicenter_Ne | HET Skeleton-OBB | full | 434 | -0.581 | [-0.835, -0.314] | 是 |
| Multicenter_Po | E0 Skeleton-OBB | card | 8 | -4.411 | [-8.690, -0.830] | 是 |
| Multicenter_Po | E3 Skeleton-OBB | card | 8 | -2.708 | [-5.257, -0.719] | 是 |
| Multicenter_Po | HET Skeleton-OBB | card | 8 | +2.662 | [-1.364, +8.833] | 否 |
| Multicenter_Po | E0 Skeleton-OBB | ref | 8 | +0.000 | [+0.000, +0.000] | 否 |
| Multicenter_Po | E3 Skeleton-OBB | ref | 8 | +0.000 | [+0.000, +0.000] | 否 |
| Multicenter_Po | HET Skeleton-OBB | ref | 8 | +0.000 | [+0.000, +0.000] | 否 |
| Multicenter_Po | E0 Skeleton-OBB | full | 8 | -4.957 | [-9.081, -1.543] | 是 |
| Multicenter_Po | E3 Skeleton-OBB | full | 8 | -6.388 | [-18.363, +0.429] | 否 |
| Multicenter_Po | HET Skeleton-OBB | full | 8 | +2.450 | [-0.980, +6.801] | 否 |
| Prospective_Ne | E0 Skeleton-OBB | card | 400 | -0.211 | [-0.417, +0.012] | 否 |
| Prospective_Ne | E3 Skeleton-OBB | card | 400 | -0.265 | [-0.436, -0.094] | 是 |
| Prospective_Ne | HET Skeleton-OBB | card | 400 | -0.211 | [-0.385, -0.043] | 是 |
| Prospective_Ne | E0 Skeleton-OBB | ref | 400 | +0.000 | [+0.000, +0.000] | 否 |
| Prospective_Ne | E3 Skeleton-OBB | ref | 400 | +0.000 | [+0.000, +0.000] | 否 |
| Prospective_Ne | HET Skeleton-OBB | ref | 400 | +0.000 | [+0.000, +0.000] | 否 |
| Prospective_Ne | E0 Skeleton-OBB | full | 400 | -0.362 | [-0.566, -0.143] | 是 |
| Prospective_Ne | E3 Skeleton-OBB | full | 400 | -0.372 | [-0.540, -0.199] | 是 |
| Prospective_Ne | HET Skeleton-OBB | full | 400 | -0.322 | [-0.499, -0.144] | 是 |
| Prospective_Po | E0 Skeleton-OBB | card | 11 | +3.452 | [-2.529, +13.213] | 否 |
| Prospective_Po | E3 Skeleton-OBB | card | 11 | +2.269 | [-2.241, +9.258] | 否 |
| Prospective_Po | HET Skeleton-OBB | card | 11 | +3.371 | [-1.681, +11.814] | 否 |
| Prospective_Po | E0 Skeleton-OBB | ref | 11 | +0.000 | [+0.000, +0.000] | 否 |
| Prospective_Po | E3 Skeleton-OBB | ref | 11 | +0.000 | [+0.000, +0.000] | 否 |
| Prospective_Po | HET Skeleton-OBB | ref | 11 | +0.000 | [+0.000, +0.000] | 否 |
| Prospective_Po | E0 Skeleton-OBB | full | 11 | +3.078 | [-2.339, +12.700] | 否 |
| Prospective_Po | E3 Skeleton-OBB | full | 11 | +2.128 | [-2.314, +9.482] | 否 |
| Prospective_Po | HET Skeleton-OBB | full | 11 | +2.729 | [-2.053, +11.200] | 否 |

**要点：**
- Reference 全部为 **0.000 [0.000, 0.000]**，逐例完全不变。
- Full 改善在内部（3/3）与外部总体（3/3）、多中心（3/3）显著；前瞻仅 E3 显著。
- Card 改善的显著性弱于 Full：外部 E3/HET 的 Card CI 均含 0，但其 Full 仍显著，说明 Full 收益并非完全由 Card 均值驱动，也来自尾部重分布。

---

## 6. 模型间比较

### 6.1 Skeleton 下

| 队列 | 比较 | 指标 | n | ΔMAE | 95% CI | 显著 |
|---|---|---|---:|---:|---|---|
| Internal | E3-E0 (Skeleton) | card | 621 | +0.112 | [-0.083, +0.364] | 否 |
| Internal | HET-E0 (Skeleton) | card | 621 | +0.024 | [-0.180, +0.222] | 否 |
| Internal | HET-E3 (Skeleton) | card | 621 | -0.088 | [-0.343, +0.136] | 否 |
| Internal | E3-E0 (Skeleton) | ref | 621 | -0.110 | [-0.312, +0.018] | 否 |
| Internal | HET-E0 (Skeleton) | ref | 620 | -0.110 | [-0.310, +0.019] | 否 |
| Internal | HET-E3 (Skeleton) | ref | 620 | +0.008 | [-0.039, +0.058] | 否 |
| Internal | E3-E0 (Skeleton) | full | 621 | +0.128 | [-0.068, +0.358] | 否 |
| Internal | HET-E0 (Skeleton) | full | 620 | +0.074 | [-0.087, +0.253] | 否 |
| Internal | HET-E3 (Skeleton) | full | 620 | -0.047 | [-0.258, +0.142] | 否 |
| External | E3-E0 (Skeleton) | card | 853 | +0.049 | [-0.131, +0.275] | 否 |
| External | HET-E0 (Skeleton) | card | 853 | -0.012 | [-0.131, +0.123] | 否 |
| External | HET-E3 (Skeleton) | card | 853 | -0.061 | [-0.277, +0.116] | 否 |
| External | E3-E0 (Skeleton) | ref | 853 | +0.121 | [-0.054, +0.349] | 否 |
| External | HET-E0 (Skeleton) | ref | 853 | +0.203 | [-0.020, +0.482] | 否 |
| External | HET-E3 (Skeleton) | ref | 853 | +0.082 | [-0.045, +0.262] | 否 |
| External | E3-E0 (Skeleton) | full | 853 | +0.027 | [-0.143, +0.223] | 否 |
| External | HET-E0 (Skeleton) | full | 853 | +0.106 | [-0.081, +0.324] | 否 |
| External | HET-E3 (Skeleton) | full | 853 | +0.079 | [-0.055, +0.228] | 否 |
| Multicenter | E3-E0 (Skeleton) | card | 442 | +0.155 | [-0.161, +0.577] | 否 |
| Multicenter | HET-E0 (Skeleton) | card | 442 | +0.012 | [-0.182, +0.248] | 否 |
| Multicenter | HET-E3 (Skeleton) | card | 442 | -0.142 | [-0.553, +0.180] | 否 |
| Multicenter | E3-E0 (Skeleton) | ref | 442 | +0.261 | [-0.066, +0.679] | 否 |
| Multicenter | HET-E0 (Skeleton) | ref | 442 | +0.425 | [-0.002, +0.957] | 否 |
| Multicenter | HET-E3 (Skeleton) | ref | 442 | +0.163 | [-0.073, +0.506] | 否 |
| Multicenter | E3-E0 (Skeleton) | full | 442 | +0.072 | [-0.216, +0.410] | 否 |
| Multicenter | HET-E0 (Skeleton) | full | 442 | +0.202 | [-0.142, +0.602] | 否 |
| Multicenter | HET-E3 (Skeleton) | full | 442 | +0.130 | [-0.113, +0.408] | 否 |
| Prospective | E3-E0 (Skeleton) | card | 411 | -0.065 | [-0.212, +0.059] | 否 |
| Prospective | HET-E0 (Skeleton) | card | 411 | -0.038 | [-0.168, +0.075] | 否 |
| Prospective | HET-E3 (Skeleton) | card | 411 | +0.027 | [-0.048, +0.107] | 否 |
| Prospective | E3-E0 (Skeleton) | ref | 411 | -0.031 | [-0.093, +0.031] | 否 |
| Prospective | HET-E0 (Skeleton) | ref | 411 | -0.036 | [-0.101, +0.027] | 否 |
| Prospective | HET-E3 (Skeleton) | ref | 411 | -0.006 | [-0.052, +0.039] | 否 |
| Prospective | E3-E0 (Skeleton) | full | 411 | -0.021 | [-0.194, +0.126] | 否 |
| Prospective | HET-E0 (Skeleton) | full | 411 | +0.003 | [-0.144, +0.132] | 否 |
| Prospective | HET-E3 (Skeleton) | full | 411 | +0.024 | [-0.061, +0.116] | 否 |
| Multicenter_Ne | E3-E0 (Skeleton) | card | 434 | +0.041 | [-0.203, +0.412] | 否 |
| Multicenter_Ne | HET-E0 (Skeleton) | card | 434 | -0.038 | [-0.220, +0.186] | 否 |
| Multicenter_Ne | HET-E3 (Skeleton) | card | 434 | -0.079 | [-0.456, +0.211] | 否 |
| Multicenter_Ne | E3-E0 (Skeleton) | ref | 434 | +0.241 | [-0.095, +0.669] | 否 |
| Multicenter_Ne | HET-E0 (Skeleton) | ref | 434 | +0.428 | [-0.010, +0.972] | 否 |
| Multicenter_Ne | HET-E3 (Skeleton) | ref | 434 | +0.187 | [-0.051, +0.532] | 否 |
| Multicenter_Ne | E3-E0 (Skeleton) | full | 434 | +0.043 | [-0.246, +0.393] | 否 |
| Multicenter_Ne | HET-E0 (Skeleton) | full | 434 | +0.133 | [-0.203, +0.528] | 否 |
| Multicenter_Ne | HET-E3 (Skeleton) | full | 434 | +0.090 | [-0.156, +0.364] | 否 |
| Multicenter_Po | E3-E0 (Skeleton) | card | 8 | +6.318 | [-0.531, +19.086] | 否 |
| Multicenter_Po | HET-E0 (Skeleton) | card | 8 | +2.761 | [-0.926, +7.424] | 否 |
| Multicenter_Po | HET-E3 (Skeleton) | card | 8 | -3.558 | [-14.849, +4.365] | 否 |
| Multicenter_Po | E3-E0 (Skeleton) | ref | 8 | +1.380 | [+0.413, +2.635] | 是 |
| Multicenter_Po | HET-E0 (Skeleton) | ref | 8 | +0.260 | [-0.294, +1.112] | 否 |
| Multicenter_Po | HET-E3 (Skeleton) | ref | 8 | -1.120 | [-2.416, -0.227] | 是 |
| Multicenter_Po | E3-E0 (Skeleton) | full | 8 | +1.659 | [-0.332, +4.124] | 否 |
| Multicenter_Po | HET-E0 (Skeleton) | full | 8 | +3.959 | [+0.411, +8.347] | 是 |
| Multicenter_Po | HET-E3 (Skeleton) | full | 8 | +2.300 | [+0.565, +4.419] | 是 |
| Prospective_Ne | E3-E0 (Skeleton) | card | 400 | -0.038 | [-0.176, +0.074] | 否 |
| Prospective_Ne | HET-E0 (Skeleton) | card | 400 | -0.029 | [-0.154, +0.079] | 否 |
| Prospective_Ne | HET-E3 (Skeleton) | card | 400 | +0.009 | [-0.059, +0.081] | 否 |
| Prospective_Ne | E3-E0 (Skeleton) | ref | 400 | -0.018 | [-0.083, +0.044] | 否 |
| Prospective_Ne | HET-E0 (Skeleton) | ref | 400 | -0.026 | [-0.090, +0.038] | 否 |
| Prospective_Ne | HET-E3 (Skeleton) | ref | 400 | -0.008 | [-0.054, +0.040] | 否 |
| Prospective_Ne | E3-E0 (Skeleton) | full | 400 | +0.013 | [-0.143, +0.151] | 否 |
| Prospective_Ne | HET-E0 (Skeleton) | full | 400 | +0.019 | [-0.124, +0.151] | 否 |
| Prospective_Ne | HET-E3 (Skeleton) | full | 400 | +0.007 | [-0.073, +0.087] | 否 |
| Prospective_Po | E3-E0 (Skeleton) | card | 11 | -1.038 | [-3.672, +0.498] | 否 |
| Prospective_Po | HET-E0 (Skeleton) | card | 11 | -0.369 | [-1.880, +0.798] | 否 |
| Prospective_Po | HET-E3 (Skeleton) | card | 11 | +0.670 | [-0.335, +2.111] | 否 |
| Prospective_Po | E3-E0 (Skeleton) | ref | 11 | -0.498 | [-0.847, -0.151] | 是 |
| Prospective_Po | HET-E0 (Skeleton) | ref | 11 | -0.411 | [-0.959, +0.104] | 否 |
| Prospective_Po | HET-E3 (Skeleton) | ref | 11 | +0.087 | [-0.196, +0.356] | 否 |
| Prospective_Po | E3-E0 (Skeleton) | full | 11 | -1.249 | [-3.903, +0.425] | 否 |
| Prospective_Po | HET-E0 (Skeleton) | full | 11 | -0.585 | [-1.924, +0.401] | 否 |
| Prospective_Po | HET-E3 (Skeleton) | full | 11 | +0.663 | [-0.398, +2.207] | 否 |

### 6.2 对照：OBB 下

| 队列 | 比较 | 指标 | n | ΔMAE | 95% CI | 显著 |
|---|---|---|---:|---:|---|---|
| Internal | E3-E0 (OBB) | card | 621 | -0.046 | [-0.192, +0.105] | 否 |
| Internal | HET-E0 (OBB) | card | 621 | +0.098 | [-0.056, +0.278] | 否 |
| Internal | HET-E3 (OBB) | card | 621 | +0.144 | [+0.012, +0.286] | 是 |
| Internal | E3-E0 (OBB) | ref | 621 | -0.110 | [-0.312, +0.018] | 否 |
| Internal | HET-E0 (OBB) | ref | 620 | -0.110 | [-0.310, +0.019] | 否 |
| Internal | HET-E3 (OBB) | ref | 620 | +0.008 | [-0.039, +0.058] | 否 |
| Internal | E3-E0 (OBB) | full | 621 | -0.026 | [-0.203, +0.170] | 否 |
| Internal | HET-E0 (OBB) | full | 620 | +0.003 | [-0.143, +0.152] | 否 |
| Internal | HET-E3 (OBB) | full | 620 | +0.035 | [-0.178, +0.217] | 否 |
| External | E3-E0 (OBB) | card | 853 | -0.084 | [-0.219, +0.067] | 否 |
| External | HET-E0 (OBB) | card | 853 | -0.193 | [-0.315, -0.078] | 是 |
| External | HET-E3 (OBB) | card | 853 | -0.110 | [-0.305, +0.025] | 否 |
| External | E3-E0 (OBB) | ref | 853 | +0.121 | [-0.054, +0.349] | 否 |
| External | HET-E0 (OBB) | ref | 853 | +0.203 | [-0.020, +0.482] | 否 |
| External | HET-E3 (OBB) | ref | 853 | +0.082 | [-0.045, +0.262] | 否 |
| External | E3-E0 (OBB) | full | 853 | +0.009 | [-0.175, +0.219] | 否 |
| External | HET-E0 (OBB) | full | 853 | -0.017 | [-0.194, +0.192] | 否 |
| External | HET-E3 (OBB) | full | 853 | -0.026 | [-0.210, +0.134] | 否 |
| Multicenter | E3-E0 (OBB) | card | 442 | -0.179 | [-0.413, +0.101] | 否 |
| Multicenter | HET-E0 (OBB) | card | 442 | -0.340 | [-0.552, -0.143] | 是 |
| Multicenter | HET-E3 (OBB) | card | 442 | -0.161 | [-0.529, +0.086] | 否 |
| Multicenter | E3-E0 (OBB) | ref | 442 | +0.261 | [-0.066, +0.679] | 否 |
| Multicenter | HET-E0 (OBB) | ref | 442 | +0.425 | [-0.002, +0.957] | 否 |
| Multicenter | HET-E3 (OBB) | ref | 442 | +0.163 | [-0.073, +0.506] | 否 |
| Multicenter | E3-E0 (OBB) | full | 442 | +0.004 | [-0.323, +0.383] | 否 |
| Multicenter | HET-E0 (OBB) | full | 442 | -0.008 | [-0.333, +0.376] | 否 |
| Multicenter | HET-E3 (OBB) | full | 442 | -0.012 | [-0.353, +0.280] | 否 |
| Prospective | E3-E0 (OBB) | card | 411 | +0.019 | [-0.076, +0.113] | 否 |
| Prospective | HET-E0 (OBB) | card | 411 | -0.036 | [-0.130, +0.059] | 否 |
| Prospective | HET-E3 (OBB) | card | 411 | -0.054 | [-0.135, +0.029] | 否 |
| Prospective | E3-E0 (OBB) | ref | 411 | -0.031 | [-0.093, +0.031] | 否 |
| Prospective | HET-E0 (OBB) | ref | 411 | -0.036 | [-0.101, +0.027] | 否 |
| Prospective | HET-E3 (OBB) | ref | 411 | -0.006 | [-0.052, +0.039] | 否 |
| Prospective | E3-E0 (OBB) | full | 411 | +0.014 | [-0.103, +0.131] | 否 |
| Prospective | HET-E0 (OBB) | full | 411 | -0.026 | [-0.141, +0.088] | 否 |
| Prospective | HET-E3 (OBB) | full | 411 | -0.040 | [-0.129, +0.049] | 否 |
| Multicenter_Ne | E3-E0 (OBB) | card | 434 | -0.267 | [-0.453, -0.092] | 是 |
| Multicenter_Ne | HET-E0 (OBB) | card | 434 | -0.266 | [-0.448, -0.090] | 是 |
| Multicenter_Ne | HET-E3 (OBB) | card | 434 | +0.001 | [-0.129, +0.131] | 否 |
| Multicenter_Ne | E3-E0 (OBB) | ref | 434 | +0.241 | [-0.095, +0.669] | 否 |
| Multicenter_Ne | HET-E0 (OBB) | ref | 434 | +0.428 | [-0.010, +0.972] | 否 |
| Multicenter_Ne | HET-E3 (OBB) | ref | 434 | +0.187 | [-0.051, +0.532] | 否 |
| Multicenter_Ne | E3-E0 (OBB) | full | 434 | -0.053 | [-0.346, +0.282] | 否 |
| Multicenter_Ne | HET-E0 (OBB) | full | 434 | +0.056 | [-0.268, +0.430] | 否 |
| Multicenter_Ne | HET-E3 (OBB) | full | 434 | +0.108 | [-0.083, +0.336] | 否 |
| Multicenter_Po | E3-E0 (OBB) | card | 8 | +4.616 | [-1.446, +15.419] | 否 |
| Multicenter_Po | HET-E0 (OBB) | card | 8 | -4.312 | [-10.176, -0.677] | 是 |
| Multicenter_Po | HET-E3 (OBB) | card | 8 | -8.927 | [-25.154, -0.313] | 是 |
| Multicenter_Po | E3-E0 (OBB) | ref | 8 | +1.380 | [+0.413, +2.635] | 是 |
| Multicenter_Po | HET-E0 (OBB) | ref | 8 | +0.260 | [-0.294, +1.112] | 否 |
| Multicenter_Po | HET-E3 (OBB) | ref | 8 | -1.120 | [-2.416, -0.227] | 是 |
| Multicenter_Po | E3-E0 (OBB) | full | 8 | +3.090 | [-4.345, +14.363] | 否 |
| Multicenter_Po | HET-E0 (OBB) | full | 8 | -3.447 | [-7.706, -0.179] | 是 |
| Multicenter_Po | HET-E3 (OBB) | full | 8 | -6.537 | [-20.650, +1.127] | 否 |
| Prospective_Ne | E3-E0 (OBB) | card | 400 | +0.016 | [-0.077, +0.113] | 否 |
| Prospective_Ne | HET-E0 (OBB) | card | 400 | -0.029 | [-0.123, +0.068] | 否 |
| Prospective_Ne | HET-E3 (OBB) | card | 400 | -0.044 | [-0.127, +0.039] | 否 |
| Prospective_Ne | E3-E0 (OBB) | ref | 400 | -0.018 | [-0.083, +0.044] | 否 |
| Prospective_Ne | HET-E0 (OBB) | ref | 400 | -0.026 | [-0.090, +0.038] | 否 |
| Prospective_Ne | HET-E3 (OBB) | ref | 400 | -0.008 | [-0.054, +0.040] | 否 |
| Prospective_Ne | E3-E0 (OBB) | full | 400 | +0.023 | [-0.092, +0.141] | 否 |
| Prospective_Ne | HET-E0 (OBB) | full | 400 | -0.020 | [-0.134, +0.099] | 否 |
| Prospective_Ne | HET-E3 (OBB) | full | 400 | -0.043 | [-0.133, +0.047] | 否 |
| Prospective_Po | E3-E0 (OBB) | card | 11 | +0.144 | [-0.536, +0.808] | 否 |
| Prospective_Po | HET-E0 (OBB) | card | 11 | -0.288 | [-0.976, +0.319] | 否 |
| Prospective_Po | HET-E3 (OBB) | card | 11 | -0.432 | [-0.913, +0.009] | 否 |
| Prospective_Po | E3-E0 (OBB) | ref | 11 | -0.498 | [-0.847, -0.151] | 是 |
| Prospective_Po | HET-E0 (OBB) | ref | 11 | -0.411 | [-0.959, +0.104] | 否 |
| Prospective_Po | HET-E3 (OBB) | ref | 11 | +0.087 | [-0.196, +0.356] | 否 |
| Prospective_Po | E3-E0 (OBB) | full | 11 | -0.298 | [-1.170, +0.590] | 否 |
| Prospective_Po | HET-E0 (OBB) | full | 11 | -0.236 | [-1.341, +0.822] | 否 |
| Prospective_Po | HET-E3 (OBB) | full | 11 | +0.062 | [-0.370, +0.521] | 否 |

**结论：Skeleton 没有改变模型排序，也没有让 E3/HET 显著优于 E0。**
- 外部总体 Skeleton Full：E3−E0 +0.027 [−0.143,+0.223]，HET−E0 +0.106 [−0.081,+0.324]，HET−E3 +0.079 [−0.055,+0.228]，全部跨 0。
- 内部同样全部跨 0。
- Multicenter_Po（8 例）出现 HET−E0 +3.96 [+0.41,+8.35] 与 HET−E3 +2.30 [+0.56,+4.42] 的"显著"结果，但样本仅 8 例，且 HET 的 Po Card 本身就是 7.10°，属探索性，不可外推。

---

## 7. 与高、中、低年资医生比较（外部 853 例）

医生数据来源：`local/phase12/card_axis_latent_corridor_pred_validation/doctor_card_angles.csv`（853 × 9，每位医生 853 例全覆盖）。
分组沿用历史协议：**High = D07–D09，Medium = D01–D03，Low = D04–D06**。
每组先算每位医生的 Full MAE，再取三人算术平均；AI 使用**完全相同 UID**与同一 `manual_full_angle`。
医生数据只覆盖外部 853 例，**内部 621 例无医生标注，因此不做内部医生比较**。

### 7.1 外部总体

| 来源 | n | Full MAE | Full MedAE | Full P90 | Full P95 | >5° | >10° |
|---|---:|---:|---:|---:|---:|---:|---:|
| High doctors | 853 | 2.898 | 2.636 | 5.516 | 6.609 | 14.19% | 0.94% |
| Medium doctors | 853 | 4.121 | 3.352 | 8.670 | 10.531 | 31.30% | 6.10% |
| Low doctors | 853 | 6.247 | 5.361 | 12.787 | 15.112 | 52.99% | 20.52% |
| E0 Skeleton | 853 | 3.228 | 2.680 | 6.653 | 7.951 | 19.93% | 1.64% |
| E3 Skeleton | 853 | 3.256 | 2.666 | 6.416 | 7.427 | 18.87% | 1.29% |
| HET Skeleton | 853 | 3.335 | 2.709 | 6.265 | 7.384 | 19.70% | 1.41% |

**AI（Skeleton）− 医生组配对 Bootstrap：**

| 模型 | 对照 | n | ΔFull（AI−医生） | 95% CI | 显著 |
|---|---|---:|---:|---|---|
| E0 | High 年资组 | 853 | +0.330 | [+0.098, +0.576] | 是 |
| E0 | Medium 年资组 | 853 | -0.893 | [-1.191, -0.590] | 是 |
| E0 | Low 年资组 | 853 | -3.019 | [-3.373, -2.662] | 是 |
| E3 | High 年资组 | 853 | +0.357 | [+0.106, +0.623] | 是 |
| E3 | Medium 年资组 | 853 | -0.865 | [-1.173, -0.546] | 是 |
| E3 | Low 年资组 | 853 | -2.992 | [-3.363, -2.622] | 是 |
| HET | High 年资组 | 853 | +0.437 | [+0.159, +0.735] | 是 |
| HET | Medium 年资组 | 853 | -0.786 | [-1.115, -0.437] | 是 |
| HET | Low 年资组 | 853 | -2.912 | [-3.304, -2.523] | 是 |

### 7.2 多中心

| 来源 | n | Full MAE | Full MedAE | Full P90 | Full P95 | >5° | >10° |
|---|---:|---:|---:|---:|---:|---:|---:|
| High doctors | 442 | 2.934 | 2.713 | 5.706 | 6.707 | 15.84% | 0.23% |
| Medium doctors | 442 | 4.294 | 3.503 | 9.276 | 10.801 | 33.03% | 6.56% |
| Low doctors | 442 | 6.264 | 5.384 | 12.544 | 15.168 | 52.49% | 21.04% |
| E0 Skeleton | 442 | 3.352 | 2.781 | 7.193 | 8.298 | 21.95% | 2.49% |
| E3 Skeleton | 442 | 3.425 | 2.819 | 6.704 | 8.004 | 20.14% | 2.26% |
| HET Skeleton | 442 | 3.555 | 2.842 | 6.520 | 7.682 | 20.14% | 2.49% |

| 模型 | 对照 | n | ΔFull（AI−医生） | 95% CI | 显著 |
|---|---|---:|---:|---|---|
| E0 | High 年资组 | 442 | +0.418 | [+0.133, +0.705] | 是 |
| E0 | Medium 年资组 | 442 | -0.942 | [-1.343, -0.549] | 是 |
| E0 | Low 年资组 | 442 | -2.912 | [-3.407, -2.427] | 是 |
| E3 | High 年资组 | 442 | +0.490 | [+0.122, +0.893] | 是 |
| E3 | Medium 年资组 | 442 | -0.869 | [-1.330, -0.395] | 是 |
| E3 | Low 年资组 | 442 | -2.840 | [-3.368, -2.283] | 是 |
| HET | High 年资组 | 442 | +0.620 | [+0.200, +1.094] | 是 |
| HET | Medium 年资组 | 442 | -0.739 | [-1.238, -0.193] | 是 |
| HET | Low 年资组 | 442 | -2.709 | [-3.287, -2.099] | 是 |

### 7.3 前瞻

| 来源 | n | Full MAE | Full MedAE | Full P90 | Full P95 | >5° | >10° |
|---|---:|---:|---:|---:|---:|---:|---:|
| High doctors | 411 | 2.860 | 2.579 | 5.369 | 6.159 | 12.41% | 1.70% |
| Medium doctors | 411 | 3.935 | 3.316 | 7.946 | 10.155 | 29.44% | 5.60% |
| Low doctors | 411 | 6.229 | 5.352 | 13.110 | 14.917 | 53.53% | 19.95% |
| E0 Skeleton | 411 | 3.095 | 2.625 | 5.950 | 6.928 | 17.76% | 0.73% |
| E3 Skeleton | 411 | 3.074 | 2.518 | 6.017 | 6.902 | 17.52% | 0.24% |
| HET Skeleton | 411 | 3.098 | 2.596 | 6.012 | 7.019 | 19.22% | 0.24% |

| 模型 | 对照 | n | ΔFull（AI−医生） | 95% CI | 显著 |
|---|---|---:|---:|---|---|
| E0 | High 年资组 | 411 | +0.235 | [-0.132, +0.652] | 否 |
| E0 | Medium 年资组 | 411 | -0.840 | [-1.256, -0.388] | 是 |
| E0 | Low 年资组 | 411 | -3.134 | [-3.649, -2.617] | 是 |
| E3 | High 年资组 | 411 | +0.214 | [-0.107, +0.560] | 否 |
| E3 | Medium 年资组 | 411 | -0.861 | [-1.253, -0.465] | 是 |
| E3 | Low 年资组 | 411 | -3.155 | [-3.639, -2.681] | 是 |
| HET | High 年资组 | 411 | +0.239 | [-0.097, +0.613] | 否 |
| HET | Medium 年资组 | 411 | -0.836 | [-1.241, -0.413] | 是 |
| HET | Low 年资组 | 411 | -3.131 | [-3.626, -2.640] | 是 |

### 7.4 医生比较结论

- **外部总体：AI 显著差于高年资组 +0.33/+0.36/+0.44°，显著优于中年资组 −0.79~−0.89°，显著优于低年资组 −2.91~−3.02°。**
- **多中心：差距最大。** AI 差于 High +0.42/+0.49/+0.62°，优于 Medium −0.74~−0.94°，优于 Low −2.71~−2.91°。
- **前瞻：AI 与 High 无统计学差异**（+0.24/+0.21/+0.24，CI 均跨 0），但仍显著优于 Medium 与 Low。
- 高年资组医生在外部 853 例的 Full MAE 为 **2.898°**，比最好的 AI（E0+Skeleton 3.228°）低 0.33°。P95 差距更明显：医生 6.61°，AI 7.38–7.95°。

---

## 8. 特别检查

### A. Reference 是否保持不变

**完全不变。** 对同一模型、同一 UID：
- 4422 个 model-case 的 OBB 与 Skeleton Reference Error 逐例差值 **恒为 0**；
- Bootstrap 差值 **0.000 [0.000, 0.000]**；
- OBB Full 与 Skeleton Full 的 NaN 模式完全一致（HET 内部 1 例除外，两方法同时 NaN）。

未发现任何 Reference 轴被 Skeleton 改动的证据。

### B. Full 改善来源（外部 853 例）

| 模型 | Card 改善 & Full 改善 | Card 改善 & Full 恶化 | Card 恶化 & Full 改善 | 均恶化 | Full 恶化 >10° | Full 改善 >10° |
|---|---:|---:|---:|---:|---:|---:|
| E0 | 358 | 117 | 137 | 241 | **2** | 3 |
| E3 | 343 | 126 | 136 | 248 | **2** | 4 |
| HET | 348 | 116 | 148 | 241 | **3** | 1 |

- 多数病例 Card 与 Full 同向，但 **Card 变化不能完全解释 Full 变化**：有 137–148 例 Card 恶化而 Full 改善，也有 116–126 例 Card 改善而 Full 恶化。这来自 Card 与 Ref 的相对夹角几何，不是计算错误。
- **Skeleton 引入了新的极端尾部失败**：外部 Full >20° 病例数由 E0 1→2、E3 3→4、HET 3→5；最大 Full 误差由 22.3° 升至 **58.3°**（E0 `case_Prospective_Po_01`，9.21°→58.33°）。
- 与此同时，>10° 病例数大幅下降（E0 33→14、E3 30→11、HET 25→12）。**Skeleton 是"压缩中上部、拉长极端尾部"的重分布，不是单调改善。**

### C. 五个严重 Reference 失败病例

| 病例 | 模型 | Ref Error | OBB Full | Skeleton Full | ΔFull | ID6 Dice |
|---|---|---:|---:|---:|---:|---:|
| `case_9e9b82732f` | E0 | 1.11 | 7.50 | 6.58 | -0.91 | 0.66 |
| `case_9e9b82732f` | E3 | 46.84 | 49.79 | 47.56 | -2.23 | 0.57 |
| `case_9e9b82732f` | HET | 45.51 | 48.51 | 49.79 | +1.28 | 0.56 |
| `case_f4e282445f` | E0 | 1.49 | 3.00 | 2.18 | -0.83 | 0.73 |
| `case_f4e282445f` | E3 | 60.98 | 0.40 | 1.33 | +0.93 | 0.70 |
| `case_f4e282445f` | HET | 62.58 | 1.40 | 0.81 | -0.58 | 0.79 |
| `case_3fbee8f425` | E0 | 4.55 | 0.47 | 0.11 | -0.36 | 0.62 |
| `case_3fbee8f425` | E3 | 39.31 | 36.42 | 34.31 | -2.11 | 0.58 |
| `case_3fbee8f425` | HET | 39.13 | 35.87 | 33.97 | -1.89 | 0.55 |
| `case_bda51e42d7` | E0 | 3.75 | 4.07 | 4.35 | +0.28 | 0.63 |
| `case_bda51e42d7` | E3 | 6.67 | 7.50 | 6.86 | -0.64 | 0.53 |
| `case_bda51e42d7` | HET | 40.16 | 40.42 | 40.85 | +0.43 | 0.59 |
| `case_140455af21` | E0 | 1.98 | 1.03 | 1.27 | +0.24 | 0.60 |
| `case_140455af21` | E3 | 2.20 | 0.69 | 0.70 | +0.01 | 0.54 |
| `case_140455af21` | HET | 58.70 | 1.65 | 5.25 | +3.60 | 0.55 |

**结论：**
- 5 例的 Reference Error 在 OBB 与 Skeleton 下**完全相同**，Skeleton 未修复任何 Reference 失败。
- Full 变化为 −2.23° ~ +3.60°，相对 35–49° 的 Reference 误差只是微小扰动。
- `case_140455af21`（HET）反而从 1.65° 恶化到 5.25°，是 Skeleton 的负向案例。
- `case_f4e282445f` 仍然呈现"Ref 61–63° 而 Full 0.4–1.3°"的隐藏失败，Skeleton 无法改变这一结构。

---

## 9. 结论

1. **Skeleton-mid 全部完成，4422/4422 有效，无回退、无删除。** Reference 轴逐例完全不变，所有 Full 变化只能来自 Card 几何。
2. **Skeleton 在总体和多数队列上显著改善 Full MAE**：内部 −0.47~−0.62°，外部 −0.39~−0.51°，多中心 −0.53~−0.74°；但前瞻仅 E3 达到显著，E0/HET 不显著。
3. **Card 单轴改善并不总显著**：外部 E3/HET 的 Card CI 含 0，而 Full 仍显著，说明收益部分来自误差重分布，而非单纯把 Card 轴算准。
4. **Skeleton 没有让 E3-Merged / HET-Merged 优于 E0。** 内部、外部、多中心、前瞻的模型间 Full 差异全部跨越 0；唯一的"显著"是 8 例多中心 Po，属探索性。
5. **AI 仍不及高年资医生组**（外部 +0.33~+0.44°，多中心 +0.42~+0.62°），但显著优于中、低年资组。**前瞻已与高年资组不可区分**（+0.21~+0.24，CI 跨 0）。
6. **Skeleton 有双面性：** >10° 病例数近乎减半（外部 33→14 等），但 >20° 极端病例增加，最大误差从 22° 升到 58°。部署前必须加骨架拓扑质量门与 OBB 回退，而不能只看 MAE。
7. **Reference 是三模型共同瓶颈**（外部 2.70–2.90°，多中心 2.86–3.28°），Skeleton 无法触及。任何后续提升 Full Angle 的工作都必须同时处理 Reference，否则 Card 改善会被 Ref 误差抵消。

### 下一步建议（不改变本轮结论）

1. 为 Skeleton 增加**预注册的拓扑质量门**：骨架分叉数、路径长度/面积比、端点修剪后残长；不达标即回退 OBB。用本轮 4422 例的失败清单预训练阈值，而不是调半径。
2. 单独建模 Reference：ID1 缺失/过小时的兜底（当前 HET 内部 1 例直接失败），以及多中心胸腔大面积错分导致的质心翻转。
3. 评价口径固定为**双指标**：Full MAE 与 Full >20° 计数，避免均值掩盖尾部恶化。
4. 不要在 Po（8/11/19 例）上做模型选择；现有 Po 差异不足以支持任何结论。

---

## 10. 附：逐例文件

`local/evaluation_merged/skeleton_mid_reevaluation/case_level.csv`，1474 行 × 65 列，含：
UID、cohort、class、fold、GT 三轴、三模型 OBB/Skeleton 的 Card/Ref/Full 角度与误差、Skeleton 有效标记与连通分量数、ID1/ID6 Dice、三组医生 Full 角与逐例误差。
