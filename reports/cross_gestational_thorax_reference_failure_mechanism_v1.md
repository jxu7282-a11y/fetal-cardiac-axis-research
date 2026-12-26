# 跨孕周胸腔四路线 Reference 失败机制分析 v1

**日期：** 2026-12-26
**性质：** 只读病例级分析；未训练、未推理、未占用 GPU、未改 GT/Fold/Manifest/checkpoint、未改历史报告与评价脚本、未执行 Git 写操作。
**对象：** 2026-12-25 完成的 Cross-Gestational Thorax 四路线（Binary / SDF / AWCL / Proto），对照冻结 E3 与历史 E0。
**核心问题：** 四种不同的中孕胸腔学习策略为什么没有带来稳定的早孕 Reference Axis 改善？是否受同一种解剖定位错误限制？

---

## 1. 数据来源与分析范围

### 1.1 输入（全部只读复用，未重新推理）

| 用途 | 路径 |
|---|---|
| 四路线内部 OOF 病例级指标 | `local/cross_gestational_thorax/evaluation/{binary,sdf,awcl,proto}/internal_case_level_metrics.csv` |
| 四路线外部 ensemble 病例级指标 | `local/cross_gestational_thorax/evaluation/{binary,sdf,awcl,proto}/external_case_level_metrics.csv` |
| 四路线预测 mask | `.../evaluation/{route}/internal_pred_oof/*.png`、`.../external_pred_ensemble/*.png` |
| 冻结 E3 病例级指标与 mask | `local/e3_encoder_only_transfer/evaluation/{internal,external}_case_level_metrics.csv`、`local/e3_encoder_only_transfer/results_nnunet/...`、`local/e3_encoder_only_transfer/evaluation/external_pred_ensemble/` |
| 历史 E0 病例级指标与 mask | `local/phase0/eval_E0_5fold_pooled_cases_withfold.csv`、`local/phase0/eval_E0_external_cases_extonly.csv`、`local/nnunet_results/Dataset501_EarlyRetroCardiac/...` |
| GT（角度 + `label_gold_path`） | `local/phase0/fixed_gt_v1.csv` |
| Fold / 队列 / UID→文件映射 | `local/phase0/fold_v2.csv`、`local/phase0/manifest_local_v1.csv`、`local/phase0/nnunet_case_map.csv` |
| 官方评价实现 | `scripts/72_evaluate_cross_gestational_thorax.py`、`src/cardiac_axis/masks.py`、`src/cardiac_axis/angles.py` |
| 既有连通域/严重度口径 | `scripts/42_id6_f0_field_audit.py`、`reports/early_thorax_ID6_FP_HN1_feasibility_v1.md` |

**E3 来源校正（重要）：** `scripts/72_evaluate_cross_gestational_thorax.py` 的 E3 基线指向 `local/e3_encoder_only_transfer/evaluation/...`，**不是** `local/evaluation_merged/e3_merged/`。本分析全部 E3 数值均由前者重算，且与官方 `*_case_level_metrics.csv` 逐例一致。

### 1.2 分析口径（全部沿用项目既有定义，未改动）

- **Reference 角度：** `p6 = largest_component(pred==6)`，`p1 = largest_component(pred==1)`（8 连通、最大面积）；质心用 `cv2.moments`（`masks._centroid`）；角度 `line_angle_from_points(c6, c1)`；误差 `axial_abs_error(pred_ref_axis, manual_ref_axis)`，GT 取自 `fixed_gt_v1.csv` 的冻结 `manual_ref_axis`。
- **ID6 远端假阳性（remote FP）：** 预测 ID6 的 8 连通分量中，**排除最大面积分量**后，与 GT ID6 **零重叠**的分量面积之和。
- **最大连通域劫持（hijack，严格判据）：** 预测 ID6 最大分量质心相对 GT ID6 最大分量质心位移 **> 50 px**，**且**该最大分量对 GT 最大分量的覆盖率（capture）**< 0.5**。50 px 来自项目既有严重度定义（`scripts/42_id6_f0_field_audit.py`、`early_thorax_ID6_FP_HN1_feasibility_v1.md`）；capture < 0.5 用于排除「整体大范围扩张导致质心漂移但主体仍正确」的情况。ID1 同构。
- **GT 覆盖率（capture）：** 预测该标签最大分量与 GT 该标签最大分量交集 / GT 最大分量面积。
- **Oracle 诊断（不可部署）：** 对 ID6、ID1 各自选取「质心最接近 GT 最大分量质心」的预测分量再算 Reference。**使用了 GT 信息，仅用于机制诊断，不是可部署方案。**
- **单位：** 仅有像素。`manifest_local_v1.csv` 与数据契约均无 spacing 字段，图像尺寸不一致（样本 852×1136 等），**无法换算 mm**；本报告所有距离均为 px，不冒充物理距离。

---

## 2. 数据完整性与病例匹配

| 检查项 | 结果 |
|---|---|
| 6 个模型（E0/E3/Binary/SDF/AWCL/Proto）× 1474 UID | 8,844 行，UID 集合完全一致，无缺失、无重复 |
| 队列分母 | Retrospective 621、Multicenter 442、Prospective 411 |
| mask 可读性与形状 | 全部可读，且与对应 GT 形状一致 |
| Reference 有效例数 | 四路线 621 / 442 / 411 全部有效 |
| E3 内部有效例数 | **620**（`case_76f17a4a28\|Ne\|retrospective` 预测无 ID1，`ref_error` 为 NaN） |
| 病例配对方式 | 严格按 UID join，未使用文件排序 |
| 内部 OOF 与外部 ensemble | 分开计算，未混合 |

**唯一数据缺口：** 无 spacing → 无法给出 mm 距离。以下所有「距离」均为 px，已在各表标注。

---

## 3. 四路线与 E3/E0 核心对比（Reference 角度误差，°）

| 队列 | 模型 | N_valid | MAE | Med | P90 | P95 | Acc@5 | Acc@7 | >10° | >20° |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Retrospective | E0 | 621 | 2.575 | 1.908 | 4.992 | 5.919 | 0.902 | 0.974 | 3 | 2 |
| Retrospective | E3 | 620 | **2.404** | 1.900 | 4.806 | 5.700 | 0.911 | 0.979 | 2 | 1 |
| Retrospective | Binary | 621 | 2.537 | 1.807 | 4.948 | 5.886 | 0.905 | 0.979 | 5 | 2 |
| Retrospective | SDF | 621 | 2.574 | 1.899 | 4.950 | 5.841 | 0.903 | 0.976 | 5 | 2 |
| Retrospective | AWCL | 621 | 2.626 | 1.817 | 4.836 | 5.923 | 0.910 | 0.974 | 6 | 3 |
| Retrospective | Proto | 621 | 2.603 | 1.867 | 5.080 | 5.955 | 0.894 | 0.976 | 5 | 2 |
| Multicenter | E0 | 442 | **2.856** | 2.475 | 5.508 | 6.512 | 0.842 | 0.959 | 3 | 0 |
| Multicenter | E3 | 442 | 3.311 | 2.542 | 5.627 | 6.908 | 0.855 | 0.952 | 7 | 5 |
| Multicenter | Binary | 442 | 3.364 | 2.431 | 5.794 | 7.345 | 0.851 | 0.943 | 9 | 5 |
| Multicenter | SDF | 442 | 3.234 | 2.583 | 5.563 | 6.927 | 0.842 | 0.950 | 5 | 4 |
| Multicenter | AWCL | 442 | 3.320 | 2.506 | 5.642 | 6.933 | 0.857 | 0.952 | 7 | 5 |
| Multicenter | Proto | 442 | 3.384 | 2.578 | 5.786 | 6.960 | 0.839 | 0.950 | 8 | 5 |
| Prospective | E0 | 411 | 2.534 | 2.354 | 4.853 | 5.610 | 0.915 | 0.985 | 1 | 0 |
| Prospective | E3 | 411 | 2.504 | 2.230 | 4.715 | 5.509 | 0.905 | 0.983 | 1 | 0 |
| Prospective | Binary | 411 | 2.568 | 2.329 | 5.010 | 5.798 | 0.898 | 0.985 | 2 | 0 |
| Prospective | SDF | 411 | 2.552 | 2.354 | 4.991 | 5.672 | 0.900 | 0.983 | 2 | 0 |
| Prospective | AWCL | 411 | 2.528 | 2.291 | 4.876 | 5.707 | 0.910 | 0.983 | 2 | 0 |
| Prospective | Proto | 411 | 2.530 | 2.288 | 4.879 | 5.633 | 0.912 | 0.985 | 2 | 0 |

**ID6 Dice（官方 `dice_id6`）：**

| 队列 | E0 | E3 | Binary | SDF | AWCL | Proto |
|---|---:|---:|---:|---:|---:|---:|
| Retrospective | 0.9644 | 0.9631 | 0.9617 | 0.9616 | 0.9616 | 0.9617 |
| Multicenter | 0.9516 | 0.9502 | 0.9496 | 0.9510 | 0.9499 | 0.9501 |
| Prospective | 0.9591 | 0.9579 | 0.9580 | 0.9582 | 0.9577 | 0.9582 |

**官方配对 Bootstrap（10,000 次、seed 42、同 UID，Reference 误差 Δ = 路线 − 基线）：**

| 队列 | 路线 | vs E3 Δ [95% CI] | p | vs E0 Δ [95% CI] | p |
|---|---|---|---|---|---|
| Multicenter | Binary | +0.052 [−0.256,+0.363] | 0.717 | **+0.508 [+0.082,+1.037]** | 0.014 |
| Multicenter | SDF | −0.078 [−0.289,+0.074] | 0.413 | **+0.377 [+0.005,+0.863]** | 0.046 |
| Multicenter | AWCL | +0.008 [−0.081,+0.091] | 0.839 | **+0.464 [+0.038,+1.001]** | 0.030 |
| Multicenter | Proto | +0.072 [−0.017,+0.164] | 0.113 | **+0.527 [+0.105,+1.060]** | 0.007 |
| Prospective | Binary | +0.064 [+0.025,+0.104] | 0.002 | +0.034 [−0.031,+0.099] | 0.307 |
| Prospective | SDF | +0.048 [+0.004,+0.093] | 0.034 | +0.018 [−0.048,+0.084] | 0.600 |
| Prospective | AWCL | +0.024 [−0.017,+0.065] | 0.258 | −0.006 [−0.072,+0.060] | 0.844 |
| Prospective | Proto | +0.026 [−0.013,+0.067] | 0.193 | −0.004 [−0.065,+0.055] | 0.909 |

- 四条路线相对 E3 在多中心全部不显著；相对 E0 在多中心一致显著变差（+0.38～+0.53°），但 Prospective 相对 E0 完全无差异。
- Prospective 上 Binary/SDF 对 E3 的 +0.05° 虽达统计显著，但绝对值远小于临床意义阈值，且该队列无任何连通域机制事件（见 §5、§8），不构成机制证据。

---

## 4. ID6 远端假阳性分析

### 4.1 定义与说明

本报告把「远端假阳性」严格定义为 **非最大分量的、与 GT ID6 零重叠的 8 连通 ID6 分量**，面积单位 px。该定义不依赖任何距离阈值。

另外给出「FP 像素到 GT ID6 的距离」分档（>10/20/30/50/100 px）作为**描述性**统计，**不是**项目既定评价指标，不得当作正式指标引用。

### 4.2 结果

| 队列 | 模型 | 远端 FP 阳性病例 | 远端 FP 总面积(px) | 阳性例 P50 | P90 | P95 | 最大 |
|---|---|---:|---:|---:|---:|---:|---:|
| Retrospective | E0 | 9 | 23,830 | 541 | 6,075 | 11,142 | 16,209 |
| Retrospective | E3 | 4 | 3,437 | 298 | 2,124 | 2,482 | 2,839 |
| Retrospective | Binary | 4 | 4,404 | 2 | 3,080 | 3,740 | 4,399 |
| Retrospective | SDF | 11 | 11,572 | 3 | 3,517 | 5,453 | 7,389 |
| Retrospective | AWCL | 10 | 2,992 | 22 | 883 | 1,279 | 1,675 |
| Retrospective | Proto | 8 | 6,316 | 4 | 2,045 | 3,894 | 5,744 |
| Multicenter | E0 | 33 | 1,191,435 | 7,288 | 118,434 | 139,424 | 152,126 |
| Multicenter | E3 | 30 | 806,488 | 4,387 | 72,045 | 105,455 | 201,880 |
| Multicenter | Binary | 32 | 1,070,470 | 5,832 | 82,459 | 159,206 | 194,445 |
| Multicenter | SDF | 30 | 884,389 | 4,162 | 80,385 | 133,710 | 181,695 |
| Multicenter | AWCL | 29 | 771,720 | 6,640 | 75,409 | 112,326 | 150,608 |
| Multicenter | Proto | 32 | 688,656 | 1,989 | 50,992 | 106,862 | 176,308 |
| Prospective | E0 | 1 | 1 | 1 | 1 | 1 | 1 |
| Prospective | E3 | 1 | 1 | 1 | 1 | 1 | 1 |
| Prospective | Binary | 2 | 2 | 1 | 1 | 1 | 1 |
| Prospective | SDF | 2 | 2 | 1 | 1 | 1 | 1 |
| Prospective | AWCL | 1 | 1 | 1 | 1 | 1 | 1 |
| Prospective | Proto | 3 | 4 | 1 | 1.8 | 1.9 | 2 |

远端分量到 GT ID6 的距离（多中心阳性例，px）：最小距离 P50 47–112 px、P90 185–353 px；分量内最大距离 P50 273–441 px，极值可达 737 px。

### 4.2.1 FP 像素到 GT ID6 的距离分档（描述性，px；非既定指标）

| 队列 | 模型 | 全部 FP(px) | >10 px 占比 | >20 px 占比 | >50 px 占比 | >100 px 占比 |
|---|---|---:|---:|---:|---:|---:|
| Retrospective | E0 | 2,160,883 | 12.5% | 3.9% | 1.7% | 1.0% |
| Retrospective | E3 | 2,226,245 | 12.2% | 3.7% | 1.7% | 0.8% |
| Retrospective | Binary | 2,280,397 | 12.4% | 4.0% | 1.8% | 1.0% |
| Retrospective | SDF | 2,274,552 | 13.0% | 4.6% | 2.5% | 1.4% |
| Retrospective | AWCL | 2,288,324 | 12.3% | 4.0% | 2.0% | 1.2% |
| Retrospective | Proto | 2,263,349 | 12.5% | 4.1% | 1.7% | 0.5% |
| Multicenter | E0 | 3,822,078 | 45.0% | 38.4% | 35.8% | 34.7% |
| Multicenter | E3 | 4,291,503 | 48.9% | 43.4% | 41.6% | 40.6% |
| Multicenter | Binary | 4,189,985 | 48.9% | 43.4% | 41.4% | 40.5% |
| Multicenter | SDF | 3,975,459 | 47.1% | 41.4% | 39.6% | 38.6% |
| Multicenter | AWCL | 4,077,068 | 47.6% | 42.1% | 40.3% | 39.4% |
| Multicenter | Proto | 4,102,748 | 46.8% | 41.0% | 39.3% | 38.6% |
| Prospective | E0–Proto | 1.54–1.58 M | 6.1–6.7% | 0.4–0.5% | **0%** | **0%** |

- 多中心有 35–42% 的全部 ID6 FP 像素位于距 GT 胸腔 >50 px 的位置，Prospective 为 0；Retrospective 仅 1.7–2.5%。该距离分布与 §4.2 的「远端分量」定义方向完全一致。
- 但必须强调：>50 px 的 FP 像素在 Prospective 为 0、在 Retrospective 也仅约 2%，**真正的失败判据不是「有多少远像素」，而是「远像素是否构成最大分量」**（见 §5.2）。

### 4.3 判读

- **多中心是唯一存在大规模远端假阳性的队列**：总量 0.69–1.19 M px，阳性 29–33 例/442；Prospective 全部 ≤4 px（等价于 0）。
- **Retrospective 处于 Prospective 量级**（总量 3k–24k px，4–11 例/621），与多中心不是同一现象。
- **远端假阳性本身不足以解释 Reference 失败**：多中心远端阳性病例中同时 `ref_error>10°` 的仅 Binary 6/SDF 4/AWCL 5/Proto 5 例，多数远端阳性病例 Reference 正常。真正决定 Reference 的是「最大分量是否被远端分量夺走」，见 §5。

---

## 5. ID6 / ID1 质心与连通域分析

### 5.1 分量数量与质心位移

| 队列 | 模型 | ID6 分量数均值 | ID6>1 分量例数 | ID6 最大分量质心位移 P50 / P95 (px) | ID1 最大分量质心位移 P50 / P95 (px) |
|---|---|---:|---:|---|---|
| Retrospective | E0 | 1.03 | 12 | 2.74 / 8.84 | 3.34 / 16.17 |
| Retrospective | E3 | 1.02 | 4 | 2.68 / 9.13 | 3.55 / 15.52 |
| Retrospective | Binary | 1.02 | 6 | 2.72 / 9.10 | 3.67 / 15.83 |
| Retrospective | SDF | 1.05 | 16 | 2.80 / 9.55 | 3.60 / 16.19 |
| Retrospective | AWCL | 1.05 | 12 | 2.78 / 9.03 | 3.43 / 15.98 |
| Retrospective | Proto | 1.04 | 11 | 2.83 / 9.18 | 3.52 / 16.29 |
| Multicenter | E0 | 1.43 | 42 | 3.79 / 14.10 | 5.43 / 20.12 |
| Multicenter | E3 | 2.04 | 37 | 3.79 / 13.79 | 5.38 / 17.97 |
| Multicenter | Binary | 1.86 | 35 | 3.76 / 14.14 | 5.16 / 19.06 |
| Multicenter | SDF | 2.05 | 37 | 3.68 / 13.46 | 5.33 / 19.13 |
| Multicenter | AWCL | 1.69 | 33 | 3.79 / 14.15 | 5.13 / 17.94 |
| Multicenter | Proto | 1.75 | 38 | 3.85 / 15.00 | 5.08 / 19.01 |
| Prospective | E0 | 1.00 | 2 | 3.27 / 8.52 | 4.87 / 14.35 |
| Prospective | E3 | 1.00 | 2 | 3.25 / 8.35 | 4.95 / 14.88 |
| Prospective | Binary | 1.01 | 2 | 3.30 / 8.23 | 4.89 / 14.53 |
| Prospective | SDF | 1.01 | 3 | 3.31 / 8.55 | 4.91 / 14.50 |
| Prospective | AWCL | 1.00 | 1 | 3.24 / 8.44 | 4.91 / 14.99 |
| Prospective | Proto | 1.01 | 3 | 3.22 / 8.08 | 5.00 / 14.97 |

- 中位数位移在三队列差别很小（ID6 3.2–3.9 px）；**差异在尾部：多中心 ID6 P95 13.5–15.0 px，Prospective 8.1–8.6 px**。
- 多中心的 ID6 分量数均值（1.43–2.05）显著高于 Prospective（1.00–1.01）与 Retrospective（1.02–1.05）：多中心图像更容易产生额外 ID6 分量。

### 5.2 最大连通域劫持（ID6 / ID1）

| 队列 | 模型 | ID6 劫持 | 其中 GT capture=0 | ID1 劫持 |
|---|---|---:|---:|---:|
| Retrospective | E0 | 0 | 0 | 3 |
| Retrospective | E3 | 0 | 0 | 3 |
| Retrospective | Binary | 0 | 0 | 4 |
| Retrospective | SDF | 0 | 0 | 2 |
| Retrospective | AWCL | 0 | 0 | 3 |
| Retrospective | Proto | 0 | 0 | 3 |
| Multicenter | E0 | 1 | 1 | 0 |
| Multicenter | E3 | 5 | 5 | 1 |
| Multicenter | Binary | 4 | 4 | 2 |
| Multicenter | SDF | 4 | 4 | 2 |
| Multicenter | AWCL | 5 | 5 | 1 |
| Multicenter | Proto | 5 | 5 | 1 |
| Prospective | 全部模型 | **0** | 0 | **0** |

（判据：质心位移 > 50 px 且 GT capture < 0.5。多中心全部 ID6 劫持行的 GT capture 均为 0，即最大分量完全落在 GT 胸腔之外。Retrospective 有 1–2 例位移 >50 px 但 capture 0.93–0.97，属于整体扩张而非分量身份错误，故不计入劫持。）

**ID6 劫持涉及的多中心 UID（6 例）：** `case_fb089297ad`、`case_f7d19febbf`、`case_9e9b82732f`、`case_3fbee8f425`、`case_bda51e42d7`、`case_140455af21`。
**ID1 劫持涉及的多中心 UID（3 例）：** `case_f4e282445f`（全部模型 + E3 均失败）、`case_bda51e42d7`（仅 SDF）、`case_c868b331bb`（仅 Binary）。

**劫持 ≠ 必然大误差：** `case_f7d19febbf`（AWCL）ID6 位移 678 px、capture 0，但 Reference 误差仅 8.35°；`case_fb089297ad`（SDF 6.19°、Proto 7.31°）同理。错误分量的位移方向若大致沿 c6→c1 连线，角度误差会被抵消。因此「劫持」是必要条件式的机制，不是充分条件。

**相关性证据：** 多中心 `p6_lc_shift` 与 `ref_error` 的 Pearson 相关在含劫持病例时为 0.62–0.72（E3 0.717、Binary 0.617、SDF 0.625、AWCL 0.684、Proto 0.720、E0 0.28）；**剔除 >50 px 病例后降至 0.04–0.18**。说明 Reference 误差与 ID6 质心位移的关联几乎完全由少数劫持病例贡献。注意：Retrospective 的 >50 px 病例 capture 0.93–0.97、不构成劫持，其误差主要来自 ID1 劫持（见 §8）。

### 5.3 Oracle 分量选择诊断（使用 GT，仅诊断）

对 ID6 与 ID1 各自选取「质心最接近 GT 最大分量」的预测分量：

| 队列 | 模型 | 实际 MAE | Oracle MAE | 实际 >10° | Oracle >10° | 实际 >20° | Oracle >20° |
|---|---|---:|---:|---:|---:|---:|---:|
| Multicenter | E0 | 2.856 | 2.825 | 3 | 2 | 0 | 0 |
| Multicenter | E3 | 3.311 | 2.777 | 7 | 2 | 5 | 0 |
| Multicenter | Binary | 3.364 | 2.800 | 9 | 3 | 5 | 0 |
| Multicenter | SDF | 3.234 | 2.812 | 5 | 1 | 4 | 0 |
| Multicenter | AWCL | 3.320 | 2.790 | 7 | 2 | 5 | 0 |
| Multicenter | Proto | 3.384 | 2.847 | 8 | 3 | 5 | 0 |
| Retrospective | Binary–Proto | 2.537–2.626 | 2.402–2.509 | 5–6 | 4–5 | 2–3 | 1–2 |
| Prospective | 全部 | 2.504–2.568 | 2.504–2.568 | 1–2 | 1–2 | 0 | 0 |

- 多中心：Oracle 只改变 5–6 例/442，但把 >20° 从 4–5 例降到 **0**，MAE 降到 E0/Prospective 水平（2.78–2.85°）。
- Retrospective / Prospective：Oracle 几乎不改变结果（改进 0–3 例、0 例），说明这两个队列**不存在**分量选择问题。
- 结论方向明确：多中心 Reference 超额误差主要是「分量选择错误」，而不是分割边界质量。

---

## 6. Reference 误差的病例级分解

### 6.1 多中心四路线 >10° 与 >20° 的机制归因

以 `p6_lc_shift>50` / `p1_lc_shift>50` 分类（四路线 29 行 >10°、19 行 >20°）：

| 阈值 | 行数 | 仅 ID6 劫持 | 仅 ID1 劫持 | 两者同时 | 均不满足 |
|---|---:|---:|---:|---:|---:|
| >10° | 29 | 14 (48%) | 5 (17%) | 1 (3%) | 9 (31%) |
| >20° | 19 | 13 (68%) | 5 (26%) | 1 (5%) | **0** |

（同上：劫持 = 位移 >50 px 且 capture <0.5。`case_c868b331bb` 的 Binary 行：`p1_lc_shift=140.6 px` 但 `p1_cover=0.054`，计入 ID1 劫持；若只按位移 >50 px 计，它已包含在 ID1 列。）

按机制看误差量级（中位数）：ID1 劫持 61.6°、ID6 劫持 44.5°、两者同时 22.3°、均不满足 10.4°。

- **所有 >20° 的多中心路线失败都由 ID6 或 ID1 的连通域身份错误解释**（0 例例外）。
- >10° 中有 9 例（31%）由「无劫持」的温和误差构成（10.0–11.6°），集中在 `case_8b750fefbc`、`case_7adf6e39a7`、`case_ed336dba87`、`case_5a4758a04b`，属于分割边界 + ID1 小漂移的普通精度问题。
- Retrospective 的四路线 >10° 失败中，ID1 劫持占 2–3 例/路线、ID6 劫持为 0，与多中心以 ID6 劫持为主形成对照。

### 6.2 Dice 与 Reference 的解耦

- 多中心 `ref_error>10°` 行的 ID6 Dice 均值仅 0.35–0.60，而队列均值 0.95：**病例级 Dice 其实能标记劫持**（最大分量落在胸腔外时 Dice 跌到 0 或 0.54–0.70）。
- 但队列均值被稀释：每例灾难性失败只在 442 例均值中贡献约 0.001，因此**路线间平均 Dice 差 ≤0.002 与 Reference 差 0.15° 可以并存**。
- 仍有 `Dice6≥0.95 且 ref>10°` 的病例：`case_5a4758a04b`（Dice 0.956–0.959，误差 10.4–11.8°，全部 6 个模型一致）、`case_7adf6e39a7`（0.969 / 10.04°）、`case_ed336dba87`（0.973 / 10.31°）。这三例没有劫持，误差来自 ID1 质心 13–16 px 的漂移——**高 Dice 无法保证 Reference 正确**。
- 反之，多中心 29 条路线 >10° 行中，有 20 条属于严格劫持（69%）；但每条路线仅 4–9 例 >10°，说明**少数病例即可主导 MAE 差异**。

### 6.3 ID6 / ID1 的相对位置变化

多中心四路线的 `rel_shift`（两质心相对向量变化）中位数 7.05–7.41 px、均值 14.7–17.6 px；Retrospective 中位 4.97–5.30 px、Prospective 6.23–6.34 px。多中心均值被尾部拉高，同样由上述劫持病例主导。

---

## 7. 四路线失败病例交集

### 7.1 各队列失败集合

| 队列 | 阈值 | Binary | SDF | AWCL | Proto | 并集 | 四条全中 | 四条全中/并集 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Retrospective | >10° | 5 | 5 | 6 | 5 | 8 | 3 | 37.5% |
| Retrospective | >20° | 2 | 2 | 3 | 2 | 4 | 0 | 0% |
| Multicenter | >10° | 9 | 5 | 7 | 8 | 11 | 4 | 36.4% |
| Multicenter | >20° | 5 | 4 | 5 | 5 | 6 | 3 | 50.0% |
| Prospective | >10° | 2 | 2 | 2 | 2 | 2 | 2 | 100% |
| Prospective | >20° | 0 | 0 | 0 | 0 | 0 | 0 | — |

### 7.2 两两 Jaccard（>10°）

| 队列 | B–S | B–A | B–P | S–A | S–P | A–P |
|---|---:|---:|---:|---:|---:|---:|
| Retrospective | 0.43 | 0.57 | 0.43 | 0.57 | 0.67 | 0.57 |
| Multicenter | 0.40 | 0.60 | 0.55 | 0.71 | 0.62 | **0.88** |
| Prospective | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

### 7.3 多中心四条共同失败 UID（>10°）

`case_f4e282445f`（ID1 劫持，全部模型 + E3 约 61°）、`case_bda51e42d7`（ID6 劫持）、`case_140455af21`（ID6 劫持）、`case_5a4758a04b`（无劫持，10.4–11.8° 温和误差）。

其中加入 E0 后仍全部失败的只有 **`case_5a4758a04b`**（6 个模型 10.4–13.0°）——这是「结构性温和误差」，与迁移路线无关。

### 7.4 逐例相对 E3 的改善 / 恶化 / 持平（同 UID 配对）

| 队列 | 路线 | N | 改善 | 持平 | 恶化 |
|---|---|---:|---:|---:|---:|
| Retrospective | Binary | 620 | 319 | 0 | 301 |
| Retrospective | SDF | 620 | 289 | 0 | 331 |
| Retrospective | AWCL | 620 | 294 | 0 | 326 |
| Retrospective | Proto | 620 | 289 | 0 | 331 |
| Multicenter | Binary | 442 | 225 | 0 | 217 |
| Multicenter | SDF | 442 | 219 | 0 | 223 |
| Multicenter | AWCL | 442 | 230 | 0 | 212 |
| Multicenter | Proto | 442 | 223 | 0 | 219 |
| Prospective | Binary | 411 | 184 | 0 | 227 |
| Prospective | SDF | 411 | 196 | 0 | 215 |
| Prospective | AWCL | 411 | 202 | 0 | 209 |
| Prospective | Proto | 411 | 198 | 0 | 213 |

逐例胜负比接近 50:50（43%–54%），且**没有一例完全持平**：四条路线与 E3 是逐例重新采样，差异在噪声中相互抵消，这正是 MAE 几乎相同的直接原因。

---

## 8. 三队列差异

| 维度 | Retrospective (621) | Multicenter (442) | Prospective (411) |
|---|---|---|---|
| ID6 分量数均值 | 1.02–1.05 | 1.43–2.05 | 1.00–1.01 |
| 远端 FP 总量 | 3k–24k px | 0.69–1.19 M px | ≤4 px |
| ID6 劫持（严格） | **0 例** | 4–5 例（E3 亦 5 例） | **0 例** |
| ID1 劫持（严格） | 2–4 例 | 1–2 例 | **0 例** |
| ID6 位移 P95 | 8.8–9.6 px | 13.5–15.0 px | 8.1–8.6 px |
| Oracle 可改善病例 | 0–3 | 5–6 | 0 |
| Reference MAE（路线） | 2.54–2.63 | 3.23–3.38 | 2.53–2.57 |

- **Multicenter 的失败机制是可辨识的分量身份错误（远端分量夺走最大面积）+ 图像域差异带来的分量增生**；E0 在多中心同样出现 33 例远端假阳性但劫持仅 1 例，说明这是「中孕迁移模型 + 多中心图像域」共同作用，而非单一路线缺陷。
- **Prospective 与 Retrospective 均无 ID6 劫持**，但机制并不完全相同：Retrospective 有 2–4 例 ID1 劫持，Prospective 为 0。Retrospective 的误差更多由 ID1 主体错误贡献，Prospective 则完全由普通边界精度与小幅质心漂移决定。
- 因此「外部 Reference 恶化」不是均匀的外部退化，而是**只在多中心、且只由少数病例驱动的尾部事件**。

---

## 9. 关键失败病例（节选 8 例，多中心）

| UID | 机制 | Binary | SDF | AWCL | Proto | E3 | E0 |
|---|---|---:|---:|---:|---:|---:|---:|
| `case_fb089297ad` | ID6 劫持；AWCL 未发生 | 11.0° | 6.2° | 0.5° | 7.3° | 9.0° | 15.3° |
| `case_9e9b82732f` | ID6 劫持；Binary/E0 未发生 | 1.1° | 45.0° | 46.8° | 45.2° | 46.1° | 1.1° |
| `case_3fbee8f425` | ID6 劫持；SDF/E0 未发生 | 37.7° | 4.8° | 37.3° | 38.8° | 38.6° | 4.5° |
| `case_bda51e42d7` | ID6 劫持（SDF 另加 ID1 劫持） | 40.1° | 22.3° | 39.2° | 43.9° | 37.6° | 3.8° |
| `case_140455af21` | ID6 劫持（6 个模型全部） | 59.4° | 58.0° | 58.8° | 57.2° | 57.8° | 2.0° |
| `case_f4e282445f` | ID1 劫持（路线 + E3 全部），E0 未发生 | 61.8° | 62.0° | 61.6° | 60.5° | 61.8° | 1.5° |
| `case_5a4758a04b` | 无劫持，Dice6 0.956–0.959，ID1 漂移 13.6–16.1 px | 11.3° | 10.4° | 11.2° | 10.5° | 11.8° | 13.0° |
| `case_8b750fefbc` | 无劫持，Dice6 0.86–0.87，ID1 漂移 15–20 px | 11.5° | 9.6° | 11.5° | 10.4° | 11.6° | 9.1° |

要点：同样是「ID6 劫持」，AWCL 在 `case_fb089297ad` 上逃过、Binary 在 `case_9e9b82732f` 上逃过、SDF 在 `case_3fbee8f425` 上逃过——**劫持的发生与否在不同路线间近似随机翻转**，不是某条路线「更懂胸腔」。相反 `case_140455af21`、`case_f4e282445f` 是跨路线共同的图像级陷阱。

---

## 10. 科学解释与下一步建议

### 10.1 六个必答问题

**问题 1：四条路线是否存在共同的 ID6 远端假阳性机制？**
是，但不是「共同失败病例」，而是「共同的失败机制 + 各自不同的触发实例」。多中心四路线远端 FP 总量 0.69–1.19 M px、阳性 29–33 例，量级一致；Retrospective/Prospective 几乎为零。远端分量本身多数无害，真正致命的是它**长成最大面积分量**（劫持），此时 GT capture = 0。

**问题 2：Reference 恶化主要来自 ID6、ID1，还是两者相对位置同时变化？**
主要来自 ID6 最大连通域被劫持。多中心四路线 >20° 的 19 行中 ID6 涉入 14 行、ID1 涉入 6 行、无双错 0 例；>10° 的 29 行中 ID6 仅 14、ID1 仅 5、双 1、无劫持 9。「两者相对位置同时变化」在本数据中几乎没有独立出现（仅 1 例），不是主要机制。Retrospective 的 >50 px 病例 capture 0.93–0.97，不构成 ID6 劫持，其误差主要来自 ID1 劫持（2–4 例/路线）与普通边界误差。

**问题 3：Dice 几乎相同但 Reference 不同，能否用最大连通域与质心解释？**
能。差异性集中在 4–6 例/442 的劫持病例上，这些病例病例级 Dice 已跌至 0–0.70，但只把队列均值拉低约 0.001–0.004，所以**平均 Dice 看不出差别**；而 Reference 对单例敏感（一例 60° 就使 MAE 上升约 0.13°）。Oracle 分量选择把多中心 >20° 从 4–5 例降为 0，直接验证这一解释。

**问题 4：四条路线是否在同一批病例上失败？如果是，说明什么？**
部分重合：多中心 >10° 并集 11 例，四条全中 4 例（36%），Jaccard 0.40–0.88（AWCL–Proto 最高 0.88）。说明失败病例池是**共享的、规模有限的（≈6–11 例）**，但每条路线的命中子集不同；在 Prospective 上四条完全一致（2/2），因为那里根本没有劫持，只剩共同的温和误差。

**问题 5：Multicenter 的失败机制与 Prospective 是否不同？**
完全不同。Prospective：无远端 FP、无劫持、Oracle 零改善，误差由普通边界/质心精度决定，规模与 Retrospective 相当。Multicenter：分量增生 + 远端分量劫持 + Oracle 可大幅改善，且 E0 也有远端 FP 但几乎不劫持，指向「中孕迁移 + 多中心图像域」的组合触发，而非单纯的模型能力不足。

**问题 6：下一轮应该做什么？**
不应继续只优化 ID6 Dice。数据直接支持：**在多中心，Reference 的主要可控失效是连通域身份选择（最大面积分量被远端/背景分量夺走），其次是 ID1 的主体选择错误。** 因此优先级应为：
1. **预注册的鲁棒分量选择/门控**（不引入 GT、不调外部超参）：例如以解剖先验约束 ID6 候选分量的空间范围、或对最大分量与「最接近 ID1 的分量」做一致性校验；同一门控同时作用于 ID1，解决 `case_f4e282445f` 这类 ID1 主体错误。
2. **联合 ID1–ID6 相对定位监督**，直接优化 c6→c1 关系，而不是各自 Dice。
3. Multicenter 图像域差异是需要单独研究的问题，但**不能用外部队列做选择或调参**（本轮所有多中心数字均为事后诊断）。

### 10.2 证据分级

**已有数据直接支持：**
- 多中心 Reference 超额误差与「远端分量成为最大面积分量」强关联；Oracle 分量选择几乎消除 >20° 失败。
- Prospective 不存在该机制（0 严格劫持、远端 FP ≤4 px、Oracle 零改善）。
- Retrospective 的 ID6 位移 >50 px 病例 capture 0.93–0.97，不是分量身份错误；其 Reference 失败主要由 ID1 劫持（2–4 例/路线）与普通边界误差驱动。
- 四条路线共享同一失败机制与部分失败病例，但实例层面近似随机，路线间不可区分。
- Dice 与 Reference 在该失效模式下解耦（队列均值 vs 病例级）。

**有数据支持但未证实的机制假设：**
- 多中心图像域（设备/增益/切面习惯）导致模型输出额外 ID6 分量，进而触发劫持。本分析未读取图像特征，无法证实具体成因。
- 劫持的「方向巧合」解释了为何部分劫持病例误差仍 <10°，但样本仅 3 例，不足以建模。

**需下一轮实验才能验证：**
- 分量门控/联合定位能否在真正留出的外部数据上降低 >10°/ >20° 例数而不损害 Dice。
- 多中心域适配是否能把分量增生产率降到 Prospective 水平。

### 10.3 限制

- 无 spacing，全部距离为 px，不能报告 mm。
- Oracle 诊断使用 GT，**不可作为推理方案**，只能作为机制归因证据。
- 相关性仅作辅助；本报告未做因果推断。
- 多中心失败例数少（4–9 例/路线），阈值 10°/20° 的计数对单例敏感，不应据此排序路线。
- 未做 TTA、未做任何超参或后处理搜索。

---

## 11. 复现路径与计算口径

| 项 | 值 |
|---|---|
| Reference 角度 | `masks.reference_axis_from_mask`：8 连通 `largest_component` + `cv2.moments` 质心 + `angles.line_angle_from_points` |
| 角度误差 | `angles.axial_abs_error(pred, manual_ref_axis)`，GT 来自 `local/phase0/fixed_gt_v1.csv` |
| GT 覆盖 / 纯度 | `scripts/42_id6_f0_field_audit.py` 既有定义（capture = 交集 / GT 最大分量面积） |
| 最大连通域劫持阈值 | 质心位移 > 50 px **且** GT capture < 0.5（50 px 来自 `scripts/42_id6_f0_field_audit.py` 既有严重度口径） |
| 远端 FP | 非最大分量、与 GT ID6 零重叠的 8 连通预测 ID6 分量面积和 |
| FP 距离分档（描述性） | `cv2.distanceTransform` 到 GT ID6 的欧氏距离 >10/20/30/50/100 px |
| Oracle 诊断 | 对 ID6/ID1 各取「质心最接近 GT 最大分量质心」的预测分量；使用 GT，仅诊断 |
| 配对 Bootstrap | 复用 `local/cross_gestational_thorax/evaluation/*/paired_bootstrap.csv`（10,000 次、seed 42、同 UID） |
| E3 基线来源 | `local/e3_encoder_only_transfer/evaluation/{internal,external}_case_level_metrics.csv`（与 `scripts/72` 一致） |
| 内部/外部 | 内部 = 各折 `checkpoint_best.pth` OOF；外部 = 5 折 `checkpoint_best.pth` ensemble；均无 TTA |
| 有效分母 | Retrospective 621（E3 620）；Multicenter 442；Prospective 411 |

**未执行的项：** 未启动训练、未启动推理、未占用 GPU、未修改任何 checkpoint / GT / Fold / Manifest / 历史报告 / 模型代码 / 评价脚本、未执行 Git 写操作。临时中间文件（病例级特征表、Oracle 表、分量表、距离表）生成于 `/tmp/cg_ref`，报告完成后已删除。
