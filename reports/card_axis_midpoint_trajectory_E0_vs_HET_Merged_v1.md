# E0 与 HET-Merged：Card Axis 的 Midpoint Trajectory 稳健性验证 V1

**日期：** 2026-12-22  
**范围：** 1474 例早孕数据（Internal/回顾性 621 OOF、Multicenter 442、Prospective 411；External 为后两者合计 853）× E0/HET-Merged × Fixed Skeleton-mid/Midpoint Trajectory TLS。  
**性质：** 仅对既有正式预测 Mask 做离线几何后处理与配对评价。未训练、未推理、未修改网络、checkpoint、GT、Fold、Manifest 或历史结果。

---

## 1. 历史去重与冻结定义

### 1.1 历史去重

- 已核对 `reports/paper_existing_evidence_inventory_v1.md`、`reports/card_axis_midline_TLS_G2_1_mechanism_v1.md`、`reports/card_axis_midline_TLS_G2_2A_pairing_geometry_v1.md`、`reports/merged_skeleton_mid_reevaluation_v1.md` 及已有 E0/HET-Merged Skeleton-mid 评价。
- G1-1/G2-1 已验证 Midpoint Trajectory 数学定义及 GT 基线：严格重建得到 617/621 有效，MAE 2.2661698270°、MedAE 1.769959°、P95 5.622436°、>10° 2 例、>20° 1 例，与历史报告逐位一致。
- 本轮不定义新几何方法；仅将 G1-1 冻结定义应用于模型预测 Mask。此前不存在 E0 vs HET-Merged 的 Midpoint TLS 配对结果。
- Fixed Skeleton-mid 复用 R01 冻结实现；本轮重算与历史逐例最大差约 2.84×10⁻¹⁴°。

### 1.2 Midpoint Trajectory TLS（复用 G1-1，不修改）

1. 从预测 Mask 的 ID4、ID5 提取内侧边界：`B4 = ID4 & dilate(ID6, 4-neighbour)`，`B5` 对称。
2. 令 `c4、c5` 为 ID4、ID5 质心；保留 `(p−c4)·(c5−c4)>0` 的 B4 点，B5 对称保留。
3. 在两组点间做双向最近邻（KD-tree）配对：互为最近邻、`p≠q`，且沿连线按约半像素采样所得内部点至少包含 1 个 ID6 像素、且不含 ID4/ID5。
4. 每对中点 `m=(p+q)/2`；有效配对 ≥3 时，对全部中点做全局 TLS。
5. TLS 方向取中点坐标协方差矩阵最大特征值对应特征向量，轴向角按 180° 等价评价。

无参数搜索、无局部切线加权、无质量门控、无 GT 参与配对或方向调整。

### 1.3 Fixed Skeleton-mid（冻结定义）

- 走廊：`(Mask==ID6) & (D4≤18.78) & (D5≤18.78)`。
- 固定使用 `skeletonize` 与 5 轮端点修剪、最大 8 连通分量、两次 BFS 最长路径、首尾各裁 20% 后 TLS。
- Reference Axis 始终由 `ID6 质心 → ID1 质心` 计算，与 Card 后处理解耦；无 OBB 回退，无效记为 NaN 并保留在分母。

---

## 2. 预测来源、TTA 与配对口径

| 队列 | E0 | HET-Merged |
|---|---|---|
| Internal 621 | `local/nnunet_results/.../nnUNetTrainer_300Epochs__nnUNetPlans__2d/fold_0..4/validation` (fold-held-out OOF) | `local/het_psm_merged/early_finetune/results_nnunet/.../nnUNetTrainer_HETPSMEarly__nnUNetPlans__2d/fold_0..4/validation` (fold-held-out OOF) |
| External 853 | `local/phase0/e0_external_pred_ensemble` | `local/evaluation_merged/het_merged/external_pred_ensemble` |

- Internal 严格按 `fold_v2.csv` 取各 UID 所属 Fold 的 held-out prediction，未使用 ensemble，未训练或推理。
- External：E0 正式预测由 `scripts/11_predict_external_e0.sh` 使用 `--disable_tta` 生成；HET-Merged External 沿用其正式 external ensemble 预测（`local/evaluation_merged/het_merged/external_pred_ensemble`），与 E0 同队列、同 UID、同预处理；本报告未改变两组历史正式预测口径。Internal 两组均为 nnU-Net formal validation 的镜像 TTA（`use_mirroring=True`）。同一队列内两模型 TTA 一致，未跨 TTA 口径比较。
- 两模型的 Internal 621、External 853 UID 集合逐例一致；使用同一 `local/phase0/fixed_gt_v1.csv` 正式 GT 与 `local/phase0/manifest_local_v1.csv` 的 cohort（retrospective/multicenter/prospective）及 Ne/Po 分层。
- 角度误差沿用项目 `axial_abs_error`（轴向 180° 等价）。比较均按 UID 配对；Bootstrap 10,000 次、seed=42、按 UID 重采样。
- 均值/CI/配对差均使用同一有效 UID 集合；未用不同分母拼接绝对均值与配对差。已复核 `mean(new)−mean(baseline)=mean(new−baseline)` 在相同分母下成立。

---

## 3. 四组合正式结果

### 3.1 Internal 621（Fold 0–4 OOF）

| 模型/后处理 | 有效 n | MAE | MedAE | P95 | Acc@5° | Acc@7° | >10° | >20° |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E0 / Midpoint TLS | 619 | 2.6248 | 1.8440 | 6.8331 | 89.66% | 95.15% | 1.62% | 0.65% |
| HET-Merged / Midpoint TLS | 619 | 2.5406 | 1.8128 | 6.8386 | 88.69% | 95.32% | 1.78% | 0.81% |
| E0 / Skeleton-mid | 621 | 2.6281 | 1.8425 | 6.6259 | 89.21% | 95.97% | 2.25% | 0.97% |
| HET-Merged / Skeleton-mid | 621 | 2.6520 | 1.9091 | 6.1470 | 89.37% | 96.46% | 1.93% | 1.13% |

- Midpoint 配对（n=618）：Δ(HET−E0) = **−0.0396°**，95% CI [−0.1436, +0.0652]，改善 338 / 恶化 280 / 不变 0；CI 跨 0。
- Skeleton 配对（n=621）：Δ = **+0.0239°**，95% CI [−0.1796, +0.2223]，改善 331 / 恶化 290 / 不变 0；CI 跨 0。
- 四项共同有效（n=618）：Interaction = Δ_mid − Δ_skel = **−0.0598°**，95% CI [−0.2560, +0.1463]；CI 跨 0。

### 3.2 Multicenter 442

| 模型/后处理 | 有效 n | MAE | MedAE | P95 | Acc@5° | Acc@7° | >10° | >20° |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E0 / Midpoint TLS | 439 | 2.7152 | 2.1974 | 6.8738 | 83.83% | 95.22% | 0.91% | 0.00% |
| HET-Merged / Midpoint TLS | 438 | 2.6690 | 2.0786 | 6.1626 | 89.27% | 96.80% | 0.68% | 0.23% |
| E0 / Skeleton-mid | 442 | 2.6117 | 2.1307 | 6.6032 | 85.75% | 96.38% | 0.90% | 0.00% |
| HET-Merged / Skeleton-mid | 442 | 2.6242 | 2.0973 | 6.2793 | 89.59% | 96.83% | 1.13% | 0.45% |

- Midpoint 配对（n=436）：Δ = **−0.2078°**，95% CI [−0.3650, −0.0543]，改善 244 / 恶化 192 / 不变 0；CI 排除 0。
- Skeleton 配对（n=442）：Δ = **+0.0124°**，95% CI [−0.1824, +0.2483]，改善 233 / 恶化 209 / 不变 0；CI 跨 0。
- 四项共同有效（n=436）：Interaction = **−0.1971°**，95% CI [−0.4074, −0.0170]；CI 排除 0。

### 3.3 Prospective 411

| 模型/后处理 | 有效 n | MAE | MedAE | P95 | Acc@5° | Acc@7° | >10° | >20° |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E0 / Midpoint TLS | 410 | 2.4101 | 1.8981 | 6.2255 | 88.29% | 97.07% | 0.24% | 0.00% |
| HET-Merged / Midpoint TLS | 410 | 2.4285 | 1.9983 | 6.0384 | 90.73% | 97.07% | 0.24% | 0.00% |
| E0 / Skeleton-mid | 411 | 2.4717 | 1.8606 | 5.5503 | 91.24% | 97.57% | 0.73% | 0.00% |
| HET-Merged / Skeleton-mid | 411 | 2.4336 | 1.9374 | 5.9136 | 91.00% | 97.32% | 0.24% | 0.24% |

- Midpoint 配对（n=410）：Δ = **+0.0183°**，95% CI [−0.0710, +0.1085]，改善 212 / 恶化 198 / 不变 0；CI 跨 0。
- Skeleton 配对（n=411）：Δ = **−0.0381°**，95% CI [−0.1677, +0.0753]，改善 197 / 恶化 213 / 不变 1；CI 跨 0。
- 四项共同有效（n=410）：Interaction = **+0.0402°**，95% CI [−0.0934, +0.2008]；CI 跨 0。

### 3.4 External 853（Multicenter + Prospective）

| 模型/后处理 | 有效 n | MAE | MedAE | P95 | Acc@5° | Acc@7° | >10° | >20° |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E0 / Midpoint TLS | 849 | 2.5679 | 2.0396 | 6.4596 | 85.98% | 96.11% | 0.59% | 0.00% |
| HET-Merged / Midpoint TLS | 848 | 2.5527 | 2.0498 | 6.0770 | 89.98% | 96.93% | 0.47% | 0.12% |
| E0 / Skeleton-mid | 853 | 2.5443 | 2.0062 | 6.2682 | 88.39% | 96.95% | 0.82% | 0.23% |
| HET-Merged / Skeleton-mid | 853 | 2.5323 | 2.0229 | 6.0579 | 90.27% | 97.07% | 0.70% | 0.35% |

- Midpoint 配对（n=846）：Δ = **−0.0982°**，95% CI [−0.1899, −0.0070]，改善 456 / 恶化 390 / 不变 0；CI 排除 0。
- Skeleton 配对（n=853）：Δ = **−0.0119°**，95% CI [−0.1311, +0.1225]，改善 430 / 恶化 422 / 不变 1；CI 跨 0。
- 四项共同有效（n=846）：Interaction = **−0.0821°**，95% CI [−0.2101, +0.0401]；CI 跨 0。

### 3.5 全队列汇总（描述性，按同 UID 配对）

- 四项共同有效 n=1464：E0 Midpoint MAE 2.5519、HET Midpoint 2.4784；E0 Skeleton 2.4857、HET Skeleton 2.4849。
- Midpoint Δ = −0.0735°，95% CI [−0.1416, −0.0052]（改善 794 / 恶化 670 / 不变 0）。
- Skeleton Δ = −0.0008°，95% CI [−0.1088, +0.1170]。
- Interaction = −0.0727°，95% CI [−0.1810, +0.0368]。
- 全队列绝对均值（各方法自身有效分母）：E0 Midpoint n=1468 MAE 2.5919；HET Midpoint n=1467 MAE 2.5476；E0 Skeleton n=1474 MAE 2.5796；HET Skeleton n=1474 MAE 2.5828。与共同分母数值不混用。

### 3.6 覆盖率与缺失病例

- Skeleton-mid：1474/1474，两模型全部有效。
- Midpoint TLS：E0 1468/1474（99.59%），HET 1467/1474（99.52%）；共同有效 1464/1474（99.32%）。缺失均因互近点对不足 3 对，未强行输出角度；无效原因保留为 `pairs_<n>`，未调整定义。
- External：E0 849/853、HET 848/853；Multicenter E0 439/442、HET 438/442；Prospective 两组均 410/411；Internal 两组均 619/621。
- 逐例对照显示缺失并非简单由模型单独造成；未因预测方向改变配对标准。

### 3.7 Ne/Po 分层（描述性，沿用项目定义）

| 队列/分层 | E0 Midpoint | HET Midpoint | E0 Skeleton | HET Skeleton |
|---|---:|---:|---:|---:|
| Retrospective Ne | 2.292° | 2.231° | 2.322° | 2.266° |
| Retrospective Po | 6.499° | 6.147° | 6.125° | 7.055° |
| Multicenter Ne | 2.684° | 2.451° | 2.580° | 2.542° |
| Multicenter Po | 4.618° | 14.407° | 4.340° | 7.101° |
| Prospective Ne | 2.410° | 2.417° | 2.346° | 2.317° |
| Prospective Po | 2.400° | 2.875° | 7.026° | 6.658° |

注：Multicenter Po（8 例）及 Prospective Po（11 例）样本量小，且受缺失病例影响；上述仅作探索性分层，不用于主要结论。Ne 中 HET-Merged 未显示一致的跨队列 Card 优势；Po 的波动进一步提示收益非稳健。

---

## 4. 关键统计结论

### 4.1 Midpoint Trajectory 下的主要比较

- Internal：HET−E0 = −0.0396°，CI 跨 0（无显著差异）；Median 略优（1.8128 vs 1.8440），但 P95 略差（6.8386 vs 6.8331），>10°/>20° 失败率略高。
- Multicenter：HET−E0 = −0.2078°，CI 排除 0；同类改善在 Median、P95、Acc@5°/Acc@7° 上均有支持，但 >20° 由 0% 升至 0.23%。
- Prospective：HET−E0 = +0.0183°，CI 跨 0；HET 略差，且 Skeleton 下也为负向。
- External 总体：HET−E0 = −0.0982°，CI 排除 0；但该外部总体差值几乎全部来自 Multicenter，前瞻队列未见优势。
- 全队列共同有效：Δ = −0.0735°，CI 排除 0；但 Interaction CI 跨 0，且队列间方向不一致。

### 4.2 Skeleton-mid 与交互项

- Skeleton-mid 下：Internal Δ = +0.0239°（HET 更差，CI 跨 0）；Multicenter Δ = +0.0124°（CI 跨 0）；Prospective Δ = −0.0381°（CI 跨 0）；External 总体 Δ = −0.0119°（CI 跨 0）。
- 四项共同有效 Interaction：Internal −0.0598°（CI 跨 0）、Multicenter −0.1971°（CI 排除 0）、Prospective +0.0402°（CI 跨 0）、External −0.0821°（CI 跨 0）。
- 因此，HET-Merged 的 Card 优势明显依赖后处理方法与队列：Multicenter 上 Midpoint TLS 的改善与 Skeleton-mid 下无改善形成交互（Interaction CI 排除 0）；其余队列交互方向不一致或 CI 跨 0。
- 历史“External Card 优势约 −0.193°”来自 **OBB 口径**（E0 2.906° vs HET 2.713°）；在 Fixed Skeleton-mid 下 External 差值仅约 −0.012°（CI 跨 0），Internal 亦无优势。本轮说明该优势不能推广到 Midpoint TLS 的普遍结论。

### 4.3 结果分类

按预设标准：

- **情况 B：混合/依赖测量方法。** HET-Merged 在 Skeleton-mid 的历史优势未在 Midpoint TLS 下稳定复现；仅在 Multicenter 的 Midpoint TLS 上见显著改善，Internal/Prospective 无显著优势，且 P95、MedAE、Acc@5°/7° 与严重失败率未呈现一致方向。
- 不能宣称“HET-Merged 的跨孕周 Card Axis 优势不依赖 Skeleton-mid 或具有跨队列稳健性”；也不能据此否定其潜在局部价值（Multicenter）。

---

## 5. 结论

HET-Merged 相对 E0 的 Card Axis 优势在后处理方法切换后不具备跨队列稳健性：Internal 与 Prospective 的 Midpoint Trajectory TLS ΔMAE 均无显著改善，外部总体的小幅改善由 Multicenter 驱动；Multicenter 的 Interaction CI 排除 0，说明后处理方法与队列存在异质性。Fixed Skeleton-mid 下的历史总体优势亦未稳定复现（External CI 跨 0，Internal 方向反向）。

**最终判定：Case B（后处理/队列依赖，不支持普遍优势）。** 不建议将此结果表述为跨孕周迁移的通用 Card 测量收益；后续若继续研究，应将 Multicenter 作为探索性亚组，并在独立数据上复核，禁止据此外推为全外部或前瞻临床收益。

---

## 6. 本轮文件与限制

- 新增正式报告：`reports/card_axis_midpoint_trajectory_E0_vs_HET_Merged_v1.md`
- 未新增 CSV/JSON/图像/预测副本；临时计算置于 `/tmp`，完成后清理。
- 未训练、未推理、未修改模型/checkpoint/GT/Fold/Manifest/历史报告；未执行 Git 操作。
- 预测来源、UID、GT 与历史 Skeleton-mid 口径已逐例对齐；Midpoint 无效病例保留明确原因并计入覆盖率分母。
