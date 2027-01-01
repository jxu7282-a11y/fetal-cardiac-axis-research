# 几何后处理：M3 + Hull 组合评价（锁定协议）v1

**日期：** 2027-01-02
**范围：** CPU-only；不改 GT / Fold / checkpoint / 历史结果；不训练、不重新推理、不外部适配、不调阈值。
**问题：** 当前最优 `SEL-L + Skeleton-mid + Hull` 之上，加入 M3（心脏锚点连通域选择）后的 `M3 + Hull` 能否进一步改善 Reference / Full Angle？
**代码目录：** `experiments/…` 无新增；脚本 `scripts/93_eval_m3_hull_postproc.py`、`scripts/94_fourier_c2_feasibility_audit.py`；测试 `tests/test_m3_hull_postproc.py`
**分支 / worktree：** `geom-m3-hull-v1` / `local/worktrees/geom_m3_hull_v1`
**产物：** `local/geom_m3_hull_v1/{summary.json, paired_bootstrap.csv, fourier_c2_feasibility_audit.json}`（gitignored）

---

## 1. 排重（不重复已有实验）

- 历史 M3 评价（`reports/reference_axis_M3_history_and_revalidation_v1.md`）只在 **HET-Merged** 的 B0 上评估（2.904→2.634°），**从未与 Hull 组合**，也从未在 **SEL-L** 预测上评估。
- 历史 Hull 评价（`reports/sel_l_reference_exploration_v1.md`、`reports/sel_l_hull_reference_external_evaluation_v1.md`）只用**最大连通域**（B0 选取）的凸包质心，**从未使用 M3 选岛**。
- 全仓检索 `M3`+`hull` 无既有组合评价；本轮为首次 `M3 + Hull`（M3 选岛 → 选中分量凸包面积质心）评价。

## 2. M3 冻结定义与先验来源（复核）

沿用 `scripts/50_cardiac_anchor_component_selection.py` / `scripts/51_het_m3_multiscale_joint_eval.py` 的冻结定义：

- **锚点 H2：** 预测 ID4 最大 8-连通域 ∪ ID5 最大 8-连通域；等效半径 `R = √(area/π)`。
- **候选特征：** 每个 ID1/ID6 候选连通域 `d/R`（到 H 的最小距离）与 `ρ`（质心相对 H 质心的归一化位移）。
- **先验：** 仅在 GT Mask 上估计 `(d/R, ρ)` 的均值/标准差（每类取最大分量）；评分 `S = −0.5[((d/R−μ_d)/σ_d)² + ((ρ−μ_r)/σ_r)²]`，ID1 与 ID6 独立取最高分。
- **先验数值复核（External 先验，621 例 Retrospective GT）：** ID1 `1.44832 ± 0.397105` / `3.748999 ± 0.429163`；ID6 `0.020873 ± 0.004231` / `1.338758 ± 0.303839` —— 与历史报告（1.448±0.397 / 3.749±0.429；0.021±0.004 / 1.339±0.304）一致。

**四种 Reference 口径（同一 Pred Mask、同一 UID）：**

| 变体 | ID1/ID6 分量选择 | 质心定义 |
|---|---|---|
| B0 | 最大连通域 | 面积质心（`cv2.moments`） |
| Hull | 最大连通域 | **凸包面积质心** |
| M3 | M3 评分选岛 | 面积质心 |
| **M3+Hull** | **M3 评分选岛** | **凸包面积质心** |

**Card：** 所有变体固定使用冻结 `Skeleton-mid`（`src/cardiac_axis/skeleton_mid.py`），不因 M3/Hull 改变。

## 3. 泄漏审计（内部 OOF 逐折隔离）

| 项目 | 结果 |
|---|---|
| 内部 621 OOF | SEL-L 五折 held-out OOF 预测；**每折先验仅用其余 4 折 GT**（fold k：496–497 例训练折，val 折排除；n_train+n_val=621 断言通过） |
| External 853 | 先验仅用**全部 621 例 Retrospective GT**；**未使用任何 External GT** 估先验（`external_gt_used_for_prior=false`） |
| 先验稳定性 | 各折先验与外部先验数值接近（ID1 d/R 1.443–1.448；ID6 ρ 1.336–1.339） |
| 阈值/参数 | 无搜索、无外部适配；M3 定义与先验严格冻结 |

## 4. 内部 Retrospective 621 OOF 结果（SEL-L 预测）

| 变体 | Ref MAE | Ref MedAE | Ref P95 | Ref >10° | Ref >20° | Full MAE | Full P95 | Full >10° | Full >20° | 有效 N |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 | 2.524 | 1.874 | 5.942 | 5 | 1 | 3.168 | 8.720 | 22 | 6 | 621 |
| Hull | **2.268** | 1.697 | 5.571 | 6 | 1 | 2.983 | 8.132 | 20 | 6 | 621 |
| M3 | 2.569 | 1.890 | 5.942 | 5 | 2 | 3.140 | 8.763 | 23 | 5 | 621 |
| M3+Hull | 2.312 | 1.699 | 5.573 | 6 | 2 | **2.945** | 8.159 | 20 | 5 | **620** |

- M3 只在 **2/621** 例上改变选岛（内部 OOF）。
- 配对（Bootstrap 10,000/seed 42）：**M3+Hull − Hull：Ref +0.0410 [0.000, +0.123]（0 改善 / 1 恶化，1 例失效）——不优于 Hull**；Full −0.0312 [−0.0937, 0.000]（1 改善 / 0 恶化）；Hull−B0 Ref −0.2565 [−0.349,−0.162]。
- 改变病例：`a0204610…` B0 16.53 → M3 41.04 → **M3+Hull 41.11（明显恶化）**；`a0301645…` M3+Hull **NaN**（M3 选中 1 px ID6 分量，凸包退化）。

## 5. 外部 External 853 结果（SEL-L 五折 ensemble 预测）

### 5.1 分队列（MAE，°）

| 队列 | 变体 | Ref MAE | Ref MedAE | Ref P95 | Ref >10° | Ref >20° | Full MAE | Full P95 | Full >10° | Full >20° | 有效 N |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Multicenter 442** | B0 | 3.054 | 2.591 | 7.224 | 5 | 1 | 3.466 | 8.588 | 14 | 0 | 442 |
| | Hull | 2.848 | 2.329 | 6.995 | 4 | 1 | 3.280 | 8.402 | 13 | 2 | 442 |
| | M3 | 2.902 | 2.563 | 6.994 | 3 | 0 | 3.458 | 8.482 | 13 | 1 | 442 |
| | **M3+Hull** | **2.727** | 2.324 | 6.830 | 3 | 0 | **3.248** | 8.353 | 12 | 2 | **441** |
| **Prospective 411** | B0 | 2.551 | 2.407 | 5.540 | 2 | 0 | 3.002 | 6.873 | 1 | 0 | 411 |
| | Hull | 2.297 | 2.083 | 5.309 | 1 | 0 | 2.796 | 6.356 | 1 | 0 | 411 |
| | M3 | 2.551 | 2.407 | 5.540 | 2 | 0 | 3.002 | 6.873 | 1 | 0 | 411 |
| | M3+Hull | 2.297 | 2.083 | 5.309 | 1 | 0 | 2.796 | 6.356 | 1 | 0 | 411 |
| **External 853** | B0 | 2.812 | 2.454 | 6.285 | 7 | 1 | 3.242 | 7.899 | 15 | 0 | 853 |
| | Hull | 2.582 | 2.193 | 5.798 | 5 | 1 | 3.047 | 7.155 | 14 | 2 | 853 |
| | M3 | 2.733 | 2.441 | 6.243 | 5 | 0 | 3.238 | 7.897 | 14 | 1 | 853 |
| | M3+Hull | **2.519** | 2.189 | 5.779 | 4 | 0 | **3.030** | 7.133 | 13 | 2 | **852** |

### 5.2 配对比较（External 853；Δ = left − right，负=更好）

| 比较 | 指标 | Δ | 95% CI | p | q(BH) | 改善/恶化 |
|---|---|---:|---|---:|---:|---|
| Hull − B0 | Ref | −0.230 | [−0.314, −0.144] | 0.0002 | 0.0005 | 509 / 344 |
| Hull − B0 | Full | −0.196 | [−0.283, −0.107] | 0.0004 | 0.0007 | 482 / 371 |
| M3 − B0 | Ref | −0.079 | [−0.236, +0.009] | 0.195 | 0.279 | **3 / 1** |
| M3 − B0 | Full | −0.004 | [−0.048, +0.028] | 0.873 | 0.970 | 2 / 2 |
| **M3+Hull − Hull** | **Ref** | **−0.062** | **[−0.217, +0.038]** | **0.496** | **0.620** | **2 / 1** |
| **M3+Hull − Hull** | **Full** | **+0.002** | **[−0.050, +0.057]** | **1.000** | **1.000** | **2 / 1** |
| M3+Hull − B0 | Ref | −0.292 | [−0.472, −0.151] | 0.0002 | 0.0005 | 508 / 344 |
| M3+Hull − B0 | Full | −0.193 | [−0.293, −0.092] | 0.0004 | 0.0007 | 481 / 371 |

- **Multicenter（442）**：M3+Hull − Hull Ref −0.119 [−0.431, +0.074]，p=0.496，q=0.620（不显著）；Full +0.003（p=1.0）。
- **Prospective（411）**：**M3 在全部 411 例均未改变选岛 → M3+Hull 与 Hull 完全相同**（Δ=0）。
- **External 收益来源**：M3 仅在 **4/853** 例改变选岛（全部在 Multicenter），Prospective 0 例。

### 5.3 被改变病例与灾难性病例审计（External 为 SEL-L 预测）

| UID | 队列 | B0 Ref | Hull Ref | M3 Ref | M3+Hull Ref | 判定 |
|---|---|---:|---:|---:|---:|---|
| `231053000001` | Multi | 3.31 | 3.84 | 0.13 | **NaN** | **新增失效**（M3 选中 5 px ID6 分量，凸包仅 2 点） |
| `233078200001` | Multi | 1.84 | 0.23 | 7.06 | **16.54** | **明显恶化**（选中错误 ID1 分量） |
| `241036200001` | Multi | 12.33 | 12.04 | 1.18 | 1.43 | 改善 |
| `241098800001` | Multi | 59.31 | 58.52 | 1.02 | 0.36 | 改善 |

- **新增无效病例：** M3+Hull 使 External 有效 N 由 853 → **852**（1 例 NaN）；内部 OOF 由 621 → **620**。根因：M3 可选中 1–5 px 的极小 ID6 碎片（其 `d/R、ρ` 恰好接近先验），凸包退化无法定义面积质心。
- **Full >20°（External，相对 B0 新增）：** Hull 2 例（`241077900001`、`张娅1|Po`），M3+Hull 同为这 2 例（M3 自身 1 例 `231053000001`）——M3+Hull 未比 Hull 增加新的 >20° Full 病例，但新增了失效病例。
- **内部 OOF 严重恶化：** `a0204610…` B0 16.53 → M3 41.04 → M3+Hull 41.11。

## 6. Fourier c2（Retrospective OOF Pred Mask 可行性审计，未进外部）

`scripts/94_fourier_c2_feasibility_audit.py`（621 例 SEL-L OOF 预测 Mask；冻结 M02 c2 定义）：

| 方法 | Card MAE（621） |
|---|---:|
| OBB | 3.224 |
| Skeleton-mid | **2.783** |
| Fourier c2 | 5.057 |
| c2 与 OBB 50/50 融合 | 3.378 |

- 质量信号与 c2 误差的相关：`c2_over_c0` ρ=−0.12；|c2−OBB| 夹角 ρ=+0.51。
- 预声明诊断门控（|c2−OBB|≤5°/10°/20°；c2_over_c0 ≥ 中位/75 分位）最佳为 **3.422**（c2_over_c0 ≥ q75），**仍远差于 Skeleton-mid 2.783**。
- **判定：NO_GO（无可靠质量门控）**，按要求不进入外部评价。

## 7. 最终判定：**NO-GO**（停止 M3+Hull 组合，不调参重试）

1. **M3+Hull 相对 Hull 无明确收益：** External Ref Δ −0.062 [−0.217, +0.038]（p=0.496，q=0.620，2 改善/1 恶化）；Full Δ +0.002（p=1.0）。
2. **收益高度集中且不可泛化：** M3 只改变 4/853 例（全部 Multicenter），Prospective 411 例 **0 改变**；2 例明显改善 vs 1 例恶化 + 1 例失效。
3. **引入新的失效与恶化：** 2 例凸包退化 NaN（1 内部 + 1 外部 multicenter）、1 例 1.84→16.54° 明显恶化、内部 1 例 16.5→41.1°。M3 会选中 1–5 px 的极小碎片。
4. **M3 单独在 SEL-L 上也不显著：** Ref −0.079 [−0.236, +0.009]，p=0.195；历史 HET-Merged 的 M3 收益（−0.269）未在 SEL-L 上复现。
5. 结论：**不采用 M3+Hull；维持 SEL-L + Skeleton-mid + Hull（External Full 3.047°）为当前最优**。M3 的收益依赖模型（HET-Merged）与队列（Multicenter），不满足通用性要求。

## 8. 复现

```bash
CUDA_VISIBLE_DEVICES='' PYTHONPATH=. python3 scripts/93_eval_m3_hull_postproc.py
CUDA_VISIBLE_DEVICES='' PYTHONPATH=. python3 scripts/94_fourier_c2_feasibility_audit.py
CUDA_VISIBLE_DEVICES='' PYTHONPATH=. python3 tests/test_m3_hull_postproc.py
```

**一致性：** 内部/外部 SEL-L B0 与 Hull 数值与既有报告逐位一致（2.5242 / 2.2677；2.8119 / 2.5823）。
