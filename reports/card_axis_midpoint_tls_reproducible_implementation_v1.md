# Card Axis Midpoint Trajectory TLS：可复现实现与数值复现 v1

**日期：** 2026-12-26  
**性质：** 实现归档 + 数值复现。仅对既有冻结预测 Mask 与正式 GT 做离线几何后处理；未训练、未推理、未修改 GT/Fold/Manifest/checkpoint/历史报告。  
**样本：** 回顾性 621（Fold 0–4 OOF）× E0/HET-Merged；外部 853（Multicenter 442 + Prospective 411）× E0/HET-Merged；GT 基线为回顾性 621 例 Gold Mask。  
**评价口径：** 轴向角差（`src/cardiac_axis/angles.py`，角度 [0,180)，误差 [0,90]）；配对 Bootstrap 10,000 次、seed 42、按 UID 重采样；MAE / MedAE / P95 / >10° / >20° / N_valid。  
**新增文件：** `src/cardiac_axis/midline_tls.py`、`scripts/73_evaluate_midpoint_tls.py`、`tests/test_midline_tls.py`、本报告。逐例产物写入 `local/midpoint_tls_eval/`，不入 Git。

---

## 1. 目的与结论

2026-12-22 的 `reports/card_axis_midpoint_trajectory_E0_vs_HET_Merged_v1.md` 只保留了报告，原临时脚本与逐例中间表在 `/tmp` 已清理，仓库内没有可运行的 Midpoint Trajectory TLS 实现。本轮补齐该实现并验证其可复现性。

**结论：冻结定义已被逐位复现。** 在 `(y, x)` 点序（等价于历史脚本的 `np.argwhere` 顺序）下：

| 目标 | 参考报告 | 本轮实现 | 判定 |
|---|---|---|---|
| G1-1 GT 基线（`step=0.5`） | 617/621，MAE 2.2661698270，MedAE 1.7699594066，P95 5.6224361557，max 28.0250293245，>10/>20 = 2/1 | **完全一致** | ✓ 逐位 |
| Internal E0（`step=1.0`） | 619，MAE 2.6248，MedAE 1.8440，P95 6.8331，Acc@5/7 89.66/95.15%，>10/>20 = 1.62%/0.65% | **完全一致** | ✓ 逐位 |
| Internal HET（`step=1.0`） | 619，MAE 2.5406，MedAE 1.8128，P95 6.8386，Acc@5/7 88.69/95.32%，>10/>20 = 1.78%/0.81% | **完全一致** | ✓ 逐位 |
| Multicenter / Prospective / External 四组合 | 见 §3 | **全部一致**（含 Δ 与 95% CI） | ✓ 逐位 |
| Ne/Po 分层 | 见原报告 §3.7 | **全部一致** | ✓ 逐位 |

唯一需要显式记录的偏差：**两张已发表表的内部采样密度不同**。G1-1 GT 基线（原报告 §1.1 引用的 `mid_angle`）对应 0.5 px 采样，12-22 预测表（原报告 §3）对应 1.0 px 采样。原报告 §1.2 文字写的是“约半像素”，与该报告 §3 实际数值不一致。本实现通过 `step_px` 同时保留两者，并让评价脚本的每个模式默认使用能复现其对应参考表的密度；不修改任何已发布数字与结论。

---

## 2. 冻结定义（实现照录）

1. **内侧边界**：`B4 = (mask == 4) & dilate4(mask == 6)`，`B5 = (mask == 5) & dilate4(mask == 6)`，4 邻域十字核。
2. **半空间过滤**：`c4`/`c5` 为 ID4/ID5 区域质心（`cv2.moments(binaryImage=True)`）；保留 `(p−c4)·(c5−c4) > 0` 的 B4 点，B5 对称。
3. **互近配对**：在过滤后的点集上做 KD-tree 双向最近邻；要求互为最近邻、`p≠q`、连线内部采样至少含 1 个 ID6 像素且不含 ID4/ID5。内部采样 `n = max(round(L/step), 2)`，`t` 在开区间 (0,1) 均匀取值，`rint` 取整；取整后落回端点（ID4/ID5）的采样点剔除。
4. **中点**：`m=(p+q)/2`；有效配对 ≥3 才输出角度。
5. **全局 TLS**：中点坐标协方差矩阵最大特征值对应特征向量，`atan2(dy, dx) mod 180`。
6. **点序**：边界点按 `np.argwhere` 的 `(y, x)` 行主序交给 KD-tree。整数网格上距离并列（tie）常见，tie 由 KD-tree 内部点序决定；使用 `(y, x)` 而非 `(x, y)` 才使配对与角度确定且可逐位复现。这是本次实现中最关键的可复现性细节。

无参数搜索、无局部切线加权、无质量门控、无 GT 参与配对或方向调整。

---

## 3. 复现结果（`step=1.0`，默认预测口径）

### 3.1 Internal 621（Fold 0–4 OOF）

| 模型 | 有效 n | MAE | MedAE | P95 | Acc@5° | Acc@7° | >10° | >20° |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E0 / Midpoint TLS | 619 | 2.6248 | 1.8440 | 6.8331 | 89.66% | 95.15% | 1.62% | 0.65% |
| HET-Merged / Midpoint TLS | 619 | 2.5406 | 1.8128 | 6.8386 | 88.69% | 95.32% | 1.78% | 0.81% |

配对（n=618）：Δ(HET−E0) = **−0.0396°**，95% CI [−0.1436, +0.0652]，改善 338 / 恶化 280 / 不变 0；CI 跨 0。

### 3.2 Multicenter 442

| 模型 | 有效 n | MAE | MedAE | P95 | Acc@5° | Acc@7° | >10° | >20° |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E0 / Midpoint TLS | 439 | 2.7152 | 2.1974 | 6.8738 | 83.83% | 95.22% | 0.91% | 0.00% |
| HET-Merged / Midpoint TLS | 438 | 2.6690 | 2.0786 | 6.1626 | 89.27% | 96.80% | 0.68% | 0.23% |

配对（n=436）：Δ = **−0.2078°**，95% CI [−0.3650, −0.0543]，改善 244 / 恶化 192 / 不变 0；CI 排除 0。

### 3.3 Prospective 411

| 模型 | 有效 n | MAE | MedAE | P95 | Acc@5° | Acc@7° | >10° | >20° |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E0 / Midpoint TLS | 410 | 2.4101 | 1.8981 | 6.2255 | 88.29% | 97.07% | 0.24% | 0.00% |
| HET-Merged / Midpoint TLS | 410 | 2.4285 | 1.9983 | 6.0384 | 90.73% | 97.07% | 0.24% | 0.00% |

配对（n=410）：Δ = **+0.0183°**，95% CI [−0.0710, +0.1085]，改善 212 / 198 / 不变 0；CI 跨 0。

### 3.4 External 853（Multicenter + Prospective）

| 模型 | 有效 n | MAE | MedAE | P95 | Acc@5° | Acc@7° | >10° | >20° |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E0 / Midpoint TLS | 849 | 2.5679 | 2.0396 | 6.4596 | 85.98% | 96.11% | 0.59% | 0.00% |
| HET-Merged / Midpoint TLS | 848 | 2.5527 | 2.0498 | 6.0770 | 89.98% | 96.93% | 0.47% | 0.12% |

配对（n=846）：Δ = **−0.0982°**，95% CI [−0.1899, −0.0070]，改善 456 / 390 / 不变 0；CI 排除 0。

### 3.5 覆盖率与无效原因（全 1474）

- E0：1468/1474 有效；HET：1467/1474 有效；两模型共同有效 1464/1474。
- 无效均为互近点对不足 3 对，原因保留为 `pairs_0/1/2`：E0 为 1/2/3 例，HET 为 1/2/4 例；未强行输出角度，未调整定义。
- 覆盖率与原报告 §3.6 逐队列一致：Internal 619/621、Multicenter 439/442 与 438/442、Prospective 410/411、External 849/853 与 848/853。
- 配对数中位：E0 16 对、HET 17 对。

### 3.6 Ne/Po 分层（描述性，沿用项目定义）

| 队列/分层 | E0 Midpoint | HET Midpoint |
|---|---:|---:|
| Retrospective Ne | 2.292° | 2.231° |
| Retrospective Po | 6.499° | 6.147° |
| Multicenter Ne | 2.684° | 2.451° |
| Multicenter Po | 4.618° | 14.407° |
| Prospective Ne | 2.410° | 2.417° |
| Prospective Po | 2.400° | 2.875° |

与原报告 §3.7 逐格一致。Multicenter Po（8 例）与 Prospective Po（11 例）样本量小，仅作探索性分层。

---

## 4. 采样密度偏差（显式记录）

| 配置 | 复现对象 | 结果 |
|---|---|---|
| `step_px=0.5` | G1-1 GT 基线（原报告 §1.1） | 617/621，MAE 2.2661698270，MedAE 1.7699594066，P95 5.6224361557，max 28.0250293245，>10/>20=2/1，无效对 1/1/1/2 |
| `step_px=1.0` | E0/HET 预测四组合（原报告 §3） | 见 §3，逐位一致 |

- 两种密度的差异仅在于短点对是否多插入一个内部采样点，从而让个别临界病例跨过“≥3 对”阈值；它不改变任何结论。Case B（后处理/队列依赖，不支持普遍 Card 优势）在两种密度下都成立。
- 原报告 §1.2 文字写“约半像素”，但 §3 的数值只能由 1.0 px 复现；这是历史记录的不一致，不是本轮新定义。本轮不修改历史报告，只在此显式登记，并由脚本按模式给出各自默认值。
- 若后续需要单一冻结密度，建议以 `step_px=1.0` 为准（它是 12-22 主结果表的生成配置），并在新报告中统一声明。

---

## 5. 代码与用法

- 实现：`src/cardiac_axis/midline_tls.py`
  - `midpoint_tls_from_mask(mask, step_px=0.5) -> {card_axis, valid, reason, n_pairs, n_midpoints, spec_version}`
  - 仅依赖 `numpy` / `cv2` / `scipy`，无副作用；非 2D mask 直接报错。
  - 无效原因：`missing_id4` / `missing_id5` / `no_boundary_points` / `degenerate_centroids` / `pairs_<n>` / `degenerate_midpoints`。
- 评价入口：`scripts/73_evaluate_midpoint_tls.py`
  - `--oracle-gt`：默认 `step=0.5`，复现 G1-1 GT 基线（617/621）。
  - `--predictions`：默认 `step=1.0`，复现 E0/HET × 四队列四组合 + 配对 Bootstrap。
  - `--sampling-step X` 可显式覆盖；产物写入 `--out`（默认 `local/midpoint_tls_eval/`，不入 Git）。
- 单测：`tests/test_midline_tls.py`（11 项，`python -m unittest tests.test_midline_tls -v`），覆盖边界 4 邻接、`(y,x)` 行主序、半空间过滤、端点剔除、内部含 ID6 且不含 ID4/ID5、`pairs_<n>` 无效原因、180° 等价与角度归一化。

复现命令：

```bash
python scripts/73_evaluate_midpoint_tls.py --oracle-gt --predictions --out local/midpoint_tls_eval
python -m unittest tests.test_midline_tls -v
```

---

## 6. 限制

- 本实现只复现测量与评价，不重训、不推理、不调参；预测 Mask 沿用历史冻结产物。
- 仍存在极少数病例（如 Multicenter 中 ID4/ID5 严重粘连）使互近点对为 0–2 对；这是冻结定义本身的行为，未增加回退或门控。
- 中点 TLS 的几何局限（覆盖仅约 14% 内侧界面、对弯曲界面整体倾斜敏感）已在 G1-1 / G2-1 / G2-2A 报告说明，本轮不改变其结论。
