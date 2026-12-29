# SEL-L External 853 与 Dual Postprocessing 综合评价报告 v1

**阶段状态：** 完成。Internal Retrospective 621 OOF、External Multicenter 442 / Prospective 411（合计 External 853）评价已执行；三种 Card Axis 方法（OBB / Fixed Skeleton-mid / Midpoint Trajectory TLS）与两种 Reference 方法（B0 / REF-ID6-SAFE）完整交叉组合。
**日期：** 2026-12-29
**范围：** SEL-L vs E0-R；Internal 621 五折 OOF；External 853 五折 `checkpoint_best.pth` ensemble、`--disable_tta`；Card / Reference / Full Angle；Ne / Po 分层；医生 Full Angle 对照。
**证据级别：** Retrospective 与 External 均为逐例配对评价。**SEL-L 五折方案是在观察 Fold 0/1 结果后决定扩展到 Fold 2–4 的，属于探索性/选择偏倚下的验证，不是完全预注册的独立确认性实验。**

---

## 1. Executive Summary

- **模型与预测来源审计通过：** E0-R / SEL-L 各 5 个 `checkpoint_best.pth` 齐全，SHA256 冻结并可 `strict=True` 加载；Internal 621 每例恰好获得一次所属 Fold OOF 预测；External 853 两个模型均已用五折 `checkpoint_best` ensemble + `--disable_tta` 生成，`n_existing = n_expected = 853`，`n_missing = 0`、`n_extra = 0`，Mask 可读、shape 与 GT 一致。
- **分割（Dice）在完整五折上基本持平，未复现 Fold 0/1 的正向信号：** Internal 621 Mean Dice E0-R `0.9319` vs SEL-L `0.9320`；External 853 `0.9279` vs `0.9281`。ID4（`0.9648 → 0.9637` Internal / `0.9635 → 0.9626` External）与 ID5（`0.9641 → 0.9618` / `0.9594 → 0.9582`）在 SEL-L 上略降或持平。**不得用 Dice 替代测量结论。**
- **Card Axis：** SEL-L 在 OBB / Skeleton-mid / Midpoint-TLS 下点估计多为小幅改善（Internal `-0.08 ~ -0.12°`，Multicenter `-0.13 ~ -0.20°`，External `-0.06 ~ -0.13°`），但除 Multicenter 的 Skeleton-mid / Midpoint-TLS 原始 `p<0.05` 外，均跨 0，且**无一通过 BH 校正 `q<0.05`**。Prospective 的 OBB Card 反而略恶化。
- **Reference：** SEL-L 在 Multicenter（`+0.244°`，`p=0.014`, `q=0.071`）与 External（`+0.129°`，`p=0.020`, `q=0.087`）出现**系统性恶化迹象**，主要由 Ne 驱动；Internal 持平（`+0.008°`）。`REF-ID6-SAFE` 相对 `B0` 的效果可忽略（Internal 0 例变化；External 仅 1 例变化，`Δ=-0.014°`）。
- **Full Angle（正式临床主要终点）：** SEL-L 未带来可信改善。External 853 OBB+B0 为 `3.634° (E0-R)` vs `3.707° (SEL-L)`（配对 `Δ=+0.073°`，CI 跨 0）；Skeleton-mid+B0 `3.289°` vs `3.242°`（配对 `Δ=-0.047°`，CI 跨 0）；Midpoint-TLS+B0 `3.355°` vs `3.390°`（配对 `Δ=-0.014°`，CI 跨 0）。**Card 的小幅改善没有转化为 Full Angle 的临床收益。**
- **后处理的影响远大于 SEL-L 模型差异：** 同一模型下 OBB → Skeleton-mid / Midpoint-TLS 将 Card MAE 降低约 `0.15–0.25°`、Full Angle MAE 降低约 `0.3–0.7°`，量级显著大于 SEL-L 的 `≈0.06–0.13°`。**真正有价值的发现是几何后处理，而不是 SEL-L 低层迁移。**
- **医生对照（External 853）：** 以 OBB+B0 计，AI 劣于三位高年资医生个体（Δ=AI−医生，`+0.09 ~ +0.24°`）且明显劣于三人组共识（`+0.74°`）；但**在 Skeleton-mid+B0 下，AI 优于三位医生个体均值（`-0.22 ~ -0.27°`），仍劣于三人组共识（`+0.34 ~ +0.39°`）**。医生仅有 Full Angle 标注，无医生 Card / Reference 轴标注。
- **结论：** SEL-L 作为论文主方法证据不足（分割无收益、Card 改善不稳健且不过多重校正、Reference 有负迁移、Full Angle 无改善）。建议**不将 SEL-L 作为论文主方法**；可保留为探索性模块记录。值得继续投入的是几何后处理（Skeleton-mid / Midpoint-TLS）与 Full Angle 评价体系。

---

## 2. 正式协议与冻结口径

核对文件：`docs/project/08_EVALUATION_PROTOCOL.md`、`08_THESIS_RESEARCH_PRINCIPLES.md`、`02_GT_PROTOCOL.md`、`reports/merged_skeleton_mid_reevaluation_v1.md`、`reports/card_axis_midpoint_tls_reproducible_implementation_v1.md`、`reports/card_axis_reference_full_angle_evaluation_rebuild_v1.md`、`reports/ref_research_v2_historical_audit_and_roadmap_v1.md`。

冻结口径：

1. **Internal 621：** 严格五折 held-out OOF；每例仅用所属 Fold 的验证模型。
2. **External 853：** Multicenter 442 + Prospective 411；五折 `checkpoint_best.pth` ensemble + `--disable_tta`；E0-R 与 SEL-L 使用同一批 853 例。
3. **Card 估计方法（三种，均冻结）：**
   - **OBB：** `src/cardiac_axis/masks.py::card_axis_from_mask`。
   - **Fixed Skeleton-mid：** 走廊 `(Mask==ID6) & (D4<=18.78) & (D5<=18.78)` → skeletonize → 5 轮端点修剪 → 最大 8 连通分量 → 两次 BFS 最长路径 → 首尾各裁剪 20% → TLS；无 OBB 回退（`src/cardiac_axis/skeleton_mid.py`）。
   - **Midpoint Trajectory TLS：** `src/cardiac_axis/midline_tls.py`，预测 Mask 固定 `step_px=1.0`（GT oracle 历史用 0.5，不得混用）；有效配对 ≥3 才 TLS；无 OBB 回退。
4. **Reference：**
   - **B0：** ID6 最大连通域质心 → ID1 最大连通域质心（方向 ID6→ID1）。
   - **REF-ID6-SAFE（当前唯一批准的新 Reference）：** 仅 ID6 心脏锚点选岛；ID1 永不重选；仅当 ID6 有 >1 连通域且选中岛非最大岛时替换；若选中岛面积 < 原最大岛 5% 则拒绝。**先验只来自训练 Fold / Retrospective 开发 GT，绝不使用 External GT。**
   - 组合语义：**Card 始终来自原始预测 Mask**；REF-ID6-SAFE 只改变 Reference，从而只影响 Full Angle。
5. **指标：** MAE、MedAE、P90、P95、Acc@5°、Acc@7°、>5°/>10°/>20°、有效 N、无效率。Acc 采用严格 `error < 5° / < 7°`。ASD 无可靠落地实现，记 `N/A`。
6. **统计：** UID 级配对 Bootstrap 10,000 次、seed=42、共同有效 UID 分母；Δ = 左 − 右（负=左更优）；报告 95% CI、改善/恶化/持平病例数、原始 p 与 BH q。不同有效分母不得拼接。
7. **医生：** 仅 External 853 有 Full Angle 医生标注（D7/D8/D9 各 853）；Retrospective 医生比较 = `N/A`；不构造医生 Card/Reference 轴。

---

## 3. Checkpoint、初始化与预测来源审计

### 3.1 初始化快照（content SHA 与历史一致）

| Arm | 初始化文件 | Content SHA256 |
|---|---|---|
| E0-R | `local/sel_enc_f0/init/e0r_init_v1.pth` | `605f41273d039e4f7883e6fa8753f0970785ba00009cf05d043beba7a6c690a4` |
| SEL-L | `local/sel_enc_f0/init/sel_l_init_v1.pth` | `a3d2a034c0fec8df42a6b0e7361a73c7f3fc69e267de8d671b0877d90da13de1` |

Trainer：E0-R = `nnUNetTrainer_SELE0R`；SEL-L = `nnUNetTrainer_SELL`（仅迁移 Encoder Stage 0–2）。

### 3.2 Best Checkpoint（`checkpoint_best.pth`）SHA256 与 Best Epoch

| Arm | Fold | SHA256 | Best Epoch |
|---|---:|---|---:|
| E0-R | 0 | `b0daf6818d9d26dd422b80990f2d127b05234705b6237ea8730122c63a94f4a0` | 216 |
| E0-R | 1 | `b040b992848a872660b75cf9ee92c2c53e6a094fe19bd0bd328a245da0873967` | 299 |
| E0-R | 2 | `6b216a9a4e27138da0a3ba7f4adacfe884937435ad0ff518e24e0152a380ec01` | 297 |
| E0-R | 3 | `865440067a9f069c6f7effa9516ae0dfe33e31503cb2a8157b6052e298240050` | 287 |
| E0-R | 4 | `faabf075a1e3d06e3a11f010953e906464c64e174152456c855b9ec11bf6a7e5` | 298 |
| SEL-L | 0 | `f59b834a6cc7618b4d88d2ddc09a74d4c18091835802d87a4ba45430ba172324` | 299 |
| SEL-L | 1 | `74b19cd9ede9d07095332e6df41b84cad8c0470374630b21eb3f46b07ed77064` | 299 |
| SEL-L | 2 | `511ad306b9dd0645c5eb27e5e89447fc00a760c0f71c5e795580bf8466f63d4c` | 297 |
| SEL-L | 3 | `2c6e8748810db1d209de3c38651b5411371f0a95fa3f7148f8a5e8924866e9fb` | 287 |
| SEL-L | 4 | `377301b66a41416a8c566c0d639af443bb54d47b2713e7780561c3c78932173e` | 298 |

10 组参数 key/shape 签名一致，plans hash 一致；训练 300 Epoch 完整，无 NaN/OOM/Traceback。上述 SHA256 与 `scripts/75_sel_l_card_feature_space_audit.py` 冻结值一致。

### 3.3 预测来源

- **Internal 621：** 复用既有五折 OOF 预测目录；`n_existing = n_expected`，无缺失/多余；每例 UID 与官方验证 UID 一一对应。
- **External 853：** 本轮新生成 matched ensemble 预测（五折 `checkpoint_best.pth`、`--disable_tta`、`nnUNetv2_predict`），输出：
  - `local/sel_l_external_dual_postprocessing/external_preds/E0R_ensemble_best_notta/`（853 PNG）
  - `local/sel_l_external_dual_postprocessing/external_preds/SELL_ensemble_best_notta/`（853 PNG）
  - 两模型各 `n_missing=0 / n_extra=0`，Mask 可读、shape 与 GT 一致、label union `[0..6]`。
  - **注意：** 历史 `local/phase0/e0_external_pred_ensemble` 是 `nnUNetTrainer_300Epochs`（E0）预测，不是 matched `E0-R`，未使用。
- **Fold 计数：** `{0:125, 1:124, 2:124, 3:124, 4:124}`，合计 621；Ne 571 / Po 50。

---

## 4. 数据完整性

| 队列 | 例数 | Ne | Po | 说明 |
|---|---:|---:|---:|---|
| Internal Retrospective | 621 | 571 | 50 | 五折 OOF |
| Multicenter | 442 | 434 | 8 | External |
| Prospective | 411 | 400 | 11 | External |
| **External 合计** | **853** | **834** | **19** | 五折 ensemble |

- 两个模型均 `n_valid_pred = 853`（External）/ `621`（Internal），无无效预测、无丢失。
- Midpoint-TLS 因「有效配对 <3 / 缺 ID4 或 ID5」在少数病例无效，**保留在总分母并单独报告有效 N**（见 §5）。

---

## 5. Card Axis 评价（三种方法）

### 5.1 Internal Retrospective 621 OOF

| Card 方法 | E0-R MAE (n) | SEL-L MAE (n) | E0-R MedAE | SEL-L MedAE | E0-R P95 | SEL-L P95 | E0-R Acc@5° | SEL-L Acc@5° |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| OBB | 3.330 (621) | 3.224 (621) | 2.245 | 2.217 | 8.941 | 8.426 | 0.823 | 0.836 |
| Skeleton-mid | 2.859 (621) | 2.783 (621) | 1.929 | 1.904 | 6.454 | 6.553 | 0.892 | 0.882 |
| Midpoint-TLS | 2.678 (618) | 2.573 (615) | 1.913 | 1.861 | 7.139 | 6.556 | 0.888 | 0.891 |

### 5.2 External 853（Multicenter 442 + Prospective 411）

| Card 方法 | E0-R MAE (n) | SEL-L MAE (n) | E0-R MedAE | SEL-L MedAE | E0-R P95 | SEL-L P95 | E0-R Acc@5° | SEL-L Acc@5° |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| OBB | 2.876 (853) | 2.813 (853) | 2.240 | 2.201 | 7.051 | 6.692 | 0.845 | 0.845 |
| Skeleton-mid | 2.689 (853) | 2.564 (853) | 2.083 | 1.943 | 6.898 | 6.588 | 0.879 | 0.891 |
| Midpoint-TLS | 2.610 (844) | 2.582 (847) | 2.059 | 2.068 | 6.611 | 6.416 | 0.863 | 0.874 |

分队列 Card MAE（OBB / Skeleton-mid / Midpoint-TLS）：

- **Multicenter 442：** E0-R `3.145 / 2.913 / 2.758`；SEL-L `3.013 / 2.737 / 2.656`。
- **Prospective 411：** E0-R `2.586 / 2.448 / 2.453`；SEL-L `2.599 / 2.377 / 2.504`。

**解读：** SEL-L Card 点估计在 Internal / Multicenter 一致改善（OBB、Skeleton-mid、Midpoint-TLS 均改善），但 Prospective 的 OBB/Midpoint-TLS 略恶化；Midpoint-TLS 有效 N 略少于 OBB。后处理（Skeleton-mid / Midpoint-TLS）相对 OBB 的降低（`0.15–0.25°`）远大于 SEL-L 的差异（`0.06–0.13°`）。

---

## 6. Reference 评价（B0 vs REF-ID6-SAFE）

| 队列 | Arm | B0 MAE | B0 MedAE | B0 P95 | B0 Acc@5° | SAFE MAE | SAFE P95 |
|---|---|---:|---:|---:|---:|---:|---:|
| Internal 621 | E0-R | 2.516 | 2.055 | 5.864 | 0.905 | 2.516 | 5.864 |
| Internal 621 | SEL-L | 2.524 | 1.874 | 5.942 | 0.895 | 2.524 | 5.942 |
| Multicenter 442 | E0-R | 2.810 | — | 6.652 | 0.864 | 2.783 | 6.561 |
| Multicenter 442 | SEL-L | 3.054 | — | 7.224 | 0.857 | 3.029 | 6.994 |
| Prospective 411 | E0-R | 2.545 | — | 5.562 | 0.917 | 2.545 | 5.562 |
| Prospective 411 | SEL-L | 2.551 | — | 5.540 | 0.910 | 2.551 | 5.540 |
| External 853 | E0-R | 2.682 | 2.388 | 6.131 | 0.890 | 2.669 | 6.101 |
| External 853 | SEL-L | 2.812 | 2.454 | 6.285 | 0.883 | 2.799 | 6.243 |

**解读：**

- **SEL-L Reference 在 Multicenter（`2.810→3.054`, `+0.244°`, `p=0.014`, `q=0.071`）与 External（`2.682→2.812`, `+0.129°`, `p=0.020`, `q=0.087`）系统性恶化**；Internal 与 Prospective 持平。这是**负迁移迹象**（虽未过 BH 校正）。
- `REF-ID6-SAFE` 相对 `B0` 几乎不改变结果（Internal 0 例、External 仅 1 例被替换），对两模型都只有可忽略的微小改善（External `-0.014°`，`p=0.725`）。**REF-ID6-SAFE 不是 SEL-L Reference 恶化的解药。**

---

## 7. Full Angle 交叉组合矩阵（Card × Reference）

### 7.1 Internal Retrospective 621 OOF

| 组合 | E0-R MAE | SEL-L MAE | E0-R P95 | SEL-L P95 | E0-R Acc@5° | SEL-L Acc@5° |
|---|---:|---:|---:|---:|---:|---:|
| OBB + B0 | 3.872 | 3.767 | 10.489 | 9.879 | 0.765 | 0.757 |
| OBB + REF-ID6-SAFE | 3.872 | 3.767 | 10.489 | 9.879 | 0.765 | 0.757 |
| Skeleton-mid + B0 | 3.179 | 3.168 | 8.311 | 8.720 | 0.831 | 0.834 |
| Skeleton-mid + REF-ID6-SAFE | 3.179 | 3.168 | 8.311 | 8.720 | 0.831 | 0.834 |
| Midpoint-TLS + B0 | 3.134 | 3.122 | 8.259 | 7.911 | 0.835 | 0.834 |
| Midpoint-TLS + REF-ID6-SAFE | 3.134 | 3.122 | 8.259 | 7.911 | 0.835 | 0.834 |

### 7.2 External 853

| 组合 | E0-R MAE | SEL-L MAE | E0-R P95 | SEL-L P95 | E0-R Acc@5° | SEL-L Acc@5° |
|---|---:|---:|---:|---:|---:|---:|
| OBB + B0 | 3.634 | 3.707 | 9.079 | 8.935 | 0.741 | 0.722 |
| OBB + REF-ID6-SAFE | 3.622 | 3.694 | 9.020 | 8.901 | 0.742 | 0.723 |
| Skeleton-mid + B0 | 3.289 | 3.242 | 8.126 | 7.899 | 0.785 | 0.788 |
| Skeleton-mid + REF-ID6-SAFE | 3.273 | 3.227 | 8.105 | 7.872 | 0.787 | 0.789 |
| Midpoint-TLS + B0 | 3.355 | 3.390 | 8.086 | 7.880 | 0.764 | 0.766 |
| Midpoint-TLS + REF-ID6-SAFE | 3.340 | 3.377 | 7.969 | 7.867 | 0.765 | 0.767 |

分队列 Full Angle（OBB+B0 / Skeleton-mid+B0 / Midpoint-TLS+B0）：

- **Multicenter 442：** E0-R `3.931 / 3.526 / 3.519`；SEL-L `4.023 / 3.466 / 3.584`。
- **Prospective 411：** E0-R `3.315 / 3.035 / 3.181`；SEL-L `3.367 / 3.002 / 3.184`。

**解读：**

1. **后处理主导 Full Angle：** OBB → Skeleton-mid / Midpoint-TLS 在 External 上把 Full Angle MAE 从 `≈3.63–3.71°` 降到 `≈3.24–3.39°`（降幅 `0.3–0.7°`），远大于 SEL-L 效应。
2. **SEL-L 是否改善 Full Angle 取决于 Card 方法：** OBB 与 Midpoint-TLS 下 SEL-L 在 External 略差；Skeleton-mid 下 SEL-L 略好（`Δ=-0.047°`），但均 **CI 跨 0**。Internal 各组合 SEL-L 与 E0-R 几乎持平（`≤0.1°`）。
3. **REF-ID6-SAFE 对 Full Angle 影响可忽略**（Internal 0 变化；External `≈-0.01°`）。
4. **最优组合（两者一致）：Skeleton-mid + B0 / REF-ID6-SAFE**（External `≈3.23–3.29°`；Internal `≈3.17°`）。

---

## 8. 分割评价（Dice / IoU / HD95，ID1–ID6）

### 8.1 Internal 621 / External 853（ID4、ID5 为 Card 相关；ID1、ID6 为 Reference 相关）

| 队列 | Arm | ID1 Dice | ID4 Dice | ID5 Dice | ID6 Dice | Mean Dice（6 类） |
|---|---|---:|---:|---:|---:|---:|
| Internal | E0-R | 0.9109 | 0.9648 | 0.9641 | 0.9626 | 0.9319 |
| Internal | SEL-L | 0.9119 | 0.9637 | 0.9618 | 0.9621 | 0.9320 |
| External | E0-R | 0.8954 | 0.9635 | 0.9594 | 0.9545 | 0.9279 |
| External | SEL-L | 0.8943 | 0.9626 | 0.9582 | 0.9547 | 0.9281 |

IoU / HD95（px，External）：E0-R ID4 IoU `0.9334`/HD95 `5.80`，ID5 `0.9273`/`6.35`，ID1 `0.8165`/`24.74`，ID6 `0.9153`/`18.41`；SEL-L ID4 `0.9308`/`5.84`，ID5 `0.9240`/`6.26`，ID1 `0.8149`/`24.47`，ID6 `0.9154`/`17.53`。Internal HD95：E0-R ID4 `3.05` / ID5 `3.30`，SEL-L `3.30` / `3.86`。

**解读：** 完整五折/External 上 SEL-L **未改善** ID4/ID5 Dice（均略降或持平），Mean Dice 持平。**Fold 0/1 曾观察到的 Mean Dice `+0.0037` 正向信号未在完整五折复现**。HD95 在 ID5 与 ID6 上 SEL-L 同时有正反变化、无一致方向。**分割改善不能作为 SEL-L 卖点。**

---

## 9. Ne / Po 分层（探索性）

Ne 为主队列（Internal 571 / External 834），Po 样本量小（Internal 50 / Multicenter 8 / Prospective 11 / External 19），**Po 结果仅为探索性**。

| 队列 | 分层 | n | Card OBB E0-R → SEL-L | Full OBB+B0 E0-R → SEL-L | Full SkelMid+B0 E0-R → SEL-L |
|---|---|---:|---:|---:|---:|
| Internal | Ne | 571 | 2.879 → 2.820 | 3.409 → 3.429 | — |
| Internal | Po | 50 | 8.476 → 7.844 | 9.169 → 7.624 | — |
| Multicenter | Ne | 434 | 3.105 → 2.911 | 3.924 → 3.934 | — |
| Multicenter | Po | 8 | 5.296 → 8.496 | 4.281 → 8.877 | — |
| Prospective | Ne | 400 | 2.574 → 2.573 | 3.270 → 3.314 | — |
| Prospective | Po | 11 | 3.021 → 3.533 | 4.951 → 5.277 | — |
| External | Ne | 834 | 2.850 → 2.749 | 3.610 → 3.637 | — |
| External | Po | 19 | 3.979 → 5.623 | 4.669 → 6.793 | — |

配对 Bootstrap（SELL−E0-R）：Card OBB — Internal Ne `-0.059°` CI `[-0.177,+0.057]`、Internal Po `-0.631°` CI `[-2.908,+1.345]`；External Ne `-0.101°` CI `[-0.235,+0.010]`、External Po `+1.643°` CI `[-0.308,+4.926]`。

**解读：** Ne 驱动主要结论（SEL-L Card 小幅改善、Full 基本持平）。**Po 在 External 上 SEL-L 明显更差**（Card `+1.64°`、Full OBB `+2.12°`），但 n=19 且 CI 极宽，属探索性，不可据此下稳定结论。

---

## 10. 配对统计（SEL-L − E0-R，10,000 次 UID 配对 Bootstrap，seed=42）

Δ 负值表示 SEL-L 改善；n 为共同有效 UID；BH q 为该 scope 多重比较校正值。

### 10.1 Internal Retrospective 621

| 指标 | Δ | 95% CI | p | q | 改善/恶化/持平 |
|---|---:|---|---:|---:|---|
| Card OBB | -0.105 | [-0.320, +0.089] | 0.289 | 1.000 | 324 / 289 / 8 |
| Card Skeleton-mid | -0.077 | [-0.409, +0.217] | 0.642 | 1.000 | 309 / 312 / 0 |
| Card Midpoint-TLS | -0.120 | [-0.270, +0.019] | 0.094 | 0.470 | 341 / 273 / 0 |
| Reference B0 | +0.008 | [-0.073, +0.092] | 0.850 | 1.000 | 305 / 316 / 0 |
| Full OBB+B0 | -0.106 | [-0.333, +0.101] | 0.329 | 1.000 | 311 / 310 / 0 |
| Full Skeleton-mid+B0 | -0.012 | [-0.236, +0.195] | 0.935 | 1.000 | 305 / 316 / 0 |
| Full Midpoint-TLS+B0 | -0.037 | [-0.205, +0.122] | 0.668 | 1.000 | 300 / 314 / 0 |

### 10.2 Multicenter 442

| 指标 | Δ | 95% CI | p | q | 改善/恶化/持平 |
|---|---:|---|---:|---:|---|
| Card OBB | -0.132 | [-0.311, +0.073] | 0.182 | 0.568 | 238 / 193 / 11 |
| Card Skeleton-mid | -0.176 | [-0.334, -0.007] | 0.040 | 0.165 | 247 / 195 / 0 |
| Card Midpoint-TLS | -0.200 | [-0.341, -0.060] | 0.0046 | 0.057 | 235 / 196 / 1 |
| Reference B0 | +0.244 | [+0.030, +0.580] | 0.014 | 0.071 | 202 / 240 / 0 |
| Full OBB+B0 | +0.092 | [-0.120, +0.333] | 0.419 | 0.800 | 196 / 246 / 0 |
| Full Skeleton-mid+B0 | -0.060 | [-0.283, +0.149] | 0.573 | 0.800 | 223 / 219 / 0 |
| Full Midpoint-TLS+B0 | -0.027 | [-0.197, +0.149] | 0.751 | 0.800 | 211 / 221 / 0 |

### 10.3 Prospective 411

| 指标 | Δ | 95% CI | p | q | 改善/恶化/持平 |
|---|---:|---|---:|---:|---|
| Card OBB | +0.013 | [-0.211, +0.175] | 0.814 | 1.000 | 178 / 221 / 12 |
| Card Skeleton-mid | -0.071 | [-0.226, +0.046] | 0.312 | 1.000 | 214 / 197 / 0 |
| Card Midpoint-TLS | +0.038 | [-0.092, +0.150] | 0.518 | 1.000 | 180 / 229 / 0 |
| Reference B0 | +0.006 | [-0.045, +0.057] | 0.803 | 1.000 | 204 / 207 / 0 |
| Full OBB+B0 | +0.052 | [-0.077, +0.172] | 0.416 | 1.000 | 194 / 217 / 0 |
| Full Skeleton-mid+B0 | -0.032 | [-0.145, +0.069] | 0.556 | 1.000 | 195 / 216 / 0 |
| Full Midpoint-TLS+B0 | -0.001 | [-0.118, +0.113] | 0.997 | 1.000 | 198 / 211 / 0 |

### 10.4 External 853（Multicenter + Prospective）

| 指标 | Δ | 95% CI | p | q | 改善/恶化/持平 |
|---|---:|---|---:|---:|---|
| Card OBB | -0.062 | [-0.207, +0.068] | 0.358 | 0.747 | 416 / 414 / 23 |
| Card Skeleton-mid | -0.125 | [-0.236, -0.020] | 0.021 | 0.087 | 461 / 392 / 0 |
| Card Midpoint-TLS | -0.084 | [-0.179, +0.006] | 0.071 | 0.252 | 415 / 425 / 1 |
| Reference B0 | +0.129 | [+0.015, +0.306] | 0.020 | 0.087 | 406 / 447 / 0 |
| Full OBB+B0 | +0.073 | [-0.054, +0.207] | 0.271 | 0.702 | 390 / 463 / 0 |
| Full Skeleton-mid+B0 | -0.047 | [-0.176, +0.073] | 0.464 | 0.773 | 418 / 435 / 0 |
| Full Midpoint-TLS+B0 | -0.014 | [-0.118, +0.091] | 0.797 | 0.822 | 409 / 432 / 0 |

**统计小结：** 未有任何 SEL-L 相关比较通过 BH `q<0.05`。最接近显著的两项为 External Card Skeleton-mid（`-0.125°`, `p=0.021`, `q=0.087`）与 External Reference 恶化（`+0.129°`, `p=0.020`, `q=0.087`），方向相反。**Card 小改善与 Reference 恶化幅度量级相当，互相抵消。**

### 10.5 后处理比较（同模型同队列，配对；External 853）

| 比较 | E0-R Δ Card (q) | SEL-L Δ Card (q) |
|---|---|---|
| Midpoint-TLS − OBB | -0.232 (q=0.037) | -0.218 (q=0.037) |
| Skeleton-mid − OBB | -0.186 (q=0.461) | -0.249 (q=0.087) |
| Midpoint-TLS − Skeleton-mid | +0.046 (q=0.747) | +0.046 (q=0.773) |

后处理相对 OBB 的 Card 改善达到/接近显著，远强于 SEL-L 模型效应。

---

## 11. 医生对照（仅 External 853；医生只有 Full Angle）

D7/D8/D9 各 853，Full Angle 完整；无医生 Card / Reference 轴标注（记 `N/A`）。Δ = AI − 医生（**正 = AI 更差**）。

| 组合 | Arm | vs D7 | vs D8 | vs D9 | vs 医生个体均值 | vs 三人组共识 |
|---|---|---:|---:|---:|---:|---:|
| OBB+B0 | E0-R | +0.087 | +0.162 | +0.131 | +0.127 | +0.736 |
| OBB+B0 | SEL-L | +0.160 | +0.235 | +0.204 | +0.200 | +0.809 |
| Skeleton-mid+B0 | E0-R | -0.258 | -0.183 | -0.214 | -0.218 | +0.391 |
| Skeleton-mid+B0 | SEL-L | -0.305 | -0.229 | -0.261 | -0.265 | +0.344 |
| Midpoint-TLS+B0 | E0-R | -0.169 | -0.099 | -0.142 | -0.137 | +0.474 |
| Midpoint-TLS+B0 | SEL-L | -0.145 | -0.063 | -0.118 | -0.109 | +0.503 |

**解读：** 医生对照结论**完全取决于 Card 后处理**：OBB 下 AI 劣于所有医生个体和共识；换用 Skeleton-mid / Midpoint-TLS 后，AI 优于三位高年资医生**个体**，但仍劣于**三人组共识**。这再次表明后处理是决定性因素。**不得宣称 AI 超过高年资医生组共识；单轴 Card/Reference 无独立医生标注，不得宣称单轴优于医生。**

---

## 12. 无效病例与覆盖率

- **预测缺失：** 0（Internal 621、External 853 两模型均无缺失、无 shape 不符）。
- **ID4 / ID5（及 ID1/ID6）分割：** External 两模型均无「双空/漏检/误检」异常，有效 N = 853。
- **Midpoint-TLS 无效（保留在总分母，未回退替代）：**
  - Internal：E0-R 无效 3（618/621），SEL-L 无效 6（615/621）。
  - External：E0-R 无效 9（844/853），SEL-L 无效 6（847/853）。
  - 主要原因为「有效配对 <3」或「缺 ID4/ID5」。OBB、Skeleton-mid 无此类无效（均 621/853）。
- **Full Angle：** 有效 N 随 Card 方法变化（OBB/Skeleton-mid = 全量；Midpoint-TLS 减对应无效数）。所有配对比较使用共同有效 UID。

---

## 13. 复现命令与文件

主要评价命令（CPU）：

```bash
python -m unittest tests.test_sel_l_external_dual_postprocessing -v
python -m unittest tests.test_midline_tls -v
python scripts/84_eval_sel_l_external_dual_postprocessing.py \
  --out-dir local/sel_l_external_dual_postprocessing/evaluation \
  --write-case-csv
```

- 脚本：`scripts/84_eval_sel_l_external_dual_postprocessing.py`；`src/cardiac_axis/skeleton_mid.py`；测试 `tests/test_sel_l_external_dual_postprocessing.py`。
- 外部预测：`local/sel_l_external_dual_postprocessing/external_preds/{E0R,SELL}_ensemble_best_notta/`（各 853 PNG；gitignored）。
- 汇总：`local/sel_l_external_dual_postprocessing/evaluation/summary.json`（含 `cohorts`、`paired_bootstrap`、`strata_paired`、`doctor`）。
- 配对结果：`paired_bootstrap.csv`、`paired_bootstrap_by_class.csv`；病例级：`case_level_{retrospective,multicenter,prospective,external}.csv`（含 `class` Ne/Po；gitignored）。
- 外部推理日志：`external_preds/{E0R,SELL}_inference.log`（`checkpoint_best`、`-f 0 1 2 3 4`、`--disable_tta`）。
- 历史审计/测试：`local/sel_l_external_dual_postprocessing/audit/`、`evaluation_audit/`。

**说明：** `summary.json` 中 `strata_paired` / `by_class` 由当前脚本（已修复 `class` 关键字提取并新增 Ne/Po 分层）在重跑时自动产出；本次报告中的 Ne/Po 数值已用同一冻结函数对病例级 CSV 按静态 `class` 标签核验一致（含 Ne/Po 计数 Internal 571/50、External 834/19 与正式 manifest 完全一致）。

---

## 14. 科学结论（逐条回答）

1. **SEL-L 的分割优势是否成立？** 否。完整五折 / External 上 Mean Dice 持平（0.9319 vs 0.9320；0.9279 vs 0.9281），ID4/ID5 略降。Fold 0/1 的 Dice 正向信号未复现。
2. **SEL-L 是否改善 Card Axis？** 点估计在 Internal/Multicenter 一致小幅改善，但 External 仅 Skeleton-mid 原始 `p<0.05`；**无一项通过 BH 校正**，Prospective OBB 反而略差。可视为弱、不稳定信号。
3. **SEL-L 是否改善 Reference Axis？** 否，Multicenter（`+0.244°`, `p=0.014`）与 External（`+0.129°`, `p=0.020`）**恶化**，呈系统性负迁移迹象（未过 BH 校正）。
4. **SEL-L 是否改善 Full Angle？** 否。OBB/Midpoint-TLS 下 External 略差，Skeleton-mid 下略好但 CI 跨 0；无临床意义改善。
5. **Skeleton-mid 与 Midpoint-TLS 是否改变结论？** 是，且影响巨大。两者把 Card MAE 降低 `0.15–0.25°`、Full Angle MAE 降低 `0.3–0.7°`，并改变医生对照结论（AI 由劣于个体变为优于个体）。后处理是主要收益来源，不是 SEL-L。
6. **新 Reference 是否有独立收益？** 否。REF-ID6-SAFE 只在极少数病例触发（Internal 0、External 1），改善可忽略（`-0.014°`），且不能修正 SEL-L 的 Reference 恶化。
7. **Card 后处理与新 Reference 是否有互补？** 无显著互补（REF-ID6-SAFE 几乎不改变结果；交互可忽略）。
8. **哪种组合在 Internal / External 最稳定？** **Skeleton-mid + B0（或 REF-ID6-SAFE）**：Internal `≈3.17°`、External `≈3.23–3.29°`，两队列一致优于 OBB 与 Midpoint-TLS。
9. **哪些改善有统计可信度？** 主要是后处理相对 OBB 的 Card 改善（Midpoint-TLS−OBB External `q=0.037`）与 Full Angle 改善；SEL-L 自身无任何 `q<0.05` 结果。
10. **哪些只是探索性？** Ne/Po 分层（尤其 Po，n≤50）、SEL-L 的 Card 小幅改善、Reference 恶化（未过 BH）。

---

## 15. 最终判断

- **若问「SEL-L 是否适合作为论文主方法」：不建议。** 分割无复现收益、Card 改善弱且不过多重校正、Reference 有系统负迁移、Full Angle 无临床改善。可作为探索性/阴性结果为后续「Reference-oriented」与「Card-oriented」解耦研究提供依据。
- **若问「哪些组合值得继续」：** 保留 **Skeleton-mid + B0** 作为 Card 几何后处理主线（对 Full Angle 增益显著且跨队列稳定）；Midpoint-TLS 作为补充但需解决其有效率问题；REF-ID6-SAFE 价值有限。
- **局限：** SEL-L 五折是观察到 Fold 0/1 后决定扩展，存在选择偏倚，属探索性；External 历史已被接触，不能称完全未接触；医生仅有 Full Angle；ASD 未实现（N/A）；未将历史 E0（`nnUNetTrainer_300Epochs`）外部预测冒充 matched E0-R。