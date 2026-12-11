# E3-Merged + HET-PSM-Merged 并行训练报告（v1）

**日期：** 2026-12-10
**范围：**（1）E3-Merged 与 HET-PSM-Merged 训练与完成性核验；（2）按 Phase 12 口径补齐 OBB / Skeleton-mid / 多尺度骨架的 Ne/Po 对比表（Card、Ref、Full 三轴）。未做统一测量评价，未生成大规模预测文件。
**状态：** E3-Merged 五折 **完成**；HET-PSM-Merged B1 **完成**、B2 **五折全部完成**。两条实验线的内部 621 例 OOF 与外部 853 例 ensemble 评价均已完成，**统一测量评价 READY**。

---

## 1. E1-Merged 来源核验

| 项目 | 值 |
|---|---|
| Checkpoint | `local/mid_pretraining/results_nnunet/Dataset507_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890/nnUNetTrainer_300Epochs__nnUNetPlansFrom501__2d/fold_all/checkpoint_final.pth` |
| SHA256 | `e898dbc5386fbe0ac56a9214d768aed833dbc84af15d0afd428f15e3efa01268` |
| 与任务给定值一致 | **是** |
| `checkpoint_best.pth` | 已删除，未使用 |

E3-Merged 逐折 Encoder 加载审计（`local/e3_merged/encoder_audit/`）：每折 **256/256** 个 Encoder state_dict 条目与 E1-Merged 完全相等，`encoder_entries_not_equal_to_mid` 为空；Decoder 与分割头未从 E1 加载。

---

## 2. GPU 分配

| 实验 | 物理 GPU | 型号 | 启动时显存 |
|---|---|---:|---:|
| E3-Merged 五折 | **GPU 3** | NVIDIA H20-3e (14377 MiB) | ~645 MiB |
| HET-PSM-Merged B1 | **GPU 3** | NVIDIA H20-3e | ~645 MiB |
| HET-PSM-Merged B2 五折 | **GPU 4** | NVIDIA H20-3e | ~10094 MiB（含他人进程） |

未终止任何其他进程，未使用 GPU 0/1/2/5/6/7。

---

## 3. 实验 A：E3-Merged 五折

配置：Dataset501 早孕 621 例开发集、E0 原始五折、300 epoch、2D、Encoder-only 迁移、Decoder 重新初始化。

| Fold | 完成 | best epoch | best EMA Dice | Val Dice | 日志 |
|---|---:|---:|---:|---:|---|
| 0 | 是 | 297 | 0.93558 | 0.93557 | `local/e3_merged/logs/e3_merged_fold0.log` |
| 1 | 是 | 269 | 0.93372 | 0.93160 | `local/e3_merged/logs/e3_merged_fold1.log` |
| 2 | 是 | 289 | 0.93416 | 0.93322 | `local/e3_merged/logs/e3_merged_fold2.log` |
| 3 | 是 | 282 | 0.93529 | 0.93598 | `local/e3_merged/logs/e3_merged_fold3.log` |
| 4 | 是 | 276 | 0.93920 | 0.93064 | `local/e3_merged/logs/e3_merged_fold4.log` |

Checkpoint（`local/e3_merged/results_nnunet/Dataset501_EarlyRetroCardiac/nnUNetTrainer_E3EncoderOnly__nnUNetPlans__2d/`）：

| Fold | checkpoint_best.pth SHA256 | checkpoint_final.pth SHA256 |
|---|---|---|
| 0 | `27d773e27b9ff75b622e8bcb3ccd291377602ee324d9919abe5e363e8538bd16` | `23f3e640a7d9e78cb2dd7d0a3e2947a96369830f5cb40742f2cd29cad7578b0c` |
| 1 | `50bcc2f0d76c2858352df7280d86853ab23ff2a7265a2d91e568c867be3521cb` | `f9e58f6a2f4368be377192764b39603d3c43518c7d60e58f1f48f542fa19f0c5` |
| 2 | `7b8fe68cdaa55a1d769390329ab2d5696e650baf24370257df6e6644707a5ecb` | `c564e656bd8ce51dcbd535648d0419fc1f3128d14e864e0344482c5b94524e0b` |
| 3 | `b7c1af9a8c59b528fcc9c93bd2f9a3d869e5508b6ca0d21efbe1b4ee5e66ce1a` | `90d6b2e867e7ba6988eff329893e80d1be7aaf877e81a657cf1f5c60243c8dd2` |
| 4 | `7e77712200230459a0127ee416df984cffe974a3266b9be1941a839caa48368c` | `992cd93fe889801a9c62e34f0b42f0c0c995d0fafed7fb416e3dcc7a2b461921` |

内部 621 例 OOF（`checkpoint_best`，冻结 GT/Fold/几何，与 E0 同口径）：

| 指标 | E3-Merged | E0 历史基线 |
|---|---:|---:|
| Dice（6 类存在类均值） | 0.9334 | 0.9354 |
| Card MAE | 3.042° | 3.088° |
| Ref MAE | 2.464° | 2.575° |
| **Full MAE** | **3.612°** | **3.639°** |
| Full MedAE | 2.673° | — |
| Full P95 | 9.661° | — |

E3-Merged 相对 E0 的 Full MAE 配对变化 −0.026° [−0.197, +0.167]，Card −0.046° [−0.191, +0.106]，CI 均跨 0，与此前 E3 结论（无整体临床增益）一致。

外部 853 例 ensemble（`checkpoint_best`，5 折，`--disable_tta`，冻结 GT/几何）：

| 队列 | n | Dice | Card MAE | Ref MAE | **Full MAE** |
|---|---:|---:|---:|---:|---:|
| 多中心 | 442 | 0.9248 | 3.026° | 3.118° | **4.092°** |
| 前瞻 | 411 | 0.9301 | 2.604° | 2.503° | **3.379°** |
| 外部合计 | 853 | 0.9273 | — | — | **3.749°** |

相对 E0 外部基线（Full 3.739°，Dice 0.9295）：ΔFull +0.009° [−0.175, +0.219]，ΔCard −0.084° [−0.219, +0.067]，CI 均跨 0。预测文件：`local/evaluation_merged/e3_merged/external_pred_ensemble/`。

---

## 4. 实验 B：HET-PSM-Merged

### 4.1 Trainer 兼容性修正

仅修改 `experiments/HET_PSM/mid_trainer.py` 两处：

| 位置 | 修改 |
|---|---|
| 模块 docstring | `10 labels` → `9 labels` |
| `EXPECTED_LABEL_IDS` | `tuple(range(10))` → `tuple(range(9))` |
| 标签校验报错文案 | “original 10 class IDs 0-9 / ID8 own class” → “consecutive IDs 0-8（Dataset507: ID9 encoded as internal ID8）” |

未修改：网络结构、`het_psm_unet.py`、`side_membership.py`（`LEFT=(1,2)`、`RIGHT=(3,4)`）、Side Loss 权重 0.1、损失归一化与梯度路径。因此内部 ID5–8 不参与 Side Loss，ID1–8 全部参与普通分割监督，输出 9 通道。

### 4.2 B1 中孕预训练

Dataset507（890 例），fold=all，300 epoch，Side Loss=0.1，**未**用 E1-Merged 权重初始化。

| 项目 | 值 |
|---|---|
| Val Dice | 0.9719 |
| best EMA Dice | 0.9668 |
| Side loss 记录 | 每 epoch 记录（301 条，mean over batches） |
| checkpoint_final SHA256 | `6ef6e64089a8575a05625623a685c021709730b349e898e1d04a6e8ea01edeb6` |
| checkpoint_best SHA256 | `acbc81e2c7248d788bb9607d27157cd92726daf5eba094d7123370e7e50c336c` |
| B2 Encoder 加载 | 256/256 Encoder 条目匹配，Decoder 140 条丢弃、Side Head 2 条不迁移（`local/het_psm_merged/encoder_audit/encoder_transfer_fold_0.json`） |

历史 HET 协议使用 B1 `checkpoint_final.pth`（与 `experiments/HET_PSM/config.json` 一致），B2 已按此加载。

### 4.3 B2 早孕五折微调

Encoder-only 迁移、Decoder 与 Side Head 重新初始化、早孕阶段无 Side Loss，其余配置与历史 B2 一致。

| Fold | 完成 | best epoch | best EMA Dice | Val Dice | 耗时 |
|---|---:|---:|---:|---:|---|
| 0 | 是 | 300 | 0.93402 | 0.93576 | 4h27m |
| 1 | 是 | 300 | 0.93459 | 0.93138 | 2h25m |
| 2 | 是 | 248 | 0.93503 | 0.93451 | 1h48m |
| 3 | 是 | 291 | 0.93541 | 0.93566 | 1h48m |
| 4 | 是 | 299 | 0.94003 | 0.93032 | 1h48m |

B2 checkpoint（`local/het_psm_merged/early_finetune/results_nnunet/Dataset501_EarlyRetroCardiac/nnUNetTrainer_HETPSMEarly__nnUNetPlans__2d/`）：

| Fold | checkpoint_best.pth SHA256 | checkpoint_final.pth SHA256 |
|---|---|---|
| 0 | `dfca8dcc9d72a51eac2373641bdb89e0ff95498c8eddfb317d0475fffddcb36f` | `22896d4fd75555c2de0256964aa50d444a6f0caa3a717184425081370066e75d` |
| 1 | `eb6f997b361df7f2aa0e8e56cb086f57abc92facf69ae81e64e1252aa7a5deaa` | `8ee65bd7bacd56615c642867c2db8e14b415df0a5796a5cc0942751f88d53263` |
| 2 | `c798de1506f46ccea737dbd0a80fdf9b5cd8055ec7a3c5e1ff56b2be8f56d920` | `6589140e15ea03bef7345a9c46276b327b41f9ef336f2b7b48c492cb2eb11d8b` |
| 3 | `fd8b4b4c716cecd6259ec4f83849578cba0f0768e0e2e33172d2bb85af086c6d` | `66a22c99d13de88294f9c1441e865221d6f1dfdfaa354edef30ecae2ae9cdbc2` |
| 4 | `60fa4d314745d63e50fd32a7eb089b28dcd074f8bc672adf9d29b95c52ac8e7d` | `93ad3268d41a02b24fcb03ba535b602b5f1875d8dd3772fdb714bf72a56c3a82` |

内部 621 例 OOF（`checkpoint_best`，五折完整，冻结 GT/Fold/几何，与 E0 同口径）：

| 指标 | HET B2-Merged | E0 历史基线 | Δ 配对 [95% CI] |
|---|---:|---:|---:|
| Dice（6 类存在类均值） | 0.9335 | 0.9354 | — |
| Card MAE | 3.186° | 3.088° | +0.098 [−0.057, +0.280] |
| Ref MAE | 2.468° (n=620) | 2.575° | — |
| **Full MAE** | **3.637° (n=620)** | **3.639°** | **+0.003 [−0.140, +0.146]** |
| Full MedAE | 2.780° | 2.665° | — |
| Full P95 | 9.360° | — | — |

分亚组：Ne Full 3.361°（n=570），Po Full 6.784°（n=50）。Full 有效样本 620，1 例 Ref 轴不可用，与 E0 的 621 差异已单独标注。

外部 853 例 ensemble：

| 队列 | n | Dice | Card MAE | Ref MAE | **Full MAE** |
|---|---:|---:|---:|---:|---:|
| 多中心 | 442 | 0.9252 | 2.865° | 3.281° | **4.080°** |
| 前瞻 | 411 | 0.9302 | 2.549° | 2.498° | **3.339°** |
| 外部合计 | 853 | 0.9276 | — | — | **3.723°** |

相对 E0 外部基线：ΔFull −0.017° [−0.195, +0.192]（CI 跨 0），**ΔCard −0.193° [−0.315, −0.079]（CI 不含 0，Card 轴显著改善）**。HET 相对 E3-Merged：ΔFull −0.026° [−0.210, +0.134]，两者不可区分。

外部 Ne/Po 细分（Full MAE）：

| 队列 | E0 | E3-Merged | HET-Merged |
|---|---:|---:|---:|
| 多中心 Ne（434） | 4.034° | 3.982° | 4.090° |
| 多中心 Po（8） | 7.000° | 10.090° | **3.552°** |
| 前瞻 Ne（400） | 3.313° | 3.336° | 3.293° |
| 前瞻 Po（11） | 5.231° | 4.933° | 4.995° |

多中心 Po 仅 8 例，HET 的 3.552° 由少数病例驱动，属探索性；Ne 两队列三者差异均 <0.11°，无可区分性。预测文件：`local/evaluation_merged/het_merged/external_pred_ensemble/`。


---

## 5. 两条实验线状态

| 实验线 | 状态 | 剩余任务 |
|---|---|---|
| E3-Merged | **DONE**（5/5 折，checkpoint、日志、审计齐全） | 无 |
| HET-PSM-Merged | **DONE**（B1 + B2 5/5 折，checkpoint、日志、内部 621 例 OOF 评价齐全） | 无 |

是否可进入统一测量评价：**READY（已完成）。** 内部 621 例五折 OOF 与外部 853 例 5 折 ensemble 均已按 E0 冻结协议评价完毕。

统一评价所需文件：

- E3-Merged：`local/e3_merged/results_nnunet/Dataset501_EarlyRetroCardiac/nnUNetTrainer_E3EncoderOnly__nnUNetPlans__2d/fold_{0..4}/checkpoint_best.pth`
- HET B2-Merged：`local/het_psm_merged/early_finetune/results_nnunet/Dataset501_EarlyRetroCardiac/nnUNetTrainer_HETPSMEarly__nnUNetPlans__2d/fold_{0..4}/checkpoint_best.pth`
- 外部 853 例 ensemble 预测已生成：`local/evaluation_merged/{e3_merged,het_merged}/external_pred_ensemble/`（各 853 PNG）。
- 外部逐例指标：`local/evaluation_merged/{e3_merged,het_merged}/external_case_level.csv` 与 `external_summary.json`。
- 统一口径：E0 冻结 GT/Fold/几何，`checkpoint_best`，`--disable_tta`。

---

## 6. 与 Phase 12 表格口径的差异（重要）

Phase 12 的主表只报告 **Card Axis**，且把 Ne / Po 分成两张表；Ref 轴与 Full Angle 只在 `ai_reference_agreement_icc.csv` 等补充文件出现。本报告按用户要求把三者并列，并保持 Phase 12 的 Ne/Po 拆分与 `Mean ± SD / Median [Q1,Q3]` 呈现方式。完整两张表见本报告第 7 节。

---

## 7. OBB / Skeleton-mid / 多尺度骨架：Phase 12 口径对比

### 7.1 三方法是否同一批数据、结果在哪批数据上

**（1）是不是同一批数据？** 是同一批**早孕**数据，但不是同一份 Mask 来源：

| 实验线 | 早孕数据 | 折划分 | 评价 Mask |
|---|---|---|---|
| E0（scratch） | Dataset501，621 回顾 + 442 多中心 + 411 前瞻 = 1474 | `fold_v2.csv` 五折 | E0 OOF / external 预测 |
| E3 / E3-Merged | 同上 | 同上，未重新生成 | E3 五折 OOF / 5 折 ensemble |
| HET B2 / B2-Merged | 同上 | 同上，未重新生成 | HET B2 五折 OOF |
| OBB / Skeleton-mid / 多尺度 | 同上 | 同上 | **冻结的 E0 Pred Mask** |

因此三套几何方法（OBB、Skeleton-mid、多尺度）之间是**严格同病例配对**的；它们与 E3/HET 的差异是分割网络不同，而不是病例不同。E3 与 HET B2 的输入图像、GT、Fold 完全相同（E3 训练 621 例、五折 125/124/124/124/124）。

**（2）结果在哪个数据集上？** 主表是**早孕外部队列**：多中心 442（Ne 434 / Po 8）与前瞻 411（Ne 400 / Po 11）。回顾性 621 例五折 OOF 是开发集，单列在文末补充表。

**（3）为什么之前只有 Card Axis？** Phase 12 的 `final_tables/` 生成脚本只 pivot 了 `err_pred_obb` / `err_pred_mid` 两列 Card 误差，Ref 轴与 Full Angle 只进了补充文件 `ai_reference_agreement_icc.csv`（AI vs 参考的一致性 ICC，不是误差表）。所以“只有 Card Axis”是**表格组装范围**问题，不是 Ref/Full 数据缺失。本报告把三轴并列。

---

### 7.2 口径与公式

- Card 误差：`|((angle - manual_card_axis + 90) mod 180) - 90|`
- Ref 误差：`|((pred_ref_axis - manual_ref_axis + 90) mod 180) - 90|`
- Full Angle：`|((pred_card_axis - pred_ref_axis + 90) mod 180) - 90|`，再与 `manual_full_angle` 取绝对差
- 医生 Full Angle：每条 TAR 线先算方向角，再取两线锐角；医生组先把三位医生的 Full Angle 算术平均，再算病例误差（与 Phase 12 `table_notes.md` 一致）
- 医生数据只有 Full Angle 标量，没有 Card/Ref 单轴语义，所以医生行只填 Full 列

> 注意：Phase 14 缓存里的 `obb_full_angle` / `skel_full_angle` 列是按 **180° 轴向差** 写的（`acute()` 返回 0–90 的轴向差），不是 90° 锐角。用它直接减 `manual_full_angle` 会得到错误的 7.6°；本报告统一按上面的 180° 轴向差公式重算，已与已发布的 3.739°（OBB）/ 3.228°（Skeleton）对齐。

---

### 7.3 表 1：阴性（Ne）病例

早孕外部队列 Ne：多中心 434，前瞻 400。单位：度。

| 方法 | 多中心 Ne Mean ± SD | 多中心 Ne Median [Q1, Q3] | 前瞻 Ne Mean ± SD | 前瞻 Ne Median [Q1, Q3] |
|---|---:|---:|---:|---:|
| **Card Axis** | | | | |
| AI OBB | 3.102 ± 2.833 | 2.368 [1.122, 4.195] | 2.557 ± 1.958 | 2.044 [1.039, 3.741] |
| AI Skeleton-mid | 2.580 ± 2.110 | 2.108 [0.968, 3.518] | 2.346 ± 2.149 | 1.862 [0.863, 3.335] |
| AI Multi-scale Skeleton | 2.581 ± 2.126 | 2.134 [0.973, 3.577] | 2.267 ± 2.097 | 1.949 [0.900, 3.266] |
| **Full Angle** | | | | |
| AI OBB | 4.034 ± 3.355 | 3.304 [1.425, 5.658] | 3.313 ± 2.432 | 2.855 [1.304, 4.633] |
| AI Skeleton-mid | 3.376 ± 2.716 | 2.813 [1.293, 4.580] | 2.952 ± 2.440 | 2.589 [1.141, 4.084] |
| AI Multi-scale Skeleton | 3.369 ± 2.736 | 2.825 [1.289, 4.693] | 2.909 ± 2.071 | 2.598 [1.178, 4.118] |
| High-experience group | 2.898 ± 1.934 | 2.697 [1.393, 4.172] | 2.748 ± 1.998 | 2.488 [1.264, 3.743] |
| Medium-experience group | 4.243 ± 3.379 | 3.503 [1.692, 6.060] | 3.932 ± 3.057 | 3.321 [1.528, 5.699] |
| Low-experience group | 6.260 ± 4.715 | 5.384 [2.488, 9.318] | 6.212 ± 4.614 | 5.373 [2.464, 9.198] |
| **Reference Axis**（三方法共用同一预测 Ref 轴） | | | | |
| Pred Reference Axis | 2.855 ± — | 2.481 [—, —] | 2.526 ± — | 2.355 [—, —] |

Ne 结论：Full Angle 上多尺度与固定 Skeleton 几乎相同（多中心 −0.007°，前瞻 −0.043°），两者都优于 OBB（−0.665° / −0.404°）和 Medium/Low 医生组，但仍不及 High 医生组（2.898 / 2.748）。Card 轴上多尺度在前瞻略优（2.267 vs 2.346），多中心与 Skeleton 持平。

---

### 7.4 表 2：阳性（Po）病例（探索性）

早孕外部队列 Po：多中心 8，前瞻 11。样本量很小，置信区间很宽，不能作为方法接受/拒绝依据。

| 方法 | 多中心 Po Mean ± SD | 多中心 Po Median [Q1, Q3] | 前瞻 Po Mean ± SD | 前瞻 Po Median [Q1, Q3] |
|---|---:|---:|---:|---:|
| **Card Axis** | | | | |
| AI OBB | 8.751 ± 8.542 | 5.796 [3.746, 9.615] | 3.574 ± 3.308 | 2.436 [0.855, 6.198] |
| AI Skeleton-mid | 4.340 ± 4.690 | 3.132 [1.586, 4.493] | 7.026 ± 16.818 | 1.581 [0.473, 2.631] |
| AI Multi-scale Skeleton | 2.637 ± 2.424 | 2.197 [1.557, 3.251] | 7.047 ± 16.856 | 1.281 [0.756, 3.197] |
| **Full Angle** | | | | |
| AI OBB | 7.000 ± 7.192 | 3.640 [2.577, 8.980] | 5.231 ± 3.180 | 5.320 [2.142, 7.896] |
| AI Skeleton-mid | 2.043 ± 2.167 | 1.473 [1.140, 1.726] | 8.309 ± 16.779 | 3.964 [1.005, 5.683] |
| AI Multi-scale Skeleton | 1.081 ± 0.360 | 0.994 [0.830, 1.213] | 8.337 ± 16.816 | 4.426 [0.814, 5.949] |
| High-experience group | 4.898 ± 4.204 | 5.192 [1.048, 6.738] | 6.925 ± 3.767 | 5.886 [3.905, 10.303] |
| Medium-experience group | 7.061 ± 7.487 | 3.423 [2.334, 10.238] | 4.045 ± 3.654 | 2.442 [1.162, 6.998] |
| Low-experience group | 6.460 ± 5.659 | 5.370 [2.097, 8.503] | 6.858 ± 5.790 | 5.272 [3.673, 8.151] |
| **Reference Axis** | | | | |
| Pred Reference Axis | 2.905 ± — | 1.524 [—, —] | 2.822 ± — | 2.265 [—, —] |

Po 结论：多中心 8 例上多尺度最好（Full 1.081°，7/8 有输出），前瞻 11 例上多尺度与 Skeleton 相同、都明显差于 OBB（8.34° vs 5.23°，由 1 例 57° 失败驱动）。两个队列方向相反，说明 Po 结果不稳定，不能据此宣称多尺度改善。

---

### 7.5 配对差异（Bootstrap 10,000，seed 42）

同病例配对，Δ = 多尺度 − 基线（负值更好）。仅列出有输出的病例。

| 队列 | 类别 | n | ΔFull 多尺度 − OBB [95% CI] | ΔFull 多尺度 − Skeleton [95% CI] |
|---|---|---:|---:|---:|
| 回顾性 | Ne | 570 | −0.640 [−0.803, −0.479] | −0.063 [−0.100, −0.025] |
| 回顾性 | Po | 47 | −1.648 [−3.025, −0.464] | −0.227 [−0.652, +0.087] |
| 多中心 | Ne | 434 | −0.666 [−0.906, −0.434] | −0.008 [−0.059, +0.042] |
| 多中心 | Po | 7 | −4.147 [−8.274, −1.321] | −0.213 [−0.585, +0.168] |
| 前瞻 | Ne | 399 | −0.404 [−0.572, −0.235] | +0.018 [−0.033, +0.071] |
| 前瞻 | Po | 11 | +3.106 [−2.389, +12.783] | +0.028 [−0.258, +0.283] |

解读：多尺度相对 OBB 的改善在所有 Ne 队列都稳定且 CI 不含 0；相对固定 Skeleton 只在回顾性 Ne 有很小但显著的改善（−0.063°），在多中心/前瞻 Ne 与所有 Po 上都跨 0。这与 S2-2 原报告“改善很小、覆盖率略降”的结论一致，**不改变“多尺度不保留为下一阶段候选”的历史决策**。

---

### 7.6 补充：回顾性 621 例五折 OOF

开发集，非外部测试，只作参考。

| 类别 | n | 方法 | Card MAE | Card MedAE | Card P95 | Full MAE | Full MedAE | Full P95 | Full Acc<5° |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| Ne | 571 | OBB | 2.712 | 2.116 | 7.014 | 3.290 | 2.605 | 8.849 | 78.8% |
| Ne | 571 | Skeleton-mid | 2.322 | 1.814 | 5.623 | 2.710 | 2.126 | 7.267 | 86.2% |
| Ne | 570 | Multi-scale | 2.219 | 1.794 | 5.576 | 2.627 | 2.038 | 6.946 | 85.8% |
| Po | 50 | OBB | 7.379 | 3.817 | 21.293 | 7.619 | 5.035 | 23.278 | 50.0% |
| Po | 50 | Skeleton-mid | 6.125 | 2.989 | 20.730 | 6.506 | 3.360 | 19.611 | 60.0% |
| Po | 47 | Multi-scale | 4.536 | 2.666 | 13.200 | 5.561 | 3.611 | 17.362 | 68.1% |

Pred Reference Axis：Ne 2.569°（Med 1.908），Po 2.643°（Med 1.893）。

---

### 7.7 覆盖率与失败病例

多尺度在 1474 例中 **1468 例有输出**（回顾性 617/621，外部 851/853，99.6%）。4 个回顾性无输出病例与外部 2 个无输出病例：

| 队列 | 病例 | OBB Card 误差 | Skeleton Card 误差 |
|---|---|---:|---:|
| 多中心 Po | case_Multicenter_Po_01 | 26.96° | 14.83° |
| 前瞻 Ne | case_9b39afb001 | 1.74° | 25.47° |

（外部 2 例的 Card 误差按 `manual_card_axis` 计算；多中心 Po 该例 OBB/Skeleton 都差，前瞻 Ne 该例 Skeleton 差但 OBB 好，均非“删困难病例”。）

外部 2 例中 1 例 Skeleton 本身误差很大（25.47°），多尺度无输出并未“删除容易病例”。回顾性 4 例的 Skeleton Full 误差平均 16.94°，见 `reports/card_axis_multiscale_persistence_v1.md`。

---

### 7.8 结论

1. **三方法同数据、同折、同 GT**；差别只在 Card 几何提取方式，Ref 轴三方法共用，所以 Full Angle 差异完全由 Card 差异驱动。
2. **阴性病例**：多尺度 ≈ 固定 Skeleton > OBB > Medium/Low 医生，但仍不及 High 医生；多尺度相对 Skeleton 的增益在外部 Ne 基本为 0。
3. **阳性病例**：两个外部队列方向相反，样本量 8/11，不能下结论；多中心 8 例的 1.08° 不可外推。
4. **Ref 轴**：预测 Ref 轴误差 2.5–2.9°，是 Full Angle 误差的主要固定成本之一；Phase 12 未报告它，导致 Full Angle 看起来应 ≈ Card 误差，实际不是。
5. Phase 12 主表只报 Card Axis 是表格组装范围问题；本报告补齐 Ref 与 Full，并保留 Ne/Po 拆分。
