# HET-Merged 双线并行 Pilot v1
（Card 后处理 C-A ／ 早孕分割 ID1 辅助监督）

生成时间：2026-12-15。本轮只做离线后处理评价 + 单折训练 Pilot，未改动历史报告、GT、预测、Fold、checkpoint 与正式后处理实现。

---

## 0. 冻结基线

| 项 | 值 |
|---|---|
| 分割模型 | HET-Merged（中孕 encoder-only 迁移 + 早孕 7 类微调），五折 |
| 中孕 ckpt | `local/het_psm_merged/mid_pretraining/.../fold_all/checkpoint_final.pth`，SHA256 `6ef6e64089a8575a05625623a685c021709730b349e898e1d04a6e8ea01edeb6` |
| 早孕 fold0 ckpt | `local/het_psm_merged/early_finetune/.../fold_0/checkpoint_best.pth`，SHA256 `dfca8dcc9d72a51eac2373641bdb89e0ff95498c8eddfb317d0475fffddcb36f` |
| GT | `local/phase0/fixed_gt_v1.csv`；Mask `label_gold` |
| Fold | `local/phase0/fold_v2.csv`（621 回顾 / 442 多中心 / 411 前瞻） |
| Reference | M3-H2（`scripts/51_het_m3_multiscale_joint_eval.py` 的 `connected_select` + `line_angle`，冻结调用） |
| Card | Fixed Skeleton-mid（18.78 px 走廊 + skeletonize + 5 轮修剪 + 最大骨架 + BFS 最长路径 + 两端各裁 20% + TLS） |
| 评价 | `axial_abs_error` / `acute_angle_between_lines`（`src/cardiac_axis/angles.py`） |

本轮复算的冻结基线（与历史报告一致，差异 < 0.01°）：Internal 621 Card MAE 2.652；External 853 Card MAE 2.532。Fold 0（125 例）Card 2.520 / Ref 2.261 / Full 3.090，M3 仅在 1 例生效。

---

## 1. 研究线 A：C-A 曲率惩罚最小路径

### 1.1 数学审计

C-A 只替换 Fixed Skeleton-mid 的**路径选择**阶段，其余（走廊、骨架、修剪、中段 80% 裁剪、TLS）不变。

实现为「自由端点 + 曲率惩罚 Dijkstra」：状态 `(pixel, 8 方向 bin)`，边代价

```
cost = L + alpha * Lchar * (dtheta^2) / L
```

`Lchar` 取骨架像素数（自动尺度），`alpha=0.05`。端点取骨架 degree-1 端点（最多 8 个），在所有端点对之间求最小代价路径，再按**几何长度**取最长的一条，中段 80% 做 TLS。

### 1.2 骨架拓扑决定性发现

对全部 1474 例走廊骨架做拓扑统计：

| 端点数 | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| 病例数 | 2 | 48 | **1190** | 198 | 33 | 1 | 2 |

`ends>2` 共 234 例，`cycles>0` 共 444 例。即 **80.7% 的病例骨架是只有一个开口的树**，其两端之间的路径唯一。在这类病例上「自由端点 + 曲率惩罚」与原始 BFS 最长路径完全等价——曲率项没有可选路径，因此是**空操作**。

实测确认：`alpha=0` 与 `alpha=0.05` 在 1422 例共同有效病例上最大角度差 **0.0147°**（仅 1 例 >1e-6），全部 MAE 完全相同（3.043）。**曲率惩罚在本数据上没有产生任何作用**，C-A 的实际改动只是「端点自由化」。

### 1.3 结果（全部使用同一 M3 输出）

| 队列 | n | C0 MAE | C-A MAE | ΔMAE | 95% CI | 优于 | 劣于 | C-A 无输出 |
|---|---|---|---|---|---|---|---|---|
| Internal | 621 | 2.652 | 3.127 (n=600) | **+0.619** | [+0.182, +1.177] | 0 | 8 | 21 |
| External | 853 | 2.532 | 2.982 (n=822) | **+0.478** | [+0.133, +0.918] | 10 | 9 | 31 |
| 全部 | 1474 | 2.583 | 3.043 (n=1422) | +0.537 | [+0.251, +0.883] | 10 | 17 | 52 |

分队列：多中心 Δ+0.098（n=439），前瞻 Δ+0.912（n=383）。前瞻队列的恶化几乎全部来自 3 例路径翻转。

配对分布（Internal，n=600）：better>0.5° = 0，worse>0.5° = 8，其余 592 例在 ±0.5° 内。**没有任何一例被改善。**

### 1.4 失效机制（已定位）

C-A 恶化集中在**短骨架**病例。对 3 个基线段 <5° 却被推到 63–83° 的病例逐一诊断：

| 病例 | 骨架像素 | 端点数 | C0 | C-A |
|---|---|---|---|---|
| `CASE-c9d559c776` | 90 | 2 | 84.1° | 148.3° |
| `CASE-31f744cfe0` | 88 | 2 | 46.1° | 143.9° |
| `CASE-0726bacca1` | 76 | 3 | 130.4° | 28.2° |

机制：走廊骨架仅 76–90 px 时，degree-1 端点带出短小的钩状分支；自由端点选择允许路径走到钩状分支末端，中段 80% 落在弯钩上，TLS 主轴被旋转 60–100°。原 BFS 最长路径天然避开这类短钩（钩不是最长路径）。此外 C-A 还产生 52 例无法输出（骨架退化/端点缺失），基线为 0 例。

### 1.5 与预注册判据比对

路线报告 §S3 的判据是「12 例 C0>10° 中至少修复 2 例弯曲型，且其余 609 例中位绝对变化 <0.3°」。

- 修复弯曲型：**0/12**（3 例反而变成 NaN）
- 其余 609 例中位 |Δ| = 0.074°，P90 = 0.236° → 满足
- 但 External 也有 6 例 C0>10°，C-A 修复 **0 例**

即：稳定但无用，且在少数短骨架病例上新增严重失败。

### 1.6 决策：**NO-GO**

理由：(1) 曲率惩罚在 80.7% 的单树骨架上数学上是空操作，alpha=0 与 0.05 结果一致，方法没有引入任何新机制；(2) 端点自由化只带来覆盖损失（52 例无输出）与短骨架翻转；(3) 0 例改善。按任务规则，C-A 未通过 Pilot，**不保留正式脚本**（临时实现在 `/tmp`，已清理）。

---

## 2. 研究线 B：ID1 Soft Centroid Loss

### 2.1 训练流程审计（源码为准）

`experiments/HET_PSM/early_trainer.py`：早孕阶段为 `nnUNetTrainer_HETPSMEarly`，**只迁移中孕 encoder**，中孕 decoder（10 类）与 side head 全部丢弃，早孕 decoder 与 7 类分割头随机初始化，**早孕阶段不计算 Side Loss**。本轮审计用实际 checkpoint 复核（`local/het_id1_centroid_pilot/encoder_audit/encoder_transfer_fold_0.json`）：encoder 载入 256 条目 / 64 个唯一张量，decoder+seg 140 条目 0 条被改，早孕网络中 side head 条目数为 0。

因此「原始 HET-Merged 的 Side Loss 只在中孕预训练使用」这一前提成立，本轮只改早孕监督，不动中孕。

### 2.2 实现

`experiments/HET_ID1_CENTROID/trainer.py`：`nnUNetTrainer_HETID1Centroid(nnUNetTrainer_HETPSMEarly)`，唯一改动是训练损失

```
L = L_seg + lambda * L_centroid
L_centroid = || c_hat - c_gt ||_2 / sqrt(H^2 + W^2)
c_hat = sum p_1(x,y)*(x,y) / sum p_1(x,y)
```

约束全部满足：GT 质心来自 GT ID1 Mask（不使用角度、不使用 Reference GT）；只在全分辨率输出 `output[0]` 上计算；无像素距离阈值；坐标按 patch 对角线归一化（无量纲）；patch 内无 GT ID1 或预测 mass<1e-3 时该样本跳过；`torch.isfinite` 检查 + AMP scaler + 梯度裁剪 12 与基线一致。其余（优化器、LR 调度、增强、patch 768、batch 5、种子、折划分、300 epoch）完全继承基线。

`debug.json` 已核对：`batch_size 5`、`num_epochs 300`、`250 iters/epoch`、`initial_lr 0.01`、deep supervision 开、`centroid_lambda 1.0`，与基线一致。

### 2.3 lambda 校准（仅用训练 batch，不看验证集）

在真实训练 batch 上分别求 `L_seg` 与 `L_centroid` 对全部可训练参数的梯度范数，12 步结果：

`g_cen/g_seg` = 0.0407, 0.0397, 0.0478, 0.0492, 0.0563, 0.0526, 0.0571, 0.0690, 0.0931, 0.0931, 0.1307, 0.0789（中位 0.056）

取 **lambda = 1.0**，使质心项梯度约占分割梯度的 5.6%。该选择只依赖训练集梯度量级，未使用任何验证/外部数据。

### 2.4 Fold 0 Pilot 状态

- 脚本：`local/het_id1_centroid_pilot/run_fold0.sh`（独立 `nnUNet_results`，检测到已完成的 `checkpoint_final.pth` 会拒绝运行）
- 配置：GPU 0（启动前确认 0% 利用率，且不与其他实验共用），`nnUNet_compile=1` 与基线一致，DA worker=0（规避多进程 DataLoader 崩溃）
- 完成：2026-12-16 01:25 跑满 300 epoch（训练 63–69 s/epoch；中途两次被外部终止后从 `checkpoint_latest.pth` 用 `--c` 原样续跑，LR 曲线连续）。Mean Validation Dice 0.935733（基线 Fold 0：0.935759）
- Fold 0 新模型 checkpoint：`.../fold_0/checkpoint_final.pth`，SHA256 `41fbe199942b43a3fd6e123df6eaec4613d3565b7ddb184034c9cf83f4431c87`
- 验证推理已由 nnU-Net 自动执行，输出 `local/het_id1_centroid_pilot/results_nnunet/Dataset501_EarlyRetroCardiac/nnUNetTrainer_HETID1Centroid__nnUNetPlans__2d/fold_0/validation/`（125 例 PNG）
- 注意：nnU-Net 训练结束时自动验证使用的是 `checkpoint_final.pth`，与基线 `HETPSMEarly` 的处理方式一致（基线 `validation/` 亦来自 final）

### 2.5 Fold 0 同 UID 配对评价结果（125 例）

评价使用冻结 M3-H2 + 冻结 Fixed Skeleton-mid，同一 Fold 0 的 125 例。

**分割（new − base）**

| 指标 | 基线 | 新模型 | Δ | 95% CI |
|---|---|---|---|---|
| ID1 Dice | 0.9110 | 0.9104 | −0.0006 | [−0.0030, +0.0016] |
| ID6 Dice | 0.9638 | 0.9638 | 0.0000 | [−0.0005, +0.0005] |
| ID4 Dice | 0.9668 | 0.9679 | +0.0012 | [+0.0001, +0.0024] |
| ID5 Dice | 0.9596 | 0.9602 | +0.0006 | [−0.0018, +0.0029] |
| ID1 质心误差(px) | 5.596 | 5.591 | −0.005 | [−0.232, +0.225] |
| ID6 质心误差(px) | 3.635 | 3.646 | +0.011 | [−0.148, +0.162] |

**几何（M3 后，new − base）**

| 指标 | 基线 MAE | 新模型 MAE | ΔMAE | 95% CI | 优/劣(>0.5°) |
|---|---|---|---|---|---|
| Card | 2.520 | 2.401 | −0.119 | [−0.328, +0.067] | 25 / 23 |
| Reference | 2.285 | 2.438 | **+0.064** | [−0.057, +0.189] | 19 / 26 |
| Full | 3.139 | 3.126 | −0.135 | [−0.410, +0.101] | 36 / 28 |

Full P95 3.139→8.760 恶化（>20° 0.8%→0.0%，但尾部变宽）；新模型有 1 例基线无法输出而新模型输出 18.2° 失败。ID1 质心损失没有改善质心误差，Reference MAE 反而略升。

### 2.6 决策：**NO-GO**

λ=1.0 的 ID1 soft-centroid 辅助监督在 Fold 0 上：ID1 Dice 与质心误差均无改善（CI 跨 0），Reference MAE +0.064、Full P95 明显变差，仅 Card 有 −0.119 的弱信号（CI 跨 0，且 Card 不依赖 ID1）。按任务规则「定位没有改善 → NO-GO」，不进入五折。

> **注意（工程备注）**：`local/nnunet_preprocessed/Dataset501_EarlyRetroCardiac/nnUNetPlans_2d/*_seg.b2nd` 中存在 `-1` 标签（nnU-Net `SpatialTransform(padding_value_seg=-1)` 的填充值）。真实训练管线不受影响（dice/CE 均忽略），但任何手工加载该预处理数据做损失计算的脚本必须先排除 `-1`。

---

## 3. 决策

| 研究线 | 决策 | 依据 |
|---|---|---|
| A. Card 后处理 C-A | **NO-GO** | 曲率项在 80.7% 单树骨架上为空操作（alpha 0 vs 0.05 差 <0.015°）；0 例改善；新增 52 例无输出；短骨架翻转 5 例（最大 0.80°→63.4°）；Internal ΔMAE +0.62 [0.18, 1.18] |
| B. ID1 辅助监督 | **NO-GO** | Fold 0 配对 125 例：ID1 Dice −0.0006 [−0.003,+0.002]、ID1 质心误差 −0.005px [−0.23,+0.23]（均无改善）；Reference MAE +0.064；Full P95 7.39→8.76 |

两条研究线本轮**未做任何组合实验**：C-A 已终止，B 只有单折 Pilot。

---

## 4. 新增文件

| 文件 | 用途 |
|---|---|
| `reports/het_merged_dual_track_pilot_v1.md` | 本报告 |
| `experiments/HET_ID1_CENTROID/trainer.py` | ID1 soft-centroid 辅助监督 Trainer（唯一实质性新 Trainer） |
| `experiments/HET_ID1_CENTROID/__init__.py` | 包标记 |
| `local/het_id1_centroid_pilot/run_fold0.sh` | Fold 0 复现脚本（独立结果目录，不覆盖历史 checkpoint） |
| `local/het_id1_centroid_pilot/{logs,results_nnunet,encoder_audit}/` | 训练日志、独立 checkpoint、encoder 迁移审计 |

C-A 未通过，按任务规则不保留脚本；临时实现与中间 CSV 全部在 `/tmp`，已清理。历史报告、GT、预测、Fold、原始 checkpoint 均未修改。
