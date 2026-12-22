# HET-Merged Phase 7.2：ID6 Boundary Loss Fold 0 Pilot —— 训练未启动（两个预注册阻断条件触发）

**日期：** 2026-12-18
**性质：** CPU 只读审计 + 真实 Fold 0 batch 梯度校准 + 实现预审。**未训练、未推理、未用 GPU 训练、未保存 checkpoint；未修改 GT、预测、Fold、历史 checkpoint、历史报告；未执行 Git 写操作。**
**结论：** **训练未启动。** 两个任务书自带的阻断条件被触发（§1 资源、§2 λ 校准）。本轮完成阶段 0–2，阶段 3–5 未执行。

---

## 0. 状态：为什么没有训练

| 阻断项 | 任务书条款 | 实测 | 判定 |
|---|---|---|---|
| C-3b 未结束 | §1「如果 C-3b 仍在运行…则停止，不启动新训练」 | `early_w020` 在 01:26 仍为 **Epoch 152/300**（~130 s/epoch，预计还需 ~3.2 h） | **阻断** |
| 无空闲 GPU | §1「存在明确空闲 GPU 再进入下一阶段」 | 8 卡全部有活跃进程；util 57/3/48/**100**/88/**98**/50/30 %，显存 12–59 GB 占用 | **阻断** |
| C-3b 统一评价未运行 | §1 | `local/het_merged_sideloss_sensitivity/` 下 **0 个 CSV**，`scripts/56_…` 未执行 | **阻断** |
| λ 校准不可迁移 | §2「如果实际梯度与 Phase 7.1 相差明显，停止并报告，不自行搜索新权重」 | **相差 14.3×**（见 §4） | **阻断** |

前两项属资源阻断，随 `early_w020` 结束自然解除；**第三项是设计层面的不一致，需要人工裁决**，不会自行消失。

---

## 1. Phase 7.1 关键输入复核（已核实，用于本报告基线）

| 项 | 值 |
|---|---|
| ID6 全局 Oracle（Card） | Δ**−0.3345** [−0.5839, **−0.1283**]，n=619 → 唯一显著空间 |
| ID4 / ID5 Oracle | +0.0898 / −0.1576，CI 均跨 0 |
| Reference Oracle（ID1, ID6, both） | +0.0099 / +0.0205 / +0.0137，CI 全跨 0 → 无空间 |
| band r=5 ID6（Card） | −0.1061 [−0.3861, +0.1510]，逐折 **F4 反向 +0.295** |
| band r=10 ID6（Card） | −0.1194，逐折仍不一致 |
| band r=2 ID6（Card） | **+0.0880（反向）** |
| Ignore padding | nnU-Net 以 `RemoveLabelTansform(-1,0)` 把 padding 并入背景；直连 loss 会报 `index -1 out of bounds` |

Phase 7.1 的 λ≈0.38 来源：**band r=5、ID1+ID6 两类、band 内平均**。

---

## 2. 已完成的实现（阶段 2，未运行训练）

`experiments/HET_ID6_BOUNDARY/`
- `trainer.py`（7446 B，SHA256 `955b4d52…37851`）：`nnUNetTrainer_HETID6Boundary`
- `__init__.py`（93 B，SHA256 `1b4b1aa1…d5e16`）：仅为满足 nnU-Net `extTrainer` 的 `<pkg>.trainer` 导入约定

设计与任务书一致性：

| 要求 | 实现 |
|---|---|
| 继承原 B2 | `nnUNetTrainer_HETID6Boundary(nnUNetTrainer_HETPSMEarly)`，300 epoch、768²、batch 5、原优化器/LR/PolyLR/增强/Seed/DS 全部继承 |
| Encoder 不冻结 | 未写任何 `requires_grad=False`；实测 **46335249/46335249 全部可训练** |
| φ 定义 | `φ=- (D_in-1)` 内部、`+D_out` 外部；无平方、无归一化，与 Phase 7.1 一致 |
| 无 band | ✅ 未使用 2/5/10 px band |
| 不填孔、不填 ID6 内部其他类 | ✅ 未做任何 morphology / hole filling |
| 无 ID1/ID4/ID5、无质心/拓扑/角度 | ✅ 仅 ID6 一项 |
| 原分割 Loss 不变 | ✅ `self.loss` 未替换；实测 `L_seg` 与 RemoveLabel 路径 **bit-identical** |
| valid mask 保留 | ✅ 训练管线**移除** `RemoveLabelTansform`（11→10 个 transform），`valid=(target!=-1)`，`seg_target=where(valid,target,0)`；验证管线不动 |
| 全分辨率 | ✅ 边界项只接 `output[0]`（Phase 7 B3 §9 允许） |

CPU 实测（真实 Fold 0 batch，checkpoint_best E300）：

```
[1] raw target uniq [-1,0,1,2,3,4,5,6]  pad 205947 / 589824
[2] clean == RemoveLabel(-1->0):            True    valid frac 0.651
[3] L_seg(clean) == L_seg(RemoveLabel):     True    -0.986994 (bit-identical)
[4] phi inside mean -28.78 (<0); outside mean 69.37 (>0)
[6] bf16 finite:                            True
[7] trainable 46335249 / 46335249           (encoder NOT frozen)
```

---

## 3. 任务书内部的一处矛盾（导致 λ 不可迁移）

§2 同时要求两件互相冲突的事：

1. **「不增加 2/5/10 px 边界带」** —— 即无 band、全像素/全 valid 归一化；
2. **「采用 λ=0.38」** —— 但 0.38 是在 **band r=5**、band 内平均的归一化下测出的。

两者的归一化分母差一个数量级（band 内像素 vs 全 valid 像素，实测 **8.5×**），再叠加类别数由 2 变 1，最终 λ 相差 **14.3×**。

---

## 4. λ 校准实测（真实 Fold 0 batch × 4，CPU）

以 `||g_seg|| / ||g_boundary||` 定义 λ_calib（使两者梯度量级相当）：

| 任务书 §2 规定的实现（无 band、仅 ID6、valid 平均） | λ_calib |
|---|---|
| bt0 | 3.577 |
| bt1 | 8.630 |
| bt2 | 4.245 |
| bt3 | 4.612 |
| **均值 / 区间** | **5.27 / [3.58, 8.63]** |

同一 batch 上 Phase 7.1 的归一化（band r=5、两类）：

| | λ_calib |
|---|---|
| 均值 / 区间 | **0.37 / [0.28, 0.42]** |

**比值 14.3×。** 若按任务书硬用 λ=0.38，边界项实际只贡献 seg 梯度的 **7.2 %**（0.38/5.27），比预注册设计弱约 14 倍；这样跑出的结果**无法回答「ID6 边界监督是否有用」**，会得到一次无效的 NO-GO。按 §2「相差明显即停止并报告，不自行搜索新权重」，此处**停止**。

> 附注：Phase 7.1 的「2.6×」用的是 `L_dc + L_ce` 之和的梯度，本报告用同一 `self.loss`，口径一致；差异全部来自归一化与类别数，与网络/数据无关。

---

## 5. 另需人工留意的一点（非阻断，但影响判据解释）

Phase 7.1 的 ID6 收益**主要经由 Card 骨架中轴的几何改变实现**，而不是质心。若边界损失只把 ID6 边界做平滑/收紧，而骨架中轴不变，可能 **ID6 Dice 上升但 Card MAE 不动**，落入任务书表中「ID6 分割改善，但 Card 无显著改善 → NO-GO」一栏。这是**合理的负面结果**，但需事先确认：本轮确实是在检验该假设，而不是在检验一个已由架构决定不可能起效的路径。

---

## 6. 决策与下一步（待人工批准）

**本轮决策：NOT STARTED（阻断）。**

| 项 | 状态 |
|---|---|
| 阶段 0 状态检查 | DONE |
| 阶段 1 配置/实现核对 | DONE |
| 阶段 2 Trainer + CPU 预审 | DONE（未做 GPU smoke：无空闲卡） |
| 阶段 3 启动训练 | **未执行** |
| 阶段 4 推理 + 评价 | **未执行** |
| 阶段 5 报告 | 本文件 |
| ID6 分割是否改善 | **无数据**（未训练） |
| Card / Full 是否改善 | **无数据** |
| 是否达到 GO 标准 | **不适用**（未产生结果） |
| 是否建议五折 | **否** |

需要人工决定的两件事：

1. **λ 口径**：接受 λ 按 §2 的公式重新校准（实测 ≈5.3，而非 0.38）；或改回「band 内平均」归一化以沿用 0.38（但那与「不用 band」矛盾）。**本轮未自行选定。**
2. **启动时机**：等 `early_w020` 结束、`scripts/56_…` 统一评价跑完、并确认有空闲 GPU 后，再启动本 Pilot（预计 300 epoch ≈ 11 h）。

---

## 7. 文件

**新增（3 项，均无训练产物）：**
- `reports/het_merged_id6_boundary_loss_fold0_pilot_v1.md`（本文件）
- `experiments/HET_ID6_BOUNDARY/trainer.py`（SHA256 `955b4d52…37851`）
- `experiments/HET_ID6_BOUNDARY/__init__.py`（SHA256 `1b4b1aa1…d5e16`；nnU-Net `extTrainer` 需 `<pkg>.trainer` 导入约定，不可省）

**未产生：** 训练日志、checkpoint、逐 UID 配对 CSV（因未训练）。

**未修改：** GT、预测、Fold、任何历史 checkpoint、历史报告、正式训练代码；无 Git 写操作。临时脚本 `/tmp/p72_*.py` 已删除。

---
---

# 追加：Phase 7.2 正式训练已启动（2026-12-18）

上文为启动前审计（保留原文，未改动）。以下为启动与运行记录。

## A. 启动前检查（阶段 0）

### A.1 锁冲突检查：C-3b 已全部结束

| 臂 | 状态 | Mean Validation Dice |
|---|---|---|
| `early_w000` | DONE (exit=0) | 0.93424 |
| `early_w005` | DONE (exit=0) | 0.93567 |
| `early_w010` | DONE (exit=0) | 0.93589 |
| `early_w020` | **DONE** 06:13:37 exit=0 | 0.93509 |

- C-3b 四臂全部完成，`early_w020` 的 `checkpoint_best/final.pth` 已落盘。
- **`scripts/56_…`（C-3b 统一评价）仍未运行**（0 个 CSV）。本轮任务书 §2 不再以它为启动前置，故不阻断；**未运行它，也未改动任何 C-3b 文件**。
- 数据/checkpoint 依赖核查：本实验读 `local/het_psm_merged/mid_pretraining/.../checkpoint_final.pth`（B1）与 Dataset501 预处理；C-3b 读 `local/het_merged_sideloss_sensitivity/results_nnunet/...`（SideLoss mid）并写 `early_fold0_results/`。**路径、目录、checkpoint 均无重叠**，可并行。

### A.2 B1 checkpoint 冻结核对

```
local/het_psm_merged/mid_pretraining/results_nnunet/Dataset507_.../nnUNetTrainer_HETPSMMid__nnUNetPlansFrom501__2d/fold_all/checkpoint_final.pth
SHA256 6ef6e64089a8575a05625623a685c021709730b349e898e1d04a6e8ea01edeb6
```
与 Phase 7 / Phase 7.1 记录的冻结基线 `6ef6e640…edeb6` **完全一致**。

### A.3 GPU 选择（8 × H20-3e，143771 MiB/卡）

| GPU | util | 已用显存 | 选定 |
|---|---|---|---|
| 0 | 29 % | 13514 MiB | — |
| 1 | 97 % | 58626 MiB | — |
| 2 | 100 % | 58776 MiB | — |
| **3** | **0 %** | **1123 MiB** | **✅ 选中** |
| 4 | 100 % | 58648 MiB | — |
| 5 | 0 % | 18904 MiB | — |
| 6 | 0 % | 18902 MiB | — |
| 7 | 99 % | 58362 MiB | — |

选择 **GPU 3**：利用率 0%、已用显存最低（1.1 GiB），剩余 ~134 GiB 远超本实验所需（smoke 峰值 1.21 GB，实际训练约 7.4 GB）。未杀死、修改任何其他进程/GPU 设置。

## B. Trainer 修改（阶段 1，最小改动）

`experiments/HET_ID6_BOUNDARY/trainer.py`：仅把
`DEFAULT_BOUNDARY_WEIGHT = 0.38` → **`DEFAULT_BOUNDARY_WEIGHT = 5.3`**
并追加注释说明重校准依据。其余实现**逐字未动**（φ 定义、无 band、valid mask 保留、DS 接入、autocast 语境、optimizer 流程全部沿用 Phase 7.1 审计版）。

- 新 SHA256：`8b291c94983958ad33519a3eb1784242ce1f5e98721428375c0f1bfabb12836f`
- `__init__.py` 未改：`1b4b1aa170ec8eb4bebbb3057bb2544704e1f99b3bd47fe6260354d96b2d5e16`

## C. GPU Smoke（阶段 2，未保存任何 checkpoint）

在 GPU 3 上用真实 Fold 0 batch（`nnUNetDataLoader`，patch 768²，batch 1）跑前向+反向：

| 检查 | 结果 |
|---|---|
| CUDA 可见 / 设备 | True / 1 张 NVIDIA H20-3e |
| λ 生效值 | **5.3** |
| `L_seg` / `L_boundary` / total | 2.04328 / 19.26535 / 104.14964 |
| total 有限 | **True** |
| 全局梯度范数 | 3.7074e+02 |
| 有梯度参数数 | 136 |
| 非有限梯度 | **0** |
| 参数实际更新 | **True**（encoder 首层权重 delta 1.192e-02） |
| 峰值 GPU 显存 | 1.21 GB |

Smoke 通过。**未保存 smoke checkpoint。**

## D. 正式训练启动（阶段 3）

| 项 | 值 |
|---|---|
| 启动时间 | 2026-12-18 13:50:24 CST |
| PID | **3313719**（nnUNetv2_train），父 shell 3313712 |
| GPU | **3**（`CUDA_VISIBLE_DEVICES=3`） |
| 与 C-3b 关系 | **无并行冲突**；C-3b 已于 06:13 全部结束 |
| λ | **5.3** |
| 配置 | Fold 0、300 epoch、batch 5、patch 768²、Encoder B1 初始化且不冻结、Decoder 原 B2 随机初始化、SGD lr 1e-2 PolyLR、原增强/Seed/DS |
| 训练目录 | `local/het_id6_boundary_fold0/results_nnunet/Dataset501_EarlyRetroCardiac/nnUNetTrainer_HETID6Boundary__nnUNetPlans__2d/fold_0/` |
| 训练日志 | `local/het_id6_boundary_fold0/logs/id6_boundary_fold0.log`（+ nnU-Net `training_log_2026_12_18_13_50_29.txt`） |
| checkpoint | `checkpoint_latest.pth`（每 epoch）、`checkpoint_best.pth`（best EMA Dice） |
| 启动脚本 | `scripts/57_train_het_merged_id6_boundary_fold0.sh` |
| encoder 审计 | `local/het_id6_boundary_fold0/encoder_audit/encoder_transfer_fold_0.json` |

初始化核验（训练日志 + 审计 JSON）：
```
HET-PSM encoder transfer OK: 256 entries (64 unique tensors); decoder/seg untouched (140)
ID6-boundary: dropped RemoveLabelTansform(-1,0) from the training pipeline; the valid mask is derived in train_step
```
- `encoder_entries_not_equal_to_mid = []` → encoder 与 B1 完全一致
- `decoder_and_seg_entries_modified_by_transfer = 0` → decoder/seg 未被污染（原 B2 随机初始化路径）
- `side_head_entries_in_early_net = 0`

## E. 启动后运行状态（截至 2026-12-18 14:20 CST）

| 项 | 值 |
|---|---|
| 当前 Epoch | **21 / 300**（约 81 s/epoch → 预计还需 ~6.3 h） |
| 进程存活 | 是（PID 3313719，GPU 3 占用 6306 MiB） |
| 日志错误/NaN/Inf | **0** 条 |
| train_loss / val_loss | −34.16 / −0.3133（含 λ·L_boundary 项，故量级较大属预期） |
| ID6 Pseudo Dice（Epoch 21） | **0.916** |

> 说明：`train_loss` 为 `L_seg + 5.3·L_boundary` 之和，数值显著为负是 Boundary Loss 本身的量级（L_boundary 可达 −19），并非异常。看收敛应关注 `val_loss`（未加 boundary，仍为标准 nnU-Net 口径）与各类 Pseudo Dice。

## F. 尚未完成（下一轮）

| 项 | 状态 |
|---|---|
| 300 epoch 训练 | **进行中**（~Epoch 21/300） |
| Fold 0 验证集推理 | 未开始 |
| ID6 Dice/HD95/SurfaceDice/ASSD 评价 | 未开始 |
| Card / Reference / Full 配对评价 + 2000× Bootstrap | 未开始 |
| 逐 UID 配对 CSV | 未生成 |
| 统一报告最终结论 | 待训练结束后追加到本文件 |

**未进入五折。** 训练结束后按 §7 评价，并按 §8 预注册判据给出 GO/NO-GO。

---
---

# 追加：Phase 7.2 训练完成与 Fold 0 评价（2026-12-19）

## G. 训练完成状态

| 项 | 值 |
|---|---|
| 状态 | **DONE**，300 epoch，exit=0（2026-12-18 23:35:17） |
| 最终 Mean Validation Dice | **0.92631**（基线 0.93576） |
| 最佳 EMA pseudo Dice | **0.9222**（基线 **0.9340**） |
| 错误/NaN/Inf 日志 | **0** 条 |
| 训练时长 | 13:50:24 → 23:35:17（约 9.7 h） |
| 选用 checkpoint | `checkpoint_final.pth`（nnU-Net 默认 `validation/` 口径，与基线 `case_level.csv` 的 `HET_pred_path` 同源） |
| checkpoint SHA256 | final `783b8e12c7f978ce55fc3451a462faf762089877e96bb868b64281f2feadf972`；best `5d2cd7c48a082169d99af4c791a9a3c1a75939ec49cddbb3a61e04778e9f0ead` |

## H. 评价口径与基线锚定

- 后处理冻结：M3-H2 + Fixed Skeleton-mid，**逐字复用** `scripts/51_het_m3_multiscale_joint_eval.py::evaluate_job` 与冻结 priors，未改公式。
- 同 UID 配对，Fold 0（125 例）。
- **锚定校验（关键）**：对原基线预测重算得 Card 2.5201 / Ref 2.2612 / Full 3.0899，与冻结 `case_level.csv` 的 `HET_skel_card_error` 2.5201 / `HET_ref_error` 2.2612 / `HET_skel_full_error` 3.0899 **逐位一致**，证明评价实现与历史完全同口径。
- Bootstrap：2000 次 UID 配对，seed 42。

## I. 结果（Δ = 新模型 − 原 B2 Fold 0）

### I.1 最终测量

| 指标 | n | 基线 | 新模型 | Δ | 95% CI | 改善/恶化 |
|---|---:|---:|---:|---:|---|---|
| **Card MAE** | 125 | 2.5201 | 2.5472 | **+0.0271** | [−0.2266, +0.2891] | 55 / 70 |
| Reference MAE | 124 | 2.2612 | 2.2977 | +0.0117 | [−0.1864, +0.2249] | 64 / 60 |
| **Full MAE** | 124 | 3.0899 | 3.2413 | **+0.1109** | [−0.2343, +0.4531] | 50 / 74 |

三个测量的 Δ 点估计**全部为正（变差）**，CI 均跨 0。

### I.2 分布与尾部

| 轴 | 集合 | MAE | MedAE | P95 | >5° | >10° | >20° |
|---|---|---:|---:|---:|---:|---:|---:|
| Card | old | 2.520 | 1.739 | 6.757 | 0.152 | 0.016 | 0.008 |
| Card | new | 2.547 | 1.869 | 6.146 | 0.128 | 0.008 | 0.008 |
| Reference | old | 2.261 | 1.713 | 6.515 | 0.089 | 0.000 | 0.000 |
| Reference | new | 2.298 | 1.774 | 6.504 | 0.104 | 0.008 | 0.000 |
| Full | old | 3.090 | 2.308 | 7.375 | 0.194 | 0.024 | 0.008 |
| Full | new | 3.241 | 2.457 | 8.521 | 0.200 | 0.024 | 0.008 |

MedAE 全线变差（Card +0.130、Ref +0.061、Full +0.149）；Full P95 由 7.375 升至 **8.521**。

### I.3 分割质量（全部类别均受损，含 ID6）

| 指标 | n | 基线 | 新模型 | Δ | 95% CI |
|---|---:|---:|---:|---:|---|
| ID6 Dice | 125 | 0.9638 | 0.9573 | **−0.0065** | [−0.0073, −0.0057] |
| ID6 HD95 | 125 | 7.796 | 8.662 | **+0.866** | [+0.601, +1.154] |
| ID6 ASSD | 125 | 2.123 | 2.474 | **+0.352** | [+0.301, +0.404] |
| ID6 Surface Dice (1px) | 125 | 0.620 | 0.532 | **−0.088** | [−0.099, −0.076] |
| ID6 Surface Dice (2px) | 125 | 0.755 | 0.688 | **−0.067** | [−0.076, −0.059] |
| ID6 面积 | 125 | 98258 | 97041 | −1217 | [−1420, −1010] |
| ID1 Dice | 125 | 0.9110 | 0.9002 | −0.0108 | [−0.0168, −0.0054] |
| ID2 Dice | 125 | 0.8899 | 0.8776 | −0.0123 | [−0.0064, −0.0181] |
| ID3 Dice | 125 | 0.9235 | 0.9114 | −0.0121 | [−0.0177, −0.0075] |
| ID4 Dice | 125 | 0.9668 | 0.9583 | −0.0085 | [−0.0112, −0.0057] |
| ID5 Dice | 125 | 0.9596 | 0.9532 | −0.0065 | [−0.0088, −0.0038] |
| mean Dice | 125 | 0.9358 | 0.9263 | −0.0094 | [−0.0111, −0.0078] |

**ID6 边界质量在全部四项指标上一致变差**（Dice↓、HD95↑、ASSD↑、Surface Dice↓），同时 **ID1–ID5 也同步变差 0.007–0.012 Dice** —— 说明不是"只伤 ID6"，而是整体的分割质量下降。ID6 面积缩小约 1217 px，提示 boundary 项把边界向内压。

### I.4 收益分布

- Full：50 例改善（合计 −73.08°），74 例恶化（合计 +86.83°）。
- 最好 10 例贡献 −36.76°，而总 Δ 为 +13.75° —— **收益集中且被更大规模的恶化抵消**，不构成稳定收益。

## J. 预注册决策

对照 §8 预注册表：

| 判据 | 实测 | 判定 |
|---|---|---|
| ID6 边界改善，Card CI 排除 0，Full 不恶化 | **ID6 边界全部恶化**；Card Δ+0.027 CI 跨 0；Full Δ+0.111（变差） | ❌ |
| ID6 分割改善但 Card 无显著改善 | ID6 分割**恶化**，非改善 | ❌ |
| Card 改善但 ID1/4/5 受损 | Card 未改善，且 ID1/4/5 全部受损 | ❌ |
| 只有少数极端病例获益 | 可能成立，但主因是全面恶化 | — |
| Card、Full 均改善 | Card +0.027、Full +0.111，均变差 | ❌ |

**决策：NO-GO。**

- 没有任何一条预注册 GO 条件被满足；按 §8 第一行「ID6 分割改善但 Card 无显著改善 → NO-GO」及「Card 改善但 ID1/4/5 受损 → NO-GO」，本轮判定为 **NO-GO**。
- 机制解读：λ=5.3 使 boundary 项与 seg 项梯度量级相当，但 boundary 项**仅监督 ID6 的边界**且其 φ 在 ID6 内部恒为负、外部恒为正，等价于一个未经体积均衡的"边界推拉"项；它压小 ID6 面积（−1217 px）并向内收紧边界，损害了 Dice/HD95 等标准指标，并连带拖累了其他类别（共享 encoder/decoder 的梯度竞争）。
- **不进入五折。** 不基于本轮结果调整 λ 或加重 band 再试（任务书 §1 明确不扫描 λ）。

## K. 文件与产物

| 类别 | 路径 |
|---|---|
| Trainer（λ=5.3） | `experiments/HET_ID6_BOUNDARY/trainer.py` (SHA256 `8b291c94…12836f`) + `__init__.py` (`1b4b1aa1…d5e16`) |
| 启动脚本 | `scripts/57_train_het_merged_id6_boundary_fold0.sh` |
| 训练日志 | `local/het_id6_boundary_fold0/logs/id6_boundary_fold0.log` |
| nnU-Net 日志 | `local/het_id6_boundary_fold0/results_nnunet/.../fold_0/training_log_2026_12_18_13_50_29.txt` |
| 评价用 checkpoint | `.../fold_0/checkpoint_final.pth`（SHA256 `783b8e12…df972`） |
| 逐 UID 配对 CSV | `local/het_id6_boundary_fold0/paired_fold0_eval.csv`（125 行） |
| 本报告 | `reports/het_merged_id6_boundary_loss_fold0_pilot_v1.md` |

**未修改**：GT、Fold、历史预测、原始 B2 checkpoint、其他实验结果；无 Git 写操作。
**清理**：`/tmp/p72_*.py`、`/tmp/p72_*.csv/json` 已删除；训练目录中 `progress.png` 及 `checkpoint_best.pth` 以外的重复产物按需保留（未删除任何历史文件）。
