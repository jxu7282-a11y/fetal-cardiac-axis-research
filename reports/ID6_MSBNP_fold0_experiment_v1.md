# ID6-MSBNP Fold 0 正式实验 v1

**日期：** 2026-12-24 → 2026-12-25
**性质：** 单臂 Fold 0 正式训练（50 Epoch）已完成；未训练其他折、未启动五折、未做 TTA 评价。
**配置依据：** `reports/ID6_MSBNP_fold0_config_freeze_v1.md`（未改动任何冻结参数）。
**代码：** `experiments/HET_ID6_MSBNP/{network.py,trainer.py,launch_fold0.sh}`。
**未修改：** 共享 nnU-Net 代码、GT、Fold、Manifest、原始 B2 checkpoint。

---

## 1. 初始化与结构核验

| 项目 | 值 |
|---|---|
| 初始化 checkpoint | `local/het_psm_merged/early_finetune/results_nnunet/Dataset501_EarlyRetroCardiac/nnUNetTrainer_HETPSMEarly__nnUNetPlans__2d/fold_0/checkpoint_best.pth` |
| 初始化 SHA256 | `dfca8dcc9d72a51eac2373641bdb89e0ff95498c8eddfb317d0475fffddcb36f` |
| 权重张量数 | 396 |
| Student/Teacher 初始等价 | `max_abs_diff = 0.0`（768×768 真实输入，7 尺度 DS + 全分辨率 7 类） |
| 可训练参数 | 28,368（`decoder.stages[6]` 55,680 中卷积 + 16 维投影；实测梯度覆盖） |
| 冻结参数 | 46,307,409（Encoder、`decoder.stages[0..5]`、全部 `seg_layers`、Teacher） |
| 原型 | 9×16，seed 42 确定性初始化；ID0 三子原型 Gram–Schmidt 后初始余弦 ≈ 1e-7 |

---

## 2. 训练配置（实际生效）

- Fold 0：496 train / 125 val（沿用 `splits_final.json`，未重划分）。
- SGD lr=1e-2、momentum=0.99、nesterov、wd=3e-5；PolyLR；梯度裁剪 12。
- Batch 5、patch 768×768、50 epoch、seed 42、batch_seed 1042、`oversample_foreground_percent=0.33`。
- `L_total = L_seg_DS + 1.0·L_proto + 0.1·L_bal + 0.5·L_kd_ID1_5`；`τ_proto=τ_assign=0.1`；`T=2`；原型 EMA 0.99；每 batch 负样本上限 4096；ID0:ID1–ID5 = 60%:40%。
- 只更新 `decoder.stages[-1]` + 投影头；原型走 EMA，不入 optimizer；Teacher 全程 `no_grad()`、`eval()`。

---

## 3. 运行记录

| 项目 | 值 |
|---|---|
| GPU | NVIDIA H20-3e，`CUDA_VISIBLE_DEVICES=4` |
| Launcher PID | 3756238（`setsid` 脱离终端） |
| 训练 PID | 4005368 |
| 输出目录 | `local/id6_msnbp_fold0/results/Dataset501_EarlyRetroCardiac/nnUNetTrainer_ID6MSBNP__nnUNetPlans__2d/fold_0/` |
| 主日志 | `local/id6_msnbp_fold0/fold0_train.log`（另含 nnU-Net 自带 `training_log_2026_12_24_22_12_15.txt`） |
| 每 epoch 耗时 | 149.5–171.4 s（均值约 153 s） |
| 总耗时 | 约 2 h 07 min（22:12:19 → 00:19:20） |

**说明：** 首次 14:14 启动在 Codex 会话回收时被中断（已跑满 50 epoch 并完成验证，Dice 0.93465）。为拿到完整、未被会话影响的结果，22:12 用 `setsid` 完整重跑一次，本报告以该次为准；两次结果接近（0.93465 vs 0.93491）。

---

## 4. 训练与验证结果

- **最佳 epoch：48**（0-based，即第 49 个 epoch）；最佳 EMA pseudo Dice **0.9327**；`checkpoint_best.pth` 保存于该 epoch。
- 最终 epoch 49：train_loss 0.8905、val_loss −0.8255。
- **Fold 0 验证（125 例，125/125 有效）：Mean Dice 0.93491，mean IoU 0.88641。**

| 类别 | Dice | IoU | FP | FN |
|---|---:|---:|---:|---:|
| ID1 | 0.91304 | 0.84883 | 736.32 | 923.74 |
| ID2 | 0.88893 | 0.81663 | 686.72 | 606.77 |
| ID3 | 0.92250 | 0.86327 | 511.81 | 528.03 |
| ID4 | 0.96471 | 0.93533 | 169.60 | 116.54 |
| ID5 | 0.95706 | 0.92462 | 205.12 | 150.18 |
| ID6 | 0.96322 | 0.92981 | 3931.77 | 3728.12 |

（`summary.json` 中 `foreground_mean` 为 6 类前景平均。）

---

## 5. 辅助损失与 NO-GO 监测

- `L_proto` 从 5.49（epoch 0）降至 2.97（epoch 49）；`L_kd` 从 0.113 降至 0.032。
- 原型跳过：50 epoch 共 4,769 次 `no_negative`（每 epoch 约 95.4 次 / 250 迭代，即约 38% 的 batch 无合格困难负样本），符合 Preflight 对 Fold 0 候选稀疏的预判；跳过路径正常，未报错。
- `L_bal`（9 原型非对角正余弦均值）从 0.110 升至 0.561。**低于 0.95 坍缩阈值，未触发 NO-GO**；但呈持续上升趋势，需在评价轮复核原型区分度。
- 训练期未出现 NaN/Inf，梯度裁剪未异常触发。

---

## 6. Checkpoint

| 文件 | 大小 | SHA256 |
|---|---:|---|
| `checkpoint_best.pth` | 185,607,477 B | `3222b22f3af7fb13e250ea0dcdbac2c42feb93f7e3bd01e93b92c4cf8474e13b` |
| `checkpoint_final.pth` | 185,608,284 B | `94293b7657e6a363c02078df08726c2e90461df51143cebc4701747d0fae0607` |

未生成 `checkpoint_latest.pth`（50 epoch 恰为保存周期末，nnU-Net 在收尾时删除）。

---

## 7. 结论与下一步

- 训练成功完成，配置与冻结报告逐项一致，无偏离。
- 本轮**未**做 TTA 评价；Internal 125 / Multicenter 442 / Prospective 411 的 Original B2、Plain Adapter、MSBNP 三臂统一评价留待下一轮。
- 评价重点：远端 FP、ID6 Recall/Precision/Dice、ID1–ID5 Dice、Reference B0 MAE；按预注册 GO/NO-GO 判定。
- 本轮未启动五折、未做超参搜索、未执行 Git 操作。
