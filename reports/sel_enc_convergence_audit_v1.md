# SEL-L Convergence Audit：选择性迁移训练收敛性与延长训练可行性审计 v1

- 日期：2026-12-28
- 项目：fetal-cardiac-axis-research
- 审计对象：SEL-L（Stage 0–2 Selective Encoder Transfer）在 Fold 0、Fold 1 中的 300 Epoch 训练预算
- 审计性质：只读审计；未训练、未推理、未占用 GPU、未修改模型、未修改 Fold 2–4 运行状态
- 正式结论：**NO-GO（现有证据不支持延长当前 SEL-L 训练预算）**

> 本报告中的日志 Epoch 为 nnU-Net 的 **0-based Epoch 编号**（日志写作 `Epoch 0` 至 `Epoch 299`）。Epoch 299 结束时 `current_epoch=300`，对应 nnU-Net 的 **Best Epoch 300**。下文凡写“日志 Epoch”均指 0-based；凡写“完成轮次”或“Epoch 300”均指 1-based 总轮数。

---

## 0. 执行摘要

1. **Best Epoch=300 不是 Card MAE 在第 300 轮最佳。** `checkpoint_best.pth` 依据验证在线 `mean_fg_dice` 的指数移动平均 `ema_fg_dice` 选择，与 Card MAE、Reference MAE、Full Angle MAE 无关。
2. **四组训练均完整完成 300 Epoch。** Fold 0、Fold 1 的 E0-R 与 SEL-L 日志均为完整 300 轮，无 OOM、NaN、Traceback 或早停；训练结束后均执行了 final 权重的全病例自动验证。
3. **训练和验证曲线在 150–200 Epoch 后已明显进入平台。** 最后 50 Epoch 的训练损失每 50 Epoch 仅下降约 0.008–0.009；Fold 0 验证损失反而略有回升，Fold 1 基本持平或极小幅下降。
4. **在线伪 Dice 的原始峰值多数早于第 300 轮。** Mean 峰值出现在日志 Epoch 293（F0）或 191（F1）；ID4/ID5 峰值出现在日志 Epoch 284–286。最后 10 轮没有稳定的持续上升。
5. **SEL-L 的后期曲线没有显示独有的持续改善。** 同一折 E0-R 与 SEL-L 共用验证数据读取流和随机种子，在线验证逐轮差分高度同步；F1 最后 50 轮 Mean Dice 的提升主要来自 ID2/ID3，而不是 Card 相关的 ID4/ID5。
6. **Poly LR 在 300 Epoch 已基本关闭。** 第 299 轮日志 LR 为 `5.896e-5`，第 300 轮后的原公式值为 `0`。直接把 `num_epochs` 改为 500 并不能“无缝继续原 300 Epoch 训练”；重新设定 `max_steps` 会重新定义 LR Schedule。
7. **checkpoint 不支持严格状态续训。** 已保存网络权重、优化器、GradScaler、logging 与 `_best_ema`；未保存 scheduler 状态、RNG 状态、DataLoader/Sampler 状态。只能称为“权重 + optimizer + GradScaler 恢复”，不能称为严格续训。
8. **因此判定 NO-GO。** 该结论仅表示：当前证据不支持继续为 SEL-L 增加 300 Epoch 之后的训练预算；不表示 SEL-L 这一迁移思想本身已被否定，也不表示未来不能以新的、从头训练的配对预算实验独立检验训练长度假设。

---

## 1. 当前训练状态与审计边界

### 1.1 Git 与并行任务状态

审计时：

- 当前分支：`main`
- 本地 HEAD：`a5f3afcc8f5531e3b248b796d44f8a9d74980c39`
- 本地 `origin/main` 引用：`a5f3afcc8f5531e3b248b796d44f8a9d74980c39`
- 通过只读 `git ls-remote origin refs/heads/main` 核实 GitHub 远端 `main`：同样为 `a5f3afcc8f5531e3b248b796d44f8a9d74980c39`
- 工作区已存在其他任务产生的未提交修改，包括 `docs/project/03_EXPERIMENT_LOG.md`、`docs/project/README_项目文档索引.md`、`reports/experiment_archive_index_v1.md` 等；本轮未修改、未暂存、未纳入本报告提交。
- 当前存在并行的 Codex 任务活动（包括统一评价 V2.1、SEL-ENC-F1/SEL-L 相关活动）。本审计未改动其文件。

### 1.2 Fold 0、Fold 1 正式评价状态

四组正式训练均已完成 300/300 轮，均生成 `checkpoint_best.pth` 与 `checkpoint_final.pth`：

| 实验 | Fold | 训练轮数 | `checkpoint_best` 对应 `current_epoch` | `_best_ema` | `checkpoint_final` 验证 `Mean Validation Dice`（final + TTA） | 训练完整性 |
|---|---:|---:|---:|---:|---:|---|
| E0-R | 0 | 300 / 300 | 217 | 0.9349442 | 0.938078 | 完整，无异常 |
| SEL-L | 0 | 300 / 300 | 300 | 0.9356157 | 0.937860 | 完整，无异常 |
| E0-R | 1 | 300 / 300 | 300 | 0.9345168 | 0.932954 | 完整，无异常 |
| SEL-L | 1 | 300 / 300 | 300 | 0.9339787 | 0.931829 | 完整，无异常 |

说明：

- 四组训练日志均记录 `Epoch 0` 至 `Epoch 299`，没有缺失轮次；训练结束后均有 `Training done`、`Validation complete` 与 `Mean Validation Dice`。
- 上表最后两列不是正式评价结果。正式报告统一使用 `checkpoint_best.pth + --disable_tta`；上表的 final 自动验证使用 `checkpoint_final.pth + mirroring TTA`，只能用于训练完整性诊断，不能替代正式评价。
- Fold 0 的 E0-R 正式评价使用的是 Epoch 217 的 best checkpoint；其余三组均使用 Epoch 300 的 best checkpoint。因此“Fold 0 SEL-L vs E0-R 的正式评价差异”包含 E0-R 的提前 best-selection，不应误写成“同为 Epoch 300 的权重差异”。

### 1.3 Fold 2–4 当前训练状态（只读检查）

截至本次最终状态复核（CST 2026-12-28 约 02:47）：

- **Fold 2 正在运行。** 并行任务 supervisor 于 `2026-12-28 02:27:48` 启动 Fold 2 的 E0-R 与 SEL-L；`local/sel_enc_f2_f4/train_logs/E0R_F2.log` 与 `SELL_F2.log` 已写入 E0-R/SEL-L 初始化与配置；Fold 2 两组于 02:33–02:34 生成 `checkpoint_best.pth`、`progress.png` 和逐轮训练日志，02:47 时训练日志继续推进到约 Epoch 13–14。
- 只读 `nvidia-smi` 显示 GPU 4、GPU 7 分别有约 6.2 GB 显存占用，与 Fold 2 两组训练对应；未发现 Fold 3/4 独立训练目录或启动记录，推断 Fold 3/4 尚未启动。
- 本报告没有修改、暂停、终止或重启 Fold 2–4；没有修改其配置、日志或 checkpoint；没有占用其 GPU。

### 1.4 审计边界

- 本轮未训练、未执行新的模型推理、未使用 GPU 做前向计算、未生成新 checkpoint。
- 所有日志统计为只读解析；checkpoint 元信息使用 `CUDA_VISIBLE_DEVICES=""` 的 CPU 只读加载。
- 未重新计算任何历史预测，也未调用 nnU-Net 训练/推理入口。

---

## 2. Best Epoch 选择机制审计

### 2.1 实际选择指标

实现位于 nnU-Net 的 `nnUNetTrainer.on_validation_epoch_end()`、`on_epoch_end()` 与 `nnUNetLogger.log()`：

1. 每个 Epoch 训练后进行在线验证（`num_val_iterations_per_epoch = 50`，并非完整验证集全图推理）。
2. 在线验证把 50 个验证 batch 的硬分类 TP/FP/FN 汇总，计算各类别 pseudo Dice，并对背景以外前景类别取宏平均，记为 `mean_fg_dice`。
3. Logger 维护 EMA：首次直接取 `mean_fg_dice`，之后按
   `EMA_new = 0.9 * EMA_old + 0.1 * current_mean_pseudo_dice`
   更新。
4. `on_epoch_end()` 使用严格大于判断：
   `ema_fg_dice > self._best_ema`
   只有严格变大才保存 `checkpoint_best.pth`，并更新 `_best_ema`。

因此：

- `checkpoint_best.pth` 选择依据是 **在线分歧验证的 EMA Mean foreground pseudo Dice**；
- **不是 Validation Loss**；
- **不是 Card MAE、Reference MAE 或 Full Angle MAE**；
- **没有最小改进阈值**，任何大于记录值的提升都会覆盖上一次 best；
- 相等不会覆盖（严格 `>`）；
- 日志 Epoch 为 0-based；Epoch 299 结束时保存的 best 在 checkpoint 中记为 `current_epoch=300`，所以显示为 Best Epoch 300。

### 2.2 300 Epoch 的验证是否完整执行

- 在线验证：四组均在 Epoch 0–299 每轮执行 50 个验证 batch，最后 300 轮无缺失。
- 训练结束后自动验证：四组均执行了 `perform_actual_validation()`，日志均出现 `Validation complete` 与 `Mean Validation Dice`。
- 训练结束时的自动验证使用 final 网络、全病例推理和 mirroring TTA；它**不参与** `checkpoint_best.pth` 的选择。
- 正式临床/几何评价另行使用 `checkpoint_best.pth + --disable_tta`，与训练时的 online pseudo Dice 和 final 自动验证都不是同一口径。

### 2.3 机制含义

“Best Epoch=300”只能说明：**第 300 轮结束时的 EMA pseudo Dice 严格高于此前所有轮次的 EMA**。它不能解释为：

- Card MAE 第 300 轮最好；
- Full Angle MAE 第 300 轮最好；
- 模型尚未收敛；
- 第 300 轮一定产生了实质性的新分割能力。

特别地，在 EMA 系数 `0.1` 下，末轮小幅上升也可能把 `_best_ema` 推过历史最高值并覆盖 `checkpoint_best.pth`。

---

## 3. Train Loss 曲线分析

### 3.1 损失定义与日志限制

训练日志只记录总损失 `train_loss`，它是 `DC_and_CE_loss` 的合计值（`weight_ce=1`、`weight_dice=1`、`batch_dice=True`、smooth=`1e-5`）。历史日志**没有分别记录 CE 分量和 Dice 分量**，因此本报告不能声称拆分后的 CE 或 Dice 趋势。

总损失中出现负值不是日志错误：`batch_dice=True` 使 soft Dice 项位于负区间，与 CE 相加后总损失可以为负，不能按普通非负交叉熵损失解释其绝对值。

### 3.2 关键 Epoch 的总 Train Loss

下表使用日志 0-based Epoch；`Epoch 299` 对应完成第 300 轮。

| 实验 | Epoch 0 | Epoch 49 | Epoch 99 | Epoch 149 | Epoch 199 | Epoch 249 | Epoch 299 |
|---|---:|---:|---:|---:|---:|---:|---:|
| F0 E0-R | 0.0877 | −0.8867 | −0.9254 | −0.9404 | −0.9522 | −0.9621 | −0.9697 |
| F0 SEL-L | 0.2372 | −0.8834 | −0.9220 | −0.9401 | −0.9497 | −0.9616 | −0.9693 |
| F1 E0-R | 0.0928 | −0.8911 | −0.9128 | −0.9376 | −0.9472 | −0.9623 | −0.9696 |
| F1 SEL-L | 0.2412 | −0.8807 | −0.9082 | −0.9360 | −0.9493 | −0.9617 | −0.9689 |

### 3.3 变化速度与平台判断

下表的斜率为“每 50 Epoch 的线性变化量”，用于压缩长日志而不打印全部逐轮原始值：

| 实验 | Train 0–49 斜率 | Train 250–299 斜率 | 最后 50 Epoch 判断 |
|---|---:|---:|---|
| F0 E0-R | −0.36193 | −0.00918 | 极微弱下降，接近平台 |
| F0 SEL-L | −0.41189 | −0.00813 | 极微弱下降，接近平台 |
| F1 E0-R | −0.37419 | −0.00819 | 极微弱下降，接近平台 |
| F1 SEL-L | −0.39829 | −0.00934 | 极微弱下降，接近平台 |

主要观察：

1. 前 50 Epoch 下降很快；约 100–150 Epoch 后下降幅度已非常小。
2. 最后 50 Epoch 仍有一致但极小的训练损失下降（约 0.008–0.009/50 Epoch），不足以单独证明新增 100–200 Epoch 会带来临床测量收益。
3. SEL-L 与 E0-R 在最后 50 Epoch 的 train loss 几乎相同，未出现“SEL-L 仍在明显加速收敛”的现象。
4. SEL-L 在 Epoch 0 的初始 train loss 更高（0.237/0.241 vs E0-R 0.088/0.093），与低层编码器被替换后的初始特征分布差异一致；但到 Epoch 49–99 已基本追平。

---

## 4. Validation Loss 与 Dice 曲线分析

### 4.1 Validation Loss

下列 `val_loss` 是每轮 50 个在线验证 batch 的平均损失，同样只记录合计 `DC_and_CE_loss`，不能与正式全病例验证损失混用。

| 实验 | Epoch 0 | Epoch 49 | Epoch 99 | Epoch 149 | Epoch 199 | Epoch 249 | Epoch 299 | Val 0–49 斜率 | Val 250–299 斜率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| F0 E0-R | −0.1865 | −0.8577 | −0.8611 | −0.8760 | −0.8781 | −0.8671 | −0.8623 | −0.24234 | +0.00713 |
| F0 SEL-L | −0.0271 | −0.8625 | −0.8634 | −0.8758 | −0.8768 | −0.8668 | −0.8636 | −0.29669 | +0.00685 |
| F1 E0-R | −0.1980 | −0.8654 | −0.8682 | −0.8719 | −0.8529 | −0.8657 | −0.8682 | −0.23759 | −0.00149 |
| F1 SEL-L | −0.0357 | −0.8586 | −0.8702 | −0.8691 | −0.8561 | −0.8658 | −0.8641 | −0.26592 | −0.00044 |

- Fold 0 两组在约 Epoch 199 达到最低点后，最后 50 Epoch 的验证损失反而 **小幅上升**（正斜率约 +0.007/50 Epoch）。
- Fold 1 两组在最后 50 Epoch 基本持平（约 −0.001/50 Epoch 或更小）。
- 两组 SEL-L 与 E0-R 的验证损失趋势几乎同步，没有 SEL-L 独有的后期下降。

### 4.2 在线 Dice 最终值与原始峰值

下表为日志 Epoch 299 的在线 pseudo Dice（不是正式全病例 Dice）：

| 实验 | Mean Pseudo Dice | ID1 | ID4（左心） | ID5（右心） | ID6 |
|---|---:|---:|---:|---:|---:|
| F0 E0-R | 0.9380 | 0.9150 | 0.9684 | 0.9471 | 0.9628 |
| F0 SEL-L | 0.9394 | 0.9146 | 0.9668 | 0.9509 | 0.9625 |
| F1 E0-R | 0.9391 | 0.9119 | 0.9684 | 0.9674 | 0.9634 |
| F1 SEL-L | 0.9367 | 0.9146 | 0.9643 | 0.9639 | 0.9630 |

下表为 300 轮在线验证中各项的原始最大值与其日志 Epoch：

| 实验 | Mean 峰值 @ Epoch | ID1 峰值 @ Epoch | ID4 峰值 @ Epoch | ID5 峰值 @ Epoch | ID6 峰值 @ Epoch |
|---|---|---|---|---|---|
| F0 E0-R | 0.9425 @ 293 | 0.9223 @ 293 | 0.9741 @ 286 | 0.9705 @ 286 | 0.9650 @ 293 |
| F0 SEL-L | 0.9442 @ 293 | 0.9224 @ 293 | 0.9736 @ 286 | 0.9699 @ 286 | 0.9655 @ 293 |
| F1 E0-R | 0.9445 @ 191 | 0.9210 @ 191 | 0.9739 @ 284 | 0.9718 @ 284 | 0.9653 @ 284/298 |
| F1 SEL-L | 0.9440 @ 191 | 0.9228 @ 191 | 0.9718 @ 284 | 0.9702 @ 284 | 0.9649 @ 284/298 |

将日志 Epoch 换算为完成轮次时，峰值分别位于完成第 192、285、287、294 轮等，**均早于第 300 轮**。第 300 轮并非原始在线 Dice 的最高点。

### 4.3 最后 50 Epoch 的趋势及共享验证波动

- F0 最后 50 Epoch 的 Mean 斜率：E0-R `+0.00196`，SEL-L `+0.00218`；两组方向与幅度近乎相同。
- F1 最后 50 Epoch 的 Mean 斜率：E0-R `+0.00612`，SEL-L `+0.00605`；两组几乎一致。
- 但 F1 最后 50 Epoch 的提升主要来自 ID2（E0-R `+0.01496`、SEL-L `+0.01352`）与 ID3（E0-R `+0.01149`、SEL-L `+0.01065`）；SEL-L 的 ID4/ID5 斜率仅为 `+0.00476`/`+0.00467`，且原始峰值早在 Epoch 284。
- 同一折内 E0-R 与 SEL-L 使用相同验证集、相同 batch seed/单线程数据流，逐轮在线指标高度相关。例如逐轮差分相关系数为：
  - F0 Mean `r=0.8985`，ID4 `r=0.5458`，ID5 `r=0.3240`；
  - F1 Mean `r=0.9723`，ID4 `r=0.8126`，ID5 `r=0.1147`。
- 这说明“最后几轮小幅上升”很大程度上是两臂共享的在线验证采样波动/漂移，不能直接当成 SEL-L 独有的学习收益。

结论：在线验证曲线支持“300 Epoch 时已经进入平台”，但不支持“SEL-L 仍在明显持续学习”。

---

## 5. ID4/ID5 专项分析（Card 轴相关结构）

根据项目标签语义，ID4（左侧心脏）与 ID5（右侧心脏）是 Card 轴相关的核心分割对象；ID1（胸椎）与 ID6（胸腔）属于 Reference 轴相关结构，不能替代 ID4/ID5 衡量 Card 迁移。

### 5.1 在线 ID4/ID5 曲线

| 实验 | ID4 最后值（ep299） | ID4 峰值 @ Epoch | ID4 最后 50 斜率 | ID4 最后 10 − 前 10 | ID5 最后值（ep299） | ID5 峰值 @ Epoch | ID5 最后 50 斜率 | ID5 最后 10 − 前 10 |
|---|---:|---|---:|---:|---:|---|---:|---:|
| F0 E0-R | 0.9684 | 0.9741 @ 286 | +0.00436 | −0.00035 | 0.9471 | 0.9705 @ 286 | +0.00469 | −0.00276 |
| F0 SEL-L | 0.9668 | 0.9736 @ 286 | +0.00413 | −0.00074 | 0.9509 | 0.9699 @ 286 | +0.00349 | −0.00202 |
| F1 E0-R | 0.9684 | 0.9739 @ 284 | +0.00392 | −0.00021 | 0.9674 | 0.9718 @ 284 | +0.00367 | +0.00118 |
| F1 SEL-L | 0.9643 | 0.9718 @ 284 | +0.00476 | +0.00031 | 0.9639 | 0.9702 @ 284 | +0.00467 | +0.00141 |

### 5.2 逐项回答

1. **SEL-L 的 ID4/ID5 到第 300 轮是否仍在持续改善？**
   - 没有清晰、独有的持续改善证据。
   - F0 的 ID4/ID5 原始峰值在日志 Epoch 286；最后 10 轮相对前 10 轮均下降（−0.00074、−0.00202）。
   - F1 的原始峰值在日志 Epoch 284；最后 10 轮仅极微幅变化（+0.00031、+0.00141），且 E0-R 同期方向相同。
   - 最后 50 轮的正斜率在两折中均很小，并与 E0-R 同步，不能作为“SEL-L 在第 300 轮仍未收敛”的直接证据。

2. **Card 轴是否可能在 Epoch 300 尚未充分收敛？**
   - 没有直接证据。历史训练日志不包含逐 Epoch Card MAE，也没有逐 Epoch 的全病例正式分割评价；不能仅凭在线 ID4/ID5 推断 Card 几何误差仍在下降。
   - 可以说：如果 Card MAE 仍有显著改善空间，它没有被现有日志捕捉到；需要另行提供逐 Epoch 的全量评价证据，而本轮明确不重新推理。

3. **分割改善与 Card MAE 是否存在时间上的一致性？**
   - **当前无法判断。** 本轮没有逐 Epoch 的 Card MAE 或逐 Epoch 的全病例评价，只有训练结束后的单一 checkpoint 正式结果。不得用在线 Dice 曲线替代 Card MAE 曲线。

4. **是否可能出现分割持续改善但测量效果没有改善？**
   - 在现有横截面结果中确实存在“分割变化与几何测量解耦”的现象：Fold 0 SEL-L 的 Mean Dice 有改善，但 Full Angle MAE 仅点估计 −0.021°、95% CI 跨 0；Fold 1 Mean Dice 与 ID4/ID5 反而下降，Card/Full 也无可靠改善。
   - 但“同一模型在时间上持续改善分割而不改善测量”需要逐 Epoch Card MAE 才能直接判断，当前不能补算。

5. **SEL-L 的 Reference 优势是否主要来自其他因素？**
   - 现有证据不支持稳健的 Reference 优势。Fold 0 Reference ΔMAE = −0.308°，95% CI [−0.789, +0.008]，BH q=0.2772；Fold 1 Δ = −0.075°，95% CI [−0.216, +0.064]，BH q=0.6736。
   - 两折部分 OOF Reference Δ = −0.192°，95% CI [−0.436, −0.014]，但 BH q=0.2502，且现有报告指出 Fold 0 中存在单例极端改善 −24.283°，删除该例后均值缩小到约 −0.094°。
   - 同时，已报告的参考结构相关指标（ID1/ID6 Dice）与 Reference MAE 的病例级相关接近 0，不能把 ID1/ID6 或 Mean Dice 改善直接解释为 Reference 轴测量改善。
   - 因此：Reference 点估计不是 SEL-L 的稳定临床优势；其来源不能归因为 Card 迁移，也不能作为继续延长训练的理由。

### 5.3 正式评价中的 ID4/ID5 与 Card/Full 对比

以下数字来自已有正式报告，均使用 `checkpoint_best.pth + --disable_tta`；`Δ = SEL-L − E0-R`：

| 指标 | Fold 0 SEL-L − E0-R | Fold 1 SEL-L − E0-R | 观察 |
|---|---:|---:|---|
| ID4 Dice | +0.0005 | −0.0020（95% CI −0.0042～+0.0000） | 方向不一致 |
| ID5 Dice | +0.0022 | −0.0031（95% CI −0.0081～+0.0004） | 方向不一致 |
| Card MAE | −0.101°（95% CI −0.264～+0.055） | +0.022°（95% CI −0.146～+0.191） | 未复现 |
| Reference MAE | −0.308°（95% CI −0.789～+0.008） | −0.075°（95% CI −0.216～+0.064） | CI 均跨 0，不稳定 |
| Full Angle MAE | −0.021°（95% CI −0.229～+0.185） | −0.058°（95% CI −0.281～+0.162） | 无可靠临床改善 |

有效样本数：Fold 0 的 ID4/ID5 与 Reference 为 `n=125`，Card/Full 共同有效为 `n=124`；Fold 1 的 ID4/ID5 与 Mean Dice 为 `n=124`，Reference 为 `n=124`，Card/Full 共同有效为 `n=122`。无效病例来自已有报告登记的多尺度可用性问题，本轮未改变分母或静默删除。

结论：当前没有跨 Fold 一致的 Card 相关分割改善，也没有跨 Fold 一致的 Card/Full 临床改善；不能把 Fold 0 的 Mean Dice 或 Reference 点估计当作 SEL-L 在 Epoch 300 仍未获得足够训练机会的证据。

---

## 6. Learning Rate 与 Scheduler 审计

### 6.1 实际配置

| 项目 | 实际值 |
|---|---|
| 优化器 | SGD |
| 初始学习率 | 0.01 |
| Momentum | 0.99 |
| Nesterov | 是 |
| Weight decay | 3 × 10⁻⁵ |
| Scheduler | nnU-Net `PolyLRScheduler` |
| Poly 指数 | 0.9 |
| `max_steps` | 300（与 `num_epochs=300` 一致） |
| 更新频率 | 每个 Epoch 开始时调用一次 `lr_scheduler.step(current_epoch)` |
| 启动时 LR | 0.01 |
| 第 299 轮（日志 0-based）LR | 0.0000589645（约 5.90 × 10⁻⁵） |
| 原 300 Epoch 公式在下一步的值 | 0 |

LR 公式为：

`lr(t) = 0.01 × (1 − t / 300)^0.9`

其中 `t` 为 `current_epoch`（0-based 日志轮次）。关键节点：

| 日志 Epoch | 完成轮次 | LR |
|---:|---:|---:|
| 0 | 1 | 0.01000 |
| 49 | 50 | 0.00852 |
| 99 | 100 | 0.00697 |
| 149 | 150 | 0.00539 |
| 199 | 200 | 0.00375 |
| 249 | 250 | 0.00203 |
| 299 | 300 | 0.00005896 |

最后 50 轮 LR 从约 0.00193 降到 5.90 × 10⁻⁵；第 300 轮后的原调度值为 0。**300 Epoch 结束时，LR 已基本关闭。**

### 6.2 三种“延长训练”不是同一实验

必须区分以下三种方案：

**A. 原 Scheduler 自然延长到 500 Epoch**

- 指 `max_steps=500` 的 Poly 曲线从 Epoch 0 一直运行到 Epoch 499。
- 若严格保持“原调度自然延长”，应从原始初始化重新训练 E0-R 与 SEL-L 各 500 Epoch；不能把 300 Epoch checkpoint 当作第 300 轮的无缝中间点。
- 该方案会改变整个训练轨迹，不是简单的续训。

**B. 从 Epoch 300 权重继续，并重新设定 LR Schedule**

- 若把 `num_epochs` 改为 500 并加载 `checkpoint_final.pth`，由于 `PolyLRScheduler` 会按新 `max_steps=500` 重新计算，`current_epoch=300` 时首个恢复 Epoch 的 LR 为
  `0.01 × (1 − 300/500)^0.9 ≈ 0.00438`，而不是原来的 `5.90 × 10⁻⁵`。
- 若总预算改为 400 Epoch，则 Epoch 300 的 LR 约为 `0.00287`。
- 这相当于在 Epoch 300 将 LR **重新抬高**，属于重新定义训练预算/调度，不是“原 300 Epoch Poly 自然延长”。必须同时为 E0-R 和 SEL-L 采用相同规则，否则比较不公平。
- 如果仍用 `num_epochs=300` 执行 `nnUNetv2_train --c`，训练循环 `range(300, 300)` 为空，不会新增训练轮次。

**C. 完整恢复优化器、Scheduler、RNG 与数据流状态后严格续训**

- 需要 checkpoint 内有完整可恢复状态并验证数据顺序连续。
- 当前 checkpoint **不包含** Scheduler 状态、RNG 状态、DataLoader/Sampler 状态；因此无法称为严格续训。

### 6.3 对“改大 `num_epochs` 即可”的结论

- 直接把 `num_epochs` 从 300 改成 400/500，且使用原 checkpoint，**不会自动产生原 300 Epoch 调度的有效延长**。
- 结果要么因为 `num_epochs=300` 而没有任何新增训练；要么因为改变 `max_steps` 使 LR 在第 300 轮重新跳到约 0.00287/0.00438，变成新的调度实验。
- 无论哪种情况，都必须配对重跑 E0-R 与 SEL-L，不能只延长 SEL-L。

---

## 7. Checkpoint 恢复能力审计

### 7.1 实际 checkpoint 字段

对 Fold 0、Fold 1 的 E0-R/SEL-L 四组 best/final checkpoint 做只读 CPU 加载，字段一致，包含：

- `network_weights`
- `optimizer_state`
- `grad_scaler_state`
- `logging`
- `_best_ema`
- `current_epoch`
- `init_args`
- `trainer_name`
- `inference_allowed_mirroring_axes`

实际 `current_epoch` 与优化器 LR：

| Run | checkpoint | `current_epoch` | `_best_ema` | 保存的 optimizer LR |
|---|---|---:|---:|---:|
| F0 E0-R | best | 217 | 0.9349442 | 0.0031801 |
| F0 E0-R | final | 300 | 0.9349442 | 5.89645 × 10⁻⁵ |
| F0 SEL-L | best | 300 | 0.9356157 | 5.89645 × 10⁻⁵ |
| F0 SEL-L | final | 300 | 0.9356157 | 5.89645 × 10⁻⁵ |
| F1 E0-R | best | 300 | 0.9345168 | 5.89645 × 10⁻⁵ |
| F1 E0-R | final | 300 | 0.9345168 | 5.89645 × 10⁻⁵ |
| F1 SEL-L | best | 300 | 0.9339787 | 5.89645 × 10⁻⁵ |
| F1 SEL-L | final | 300 | 0.9339787 | 5.89645 × 10⁻⁵ |

### 7.2 恢复能力逐项核实

| 状态项 | 是否保存 | 结论 |
|---|---|---|
| 网络权重 | 是 | 可恢复 |
| Optimizer state | 是 | 可恢复 SGD 动量等优化器状态 |
| AMP GradScaler | 是（`grad_scaler_state`） | 可恢复 |
| Logging / `_best_ema` | 是 | 可恢复 best 记录与日志 |
| Scheduler state | **否** | Poly LR 可由 `current_epoch` + 当前代码 `max_steps` 重新计算；改变预算就会改变 LR，不能算 checkpoint 内保存了调度状态 |
| Python/NumPy/PyTorch/CUDA RNG | **否** | checkpoint 中没有随机数生成器状态 |
| DataLoader / Sampler state | **否** | 没有保存数据加载器或采样器内部状态 |
| 初始化快照路径/环境 | **未内嵌** | Trainer 的 `initialize()` 仍依赖 `SEL_E0R_INIT` 指向同一初始化快照；恢复时必须保持同一环境与文件 |

### 7.3 数据顺序连续性评估

- 该冻结训练器使用 `reseed_for_batch(batch_seed, epoch, iteration)`，每个训练 batch 前按 `batch_seed=1042`、当前 epoch 与 iteration 重新设定 RNG；在相同代码、相同初始化快照和相同数据下，未来 Epoch 的训练增强流是可重建的。
- 但这依赖“代码中固定 reseed 约定”，而不是 checkpoint 内保存了 DataLoader/Sampler/RNG 状态。
- 在线验证循环没有逐 batch 的同等 reseed，且 checkpoint 不含验证采样器状态；因此不能声称恢复后与未中断的 300+ Epoch 运行在所有随机流上逐位一致。
- 结论：当前只能支持**权重 + optimizer + GradScaler 恢复**，或基于固定确定性代码契约的可重建训练流；**不支持严格状态续训**。

### 7.4 方案 A（直接恢复训练）的可行性结论

- 如果保持原 300 预算执行 `--c`：`current_epoch=300`，训练循环不会继续，仅会再次验证，不能产生延长训练。
- 如果改为 400/500 预算：可以加载权重与 optimizer，但 Scheduler 会按新 `max_steps` 重算 LR，且缺少 RNG/Sampler 状态，故这是“重新设定预算的续训”，不是严格续训。
- 如果用户要求“原 300 Epoch 调度自然延长到 500”：必须从原始初始化重新训练两臂 500 Epoch，不能用当前 300 Epoch checkpoint 伪装成自然延长。

---

## 8. Fold 0、Fold 1 对比与收敛一致性

### 8.1 正式评价与在线曲线的一致性

| 维度 | Fold 0 | Fold 1 | 综合判断 |
|---|---|---|---|
| Best Epoch（E0-R / SEL-L） | 217 / 300 | 300 / 300 | 不能只用 Best Epoch 判断收敛 |
| Mean Pseudo Dice 原始峰值 | Epoch 293 / 293 | Epoch 191 / 191 | 峰值早于 300 |
| ID4/ID5 原始峰值 | Epoch 286 | Epoch 284 | 峰值早于 300 |
| 最后 50 Epoch 训练损失 | 极微弱下降 | 极微弱下降 | 已进平台 |
| 最后 50 Epoch 验证损失 | 小幅上升 | 基本持平/极微降 | 无新增泛化收益 |
| 正式 Mean Dice Δ | +0.0037 | −0.0009 | 未跨折复现 |
| 正式 Card MAE Δ | −0.101°（CI 跨 0） | +0.022°（CI 跨 0） | 方向不一致 |
| 正式 Full Angle MAE Δ | −0.021°（CI 跨 0） | −0.058°（CI 跨 0） | 无可靠临床改善 |

### 8.2 关键对比

- Fold 0 的 E0-R Best Epoch 为 217，说明 E0-R 的在线 EMA 在 217 之后没有再超过历史 best；Fold 0 SEL-L 的 Best Epoch 为 300，主要是其 EMA 在后期仍有极小上升。两者不代表同一训练质量尺度。
- Fold 1 两臂均为 Best Epoch 300，但两臂的在线 Mean/ID4/ID5 原始峰值在 Epoch 191/284，且最后 50 Epoch 的方向高度同步，说明“同为 300”主要来自共享在线验证波动和 EMA 的滞后，而不是 SEL-L 独有的持续收敛。
- 正式评价的 Full Angle 是临床最终终点；两折均无 CI 不含 0 的改善，Fold 1 报告已据此给出 NO-GO。延长训练不能改变“当前 300 Epoch 正式终点没有可靠收益”这一事实，除非另行提供新的配对证据。

---

## 9. 训练不足的证据等级

### 9.1 直接证据

支持“300 Epoch 已进入平台”的直接证据：

1. 四组训练均完整结束 300 轮，LR 从 0.01 衰减到约 5.90 × 10⁻⁵，后续原公式值为 0。
2. 训练损失在 150–200 Epoch 后已很小地变化，最后 50 Epoch 斜率仅约 −0.008 至 −0.009/50 Epoch。
3. 验证损失在 Fold 0 最后 50 Epoch 回升、Fold 1 基本持平。
4. 在线 Mean/ID4/ID5 的原始峰值均早于第 300 轮；第 300 轮不是原始指标最佳点。
5. SEL-L 与 E0-R 在最后阶段的变化高度同步，SEL-L 无独有加速下降。

### 9.2 间接证据

1. 在线验证是共享采样流，SEL-L 与 E0-R 的逐轮差分相关性高，末轮极小幅变化可能来自同一次验证抽样波动。
2. F1 最后 50 Epoch 的 Mean 提升主要来自 ID2/ID3，而非 Card 相关的 ID4/ID5。
3. SEL-L 初始 Epoch 0 明显落后（Mean 0.14 vs 0.34–0.36），但 50–100 Epoch 已追平；这与“迁移初始化分布不同导致初期适应较慢”一致，但并未显示 300 轮后仍有独特学习空间。
4. 正式评价中 Fold 0 的点估计改善未在 Fold 1 复现，Reference 合并信号也依赖尾部单例。

### 9.3 当前无法判断

- 逐 Epoch 的 Card MAE、Reference MAE、Full Angle MAE 曲线（历史日志没有，本轮不得重新推理）。
- 逐 Epoch 的全病例正式 Dice / HD95 曲线（历史日志只有 50 batch 在线 pseudo Dice）。
- 若使用 400/500 总预算从头训练，Card MAE 是否会改善。
- 若从 Epoch 300 以新 LR Schedule 继续，是否会因 LR 重新抬高而带来短期增益（这是另一个超参数/调度实验，不能冒充“自然延长”）。
- 严格恢复后的训练数据顺序和验证随机流是否完全逐位一致（缺少 RNG/Sampler 状态）。

### 9.4 证据等级判定

**“当前 300 Epoch 训练预算不足”的直接证据：不足。**
**“当前 300 Epoch 调度在结束时已基本饱和”的证据：中等到较强（日志、LR 与在线验证曲线一致支持）。**

因此不能把 Best Epoch=300 解释成“需要立即增加训练预算”。

---

## 10. 七种解释的逐项审计

| 解释 | 支持证据 | 反对证据 | 还缺什么证据 |
|---|---|---|---|
| 1. 模型尚未收敛 | SEL-L 两折 Best EMA 均在 300；最后 50 Epoch train loss 仍有约 0.008–0.009 的微小下降 | 训练/验证曲线 150–200 Epoch 后已近似平台；LR 在 300 已近 0；在线 Dice 峰值多在 284–293；SEL-L 无独有下降 | 逐 Epoch 全病例 Card/Full MAE；固定预算端点的配对结果 |
| 2. Poly LR 衰减较慢 | Poly `(1−t/300)^0.9` 直到末段才接近 0，EMA 可在末轮小幅更新 best | 第 300 轮 LR 已仅 5.9×10⁻⁵，原公式下一步为 0；验证损失/在线峰值不支持继续明显学习 | 对比 400/500 从头训练或显式新 LR 下的配对实验 |
| 3. 验证指标仍在小幅随机波动 | 两臂验证流共享，最后 10 轮小幅升降；F0/F1 原始峰值离散 | EMA 已平滑波动，且最后 50 轮两臂 Mean 斜率很接近、部分方向相反；不能解释为 SEL-L 特有收益 | 独立全病例逐 Epoch 评价、固定验证集方差估计 |
| 4. Best checkpoint 选择机制导致末轮胜出 | 使用无最小阈值的严格 `>`；EMA 滞后；末轮仅需极小上升即可覆盖 best | Best=300 不代表 Card/Full 最佳；F0 E0-R 为 217、F1 两臂都为 300；原始峰值不在 300 | 各 Epoch checkpoint 在 Card/Full 终点上的比较（需要后续批准与推理） |
| 5. 训练集与验证集优化速度不同 | train loss 最后仍下降，而 Fold 0 val loss 回升，存在微小泛化间隙 | 差异幅度极小；E0/SEL-L 同步；没有证据表明继续训练会改善验证集 | 逐 Epoch 全量验证曲线与泛化误差分解 |
| 6. 中孕低层特征需要更长早孕域适应 | SEL-L Epoch 0 明显落后（Mean 0.14 vs 0.34–0.36），随后前 50–100 轮追平；符合域适应需要时间的机理 | 追平后即进入平台，300 后无独有改善；两折正式结果不一致 | 层级特征分布漂移、固定层探针、相同预算的从头 500 Epoch 实验 |
| 7. 迁移初始化参数分布造成收敛速度不同 | Epoch 0 初始损失/Mean 与 E0-R 明显不同，说明低层权重分布改变了早期训练轨迹 | 到 Epoch 50–100 已基本收敛到同一量级；无法解释 300 后仍需显著训练 | 逐层初始化差异分析、不同 LR/冻结策略下的配对曲线 |

---

## 11. GO / NO-GO 判断

### 11.1 最终判定

**NO-GO：现有证据不支持延长当前 SEL-L 训练预算，也不建议立即开展 SEL-L-EXT。**

核心依据：

1. Best Epoch=300 来自在线 EMA pseudo Dice 的选择机制和共享验证波动，不是 Card MAE 第 300 轮最佳。
2. 训练/验证曲线在 150–200 Epoch 后已接近平台；最后 50 Epoch train loss 只有极微弱下降，Fold 0 val loss 反而回升。
3. 在线 Mean/ID4/ID5 原始峰值均早于 300；SEL-L 没有独有的持续上升；F1 后期 Mean 改善主要来自 ID2/ID3。
4. Poly LR 在 300 Epoch 已约 5.90 × 10⁻⁵，原调度下一步为 0；直接把 `num_epochs` 改大不会自然延长，且会改变 LR Schedule。
5. Checkpoint 缺少 scheduler/RNG/DataLoader/Sampler 状态，不能严格续训。
6. 已有正式结果在 Fold 1 未复现 Fold 0 的 Card/Full 信号，且 Reference 合并信号经 BH 校正和尾部单例敏感性检查后不支持稳定结论。

### 11.2 NO-GO 的边界

- 该 NO-GO 只针对“当前 300 Epoch 训练预算不足、应立即做 SEL-L-EXT”这一判断。
- 它不表示 SEL-L 迁移方法整体已被否定；如果未来要独立研究“更长训练预算是否有效”，应作为新的、预注册的、从头配对实验重新立项，而不是当前审计的自动延续。

---

## 12. 若未来重新立项：严格配对实验设计边界

> 本节仅为未来在获得明确批准后的实验设计约束，本轮不启动。当前判定为 NO-GO。

### 12.1 实验问题与对照

- 实验名称（建议）：`SEL-L-EXT`（配对训练预算验证）。
- 对照臂：仅 `E0-R` 与 `SEL-L`（Stage 0–2）配对；不重新搜索 Stage 组合，不增加 SEL-LM，不增加 Side Head，不修改 Decoder、Loss、增强或后处理。
- 验证折：优先 Fold 0、Fold 1；Fold 2–4 若仍在运行原定 300 Epoch，不得修改；待其原定训练完成后再决定是否扩展。
- 训练预算候选必须事先冻结为单一方案（例如总 500 Epoch），不得在 400/500 之间事后择优。
- 若测试“训练长度”本身：从相同初始化快照重新训练 E0-R 与 SEL-L，两臂均使用 `max_steps=500` 的同一 Poly Schedule；这是方案 A（自然延长），会替代原 300 Epoch 轨迹。
- 若测试“从已有 300 Epoch 模型继续微调”：必须明确标记为恢复微调（方案 B），两臂均从各自 `checkpoint_final.pth` 恢复 optimizer，使用事先写死的新 LR Schedule（不得直接沿用原 300 Epoch 公式），并同时报告新 Schedule 的起点、warmup 与否和总步数。
- 不接受只对 SEL-L 延长、不延长 E0-R；不接受把方案 A、B 混称为“严格续训”。

### 12.2 预先规定评价终点

按本轮任务要求，训练预算审计的主终点预先规定为：

1. Card MAE；
2. ID4 Dice；
3. ID5 Dice。

同时保留项目 V2.1 的临床最终主要终点 Full Angle MAE 作为不可省略的临床报告；Reference MAE、Mean Dice、ID6 Dice、ID1 Dice 作为次要终点。不得用 Mean Dice 或 Reference 替代 Card/Full 结论。

评价必须遵循 V2.1：

- 同一 UID 配对；不插补、不静默删除无效病例；
- 配对 Bootstrap 10,000 次，`seed=42`；
- 报告 95% CI；
- 报告改善/恶化病例数；
- 预先规定的检验家族内做 Benjamini–Hochberg 校正；
- 同时报告原始 Epoch 300 基准与预先规定的延长端点（例如 Epoch 400、500）的结果，不得只从多个端点中挑最好的一轮作为最终结果；
- 分割指标与几何/临床测量指标分开报告，继续注明有效样本数与无效原因；
- 所有评价使用相同 checkpoint 选择与推理口径（正式评价沿用 `checkpoint_best.pth + --disable_tta`；如另报固定端点，须预先说明并完整并列）。

### 12.3 当前不启动实验

在上述证据下，本轮不建议创建训练脚本、不修改 Trainer/Loss/数据增强/GT/Fold/Manifest，不启动新的 GPU 任务，也不等待 Fold 2–4 完成后自动扩展。

---

## 13. 缺失数据及其原因

| 缺失项 | 原因 / 当前状态 | 影响 |
|---|---|---|
| 根目录 `cardiac_axis_data_contract_v1.yaml` | 仓库根目录未找到该文件；未发明其内容 | 无法核验原始数据合同中的字段约束 |
| 逐 Epoch Card MAE / Reference MAE / Full MAE | 历史训练日志只记录 loss 与 online pseudo Dice；未保存逐 Epoch 临床测量，本轮禁止重新推理 | 无法判断 Card MAE 是否在第 300 轮仍在改善 |
| 逐 Epoch 全病例正式 Dice/HD95 | 仅有每轮 50 个验证 batch 的 online pseudo Dice；没有逐 Epoch 全量验证输出 | 无法把 online 曲线等同于正式评价曲线 |
| Train Loss 分量（CE / Dice） | 历史日志只保存 `DC_and_CE_loss` 合计值 | 无法判断下降主要由 CE 还是 soft Dice 贡献 |
| Checkpoint 中的 Scheduler / RNG / DataLoader / Sampler 状态 | nnU-Net 当前保存格式未包含这些字段 | 不支持严格状态续训，只能重建部分状态 |
| Fold 3、Fold 4 完整训练与正式评价 | 尚未完成/尚未启动；Fold 2 仍在运行 | 不能形成完整五折结论；本轮不等待、不干预 |
| Fold 0 E0-R 的 Epoch 300 正式评价 | Fold 0 E0-R 的 best 在 Epoch 217；正式评价采用 best checkpoint，不是 300 端点 | Fold 0 的 SEL-L vs E0-R 不是同时刻 Epoch 300 对比 |
| 全量 5 折或外部/前瞻验证结果 | 当前仅有 Fold 0、Fold 1 质量验证和两折部分 OOF | 不能外推为最终临床结论 |

---

## 14. 证据来源

主要读取与核验对象：

- 训练配置与训练器：`experiments/SEL_ENC/trainer.py`、`experiments/HET_MERGED_SIDE_SENSITIVITY/early_trainer.py`
- nnU-Net 源码：`nnUNetTrainer.py`、`nnunet_logger.py`、`polylr.py`、`run_training.py`
- 训练日志：Fold 0、Fold 1 的 E0-R 与 SEL-L `training_log_*.txt`（300 轮完整解析）
- Checkpoint 元信息：Fold 0、Fold 1 四组 `checkpoint_best.pth` 与 `checkpoint_final.pth`（CPU 只读）
- 历史正式报告：`reports/sel_enc_f0_training_evaluation_v1.md`、`reports/sel_enc_f1_replication_v1.md`、`reports/sel_enc_f0_implementation_preparation_v1.md`、`reports/sel_enc_f0_preflight_v1.md`
- 评价规范：`docs/project/08_EVALUATION_PROTOCOL.md`
- 归档索引：`reports/experiment_archive_index_v1.md`
- 当前运行状态：只读检查 `local/sel_enc_f2_f4/supervisor.log`、`supervisor_status.txt`、Fold 2 训练日志与 GPU 状态

本报告不含患者身份信息、原始影像、患者级 UID 或大型产物。
