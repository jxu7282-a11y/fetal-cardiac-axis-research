# HET-Merged SideLoss 梯度归因审计（阶段 B）

日期：2026-12-12
对象：HET-Merged 中孕预训练（**不是** HET-PSM）
性质：只读诊断。无训练、无推理、无 `optimizer.step()`、无参数更新、无 checkpoint 保存。

## 1. 结论摘要

1. **SideLoss 对共享 Encoder 的梯度贡献很小，但并非为零。** 8 个 Batch 的 Side/Seg 全局梯度范数比（已含 0.1 权重）中位数为 `0.00083`（约 0.08%），不含离群 Batch 6 时为 `0.00046`（约 0.05%）。仅 Batch 6 达到 `0.101`（10.1%）。
2. **不存在明显的整体梯度冲突，但也没有稳定的协同。** 全局余弦中位数 `0.22`、均值 `0.20`；8 个 Batch 中仅 1 个为负（Batch 0，`-0.073`）。浅层 Stage 0–1 的负余弦批次更多（5/8、4/8），提示浅层存在局部方向分歧。
3. **受影响的 Encoder 层：中层 Stage 3–6。** 这些 Stage 的加权 Side 梯度绝对范数最大（Stage 4–5 中位约 `1.7–2.0e-4`），余弦也最稳定正（中位 `0.22–0.25`）。浅层 Stage 0–2 的 Side 梯度绝对量小、方向不稳定。
4. **当前 0.1 偏弱（在此终点快照上）。** 终点模型上 SideLoss 已高度收敛（`L_side` 中位数 `3.7e-4`；最大 `0.0125` 出现在 Batch 6），因此其梯度天然很小。结合本诊断，“0.1 明显过强”缺乏证据；“0.1 偏弱、值得小幅上调”有弱证据，但不能直接外推为“上调必然改善”。
5. **建议进入权重敏感性实验，但设计需控制变量。** 建议 `0 / 0.05 / 0.10 / 0.20` 四组，且需固定随机种子与相同 Batch，同时加入**训练早期**（而非仅终点）的梯度监测，否则仅在 300-Epoch 终点比较会低估权重差异。

## 2. Checkpoint 身份与实验对象核对

| 项目 | 值 |
|---|---|
| 任务 | `Dataset507_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890` |
| Trainer | `nnUNetTrainer_HETPSMMid`（来自 `experiments/HET_PSM/mid_trainer.py`） |
| 配置 | `2d`，`nnUNetPlansFrom501`，fold=`all`，300 epoch，batch size 5，patch `[768,768]` |
| Checkpoint | `local/het_psm_merged/mid_pretraining/results_nnunet/Dataset507_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890/nnUNetTrainer_HETPSMMid__nnUNetPlansFrom501__2d/fold_all/checkpoint_final.pth` |
| SHA256 | `6ef6e64089a8575a05625623a685c021709730b349e898e1d04a6e8ea01edeb6` |
| Epoch | 300（`current_epoch=300`，已验证） |
| 网络 | `HETPSMPlainConvUNet`，输出 9 类，Encoder 8 stage，最终 decoder 特征 32 通道 |
| Side Head | `side_head.conv`：`weight (2,32,1,1)`、`bias (2,)`，共 66 参数，**严格加载自 checkpoint** |
| Side 权重 | `side_weight = 0.1`（`mid_trainer.py:16,39`） |

身份核对结论：该 checkpoint 属于 **HET-Merged**，不是 HET-PSM；数据集、Trainer 与网络结构与原训练一致；Side Head 参数成功加载。

## 3. 抽样与计算方法

- 数据源：Dataset507 预处理后的 890 个训练 case（fold=all，`tr_keys == val_keys`）。
- 固定随机种子：`42`。为得到 8 个独立 Batch，每个 Batch 使用 `seed = 42 + batch_index`（42…49），同时固定 Python `random`、NumPy、PyTorch CPU/CUDA 种子。
- 抽样方式：直接调用原训练的 `nnUNetDataLoader(..., transforms=trainer.get_training_transforms(...))` 的 `generate_train_batch()`，即真实训练裁剪/增强管线（`initial_patch=[903,903]` → `final_patch=[768,768]`，`oversample_foreground_percent=0.33`）。每 Batch 5 例，共 40 例。
- 前向：`net.eval()`，`net.forward_with_side(data)`，与原 Trainer 的 `_run_train_step` 相同。
- Loss：严格复用 `trainer.loss(seg_out, target)`（DC+CE，深监督权重不变）与 `trainer._side_loss(side_logits, target)`（Masked BCE），`L_total = L_seg + 0.1 * L_side`。
- 梯度：同一计算图上分别 `torch.autograd.grad(L_seg, encoder_params, retain_graph=True)` 与 `torch.autograd.grad(L_side, encoder_params)`；**未调用 `backward()` 或 optimizer**。
- 参数范围：共享 Encoder 唯一参数对象（64 个 tensor，19,881,184 个元素；按 `id(param)` 去重，未重复统计 decoder 中的 encoder 别名）。
- 全局范数：对所有 tensor 的元素平方和开方（FP64 聚合），不是逐 tensor 范数相加。
- 参数未变性：诊断前后逐张量 `torch.equal` 比较，**`CHANGED_PARAMS = 0`**。

## 4. 全局梯度指标（8 个 Batch）

| 指标 | 均值 | 中位数 | 最小值 | 最大值 |
|---|---|---|---|---|
| `\|grad(L_seg)\|` | 0.2937 | 0.3142 | 0.1676 | 0.3698 |
| `\|grad(L_side)\|` | 0.04869 | 0.003001 | 0.0006136 | 0.3657 |
| `\|grad(0.1×L_side)\|` | 0.004869 | 0.0003001 | 6.136e-05 | 0.03657 |
| 总梯度范数（`L_seg+0.1L_side`） | 0.2958 | 0.3144 | 0.1676 | 0.3776 |
| Side/Seg 范数比 `r` | 0.01361 | 0.0008330 | 0.0003661 | 0.1011 |
| 余弦相似度 `c` | 0.1959 | 0.2181 | -0.07257 | 0.3981 |
| 合成梯度变化 `q` | 1.0057 | 1.0003 | 0.99997 | 1.0444 |

**负余弦 Batch 数：1 / 8**（Batch 0，`c=-0.0726`）。

**离群 Batch 6**（seed 48）：`L_side=0.01245`（其余 Batch 均 ≤0.00053）、`\|grad(L_side)\|=0.3657`、`r=0.1011`、`q=1.0444`。该 Batch 主导了均值：剔除后 `r` 均值 `0.001105`、中位数 `0.000457`；`q` 均值 `1.000`（范围 `0.99997–1.001`）。因此**报告结论以中位数为主，均值仅作参考**。

逐 Batch（`r` / `c` / `q`）：

| Batch | seed | 样本数 | `L_side` | `r` | `c` | `q` |
|---|---|---|---|---|---|---|
| 0 | 42 | 5 | 2.558e-04 | 0.000457 | -0.0726 | 0.99997 |
| 1 | 43 | 5 | 4.924e-04 | 0.003177 | 0.1237 | 1.0004 |
| 2 | 44 | 5 | 2.423e-04 | 0.000423 | 0.1024 | 1.0000 |
| 3 | 45 | 5 | 2.165e-04 | 0.000366 | 0.0004 | 1.0000 |
| 4 | 46 | 5 | 1.955e-04 | 0.000418 | 0.3270 | 1.0001 |
| 5 | 47 | 5 | 5.015e-04 | 0.001209 | 0.3758 | 1.0005 |
| 6 | 48 | 5 | 1.245e-02 | 0.1011 | 0.3981 | 1.0444 |
| 7 | 49 | 5 | 5.293e-04 | 0.001687 | 0.3126 | 1.0005 |

## 5. Encoder 分层结果

Stage 编号来自 `encoder.stages.{i}`（i=0 为最浅层/全分辨率，i=7 为最深/最低分辨率）。

| Stage | 参数量(tensor) | seg 梯度中位 | 加权 Side 梯度中位 | `r` 中位 | `r` 均值 | `c` 中位 | 负余弦批次数 |
|---|---|---|---|---|---|---|---|
| 0 | 8 | 0.0235 | 2.95e-05 | 0.001158 | 0.00796 | -0.103 | 5/8 |
| 1 | 8 | 0.0244 | 3.39e-05 | 0.001330 | 0.0134 | 0.058 | 4/8 |
| 2 | 8 | 0.0462 | 5.15e-05 | 0.001100 | 0.0137 | 0.154 | 3/8 |
| 3 | 8 | 0.0848 | 8.81e-05 | 0.000977 | 0.0145 | 0.218 | 3/8 |
| 4 | 8 | 0.167 | 1.70e-04 | 0.000892 | 0.0144 | 0.222 | 1/8 |
| 5 | 8 | 0.213 | 2.02e-04 | 0.000808 | 0.0136 | 0.222 | 1/8 |
| 6 | 8 | 0.108 | 5.77e-05 | 0.000547 | 0.0113 | 0.253 | 2/8 |
| 7 | 8 | 0.0464 | 2.57e-05 | 0.000549 | 0.0115 | 0.247 | 2/8 |

解读：
- 加权 Side 梯度绝对量在 **Stage 4–5 最大**，但这是由该处 seg 梯度同样最大所致；相对比例 `r` 在各 Stage 均为约 0.05%–0.15%（中位数），Stage 间差异不大。
- **浅层 Stage 0–1 方向最不一致**：余弦中位数为 `-0.10` / `0.06`，负余弦批次达 5/8、4/8。提示 SideLoss 在浅层的梯度与主分割存在局部冲突。
- 中深层 Stage 3–6 余弦稳定为正（中位 `0.22–0.25`），是 SideLoss 与分割任务较协同的区域。

## 6. Side Head 梯度

| 参数组 | 均值 | 中位数 | 最小值 | 最大值 |
|---|---|---|---|---|
| `side_head.conv.weight` | 0.003772 | 0.001074 | 7.477e-04 | 0.02272 |
| `side_head.conv.bias` | 4.621e-04 | 1.760e-05 | 2.119e-06 | 3.557e-03 |
| Side Head 合计范数 | 0.003807 | 0.001074 | 7.503e-04 | 0.022998 |

- Side Head 梯度绝大部分由 `conv.weight` 贡献，`bias` 通常小 1–2 个数量级（Batch 6 除外）。
- Side Head 接收的是**最终 decoder 特征图**（`decoder.stages[-1]` 输出，经 1×1 Conv 得 2 通道）；其梯度先回传至 decoder 末端，再经 decoder 与 Encoder 的主干共享路径传到 Encoder。

## 7. Side 有效监督比例

| 指标 | 均值 | 中位数 | 范围 |
|---|---|---|---|
| 有效病例数 / 总病例（每 Batch 5） | 5.0 / 5 | 5.0 / 5 | 5–5 |
| 有效像素数 / Batch | 180,958 | 177,998 | 143,207–237,770 |
| Left 监督像素（ID1+ID2） | 93,135 | 94,445 | 71,916–122,655 |
| Right 监督像素（ID3+ID4） | 87,823 | 86,573 | 66,968–115,115 |

- 8 个 Batch 全部 40 例均有有效 Side 标签，**无空 Batch**；Left/Right 像素比例约 `51.5% / 48.5%`，基本平衡。
- Dataset507 中 ID9→内部 ID8 的编码不影响 SideLoss（Side 仅取原始 ID1–4）。

## 8. 梯度传播路径（代码级证据）

- `HETPSMPlainConvUNet.forward_with_side()`（`het_psm_unet.py:38-47`）用 forward hook 捕获 `decoder.stages[-1]` 输出，送入 `side_head`。因此 **Side Loss 不经过 `decoder.seg_layers`，但经过 `decoder` 主干与共享 Encoder**。
- `HETPSMBase._run_train_step()`（`mid_trainer.py:75-110`）对 `self.network.parameters()` 统一 `backward()` 并统一 `clip_grad_norm_(..., 12)`；即两路 Loss 合成后共享同一梯度裁剪，无独立裁剪。
- 结论：**梯度传播路径存在**，但终点 checkpoint 上实际梯度规模很小（`r` 中位约 0.08%）。路径存在 ≠ 贡献足够大。

## 9. 局限

1. **终点快照而非历史。** 本诊断在 Epoch 300 的最终 checkpoint 上做，`L_side` 已收敛到约 `1e-4`–`1e-2`。它不能代表训练早期（如 Epoch 0–50，`L_side≈1.4`）的 SideLoss 梯度贡献；早期权重影响可能显著更大。
2. **样本量小。** 仅 8 个 Batch（40 例），且 Batch 6 为离群点；均值不稳定，应以中位数与逐 Batch 范围为主。
3. **随机增强。** Batch 由真实训练增强管线生成；虽固定 seed，但不同 nnU-Net/库版本可能产生细微差异，绝对数值不应视为逐位可复现。
4. **无历史梯度记录。** 训练日志只记录 `train_loss`、`l_seg`、`l_side` 的标量，未记录梯度范数；无法从 checkpoint 还原 300 Epoch 期间的实际梯度贡献。
5. **未覆盖全参数。** 本报告聚焦共享 Encoder 与 Side Head；Decoder 独立参数与 seg head 的梯度未列入核心表。
6. **余弦的尺度敏感性。** 在梯度近乎正交且模长很小时，余弦的绝对值意义有限；应结合 `r` 与 `q` 一起解读。

## 10. 对 0.1 权重及消融的判断

| 问题 | 判断 |
|---|---|
| SideLoss 是否对 Encoder 有明显梯度贡献？ | **在终点 checkpoint 上不明显**：`r` 中位约 0.08%，`q` 中位约 1.0003。仅个别 Batch（Batch 6）达到 10%。 |
| 是否与主分割 Loss 冲突？ | **整体不冲突**（全局余弦中位 0.22、仅 1/8 为负）；但**浅层 Stage 0–1 存在局部冲突**（负余弦 5/8、4/8）。 |
| 哪些 Encoder 层受影响最大？ | 按绝对加权梯度：**Stage 4–5**；按方向一致性：**Stage 3–6** 最协同；浅层 Stage 0–2 最不稳定。 |
| 0.1 是否过弱或过强？ | **终点上偏弱**，但证据强度有限；“过强”无证据。不能据此断言上调一定改善。 |
| 是否值得进入 0/0.05/0.10/0.20 敏感性实验？ | **值得，但需改进设计**：见下。 |

**推荐敏感性实验设计（需人工批准后另立项）：**
- 四组权重 `0`、`0.05`、`0.10`、`0.20`，同一 Dataset507、同一 fold=all、同一 300-Epoch 调度与随机种子。
- 关键补充：在**训练早期固定 checkpoint**（如 Epoch 10/25/50）做与本次相同的 8-Batch 梯度归因，比较不同权重下 `r`、`c`、`q` 随训练阶段的演变；否则仅终点比较会因 `L_side` 已收敛而低估差异。
- 评价终点应回到项目的 Early-Trimester Card Axis 指标，而非中孕分割 Dice，避免把“中孕 SideLoss 收敛”误当成“早孕迁移收益”。
- 由于本诊断显示浅层存在局部冲突，若开展实验，建议**同时监控 Stage 0–2 的余弦**，判断增加权重是否加剧浅层冲突。

## 11. 附：未改变状态的验证

- 模型加载后与诊断结束逐张量比较：`torch.equal` 全部为真，`CHANGED_PARAMS = 0`。
- 未执行 `optimizer.step()`、`scheduler.step()`、`backward()` 或 checkpoint 保存。
- 临时脚本仅位于 `/tmp`，本报告为唯一新增项目文件。
