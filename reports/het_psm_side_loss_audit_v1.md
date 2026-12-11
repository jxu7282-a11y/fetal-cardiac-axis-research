# HET-PSM Side Loss 历史训练审计 v1

**审计日期：** 2026-12-08  
**范围：** HET-PSM 中孕期 B1 预训练（300 epochs），只读  
**主问题：** 判断 `L_total = L_seg + 0.1 * L_side` 中 Side Loss 的历史行为及权重 `0.1` 的合理性。  
**结论强度：** 代码与归档元数据可核；Side Loss 数值曲线、损失占比和训练期梯度贡献不可核。

---

## 1. 审计结论

1. **无法判定 Side Loss 是否正常收敛。** 指定的历史日志
   `local/het_psm/logs/hetpsm_mid_fold_all.log` 不存在，`local/het_psm/logs`
   目录也不存在。因此无法提取首个/末个 Epoch、最小/最大值、中位数或前期/中期/后期变化。
2. **无法可靠计算 Side Loss 加权后的实际贡献。** 训练代码在内存中计算
   `L_seg` 和 `L_side`，但 nnUNet logger 只保存合成后的 `train_losses`；
   Side Loss 只额外打印每 epoch 的“批次均值”，`L_seg` 没有被记录。
   不能用 `0.1 * L_side / L_total` 作贡献比例，因为 nnUNet 的 Dice Loss
   可以为负，比例没有稳定解释。
3. **梯度路径存在，实际贡献无历史证据。** Side head 接在最终 decoder
   特征上；`L_side` 通过该特征反向传播，必然经过 decoder 并到达共享 encoder。
   它与 `L_seg` 的梯度在单次 `backward()` 中相加，随后对全部网络参数统一
   `clip_grad_norm_(..., 12)`。但没有保存实际梯度范数、两路梯度贡献或
   `L_seg` 历史记录；checkpoint 也不保存训练期梯度。
4. **不能据现有证据把 `0.1` 判为明显过弱或过强。** 唯一可核的最终任务对照显示：
   HET-PSM 相对 E3（同一 encoder-only 迁移、无 side 监督）的 Full Angle MAE
   在 Internal 为 `3.636° vs 3.647°`（Δ `−0.0108°`，95% CI
   `[−0.1957°, +0.1702°]`），External 为 `3.648° vs 3.693°`
   （Δ `−0.0448°`，95% CI `[−0.1778°, +0.0732°]`），均不显著。
   这只能说明当前配置没有可检测的最终任务增益，**不能定位为权重过小或过大**。
5. **暂不建议直接开展 `0.05 / 0.2` 两组消融。** 应先补齐每个 epoch 的
   `L_seg`、`L_side`、合成总损失及梯度归因记录，并明确预注册的判别指标。
   否则消融即使跑完，也只能得到新的终点数值差，仍无法回答“Side Loss 是否
   实际作用于 encoder、最优权重在哪里”。

---

## 2. Side Loss 变化情况

### 2.1 数据可用性

| 项目 | 结果 |
|---|---|
| 指定日志 | **缺失：** `local/het_psm/logs/hetpsm_mid_fold_all.log` |
| 日志父目录 | **缺失：** `local/het_psm/logs` |
| Checkpoint | 存在 |
| Checkpoint SHA256 | `5900ae4166379861b36fef8eec351e5f0aacd07a472fee08bd71292fbebd5b30`（与预期一致） |
| Checkpoint `current_epoch` | `300` |
| Checkpoint 中的 logger 键 | `train_losses`, `val_losses`, `lrs`, `mean_fg_dice`, `ema_fg_dice`, `dice_per_class_or_region`, 时间戳 |
| 是否含 `loss_side` / `loss_seg` / 梯度字段 | **否** |

归档 `experiments/HET_PSM/config.json` 将日志位置记为
`local/het_psm/mid_pretraining/logs/hetpsm_mid_fold_all.log`，与本轮指定的
日志路径不同。按本轮规则，不读取或替代该路径，也不搜索其他日志目录。

### 2.2 请求的统计

| 统计项 | 值 |
|---|---|
| 首个 Epoch 的 Side Loss | 不可得 |
| 最后一个 Epoch 的 Side Loss | 不可得 |
| 最小值 / 最大值 / 中位数 | 不可得 |
| 前期 / 中期 / 后期变化 | 不可得 |
| 明显震荡、异常或提前收敛 | 无法判断 |

**不得用 checkpoint 的 `train_losses` 代替 Side Loss。** 该序列是
`L_seg + 0.1 * L_side` 的合成训练损失；其值可从 `0.8940` 下降到约
`−0.8985`，但 Dice Loss 可为负，故既不能视为“总损失已收敛”，也不能反推
Side Loss 曲线。

---

## 3. 加权 Loss 贡献及计算依据

### 3.1 日志口径

`mid_trainer.py::_run_train_step` 返回：

```text
loss       = l_seg + 0.1 * l_side
loss_seg   = l_seg
loss_side  = l_side
```

但 `HETPSMBase.on_train_epoch_end` 先调用 nnUNet 基类，基类只把
`outputs["loss"]` 聚合并记录为 `train_losses`。随后 HET-PSM 额外打印：

```text
side membership loss (mean over batches): ...
```

`loss_seg` 虽然被放入每个 batch 的返回值，却从未写入日志或 logger。

### 3.2 可否推导 `L_seg`

**不能可靠推导。** 即使假设 Side Loss 的 epoch 打印值可读：

- `L_seg` 应由每批 `L_total - 0.1 * L_side` 的**同批次**记录得到，再按与
  nnUNet 相同的 epoch 聚合方式汇总；
- 现有 `L_side` 打印是每批值的未加权均值，而 `L_total` 是 nnUNet
  collate/mean 后的 epoch 均值，两者聚合口径不一定相同；
- nnUNet 的 Dice Loss 可为负，`0.1 * L_side / L_total` 可能异常放大或改变符号；
- 因此仅凭“总损失”和“Side Loss 批次均值”推导的差值不是可审计的 `L_seg`。

### 3.3 结论

| 项目 | 可用性 |
|---|---|
| `L_total` 历史 | checkpoint 中可用（300 点，合成值） |
| `L_seg` 历史 | **未记录** |
| `L_side` 历史 | 指定日志缺失；代码只打印批次均值，未写入 logger |
| 同批次、同聚合方式的 `L_total / L_seg / L_side` | **不完整** |
| Side Loss 加权贡献 | **不可计算** |

**数据缺口：** 需要原始 epoch 日志，且日志必须同时包含同口径的 `loss_seg`、
`loss_side` 和 `loss`。仅有合成总损失或仅有一个 Side Loss 打印值都不足。

---

## 4. Encoder 梯度传播路径与证据限制

### 4.1 结构路径

| 问题 | 代码事实 |
|---|---|
| Side Head 接在哪一层？ | 接在 `PlainConvUNet` **最后一个 decoder stage 的输出特征**上；运行时读取该 stage 的 `out_channels=32`，经 `1×1 Conv2d(32→2)` 生成 left/right logits。 |
| Side Loss 是否通过 Decoder 传至 Encoder？ | **是。** 捕获的最终 decoder 特征位于 decoder 计算图中；`masked_side_bce` 的梯度沿该特征反传，经过 decoder 并到达共享 encoder。 |
| 是否与 Segmentation Loss 共享 Encoder 梯度？ | **是。** 同一次前向中 `seg_out` 与 side logits 都来自同一 encoder/decoder；两路损失相加后一次 `backward()`，encoder 接收两路梯度之和。 |
| 梯度裁剪是否统一执行？ | **是。** `loss.backward()` 后对 `self.network.parameters()` 执行一次 `clip_grad_norm_(..., 12)`；没有分别裁剪两路损失。 |
| 是否保存实际梯度范数或梯度贡献？ | **否。** 未见 `grad_norm`、梯度分解、两路 cosine/范数比或逐层梯度记录。 |

### 4.2 关键区分

**“梯度传播路径存在”不等于“Side Loss 对 Encoder 的实际梯度贡献足够大”。**

Side 分支的总参数只有 66 个，且监督仅覆盖中孕期 `ID 1,2 / 3,4` 的心脏像素，
其他标签（包括胸腔、胸椎等）全部被 mask。该结构使 Side Loss 的梯度能够影响
encoder，但其实际幅度、是否被 Segmentation Loss 淹没、是否只塑造局部特征，
均需要训练期测量。现有 checkpoint 只能证明网络最终权重，无法还原训练过程中
两路损失的逐层梯度贡献。

### 4.3 迁移环节

早孕期 B2 **只迁移 encoder**；中孕期 decoder、分割头和 side head 均不迁移。
因此即使 side 监督改变了中孕期 encoder，B2 的收益也只能通过这部分 encoder
权重体现。现有归档对照（HET-PSM vs E3）已覆盖该终点，但没有提供“side 梯度是否
真正改变 encoder 表征”的中间证据。

---

## 5. 对 `0.1` 权重的判断

### 5.1 现有证据能支持什么

- **没有证据表明 `0.1` 明显过弱。** Side Loss 曲线缺失，无法证明它过早饱和、
  梯度消失或被总损失淹没。
- **没有证据表明 `0.1` 明显过强。** 没有观察到 Side Loss 主导训练、分割指标
  崩塌或早孕终点显著恶化；HET-PSM 的 Full Angle 与 E3 差异均不显著。
- **最终任务层面没有可检测增益。** Internal / External 的 HET-PSM vs E3
  配对 Bootstrap 95% CI 均跨 0；这既不能证明 `0.1` 无效，也不能证明更小或更大
  的权重会更好。

### 5.2 因而不能得出的结论

不能把“HET-PSM 相对 E3 不显著”直接解释为“`0.1` 太小”，因为差异可能来自：

- side 监督本身对可迁移 encoder 表征没有额外价值；
- `0.1` 使 Side Loss 的梯度贡献过小；
- side 目标只覆盖左右心腔像素，监督范围过窄；
- 中孕与早孕标签/域差异使该先验不可迁移；
- 单次训练和有限样本使终点差异无法分辨。

在没有 Side Loss 曲线、梯度统计和同口径组件损失的情况下，**不能把 `0.1`
判定为过强或过弱，也不能强行给出最优值。**

---

## 6. 对 `0.05 / 0.2` 消融实验的建议

### 6.1 当前建议

**暂缓直接开展两组消融。** 先补做一次低成本的只读/记录层面的可观测性修复，
再进行预注册的权重消融；否则无法解释消融结果。

### 6.2 建议的最小前置条件

后续若获准训练，至少应记录：

1. 每个 epoch 的 `L_seg`、`L_side`、`L_total`，并明确三者是否为同批次、
   同聚合口径；
2. 每个 epoch 的全局梯度范数，以及 `L_side` 单独反传与
   `L_seg + 0.1 * L_side` 合成反传在 encoder 上的梯度范数/余弦相似度
   （或等价的梯度归因指标）；
3. Side 分支的有效像素比例、有效病例数和输出校准情况，避免把“损失下降”
   误读为“表征改善”；
4. 早孕期最终终点仍以 Full Angle MAE 为主，并按临床有效 N 和失败原因报告；
5. 预注册 `0.05 / 0.1 / 0.2` 的比较规则，避免用同一批外部数据反复选权重。

### 6.3 消融是否有充分依据

| 方案 | 当前判断 |
|---|---|
| 测试 `0.05` | **依据不足。** 没有证据表明 `0.1` 过强；降低权重缺乏可检验的动机。 |
| 测试 `0.2` | **依据不足。** 没有证据表明 `0.1` 过弱；提高权重可能放大未量化的 side 梯度，但当前无法预测收益。 |
| 保持 `0.1` | 可作为当前历史配置继续引用，但不应表述为“已证明最优”。 |

如果后续必须优先选一组，建议先做 **梯度可观测性 + 一个预注册的权重扫描**，
而不是仅凭终点差异盲试 `0.05 / 0.2`。只有在确认 Side Loss 对 encoder 的梯度
贡献具有可测变化后，权重消融才具备科学解释力。

---

## 7. 审计边界与缺失文件

- 本轮未训练、未推理、未执行额外 GPU 反向传播、未修改权重或历史结果。
- 指定日志缺失，未用其他目录的日志替代。
- 未读取或改写原始数据；未改变 GT、Fold、Manifest 或 checkpoint。
- 仅新增本报告，未生成 CSV、JSON、PNG、PDF、Notebook 或审计脚本。
- `experiments/HET_PSM/config.json` 记录的日志路径与本轮指定路径不同；该差异
  已作为审计发现记录，不据此推断历史训练失败。
- 项目强制文档中可选的原始数据合同 `cardiac_axis_data_contract_v1.yaml`
  **缺失**；本轮未臆造其内容，且该缺失不影响本次损失审计结论。
- 一次对 HET-PSM 目录的受限文本检索意外命中了未列入本轮白名单的
  `experiments/HET_PSM/results/mechanism_audit/` 索引行；这些命中值**未用于**
  本报告的任何统计、判断或结论，仅在此披露检索边界。

**最终判断：** 现有记录只能支持“Side Loss 的代码路径和最终任务阴性结果可核”，
不足以支持“Side Loss 已正常收敛”“`0.1` 的实际贡献足够”或“`0.1` 应调整”。
在补齐同口径损失和梯度记录前，`0.05 / 0.2` 消融不应被视为已有充分依据。
