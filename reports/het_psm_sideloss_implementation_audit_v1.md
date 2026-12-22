# HET-PSM SideLoss 实现审计 v1

**日期：** 2026-12-12  
**范围：** B1 中孕预训练与 B2 早孕 encoder-only 微调的只读实现审计。  
**性质：** 未训练、未推理、未使用 GPU、未修改代码/配置/GT/Fold/checkpoint；未执行 Git 操作。

## 1. 审计结论

1. **`L_side` 是逐像素 Masked BCE，没有任何连通性、闭运算、连通域或拓扑约束。** ID1+ID2 只是二值目标上的标签合并；左右侧目标可以任意空间不连通。
2. **`L_side` 不会要求早孕 ID4/ID5 连通，也不会进入早孕微调。** 早孕网络被显式禁止携带 `side_head`，没有 side loss；仅 encoder 权重被迁移。
3. **当前 0.1 没有被证明为最优，也没有足够证据证明它“合理”。** 现有证据只说明辅助项在训练后段变得很小，以及最终 Full Angle 与 E3/E0 无显著差异；这不能反推 0.1 是合适权重，更不能证明左右侧监督的迁移价值为零。
4. **值得做小规模权重敏感性实验，但前提是先补齐梯度归因和可观测中间结果。** 优先做 `0 / 0.05 / 0.10 / 0.20` 的单变量中孕预训练对照，而不是直接进入五折调参。
5. **最小可行下一阶段：** 固定其余训练协议，只改变 side 权重；每个设置记录 `L_seg`、`L_side`、加权贡献、encoder/side-head 梯度范数与早孕五个 fold 的同一 UID 配对终点。先跑 1 个 fold 的机制筛选，再决定是否扩到五折。

## 2. 准确实现：网络、标签与 Loss

### 2.1 Side Head 的位置与输出

| 项目 | 实际实现 |
|---|---|
| 网络 | `HETPSMPlainConvUNet`，继承 `PlainConvUNet` |
| 接法 | 对 `decoder.stages[-1]` 注册 forward hook，捕获最终 decoder stage 输出 |
| 输入特征 | 最后一层 decoder 特征，**全分辨率**、32 通道（运行日志：`final decoder channels=32`） |
| Side Head | `1×1 Conv2d(32→2)`，仅 66 个参数 |
| 输出 | 2 通道 logits：channel 0 = Left，channel 1 = Right，尺寸与分割输出同分辨率 |
| 与分割头关系 | 不修改、不包裹分割头；`network(x)` 仍返回原 nnUNet deep-supervision 输出；side logits 仅由 `forward_with_side()` 额外返回 |

代码位置：`experiments/HET_PSM/het_psm_unet.py:20-48`、`experiments/HET_PSM/side_membership.py:38-69`。

> 术语说明：报告/摘要中的“final decoder feature”在实际代码里是**最后一个 decoder stage 的卷积输出**，位于该 stage 的 1×1 分割头之前；不是把分割 logits 再送入 side 头。

### 2.2 标签映射

| 中孕原始标签 | 语义 | Side target |
|---:|---|---|
| 1 | 左心房 | Left = 1 |
| 2 | 左心室 | Left = 1 |
| 3 | 右心房 | Right = 1 |
| 4 | 右心室 | Right = 1 |
| 0、5、6、7、8、9 | 背景/胸椎/胸腔/心内缘/未知/室间隔 | 忽略（valid=0） |

实现为：

```python
left  = (label == 1) | (label == 2)
right = (label == 3) | (label == 4)
valid = left | right
target = stack([left, right]) * valid
```

代码位置：`experiments/HET_PSM/side_membership.py:34-35, 83-96`；测试 `tests/test_side_membership.py:23-58` 明确验证 1/2→Left、3/4→Right，5–9 不泄漏。

**重要区分：** 中孕 ID4 是右心室，不是“右侧心脏区域”；早孕 ID4 才是左侧心脏。两个标签空间不能按数字直接类比。

### 2.3 Side Loss 公式

对每个病例 \(b\)，有效像素集合为 \(V_b=\{(i,j): y^{L}_{ij}+y^{R}_{ij}>0\}\)。实现等价于：

\[
L_{side,b} = \frac{1}{|V_b|}\sum_{(i,j)\in V_b}
\left[
\operatorname{BCE}(\hat y^{L}_{ij}, y^{L}_{ij})+
\operatorname{BCE}(\hat y^{R}_{ij}, y^{R}_{ij})
\right]
\]

其中 BCE 为 `binary_cross_entropy_with_logits(..., reduction="none")`；无效像素先乘 0。然后：

\[
L_{side} = \frac{1}{|\{b: |V_b|>0\}|}\sum_{b: |V_b|>0} L_{side,b}
\]

- 每个有效像素同时监督两个通道：左像素的 Right 目标为 0，右像素的 Left 目标为 0。
- 无任何 1–4 像素的病例不产生梯度；整个 batch 都没有有效像素时返回可微零，不产生 NaN。
- 没有类别权重、focal、Dice、边界 Loss、连通性 Loss 或形态学操作。

代码位置：`experiments/HET_PSM/side_membership.py:99-132`。

### 2.4 总 Loss、权重位置与梯度裁剪

实际训练步为：

```python
seg_out, side_logits = net.forward_with_side(data)
l_seg = self.loss(seg_out, target)          # nnUNet DC+CE + deep supervision，保持原实现
l_side = masked_side_bce(side_logits, full_resolution_target(target))
loss = l_seg + 0.1 * l_side
loss.backward()
clip_grad_norm_(self.network.parameters(), 12)
optimizer.step()
```

- 权重定义：`SIDE_WEIGHT = 0.1`，类属性 `HETPSMBase.side_weight = SIDE_WEIGHT`。
- 求和位置：`mid_trainer.py:93`。
- 代码位置：`experiments/HET_PSM/mid_trainer.py:16, 39, 70-104`。
- 裁剪：对 `self.network.parameters()` **统一裁剪**，不是在两个 Loss 上分别裁剪。

## 3. 连通性问题的准确回答

| 问题 | 结论 | 依据 |
|---|---|---|
| ID1+ID2 合并为 Left 是否只是辅助标签合并？ | **是。** 只在 side target 构造中做布尔 OR；原分割 0–9 类别、原 `L_seg`、原分割头均不变 | `side_membership.py:91-96`；`mid_trainer.py:90-93` |
| 是否有闭运算、连通域约束或拓扑 Loss？ | **没有。** 代码中没有 morphology、connectedComponents、clDice、topology 或边界项 | `side_membership.py` 全文；`mid_trainer.py` 训练步 |
| 合并后的左右 Mask 是否允许空间不连通？ | **允许。** 逐像素 BCE 不关心连通性；即使一侧有多个互不相连的岛，也只按像素独立计 Loss | `side_membership.py:115-126` |
| Side Loss 是否要求左心房与左心室直接连接？ | **不要求。** 两部分只是共享同一 Left 通道的二值目标，不构造连接、不要求相邻 | 同上 |
| 早孕微调时 Side Loss 是否关闭？ | **关闭。** `nnUNetTrainer_HETPSMEarly` 是普通 `PlainConvUNet`，没有 `side_head`，没有 side loss，并显式拒绝带 side head 的网络 | `early_trainer.py:1-6, 74-89` |
| 是否迁移 Side Head？ | **不迁移。** 只复制 encoder；mid decoder 与 side head 全部丢弃 | `encoder_transfer.py:41-118`；`early_trainer.py:47-61` |

**结论：本实现不存在任何“强制连通性约束”，也不会让早孕 ID4/ID5 必须连通。** 若未来在 side head 上加 topology/clDice 或形态学闭运算，才是另一类方法；当前版本没有这些机制。

## 4. 梯度与迁移机制

### 4.1 Side Loss 更新哪些参数？

计算图路径为：

```text
side logits -> side_head.conv (2×32×1×1)
            -> decoder.stages[-1] 的最终特征
            -> decoder 各层（含 transpconvs）
            -> encoder 各级（含 bottleneck）
```

因此 `L_side` 会更新：

- `side_head.conv.weight/bias`；
- decoder 的所有参数（通过最后一层特征反向传播）；
- encoder 的所有参数（通过与 decoder 共享的计算图）。

它**不会**直接更新 `decoder.seg_layers` 的 1×1 分割头参数，因为 side logits 不经过这些层；但这些分割头仍由 `L_seg` 更新。

### 4.2 是否通过共享 Encoder 影响主分割网络？

**是，路径存在。** `L_side` 的梯度会沿 decoder 回到 encoder，再与 `L_seg` 的梯度在 encoder 参数上相加。当前代码使用一次 `loss.backward()`，两个 Loss 共享同一计算图和同一组 encoder 参数。

但必须区分：

- **路径存在**：已由代码结构和单元测试确认；
- **实际贡献大小**：当前历史日志**没有记录** encoder 上的 `‖∇L_side‖`、`‖∇L_seg‖`、余弦相似度或分层梯度，不能仅凭 `L_side` 标量推断；
- **不能从 checkpoint 还原训练期间的逐 epoch 梯度贡献**。

### 4.3 中孕主分割 Loss 是否完整保留？

**是。** `l_seg = self.loss(seg_out, target)` 仍调用 nnUNet 默认 DC+CE + deep supervision；side 项是额外相加，没有替换、缩放或屏蔽主分割 Loss。`seg_out` 仍由原始网络前向产生。

### 4.4 早孕迁移是否只加载 Encoder？

**是。** `transfer_encoder_weights()` 只复制 `encoder.*` 和别名 `decoder.encoder.*`；早孕 decoder、`transpconvs`、7 个分割头全部保持新初始化。迁移后还做三项断言：

1. 所有 encoder 条目等于中孕值；
2. decoder/seg 条目未被修改；
3. side head 未被写入。

早孕网络本身由 `build_network_architecture()` 显式拒绝 `side_head`。历史审计记录为 256 个 encoder state_dict 项 / 64 个唯一张量；decoder/seg 140 项未改动。

### 4.5 现有日志能否支持 SideLoss 实际梯度贡献判断？

**不能。** 现有日志只记录：

- 每个 epoch 的 `side membership loss (mean over batches)`；
- 常规 `train_loss`、`val_loss`、pseudo Dice。

没有记录：

- `L_seg` 与 `L_side` 分开的逐 batch 值（只有 side 标量被输出）；
- encoder / decoder / side-head 的梯度范数；
- 两个 Loss 在 encoder 上的梯度余弦或投影；
- 梯度裁剪前后的范数；
- 分层（浅/中/深）梯度。

因此：

- 可以判断 `L_side` 的**标量收敛**；
- 不能判断它对 encoder 的**实际梯度贡献是否足够大**；
- 不能从最终 checkpoint 反推历史梯度贡献。

## 5. 历史日志与 Side Loss 数值

指定路径 `local/het_psm/logs/hetpsm_mid_fold_all.log` **不存在**。实际训练日志为：

`local/het_psm/mid_pretraining/logs/hetpsm_mid_fold_all.log`

同一 run 的训练日志为 `.../fold_all/training_log_2026_11_27_02_43_10.txt`。本报告使用实际存在的 `hetpsm_mid_fold_all.log`，并保留路径差异记录。

从 300 个 epoch 解析：

| 统计 | 数值 |
|---|---:|
| 首 epoch `L_side` | 1.4009 |
| 末 epoch `L_side` | 0.0009 |
| 最小值 | 0.0004 |
| 最大值 | 1.4009 |
| 中位数 | 0.00875 |
| 前 50 epoch 均值 | 0.1971 |
| 51–150 epoch 均值 | 0.0208 |
| 151–250 epoch 均值 | 0.0072 |
| 最后 50 epoch 均值 / 最大 | 0.00160 / 0.0099 |

变化形态：前 4 个 epoch 从 1.4009 快速降到 0.7554；随后持续下降并在约第 50 epoch 后进入低值平台。逐 epoch 有 134 次上升、158 次下降，但最大单步上升仅 0.0495（第 69 epoch），属小波动，不是发散。**结论：`L_side` 正常收敛，后段已很小，但不是严格单调下降。**

### 5.1 加权贡献

按 `0.1 × L_side` 计算：

| epoch | `L_side` | `0.1×L_side` |
|---:|---:|---:|
| 0 | 1.4009 | 0.1401 |
| 10 | 0.1567 | 0.0157 |
| 50 | 0.0065 | 0.00065 |
| 100 | 0.0138 | 0.00138 |
| 200 | 0.0048 | 0.00048 |
| 299 | 0.0009 | 0.00009 |

**口径警告：** 归档表 `experiments/HET_PSM/results/mechanism_audit/b1_loss_milestones.csv` 的 `side_to_seg_ratio` 实际用 `weighted_side / |train_loss|` 计算，而 `train_loss` 是 `L_seg + 0.1L_side` 的总 Loss，不是 `L_seg`。因此该列不能解释为“Side 占分割 Loss 的比例”。本报告只使用 `0.1×L_side` 的绝对量级，不重复该比值结论。

### 5.2 数据与元数据不一致（必须记录）

- 运行脚本为 `local/het_psm/mid_pretraining/run_mid.sh`，命令为 `nnUNetv2_train 503 2d all -tr nnUNetTrainer_HETPSMMid -p nnUNetPlansFrom501`。
- `debug.json` 记录 `dataset_json.labels = {0,...,9}`、`numTraining=890`，但 trainer 的 `initialize()` 要求连续 `0–8`，否则抛错。
- 实际训练成功完成 300 epoch；checkpoint 的 7 个分割头均为 **10 类输出**，side head 为 2 通道。
- 这说明运行时的 `dataset_json` 与当前审计看到的 Dataset503 元数据/CUDA guard 存在版本或路径差异；**无法仅凭现有文件确定训练时 ID9 是否被重编码为内部 8**。

因此本报告对映射的可确证结论只限于代码中的显式规则：

```text
原始 1,2 -> Left；原始 3,4 -> Right；其余忽略
```

若训练时实际使用 Dataset507 的 `ID9→8` 编码，则 ID8（内部）可能对应原始 ID9；但这不能从当前 Dataset503 元数据直接推出。**这一点应作为独立复现前置检查，不应在未核对原始预处理版本前继续调参。**

## 6. 权重合理性判断

### 6.1 0.1 是否“明显过弱”或“明显过强”？

- **不能判定为明显过弱。** `L_side` 在早期从 1.4 降到 0.17 量级，说明辅助任务确实可学；但后段标量很小，等价于对 encoder 的后段更新可能很弱。由于没有梯度记录，不能把“标量小”直接等同于“梯度贡献小”。
- **不能判定为明显过强。** 最终 HET-PSM 与 E3/E0 的 Full Angle 差异均不显著（Internal HET vs E3 `−0.0108°`，External `−0.0448°`；CI 均跨 0），没有观察到明显负迁移。但这只是 0.1 一个点的结果，不能证明更高权重不会伤害主分割。
- **0.1 是历史默认值，不是经实验选出的最优值。** 现有证据不足以支持“保持 0.1 最优”的强结论。

### 6.2 0、0.05、0.10、0.20 的设计价值

| 权重 | 能回答的问题 | 主要风险 |
|---:|---|---|
| 0 | 无 side 监督的中孕预训练基线；分离“side 监督”与“中孕数据/encoder 迁移”的贡献 | 与 E3 的差异还包含训练随机性；必须同 seed/同计划 |
| 0.05 | 低权重是否足以注入左右先验而少干扰主分割 | 可能因后段 `L_side` 已很小而几乎等同 0；需要梯度证据 |
| 0.10 | 复现历史设置，作为对照锚点 | 只有单点，无法知道曲线形状 |
| 0.20 | 更强辅助监督是否改善 encoder 的左右结构表征 | 可能压过主分割，尤其当 `L_seg` 为负 Dice 项、量级变化时；必须监控分割 Dice 与 Full Angle |

仅调权重**不能单独检验“左右侧解剖监督的迁移价值”**，因为：

- 权重改变的是同一目标函数的强度，不改变监督对象；
- encoder-only 迁移会丢弃 side head，最终只剩 encoder 权重差异；
- 早孕没有 side loss，无法区分“encoder 表征改善”与“早孕微调重新学习”。

要检验迁移价值，至少需要：

1. `weight=0` 对照；
2. 同权重下 side head 目标消融（例如打乱左右标签的 negative control，仅用于机制，不作为临床方法）；
3. 早孕阶段固定同一初始化与同一 fold，比较同一 UID 的 Card/Full 误差；
4. 记录中孕主分割 Dice 与 side 分支的平衡损失，确认没有牺牲主任务。

### 6.3 负迁移风险

- Side target 只覆盖 1–4，约占中孕 mask 的 9.2% 像素（均值；中位 9.1%）；其余 90% 像素不参与 side loss，因此 side 项主要影响心脏区域，而非全图。
- 左右侧目标的像素比例均值约 1.10，类别不平衡不极端；但没有记录逐 batch 的有效病例比例与左右像素数，无法排除某些 patch 仅含单侧结构。
- 若权重过大，`L_side` 可能在早期主导 encoder 更新；由于 `L_seg` 使用 Dice+CE，负 Dice 项可接近 −1，两个 Loss 的尺度不可直接按标量比较。必须用梯度范数与验证集分割指标监控。

## 7. 推荐的最小实验设计

**阶段 0：先做只读/离线前置检查（不训练）**

1. 核对实际训练所用 Dataset503/507 预处理版本与 ID9 编码；修正 `run_mid.sh` 的 dataset/元数据说明或记录历史差异。
2. 从现有 B1 checkpoint 与一个固定中孕 batch，计算 `∇_encoder L_seg`、`∇_encoder L_side`、加权范数比与余弦；明确这是**最终 checkpoint 的局部诊断**，不是 300 epoch 历史梯度。
3. 在现有日志中补充记录 `L_seg`、`L_side`、`0.1L_side`、有效病例/像素数；不修改历史结果，只用于后续 run。

**阶段 1：单折机制筛选（1 个中孕预训练 run × 4 个权重）**

- 权重：`0 / 0.05 / 0.10 / 0.20`；
- 固定同一数据、Plans、patch、batch、优化器、300 epoch、seed；
- 每个 run 只训练 1 个早孕 fold（建议 Fold 0），其余协议与 B2 一致；
- 终点：
  - 中孕：`L_seg`、`L_side`、分割 Dice、side BCE；
  - 早孕：同 UID 的 Card MAE、Full Angle MAE、P95、>10°/ >20°；
  - 机制：encoder 梯度范数比、余弦、分层梯度（至少 3 个 stage）。
- 预先固定成功条件：相对 `weight=0`，至少一个权重的 Full MAE 点估计改善且 P95/极端失败率不恶化；否则不进入五折。

**阶段 2：仅在阶段 1 有信号时扩到五折**

- 只扩展有信号的 1–2 个权重，不做全网格；
- 用五折 OOF 与同一 UID 配对 Bootstrap；
- 外部 853 仅作冻结后的探索性评价，不用于调参。

**不建议**直接做 `0.05/0.2` 的大规模五折消融。阶段 0 的梯度证据是立项前提；若连 encoder 上的 `L_side` 梯度都不可测，优先结论应是“当前监督信号不足”，而不是继续扫描权重。

## 8. 最终回答

1. **SideLoss 是否存在强制连通性约束？** 否。只有逐像素 Masked BCE，没有闭运算、连通域或拓扑 Loss。
2. **是否会造成早孕 ID4/ID5 必须连通？** 否。Side Loss 不进入早孕微调，早孕网络也没有 side head。
3. **当前 0.1 是否有足够证据证明合理？** 没有。0.1 只是历史默认值；现有结果只显示无显著增益/损害，不能证明最优。
4. **是否值得开展权重敏感性实验？** 值得做小规模、单变量、先机制后五折的实验；不建议直接做大规模五折网格。
5. **推荐下一阶段最小实验设计：** 先补齐梯度归因与数据版本核对，再做 `0/0.05/0.10/0.20` 单折中孕预训练对照，最后只扩展有信号的权重。

## 9. 关键代码位置

| 内容 | 位置 |
|---|---|
| Side Head 定义 | `experiments/HET_PSM/side_membership.py:53-69` |
| 标签映射 | `experiments/HET_PSM/side_membership.py:34-35, 83-96` |
| Masked BCE | `experiments/HET_PSM/side_membership.py:99-132` |
| Side Head 接入 decoder | `experiments/HET_PSM/het_psm_unet.py:20-48` |
| 总 Loss 与权重 | `experiments/HET_PSM/mid_trainer.py:16, 39, 70-104` |
| 统一梯度裁剪 | `experiments/HET_PSM/mid_trainer.py:95-104` |
| Encoder-only 迁移 | `experiments/HET_PSM/encoder_transfer.py:41-118` |
| 早孕无 side head | `experiments/HET_PSM/early_trainer.py:32-89` |
| 单测验证映射/Loss | `experiments/HET_PSM/tests/test_side_membership.py:23-130` |
| 单测验证权重与梯度 | `experiments/HET_PSM/tests/test_trainer_wiring.py:91-118` |

## 10. 证据边界

- 本报告没有重新训练、推理或执行 GPU 反向传播；所有梯度结论只基于代码路径与已有单元测试。
- 历史日志的 `L_side` 是 epoch 内 batch 均值，不是逐 batch 原始值；不能据此计算 encoder 梯度贡献。
- `local/het_psm/logs/hetpsm_mid_fold_all.log` 缺失，实际使用 `local/het_psm/mid_pretraining/logs/hetpsm_mid_fold_all.log`；两者是否为同一文件的不同挂载，无法从现有目录确认。
- 数据集元数据与 trainer 的 0–8 guard 不一致，训练时实际 ID9 编码需在后续复现前核对；本报告不据此推断历史标签一定被重编码。
