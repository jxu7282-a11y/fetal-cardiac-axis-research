# HET-Merged Side Head 迁移早孕 S1 实现与 CPU 验证报告 v1

日期：2026-12-17  
性质：实现 + CPU 测试；未训练、未推理、未使用 GPU、未修改 C-3b/历史代码与 checkpoint、未执行 Git 操作。  
依据：`reports/het_merged_sidehead_transfer_S0_protocol_v1.md`。

## 1. 结论

**READY（CPU 实现与验证通过，等待人工批准后再进入 GPU Smoke/S1 训练）。**

- 独立目录 `experiments/HET_MERGED_SIDEHEAD_TRANSFER/` 已实现 A/B/C 三组 Trainer 与网络；未改动 `experiments/HET_PSM/`、`experiments/HET_MERGED_SIDE_SENSITIVITY/` 或 C-3b 任何文件/结果目录。
- 19 项 CPU 单测全部通过：早孕 ID4/ID5 映射、masked BCE 与空掩码、A/B/C 主网络逐张量一致、Side Head RNG 隔离、C 组仅加载 66 参数、加载不改主网络、λ=0.10 生效、主分割输出接口兼容。
- 遗留问题：仅做了 CPU 验证，尚未做真实早孕数据/GPU 的短步 Smoke；`λ_early=0.10` 仍按 S0 标记为待人工批准候选；`nll_loss2d` CUDA 无确定性实现，只能保证统计可复现。本轮不启动 GPU Smoke 或训练。

## 2. 实现文件

| 文件 | 作用 |
|---|---|
| `experiments/HET_MERGED_SIDEHEAD_TRANSFER/early_side_membership.py` | 早孕专用 Side 目标映射（ID4→左、ID5→右）、`SideMembershipHead`（1×1 Conv2d 32→2）、`masked_early_side_bce`；`EARLY_SIDE_WEIGHT=0.10` |
| `experiments/HET_MERGED_SIDEHEAD_TRANSFER/early_network.py` | `EarlyPlainConvUNet`（A，无 Side Head）与 `EarlySideHeadConvUNet`（B/C，主网络构造后再附加 Side Head，并用私有随机生成器初始化，保存/恢复全局 CPU RNG 状态） |
| `experiments/HET_MERGED_SIDEHEAD_TRANSFER/transfer_trainer.py` | A/B/C Trainer、Encoder-only 迁移、主网络初始化（只对 encoder/decoder 应用 `InitWeights_He`，排除 Side Head）、C 组 66 参数加载、优化器分组、训练步与确定性训练循环 |
| `experiments/HET_MERGED_SIDEHEAD_TRANSFER/__init__.py` | 包导出 |
| `experiments/HET_MERGED_SIDEHEAD_TRANSFER/tests/test_cpu_protocol.py` | 19 项 CPU 单元测试 |

## 3. 三组实现与配置

- **A**：`nnUNetTrainer_HETMergedSideHeadEarlyA`，`use_side_head=False`、`side_weight=0.0`；网络为 `EarlyPlainConvUNet`，无 `side_head`。
- **B**：`nnUNetTrainer_HETMergedSideHeadEarlyB`，`use_side_head=True`、`load_mid_side_head=False`、`side_weight=0.10`；主网络与 A 完全同构，另建 `SideMembershipHead(32)`，由 `side_init_seed=4242` 的私有 CPU 生成器初始化（采用与 `nn.Conv2d` 默认同分布的均匀界 `1/sqrt(32)`）。
- **C**：`nnUNetTrainer_HETMergedSideHeadEarlyC`，`use_side_head=True`、`load_mid_side_head=True`、`side_weight=0.10`；主网络与 A/B 完全同构，仅从 W010 checkpoint 复制 `side_head.conv.weight`/`bias`。
- 三组共享：中孕 Encoder 来自同一 W010 `checkpoint_final.pth`（`transfer_encoder_weights`，只复制 Encoder 条目）；早孕 Decoder/7 类头由同一种子（42）下同一初始化逻辑生成；seed=42、batch_seed=1042；300 epoch；SGD lr=0.01/momentum=0.99/nesterov；统一梯度裁剪 12；单线程增强、每 step 重播种、关闭 compile。
- B/C 优化器将 `side_head` 单独成组并设 `weight_decay=0`；A 沿用普通优化器。B/C 总损失 `L_total = L_seg + 0.10 * L_side`，主分割 Loss 未改动。
- 验证与推理只调用主头（`network(x)` 原接口），Side Head 仅在训练时通过 `forward_with_side(x)` 使用；不改变 `src/cardiac_axis/evaluate.py` 的 7 类 Mask 推理。

## 4. 标签映射与 Loss 核验

- `early_side_membership_targets(seg)`：`Left = (label == 4)`，`Right = (label == 5)`，`valid = Left | Right`；0/1/2/3/6 全部忽略；输出 `[B,2,H,W]` 与 `[B,1,H,W]`。
- 未复用中孕 `side_membership_targets()`（其硬编码 `(1,2)/(3,4)`）；未修改原中孕函数。
- `masked_early_side_bce`：逐像素 `binary_cross_entropy_with_logits(reduction="none")`，乘 valid，按每例有效像素平均，再对有效病例平均；全空 batch 返回 `logits.sum()*0.0`（可微零）；无类别权重、无连通性/闭运算/拓扑约束。
- CPU 数值测试：单左像素零 logits loss = `2*ln 2 ≈ 1.3863`；梯度左通道 `-0.5`、右通道 `+0.5`；两病例（1+2 像素）与单病例值一致；空掩码 loss=0 且梯度全零。

## 5. 参数加载与初始化核验

### 5.1 Checkpoint 来源

- 路径：`local/het_merged_sideloss_sensitivity/results_nnunet/Dataset507_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890/nnUNetTrainer_HETMergedSideW010__nnUNetPlansFrom501__2d/fold_all/checkpoint_final.pth`
- 实际 `sha256sum`：`a5cf00307d36d95aae47e5b68131172ee7aeb5d6de98a40316bc420146c35d56`，与 S0 协议一致。
- CPU 只读加载：`current_epoch=300`，`network_weights` 398 张量；`side_head.conv.weight (2,32,1,1)`、`side_head.conv.bias (2,)`，共 66 参数。

### 5.2 加载核验结果

使用真实 Dataset501/W010 架构（8 stages、末级 32 通道）CPU 构网核验：

- A/B/C 主网络（非 Encoder、非 Side Head）state_dict 均为 **140 项**，参数总数 **46,335,249**，内容 SHA256 三组完全一致：`dccc4682d672e473c21e9c0f3b0f497acab4faa6bde19fb96bd12aa736bb5494`。
- B/C 的 `side_head.conv.weight` 为 `(2,32,1,1)`、`bias (2,)`；C 加载后仅 `side_head.conv.weight`、`side_head.conv.bias` 两个键发生变化（逐键比较 changed keys 恰为该两项）；主网络所有 140 项逐张量保持不变，且与 A 完全相同。
- Encoder 迁移继续复用 `experiments/HET_PSM/encoder_transfer.py::transfer_encoder_weights`：只写 `encoder.*`（含 `decoder.encoder.*` 别名），不改 Decoder/Seg；C 的 Side Head 加载另走独立函数 `load_mid_side_head_weights`，不触碰 Encoder/Decoder/主头。

### 5.3 RNG 隔离

- `EarlySideHeadConvUNet` 先构造完整主网络，再在保存/恢复 CPU RNG 状态的情况下构造 Side Head，并用私有 `torch.Generator(seed=side_init_seed)` 重初始化其权重。
- 主网络初始化 `_apply_main_network_init` 仅对 `net.encoder` 与 `net.decoder` 应用 `PlainConvUNet.initialize`（`InitWeights_He(1e-2)`），不对 Side Head 应用，因此 A/B/C 主网络初始化逐张量一致，且训练前全局 RNG 状态一致（CPU 测试验证：A 与 B 构造后 `torch.rand(4)` 完全相同）。

## 6. CPU 测试结果

命令：`MPLCONFIGDIR=/tmp/mplcache python -m unittest experiments.HET_MERGED_SIDEHEAD_TRANSFER.tests.test_cpu_protocol -v`

结果：**19/19 通过**（耗时约 4.9 s，CPU）：

- 目标映射：ID4→Left、ID5→Right，其余标签忽略（含 ID0/1/2/3/6/7/9 单独测试）；形状、目标值与 valid 正确。
- Masked BCE：空掩码为可微 0；零 logits 单左像素 loss=2·ln2、梯度 ±0.5；右像素目标；按例平均；`EARLY_SIDE_WEIGHT == 0.10`。
- 初始化：A 无 Side Head、B/C 有；A/B/C 主网络逐张量一致；B 同 seed 可复现；Side Head 不扰动全局 RNG；主输出与 `forward_with_side` 接口兼容。
- 参数加载：W010 文件存在且 SHA256 匹配；C 仅加载 66 参数；加载前后主网络 140 项完全不变；主网络仍与 A 一致。
- 训练接线：A 训练步无 Side Loss；B 训练步 `loss = loss_seg + 0.10 * loss_side` 且有限；Side Head 梯度非零且有限；优化器 2 组且 Side Head `weight_decay=0`；全空 Side 掩码训练不崩溃；推理主输出形状 `(1,7,32,32)` 且 `forward` 与 `forward_with_side` 主分割输出一致。

## 7. 遗留问题

1. 尚未做 GPU Smoke：真实 768×768 patch、AMP、300 epoch 训练循环、checkpoint 保存/恢复与 `nnUNetv2_predict` 加载尚未在 GPU 上验证；本轮按要求不启用 GPU。
2. `λ_early=0.10` 仍为 S0 候选值，等待人工批准；代码中 `EARLY_SIDE_WEIGHT=0.10` 与 `side_weight=0.10` 已固定，修改需显式改代码并记录。
3. 确定性仅限统计意义（`nll_loss2d` CUDA 无确定性实现），与 C-3b/C-2c 已知限制相同。
4. 早孕训练入口启动脚本、结果根目录和评价脚本未在本轮创建（按要求只保留必要实现/测试/报告）；进入 S1 前需另行立项配置。
5. C-3b 仍在进行中，本实现未读取/修改其正在写入的结果；B/C 的侧头初始化采用独立 `side_init_seed=4242`，A/B/C 主网络不受影响。

## 8. 最终判断

**READY**：S1 代码实现与 CPU 验证完成，可在人工批准后进入独立 GPU Smoke；本轮结束，不自动进入 GPU Smoke 或 S1 训练。
