# HET-Merged Side Head 早孕迁移 S3 Fold 0 正式训练报告 v1

日期：2026-12-18  
性质：正式训练（A/B/C 各 300 Epoch，Fold 0）；未做正式测量评价、未修改 C-3b/GT/Fold/Manifest/历史报告、未执行 Git 操作。  
依据：`reports/het_merged_sidehead_transfer_S0_protocol_v1.md`、`..._S1_implementation_v1.md`、`..._S2_gpu_smoke_v1.md`（代码与配置严格沿用 S1/S2 验证版本，未重新设计）。

## 1. 结论

**READY。** A/B/C 三组均完整训练 300 Epoch，退出码全部为 0；Best/Final checkpoint 均可加载，A 无 Side Head、B/C 各含 66 参数 Side Head，Encoder/Decoder/主分割头与 Side Head 均已正常更新；三组初始化与训练配置一致，无 NaN/Inf 或异常中断。可进入下一阶段正式测量评价。

## 2. 实验配置（与 S0 一致，未改动）

- 数据：`Dataset501_EarlyRetroCardiac`，Fold 0（496 train / 125 val），plans `nnUNetPlans`，config `2d`，patch 768×768，batch 5。
- 网络：PlainConvUNet 8 stages、features `[32,64,…,512]`、InstanceNorm2d、deep supervision（7 层输出）。
- 优化器：SGD lr=0.01 / momentum 0.99 / nesterov，PolyLR，300 Epoch，`clip_grad_norm_(..., 12)`。
- 确定性：seed=42、batch_seed=1042，`SingleThreadedAugmenter`、每步按 `(batch_seed, epoch, iteration)` 重播种，`nnUNet_compile=0`，cudnn deterministic/benchmark=False/allow_tf32=False。
- Encoder：三组均来自同一中孕 W010 checkpoint；Decoder/7 类头三组同 seed 全新初始化。
- A：无 Side Head、无 Side Loss（λ=0）。B：随机初始化 Side Head + 早孕 SideLoss（λ_early=0.10，ID4→左、ID5→右）。C：同 B，但加载中孕 66 参数 Side Head。
- 结果根：`local/het_merged_sidehead_transfer/S3_fold0_results/`（全新独立目录，未复用 C-3b 任何 checkpoint 或结果）。

## 3. 训练前核对

| 检查项 | 结果 |
|---|---|
| W010 checkpoint SHA256 | `a5cf00307d36d95aae47e5b68131172ee7aeb5d6de98a40316bc420146c35d56`（与 S0 一致） |
| A/B/C 主网络初始化 | 三组 `main_sha=dccc4682d672e473c21e9c0f3b0f497acab4faa6bde19fb96bd12aa736bb5494`（140 条目）完全一致 |
| Side Head 初始化 | B `side_sha=7d3bf5e1…`（私有 seed 4242 随机）；C `side_sha=c473d637…`（W010，加载 66 参数） |
| 数据划分 | 496 train / 125 val（splits_final.json，Fold 0） |
| GPU | H20-3e；A→GPU 0、B→GPU 3、C→GPU 5（均空闲且未独占，未终止其他任务） |
| C-3b | 全程未修改/干预其代码、checkpoint、结果目录 |

## 4. 训练结果

| 组 | GPU | 起止时间 | 退出码 | Mean Validation Dice（最终 epoch） | Best EMA pseudo Dice（最佳 epoch） |
|---|---|---|---|---|---|
| A | 0 | 00:19:38 – 10:28:51 | 0 | 0.935890 | 0.933300（epoch 300） |
| B | 3 | 00:19:38 – 10:25:12 | 0 | 0.933102 | 0.930800（epoch 217） |
| C | 5 | 00:19:38 – 10:20:43 | 0 | 0.934126 | 0.931600（epoch 300） |

- 三组均完成 300 Epoch（训练日志各 600 行 `Epoch` 记录=300 epoch × 2 行；`checkpoint_final.pth` 内 `current_epoch=300`）。
- 指标行中无 NaN/Inf；无 OOM、无 Traceback、无异常中断；三组退出码均 0。
- 说明：上表 Dice 为训练内置验证的整 Mask 均值，仅作训练健康度记录；**非正式测量评价**，不得用于方案结论或模型选择。

## 5. 完成性核验

| # | 检查项 | 结果 |
|---|---|---|
| 1 | 三组均完成 300 Epoch | **通过**（A/B/C `current_epoch=300`） |
| 2 | Best/Final 可加载 | **通过**（6 个文件全部成功 `torch.load`） |
| 3 | Side Head 保存正确 | **通过**：A 无 `side_head.*`（396 张量）；B/C 各含 `side_head.conv.weight (2,32,1,1)`、`bias (2,)` 共 66 参数（398 张量） |
| 4 | 参数正常更新 | **通过**：C 的 Side Head 相对 W010 最大改变量 |Δw|=1.032、|Δb|=1.119；B 与 C 的 Side Head 明显不同（max diff 1.588）；Decoder 主参数三组间已分化（A vs B 0.062） |
| 5 | 初始化/训练配置一致 | **通过**（§3 主网络 SHA 相同、同 seed/plans/增强/优化器，日志中 config 一致） |
| 6 | checkpoint SHA256 | 见 §6 |

## 6. Checkpoint SHA256

| 组 | checkpoint_best.pth | checkpoint_final.pth |
|---|---|---|
| A | `4523ea2a70df78bb0e29f4dbb21c1baa96f7ee11385443eb5a4e605ebd256af2` | `5f5a129bbc5178820cb5c46ecfdefb33f30b380298fd88ca6c3f67e9471a6d45` |
| B | `3b338e5fb4da96d366cc744f1b85ec12d3d7e0c5ae056f498b8962140ec637d4` | `7f69c045b50b3d7e46ec56c47b175f0b2b32055258d205258fd058040f6a3a11` |
| C | `a899b85b7f1f07df56a45089bd3fc669e90e01fd4d0eb9fc8c6ceaab86c9bb17` | `38b3984ffadd70ff50bdae905bbf849fa820bb06dd7ef387e1291411060f1872` |

**注意**：B 的 `checkpoint_best.pth` 对应 epoch 217（最佳 EMA pseudo Dice），`checkpoint_final.pth` 为 epoch 300；该差异为 nnUNet EMA 选择机制的正常行为。

## 7. 保留文件

- 结果：`local/het_merged_sidehead_transfer/S3_fold0_results/Dataset501_EarlyRetroCardiac/{A,B,C}/fold_0/` 下的 `checkpoint_best.pth`、`checkpoint_final.pth`、`training_log_*.txt`（及 nnUNet 自动生成的 progress.png/debug.json/validation 目录）。
- 驱动日志：`local/het_merged_sidehead_transfer/S3_fold0_logs/{S3_A,S3_B,S3_C}.log`、`S3_exit_codes.txt`。
- 本报告。未保存 checkpoint 副本、逐 batch 调试文件或冗余 CSV/JSON。

## 8. 最终判断

**READY**：三组 300 Epoch 训练与完成性核验全部通过，Side Head 保存与更新符合预期，训练稳定无 NaN/Inf。本轮只完成训练，正式测量评价留待下一阶段统一进行；完成后停止，不自动进入评价。
