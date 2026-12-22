# HET-Merged Phase 7.5：ID6 Residual Head Fold 0 Pilot

日期：2026-12-19
性质：单一结构变量 Fold 0 Pilot（仅训练新增 ID6 残差头，原始 B2 网络完全冻结；50 Epoch 固定，不按验证集选 epoch）。未修改 GT、Fold、原始 B2 checkpoint、历史预测及历史报告；未执行 Git 写操作。

## 1. 实现与冻结策略

| 项目 | 内容 |
|---|---|
| 新增网络 | `experiments/HET_ID6_RESIDUAL/network.py`：`ID6ResidualHead`：`Conv1x1(32→8) → ReLU → Conv3x3(8→8, pad=1) → ReLU → Conv1x1(8→1)`，末层权重/bias 零初始化 |
| 参数量 | **857**（严格 <10,000）：`conv1 264 + conv2 584 + conv3 9` |
| 集成方式 | `PlainConvUNetID6Residual` 在 `decoder.stages[-1]` 注册 forward hook 取 32 通道末级特征；`forward` 只把 residual 加到 ID6 通道（deep supervision 时为 `seg[0][:,6]`），ID0–ID5 与其后各尺度原样返回 |
| Trainer | `experiments/HET_ID6_RESIDUAL/trainer.py`：`nnUNetTrainer_HETID6Residual`（类方法 `build_network_architecture`，兼容 `nnUNetv2_predict`） |
| 冻结 | Encoder/Decoder/原 Seg Head 全部参数 `requires_grad=False`，且始终 eval；仅 `residual_head.*` 可训练 |
| 权重来源 | 原始 B2 Fold 0 `checkpoint_best.pth`，加载 396/396 个原始张量精确一致（SHA256 `dfca8dcc…cb36f`），未训练/修改原网络 |
| 损失 | 原始 nnU-Net `DC_and_CE_loss` + deep supervision，无任何辅助损失 |
| 优化器 | 原 B2 SGD（lr=0.01, momentum=0.99, nesterov, weight_decay=3e-5），仅优化 `residual_head`；PolyLR 周期 50 |
| 数据 | Fold 0 原有 496 train / 125 val，batch 5，patch 768²，seed 42 / batch_seed 1042 |
| 训练 | 50/50 Epoch 完成（exit=0），使用 **Epoch 50 的 `checkpoint_final.pth`** 评价（非 best），不按验证集选 epoch |

## 2. Smoke 验证

真实 Fold 0 batch（GPU 2）：
- 参数量 857；零初始化时原始网络与残差网络输出逐元素一致（ID0–ID5 完全相同，ID6 差 0.0）。
- 冻结参数/缓冲区 backward 后无梯度且逐张量未变化；残差头梯度有限。
- 首步由于末层零初始化，`conv3` 梯度非零而 `conv1/conv2` 首步梯度为 0，属标准 zero-init 残差结构预期；训练 50 Epoch 后 6 个 `residual_head.*` 张量均已更新为非零（未在训练日志中逐层记录梯度）。
- Loss finite；AMP 与正式 B2 配置相同。
- 训练结束核验：`checkpoint_final.pth` 中旧 B2 的 396 个张量 **全部逐张量未变**（changed=0），新增 6 个 `residual_head.*` 张量均非零（已更新）。

## 3. 推理与评价

- Fold 0 原有 125 例，`nnUNetv2_predict`，`--disable_tta`，checkpoint SHA256 `92c97fe6…16c13`。
- 预测输出 7 类；UID 覆盖率 125/125，与基线完全对应。
- 几何评价沿用 Phase 7.2 冻结口径：`scripts/51_het_m3_multiscale_joint_eval.py` 的 **M3-H2 + Fixed Skeleton-mid**（对预测 Mask 选岛后 Fixed 骨架中轴与 Reference；与历史基线逐例一致，old 基线均值精确复现 2.5201°）。
- ID6 边界指标：8-连通 surface；HD95 / ASSD / Surface Dice (1px,2px)。
- Bootstrap：2000 次，seed 42，UID 配对，按指标取共同有效集；Δ = new − old（负值=改善）。

## 4. 结果

### 4.1 绝对性能

| 指标 | 基线 B2 (n) | Epoch 50 Residual (n) |
|---|---:|---:|
| Card MAE | 2.5201 (125) | 2.5591 (125) |
| Reference MAE | 2.2612 (124) | 2.2941 (125) |
| Full Angle MAE | 3.0899 (124) | 3.1913 (125) |
| Card MedAE / P95 | 1.739 / 6.757 | 1.683 / 6.750 |
| Ref MedAE / P95 | 1.713 / 6.515 | 1.783 / 6.080 |
| Full MedAE / P95 | 2.308 / 7.375 | 2.182 / 7.271 |
| Card >10° / >20° | 1.6% / 0.8% | 0.8% / 0.8% |
| Ref >10° / >20° | 0.0% / 0.0% | 0.8% / 0.0% |
| Full >10° / >20° | 2.4% / 0.8% | 2.4% / 0.8% |
| ID6 Dice | 0.9638 | 0.9623 |
| ID6 HD95 | 7.796 | 8.098 |
| ID6 ASSD | 2.123 | 2.205 |
| ID6 Surface Dice 1px / 2px | 0.620 / 0.755 | 0.601 / 0.742 |
| ID1 Dice | 0.9110 | 0.9095 |
| ID2 Dice | 0.8899 | 0.8828 |
| ID3 Dice | 0.9235 | 0.9224 |
| ID4 Dice | 0.9668 | 0.9649 |
| ID5 Dice | 0.9596 | 0.9578 |
| ID0 Dice | 0.9953 | 0.9950 |

> 分母说明：基线 Reference/Full 有 1 例无效（n=124），新模型该例有效（n=125）。表中绝对均值为各自有效集；配对 Δ 只用共同有效 124 例。配对核对 `mean(new)−mean(old)=mean(diff)` 全部满足（误差 <1e-15）。

### 4.2 配对 Δ（2000× UID Bootstrap, seed 42, new−old）

| 指标 | n_pairs | old | new | Δ | 95% CI | 改善/恶化 |
|---|---:|---:|---:|---:|---|---:|
| Card MAE | 125 | 2.5201 | 2.5591 | **+0.0390** | [−0.0937, +0.2033] | 65 / 60 |
| Reference MAE | 124 | 2.2612 | 2.2308 | −0.0304 | [−0.1344, +0.0669] | 65 / 59 |
| Full MAE | 124 | 3.0899 | 3.0948 | +0.0049 | [−0.1623, +0.2016] | 60 / 64 |
| ID6 Dice | 125 | 0.9638 | 0.9623 | **−0.00149** | [−0.00187, −0.00111] | 26 / 99 |
| ID6 HD95 | 125 | 7.796 | 8.098 | +0.303 | [+0.171, +0.440] | 30 / 71 |
| ID6 ASSD | 125 | 2.123 | 2.205 | +0.082 | [+0.058, +0.108] | 27 / 98 |
| ID6 Surface Dice 1px | 125 | 0.6195 | 0.6012 | −0.0183 | [−0.0227, −0.0138] | 31 / 94 |
| ID6 Surface Dice 2px | 125 | 0.7554 | 0.7419 | −0.0135 | [−0.0170, −0.0100] | 31 / 94 |
| ID1 Dice | 125 | 0.9110 | 0.9095 | −0.00158 | [−0.00318, +0.000045] | 48 / 76 |
| ID2 Dice | 125 | 0.8899 | 0.8828 | **−0.00703** | [−0.01290, −0.00246] | 41 / 84 |
| ID3 Dice | 125 | 0.9235 | 0.9224 | −0.00106 | [−0.00231, +0.00032] | 52 / 73 |
| ID4 Dice | 125 | 0.9668 | 0.9649 | −0.00185 | [−0.00295, −0.00079] | 48 / 77 |
| ID5 Dice | 125 | 0.9596 | 0.9578 | −0.00179 | [−0.00372, −0.00034] | 48 / 77 |

- **ID6 Dice 未改善，反而显著下降 0.00149**；HD95/ASSD/Surface Dice 全部显著恶化。
- Card 点估计略升 0.039°，但 95% CI 跨 0，不构成改善；Full 点估计基本不变（+0.005°），CI 跨 0。
- ID2 Dice 显著下降 0.0070（CI 不含 0）；ID1/ID3/ID4/ID5 均有小幅下降或不变。
- 分层（按基线 ID6 Dice 三分位）：
  - 高 ID6 层（n=42）：ΔCard −0.1018°；ΔID6 Dice −0.00131；ΔFull +0.0428°
  - 中 ID6 层（n=41）：ΔCard +0.0637°；ΔID6 Dice −0.00201；ΔFull +0.0765°
  - 低 ID6 层（n=42）：ΔCard +0.1557°；ΔID6 Dice −0.00116；ΔFull −0.1057°
- Top-5 贡献：Card Δ 总和 = +4.876°；Top-5 改善病例合计 −6.804°，Top-5 恶化病例合计 +11.233°（均有尾部作用，但总体点估计为正）。收益不存在集中"仅靠 Top-5"的结构；结论由整体退化驱动。
- 总体看，除中位 Card 略降 0.056° 外，均值、ID6 边界指标与相邻类别 Dice 全线没有获得可复现改善。

## 5. 预注册 NO-GO 判据逐条判定

| 判据 | 实测 | 判定 |
|---|---|---|
| ① ID6 Dice 改善 ≥0.002 | **−0.00149（下降）** | ❌ 未满足 |
| ② Card MAE 配对 95% CI 不跨 0 | **CI [−0.094, +0.203] 跨 0** | ❌ 未满足 |
| ③ ID1 Dice 下降 ≤0.005 | ID1 −0.00158（CI 略跨 0），但 ID2 −0.00703 显著 | ⚠️ ID1 未超阈值；ID2 明显受损 |
| ④ 收益 >70% 来自 Top-5 | 无稳定收益；Top-5 既有 +11.23 恶化也有 −6.80 改善 | ❌ 不成立 |
| Full MAE 不明显恶化 | +0.005°，CI 跨 0 | 未改善 |

**最终判定：NO-GO。**

原因：
1. 冻结主干和原 7 类分割头条件下，仅修正 ID6 logit 的残差分支无法改善 ID6 Dice，反而使 ID6 边界四指标一致变差；提示原共享头输出已经较优，残差项引入了新的边界抖动（而非解决类别竞争）。
2. Card MAE 虽点估计微升，但配对 CI 跨 0，且 Full 无改善；不能声称迁移到测量收益。
3. ID2 Dice 显著下降，说明残差修正通过共享 decoder 特征/类别概率间接扰动了邻近类别（尽管原 Decoder 冻结，修改 logit 仍改变 ID6 与其他类的 argmax 边界），存在邻类损害。

## 6. 结论与建议

- **NO-GO**：不进入五折，不调整结构、种子或超参数重试；保留本报告作为单次 Pilot 的记录。
- 本轮没有证据支持"在冻结 B2 上用轻量 ID6 logit 残差头即可改善 ID6/Card/Full"。若后续仍要研究 ID6，需要改换更强的结构变量（例如让残差分支同时接收 ID1/ID2/ID3 概率作为空间上下文，或解冻末级 decoder 并加入明确的类别竞争约束），但不得在本轮结果上反复调参。
- 保留证据：ID6 误差确实集中在 ID1/ID2/ID3 邻近带，但用仅 ID6 残差 logit 修正没有转化为 Dice 或 Card 改善。

## 7. 文件与产物

| 类别 | 路径 |
|---|---|
| 网络 | `experiments/HET_ID6_RESIDUAL/network.py` |
| Trainer | `experiments/HET_ID6_RESIDUAL/trainer.py` |
| 启动脚本 | `scripts/58_train_het_merged_id6_residual_fold0.sh` |
| 评价脚本 | `scripts/59_evaluate_het_merged_id6_residual_fold0.py` |
| 训练日志 | `local/het_id6_residual_fold0/logs/id6_residual_fold0.log` |
| nnU-Net 日志 | `local/het_id6_residual_fold0/results_nnunet/Dataset501_EarlyRetroCardiac/nnUNetTrainer_HETID6Residual__nnUNetPlans__2d/fold_0/training_log_2026_12_19_03_54_57.txt` |
| 最终 checkpoint（Epoch 50） | `.../fold_0/checkpoint_final.pth`（SHA256 `92c97fe60799fae7cfeb6b77415db6a315502f3e3d16d6e7686b42e4ff316c13`） |
| 基线 checkpoint | 原 B2 `checkpoint_best.pth`（SHA256 `dfca8dcc9d72a51eac2373641bdb89e0ff95498c8eddfb317d0475fffddcb36f`，未修改） |
| 最终预测 | `.../fold_0/validation_final_notta/`（125 例） |
| 逐 UID 配对 CSV | `local/het_id6_residual_fold0/paired_fold0_eval.csv` |
| 本报告 | `reports/het_merged_id6_residual_head_fold0_pilot_v1.md` |

**未修改**：GT、Fold、原始 B2 checkpoint、历史预测与报告；无 Git 操作。训练中自动生成的 `checkpoint_best.pth` 与本轮 Epoch 50 权重同 epoch（best_ema 0.93495 出现于末轮），评价严格使用 `checkpoint_final.pth`。为满足仅保留必要资产的要求，训练结束后已删除冗余的自动 `checkpoint_best.pth`、`validation/` 和 `progress.png`；未保留中间 epoch checkpoint。
