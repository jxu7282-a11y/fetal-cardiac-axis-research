# HET-Merged SideLoss C-3c：Fold 0 四组正式预测

日期：2026-12-18
对象：HET-Merged SideLoss 四组（A λ=0 / B λ=0.05 / C λ=0.10 / D λ=0.20）早孕 Fold 0
性质：仅预测 + 完成性核验。**未计算 MAE/Bootstrap，未改 checkpoint/GT/Fold/Manifest，未执行 Git。**

## 1. 结论：READY

四组均以 `checkpoint_best.pth`、`nnUNetv2_predict -c 2d -f 0 -chk checkpoint_best.pth --disable_tta` 完成 Fold 0 125 例预测；输出 UID 与 C-3a 冻结输入 125 例完全一致，四组互相一致，PNG 均可读、尺寸与原图一致、无缺失/损坏/空预测。可直接进入 C-3d 统一评价。

## 2. 预测前核验

| 组 | λ | Trainer | checkpoint_best SHA256 核对 | epoch 字段 | 权重张量 / 参数量 | Side Head |
|---|---:|---|---|---|---:|---|
| A | 0.00 | `nnUNetTrainer_HETMergedSideEarlyW000` | 一致（`d274c4ec…ca25`） | 300 | 396 / 126,574,641 | 无 |
| B | 0.05 | `nnUNetTrainer_HETMergedSideEarlyW005` | 一致（`ab25be6b…d59da`） | 300 | 396 / 126,574,641 | 无 |
| C | 0.10 | `nnUNetTrainer_HETMergedSideEarlyW010` | 一致（`16655fca…87891`） | 300 | 396 / 126,574,641 | 无 |
| D | 0.20 | `nnUNetTrainer_HETMergedSideEarlyW020` | 一致（`0e2949cd…68e0d`） | **225** | 396 / 126,574,641 | 无 |

注：D 组 `checkpoint_best.pth` 实际 `current_epoch=225`（其权重为训练期 Epoch 224 更新后的最佳 EMA Dice 快照，C-3b §3 已说明 best 于 224 更新；该文件 SHA256 与 C-3b 报告完全一致，权重正确）。A/B/C 的 best 在 Epoch 299 更新、字段为 300。`checkpoint_best` 语义即历史最佳快照，不影响本协议。

四组 Encoder 来源已由 C-3b 核验（各 256/256 项匹配对应中孕 `checkpoint_final.pth` 的 `HETMergedSideW{000,005,010,020}`），本轮 checkpoint SHA256 与 C-3b 一致，未变。

## 3. 预测协议（四组完全一致）

- 复用 `scripts/56_evaluate_het_merged_sideloss_early_fold0.py` 的冻结预测规范（本轮不运行其评价逻辑，仅按相同命令执行预测并输出到脚本期望目录）。
- 输入：`local/m1_1_spatial_dual_axis/evaluation/internal_inputs/fold_0`（125 例，C-3a 冻结输入）。
- 命令：`nnUNetv2_predict -i <冻结输入> -o <validation_best_notta> -d 501 -c 2d -f 0 -tr <Trainer> -chk checkpoint_best.pth --disable_tta`。
- Plans：`nnUNetPlans`；配置：`2d`；不启用 TTA/镜像；不重新预处理（沿用 Dataset501 冻结预处理）。
- GPU：GPU 3（共享），未终止其他用户进程；四组依次执行。
- 输出目录：`<结果根>/<Trainer>__nnUNetPlans__2d/fold_0/validation_best_notta/`。

## 4. 完成性检查

| 组 | 预测 PNG 数 | UID 与 125 冻结输入一致 | 四组病例一致 | 损坏/不可读 | 尺寸匹配原图 | 标签范围 | 空预测 |
|---|---:|---|---|---|---|---|---:|
| A | 125 | ✅ | ✅ | 0 | ✅ | 0–6 | 0 |
| B | 125 | ✅ | ✅ | 0 | ✅ | 0–6 | 0 |
| C | 125 | ✅ | ✅ | 0 | ✅ | 0–6 | 0 |
| D | 125 | ✅ | ✅ | 0 | ✅ | 0–6 | 0 |

- 每组目录另有 nnU-Net 自动写入的 3 个元文件（`dataset.json`、`plans.json`、`predict_from_raw_data_args.json`），非临时冗余。
- 每组 125 例均成功导出，无缺失/额外 UID，无无法读取 PNG。
- 未运行 `scripts/56` 的评价与 Bootstrap，未生成任何指标 CSV/JSON 汇总。

## 5. 资产与后续

- 预测根：`local/het_merged_sideloss_sensitivity/early_fold0_results/Dataset501_EarlyRetroCardiac/`
- 预测子目录：`<Trainer>__nnUNetPlans__2d/fold_0/validation_best_notta/`
- 已清理 `/tmp` 下临时预测日志；未新增其他文件。

预测阶段完成，等待批准进入 C-3d 统一评价。
