# HET-Merged SideLoss C-3b：早孕 Fold 0 四组正式训练

日期：2026-12-16 至 2026-12-18
对象：HET-Merged 中孕四组 SideLoss 权重（λ=0/0.05/0.10/0.20）→ `Dataset501_EarlyRetroCardiac` Fold 0 早孕迁移
性质：正式训练完成性审计。**未运行预测/评价脚本、未修改 GT/Manifest/Fold/历史 checkpoint、未执行 Git、未启动其他 Fold。**

## 1. 结论

四组均完成 300 Epoch，退出码全部为 0；每组 `checkpoint_best.pth` 和 `checkpoint_final.pth` 均存在、SHA256 可核验且可加载，`current_epoch=300`，`trainer_name` 与组别一致，网络无 Side Head、参数量一致（126,574,641）。训练日志 300/300 个 epoch 完整，Loss 全程有限，无 NaN/Inf。**READY，可进入 C-3c 统一评价。**

## 2. 训练配置核对（四组一致）

- 数据：`Dataset501_EarlyRetroCardiac`，Fold 0（496 train / 125 val），Plans `nnUNetPlans`，配置 `2d`。
- 迁移：仅加载对应中孕 `checkpoint_final.pth` 的 Encoder；Decoder 与 7 类分割头重新初始化；不加载 Side Head。
- 四组初始化核验：每组 Encoder 256 项（64 唯一张量）与各自中孕 checkpoint 完全一致（`encoder_entries_not_equal_to_mid=[]`）；Decoder/分割头 140 项四组相同、哈希 `dccc4682d672e473c21e9c0f3b0f497acab4faa6bde19fb96bd12aa736bb5494`；`side_head_entries_in_early_net=0`。
- 确定性：seed=42、batch_seed=1042、`cudnn.deterministic=True / benchmark=False`、`allow_tf32=False`、`deterministic_algorithms(warn_only=True)`、单线程增强、每步重播种。
- 中孕来源（SHA256 见 C-3a 报告）：W000 λ=0、W005 λ=0.05、W010 λ=0.10、W020 λ=0.20。
- 训练：300 Epoch，SGD lr=0.01、PolyLR、优化器四组各自重新初始化，未改早孕 Loss/学习率/batch/patch/增强。
- GPU：GPU 3，共享运行，未终止其他用户进程。

## 3. 四组完成性与 Checkpoint

结果根：`local/het_merged_sideloss_sensitivity/early_fold0_results/Dataset501_EarlyRetroCardiac/`

| 组 | λ | Trainer | 完成 Epoch | 退出码 | checkpoint_best SHA256 | checkpoint_final SHA256 |
|---|---:|---|---:|---:|---|---|
| A | 0.00 | `nnUNetTrainer_HETMergedSideEarlyW000` | 300 | 0 | `d274c4eceb2c24fe23018576941c395629bc386cfd52a4e7b7faa04eeb36ca25` | `0a0c1c54d117e4851dd6b1665f8b0bfec52e80eb1bffa8237d62c260590546d7` |
| B | 0.05 | `nnUNetTrainer_HETMergedSideEarlyW005` | 300 | 0 | `ab25be6b4f59395b876af7b157fddac9753118e391217645803ea96fc2da59da` | `88519fc230e479be9fb1f2c3e0bae1f1a605496f806c463082f4550345606180` |
| C | 0.10 | `nnUNetTrainer_HETMergedSideEarlyW010` | 300 | 0 | `16655fcaec8c161cb95bbc8326ed3f9881d87041e7100a3a7b9e421708787891` | `02f2b99bbd750762a0c6287e1365d90dd4b231cadfc1e080aa5d57aac73b3ac1` |
| D | 0.20 | `nnUNetTrainer_HETMergedSideEarlyW020` | 300 | 0 | `0e2949cd9732af157b19267b7c31e7606988f75a4255282a93551a5756868e0d` | `c49ff6e9eec0771ab698182e2f4e99215f84b5b6c7081a55ca9ce63c9129598e` |

路径模板：`<结果根>/<Trainer>__nnUNetPlans__2d/fold_0/{checkpoint_best,checkpoint_final}.pth`。

加载复核：四组 `checkpoint_final.pth` 均 `current_epoch=300`、`trainer_name` 与组一致、396 个 `network_weights` 张量、无 `side` 键、参数总量 126,574,641；`checkpoint_best.pth` 四组均 `current_epoch=300` 且可加载（D 组 best 于 Epoch 224 更新，其 `current_epoch` 字段仍为 300，权重是训练期最佳 EMA Dice 快照）。

## 4. 训练监控与验证 Dice

| 组 | λ | 末 Epoch train_loss | 末 Epoch val_loss | 最佳 EMA Pseudo Dice（epoch） | 最终 Mean Validation Dice | 耗时 |
|---|---:|---:|---:|---|---:|---:|
| A | 0.00 | -0.9690 | -0.8570 | 0.9321（299） | 0.934237 | 8h34m |
| B | 0.05 | -0.9699 | -0.8595 | 0.9334（299） | 0.935669 | 7h06m |
| C | 0.10 | -0.9691 | -0.8634 | 0.9333（299） | 0.935889 | 8h33m |
| D | 0.20 | -0.9702 | -0.8578 | 0.9332（224） | 0.935090 | 9h09m |

四组均无 NaN/Inf、无 OOM、无 Traceback。验证 Dice 仅作训练监控，不作为权重选择或组间优劣依据（中孕/早孕验证 Dice 与 Card Axis 目标不等价）。

## 5. 异常与需要记录的事项

- CUDA 非确定性算子警告：`nll_loss2d_forward_out_cuda_template` 无确定性实现（与 C-2/C-3a 一致），已记录；本实验不宣称位级可复现。
- 训练速度为共享 GPU 波动（A/C/D 约 100–110 s/epoch，B 较快约 84 s/epoch），不影响训练完成性。
- 外置 `tee driver.log` 首次启动时日志目录尚不存在导致（已由脚本自身创建日志并继续训练）；各臂正式日志完整保存在 `local/het_merged_sideloss_sensitivity/early_fold0_logs/early_w{000,005,010,020}.log`，训练目录内 `training_log_*.txt` 亦完整。
- 未保存预测评价结果，未运行 `scripts/56`；正式评价留待 C-3c。

## 6. 日志与资产位置

- 日志：`local/het_merged_sideloss_sensitivity/early_fold0_logs/early_w{000,005,010,020}.log`
- Encoder 迁移审计：`local/het_merged_sideloss_sensitivity/early_fold0_encoder_audit/W{000,005,010,020}/encoder_transfer_fold_0.json`
- 训练结果：`local/het_merged_sideloss_sensitivity/early_fold0_results/Dataset501_EarlyRetroCardiac/`

四组正式训练已完成，停止并等待批准进入 C-3c（统一评价）。
