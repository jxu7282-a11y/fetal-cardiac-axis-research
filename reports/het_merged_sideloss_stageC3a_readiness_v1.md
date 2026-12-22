# HET-Merged SideLoss 阶段 C-3a：早孕 Fold 0 迁移准备

日期：2026-12-16
对象：HET-Merged 四组 SideLoss 权重（λ=0/0.05/0.10/0.20）→ 早孕 `Dataset501_EarlyRetroCardiac` Fold 0
性质：实现 + 核验 + GPU Smoke。**未启动 300 Epoch 正式训练、未启动其他 Fold、未改动历史 Trainer/GT/Manifest/Fold/checkpoint、未执行 Git。**

## 1. 结论：READY

四组迁移已在实现与 GPU 上逐项验证通过：Encoder 来自各自中孕 checkpoint 且 128/128 项完全一致；Decoder 与 7 类分割头 140 项在四组间逐张量一致（内容哈希同一值）；四组增强后的 image/target 逐比特相同；输出 `[5,7,768,768]`；原始早孕 Loss 可正常反传；梯度无 NaN/Inf；早孕网络不含 Side Head；诊断前后参数与 buffers 未变。可进入 C-3b 正式训练。

仍有两项局限须带入 C-3b（见 §9）：`nll_loss2d` 无确定性实现（仅统计可复现）、Fold 0 仅 125 例。评价脚本已改为在训练完成后自动按冻结协议补跑 `checkpoint_best.pth` + `--disable_tta` 预测。

## 2. 四组中孕来源 Checkpoint

| 组 | λ | checkpoint_final.pth | 文件 SHA256 |
|---|---:|---|---|
| A | 0.00 | `.../nnUNetTrainer_HETMergedSideW000__nnUNetPlansFrom501__2d/fold_all/checkpoint_final.pth` | `06e793eb38ac4431379e263d340af0581b6654b839ae3f9e1a3686433fbe2677` |
| B | 0.05 | `.../nnUNetTrainer_HETMergedSideW005__nnUNetPlansFrom501__2d/fold_all/checkpoint_final.pth` | `0b0369a58059b1c421012b2c6ca3f388f2c2e589deb7c55e055cddba11d018b1` |
| C | 0.10 | `.../nnUNetTrainer_HETMergedSideW010__nnUNetPlansFrom501__2d/fold_all/checkpoint_final.pth` | `a5cf00307d36d95aae47e5b68131172ee7aeb5d6de98a40316bc420146c35d56` |
| D | 0.20 | `.../nnUNetTrainer_HETMergedSideW020__nnUNetPlansFrom501__2d/fold_all/checkpoint_final.pth` | `ccec9638005dc597ffa2e0e45db7ec95cb36ff5aefd417c9575c1d30253df286` |

共同前缀：`local/het_merged_sideloss_sensitivity/results_nnunet/Dataset507_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890/`。四个文件均 `current_epoch=300`，`network_weights` 398 张量，含 `side_head.conv.weight/bias`（仅中孕网络持有）。

## 3. 实现（最小新增）

| 文件 | 作用 |
|---|---|
| `experiments/HET_MERGED_SIDE_SENSITIVITY/early_trainer.py` | 四个早孕 Trainer（W000/W005/W010/W020），继承 `nnUNetTrainer_HETPSMEarly`，只增加确定性层 |
| `experiments/HET_MERGED_SIDE_SENSITIVITY/__init__.py` | 补充导出（原有中孕导出未改） |
| `scripts/55_train_het_merged_sideloss_early_fold0.sh` | C-3b 四组串行训练入口（每臂独立结果根、审计目录、日志；拒绝覆盖已完成臂） |
| `scripts/56_evaluate_het_merged_sideloss_early_fold0.py` | Fold 0 统一评价（四臂 + E0 + 两两配对 Bootstrap） |

迁移本体完全复用 `experiments/HET_PSM/encoder_transfer.py::transfer_encoder_weights` 与 `early_trainer.py`：只写 `encoder.`（含 `decoder.encoder.` 别名），校验 Decoder/分割头未被改写，并断言 Side Head 不存在。新增代码只负责确定性：全 RNG 播种、`cudnn.deterministic=True / benchmark=False / allow_tf32=False`、`use_deterministic_algorithms(warn_only=True)`、单线程增强器、每 step 按 `(batch_seed, epoch, iteration)` 重播种、关闭 `torch.compile`；并在初始化后复核“无 Side Head”和 Decoder/头内容哈希。

必须覆盖 `run_training()` 的原因：nnU-Net 官方 `run_training()` 在 `initialize()` 之后把 `cudnn.deterministic` 置回 `False`、`benchmark=True`，且全程不设随机种子；仅靠构造函数设置无法生效。`on_epoch_end/on_train_end/save_checkpoint/configure_optimizers` 均未覆盖，仍走官方实现（已用 CPU 单 epoch 实跑确认 `checkpoint_best/final` 正常产出）。

## 4. Encoder 迁移核验（CPU，四臂逐一）

用 nnU-Net 官方 `get_trainer_from_args` 真实构网并 `initialize()`，逐臂设置各自中孕 checkpoint：

| 组 | Encoder state_dict 项 | 与中孕 checkpoint 相等 | Encoder 唯一张量 | 内容哈希前 8 位 |
|---|---:|---:|---:|---|
| A | 128 | **128/128** | 64 | `24634b2e` |
| B | 128 | **128/128** | 64 | `75a55b74` |
| C | 128 | **128/128** | 64 | `2e26674b` |
| D | 128 | **128/128** | 64 | `54ea3674` |

四臂 Encoder 哈希两两不同（确认各取各自 checkpoint，未串臂）；参数总数均为 46,335,249（早孕网络无 Side Head，比中孕少 66）。

## 5. Decoder / 7 类分割头一致性

| 组 | 非 Encoder state_dict 项 | 内容 SHA256 |
|---|---:|---|
| A/B/C/D | 140 | `dccc4682d672e473c21e9c0f3b0f497acab4faa6bde19fb96bd12aa736bb5494` |

四臂**同一值**，即早孕 Decoder（含 `transpconvs`）与 7 个分割头在四组间逐张量一致。该一致性来自：构造前统一 `HET_EARLY_SEED=42`，且四臂参数计数、层结构完全相同（同一 `PlainConvUNet` plans）。

## 6. GPU Smoke（GPU 3，共享，未终止他人进程）

使用 Fold 0 真实训练数据与正式增强管线；每臂执行一次真实 `next(dataloader_train)`，前向 + 真实早孕 Loss 反传，**未执行 `optimizer.step()`，未保存 checkpoint**。

| 检查项 | 结果 |
|---|---|
| 输出形状/类别 | 四臂均 `[5, 7, 768, 768]` ✅ |
| 早孕 Loss | 1.9839 / 1.9738 / 1.9887 / 1.9880（A/B/C/D，有限） ✅ |
| 梯度 | 146 个张量有梯度，全局范数 1.492 / 1.489 / 1.484 / 1.486，**无 NaN/Inf** ✅ |
| Side Head | 四臂 `has_side_head=False` ✅ |
| 参数/buffers 变化 | `changed_params=[]`、`changed_buffers=[]`（仅反传，无更新） ✅ |
| Decoder 哈希 | 四臂仍为 `dccc4682…5494` ✅ |
| 增强一致性 | 连续 2 个 step，四臂病例 key、image、target **逐比特相同** ✅ |
| 同 seed 重复 | 同进程同 seed 重复采样，image 逐比特相同 ✅ |
| 确定性开关 | `deterministic_algorithms=True`、`cudnn.deterministic=True`、`benchmark=False` ✅ |
| 重复前向 | 同一 Batch 两次前向输出逐比特相同 ✅ |
| CUDA 告警 | `nll_loss2d_forward_out_cuda_template` 无确定性实现（与 C-2 相同，不宣称位级可复现） ⚠️ |

增强一致性示例：step0 病例 `['card_0748','card_1003','card_1355','card_0772','card_0772']`；step1 `['card_1440','card_0967','card_1424','card_1351','card_0976']`，四臂全部一致。

另外做了 CPU 单 epoch 实跑（1 train step + 1 val step，A 臂）：`run_training` 正常结束并产出 `checkpoint_best.pth`、`checkpoint_final.pth`、`progress.png`，`current_epoch=1`，证明重写循环与官方保存逻辑兼容。

## 7. 正式训练配置（C-3b 冻结）

| 项 | 值 |
|---|---|
| 数据 | `Dataset501_EarlyRetroCardiac`，Fold 0，496 train / 125 val |
| Plans / 配置 | `nnUNetPlans` / `2d`，patch 768×768，batch 5 |
| 网络 | `PlainConvUNet`，3 通道输入，7 类输出，无 Side Head |
| 初始化 | 仅 Encoder 来自各自中孕 `checkpoint_final.pth`；Decoder+7 头全新 |
| seed / batch_seed | 42 / 1042（四臂相同） |
| 预算 | 300 Epoch，SGD lr=0.01、momentum=0.99、nesterov，PolyLR |
| 增强 | 官方 Fold 0 训练增强，单线程、每 step 重播种，四臂同流 |
| 结果根 | `local/het_merged_sideloss_sensitivity/early_fold0_results/`（每臂不同 Trainer 名，互不覆盖） |
| 审计 | `.../early_fold0_encoder_audit/W{000,005,010,020}/encoder_transfer_fold_0.json` |
| 日志 | `.../early_fold0_logs/early_w{000,005,010,020}.log` |
| GPU | GPU 3，允许共享；不使用其他 GPU |

估算：早孕 Fold 0 单臂约 1.5–4.5 h（历史受 GPU 竞争影响），四臂串行约 6–18 h。

## 8. 评价协议（四臂完全一致）

- GT：`local/phase0/fixed_gt_v1.csv`，Fold 0 的 125 例 `manual_card_axis`、`manual_ref_axis`、`manual_full_angle` 均完整（125/125）。这是固定的人工单轴 GT；**不使用医生单轴 Card/Reference GT**（`high` 相关字段不参与本阶段）。
- 预测：`checkpoint_best.pth`，`nnUNetv2_predict`，`2d`、`--disable_tta`，125 例。
- 几何/测量：`src/cardiac_axis/evaluate.py::evaluate_mask_dir`，四臂同一函数、同一 label_ids `(1..6)`，不按某臂结果调整任何后处理参数。
- 指标：Card MAE、Reference MAE、Full Angle MAE、ID4/ID5 Dice、>10°/>20° 失败率、有效覆盖率；逐轴单独报告有效 N（Card 125、Ref/Full 预期 124，由 `evaluate_mask_dir` 实际输出决定）。
- 配对：UID 配对，共同有效集合，10,000 次 Bootstrap，seed 42；四臂两两比较 + 四臂分别 vs E0。
- 脚本自测：把历史预测放入 `validation_best_notta/` 后运行新评价脚本，W000 路径复现 E3-Merged Fold 0 的 Card 3.2460°、Ref 2.3189°、Full 3.7682°，与 `local/evaluation_merged/e3_merged/internal_case_level.csv` 完全一致；同一脚本对 HET-Merged 历史预测也复现 3.3408°/2.2612°/3.7277°（`local/evaluation_merged/het_merged/internal_case_level.csv`）。口径复现正确。

`scripts/56_evaluate...` 在四臂训练完成后运行；脚本会先检查
`fold_0/validation_best_notta/`，若不存在则自动以冻结协议
（`checkpoint_best.pth`、`--disable_tta`、125 例固定输入）调用
`nnUNetv2_predict`，再统一评价：

```bash
python scripts/56_evaluate_het_merged_sideloss_early_fold0.py \
  --results-root local/het_merged_sideloss_sensitivity/early_fold0_results \
  --out-dir local/evaluation_merged/het_merged_sideloss_early_fold0
```

注意：nnU-Net 训练结束时自动写入的 `fold_0/validation/` 使用最终模型且默认镜像，
与本协议不同，脚本**不会**复用它。

## 9. 局限与 C-3b 必须遵守

1. `nll_loss2d` 无确定性 CUDA 实现，只能保证统计可复现，**不得宣称位级可复现**。
2. Fold 0 仅 125 例（Ne 115 / Po 10），是筛选阶段，不足以宣称最终结论；Po 更少，须标注探索性。
3. 四臂只差中孕 Encoder；但中孕四组本身来自单 seed 单次训练，其 Encoder 差异与 λ 的因果关系已由 C-2c 建立，本轮不再重复论证。
4. 评价只做 Card/Reference/Full + ID4/ID5 Dice；不做外部队列、不做五折、不做后处理调参。
5. C-3b 中途不得改动 seed、增强、Plans、patch、batch；若某臂失败应立即停止并报告，不重试、不改参。

## 10. 最终回答

1. **能否公平开展四组迁移？** 能。四臂 Encoder 各自正确、Decoder/头逐张量一致、增强逐比特一致、seed 与确定性开关已固定，唯一变量仍是中孕 Encoder 来源（即 SideLoss 权重）。
2. **哪些历史资产可复用？** 中孕四组 `checkpoint_final.pth`、`experiments/HET_PSM/early_trainer.py` 与 `encoder_transfer.py`、`src/cardiac_axis/evaluate.py`、`local/phase0/fixed_gt_v1.csv`、`eval_E0_fold0_cases.csv`。历史 B2 Fold 0 预测仅用于评价脚本自测，不作新四臂对照。
3. **是否需要重新训练 0.1 组？** 需要。历史 B2 的 0.1 早孕 Fold 0 未受本阶段 seed 控制，不能充当新 W010 臂；四臂均从零开始 Fold 0 训练。
4. **四组如何保证唯一变量是 λ？** 同数据/Plans/patch/batch/增强/seed/300 Epoch/优化器；Decoder 与头由同一 seed 生成且哈希一致；仅中孕 Encoder 不同；早孕无 Side Head、无 Side Loss。
5. **能否进入 C-3b？** **READY，可以进入 C-3b。** 本轮结束，等待批准，不自动启动训练。
