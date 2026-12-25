# 跨孕周胸腔迁移：四路线早孕五折并行适配 v1

## 1. 范围与约束

- 启动日期：2026-12-23；仅启动 Dataset501 早孕五折适配，共 4 路线 × 5 Fold = 20 任务。
- 未重训中孕模型，未重训 E0/E3/HET，未做 External 推理、TTA 评价或 Git 操作。
- 共享 Dataset501 原始元数据保持 7 类；Dataset507 共享元数据保持 9 类，二分类修复仍仅作用于实验专用 trainer。
- 原始 GT、Fold、Manifest 未修改；历史 checkpoint 未覆盖。

## 2. 四条路线与初始化

| 路线 | Trainer | 初始化 | 早孕适配说明 |
|---|---|---|---|
| Binary | `nnUNetTrainer_CGThoraxEarlyBinary` | Binary 中孕 final checkpoint，encoder-only | Decoder 与 7 类头重新初始化 |
| SDF | `nnUNetTrainer_CGThoraxEarlySDF` | SDF 中孕 final checkpoint，encoder-only | 早孕阶段不启用中孕 SDF 辅助损失 |
| AWCL | `nnUNetTrainer_CGThoraxEarlyAWCL` | AWCL 中孕 final checkpoint，encoder-only | 早孕阶段不启用中孕 AWCL 辅助损失 |
| Proto | `nnUNetTrainer_CGThoraxProto` | Binary 中孕 final checkpoint（Teacher+Student encoder） | Teacher 冻结；Student 7 类可训练；原型仅取当前早孕训练 batch 与固定中孕 batch |

### 中孕 checkpoint SHA256（用于早孕初始化）

- Binary：`b5037f3aebd94e4479e06c8645fc0ce3f6f8fe8d7a04580c08bf9599c6b8904a`
- SDF：`9bedd22fb2d7f4f75c5cdc0a1adb22cfed7a678f009323f0a68fba32d302b89c`
- AWCL：`c8f0fd13f868754f8585118cf77f7932ecd2c457e0b3c5a737b92bd85ee2cfb2`
- Proto：复用 Binary SHA256 `b5037f3aebd94e4479e06c8645fc0ce3f6f8fe8d7a04580c08bf9599c6b8904a`

路径根目录：
`local/cross_gestational_thorax/mid_pretraining/results/Dataset507_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890/`
各路线子目录：`nnUNetTrainer_CGThorax{Binary,SDF,AWCL}__nnUNetPlansFrom501__2d/fold_all/checkpoint_final.pth`

## 3. 训练配置与公平性

- 统一 300 Epoch，2D PlainConvUNet，batch size 5，patch 768×768，SGD(0.01/0.99)，PolyLR，DC+CE（含 deep supervision），nnUNet 默认增强。
- 全部使用正式 Dataset501 五折划分（`splits_final.json`，val 数 125/124/124/124/124），相同 Seed 规则：`CG_THORAX_SEED=42`、`CG_THORAX_BATCH_SEED=1042`。
- SDF/AWCL 早孕阶段不叠加中孕辅助 Loss；Proto 使用固定原型对齐实现，未引入全局 `torch.randperm`/`torch.rand`，采样 RNG 与 nnUNet 数据增强流隔离。
- 每 Fold 独立输出目录与日志；每 5 Epoch 保存 `checkpoint_latest.pth`，最佳指标保存 `checkpoint_best.pth`，结束保存 `checkpoint_final.pth`。

## 4. 启动前检查

- 输出目录冲突检查：20 个早孕 Fold 目录启动前均无 `checkpoint_final.pth`，无历史早孕结果被覆盖。
- 数据与元数据检查：Dataset501 为 621 例、7 类、5 折；Dataset507 共享 `dataset.json` 为 9 类。
- 四路线 CPU Smoke Test 全部通过：真实 768×768 batch 前向与 Loss 有限，7 类 GT 范围为 0–6，Proto Teacher 冻结且辅助 Loss 生效。
- 训练器补齐 `save_every=5` 以支持中断安全恢复；其余训练逻辑未改。

## 5. 后台启动与 GPU 分配

- 统一 Launcher：`scripts/71_run_cross_gestational_thorax_early_folds.sh`
- 启动方式：`setsid nohup` 脱离当前 Codex 终端。
- Launcher PID：`1949987`（父进程已脱离；SID=1949987）
- 调度顺序：Fold 0→4 轮转，每 Fold 内 Binary→SDF→AWCL→Proto；每张 GPU 同时运行 1 个任务。
- GPU 池：`4 5 6 7`（避开其他实验占用的 GPU 0–3）。
- 启动日志：`local/cross_gestational_thorax/early_finetune/logs/launcher_20261223_171124.log`

### 已启动任务（Fold 0，四路线全部进入训练）

| 路线 | Fold | GPU | 训练 PID | 日志 | 输出目录 |
|---|---:|---:|---:|---|---|
| Binary | 0 | 4 | 1950024 | `local/cross_gestational_thorax/early_finetune/logs/binary_fold0.log` | `.../nnUNetTrainer_CGThoraxEarlyBinary__nnUNetPlans__2d/fold_0` |
| Proto | 0 | 5 | 1950032 | `local/cross_gestational_thorax/early_finetune/logs/proto_fold0.log` | `.../nnUNetTrainer_CGThoraxProto__nnUNetPlans__2d/fold_0` |
| AWCL | 0 | 6 | 1950031 | `local/cross_gestational_thorax/early_finetune/logs/awcl_fold0.log` | `.../nnUNetTrainer_CGThoraxEarlyAWCL__nnUNetPlans__2d/fold_0` |
| SDF | 0 | 7 | 1950026 | `local/cross_gestational_thorax/early_finetune/logs/sdf_fold0.log` | `.../nnUNetTrainer_CGThoraxEarlySDF__nnUNetPlans__2d/fold_0` |

输出根目录：
`local/cross_gestational_thorax/early_finetune/results/Dataset501_EarlyRetroCardiac/`

### 当前进度快照

- 4 条路线 Fold 0 均已进入 Epoch 16 左右，GPU 4–7 利用率约 96–99%，日志持续写入。
- Fold 0 已生成 `checkpoint_best.pth` 与 `checkpoint_latest.pth`；`checkpoint_final.pth` 尚未生成（训练进行中）。
- 剩余 Fold 1–4 共 16 个任务在队列中，由 Launcher 在 Fold 0 完成后按轮转顺序自动领取。
- 20 个 Fold 均使用独立输出目录、独立日志；已完成的 Fold 不会重复训练，检测到 `checkpoint_latest.pth` 时使用 `--c` 安全恢复。

## 6. 异常与后续

- 启动阶段无路线失败，无缺失 Fold，无启动冲突。
- 未启动 External 推理、统一 TTA 评价或额外路线。
- 后续由后台 Launcher 完成剩余 16 个 Fold；当前 Codex 对话可安全关闭，不影响后台训练进程。
- 待人工指示后再进行统一评价与结果汇总。
