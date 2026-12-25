# 跨孕周胸腔迁移：训练故障修复与恢复准备 v1

**日期：** 2026-12-23  
**范围：** Binary/AWCL 自动验证错误修复、权重核验、SDF 恢复确认、Proto 实现核验；未启动早孕五折训练。

## 1. Binary/AWCL 验证错误根因与修复

- 根因：`get_trainer_from_args()` 先从 Dataset507 `dataset.json` 构建了 9 类 `LabelManager`；`_BaseTrainer.initialize()` 虽然为二分类路线替换成 2 类 `LabelManager`，但没有同步更新 `self.dataset_json["labels"]`。训练路径中 `BinaryThoraxDataset` 已正确把内部 ID6 映射为 `0/1`，因此训练正常；训练结束后 stock `perform_actual_validation()` 仍按 9 类元数据进入预测/导出流程，导致预测通道叠加出现 `tensor a (9) vs tensor b (2)`。
- 核查结果：Dataset507 内部标签为 `0..8`（`label_9` 编码为 8），内部 ID6 是已合并的正式 ID6+ID8 胸腔正类；二分类网络 `decoder.seg_layers[-1]` 输出通道为 2，原始 GT 未改动。
- 修复：仅在实验专用 `experiments/cross_gestational_thorax/trainer.py` 的 `_BaseTrainer.initialize()` 中，对中孕路线将 `dataset_json["labels"]` 同步为 `{"background": 0, "thorax": 1}`；保留 2 类模型头、原始 GT、共享 nnU-Net 核心代码不变。
- 同时保留本实验既有的 `perform_actual_validation()` 跳过完整自动验证的行为，避免生成完整 890 例验证输出；该入口已通过 CPU 检查，能够正常返回而不报 9 vs 2。
- 验证 Smoke Test（CPU，少量既有病例，不保存预测）：`label_heads=2`、`dataset_class=BinaryThoraxDataset`、模型输出形状 `(1, 2, 256, 256)`、GT 唯一值 `[0, 1]`、loss 有限且无 NaN/Inf；观测到的前景 Dice 约 0.86–0.87（仅作维度/数值安全检查，不是正式评价）。

## 2. 已有 checkpoint 核验与 SHA256

根目录：`local/cross_gestational_thorax/mid_pretraining/results/Dataset507_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890/`

| 路线 | 文件 | Epoch | 状态 | SHA256 |
|---|---|---:|---|---|
| Binary | `nnUNetTrainer_CGThoraxBinary__nnUNetPlansFrom501__2d/fold_all/checkpoint_best.pth` | 300 | 可读、2 类头、Encoder 可迁移 | `b4b062c353dd31ff6b96aedee10b7c2a56fd6c5013aa78cb3d262e44fb1759b4` |
| Binary | `.../Binary__nnUNetPlansFrom501__2d/fold_all/checkpoint_final.pth` | 300 | 可读、2 类头、Encoder 可迁移 | `b5037f3aebd94e4479e06c8645fc0ce3f6f8fe8d7a04580c08bf9599c6b8904a` |
| AWCL | `nnUNetTrainer_CGThoraxAWCL__nnUNetPlansFrom501__2d/fold_all/checkpoint_best.pth` | 300 | 可读、2 类头、Encoder 可迁移 | `0c5e409ed1a325958872fd43011585ea484f26a5dfcbc95ae3ebe4e3c3c536ee` |
| AWCL | `.../AWCL__nnUNetPlansFrom501__2d/fold_all/checkpoint_final.pth` | 300 | 可读、2 类头、Encoder 可迁移 | `c8f0fd13f868754f8585118cf77f7932ecd2c457e0b3c5a737b92bd85ee2cfb2` |
| SDF | `nnUNetTrainer_CGThoraxSDF__nnUNetPlansFrom501__2d/fold_all/checkpoint_best.pth` | 300 | 可读、2 类头、Encoder 可迁移 | `23a42baeb2b04345770caa3640cab13449461536c9253b17ec7d5890bd93fc56` |
| SDF | `.../SDF__nnUNetPlansFrom501__2d/fold_all/checkpoint_final.pth` | 300 | 已生成、可读、2 类头 | `9bedd22fb2d7f4f75c5cdc0a1adb22cfed7a678f009323f0a68fba32d302b89c` |

- Binary/AWCL 的四份 checkpoint 均含完整 `network_weights`、`optimizer_state`、`grad_scaler_state`、`logging`、`init_args`；Encoder 参数键完整、均为有限值，可被早孕路线 `transfer_encoder()` 加载。未复制、未重保存、未覆盖任何 checkpoint。
- AWCL 相比 Binary 额外包含 `proj.*` 辅助头（398 vs 396 个网络键）；Encoder 键与 Binary 结构一致。

## 3. SDF 恢复判断与最终状态

- 观察到的中断点为 Epoch 261/300；当时 `checkpoint_best.pth` 已包含网络权重、优化器状态、当前 Epoch、logger/scheduler 状态（`lrs` 列表）和完整训练状态，具备使用原训练器恢复的条件。
- 本轮检查期间，SDF 在已有后台任务中继续运行，候选恢复目录/原来源状态未被我改动；最终自然完成 **300/300 Epoch**，日志出现 `Training done.`，并生成 `checkpoint_final.pth`。
- `checkpoint_final.pth` 与 `checkpoint_best.pth` 均在，Epoch=300、`best_ema≈0.98545`；训练日志完整，训练后自动验证阶段仍触发同类 9 vs 2 架构配置错误（退出码 rc=1），但 checkpoint 已保存且可用于下游迁移。
- 本轮未从头重训 SDF，也未使用 `checkpoint_best` 冒充最后 Epoch；实际状态为已完成 300 epoch。

## 4. Proto 准备状态

- 代码核查：`nnUNetTrainer_CGThoraxProto` 可通过 `CG_THORAX_MID_CHECKPOINT`/`CG_THORAX_TEACHER_CHECKPOINT` 加载 Binary Encoder；Teacher 由 `CrossGestationalProtoTeacher` 冻结（eval + `requires_grad=False`），Student 为 7 类早孕网络并保留可训练参数。
- Teacher loader 使用 `BinaryThoraxDataset` 读取中孕数据，内部 ID6 映射为胸腔正类（正式 ID6+ID8 已合并在内）；Teacher 特征来自 1/16 encoder stage，原型对齐只作用于早孕 Student 当前训练 batch 的早孕前景区域。
- Fold 数据由 nnU-Net `splits_final.json` 的当前 fold train/val 划分控制，未发现测试/验证数据进入 Student 训练；中孕 Teacher 数据按实验设计使用全部 890 例，无早孕验证泄漏。
- 本轮未启动 Proto 训练、未启动任何早孕五折训练、未生成早孕输出。

## 5. 尚未解决的问题

- 训练后自动验证路径在本轮修复前已触发 9 vs 2；新代码已修正元数据同步，但历史日志本身保留当时的异常记录，后续评价应使用修复后的独立验证/推理入口，不依赖历史自动验证输出。
- 四路线早孕五折仍未启动（均为 0/5）；是否启动需人工批准。
- 若后续需要正式多类验证导出，仍需在评价阶段明确统一验证配置，但本实验专用二分类训练/迁移层已可加载现有权重。
