# HET-Merged Side Head 早孕迁移 S4a Fold 0 正式预测报告 v1

日期：2026-12-18  
性质：Fold 0 正式预测（A/B/C）；**预测启动即失败，未产出预测结果**。未修改训练代码/Trainer/checkpoint/GT/Fold/Manifest/历史报告，未执行 Git 操作。  
依据：`reports/het_merged_sidehead_transfer_S0_protocol_v1.md`、`..._S3_fold0_training_v1.md`、`..._S2_gpu_smoke_v1.md`、`scripts/56_evaluate_het_merged_sideloss_early_fold0.py`、`reports/het_merged_sideloss_stageC3c_prediction_v1.md`。

## 1. 结论

**BLOCKED。** S1 实现冻结的 `HETMergedSideHeadTransferBase.build_network_architecture` 是实例方法（签名缺 `self` 对应的类级调用绑定），而 nnUNetv2 推理入口 `nnUNetv2_predict` 按类静态方法调用它，导致 A/B/C 三组预测在模型构建阶段全部 `TypeError` 退出（exit=1），三组 125 例正式预测均未产出。按本轮“不修改 Trainer，遇错立即停止”的约束，停止执行并上报，未重试。

## 2. 预测前核对（已完成部分）

| 项 | 结果 |
|---|---|
| checkpoint 选择 | 统一 `checkpoint_best.pth`（与 C-3a/C-3c 冻结协议一致） |
| A `checkpoint_best.pth` SHA256 | `4523ea2a70df78bb0e29f4dbb21c1baa96f7ee11385443eb5a4e605ebd256af2`（与 S3 一致） |
| B `checkpoint_best.pth` SHA256 | `3b338e5fb4da96d366cc744f1b85ec12d3d7e0c5ae056f498b8962140ec637d4`（与 S3 一致，epoch 217） |
| C `checkpoint_best.pth` SHA256 | `a899b85b7f1f07df56a45089bd3fc669e90e01fd4d0eb9fc8c6ceaab86c9bb17`（与 S3 一致） |
| checkpoint 可加载/组别 | 通过：A 396 张量无 `side_head.*`；B/C 398 张量含 `side_head.conv.weight/bias`（66 参数） |
| 输入 | `local/m1_1_spatial_dual_axis/evaluation/internal_inputs/fold_0` 共 125 例（C-3a 冻结输入） |
| 冻结命令 | `nnUNetv2_predict -i <inputs> -o <validation_best_notta> -d 501 -c 2d -f 0 -tr <Trainer> -p nnUNetPlans -chk checkpoint_best.pth --disable_tta` |
| GPU | 空闲 GPU 0/1/2 可用（未终止其他进程） |

## 3. 失败详情

三组分别在 GPU 0/1/2 上并行执行，约 25 s 内均以 exit=1 退出，输出目录为空（0 PNG）：

```
Found class nnUNetTrainer_HETMergedSideHeadEarlyA in HET_MERGED_SIDEHEAD_TRANSFER.transfer_trainer
Using trainer 'nnUNetTrainer_HETMergedSideHeadEarlyA' from: .../experiments
Traceback (most recent call last):
  File ".../nnunetv2/inference/predict_from_raw_data.py", line 104, in initialize_from_trained_model_folder
    network = trainer_class.build_network_architecture(
TypeError: HETMergedSideHeadTransferBase.build_network_architecture() missing 1 required positional argument: 'num_output_channels'
```

- 根因：`experiments/HET_MERGED_SIDEHEAD_TRANSFER/transfer_trainer.py:216` 中
  `def build_network_architecture(self, plans_manager, configuration_manager, num_input_channels, num_output_channels, ...)`
  为实例方法；而 `nnunetv2/inference/predict_from_raw_data.py:101-111` 通过 `inspect.signature` 检查 `plans_manager` 后直接 `trainer_class.build_network_architecture(...)` 类调用（不实例化 Trainer），`self` 被吞掉造成参数错位/缺少 `num_output_channels`。
- 对照：C-3b（`experiments/HET_MERGED_SIDE_SENSITIVITY/early_trainer.py`）未覆盖 `build_network_architecture`，继承 `nnUNetTrainer` 的 `@staticmethod` 实现，故其 C-3c 预测正常；本 S1 实现因需要按 arm 选择网络类别（A vs B/C），将方法改为实例方法，未保留 `@staticmethod`，导致推理接口不兼容。
- 影响范围：A/B/C 三组（B/C 依赖 `self.use_side_head` 选择 `EarlySideHeadConvUNet`，A 依赖 `self.use_side_head` 选 `EarlyPlainConvUNet`）。
- GPU 资源与外部进程无异常；失败并非 OOM 或数据问题。

## 4. 完成性与文件状态

- 预测结果：**未产出**；三组 `validation_best_notta/` 空目录已删除，恢复到训练后原状。
- 预测覆盖率：0/125（三组均 0）；**未运行任何评价或指标计算**。
- 训练产物（`checkpoint_best.pth`/`checkpoint_final.pth`/`training_log_*.txt`/`validation/`）未修改。
- 临时预测脚本/日志已清理；仅保留本报告。
- 说明：S3 训练结束时由 nnUNet 自动生成的 `validation/` 目录使用 `checkpoint_final.pth` + 默认镜像（非冻结协议），按 C-3a 协议不可复用，故未计入完成预测。

## 5. 建议的最小修复（需人工批准，本轮未实施）

在 `experiments/HET_MERGED_SIDEHEAD_TRANSFER/transfer_trainer.py` 中，将 `build_network_architecture` 改为 `@staticmethod` 兼容签名，或通过类属性/子类覆写实现无 `self` 的静态入口，使 `nnUNetv2_predict` 能按类调用；同时保持三组网络构建与初始化完全不变（A→`EarlyPlainConvUNet`，B/C→`EarlySideHeadConvUNet`）。修复后需重新做 CPU 构建/加载与推理烟测，再重跑本 S4a 预测。

## 6. 最终判断

**BLOCKED**：因 S1 Trainer 的 `build_network_architecture` 与 nnUNetv2 推理接口不兼容，A/B/C 三组 Fold 0 正式预测均未完成（0/125）。在人工批准修复该接口前，不进入 S4a 重跑或 S4b 评价。

---

## 7. 接口修复与 CPU 验证（2026-12-18 追加）

性质：仅 CPU 验证。未训练、未推理、未使用 GPU、未修改 GT/Fold/Manifest/checkpoint、未启动 S4a 正式预测、未执行 Git 操作。保留上方原始 BLOCKED 记录，不覆盖。

### 7.1 修复内容

`experiments/HET_MERGED_SIDEHEAD_TRANSFER/transfer_trainer.py` 中
`HETMergedSideHeadTransferBase.build_network_architecture`：

- 由实例方法 `def build_network_architecture(self, ...)` 改为 `@classmethod def build_network_architecture(cls, ...)`，与安装版 `nnunetv2.training.nnUNetTrainer.nnUNetTrainer.build_network_architecture`（`@staticmethod`，签名 `(plans_manager, configuration_manager, num_input_channels, num_output_channels, enable_deep_supervision=True)`）在调用方式上对齐：`nnUNetv2_predict` 的 `trainer_class.build_network_architecture(...)` 类调用现在可正常工作。
- 组别选择改为 `bool(getattr(cls, "use_side_head", False))`，即由子类类属性决定：A 重建 `EarlyPlainConvUNet`（无 Side Head），B/C 重建 `EarlySideHeadConvUNet`（含 Side Head）。不再依赖实例状态或全局可变变量。
- B/C 的 `side_init_seed` 在类调用下从环境变量 `HET_SIDE_INIT_SEED` 读取（默认 4242，与 S0/S1 一致）；该值仅影响新构造时的随机初值，推理随后被 checkpoint 严格覆盖，不影响权重。
- 未改动网络结构、参数名称、Loss、优化器、训练循环；未修改 C-3b 或其他历史 Trainer。训练期行为不变（同一 `_apply_main_network_init`、同一构造顺序）。

### 7.2 三组 checkpoint 严格加载（CPU，类调用方式）

使用 S3 `checkpoint_best.pth`，按 `nnUNetv2_predict` 完全相同的类调用重建网络并 `load_state_dict(strict=True)`：

| 组 | checkpoint_best SHA256（与 S3 一致） | 重建成网络类 | Side Head | 张量数 | strict 加载 | 主输出 |
|---|---|---|---|---|---|---|
| A | `4523ea2a…bd256af2` | `EarlyPlainConvUNet` | 无 | 396/396 | 无 missing / 无 unexpected | `(1,7,256,256)` |
| B | `3b338e5f…0ec637d4` | `EarlySideHeadConvUNet` | 有（66 参数） | 398/398 | 无 missing / 无 unexpected | `(1,7,256,256)` |
| C | `a899b85b…86c9bb17` | `EarlySideHeadConvUNet` | 有（66 参数） | 398/398 | 无 missing / 无 unexpected | `(1,7,256,256)` |

- 三组 checkpoint 文件 SHA256 与 S3 §6 完全一致，未重新初始化、未写回 checkpoint。
- 加载后逐张量比对 `net.state_dict()` 与 checkpoint：A 396/396、B 398/398、C 398/398 全部 `torch.equal` 为真。
- B/C 的 Side Head 形状为 `side_head.conv.weight (2,32,1,1)` + `side_head.conv.bias (2,)`，合计 66 参数。
- 网络 `forward` 只走七类主分割头；Side Head 不参与推理输出。

### 7.3 测试结果

`experiments/HET_MERGED_SIDEHEAD_TRANSFER/tests/test_cpu_protocol.py` 新增 3 项接口回归测试（未新建测试文件）：

- `test_build_is_callable_without_instance`：签名无 `self`，含 `plans_manager`/`num_output_channels`。
- `test_class_call_selects_correct_network`：类调用下 A→无 Side Head、B/C→有 Side Head，主输出 7 类。
- `test_real_checkpoint_strict_load`：对真实 S3 best checkpoint 做 SHA256 校验 + `strict=True` 全量等值加载。

命令：`python -m unittest experiments.HET_MERGED_SIDEHEAD_TRANSFER.tests.test_cpu_protocol -v`
结果：**22/22 通过**（原有 19 项 + 新增 3 项，约 9.1 s，纯 CPU）。

### 7.4 最终判断

**READY（CPU 接口修复与加载验证通过）。** A/B/C 三组均可按 nnUNetv2 的类调用方式重建并严格加载 S3 best checkpoint，主输出为 7 类，Side Head 不参与推理。S4a 正式预测尚未重跑，等待人工批准。

---

## 8. S4a 正式预测（2026-12-18 重跑，2026-12-18 追加）

性质：Fold 0 正式预测（A/B/C），使用上一节修复后的 S1 Trainer。未训练、未修改 Trainer/checkpoint/GT/Fold/Manifest/历史报告、未执行 Git 操作；**未计算 MAE、Dice 或 Bootstrap，未做模型排名**。保留原 BLOCKED 记录与修复记录。

### 8.1 预测前检查

| 项 | 结果 |
|---|---|
| S4a 接口修复 | 已完成，CPU 测试 **22/22** 通过（原 19 + 新增 3） |
| A `checkpoint_best.pth` SHA256 | `4523ea2a70df78bb0e29f4dbb21c1baa96f7ee11385443eb5a4e605ebd256af2`（与 S3 一致） |
| B `checkpoint_best.pth` SHA256 | `3b338e5fb4da96d366cc744f1b85ec12d3d7e0c5ae056f498b8962140ec637d4`（与 S3 一致） |
| C `checkpoint_best.pth` SHA256 | `a899b85b7f1f07df56a45089bd3fc669e90e01fd4d0eb9fc8c6ceaab86c9bb17`（与 S3 一致） |
| 验证集 | C-3a 冻结 125 例（`local/m1_1_spatial_dual_axis/evaluation/internal_inputs/fold_0`） |
| 训练类调用 | 三组均能按 `nnUNetv2_predict` 的类调用方式重建并严格加载（§7.2 已验证） |

### 8.2 预测协议

命令（A/B/C 完全一致，仅 Trainer 不同）：

```
CUDA_VISIBLE_DEVICES=<gpu> nnUNetv2_predict \
  -i local/m1_1_spatial_dual_axis/evaluation/internal_inputs/fold_0 \
  -o local/het_merged_sidehead_transfer/S3_fold0_results/Dataset501_EarlyRetroCardiac/<Trainer>__nnUNetPlans__2d/fold_0/validation_best_notta \
  -d 501 -c 2d -f 0 -tr <Trainer> -p nnUNetPlans -chk checkpoint_best.pth --disable_tta
```

- 三组均使用 `checkpoint_best.pth`、`--disable_tta`、Plans `nnUNetPlans`、config `2d`；未重新预处理。
- 推理仅走七类主分割头（Side Head 不参与预测）。
- 输出为三组独立、全新目录 `.../fold_0/validation_best_notta/`（此前为空，无覆盖）。
- GPU：A 用 GPU 0，B 用 GPU 7，C 与 B 在 GPU 7 顺序执行；未终止其他任务。

### 8.3 完成性核验

| 组 | GPU | 退出码 | 预测 PNG | UID 唯一 | 与冻结输入一致 | 缺失/重复/损坏 | 尺寸与原图一致 | 标签范围 | 空预测 |
|---|---|---|---|---|---|---|---|---|---|
| A | 0 | 0 | 125 | 125 | 是 | 0 / 0 / 0 | 125/125 | 0–6 | 0 |
| B | 7 | 0 | 125 | 125 | 是 | 0 / 0 / 0 | 125/125 | 0–6 | 0 |
| C | 7 | 0 | 125 | 125 | 是 | 0 / 0 / 0 | 125/125 | 0–6 | 0 |

- 三组 UID 集合互相完全一致且等于 C-3a 冻结 125 例（`ALL_UID_IDENTICAL=True`）。
- 全部 375 张预测 PNG 可读，无损坏；与对应输入图像空间尺寸逐例一致（0/375 不匹配）。
- 没有任何组出现缺失病例或额外病例；**覆盖率 125/125（100%）× 3 组**。

### 8.4 预测资产

- 路径：`local/het_merged_sidehead_transfer/S3_fold0_results/Dataset501_EarlyRetroCardiac/<Trainer>__nnUNetPlans__2d/fold_0/validation_best_notta/`
- 其中 `<Trainer>` 分别为 `nnUNetTrainer_HETMergedSideHeadEarlyA`、`...EarlyB`、`...EarlyC`。
- 保留：三组 125 张正式预测 PNG 及 nnU-Net 自动写入的元文件（`dataset.json`、`plans.json`、`predict_from_raw_data_args.json`）。
- 未保存 checkpoint 副本、逐例身份汇总、冗余 CSV/JSON 或大量日志；临时脚本与日志已清理。

### 8.5 本轮判断

**READY**：三组 Fold 0 正式预测均完成 125/125，UID 一致、无损坏/缺失，协议与冻结配置一致。本轮不计算评价指标，等待 S4b 统一评价。
