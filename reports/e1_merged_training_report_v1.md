# E1-Merged：890 例中孕胸腔语义修正预训练报告

**日期：** 2026-12-09

**状态：** **PASS — E1-Merged 训练完成 300/300 epoch，checkpoint 可用。**

本轮只训练 E1-Merged，未启动 E3 或 HET-PSM，未做模型推理或额外预测。

## 1. 数据与实验定义

| 项目 | 值 |
|---|---|
| Dataset ID | **507** |
| 完整名称 | `Dataset507_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890` |
| 病例数 | 890（历史 E1 图像 SHA256 去重集） |
| 输入 | 3 通道 2D PNG |
| 标签 | 内部 `{0,1,2,3,4,5,6,7,8}` |
| 正式 ID9 | 内部 ID8（室间隔） |
| 正式 ID8 | 已合并入正式 ID6（胸腔） |
| 映射版本 | `merged_thorax_8to6__septum_formal9_internal8__v1` |
| Plans | `nnUNetPlansFrom501` |
| 预处理缓存 | Dataset507 独立缓存，890/890/890 |

数据准备详见 `reports/e1_merged_890_dataset_preflight_v1.md`。本轮没有重新创建数据、重新合并标签或重新执行预处理。

## 2. GPU

| 项目 | 值 |
|---|---|
| 物理 GPU | **3** |
| 型号 | NVIDIA H20-3e |
| 显存 | 143,771 MiB |
| 驱动 | 535.216.03 |
| CUDA | 12.2 |
| 启动时 GPU 3 空闲显存 | 约 71,649 MiB |
| 沙箱内可见性 | Codex 沙箱看不到 `/dev/nvidia*`；训练在沙箱外执行 |

GPU 3 同时有其他用户任务，但空闲显存足以启动；本轮没有终止或抢占其他任务。

## 3. 实际训练配置

训练命令：

```bash
nnUNetv2_train 507 2d all -tr nnUNetTrainer_300Epochs -p nnUNetPlansFrom501
```

| 参数 | 实际值 | 与历史 E1 对比 |
|---|---|---|
| Trainer | `nnUNetTrainer_300Epochs` | 相同 |
| 网络 | `PlainConvUNet`，8 stages | 相同 |
| features | `[32,64,128,256,512,512,512,512]` | 相同 |
| 输入/输出 | 3 输入，9 输出（背景 + 8 前景） | 输出类别数因标签合并由 10 变为 9 |
| Patch | `768 × 768` | 相同 |
| Batch size | 5 | 相同 |
| Spacing | `[1.0, 1.0]` | 相同 |
| Fold | `all` | 相同；890 例同时用于训练与同数据监控 |
| Epochs | 300 | 相同 |
| 优化器 | SGD，momentum 0.99，nesterov | 相同 |
| 初始学习率 | 0.01，PolyLRScheduler（horizon=300） | 相同 |
| 增强 | nnU-Net 默认 | 相同 |
| 初始化 | 随机，未加载历史 E1 权重 | 相同（从头训练） |
| 随机种子 | stock `nnUNetTrainer` 默认 | 相同（未额外固定） |

唯一实验变量是胸腔标签监督从原正式 ID6/ID8 分离改为 ID8→ID6 合并，并通过内部编码把正式 ID9 映射为内部 ID8。

## 4. 训练完成情况

| 项目 | 结果 |
|---|---|
| Fold | `all` |
| 完成 Epoch | **300/300** |
| 训练正常结束 | 日志记录 `Training done.` |
| NaN / Inf | 未发现 |
| 平均 epoch 时间 | 约 36.85 秒 |
| 累计 epoch 时间 | 约 3.07 小时 |
| 训练日志 | `local/mid_pretraining/results_nnunet/Dataset507_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890/nnUNetTrainer_300Epochs__nnUNetPlansFrom501__2d/fold_all/training_log_2026_12_9_11_52_37.txt` |
| 训练输出目录 | `.../Dataset507.../nnUNetTrainer_300Epochs__nnUNetPlansFrom501__2d/fold_all` |

### 训练收尾异常

训练本身完成 300 epoch 并成功保存 `checkpoint_final.pth`。随后 nnU-Net 自动验证汇总阶段报错：

```text
FileNotFoundError: .../Dataset507_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890/gt_segmentations
```

原因是预处理目录缺少 nnU-Net 标准的 `gt_segmentations` 副本，不是训练失败。该目录已用 Dataset507 的 890 个内部编码标签补齐，未修改标签内容，也未重新执行预处理。

补齐后再次调用 `nnUNetv2_train` 时，nnU-Net 没有从最终 checkpoint 恢复，而是重新创建了一条训练日志并开始新训练。该进程已立即停止；其不完整日志已删除。**`checkpoint_final.pth` 仍是首轮完整 300 epoch 的产物（current_epoch=300，best EMA Dice=0.97169），没有被覆盖。** 最终验证指标由首轮 15:04–15:05 生成的验证预测与补建 GT 直接计算，没有混入二次重跑的预测。

## 5. 训练与验证结果

`fold=all` 为同数据监控：890 个验证病例全部也参与训练，因此以下指标**不是独立验证、外部测试或泛化指标**。

| 指标 | E1-Merged（Dataset507） | 历史 E1（Dataset503） |
|---|---:|---:|
| 监控病例数 | 890 | 890 |
| 前景平均 Dice | **0.976772** | 0.978358 |
| 前景平均 IoU | **0.955018** | 0.958061 |
| 最终 epoch train loss | -0.9113 | -0.9127 |
| 最终 epoch val loss | -0.9346 | -0.9386 |
| 最佳 val loss | -0.9388 | -0.9387 |
| 最佳 EMA pseudo Dice | 0.971690 | — |

### 各标签 Dice / IoU

| 内部 ID | 正式语义 | Dice | IoU |
|---:|---|---:|---:|
| 1 | 左心房 | 0.979338 | 0.959828 |
| 2 | 左心室 | 0.982124 | 0.965054 |
| 3 | 右心房 | 0.979796 | 0.960554 |
| 4 | 右心室 | 0.982428 | 0.965590 |
| 5 | 胸椎 | 0.979957 | 0.961231 |
| 6 | 胸腔（原 6+8） | 0.985092 | 0.970734 |
| 7 | 心内缘 | 0.960431 | 0.924386 |
| 8 | 室间隔（正式 ID9） | 0.965009 | 0.932769 |

说明：历史 E1 报告未包含 HD95，本轮保持同一指标口径，不把未定义的 HD95 当作可比结论。历史 E1 的 10 类结果不能逐类与新 9 类直接比较；上表仅列出当前内部编码下的有效类别。

## 6. Checkpoint 与完整性

| 文件 | 路径 | SHA256 |
|---|---|---|
| `checkpoint_final.pth` | `local/mid_pretraining/results_nnunet/Dataset507_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890/nnUNetTrainer_300Epochs__nnUNetPlansFrom501__2d/fold_all/checkpoint_final.pth` | `e898dbc5386fbe0ac56a9214d768aed833dbc84af15d0afd428f15e3efa01268` |
| `checkpoint_best.pth` | 已删除 | 不保留（二次误启动覆盖过，不能用） |

`checkpoint_final.pth` 核验：

- `current_epoch = 300`
- `trainer_name = nnUNetTrainer_300Epochs`
- `_best_ema = 0.97168964`
- `network_weights` 共 396 个 state_dict 条目
- encoder 条目 256 个（`encoder.` 与 `decoder.encoder.` 别名），唯一 encoder 张量 128 个
- encoder 参数总量 37,762,368
- 14 个 `.seg_layers.` 条目
- 所有 encoder 张量为 float32

## 7. E3 Encoder Transfer 兼容性

现有 E3 loader：

- `src/nnunet_ext/nnUNetTrainer_E3EncoderOnly.py::transfer_encoder_weights`
- 读取 checkpoint 的 `network_weights`
- 只复制 `encoder.` / `decoder.encoder.` 键
- 不复制 decoder 或 `seg_layers`
- fold 无关；每个 E3 fold 独立重新加载同一份 E1 encoder

历史 E3 协议使用 `checkpoint_final.pth`，不是 `checkpoint_best.pth`：

```text
experiments/E3_encoder_only_transfer/config.json
source_checkpoint = local/mid_pretraining/results/checkpoint_final.pth
```

本轮 `checkpoint_final.pth` 的 encoder 键集合、参数形状和数量均与历史 E1 的 10 类模型一致（encoder 不依赖输出头类别数）。E3 loader 可以加载该权重；decoder 和 7 类分割头仍会重新初始化。

**结论：满足 E3 Encoder Transfer 的结构要求。**

## 8. 下一阶段

E1-Merged 可以作为 E3-Merged 和 HET-PSM-Merged 的 Encoder 来源，但下游实验应显式指向 Dataset507 的新 `checkpoint_final.pth`，不要继续使用历史 Dataset503 的权重路径。

是否可进入 E3 与 HET 并行训练：

- **E3-Merged：READY（数据与 Encoder 来源层面）。** 需要把 `E3_MID_CHECKPOINT` 指向本报告的 `checkpoint_final.pth`，并保持 E3 原训练配置不变。
- **HET-PSM-Merged：需单独检查。** 之前已记录 `nnUNetTrainer_HETPSMMid` 对 10 类标签有硬校验；本轮未修改 HET 代码，也未启动 HET。该阻断不影响 E3。

本轮未启动 E3 或 HET-PSM，等待下一步指令。

## 9. 文件

保留：

- Dataset507 原始数据和预处理缓存
- nnU-Net 标准训练产物、`checkpoint_final.pth`（`checkpoint_best.pth` 已删除，见下）
- 上述训练日志
- 本报告

`checkpoint_best.pth` 已删除：首轮完整训练结束后，一次误启动的短训练覆盖了它；`checkpoint_final.pth` 与首轮验证预测未受影响。

没有保存额外 CSV、Notebook、PNG 接触表、临时脚本或 checkpoint 副本。
