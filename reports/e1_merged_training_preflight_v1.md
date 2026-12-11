# E1-Merged：中孕胸腔语义修正后的预训练（训练前审计）

**日期：** 2026-12-09

**状态：** **BLOCKED — 未启动训练。**

**原因：** 当前执行环境没有可见 GPU；同时 Dataset506 是 905 例，而历史 E1 实际训练的是按图像 SHA256 去重后的 890 例。二者都不是可以通过自行调参或改代码解决的问题。

本轮未生成 checkpoint、未启动任何训练或预测、未修改 Dataset506、Dataset503、Dataset504、早孕数据、GT、Fold 或历史模型。

## 1. 数据与预处理检查

| 项目 | 结果 |
|---|---|
| Dataset506 名称 | `Dataset506_MidPregnancyCardiac_MergedThorax_Encoded` |
| Dataset ID | 506 |
| 图像 | 905 |
| 标签 | 905 |
| 预处理图像 `.b2nd` | 905 |
| 预处理分割 `_seg.b2nd` | 905 |
| `.pkl` | 905 |
| 缓存完整性 | 通过；此前已完成 905/905 逐例核验 |
| 内部标签 | `{0,1,2,3,4,5,6,7,8}`，连续 |
| 内部 ID8 | 对应正式 ID9（室间隔） |
| 内部 ID9 | 不存在 |
| 输出类别数 | 背景 + 8 个前景 = **9** |

Dataset506 的 `dataset.json`、fingerprint、plans 和 2D 预处理缓存均存在。没有重复执行 fingerprint、plans 或 preprocessing。

## 2. 与历史 E1 的训练集差异（关键阻断）

历史 E1 并不是在全部 905 例上训练，而是在删除 15 个图像 SHA256 重复病例后训练 **890 例**：

| 项目 | 历史 E1（Dataset503） | 本轮 Dataset506 |
|---|---:|---:|
| 原始图像 | 905 | 905 |
| 唯一图像 SHA256 | 890 | 890 |
| 重复组 | 15 组 × 2 | 15 组 × 2 |
| 实际训练病例 | **890** | **905** |
| 排除病例 | 15 | 0 |

历史排除规则：每组保留字典序最小的 `case_id`。15 个被排除病例为：

```text
mid_0023  mid_0025  mid_0169  mid_0170  mid_0171
mid_0173  mid_0180  mid_0181  mid_0182  mid_0796
mid_0834  mid_0835  mid_0845  mid_0859  mid_0868
```

这些重复组的图像相同，但掩膜不同。历史 E1 未合并、替换或按 Dice/面积挑选掩膜，只保留了字典序最小的病例自身的掩膜。Dataset506 目前保留全部 905 例，因此训练集会多出这 15 个重复图像病例。

### 为什么这是阻断

任务要求“唯一实验变量是中孕胸腔标签语义修正”，并要求“训练划分及 Fold 策略不变”。但 890 例去重集与 905 例全集不是同一个训练划分；如果直接训练 905 例，就无法把结果差异只归因于 8→6 的标签修正。这里需要明确选择：

- 沿用历史 E1 去重后的 **890 例**，只改变标签语义；或
- 明确改为 **905 例全集**，并接受训练集本身也发生变化。

本轮没有擅自选择，因为任一选择都会改变实验解释，且会重新生成数据子集或预处理缓存。

## 3. Fold 与随机性

历史 E1 使用：

- `fold=all`
- 所有训练病例同时作为同数据监控集
- 无独立验证集或测试集

nnU-Net 2.8.1 的 `fold=all` 直接取预处理目录中全部病例，不读取 `splits_final.json`。Dataset506 当前没有 `splits_final.json`；这对 `fold=all` 不是缺失依赖，但意味着 Dataset506 的训练集就是缓存中的全部 905 例。

历史 E1 使用 stock `nnUNetTrainer` 默认随机性；没有实验级固定种子。`nnUNetTrainer_300Epochs` 仅把 `num_epochs` 从 1000 改为 300。Dataset506 继续使用该 Trainer 时，网络结构、优化器、学习率策略、增强和 epoch 数可以保持一致，但训练集规模与重复病例仍需先确定。

## 4. 网络与 E3 Transfer 兼容性

| 检查 | 结果 |
|---|---|
| 网络 | `PlainConvUNet` |
| 输入通道 | 3 |
| stages | 8 |
| features | `[32,64,128,256,512,512,512,512]` |
| patch | `768 × 768` |
| batch size | 5 |
| spacing | `[1.0, 1.0]` |
| 输出头 | 9 |
| E1 checkpoint 格式 | `network_weights` state dict |
| E3 自定义 loader | `transfer_encoder_weights()` |
| E3 encoder key 前缀 | `encoder.` / `decoder.encoder.` |
| 旧 E1 encoder state_dict 条目 | 128 |
| 旧 E1 encoder 唯一参数对象 | 64 |
| 旧 E1 encoder 张量数 | 37,762,368 |

历史 E1 checkpoint：

```text
local/mid_pretraining/results/checkpoint_final.pth
SHA256 df94a1d9aac1557a50d63856d684ef236508b45731dbcfd3479c85493314cd9f
```

E3 的 encoder-only loader 只按 encoder 键复制张量，不依赖中孕输出头类别数。Dataset506 的 encoder 结构与历史 E1 相同，因此新 E1-Merged checkpoint 可以被未来 E3 loader 使用。该兼容性只说明“可加载”，不构成训练已完成的证据。

## 5. Plans 一致性

Dataset506 plans 与历史 E1 plans 的 2D 配置一致：

- `DefaultPreprocessor`
- `PlainConvUNet`
- 8 stages
- `768 × 768`
- batch size 5
- `[1.0, 1.0]` spacing
- `ZScoreNormalization`
- `nnUNetPlansFrom501_2d`

差异仅为数据集绑定和 Dataset506 fingerprint 重算的强度统计。旧 Dataset503 的预处理缓存没有被复用。

## 6. GPU 检查（关键阻断）

实际执行结果：

```text
nvidia-smi: NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver
torch.cuda.is_available() == False
torch.cuda.device_count() == 0
/dev/nvidia* : No such file or directory
```

当前执行环境没有 NVIDIA 设备节点，无法看到任何 GPU。按要求不能默认使用 GPU0，也不能终止其他训练进程；在没有可见 GPU 的情况下也无法完成“GPU 有足够显存”的检查或记录 GPU 编号与型号。

因此本轮无法开始 E1-Merged 训练。

## 7. 训练前检查汇总

| 检查项 | 结果 |
|---|---|
| Dataset506 与缓存存在 | PASS |
| 内部标签连续 0–8 | PASS |
| 内部 ID8 = 室间隔 | PASS |
| 输出类别数 9 | PASS |
| 2D Plans 与 E1 方案一致 | PASS |
| Encoder 可被 E3 loader 加载 | PASS（结构层面） |
| GPU 可见且有足够显存 | **BLOCKED** |
| 训练集与历史 E1 完全一致 | **BLOCKED（905 vs 890）** |

**结论：BLOCKED，未启动 E1-Merged 训练。**

继续前需要确认：

1. 将训练集恢复为历史 E1 的 890 例去重集，还是明确改为 905 例全集。
2. 提供可见的 GPU（记录物理编号与型号）及足够显存。

在这两项明确之前，不生成新的 E1-Merged 训练目录、不创建 checkpoint、不启动训练。
