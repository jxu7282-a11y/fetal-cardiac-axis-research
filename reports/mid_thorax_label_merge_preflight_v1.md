# Phase 0：中孕胸腔标签合并与训练前准备

**日期：** 2026-12-08  
**状态：** **BLOCKED — 数据版本已创建并通过像素审计，但 nnU-Net 2.8.1 不支持当前非连续标签，未生成 fingerprint/plans/preprocessing cache。**  
**训练/预测：** 未启动。

## 1. 结论摘要

- 已从原始 Dataset503 创建独立的 **Dataset504_MidPregnancyCardiac_MergedThorax**。
- 编号审计：`Dataset504` 裸编号并非全局空闲；`Dataset504_R1TargetOnly` 已存在于 `local/r1_selective_supervision/`。本轮未覆盖它，正式名称必须使用完整 Dataset 名，不可用裸 `504` 指代。
- 严格只执行 `8 → 6`；ID9 仍为 ID9；早孕数据未触碰；原始 Dataset503 未覆盖。
- 905/905 例完成逐像素验证，所有像素不变量通过。
- 当前安装的 nnU-Net **2.8.1** 在官方 `verify_dataset_integrity` 中要求标签连续 `0,1,2,...`，Dataset504 的 `{0,1,2,3,4,5,6,7,9}` 被拒绝。
- 即使绕过 integrity，默认预测导出 `LabelManager.convert_probabilities_to_segmentation()` 直接返回通道号；9 个输出头的最后一类会导出为 **8**，而不是语义 ID **9**。
- 因禁止自行重新编号 ID9，本轮不生成 fingerprint、plans 或 preprocessing cache，不进入 E1-Merged 训练。

## 2. 数据路径与 ID

| 项目 | 值 |
|---|---|
| 原始中孕数据集 | `local/mid_pregnancy_preparation/Dataset503_MidPregnancyCardiac` |
| 原始 Dataset ID | `503` |
| 新中孕数据集 | `local/mid_pregnancy_preparation/Dataset504_MidPregnancyCardiac_MergedThorax` |
| 新 Dataset ID | `504` |
| 编号冲突检查 | 本轮目标目录原先不存在；但项目中已存在 `Dataset504_R1TargetOnly`（R1 独立目录），因此正式引用必须使用完整名称 `Dataset504_MidPregnancyCardiac_MergedThorax`，不能只写裸编号 `504` |
| 图像 | 905 个 RGB PNG；全部硬链接复用，未复制、未修改 |
| 标签 | 905 个单通道 PNG；全部由原标签独立重新生成 |
| 图像/标签配对 | 905/905；`mid_XXXX_0000.png` ↔ `mid_XXXX.png` |
| 原始数据格式 | PNG 2D，`NaturalImage2DIO`，3 通道，无 NIfTI affine/spacing 元数据 |

原始 E1 的 nnU-Net 根目录为：

- `nnUNet_raw=local/mid_pretraining/dataset`
- `nnUNet_preprocessed=local/mid_pretraining/preprocessed`
- `nnUNet_results=local/mid_pretraining/results_nnunet`

本轮没有把 Dataset504 放进上述旧 503 raw 根，也没有读取或复用 503 的预处理缓存，避免旧缓存误配。

## 3. 标签映射

| 原始 ID | 训练用 Dataset504 |
|---:|---:|
| 0 | 0 |
| 1 | 1 |
| 2 | 2 |
| 3 | 3 |
| 4 | 4 |
| 5 | 5 |
| 6 | 6 |
| 7 | 7 |
| 8 | **6** |
| 9 | **9** |

原始标签集合：`{0,1,2,3,4,5,6,7,8,9}`  
Dataset504 标签集合：`{0,1,2,3,4,5,6,7,9}`  
`dataset.json` 已删除独立 ID8，保留 ID9。

## 4. 逐例像素不变量

对全部 905 例执行独立二次审计，结果 **PASS**：

1. 新 ID6 = 原 ID6 + 原 ID8。
2. 新 ID8 = 0（且标签集合中不存在 8）。
3. 新 ID9 = 原 ID9。
4. ID0–5、ID7 像素数完全不变。
5. 每例总像素数不变。
6. 新标签与原标签逐像素仅 `8 → 6` 不同；所有非 8 像素逐像素完全一致。
7. PNG 标签 shape、dtype、解码尺寸一致；图像与标签尺寸一致。
8. 905 张图像与 905 张标签全部配对；图像硬链接的 inode 与源文件一致。

> 说明：原始数据是 PNG，不存在 NIfTI affine、spacing 或方向字段。因此没有伪造这些检查；对应验证项为 PNG 解码尺寸、通道模式、图像/标签尺寸和同源硬链接。

## 5. 像素统计

| 标签 | 原始 Dataset503 | Dataset504 | 不变式 |
|---|---:|---:|---|
| ID0 | 105,405,425 | 105,405,425 | 不变 |
| ID1 | 6,200,357 | 6,200,357 | 不变 |
| ID2 | 8,644,952 | 8,644,952 | 不变 |
| ID3 | 6,096,995 | 6,096,995 | 不变 |
| ID4 | 7,413,252 | 7,413,252 | 不变 |
| ID5 | 14,219,290 | 14,219,290 | 不变 |
| ID6 | 124,522,818 | **126,657,621** | = 原 6 + 原 8 |
| ID7 | 23,903,212 | 23,903,212 | 不变 |
| ID8 | 2,134,803 | **0 / 不存在** | 全部并入 ID6 |
| ID9 | 2,861,274 | **2,861,274** | 完全保留 |
| 总计 | 301,402,378 | 301,402,378 | 不变 |

## 6. nnU-Net 非连续标签兼容性

### 6.1 已安装版本

- `nnunetv2 == 2.8.1`
- `LabelManager` 能解析 `{0,...,7,9}`，得到 `all_labels=[0,...,7,9]`、9 个输出头。
- 训练侧 `MoveSegAsOneHotToData` 会按 `all_labels` 顺序建立 one-hot，因此训练内部可以按语义 ID 生成 9 个通道。

### 6.2 阻断点 A：官方 integrity 检查

实际执行：

```python
verify_dataset_integrity(
  'local/mid_pregnancy_preparation/Dataset504_MidPregnancyCardiac_MergedThorax',
  num_processes=2)
```

实际错误：

```text
AssertionError: Labels must be in consecutive order (0, 1, 2, ...).
The labels [9] do not satisfy this restriction
```

当前 nnU-Net 2.8.1 的 `verify_dataset_integrity` 明确拒绝非连续标签。按规则不能把 ID9 重编号为 ID8。

### 6.3 阻断点 B：默认预测导出

当前安装代码的 `LabelManager.convert_probabilities_to_segmentation()` 在没有 region 配置时直接执行：

```python
segmentation = predicted_probabilities.argmax(0)
```

它返回**通道索引**，而不是 `all_labels` 中的语义值。用 9 个输出头做最小验证：最后一通道 argmax 后返回 `8`，不是 `9`。因此即使绕过 integrity 并完成训练，默认导出无法正确恢复 ID9；后续若按像素值 8 解释，会把室间隔误认为原 ID8 的胸腔部分。

### 6.4 结论

- **不支持**在当前配置下直接完成“训练前检查 → 预处理 → 默认预测导出”的完整链路。
- 不能通过重新编号 ID9、把 ID9 改成 ID8、或擅自改 nnU-Net 代码来绕过。
- 需要用户决定后续兼容方案；本轮不进入预处理。

## 7. fingerprint / plans / preprocessing

| 项目 | 状态 |
|---|---|
| Dataset Integrity Verification | **失败（非连续标签断言）** |
| fingerprint | **未生成** |
| plans | **未生成** |
| preprocessing cache | **未生成** |
| 误用 Dataset503 旧缓存 | **无** |
| 训练 | **未启动** |

没有生成任何伪造的缓存、plans、fingerprint 或预测结果。

## 8. 文件与版本

保留的必要产物：

- `local/mid_pregnancy_preparation/Dataset504_MidPregnancyCardiac_MergedThorax/`：905 图像硬链接、905 合并标签、`dataset.json`
- `docs/project/06_LABEL_SEMANTICS.md`：已更新原始 ID8 语义与 504 规则
- 本报告

未保存：临时脚本、统计 CSV/JSON 副本、PNG 接触表、Notebook、重复日志、checkpoint 副本。临时脚本位于 `/tmp`，执行后删除。

## 9. 是否允许进入 E1-Merged 训练

**否。当前为 BLOCKED。**

原因不是标签合并失败，而是 nnU-Net 2.8.1 的连续标签检查与默认预测导出映射不支持 `{0,...,7,9}`。在用户批准兼容方案前，不应启动 E1-Merged 训练。
