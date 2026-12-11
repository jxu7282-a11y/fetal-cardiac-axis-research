# Phase 0b：中孕标签可逆编码与 nnU-Net 预处理

**日期：** 2026-12-09

**状态：** **PASS — 标准 E1-Merged nnU-Net 数据与预处理已就绪。**

**训练/预测：** 未启动。HET-PSM 训练器仍有一个独立的标签兼容性阻断，详见第 6 节。

## 1. 结论摘要

- 创建独立内部编码数据集 **Dataset506_MidPregnancyCardiac_MergedThorax_Encoded**，Dataset ID 为 **506**。
- 源数据为正式合并数据集 Dataset504；只执行 `formal 9 → internal 8`，其他 ID 不变。
- 905/905 例的正式 → 内部 → 正式往返转换逐像素通过；内部 ID9 不存在。
- 905/905 例的 `.b2nd` 预处理缓存与 nnU-Net 正常裁剪后的内部编码标签逐像素一致。
- 官方 `verify_dataset_integrity` PASS；fingerprint、plans、2D preprocessing 全部完成。
- HET `Side Membership` 的目标构造与内部编码兼容；但现有 `nnUNetTrainer_HETPSMMid` 硬性要求原始 10 类 `{0–9}`，因此 HET-PSM 训练本身尚未就绪。该问题不影响标准 E1-Merged nnU-Net。

## 2. 数据集、编号与映射

| 项目 | 值 |
|---|---|
| 源正式合并数据集 | `local/mid_pregnancy_preparation/Dataset504_MidPregnancyCardiac_MergedThorax` |
| 内部编码数据集 | `local/mid_pregnancy_preparation/Dataset506_MidPregnancyCardiac_MergedThorax_Encoded` |
| Dataset ID | **506** |
| 编号冲突检查 | `Dataset504` 已被 `Dataset504_R1TargetOnly` 使用；`Dataset505` 已被 `Dataset505_R1TargetContext` 使用；本轮使用未占用的 506 |
| 病例数 | **905** |
| 图像 | 905 个 RGB PNG，全部硬链接复用源 Dataset504 图像 |
| 标签 | 905 个独立生成的单通道 PNG |
| 图像/标签配对 | 905/905 |
| 原始/正式标签被修改 | 否；Dataset503 与 Dataset504 均未覆盖 |

| 正式 ID（Dataset504） | 内部 ID（Dataset506） | 语义 |
|---:|---:|---|
| 0 | 0 | 背景 |
| 1 | 1 | 左心房 |
| 2 | 2 | 左心室 |
| 3 | 3 | 右心房 |
| 4 | 4 | 右心室 |
| 5 | 5 | 胸椎 |
| 6 | 6 | 胸腔（原 6 + 原 8） |
| 7 | 7 | 心内缘 |
| 9 | **8** | 室间隔 |

正式标签集合：`{0,1,2,3,4,5,6,7,9}`  
内部标签集合：`{0,1,2,3,4,5,6,7,8}`  
内部标签集合中不存在 9。

映射版本：`merged_thorax_8to6__septum_formal9_internal8__v1`

可复用工具：

- `scripts/mid_label_id_codec.py`
  - `formal_to_internal()`
  - `internal_to_formal()`
  - `verify_roundtrip()`
  - CLI：`python scripts/mid_label_id_codec.py verify`
- `local/mid_pregnancy_preparation/label_mapping_8to6_v1.json`

正式评价必须先执行 `internal_to_formal()`；不得把内部 ID8 直接当作正式标签。

## 3. 全量验证结果

### 3.1 源数据转换与往返

对全部 905 例执行独立审计：

| 检查项 | 结果 |
|---|---|
| 内部 ID0–8 均符合预期 | PASS，905/905 |
| 内部 ID8 对应正式 ID9 | PASS，905/905 |
| 内部 ID6 对应完整胸腔（正式 6） | PASS，905/905 |
| 内部 ID9 不存在 | PASS，905/905 |
| 正式 → 内部 → 正式逐像素一致 | PASS，905/905 |
| 图像与标签配对正确 | PASS，905/905 |
| 图像 shape、通道、尺寸一致 | PASS，905/905 |
| 标签 shape、dtype 一致 | PASS，905/905 |
| 图像硬链接复用且源文件未被修改 | PASS，905/905 |
| 标签独立生成（非图像/标签硬链接） | PASS，905/905 |

原始数据是 2D PNG，不存在 NIfTI affine、spacing 或方向字段。本轮验证的是 PNG 解码尺寸、RGB 通道、图像/标签尺寸和源图硬链接；没有伪造不存在的 NIfTI 属性。

### 3.2 源标签像素统计

| ID | Dataset504 正式标签 | Dataset506 内部标签 |
|---:|---:|---:|
| 0 | 105,405,425 | 105,405,425 |
| 1 | 6,200,357 | 6,200,357 |
| 2 | 8,644,952 | 8,644,952 |
| 3 | 6,096,995 | 6,096,995 |
| 4 | 7,413,252 | 7,413,252 |
| 5 | 14,219,290 | 14,219,290 |
| 6 | 126,657,621 | 126,657,621 |
| 7 | 23,903,212 | 23,903,212 |
| 8 | 0 / 不存在 | **2,861,274**（正式 ID9） |
| 9 | 2,861,274 | 0 / 不存在 |
| 总计 | 301,402,378 | 301,402,378 |

### 3.3 预处理缓存逐例核验

nnU-Net 会先根据图像非零区域裁剪，再进行 (1,1) 间距重采样。缓存标签因此不能直接与未裁剪源 PNG 的总像素数比较；正确做法是比较“同一裁剪框内”的像素。

对全部 905 例执行：

1. 读取源图像、内部编码标签和 `.pkl` 中的裁剪框。
2. 按 nnU-Net `crop_to_nonzero` 复现裁剪。
3. 读取 `.b2nd` 缓存分割。
4. 检查缓存与裁剪结果是否逐像素一致，并核对内部 ID8/ID6。

结果：

| 检查项 | 结果 |
|---|---|
| 缓存分割与裁剪后的内部标签逐像素一致 | PASS，905/905 |
| 内部 ID8 像素数 = 正式 ID9 像素数 | PASS，905/905 |
| 内部 ID6 在裁剪框内与源 ID6 一致 | PASS，905/905 |
| 内部 ID9 出现次数 | 0 |
| 缓存内部 ID8 总像素 | 2,861,274 |
| 缓存内 `-1` | 10,544,279 像素，仅为 nnU-Net 裁剪框外 ignore 值，不是源标签 |

说明：缓存中内部 ID6 总数为 **126,656,002**，比源标签的 126,657,621 少 **1,619** 像素。原因是 7 个病例有少量 ID6 位于图像非零区域之外，被 nnU-Net 正常裁剪；逐例裁剪框内比较为 0 差异，不是标签丢失。相关病例：`mid_0001`、`mid_0012`、`mid_0495`、`mid_0496`、`mid_0550`、`mid_0620`、`mid_0621`。

## 4. 编码工具与映射文件

`scripts/mid_label_id_codec.py`：

- 输入只接受对应的正式或内部 ID 集合；遇到越界或错误 ID 会报错，不会静默转换。
- `verify_roundtrip()` 同时检查逐像素一致性、内部 ID8 与正式 ID9 数量一致、内部不含 ID9。
- CLI `verify` 已实际通过。

`local/mid_pregnancy_preparation/label_mapping_8to6_v1.json` 记录正式/内部 ID、双向映射、语义与版本号。

## 5. nnU-Net 预处理产物

nnU-Net 根目录与 E1 一致：

```text
nnUNet_raw=local/mid_pretraining/dataset
nnUNet_preprocessed=local/mid_pretraining/preprocessed
nnUNet_results=local/mid_pretraining/results_nnunet
```

Dataset506 raw 目录通过 symlink 进入 `nnUNet_raw`；未复制或覆盖 Dataset503。

| 项目 | 状态/路径 |
|---|---|
| Dataset Integrity Verification | **PASS** |
| fingerprint | `local/mid_pretraining/preprocessed/Dataset506_MidPregnancyCardiac_MergedThorax_Encoded/dataset_fingerprint.json` |
| plans | `.../nnUNetPlansFrom501.json` |
| preprocessing cache | `.../nnUNetPlansFrom501_2d/` |
| 缓存图像 | 905 个 `.b2nd` |
| 缓存分割 | 905 个 `_seg.b2nd` |
| 缓存属性 | 905 个 `.pkl` |
| 缓存总文件数 | 2,715（905 + 905 + 905） |
| 缓存大小 | 约 2.6 GB |

保留的 E1 2D 配置：

| 参数 | 值 |
|---|---|
| Preprocessor | `DefaultPreprocessor` |
| 网络 | `PlainConvUNet` |
| stages | 8 |
| features | `[32,64,128,256,512,512,512,512]` |
| patch | `768 × 768` |
| batch size | 5 |
| spacing | `[1.0, 1.0]` |
| normalization | `ZScoreNormalization` |
| data identifier | `nnUNetPlansFrom501_2d` |

plans 与 Dataset503 的 E1 plans 在 2D 网络/预处理配置上一致；差异仅为数据集绑定和按 Dataset506 fingerprint 重算的强度统计。未复用 Dataset503 的预处理缓存。

## 6. HET-PSM 兼容性

### 6.1 Side Membership

`experiments/HET_PSM/side_membership.py` 使用：

- Left：ID1 + ID2
- Right：ID3 + ID4
- 其他 ID（5、6、7、正式 9 / 内部 8）不参与 Side Loss

分别在正式 `{0..7,9}` 与内部 `{0..8}` 输入上测试，左右目标和有效掩码一致：仅 ID1–4 参与，内部 ID8（正式室间隔）不参与 Side Loss。该模块兼容内部编码。

### 6.2 HET-PSM 训练器阻断

`experiments/HET_PSM/mid_trainer.py` 当前：

```python
EXPECTED_LABEL_IDS = tuple(range(10))
```

并在 `nnUNetTrainer_HETPSMMid.initialize()` 中要求：

```text
原始 10 类 0–9，且 ID8 必须作为独立类别
```

因此现有 HET-PSM 训练器**不兼容**正式 Dataset504 `{0..7,9}`，也**不兼容**内部 Dataset506 `{0..8}`。本轮按指令未修改 HET-PSM 代码、Side Loss 权重或模型结构。

这是 HET-PSM 的独立训练阻断，不影响标准 E1-Merged nnU-Net 的预处理与后续训练。启动 HET-PSM 前必须另行解决训练器标签校验和输出头映射。

## 7. 是否具备启动 E1-Merged 的条件

**标准 E1-Merged nnU-Net：READY。**

条件均已满足：

- Dataset506 内部编码数据完整且 905/905 往返通过。
- 官方 integrity 检查 PASS。
- fingerprint、plans、preprocessing cache 完成并逐例核验。
- 训练配置沿用 E1 的 2D 设置。
- 预测导出已有 `internal_to_formal()` 恢复正式 ID9。

**HET-PSM：NOT READY。** 原因仅为 `nnUNetTrainer_HETPSMMid` 的 10 类硬校验，需另行批准修改；本轮未修改。

本轮未启动任何训练或预测，等待后续 E1-Merged 训练指令。

## 8. 保留文件与清理

保留：

- `local/mid_pregnancy_preparation/Dataset506_MidPregnancyCardiac_MergedThorax_Encoded/`
- `local/mid_pretraining/preprocessed/Dataset506_MidPregnancyCardiac_MergedThorax_Encoded/`
- `scripts/mid_label_id_codec.py`
- `local/mid_pregnancy_preparation/label_mapping_8to6_v1.json`
- `docs/project/06_LABEL_SEMANTICS.md`（增加正式/内部编码区分）
- 本报告

未保存审计 CSV、PNG 接触表、Notebook、重复日志或临时 checkpoint。临时脚本位于 `/tmp`，完成后删除。
