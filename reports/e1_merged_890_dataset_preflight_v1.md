# E1-Merged：历史 E1 890 例去重训练集重建与预处理

**日期：** 2026-12-09

**状态：** **PASS — 数据、标签、fingerprint、Plans、2D preprocessing 已全部就绪。**

**训练/推理：** 未启动。本轮未修改 Dataset503/504/505/506、早孕数据、GT、Fold、Side Loss、历史模型或正式标签映射。

## 1. 历史 890 例的确定依据

历史 E1 的精确训练集由以下既有审计文件确定，而不是重新按图像 SHA256 或文件名字典序自行选择：

- `local/mid_pretraining/data_audit/mid_case_manifest_dedup.csv`
  - 890 行；890 个唯一 `case_id`、890 个唯一 `image_sha256`、890 个唯一原始 `mask_sha256`。
  - 全部 `status=PASS`。
  - `nnunet_key` 为 `mid_0000` 至 `mid_0889`。
- `local/mid_pretraining/data_audit/mid_dedup_manifest.csv`
  - 30 行，对应 15 个重复组。
  - 每组包含 1 个 `kept` 和 1 个 `excluded` 病例，并记录两侧原始图像/掩膜 SHA256、配对病例和选择依据。
- 历史实际训练数据目录：
  `local/mid_pretraining/dataset/Dataset503_MidPregnancyCardiac`
  - 890 个图像、890 个标签。
  - 图像和掩膜 SHA256 与上述历史清单一致。

历史去重规则为：

```text
同一图像 SHA256 组内，保留 case_id 字典序最小的病例，并使用该病例自身的 Mask。
```

没有合并重复组内不同 Mask，没有按 Dice、面积或体积挑选 Mask，也没有为了新数据集重新决定保留项。

## 2. 15 组重复图像的历史 Mask 选择

15 组均按历史 `kept/excluded` 记录复现。新增的 890 例数据集中只包含 `kept` 病例，不包含任何 `excluded` 病例。15 个保留病例的 `original_mask_sha256` 与历史记录逐一一致。

| 组 | 历史保留病例（使用其自身 Mask） | 历史排除病例 |
|---:|---|---|
| 1 | `FT-1st_M3_20200701082817_9_6_40` | `FT-1st_M3_20200701082817_9_6_40r` |
| 2 | `FT-1st_M3_20200701082817_9_6_47` | `FT-1st_M3_20200701082817_9_6_47r` |
| 3 | `FT-2nd-930_M3_20200727070715_3_12_53` | `FT-2nd-930_M3_20200727080647_1_12_53` |
| 4 | `FT-2nd-930_M3_20200727070715_3_2_25` | `FT-2nd-930_M3_20200727080647_1_2_25` |
| 5 | `FT-2nd-930_M3_20200727070715_3_2_26` | `FT-2nd-930_M3_20200727080647_1_2_26` |
| 6 | `FT-2nd-930_M3_20200727070715_3_4_44` | `FT-2nd-930_M3_20200727080647_1_4_44` |
| 7 | `FT-2nd-930_M3_20200727070715_3_5_71` | `FT-2nd-930_M3_20200727080647_1_5_71` |
| 8 | `FT-2nd-930_M3_20200727070715_3_5_81` | `FT-2nd-930_M3_20200727080647_1_5_81` |
| 9 | `FT-2nd-930_M3_20200727070715_3_6_5` | `FT-2nd-930_M3_20200727080647_1_6_5` |
| 10 | `LH-4th-930_M3_20200819101431_8_1_41` | `LH-4th-930_M3_20200819101431_8_1_41r` |
| 11 | `WS-3rd-930_M3_131_6` | `WS-3rd-930_M3_340_6` |
| 12 | `WS-3rd-930_M3_151_9` | `WS-3rd-930_M3_360_9` |
| 13 | `WS-3rd-930_M3_238_33` | `WS-3rd-930_M3_447_33` |
| 14 | `WS-3rd-930_M3_433_18` | `WS-3rd-930_M3_642_18` |
| 15 | `WS-3rd-930_M3_836_36` | `WS-3rd-930_M3_936_36` |

## 3. 新旧病例编号与配对重建

历史 890 例的 `nnunet_key` 不能直接当作正式 Dataset504 的键使用：890 个病例中有 867 个在 Dataset504 中发生了重编号，只有 23 个键相同。

因此没有使用“历史键 → Dataset504 同名键”的盲目映射。实际配对依据为：

1. 历史 `case_id`；
2. 历史 `image_sha256`；
3. 历史原始 Mask 执行 `8→6` 后，与正式 Dataset504 Mask 做逐像素精确匹配。

890 例均得到唯一且完整的配对，0 个歧义、0 个缺失、0 个错误。

正式合并标签来自 Dataset504；本轮没有重新执行胸腔语义合并，只在该正式标签上执行正式 ID→内部 ID 的可逆编码。

## 4. 新数据集

| 项目 | 值 |
|---|---|
| Dataset ID | **507** |
| 完整名称 | `Dataset507_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890` |
| raw 路径 | `local/mid_pregnancy_preparation/Dataset507_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890` |
| nnU-Net raw 入口 | `local/mid_pretraining/dataset/Dataset507_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890`（symlink） |
| 病例数 | 890 |
| 图像 | 890 个 RGB PNG，全部硬链接复用正式 Dataset504 图像 |
| 标签 | 890 个独立生成的 PNG，全部新写入 |
| 图像/标签配对 | 890/890 |
| 图像 SHA256 唯一数 | 890 |
| 原始/正式标签被修改 | 否 |
| Dataset503/504/505/506 被覆盖 | 否 |

编号使用前已检查 `nnUNet_raw`、`nnUNet_preprocessed`、`nnUNet_results` 和项目已有数据集；507 完全未占用。已有 501–506 均未改动。

### 标签映射

| 正式 ID | 内部 ID | 语义 |
|---:|---:|---|
| 0 | 0 | 背景 |
| 1 | 1 | 左心房 |
| 2 | 2 | 左心室 |
| 3 | 3 | 右心房 |
| 4 | 4 | 右心室 |
| 5 | 5 | 胸椎 |
| 6 | 6 | 胸腔（原正式 6 + 8） |
| 7 | 7 | 心内缘 |
| 9 | **8** | 室间隔 |

内部标签集合为 `{0,1,2,3,4,5,6,7,8}`，内部不存在 ID9。该映射复用现有 `scripts/mid_label_id_codec.py`，没有复制或重写映射工具。

## 5. 全量验证结果

890 例全部逐例验证，没有抽样。

### 5.1 病例与图像一致性

| 检查项 | 结果 |
|---|---|
| 病例数 | 890/890 |
| 图像 SHA256 集合与历史 E1 manifest 完全一致 | PASS |
| 新增图像 SHA256 无重复 | PASS |
| `case_id` 集合与历史一致 | PASS |
| 历史 890 个 `nnunet_key` 全部对应 | PASS |
| 15 个历史 `excluded` 病例未进入新数据集 | PASS，0 个 |
| 15 个历史 `kept` 病例的原始 Mask SHA256 一致 | PASS，15/15 |
| 图像与标签配对完整 | PASS，890/890 |
| 图像文件 SHA256 与清单一致 | PASS，890/890 |
| 内部编码标签文件 SHA256 与清单一致 | PASS，890/890 |
| 图像 hardlink、标签独立生成 | PASS，890/890 |

### 5.2 标签与往返转换

| 检查项 | 结果 |
|---|---|
| 内部 ID 仅 `{0,1,2,3,4,5,6,7,8}` | PASS，890/890 |
| 内部 ID9 不存在 | PASS，890/890 |
| 内部 ID8 对应正式 ID9 | PASS，890/890 |
| 内部 ID8 像素数 = 正式 ID9 像素数 | PASS，890/890 |
| 内部 ID6 对应完整胸腔 | PASS，890/890 |
| 正式标签 → 内部 → 正式逐像素一致 | PASS，890/890 |
| 历史原始 Mask 执行 `8→6` 后与 Dataset504 正式 Mask 逐像素一致 | PASS，890/890 |
| shape、通道、尺寸一致 | PASS，890/890 |

原始和训练数据均为 2D PNG，不存在 NIfTI affine、spacing、方向字段；本轮验证 PNG 解码尺寸、RGB 通道、图像/标签尺寸与源图复用关系，没有伪造不存在的 NIfTI 属性。

### 5.3 源标签像素统计（890 例）

| 正式 ID / 内部 ID | 像素数 |
|---|---:|
| 0 / 0 | 103,775,479 |
| 1 / 1 | 6,102,508 |
| 2 / 2 | 8,516,377 |
| 3 / 3 | 5,998,988 |
| 4 / 4 | 7,326,260 |
| 5 / 5 | 14,030,476 |
| 6 / 6 | 124,880,873 |
| 7 / 7 | 23,604,272 |
| 9 / **8** | 2,828,123 |
| 合计 | 297,063,356 |

正式 ID8 在 Dataset504 中已合并入 ID6，因此正式标签中不存在独立 ID8。

## 6. 病例清单

唯一新增清单：

`local/mid_pregnancy_preparation/e1_merged_890_case_manifest.csv`

列：

- `case_id`
- `historical_key`
- `source_key`（正式 Dataset504 中与历史 Mask 精确匹配的键）
- `new_key`（Dataset507 中的键）
- `image_sha256`
- `original_mask_sha256`（历史原始 Mask）
- `formal_merged_mask_sha256`（Dataset504 正式合并 Mask）
- `new_internal_mask_sha256`（Dataset507 内部编码 Mask）

该清单 890 行，所有键均唯一；用于未来复现实验。没有保存额外统计 CSV 或 JSON 副本。

## 7. nnU-Net 预处理

### 7.1 路径

```text
nnUNet_raw=local/mid_pretraining/dataset
nnUNet_preprocessed=local/mid_pretraining/preprocessed
nnUNet_results=local/mid_pretraining/results_nnunet
```

未复用 Dataset506（905 例）的 preprocessing cache；Dataset507 使用独立 fingerprint、Plans 和缓存目录。

### 7.2 产物与检查

| 项目 | 结果/路径 |
|---|---|
| Dataset Integrity Verification | **PASS** |
| fingerprint | `local/mid_pretraining/preprocessed/Dataset507_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890/dataset_fingerprint.json` |
| Plans | `.../nnUNetPlansFrom501.json` |
| preprocessing cache | `.../nnUNetPlansFrom501_2d/` |
| 缓存图像 `.b2nd` | 890 |
| 缓存分割 `_seg.b2nd` | 890 |
| 缓存属性 `.pkl` | 890 |
| 缓存总文件数 | 2,670 |
| 缓存大小 | 约 2.5 GB |
| 磁盘剩余（执行后） | 约 487 GiB |

fingerprint 包含 890 个 shape 和 890 个 spacing；三通道 intensity 统计与历史 Dataset503 fingerprint 完全一致：

| 通道 | mean | std |
|---:|---:|---:|
| 0 | 83.17041015625 | 46.98670196533203 |
| 1 | 87.69092559814453 | 48.23782730102539 |
| 2 | 89.97016906738281 | 49.0594596862793 |

### 7.3 Plans 一致性

与历史 Dataset503 的 E1 Plans 做结构化逐项比较，差异数为 **1**：

```text
/dataset_name
Dataset503_MidPregnancyCardiac
→ Dataset507_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890
```

除此之外完全一致：

| 参数 | 值 |
|---|---|
| `plans_name` | `nnUNetPlansFrom501` |
| Preprocessor | `DefaultPreprocessor` |
| 网络 | `PlainConvUNet` |
| stages | 8 |
| features | `[32,64,128,256,512,512,512,512]` |
| patch | `768 × 768` |
| batch size | 5 |
| spacing | `[1.0, 1.0]` |
| data identifier | `nnUNetPlansFrom501_2d` |
| 中位图像尺寸 | `[647.0, 676.0]` |

没有为了让结果“看起来一致”而调整任何规划参数。

### 7.4 缓存逐例核验

对全部 890 例执行缓存审计：

| 检查项 | 结果 |
|---|---|
| 缓存图像、分割、pkl 数量 | 890/890/890 |
| 缓存分割与 `crop_to_nonzero` 后的内部标签逐像素一致 | PASS，890/890 |
| 缓存标签仅含 `{-1,0,1,…,8}` | PASS |
| 缓存内部 ID9 出现次数 | 0 |
| 缓存内部 ID8 总像素 = 正式 ID9 总像素 | PASS，2,828,123 |
| 缓存内部 ID6 在裁剪框内与源 ID6 一致 | PASS，0 差异 |
| 缓存 `-1` 总像素 | 10,384,684，仅为 nnU-Net 裁剪框外 ignore 值 |

说明：缓存内部 ID6 总数为 **124,879,254**，比源标签的 124,880,873 少 **1,619** 像素。原因是少量 ID6 位于图像非零区域之外，被 nnU-Net 正常裁剪；逐例在 `crop_to_nonzero` 裁剪框内比较为 **0 差异**，不是标签丢失或编码错误。

## 8. 结论

| 检查项 | 结果 |
|---|---|
| 精确恢复历史 E1 890 例 | PASS |
| 15 组重复图像按历史 Mask 选择处理 | PASS |
| 图像 SHA256 集合与历史 E1 完全一致 | PASS |
| 标签映射与 890/890 往返验证 | PASS |
| Dataset Integrity Verification | PASS |
| Fingerprint | PASS |
| Plans 与历史 E1 一致（仅数据集名不同） | PASS |
| 2D Preprocessing | PASS，2,670 个缓存文件 |
| 是否具备启动 E1-Merged 训练的数据条件 | **YES** |

本轮只完成数据重建和预处理。**没有启动 E1/E3/HET 训练，没有进行模型推理，没有修改 GPU 相关配置。**

等待 E1-Merged 训练指令。
