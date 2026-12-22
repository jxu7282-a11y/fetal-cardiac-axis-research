# R1-C Dataset507 复现前置审计 V1

**日期：** 2026-12-12  
**性质：** 只读审计；未训练、未推理、未修改数据/配置/checkpoint。  
**结论：** **GO（直接复用）**——历史 R1-C 的中孕标签、图像、预处理数组与 Dataset507 解码后完全一致；Encoder 结构与当前 loader 完全兼容；早孕五折又与 E3-Merged/HET-Merged 使用同一 Dataset501、同一 `nnUNetPlans`、同一 `splits_final.json`（621 例 fold 分配零冲突）。无需重训即可纳入统一评价；只需将评价口径切换到当前正式协议。**本轮不启动训练。**

---

## 1. 数据差异：R1-C 实际来源与 Dataset507

| 项目 | R1-C 实际来源 | Dataset507 | 判定 |
|---|---|---|---|
| 数据集 | `Dataset503_MidPregnancyCardiac` | `Dataset507_..._Encoded_Dedup890` | — |
| 病例数 | 890 | 890 | 一致 |
| 图像 SHA256 集合 | 890 个唯一值 | 890 个唯一值 | **完全一致** |
| 重复图像处理 | 905→890，按图像 SHA256 去重 | 890，已去重 | 一致 |
| 标签类别数 | 10（0–9） | 9（0–8） | 编码不同，语义等价 |
| 胸椎 | ID5 | ID5 | 一致 |
| 胸腔 | ID6（原6）+ ID8（原8） | ID6（原6+8） | 一致 |
| 室间隔 | ID9 | 内部 ID8 | 编码不同，语义等价 |
| 其他心脏类别 | ID1–4、ID7 原样 | ID1–4、ID7 原样 | 一致 |
| Plans | `nnUNetPlansFrom501` | 同名 Plans | 参数一致（仅 `dataset_name` 不同） |
| 预处理数组 | 2,670 个 `nnUNetPlansFrom501_2d` 文件 | 同名同数 | **解码后 0 差异**（1,780 b2nd + 890 pkl） |
| spacing / patch / batch / norm | 1.0×1.0 / 768² / 5 / ZScore | 同左 | 一致 |

**关键核验：** 以图像 SHA256 为键逐例比对，`Dataset503(890)` 经 `8→6、9→8` 映射后与 `Dataset505_R1TargetContext` **0 例像素差异**；`Dataset505` 与 `Dataset507` **0 例像素差异**。因此 R1-C 的中孕标签语义与当前 Dataset507 **完全一致**，不存在“历史实验用了不同解剖定义”的问题。

**唯一差异：** Dataset503 的原始标签是 10 类、Dataset507 是 9 类；这只影响输出头维度和编码，不改变 R1-C 已选定的 9 类监督内容（0–8）。R1-C 的 Dataset505 与 Dataset507 标签逐像素相同，说明该差异已被 R1-C 的映射完整吸收。

**补充核验：** 505 与 507 的 2,670 个预处理文件字节不同（1708 个），但逐文件解码后图像/分割数组**全量 0 差异**；这是 blosc2 压缩块/元数据差异，不是像素差异。

---

## 2. Checkpoint 完整性与兼容性

### 2.1 中孕 Encoder（R1-C 的唯一迁移来源）

路径：`local/r1_selective_supervision/results_mid_C/Dataset505_R1TargetContext/nnUNetTrainer_300Epochs__nnUNetPlansFrom501__2d/fold_all/checkpoint_final.pth`

| 项 | 值 |
|---|---|
| 训练完成 | epoch 300；日志 `Training done.` |
| `checkpoint_final` SHA256 | `24d62bbd427c4866e33fd1e38f5c1b3f891ddf9c688efe648bde47071fae0d64` |
| `checkpoint_best` SHA256 | `f816c53ad20c2ab73690d5ee42e20eb14c0fc6e7b31a03166f7cbf1a99fe3763` |
| best EMA Dice | 0.9717（同数据监控，不是独立验证） |
| state_dict 项数 | 396（encoder 128、decoder 268、seg 14） |
| Encoder 唯一参数 | 37,762,368 个标量（64 个唯一张量，128 个 state 条目） |
| BatchNorm | 无 running stats / `num_batches_tracked` 条目；结构与当前 nnU-Net 一致 |

**与 Dataset507 Encoder 的形状比对：** 128 个键名称与 shape **零差异**；可被当前 `nnUNetTrainer_E3EncoderOnly` 的 encoder-only loader 直接加载（loader 只校验 `encoder.*` 128 项，Decoder/Seg 重新初始化）。

### 2.2 早孕五折（R1-C 的实际评价权重）

`local/r1_selective_supervision/results_early_C/Dataset501_EarlyRetroCardiac/nnUNetTrainer_R1EncoderOnly__nnUNetPlans__2d/fold_{0..4}/`

- 五折 `checkpoint_best.pth` 与 `checkpoint_final.pth` 均存在；每折 300 epoch、exit code 0。
- 五折都是 7 类早孕分割头（`seg_layers.0.weight` = 7×512×1×1），Decoder/Head 均为新初始化。
- 五折共用同一个中孕 Encoder（`fold_all`），不存在 fold-specific 中孕权重。

### 2.3 三种“能加载”结论必须分开

| 层次 | 结论 | 依据 |
|---|---|---|
| 技术上能加载 | **是** | 128 个 encoder 键/shape 与 Dataset507 完全一致 |
| 训练来源/标签语义兼容 | **是** | 503→505→507 逐像素一致；映射规则与 507 相同 |
| 与当前 E0 公平比较 | **是** | 早孕同为 Dataset501 + `nnUNetPlans` + `splits_final.json`；621 例 fold 分配与 `fold_v2.csv` 零冲突；仅 encoder 初始化来源不同 |

**三层结论一致：技术可加载、标签语义兼容、早孕 Fold 与 E0 可比。** 但“可复用”不等于“历史数字可直接引用”：正式结论仍须用当前统一评价重算。

---

## 3. Fold 与训练流程审计

- **中孕预训练：** 单次 `fold=all`（890 例全部参与训练和监控），不是五折；没有 fold-specific 中孕 Encoder。日志 `local/r1_selective_supervision/logs/mid_C/train.log`，`Training done.`。
- **早孕微调：** 五折 `fold=0..4`，每个 Fold 都从**同一个**中孕 `checkpoint_final.pth` 初始化 Encoder；Decoder/Head 重新初始化；优化器状态不恢复。
- **早孕 Fold 来源：** `local/nnunet_preprocessed/Dataset501_EarlyRetroCardiac/splits_final.json`，fold 0 为 496 train / 125 validation；与 E0 冻结 `fold_v2.csv` 在 621 例上**逐例零冲突**。日志明确打印 “Using splits from existing split file ... 5 splits”。
- **与 E3-Merged/HET-Merged 同源：** 三者都使用 Dataset501、同一 `nnUNetPlans`、同一 `splits_final.json`；唯一差异是 encoder 初始化 checkpoint（R1-C 505 vs E1-Merged 507 vs 507+HET side）。
- **数据泄漏：** 中孕 890 例与早孕 1474 例来自不同胎儿，无样本级配对；中孕 `fold=all` 只涉及中孕数据，不接触早孕验证集。早孕五折按冻结 Fold 训练/验证，未见跨折泄漏。
- **误启动/覆盖：** 中孕目录只有一条完整 300 epoch 日志，checkpoint 时间戳与日志结束一致；早孕 `status_early_C/fold_*.json` 五折 exit code 均为 0，未见覆盖或二次训练记录。

---

## 4. 决策

### 方案 A（直接复用历史 R1-C Encoder）：**推荐**
- 中孕输入：505 与 507 的图像 SHA256、标签像素、预处理数组解码值全部一致；R1-C 的 encoder 输入语义与 507 相同。
- 结构：128 个 encoder 键名称与 shape 和 507 完全一致，可被当前 `nnUNetTrainer_E3EncoderOnly` / R1 encoder loader 加载。
- 早孕：R1-C 五折已使用与 E3-Merged/HET-Merged 相同的 Dataset501、`nnUNetPlans`、`splits_final.json`；621 例 fold 分配与 `fold_v2.csv` 零冲突。
- 因此无需重训即可进入统一评价；只需重跑当前正式评价（OBB / Skeleton-mid / Multi-scale），不能直接沿用历史 OBB 数字。

### 方案 B（Dataset507 重训 R1-C）：**非必需，仅在需要“完全重放”时使用**
若未来要求从原始 507 数据重新生成 R1-C 权重（而非复用历史 checkpoint），配置应保持：
1. 中孕 `Dataset507`，9 类，内部 ID8=室间隔；映射与 R1-C 的 Dataset505 完全一致。
2. 中孕 `fold=all`、300 epoch、`nnUNetPlansFrom501`、patch 768²、batch 5、随机初始化。
3. 早孕 Dataset501 + `fold_v2.csv` 五折，Encoder 从新 checkpoint 加载，Decoder/Head 重新初始化。
4. 评价用当前统一口径，不能只用历史 OBB Full MAE。

### 方案 C（无法复现）：**不成立**
checkpoint、日志、标签映射、五折划分均可追溯，不属于无法复现。

**最终判定：GO —— 直接复用历史 R1-C checkpoint。** 不需要用 Dataset507 重训；历史 R1-C 的 OBB 数字只作为参考，正式结论必须由当前统一评价重新生成。

---

## 5. 下一轮正式实验必须统一的评价口径

- 对照：E0（同 Fold、同 GT、同几何）。
- Internal 621：五折 OOF，不得用 fold=all 训练病例预测。
- External 853：Multicenter 442 + Prospective 411。
- Ne/Po 分层：Po 仅 19 例，探索性。
- 类别 Dice：ID1、ID4、ID5、ID6 分别报告，不合并心脏类别。
- 测量：Card、Reference、Full MAE（含 MedAE/P90/P95/失败率）。
- 后处理：OBB、Fixed Skeleton-mid、Multi-scale Skeleton 三套并列；不能只用历史 OBB Full MAE 判定 R1-C 优于当前方法。
- 统计：UID 配对 Bootstrap 10,000 次、seed=42，报告差值及 95% CI。

---

## 6. 交付与限制

- 本报告：`reports/r1c_dataset507_reproduction_preflight_v1.md`。
- 未新增 CSV/JSON/Notebook/图片/checkpoint 副本；未修改历史数据、配置、模型或评价结果；未执行 Git 写操作。
- 临时分析仅在 `/tmp` 内存中执行，未保存中间文件。
