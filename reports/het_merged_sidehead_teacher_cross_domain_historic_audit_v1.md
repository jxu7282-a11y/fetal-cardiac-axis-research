# 中孕完整 Side Head 教师模型跨域早孕左右心脏识别：历史重复性审计与可行性 v1

**日期：** 2026-12-19
**性质：** 只读审计（报告/源码/checkpoint/结果目录/Git 历史）。**未训练、未推理、未用 GPU；未新增脚本/CSV/JSON/checkpoint；未修改历史实验与数据；未执行 Git 操作（无 fetch、无写）。**
**审计对象：** 用完整中孕 W010 checkpoint（Encoder+Decoder+Side Head）**直接前向**早孕 Fold 0 的 125 例图像，在早孕 GT ID4（左）/ ID5（右）区域评价教师模型的左右分类能力。
**唯一新增文件：** 本报告。

---

## 0. 总结论

**未做过完全相同的实验 → 可立项，但不是"高价值新方向"，建议先做最小诊断再决定是否投入。**

分三点：

1. **完全重复：不存在。** 无任何记录把中孕完整模型（含 Decoder 与 Side Head）直接前向早孕图像并做像素级左右分类评价。
2. **部分相关、已验证负迁移：** A/B/C（早孕侧头迁移，S0–S4b）已判定 **NO-GO**，但它评价的是"早孕微调后主分割 Mask 的角度"，**从未评价 Side Head 本身的分类能力**，不能替代本实验。
3. **技术可行性存在一个必须先解决的硬障碍**（§3.2）：中孕模型输出 9 类、早孕需 7 类，Decoder 分割头形状不兼容（`(9,512,1,1)` vs `(7,512,1,1)`），标准 nnU-Net 推理入口无法直接加载。

**判断：CONDITIONAL GO（诊断性、低成本、可先做）。** 其价值主要是**解释性**（为已终止的侧头路线提供机制证据），而非新的性能提升机会。

---

## 1. 历史实验盘点（按重复程度分级）

### 1.1 完全重复：**无**

全仓库检索 `zero-shot / teacher / cross-domain / 直接输入 / 直接推理`，并核查 `scripts/`、`experiments/`、`reports/`、`local/` 与 Git 历史（39 个本地提交，最新 `0ac0d96`，2026-12-11；**未 fetch**，不能覆盖远端更新）：

- `reports/het_merged_sidehead_transfer_historical_audit_v1.md:70` 明确把 **"Teacher-Student"** 列为**未做过**；
- 无任何 `local/` 目录存放"中孕模型在早孕上的预测"；
- `local/evaluation_merged/` 下五个子目录全部是**早孕微调模型**（E0/E3/HET/R1C）或在早孕上训练的实验，无中孕原模型对早孕的输出。

### 1.2 部分相关 1：A/B/C 早孕侧头迁移（S0–S4b）——**已 NO-GO，但不能替代**

| 项 | 内容 |
|---|---|
| 实际做法 | 中孕 W010 的 **Encoder** 迁到早孕网络；早孕端**新建** `SideMembershipHead(32)`；B=随机初始化，C=加载中孕 66 参数；**在早孕上重新训练 300 epoch** |
| 与本实验差异 | 本实验是 **zero-shot 前向**，不训练、不新建头、Decoder 用中孕原权重；A/B/C 的 Decoder 是早孕全新初始化 |
| 结论 | S4b：B−A、C−B、C−A 的 Full Angle MAE CI **全部跨 0**；B 的 ID1 Dice −0.0060 [+CI 不含 0]，**NO-GO**，不进五折 |
| 为何不能替代 | 它评价的是**主分割 Mask → 角度**，且侧头是**早孕重训练后**的；**从未评价 Side Head 输出的左右分类是否准确**（`case_level.csv` 仅含 `card_error/ref_error/full_error/dice_id1..6`，无任何 side 指标） |

### 1.3 部分相关 2：中孕迁移机制研究——**不是本实验**

- `reports/midgestation_migration_remote_fp_mechanism_v2.md`：分析的是 **E3/HET 早孕微调模型**在多中心 442 例上的 ID1/ID6 远距离假阳性，**不是中孕原模型**，也不涉及 Side Head。
- `reports/cross_gestational_transferability_feasibility_audit_v1.md`：给出跨孕周解剖差异（胸腔面积 d=+3.76、心脏相对占比 d=+1.83、心脏相对位置 d=+1.39），**是本实验的先验风险依据**，但不是实验本身。

### 1.4 部分相关 3：中孕 Side Loss 本身——**只有训练证据**

- `experiments/HET_PSM/results/mechanism_audit/summary.json`：中孕 `side_loss` 从 1.4009 降到 0.0009（median 0.00875），**说明中孕教师在自己的域内能学会左右分类**；但这是中孕 GT 上的训练收敛，**不是早孕跨域准确率**。

### 1.5 未做过（经核实）

1. 中孕完整模型（含 Decoder）直接前向早孕图像；
2. 中孕 Side Head 在早孕 ID4/ID5 区域的**像素级准确率 / 混淆矩阵 / AUROC**；
3. 中孕教师 vs 早孕 B/C 侧头的**分类能力直接对照**；
4. **左右分类能力与 Card Axis 误差的关联分析**（历史上只有 Dice/角度，无分类-角度关联）。

---

## 2. 可复用的现有资产（只读）

| 资产 | 路径 / 标识 | 状态 |
|---|---|---|
| 中孕 W010 完整 checkpoint | `local/het_merged_sideloss_sensitivity/results_nnunet/Dataset507_.../nnUNetTrainer_HETMergedSideW010__nnUNetPlansFrom501__2d/fold_all/checkpoint_final.pth`<br>SHA256 `a5cf00307d36d95aae47e5b68131172ee7aeb5d6de98a40316bc420146c35d56`，371,082,203 B，**epoch 300** | 本轮只读核验通过 |
| 早孕 A/B/C 侧头对照 | `…/HETMergedSideHeadEarly{A,B,C}/fold_0/checkpoint_best.pth`<br>A `4523ea2a…`、B `3b338e5f…`、C `a899b85b…` | 可作公平对照（同 Encoder 来源、同 seed） |
| 早孕 GT / Fold | `local/phase0/fixed_gt_v1.csv`、`fold_v2.csv` | 冻结，Fold 0 共 125 例 |
| Side Head 实现 | `experiments/HET_PSM/side_membership.py`、`het_psm_unet.py` | 可直接复用 `forward_with_side` |
| 早孕左右映射 | `experiments/HET_MERGED_SIDEHEAD_TRANSFER/early_side_membership.py`（ID4→左、ID5→右） | 已有实现 |
| 既有诊断输出 | `local/het_merged_sidehead_transfer/case_level.csv`（375 行 = 3 臂 × 125） | 仅有主分割/角度指标 |

---

## 3. 技术可行性审查（只读核实）

### 3.1 兼容的部分

| 项 | 中孕 W010 | 早孕 Dataset501 | 兼容 |
|---|---|---|---|
| 输入通道 | 3 | 3 | ✅ |
| 输入归一化 | ZScore | ZScore | ✅ |
| Plans 来源 | `nnUNetPlansFrom501`（**由早孕 Plans 派生**） | `nnUNetPlans` | ✅ patch 768²、spacing 1.0 一致 |
| Encoder 形状 | 32/64/128/256/512×4 | 同 | ✅ 397 张量逐形状一致 |
| Side Head | `(2,32,1,1)`+`(2,)`，66 参数 | — | ✅ 输出 2 通道 logits |
| 前向接口 | `forward_with_side(x) → (seg, side_logits)` | — | ✅ 可直接调用 |

### 3.2 **硬障碍：输出类别数不一致**

```
decoder.seg_layers.0.weight  中孕 (9,512,1,1)   早孕 (7,512,1,1)
decoder.seg_layers.0.bias    中孕 (9,)          早孕 (7,)
```

- 中孕 = 9 类（0 背景、1–4 四腔、5 胸椎、6 胸腔、7 心内缘、8 室间隔）；早孕 = 7 类。
- 因此 **`nnUNetv2_predict` 无法直接加载中孕模型跑早孕数据**，且中孕 argmax 的 9 类**没有**与早孕 ID4/ID5 的合法对应关系。
- **关键推论：本实验根本不需要主分割输出。** 目标只是取 **Side Head 的 2 通道 logits**，与中孕 9 类头无关 —— 只要绕开标准推理入口、直接构造网络并调用 `forward_with_side`，此障碍即被完全规避。这也说明本诊断**实现成本很低**。

### 3.3 语义一致性的重要保留

- 中孕 `ID1+ID2 → Left`、`ID3+ID4 → Right`；早孕 `ID4 → Left`、`ID5 → Right`。
- 但**通道数相同 ≠ 特征语义一致**：中孕侧头训练时看到的是 `decoder.stages[-1]` 的 32 通道特征，且来自**中孕**图像与中孕四腔标注；早孕心脏的尺度与相对位置差异极大（胸腔面积 d=+3.76、心脏相对位置仅 13% 重叠）。
- 因此即使能取到 logits，**"左右通道语义在早孕图像上是否仍然成立"正是本实验要回答的问题**，不能假设。

---

## 4. 明确回答四个问题

**1. 以前是否做过完全相同的实验？**
**没有。** 无 zero-shot 中孕完整模型 → 早孕 ID4/ID5 分类评价；无任何 Side Head 分类指标（准确率/混淆矩阵/AUROC）；无分类-角度关联分析。

**2. 哪些已有结果可直接复用？**
- W010 checkpoint（SHA `a5cf0030…`，epoch 300）与 `forward_with_side` 接口；
- 早孕 A/B/C checkpoint（同 Encoder、同 seed）作为对照；
- 冻结 GT / Fold / 早孕 ID4/ID5 映射函数；
- 跨孕周解剖差异量化结果（作为先验风险）。

**3. 哪些只是相关研究，不能替代本实验？**
- **A/B/C（S0–S4b）**：早孕**重训练**后的主分割与角度，NO-GO，且**从未评价侧头分类**；
- **中孕迁移远程 FP 机制 v2**：分析的是早孕微调模型，不是中孕原模型，与 Side Head 无关；
- **跨孕周可迁移性审计**：只提供风险先验；
- **中孕 Side Loss 收敛**：中孕域内训练证据，不是跨域准确率。

**4. 新实验是否有独立科学价值？**
**有，但属解释性价值。** 它回答的是一个此前从未被测量的事实：**中孕教师学到的"左右心脏"表征能否跨越孕周**。这能解释 A/B/C 失败究竟源于（a）侧头权重无跨域能力，还是（b）侧头本身有信号但早孕 Decoder 新随机特征洗掉了它 —— 二者对应完全不同的后续路线。但它**不直接带来 Full Angle 改善**，不应被当作新的性能突破口。

---

## 5. 推荐的最小诊断设计（若获批）

前提：**不训练、不推理全量、不用 GPU 于训练**；纯 CPU 前向 + 像素级统计。

1. **模型构造**：按中孕 Plans 构造 `HETPSMPlainConvUNet`，加载 W010 `network_weights`（398 张量，含 9 类头）；**只用 `forward_with_side` 的第二个返回值**，忽略 9 类 seg 输出。
2. **样本**：早孕 Fold 0 全部 **125 例**（不抽样、不选失败例），输入用与早孕训练一致的预处理数组。
3. **评价定义**（预先冻结，禁止事后调）：
   - 在 GT **ID4 像素**上统计 `argmax(side_logits)==Left` 的比例；GT **ID5 像素**上统计 `==Right` 的比例；
   - 报告 2×2 混淆矩阵、balanced accuracy、AUROC（用 `softmax(side)[...,Left]` 作分数）；
   - 分母明确为 ID4/ID5 的 GT 像素数，逐例报告后再汇总，**不得只报总体**。
4. **对照**：
   - **随机基线**（0.5）与**早孕 B/C 侧头**在同一批 GT 像素上的同口径指标——这是判断"中孕教师是否真的跨域有效"的关键对照；
   - 与中孕自身域内准确率（若可从**中孕 GT**算出）对比，量化跨域衰减。
5. **关联分析**（本实验独立价值所在）：逐例 balanced accuracy 与（i）该例 Card Axis 误差、（ii）ID4/ID5 Dice、（iii）ID4/ID5 面积做散点/秩相关；**预注册判据**：若 |Spearman ρ| < 0.2 且 CI 跨 0，则判定"左右分类能力与角度误差无关联"，该方向不再延伸。
6. **停止条件**（前置冻结）：
   - 若中孕教师在早孕 ID4/ID5 上的 balanced accuracy **不高于随机基线 + 0.05**，判定跨域表征失效，**边 NO-GO，不再讨论侧头路线**；
   - 若高于基线但与 Card 误差无关联，判定"有表征、无下游价值"，同样 **NO-GO**；
   - 只有在"显著高于基线**且**与 Card 误差有稳定关联"时，才值得讨论是否有后续（且仍不自动进五折）。

> 若需公平对照，须先修好 S4a 记录的 `build_network_architecture` 静态方法签名缺陷（`TypeError: missing 'num_output_channels'`），否则 B/C 无法产出同口径预测；本轮**未修改**该代码。

---

## 6. 判断

**CONDITIONAL GO（诊断性）。**

- 无历史重复，问题真实且从未被测量；
- 存在清晰的、低成本的实现路径，且能绕开 9 类/7 类的形状障碍（本实验只需侧头 2 通道输出）；
- 但它的定位必须是**机制归因**，不是性能提升；且必须先接受上述停止条件，避免在已 NO-GO 的侧头路线上继续投入。

**建议：** 若人工批准，按 §5 做 125 例 CPU 诊断（约 1 次前向/例，规模远小于任何训练），产出混淆矩阵与关联分析后立即按停止条件判定。**本轮不启动该实验。**
