# 跨孕周胸腔专项预训练历史审计 v1

**日期：** 2026-12-22  
**性质：** 只读历史与数据审计。未训练、未推理、未使用 GPU；未修改 GT、Manifest、Fold、checkpoint、历史代码与报告；未执行 Git 操作。  
**唯一新增文件：** 本报告。临时只读统计未落盘。

---

## 1. 结论摘要

1. **“中孕 ID6+ID8 → 早孕胸腔”已经在多个已有实验中被实际使用，并非首次提出。** Dataset507（E1-Merged、HET-PSM-Merged、HET-Merged、R1 B/C 后的 9 类版本）在标签层面已把正式中孕 ID8 合并进正式 ID6；R1-B（Dataset504_R1TargetOnly）还把 `6,8→2` 单独作为胸腔类（3 类：背景/胸椎/胸腔）。因此 **B1（中孕多类别语义预训练 → 早孕完整适配）已被 E1/E1-Merged + E3/E3-Merged + HET-Merged 覆盖**，不应重复。
2. **但“中孕胸腔专项二分类预训练”从未做过。** 现有全部中孕预训练都是多类别语义分割（10 类、9 类或 R1-B 的 3 类），没有一个是“胸腔正类/其余负类”的二分类专项目标。**B2 具有真实新增价值。**
3. **R1-B 已接近但不等价于 B2。** R1-B 是 3 类（胸椎 5→1、胸腔 6+8→2、其余→0），仍是多类别竞争监督，胸椎与胸腔互相竞争；早孕迁移也仅 encoder-only 到 7 类头。B2 只设“胸腔（6+8）正 / 其余负”单一二分类目标，没有胸椎/心脏类别的 softmax 竞争，是监督定义上的实质差异。
4. **E0/E2/E3 全部已核实**：E0 是从头随机初始化早孕 621 例 5 折 × 300 epoch；E2 全网络兼容迁移（382 项迁移、仅 14 个分割头重初始化）；E3 只迁移 Encoder（256 项/64 唯一张量），Decoder 与 7 类头全新随机初始化，无冻结。HET-PSM/HET-Merged 与 E3 的差别仅在辅助头/辅助 Loss，不是胸腔二分类。
5. **ID6∪ID8 数据可用且稳定**：905/905 例 ID6、ID8 均非空；ID8 中位 2,292 px（IQR 1,452–3,131），占 ID6+ID8 面积中位 1.70%，占图像面积中位约 0.70%。ID6+ID8 合并后占图像面积中位 41.8%，`dataset.json` 中正式 8 缺失符合映射。
6. **推荐：CONDITIONAL GO**，只批准 B2 最小实验（1 个中孕二分类预训练 + 早孕 Fold 0 或五折 encoder-only 迁移，同 E3/E0 对照），不重复 B1，也不在当前阶段扩成多组变体。

---

## 2. 固定标签语义与已有映射

| 早孕 | 中孕 | 关系类型 | 已有实现 |
|---|---|---|---|
| ID6 胸腔 | 正式 ID6 ∪ ID8 | **组合对应**（本研究确认） | Dataset504/506/507 已执行 `8→6`（`label_mapping_8to6_v1.json`） |
| ID1 胸椎 | 正式 ID5 胸椎 | 直接对应（解剖同名） | R1-B `5→1`；R1-C `5→5` |
| ID4 左心 / ID5 右心 | 正式 ID1–4 四腔心 | **无一一对应**（左右心脏 ≠ 左/右心房/心室） | 历史 Side Head 仅把 1,2→Left、3,4→Right，属于区域代理 |
| ID2 左肋 / ID3 右肋 | 无对应 | 无对应 | 中孕无肋骨类 |

- `local/mid_pregnancy_preparation/label_mapping_8to6_v1.json`：`formal 9 → internal 8`，正式 8 已并入正式 6；语义注明“thorax (original 6 + 8)”。
- `Dataset507`（890 例）为 E1-Merged、HET-PSM-Merged、HET-Merged 的中孕预训练数据集；`HET-Merged` 的输入是 9 类内部编码，不是原始 10 类。
- 历史 `Dataset503`（905 例）保留原始 10 类（ID8 独立），E1-pre/E2/E3 使用它；**ID6 与 ID8 在那条路线并未合并**，合并只发生在 Dataset504/506/507 与 R1 路线。
- 未将 ID8 简单当背景；合并仅用于胸腔监督语义，不修改任何原始 GT 文件。

---

## 3. E0 / E2 / E3 历史训练机制

| 实验 | 初始化与迁移 | 早孕训练 | 关键结果/定位 |
|---|---|---|---|
| **E0** | 从头随机初始化（scratch） | Dataset501，621 例，5 折，300 epoch，2D PlainConvUNet，7 类 | 正式早孕独立基线；无预训练 |
| **E1-pre**（10 类） | 中孕 Dataset503 890 例，随机初始化，300 epoch，10 类输出 | — | E2/E3 的中孕来源，保留 ID8 独立 |
| **E2** | 从 E1-pre `checkpoint_final` 加载全部非分割键 382 项（encoder+decoder 非 seg）；14 个 `decoder.seg_layers.*` 因 10→7 类重初始化 | 621 例 5 折 × 300 epoch，全网络微调 | Full 无稳定改善；外部少数 ID6 最大组件翻转（5 例）导致 Reference 显著恶化 |
| **E3** | 仅迁移 Encoder 64 唯一参数对象 / 256 state_dict 项（18,881,184 参数）；Decoder 与 7 类头全新随机；Encoder 不冻结 | 621 例 5 折 × 300 epoch | 与 E2 同为 null；encoder-only 风险小于全网络迁移；是 HET 路线共同骨架 |

- E2/E3 中孕来源 checkpoint SHA256 `df94a1d9…`（10 类 Dataset503，epoch 300）。
- E2 的“负迁移”具体表现为外部队列少数病例 ID6 最大组件翻转（5 例），造成 Reference 轴大误差（+29.6° 至 +43.6°），不是 Card 轴或几何定义错误。
- **E1-Merged / E3-Merged**（2026-12-09）把中孕来源换成 Dataset507（ID6+ID8 合并、9 类），但仍只做多类别分割预训练 + encoder-only 迁移；不是二分类专项。

---

## 4. HET-PSM / HET-Merged 是否已使用“ID6+ID8 胸腔”

| 核查项 | HET-PSM（Dataset503，10 类） | HET-Merged（Dataset507，9 类） |
|---|---|---|
| 中孕 ID6 参与胸腔监督 | **PARTIAL**：作为 10 类中的一类（与独立 ID8 并存） | **DONE**：内部 ID6 已是正式 6+8 合并胸腔 |
| 中孕 ID8 纳入胸腔正类 | **NOT DONE**：ID8 保留为独立第 9 个前景类（`label_8`） | **DONE**：正式 8 已并入内部 6，弱标签 `label_8` 实为正式 ID9 室间隔编码（`\9→8`） |
| 是否做过 ID6+ID8 合并二分类专项预训练 | **NOT DONE** | **NOT DONE** |
| 是否仅多类别异质标签监督 | **DONE**（10 类） | **DONE**（9 类） |
| 是否有“中孕胸腔专项 Encoder → 早孕完整网络” | **NOT DONE**（HET-PSM 是 10 类分割+side head；早孕迁移 encoder） | **NOT DONE**（HET-Merged 是 9 类分割+side loss 0.1；早孕迁移 encoder） |

代码证据：
- `experiments/HET_PSM/mid_trainer.py:17,135-138`：`EXPECTED_LABEL_IDS = tuple(range(9))`（HET-Merged 版本断言 0–8 内部编码；HET-PSM 旧权重 `decoder.seg_layers.0.weight` 形状 `(10,512,1,1)` 对应原始 Dataset503 10 类）。
- `experiments/HET_PSM/mid_trainer.py:99-107`：`loss = l_seg + self.side_weight * l_side`，`side_weight=0.1`；`side_membership.py` 的 `LEFT=(1,2)`、`RIGHT=(3,4)`，其余（含 5–9）忽略。
- `reports/e3_het_merged_training_report_v1.md` §4.2：HET-PSM-Merged B1 用 Dataset507 9 类、Side Loss 0.1、300 epoch，未用 E1-Merged 初始化；B2 只迁移 Encoder，Decoder/7 类头/Side Head 全部丢弃。
- `reports/e1_merged_training_report_v1.md` §3–4：E1-Merged 是 Dataset507 9 类，300 epoch，唯一变量为 ID8→ID6 合并。

**结论：** ID6+ID8 合并胸腔已在 E1-Merged / HET-PSM-Merged / HET-Merged 的**多类别训练**中被使用（DONE），但从未作为**二分类专项监督**被单独训练或评价（NOT DONE）。因此 B1 已被覆盖，B2 未做过。

---

## 5. 中孕胸腔标签的数据核验

基于 `Dataset503_MidPregnancyCardiac/labelsTr` 905 例原始正式标签（只读统计，无文件写入）：

| 项 | 结果 |
|---|---:|
| 原始 GT 病例 | 905 |
| ID6 非空病例 | 905/905（100%） |
| ID8 非空病例 | 905/905（100%） |
| ID6 像素中位（IQR） | 133,453（94,560–176,580）px |
| ID8 像素中位（IQR） | 2,292（1,452–3,131）px |
| ID8 / (ID6+ID8) 面积比中位（IQR） | 1.70%（1.43%–1.98%） |
| ID8 / 图像面积中位 | 约 0.70% |
| (ID6+ID8) / 图像面积中位（IQR） | 41.8%（38.9%–44.6%） |
| ID6 单独 / 图像面积中位 | 41.1% |

- ID8 在 905 例中全部存在，没有空标注；虽然面积占比小（中位 1.7%），但非零且分布稳定。
- 合并后胸腔为正类时，正类面积约占图像 42%，前景/背景基本均衡偏前景；**不是**严重类别不平衡，不需要类别权重或重采样。
- Dataset507 已将正式 ID8 合并进内部 ID6；`dataset.json` 的 `labels` 仅含 `{0,1,2,3,4,5,6,7,9→8}`，实际文件标签集合为 `{0..8}`，没有独立 8 正式类；符合预期。
- 注意：正式标签 ID8 语义为“与心轴角测量无关的未知区域”，将其并入胸腔是本研究确认的**操作语义**，不得反过来宣称原始 ID8 就是胸腔；不得修改 Dataset503 原始数据。

---

## 6. B1 / B2 评估与去重

### 6.1 B1：中孕多类别语义预训练 → 早孕完整适配

- **已被 E1/E1-Merged → E3/E3-Merged/HET-PSM/HET-Merged 覆盖。** 包括 10 类 Dataset503、9 类 Dataset507、R1-B 3 类、R1-C 9 类。
- R1-B 将 `6,8→2` 作为胸腔类（3 类：0 背景、1 胸椎、2 胸腔），已完成 300 epoch + 早孕五折迁移，Reference 主要终点无稳定收益。
- **结论：NO-GO（不重复）。**

### 6.2 B2：中孕胸腔专项二分类预训练 → 早孕完整适配

拟议流程：
1. 中孕 890 例（Dataset507 或由其导出）构造二分类目标：胸腔（正式 ID6+ID8）为前景，其他所有类（胸椎、心脏四腔、心内缘、室间隔等）为背景，或另设 ignore（建议全映射为负类，保持全像素监督，不引入 ignore）。
2. 独立二分类 2D nnU-Net（或与 E3 兼容的 PlainConvUNet 1 通道输出+BCE/Dice，或 2 类 softmax）300 epoch，从头随机初始化。
3. 只取 Encoder，初始化早孕 Dataset501 的 PlainConvUNet（7 类头，Decoder 随机）；早孕 5 折 × 300 epoch 正常更新，不冻结。
4. 以 E0/E3（或 E3-Merged）为对照，主要终点按现有协议：分割 Dice/HD95 + Full Angle/Card/Reference。

**与已有实验的本质区别：**
- vs E1/E3（10 类）：E1/E3 的 ID6 与 ID8 分开，胸腔类不是“6+8”；且多类 softmax 中胸腔与胸椎/心脏等竞争。
- vs E1-Merged/E3-Merged（9 类）：已合并 6+8，但仍多类别（胸椎/心脏/心内缘/室间隔共存），不是二分类；监督信号被其他 7 类稀释，且分类头维度不同但 Encoder 兼容。
- vs R1-B（3 类）：R1-B 是胸椎+胸腔+背景，胸腔与胸椎竞争；B2 只有胸腔/非胸腔，无其他解剖类别的类别间竞争；且 B2 可在 890 例（去重集）上，R1-B 也在 905/890 上。
- vs HET-PSM/HET-Merged：依赖辅助 side head 或 side loss；B2 不需要 side head/side loss，只改变预训练标签粒度。

**预期风险：**
- 中孕胸腔与早孕胸腔形态/占比差异大（中孕 42% vs 早孕需核验）；预训练 Encoder 可能过度关注胸腔而损害心脏细节。
- 二分类只有“胸腔 vs 非胸腔”，无心脏/胸椎信息，Encoder 可能丢弃早期任务需要的心脏特征。
- 早期任务中没有“胸腔”之外的多类别监督，需要靠后续 300 epoch 微调恢复；若 Encoder 学到的是纯胸腔边界，可能对 Card Axis 帮助有限（Card 轴由 ID4/ID5 决定）。
- 二分类输出头在早孕阶段会被丢弃，只保留 Encoder；Encoder 顶部深层特征可能针对胸腔二分类过拟合。

**数据与实现可行性：**
- 890 例中孕已去重，且 905/905 例同时含 ID6 和 ID8，无空类风险。
- 现有 PlainConvUNet + nnUNet plans 可直接改 `num_output_channels=2`（或 1 通道 BCE）；需新建 Dataset508（或独立脚本），不得修改 Dataset503/507。
- 中孕预处理使用 `nnUNetPlansFrom501` 2D，patch 768、batch 5，与 E1 一致，预处理可直接复用相应缓存（需验证标签映射后的缓存独立生成）。

---

## 7. 推荐的最小实验矩阵

| 组 | 中孕预训练 | 早孕初始化 | 目的 |
|---|---|---|---|
| 对照 1 | E3（10 类 Dataset503，已归档） | Encoder→早孕 7 类 | 历史多类基线 |
| 对照 2 | E3-Merged（9 类 Dataset507，已归档） | Encoder→早孕 7 类 | 已合并 6+8 多类基线 |
| **B2 新组** | 胸腔二分类（6+8 为前景，其余负类），890 例 300 epoch，随机初始化 | Encoder→早孕 7 类，5 折 300 epoch | 检验二分类专项是否有增量 |

- 最小可执行方案：只跑 B2 + 现有 E3-Merged/HET-Merged/E0 对照，不训练新变体。
- 因现有 E3-Merged 使用 Dataset507 9 类且已合并 6+8，**B2 唯一变量是中孕标签粒度从 9 类变为二分类胸腔**，Encoder 结构和早孕协议保持完全相同。
- 如需控制初始化/种子，参考 C 系列经验固定 seed 42、`deterministic=True` 和同一 M3-H2 测量协议；本轮不设计代码。
- 由于现有证据显示中孕多类迁移无稳定 Full Angle 收益，B2 的预设成功标准应主要看 Full Angle/Card/Reference 是否出现**跨队列一致**改善，而非仅 Dice 或单队列信号；若仅分割 Dice 微升而测量不变，判定为无临床价值。

---

## 8. 明确判定

**GO / CONDITIONAL GO / NO-GO：CONDITIONAL GO**

- **B1：NO-GO**（已由 E1/E1-Merged/E3/HET 系列覆盖，重复实验无价值）。
- **B2：CONDITIONAL GO**，理由是它从未做过，且与已有多类别、3 类、辅助头方案在监督定义上有实质差异；但历史跨孕周迁移总体为 null，预期收益有限，且二分类可能丢失其他解剖信息，因此只建议最小单组实验。
- 条件：
  1. 不修改原始 GT/Manifest/Fold/历史 checkpoint；
  2. 新建独立中孕二分类数据集（建议 Dataset508，不覆盖 503/507），保留 890 例去重集；
  3. 早孕沿用 E0 5 折、300 epoch、7 类、同一后处理和评价协议；
  4. 对照至少包含 E0 与 E3-Merged（或 HET-Merged），同 UID 配对、Bootstrap 10,000 次、seed 42；
  5. 不追加其他二分类权重、不调参、不做后处理后处理搜索。
- 数据风险已核实：ID6/ID8 全病例非空，合并后前景占比约 42%，无空类/严重不平衡；主要风险是语义迁移价值本身与心脏信息丢失，而不是数据缺失。
