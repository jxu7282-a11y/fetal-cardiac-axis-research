# 跨孕周层次化联合学习：定向机制核查

**范围：** E0 / E2 / E3 / HET-PSM 的现有报告与病例级指标。未训练、未推理、未读取图像或 Mask。
**主指标：** Full Angle MAE。Card/Reference 仅用于误差归因。Internal = retrospective 五折 OOF（621）；External = multicenter 442 + prospective 411（853）。
**配对核验：** 本地 uid 级表按 `uid` join；853/853 与 621/621 均可配对，无重复 uid。跨表人工 GT 仅 1–3 例存在浮点末位差异（≤1e-14°），不影响结论。匿名 `case_hash` 在两套归档中不可互通，未将其当作同一病例。

## 1. 关键结果对照

| 集合 | 模型 | Full MAE | Card MAE | Ref MAE | Full P95 | Full ≥10° |
|---|---|---:|---:|---:|---:|---:|
| Internal | E0 | 3.639 | 3.088 | 2.575 | 9.92 | 31 (5.0%) |
| Internal | E2 | 3.607 | 3.112 | 2.458 | 9.46 | 26 (4.2%) |
| Internal | E3 | 3.647 | 3.188 | 2.404 | 9.17 | 27 (4.4%) |
| Internal | HET | 3.636 | 3.182 | 2.440 | 9.38 | 25 (4.0%) |
| External | E0 | 3.739 | 2.906 | 2.701 | 9.35 | 33 (3.9%) |
| External | E2 | 3.860 | 2.704 | 3.085 | 9.51 | 37 (4.3%) |
| External | E3 | 3.693 | 2.768 | 2.922 | 8.85 | 24 (2.8%) |
| External | HET | 3.648 | 2.729 | 2.919 | 9.22 | 25 (2.9%) |

- **E2 相对 E0：** Internal Card +0.024°、Ref −0.117°、Full −0.031°；External Card **−0.202°**、Ref **+0.384°**、Full **+0.120°**。组水平 Full 的 95% CI 均跨 0；只有 Internal Po 的 Full 改善达到名义显著（−1.06°，n=50）。
- **E3 相对 E2：** External Full −0.167°（CI −0.316～−0.032，显著），Multicenter −0.287°（显著）；Internal 无显著差异。E3 的 External Card 比 E2 差 0.064°，但 Ref 好 0.163°；两者抵消后，剩余收益主要来自 Reference 尾部的恢复。
- **HET 相对 E3：** Internal −0.011°、External −0.045°，全部 95% CI 跨 0；Card/Ref 分轴同样无显著差异。HET 的数值领先不足以支持“左右侧辅助头有效”。

## 2. 已有证据支持的迁移机制

1. **负迁移不是全局退化，而是轴特异性重分配。** E2 在外部队列把 Card 误差压低 0.20°，同时把 Ref 抬高 0.38°。这符合“中孕期 decoder 把早期 ID6 胸腔的分割先验带偏”的机制，而不是 encoder 表示整体无用。
2. **E2 的极端失败由 ID6 最大连通域切换触发。** 报告记录的 5 例均为 Multicenter Ne，Card 正常或改善、ID6 质心位移约 590–644 px、Ref 升高 29–48°。按 uid 核对这 5 例：E3 仅恢复 1 例（Ref<10°），HET 恢复 2 例；E3 仍有 4 例、HET 仍有 3 例 Ref>35°。因此 E3/HET 对这类故障只是部分恢复，并未稳定修复。
3. **E3 的收益主要来自“去掉中孕 decoder”，不是来自“更好的解剖表示”。** E3 的 External Full 显著优于 E2，但 Card 反而略差；其 Ref 虽比 E2 好 0.163°，仍比 E0 差 0.221°（CI 0.004～0.498，显著）。因此 E3 解决的是 E2 的 decoder 污染，不是 Reference 几何本身的脆弱性。
4. **HET 的左右侧辅助头没有形成可迁移的额外信号。** 相对 E3，External Full −0.045°（CI −0.178～0.073）、Ref −0.004°；Internal 亦无显著变化。side membership 只约束“左/右心”这一粗粒度二分，既未触及四个心腔的独立形态，也未触及 ID6-胸腔的稳定质心。
5. **分割 Dice 对几何失败近乎失明。** E2/E3/HET 的 Dice 差异 ≤0.002，但 External Ref>15° 的病例数在 E0/E2/E3/HET 为 1/8/5/5。ID6 Dice 在 0.53–0.71 时已足以让最大连通域翻转；平均 Dice 无法预警。

## 3. 尚未证明的假设

- **“中孕期 encoder 本身携带可迁移的早期解剖信息”尚未被证明。** E3 相对 E0 的 Internal Full +0.013°、External −0.047°，均不显著；唯一稳健的差异是 E3 优于 E2，这只能说明“少传 decoder 更好”，不能说明“encoder 有正迁移”。
- **“ID6 失败是早期图像域偏移所致”尚属推断。** 5 例均为 Multicenter，提示分辨率/采集域差异，但现有数据没有设备、中心或像素间距字段，无法把域偏移与胸腔标注边界差异分开。
- **“E3/HET 已解决 Reference 失败”不成立。** External Ref>15° 在 E0/E2/E3/HET 为 1/8/5/5；E3 相对 E0 的 External Ref 甚至显著变差。只能表述为“严重度下降、病例数减少”，不能表述为“机制已修复”。
- **Ne/Po 分层的迁移结论证据不足。** Internal Po 仅 50 例、External Po 仅 19 例；E2/E3 的 Po 改善方向不一致，且未做多重比较校正。Po 结果只能作探索性线索。
- **单次训练、单一种子、单一 checkpoint。** 现有 CI 只覆盖病例抽样，不覆盖训练方差；不能据此判断方法在重复训练下的稳定性。

## 4. 对既定联合学习架构的启示

1. **共享 Encoder 有初步支持，但应作为“可共享、需验证”的假设。** E3 与 HET 都只迁移 encoder，External Full 均不劣于 E0（E3 −0.047°、HET −0.091°，CI 跨 0），说明中孕 encoder 至少没有系统性破坏早期特征。联合训练应保留 shared encoder，但必须设置“早期单独 encoder”对照，否则无法把联合收益归因于共享。
2. **独立 Early/Mid Decoder 是目前证据最强的支持项。** E2 的 decoder 全量迁移在 External 造成 +0.120° Full、+0.384° Ref；E3 去掉中孕 decoder 后 External Full 改善 0.167°。这支持“Early-specific Decoder + Mid-specific Decoder”，并提示中孕 decoder 的 BatchNorm/转置卷积统计不应进入早期分支；但它尚未直接验证联合训练中的双 decoder。
3. **Shared Coarse Anatomy Head 只应承担“胸椎/胸腔”这类真正同义的粗粒度结构。** E3/HET 的证据表明，粗粒度 side 头不足以稳定 ID6；若 coarse head 继续输出左右侧而不输出四腔，它很可能重复 HET 的阴性结果。共享头应优先约束 ID1↔ID5（胸椎）与 ID6↔ID6（胸腔），并显式禁止按数字 ID 共享心腔类别。
4. **早期分支必须保留独立的 7 类分割头，且 ID6 需要单独的形态/质心约束。** 当前 Full 的主要残余误差有两类：Po/Multicenter 的 Card OBB 失稳（E0 Internal Po Card 7.38°），以及 Ne 的 ID6 最大连通域翻转（External Ref>15°：E0 1 例，E3/HET 各 5 例）。联合训练若只优化平均 Dice，无法改善这两类尾部。
5. **HET 的阴性结果应作为“不要再加简单左右侧头”的直接依据。** 相对 E3，HET 在 Internal/External 的 Full、Card、Ref 全部无显著差异；继续增加同类粗粒度辅助头，预期收益低且会增加中孕预训练与迁移的复杂度。

## 5. 下一步实施前的风险

1. **标签语义已确认，但“可共享监督范围”仍未冻结。** 当前仅确认 ID1↔ID5（胸椎）与 ID6↔ID6（胸腔）概念对应；中孕四腔 1–4 与早孕 ID4/ID5 不是一一映射，7/9 是心内缘/室间隔而非心腔。联合训练若按“左心/右心”粗合并，会把不同标注边界混在一起，重演 HET 的阴性结果。实施前应把每一类共享/独立/忽略的监督写成显式表，并做一次小规模标签覆盖审计。
2. **外部/前瞻队列不能用于选择共享头权重或 ID6 后处理。** E3 的 External 优势与 Multicenter 的 ID6 失败同时存在；若用 External 调 shared-head 权重或最大连通域规则，会直接违反既定评价边界。所有联合训练的超参数、辅助损失权重和 ID6 处理规则，必须在 Internal OOF 上冻结后再看 External。

**一句话结论：** E2 的负迁移是“中孕 decoder 污染早期 ID6 胸腔分割”导致的轴特异性失败；E3 通过 encoder-only 去掉了这一污染并在 External 显著优于 E2，但没有证明 encoder 本身有正迁移，也只部分恢复了 ID6 尾部；HET 的左右侧辅助头未带来额外收益。因此既定架构应保留 shared encoder + 独立 decoder，但共享监督必须细化到“胸椎/胸腔 + 四个心腔”，而不是继续增加简单左右侧头。
