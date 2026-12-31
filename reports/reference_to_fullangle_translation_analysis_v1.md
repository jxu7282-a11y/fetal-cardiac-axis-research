# Reference-to-Full-Angle Translation Analysis v1

| 项目 | 内容 |
|---|---|
| 日期 | 2027-01-01 |
| 范围 | 既有 SEL-L External 853：Multicenter 442 + Prospective 411；纯 CPU、只读 |
| 主比较 | SEL-L + Skeleton-mid Card；Reference 固定为 B0 或 Hull |
| 主要产物 | 本报告、`scripts/87_analyze_reference_fullangle_translation.py` |
| 训练/推理 | 无；GPU 使用 0；未修改任何 checkpoint、预测、GT、Manifest 或 Fold |

## 1. 数据与公式审计

- 病例表为 `local/sel_l_hull_reference_external_evaluation_v1/case_level_external_with_hull.csv`；筛选
  `model == "SELL"` 后为 853 个唯一 UID，`multicenter=442`、`prospective=411`，与外部 Manifest 完全一致。
- B0/Hull Reference 均 853/853 有效；固定 SEL-L Skeleton-mid Card 853/853 有效；D7/D8/D9 医生
  Full Angle 均覆盖 853/853，无缺失。
- 固定 Card 只使用 `card_axis_SkeletonMid`；B0 与 Hull 版本使用同一轴，未改动预测。
- 用项目冻结函数 `acute_angle_between_lines` 和 `axial_abs_error` 重算 Reference/Full；与既有表的最大差异
  分别为 `5.68e-14°` 和 `5.68e-14°`。所有轴角在 `[0,180)`、Full Angle 在 `[0,90]`，两队列无不同角度约定。
- 主分析采用 Skeleton-mid；OBB/Midpoint-TLS 敏感性方向一致：Full MAE 分别 `3.7070→3.4609°`（Δ
  `−0.2461°`，CI `[−0.3325,−0.1589]`）与 `3.3904→3.1179°`（Δ `−0.2726°`，CI
  `[−0.3610,−0.1828]`）。
- 医生只有 Full Angle，没有独立医生单轴 Reference/Card 标签；`manual_ref_axis` 是 Gold-derived
  固定人工方向，不能等同于独立医生 Reference 金标准。

## 2. Reference 与 Full Angle 总体配对结果（External 853）

配对 Bootstrap：10,000 次，seed 42；Δ = Hull − B0，负值表示改善。

| 指标 | B0 | Hull | Δ [95% CI] | 改善 / 恶化 |
|---|---:|---:|---|---:|
| Reference MAE | 2.8119° | 2.5823° | −0.2296° [−0.3141,−0.1440] | 509 / 344 |
| Reference MedAE | 2.4539° | 2.1933° | — | — |
| Reference P95 | 6.2848° | 5.7977° | — | — |
| Reference >5° / >10° / >20° | 100 / 7 / 1 | 77 / 5 / 1 | — | — |
| Full Angle MAE（Skeleton-mid） | 3.2424° | 3.0469° | −0.1955° [−0.2834,−0.1070] | 482 / 371 |
| Full Angle MedAE | 2.7076° | 2.5797° | — | — |
| Full Angle P95 | 7.8990° | 7.1546° | — | — |
| Full Angle >10° / >20° | 15 / 0 | 14 / 2 | — | — |

总体 Reference 改善有统计支持，并传导为总体 Full Angle MAE 改善；但 Full Angle `>20°` 计数由 0
增至 2，说明总体均值改善并不等于尾部风险改善。

## 3. Reference 改善向 Full Angle 的逐例传递

定义 `I_Ref = RefError_B0 − RefError_Hull`，`I_Full = FullError_B0 − FullError_Hull`；正值表示改善。

- Spearman `ρ(I_Ref, I_Full)=0.5176`，Bootstrap 95% CI `[0.4450, 0.5873]`；
  Pearson `r=0.5026`，95% CI `[0.3919, 0.6025]`。两者显著为正，但远非一一对应。
- 四象限：同时改善 **377**；Reference 改善但 Full 恶化 **132**；Reference 恶化但 Full 改善 **105**；
  两者同时恶化 **239**；持平 **0**。
- Reference 改善病例共 509 例，其中 132 例（25.9%）Full Angle 反而恶化。
- `I_Ref` 与直接 AI–医生共识 Full Angle 差距缩小量的 Spearman 为 `0.4072`（95% CI
  `[0.3269, 0.4837]`），Pearson 为 `0.4393`（CI `[0.3307, 0.5388]`）。

按 Reference 改善幅度分组（改善组右端不含；另列出恶化组）：

| I_Ref 分组 | N | 平均 I_Full | Full 改善 / 恶化 | 平均直接 AI–共识差距变化* |
|---|---:|---:|---:|---:|
| Reference 恶化（<0） | 344 | −0.3800° | 105 / 239 | +0.5241° |
| 0–0.1° | 36 | −0.0077° | 23 / 13 | +0.0159° |
| 0.1–0.25° | 54 | +0.0928° | 41 / 13 | −0.0846° |
| 0.25–0.5° | 65 | +0.1336° | 44 / 21 | −0.0733° |
| >0.5° | 354 | +0.8024° | 269 / 85 | −0.4794° |

\*正值表示 AI 与医生共识的直接角度差增大，负值表示缩小。小幅度 Reference 改善（0–0.1°）平均并未
转化为 Full 收益；较大改善（>0.5°）转化更明显，但仍有 85/354 例 Full 恶化。

## 4. Card 抵消效应与角度/队列集中性

固定 SEL-L Skeleton-mid Card 误差按 `|Card_pred − manual_card_axis|` 计算。Reference 改善但 Full
恶化的 132 例与“Reference 与 Full 同时改善”的 377 例比较：

- 固定 Card 误差：失败组均值 `4.160°`、中位 `3.401°`；同时改善组均值 `1.986°`、中位 `1.590°`。
- 在 Reference 改善的 509 例中，按固定 Card 误差分层，Full 恶化率随 Card 误差单调升高：

| 固定 Card 误差 | N | Reference 改善 N | 其中 Full 恶化 N | 条件失败率 |
|---|---:|---:|---:|---:|
| <1° | 220 | 130 | 8 | 6.2% |
| 1–2° | 215 | 138 | 26 | 18.8% |
| 2–5° | 325 | 186 | 66 | 35.5% |
| ≥5° | 93 | 55 | 32 | 58.2% |

- Reference 改善子集中，Card 误差与 Full 改善量 Spearman `−0.2672`（CI `[−0.3488,−0.1845]`）。
- 132 例传递失败中，22 例出现 Reference 目标穿越（Hull Reference 越过 `manual_ref_axis` 但仍更近），
  28 例出现 Full 目标穿越（Hull 版本越过 `manual_full_angle` 且误差更大），两者均只有 8 例；简单
  “越过目标”只能解释少数失败，固定 Card 误差及其与 Reference 的几何耦合更主要。
- 失败率并未明显集中于某一队列：Multicenter `68/259=26.3%`，Prospective `64/250=25.6%`。
  按 `manual_full_angle` 分组，区间 `[0,30)/[30,45)/[45,60)/[60,90]` 的条件失败率为
  `27.6%/23.9%/27.6%/37.5%`（最后一组 Reference 改善仅 16 例，探索性）。

**机制结论：** Card 轴未被修改，但其固定误差会改变 Reference 校正对 Full Angle 的有效传递；这不是
简单的绝对误差相加，也不能用单一“修正方向一致”判断。Card 误差越大，Reference 单独改善越容易被
几何关系抵消。

## 5. AI 与高年资医生共识

高年资医生为 D7/D8/D9，`high_consensus` 定义为三人 Full Angle 均值。医生无单轴标签，以下只比较
Full Angle，且共识是评价参照而非独立金标准。

- 医生个体相对 `manual_full_angle` 的 MAE：D7 `3.5471°`、D8 `3.4718°`、D9 `3.5034°`（范围
  `3.472–3.547°`）；三人共识误差 MAE `2.8983°`。医生两两平均绝对 Full Angle 差为 `3.520–3.648°`。
- **报告既有口径的 AI−共识差距**（AI 绝对 Full 误差 − 共识绝对 Full 误差）：
  B0 `+0.3441°`（95% CI `[+0.1332,+0.5550]`，p=0.0008）；Hull `+0.1486°`（95% CI
  `[-0.0552,+0.3544]`，p=0.154）；Hull−B0 的配对变化 `−0.1955°`（CI `[-0.2834,-0.1070]`，
  改善 482 / 恶化 371）。这在数学上等同于 Full Angle 相对人工目标的误差变化。
- **直接 AI 与医生共识的角度差** `|AI Full − high_consensus|`：B0 `3.8203°`，Hull
  `3.8225°`，配对 Δ `+0.0022°`（CI `[-0.0884,+0.0944]`，p=0.956）；没有缩小。
- 分队列：Multicenter（442）报告口径差距 `+0.5316→+0.3458°`（Δ `-0.1857°`，CI
  `[-0.3202,-0.0508]`），直接角度差 `4.0158→4.0352°`（Δ `+0.0194°`，CI
  `[-0.1201,+0.1603]`）；Prospective（411）报告口径差距 `+0.1425→-0.0634°`（Δ
  `-0.2060°`，CI `[-0.3186,-0.0969]`），直接角度差 `3.6102→3.5937°`（Δ `-0.0164°`，CI
  `[-0.1301,+0.0965]`）。

**解释：** Hull 降低了 AI 相对人工 Full 目标的误差，因此“AI 误差 − 医生共识误差”这个报告口径的
差距确实缩小；但 Hull **没有让 AI 的直接 Full Angle 预测更接近医生共识**。不能将前者写成 AI 与
医生“等效”或直接一致性提高。

## 6. 回答与下一轮唯一优先方向

### 已支持

1. Reference 改善在总体和两队列均显著传导为 Full Angle MAE 改善，且与 Full 改善呈中等正相关。
2. 传递存在明显逐例损失：25.9% 的 Reference 改善病例 Full 反而恶化，引用“Reference MAE 降低”
   不足以证明每一例临床终点受益。
3. 固定 Card 误差是主要限制/抵消因素；失败率随 Card 误差从 6.2% 升至 58.2%。
4. 在报告既有的 AI−共识误差差口径下差距缩小，但直接 AI−医生共识角度差没有改善。

### 尚未支持

- 不能假设 Reference 误差与 Full 误差线性对应，也不能相加绝对误差。
- 不能宣称 AI 已达到医生共识水平，或单轴达到医生水平；医生没有单轴 Reference 标签。
- 不能仅凭 Full 总体 MAE 改善忽略 `>20°` 尾部计数增加（0→2）。
- 0–0.1° 小改善组样本仅 36 例，不能作为临床阈值；当前数据不支持线性转换公式。

### 下一轮唯一优先实验

**优先做一次单折 Pilot：固定 SEL-L 预测 Mask，使用现有 ID1/ID4/ID5/ID6 几何，训练一个几何-only、
有界的 Card–Reference 联合细化器，以 Full Angle 为主损失、Reference 为辅助约束，并按基线 Card
误差分层评价。** 不改分割 backbone，不重训 HET-Merged，不访问 External 作选择。

理由：本轮显示继续单独压低 Reference MAE 会在高 Card 误差和部分角度区间被抵消，且直接 AI–医生
共识角度差无改善；联合细化直接学习 Card/Reference 对最终 Full Angle 的耦合，比再增加一个
Reference-only 模型更贴合真实失败机制。它是单个有明确假设的 Pilot，不需要扩大为实验矩阵。

## 7. 复现

```bash
CUDA_VISIBLE_DEVICES='' PYTHONPATH=. python3 \
  scripts/87_analyze_reference_fullangle_translation.py \
  --out /tmp/reference_fullangle_translation.json
```

脚本只读取既有冻结 CSV 和医生表，输出聚合分析；逐例数据始终留在 `local/`，不进入 Git。
