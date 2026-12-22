# 医生原始双线标注：Card / Reference 双轴语义分配审计 v1

**日期：** 2026-12-20
**性质：** 只读审计。未训练、未推理、未使用 GPU、未修改 GT / 医生标注 / Fold / Manifest / checkpoint / 历史报告；未执行 Git 操作；**未计算任何新的 MAE 或 ICC**。
**唯一新增文件：** 本报告（临时脚本置于 `/tmp` 并已清理）。
**审计对象：** 九位医生（D1–D9）原始 TAR 中两条无标签人工线的 Card / Reference 单轴语义可恢复性。

---

## 1. 原始标注协议

| 核实项 | 结论 | 依据 |
|---|---|---|
| 医生被要求标注哪两条线 | 规范假定"人工 TAR 内恰好两条测量线"，其语义即 **Card 与 Reference** | `CARDIAC_AXIS_DATA_READING_SPEC_v1.md` §13 标题"人工两条线的 card/ref 语义分配"、§26 原则 1/4 |
| 是否分别对应 Card 与 Reference | **是（规范层面）**，但医生端书面指令未见于仓库 | 同上 |
| 是否有书面定义 | 存在**读取规范**（E0 侧），但**没有面向医生的标注说明文档** | `docs/` 全库检索仅 `02_GT_PROTOCOL.md` §8 与读取规范 §13 涉及 |
| 是否规定固定绘制顺序 | **否**。规范明示"人工 TAR 中两条线的**读取顺序不保证 card/ref 语义**" | 读取规范 §13.1；`02_GT_PROTOCOL.md` §8 首句 |
| 九位医生是否同一协议 | 结构完全一致：9 位 × 853 例、LabelMe v2.7.1、每例 2 线、格式相同 | `doctor_annotation_audit.md` §1/§2/§4 |
| 不同数据集是否同一规范 | 是。853 例（Multicenter 442 + Prospective 411）统一格式，无分队列差异 | `doctor_annotation_audit.md` §1 |

**关键：** 协议"意图"是两线 = Card + Reference，但**顺序无语义、医生端指令缺失**。语义恢复必须依赖 Gold 辅助几何分配（见 §4）。

---

## 2. 原始数据结构

- 每例一份 `<case>_0000_png_Label.tar`，TAR 内单个 JSON（LabelMe v2.7.1）；测量数据在 `Models.MeasureModel`（长度 2 的列表，即两条线）。
- **两条线分别独立保存**（`MeasureModel[0]`、`MeasureModel[1]`，各有独立 `Pos.p1/p2`），原始绘制顺序在数据中**保留为线索引 0/1**。
- **无语义字段：** 全部 7677 份 TAR 的线均为 `Label=1, LineType=0, Type=1`，**工具不区分线 1/线 2 身份**（`doctor_annotation_audit.md` §2）。
- 无 `axis_type` / `line_type` / `annotation_order` 等语义键。
- 导出未丢线，但**未导出语义**——语义从来不存在于原始数据，只能事后几何分配。

**结论：** 原始数据**可恢复两条线的独立角度**（line0、line1 可分离），但**不携带 Card/Reference 语义**。

---

## 3. Gold 辅助几何分配规则审查

规范 §8 / §13 定义的固定规则（`src/cardiac_axis/gt.py::assign_manual_semantics`）：

```text
cost01 = axial_abs_diff(a0, gold_card_axis) + axial_abs_diff(a1, gold_ref_axis)
cost10 = axial_abs_diff(a1, gold_card_axis) + axial_abs_diff(a0, gold_ref_axis)
cost01 <= cost10  →  line0=Card, line1=Reference；否则互换
```

- **独立解剖信息来源：** `gold_card_axis`（Gold Mask ID4/ID5 OBB 长轴加权）、`gold_ref_axis`（Gold Mask ID6→ID1 质心连线）——**来自 Gold Mask，与被分配的人工线相互独立**。
- **能否区分两条线：** 能，前提是两线与两个 Gold 轴各自角度可分。规则是**角度域一一匹配**，不涉及坐标映射（符合读取规范 §26.3"不做人工线与 mask 之间的坐标映射"）。
- **是否依赖 `manual_card_axis`/`manual_ref_axis`：** **否**。规则只用 `gold_*`，不用待评价的单轴 GT。
- **是否循环验证：** **存在共享锚点。** `manual_card_axis` 本身也是由同一 `gold_card_axis` 分配得到（§8），因此用 Gold 分配医生线、再对 Gold 派生的 `manual_card_axis` 评价，二者共享 Gold 锚点。**这不是"选最有利分配"（规则预注册且对称），但会把评价误差偏向较小的一侧。**
- **能否跨医生、跨病例统一应用：** 能。规则固定、与医生/病例无关，只需同病例的 Gold 轴。

### 只读可行性核验（角度域，非 MAE/ICC）

用同病例 Gold 轴对 7677 条医生线（853 × 9）计算分配代价，检验规则的可分性（**未计算任何误差指标**）：

| 指标 | 结果 |
|---|---|
| 分配边际 `|cost01−cost10|` 中位 | **83.0°** |
| P5 / P25 / P75 | 52.8° / 71.4° / 94.1° |
| 边际 < 10°（近似歧义） | **4 / 7677（0.05%）** |
| 边际 < 5° | 2 / 7677（0.03%） |
| 医生两线夹角 < 15°（近退化） | 13 / 7677 |

分配结果跨队列/阴阳性**平衡且一致**：Multicenter line0=1963/line1=2015，Prospective 1830/1869；Ne 3705/3801，Po 88/83。

**结论：** Gold 分配规则在角度域**可靠且可分**（边际通常 >50°），仅 4 例存在实质歧义。但**共享 Gold 锚点**是必须声明的局限。

---

## 4. 双轴分配可靠性

| 审计对象 | Card Axis | Reference Axis |
|---|---|---|
| 原始协议是否明确 | **部分**（规范意图明确，医生端书面指令缺失） | **部分**（同左） |
| 原始数据是否有语义字段 | **否**（`Label=1/LineType=0`） | **否** |
| 是否存在固定绘制顺序 | **否**（顺序不保证） | **否** |
| Gold 分配规则是否可靠 | **可靠**（边际中位 83°，歧义 4/7677） | **可靠**（同左） |
| 是否存在循环验证 | **存在共享 Gold 锚点** | **存在共享 Gold 锚点** |
| 最终能否独立识别 | **可识别（经 Gold 分配，条件性）** | **可识别（经 Gold 分配，条件性）** |

**两者均 = CONDITIONAL GO。** 语义可从原始线 + 同病例 Gold 轴恢复，机制稳健；条件为：(a) 人工确认医生确被要求绘制 Card + Reference；(b) 接受 Gold 共享锚点局限并明确报告；(c) 定义少数边界情形处理规则。

---

## 5. 数据集与阴阳性一致性

- 阴阳性语义已核实：**Ne = 阴性/正常，Po = 阳性/病理**（`docs/project/01_DATA_SPEC.md` §2：Retro 571/50、Multicenter 434/8、Prospective 400/11）。
- 医生覆盖范围：**仅 External 853 = Multicenter 442 + Prospective 411**；**Internal 621 无医生数据**。
- Gold 分配在 Multicenter/Prospective、Ne/Po 上**一致性成立**（§3 边际与分配计数均平衡）。
- 需注意的边界情形（跨队列同样存在）：
  - **D9 10 例双版本**（png 版 vs jpg 版，Full Angle 差 6–11°）——两版各有两条线，需指定使用哪一版。
  - **7 例 3 线**（D1 5 例、D2 2 例，多余笔画 0–52 px）——需固定删线规则。
  - **D9 248 个损坏 PNG**——不影响角度数据，但影响"看哪张图"复核。

---

## 6. 最小补充标注方案

1. **首选（低成本）：** 请九位医生（或至少高年资 D7–D9）对**已有两条线**逐例确认："哪条是 Card Axis？哪条是 Reference Axis？"——**不要求重新画线**。这可在 External 853 上直接得到人工语义，消除 Gold 锚点循环。
2. **若医生无法回忆原始语义：** 安排**独立复核**（第三方有经验医生重新判读原始两条线），而非算法推断。
3. **仅当无法补充人工确认时：** 采用规范 §8 Gold 辅助角度域分配作为**条件性替代**，并在报告中显式声明共享 Gold 锚点局限、报告 4 例歧义病例、固定 D9 双版本与 3 线规则。
4. 优先复用 External 853，**不重新绘制全部线条**。

---

## 7. 后续研究衔接（本轮不执行）

- 若双轴语义恢复：开展 High 三人 Card 轴向共识 vs `manual_card_axis`、High 三人 Reference 轴向共识 vs `manual_ref_axis`，分队列、分 Ne/Po，报告配对 MAE / MedAE / P95 / Signed bias / Bootstrap CI。
- 若仅单轴可靠：只做该轴，另一轴等待人工确认。
- 若两轴均不可靠：维持 Full Angle 口径，不强行拆分。

---

## 8. 最终判定

| 轴 | 判定 | 依据 |
|---|---|---|
| **Card Axis** | **CONDITIONAL GO** | 原始线可分离、Gold 分配规则可靠（边际中位 83°）；但需人工确认医生协议 + 接受 Gold 共享锚点局限 |
| **Reference Axis** | **CONDITIONAL GO** | 同 Card Axis |

**不能宣称"已可靠恢复"：** 医生端书面协议缺失，且 Gold 分配与 `manual_*` 单轴 GT 共享 Gold 锚点，构成部分循环验证。**推荐优先走 §6.1 人工确认方案**；Gold 分配仅作条件性替代。

---

## 附：关键证据文件索引

| 主题 | 文件 |
|---|---|
| 医生数据结构与"无语义字段" | `reports/doctor_annotation_audit.md`（§2、§6） |
| 语义分配规范 | `docs/project/02_GT_PROTOCOL.md` §8；`docs/original_specs/CARDIAC_AXIS_DATA_READING_SPEC_v1.md` §13/§26 |
| 分配实现 | `src/cardiac_axis/gt.py::assign_manual_semantics` |
| 阴阳性语义 | `docs/project/01_DATA_SPEC.md` §2 |
| 医生覆盖与既有结论 | `reports/reference_axis_senior_consensus_history_audit_v1.md`；`reports/card_axis_reference_full_angle_evaluation_rebuild_v1.md` §11 |
| 医生缓存（仅 Full Angle） | `local/doctor_audit/doctor_full_angle_png_only.csv`；`local/doctor_audit/interobserver_icc.csv` |

**边界声明：** 本报告只做语义可恢复性审计，未计算任何新的 MAE/ICC；未把 Full Angle 结果当作单轴结论；未推测医生线语义；未修改任何历史文件；所有角度域核验均为只读、无坐标映射。
