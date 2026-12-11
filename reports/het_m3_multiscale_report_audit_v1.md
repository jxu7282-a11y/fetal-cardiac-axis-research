# HET-Merged + M3 + Multi-scale 联合评价报告独立审计 V1

**日期：** 2026-12-11  
**性质：** 只读审计。未修改原报告、GT、预测、Fold、checkpoint 或历史结果。  
**审计对象：** `reports/het_m3_multiscale_vs_high_senior_v1.md`

---

## 1. 总体结论

**原报告的计算实现、Bootstrap、M3 无泄漏性、A/B 历史复现均成立，最终科学结论（未超过高年资医生）被数据充分支持。** 但报告第 4.2 节存在一处**分母混用/展示性 ERROR**：Po 行的“High/Medium/Low MAE”用该组全部患者（Multicenter 8、External 19），而“D Full MAE”与“D−High 配对 CI”用 D 有效病例（Multicenter 7、External 18）。两种口径放在同一行，造成表面矛盾（4.295 vs 4.898 却 +0.464）。这不是计算错误，配对差值本身可逐例复现；但表格必须显式标示两套分母，否则误导。**建议修订格式，不建议改动任何数值结论。**

---

## 2. 已确认的计算正确性（CONFIRMED）

| 项目 | 结果 | 判定 |
|---|---|---|
| A 组逐例复现历史 | Card/Ref/Full 最大差 1.4e-14，1474/1474 | CONFIRMED |
| C/D 只在 M3 改变病例上异于 A/B | 未改变病例 Card/Ref 差 = 0（9 例改变） | CONFIRMED |
| M3 先执行、再用处理后 Mask 重算 Card | `selected_mask` 后 `fixed_card`/`multiscale_raw` | CONFIRMED |
| Reference 使用处理后 ID1/ID6 | C/D 的 ref 与 A/B 在未变病例完全一致 | CONFIRMED |
| Full Angle 定义 | `acute_angle_between_lines`，与 `evaluate.py` 同源 | CONFIRMED |
| Bootstrap 10,000/seed 42/UID 配对 | 全部复算差 <1e-12 | CONFIRMED |
| Multicenter Reference >10°/>20° | A 7/5 → C、D 均 2/0 | CONFIRMED |
| Prospective 新增 1 例 >10° | `a0406572...` 1.34°→11.94° | CONFIRMED |
| External/Ne 主结论 | D−High +0.286 [0.057,0.531]，仍落后 | CONFIRMED |

---

## 3. 明确发现的错误（ERROR）

### 3.1 Multicenter Po 行的分母混用

- **原报告：** D Full MAE 4.295°，High 4.898°，D−High +0.464°，D 有效 7。
- **独立复算：**
  - 全组 8 例：High MAE = **4.898°**（n=8）；Medium 7.061°，Low 6.460°。
  - D 有效 7 例（`case_Multicenter_Po_01|Po|multicenter` 无 Multi-scale 输出）。共同 7 例：D = **4.295°**，High = **3.830°**，Medium = 4.789°，Low = 6.422°。
  - 配对 7 例 ΔMAE = **+0.464° [−3.661, +5.068]**（可逐例复算）。
- **原因：** 表中的 High/Medium/Low 是全 8 例描述 MAE，D 与配对差只含 7 例共同 UID。表面差值 (4.295−4.898=−0.603) 与配对差 (+0.464) 不同，是因为分母不同，不是算错。
- **影响：** 不改主结论；但会让读者误以为 AI 在 Multicenter Po 优于 High（实际共同 7 例 D 反而差 +0.464°，全 8 例描述差 −0.603°）。

### 3.2 External Po 行同类问题

- **原报告：** D 6.463°，High 6.072°，D−High +0.741°，n=18。
- **独立复算：**
  - 全 19 例：High 6.072°，Medium 5.315°，Low 6.690°。
  - D 有效 18 例（同一 `case_Multicenter_Po_01` 无输出）。共同 18 例：D 6.463°，High **5.722°**，Medium **4.335°**，Low 6.688°。
  - 配对 18 例 ΔMAE = **+0.741° [−3.510, +6.918]**。
- **原因与影响：** 同上；且报告正文“Medium 5.315 < High 6.072”也用的是全 19 例口径，与共同 18 例的 Medium 4.335 不符。

### 3.3 第 4.1 节表头口径未标注

- 第 4.1 节 “High/Medium/Low 853” 与 “D 852” 同为各自全有效分母；描述差 3.173−2.898=**0.275°**，而配对差为 **+0.286°**。
- 表头未说明“来源 MAE 为各自全有效分母”，易被误读为同一集合。差值很小，方向不变。

---

## 4. 分母与 UID 配对审计

- 全库 1474 UID，无重复；Fold 完整，dev 五折 125/124/124/124/124。
- B/D 有效 1471/1474（无输出 3 例：`case_Multicenter_Po_01|Po|multicenter`、`case_Retrospective_Po_01|Po|retrospective`、`a0204610...|Ne|retrospective`）；A/C 有效 1473/1474（HET 内部 `case_76f17a4a28` Reference 无效）。
- **所有 AI−医生配对均已按 UID 一对一取交集**（Bootstrap 复算证实 n=852/853 正确）；错误只在“描述 MAE 的展示分母”与“配对分母”未分开标注。

---

## 5. 医生比较与 Ne/Po 复算

- 医生源 `doctor_card_angles.csv`：853×9，无缺失、无重复；High/Medium/Low 分组 D07–09/D01–03/D04–06 正确。
- 正式口径为“每例三位医生 Full Angle 算术平均→绝对误差→病例 MAE”；复算与存储列的最大差 1.4e-14，**不是**“三位医生各自 MAE 再平均”。
- 各医生单独 MAE：High D07/08/09 = 3.547/3.472/3.503°，Medium 4.705/4.653/4.876°，Low 8.037/7.727/8.336°；组内合理。
- **轴向周期性：** 正式定义使用算术平均。对本数据两轴线在 [0,180) 且同病例三医生差异小，算术平均与轴向圆周平均的组 MAE 差 <0.03°；但若医生线跨越 0/180 边界，算术平均会出错。建议在方法说明中注明该限制（当前数据未见异常个案）。
- 独立复算的 Ne/Po 主表（D 组，配对）：

| 队列 | 类 | n | D | High | Med | Low | D−High [95% CI] |
|---|---|---:|---:|---:|---:|---:|---:|
| External | Ne | 834 | 3.102 | 2.826 | 4.094 | 6.237 | +0.276 [+0.074,+0.491] |
| External | Po | 18 | 6.463 | **5.722** | 4.335 | 6.688 | +0.741 [−3.510,+6.918] |
| Multicenter | Ne | 434 | 3.212 | 2.898 | 4.243 | 6.260 | +0.314 [+0.014,+0.628] |
| Multicenter | Po | 7 | 4.295 | **3.830** | 4.789 | 6.422 | +0.464 [−3.661,+5.068] |
| Prospective | Ne | 400 | 2.983 | 2.748 | 3.932 | 6.212 | +0.235 [−0.048,+0.520] |
| Prospective | Po | 11 | 7.842 | 6.925 | 4.045 | 6.858 | +0.917 [−4.956,+10.468] |

Ne 结论与报告一致；Po 行仅医生 MAE 需换成共同 UID 值，配对差值不变。

---

## 6. M3 数据泄漏检查（无泄漏）

- `scripts/50` 与 `scripts/51` 对 Internal 每折用 `dev & fold != k` 建先验，**当前验证折 GT 不参与自身先验**。
- External 先验仅用 621 例 retrospective 训练 GT（`priors["external"] = gt_prior(meta, dev)`），**External GT 未参与 M3 参数**；脚本对 External 只读 GT 做评价，不做选择。
- M3 评分公式无外部调参；外部 GT 无进入先验或阈值。**判定：无数据泄漏。**

---

## 7. 统计方法检查

- Bootstrap 为 UID 配对百分位法（2.5/97.5 分位），10,000 次、seed=42，复算全部一致。
- 报告未把 D−C（−0.012，CI 跨 0）写成显著；未把 Prospective Ne 的跨 0 写成超越。**统计解释基本正确。**
- 唯一风险是第 3.3/3.4 节所述“把描述差与配对差混排”，可能被误读为同一显著性检验。

---

## 8. 对最终科学结论的影响

- **主结论不受影响：** D 组 External Full 3.173° vs High 2.898°，配对 +0.286° [0.057,0.531]，CI 上界 >0，**未超过高年资医生**；Multicenter、Prospective 同样未证明超越。
- **需要修正的仅是 Po 行展示：** Multicenter Po 共同 7 例 D 4.295 vs High 3.830（差 +0.464）；External Po 共同 18 例 D 6.463 vs High 5.722（差 +0.741）。修正后 Po 的“AI 明显优于 High”印象进一步减弱，反而强化“未超过”的主结论。

---

## 9. 是否需要修订原报告

**建议修订（等待批准，本轮不修改）：**

1. 第 4.2 节表头改为“**共同 UID 配对集**”，或将医生 MAE 列替换为共同 UID 值：
   - Multicenter Po：High/Medium/Low = **3.830 / 4.789 / 6.422**（n=7）。
   - External Po：High/Medium/Low = **5.722 / 4.335 / 6.688**（n=18）。
2. 第 4.2 节增加一列或脚注，明确“D Full MAE 与 High 等为共同有效 UID；全组描述 MAE 另列”。
3. 第 4.1 节表头注明“各来源为自身全有效分母（High 853、D 852）”。
4. 第 2.3 节补充：医生组角度均值为算术平均，若个别病例跨 0/180 边界需改用轴向平均（当前数据未见异常）。

**不需要修订：** 第 3.1、3.2 节非 Po 数值、第 5 节失败病例、第 6 节参数审计、第 8 节主结论。

---

## 10. 结论分类汇总

| 问题 | 判定 |
|---|---|
| A/B 历史复现 | CONFIRMED |
| C/D 计算顺序与 Mask 处理 | CONFIRMED |
| M3 无跨折/外部泄漏 | CONFIRMED |
| Bootstrap/CI/配对 | CONFIRMED |
| Multicenter Po 表面矛盾 | **ERROR（分母混用，非算术错误）** |
| External Po 同类问题 | **ERROR（分母混用）** |
| 第 4.1 表头口径 | **AMBIGUOUS（未标注分母）** |
| 主科学结论 | CONFIRMED（充分支持） |

---

## 11. 修订执行记录（用户批准后）

已按第 9 节建议修订原报告 `reports/het_m3_multiscale_vs_high_senior_v1.md`，仅改展示口径与表头，未改任何数值结论：

- 第 4.2 节改为**统一共同 UID 配对口径**，医生列替换为共同集数值：External Po High/Medium/Low = 5.722/4.335/6.688（n=18）；Multicenter Po = 3.830/4.789/6.422（n=7）。D−High 配对差 +0.741、+0.464 保持不变。
- 第 4.2 节新增脚注，说明 Po 行与全组描述性 MAE 的分母差异（全 19/8 例 vs 共同 18/7 例）。
- 第 4.1 节新增说明：来源 MAE 为各自全有效分母，D 与 High 直接相减 0.275° 与配对差 +0.286° 口径不同。
- 第 2.3 节补充：医生组角度均值为算术平均的正式口径及跨 0/180 边界风险说明。

核对：修订后原报告 Po 行不再出现“MAE 差值与配对差矛盾”。主结论（未超过高年资医生）不变。
