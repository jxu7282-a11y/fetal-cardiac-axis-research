# HET-Merged + M3 + Multi-scale Skeleton 联合评价及参数审计 V1

**日期：** 2026-12-11  
**性质：** 对既有 HET-Merged 预测 Mask 的只读离线重评与参数审计。未训练、未推理、未修改 GT、Fold、预测、checkpoint 或历史结果。  
**主终点：** External 853 例 Full Angle MAE；AI − High 的配对 95% CI 上界 `<0` 才称为“有统计证据超越高年资医生”。

---

## 1. 结论先行

1. **没有超过高年资医生。** HET + M3 + Multi-scale（D）External 853 的 Full MAE 为 **3.173°**，High 为 **2.898°**；共同 852 例的配对 ΔMAE = **+0.286° [95% CI +0.057, +0.531]**。Multicenter 为 **+0.317 [+0.017, +0.645]**，Prospective 为 **+0.253 [−0.083, +0.628]**。三个队列的 CI 都没有证明超越 High。
2. **主要差距仍是 Reference。** D 组 External Card MAE **2.476°**，Reference **2.634°**；多中心 Reference 2.737°，前瞻 2.523°。M3 把外部 Reference MAE 从 2.904° 降到 2.634°（Δ **−0.269 [−0.545, −0.051]**），但高年资医生的总误差 2.898° 仍更低。
3. **M3 的贡献远大于 Multi-scale。** External Full：A 3.335° → C 3.204°（**−0.131**），C → D 3.173°（**−0.012**，CI 跨 0）。M3 主要修的是多中心 Reference 尾部；Multi-scale 只小幅改 Card，且没有稳定传导到 Full。
4. **联合没有协同增益。** D−C 的 Full Δ 为 −0.012 [−0.044,+0.020]；M3 与 Multi-scale 的收益近似独立相加，不存在“联合后额外放大”的证据。
5. **极端 Reference 失败显著减少，但并非消失。** Multicenter Reference >20° 从 A 的 **5/442** 降到 C/D 的 **0/442**；>10° 从 **7/442** 降到 **2/442**。Prospective 新增 1 例 M3 相关 Reference >10°（`case_Prospective_Ne_01|Ne|prospective`，1.34°→11.94°）。
6. **参数依据不足以支持“解剖学最优”主张。** 六尺度、18.78 px、2 px、50%、≥3 尺度和 20% 裁剪均为历史探索/经验设定；其中 18.78 px 还是 Fold 0 上从 3 档半径挑出的候选。当前只做了外部描述性敏感性检查，不能据此重新选参。

---

## 2. 数据、算法与统计口径

### 2.1 输入与完整性

- 主评价：External 853（Multicenter 442 + Prospective 411）。
- 辅助：Internal 621 的 held-out OOF；按 UID 所属 Fold 取 validation prediction，未使用 ensemble。Internal 无医生数据，不作医生比较。
- HET-Merged 预测：内部 `local/het_psm_merged/early_finetune/results_nnunet/.../fold_{0..4}/validation`；外部 `local/evaluation_merged/het_merged/external_pred_ensemble`。
- A 组逐例复算与历史 `skeleton_mid_reevaluation/case_level.csv` 的 Card / Reference / Full 最大差约 **1.4×10⁻¹⁴**；Fold 与医生字段逐例一致。
- A/C 的 Full 有效为 1473/1474；B/D 为 1470/1474。无静默删除，所有比例均以对应有效分母报告。HET 内部唯一 Reference 无效病例仍为 `case_76f17a4a28|Ne|retrospective`。

### 2.2 四组定义

| 组 | ID1/ID6 | Card Axis |
|---|---|---|
| A | 原始预测 | Fixed Skeleton-mid |
| B | 原始预测 | Multi-scale Skeleton |
| C | M3（H2 锚点 + 冻结评分） | Fixed Skeleton-mid |
| D（主候选） | M3 | Multi-scale Skeleton |

M3 严格复用 `scripts/50_cardiac_anchor_component_selection.py`：预测 ID4/ID5 最大 8 连通域的并集为 H2 锚点；训练折 GT 估计 `(d/R, ρ)` 均值/标准差；ID1、ID6 各自最小化标准化平方距离。External 只用 621 例训练 GT 建先验，不使用外部 GT。Multi-scale 严格复用 `scripts/37_card_axis_multiscale_persistence.py` 的六尺度、2 px/50% 双向匹配、≥3 尺度轨迹和等权轴向平均。

**关键实现要求：** 先应用 M3，再在 M3 后的 ID6/ID4/ID5 Mask 上重新计算 Fixed 和 Multi-scale Card；不能复制历史 Card。本轮的联合评价脚本为 `scripts/51_het_m3_multiscale_joint_eval.py`，A/B 与历史逐例一致，C/D 为真正重算。

### 2.3 医生比较

医生只覆盖 External 853。High=D07–D09，Medium=D01–D03，Low=D04–D06。每例先取同组三位医生 Full Angle 的算术平均，再对正式 `manual_full_angle` 求绝对误差，最后对病例求 MAE；不是“三位医生各自 MAE 再平均”。该算术平均是本项目正式口径；理论上当个别病例的医生线跨越 0°/180° 边界时算术平均不再正确，应改用轴向平均，但 External 853 例复核未发现此类异常个案（组 MAE 差异 <0.03°）。Bootstrap 10,000 次、seed=42，AI 与医生严格同 UID；ΔMAE = AI − 医生，负值表示 AI 更好。**分母口径：** 描述性 MAE 使用各来源自身全有效病例；配对 ΔMAE/95% CI 只使用 AI 与医生共同有效的同 UID 病例，两者不可混用。

---

## 3. 四组统一结果

### 3.1 External 853（主终点）

| 组 | Card n / MAE | Ref n / MAE | Full n / MAE | Full MedAE | Full P95 | Full >10° | Full >20° |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 853 / 2.532 | 853 / 2.904 | 853 / 3.335 | 2.709 | 7.384 | 1.41% | 0.59% |
| B | 852 / 2.476 | 853 / 2.904 | 852 / 3.304 | 2.776 | 7.443 | 1.06% | 0.59% |
| C | 853 / 2.532 | 853 / 2.634 | 853 / 3.204 | 2.704 | 7.342 | 1.17% | 0.23% |
| **D** | **852 / 2.476** | **853 / 2.634** | **852 / 3.173** | **2.766** | **7.311** | **0.82%** | **0.23%** |

同 UID 配对：

- M3（C−A）：Full **−0.131 [−0.309,+0.004]**；Reference **−0.269 [−0.545,−0.051]**；Card 不变。
- Multi-scale（D−C）：Full **−0.012 [−0.044,+0.020]**；Card 仅约 −0.056°，无显著传导。
- 联合（D−A）：Full **−0.144 [−0.321,−0.007]**，但主要是 M3。
- D−B：−0.131 [−0.309,+0.001]，CI 上界贴近 0。

### 3.2 分队列、分 Ne/Po

**Multicenter 442（Ne 434 / Po 8）**

| 组 | Ne Full MAE | Ne >10° | Po Full MAE | Po n | Po >10° | All Full MAE |
|---|---:|---:|---:|---:|---:|---:|
| A | 3.509 | 2.07% | 6.002 | 8 | 25.00% | 3.555 |
| B | 3.500 | 1.61% | 4.295 | 7 | 14.29% | 3.512 |
| C | 3.221 | 1.38% | 6.002 | 8 | 25.00% | 3.271 |
| **D** | **3.212** | **0.92%** | **4.295** | **7** | **14.29%** | **3.229** |

Multicenter Po 仅 7–8 例，且 Multi-scale 无输出的 1 例正好是 Po；两组不是完全相同病例集合，不能把 6.002→4.295 解释为稳定改善。

**Prospective 411（Ne 400 / Po 11）**

| 组 | Ne Full MAE | Ne >10° | Po Full MAE | Po n | Po >10° | All Full MAE |
|---|---:|---:|---:|---:|---:|---:|
| A | 2.971 | 0.00% | 7.724 | 11 | 9.09% | 3.098 |
| B | 2.950 | 0.00% | 7.842 | 11 | 9.09% | 3.081 |
| C | 3.004 | 0.25% | 7.724 | 11 | 9.09% | 3.131 |
| **D** | **2.983** | **0.25%** | **7.842** | **11** | **9.09%** | **3.113** |

Prospective 的 M3 使 Ne 略差（+0.033），来自 1 例新的 Reference 失败；Po 的 7.7–7.8° 由 `case_Prospective_Po_01` 等 Card 极端病例驱动。Po 只能作探索性描述。

### 3.3 Internal 621 OOF（辅助）

| 组 | Card MAE | Ref MAE | Full MAE | Full >10° | Full >20° |
|---|---:|---:|---:|---:|---:|
| A | 2.652 | 2.468 | 3.085 | 2.90% | 0.97% |
| B | 2.478 | 2.468 | 2.901 | 2.10% | 0.65% |
| C | 2.652 | 2.467 | 3.101 | 3.06% | 0.97% |
| **D** | **2.478** | **2.467** | **2.917** | **2.27%** | **0.65%** |

内部 M3 的 Full 略差（C−A +0.016），2 个改变病例均恶化；Multi-scale 在内部有 −0.106° 的 Card 增益。内部无医生数据，不能外推为临床优势。

---

## 4. 与高、中、低年资医生比较

### 4.1 External 总体

| 来源 | Full n | Full MAE | MedAE | P95 | >10° | >20° |
|---|---:|---:|---:|---:|---:|---:|
| High | 853 | 2.898 | 2.636 | 6.609 | 0.94% | 0.00% |
| Medium | 853 | 4.121 | 3.352 | 10.531 | 6.10% | 0.23% |
| Low | 853 | 6.247 | 5.361 | 15.112 | 20.52% | 0.94% |
| A | 853 | 3.335 | 2.709 | 7.384 | 1.41% | 0.59% |
| B | 852 | 3.304 | 2.776 | 7.443 | 1.06% | 0.59% |
| C | 853 | 3.204 | 2.704 | 7.342 | 1.17% | 0.23% |
| **D** | **852** | **3.173** | **2.766** | **7.311** | **0.82%** | **0.23%** |

**ΔMAE（95% CI；各组与医生同 UID 配对，n 见下表）：**

> 说明：上表为各来源**自身全有效分母**的描述性 MAE（High/Medium/Low 各 853，A/C 853，B/D 852），因此 D 的 3.173° 与 High 的 2.898° 直接相减为 0.275°；下表配对差值用共同 UID（n=852），为 +0.286°，二者口径不同但结论一致。

| 组 | n（vs High） | vs High | vs Medium | vs Low |
|---|---:|---:|---:|
| A | 853 | +0.437 [+0.159,+0.735] | −0.786 [−1.115,−0.437] | −2.912 [−3.304,−2.523] |
| B | 852 | +0.417 [+0.144,+0.714] | −0.795 [−1.116,−0.455] | −2.943 [−3.323,−2.549] |
| C | 853 | +0.305 [+0.073,+0.552] | −0.917 [−1.210,−0.619] | −3.044 [−3.401,−2.697] |
| **D** | **852** | **+0.286 [+0.057,+0.531]** | **−0.926 [−1.207,−0.632]** | **−3.073 [−3.421,−2.719]** |

D 显著优于 Medium/Low，但仍显著差于 High。不能把“优于中/低年资”写成“达到高年资水平”。

### 4.2 分数据集、分 Ne/Po（D 组）

| 队列 | 类 | n（共同 UID） | D Full MAE | High | Medium | Low | D−High [95% CI] |
|---|---|---:|---:|---:|---:|---:|---:|
| External | Ne | 834 | 3.102 | 2.826 | 4.094 | 6.237 | **+0.276 [+0.074,+0.491]** |
| External | Po | 18 | 6.463 | 5.722 | 4.335 | 6.688 | +0.741 [−3.510,+6.918] |
| Multicenter | Ne | 434 | 3.212 | 2.898 | 4.243 | 6.260 | **+0.314 [+0.014,+0.628]** |
| Multicenter | Po | 7 | 4.295 | 3.830 | 4.789 | 6.422 | +0.464 [−3.661,+5.068] |
| Prospective | Ne | 400 | 2.983 | 2.748 | 3.932 | 6.212 | +0.235 [−0.048,+0.520] |
| Prospective | Po | 11 | 7.842 | 6.925 | 4.045 | 6.858 | +0.917 [−4.956,+10.468] |

> 本表 D、High、Medium、Low 与 D−High 均基于**同一共同 UID 集**（D Full 有效且医生有效的病例）。Po 行与全组描述性 MAE 的区别：External Po 全 19 例 High=6.072°/Medium=5.315°，而共同 18 例为 High=5.722°/Medium=4.335°；Multicenter Po 全 8 例 High=4.898°/Medium=7.061°，而共同 7 例为 High=3.830°/Medium=4.789°。两组分母不同，不可与全组描述 MAE 直接相减。

- **Ne 上方向稳定：D 仍落后 High，Multicenter 的 CI 排除 0。** Prospective Ne 的 CI 跨 0，只能说不存在可证明的差距，不能称超越。
- **Po 上没有稳定结论。** 共同 UID 下 External Po 的 D 点估计比 High 差 +0.74°，但 CI 宽达约 10°；Multicenter Po 仅 7 例、Prospective Po 11 例。且在 External Po 共同 18 例中，Medium 的 MAE（4.335）低于 High（5.722），医生组内排序本身不稳定。不得用 Po 的小样本“显著”结果替代主终点。
- **Multicenter Ne 是主障碍。** D 的 3.212° 与 High 2.898° 差 +0.314°，CI 上界 +0.628；这与 Reference 尾部病例集中在 Multicenter 一致。

---

## 5. 极端失败与病例审计

### 5.1 历史 5 个严重 Reference 病例

| UID | A Ref | C/D Ref | A Full | C Full | D Full |
|---|---:|---:|---:|---:|---:|
| `case_9e9b82732f|Ne|multicenter` | 45.51 | 1.81 | 49.79 | 6.17 | 5.73 |
| `case_f4e282445f|Ne|multicenter` | 62.58 | 0.34 | 0.81 | 1.67 | 1.56 |
| `case_3fbee8f425|Ne|multicenter` | 39.13 | 4.49 | 33.97 | 0.67 | 0.98 |
| `case_bda51e42d7|Ne|multicenter` | 40.16 | 3.82 | 40.85 | 4.51 | 4.64 |
| `case_140455af21|Ne|multicenter` | 58.70 | 2.33 | 5.25 | 0.98 | 0.85 |

这 5 例的 Reference 均被 M3 明显纠正，Full 除 `case_f4e282445f` 外也显著下降。`case_f4e282445f` 原本 Full 因两轴偶然抵消而只有 0.81°，M3 修正 Reference 后 Full 反而升到 1.67°；这是“单轴严重错误被 Full 掩盖、修轴后 Full 暴露真实误差”的典型例子，不能按 Full 单一数字判断修复失败。

### 5.2 M3 新引入或改变的其他病例

M3 在 1474 例中改变 9 例：Multicenter 6、Prospective 1、Internal 2。无 ID6 置零；有 1 例 ID1 置零（`case_76f17a4a28` 原本已 Reference 无效，M3 保持无效，不是新增失败）。

- **新 Reference 失败：** `case_Prospective_Ne_01|Ne|prospective`，A Ref 1.34°、C/D Ref **11.94°**；Full 2.63°→**15.91°**。这是本轮最明确的 M3 新伤害病例，说明 ID1 选岛在前瞻并非零风险。
- **内部 2 例均恶化：** `case_f4178f1e69` Full 9.16→12.92；`case_1df96fda3e` Full 1.38→7.43。内部 M3 没有净收益。
- **改进病例：** 除上述 5 例外，`case_fb089297ad` Reference 7.83→0.76，Full 9.84→1.26。M3 的主要收益仍是“背景大岛替代真实胸腔/胸椎”的少数病例。

### 5.3 Multi-scale 的额外改变

D−C 没有减少任何新的 >20° 病例；在 Multicenter，D 的 Full >20° 与 C 同为 1 例；Prospective 同为 1 例。Multi-scale 主要把 Card 尾部从 1 例 >20° 维持不变，未修复主失败。E0 历史最大 58.3° 的 Card 极端病例不属于 HET；HET 自身的最大 Card 误差仍约 50.6°，出现在 Prospective 的 `case_Prospective_Po_01`，M3/Multi-scale 均未改善。

### 5.4 两轴抵消

`case_f4e282445f` 是明确的“Reference 严重错误、Full 正常”病例。Multicenter 的 Full >10° 从 A 的 11 例降到 C/D 的 8/5 例，但仍有 5 例 Full >10°；其中 `case_371ea3fff6` 的 Full 约 38.8° 主要由 Card 造成（C Ref 仅 4.90°），说明 M3 修 Reference 后，Card 尾部仍然是独立失败源。

---

## 6. Multi-scale 参数清单与依据

### 6.1 参数表

| 参数 | 数值 | 代码位置 | 固定/自适应 | 依据与分类 |
|---|---:|---|---|---|
| 六尺度半径 | 4.695, 9.39, 14.085, 18.78, 23.475, 28.17 px | `scripts/37...:44` | 固定 | 1×/2×/3× 基础尺度及半尺度扩展；18.78 为 Fold 0 探索候选。**C（经验/探索）**，像素单位 |
| 基准尺度 | index 3 = 18.78 px | `scripts/37...:45` | 固定 | 历史 Skeleton-mid 主尺度；**C** |
| 相邻尺度匹配距离 | 2.0 px | `scripts/37...:46` | 固定 | 经验容差，无解剖推导；**C**，尺度敏感 |
| 双向覆盖比例 | ≥0.50 | `scripts/37...:47` | 固定 | 算法定义匹配判据，0.50 为经验平衡点；**A/C** |
| 最少持续尺度 | 3 | `scripts/37...:48` | 固定 | 保证“跨尺度持续”的最小定义；**A/C** |
| 走廊定义 | ID6 ∩ D4≤r ∩ D5≤r | `analyze_corridor.py:44/208` | 固定结构 + 半径参数 | 几何定义；**B（有限几何依据）** |
| 5 轮毛刺修剪 | 5 rounds | `analyze_corridor.py:47` | 固定 | 经验性 3×3 端点删除；**C** |
| 最大 8 连通域 | connectivity=8 | `analyze_corridor.py:219` | 固定 | 标准离散连通性；**A** |
| 两次 BFS 最长路径 | 2 次 | `analyze_corridor.py:169` | 固定 | 树直径算法；**A** |
| 首尾裁剪 | 各 20% | `analyze_corridor.py:48` | 固定 | 排除端点毛刺，比例经验设定；**C**，尺度敏感 |
| TLS 中段拟合 | 剩余点 SVD 主轴 | `analyze_corridor.py:115` | 数据自适应 | 最小二乘几何定义；**A/D** |
| 尺度方向聚合 | 等权轴向平均 | `scripts/37...:253` | 固定 | 避免按误差加权；**A**，但等权本身是选择 |
| 最小区域/路径点数 | area≥9、keep≥3 | `scripts/37...:70/90` | 固定 | 数值稳定性下限；**A** |
| 轨迹选择 | 最长；并列看中心重合；再取低起点 | `scripts/37...:142` | 固定 | 确定性规则；**A** |

### 6.2 关键判断

- **18.78 px 不是解剖学常数。** Phase 10 的 9.39 px 来自 GT 上 ID4–ID5 最近像素间距中位数，18.78 是其 2×，且在 Fold 0 上作为三档候选之一被选中；这属于数据驱动探索，不是“室间隔宽度”。
- **2 px 与 50% 没有解剖学依据。** 它们是路径点集匹配的工程容差/覆盖率阈值，直接以像素为单位，未按心脏尺寸或图像分辨率归一化。
- **20% 裁剪比例对结果最敏感。** 外部敏感性：15%→Full 3.189°，20%→3.304°，25%→3.390°（B 组、同队列描述性）；裁剪越短，Full 越低。但这是外部事后观察，不能据此把 15% 选为新主参数。
- **2 px 与 ≥3 尺度影响较小。** 1.5/2.5 px、2/4 尺度的 Full MAE 变化约 0.01–0.07°，覆盖率为 99.4–99.9%；不能据此宣称参数“稳定”，只能说明当前外部队列对这两个扰动不敏感。
- **像素参数应做解剖归一化审计。** 六尺度与 2 px 都随图像分辨率/心脏尺寸变化；当前没有按 `R=sqrt(area/π)` 或心间距归一化。下一轮最值得先做的是把 20% 裁剪改为按路径绝对长度/心间距归一化的比例，并做训练折内验证。

---

## 7. 文献对照

**直接相关（方法/参数设置可核对）：**

1. Wyburd M.K., et al. *Anatomically plausible segmentations: Explicitly preserving topology through prior deformations.* Medical Image Analysis, 2024. DOI: `10.1016/j.media.2024.103222`. 关注拓扑保持与形变先验；其方法不是多尺度骨架测量，不能为我们 2 px/50% 阈值提供直接参数依据。
2. Bouix S., Siddiqi K., Tannenbaum A. *Flux driven automatic centerline extraction.* Medical Image Analysis, 2005. DOI: `10.1016/j.media.2004.06.026`. 基于通量/中心线的医学图像骨架提取；强调中心线稳定性，但未给出与本项目相同的六尺度路径匹配参数。
3. Fontana M., Cappetti N. *A novel procedure for medial axis reconstruction of vessels from Medical Imaging segmentation.* Heliyon, 2024. DOI: `10.1016/j.heliyon.2024.e31769`. 医学分割的中轴重建；讨论中轴对分割边界扰动的敏感性，支持“骨架需做稳定性检查”，但不直接验证我们的 18.78 px。
4. Shen W., et al. *DeepSkeleton: Learning Multi-Task Scale-Associated Deep Side Outputs for Object Skeleton Extraction in Natural Images.* IEEE Transactions on Image Processing, 2017. DOI: `10.1109/TIP.2017.2735182`. 多尺度侧输出用于自然图像骨架；尺度是学习/网络结构的一部分，不是固定像素半径的医学测量参数。

**间接参考（只支持方法方向，不支持参数合法性）：**

5. Lee T.C., Kashyap R.L., Chu C.N. *Building Skeleton Models via 3-D Medial Surface/Axis Thinning Algorithms.* CVGIP: Graphical Models and Image Processing, 1994. DOI: `10.1006/cgip.1994.1042`. 经典三维骨架/中轴细化；说明骨架对边界噪声和连通性敏感，但没有给出本项目的裁剪/匹配阈值。
6. Ogniewicz R.L., Kübler O. *Hierarchic Voronoi Skeletons.* Pattern Recognition, 1995. DOI: `10.1016/0031-3203(94)00105-X`. 多尺度/层级 Voronoi 骨架；提供“骨架分支显著性”的理论背景，不等于我们的六尺度路径持久性。
7. Frangi A.F., Niessen W.J., Vincken K.L., Viergever M.A. *Multiscale vessel enhancement filtering.* MICCAI, 1998. DOI: `10.1007/BFb0056195`. 医学图像多尺度滤波的经典工作；尺度按结构宽度扫描，但没有证明固定像素尺度可跨数据集迁移。

**文献结论：** 多尺度/中轴稳定性在医学图像中有明确研究基础，但没有一篇直接证明本项目 `4.695–28.17 px`、`2 px`、`50%`、`≥3`、`20%` 是解剖学或统计最优。当前参数只能标为“历史冻结的工程设定”，不能标为“有文献依据的临床参数”。本轮网络受限，无法读取出版商全文；上述判断基于 DOI/题名/方法主题与项目历史记录，不把摘要级信息冒充全文方法核对。

---

## 8. 最终回答

1. **是否超过高年资医生？** 否。D 组 External Full MAE 3.173°，High 2.898°；Δ +0.286 [+0.057,+0.531]，CI 上界 >0。Multicenter、Prospective 均未证明超越。
2. **差距来自 Card 还是 Reference？** 外部平均 Reference 更大（2.634° vs Card 2.476°），且多中心 Reference 2.737° 是主障碍；但 Card 仍有 50.6° 的极端病例。不能把差距全部归为 Reference。
3. **M3 与 Multi-scale 各贡献多少？** M3 对 External Full 约 −0.131°，对 Reference −0.269°；Multi-scale 在 M3 上再降 Full 约 −0.012°，CI 跨 0。M3 是主要贡献，Multi-scale 是边缘增量。
4. **是否有协同？** 没有可证明的协同；D−C 的 CI 跨 0，收益近似相加而非放大。
5. **极端失败是否减少？** Multicenter Reference >20° 5→0、>10° 7→2，明显减少；Prospective 新增 1 例 >10°，Internal 2 例恶化。整体是“尾部改善 + 新个案伤害”，不是全面修复。
6. **哪些参数是人为经验设定？** 六尺度、18.78 px、2 px、50%、≥3 尺度、5 轮修剪、20% 裁剪、等权聚合均含经验选择；其中 18.78 px 有 Fold 0 探索来源，2 px/50%/20% 没有解剖学推导。
7. **其他论文是否有类似做法？** 有多尺度/中轴稳定性研究，但没有与本项目相同的固定像素参数组合；不能拿其他论文的固定参数为我们的参数背书。
8. **参数依据是否足够？** 不足。当前只有历史冻结和外部描述性敏感性，缺少训练折内的预注册参数选择与跨分辨率验证。
9. **是否应改为解剖归一化？** 应该优先审计。至少把 2 px 匹配容差和 20% 裁剪改为按心脏等效半径/心间距归一化；18.78 px 也应改为相对尺度而非绝对像素。
10. **下一轮最值得改什么？** 优先做 **Reference 的 ID1/ID6 选择安全门**（尤其前瞻新失败），其次做 **20% 裁剪比例的解剖归一化**；不建议继续在 Multi-scale 的 0.01° 量级上搜索参数。若只能选一个轴，先修 Reference 的多中心尾部；若要跨队列稳健，Card 极端病例仍需独立研究。

---

## 9. 交付与限制

- 本报告：`reports/het_m3_multiscale_vs_high_senior_v1.md`
- 联合评价脚本：`scripts/51_het_m3_multiscale_joint_eval.py`
- 逐例中间结果仅在 `/tmp/het_m3_ms_full/case_level.csv`，未写入项目；临时统计脚本在 `/tmp`，完成后删除。
- 未新增 CSV/JSON/PNG/Notebook/重复报告；未修改历史 GT、Fold、预测、checkpoint 或医生分组。
- Internal 621 无医生数据，不能做内部医生对照；Po 仅 19 例（Multicenter 8、Prospective 11），所有 Po 结论均为探索性。
- Multi-scale 有 3 例无输出（Multicenter 1、Internal 2），所有分母均已标注；不能把 852 例的 MAE 直接与 853 例医生比较。
- 医生 2.898° 的正式口径是“每例三位医生角度均值后再求 MAE”，不是三位医生各自 MAE 的平均。
