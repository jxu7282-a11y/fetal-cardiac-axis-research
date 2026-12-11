# R1-4：Selective Anatomical Supervision 统一评价

**日期：** 2026-12-06  
**范围：** 早孕 Reference Axis 主要终点；B/C 中孕监督范围与 A（E3 Full10 Encoder-only）的统一推理、分割稳定性、端点替换和 Full Angle 次要评价。  
**结论先行：** **B 与 C 均未在正式 Reference Axis 终点上获得稳定收益。** B 不优于 A，C 不优于 B 或 A。C 在外部队列有小的 Full Angle 次要信号，并消除了内部一个 ID1 完全丢失病例，但不足以证明“中孕心脏上下文”具有稳定迁移价值。按本轮预设科学结论类别，判为 **两者均无稳定收益**。

---

## 1. 数据、GT 与冻结口径

### 1.1 样本

| 队列 | 用途 | N | Ne | Po |
|---|---|---:|---:|---:|
| Retrospective | 五折 OOF 开发评价 | 621 | 571 | 50 |
| Multicenter | 外部独立测试 | 442 | 434 | 8 |
| Prospective | 前瞻独立测试 | 411 | 400 | 11 |

- 病例 UID、原始 Fold、Manifest 与 GT 均沿用 `local/phase0/` 的冻结版本，没有重生成、补值或删除病例。
- 外部与前瞻仅用于固定模型评价，没有参与超参数、标签映射、checkpoint 或方法选择。
- Po 在 Multicenter 仅 8 例、Prospective 仅 11 例；本报告不作 Po 亚组统计结论。

### 1.2 正式 GT 与几何

- Reference GT：`manual_ref_axis`。
- Full Angle GT：`manual_full_angle`。
- 早孕 Reference Axis：ID6 胸腔最大连通域质心 → ID1 胸椎最大连通域质心。
- 几何实现：`src/cardiac_axis/masks.py:reference_axis_from_mask()` 及项目现有 180° 周期方向误差；未修改角度定义。
- 没有用医生两条原始线重新构造 Card/Reference 单轴 GT；没有把 Full Angle 解释成 Card 或 Reference 单轴性能。

### 1.3 三种方法

| 方法 | 中孕监督 | 早孕迁移 | 说明 |
|---|---|---|---|
| A | E1 原始全 10 类 | E3 Full10 encoder-only | 历史正式基线 |
| B | Dataset504：胸椎 + 胸腔，3 类 | R1 encoder-only | 其他已知结构并入背景 |
| C | Dataset505：胸椎 + 胸腔 + 心脏上下文，9 类 | R1 encoder-only | 保留其他已知解剖类别 |

重要限制：B/C 中孕胸腔类别均把原始 **ID6 与 ID8 合并**。因此本研究中的“胸腔监督”是 **ID6+ID8 的操作性合并**，不能解释为对原始 ID6 的单独监督。

B/C 均完成中孕 300 epochs 和早孕原始 Fold 0–4 的 300 epochs；每折 `checkpoint_best.pth` 与 `checkpoint_final.pth` 均存在且训练退出码为 0。本轮没有训练或修改 checkpoint。

---

## 2. 推理协议与公平性

E3 的实际协议经日志、验证 Mask 和正式评价结果核对后，按评价范围固定如下：

| 范围 | A（E3） | B/C（R1） | 规则 |
|---|---|---|---|
| Retrospective OOF | 各 Fold 的 epoch-300 网络验证输出 | 各 Fold 的 epoch-300 网络验证输出 | 每个病例只由未训练它的 Fold 预测 |
| Multicenter / Prospective | E3 已有五折 `checkpoint_best.pth` ensemble | 新生成五折 `checkpoint_best.pth` ensemble | 不使用 TTA；nnU-Net 默认导出/后处理 |

这不是把 best 与 final 混用：**Retrospective 使用训练结束时的 epoch-300 网络验证 Mask；外部/前瞻使用五折 best-checkpoint ensemble。** A/B/C 在各自范围内采用同一规则，与 E3 正式评价一致。

核验结果：

- A 的内部 Reference MAE 复算为 `2.4037799°`，Full Angle MAE 为 `3.6472075°`，与 E3 正式结果一致。
- B/C 外部推理各生成 853 个 Mask；日志与状态分别为 `predict_B_external.log`、`predict_C_external.log`、`inference_status.json`。
- B/C 训练中产生的非协议 retrospective best-checkpoint 输出没有进入本评价，隔离在 `evaluation/B|C/redundant_oof_best_partial_20261206/`。

---

## 3. Reference Axis 主要结果

指标均在共同有效病例上计算；无效预测保留并单独报告，不填补角度。方向误差按 180° 周期。

### 3.1 总体指标

| 队列 | 方法 | N | 有效 N | Ref MAE | MedAE | P95 | Acc@5° | Acc@7° | Invalid |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Retrospective | A | 621 | 620 | 2.4038 | 1.9000 | 5.6996 | 0.9113 | 0.9790 | 1 |
| Retrospective | B | 621 | 620 | 2.5066 | 1.8763 | 5.7458 | 0.9065 | 0.9823 | 1 |
| Retrospective | C | 621 | 621 | 2.5785 | 1.8893 | 5.7810 | 0.8969 | 0.9742 | 0 |
| Multicenter | A | 442 | 442 | 3.3115 | 2.5416 | 6.9080 | 0.8552 | 0.9525 | 0 |
| Multicenter | B | 442 | 442 | 3.2365 | 2.4114 | 6.7134 | 0.8597 | 0.9593 | 0 |
| Multicenter | C | 442 | 442 | 3.2526 | 2.4413 | 6.8097 | 0.8620 | 0.9548 | 0 |
| Prospective | A | 411 | 411 | 2.5040 | 2.2297 | 5.5090 | 0.9051 | 0.9830 | 0 |
| Prospective | B | 411 | 411 | 2.5319 | 2.2551 | 5.6796 | 0.9075 | 0.9805 | 0 |
| Prospective | C | 411 | 411 | 2.5313 | 2.3031 | 5.5315 | 0.9100 | 0.9854 | 0 |

单位：度。Acc@5°/Acc@7° 的分母为该方法有效 Reference 病例数。

### 3.2 无效 Reference

- Retrospective：A 与 B 各有 1 例 `missing_pred_id1`，同一 UID 为 `case_76f17a4a28|Ne|retrospective`；C 在该病例重新预测出 ID1，Reference 无效数降为 0。
- Retrospective：三组均没有 `missing_pred_id6` 或未定义的 Reference 轴。
- Multicenter 与 Prospective：A/B/C 均无 Reference 无效病例。
- 该 1 例是真实的 ID1 完全丢失，不是角度计算或病例关联错误。

### 3.3 配对比较

差值定义为 **新方法 − 对照方法**；负值表示误差更低。Bootstrap 为病例级配对、10,000 次、百分位 95% CI、seed 42。下表为三个主要 Reference 比较；`p_holm` 在每个队列内对这三个比较作 Holm 校正。

| 队列 | 比较 | 配对 N | Δ MAE | 95% CI | p | p_Holm |
|---|---|---:|---:|---:|---:|---:|
| Retrospective | B − A | 620 | +0.1028 | [−0.0193, +0.2871] | 0.1400 | 0.4200 |
| Retrospective | C − B | 620 | −0.0617 | [−0.2605, +0.0556] | 0.5760 | 0.5760 |
| Retrospective | C − A | 620 | +0.0411 | [−0.0234, +0.1120] | 0.2196 | 0.4392 |
| Multicenter | B − A | 442 | −0.0749 | [−0.2737, +0.0589] | 0.3944 | 1.0000 |
| Multicenter | C − B | 442 | +0.0160 | [−0.0588, +0.0925] | 0.6868 | 1.0000 |
| Multicenter | C − A | 442 | −0.0589 | [−0.2574, +0.0759] | 0.5678 | 1.0000 |
| Prospective | B − A | 411 | +0.0279 | [−0.0199, +0.0748] | 0.2504 | 0.5008 |
| Prospective | C − B | 411 | −0.0005 | [−0.0471, +0.0459] | 0.9862 | 0.9862 |
| Prospective | C − A | 411 | +0.0273 | [−0.0111, +0.0662] | 0.1630 | 0.4890 |

**九个主要 Reference 比较的 95% CI 全部跨 0，Holm 校正后均不显著。** 方向也不稳定：例如 B−A 在内部为正、Multicenter 为负、Prospective 为正；C−B 在内部为负、Multicenter 为正、Prospective 接近 0。

无泄漏和失败率说明：Retrospective 的 B−A 与 C−B 共同有效 N 为 620，是因为 A/B 共享同一 ID1 丢失病例；C 虽有 621 个有效 Reference，配对时不能把该病例算作三组共同有效。失败率应按上面的 Invalid 列单独解读，而不是通过删除失败病例比较 MAE。

---

## 4. 端点替换诊断

四种构造均在同一个队列内计算，单位为度。`GT6+GT1` 是正式 Mask 几何相对 `manual_ref_axis` 的残差，不是模型性能；它给出 Reference GT 的“几何地板/偏移”，不能当作应该被模型消除的误差。

| 队列 | 方法 | Pred ID6 + Pred ID1 | Pred ID6 + GT ID1 | GT ID6 + Pred ID1 | GT ID6 + GT ID1 |
|---|---|---:|---:|---:|---:|
| Retrospective | A | 2.4038 (N=620) | 2.5447 (621) | 2.5947 (620) | 2.5018 (621) |
| Retrospective | B | 2.5066 (620) | 2.4946 (621) | 2.5546 (620) | 2.5018 (621) |
| Retrospective | C | 2.5785 (621) | 2.5218 (621) | 2.6849 (621) | 2.5018 (621) |
| Multicenter | A | 3.3115 (442) | 3.2469 (442) | 2.7945 (442) | 2.7741 (442) |
| Multicenter | B | 3.2365 (442) | 3.1434 (442) | 2.8100 (442) | 2.7741 (442) |
| Multicenter | C | 3.2526 (442) | 3.1356 (442) | 2.8268 (442) | 2.7741 (442) |
| Prospective | A | 2.5040 (411) | 2.5792 (411) | 2.6099 (411) | 2.7928 (411) |
| Prospective | B | 2.5319 (411) | 2.5831 (411) | 2.6203 (411) | 2.7928 (411) |
| Prospective | C | 2.5313 (411) | 2.5893 (411) | 2.6296 (411) | 2.7928 (411) |

解读时必须注意：**两个端点的误差贡献不能相加，且单个替换的 MAE 不构成因果分解。**

- **Retrospective：没有单一端点稳定主导。** A/B/C 的完整预测甚至低于 `GT6+GT1` 的 2.5018°，说明预测端点的误差与 GT 几何偏移之间存在部分抵消。C 中保留 Pred ID6、替换为 GT ID1 后由 2.5785° 降到 2.5218°，而保留 Pred ID1、替换为 GT ID6 后升到 2.6849°；这提示 C 的 ID1 端点/质心是更值得关注的一端，但不能解释为 ID6 没有误差。
- **Multicenter：胸腔 ID6 是更明显的模型侧端点来源。** 把 Pred ID6 替换为 GT ID6（保留 Pred ID1）使误差下降约 0.43–0.52°；把 Pred ID1 替换为 GT ID1 只下降约 0.06–0.12°，且结果仍明显高于 2.7741° 的 GT 几何地板。也就是说，外部队列中 Pred ID6 的质心/边界偏移比 Pred ID1 更限制 Reference，但 GT 几何本身仍有约 2.77° 的残差。
- **Prospective：没有可归因的端点主导方向。** 两种 GT 替换都没有优于完整预测，`GT6+GT1` 的 2.7928° 反而高于完整预测的约 2.50–2.53°。这再次表明正式 `manual_ref_axis` 与 Mask 几何端点之间有独立残差；不能用“谁替换 GT 更好”把前瞻误差简单归到胸椎或胸腔。

因此，对“胸椎还是胸腔是主要误差来源”的回答是**队列依赖**：外部队列中胸腔 ID6 是更明显的模型端点限制；内部和前瞻没有稳定的单端点归因，且 GT 几何偏移是必须保留的解释边界。

---

## 5. 分割与几何稳定性

### 5.1 Dice / HD95 / 质心偏移

HD95 与质心偏移单位为原始 Mask 像素；不是物理毫米。

| 队列 | 方法 | ID1 Dice | ID1 HD95 | ID1 质心偏移 | ID6 Dice | ID6 HD95 | ID6 质心偏移 |
|---|---|---:|---:|---:|---:|---:|---:|
| Retrospective | A | 0.9145 | 11.19 | 5.52 | 0.9631 | 8.07 | 3.75 |
| Retrospective | B | 0.9143 | 11.69 | 5.89 | 0.9628 | 8.05 | 3.80 |
| Retrospective | C | 0.9152 | 11.66 | 5.60 | 0.9631 | 8.04 | 3.79 |
| Multicenter | A | 0.8996 | 38.44 | 8.60 | 0.9502 | 26.95 | 11.79 |
| Multicenter | B | 0.8991 | 34.23 | 8.55 | 0.9498 | 27.91 | 10.21 |
| Multicenter | C | 0.9003 | 35.92 | 8.49 | 0.9506 | 27.86 | 10.23 |
| Prospective | A | 0.8918 | 11.55 | 6.17 | 0.9579 | 7.96 | 3.73 |
| Prospective | B | 0.8913 | 11.68 | 6.21 | 0.9577 | 8.03 | 3.69 |
| Prospective | C | 0.8925 | 11.57 | 6.10 | 0.9579 | 7.98 | 3.72 |

差异均在很小的量级，没有一致的 ID1 或 ID6 分割收益。C 在 Multicenter/Prospective 的 ID6 质心偏移略低于 A（约 11.79→10.23、3.73→3.72 px），但 Prospective 的 ID1 质心偏移也仅由 6.17 降到 6.10 px；Retrospective 的 B ID1 质心偏移反而高于 A。不能把局部像素级变化解释为 Reference 临床收益。

### 5.2 面积、最大连通域与失败

面积单位为像素；`maxCC 占比` 为预测最大连通域面积 / 预测该类别总面积。缺失率与最大连通域选择错误率以病例为分母。

| 队列 | 方法 | ID1 Pred/GT 面积 | ID1 maxCC 占比 | ID1 缺失 | ID1 maxCC 错误 | ID6 Pred/GT 面积 | ID6 maxCC 占比 | ID6 缺失 | ID6 maxCC 错误 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Retrospective | A | 8705.7 / 8790.6 | 0.99885 | 0.161% | 0.161% | 95060 / 94864 | 0.99989 | 0 | 0 |
| Retrospective | B | 8743.0 / 8790.6 | 0.99887 | 0.161% | 0.161% | 95012 / 94864 | 0.99999 | 0 | 0 |
| Retrospective | C | 8720.1 / 8790.6 | 0.99880 | 0 | 0 | 95030 / 94864 | 0.99990 | 0 | 0 |
| Multicenter | A | 12109 / 12528 | 0.99012 | 0 | 0.226% | 137348 / 133575 | 0.98664 | 0 | 1.131% |
| Multicenter | B | 12213 / 12528 | 0.98984 | 0 | 0.226% | 137395 / 133575 | 0.98621 | 0 | 0.905% |
| Multicenter | C | 12203 / 12528 | 0.99016 | 0 | 0.226% | 137025 / 133575 | 0.98646 | 0 | 0.905% |
| Prospective | A | 7542.8 / 7624.2 | 1.00000 | 0 | 0 | 82785 / 82093 | 1.00000 | 0 | 0 |
| Prospective | B | 7572.2 / 7624.2 | 0.99998 | 0 | 0 | 82809 / 82093 | 1.00000 | 0 | 0 |
| Prospective | C | 7582.0 / 7624.2 | 1.00000 | 0 | 0 | 82675 / 82093 | 1.00000 | 0 | 0 |

连通域异常（预测连通域数 > 1）率：

- ID1：Retrospective A/B/C 为 0.81%/0.64%/0.81%；Multicenter 为 5.20%/4.52%/5.20%；Prospective 为 0%/0.24%/0%。
- ID6：Retrospective 为 0.64%/1.61%/0.81%；Multicenter 为 8.37%/7.92%/7.69%；Prospective 为 0.49%/0.24%/0.49%。

最大连通域选择错误通过“预测最大连通域与 GT 的重叠”对比“其他预测连通域与 GT 的重叠”识别，不依赖 Dice。结果说明：

- C 消除了 Retrospective 中 A/B 共有的 ID1 完全缺失和 ID1 最大连通域错误病例；
- Multicenter 的 5 个共享失败病例（ID1：`case_f4e282445f|Ne|multicenter`；ID6：`case_fb089297ad`、`case_9e9b82732f`、`case_3fbee8f425`、`case_140455af21`）在 A/B/C 中均存在，A 另有 `case_bda51e42d7|Ne|multicenter` 的 ID6 最大连通域错误；
- 因此最大连通域稳定性只有**局部改善**：C 降低了内部两个罕见硬失败，外部与 B 持平、略好于 A；没有普遍解决胸腔/胸椎连通域切换。

完整失败清单见 `analysis/failure_cases.csv`，未删除任何病例。

---

## 6. Full Angle 次要评价

Full Angle = 现有 Pred Card Axis 与 Pred Reference Axis 的夹角，再与 `manual_full_angle` 比较。没有优化 Card Axis，没有用医生单轴 GT 评价。

| 队列 | 方法 | 有效 N | Full MAE | MedAE | P95 | ≥10° 失败 |
|---|---|---:|---:|---:|---:|---:|
| Retrospective | A | 620/621 | 3.6472 | 2.8064 | 9.1731 | 27 (4.35%) |
| Retrospective | B | 620/621 | 3.6151 | 2.7094 | 9.4987 | 25 (4.03%) |
| Retrospective | C | 621/621 | 3.6019 | 2.6345 | 9.1008 | 23 (3.70%) |
| Multicenter | A | 442/442 | 4.0300 | 3.1023 | 9.7314 | 17 (3.85%) |
| Multicenter | B | 442/442 | 4.0143 | 3.2033 | 9.6337 | 22 (4.98%) |
| Multicenter | C | 442/442 | 3.8395 | 2.9535 | 9.2932 | 17 (3.85%) |
| Prospective | A | 411/411 | 3.3304 | 2.8390 | 8.1799 | 7 (1.70%) |
| Prospective | B | 411/411 | 3.4031 | 2.9657 | 7.8781 | 6 (1.46%) |
| Prospective | C | 411/411 | 3.2876 | 2.8899 | 7.8708 | 4 (0.97%) |

Full Angle 不是本轮主要终点，且没有作多重校正。值得报告的次要配对信号是 **C − B**：

- Retrospective：`−0.0114°`，95% CI [−0.1601, +0.1488]；
- Multicenter：`−0.1748°`，95% CI [−0.3651, −0.0102]；
- Prospective：`−0.1155°`，95% CI [−0.2267, −0.0046]。

但 C − A 的 Full Angle 在 Multicenter 为 `−0.1905°` [−0.4437, +0.0259]，在 Prospective 为 `−0.0429°` [−0.1417, +0.0535]，均跨 0。C 相对 B 的两个外部队列信号不能转化为相对历史基线的稳定优势，也不能改变 Reference 主要终点无显著差异的事实。

---

## 7. 统计设计

- 病例级配对按 `uid` 内连接；共同有效病例数在结果表列出。
- 主要 Reference 差值：新方法 − 对照方法；负值代表改善。
- Bootstrap：10,000 次、seed 42、百分位 95% CI。
- 精确双侧 bootstrap p 值按重采样均值的两侧尾部概率计算，分辨率下限为 `1/(10000+1)`。
- Holm 校正族：每个队列内的 `B−A`、`C−B`、`C−A` 三个主要 Reference 比较；Full Angle、Dice、连通域和质心指标为未校正次要分析。
- 无效 Reference 不填补，不当作有效角度；失败率与共同有效 MAE 分开报告。
- 外部和前瞻没有参与模型选择、checkpoint 选择或标签选择。

---

## 8. 七个科学问题

### 8.1 B 是否优于 A？

**否。** Retrospective B−A Reference MAE 为 `+0.1028°`，B 更差；Multicenter 为 `−0.0749°`，Prospective 为 `+0.0279°`，方向不一致，且 95% CI 全部跨 0。Holm 校正后无显著差异。B 的 MedAE 在 Retrospective 略低，但 P95 更高，不能据此判定临床改善。

### 8.2 C 是否优于 B？

**否，至少没有稳定的 Reference 优势。** Retrospective C−B 为 `−0.0617°`、Multicenter `+0.0160°`、Prospective `−0.0005°`，全部 CI 跨 0，Holm 后不显著。C 的 Full Angle 在外部/前瞻相对 B 有小幅负差值，但这是次要终点，且 C−A 不显著。

### 8.3 哪种方法的 Reference MAE、P95 和失败率更好？

按队列并不一致：

- Retrospective：A 的 MAE 最低（2.4038），P95 最低（5.6996）；C 的失败数最低（0 个 Reference 无效）。
- Multicenter：B 的 MAE 最低（3.2365），B 的 P95 最低（6.7134）；C 的有效率和 Acc@5° 略高，但差异均不显著。
- Prospective：A 的 MAE 最低（2.5040）、P95 最低（5.5090）；C 的 Acc@7° 最高。

没有任何一个方法在三个队列上同时取得最低 MAE、最低 P95 和最低失败率。**不能用单队列或单一指标宣布优胜。**

### 8.4 胸椎与胸腔哪个是主要误差来源？

没有全局单一答案：

- Multicenter 的端点替换显示 **ID6 胸腔**是更明显的模型侧限制：GT ID6 + Pred ID1 将 MAE 降到约 2.79–2.83°，接近 2.7741° 的 GT 地板；Pred ID6 + GT ID1 仅小幅下降。
- Retrospective 与 Prospective 没有稳定的单端点主导，且 GT6+GT1 残差约 2.50–2.79°，说明 Mask 几何与 `manual_ref_axis` 的偏移本身就是重要解释项。
- 内部唯一完全失败是 ID1 丢失（A/B），C 修复了该病例；这支持“胸椎硬失败需要关注”，但不足以说明胸椎是平均误差主因。

### 8.5 最大连通域稳定性是否改善？

**只有局部改善，没有普遍改善。** C 消除了 Retrospective 的 1 个 ID1 完全缺失和 1 个 ID1 最大连通域选择错误；Multicenter 的 5 个共享最大连通域错误在 B/C 中仍存在，A 还多 1 个 ID6 错误。外部 ID6 质心偏移 A 为 11.79 px，B/C 为 10.21/10.23 px，但内部和前瞻没有同等幅度改善。连通域异常率也没有一致下降。

### 8.6 外部与前瞻结果是否支持内部结果？

**不完全支持，主要终点方向不一致。** 内部 B/C 的 Reference 略差于 A；外部 B/C 略好或接近 A；前瞻接近 A。所有主要比较均不显著。外部/前瞻的 C−B Full Angle 小信号与内部近零信号方向不完全一致，不能作为内部 Reference 结论的独立确认。

### 8.7 中孕心脏上下文是否真正有迁移价值？

**没有足够证据支持稳定的 Reference Axis 迁移价值。** C 相对 B 的 Reference MAE 在三个队列均无显著差异；C 相对 A 在内部更差、外部略好、前瞻近零。C 的少数稳定性和 Full Angle 信号是有限的次要观察，不能证明“心脏解剖上下文”带来了可泛化的 Reference 几何收益。B/C 的胸腔监督还包含 ID6+ID8，进一步限制了将结果解释为“ID6 胸腔上下文”的生物学结论。

---

## 9. 最终科学结论

按预设分类：**两者均无稳定收益。**

- 不将 B 的内部 MedAE 或外部单点差异解释为 B 的收益；主要 Reference CI 均跨 0。
- 不将 C 的外部 Full Angle 小信号解释为 Reference 改善；主要 Reference 终点无显著差异，且 C−A 不显著。
- C 的唯一明确硬收益是 Retrospective 少了 1 个 ID1 完全丢失/最大连通域错误病例；样本量只有 1 例，不能外推为总体稳定性改善。
- 由于 B/C 的中孕胸腔目标包含原始 ID6+ID8，任何“胸腔上下文”结论都必须保留这一操作性归并的限制。

**终止条件：** 本轮结果显示主要 Reference 终点在三个队列均无一致方向、所有主要 95% CI 跨 0、Holm 后不显著。因此不再对 B/C 的监督范围、权重或标签映射作外部调参；若未来继续，需要预先定义新的独立假设和独立验证，不能在同一批 OOF/外部病例上反复选择。

---

## 10. 产物

### 脚本

- `scripts/r1_predict_bc.py`：B/C 外部队列五折 best-checkpoint ensemble；不包含 retrospective 非协议重推理入口。
- `scripts/r1_evaluate_bc.py`：统一 GT 加载、Reference/端点替换、分割稳定性、Full Angle、配对 bootstrap 与 Holm 分析。

### 病例级与统计结果

目录：`local/r1_selective_supervision/evaluation/analysis/`

- `A_retro_case_metrics.csv`, `A_external_case_metrics.csv`
- `B_retro_case_metrics.csv`, `B_external_case_metrics.csv`
- `C_retro_case_metrics.csv`, `C_external_case_metrics.csv`
- `summary.json`
- `full_angle_summary.csv`
- `paired_bootstrap.csv`
- `endpoint_diagnostics.csv`
- `failure_cases.csv`

### 推理与评价日志

- `local/r1_selective_supervision/evaluation/logs/predict_B_external.log`
- `local/r1_selective_supervision/evaluation/logs/predict_C_external.log`
- `local/r1_selective_supervision/evaluation/logs/evaluate_all.log`
- `local/r1_selective_supervision/evaluation/logs/evaluate_final.log`
- `local/r1_selective_supervision/evaluation/B/inference_status.json`
- `local/r1_selective_supervision/evaluation/C/inference_status.json`

