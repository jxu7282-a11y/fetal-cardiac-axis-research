# 04｜研究决策记录（DECISION LOG）

**文档版本：** v1.0  
**整理日期：** 2026-11-23（2026-11-28 新增 D-035~D-037 标签语义决策）

本文件只记录用户已经明确确认的决策或当前有效约束。尚未确认的事项放在`05_OPEN_QUESTIONS.md`。

| ID    | 决策                                                        | 状态             | 说明                                     |
|-------|-------------------------------------------------------------|------------------|------------------------------------------|
| D-001 | 最终目标是早孕期心轴角临床测量准确性                        | 已确认           | 分割是中间任务，Full Angle是最终目标     |
| D-002 | 第一阶段优先研究中孕期预训练、早孕期微调                    | 当前优先方向     | 是待验证假设，不是已证明有效的方法       |
| D-003 | 早孕期和中孕期来自完全独立的不同胎儿                        | 已确认           | 不存在同胎儿跨孕周配对                   |
| D-004 | 每个胎儿只有一张静态二维图像                                | 已确认           | 当前没有视频序列                         |
| D-005 | 早孕期使用分割+后处理测量                                   | 已确认           | 不以中孕期关键点测量替代早孕期方法       |
| D-006 | 第一版分割基线优先考虑nnUNetv2                              | 已确认的实施偏好 | 初期保持简单，避免过早复杂化             |
| D-007 | 早孕期正式数据总数为1474                                    | 已确认           | 1405 Ne + 69 Po                          |
| D-008 | Retrospective/Multicenter/Prospective分别为621/442/411      | 已确认           | 详见01_DATA_SPEC.md                      |
| D-009 | 带“已标心轴”的目录存放人工心轴测量图像和TAR                 | 已确认           | 不是分割模型默认输入                     |
| D-010 | 不带“已标心轴”的目录存放分割图像和标签                      | 已确认           | `img`、`label_gold`、`label_infer`       |
| D-011 | `axis_img`只是脚本/Manifest逻辑角色名                       | 已确认           | 不是必须存在的实际文件夹名               |
| D-012 | 两套早孕期图像属于同一病例，但经过不同裁剪/缩放或其他预处理 | 已确认           | 当前无法恢复可靠像素级变换               |
| D-013 | 人工线与Mask不做像素级端点映射，只在角度域比较              | 已确认           | 遵循原始GT读取规范                       |
| D-014 | TAR中读取两条人工线，Gold Mask辅助Card/Reference语义分配    | 已确认           | 以GT规范为准                             |
| D-015 | 两条人工线语义分配后，manual Card/Reference GT固定          | 已确认           | 不允许每个候选重新选择人工线             |
| D-016 | Full Angle是最终临床主评价指标                              | 已确认           | Card/Reference单轴误差用于诊断           |
| D-017 | `label_gold`是人工分割GT；`label_infer`是历史预测Mask       | 已确认           | 不把Infer当人工GT                        |
| D-018 | 先前上传代码中的测量方法只是历史尝试，不直接沿用            | 已确认           | 沿用已确认的GT处理规则，不照搬旧推理算法 |
| D-019 | 正式早孕数据以`manifest.csv`为1474例清单                    | 已确认           | `manifest_all.csv`为诊断库存，不能替代   |
| D-020 | 外部Multicenter和Prospective数据不得参与模型选择            | 已确认           | 仅在方案冻结后作外部/前瞻评价            |
| D-021 | 当前Fold分组依据是case_id，不得未经验证称患者级五折         | 已确认           | patient_id由case_id派生，身份未独立核实  |
| D-022 | 发现重复ID候选不能自动删除                                  | 已确认           | 先核实患者身份和原始记录                 |
| D-023 | 1792份额外正常心轴标注和10例阳性图像单独管理                | 当前处理决定     | 不自动并入正式1474例                     |
| D-024 | 初期不设计复杂模型，先建立简单可信的基线                    | 已确认           | 先做数据、GT、后处理和评价，再扩展       |
| D-025 | 原始`CARDIAC_AXIS_DATA_READING_SPEC_v1.md`是GT读取权威规范  | 已确认           | 摘要文档不得覆盖原始规范                 |
| D-026 | 旧Tree/V2B/V2C方法资料作为历史参考                          | 已确认           | 不自动视为当前跨孕周研究主线             |
| D-027 | 中孕期按图像SHA256确定性去重，15组各保留字典序最小case_id | 已确认 | 不按Mask面积/Dice择优；排除病例保留原始文件 |
| D-028 | 中孕期预训练采用方案A：890例全部用于fold=all，不设独立验证/测试 | 已确认 | 该验证指标仅作同数据监控，不作为泛化结论 |
| D-029 | 中孕期预训练沿用E0的2D PlainConvUNet拓扑与Plans迁移机制 | 已确认 | 不修改E0 Plans；输出类别不强行统一 |

## Card Axis 几何后处理与 S1 相关决策（2026-12-02）

| ID | 决策 | 状态 | 备注 |
|---|---|---|---|
| D-038 | 正式关闭"换 Card 几何估计器"路线：PCA / Trimmed-PCA / Ellipse / Union PCA / Contour PCA / DT-weighted PCA / 质心连线 / GVD 中间轴 / GT–Pred 几何一致性，均已在本项目内被独立否证 | 已确认 | 依据 CA-1/CA-3/CA-4/P0–P2；GT Mask 地板 3.016°，完美分割不再带来显著 Full Angle 收益 |
| D-039 | 正式关闭"投影/频域变换"路线：Radon（M01）、Broken-shape Fourier c2（M02/M02-V）、组件分解（M03 仅保留机制结论）、多组件边界方向（M04）、高阶弦投影（M05） | 已确认 | 所有变体撞在同一约 3° 地板；M04 与 OBB 双角相关 0.982，M05 与 N=1 相关 0.9994，均无独立方向信息 |
| D-040 | 中孕 ID9（室间隔）历史监督情况：**E1-pre 与 JT-J 均将其作为独立分割类监督**——E1-pre 为 10 类之一的真实类（标签名为中性占位 `label_9`）；JT 系列 raw 9 → 训练类 8、raw 8 → ignore，因二者像素不重叠，训练类 8 恰为纯室间隔（`experiments/JT/jt_labels.py`）。**但 ID9 从未作为几何/方向量使用**。该事实作为 S1 的监督缺口基线 | 已确认（2026-12-03 经 R0-0 审计更正原表述） | 不修改历史权重、映射或指标；仅记录真实使用情况 |
| D-041 | 启动研究方向 S1（潜在室间隔方向推断），但**仅停留在文献与研究方案阶段**：本轮不训练、不推理、不启动 R0/R1 | 当前处理决定 | 产出 `reports/card_axis_latent_septum_inference_literature_review_v1.md` |
| D-042 | S1 的前置门槛：R0-1（GT Mask 潜在间隔带几何可辨识性）与 R0-2（中孕 ID9 几何稳定性）均为**纯 CPU、无训练**；任一通过才允许进入 R1 训练原型 | 已确认 | 预先设定终止条件，避免在 125 例评价集上反复试错 |
| D-043 | S1 若进入 R1，必须满足与 M1/M1.1 的三条区别之一：输出具空间结构、潜在结构参与主输出、或引入中孕 ID9 新监督 | 已确认 | 防止退化为 M1.1 的重复 |
| D-044 | 不将 Card Axis 等同于两区域几何中线、GVD 中间轴或两区域 OBB 方向；医生 Card 轴被定义为"具室间隔解剖意图、由可见形态推断的方向" | 已确认 | 写入 S1 报告 §1.2，作为所有后续实验的共同前提 |
| D-045 | R0-0 审计结论：①ID9 分割监督一直存在，真实缺口是“无方向监督”；②早孕 Card Axis 端点→角度链路、图像/Mask 尺寸、增强角度同步均未发现坐标错误；Q-008 仍未解决但已提升为“角度域未见可测偏差（n=1474）”；③中孕 annotation_info 的 ROI/landmark 越界异常从未被任何代码消费，对现存实验与 S1 无影响；④R0 执行顺序调整为 R0-2 → R0-1 → R0-3 | 已确认 | 依据 `reports/card_axis_id9_supervision_provenance_v1.md`；不改 GT/权重/历史报告 |
| D-046 | R0-2 审计结论：中孕 ID9 在 890 例中具备主体条带的单一方向（95.4% 病例三估计器两两差 ≤5°），但 22% 有末端折钩、OBB 对 2px 腐蚀不稳健（最大 13.05°），因此 ID9 可作为**位置与条带宽度先验**的来源，不可作为无歧义方向真值。R0-1 据此修改：迁移“位置先验 + 条带宽度 + 中段主导方向”三项分别检验，并增加几何定义敏感性门槛（三定义方向差 P95 >5° 即不可用） | 已确认 | 依据 `reports/card_axis_id9_geometry_stability_v1.md`；不改 GT/权重/历史报告 |
| D-047 | R0-1 结论：mask-only 潜在间隔带路线**不成立**。B_r = ID6 ∧ D4≤r ∧ D5≤r 在 r 增大后沿两心外侧轮廓环绕（r=9.39/18.78/28.17 中，位于两心之间的像素比例中位为 76.7%/55.0%/41.4%）；三档半径 × 四候选**无一同时满足四条预注册判据**。唯一统计显著的 r=18.78 中段骨架（MAE 2.24°，ΔMAE −0.66° [−1.19, −0.09]）与 OBB 轴向差中位仅 1.09°，属 OBB 近似改写；改善的 30% 由 5 例驱动且事前不可识别。**终止该路线，不通过调半径/裁剪比例挽救。** | 已确认 | 依据 `reports/card_axis_latent_corridor_feasibility_v1.md`；不改 GT/权重/历史报告/Fold |

## 原始图像信息可行性决策（2026-12-05）

| ID | 决策 | 状态 | 备注 |
|---|---|---|---|
| D-048 | Phase C1 结论：**终止“灰度结构张量作为 Card 独立方向源或 OBB/Skeleton 几何修正器”路线**。回顾性 621 例中，图像直接估计最佳 ROI 的 Full MAE 14.98°，远差于 OBB 3.639°；C2 修正 OBB 后 +0.234° [+0.143,+0.322]，C3 修正 Skeleton 后 +0.161° [+0.085,+0.237]。不进入 C2 模型开发。 | 已确认 | 依据 `reports/card_axis_image_information_feasibility_v1.md`；预注册规则见 `local/phase_c1_image_information_feasibility/preregistration.md`。不改历史数值；Skeleton 仍为诊断性对照，不替换正式 OBB |

## 自适应骨架半径决策（2026-12-05）

| ID | 决策 | 状态 | 备注 |
|---|---|---|---|
| D-049 | Card S2-1 结论：**病例级自适应半径 `r_i=2·g_i` 不替代固定 18.78 px Skeleton-mid，终止半径比例搜索**。611 例共同有效样本中，自适应相对固定 Full MAE +0.017° [−0.046,+0.083]（不显著），Card MAE +0.090° [+0.025,+0.157]（显著变差），五个 Fold 方向不一致；有效输出 611/621，10 例因 `g_i=1 px` 的极小走廊无输出。自适应仍相对 OBB 保留 Full 优势（−0.629°），故保留 OBB 与固定 Skeleton-mid 作为两个独立基线。 | 已确认 | 依据 `reports/card_axis_adaptive_radius_v1.md`；仅测试比例 2.0，未据医生误差调参。不取消后续多尺度骨架/曲率路径研究，但不得复用本轮结果挑参数 |

## 多尺度骨架持久性决策（2026-12-05）

| ID | 决策 | 状态 | 备注 |
|---|---|---|---|
| D-050 | Card S2-2 结论：**终止多尺度 Skeleton 路径持久性路线**。六尺度（4.695/9.39/14.085/18.78/23.475/28.17 px）在 617 例共同有效样本上相对固定 18.78 px：Full −0.075° [−0.122,−0.031]、Card −0.045° [−0.091,−0.002]，P95 7.530° vs 7.949°，严重失败率持平；但覆盖率 617/621 低于固定 621/621，4 个无输出病例固定 Full 误差平均 16.94°。覆盖率是预设硬条件，故不保留该方法，不作为外部验证候选。 | 已确认 | 依据 `reports/card_axis_multiscale_persistence_v1.md`；六尺度、2 px 容差、双向 ≥50%、≥3 尺度均在评价前固定。不影响 S2-3 曲率约束路径研究 |

## Orientation-Lifted Geodesic 可行性决策（2026-12-05）

| ID | 决策 | 状态 | 备注 |
|---|---|---|---|
| D-051 | Card OLG-0 归档：20 例确定性可行性审计 **DONE**。自动端点 19/20（1 例 Fold 1 Po 失败），Binary/SDF 在 19 个可运行病例上均得到有效路径；FMM 中位 0.98 s、整例 1.11 s、峰值内存 273 MB；局部尺度与方向变化次数中位均为 0，OLG 中段 TLS 与 Skeleton-mid / OBB 轴差中位 0.40° / 1.40°，两心间比例中位 63.4%（6/19 <50%），外轮廓环绕仍在。OLG-0 未计算 Card MAE 或 Full Angle MAE，不能据本轮声称性能改善或恶化；当前实现未证明预期的四维动态优化机制，**不进入正式 621 例评价**。OLG-1、OLG-2 暂不启动。此决定仅针对当前实现，不判定整个 OLG 方法在 Card Axis 上无效；未来重新研究须先提出可验证的 Card MAE 改善假设，不能直接扩大当前实现的数据量。 | 已确认 / archived | 依据 `reports/card_axis_orientation_lifted_geodesic_feasibility_v1.md`；脚本为 `scripts/38_card_axis_orientation_lifted_geodesic.py`、`scripts/38_olg_fmm4d.cpp`；`local/card_axis_orientation_lifted_geodesic_feasibility/` 不入 Git。未修改 GT/Fold/Manifest/checkpoint 或历史报告；“未形成独立方向源”不得作为终止方法的充分理由 |

## HET-PSM 相关决策（2026-11-28）

| ID | 决策 | 状态 | 备注 |
|---|---|---|---|
| D-030 | HET-PSM 中孕期 side membership 仅作辅助监督（ID1,2→左；ID3,4→右；其余掩码），不改分割头 | 已确认 | `L_seg + 0.1·L_side`，side 头 66 参数 |
| D-031 | B2 早孕期仅迁移 encoder，decoder 与分割头全新随机，严格沿用 E3 transfer 规则 | 已确认 | 与 E3 唯一差异为中孕期 side 监督 |
| D-032 | HET-PSM 评价协议与 E0/E3 完全一致（冻结 GT/Fold/几何、checkpoint_best、disable_tta、五折集成） | 已确认 | 不做协议改动 |
| D-033 | HET-PSM 结论记为阴性：数值略优但配对 Bootstrap 95% CI 均跨 0，不宣称临床显著改善 | 已确认 | 不据此调参或宣称收益 |
| D-034 | 不追加重训练；HET-PSM 归档后进入既有评价/后续阶段，评价结果仅供研究记录 | 当前处理决定 | 未启动新训练/评价 |
| D-035 | 早孕 Dataset501 标签语义（0背景/1胸椎/2左侧肋骨/3右侧肋骨/4左侧心脏/5右侧心脏/6胸腔）与中孕 Dataset503 标签语义（0背景/1左心房/2左心室/3右心房/4右心室/5胸椎/6胸腔/7心内缘/8未知区域（与心轴角测算无关）/9室间隔）已由用户确认 | 已确认 | 登记于 `06_LABEL_SEMANTICS.md`；同号 ID 不代表同义 |
| D-036 | 中孕 ID8 固定表述为“未知区域”，与心轴角测算无关，不赋予解剖名称 | 已确认 | 不得推测其边界或器官归属 |
| D-037 | 标签语义确认仅为文档补充，不重新映射 Label ID、不改 dataset.json/像素值/checkpoint/历史指标 | 已确认 | 保留历史实验实际使用的原始 ID |

## R1 选择性类别监督与 ID6 定位审计决策（2026-12-06）

| ID | 决策 | 状态 | 备注 |
|---|---|---|---|
| D-052 | R1-B、R1-C 正式登记 **DONE**；类别监督范围研究结论为 **STOP**，不再对 B/C 标签范围、权重或监督组合调参。九个主要 Reference 比较（B−A、C−B、C−A × Retrospective/Multicenter/Prospective）95% CI 全部跨 0，Holm 校正后均不显著；Retrospective MAE A/B/C = 2.4038/2.5066/2.5785°，Multicenter = 3.3115/3.2365/3.2526°，Prospective = 2.5040/2.5319/2.5313°。C 的次要 Full Angle 信号与 1 例内部 ID1 缺失修复不足以改变主要终点结论。 | 已确认 / DONE / STOP | 依据 `reports/r1_selective_supervision_report_v1.md`；保留全部代码、checkpoint 与病例级评价结果，不覆盖历史资产。 |
| D-053 | B/C 中孕胸腔监督均把原始 **ID6 与 ID8 合并**。该合并是本轮操作性实验定义，**不是** ID8 属于胸腔的解剖学证据；任何“胸腔上下文”结论只能表述为 ID6+ID8 联合监督，不得回写或重新定义正式 ID6 GT。 | 已确认 | 与 D-035/D-036 一致；不修改 Dataset503/504/505 原始 Mask、dataset.json 或历史指标。 |
| D-054 | 下一研究方向登记为 **ID6 胸腔定位机制**，而不是继续类别监督。R1 审计显示：ID6 平均 Dice/IoU 高、无完全缺失；主要严重失败集中在 Multicenter 的 4–5 例 ID6 最大连通域错误切换/区域合并（面积约 GT 2.0–2.6×，质心偏移 450–700 px）；剔除这些病例后 Multicenter Ref MAE 由 3.24–3.31° 降至 2.75–2.78°，接近 GT 几何地板 2.774°。Retrospective 为罕见的“最大连通域正确但质心漂移/膨胀”，Prospective 无严重 ID6 拓扑失败。机制存在队列差异，不能合并成单一错误率。 | 已确认 | 依据 `reports/early_thorax_ID6_localization_audit_v1.md`；只读 R1 病例级结果与已有 Mask。 |
| D-055 | 下一轮最小实验只研究一个主要变量：**ID6 最大连通域合理性门控（G1）**。规则只用 Retrospective 621 例固定；Multicenter 442、Prospective 411 仅作独立验证，不参与阈值/规则选择。若 G1 满足预设停止条件（内部改善 <0.05° 或不显著、外部纠正 ≤1 例、引入新失败抵消收益），再单独测试 ID1 空间锚定（G2）；不得把 G1/G2、网络、Loss、增强、后处理同时修改。E2 的 EXT-W01…W05 与 R1 共享 flip 病例只支持“同机制”，病例级身份仍未确认，不作为既定事实。 | 已确认 | 依据 `reports/early_thorax_ID6_localization_audit_v1.md` §8；未启动算法开发/训练；外部与前瞻不得用于调参。 |
| D-056 | G1 判定 **无效，STOP**。按 D-055 预注册的 ID6 最大连通域面积门控在 A/B/C 三队列执行：触发 46/48/46 例，全部 `triggered_unrepairable`；成功替换 0 例，Reference MAE/MedAE/P95/Acc@5/7/Invalid 全部与 Raw 完全相同；Bootstrap G1−Raw 均为 0.0000°、CI [0,0]。已知 Multicenter 4–5 例严重 ID6 失败**均不触发**：其“面积 2.0–2.6× GT”指总 ID6 面积，而最大单连通域仅约 0.13–0.22 归一化面积，低于 Q99=0.366。G1 触发集合与 R1 ID6 最大连通域错误集合交集为 0。不得通过放宽 Q99、加形状/位置/ID1 判据挽救；下一步若继续，应研究 ID6 总预测场的碎片合并/空间合理性，或对 G2 单独预注册。 | 已确认 / DONE / STOP | 依据 `reports/early_thorax_ID6_G1_feasibility_v1.md`；脚本 `scripts/41_id6_g1_component_gate.py`；病例级结果 `local/id6_g1/`（不入 Git）。未修改 GT/Fold/Manifest/checkpoint/原始预测。 |
| D-057 | ID6-F0 机制审计 **DONE**。4 个共享 Multicenter 严重病例的最大面积组件 GT 捕获率为 0.000，而另一组件捕获 0.86–0.97 GT ID6，通常为面积 rank 2；GT 胸腔只与 1–2 个预测组件相交。由此判定：这不是真正的胸腔碎片化，而是 **远端假阳性组件合并/抢占最大连通域**。总场面积膨胀主要来自远离胸腔的 GT 背景假阳性（96–99.6%，中位距离 283–512 px）。Retrospective 两例为最大组件正确但局部膨大/漂移，机制不同；Prospective 无严重场级拓扑。A/B/C 定性失败结构相同，B/C 未稳定消除场级假阳性累积。 | 已确认 / DONE | 依据 `reports/early_thorax_ID6_F0_field_audit_v1.md`；脚本 `scripts/42_id6_f0_field_audit.py`；结果 `local/id6_f0/`（不入 Git）。只读已有 Mask/GT，未训练、推理或修改输入。 |
| D-057a | 组件级核对进一步确认 D-057：4 个共享病例在 A/B/C 下最大面积组件均为 **100% GT 背景**，与真正胸腔组件的包围盒 IoU=0，最近边界距离 90.7–206.3 px。A 的第五例 `241118500001` 为同一机制；B/C 中该例最大组件已变为正确胸腔（GT 捕获约 0.88、rank 1），但仍保留 6,558–6,812 个假阳性像素、总场 1.87–2.03× GT、质心偏移 266–290 px。因此该例支持“B/C 可改变组件排序，但不消除场级假阳性”的限定结论，不能把 B/C 说成修复了此机制。 | 已确认 | 明细 `local/id6_f0/severe_component_label_composition.csv`；未修改任何 Mask/GT。 |
| D-058 | 下一阶段只允许一个优先研究方向：**场级假阳性/组件合并识别**。任何场级异常分数只用 Retrospective 621 例 OOF 开发，Multicenter/Prospective 只作独立验证；不得使用 GT 重叠（Lcap/Bcap/rank）作为推理特征或调参依据。先验证异常识别，再单独预注册场级修复实验；G1 不重启，G2（ID1 空间锚定）不是本轮首选、不得与场级修复同时修改。 | 待执行 / 预注册 | 否证条件：预注册操作点无法区分已知严重病例与 Retrospective 正常尾部、大量误报正常病例、依赖外部队列调参，或后续修复不改善 Reference P95/严重失败数或损害正常病例。 |
| D-058a | F0 的 ID6-only 几何分离（共享严重病例：组件数 10–121、最大组件占比 0.477–0.597、面积比 1.97–2.59×、场离散度 1.86–2.63×；Multicenter 非严重 P95 分别为 2.35、1.000、1.069×、1.031×）仅支持“值得做预注册异常识别实验”，**不构成可部署规则**。不得把上述数值直接写成正式阈值，也不得把 Lcap/Bcap/rank 等 GT oracle 量当作推理特征。 | 已确认 / 证据边界 | 见 `reports/early_thorax_ID6_F0_field_audit_v1.md` §6；阈值与验证仍按 D-058 执行。 |
| D-058b | ID6-F1 判定为**有筛查信号、暂不可部署，暂不进入 G2**。固定 7 特征与组合分数、Retrospective 五折交叉拟合、校准分数采用参考集内部 LOO、外部用全 621 固定 LOO-Q99：Retrospective ROC-AUC 0.993–0.998、报警率 0.81%–1.77%；Multicenter AUC 0.960–0.961、报警率 10.86%–11.99%、Precision 0.075–0.094、FP 44–49；Prospective 无冻结阳性标签。Multicenter A/B/C 命中 F0 已知严重病例 5/5，Retrospective C 漏检 1/2。不得用 Multicenter/Prospective 回调阈值；若继续，只能另行预注册队列校准/报警预算研究。 | 已确认 / DONE | 见 `reports/early_thorax_ID6_F1_anomaly_detection_v1.md`；脚本 `scripts/43_id6_f1_anomaly_detection.py`；结果 `local/id6_f1/`（不入 Git）；未训练、推理或修改输入。 |
| D-059 | B1 λ-MST 研究**归档 DONE / TERMINATED**。B1-0 在 Fold 0 的 125 例 E0 Pred Mask 上完成几何验证：λ-MST 可用率 125/125、中段有效切线覆盖率 100%、R 中位 0.9913；λ-MST–TLS 无向差中位 0.835°、P95 1.957°、最大 3.538°。B1-1 三方向配对显示 λ-MST 与 TLS 高度一致（124/125 例差 ≤3°，无一例 >5°），未系统性改善 TLS 与 OBB 的几何关系；79/125 例 TLS 更接近 OBB，46/125 例 λ-MST 更接近；R 与 λ-MST–TLS 差 Spearman ρ=-0.392。据此**终止当前 λ-MST 全局方向聚合实现，不启动 B1-2 常规角度性能评价**。R 及局部方向离散程度仅保留为未来可靠性研究线索；未经独立验证，不得作为准确率、临床误差或病例拒绝指标。本决策不终止整个 Skeleton-mid 路线，后续仍可研究路径构造与解剖约束。 | 已确认 / DONE / TERMINATED | 依据 `reports/card_axis_lambda_mst_b1_feasibility_v1.md` 与 `reports/card_axis_lambda_mst_b1_geometry_comparison_v1.md`；脚本 `scripts/card_axis_lambda_mst_b1.py`、`scripts/card_axis_lambda_mst_b1_geometry_comparison.py`。仅 125 例 Fold 0 几何分析，未读取医生/GT 角度，未计算 Card MAE 或 Full Angle MAE，不能判断临床测量准确性。 |
| D-060 | Regional Fusion Controlled 5-fold **归档 DONE / TERMINATED**。621 例完整 OOF 中，C/D/E pooled Card MAE 为 4.787°/5.680°/5.745°；D−C +0.893° [+0.413,+1.388]、E−C +0.957° [+0.402,+1.552]、D−E −0.065° [−0.464,+0.313]。D、E 均显著劣于 C；学习式可靠性未优于等权。区域分解仅在部分 Fold 局部占优，权重无稳定解剖偏好，单侧塌缩比例约 13%–35%。D 去熵正则后 pooled 5.578°，仍比 C 差 0.791°。**正式终止当前 Dual-region Axial Fusion / Learned Regional Fusion / Equal Regional Fusion 路线**；不再增加可靠性头、融合层或区域 Loss，不启动当前路线补充五折或变体实验。C 保留为学习式全局预测负对照；Skeleton-mid 继续作为当前最佳几何基线。该结论仅针对本轮模型、特征、监督和实验协议，不判定所有区域融合方法无效。 | 已确认 / DONE / TERMINATED | 依据 `reports/card_axis_regional_fusion_controlled_5fold_v1.md`；脚本 `scripts/43_card_axis_regional_fusion_controlled_5fold.py`；病例级证据 `local/card_axis_regional_fusion_controlled_5fold/oof_case_predictions.csv` 与 `oof_analysis.json`（local 不入 Git）。未修改 GT/Pred/Fold/Manifest/checkpoint，未重算621例指标。 |
| D-061 | Measurement-aware Mask 变形可行性审计 **DONE，作为单一端到端测量约束模型的前置证据**。621 例冻结 E0 Mask 上，标签保持的 ID4 旋转 2–4° 使 Full MAE 下降 `0.125–0.167°`（95% CI 不含 0，ID4 Dice 仍 `0.977–0.988`）；ID6 法向位移 2 px 使 Full 下降 `0.216°`。说明官方 OBB/质心几何对可控 Mask 形状变化有可学习敏感性，不能再用“只用固定几何后处理”解释为完全不可改进。**但**全量单探针最佳 Full `3.422°` 仍高于高年资三人共识 `2.898°`，神谕扰动不是可部署结果。下一步只允许一个假设：单一分割网络直接优化 `L_seg + λL_card + μL_ref + νL_full` 的可微代理，正式推理仍走官方 `axes_from_mask`；可微 PCA 只作训练代理，不得作为部署几何。 | 已确认 / DONE / 前置证据 | 依据 `reports/card_axis_measurement_aware_mask_feasibility_v1.md`；脚本 `scripts/47_measurement_aware_mask_feasibility.py`；病例级结果 `local/measurement_aware_mask_feasibility/`（不入 Git）。未训练、未读取外部数据、未改 GT/Fold/Manifest/Mask。 |
| D-062 | **E 系列及后续正式早孕实验的唯一合法开发划分固定为 `local/phase0/fold_v2.csv`**（MD5 `d4eb396bcb0befb3f8e62e26458767a2`；SHA256 `88b29820a45fd12715d9c911d3c3b93f9d6569c1c837ea11400e59714409d414`）。该文件来自 `StratifiedKFold(n_splits=5,shuffle=True,random_state=42)`，Retrospective 621 例、Fold 计数 `0:125, 1:124, 2:124, 3:124, 4:124`，外部 Multicenter 442 + Prospective 411 为 `fold=-1 / external_test`。该划分已被 E0（`config.json` 的 `split.source_file`）、E2（沿用 E0 原划分）、E3（`fold_v2.csv` + E0 `splits_final.json`）、M1/M1.1（评价协议明确 `folds fold_v2.csv`）、JT（`fold_source: E0 frozen local/phase0/fold_v2.csv + splits_final.json`）与 R1（original five folds）实际使用。**不得重新生成、重新洗牌、改随机种子、改分层变量，或以 `/data5/xjx/zaoyun/data/j/manifest/fold.csv` 替换。** 原因是原始 fold 文件采用 `StratifiedGroupKFold(..., random_state=2026)`，与 E 系列使用的 `fold_v2.csv` 在 621 例中有 **481 例分配不同**；切回会使 OOF、模型选择和外部比较失去可比性。新脚本必须硬校验 UID 集合、Fold 计数、`fold_assignment_method` 与外部 `fold=-1`；训练/推理只能从该文件派生 train/validation 列表。 | 已确认 / 强制约束 | 校验入口 `scripts/47_measurement_aware_mask_feasibility.py::_load_frozen_fold`；证据见各实验 `experiments/E*/config.json|report.md`、`experiments/M1*/report.md`、`experiments/JT/config.json`、`reports/preflight_summary.md` 与 `reports/card_axis_measurement_aware_mask_feasibility_v1.md`。该决策不改变既有 fold 文件，也不追溯修改历史实验。 |
| D-063 | **Measurement-aware 单网络 Fold 0 门槛未通过，终止该路线，不扩展到其余四折。** 严格沿用 D-062 Fold 0（496/125）与 E0 评价协议（`checkpoint_best.pth`、`--disable_tta`、官方 `evaluate_mask_dir`、125 例全评价、10000 次配对 Bootstrap、seed 42）。正式结果：Full Angle MAE `3.7652°` vs E0 `3.6394°`，Δ `+0.1257°` `[-0.1162,+0.3698]`；Card `+0.1552°` `[-0.0590,+0.3686]`；Reference `+0.0666°` `[-0.0421,+0.1786]`；Mean Dice `-0.00115` `[-0.00222,-0.00004]`；125/125 有效。主终点未改善且 CI 跨 0，Dice 轻微下降，因此按预注册停止规则不运行 Fold 1–4，不调整 λ/损失/几何后重试，也不读取外部数据选参。该结论只针对本次单一测量代理与损失配置。 | 已确认 / DONE / TERMINATED | 依据 `docs/project/03_EXPERIMENT_LOG.md` 2026-12-08 条目与 `experiments/measurement_aware/README.md`；checkpoint SHA256 `a512b01259f1f4baaf09932126c86e097f84b73fe3115a8dea264a94518b6b53`；病例级结果 `local/measurement_aware/evaluation/fold_0/`（不入 Git）。 |
| D-064 | **D4 等变几何 Fold 0 门槛未通过，终止该路线。** 冻结 E0 Fold-0 checkpoint 的 8 个 D4 变换等权概率集成。按严格配对口径：Full 124 对 `3.735°` vs E0 `3.616°`（+0.119°，95% CI [-0.087,+0.320]）；Card 125 对 `3.366°` vs `3.245°`（+0.121°，95% CI [-0.079,+0.309]）；Reference 124 对 `2.259°` vs `2.231°`（+0.029°，95% CI [-0.038,+0.094]）；Mean Dice 125 对 0.93727 vs 0.93795。冻结 E0 的 125 例全量 Full/Ref 均值为 `3.639°/2.214°`，不得与 124 例 D4 均值直接相减。125 例均有预测 Mask；1 例 D4 后 ID1 缺失（ID1 Dice 0.0、ID6 Dice 0.900、原因 `missing_id1_or_id6`），未从 Mask 评价剔除，仅使 Full/Ref 有效测量为 124 例。相对同协议恒等重推理仍为 Full/Card 改善、Reference 恶化。不运行其余四折，不读取外部队列，不调变换集/权重/阈值。该结论仅针对当前 checkpoint、固定 D4 集合和等权概率平均，不判定所有等变方法无效。 | 已确认 / DONE / TERMINATED | 依据 `reports/d4_equivariant_geometry_fold0_v1.md`；方案 `experiments/D4_equivariant_geometry/README.md`；脚本 `experiments/D4_equivariant_geometry/run_d4_fold0.py`；病例级结果 `local/D4_equivariant_geometry/fold_0/`（不入 Git）。 |


## 跨孕周胸腔迁移四路线评价决策（2026-12-25）

| ID | 决策 | 状态 | 备注 |
|---|---|---|---|
| D-065 | 跨孕周胸腔迁移四路线（Binary/SDF/AWCL/Proto）早孕五折统一评价登记 **DONE**，四条路线**均不优于冻结 E3 基线**，四路线之间不可区分，不再沿这四条路线调参或扩展。外部 853 例 Full Angle MAE：Binary 3.650°、SDF 3.684°、AWCL 3.696°、Proto 3.725°，对照 E3 3.693°、E0 3.739°；内部 621 例：3.614/3.650/3.638/3.700°，对照 E3 3.647°、E0 3.639°。对 E3 的内部与外部主终点配对 Bootstrap 95% CI 全部跨 0（10,000 次、seed 42）。四路线、四队列有效例数均为 621/442/411 全有效，`ref_invalid_N = 0`。外部 Card MAE 相对 E0 有一致但不显著的小幅改善（−0.11 至 −0.16°，p 0.08–0.22）；Multicenter Reference MAE 相对 E0 显著变差（+0.38 至 +0.53°，p 0.007–0.046），属既有中孕迁移代价，不是本四路线新增损伤。该结论只针对当前 `checkpoint_best.pth`、无 TTA、冻结 GT/Fold/几何协议；不判定所有跨孕周迁移方法无效。 | 已确认 / DONE | 依据 `reports/cross_gestational_thorax_four_route_evaluation_v1.md`；脚本 `scripts/72_evaluate_cross_gestational_thorax.py`；产物 `local/cross_gestational_thorax/evaluation/`（不入 Git）；未修改原始数据、GT、Fold、Manifest、checkpoint。 |


## 决策使用规则

1.  已确认决策不得在专题对话中被静默推翻。
2.  如果新证据显示某项决策需要修改，先提出证据和影响，再由用户确认。
3.  修改后增加新决策ID或更新状态，保留原记录。
4.  文献中的方法建议不等于用户已作出的项目决策。
5.  实验结果不等于临床结论；必须结合预先定义的评价指标解释。
