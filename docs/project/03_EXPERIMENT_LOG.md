# 03｜实验计划与进度日志（EXPERIMENT LOG）

**文档版本：** v1.0  
**整理日期：** 2026-11-23  
**状态：** E0/E1/E2/E3/HET-PSM/M1/M1.1/JT Fold 0 已归档；R1-B/R1-C 已归档为 DONE，类别监督范围研究 STOP；ID6-R0/F0/F1/F1.1 与 G1 审计已完成，G1 STOP、HN1 仅保留实现与协议；Card Axis 几何路线已关闭；S1 仅完成 R0-0/R0-2/R0-1；Phase 13–17 及后续可行性研究已归档（2026-12-08 归档索引更新，未启动新训练）

## 1. 当前研究假设

中孕期数据包含相对丰富的解剖分割标注。尽管中孕期与早孕期来自不同胎儿、没有样本级配对，且标签并不完全一致，中孕期数据仍可能帮助模型学习一部分可迁移的解剖表示，从而改善早孕期分割，并最终降低早孕期心轴角测量误差。

该假设必须通过对照实验验证，不得预设成立。

## 2. 实验前提

- 早孕期正式数据：1474例。
- 中孕期数据：原始905例；按图像SHA256去除15组重复后，890份独立图像用于预训练。
- 两批数据来自完全独立的不同胎儿。
- 每个胎儿一张静态二维图像，无视频。
- 标签空间仅部分相关。
- 最终任务只在早孕期图像上进行心轴角测量。
- 中孕期图像不作为早孕期模型推理时的必要输入。
- 早孕期正式GT遵循`02_GT_PROTOCOL.md`。

## 3. 建议分阶段推进

### Phase 0：数据与评价流程冻结

目标：先保证所有实验使用相同的数据版本、划分、后处理和评价。

任务： - 核对正式Manifest和Fold； - 处理阳性病例207条路径不匹配； -
核实跨队列重复ID候选； - 标签语义已于 2026-11-28 确认（`06_LABEL_SEMANTICS.md`）； -
固定TAR读取、Gold语义分配和Full Angle计算； - 复核图像与Mask读取； -
保存版本、哈希、脚本版本和有效N。

验收条件： - 正式病例集合固定； - 所有输入路径可复现； -
GT处理可重复； - 每个病例的分割指标与角度指标可追溯。

### Phase 1：早孕期单独训练基线

优先使用用户倾向的`nnUNetv2`建立早孕期分割基线。

目的： - 确认当前早孕期标签能否稳定训练； - 建立分割指标基准； -
建立从预测Mask到Full Angle的完整评价基准。

初期不增加复杂多任务分支或端到端角度回归。

### Phase 2：中孕期预训练 → 早孕期微调

核心对照：

| 实验 | 训练方式                     | 要回答的问题             |
|------|------------------------------|--------------------------|
| E0   | 早孕期数据从头训练           | 早孕期基线性能           |
| E1   | 中孕期预训练后，在早孕期微调 | 中孕期知识是否有迁移价值 |

标签空间不一致时，先依据真实Label字典确定可用监督。不要将无关类别硬对齐。共享Encoder/独立Decoder、部分标签监督等复杂方案先作为备选，不必在第一轮全部实现。

中孕期数据自身的训练/验证划分已由用户选定：方案A，890例去重后病例全部用于
fold=all 预训练，不设独立中孕验证/测试集；同数据监控指标不能作为泛化结论。

### Phase 3：联合评价分割、几何与临床测量

同一批早孕期病例、同一后处理、同一GT规则下比较：

**分割层** - Dice； - IoU； - 必要时HD95/ASD等边界指标。

**几何层** - Card Axis Error； - Reference Axis Error。

**临床层** - Full Angle MAE； - Median Absolute Error； - P90/P95； -
预先定义的误差阈值达标率； - 各指标N_valid。

Full Angle MAE为主评价目标。分割指标不能替代临床测量指标。

### Phase 4：分割误差与角度误差关系分析

如果出现Dice改善但Full Angle没有改善，进一步检查： -
哪些结构的分割误差影响Card方向； -
哪些结构的分割误差影响Reference方向； - 质心偏移与方向误差的关系； -
边界局部误差是否影响OBB长轴； - 不同结构对Full Angle的敏感性。

这一阶段用于决定是否需要Measurement-aware或Geometry-aware训练约束。

### Phase 5：方法改进与消融

只有在前面实验发现明确瓶颈后，才考虑： - 测量任务辅助损失； -
几何方向辅助头； - 共享Encoder与独立Decoder； - 部分标签监督； -
其他跨域迁移策略。

避免在第一轮同时引入多个新机制，导致结果难以归因。

## 4. 数据划分与评价边界

早孕期： - Retrospective 621例：五折开发，正式内部性能使用OOF结果； -
Multicenter 442例：外部测试； - Prospective 411例：前瞻测试。

外部队列只在方法和超参数冻结后进行评价，不能用于模型选择。

现有分组依据是`case_id`，患者身份尚未独立核实。实验报告应准确描述分组层级。

中孕期： - 原始905例；图像SHA256重复15组，去重后890例； -
本阶段按方案A使用全部890例做预训练，不划分独立验证/测试集； -
需先核实是否存在内部来源/设备/中心差异； -
不得假设与早孕期有病例配对。

## 5. 每次实验必须记录

建议每个实验以独立ID记录：

| 字段          | 内容                                         |
|---------------|----------------------------------------------|
| Experiment ID | 唯一编号                                     |
| 日期          | 开始/结束日期                                |
| 假设          | 本次验证的问题                               |
| 数据版本      | Manifest、Fold或中孕数据清单版本             |
| 数据哈希      | 关键输入SHA256                               |
| 模型          | nnUNetv2配置/模型结构                        |
| 初始化        | 随机初始化或中孕预训练权重                   |
| 标签映射      | 使用的类别映射版本                           |
| 训练配置      | Epoch、batch、patch、optimizer等             |
| 随机种子      | Seed                                         |
| 训练划分      | Fold与训练数据来源                           |
| 分割结果      | Dice/IoU等                                   |
| 几何结果      | Card/Reference误差                           |
| 临床结果      | Full Angle MAE及分布                         |
| N_valid       | 各指标有效样本数                             |
| 结论          | 支持/不支持/不确定                           |
| 产物路径      | 日志、权重、预测、CSV                        |
| 状态          | planned/running/completed/failed/invalidated |

## 6. 实验记录区

### E0｜早孕期nnUNetv2基线

- 状态：completed（五折训练已完成；正式结果汇总以现有 E0 产物为准）
- 研究问题：早孕期单独训练的分割和心轴角测量基线是多少？
- 数据版本：Dataset501_EarlyRetroCardiac，Retrospective 621例五折开发集
- 训练配置：nnUNetTrainer_300Epochs，2D，nnUNetPlans，300 epochs/fold
- 产物：`local/nnunet_results/Dataset501_EarlyRetroCardiac/nnUNetTrainer_300Epochs__nnUNetPlans__2d/fold_0..4`
- 说明：本任务未修改 E0 的任何数据、Plans、Fold 或权重。

### E1｜中孕期预训练→早孕期微调

- 状态：planned（中孕预训练阶段已完成，早孕微调尚未开始）
- 研究问题：中孕期预训练是否降低早孕期Full Angle误差？
- 中孕数据清单：905原始 → 890去重训练例；见 `local/mid_pretraining/data_audit/mid_case_manifest.csv`
- 标签映射：恒等保留 0–9；Label 1–9 解剖语义**已确认**（见 `docs/project/06_LABEL_SEMANTICS.md`）；仍不得与早孕 1–6 按 ID 数字强行对应（早孕 ID1=胸椎 对应 中孕 ID5=胸椎；早孕 ID6=胸腔 对应 中孕 ID6=胸腔；其余无直接对应）
- 中孕预训练配置：Dataset503_MidPregnancyCardiac，nnUNetPlansFrom501，2D，fold=all，300 epochs，随机初始化
- 中孕最终权重：`local/mid_pretraining/results/checkpoint_final.pth`
- 结果：中孕预训练已完成；早孕微调尚未启动，暂无 E1 迁移效果结论
- 结论：待后续五折微调与 Full Angle 评价

#### E1-pre｜中孕期全量预训练记录

- Experiment ID：MID-PRETRAIN-503-2D-ALL-300EP
- 状态：completed
- 原始/去重/训练例数：905 / 890 / 890
- 重复组：15组×2文件；排除15例，均保留原始文件并记录于 `mid_dedup_excluded.csv`
- 标签：0–9，共10类；1–9语义已确认（0背景/1左心房/2左心室/3右心房/4右心室/5胸椎/6胸腔/7心内缘/8未知区域（与心轴角测算无关）/9室间隔；见 `docs/project/06_LABEL_SEMANTICS.md`）。预训练时以中性占位标签训练，类别数与权重不受影响
- 网络：PlainConvUNet，3通道输入，8级，patch 768×768，batch 5
- Plans：`nnUNetPlansFrom501`（由E0 Dataset501 `nnUNetPlans` 经官方 `nnUNetv2_move_plans_between_datasets` 迁移）
- Trainer：`nnUNetTrainer_300Epochs`（相对 stock 仅 `num_epochs=300`）
- Fold：all（全部890例既训练又参与同数据监控）
- Epoch：300/300
- GPU：物理 GPU 3，NVIDIA H20-3e；进程内 cuda:0
- 训练时长：约2.81小时（300轮 epoch 计时合计）；平均33.71秒/轮
- 同数据监控：Mean foreground Dice 0.9784 / IoU 0.9581；**不得作为独立泛化或临床结论**
- 权重：`local/mid_pretraining/results/checkpoint_final.pth`，SHA256 `df94a1d9aac1557a50d63856d684ef236508b45731dbcfd3479c85493314cd9f`
- 日志与配置：`local/mid_pretraining/results/`、`local/mid_pretraining/experiment_config.json`
- E0兼容性：382个非分割键名称/形状全部一致；仅14个 `.seg_layers.` 因7类 vs 10类不同，官方加载器会跳过并重新初始化

### M1｜Measurement-aware 双轴辅助监督

- 状态：archived（五折 × 300 epoch 完成，评价与统计完成）
- 研究问题：在 E0 分割 decoder 末端加 Card/Reference 双角度辅助头，能否降低 Full Angle 误差？
- 结论：内部显著变差（vs E0 +0.181°，vs E3 +0.168°），外部不显著；辅助头因 GAP 退化为近常数预测器
- 归档：`experiments/M1_measurement_aware_dual_axis/`；原始产物保留在 `local/m1_measurement_aware/`，未修改

### M1.1｜Spatial-preserving 双轴辅助监督

- Experiment ID：M1.1
- 状态:archived(五折 × 300 epoch 完成,正式评价与辅助头分析完成)【2026-12-02 更正:此前本日志误记为 prepared,实际五折训练与评价均已完成,以 `experiments/M1_1_spatial_dual_axis/report.md` 为准】
- 研究问题：把辅助头 `AdaptiveAvgPool2d(1)` 换成 `AdaptiveAvgPool2d((4,4))`，其余完全不变，能否修复 M1 的辅助头常数化失效？
- 唯一改动：辅助头池化 `1×1 → 4×4`；Flatten 后 FC 输入 `32 → 512`；辅助参数每头 `66 → 1026`
- 保持不变：双轴任务与标签、loss 类型/权重/归一化、主分割网络与分割头、数据、Fold、Plans、300 epoch、随机种子与初始化方式
- 初始化：scratch，不加载 E2/E3/M1 权重
- 验证：21 项 CPU 单测通过；GPU 3 smoke（1 个缩短 epoch）通过；backbone 与同种子 M1 逐张量一致，分割输出一致；辅助输出不再为常数
- 代码：`experiments/M1_1_spatial_dual_axis/`
- 产物目录：`local/m1_1_spatial_dual_axis/`（`run_m1_1_5fold.sh`、`smoke_m1_1.py`、`smoke/smoke_report.json`）
- GPU：物理 GPU 3（smoke 时该卡有他人约 13 GB 进程，剩余显存充足，未抢占）
- 结果(五折):内部 OOF 621 例 M1.1 Full MAE 3.700 / Card 3.155 / Ref 2.603 / Dice 0.9329;与 E0/E2/E3/M1 的 Full Angle 配对 Bootstrap 95% CI **全部跨 0**(内部对 E0 +0.061 [−0.106,+0.248];外部对 E0 −0.021 [−0.164,+0.153])。**辅助头本身**单独预测 Card 角 MAE 约 4.40°(内部)/4.25°(外部),r≈0.97–0.99,证明 4×4 池化确实修复了 M1 的常数化失效;但辅助头比 mask 几何更差(Card +1.24°、Ref +1.63°、Full +1.90°),且不参与推理,故临床终点无改善。
- 结论:辅助头"能学到方向"但"不改善 Full Angle";mask 几何仍是更好的估计器。仅探索性观察到 Po 尾部辅助头 P95(15.1°)优于 mask(26.7°),n 小未验证。
- 归档:`experiments/M1_1_spatial_dual_axis/report.md`;原始产物保留在 `local/m1_1_spatial_dual_axis/`,未修改

### JT-C / JT-J / JT-J-Balanced｜跨孕期联合训练（共享 Encoder）

- Experiment ID:JT-fold0(仅 Fold 0)
- 状态:archived(**仅 Fold 0**;三组各 300/300 Epoch 完成,公开评价与配对统计完成;Fold 1–4 未启动)
- 研究问题:用中孕期数据做联合训练,共享 encoder 是否改善早孕期 **Full Angle** 测量?若否,是否只是中孕分支梯度过强?
- 架构:`JTPlainConvUNet` = 共享 encoder(E1-pre)+ 独立 `early_decoder`(7 类)与 `mid_decoder`(9 类);一个 early batch 配对一个 mid batch,**每对一次 `optimizer.step()`**;Early Loader 定 epoch 长度,Mid Loader 循环
- 中孕标签映射:raw 0–7 → 0–7;raw 9 → 8;raw 8 → ignore 255(不监督);见 `experiments/JT/jt_labels.py`
- 三组唯一变量:JT-C(中孕分支不更新,Loss=`L_early`)→ JT-J(`+1.00·L_mid`)→ JT-J-Balanced(`+0.37·L_mid`)
- 数据:Early `Dataset501` fold_0(496 train / 125 val);Mid `Dataset503` fold=all(890);Fold/GT/几何/E0 冻结版本,未重新生成
- 训练:300 epoch,250 iter/epoch,50 val iter,batch 5,patch 768²,nnU-Net stock SGD(lr 1e-2, poly, wd 3e-5);三组优化器状态各自独立初始化
- 初始化:`local/phase0/jt_formal_init/fold_0_init.pth`,SHA256 `0a31e8629bd462f5bbf3ef3821fc3cf66561b5e2f2ba2943e59c97fccd0c82a3`(408 tensors;encoder+两 decoder 全量);**未使用 JT-C 训练后权重或 smoke checkpoint**
- 选模:仅 Early Validation **EMA Pseudo Dice**;中孕验证与外部数据均不参与
- 完成情况(DONE, exit 0):JT-C 2026-11-30 11:50:52→13:48:18;JT-J 14:34:57→23:59:25;JT-J-Balanced 2026-12-01 01:20:19→10:23:11(GPU 3)
- 结果(Fold 0, n=125, 0 例测量失败):Full Angle MAE **JT-C 3.580 / JT-J 3.725 / JT-J-Balanced 3.763**;Card 3.341 / 3.577 / 3.429;Reference 2.292 / 3.002 / 2.905;Dice 0.9359 / 0.9337 / 0.9351;HD95 9.889 / 10.485 / 10.271
- 统计:全队列配对 Bootstrap 95% CI **全部跨 0**,三组不可区分,点估计偏向 JT-C;Ne(n=115)中 Balanced−JT-C Full = +0.241 [+0.009, +0.476](CI 排除 0);Po(n=10)仅探索性。配对 Bootstrap 参数:10000 次重采样、seed 42、`default_rng`、95% 百分位 CI(源 summary 未含这两个字段,取自此前评价记录,并由病例级数据逐位复现 48/48 条 CI 确认)
- 机制诊断:组间差异由一个 ID1(胸椎)分割失败病例主导(该例 ID1 Dice 0.000→参考轴旋转约 90°;反事实重建误差 13.1° vs 观测 88.2°;排除后三组差距 ≤ 0.17°)。梯度探针:encoder 上 early/mid 梯度平均余弦 ≈ −0.016,Mid 范数约 2.7×(深层 3–5.6×)
- 结论:**Fold 0 上联合训练未带来临床测量收益;0.37 降权未改变早孕任务结果。仅单折,不是五折或泛化结论。**
- 归档:`experiments/JT/`(report.md、config.json、metrics/、checkpoints_sha256/、代码与脚本、tests/);原始产物保留在 `local/phase0/jt_formal/` 与 `local/phase0/jt_eval_best/`,未修改

### CA-3|Card Axis 几何研究阶段性综合(Synthesis)

- 状态:archived(纯离线整理,未训练、未推理、未重跑实验)
- 内容:汇总 CA-1/CA-2/P0/P1/P2,给出三条独立证据——换几何估计器无效;换完美分割也接近无效;区域间空间关系不携带可用方向信息——得出结论:**约 3° 的 Card 残余误差主要来自几何定义层面,而非分割质量。**
- 归档:`reports/card_axis_geometric_research_synthesis_v1.md`

### CA-4|整体心脏形态方向(Whole-Heart Morphology,GT Mask)

- 状态:archived(纯离线,GT Mask 125 例)
- 结果:Union OBB 3.377°(不显著);Union Contour PCA 28.480°、Union PCA 45.234°、Union DT-weighted PCA 55.265°(全部显著更差)。**四个候选全部未达 CA-3 设定的成功条件(<2.0° 且 CI 上界 <3.0°),按终止规则不再扩展整体形态方法。**
- 归档:`reports/card_axis_whole_heart_morphology_v1.md`

### P0/P1/P2|区域间空间结构(共享边界、GVD、GT–Pred 一致性)

- 状态:archived(纯离线,GT/Pred Mask,Fold 0 125 例)
- P0:ID4/ID5 共享边界在 GT 仅 **2/125(1.6%)** 存在,特征不存在,路线终止。
- P1:距离等距轨迹(GVD)125/125 可提取且 GT–Pred 高度一致,但方向与 OBB 无差异(+0.245°,CI 跨 0),全局法线 82°,不可用。
- P2:GVD 的 GT–Pred 一致性指标与 Card 误差几乎无关(最佳 AUC 0.625),不可作质量代理。
- 归档:`card_axis_shared_boundary_feasibility_v1.md`、`card_axis_gvd_feasibility_v1.md`、`card_axis_gvd_consistency_vs_error_v1.md`

### M01–M05|Card Axis 几何后处理研究系列

- 状态:archived(全部纯 CPU 离线,无训练、无推理;除 M02-V 为 496 例独立验证外,其余为 Fold 0 125 例;OBB 冻结基线 3.016°)
- M01 Radon:投影方差 16.177°、投影峰值 22.061°,显著更差;逐区域 Radon 3.027°≈OBB。**联合投影不恢复医生 Card 轴。**
- M02 Broken-shape Fourier c2:4.445°(相对 OBB +1.429°,显著更差);M02-V 在 496 例独立验证上复现"更差"。
- M03 Component-resolved Fourier:机制结论——联合 c2 是"两个近反平行大项相减后的残差",无可用可靠性判据。
- M04 多组件边界方向(Rosin–Žunić,`w=P`):3.458°,与 OBB 双角相关 0.982,**无独立信息**。
- M05 高阶弦投影 N=2:3.683°,与 N=1 双角相关 0.9994,`G4` 近似 `G2` 的单调变换。
- 归档:`card_axis_radon_transform_v1.md`、`card_axis_broken_shape_fourier_v1.md`(+`_validation_v1.md`)、`card_axis_component_resolved_fourier_v1.md`、`card_axis_multicomponent_boundary_orientation_v1.md`、`card_axis_higher_order_chord_projection_v1.md`
- 统一结论:**所有"换几何估计器/换投影/换频域表示"的变体都撞在同一约 3° 的地板上,因为它们都在估计"可见团块的形态方向"。该路线正式关闭。**

### S1|潜在室间隔方向推断(Septum-aware Latent Anatomical Direction Inference)

- 状态:**planned / not trained。** 已完成文献综述、研究方案、R0-0、R0-2 与 R0-1;R0-3/R1 未启动。**未训练、未推理。**
- 科学问题:当早孕室间隔难以直接识别时,能否从左右心脏区域的可见形态与空间关系,恢复医生所定义的、具室间隔解剖意义的方向?
- 与 M1/M1.1 的关系:M1.1 已证明"角度可学(辅助头 4.4°)但旁支不改善 Full Angle"。S1 要求输出**具备空间结构**且**可被几何后处理消费**,不是再挂一个全局向量辅助头。
- 前置实验(R0,纯 CPU):R0-2 中孕 ID9 室间隔几何稳定性(审计后调整为优先);R0-1 GT Mask 上"潜在间隔带"几何可辨识性;R0-3 数据可行性审计。
- 监督缺口(2026-12-03 R0-0 审计更正):中孕 ID9 并非"从未监督"——E1-pre(10 类之一)与 JT-J(raw 9→训练类 8,恰为纯室间隔)都做过独立分割监督;真实缺口是 ID9 **从未作为几何/方向量使用**。见 `reports/card_axis_id9_supervision_provenance_v1.md`。
- **R0-2 结果(2026-12-03,纯 CPU):** 890 例中孕 ID9 几何稳定性审计完成。95.4% 病例在 PCA/OBB/骨架-TLS 三种估计下两两差 ≤5°;边界 ±1–2px 扰动下 PCA 最稳(最大 2.02°),OBB 最不稳(最大 13.05°);22% 病例有末端折钩、中段本身几乎不弯(中段局部 P90 中位 5.4°)。**结论:ID9 适合作为"位置先验 + 条带宽度先验"来源,不适合作为单一无歧义方向目标。** 见 `reports/card_axis_id9_geometry_stability_v1.md`。
- **R0-1 结果(2026-12-03,纯 CPU):** ID6 有限宽度走廊审计完成。B_r = ID6 ∧ D4≤r ∧ D5≤r 在 r=9.39/18.78/28.17 时位于两心之间的比例中位为 76.7%/55.0%/41.4%——半径增大后区域沿两心外侧轮廓环绕。三档半径 × 4 候选（PCA/OBB/骨架/骨架中段）**无一同时满足四条预注册判据**；唯一统计显著的 r=18.78 骨架中段（2.24°，ΔMAE −0.66° [−1.19,−0.09]）与 OBB 轴向差中位仅 1.09°，非独立信息。**mask-only 潜在间隔带路线终止。** 见 `reports/card_axis_latent_corridor_feasibility_v1.md`。
- **R0-1 独立验证(2026-12-03):** 冻结候选在 Fold 0 可精确重放(2.243°),但独立队列表现不一致:回顾性 Fold 1–4 Skeleton-mid 2.317° vs OBB 2.795°(Δ −0.478° [−0.704,−0.271]),多中心 3.010° vs 3.370°(Δ −0.360° [−0.584,−0.143]),前瞻性 2.864° vs 2.818°(Δ +0.046° [−0.275,+0.448])。同源性与队列异质性进一步支持终止 mask-only 路线。见 `reports/card_axis_latent_corridor_validation_v1.md`。
- 终止条件:若 R0-1 最优候选 Card MAE ≥3.0° 或与 OBB 轴向差中位 <2°,则 H1 证伪,整条路线终止。

### Phase 13｜Card Axis / Reference Axis 与 Full Angle 评价体系重构

- 状态:archived(结果审计与统计整理;未训练、未推理、未重算几何、未改 GT/Fold/Manifest/checkpoint)
- 研究问题:统一并核对 Card Axis、Reference Axis 与 Full Angle 的评价对象、样本分母、聚合口径与医生对照,解释历史数值差异。
- 结果:E0 内部 621 例为严格 OOF;OOF/external Full Angle MAE 3.639°/3.739°;Val/External Card 3.088°/2.906°、Reference 2.575°/2.701°,均与既有冻结汇总一致。医生缓存仅含 Full Angle,未做 Card/Reference 语义分配,故医生单轴误差记为不可计算。
- 结论:三类指标不得混排;Train 行保持 NA;医生个体平均与组共识分表报告;Po 小样本仅作描述。归档:`reports/card_axis_reference_full_angle_evaluation_rebuild_v1.md`;病例级产物留在 `local/phase13/`,不入 Git。

### Phase 14｜Skeleton-mid Full Angle 改善及阳性病例失败分析

- 状态:archived(只读冻结缓存;未训练、未推理、未调参、未修改历史结果)
- 研究问题:在冻结 Reference Axis 与同一 Full Angle 公式下,Skeleton-mid Card 是否优于 OBB Card,以及 Po 失败与分割、几何、医生分歧的关系。
- 结果:全体 1474 例 Full Angle MAE 3.70°→3.14°,配对 ΔMAE −0.56° [−0.70,−0.42];Ne 1405 例 −0.54° [−0.66,−0.43];Po 69 例 7.17°→6.28°,Δ −0.89° [−2.42,+1.08] 不显著。外部 Po 19 例均值差 −0.31° [−4.63,+5.93]。两种 AI 方法优于普通医生个体平均,但未优于九医生组共识(4.75°)。
- 结论:Skeleton-mid 为冻结缓存上的诊断性对照,不是已批准的正式 Card 方法;前瞻 Po 受单例骨架异常影响,不能外推为稳定疗效。归档:`reports/card_axis_full_angle_positive_failure_analysis_v1.md`;病例级表与匿名图留在 `local/phase14/`,不入 Git。

### Phase 15｜Skeleton-mid 失败病例归因

- 状态:archived(只复用冻结缓存;未训练、未推理、未调参、未修改历史结果)
- 研究问题:定位前瞻 Po Skeleton-mid 恶化的病例级机制,并比较 AI 与高年资医生个体平均/组共识的差距。
- 结果:前瞻 Po 11 例中单例配对差 +49.12°,单独贡献 +4.47° MAE(占总体配对差 145%);移除后其余 10 例配对差 −1.53°。该例 Pred 走廊骨架 1→2 个连通分量、分叉 2→6,Pred ID4 亦出现 2 个分量;Skeleton-mid 与 GT 相差 57.83°,而 OBB 仅差 4.51°。Ne 的改善为分布性:全体 Ne −0.54°,外部 Ne −0.52°。
- 结论:失败主轴是 Card 骨架拓扑/中段提取异常与分割碎片,而非总体 Dice;Skeleton-mid 不应无条件替换 OBB。归档:`reports/card_axis_skeleton_mid_failure_case_audit_v1.md`;病例级表与匿名图留在 `local/phase15/`,不入 Git。

### 2026-12-04｜Phase 16、Phase 17 与后续可行性研究归档摘要

- 状态:archived(仅复用已有结果与公开报告;未训练、未推理、未重算历史指标)
- Phase 16:全队列 Pred ID4/ID5 多连通 38/1474,Po 综合拓扑异常 25/69;Po 多连通组 Card OBB MAE 20.82°、非多连通组 5.11°,支持 Po 碎片/骨架质量门假设,不支持全局重训或阈值搜索。归档:`reports/card_axis_pred_mask_topological_quality_audit_v1.md`。
- Phase 17 / M06:GT 1474 例上 M06-A Tensor Voting 3.722° vs OBB 2.993°,方向相关 0.997;M06-B 无连续内中轴链,M06-C 未达 coherence≥0.30,SCF 未实施。未形成独立 Card 估计器。归档:`reports/card_axis_M06_cross_domain_methods_v1.md`。
- 历史方法审计:只读复核 CA/P/M/M1/Skeleton 证据,区分实现错误、原论文不一致、对象不成立、局部价值与证据不足;不能统一归为“实现不好”。归档:`reports/card_axis_historical_method_audit_v1.md`。
- DMA-01:OBB 依赖 ID4/ID5 两侧共同延展,两侧方向冲突是主要失败信号;Skeleton-mid 是局部纠错而非独立方向源,两者误差相关约 0.49、轴差中位 1.34°。归档:`reports/card_axis_dual_geometry_mechanism_audit_v1.md`,复盘脚本:`scripts/analyze_dual_geometry_mechanisms.py`。
- M-Bridge:中孕 ID9 是位于两心室之间、沿单侧心室长轴延展的间隔条带;空间位置最稳定,形状可作弱先验,方向只能作次级假设,不能证明“ID9 方向 = Card 轴”。归档:`reports/card_axis_mid_to_early_anatomical_prior_v1.md`。
- CSAP-A M0:条件方向先验未超过简单两侧长轴平均(A 6.58° vs 4.35°,B 4.89° vs 2.85°;配对差 +2.23°/+2.03°,95% CI 均不含 0),已按预设标准停止,不进入早孕迁移。归档:`reports/card_axis_csap_m0_predictability_v1.md`。
- BFA-0:早孕相向片段覆盖中位约 7%、最大连续片段中位 2 px;BFA 2.82° vs OBB 2.99° vs Skeleton-mid 2.67°,前瞻未改善,已按预设标准停止。归档:`reports/card_axis_bfa0_boundary_facing_feasibility_v1.md`。
- 汇总索引:`reports/experiment_archive_index_v1.md`。当前阶段为历史实验归档,等待整体研究路线重构;病例级产物全部保留在 `local/`,不入 Git。

### 2026-12-05｜Phase C1 原始超声图像信息可行性（归档摘要）

- 状态:archived(纯 CPU、只读;未训练、未推理、未调参、未修改 GT/Fold/Manifest/checkpoint 或历史报告)
- 研究问题:分割原图中的灰度局部方向(多尺度结构张量)能否直接估计 Card Axis,或修正 OBB / Skeleton-mid,并改善 Full Angle?
- 数据:回顾性 621 例(OOF;Ne 571/Po 50);冻结 Reference 为 ID6→ID1 质心连线;E0 Pred Mask 与图像逐例尺寸一致;未使用 axis JPG/TAR/GT 端点构造 ROI。
- 结果:图像直接估计最佳 ROI 的 Card MAE 21.27°、Full MAE 14.98°,显著差于 OBB(Card 3.088°、Full 3.639°)与 Skeleton-mid(Card 2.628°、Full 3.015°)。C2 图像修正 OBB 后 Full MAE 3.873°,相对 OBB +0.234° [+0.143,+0.322];C3 图像修正 Skeleton-mid 后 Full MAE 3.176°,相对 Skeleton +0.161° [+0.085,+0.237]。Fold 0 与 Fold 1–4 方向一致;图像修正一旦触发即平均变差。
- 结论:停止“灰度结构张量作为 Card 独立方向源或 OBB/Skeleton 几何修正器”路线;不进入 C2 模型开发。Skeleton-mid 在本回顾性 OOF 口径下优于 OBB,但仍仅为诊断性对照。归档:`reports/card_axis_image_information_feasibility_v1.md`;脚本:`scripts/35_image_information_feasibility.py`;病例级产物留在 `local/phase_c1_image_information_feasibility/`,不入 Git。

### 2026-12-05｜Card S2-1 病例级自适应走廊半径（归档摘要）

- 状态：archived（纯 CPU、只读；未训练、未推理、未调参；未修改 GT/Fold/Manifest/checkpoint 或历史报告）
- 研究问题：将 Skeleton-mid 的固定走廊半径 18.78 px 改为病例级 `r_i = 2·g_i`（`g_i` 为 E0 Pred Mask 上 ID4 与 ID5 前景像素的最近欧氏距离），能否稳定改善 Full Angle？
- 历史定义：18.78 px 来自 Phase 10 的 2× 中位 ID4–ID5 最近像素间距；`g_i` 的精确定义可恢复，但病例级历史值未持久化，本轮在 Pred Mask 上按同一定义重算。固定半径重算与冻结 Skeleton-mid 逐例一致（最大差 3.6×10⁻¹⁵°）。
- 结果：611 个三方法均有输出的同病例配对样本上，OBB Full MAE 3.463°、固定 Skeleton-mid 2.817°、自适应 2.834°。自适应相对固定：Full +0.017° [−0.046,+0.083]、Card +0.090° [+0.025,+0.157]；五个 Fold 差值方向不一致。有效输出为 611/621（98.39%）；10 个无输出病例均为 `g_i=1 px`、`r_i=2 px` 的极小走廊。
- 结论：自适应半径未稳定改善固定 Skeleton-mid，记录阴性结果并停止 2.0 以外的比例搜索；自适应仍优于 OBB（Full −0.629° [−0.811,−0.449]），保留 OBB 与固定 Skeleton-mid 两个基线。归档：`reports/card_axis_adaptive_radius_v1.md`；脚本：`scripts/36_card_axis_adaptive_radius.py`；病例级产物留在 `local/card_axis_adaptive_radius/`，不入 Git。

### 2026-12-05｜Card S2-2 多尺度骨架路径持久性（归档摘要）

- 状态：archived（纯 CPU、只读；未训练、未推理、未调参；未修改 GT/Fold/Manifest/checkpoint 或历史报告）
- 研究问题：六个预先固定尺度（4.695/9.39/14.085/18.78/23.475/28.17 px）下持续存在的 Skeleton-mid 路径，能否比固定 18.78 px 更准确？相邻尺度中段路径采用 2 px 容差、双向覆盖均 ≥50% 判定匹配，并要求轨迹包含 18.78 px、至少持续 3 个尺度。
- 结果：617 个共同有效病例上，OBB Full MAE 3.567°、固定 Skeleton-mid 2.925°、多尺度 2.850°。多尺度相对固定：Full −0.075° [−0.122,−0.031]、Card −0.045° [−0.091,−0.002]；337 例改善、280 例变差，移除绝对变化最大的 10 例后仍为 −0.060°。五个 Fold 点估计均为改善，但仅 Fold 0 单独显著。
- 覆盖：固定 Skeleton 621/621，多尺度 617/621（99.36%）；4 个无输出病例（Ne 1/Po 3）的固定 Full 误差平均 16.94°、中位 16.38°。路径匹配在 9.39 px 以上稳定（95.8%–99.4%），4.695–9.39 px 仅 44.5%，4.695 px 单尺度可输出率 29.31%。
- 结论：虽然可输出病例的 MAE、P95 与严重失败率均有小幅改善，但覆盖率低于固定 Skeleton-mid，按预设标准**终止多尺度持久性路线**，不作为外部验证候选；不影响 S2-3 曲率约束路径研究。归档：`reports/card_axis_multiscale_persistence_v1.md`；脚本：`scripts/37_card_axis_multiscale_persistence.py`；病例级产物留在 `local/card_axis_multiscale_persistence/`，不入 Git。

### 2026-12-05｜Card OLG-0 Orientation-Lifted Geodesic 可行性审计（归档摘要）

- 状态：archived（**DONE**，20 例 CPU 可行性审计完成；未训练、未推理、未使用 GPU；未使用医生角度、GT Mask、GT 端点或原始超声；未修改 GT/Fold/Manifest/checkpoint 或历史报告）
- 研究问题：忠实实现联合二维位置、局部管状尺度与 180° 周期局部方向的四维 Eikonal / Fast Marching，并检验 Pred Mask 能否产生可辨别、可实际利用的方向—尺度响应。
- 数据与输入：Retrospective 621 例 E0 五折 OOF 中按 UID 排序确定性选取 20 例，每折 2 Ne、2 Po；唯一空间输入为 E0 Pred Mask，冻结走廊为 `(mask == 6) & (D4 <= 18.78) & (D5 <= 18.78)`；Binary 与 SDF 两个标量场分开运行。
- 工程结果：自动端点成功 **19/20**，失败 1 例（Fold 1 Po，`no_exact_corridor_line_intersection`），未人工补救。19 个可运行病例上 Binary 与 SDF 均得到有效路径；单例 FMM 中位 **0.98 s**、整例中位 **1.11 s**、峰值内存 **273 MB**。
- 机制结果：19 条 Binary 路径的局部尺度变化次数中位 **0**、局部方向变化次数中位 **0**；4D 提升未表现出预期的尺度/方向自适应，当前实现实际退化为固定尺度、固定方向切片上的二维走廊路径。OLG 中段 TLS 与固定 Skeleton-mid 的轴差中位 **0.40°**（16/19 <5°），与 OBB 为 **1.40°**；路径两心间比例中位 **63.4%**，但 6/19 低于 50%，外轮廓环绕问题仍在。
- 自检与披露：合成方向、常数速度与 θ=180° 周期自检通过；4D 常数速度对角距离约 **11.4%** 一阶离散误差已在报告中明确披露，绝对到达时间不解释为物理距离。
- 科学结论：OLG-0 **未计算 Card MAE 或 Full Angle MAE**，因此不能声称 OLG 改善或恶化了 Card Axis 性能；当前实现未证明预期的四维动态优化机制，外轮廓环绕未解决，**不建议直接进入 621 例正式实验**。这仅归档当前实现与可行性结果，**不宣称整个 Orientation-Lifted Geodesic 方法在 Card Axis 上无效**；“未形成独立方向源”不是终止该方法的充分理由，项目主终点仍是严格配对下的 Card Axis MAE。
- 状态边界：OLG-0 为 DONE；当前实现不进入正式 621 例评价；OLG-1 暂不启动；OLG-2 不启动。未来若重新研究，必须先提出可验证的性能改善假设，不能直接扩大当前实现的数据量。
- 归档：`reports/card_axis_orientation_lifted_geodesic_feasibility_v1.md`；脚本：`scripts/38_card_axis_orientation_lifted_geodesic.py`、`scripts/38_olg_fmm4d.cpp`；病例级表、自检、配置及 19 张匿名面板图留在 `local/card_axis_orientation_lifted_geodesic_feasibility/`，不入 Git。失败病例 `case_07` 因端点提取失败没有面板图，与 19/20 端点成功一致。

## 7. 结果解释规则

- Dice提升、Full Angle MAE不变：不能宣称临床测量改善。
- Dice下降、Full Angle
  MAE下降：需要分析是否关键几何结构更准确，并检查其他风险。
- Card改善、Reference不变：需要判断Full Angle是否随之改善。
- 只有某一外部队列改善：需分析队列差异，不得据此反向调参。
- N_valid变化：必须显式报告，不能用不同分母的MAE直接比较。

### R1-B / R1-C｜中孕期选择性解剖监督（DONE，STOP）

- Experiment ID：R1-B（Target-only，`Dataset504_R1TargetOnly`）、R1-C（Target+Context，`Dataset505_R1TargetContext`）
- 状态：**DONE，研究结论 STOP**。B/C 中孕均训练 300 epochs；早孕原始 Fold 0–4 各 300 epochs；B/C 五折 checkpoint_best/final 完整，退出码 0。未修改历史 checkpoint。
- 标签定义（冻结）：B 将原始 0,1,2,3,4,7,9→0、5→1（胸椎）、6,8→2（胸腔）；C 保留 1–7，6,8→6（胸腔）、9→8（室间隔）。两组均无 Ignore。**原始 ID8 并入中孕 ID6 胸腔是操作性合并，不是解剖学结论；R1 的“胸腔监督”实际是 ID6+ID8，不能解释为 ID6 单独监督。** 详见 `experiments/R1_selective_supervision/README.md`。
- 评价协议：A/B/C 统一；Retrospective OOF 使用各 Fold epoch-300 验证 Mask；Multicenter/Prospective 使用五折 `checkpoint_best.pth` ensemble、无 TTA；冻结 `manual_ref_axis` 与 180° 周期误差。A 基线复算与 E3 正式结果一致（Internal Ref MAE 2.4038°、Full MAE 3.6472°）。
- 主要 Reference 结果（MAE）：Retrospective A/B/C = 2.4038/2.5066/2.5785°；Multicenter = 3.3115/3.2365/3.2526°；Prospective = 2.5040/2.5319/2.5313°。
- 统计：九个主要配对比较（B−A、C−B、C−A × 三队列）95% CI **全部跨 0**，Holm 校正后均不显著。B−A 内部 +0.1028°、Multicenter −0.0749°、Prospective +0.0279°；C−B 为 −0.0617°、+0.0160°、−0.0005°。方向不一致，不能宣称稳定收益。
- 次要观察：C 相对 B 的 Full Angle 在 Multicenter −0.1748° [−0.3651,−0.0102]、Prospective −0.1155° [−0.2267,−0.0046]；但 C−A 的 Full Angle 均跨 0，不能转化为相对历史基线的稳定优势。C 消除了 Retrospective 1 例 ID1 完全丢失，但外部 4–5 例共享 ID6 最大连通域错误仍在。
- 结论：**B、C 均未在正式 Reference Axis 终点获得稳定收益；终止类别监督范围研究，不再调参。** 保留全部代码、checkpoint 与病例级评价结果。
- 归档：`reports/r1_selective_supervision_report_v1.md`；代码 `experiments/R1_selective_supervision/`；病例级结果 `local/r1_selective_supervision/evaluation/`（不入 Git）。后续研究方向转入 ID6 胸腔定位机制（见下一条与 `reports/early_thorax_ID6_localization_audit_v1.md`）。

### ID6-R0｜早孕 ID6 胸腔定位机制审计（DONE，纯 CPU）

- 状态：**DONE，archived**。只读已有 R1 预测 Mask 的病例级 CSV 与 endpoint diagnostics；未训练、未推理、未改 GT/Fold/Manifest/checkpoint。
- 主要发现：ID6 并非全局分割失败。三队列 ID6 Dice 0.95–0.96、IoU 0.91–0.93，无 ID6 完全缺失。Multicenter 存在 4–5 例 **ID6 最大连通域错误切换**，均为区域合并/面积膨胀（预测面积约 GT 的 2.0–2.6 倍），质心偏移 450–700 px，Reference 误差 9–59°；剔除这些病例后 Multicenter Ref MAE 由 3.24–3.31° 降至 2.75–2.78°，接近该队列 GT 几何地板 2.774°。Retrospective 为另一种罕见机制：最大连通域正确但质心漂移/面积膨胀（2 例 >50 px）；Prospective 无严重 ID6 拓扑失败，残差主要由 Mask 与 `manual_ref_axis` 的几何地板（2.793°）贡献。
- 端点替换：Multicenter 中 GT ID6 + Pred ID1 将 MAE 降至 ~2.79–2.83°，接近 GT 地板；Pred ID6 + GT ID1 仅小幅下降 → ID6 是更明显的模型侧端点限制。Retrospective/Prospective 无稳定单端点主导；端点贡献不可相加。
- 与 E2 关系：E2 的 5 例 Multicenter 严重负迁移与 R1 共享 ID6 flip 属于**同类机制**（ID6 Dice 仅中度下降、面积合并、质心大偏移、ID1 相对稳定）；但 E2 报告已将病例匿名化为 EXT-W01…W05，当前只读输入中没有可一一对应的 UID，故“同机制”有证据，“同病例”仍是未解决问题，不作假设。
- 下一方向：先做纯几何、单变量的 ID6 最大连通域合理性门控（G1），仅用 Retrospective 冻结规则，Multicenter/Prospective 独立验证；不通过再单独测试 ID1 空间锚定（G2）。不同时修改网络/Loss/增强/后处理。
- 归档：`reports/early_thorax_ID6_localization_audit_v1.md`；脚本 `scripts/40_id6_localization_audit.py`；病例级审计产物在 `local/id6_localization_audit/`（不入 Git）。

### ID6-G1｜ID6 最大连通域面积合理性门控（DONE，无效，STOP）

- 状态：**DONE，archived；G1 判定无效，终止该规则。** 纯 CPU、只读已有 A/B/C 预测 Mask；未训练、未推理、未使用外部 GT 定阈值、未引入 ID1 空间锚定或形状判据。
- 规则：Retrospective GT ID6 最大连通域归一化面积（component_area / image_h×w）。Retrospective 按 Fold 交叉拟合 Q05/Q99（其余四折），Multicenter/Prospective 用全部 621 Retrospective GT 的固定 Q05=0.114627、Q99=0.366207。预测最大连通域 >Q99 才触发；在其余连通域中选面积最大且落在 [Q05,Q99] 的候选；无候选则保留原始结果并标记无法修正。
- 结果：A/B/C 各 1,428/1,426/1,428 例未触发；触发 46/48/46 例，全部为 `triggered_unrepairable`；**成功替换 0 例、Reference 改变 0 例**。三队列 × 三方法 Raw 与 G1 的 MAE、MedAE、P95、Acc@5/7、Invalid 数完全一致；Bootstrap G1−Raw 全部为 0.0000°、CI [0,0]。
- 关键失败原因：ID6-R0 的“面积 2.0–2.6× GT”指 **ID6 总预测面积**；Multicenter 4–5 例严重病例的总场膨胀，而最大单连通域仅约 0.13–0.22 归一化面积，低于 Q99 0.366，因此 G1 不触发。G1 触发的病例与 R1 最大连通域选择错误集合交集为 0；触发病例几乎都是单连通域、位置基本正确的“整体偏大胸腔”，没有第二候选可供替换。
- 后续修正（ID6-F0，2026-12-06）：严格组件/GT 重叠分析显示，此前“多碎片合并场”的概括不够准确。真实机制是 **远端假阳性组件累积并抢占最大连通域**；GT 胸腔主体通常仍完整存在于另一组件，并非胸腔本身碎成多片。见本节下方 ID6-F0 与 D-057。
- 结论：**G1 对真实失败机制无效且无替换能力；停止该规则，不再调 Q99、不加形状/位置/ID1 判据。** 若继续，应研究 **ID6 总预测场的空间合理性/碎片合并**，而不是单连通域选择；G2（ID1 空间锚定）作为独立的下一假设，须重新预注册，并先验证多碎片场景下能否重建胸腔。
- 归档：`reports/early_thorax_ID6_G1_feasibility_v1.md`；脚本 `scripts/41_id6_g1_component_gate.py`；病例级结果在 `local/id6_g1/`（不入 Git）。

### HET-PSM｜中孕期层次预训练（Side Membership）→ 早孕期 Encoder-only 迁移

- Experiment ID：HET-PSM（B1 中孕期预训练 + B2 早孕期五折微调）
- 状态：archived（B1 300/300；B2 五折 × 300 epoch 完成；评价与统计完成）
- 研究问题：中孕期加左右侧成员辅助监督（`L_seg + 0.1·L_side`），其 encoder 迁移到早孕期后，能否优于 E0（scratch）与 E3（纯 encoder 迁移、无 side 监督）？
- 方法：B1 在 decoder 末端特征加 `1×1 Conv(32→2)` side 头（ID1,2→Left；ID3,4→Right；其余掩码），MaskedBCE；B2 仅迁移 encoder（256 项/64 张量），decoder 与 7 分割头全新，严格沿用 E3 transfer 规则。数据/Fold/Plans/GT/几何/评价协议与 E0/E3 一致。
- 结果（Full Angle MAE，度）：Internal 621 例 E0/E3/HET-PSM = 3.639/3.647/3.636；External 853 例 = 3.739/3.693/3.648。
- 统计：Paired Bootstrap（10000，seed42，95% CI）full_error Δ 全部跨 0（Internal −0.011/−0.003；External −0.045/−0.091，vs E3/vs E0），**无统计学显著优势**。
- 失败病例：Internal 1 例 Reference Axis 失败（保留未删），External 无；有效配对 620 / 853。
- 归档：`experiments/HET_PSM/`（report.md、config.json、results/）；原始产物保留在 `local/het_psm/`，未修改 E0/E1/E2/E3/M1.1。

### JT-C-ScaleAug｜小目标尺度增广（Fold 0）

- Experiment ID：JT-C-ScaleAug
- 状态：archived（Fold 0 300/300 epoch，exit 0，评价完成）
- 研究问题：训练集 ID1 面积中位 8203 px，而 Fold 0 最困难验证病例仅 1804 px。默认 `SpatialTransform` 的 scaling 下限 0.7 是否不足以覆盖"典型训练病例缩小到小目标尺度"的情形？扩大缩放范围能否改善 ID1 与最终测量？
- 方法：以 JT-C 为唯一对照，新 Trainer `nnUNetTrainer_JTCScaleAug`。**唯一改动**是 `SpatialTransform.scaling`；`p_scaling=0.2`、`p_synchronize_scaling_across_axes=1`、网络、Loss、优化器、300 epoch、fold_0_init.pth、Early EMA 选模、评价管线全部不变，仅用早孕数据。
- 参数方向注记（必须保留）：`batchgeneratorsv2` 的 `scaling` 是坐标缩放，与物体尺寸互为倒数。首次配置的 `(0.45,1.4)` 语义错误——实际会**放大**解剖；正式训练使用 **`(0.714, 2.222)`**，对应物体尺寸倍率 **0.45–1.40**，即真正的小目标压缩方向。该值由启动脚本与训练日志确认（`launcher.log`、`training_log_2026_12_1_17_00_04.txt`）。
- 结果（Fold 0，n=125，0 例测量失败）：Best Epoch 269（EMA pseudo Dice 0.9337）。Full Angle MAE **3.580 → 3.880**（Δ +0.300，95% CI [+0.034,+0.610]，唯一 CI 不含 0 的主指标，方向为恶化）；Card 3.341→3.407（Δ +0.066，CI 跨 0）；Reference 2.292→2.984（Δ +0.691，CI [−0.068,+2.104] 跨 0）；Mean Dice 0.9359→0.9354（CI 跨 0）；ID1 Dice 0.9127→0.9095，ID1 HD95 14.67→**20.63**；ID4 Dice 0.9684→0.9666。Acc<5° Full 76.8%→76.8%。
- 敏感性：目标病例再次丢失 ID1（Dice 0.114→0.000，Ref 1.5°→85.3°）。排除该单例后（n=124，仅敏感性）Reference Δ 降至 +0.021°（跨 0），但 **Full Δ 仍为 +0.302° [+0.031,+0.608]，依然显著恶化** → Full 退化是多例分布性退化，非单例驱动。
- 结论：**Fold 0 上尺度增广未带来任何获益，并显著恶化 Full Angle。**"训练尺度不匹配导致小 ID1 失败"的假设未获支持：在 ID1 最小的四分位层（<6701 px，n=22）Dice 与 Full MAE 均未改善。出现"Mean Dice 基本不变而 Full Angle 显著恶化"的解耦，提示 Dice 对 ID1 空间结构关系不敏感。不建议据此扩到其余四折，也不建议继续调该增广参数。仅单折，不是五折或泛化结论。
- 归档：`reports/JT-C_ScaleAug_fold0_evaluation.md`；Trainer 在 `experiments/JT/jt_trainer.py`，启动脚本 `experiments/JT/scripts/26_train_jt_c_scaleaug_fold0.sh`；原始产物留在 `local/phase0/jt_formal/JT-C-ScaleAug/` 与 `local/phase0/jt_eval_best/JT-C-ScaleAug/`，未修改历史实验。

### ID6-F0｜ID6 预测场级碎片与区域合并审计（DONE，纯 CPU）

- 状态：archived（只读已有 A/B/C 预测 Mask 与 GT；未训练、未推理、未改 Mask/GT/Fold/Manifest/checkpoint）。
- 研究问题：Multicenter 严重 ID6 失败究竟是胸腔碎片化、非胸腔区域错误纳入，还是最大连通域选择错误？
- 设计：全部 1,474 例 × A/B/C（4,422 个方法-病例评价），8 连通，严格区分总预测场面积、最大面积组件、最大 GT 重叠组件；输出病例级/组件级指标与 7 个严重 UID 的叠加图。
- 结果：4 个共享 Multicenter 严重病例（匿名编号 `EXT-W01`–`EXT-W04`）的最大面积组件 GT 捕获率为 **0.000**，而另一组件捕获 **0.86–0.97** 的 GT ID6；均为面积 rank 2。GT 胸腔只与 1–2 个预测组件相交，**不是真正的胸腔碎片化**。预测场膨胀主要来自远离胸腔的 GT 背景假阳性（96–99.6%），FP 中位距离 283–512 px。A 额外出现 `EXT-W05` 最大组件翻转；B/C 在该例最大组件为正确胸腔，但总场仍约 1.9–2.0× GT、质心偏移 266–290 px。另有 `EXT-W06`、`EXT-W07`（以及较轻的 `EXT-W08`）为主组件正确但远端假阳性导致总场膨胀、无最大组件翻转的场级变体。
- 组件级核对：上述 4 例在 A/B/C 下的最大面积组件 **100% 为 GT 背景（label 0）**，GT ID6 像素为 0、GT 标签 1–5 像素为 0；其与真正胸腔组件的包围盒 IoU=0，最近边界距离 90.7–206.3 px，质心相距 455.5–694.0 px → 错误组件与胸腔完全空间分离，不是胸腔碎片或边界合并。`EXT-W05` 在 A 为同一远端机制；B/C 最大组件已回到胸腔（GT 捕获 0.88，rank 1），但仍有 6,558–6,812 个假阳性像素、总场 1.87–2.03× GT、质心偏移 266–290 px，说明 B/C 只移除了“最大组件抢占”，未消除“场级假阳性膨胀”。明细：`local/id6_f0/severe_component_label_composition.csv`。
- 队列差异：Retrospective 两例（匿名编号 `RET-W01`、`RET-W02`）为最大组件正确但局部膨大/质心漂移；Prospective 无严重场级拓扑（面积比 ≤1.14，无 rank>1）。A/B/C 定性失败结构相同，B/C 未稳定消除场级假阳性累积。
- 结论：严重 Multicenter 机制应表述为 **远端假阳性组件合并/抢占最大连通域**，而非胸腔碎片化；这也解释了 G1 的单组件面积规则为何失效。仅凭 ID6 场级结构可见异常指纹（最大组件 GT 捕获≈0、另一组件捕获高、最佳组件 rank 2、FP 远离胸腔、总场膨胀），但 Lcap/Bcap/rank 在本轮是 GT oracle 诊断量，尚不能作为推理时规则。
- 下一步：只预注册一个方向——**场级假阳性/组件合并识别**，Retrospective 开发、Multicenter/Prospective 独立验证；不重启 G1，不先做 G2，不设计阈值或修复算法。
- 归档：`reports/early_thorax_ID6_F0_field_audit_v1.md`；脚本 `scripts/42_id6_f0_field_audit.py`；病例级结果与可视化在 `local/id6_f0/`（不入 Git）。

### ID6-F1｜ID6-only 场级异常识别（DONE，纯 CPU）

- 状态：**DONE，archived**。只读 F0 场级/组件级表；固定 7 个 ID6 Mask 几何特征与组合评分；未训练、未推理、未使用 GPU、未重跑 F0、未改 GT/Fold/Manifest/Mask。
- 校准：Retrospective 按 Fold 交叉拟合；每个参考样本只用其余参考样本做 LOO 经验分布；Multicenter/Prospective 固定使用全部 621 Retrospective 例的 LOO-Q99=2.315970（A/B/C 相同）。外部与前瞻结果未参与阈值选择。
- 结果：Retrospective 报警率 A/B/C=1.77%/1.61%/0.81%，ROC-AUC=0.994/0.998/0.993；Multicenter 报警率=11.99%/10.86%/11.99%，AUC=0.960/0.960/0.961，但 Precision 仅 0.094/0.083/0.075；Prospective 报警率=0.97%/0.49%/0.73%，冻结标签无阳性病例。
- 已知严重病例：Retrospective A/B 命中 2/2、C 命中 1/2；Multicenter A/B/C 均命中 5/5。Multicenter B/C 的冻结阳性数为 4，但 F0 已知严重集合仍为 5。
- 结论：ID6-only 异常分数具有队列内排序/筛查价值，但跨队列固定 Q99 存在明显分布移位和 FP 负担，暂不具备可部署操作点价值；**暂不进入 G2**。Prospective 无阳性标签，不能把少量报警解释为特异性收益。
- 执行说明：首次运行在紧凑表因合并列名 `_x`/`_y` 报错并停止；已从完成的 `case_scores.csv` 恢复缺失文件，未重算评分。脚本已最小修正列名映射。
- 归档：`reports/early_thorax_ID6_F1_anomaly_detection_v1.md`；脚本 `scripts/43_id6_f1_anomaly_detection.py`；统计与评分在 `local/id6_f1/`（不入 Git）。

### ID6-F1.1｜跨队列特征分布漂移审计（DONE，纯 CPU）

- 状态：**DONE，archived**。只读 F1 病例级评分与 F0/F1 冻结标签；未重算异常分数、未改七特征/组合公式、未重新校准 Q99、未用外部队列调参。
- 结果：Multicenter 正常病例相对 Retrospective 正常病例，`total_area_norm` KS 0.338–0.340、Cliff δ 0.400–0.404；`spatial_dispersion_norm` KS 0.362–0.367、δ 0.424–0.430；`bbox_occupancy` KS 0.185–0.200、δ 0.132–0.142；其余四项 KS≤0.081。Prospective 正常病例的拓扑特征与 Retrospective 接近（KS≤0.015），总场/离散度呈反向小漂移（KS 0.284–0.291，δ≈-0.27）。
- FP 结构：Multicenter FP vs TN 的 `component_count`、`largest_component_share`、`top2_centroid_distance_norm` 均 KS≈0.57–0.61；`bbox_occupancy` KS 0.47–0.50；`total_area_norm` 仅 0.20–0.23。FP 中约 17–21 例为单组件、由 `bbox_occupancy` 驱动，其余为多组件场级异常。
- 关键机制：Retrospective 正常 `component_count` 几乎全为 1（>1 占 0.6%–1.6%，P95=1），Q99 落在离散边界；Multicenter 正常多组件比例 7.7%–8.4%，小幅尾部增厚即可产生大量报警。因此正常分布漂移与真实场级异常并存，后者及离散阈值效应更主要。
- 口径核对：正式阳性集按 `maxcc_selection_wrong_id6 OR centroid_shift_id6>50px`，A/B/C 阳性 5/4/4；F0 已知严重机制清单 A/B/C 为 5/5/5。B/C 多出的 1 例为 A 下发生 maxcc flip、B/C 当前未达正式阳性阈值。Sensitivity 分母为正式阳性集；“已知 5/5”为另一机制命中计数，不替代 Sensitivity。
- 结论：高外部报警率不能主要归因于正常病例整体漂移；应视为“离散边界校准 + 真实场级异常富集 + 少量正常尾部漂移”的并存。ID6-only 有筛查价值但当前固定 Q99 不可部署；暂不进入 G2，下一步只能独立设计校准集或预注册队列质量终点，不得用外部/前瞻调阈值。Prospective 无正式阳性，其报警只能计为误报数。
- 归档：`reports/early_thorax_ID6_F1_1_cohort_shift_audit_v1.md`；脚本 `scripts/44_id6_f1_1_cohort_shift_audit.py`；统计 `local/id6_f1_1/feature_distribution_summary.csv`（不入 Git）。

### CA-1｜Card Axis 几何方法比较（Fold 0）

- 状态：archived（纯离线再计算，未训练、未推理、未改 GT/Fold/checkpoint/后处理）
- 研究问题：固定几何基线的 Card Axis 采用 ID4/ID5 各自 OBB 长轴的双角加权平均。是否存在更合适的几何估计（PCA、Trimmed PCA、椭圆拟合、质心连线）？
- 设计：JT-C Fold 0 的 125 例，ID4/ID5 预测 Mask 与 Reference 轴全部冻结，只替换 Card Axis 提取方法；五种方法各 125/125 成功。**初次实现把 ID4、ID5 合并成单一点云**属几何定义错误，其结果作废并保留以备追溯；正式结果为逐区域独立拟合后按 `area × max(aspect−1, 0.05)` 融合。
- 结果：基线 OBB 的 Card MAE 3.341° 仍为最优或并列最优；逐区域 PCA / Trimmed PCA / 椭圆拟合均未带来收益，部分显著更差。
- 结论：换几何估计器不解决 Card 误差，瓶颈更可能在"分割区域"或"几何定义 vs 医生手绘功能轴"的对齐，从而引出 CA-2 的 Oracle 检验。**仅 Fold 0、125 例，不代表五折或外部泛化。**
- 归档：`reports/card_axis_geometry_v1.md`；病例级结果（含 UID）保留在 `local/phase0/card_axis_geometry/`，不入 Git。

### CA-2｜ID4 / ID5 独立 Oracle 分析（Fold 0）

- 状态：archived（纯离线再计算，未训练、未推理、未改 GT/Fold/checkpoint/后处理）
- 研究问题：Card Axis 的剩余误差究竟来自 ID4/ID5 分割不足，还是来自固定几何映射与医生测量定义之间的偏差？两者各自贡献多少？
- 设计：JT-C Fold 0 的 **125 例（Ne 115 / Po 10）**，四组 Oracle：
  - A = 预测 ID4 + 预测 ID5（当前基线）
  - B = **GT ID4** + 预测 ID5
  - C = 预测 ID4 + **GT ID5**
  - D = **GT ID4 + GT ID5**
  仅替换 ID4/ID5 像素标签，Reference 轴与其余类别逐例保持不变（四变体 Reference 指标逐位相同，一致性对照通过）；几何、角度定义、后处理均未改动，全部 125 例参与，无剔除。
- 结果：Card MAE **3.341°（A）→ 2.998°（B）/ 3.089°（C）/ 3.016°（D）**；Full Angle MAE 3.580 → 3.347 / 3.380 / 3.414。配对 Bootstrap（10000 次、seed 42、按病例配对，以 A 为基线）：B−A Card −0.343 [−0.654,−0.073] 显著；D−A Card −0.325 [−0.680,−0.001] 临界显著；C−A Card −0.252 跨 0。**Full Angle 三组改善（−0.233 / −0.200 / −0.166）95% CI 均跨 0，无一显著。**
- ID4 与 ID5：单区域 OBB 轴相对各自金标准同区域轴的 MAE 为 1.981° / 1.926°，B 与 C 的对比（D−B、D−C、B−C）全部跨 0 → **无显著主导侧**，两区域修正近似等价且高度冗余。
- 残余地板：拿到完美双区域后 Card 仍有 **3.016°**（Acc<5° 83.2%、P95 8.61°），9/125 例仍 >7°，预测与金标准 Card 误差病例级相关 r=0.766 → 这部分残差随病例而非随分割质量变化。
- 结论：**单一或联合修复 ID4/ID5 分割都不能显著改善最终 Full Angle；约 3° 的 Card 残余误差主要属于几何映射层面的偏差**（左右心脏各自 OBB 长轴加权平均 ≠ 医生手绘功能轴），分割精度提升空间已很窄。**仅 Fold 0、125 例内部验证，不是五折，也不构成泛化结论。**Po 仅 10 例，其分层观察仅作探索。
- 下一步：进入双轴误差归因（阶段 B）与几何后处理实验（阶段 C），用 GT Oracle 先确定理论上限，再评价预测 Mask 上的实际收益。
- 归档：`reports/card_axis_oracle_v1.md`；`case_level_card_oracle.csv` 含逐例四变体角度、误差与权重，**必须留在 local**，其余聚合 CSV 亦保留于 `local/phase0/card_axis_oracle/`。

### 2026-12-07｜Measurement-aware Mask 变形可行性审计（DONE，未训练）

- 状态：**DONE / 可行性证据整理；未训练、未推理新模型、未修改 GT/Fold/Manifest/Mask 或外部数据**
- 研究问题：官方 ID4/ID5 OBB 与 ID6→ID1 质心几何，对标签保持的小幅 Mask 变形是否敏感；若敏感，单一端到端角度约束模型是否存在可学习的几何通路？
- 数据与口径：Retrospective 621 例冻结 E0 OOF Mask；外部 Multicenter 442、Prospective 411 未读取；`load_label_mask → axes_from_mask → evaluate.py::evaluate_mask_dir`，配对 Bootstrap 10000 次、seed 42。
- 自检：621 例冻结基线与历史 E0 逐例复现，最大轴差 `2.84e-14°`、Full 差 `7.11e-15°`；官方入口 Tolerance `1e-6°` 通过；28 组扰动各抽 20 例经官方入口重算，`max_gap=0`。
- 结果：ID4 旋转 2–4° 使 Full MAE `3.63862→3.51367/3.47167°`，Δ `−0.12495/−0.16696°`，95% CI 均不含 0，ID4 Dice `0.9879/0.9768`；ID5 旋转 2° 为 `3.54789°`，Δ `−0.09074°`；ID6 法向位移 2 px 使 Reference MAE `2.57487→1.95630°`、Full `3.42215°`，Δ `−0.21647°`。平移与拉伸收益较小且非单调。
- 结论：**官方几何确实对可控 Mask 形状变化敏感，支持单一端到端测量约束模型的可行性假设**；但全量单探针最佳 Full `3.422°` 仍高于高年资三人共识 `2.898°`，不能把神谕扰动当结果。可微 PCA 只可作训练代理，部署必须走官方 OBB/质心几何。归档：`reports/card_axis_measurement_aware_mask_feasibility_v1.md`；脚本 `scripts/47_measurement_aware_mask_feasibility.py`；病例级结果 `local/measurement_aware_mask_feasibility/`（不入 Git）。

### 2026-12-08｜冻结开发划分版本核对（DONE，未重生成）

- 状态：**DONE，仅只读核对与协议锁定；未改 Fold、Manifest、GT、Mask 或任何历史结果**
- 核心差异：原始 `/data5/xjx/zaoyun/data/j/manifest/fold.csv` 的 Retrospective 分配方法为 `StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=2026,groups=fold_group_id)`；历史正式实验实际使用的是 `local/phase0/fold_v2.csv`，方法为 `StratifiedKFold(n_splits=5,shuffle=True,random_state=42)`。两文件 UID 集合相同，但 **621 例中 481 例 fold 分配不同**，只有 140 例一致。
- 冻结文件：`local/phase0/fold_v2.csv`，MD5 `d4eb396bcb0befb3f8e62e26458767a2`，SHA256 `88b29820a45fd12715d9c911d3c3b93f9d6569c1c837ea11400e59714409d414`；Retrospective 621 例，Fold 计数 `0:125, 1:124, 2:124, 3:124, 4:124`；外部 853 例 `fold=-1 / external_test`。
- 与 E 系列及后续实验的一致性：E0 的 `config.json` 明确 `split.source_file = local/phase0/fold_v2.csv`、`random_state=42`；E2 报告明确沿用 E0 原划分；E3 报告明确使用冻结 E0 `fold_v2.csv`（`splits_final.json` 也是 E0 版本）；M1/M1.1 的评价协议明确 folds 为 `fold_v2.csv`；JT 的 `fold_source` 为 E0 冻结 `fold_v2.csv + splits_final.json`；R1 使用 original five folds。
- 校验：E0 OOF 的 621 个 UID 与 `fold_v2.csv` Retrospective 集合完全一致；各 Fold 计数与历史评价一致；`scripts/47_measurement_aware_mask_feasibility.py` 已增加加载时硬校验。
- 结论：**后续一律沿用 `fold_v2.csv`，不得切回原始 fold 文件或重新生成划分**，否则会破坏与 E0/E1/E2/E3/M1/M1.1/JT/R1 及本轮所有结果的 OOF 可比性。登记为 D-062。

### 2026-12-08｜Measurement-aware 单网络 Fold 0（DONE，门槛未通过）

- 研究问题：在单一分割网络中训练期加入可微 Card/Reference/Full 测量损失，能否在不改变部署推理路径的前提下改善官方 Full Angle？
- 设计：`nnUNetTrainer_MeasurementAware`，E0 的 2D PlainConvUNet、Patch 768×768、batch 5、增强、优化器与 DC+CE 损失不变；仅增加训练期 `0.05 * L_measurement`。`network(x)` 仍只输出分割 logits，部署继续走官方 `axes_from_mask` / `evaluate_mask_dir`。Card/Reference 目标来自 `fixed_gt_v1.csv` 的固定人工轴，并随图像与 Mask 同步做旋转/镜像变换。
- 数据与划分：严格使用 D-062 的 `local/phase0/fold_v2.csv`（SHA256 `88b29820a45fd12715d9c911d3c3b93f9d6569c1c837ea11400e59714409d414`）；Fold 0 训练 496、验证 125，外部 Multicenter/Prospective 853 例未读取。
- 自检：CPU 单测 16/16 通过；真实 GPU 单 batch 与 2-step smoke 的全部损失有限，测量分支梯度可达；Fold 0 训练 300 epoch、退出码 0，无 OOM。评价脚本在 E0 预测上逐例复现 125/125，误差约 `1e-15`。
- 结果（`checkpoint_best.pth`，epoch 277，SHA256 `a512b01259f1f4baaf09932126c86e097f84b73fe3115a8dea264a94518b6b53`）：125/125 有效。Full Angle MAE **3.7652° vs E0 3.6394°**，Δ `+0.1257°`，95% CI `[-0.1162,+0.3698]`；Card MAE 3.4006° vs 3.2454°，Δ `+0.1552°` `[-0.0590,+0.3686]`；Reference MAE 2.2808° vs 2.2141°，Δ `+0.0666°` `[-0.0421,+0.1786]`；Mean Dice 0.93681 vs 0.93795，Δ `-0.00115` `[-0.00222,-0.00004]`。ID4/ID5/ID6 Dice 变化为 `-0.0013/+0.0008/-0.0009`。
- 结论：**预注册 Fold 0 门槛未通过，终止该 measurement-aware 单网络路线，不扩展到 Fold 1–4，也不据此进行模型选择。** 这是单一 Fold 0 结果，不能外推为所有测量约束方法无效。
- 归档：`experiments/measurement_aware/README.md`；评价脚本 `scripts/49_evaluate_measurement_aware_fold0.py`；病例级结果 `local/measurement_aware/evaluation/fold_0/`（不入 Git）。

### 2026-12-08｜D4 等变几何 Fold 0（DONE，门槛未通过）

- 研究问题：对冻结 E0 checkpoint 做固定 8 个 D4 变换（恒等、90/180/270 旋转、水平/垂直翻转、转置/反对称转置），等权平均反变换后的 softmax 概率，能否在同一单系统内同时改善 Card 与 Reference，并降低官方 Full Angle？
- 设计与协议：严格使用 D-062 的 `local/phase0/fold_v2.csv`（SHA256 `88b29820a45fd12715d9c911d3c3b93f9d6569c1c837ea11400e59714409d414`），仅 Retrospective Fold 0（125 例）；冻结 `checkpoint_best.pth`、2D、关闭 mirroring TTA、官方 `axes_from_mask` 与 `evaluate_mask_dir`。变换集、等权和评价入口在运行前固定，未按病例选择模型，未读取 Multicenter/Prospective。
- 自检：8 个变换及其逆变换在建 4D 张量上逐元素互逆；合成直线角度变换测试全部通过；125/125 输出完整。
- 结果（严格配对口径）：D4 Full `3.735°` vs 同一 124 例冻结 E0 `3.616°`（Δ `+0.119°`，95% CI `[-0.087,+0.320]`）；Card 125 对 `3.366°` vs `3.245°`（Δ `+0.121°`，95% CI `[-0.079,+0.309]`）；Reference 124 对 `2.259°` vs `2.231°`（Δ `+0.029°`，95% CI `[-0.038,+0.094]`）；Mean Dice 125 对 0.93727 vs 0.93795。冻结 E0 的 125 例全量均值为 Full `3.639°`、Ref `2.214°`，与 124 例 D4 均值不可直接相减。125 例均有预测 Mask，其中 1 例 D4 后 ID1 缺失（ID1 Dice 0.0、ID6 Dice 0.900、测量原因 `missing_id1_or_id6`），使 Full/Ref 有效测量为 124 例；该例保留在 125 例 Mask 评价中，未剔除。相对同一协议恒等重推理的 124 对 Full/Ref 与 125 对 Card，D4 Full `-0.221°`、Card `-0.169°`、Ref `+0.093°`，仍不满足双轴同时改善。
- 结论：**门槛未通过，D4 等权概率集成终止；不运行其余四折，不读取外部队列，不调变换集/权重/阈值。** 该结论仅针对当前冻结 checkpoint、固定 D4 集合与等权概率平均，不判定所有等变方法无效。
- 归档：`reports/d4_equivariant_geometry_fold0_v1.md`；方案 `experiments/D4_equivariant_geometry/README.md`；脚本 `experiments/D4_equivariant_geometry/run_d4_fold0.py`；病例级结果 `local/D4_equivariant_geometry/fold_0/`（不入 Git）。

### 2026-12-09～12-19｜后续归档补充（只登记指针）

以下实验与审计均已完成或按预注册门槛停止。具体数值、分母、置信区间与限制以各报告为准；此处只补实验日志索引，不重算或改写历史指标。新增逐例 UID/姓名表均保留在 `local/`，不进入公开 Git。

- **Card Axis / 跨孕周几何**：M2 `reports/card_axis_cross_gestational_midline_ID9_M2_v1.md`（CONDITIONAL GO，仅有限几何共性）；M1 `reports/midgestation_ID9_septum_geometry_M1_v1.md`（CONDITIONAL GO）；G2-1 `reports/card_axis_midline_TLS_G2_1_mechanism_v1.md`；G2-2A `reports/card_axis_midline_TLS_G2_2A_pairing_geometry_v1.md`；H4 `reports/card_axis_midline_TLS_H4_boundary_direction_v1.md`（NO-GO）；组合式后处理 `reports/card_axis_compositional_postprocessing_audit_v1.md`；固定骨架稳定性 `reports/card_axis_fixed_skeleton_failure_stability_audit_v1.md`；CA-2 `reports/het_largest_component_anchor_pilot_v1.md`。
- **HET-Merged / Side Loss / Side Head**：S0–S4b 见 `reports/het_merged_sidehead_transfer_*_v1.md`，S4b 为 NO-GO（Fold 0 单折，未扩展五折）；C-2a–C-3d 见 `reports/het_merged_sideloss_stageC*_v1.md`，C-3d 无显著测量收益；ID6 残差头/类别竞争见 `reports/het_merged_id6_*_v1.md`，当前证据不足以直接启动下一轮训练；阶段记录见 `reports/het_merged_*_phase{3,4,5,7,7_1}_v1.md`。
- **拓扑与类别级审计**：`reports/topology_loss_feasibility_audit_v1.md`（拓扑损失 NO-GO；真实 ID6 孔洞主要来自其他解剖类别）；`reports/early_transfer_per_class_dice_audit_v1.md`；`reports/r1b_reference_axis_category_audit.md`；`reports/r1c_dataset507_reproduction_preflight_v1.md`。
- **新增实验代码**：`experiments/HET_ID1_CENTROID/`、`experiments/HET_ID6_BOUNDARY/`、`experiments/HET_ID6_RESIDUAL/`、`experiments/HET_MERGED_SIDEHEAD_TRANSFER/`、`experiments/HET_MERGED_SIDE_SENSITIVITY/`；入口脚本 `scripts/51_het_largest_component_anchor_pilot.py`、`scripts/53_train_het_merged_sideloss_sensitivity.sh`、`scripts/55_train_het_merged_sideloss_early_fold0.sh`、`scripts/56_evaluate_het_merged_sideloss_early_fold0.py`、`scripts/57_*`、`scripts/58_*`、`scripts/59_evaluate_het_merged_id6_residual_fold0.py`。
- **本地逐例文件（不入 Git）**：`local/het_merged_sideloss_sensitivity/C3d_case_level.csv`、`local/phase16/gt_hole_audit/early_gt_hole_case_list_v1.csv`、`local/phase10/card_axis_latent_corridor/ca2_special_case.json`。

### 2026-12-09 至 2026-12-11｜中孕迁移合并、Reference 失败审计、M3 与 Multi-scale 归档索引（DONE）

- 说明：以下为 2026-12-09 至 2026-12-11 已完成实验的**结果索引**，详细数值、分母与限制以对应报告为准；本节不重复报告内全部表格。
- E1-Merged 890 数据集与训练预检/训练：`reports/e1_merged_890_dataset_preflight_v1.md`、`reports/e1_merged_training_preflight_v1.md`、`reports/e1_merged_training_report_v1.md`；标签编码/合并在 `reports/mid_thorax_label_encoding_preflight_v1.md`、`reports/mid_thorax_label_merge_preflight_v1.md`，编解码脚本 `scripts/mid_label_id_codec.py`。
- E3-Merged / HET-Merged 训练与逐例评价：`reports/e3_het_merged_training_report_v1.md`；HET-PSM side 监督机制：`reports/het_psm_side_loss_audit_v1.md`、`reports/het_psm_encoder_gradient_attribution_v1.md`；实验归档 `experiments/HET_PSM/`（`het_psm_mechanism_audit.md`、`skeleton_reanalysis_report.md`、`results/`、`scripts/`）。
- Fixed Skeleton-mid 统一重评（内部 621 / 外部 853；OBB vs Skeleton；医生年资对照）：`reports/merged_skeleton_mid_reevaluation_v1.md`。
- Reference 失败病例统计与可视化审计：`reports/reference_axis_failure_case_audit_v1.md`、`reports/reference_failure_visual_audit_v1.md`。
- Card / Reference 轴向差距归因与 Ne/Po 医生分层：`reports/card_reference_axis_gap_attribution_v1.md`。
- 中孕迁移远距离 ID1/ID6 假阳性机制审计（V1 审计 + V2 机制验证）：`reports/midgestation_migration_remote_fp_audit_v1.md`、`reports/midgestation_migration_remote_fp_mechanism_v2.md`；早孕 ID6 定位/场级/门控/异常检测链：`reports/early_thorax_ID6_localization_audit_v1.md`、`reports/early_thorax_ID6_F0_field_audit_v1.md`、`reports/early_thorax_ID6_F1_anomaly_detection_v1.md`、`reports/early_thorax_ID6_G1_feasibility_v1.md`；脚本 `scripts/41_id6_g1_component_gate.py`、`scripts/43_id6_f1_anomaly_detection.py`。
- CA-1 基于 ID4+ID5 心脏锚点的 ID1/ID6 连通域选择 Pilot：`reports/cardiac_anchor_component_selection_pilot_v1.md`；脚本 `scripts/50_cardiac_anchor_component_selection.py`。
- HET-Merged + M3 + Multi-scale 联合评价、参数/文献审计、独立审计与失败归因：`reports/het_m3_multiscale_vs_high_senior_v1.md`、`reports/het_m3_multiscale_report_audit_v1.md`、`reports/het_m3_multiscale_failure_analysis_v1.md`；联合评价脚本 `scripts/51_het_m3_multiscale_joint_eval.py`。核心结论仍为：M3 修复多中心极端 Reference 失败，Multi-scale 在 M3 上无稳定增量，整体仍略差于高年资医生平均。
- 早孕困难负样本挖掘可行性审计：`reports/early_pregnancy_hard_negative_feasibility_v1.md`。
- R1 选择性解剖监督：`reports/r1_selective_supervision_report_v1.md`（实验归档 `experiments/R1_selective_supervision/`）。
- JT 正式初始化与 Fold 0 启动脚本更新（根 `scripts/20–25`，对应实验归档 `experiments/JT/scripts/`）：`scripts/20_smoke_jt_c.py` … `scripts/25_train_jt_j_balanced_fold0.sh`。
- Same-GA 心脏 inpainting 原型：`reports/same_ga_cardiac_inpainting_prototype_v1.md`；脚本 `scripts/same_ga_cardiac_inpainting_prototype.py`。

### 2026-12-25｜跨孕周胸腔迁移四路线早孕五折统一评价（DONE）

- **范围**：Binary / SDF / AWCL / Proto 四路线 × Dataset501 早孕五折（20 个训练任务）已于 2026-12-25 14:42 全部完成；统一推理与评价已于 17:04 完成（`local/cross_gestational_thorax/evaluation/logs/status.txt` 四路线均 `rc=0`）。
- **协议**：冻结 E3/R1 协议；内部 621 例为各折 `checkpoint_best.pth` OOF，外部 853 例（Multicenter 442 + Prospective 411）为 5 折 `checkpoint_best.pth` ensemble，无 TTA；配对 Bootstrap 10,000 次、seed 42，对照冻结 E0 与 E3。四路线、四队列均无预测缺失与几何失败（`ref_invalid_N = 0`）。
- **主结果（Full Angle MAE，°）**：内部 621 例 Binary 3.614 / AWCL 3.638 / SDF 3.650 / Proto 3.700（E3 3.647、E0 3.639）；外部 853 例 Binary 3.650 / SDF 3.684 / AWCL 3.696 / Proto 3.725（E3 3.693、E0 3.739）。相对 E3 的内部与外部主终点配对检验 95% CI 全部跨 0。
- **次要观察**：外部 Card MAE 四路线 2.744–2.795° 一致低于 E0 2.906°（p 0.08–0.22，均不显著）；Multicenter Reference MAE 相对 E0 显著变差（+0.38 至 +0.53°，p 0.007–0.046），与既有 E3 迁移代价一致。分割 Mean Dice 内部 0.9314–0.9320、外部 0.9278–0.9287，路线间差异 ≤0.0009。
- **结论**：四路线相对 E3 无显著主终点改善，四路线之间不可区分；不建议基于本结果继续调参或扩展路线，后续应回到 Multicenter Reference 失败机制。
- **归档**：`reports/cross_gestational_thorax_four_route_evaluation_v1.md`；评价脚本 `scripts/72_evaluate_cross_gestational_thorax.py`；产物 `local/cross_gestational_thorax/evaluation/`（不入 Git）。
- **偏差记录**：`--route all --skip-pred` 在沙箱 CPU 限速下重跑超 50 分钟未产出，已中止；改用四路线各自已完整生成的 `summary.json` 合并重建 `summary_all_routes.json`，未重算或改动任何原评价产物。

### 2026-12-20～12-25｜ID6 专项路线、跨孕周胸腔与 Reference 审计归档索引（只登记指针）

以下报告均已完成并入库，具体数值、分母、置信区间与限制以各报告为准；此处只补索引，不重算或改写历史指标。

- **ID6 拓扑与困难负样本审计**：`reports/ID6_topology_component_audit_v1.md`（GT 多分量=标注噪声，99.99% 面积由最大分量占据；优先解剖上下文引导）；`reports/ID6_hard_negative_literature_dedup_v1.md`（HNBS/FPR/PNE/Global、ID6-ACM、Anatomy A/B/C 全部 NO-GO 的历史去重与失败判定标准）。
- **ID6-ACM（解剖上下文模块）**：`reports/ID6_anatomy_context_module_design_v1.md`、`reports/ID6_anatomy_context_precheck_v1.md`（CONDITIONAL GO）、`reports/ID6_anatomy_context_fold0_experiment_v1.md`（**NO-GO**：ID6 Dice/Recall 轻微变差，远端 FP 未受抑制）；`reports/ID6_anatomy_parallel_experiments_v1.md`（A/B/C 三路线统一 TTA 评价，**三路线均 NO-GO**）。
- **ID6-HNFP（四条并行假阳性抑制）**：`reports/ID6_HNFP_parallel_experiments_v1.md`（HNBS/FPR/PNE/Global **四路线均 NO-GO**；冻结 B2 主干、只训 ID6 专项模块无法抑制远端假阳性岛）。
- **ID6-MSBNP（原型对比+困难负样本）**：`reports/ID6_MSBNP_design_precheck_v1.md`、`reports/ID6_MSBNP_realdata_preflight_v1.md`、`reports/ID6_MSBNP_fold0_config_freeze_v1.md`、`reports/ID6_MSBNP_fold0_experiment_v1.md`、`reports/ID6_MSBNP_fold0_evaluation_v1.md`（**NO-GO**：远端 FP 未降，ID1–ID5 与 ID6 精度系统性削弱）、`reports/ID6_MSBNP_fold0_midpoint_m3_doctor_v1.md`（HET-Merged + Midpoint TLS 在 External 853 仍显著落后 High 医生 +0.5221°、显著优于 Medium/Low；加 M3 后差距缩至 +0.3964° 仍未达 High，Po 仅探索性）；代码 `experiments/HET_ID6_MSBNP/`。
- **跨孕周胸腔预训练**：`reports/cross_gestational_thoracic_pretraining_history_audit_v1.md`（B2 二分类专项预训练 CONDITIONAL GO；B1 NO-GO 不重复）；`reports/cross_gestational_thorax_parallel_feasibility_v1.md`（四路线并行 CONDITIONAL GO，仅进入实现设计）；`reports/cross_gestational_thorax_recovery_v1.md`、`reports/cross_gestational_thorax_early_adaptation_v1.md`（Binary/AWCL 验证错误修复、四路线五折启动记录）。
- **Reference / Card 单轴审计**：`reports/doctor_axis_semantic_assignment_audit_v1.md`（TAR 可恢复两条独立线但不带 Card/Reference 语义）；`reports/reference_axis_gt_pred_centroid_analysis_v1.md`（Reference 误差主导项为 B0 几何定义残差，分割质心贡献仅约 +0.07°）；`reports/reference_axis_R4_all_foreground_centroid_v1.md`（通用 Reference 方法 NO-GO）；`reports/reference_axis_M3_history_and_revalidation_v1.md`（M3 收益仅限 HET-Merged + Multicenter，非通用方法）；`reports/reference_axis_retro_audit_v1.md`、`reports/reference_axis_senior_consensus_history_audit_v1.md`（Reference 单轴医生一致性从未计算，历史缺失）；`reports/card_axis_midpoint_trajectory_E0_vs_HET_Merged_v1.md`（Case B：后处理/队列依赖，不支持普遍 Card 优势）。

### 2026-12-26｜Midpoint Trajectory TLS 可复现实现归档（只登记指针）

- **背景**：`reports/card_axis_midpoint_trajectory_E0_vs_HET_Merged_v1.md` 只有报告，原临时脚本与逐例中间表已在 `/tmp` 清理，仓库内无可运行实现。
- **实现**：`src/cardiac_axis/midline_tls.py`（冻结 G1-1 定义：ID4/ID5 邻接 ID6 内侧边界 → 对侧心脏半空间 → KD-tree 互近配对 + 连线内部穿 ID6 → 配对中点 → 全局 TLS）；评价入口 `scripts/73_evaluate_midpoint_tls.py`（`--oracle-gt` / `--predictions`，配对 Bootstrap 10,000、seed 42）；单测 `tests/test_midline_tls.py`（11 项通过）。
- **复现**：GT 基线 617/621、MAE 2.2661698270、MedAE 1.7699594066、P95 5.6224361557、max 28.0250293245、>10°/>20° 2/1；E0/HET × Internal 621 / Multicenter 442 / Prospective 411 / External 853 四组合（含 Δ 与 95% CI、Ne/Po 分层、覆盖率与 `pairs_<n>` 无效原因）与原报告逐位一致。
- **偏差登记**：两张已发表表的内部采样密度不同（G1-1 GT 基线 0.5 px，12-22 预测表 1.0 px）；实现通过 `step_px` 同时保留两者，默认按模式取对应密度。另关键可复现性细节是边界点按 `(y, x)` 行主序交给 KD-tree 以固定距离并列（tie）选择。两种密度下 Case B 结论不变。
- **归档**：`reports/card_axis_midpoint_tls_reproducible_implementation_v1.md`；逐例产物 `local/midpoint_tls_eval/`（不入 Git）。未训练、未推理、未修改 GT/Fold/Manifest/checkpoint/历史报告。

### 2026-12-29｜SEL-L Reference Axis 专项：ACRAN v1.1 五折 OOF（探索性阳性）

- **目标与边界**：在五折 SEL-L 冻结 checkpoint 之上寻找可替代或改进 B0 的 Reference 预测；只使用 Retrospective 621，不访问 Multicenter 442 / Prospective 411，不重训或覆盖 SEL-L。
- **机制与修复**：ACRAN v1 的绝对逐点位移投票在 CPU 审计中自身相对 B0 偏 `2.4004°`，Reference `3.2250°`，Fold 0 pilot `2.9672°`，判定前提失败；v1.1 改为精确 B0 锚定的 correspondence 偏差投票，均匀对应严格退化为 B0。20 项 CPU 测试通过。
- **GPU 运行**：在 GPU 1（`GPU-f4174f4f-a1b7-c88b-1eea-e8ec6688ecf3`）完成 621 例特征缓存（`1:43`）、ACRAN v1.1 五折与匹配全局池化基线五折；训练 PID 为 `2446302/2491291/2496451/2502142/2507589`（ACRAN）与 `2393526/2491292/2496452/2502143/2507590`（全局基线）。未触碰 GPU 0/5/6/7。
- **五折 OOF**：ACRAN Reference MAE `2.4314°` vs B0 `2.5242°`（Δ `−0.0928°`，95% CI `[−0.1698,−0.0155]`）；Full `2.8729°` vs `2.9392°`（Δ `−0.0663°`，CI `[−0.1462,+0.0136]`）；Card `2.4183°` 冻结不变；全局池化基线 Reference `16.1513°`、Full `13.5813°`，严重过拟合。
- **裁定与边界**：ACRAN v1.1 为探索性五折阳性（Fold 0 参与 v1→v1.1 修复）；未启动第二候选，L-MARG 继续条件保留。未修改 SEL-L checkpoint、GT、Fold、Manifest 或原始数据。
- **归档**：`reports/sel_l_reference_exploration_v1.md`；代码 `experiments/SEL_L_REFERENCE/`；本地产物 `local/sel_l_reference_round_v1/`（不入 Git）。
