# 03｜实验计划与进度日志（EXPERIMENT LOG）

**文档版本：** v1.0  
**整理日期：** 2026-11-23  
**状态：** E0 早孕期五折训练已完成；中孕期全量预训练已完成；早孕期微调尚未开始（2026-11-28 更新：早孕/中孕标签语义已确认）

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
- 状态：prepared（smoke test 通过；**正式五折训练未启动，等待批准**）
- 研究问题：把辅助头 `AdaptiveAvgPool2d(1)` 换成 `AdaptiveAvgPool2d((4,4))`，其余完全不变，能否修复 M1 的辅助头常数化失效？
- 唯一改动：辅助头池化 `1×1 → 4×4`；Flatten 后 FC 输入 `32 → 512`；辅助参数每头 `66 → 1026`
- 保持不变：双轴任务与标签、loss 类型/权重/归一化、主分割网络与分割头、数据、Fold、Plans、300 epoch、随机种子与初始化方式
- 初始化：scratch，不加载 E2/E3/M1 权重
- 验证：21 项 CPU 单测通过；GPU 3 smoke（1 个缩短 epoch）通过；backbone 与同种子 M1 逐张量一致，分割输出一致；辅助输出不再为常数
- 代码：`experiments/M1_1_spatial_dual_axis/`
- 产物目录：`local/m1_1_spatial_dual_axis/`（`run_m1_1_5fold.sh`、`smoke_m1_1.py`、`smoke/smoke_report.json`）
- GPU：物理 GPU 3（smoke 时该卡有他人约 13 GB 进程，剩余显存充足，未抢占）
- 下一步：用户批准后启动五折正式训练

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

## 7. 结果解释规则

- Dice提升、Full Angle MAE不变：不能宣称临床测量改善。
- Dice下降、Full Angle
  MAE下降：需要分析是否关键几何结构更准确，并检查其他风险。
- Card改善、Reference不变：需要判断Full Angle是否随之改善。
- 只有某一外部队列改善：需分析队列差异，不得据此反向调参。
- N_valid变化：必须显式报告，不能用不同分母的MAE直接比较。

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
