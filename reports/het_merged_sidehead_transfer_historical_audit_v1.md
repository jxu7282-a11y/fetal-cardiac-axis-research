# HET-Merged Side Head 迁移早孕：历史实验重复性审计 v1

日期：2026-12-17  
性质：只读历史审计；未训练、未推理、未用 GPU、未改代码/checkpoint/GT/Fold/Manifest，未执行任何 Git 写操作。  
审计对象：拟议 A/B/C 三组——早孕主分割网络新增左右心脏 Side Head，比较 A=无 Side Head、B=随机初始化 Side Head、C=加载中孕 Side Head 权重；三组共享同一 Encoder 初始化、早孕主头初始化及训练配置。

## 0. 总结论

**未发现与当前 A/B/C 完全相同的已执行实验；也未发现任何“早孕阶段使用 ID4/ID5 SideLoss + Side Head”的历史训练或评价。**

现有相关研究分为四类：
1. **中孕 Side Head / SideLoss**：已在 HET-PSM 与 HET-Merged SideLoss 敏感性实验（C-2）中实现并完成中孕训练；权重可形状兼容加载，但从未迁入早孕网络的 Decoder Side Head。
2. **早孕 Encoder-only 迁移**：HET-PSM、HET-Merged、R1-B/R1-C 与正在进行的 C-3b 均明确**禁止早孕网络携带 Side Head**，早孕仅监督 7 类主分割；不能作为新 A/B/C 的任一组或直接控件。
3. **早孕辅助监督**：M1/M1.1（角度回归头）、JT-C/JT-J/JT-J-Balanced（共享 Encoder 双 Decoder 联合训练）、JT-C-ID1Heatmap（ID1 热图）、JT-C-SoftCentroid/HET-ID1-CENTROID（ID1 软质心）均不是中孕 Side Head 迁移，也不是早孕 ID4/ID5 左右分类辅助头。
4. **其他结构迁移**：历史 `Adapter` 仅见于 Card 轴后处理脚本，与 Side Head 无关；未发现 Side Head 特征蒸馏或 Teacher-Student 实验。

结论：**CONDITIONAL GO**。值得作为**新问题**立项，但必须先实现早孕专用 ID4/ID5 目标映射与 A/B/C 同构早孕网络，不能把 C-3b 现有四臂直接当作 A 组或 B/C 的对照；本轮不启动 A/B/C。

## 1. 审计范围、证据层级与 Git 覆盖

### 1.1 本地 Git 覆盖边界

- 本地分支：`main`（`0ac0d96`），远端跟踪分支 `remotes/origin/main`（同 `0ac0d96`）；唯一标签 `e0-baseline-v1.0`（`fecf7c2`）。
- `git log --all` 共 39 个本地提交，最新提交日期 2026-12-11。关键相关提交：
  - `5c2706d`：Archive HET-PSM experiment results；
  - `eeb747a`：HET-PSM mechanism audit；
  - `6142cab`：R1 selective supervision；
  - `186475c`：M1.1 spatial dual-axis；
  - `067dece`：JT / ID1Heatmap；
  - `5a97b50`：E1-Merged/Label/R1。
- **未执行 `git fetch`**，不能声称覆盖 GitHub 远端晚于 `0ac0d96` 的新提交。
- 2026-12-13 之后的 `experiments/HET_MERGED_SIDE_SENSITIVITY/`、`experiments/HET_ID1_CENTROID/`、`scripts/53-56` 以及多数 SideLoss/C3 报告为**未跟踪文件**，不在上述 Git 历史中；本次以磁盘上的实际代码、训练日志与 checkpoint 为准，并保留这一证据层级差异。

### 1.2 读取范围

已核对：`reports/het_merged_sidehead_transfer_feasibility_v1.md`、`het_merged_sideloss_stageC3a_readiness_v1.md`、`het_merged_sideloss_stageC2c_training_v1.md`、`het_merged_sideloss_stageC2a/2b/readiness`、`het_merged_sideloss_gradient_attribution_v1.md`、`e3_het_merged_training_report_v1.md`、`r1_selective_supervision_report_v1.md`、`reports/het_psm_side_loss_audit_v1.md`、`het_merged_baseline_implementation_audit_v1.md`、`het_merged_dual_track_pilot_v1.md`、`jtc_id1heatmap_evaluation_v1.md`、`jtc_softcentroid_evaluation_v1.md`，以及 `docs/project/03_EXPERIMENT_LOG.md`、`04_DECISION_LOG.md`、`05_OPEN_QUESTIONS.md`、`07_RESEARCH_ROADMAP.md`；并只读核对 HET-PSM/HET-Merged SideLoss 的 Trainer、`SideMembershipHead`、早孕 Trainer、迁移代码及本地 checkpoint 元数据。

## 2. 历史实验盘点（已完成 / 部分完成 / 未做过）

### 2.1 已完成：有训练、checkpoint 与评价结果

| 实验 | 实际内容 | 与 A/B/C 的关系 | 依据 |
|---|---|---|---|
| HET-PSM（B1+B2） | Dataset503 中孕 10 类，Side Membership 辅助监督（中孕 ID1+2 左 / ID3+4 右），早孕 **Encoder-only**、无 Side Head、7 类主分割；五折训练与评价完成，Full Angle 相对 E0/E3 无显著优势 | 证明中孕 SideLoss 可训练；**不等价于 A/B/C**（早孕阶段完全无 Side Head/Side Loss） | `experiments/HET_PSM/report.md`；D-030～034；提交 `5c2706d`/`eeb747a` |
| HET-Merged（HET-PSM-Merged） | Dataset507 中孕 9 类（ID8→6、ID9→内部8）预训练 + 早孕 Encoder-only 五折；早孕无 Side Head | 同 HET-PSM，但中孕数据来源不同；不等价 | `reports/e3_het_merged_training_report_v1.md`；中孕 checkpoint SHA `e898dbc5…` |
| R1-B / R1-C | 中孕选择性解剖监督（Target-only / Target+Context）→ 早孕 Encoder-only 五折；已归档 STOP，非 Side Head 迁移 | 不等价；仅涉及中孕预训练标签删减 | `reports/r1_selective_supervision_report_v1.md`；`6142cab` |
| M1 / M1.1 | 早孕 Decoder 末端**角度回归辅助头**（Card/Reference 双轴）；M1.1 五折完成，辅助头可学但 Full Angle 无显著改善 | 不是左右心脏分割 Side Head，也不是中孕权重迁移 | `experiments/M1_1_spatial_dual_axis/report.md`；`186475c` |
| JT-C / JT-J / JT-J-Balanced | 共享 Encoder + 独立 early/mid Decoder 联合训练；Fold 0 完成，无显著差异 | 无 Side Head，也不是早孕 ID4/ID5 辅助监督 | `/data5/xjx/zaoyun/data/project1/experiments/JT/report.md`；`067dece` |
| JT-C-ID1Heatmap / JT-C-SoftCentroid / HET-ID1-CENTROID | 早孕 ID1 热图或软质心辅助损失；Fold 0 完成，阴性 | 不是左右心脏 Side Head，也不是中孕迁移 | `jtc_id1heatmap_evaluation_v1.md`、`jtc_softcentroid_evaluation_v1.md`、`het_merged_dual_track_pilot_v1.md` |

### 2.2 部分完成：已实现/已训练，但没有正式早孕迁移评价

| 实验 | 实际状态 | 与 A/B/C 的关系 |
|---|---|---|
| HET-Merged SideLoss C-2（中孕四组 λ=0/0.05/0.10/0.20） | **中孕预训练完成**：300 epoch，四组均有 `checkpoint_final.pth` 与 `side_head.conv.weight (2,32,1,1)`、`bias (2,)`；无早孕迁移 | 提供 C 组可加载的中孕 Side Head 权重；不等于早孕迁移实验 |
| C-3b 早孕四臂（W000/W005/W010/W020，Encoder-only） | **进行中**：复用 `experiments/HET_PSM/early_trainer.py` 与原 Trainer，强制 `has_side_head=False`、早孕无 Side Loss；按当前磁盘只读状态，W000（`checkpoint_best/final`，2026-12-17 00:03）、W005（`checkpoint_best/final`，2026-12-17 07:18）训练完成但尚无正式评价；W010 仅见 `checkpoint_best/latest` 与训练进行中日志（未完成），W020 未见结果目录 | **不是 A/B/C 任一组**；只可作未来共享 Encoder 初始化/训练配置的参考，不能作为新 A 或 C 对照 |
| 历史 HET-PSM/HET-Merged B2 早孕结果 | 五折训练与评价已完成，但早孕网络无 Side Head | 只能作为无 Side Head 的历史参照，不能回答 B-A 或 C-B |

### 2.3 未做过：只有讨论/协议或完全不存在

经全仓库代码、报告、实验目录、本地 checkpoint 元数据及 Git 历史核查，以下均**未找到真实训练或评价记录**：

1. 早孕主分割网络增加 `SideMembershipHead` 并以其监督早孕 ID4/ID5；所有现有早孕 Trainer 都显式拒绝 `side_head`：
   - `experiments/HET_PSM/early_trainer.py:52-54,86-88`：`mid_decoder_and_side_head_used=False`，网络含 `side_head` 即报错；
   - `experiments/HET_MERGED_SIDE_SENSITIVITY/early_trainer.py:135-142`：同样强制拒绝；
   - 实际 checkpoint 元数据核验：`HETPSMEarly` 与 HET-Merged early W000/W005 均为 396 个张量、`side_head` 键数 0。
2. 早孕专用左右心脏目标映射（早孕 ID4=左、ID5=右）——现有 `experiments/HET_PSM/side_membership.py:83-96` 硬编码 `LEFT_LABEL_IDS=(1,2)`、`RIGHT_LABEL_IDS=(3,4)`，仅适用于中孕，不能在早孕 GT 上直接调用。
3. 中孕 Side Head 预训练权重加载到早孕新 Decoder 末端（C 组）及与随机初始化（B 组）的对照。
4. 早孕 ID4/ID5 Side Loss 对主分割或角度终点的贡献（B-A）。
5. Decoder Side Head 权重直接迁移、Side Head 特征蒸馏、Teacher-Student、早孕 Side Head Adapter。

## 3. Side Head 实际结构与迁移边界（已核实）

- `experiments/HET_PSM/het_psm_unet.py:20-48`：`HETPSMPlainConvUNet` 在 `self.decoder.stages[-1]` 注册 forward hook，抓取**最后一个 Decoder stage 卷积输出**（位于该 stage 分割头之前）；`forward_with_side()` 返回 `(seg_output, side_logits)`，`forward()` 不变。
- `experiments/HET_PSM/side_membership.py:53-69`：`SideMembershipHead` 是**单个 1×1 `Conv2d(32, 2)`**，无激活、无归一化、无 Dropout；输出 2 通道 logits（左/右），无 sigmoid（BCEWithLogits 内部处理）。
- 参数：`side_head.conv.weight (2,32,1,1)`（64）+ `bias (2,)`（2），共 **66 参数**；与 `experiments/HET_PSM/het_psm_unet.py` 的 `final_feature_channels(self.decoder)` 动态对齐，当前中孕 32 通道。
- Loss（`experiments/HET_PSM/side_membership.py:83-132`）：逐像素 masked BCEWithLogits，仅对中孕 ID1–4 有效像素监督，其余标签忽略；每例平均后对含有效像素病例平均；总损失 `L_seg + λ L_side`；无连通域、闭运算或拓扑约束。
- **关键边界**：该头挂在**中孕 Decoder 末端**，不是 Encoder 侧头。权重形状可加载到早孕网络的同位置新 Decoder 末端，但早孕 Decoder 是全新随机初始化，特征空间与中孕不同；中孕权重直接加载是否优于随机初始化，尚无任何证据（上轮 `het_merged_sidehead_transfer_feasibility_v1.md` 已指出这一点）。

## 4. 当前 A/B/C 实验设计与公平性判断

拟议三组本身设计清晰：
- **A**：早孕网络无 Side Head（仅 7 类主分割）。
- **B**：早孕网络新增 `SideMembershipHead(32)`（随机初始化）+ 早孕 ID4/ID5 Side Loss。
- **C**：同 B 网络结构，仅将 Side Head 权重替换为指定中孕 checkpoint 的 `side_head.conv.weight/bias`。

公平性前提：
1. A/B/C 必须共享**同一早孕 Encoder 初始化**（来自同一中孕 Encoder，或同一无预训练初始化）、同一主分割 7 类头随机初始化、同一 seed、同一数据/Fold/增强/patch/batch/优化器/训练预算。
2. **B−A** 衡量的是“早孕阶段加入 ID4/ID5 Side Head 辅助监督”的净贡献；**C−B** 衡量的是“中孕预训练 Side Head 权重”相对随机 Side Head 的净迁移贡献。因此 B 与 C 必须使用相同的早孕 Side Head 架构、目标映射和 λ。
3. **A 能否直接复用 C-3b 的 W010/W000 等臂？** 不能直接假定等价：C-3b 虽同样 Encoder-only 且早孕无 Side Head，但其臂间变量是中孕 Encoder 来源/λ；当前 A/B/C 要求共享同一个 Encoder 初始化并比较 Side Head，若直接拿 C-3b 某臂充 A，会引入 Encoder 来源不同、seed/数据流/训练预算可能不同的混杂，且 C-3b 尚未完成全部四臂及正式评价。若坚持复用，必须逐项核对 seed、Encoder 来源、数据流、训练轮次和评价口径全部一致；本审计建议**新立项时重跑 A（或明确采用同一 Encoder 初始化、同 seed 的同构 A 组）**，不以 C-3b 结果替代。
4. 早孕目标映射必须新建：`Left = (label == 4)`、`Right = (label == 5)`，其余忽略；不得复用中孕 `(1,2)/(3,4)` 硬编码；不要求左右心脏连通，不引入闭运算或拓扑约束。
5. 监督评价仍以现有正式实现为准（`src/cardiac_axis/evaluate.py`、固定 GT/Fold），不把中孕角度或合成角度当临床 GT。

## 5. 是否有完全重复实验、历史结果冲突及可复用资产

### 5.1 重复实验

- **没有**与当前 A/B/C 完全相同的已执行实验。
- **没有**任何早孕 ID4/ID5 Side Loss 或早孕 Side Head 权重迁移的历史训练。
- 不应把 C-3b 与拟议 A 混同；C-3b 是“不同中孕 Encoder 来源的早孕无 Side Head 迁移”，与 A/B/C 的变量不同。

### 5.2 历史口径与冲突提示

- **HET-PSM 与 HET-Merged 必须区分**：HET-PSM 使用 `Dataset503` 原 10 类中孕标签；HET-Merged 使用 `Dataset507` 9 类编码（ID8→6、ID9→内部8）。二者均早孕无 Side Head，性能数值不可混用。
- C-2c 报告（`reports/het_merged_sideloss_stageC2c_training_v1.md`）记录的是中孕训练完成、当时注明“未启动早孕迁移”；此后磁盘已有 C-3b W000/W005 完成、W010 进行中，属于状态更新而非结果冲突，不应改写旧报告。
- C-2c 中孕验证 Dice 是 `fold=all` 同 890 例训练集口径，不能作为泛化性能或 Side Head 权重优劣依据。
- 历史 HET-PSM/HET-Merged 早孕评价均为无 Side Head 的 Encoder-only 结果，不能用来推断 B-A 或 C-B。

### 5.3 可直接复用的资产（只读，不修改）

1. 中孕 C-2 四组完整 checkpoint 与训练日志：`local/het_merged_sideloss_sensitivity/results_nnunet/Dataset507_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890/nnUNetTrainer_HETMergedSideW{000,005,010,020}__nnUNetPlansFrom501__2d/fold_all/checkpoint_final.pth`（含 66 参数 Side Head）。
2. 历史 HET-Merged 中孕 checkpoint：`local/mid_pretraining/.../Dataset507_.../nnUNetTrainer_300Epochs__nnUNetPlansFrom501__2d/fold_all/checkpoint_final.pth`（SHA `e898dbc5386f…`）。
3. 中孕 Side Head 实现与损失：`experiments/HET_PSM/side_membership.py`、`experiments/HET_PSM/het_psm_unet.py`；早孕 Encoder-only 迁移与确定性训练框架：`experiments/HET_PSM/encoder_transfer.py`、`experiments/HET_PSM/early_trainer.py`、`experiments/HET_MERGED_SIDE_SENSITIVITY/early_trainer.py`。
4. 正式早孕评价：`src/cardiac_axis/evaluate.py`、`local/phase0/fixed_gt_v1.csv`、`local/phase0/fold_v2.csv`、`scripts/56_evaluate_het_merged_sideloss_early_fold0.py`；历史 HET-Merged 早孕基线指标（`local/evaluation_merged/het_merged/`、`local/evaluation_merged/e3_merged/`）。
5. 中孕 C-2 四组中孕 checkpoint 的 SHA 与元数据：`reports/het_merged_sideloss_stageC2c_training_v1.md`。

## 6. 尚未解决的问题与最小新实验

### 6.1 真正未解决的问题

1. 早孕 ID4/ID5 左右心脏辅助监督本身能否改善早孕 Card/Reference/Full 角度测量或 ID4/ID5 Dice（B−A）——完全未知。
2. 中孕 Side Head 预训练权重加载到早孕随机 Decoder 末端，是否优于随机初始化 Side Head（C−B）——完全未知；由于特征空间不同，存在无效或负迁移风险。
3. 早孕专用 ID4/ID5 目标映射、Side Head 接入早孕 Decoder 末端后的形状与梯度路径尚未实现/验证。
4. λ 对早孕辅助监督的影响未定；现有证据仅来自中孕 C-2c，且 Side Loss 约在 17–18 epoch 饱和、末期梯度占比很低（λ=0.10 时约 0.82%），不能直接外推早孕效果。

### 6.2 最小新实验建议（需另行批准，不自动启动）

- **Fold 0 单折机制筛选**，固定同一中孕 Encoder 初始化、同一早孕主头初始化、同一 seed、同一数据/增强/优化器/300 epoch，先固定一个 λ（建议沿用 0.10，但不据此宣称最优）：
  - **A**：无 Side Head（主分割 7 类）。
  - **B**：早孕 `SideMembershipHead` 随机初始化 + 早孕 ID4/ID5 masked BCE。
  - **C**：同 B，但加载同一中孕 checkpoint 的 `side_head.conv.weight/bias`。
- 先实现并单测早孕 ID4/ID5 映射，确保其余标签忽略、不引入连通性/闭运算/拓扑约束；核验 B/C 网络同构、主头逐张量一致。
- 评价沿用现有正式 `src/cardiac_axis/evaluate.py`、`fixed_gt_v1.csv`、Fold 0 125 例、`checkpoint_best`、`--disable_tta`、Bootstrap 10,000/seed 42；主终点 Full Angle MAE，辅以 Card/Reference MAE、ID4/ID5 Dice、测量覆盖率、>10°/>20° 失败率；预先冻结成功与停止阈值，不得用合成/中孕角度作 GT 或模型选择。
- 在 Fold 0 未证明 B−A 或 C−B 有价值前，不扩大五折、不调参追结果、不读取外部/前瞻测试集选参。

## 7. 最终判断

**CONDITIONAL GO。**

- 没有历史重复实验；A/B/C 是真正未做过的新问题，具备可实施基础。
- 现有 HET-PSM/HET-Merged/C-3b/R1/M1/JT/ID1 辅助实验均只能提供架构、训练与评价基础设施，不能替代 A/B/C 的因果对照。
- 必须先完成两项前置改造后再批训练：① 早孕专用 ID4/ID5 目标映射与 Side Head 接入；② 同构 A/B/C 的 Encoder/主头/seed 严格对齐（不复用 C-3b 代 A）。
- 当前最大未解风险是中孕 Side Head 权重与早孕随机 Decoder 特征空间不匹配（C−B 可能无收益），以及早孕左右心脏辅助监督本身是否有效（B−A 未知）。

本轮结束，等待人工批准后再立项。
