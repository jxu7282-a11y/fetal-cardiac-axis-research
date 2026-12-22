# HET-Merged SideLoss 阶段 C-1：四组权重敏感性实验准备审计

日期：2026-12-12
对象：HET-Merged 中孕预训练（非 HET-PSM）
性质：只读准备审计。未训练、未推理、未使用 GPU、未修改任何配置/权重/数据。

## 1. 结论

**判定：CONDITIONAL READY。** 四组 `0 / 0.05 / 0.10 / 0.20` 可以公平开展，但**当前历史训练管线不足以直接保证“唯一变量是 Side Loss 权重”**：nnU-Net 入口未设置全局种子，默认启用 `cudnn.benchmark=True`，且训练 DataLoader 使用多线程非确定性增强。若直接照抄现有启动方式，四组的数据顺序与增强序列会不同，权重效应与随机效应混杂。

需要在 C-2 增加三类最小控制后才可正式训练：
1. **固定初始化与数据顺序**：所有组使用同一 `--pretrained_weights` 初始化快照（或同一 seed 且验证逐张量一致），并固定增强 RNG。
2. **0 权重组保留 Side Head**：只把 `side_weight` 设为 0，仍构建 `HETPSMPlainConvUNet` 与 66 参数 Side Head；**不能**用 E3-Merged 代替。
3. **0.1 组需重训**：历史 0.1 checkpoint 有重要复用价值，但其训练时没有上述随机控制，不能作为本四组实验的正式同批对照。

## 2. 现有资产与可复用性

| 资产 | 路径 | 可否复用 | 说明 |
|---|---|---|---|
| HET-Merged 0.1 中孕 checkpoint_final | `local/het_psm_merged/mid_pretraining/results_nnunet/Dataset507_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890/nnUNetTrainer_HETPSMMid__nnUNetPlansFrom501__2d/fold_all/checkpoint_final.pth` | **可复用为历史基准，不能直接作新四组正式对照** | SHA256 `6ef6e640…edeb6`，epoch 300，9 类，Side Head 严格加载；但训练时未固定种子/数据顺序 |
| HET-Merged 0.1 checkpoint_best | 同目录 `checkpoint_best.pth` | 可复用为历史评价基准 | SHA256 `acbc81e2…c336c`；历史评价协议使用 best |
| HET-Merged 0.1 早孕 Fold 0 | `local/het_psm_merged/early_finetune/results_nnunet/Dataset501_EarlyRetroCardiac/nnUNetTrainer_HETPSMEarly__nnUNetPlans__2d/fold_0/checkpoint_best.pth` | 可复用为历史 0.1 Fold 0 基线 | 已训练完成 300 epoch |
| HET 0.1 Fold 0 逐例评价 | `local/evaluation_merged/het_merged/internal_case_level.csv` | 可复用为历史对照数值 | 含 Fold 0 125 例：Card 125、Ref/Full 124、ID4/ID5 Dice 125 |
| E3-Merged 中孕 Encoder（E1） | `local/mid_pretraining/results_nnunet/Dataset507_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890/nnUNetTrainer_300Epochs__nnUNetPlansFrom501__2d/fold_all/checkpoint_final.pth` | 可复用为初始化来源，**不可作 0 权重对照** | 无 Side Head、训练目标无 `L_side`，与 HET 网络结构不同 |
| E3-Merged 早孕 Fold 0 | `local/e3_merged/results_nnunet/Dataset501_EarlyRetroCardiac/nnUNetTrainer_E3EncoderOnly__nnUNetPlans__2d/fold_0/checkpoint_best.pth` | 仅作外部参照 | Encoder 来自 E1，不是四组实验内的 0 权重 |
| 早孕迁移实现 | `experiments/HET_PSM/early_trainer.py`、`experiments/HET_PSM/encoder_transfer.py` | 可直接复用 | 仅迁移 Encoder 256 项/64 唯一张量；Decoder 与 7 个分割头全新初始化；早孕无 Side Loss |
| 早孕评价入口 | `src/cardiac_axis/evaluate.py::evaluate_mask_dir` | 可直接复用 | 输出 `card_error`、`ref_error`、`full_error`、ID4/ID5 Dice；GT 为 `local/phase0/fixed_gt_v1.csv` |
| Fold 0 评价脚本 | `scripts/49_evaluate_measurement_aware_fold0.py` | **不能直接复用，需参数化** | 硬编码 `nnUNetTrainer_MeasurementAware`、`OUT` 与 E0 预测映射；协议本身可复用 |
| 早孕训练入口 | `scripts/19_train_het_psm_b2.sh` | 可复用并改造 | 需把结果根、checkpoint、Trainer 与 seed 参数化；禁止覆盖历史目录 |

**直接回答：** E3-Merged **不能**作为 0 权重对照。它不是“HET 网络把 `side_weight` 设为 0”，而是没有 Side Head 的 PlainConvUNet，且 Encoder 初始化来自 E1-Merged，与 HET-Merged 0.1 的历史初始化不同。用它代替会把“结构差异 + 初始化差异”混入权重比较。

## 3. 历史配置核对

| 项目 | HET-Merged 实际值 | 证据 |
|---|---|---|
| Trainer | `nnUNetTrainer_HETPSMMid` | 训练日志外部 Trainer 解析 |
| Dataset | `Dataset507_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890`，890 例 | driver log / dataset.json |
| Plans | `nnUNetPlansFrom501`，2d | driver log |
| Fold | `all`，`tr_keys == val_keys` | nnU-Net `do_split()` |
| Patch / batch | `[768,768]` / 5 | plans |
| Epoch | 300，每 epoch 250 train / 50 val iterations | Trainer 默认 + 日志 |
| 优化器 | SGD，initial_lr `1e-2`，weight_decay `3e-5`，PolyLR | `nnUNetTrainer` 默认 |
| 增强 | 同 nnU-Net 训练增强；`oversample_foreground_percent=0.33` | plans / 日志 |
| Side Head | 最终 decoder 特征 32→2，1×1 Conv，66 参数 | `het_psm_unet.py` |
| Side 权重 | `0.1`，硬编码 `SIDE_WEIGHT` | `mid_trainer.py:16,39` |
| 中孕初始化 | **随机初始化，未用 E1-Merged 权重** | 训练报告 §4.2 |
| B2 | Encoder-only，Decoder+7 头全新，Side Head 不迁移，早孕无 Side Loss | `early_trainer.py` / audit |
| 早孕预算 | Dataset501，`nnUNetPlans`，2d，300 epoch，Fold 0 496/125 | 日志 |

**训练成本基线：** 中孕每 epoch 约 60–95 s（典型 73 s），300 epoch 约 6.0–6.5 h/组；早孕 Fold 0 约 1.5–4.5 h（历史受 GPU 竞争影响）。四组中孕串行约 24–26 h；若每组再做 Fold 0 早孕迁移，另约 6–12 h。全部五折早孕迁移则约 30–45 h，需按 GPU 实际占用重估。

## 4. 四组冻结方案（C-2 必须执行）

### 4.1 唯一变量

仅改变 `side_weight ∈ {0, 0.05, 0.10, 0.20}`。

必须保持：
- 同一 Dataset507（890 例）、同一标签空间（内部 0–8，ID9→ID8）。
- 同一 `HETPSMPlainConvUNet`，8 stage、9 类输出、Side Head 32→2（66 参数）。**0 权重组也保留 Side Head**，仅不把 `L_side` 加入总 Loss；这样网络结构、参数量、优化器参数组完全一致。
- 同一 Plans `nnUNetPlansFrom501`、patch `[768,768]`、batch 5、300 epoch、每 epoch 250/50 iteration。
- 同一 SGD、`initial_lr=1e-2`、`weight_decay=3e-5`、PolyLR、梯度裁剪 12。
- 同一训练增强、`oversample_foreground_percent=0.33`。
- 同一初始化快照与同一数据顺序（见 4.2）。

### 4.2 初始化与随机性控制

现有训练器/入口的缺口：
- `nnUNetv2` 训练入口未调用 `torch.manual_seed` / `np.random.seed` / `random.seed`。
- `run_training()` 明确设置 `cudnn.deterministic=False`、`cudnn.benchmark=True`。
- `get_dataloaders()` 默认使用 `NonDetMultiThreadedAugmenter`，增强序列非确定。
- 训练日志只记录标量 Loss，不记录每步采样 case/增强参数。

因此 C-2 至少要新增：
1. 一个统一 seed 环境变量（建议 `HET_SIDE_SEED=42`），在 Trainer `__init__`/`initialize` 与 DataLoader 构造前设置。
2. `torch.backends.cudnn.deterministic=True`、`benchmark=False`；固定 `torch`/NumPy/Python RNG。
3. 训练 DataLoader 使用单进程确定性路径（`nnUNet_n_proc_DA=0` 或 `SingleThreadedAugmenter`），并记录每个 Batch 的 case key与增强参数摘要；四组必须使用同一数据顺序。
4. **初始化快照**：先以同一 seed 构建一次 `HETPSMPlainConvUNet` 并保存为临时 `.pth`（不入 Git、不覆盖历史），四组均从该快照加载全部网络参数（含 Side Head），再训练。这样避免“同 seed 但构建顺序不同”导致初始化漂移。
5. 0 权重组的 `L_total = L_seg + 0.0 * L_side` 仍应计算 `L_side`（用于监测与日志），但不应让 `0 * L_side` 产生任何参数更新；实现上可保留 `l_side` 标量记录，反向图只连 `L_seg`，避免无意义计算图开销。

若无法实现上述控制，四组只能算“独立重训的敏感性探索”，不能声称唯一变量严格为权重。

### 4.3 产物与目录隔离

建议 C-2 新建独立根，例如 `local/het_merged_sideloss_sensitivity/`，每组一个 Trainer 名或结果子目录：
- `w000/`、`w005/`、`w010/`、`w020/` 的 `checkpoint_best/final`、日志、`plans.json`、`dataset.json`、初始化快照哈希。
- 禁止写入 `local/het_psm_merged/` 历史目录；禁止覆盖 0.1 历史 checkpoint。
- 每组保存 `seed_manifest.json`：Python/NumPy/Torch seed、cudnn 设置、DataLoader 进程数、初始化快照 SHA256、数据顺序哈希。

## 5. 训练过程梯度监测方案

在 Epoch 10、25、50、100、300 做与阶段 B 相同的只读归因。要求：
- 四组使用**同一固定 Batch**（建议沿用阶段 B 的 8 个 seed 42–49 Batch，或固定 8 个 case 的确定性验证式 Batch，避免增强差异）。
- 每次记录：`L_seg`、`L_side`、`0.1×L_side`（或对应权重）、Encoder 全局梯度范数、Stage 0–6 分层梯度范数（按实际结构；历史 Encoder 为 8 stage，若报告写 0–6 需明确缺 Stage 7 或改为 0–7）、Cosine Similarity。
- 诊断前后逐张量比较参数，确保 `CHANGED_PARAMS=0`；不得调用 optimizer/scheduler/backward 更新。
- 监测脚本应作为 C-2 独立脚本，不修改 Trainer 的训练逻辑；只读 checkpoint 与固定 Batch。

**注意：** 现有阶段 B 报告使用 Stage 0–7（8 个 stage）；本阶段要求写 Stage 0–6。C-2 报告需明确采用实际 8 stage，或说明为何只统计 0–6，不能静默漏掉 Stage 7。

## 6. 早孕迁移与评价

### 6.1 迁移入口

`experiments/HET_PSM/early_trainer.py` 可直接复用：
- 从每组中孕 `checkpoint_final.pth` 仅加载 Encoder（256 state_dict 项 / 64 唯一张量）。
- Decoder 与 7 个早孕分割头全新随机初始化。
- 不加载 Side Head，早孕无 Side Loss。
- 沿用 `local/nnunet_preprocessed/Dataset501_EarlyRetroCardiac/splits_final.json`，Fold 0 为 496 train / 125 validation。

需要改造的只是**参数化**：
- `HETPSM_MID_CHECKPOINT` 指向每组中孕 checkpoint。
- `HETPSM_AUDIT_DIR` 指向每组独立审计目录。
- `nnUNet_results` 指向每组独立早孕结果根。
- 固定早孕初始化 seed，确保四组 Decoder/头初始化一致（现有 Trainer 未设置早孕 seed）。

### 6.2 评价入口

协议可复用，脚本不能直接复用：
- `scripts/49_evaluate_measurement_aware_fold0.py` 硬编码 `nnUNetTrainer_MeasurementAware` 与 `OUT`，且以 E0 预测为输入映射；需参数化为通用 `--trainer/--results/--out`。
- 评价函数 `src/cardiac_axis/evaluate.py::evaluate_mask_dir` 已输出 `card_error`、`ref_error`、`full_error`、`dice_id4`、`dice_id5`，可直接作为主/次终点。
- 正式 GT 使用 `local/phase0/fixed_gt_v1.csv`；Fold 0 125 例的 `manual_card_axis`、`manual_ref_axis`、`gold_card_axis` 均完整。
- 不得使用医生 Card/Reference 单轴评价；现有 `fixed_gt_v1.csv` 的 `manual_card_axis`/`manual_ref_axis` 是正式单轴 GT。
- 统一使用 `checkpoint_best.pth`、`--disable_tta`、10000 次 UID 配对 Bootstrap、seed 42。

### 6.3 现有 0.1 评价结果

`local/evaluation_merged/het_merged/internal_case_level.csv` 已含 Fold 0 的 125 例逐例结果：
- `card_error` 125 个非空。
- `ref_error` / `full_error` 124 个非空（1 例 Reference/Full 不可用，与历史记录一致）。
- `dice_id4` / `dice_id5` 125 个非空。

但它是历史 0.1 B2 `checkpoint_best` 的结果，早孕训练也没有本阶段的 seed 控制。因此：
- 可作为**历史参照**；
- **不能**作为新四组正式 0.1 对照，除非 C-2 明确接受“历史 0.1 不重训、只重训其余三组”的混杂设计。按严格公平性，建议 0.1 也重训。

## 7. 需要新增的最少代码

1. **Trainer 包装/子类**（建议 `experiments/HET_PSM/sensitivity_trainer.py`）：
   - 从环境变量读取 `HET_SIDE_WEIGHT` 与 `HET_SIDE_SEED`；
   - 继承 `nnUNetTrainer_HETPSMMid`，仅覆盖 `side_weight`；
   - 在 `initialize()` 前设置全局 seed、cudnn deterministic；
   - 可选：加载统一初始化快照。
2. **训练入口脚本**（建议 `scripts/53_train_het_merged_sideloss_sensitivity.sh`）：
   - 四组串行/并行调度，独立结果根；
   - 固定 `nnUNet_n_proc_DA=0` 或确定性 DataLoader；
   - 记录 seed manifest 与初始化 SHA256；
   - 拒绝覆盖已有 checkpoint。
3. **梯度监测脚本**（建议 `scripts/54_het_merged_sideloss_gradient_monitor.py`）：
   - 固定 Batch、Epoch 10/25/50/100/300 加载 checkpoint；
   - 只读 `autograd.grad`，输出 JSON/CSV 到实验目录（按项目规则，正式产物不入 Git）。
4. **评价参数化**（建议修改/新增 `scripts/55_evaluate_sideloss_sensitivity_fold0.py`）：
   - 复用 `evaluate_mask_dir`；
   - 支持每组 Trainer/结果根/输出目录；
   - 输出 Card、Reference、Full、ID4/ID5 Dice、>10°/>20° 失败率、逐例配对与 Bootstrap。
5. **四组统一 Side Head 优化规则**：为严格保证唯一变量，四组都保留 Side Head 且都纳入同一优化器参数组，训练逻辑统一计算 `L_total = L_seg + w * L_side`。`w=0` 时 `L_side` 梯度为零，但权重衰减仍可能使 Side Head 漂移；因此**四组统一对 Side Head 关闭 weight decay（或统一设 `requires_grad=False`）**，不能只对 0 组特殊处理。推荐统一参数组：主干 `weight_decay=3e-5`，Side Head `weight_decay=0`；这样 0、0.05、0.10、0.20 的差异只剩 `w`。

## 8. 实验混杂因素

| 风险 | 影响 | 处理 |
|---|---|---|
| 未固定全局 seed | 四组初始化、增强、数据顺序不同 | C-2 必须新增 seed 控制与初始化快照 |
| 多线程 DataLoader | 同 seed 仍可能不同 Batch 顺序 | 使用单进程确定性 loader，记录每 Batch key |
| `cudnn.benchmark=True` | 卷积算法选择不稳定 | 设 deterministic=True、benchmark=False |
| Side Head 的 weight decay | 若只对 0 组冻结，会引入权重之外的差异 | 四组统一 Side Head `weight_decay=0`（或四组统一冻结）；不得只特殊处理 0 组 |
| E3-Merged 初始化不同 | 不能作 0 对照 | 明确排除；0 组必须用 HET 结构重训 |
| 早孕 Decoder 初始化未固定 | 四组早孕结果差异混入初始化噪声 | 早孕阶段同样固定 seed 并保存初始化快照 |
| 历史 0.1 未受控 | 与新三组不可严格比较 | 建议 0.1 重训；历史 0.1 仅作外部参照 |
| 仅 Fold 0 评价 | 样本 125，Po 更少，统计功效有限 | 明确 Fold 0 为筛选阶段；不据此宣称最终结论 |
| GPU 竞争 | 训练时长波动，可能影响调度但不影响数学 | 固定 GPU、记录实际耗时 |

## 9. 预计成本

| 阶段 | 单组 | 四组 |
|---|---|---|
| 中孕预训练 300 epoch | 约 6.0–6.5 h | 约 24–26 h |
| 中孕梯度监测 5 个 epoch 点 | <0.5 h | 约 1–2 h |
| 早孕 Fold 0 300 epoch | 约 1.5–4.5 h | 约 6–18 h |
| 早孕 Fold 0 评价 | <0.5 h | 约 1–2 h |
| 合计（仅 Fold 0） | — | 约 32–48 h |

若四组都做五折早孕迁移，另需约 24–40 h；建议先做 Fold 0 筛选，避免一次性投入全部五折。

## 10. 最终回答

1. **是否可以公平开展四组实验？** 可以，但必须先补齐 seed、cudnn deterministic、确定性 DataLoader 与统一初始化快照；否则只能算探索性重训，不能称唯一变量严格为权重。
2. **哪些历史 checkpoint 可以复用？** HET-Merged 0.1 中孕 final/best、HET 0.1 早孕 Fold 0 best、以及 `local/evaluation_merged/het_merged/internal_case_level.csv` 可作历史参照；E3-Merged 只能作外部参照，不能作 0 权重对照。
3. **是否需要重新训练 0.1 组？** 按严格公平性，**建议重训**；历史 0.1 可保留为外部参照，但不建议直接充当新四组的 0.1 臂。
4. **四组如何保证唯一变量是 SideLoss 权重？** 同数据/标签/结构（0 组也保留 Side Head）/Plans/patch/batch/优化器/增强/300 epoch；同初始化快照、同 seed、同数据顺序、同 cudnn 设置；仅 `side_weight` 不同。
5. **是否可以进入阶段 C-2 实施？** **可以进入 C-2 的代码与 smoke 准备，但在完成 seed/初始化快照/确定性 DataLoader 三项控制前，不应启动四组正式 300-epoch 训练。** 本报告不建议直接开训。
