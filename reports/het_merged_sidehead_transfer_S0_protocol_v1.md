# HET-Merged Side Head 跨孕周迁移实验 S0 协议（冻结稿）v1

日期：2026-12-17  
性质：只读分析与协议冻结；未训练、未推理、未用 GPU、未改代码/checkpoint/GT/Fold/Manifest，未执行 Git 操作。  
范围：HET-Merged 中孕 λ=0.1 checkpoint → 早孕 Dataset501 Fold 0；A/B/C 三组 Side Head 迁移对照。**本报告只冻结协议，不启动 S1 训练。**

## 0. 结论

**CONDITIONAL GO**：协议可冻结并执行，但必须满足并人工批准以下三项前置条件后才能进入 S1：

1. **早孕 Side Head 接入方式**：中孕 Side Head 挂在 `decoder.stages[-1]` 输出（32 通道、全分辨率）的 `1×1 Conv2d(32→2)`；早孕网络必须新增同位置、同形状的 `SideMembershipHead(32)`，A 组不构建该头，B/C 构建；B/C 在优化器中把 Side Head 单独分组并设 `weight_decay=0`，A 组无此组。
2. **早孕 λ_early 尚未有直接证据**：中孕 C-2c 只证明 λ=0.10 在中孕训练中“早期干预强、后期衰减、未见系统性冲突”，不能直接证明早孕最优。本协议建议固定候选 **λ_early = 0.10**，作为唯一主比较值；这是**待人工批准的候选而非最优结论**。若批准后进入 S1，先只跑 0.10 的 A/B/C；不得在 S1 内同时扫描多个 λ。
3. **A 组不得复用 C-3b 结果**：C-3b 四臂早孕无 Side Head、无早孕 Side Loss，且其变量是中孕 Encoder 来源/λ；不是本协议 A/B/C 的任一组。必须新跑同 Encoder、同 seed 的同构 A 组。

## 1. Checkpoint 来源及哈希

### 1.1 中孕 Encoder 与 Side Head 的共同来源（唯一）

三组 A/B/C **共同且仅使用这一个中孕 checkpoint**，Encoder 和 Side Head 必须来自同一文件：

- 路径：`local/het_merged_sideloss_sensitivity/results_nnunet/Dataset507_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890/nnUNetTrainer_HETMergedSideW010__nnUNetPlansFrom501__2d/fold_all/checkpoint_final.pth`
- SHA256：`a5cf00307d36d95aae47e5b68131172ee7aeb5d6de98a40316bc420146c35d56`
- 大小：371,082,203 B；`current_epoch=300`；`trainer_name=nnUNetTrainer_HETMergedSideW010`；`network_weights` 398 张量。
- 包含：Encoder 128 个 state_dict 条目（64 个唯一张量，18,881,184 参数）；Side Head 2 个张量 `side_head.conv.weight` `(2,32,1,1)`、`side_head.conv.bias` `(2,)`，共 66 参数；其余中孕 Decoder 与 9 类头共 140 条目，本协议中**不使用**。
- 核验方式：CPU 只读 `torch.load` 与 `sha256sum`。该 SHA 与 `reports/het_merged_sideloss_stageC3a_readiness_v1.md:19`、C2c 报告一致。

### 1.2 不使用/不得作为来源的 checkpoint

| 来源 | 原因 |
|---|---|
| C-2c λ=0/0.05/0.20 其它三组 | 不是本协议冻结的 λ=0.1；不进入 A/B/C 主比较 |
| 历史 HET-PSM / HET-PSM-Merged Dataset503 | 不是 Dataset507 HET-Merged；禁止混淆 |
| C-3b 早孕 W000/W005/W010/W020 | 中孕 Encoder 来源不同且无早孕 Side Head；不得作为 A 或替代品 |
| C-3b W010 中孕源（与 §1.1 同文件） | 禁止改写/复制；只读加载 |

## 2. 三组完整配置

### 2.1 三组定义

| 项 | A | B | C |
|---|---|---|---|
| 早孕主网络 | `PlainConvUNet`（3 通道输入、7 类输出） | 同 A + `SideMembershipHead(32)` | 同 B |
| Encoder 初始化 | 来自 §1.1 中孕 checkpoint（128/128 逐张量相等） | 同 A（同一文件、同一 SHA） | 同 A |
| 早孕 Decoder/7 类主分割头 | 全新随机初始化（同一 seed，逐张量哈希一致） | 同 A | 同 A |
| Side Head 初始化 | 无 | 随机初始化（同一 seed，见 §4） | 加载 §1.1 的 `side_head.conv.weight/bias`（严格形状匹配、CPU 加载后复制到设备） |
| 早孕 SideLoss | 无 | 有：`L_total = L_seg + λ_early * L_side_early` | 同 B |
| 训练数据 | Dataset501 EarlyRetroCardiac，Fold 0（496 train / 125 val） | 同 A | 同 A |
| 训练配置 | 见 §2.2 | 同 A（仅加 SideLoss） | 同 B（仅 Side Head 初始化不同） |
| 推理模型 | 主分割头输出 7 类；不加载 Side Head 结果 | 主分割头输出 7 类；推理时不使用 Side Head | 同 B |

### 2.2 共享训练配置（三组完全相同）

与 C-3b 已冻结协议保持一致，避免引入新变量：

- 数据：`Dataset501_EarlyRetroCardiac`，Fold 0，496 train / 125 val。
- Plans/配置：`nnUNetPlans` / `2d`，patch 768×768，batch 5。
- 网络：`dynamic_network_architectures.architectures.unet.PlainConvUNet`，8 stages、features `[32,64,128,256,512,512,512,512]`、InstanceNorm2d、LeakyReLU、deep supervision。
- 优化器：SGD `lr=0.01`、momentum=0.99、nesterov；PolyLR；300 Epoch；统一 `clip_grad_norm_(network.parameters(), 12)`。
- 增强：官方 Fold 0 训练增强；`SingleThreadedAugmenter`；每 step 前按 `(batch_seed, epoch, iteration)` 重播种；`nnUNet_compile=0`。
- 确定性：`cudnn.deterministic=True`、`benchmark=False`、`allow_tf32=False`、`torch.use_deterministic_algorithms(True, warn_only=True)`；`OMP/MKL/OPENBLAS_NUM_THREADS=1`。
- 早孕 seed / batch_seed：42 / 1042。
- 结果根与命名：每臂独立目录，不得覆盖 C-3b 现有 `local/het_merged_sideloss_sensitivity/early_fold0_results/` 与任何历史文件；S1 立项时另定新根目录，三臂使用不同 Trainer 名。

### 2.3 比较含义

- **B − A**：早孕阶段加入 ID4/ID5 Side Head 辅助监督的净贡献。
- **C − B**：在早孕网络结构、早孕 SideLoss、训练随机流均相同的前提下，加载中孕预训练 Side Head 权重相对随机初始化的净迁移贡献。
- **C − A**：完整迁移方案相对无 Side Head 基线的总收益。

### 2.4 中孕 Side Head 实际结构与早孕接入

依据 `experiments/HET_PSM/het_psm_unet.py:20-48`、`experiments/HET_PSM/side_membership.py:38-69`：

- 中孕头挂在 `self.decoder.stages[-1]` 的 forward hook 输出（最后一个 Decoder stage 的卷积输出，位于该 stage 分割头之前）；通道数由 `final_feature_channels(self.decoder)` 动态读取，当前为 32；空间分辨率与最终分割输出同分辨率（全分辨率）。
- 单个 `Conv2d(32, 2, kernel_size=1)`，无激活、无归一化、无 Dropout；输出 `[B,2,H,W]` logits（channel 0=Left，channel 1=Right），BCEWithLogits 内部处理 sigmoid；总参数 66。
- 早孕 `PlainConvUNet` 的 Decoder 最后一 stage 输出通道同为 32（Plans 相同）；因此新增同名 `SideMembershipHead(32)` 后，C 组可通过 `state_dict` 严格加载 §1.1 的两张量，无需 Adapter 或投影层。
- B/C 的网络必须保留 `forward(x)` 原输出不变，仅在训练时通过专用入口（如 `forward_with_side(x)`）同时返回主分割输出和 Side logits；Side Head 不得改变主分割头的结构或输出维度。

## 3. 早孕 SideLoss 公式与 λ 候选

### 3.1 已核实的中孕原始实现（仅供参考，不直接调用）

依据 `experiments/HET_PSM/side_membership.py:83-132`、`experiments/HET_PSM/mid_trainer.py:70-104`：

- 目标：`Left = (label==1)|(label==2)`，`Right = (label==3)|(label==4)`；其余 ID 全部 `valid=0` 忽略；每个有效像素同时监督两通道（Left 像素目标 `[1,0]`，Right 像素目标 `[0,1]`）。
- 公式：
  `L_side = [1 / N_valid_cases] * Σ_b ( [1 / N_valid_pixels(b)] * Σ_p valid(b,p) * (BCEWithLogits(z_left(b,p), t_left(b,p)) + BCEWithLogits(z_right(b,p), t_right(b,p))) )`
  其中 `BCEWithLogits` 为逐像素、默认 reduction（内部 sigmoid）；`valid` 在原实现中同时在两通道上乘掩码，`N_valid_pixels` 为 `valid` 的像素总数（两通道共用同一 valid mask）。
- 无类别权重、无 Dice、无连通性/闭运算/拓扑约束；空 batch 返回可微零。
- 总 Loss：`L_seg + side_weight * L_side`；中孕 λ 取值 `0/0.05/0.10/0.20`（`experiments/HET_MERGED_SIDE_SENSITIVITY/trainer.py:335-348`）；`clip_grad_norm_(network.parameters(), 12)`；Side Head 参数组 `weight_decay=0`（`trainer.py:213-229`）。

### 3.2 早孕独立目标映射（必须新建，不得复用中孕函数）

依据 `docs/project/06_LABEL_SEMANTICS.md` 与 `reports/het_merged_sidehead_transfer_feasibility_v1.md`：

- 早孕 Dataset501：ID4=左侧心脏，ID5=右侧心脏；ID1/2/3/6 与背景均忽略。
- 独立函数（建议命名 `early_side_membership_targets`）：`left = (label == 4)`，`right = (label == 5)`，`valid = left | right`；其余全部忽略；两通道目标分别为 `[1,0]` 与 `[0,1]`，仅对有效像素计算 BCE。
- 不得修改或复用 `side_membership_targets()` 的中孕硬编码 `(1,2)/(3,4)`；早孕主分割 7 类标签、GT 与主头不变。
- 不要求 ID4/ID5 连通，不引入闭运算、连通域或拓扑约束。
- 公式与中孕同样为逐像素 `binary_cross_entropy_with_logits(reduction="none")` 乘以 valid mask，按每例有效像素平均、再对含有效像素病例平均；空 batch 可微零；无类别权重。

### 3.3 λ_early 候选（待人工批准）

**建议固定候选：`λ_early = 0.10`。**

依据（均为中孕证据，仅作候选依据，不外推为早孕最优）：
1. HET-PSM / HET-Merged 历史实现默认 `SIDE_WEIGHT = 0.1`（`experiments/HET_PSM/mid_trainer.py:16`；D-030）。
2. C-2c λ=0.10 在中孕 300 epoch：Side Loss 约 17–18 epoch 饱和，训练前 10 epoch 加权 Side 梯度约为主分割的 47%（`r=47.0%`, `q=1.277`），ep100 约 3.97%，ep300 约 0.82%；未见系统性梯度冲突（10 个 Batch 中仅 1 个轻微负余弦）。
3. λ=0.20 在 ep100 出现 Stage 6–7 的 `r≈35%`、`q=1.19`，中孕末 epoch Dice 四组最低；λ=0.05 在 ep10 的 `r=15.6%`。相对而言 0.10 是已有梯度证据中较居中、风险较低的候选。
4. **早孕无任何 SideLoss 权重试验记录**；早孕图像尺度、心脏占前景比例（Fold 0 Gold 中位 ID4+ID5 像素约 7,616，约占非背景像素 6.4%）与中孕不同。0.10 仅作为首轮固定值，S1 不得因中途结果调 λ。

若人工要求更保守，可考虑 0.05；但本协议建议 **0.10 作为唯一主值**，以与中孕冻结配置及历史默认对齐；最终以人工批准为准。

## 4. 初始化与随机性控制

### 4.1 主网络逐张量一致

- 三组必须在构建网络前以同一 seed（`HET_EARLY_SEED=42`）调用同一套全局 RNG 播种（Python/NumPy/Torch/CUDA），随后按相同顺序构建 Encoder/Decoder/7 类头。
- **关键顺序约束**：先构建主网络（`PlainConvUNet` 的 Encoder + Decoder + 7 类头），再单独构建 Side Head；不得在 B/C 中于主网络构造中途插入 Side Head 的随机初始化，否则会改变后续主网络参数的 RNG 消耗顺序。
- 推荐实现：
  1. 所有组均构造无 Side Head 的主网络（同一种子、同一构造代码路径），并立刻保存/校验主网络全部非 Encoder 参数（140 个 state_dict 条目）的内容 SHA256；
  2. 仅在 B/C 上构造 `SideMembershipHead(32)`；主网络构造与权重加载完成后，再对 Side Head 显式初始化（例如 `torch.nn.init.kaiming_uniform_` 或等价固定规则），或在独立子 RNG 下初始化，确保**不消耗主网络构造所用的主 RNG 流**；
  3. 三组的主网络参数（除 Encoder 外）必须在训练开始前逐张量一致；A 与 B/C 的主分割头/Decoder 内容哈希必须相同。
- 写入训练审计日志：`decoder_content_sha256`（非 Encoder 条目）、`side_head_init_mode`、`side_head_sha256`（B/C 各自记录，C 等于 §1.1 权重哈希）。

### 4.2 Encoder 初始化

- 三组均从 §1.1 同一 `checkpoint_final.pth` 通过 `experiments/HET_PSM/encoder_transfer.py::transfer_encoder_weights` 只复制 Encoder 条目；复制后校验 128/128 state_dict 条目与中孕相等（`encoder_entries_not_equal_to_mid=[]`），Decoder/主头/（B/C）Side Head 不被 transfer 改写。
- Encoder 是唯一来自中孕的主网络部分；A/B/C 的 Encoder 必须逐张量完全一致。

### 4.3 数据顺序与训练随机流

- 三组共享 `seed=42`、`batch_seed=1042`；每训练 step 前按 `(batch_seed, epoch, iteration)` 重播种 Python/NumPy/Torch/CUDA RNG；`SingleThreadedAugmenter` 无预取/无 worker；关闭 `torch.compile`。
- 首轮 S1 前须用 CPU/GPU 只读 smoke 验证：连续若干 step 三组病例 key、image、target 逐比特一致；主网络初始参数（Decoder/主头）逐张量一致；B/C 的 Side Head 初始化按设计分别不同/加载。
- 已知局限沿用 C-2c/C-3b：`nll_loss2d` 的 CUDA 实现无确定性版本，只声明统计可复现，不宣称位级可复现。

### 4.4 Side Head 与优化器

- B/C 的优化器将参数分为 `backbone`（含 Encoder、Decoder、7 类头）与 `side_head` 两组；Side Head 组 `weight_decay=0`，其余超参与 A 相同；梯度裁剪统一对 `network.parameters()` 执行一次（`clip_grad_norm_(..., 12)`）。
- A 组无 Side Head 参数、无 Side Loss；B/C 的 `L_total = L_seg + λ_early * L_side`。
- 推理时：三组都只使用主分割头输出 7 类 Mask；B/C 的 Side Head 不参与推理、不进入最终 Mask，不改变 `src/cardiac_axis/evaluate.py` 的几何评价。Side Head 仅在训练阶段作为辅助监督和诊断输出。

## 5. 评价指标及停止标准

### 5.1 正式评价管线（冻结）

- GT：`local/phase0/fixed_gt_v1.csv`（Fold 0 125 例，`manual_card_axis` / `manual_ref_axis` / `manual_full_angle` 完整）。
- 预测：`checkpoint_best.pth`，`nnUNetv2_predict`，2d，`--disable_tta`，125 例（与 C-3b 评价脚本冻结口径一致，不复用训练结束自动生成的 `validation/`）。
- 几何/指标：`src/cardiac_axis/evaluate.py::evaluate_mask_dir(..., label_ids=(1,2,3,4,5,6))`，不修改 `axes_from_mask()` 或后处理参数。

主/次指标：

| 类别 | 指标 |
|---|---|
| 主终点 | Full Angle MAE（Fold 0，共同有效 UID） |
| 心脏轴 | Card Axis MAE、Reference Axis MAE |
| 分割（目标） | ID4 Dice、ID5 Dice |
| 保护指标 | ID1 Dice、ID6 Dice（确保未因辅助头损害 Reference 相关结构） |
| 失败/覆盖 | >10° / >20° 失败率、有效测量覆盖率、有效 N（逐轴单列） |

配对统计：
- UID 配对，三组共同有效集合；各指标报告均值/中位数/P95 与有效 N；
- 10,000 次配对 Bootstrap，seed 42，95% 百分位 CI；关键比较为 B−A、C−B、C−A，必要时同时报告 vs E0 Fold 0 历史基线（仅作参照，不进入主判定）；
- 若某样本在某轴无有效几何输出，按正式 `evaluate_mask_dir` 的 NaN/`valid_*` 口径处理，不得手工插补或从指标中静默剔除；须单列无效原因。

### 5.2 前置冻结的成功/停止标准（建议，需人工确认）

本协议建议将以下判定写入 S1 前置冻结；在 125 例 Fold 0 单折筛选阶段，不把统计显著性当作唯一门槛，也不因单次结果调参：

1. **机制有效性（先行门槛）**：B/C 必须能正常训练（无 NaN/Inf、无 OOM），Side Loss 在早期有效下降；记录 `L_side`、有效病例/像素数、Encoder/Side Head 梯度范数（可在固定诊断 Batch 记录，不参与训练）。若 B/C 的 Side Loss 从头到尾不下降或出现持续 NaN/Inf，直接判该路线失败并停止。
2. **保护指标**：三组 ID1 Dice、ID6 Dice 不得相对 A 出现明显下降（建议阈值：任一保护 Dice 相对 A 下降 ≤0.005，且不出现新的 ID1/ID6 完全缺失病例；具体数值待人工确认）。Reference Axis 也应无实质恶化。
3. **主终点判断**：以 B−A、C−B 的 Full Angle MAE 配对差及其 95% CI 为主。若 B−A 或 C−B 的点估计改善且 CI 不含 0、同时 Card/Reference/保护 Dice 不恶化，可进入更大规模（五折）评估；若点估计改善但 CI 跨 0，仅可声明“Fold 0 无显著收益”，不得扩到五折；若点估计恶化或保护指标明显下降，停止该路线。
4. **C−B 专属**：C 必须相对 B 至少在 Full Angle MAE 上出现正向点估计、且不得显著恶化，才有资格称为“中孕 Side Head 迁移收益”；若 C≈B 或 C>B，应判定“中孕 Side Head 权重相对随机初始化无可证实收益”。
5. **停止而不补救**：S1 只跑一次冻结的 A/B/C（同一 seed/配置），不得中途改 λ、改 loss、改 Side Head 位置、改数据或调 epoch；若结果落在噪声内或为负，按预先规则停止，不追加“补救实验”凑 GO。

上述 0.005 Dice 与“CI 不含 0”等数值/统计门限为**建议初稿，需人工在 S1 启动前确认**；若未确认，不得自行放宽。

## 6. 风险与待人工批准项

1. **λ_early = 0.10 是候选值，无早孕直接证据**：须人工批准或改为其它固定值（如 0.05）；一旦批准，S1 不得再变。
2. **主网络随机流控制**：B/C 新增 Side Head 若在构造主网络中间初始化，可能改变主网络 RNG 消耗，破坏“三组主头逐张量一致”。必须在实现时采用 §4.1 的“先主网络、独立 Side Head”顺序并写入审计日志；S1 前需 smoke 验证。
3. **C 组特征空间不匹配**：中孕 Side Head 权重来自中孕 Decoder 末端（9 类任务），早孕 Decoder 是随机初始化的 7 类任务；32 通道形状兼容不等于特征语义兼容，C−B 可能为 0 或负。这是本实验要回答的问题，不是前置阻塞项。
4. **早孕 ID4/ID5 监督本身的解剖合理性**：早孕左右心脏标注与中孕四腔结构并非同一标注体系；早孕 ID4/ID5 直接作为 Side Membership 目标是既定项目语义，但不保证对主分割/角度有收益；须以 B−A 实测。
5. **早孕目标映射实现尚不存在**：本协议要求新建独立函数并单测（ID4→Left、ID5→Right，其余忽略，不改变主 GT）；在 S1 前需完成最小实现与单元测试，且不得修改 `side_membership_targets()` 原中孕函数。
6. **Fold 0 样本量**：125 例（Ne 115 / Po 10），仅作筛选；不足以宣称最终临床结论，Po 更少，须明确标注探索性。
7. **C-3b 保护**：C-3b 仍进行中，本协议不复用其任何臂、不修改其代码/结果/checkpoint；S1 必须使用新结果根目录和独立 Trainer 名。

## 7. 最终判断

**CONDITIONAL GO（协议可冻结，等待人工批准后进入 S1）。**

- 三组 A/B/C 可构成公平单变量对照：唯一变量为“早孕是否有 Side Head/Side Loss”和“Side Head 随机初始化 vs 加载同一中孕 λ=0.1 checkpoint 的 Side Head 权重”；Encoder、主 Decoder/7 类头、seed、数据、增强、优化器、300 epoch 和评价协议全部共享。
- 中孕来源核查通过：λ=0.1 `checkpoint_final.pth` 路径、SHA256 `a5cf0030…c35d`、epoch 300、Encoder 128 条目与 Side Head 66 参数均确认；Encoder 与 Side Head 来自同一文件。
- 主要冻结项：早孕专用 ID4/ID5 目标函数与 Side Head 接入尚未实现；λ_early=0.10 待人工批准；A 组不得复用 C-3b，需新跑。
- 本轮只交付协议，不创建脚本/数据/checkpoint；等待批准后再启动 S1。
