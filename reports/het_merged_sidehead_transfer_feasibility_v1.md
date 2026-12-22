# HET-Merged 中孕 Side Head 直接迁移早孕可行性审计 v1

日期：2026-12-17  
性质：只读审计；未训练、未推理、未用 GPU、未修改任何代码/配置/GT/Fold/checkpoint，未执行 Git。  
范围：HET-Merged 中孕 Side Head → 早孕 ID4/ID5 左右心脏辅助监督。

## 0. 结论与证据边界

**结论：CONDITIONAL GO（有条件可立项，但不支持“把中孕 `SideMembershipHead` 原样直接迁入早孕网络”的表述）。**

1. 中孕 Side Head 是挂在**中孕 Decoder 最后一 stage 输出**上的 `1×1 Conv2d(32→2)`，不是 Encoder 侧头；其输入特征和权重结构**不能直接用早孕 Encoder 特征前向**。
2. 中孕目标 `ID1+2=Left / ID3+4=Right` 与早孕目标 `ID4=Left / ID5=Right` 语义可对应，但**现有函数硬编码 `(1,2)/(3,4)`，不能在早孕 GT 上原样调用**；必须做独立早孕标签映射，不能改变项目经理标签定义。
3. 中孕 Side Head 只有 66 个参数、输入通道同为 32，故在**早孕网络补建相同 `SideMembershipHead(32)` 后，权重可形状兼容加载**；但早孕 Decoder 是全新初始化，中孕 Side Head 学到的是中孕 Decoder 末端特征空间，直接注入新随机的早孕 Decoder 末端不能视为已有证据支持的“知识迁移”。
4. 要求的 `reports/het_merged_sideloss_implementation_audit_v1.md` **不存在**；项目中实际对应文件为 `reports/het_psm_sideloss_implementation_audit_v1.md`。本审计以实际代码、指定 checkpoint 和配置为准，不猜测缺失文件名。
5. 三组 A/B/C 的比较可在统一重构后成立，但必须区分“早孕侧头贡献”和“中孕侧头权重迁移贡献”；A 组不能直接复用当前进行中的 C-3b（其早孕网络无 Side Head、无早孕 Side Loss），否则与 B/C 结构不一致。

## 1. 中孕 Side Head 实际结构

依据 `experiments/HET_PSM/het_psm_unet.py:20-48`、`experiments/HET_PSM/side_membership.py:34-69` 与 CPU 只读解析 checkpoint：

| 项目 | 核实结果 |
|---|---|
| 基座网络 | `HETPSMPlainConvUNet(PlainConvUNet)`，2D，8 Encoder stages / 7 Decoder stages（Plans） |
| 输入来源 | `self.decoder.stages[-1]` 的 forward hook 输出，即**最后一个 decoder stage 卷积输出**，位于该 stage 分割头之前 |
| 输入通道 | 32（由 `decoder.stages[-1].convs[-1].conv.out_channels` 动态读取） |
| 空间分辨率 | 与最终分割输出同分辨率（全分辨率特征，patch `768×768`）；非 Encoder 下采样 deep-supervision 特征 |
| 层结构 | 单个 `torch.nn.Conv2d(32, 2, kernel_size=1)`，**无激活函数、无 Dropout、无归一化** |
| 输出 | `[B, 2, H, W]` logits，channel 0=Left、channel 1=Right；无 sigmoid（BCEWithLogits 内部处理） |
| 参数名/形状 | `side_head.conv.weight: (2,32,1,1)`，64 参数；`side_head.conv.bias: (2,)`，2 参数；共 **66 参数** |
| 前向入口 | 仅 `forward_with_side(x) -> (seg_output, side_logits)`；`forward(x)` 保持 nnU-Net 原输出不变 |
| 验证对象 | 中孕 HET-Merged checkpoint `.../Dataset507_.../nnUNetTrainer_HETPSMMid__nnUNetPlansFrom501__2d/fold_all/checkpoint_final.pth`，SHA256 `6ef6e64089a8575a05625623a685c021709730b349e898e1d04a6e8ea01edeb6`；C-3b W010 中孕源 `.../nnUNetTrainer_HETMergedSideW010__nnUNetPlansFrom501__2d/fold_all/checkpoint_final.pth`，SHA256 `a5cf00307d36d95aae47e5b68131172ee7aeb5d6de98a40316bc420146c35d56`，两者均为 epoch 300、398 个 `network_weights` 张量，均含上述 2 个 `side_head` 张量 |

### 1.1 Side Loss 实际计算

`experiments/HET_PSM/side_membership.py:83-132`、`experiments/HET_PSM/mid_trainer.py:70-104`：

- 目标：`Left = (label==1)|(label==2)`、`Right = (label==3)|(label==4)`；其余 ID `0,5,6,7,8,9` 全部 `valid=0` 忽略。每个有效像素同时监督两通道（Left 像素目标 `[1,0]`，Right 像素 `[0,1]`）。
- Loss：逐像素 `binary_cross_entropy_with_logits(reduction="none")`，乘 valid mask 后对每例有效像素求均值，再对含有效像素的病例求均值；空 batch 返回可微零。无类别权重、Dice、连通性、闭运算或拓扑约束。
- 总 Loss：`L_total = L_seg + side_weight * L_side`（`mid_trainer.py:90-93`）；中孕敏感试验 `side_weight` 为 0/0.05/0.10/0.20（`experiments/HET_MERGED_SIDE_SENSITIVITY/trainer.py:335-348`）；统一 `clip_grad_norm_(network.parameters(), 12)`。
- 注意：`mid_trainer.py:17` 的 `EXPECTED_LABEL_IDS=tuple(range(9))` 只是旧 guard 常量；Dataset507 `dataset.json` 的 labels 为 0–8，但 `side_membership_targets` 只读取 1–4，训练日志/报告显示该版本实际可运行。ID9→内部 ID8 的室间隔编码不进入 Side Loss。

## 2. 早孕标签兼容性

依据 `docs/project/06_LABEL_SEMANTICS.md:27-40,57-71,98-110` 与 `local/nnunet_raw/Dataset501_EarlyRetroCardiac/dataset.json`：

| 孕周 | 左心脏语义 | 右心脏语义 | 其他关键标签 |
|---|---|---|---|
| 中孕 Dataset507/503 语义 | ID1 左心房 + ID2 左心室 | ID3 右心房 + ID4 右心室 | 5 胸椎、6 胸腔、7 心内缘、8 胸腔一部分（507 训练编码室间隔）、9 室间隔（507 已编码为内部 8） |
| 早孕 Dataset501 | ID4 左侧心脏 | ID5 右侧心脏 | 1 胸椎、2 左肋、3 右肋、6 胸腔 |

结论：

1. **概念上可复用左右心脏辅助监督**：早孕 ID4→Left、ID5→Right，与中孕 ID1+2 / ID3+4 同属左右侧心脏成员；不需要左右心脏连通，也不应引入闭运算或拓扑约束。
2. **不能直接调用现有 `side_membership_targets()`**：该函数硬编码 `LEFT_LABEL_IDS=(1,2)`、`RIGHT_LABEL_IDS=(3,4)`；若直接用于 Dataset501，会把早孕 ID1 胸椎、ID2 左肋误当 Left，把 ID3 右肋、ID4 左心误当 Right（并漏掉真正的右侧心脏 ID5）。必须新增独立的早孕目标映射（早孕 ID4→Left、ID5→Right，其余忽略），原中孕函数保持不动。
3. 早孕网络当前 `PlainConvUNet` 输出 7 类且无 Side Head；早孕主分割监督仍完整覆盖 ID0–6，辅助 Side Loss 仅额外监督左右心脏。若加入侧头，不能改变早孕主分割头输出或 GT。

## 3. 网络结构兼容性与直接迁移判断

CPU 只读从 Plans/checkpoint 核实：

- 中孕 `HETPSMPlainConvUNet` 与早孕 `PlainConvUNet` 的基础 `arch_kwargs` **完全一致**（`local/nnunet_preprocessed/Dataset501_EarlyRetroCardiac/nnUNetPlans.json` 与 Dataset507 plans：8 stages，features `[32,64,128,256,512,512,512,512]`，strides `[[1,1],[2,2]×7]`，LeakyReLU+InstanceNorm，2D）。
- 早孕最终 Decoder 末端卷积输出通道为 **32**，与中孕 Side Head `in_channels=32` 相同；早孕 patch `768×768` 与中孕一致，若挂在早孕 `decoder.stages[-1]` 输出，空间为 `[B,32,768,768]`。
- 但需明确：中孕 Side Head 的输入是**中孕 Decoder 末端**，不是中孕 Encoder 特征；早孕 Encoder 8 stages 的通道虽同规格，Side Head 的 1×1 卷积不作用于任一 Encoder stage，无法用“Encoder 通道同为 32”证明跨孕周特征等价。若强行接在任意 Encoder stage，会改变输入通道（stage 0 为 32，但空间为非全分辨/不同语义；其他 stage 通道 64–512）且层级含义不匹配，**不可行**。

因此：

- **结构上**：在早孕网络新增同名 `side_head`（`1×1 Conv2d(32→2)`，置于早孕 Decoder 最后一 stage 输出）后，中孕 `side_head.conv.weight/bias` 可严格形状加载。
- **方法上**：这属于“结构兼容的权重初始化”，**不等价于中孕侧头预测能力可直接用于早孕 Decoder 新随机特征**；早孕 Decoder/7 类头按当前协议全新随机，侧头输入分布与中孕训练时不同。直接迁移是否带来收益必须由 B-A 与 C-B 对照实验判断，不能从结构兼容直接推导。
- **不建议**引入 Adapter/投影层：Side Head 仅 66 参数，且输入/输出规格已完全一致；增加 Adapter 会引入未要求的额外变量并使 C 组不再只差“中孕权重 vs 随机权重”。最小方案是保持 `1×1 Conv2d(32→2)` 原样，只改变是否加载中孕侧头权重。
- **必须重新计算早孕映射**：见 §2，不能使用中孕目标函数。

## 4. 三组实验设计与公平性

用户提议 A（无早孕 Side Head）、B（随机初始化早孕 Side Head）、C（加载中孕 Side Head 权重）：

| 组 | 早孕网络 | 早孕 Side Head | 早孕 SideLoss | 中孕预训练 Encoder 来源 |
|---|---|---|---|---|
| A | `PlainConvUNet`，无 side_head | 无 | 无 | 固定同一中孕 Encoder 权重 |
| B | 同 A + 新 `SideMembershipHead(32)` | 随机初始化（固定 seed） | 有，权重固定（如 λ） | 同 A，逐张量一致 |
| C | 同 B | 加载中孕 `side_head.conv` 权重 | 同 B | 同 A，逐张量一致 |

公平性判断：

1. **三组可设计为公平的单变量对照**，前提是：共享同一中孕 Encoder checkpoint（同一 SHA256）、同一早孕 Decoder/7 类分割头初始化（同 seed，逐张量哈希一致）、同一 Fold 0 数据划分、同一数据顺序/增强/优化器/300 epoch/评价协议。B-A 衡量“加入早孕左右心脏辅助监督”的贡献；C-B 衡量“中孕 Side Head 预训练权重”相对随机初始化的贡献（在给定 λ 下的影响）。
2. **A 组不能直接复用正在进行的 C-3b 任意一臂**：C-3b 四臂早孕网络均无 Side Head、无早孕 Side Loss，且其唯一变量是中孕 Encoder 来源不同；若用 C-3b W000 作 A，而 B/C 共用某个中孕 Encoder，则 A 与 B/C 在“中孕 Encoder 来源”和“是否使用早孕 Side 监督”两个维度同时不同。要实现干净的三组比较，A 必须在与 B/C 相同的中孕 Encoder、相同早孕 Decoder/头初始化与训练配置下重新运行无侧头版本；或者明确把比较限定为“在某一固定 Encoder 上 B vs C”，另设 A 的等价基线。**C-3b 的任何臂都不能直接充当本轮 A。**
3. **B/C 若绑定同一固定中孕 Encoder（例如 W010 或其已冻结源）时**，A 也应使用同一中孕 Encoder，且 A 使用与 B/C 相同的 decoder/头初始化 seed 和训练随机流；否则 A-B 混杂初始化差异。
4. **λ 的选择**：本轮不预设 λ。若先做最小筛选，建议固定一个与中孕历史一致的可解释权重（如 0.1）仅用于三组对比；C 组只改变 Side Head 初始化，不同时改变 λ。后续再单独做 λ 敏感性，避免把权重调参混入迁移对照。
5. 需要注意：中孕 checkpoint 的训练协议与早孕训练不同（数据不同是研究本身，但 seed/数据顺序可控性不同）；Encoder 权重在 C-3b 已按臂不同。若不由本轮修复，C-B 的结论只对所选 Encoder 有效，不能外推所有中孕预训练。

## 5. 推荐最小实施方案（需人工批准后另立项）

1. **不改当前 C-3b**：其历史训练继续只读，不中断、不改配置。
2. **单折最小机制筛选（建议 Fold 0，与 C-3b 同数据/评价协议）**：固定一个中孕 Encoder 来源（例如 W010 的 `checkpoint_final.pth`，或按研究问题选 W000/W005/W010/W020 之一；须在立项时冻结），三组：
   - A：该中孕 Encoder + 早孕 `PlainConvUNet`（无 Side Head）；
   - B：同 A + 早孕 `SideMembershipHead(32)`，随机初始化；
   - C：同 A + 早孕 `SideMembershipHead(32)`，加载自同一中孕来源的 `side_head.conv.weight/bias`。
   三组统一 seed、Decoder/7 类头初始化、数据顺序、增强和 300 epoch；B/C 使用**新增早孕专用目标函数**（ID4→Left、ID5→Right；其余忽略，无连通性/闭运算），λ 固定并在报告中明确。
3. **新增验证（不替代主分割）**：记录 `L_side` 有效病例/像素、Side Head 权重与 Encoder 梯度范数、早孕 ID4/ID5 Dice（主分割头仍只由 `L_seg` 监督时也报告）、Card/Reference/Full 角度 MAE、失败率与覆盖率；先确认 A/B/C 在早孕 Decoder 末端特征分布上是否足以训练侧头，再决定是否扩展。
4. **成功判据前置冻结**：不得仅凭训练 loss 或 `L_side` 收敛判 GO；应预先固定：至少一个配置相对 A 的 Full Angle MAE 点估计改善且 P95/失败率不恶化，或明确证明 B-A/C-B 无信号并停止。若 B/C 的 Side Head 在早孕上无法学到有效左右心脏监督（或与主分割冲突/严重负迁移），则停止，不改用其他算法凑结果。
5. **不新增中孕再训练、不改历史 checkpoint、不扩五折**，直到单折机制结果和人工审阅完成。若进入下一阶段，再按预先冻结的配置扩展。

## 6. 最终 GO / CONDITIONAL GO / BLOCKED 判断

**CONDITIONAL GO（有条件立项）。**

- 条件 1：先修正“中孕 Side Head 可直接迁移到早孕 Encoder”的表述；实测它接在 Decoder 末端，且早孕网络当前没有 Side Head。早孕端需新建相同的 32→2 Side Head（A 组无此头，B/C 组有）。
- 条件 2：必须实现并冻结早孕专用 ID4/ID5 目标映射，禁止直接使用中孕 `(1,2)/(3,4)` 映射；保持早孕主分割标签与 GT 不变。
- 条件 3：三组 A/B/C 必须共用同一中孕 Encoder、同一早孕 Decoder/头初始化与训练随机流；不得用 C-3b 任何臂充当 A，除非先证明并记录配置等价（当前不成立）。
- 条件 4：C 组加载中孕权重只是形状兼容的初始化；推荐先以单折、固定 λ 机制筛选验证 B-A 与 C-B，再决定是否扩展。

未发现使整个方向不可行的结构障碍，但当前证据**不足以证明中孕 Side Head 权重本身能对早孕监督产生正迁移**；需要上述最小对照实验回答。
