# 毕业论文后半部分研究设计：SEL-L 集成的双轴条件解剖场反事实门控（SEL-L × DA-CFG）

**修订日期：** 2027-01-02

**研究阶段：** 架构修订、历史排重与实施可行性审计；未启动 GPU 训练

**训练协议：** 仅 Retrospective 621 例；Single-source Domain Generalization（SSDG）

**唯一主对照：** `SEL-L + Skeleton-mid + Hull`
**文件约定：** 本文件原地修订原 DA-CFG 设计，不另建 V2/V3 报告

---

## 0. 结论先行

### 0.1 唯一推荐方案

把 DA-CFG 从“独立的 E0-R 网络”改为 **SEL-L × DA-CFG**：

> 以每折 SEL-L 已完成训练的 `checkpoint_best.pth` 初始化学生和冻结教师；冻结 SEL-L 的整个 Encoder 以保留其 Card 相关多尺度表征，仅低学习率微调 decoder Stage 3–6 和分割头；在 SEL-L decoder Stage 3/4/5 的多尺度特征上加入 leave-one-out 胸腔场先验、SEL-L Card/Reference 空间条件门控和源域反事实困难负样本；门控只修改 ID6 logit，最终评价固定使用 `Skeleton-mid Card + Hull Reference`。

训练阶段有 SEL-L 教师分支，但教师只提供稳定性约束，**不是推理依赖**。推理时只有学生 SEL-L + DA-CFG；所有 Card/Reference 条件由模型预测的 Mask、特征和固定几何生成，不使用医生 GT 角度或 TAR。

### 0.2 唯一备选方案

若主方案中“双轴空间条件”在单机制消融中无增量，则退化为 **SEL-L + LOO-Field Gate**：

- 保留 SEL-L 初始化、冻结 Encoder、低 LR decoder 微调、leave-one-out 场先验与反事实困难负样本；
- 删除 Card/Reference 轴对齐的空间坐标条件，仅保留解剖 token 与多尺度场门控。

若该备选仍不能通过 Fold 0 门槛，则本方向正式 NO-GO，不通过解冻 SEL-L Encoder Stage 0–2、重训中孕或换回 E0-R 来挽救。

---

## 1. 第一项核验：SEL-L 实际架构与代码事实

### 1.1 SEL-L 的真实权重来源

核验代码：`experiments/SEL_ENC/init_snapshot.py`、`experiments/SEL_ENC/stage_transfer.py`、`experiments/SEL_ENC/trainer.py`。

- SEL-L 不是新的网络拓扑，而是现有 2D `PlainConvUNet`（8 Stage，7 类输出，约 46.3M 参数）。
- 初始化来自 E0-R 快照；随后只将中孕 **HET-Merged** 的 `encoder.stages.0`、`encoder.stages.1`、`encoder.stages.2` 写入 SEL-L 快照。
- `init_snapshot.py` 中的 source checkpoint 是：

```text
local/het_psm_merged/mid_pretraining/results_nnunet/
Dataset507_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890/
nnUNetTrainer_HETPSMMid__nnUNetPlansFrom501__2d/fold_all/checkpoint_final.pth
SHA256 = 6ef6e64089a8575a05625623a685c021709730b349e898e1d04a6e8ea01edeb6
```

- 只迁移 Encoder Stage 0–2；HET-Merged 的 Decoder、分割头及 9/10 类语义头不进入 SEL-L。
- `SELEarlyBase.initialize()` 故意调用 `nnUNetTrainer.initialize`，不走 HET-PSM 的整 Encoder 加载路径；`_load_init_snapshot()` 对 `format`、`arm`、`stage_indices` 和全部张量形状做硬校验后 `strict=True` 加载。
- SEL-L 在 Retrospective 621 上按冻结五折训练 300 epoch：batch 5、patch 768×768、SGD `lr=1e-2`、momentum 0.99、wd `3e-5`、seed 42 / batch seed 1042、deeps supervision DC+CE。

**结论：** SEL-L 的 Card 优化来源是“HET-Merged Encoder Stage 0–2 的初始化 + SEL-L 早孕微调后的整体权重”，不是一个独立的 Card 角度头。因此保护的应是与 SEL-L Card 相关的 encoder/decoder 表征与最终 Card 几何，而不是冻结某个不存在的“Card 分支”。

### 1.2 实际 checkpoint 与特征层

每折正式 SEL-L 评价使用对应 Fold 的 `checkpoint_best.pth`，五个 checkpoint 均存在（每个约 354 MB），路径与 SHA256 记录在 `experiments/SEL_L_REFERENCE/config_v1.json`：

| Fold | checkpoint 根路径（截断） | SHA256（前 16 位） |
|---:|---|---|
| 0 | `local/sel_enc_f0/.../fold_0/checkpoint_best.pth` | `f59b834a6cc7618b` |
| 1 | `local/sel_enc_f1/.../fold_1/checkpoint_best.pth` | `74b19cd9ede9d070` |
| 2 | `local/sel_enc_f2_f4/.../fold_2/checkpoint_best.pth` | `511ad306b9dd0645` |
| 3 | `local/sel_enc_f2_f4/.../fold_3/checkpoint_best.pth` | `2c6e8748810db1d2` |
| 4 | `local/sel_enc_f2_f4/.../fold_4/checkpoint_best.pth` | `377301b66a41416a` |

现有代码与配置已确认：

- `load_sell_network()` 用 `torch.load(..., weights_only=False)` 读取 `checkpoint["network_weights"]`，并以 `strict=True` 加载到由 `plans.json` 构造的 3 输入 / 7 输出 `PlainConvUNet`。
- 现有 SEL-L Reference 特征审计使用 decoder Stage `[3, 4, 5]`，对应通道维度 `[256, 128, 64]`；最终全分辨率 decoder 输出为 32 通道，接 1×1 的 7 类分割头。
- decoder 并非独立于 encoder：每个 decoder stage 都按现有 `PlainConvUNet` 路径先上采样，再与 encoder skip 特征拼接；因此 DA-CFG 读取 decoder Stage 3/4/5 时，已经间接使用了 SEL-L 的多尺度 encoder skip 表征。
- 当前仓库未发现 DA-CFG 的任何网络、训练器、loss 或配置实现；此前只有本设计报告。实现必须新建独立目录，不修改既有 SEL-L 权重和实验。

### 1.3 SEL-L 基线事实（固定评价口径）

固定评价组合为 `SEL-L + Skeleton-mid + Hull`，不替换为 E0-R，也不把 SEL-L 当成外部 Card 预测器：

| 指标 | SEL-L + Skeleton-mid + Hull | E0-R + Skeleton-mid + Hull | 说明 |
|---|---:|---:|---|
| External 853 Full MAE | **3.047°** | 3.110° | Multicenter 3.280°；Prospective 2.796° |
| External Skeleton-mid Card MAE | **2.564°** | 2.689° | Multicenter 2.737°；Prospective 2.377° |
| External Hull Reference MAE | **2.582°** | 2.478° | SEL-L 相对 E0-R 的 Reference 略差；不能把 SEL-L 当 Reference 优势模型 |
| 与三位高年资医生个体均值 | **−0.461°**（AI 更好） | −0.397° | D7/D8/D9 分别 −0.500/−0.425/−0.457° |
| 与三人组 High consensus | **+0.149°**（CI `[−0.055, +0.354]`） | +0.212° | 点估计接近共识，但尚未宣称优于共识 |

因此，本轮目标不是重新证明 SEL-L Card 强于 E0-R，而是：

1. 保住 SEL-L 的 Skeleton-mid Card 优势（Card MAE 不显著变差）；
2. 用 DA-CFG 改善 SEL-L 的 ID6/Reference 场级定位；
3. 使最终 `Skeleton-mid + Hull` Full Angle 更接近 High consensus。

---

## 2. 协议与评价硬约束（不可修改）

### 2.1 数据与推理边界

| 项目 | 允许 | 禁止 |
|---|---|---|
| 训练数据 | 仅 Retrospective 621，冻结五折 | Multicenter 442、Prospective 411 参与训练/调参/伪标签/模型选择 |
| 初始化 | 对应 Fold 的 SEL-L `checkpoint_best.pth` | 从 E0-R 重新作为主模型；加载其他 Fold checkpoint；重新训练中孕模型 |
| 中孕作用 | 只保留 SEL-L 既有 Stage 0–2 初始化来源 | 新增 HET-Merged Reference 初始化、HET Decoder 或 HET 特征分支 |
| 推理输入 | 图像 + 学生自身多尺度特征/预测 Mask/模型生成几何 | 医生 GT 角度、TAR 端点、External GT、目标域信息 |
| 外部 853 | 仅五折 OOF 完成且方案冻结后一次性评价 | 本轮读取图像、预测、Mask、GT 或用于阈值/结构选择 |
| 数据划分 | `local/phase0/fold_v2.csv` | 重生成、洗牌、换成 `fold.csv` 或 `manifest_all.csv` |

### 2.2 固定评价协议

- 正式 clinical primary endpoint：**Full Angle MAE，固定几何为 Skeleton-mid Card + Hull Reference**。
- Card 和 Reference 是机制分解终点：Card 使用 Skeleton-mid（同时报告 OBB 作历史诊断）；Reference 主报告 Hull，并报告 B0 诊断。
- 所有几何和统计调用 `src/cardiac_axis` 与 GitHub 正式评价协议；不得用临时几何实现替换正式函数。
- 配对统计：相同 UID、10,000 次病例级 Bootstrap、seed 42、95% CI、改善/恶化/持平病例数；主家族与安全家族分别做 BH。
- 医生比较按 V2.1：AI vs D7/D8/D9、AI vs High individual、AI vs High three-doctor consensus 分开报告；不得把 High consensus 当作单个医生。
- Full Angle 的 High consensus 使用现行正式算术平均口径，并按要求报告跨 0°/180° 的轴向敏感性结果；Card/Reference 单轴不能做医生直接比较（医生无单轴 GT）。
- 所有指标分别报告 N_valid 与失败原因；Retrospective OOF 无医生数据时医生比较为 `N/A`，不得补造。

---

## 3. 第二项核验：三个 DA-CFG 机制的历史重叠与真实新增

### 3.1 已有实验重叠表

| DA-CFG 机制 | 已有项目工作 | 已证明/失败事实 | 本轮真正新增或改变的信息路径 |
|---|---|---|---|
| **A. Leave-one-out 解剖场先验** | ID6-ACM、HET_ID6_ANATOMY A/B/C、ID6-HNFP Global、M3、ID6-F1 异常检测 | 局部空洞上下文/全局池化/区域头在冻结特征上未降低远端 FP；M3 心脏锚点只修部分多中心病例且前瞻新失败；ID6-F1 是后处理筛查而非训练内场先验 | 在 **SEL-L 多尺度 decoder 特征**上生成场先验；生成 ID6 先验时严格排除 ID6 自身，只读取 ID1/ID4/ID5 的 SEL-L 预测/特征；不是冻结小头、不是后处理选岛 |
| **B. Dual-Axis-conditioned Field Gating** | M1/M1.1 双轴辅助头；DARL Card↔Reference cross-attention 设计；ACRAN ID1↔ID6 交互；SEL-L Card 优化与 M3 | M1.1 角度头可学但旁支不进主输出；DARL 仅未训练设计；ACRAN 是冻结特征的 Reference-only 残差；M3 是组件后处理 | Card 条件取自 **SEL-L ID4/ID5 多尺度特征 + 预测 + 官方 Card 几何**；Reference 条件取自 **SEL-L ID1 特征 + leave-one-out 场**；两个方向变成 **空间坐标场/FiLM 条件**进入 field gate，且轴为停梯度、单次、非循环；不是 pooled angle head，也不是 residual cross-attention head |
| **C. Counterfactual Hard Negative Learning** | HN1/HNFP（HNBS/FPR/PNE/Global）、MSBNP、early hard-negative feasibility、DR-ULTRASOUND | 严格 Multicenter 模式在 Retrospective 为 0/621，真实远端纯背景大组件仅 3/621；HNBS 以 ID6 Recall −6.42 pt 换 Precision；FPR/PNE/MSBNP 反而增加远端 FP；DR 尚未证明有效 | 不挖历史 OOF/模型错误池；在当前外层训练折内构造 **局部胸腔样外观 + 全局解剖位置错误** 反事实视图，经过同一 SEL-L 学生特征和 DA-CFG gate；只监督 coarse field gate，不把 synthetic patch 当真实 GT 分割；不是简单位置标签或普通 HN loss |

### 3.2 现有 SEL-L Reference 工作为何不能被重新包装

- `SEL_L_REFERENCE` 的 ACRAN 使用冻结 SEL-L decoder Stage 3/4/5 的 256/128/64 特征，做 ID1↔ID6 双向 cross-attention 和 Reference 残差；其结果是 Reference-only 的探索性残差，不改变 ID6 主分割输出，也没有解决 ID6 远端场劫持。
- 设计记录中的 DARL 使用冻结 SEL-L OOF 特征、GB-CTA 和 Card/Reference 双轴残差；它是输出层残差适配，不是分段场门控，也尚无实现/训练结果。
- M1.1 是两个 4×4 pooled 角度辅助头，推理时被忽略；DA-CFG 的轴变量是 field gate 的空间条件，最终必须影响 ID6 主 logit，且不训练独立角度回归头。
- M3 / Hull / Skeleton-mid 是冻结几何后处理；它们保留为评价与对照，不重新命名为新学习方法。

### 3.3 `SEL-L × DA-CFG` 的三个必要机制

#### A. Leave-one-out Anatomical Field Prior（LOAFP）

使用 SEL-L 的 decoder Stage 3/4/5 多尺度特征和 **ID1、ID4、ID5** 预测生成 coarse 胸腔场先验 `Q_L`。

- **ID6 明确排除**：`Q_L` 的输入不包含 `P6`、ID6 logit、ID6 mask、ID6 分量或任何由 ID6 生成的特征。
- **不简单拼接硬 Mask**：对投影后的 D3/D4/D5 特征，用各类别软概率做 mask-guided attention pooling 得到类别 token；token 再通过轻量 FiLM 调制各尺度特征，并用 top-down 卷积融合为 1/8 分辨率场 logits `q_L`。
- **ID1/ID4/ID5 的价值最高**：它们分别承担 Reference 中线/心脏 Card 锚点，且 SEL-L 外部评价中 ID1 Dice 0.894、ID4 0.963、ID5 0.958；ID4/ID5 是当前 SEL-L Card 优化的核心信息。
- **ID2/ID3 的审慎处理**：现有 SEL-L 内部五折 ID2 Dice 0.878、ID3 Dice 0.915；ID2 偏低且肋骨为细薄、左右近似对称结构，当前正式 Card/Reference 几何不直接依赖 ID2/3。**主 B1 不把 ID2/3 作为硬结构边，只保留为可选低权重 token；若实现最小化，首轮完全不用 ID2/3，避免把弱预测强行传播给 ID6。**
- **错误解剖向 ID6 传播的保护**：每个类别 token 带由软 mask 面积、平均置信度、熵和缺失状态生成的可靠性权重；ID1/ID4/ID5 缺失或低置信时，其 FiLM 调制按学习到的 reliability 缩小，而不是硬写 0/1。场先验输出还经过 coarse logit clamp `[−4,4]`，防止单个错误类别产生极端门控。

#### B. Dual-Axis-conditioned Field Gating（DACFG）

Card 和 Reference 不再以两个标量角度拼接，而是转换为 **空间帧（spatial frame）**，在每个 coarse 位置与 SEL-L decoder 特征交互。

1. **Card 条件来自 SEL-L 本身：**
   - 学生 SEL-L 的 ID4/ID5 多尺度特征（D3/D4/D5 中按 ID4/ID5 软 mask attention pooled 的 token）；
   - 学生 SEL-L 的 ID4/ID5 预测 Mask；
   - 由学生 ID4/ID5 预测经官方几何计算得到的 Card 轴 `θ_C`（推理时用正式 Card 几何；训练时用停梯度 hard official geometry 或可微 soft proxy 作条件输入）。
   - 构造 heart centroid `c_C` 和双角轴向量 `u_C=(cos 2θ_C, sin 2θ_C)`，对每个 coarse 像素 `p` 生成轴对齐坐标：

```text
s_C(p) = ((p - c_C) · u_C) / scale_heart
t_C(p) = ((p - c_C) · u_C_perp) / scale_heart
φ_C(p) = sinusoidal_encoding(s_C(p), t_C(p))
```

   Card 特征和 `φ_C(p)` 通过 FiLM/逐位置 MLP 注入多尺度场特征，使 Card 方向真正影响“哪些区域属于胸腔”的空间判断，而不是把角度数值拼到一个全连接层。

2. **Reference 条件来自 SEL-L 的 ID1 + leave-one-out 场：**
   - SEL-L decoder D3/D4/D5 的 ID1 soft-mask attention token 与 ID1 预测；
   - `Q_L` 的场质心（不读取 ID6）；
   - 二者形成 Reference 先验轴 `θ_R^prior`（从 `Q_L` 质心指向 ID1 质心），构造第二个空间帧 `φ_R(p)`；
   - `θ_R^prior` 只作为 gate 条件，不是最终 Reference 测量；最终 Reference 在门控后的 ID6 上按正式 Hull 几何计算。

3. **双轴融合：**

```text
F_s = SEL-L decoder stages 3/4/5 + final 32-ch stage 6
t_f = TokenMix(soft-mask tokens of ID1, ID4, ID5; no ID6)
h(p) = Conv3x3(ReLU(Conv3x3([Proj(F_3/4/5)(p), φ_C(p), φ_R(p), r_C, r_R])))
h_fuse = FiLM(h, t_f)
g(p) = FieldHead(h_fuse)
Z6_gated = Z6_base + α · Up(clip(g, -4, 4))
```

   - `r_C`/`r_R` 是 Card/Reference 条件的结构可靠性（由 ID4/5、ID1 的预测面积、置信度与有效几何得到）。
   - 只修改 ID6 logit；ID0–ID5 的最终 logits 不由 gate 改写。
   - `g` 最后投影层零初始化，`Z6_gated` 在 epoch 0 与 SEL-L 完全一致；`clip(-4,4)` 固定用于数值稳定，不是调参阈值。

**避免 Card 错误导致 Reference 错误：**

- `θ_R^prior` 不读取 `θ_C`，其中心来自非 ID6 场先验与 ID1，因此 Card 的方向误差不会直接旋转 Reference 先验；
- Card 条件只进入独立的 `φ_C` 通道且受 `r_C` 缩小；Card 低置信/ID4/5 缺失时退化为少用 Card，不会强行给整个场施加错误方向；
- Card 与 Reference 是并行条件，不是 Card→Reference 串联回归，也不是参考轴对 Card 的递归修正。

**避免 Reference 优化破坏 Card：**

- 冻结 SEL-L Encoder（包括 Stage 0–2 的 HET-Merged 初始化和其余 encoder），保护 SEL-L 的低层 Card 表征；
- Card 条件在 gate 分支中 `detach()`，`L_field/L_cf` 不通过 Card 轴反传到 ID4/ID5 特征；
- decoder Stage 3–6 与分割头只做低学习率有限微调，并由冻结 SEL-L 教师的 ID4/ID5 概率、ID1/ID4/ID5 软 mask 和 Card 几何代理约束；
- 正式验证必须用官方 Card 几何计算 Card MAE；若 Card 出现非劣性失败，即使 Full Angle 点估计下降也不能 GO。

**避免 Reference 错误反向强化 ID6：**

- 先验 `Q_L` 永远不读取 ID6；
- `θ_R^prior` 只来自 `Q_L` 与 ID1，不来自候选 ID6；
- 门控单次产生最终 ID6，最终 Hull Reference 在门控之后计算，不回灌 `g`；
- 轴与 mask 由 `detach()` 冻结，不允许“错误 Reference 梯度”修改生成 ID6 的同一路径。

#### C. Counterfactual Hard Negative Learning（CFHN）

保留反事实困难负样本，但把它接到 SEL-L 的特征提取与 DA-CFG 场级 gate 上，而不是独立训练一个分类头。

**训练时（只在当前外层训练折内部）：**

1. 对当前训练 patch，若 GT 同时含 ID6 和远离所有前景的 GT0 区域，选择一个远端背景窗口；距离约束为该 patch 内 ID6 等面积半径至少 1.5 倍，避开图像边缘和 GT1–6。
2. 从**同一外层训练折**的随机 donor patch 的 GT6 内部裁剪胸腔外观 patch；only image pixels，不复制 donor 标签。
3. 对 donor patch 做 recipient 背景局部灰度均值/方差匹配和 Gaussian feathering；不改变 recipient 的 GT；粘贴后窗口仍为 GT0。
4. 将 counterfactual 图像 `X_cf` 送入**同一个 SEL-L 学生 Encoder/Decoder 和 DA-CFG**；`X_cf` 只计算 gate 的 `L_cf`，不计算像素分割损失、不更新 ID4/5 Card 几何条件；
5. `g(X_cf)` 的 coarse 目标：真实胸腔区域为 1，粘贴的远端窗口及其余背景为 0；`g` 采用 1/8 分辨率监督，降低对高频拼贴边界的依赖。

**防止“位置标签泄漏”：**

- gate 不接收图像绝对 x/y 坐标，也不接收 `(patch_index, location)` 类别标签；只接收相对于模型预测心脏/胸椎/场质心的 `φ_C/φ_R` 与局部 SEL-L 特征。
- 反事实位置在满足解剖不可能性的区域随机化，并在所有方向/可用尺度上采样；同时保留真实胸腔正样本，使模型不能学成“远端恒定拒绝”或“全局位置阈值”。
- 训练前做 CPU 审计：至少 30 个训练折样本检查灰度匹配、羽化、无 GT 冲突、无明显全黑/全白/拼接边；若可用 donor 比例过低或人工审计发现系统性伪影，则停止 CFHN 而不是继续调阈值。

**训练时与推理时的区别：**

- 训练时：反事实合成视图只辅助学习 gate 的“外观-位置”分离，教师分支只在真实训练视图上提供 Card/解剖稳定约束。
- 推理时：不合成图像、不调用教师、不使用任何位置标签；只对真实输入做一次学生 SEL-L + DA-CFG 前向。

---

## 4. SEL-L 保护与训练策略（唯一推荐）

### 4.1 参数稳定性分层

| SEL-L 部分 | 策略 | 理由 |
|---|---|---|
| Encoder Stage 0–2 | **完全冻结** | 这是 SEL-L 唯一来自 HET-Merged 的 Stage；保护其低层 Card 相关表示 |
| Encoder Stage 3–7 | **冻结** | 保留 SEL-L 已学到的多尺度 skip 表征；避免无约束端到端漂移 |
| Decoder Stage 0–2 | **冻结** | 低分辨率/高敏感 Card 边界路径不作为新训练的自由变量 |
| Decoder Stage 3–6 | **低 LR 有限微调** | Gate 使用的 D3/D4/D5 与最终 D6 需要适应场级目标，但不允许大幅漂移 |
| 原 7 类分割头 | **低 LR 有限微调** | 允许 ID1/ID6 适应；用教师约束 ID4/ID5 和 ID1 |
| DA-CFG 新模块（TokenMix、FieldHead、axis encoder、gate projection） | **正常 LR 独立初始化** | 真正学习场先验和双轴条件；不是冻结主干后接小残差头 |
| 冻结 SEL-L 教师 | **eval + no_grad** | 训练时稳定 Card/解剖；推理丢弃 |

这不是“整个 SEL-L 永久冻结 + 小残差头”：SEL-L 的 decoder Stage 3–6 和 7 类分割头参与受约束微调，DA-CFG 的新参数独立训练，门控直接改写最终 ID6 logit。

### 4.2 Loss 设计

```text
L_total = L_seg_real
        + λ_t * L_teacher_anat
        + λ_card * L_card_geo
        + λ_f * L_field
        + λ_cf * L_counterfactual
```

- `L_seg_real`：原 nnU-Net `DC + CE + deep supervision`，仅真实图像/patch；
- `L_teacher_anat`：冻结 SEL-L 教师对学生 SEL-L 的 ID1/ID4/ID5 概率蒸馏（ID4/ID5 权重大于 ID1），防止分割语义和 Card 锚点漂移；
- `L_card_geo`：学生 ID4/ID5 软 mask 的可微双角方向代理与冻结 SEL-L 教师在同一 augmented view 上的 Card 方向代理一致；它是训练代理，**部署和评价必须改用官方 Card 几何**；
- `L_field`：`Q_L` 和 `g` 在粗尺度上对齐 GT ID6 场（Dice + BCE）；
- `L_counterfactual`：`X_cf` 的 `g` 对齐真实胸腔 1 / 远端反事实 0 的粗场（Dice + BCE）。

预注册固定初值（首轮不搜索）：`λ_t=0.5`、`λ_card=0.2`、`λ_f=0.2`、`λ_cf=0.2`。Loss 权重若在训练折内导致不稳定，记录并停止，不在 Fold 0 held-out 上调参。

### 4.3 初始化与 checkpoint 加载顺序

1. 从 `plans.json` 构建 3 输入 / 7 输出、`enable_deep_supervision=True` 的 SEL-L `PlainConvUNet`；
2. 严格加载当前 Fold 的 `SEL-L/checkpoint_best.pth["network_weights"]` 到学生主干；
3. 将相同权重复制为冻结教师；教师始终保持 `eval()`、`requires_grad=False`；
4. 初始化 DA-CFG 新模块；`g` 最后线性层零初始化；
5. 校验学生 epoch 0 的 `Z6_gated` 与基础 `Z6_base` 逐元素相等（误差 `<1e-6`），且教师 ID4/5 输出与 SEL-L 原始 checkpoint 一致；
6. 不加载中孕 checkpoint 作为 Reference 初始化，不加载其他 Fold checkpoint，不改变 SEL-L 原始文件。

### 4.4 推荐训练配置（唯一先试方案）

| 项目 | 值 |
|---|---|
| Fold 0 Pilot 训练集 | `fold_v2.csv` 的 Fold 1–4，共 496 例 |
| Fold 0 held-out | Fold 0，125 例（115 Ne / 10 Po）；只用于最终评价 |
| 初始化 | 对应 Fold 0 SEL-L `checkpoint_best.pth` |
| 微调预算 | 固定 50 epoch；不使用 Fold 0 选 epoch/早停 |
| Batch / patch | 5 / 768×768 |
| 优化器 | 单个 SGD；momentum 0.99、wd `3e-5`、PolyLR |
| 学习率 | decoder Stage 3–6 + 分割头 `1e-3`；DA-CFG 新模块 `1e-2` |
| 随机性 | seed 42 / batch seed 1042，确定性设置与 SEL-L 一致 |
| 主 checkpoint | epoch 50 `checkpoint_final`；epoch 0 只作初始化等价审计 |
| 推理 | 学生单独前向，`--disable_tta`；教师不参与推理 |

---

## 5. 最小实验设计：B0 vs B1

### 5.1 必要实验臂

| Arm | 构成 | 初始化 | 训练 | 评价关系 |
|---|---|---|---|---|
| **B0** | 原始 SEL-L | 对应 Fold SEL-L `checkpoint_best.pth` | 不训练；复用冻结预测 | 固定对照 `SEL-L + Skeleton-mid + Hull` |
| **B1** | SEL-L + DA-CFG | 同 B0 的 SEL-L checkpoint；DA-CFG 独立初始化；教师复制同一 checkpoint | 50 epoch，冻结 Encoder/Decoder Stage 0–2，低 LR 微调 Decoder Stage 3–6 + 头 + DA-CFG | 主候选；与 B0 同 Fold、同几何、同统计 |

**选择偏差说明：** B0 沿用历史正式 `checkpoint_best.pth`，其 best epoch 曾在对应验证折上选择；B1 从同一 B0 checkpoint 出发，采用预先固定的 epoch 50 final，不再用 Fold 0 选 epoch。该口径对 B1 更保守，不允许 B1 在 Fold 0 上挑 best checkpoint。

**不运行** DR-ULTRASOUND 新训练臂、重训 E0-R、SEL-LM、R1 或大 Campaign；DR-ULTRASOUND 是并行历史路线，本轮 B1 不捆绑它，避免把机制归因混淆。

**可选唯一机制消融：** 只有在 B1 通过 Fold 0 且论文需要证明“双轴空间条件”是增益来源时，才额外运行 `B1-NoAxis`（去掉 `φ_C/φ_R` 空间条件，保留 LOAFP + CFHN + 教师保护）。不预先扩展为多臂 campaign。

### 5.2 评估指标

**主终点（固定 `Skeleton-mid + Hull`）：**

- Full Angle MAE、MedAE、P90/P95、`>10°`/`>20°`、无效 N；
- 与 B0 的同 UID 配对 ΔMAE 及 95% CI；
- 外部最终阶段：AI vs D7/D8/D9、AI vs High individual、AI vs High consensus 的配对 MAE 差与 95% CI（Retrospective OOF 无医生数据时 N/A）。

**机制与安全终点：**

- Card MAE（Skeleton-mid 为主，OBB 为历史诊断）；
- Reference MAE（Hull 为主，B0 为诊断）；
- ID6 Dice、Recall、Precision；
- ID6 remote FP（8-连通非最大分量、GT6 零重叠）的像素/病例数/最大分量面积；strict hijack 病例数（评价用 GT oracle，不进入推理）；
- ID1/ID4/ID5 Dice 与无效/缺失病例；
- Fold 0 反事实 probe 上的 gate 选择性（真实胸腔 vs 远端反事实窗口的 `g` 差异/AUC），作为机制门控，不替代临床终点。

### 5.3 Fold 0 Pilot GO / NO-GO

B0 与 B1 均使用 Fold 0 125 例、Skeleton-mid + Hull、epoch 50 final、无 TTA；满足全部才 GO 到五折：

1. **临床方向：** B1−B0 Full MAE 点估计 ≤ −0.05°；不得新增 Full >10° 或 >20° 病例；
2. **Reference：** B1−B0 Hull Reference MAE 点估计 < 0（改善）；
3. **Card 保护：** B1−B0 Skeleton-mid Card MAE ≤ +0.05°；ID4/ID5 Dice 均 Δ ≥ −0.002；
4. **ID6 保护与机制：** ID6 Recall Δ ≥ −0.002；remote FP 病例数/面积不增加；gate 对反事实 probe 真实胸腔 vs 远端窗口区分 AUC ≥ 0.90；
5. **无结构失效：** 不新增 ID1 或 ID6 完全缺失、无 NaN/OOM、无静默回退或无效病例增加。

任一失败即 NO-GO；不通过降低惩罚、改阈值或解冻 Encoder Stage 0–2 挽救。Fold 0 是 development pilot，不能当作独立确认性外部结果。

### 5.4 五折 OOF 与 External 一次性门控（B1 通过 Pilot 后）

**五折 OOF：** 只在其中 4/5 折方向一致时继续；B1−B0：

- Full MAE `Δ ≤ −0.10°` 且 95% CI 上界 `<0`；
- Hull Reference MAE `Δ ≤ −0.05°` 且 95% CI 上界 `<0`；
- Skeleton-mid Card MAE `Δ ≤ +0.03°`，CI 上界不超过 `+0.10°`；
- ID6 Recall、ID1/ID4/ID5 Dice、remote FP、无效 N 全部通过安全阈值；
- 至少 4/5 Fold Full 方向有利，且无单折 Full 恶化 > +0.15°。

**External 853 一次性评价（五折 set 冻结后）：**

1. Multicenter 442：B1−B0 Full MAE `Δ ≤ −0.10°` 且 CI 上界 `<0`；Hull Reference `Δ ≤ −0.05°` 且 CI 上界 `<0`；
2. Prospective 411：B1 Full 相对 B0 非劣（点估计 ≤ +0.05°，95% CI 上界 `< +0.10°`），无新增严重失败；
3. 医生比较：按官方协议报告 B1 vs D7/D8/D9、High individual 和 High consensus 的配对差与 95% CI；只有 B1−High consensus 的 95% CI 上界 `<0` 才可声称“优于三人组共识”，否则只报告“更接近/差距缩小”；
4. 保护：Skeleton-mid Card 不显著变差，ID6 Recall/ID1–ID5 Dice 不下降，remote FP/strict hijack 不增加；
5. 外部失败后不回调，不修改 λ、学习率、epoch、门控或 checkpoint。

---

## 6. 实施可行性、资源与失败因素

### 6.1 代码修改范围（后续实施时）

当前仓库没有 DA-CFG 实现。最小实现应在**新目录**增加，不修改既有 SEL-L 权重、历史预测和正式评价脚本：

- `experiments/SEL_L_DA_CFG/network.py`：SEL-L `PlainConvUNet` 包装器；capture decoder Stage 3/4/5/6；LOAFP + DACFG + signed field gate；仅改写 `seg[0][:,6]`；
- `experiments/SEL_L_DA_CFG/trainer.py`：Fold-specific SEL-L checkpoint 严格加载；冻结教师；参数分组；训练 loop、50 epoch、固定 seed；
- `experiments/SEL_L_DA_CFG/losses.py`：field、teacher、Card geometry proxy、counterfactual；
- `experiments/SEL_L_DA_CFG/counterfactual.py`：仅从当前训练 batch/折构造远端反事实视图；CPU/GPU 可审计实现；
- `experiments/SEL_L_DA_CFG/tests/`：CPU 单测，覆盖 checkpoint hash、Stage 3/4/5 hook、gate 不读取 ID6、epoch 0 等价、反事实不覆盖 GT、无 NaN/Inf；
- 独立运行脚本与配置，不覆盖历史实验文件。

**必须确认的 hook 细节：** `SEL_L_REFERENCE/features.py` 已用 `network.encoder()` + `network.decoder.stages` 手工展开 decoder；新包装器应复用相同 stage 语义或注册 hooks，确保 D3/D4/D5 的通道是 `256/128/64`，最终 D6 是 32 通道。若 hook 顺序与 deep-supervision 输出不一致，停止实现并修正，不能以低分 Mask 冒充分割头。

### 6.2 预计训练成本与显存

- B0 复用既有 SEL-L 预测/评价，新增 GPU 训练量为 0。
- B1 单 Fold 50 epoch：相对 300 epoch 的 SEL-L，估计约 **0.5–1.5 GPU·h/H20-3e**（冻结 Encoder、教师 `no_grad`；以 smoke 实测为准）。
- 若只跑 Fold 0 Pilot，总新增训练约 **0.5–1.5 GPU·h**；若后续五折全跑，约 **2.5–7.5 GPU·h**（不含 B0 复用）；外部推理只在冻结后运行。
- 显存：batch 5、patch 768²、学生+冻结教师同时前向，估计峰值约 **35–60 GB**（H20-3e 143 GB 可容纳；具体以单步 smoke 实测为准）。教师必须 `no_grad`，否则预算和稳定性都不合格；若目标 GPU 只有 24 GB，不能擅自降 batch/改协议，应先停止并报告显存门槛。
- 训练后只保留每 Fold `checkpoint_final`、必要审计指标与配置哈希；病例级预测/UID 放 `local/` gitignored，不提交。

### 6.3 数据泄漏与公平性检查

1. 只加载当前 Fold 的 SEL-L checkpoint；交叉 Fold checkpoint 加载必须 hard fail；
2. 教师/学生只在当前训练折训练数据上运行；Fold 0 held-out 不参与 teacher cache、损失、早停、阈值或结构选择；
3. 反事实 donor/recipient 只来自当前训练折；不得从验证折或 OOF 取 patch；
4. External 853 的文件路径不进入新训练/预检；外部只做冻结后一次性推理；
5. 普通增强、几何参数、Batch/学习率、评价函数和 `fold_v2.csv` 哈希在训练前冻结；
6. 若使用教师缓存，缓存必须包含 checkpoint SHA、输入 UID 列表和 fold 列表，禁止跨折复用。

### 6.4 可能导致失败的因素

1. **教师锚定过强：** Card 稳定了但 decoder 无法适应 ID6 场门控；解决方案不是关掉教师，而是预先固定较低 decoder LR 和中等 teacher 权重，若仍无改善则 NO-GO。
2. **场先验先验错误传播：** ID1/ID4/ID5 在源域低质量病例上出错；必须保留 reliability gating、teacher ID1/4/5 约束和 ID2/3 不强接策略。
3. **反事实分布不真实：** donor patch 可能产生明显拼贴或灰度边界；只做 coarse gate 监督、羽化/强度匹配并做人工 CPU 审计；若审计不通过，停止 CFHN，不伪造成功。
4. **相对位置捷径：** gate 可能仅学“离心脏远=背景”。通过不使用绝对坐标、随机位置/尺度、真实胸腔正样本和轴帧空间条件约束；若 ID6 Recall 随远端负样本下降，NO-GO。
5. **SEL-L Card 因 decoder 微调漂移：** ID4/5 Dice 或官方 Skeleton-mid Card 在 Fold 0 出现超过阈值恶化；以官方 Card 测量为硬停止条件，不能只看 Dice 或训练 proxy。
6. **Retrospective 目标模式不足：** 源域严格劫持为 0/621，反事实只能模拟机制；若 Fold 0/五折机制门控不成立，不能凭外部未验证的假设继续堆模块。
7. **教师不是独立专家：** 教师与学生同源 SEL-L，教师只提供稳定性/几何保护，不会凭空提供 Multicenter 知识；最终必须靠外部冻结评价，不能用教师蒸馏宣称泛化。

---

## 7. 历史证据与文献边界（已核验，不重复大规模调研）

### 7.1 项目历史结论（本轮直接引用）

- SEL-L 的 Card 优化来自 Selective Encoder Stage 0–2 + 早孕微调；其 External Skeleton-mid Card MAE 为 2.564°（E0-R 2.689°），固定比较器 Skeleton-mid+Hull Full MAE 为 3.047°。
- SEL-L 的 Reference 仍弱于 E0-R（Hull Reference 2.582° vs 2.478°），因此不能把 SEL-L 当作 Reference 已解决模型；DA-CFG 的价值必须落在 `Fixed Skeleton-mid+Hull` 的 Full 改善，而不是只改善 Dice。
- Retrospective E0 OOF 中严格 Multicenter 模式 A 为 `0/621`；远端纯背景大组件 `3/621`；局部场扩展 B 型 `21/621`；历史 3 个远端样本不足以构造稳定离线 HN，且整张 OOF 不可无泄漏复用。
- 冻结主干 ID6-ACM / global context / residual head / HNBS / FPR / PNE / MSBNP 均已 NO-GO；HNBS 以 Recall 大幅下降换取 Precision，MSBNP 使 Multicenter remote FP 病例 29→79；因此本轮禁止再设计同类小头/原型/拓扑损失。
- 现有 DR-ULTRASOUND 尚未给出正式疗效；本轮不把它混入 B1，不将 APDR 包装为主创新。

### 7.2 指定文献的合规结论（摘要级核验）

| 文献 | 对本轮可使用的结论 | 本轮不使用的原因 |
|---|---|---|
| ToMo-UDA（ICML 2024） | 拓扑/形态知识、目标域无标签适应 | 需要目标域图像/伪标签和跨域 OT；严格单源禁止 |
| ToMo-UDA++（IJCV 2026） | 增强拓扑/形态、ANEL 辅助网络/EMA、伪标签对齐 | 目标域监督和持续适应不可用；只能作思路参照 |
| KASM（Neurocomputing 2025） | proposal 级关键解剖结构关系 | 全监督检测、依赖 bbox proposal；拓扑交互已公开，不是新创新 |
| ARFU（2026） | 单源 DG 的解剖保持增强/特征去偏思想 | 解剖增强已有公开工作，不能单独包装；全文细节付费墙未核实 |
| Learning Semantic Directions（2025） | 语义方向/协方差强度特征增强 | 依赖多个 source domain 的 covariance；非单源，且属普通特征增强 |
| FSDA-DG（MedIA 2025） | 源域内半监督增强、多 decoder 一致性和深度互学习 | 本项目 621 全有标注，且增强一致性不是新贡献；不得把目标域当无标签 |
| DCA-Det（Information Fusion 2026） | MedSAM + 自提示 decoder + dense fusion 的跨中心检测 | domain-continual 训练引入目标中心，非 strict SSDG；全文细节未核实 |

详细书目与 DOI 见本文件的旧版核验记录及项目文献报告；本修订不重新展开大规模文献调研，也不将未取得全文的 KASM/ARFU/DCA-Det 精确 losses 作为事实。

---

## 8. 最终判断与立即停止条件

### 8.1 架构是否真正建立在 SEL-L 上

**是。** 主 B1 的学生和教师都严格从对应 Fold 的 SEL-L `checkpoint_best.pth` 初始化；Encoder 全部冻结，保留 SEL-L 的 Encoder Stage 0–2 HET-Merged 来源及其余早孕表征；decoder Stage 3/4/5 的 256/128/64 特征和最终 32 通道特征直接进入 DA-CFG；Card 条件来自 SEL-L ID4/ID5 特征/预测/官方几何；Reference 条件来自 SEL-L ID1 特征和 leave-one-out 场。没有 E0-R 主模型，没有 HET-Merged Reference 初始化。

### 8.2 三个机制与 SEL-L 的连接结论

- **A LOAFP：** SEL-L multi-scale decoder features + ID1/ID4/ID5 soft attention -> `Q_L`；ID6 被严格排除；ID2/3 首轮不强行加入。
- **B DACFG：** SEL-L Card（ID4/5 特征、ID4/5 预测、官方 Card 轴）与 SEL-L ID1 + `Q_L` 的 Reference 先验轴被转换为空间帧 `φ_C/φ_R`，进入场级 FiLM/卷积门控；不是 pooled angle head，也不是 residual cross-attention。
- **C CFHN：** 用当前训练折内源图像合成远端胸腔样反事实视图，经 SEL-L 学生特征和 gate 做 coarse field 监督；只训练 gate 分支，不污染像素 GT，不使用外部图像或位置标签泄漏。

### 8.3 本轮交付与停止条件

- 本轮只修订设计报告，不启动 GPU、不访问 External 853、不创建新代码或测试文件；
- 若实现阶段发现 checkpoint `network_weights` key/shape 无法 strict load、Stage 3/4/5 hook 与 deep-supervision 输出不一致、或无法在不泄漏 Fold 0 的前提下构造反事实 batch，则停止并报告 UNKNOWN/blocker，不自行改写 SEL-L 架构；
- 若 B1 在 Fold 0 Pilot 出现 Card MAE > +0.05°、ID6 Recall 下降超过 0.002、remote FP 增加、或 Full 无方向性改善，则 NO-GO；若 B1 通过但唯一机制消融 `B1-NoAxis` 无差异，则退到备选 `LOO-Field Gate`；若备选仍不行，则本方向终止。

---

## 9. 直接实施时的文件与命令入口（仅设计，不执行）

- SEL-L 初始化 provenance：`experiments/SEL_ENC/init_snapshot.py`
- SEL-L 训练与 checkpoint 加载：`experiments/SEL_ENC/trainer.py`
- SEL-L decoder 特征抽取参考：`experiments/SEL_L_REFERENCE/features.py`
- SEL-L 五折 checkpoint SHA：`experiments/SEL_L_REFERENCE/config_v1.json`
- 固定比较器与医生基线：`reports/sel_l_hull_reference_external_evaluation_v1.md`
- 正式评价与统计：`docs/project/08_EVALUATION_PROTOCOL.md`

后续实现只允许在**新的** `experiments/SEL_L_DA_CFG/` 目录中进行；不得修改上述既有文件、SEL-L checkpoint、原始数据、Fold、Manifest 或其他并行任务文件。
