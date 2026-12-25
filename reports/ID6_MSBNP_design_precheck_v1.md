# ID6-MSBNP：多语义背景负原型学习技术核验 v1
**日期：** 2026-12-23  
**性质：** 只读技术核验 + 必要 CPU 合成验证；未训练、未推理、未使用 GPU；未修改历史代码 / checkpoint / GT / Fold / Manifest；未执行 Git 操作。  
**核验对象：** `B2 Fold 0`（`nnUNetTrainer_HETPSMEarly`，`PlainConvUNet`，Dataset501）与 MSBNP 设计。  
**代码核查（5 文件）：** `experiments/HET_PSM/{early_trainer.py,het_psm_unet.py}`、`experiments/HET_ID6_ACM/network.py`、`experiments/HET_ID6_ANATOMY/network.py`、`experiments/HET_ID6_HNFP/trainer.py`。  
**唯一新增文件：** 本报告。
---

## 1. 实际网络结构核验（以源码为准）
- **初始化 checkpoint：** `local/het_psm_merged/early_finetune/results_nnunet/Dataset501_EarlyRetroCardiac/nnUNetTrainer_HETPSMEarly__nnUNetPlans__2d/fold_0/checkpoint_best.pth`，396 个 tensor，SHA256 前缀 `dfca8dcc9d72a51e`。
- **输入：** 3 通道（R/G/B，ZScore 归一化；`plans.json` 实测），patch `768×768`，batch 5。
- **Encoder：** 8 stages（`n_stages=8`，通道 `[32,64,128,256,512,512,512,512]`），最深层 6×6。
- **Decoder：** 7 个 stage；`decoder.stages[-1]` 输出 **32 通道、768×768**（不是 512 通道）。
- **分割头：** `decoder.seg_layers` 共 7 个（`32→7` 至 `512→7`）；全分辨率 ID6 来自 `seg_layers[6]`，不是 `seg_layers[0]`。
- **Deep Supervision：** `deep_supervision=True` 时返回 7 个尺度并倒序：`out[0]` 为 768×768（7 类），`out[1..6]` 为 384/192/96/48/24/12。ID6 在 `out[0][:, 6:7]`。DS 权重为 `[1, 1/2, 1/4, …, 1/64]` 归一化，最粗尺度权重 0。
- **Loss 与更新：** 现有 Trainer 继承 `nnUNetTrainer`：`DC_and_CE_loss(batch_dice=True)` 外层 `DeepSupervisionWrapper`；优化器为 SGD（lr=1e-2, momentum=0.99, nesterov, wd=3e-5），`PolyLRScheduler`；`train_step` 对 `loss + aux` 反传并裁剪梯度（12）。B2 原训练 300 epoch、每 epoch 全网络更新。
- **关键结构结论：** 若要“真正改变共享特征”，必须让 `L_proto` 的梯度回传到 `decoder.stages[-1]` 及更早 stage 的可训练参数；只训练新增投影/原型/输出头不满足本设计要求（历史 HNFP/ACM/Anatomy 已证明此类输出头均为 NO-GO）。
---

## 2. 三个核心问题的技术判断

### 2.1 如何让 MSBNP 真正改变共享特征
**结论：必须解冻最后一个 Decoder Stage（作为唯一推荐），并采用 Student-Teacher 共享权重/冻结教师结构。**
- **Student** 从 B2 初始化；**Teacher** 为冻结的原始 B2（同一 checkpoint，`eval()`，不作为损失回传路径）。
- **Encoder 冻结**（保留 B2 的中孕预训练表征，避免小样本 Fold 0 破坏迁移特征）。
- **比较两个方案：**
  - 只解冻 `decoder.stages[-1]`（32 ch 全分辨率 stage，checkpoint 实测 55,680 个参数）：梯度路径最短、显存与过拟合风险最低，且该 stage 理论感受野已覆盖全图；
  - 解冻最后两个 Decoder Stage（`stages[-2]` + `stages[-1]`，64→32 ch）：语义容量更大，但 Fold 0 仅 496 例，参数约增至 `stages[-1]` 的 2–3 倍，且更容易破坏原 B2 已学好的解码表示。
- **最终推荐：只解冻 `decoder.stages[-1]`；Encoder、`decoder.stages[0..5]` 与全部 `seg_layers` 保持冻结。** 新增 `1×1 Conv(32→16)→ReLU` 投影头与 `K` 个背景原型（仅训练期），原型对比梯度通过投影回传到 `decoder.stages[-1]` 参数，再经冻结的 `seg_layers[6]` 改变最终 ID6 logit，形成 `L_proto → projection → decoder.stages[-1] → seg_layers[6] → out[0][:,6]` 的真实路径。
- **必须验证的梯度链（CPU 已做合成验证）：** `L_proto` 经 `projection` 回传到 `decoder.stages[-1]` 卷积参数与输入特征，梯度非零且有限。当前 CPU 合成测试中 `decoder` 权重梯度 `max|g|=0.206`、投影 `0.678`、原型 `0.724`，证明该路径在 PyTorch 图中真实存在；正式实现需在真实 B2 上做一次 `requires_grad`/梯度非空断言（不训练）。
- **初始化等价与保护：** 所有参数从 B2 初始化；原型/投影不改变前向输出，训练前模型与 B2 逐元素一致。推荐不新增持久输出头；若实现期需要临时 `delta6` 训练分支，必须零初始化且推理时移除。

### 2.2 如何可靠挖掘困难负样本（同时保护真实 ID6/Recall）
**结论：使用冻结 Teacher 的预测做困难负样本排序采样，不使用 Student 的在线预测作为唯一依赖；并做边界/类内保护与分层配额。**
- **为什么用 Teacher：** 若用 Student 自身预测挖负样本，训练早期 Student 尚未稳定，负样本定义会随权重漂移，且容易自我强化（把正在修正的区域反复打负）。Teacher 固定，负样本集合每 epoch 可复现；Student 的更新只影响特征，不改变候选定义。Teacher 与 Student 初始权重相同，天然一致。
- **排名采样（避免 HNBS 固定阈值）：** 对每个训练 patch，在 `GT≠6` 像素中仅保留 `Teacher argmax==6`（错误激活）；按 Teacher `p6` 在同 patch 内降序排名，取 **Top-K 分之一（建议固定 5%）** 作为候选负像素，而不是固定概率阈值或全局 Top-1%。按 patch 归一化排名可避免大图/小图、不同置信度分布造成的阈值漂移。为防普通背景淹没困难负样本，采样时对 `GT=0` 与 `GT=1..5` 分层，各层内独立排名，按固定配额合并（例如 ID0 占 60%，ID1–5 按实际误判比例合计 40%）。
- **保护真实胸腔与边界：** 候选负像素必须同时满足：`GT≠6` 且距 GT ID6 区域边界 ≥ `r`（建议固定 5 px，以 patch 像素计）；紧贴 GT ID6 边界 5 px 内的区域不进入负原型更新（只由原 `L_seg` 处理），从而避免把真实胸腔边界学成背景。真实 ID6 的 GT 像素全部作为正样本池，不因负采样而减少正样本配额。
- **按 GT 类别采样：** 必须。`GT=1..5` 是不同解剖结构，误判机制不同；分层采样防止只采到数量最多的 `GT=0`。只使用 Fold 0 训练集在线构造；验证集与 External 不参与原型更新、不参与难度排序。
- **Recall 保护：** 负样本 loss 只在“教师高置信错误激活 + 远离 GT6 边界”的像素上计算；正样本（GT6）参与对比但不会被负样本压低。另设 Recall 监测：训练 batch 中 GT6 像素的平均 ID6 概率不得低于 Teacher 的 90%（作为诊断记录，不用于调参），最终以 Multicenter/Prospective Recall 评价为准。

### 2.3 多背景原型设计：GT 语义类别 vs 可学习子原型
**比较：**
| 方案 | 优点 | 缺点 | 判断 |
|---|---|---|---|
| 1. 按 GT 非 ID6 语义类别（ID0–ID5）建原型 | 语义可解释、每类样本充足、不依赖聚类初始化；直接对应 FBR 的“多语义背景” | ID0 内部视觉异质性极大（胎外组织/母体组织/图像边缘/胸腔旁软组织），单 ID0 原型可能把不同背景压成均值，发生坍缩 | **作为初始化/语义骨架保留，但不能只用 6 个原型** |
| 2. 多个可学习背景子原型 + 软分配 | 可覆盖 ID0 内部异质性与 ID1–ID5 的跨中心形态差异；软分配避免硬聚类不稳定 | 易坍缩到相同方向；需要防坍缩约束与数量确定原则 | **最终推荐：语义锚定 + 子原型软分配** |
**最终固定方案（唯一推荐）：** `K = 8` 个背景负原型：`ID1`、`ID2`、`ID3`、`ID4`、`ID5` 各 1 个解剖原型（共 5 个），加 **3 个 ID0 背景子原型**（用固定初始化分配：胎外/母体组织、胸腔旁软组织、图像边缘/低纹理区，无监督聚类结果只作为初始化，不保存为样本依赖文件）。每个负原型观测按其 GT 语义组 + ID0 软分配权重更新；正原型 `p_pos` 1 个，共 9 个原型向量（16 维）。
- **原型数量确定原则（不做参数搜索）：** 由“GT 语义类数 + ID0 主要视觉异质性来源数”固定：5 个解剖类 + 3 个 ID0 子簇 = 8；不因验证集结果增删。若实现时发现某类无候选，该原型保留但不参与该 batch 更新（不删除、不调 K）。
- **避免原型坍缩：** ① 每个原型做 L2 归一化，余弦相似度而非欧氏距离；② 原型互斥/均匀约束：`L_bal = (1/K) Σ_k (mean_sim(p_k, P_{j≠k}))` 或使用 Sinkhorn/最优传输式软分配，加入小权重 λ_bal，阻止所有原型指向同一方向；③ 对每个原型做 EMA 更新（如 0.99），且每 batch 只从该语义组观测更新；④ 若某原型 batch 观测数 < 2，则该原型本次不更新，避免单样本拉动。无需做超参搜索，λ_bal 固定（建议 0.1）。
---

## 3. 保护其他类别的监督组合
**监督结构（总 loss）：**

`L_total = L_seg_DS + λ_proto * L_proto + λ_bal * L_bal + λ_kd * L_kd_ID1_5`
- **`L_seg_DS`：** 原始七分类 `DC_and_CE_loss` + Deep Supervision（保持 B2 原协议）。ID6 通道的 `out[0][:,6]` 仍接受该 loss；ID0–ID5 也接受原 loss。
- **`L_proto`：** ID6 正样本（GT6 区域）与多背景负原型（GT≠6 且 Teacher 高置信误判区域）的对比损失。建议采用多原型 supervised contrastive / InfoNCE 形式：对像素/区域表示 `z` 与归一化原型 `p_k` 计算余弦 logits，正原型 `p_pos` 为目标类，负原型集合为对比项，`L_proto = -log [exp(cos(z,p_pos)/τ) / Σ_k exp(cos(z,p_k)/τ)]`，在正/负样本上对称计算。τ=0.1 固定。
- **`L_kd_ID1_5`：** Teacher（冻结原始 B2）对 `ID1–ID5` 的软标签蒸馏：在 `out[0][:, 1:6]` 上对 Teacher 概率做温度 `T=2` 的 KL 散度。权重 `λ_kd=0.5`（预注册固定），只约束 ID1–ID5 输出通道，防止共享 Decoder 更新引起漂移。
- **是否需要冻结原始分割头的 ID1–ID5 权重：** 推荐**冻结全部 `seg_layers`**（含 `seg_layers[6]`），只通过解冻 `decoder.stages[-1]` 改变共享特征；ID1–ID5 仍由 Teacher 蒸馏约束。这样可避免“只改输出通道”退化为历史输出头。若实现期验证发现 ID1–ID5 仍漂移，才把 ID1–ID5 蒸馏权重作为预注册保护项，不通过解冻更多层解决。
- **是否允许只更新 ID6 输出通道：** 不允许作为唯一可训练参数；MSBNP 的主可训练参数必须是 `decoder.stages[-1]`。`out[1..6]` 的 ID6 仍由原 DS loss 约束。
- **共享 Decoder 改变后的 ID1–ID5 保护：** 除了蒸馏，还应在每个 epoch 记录 ID1–ID5 Dice 与 Teacher 的逐类差值；若任一类别在 Fold-0 验证上下降 >0.003，触发停止。**理论 vs 保证：** 蒸馏与冻结 Encoder 只能降低漂移风险，不能保证 ID1–ID5 完全不变；必须在 Multicenter/Prospective 评价 ID1–ID5 Dice，并把“ID1–ID5 Dice 变化在 ±0.002 内”作为 GO 条件之一。
- **ID6 Recall 保护：** ① 正样本权重不低于负样本（`L_proto` 对正样本对称计算，正样本不因负采样丢失）；② 负样本候选严格排除 GT6 及其 5 px 边界；③ 保留原 `L_seg_DS` 的 ID6 监督；④ 评价中 Recall 为硬门槛（见第 6 节）。
---

## 4. 与历史实验的本质区别
| 历史方法 | 实际机制（已核） | 为什么 MSBNP 不是它 |
|---|---|---|
| **FPR（项目）** | 冻结 B2；单 EMA 正/负原型；相似度差送入零初始化输出头；proto loss 只训练输出头 | MSBNP 解冻 `decoder.stages[-1]`，原型对比损失梯度回传到共享 Decoder 特征；使用 K=8 多语义原型与软分配，不是 1 个负原型 |
| **PNE（项目）** | 冻结 B2；1 个正锚点 + 1 个负锚点集合；256 对像素均匀随机 InfoNCE；只训练输出头 | MSBNP 用多背景原型、排名采样困难负、GT 语义分层、边界 5 px 排除，梯度改变共享 decoder 特征 |
| **HNBS（项目）** | 冻结 B2；固定 Top-1% 背景像素 `-log(1-p)`；全背景无原型、无对比 | MSBNP 无固定概率阈值，使用 patch 内排名采样 + 多原型对比 + 语义分层，且不靠压低背景概率牺牲 Recall |
| **ID6-ACM** | 冻结 B2；`1×1→DW3×3 d=2→DW3×3 d=4→Sigmoid Gate × Evidence` 输出偏置；无原型/对比 | MSBNP 是原型对比学习框架，含可训练共享 Decoder 与多背景原型，不是局部上下文特征头 |
| **ID6 Anatomy A/B/C** | 冻结 B2；解剖概率拼接/多尺度池化/K=8 区域查询；输出级上下文修正，无负样本原型学习 | MSBNP 明确以“背景语义负原型 + 梯度回传共享特征”为核心，不以解剖上下文头替代负样本学习 |
**关键：** 历史四路线+ACM+Anatomy 都是“冻结 B2 + 仅训练 `id6head.*`”的输出修正头；MSBNP 的解冻 `decoder.stages[-1]` + 原型对比梯度回传，是第一次让负样本学习改变共享分割特征表示。
---

## 5. 唯一推荐的 Fold 0 方案
**初始化与冻结：**
- 初始化：`B2 Fold-0 checkpoint_best.pth`（Fold 0：496 train / 125 val；`fold_v2` 同一划分）。
- **冻结：** Encoder 全部、Decoder `stages[0..5]`、全部 `seg_layers`（含 `seg_layers[6]`）。
- **解冻：** 仅 `decoder.stages[-1]`（32 ch 全分辨率 stage）；新增 `1×1 Conv(32→16)` 投影头与 K=8+1 原型（仅训练期）。
- **Teacher：** 原始 B2，冻结 `eval()`，只用于困难负排序与 ID1–ID5 蒸馏。实现时 Student 为可训练 `decoder.stages[-1]` 的同一网络，Teacher 为独立冻结副本（共享同一 checkpoint 权重初始化）；Teacher 前向必须 `torch.no_grad()`，不得将 Teacher 放入 optimizer 参数列表。
**数据与采样（只用 Fold 0 训练集）：**
- 正样本：GT=6 像素，全部保留。
- 负样本：`GT≠6` 且 Teacher `argmax==6` 的错误激活区域；每 patch 内按 Teacher `p6` 排名取 Top-5%；距 GT6 边界 <5 px 的像素排除；`GT=1..5` 与 `GT=0` 分层采样（固定配额），组成 5 个解剖负原型 + 3 个 ID0 子原型（ID0 子原型通过固定初始化/软分配）。
- 不使用验证集/External 更新原型；每个 batch 至少保留正样本与负样本各 ≥8 个像素/区域，否则跳过该 batch 的 `L_proto`（保留 `L_seg`）。
**Loss（预注册固定，不做验证集调参）：**

`L_total = L_seg_DS + 1.0 * L_proto + 0.1 * L_bal + 0.5 * L_kd_ID1_5`  
- `L_proto`：对称多原型 InfoNCE（τ=0.1，正原型 1 个 + 负原型 8 个；正负样本均计算）。  
- `L_bal`：原型间余弦相似度均匀惩罚（防坍缩）。  
- `L_kd_ID1_5`：Teacher→Student 在 `out[0][:, 1:6]` 上的 T=2 KL 蒸馏。
**训练预算与优化器：**
- 沿用历史 50 epoch、Fold 0、seed 42、batch 5、patch 768×768、相同增强；优化器 SGD（lr=1e-2, momentum=0.99, wd=3e-5, PolyLR），仅更新解冻参数+新增参数。
- 不启用任何质量门控、动态权重、病例回退或推理后处理。
**推理阶段：**
- 丢弃原型库、投影头与 Teacher；保留训练后的 `decoder.stages[-1]` 权重，其余结构与 B2 完全相同，因此推理开销与 B2 完全一致；`out[0]` 仍是 7 类，ID6 为第 6 通道。
- 哨兵检查：不新增持久化 `id6head`；原型/投影仅训练期存在，推理时可完全移除。
**额外显存/计算：**
- 训练期需 Teacher 前向一次（与 Student 共享输入，可用 `torch.no_grad()`，减少显存）；新增投影 32×16、9×16 原型；`L_proto` 仅在降采样后的候选像素上计算（每 patch ≤ 4096 像素），显存 +10–20%，训练时间约 +20–30%/epoch。推理无额外成本。
**GO / NO-GO 标准（预注册）：**
- **GO（进入后续评估/五折）：** Multicenter 远端 FP 面积均值下降且 95% CI 不含 0；远端 FP 病例数下降（B2 36/442 → <36）；ID6 Recall Δ ≥ −0.002；ID6 Precision/Dice 不劣于 B2；ID1–ID5 Dice 均变化在 ±0.002 内；Prospective 远端 FP 不新增、Reference B0 MAE 不恶化（变化 ≤ +0.05° 或 CI 跨 0 且点估计不升）。
- **NO-GO（停止）：** 任一：Multicenter 远端 FP 均值未降或 CI 跨 0；远端 FP 病例数未减少；ID6 Recall 下降 >0.002；任一 ID1–ID5 Dice 下降 >0.002；Prospective 出现新的远端 FP 病例或 Reference B0 显著恶化；辅助原型 loss 在 Fold-0 训练中无法产生非空梯度/原型坍缩（原型间余弦 >0.95 持续 10 epoch）。
---

## 6. 直接回答

1. **MSBNP 是否真正可行？** **技术可行（CONDITIONAL GO）**，但必须解冻至少 `decoder.stages[-1]` 并验证 `L_proto → 投影 → decoder 特征 → decoder 参数` 的非零梯度路径；只训练投影/原型/输出头的版本不可接受。CPU 合成验证确认该路径存在；正式实现需在真实 B2 上做一次 forward/backward 梯度断言（不训练）。
2. **哪种原型设计最合适？** **GT 语义锚定 + 子原型软分配**：5 个解剖负原型（ID1–ID5）+ 3 个 ID0 子原型 + 1 个正原型，K_neg=8 固定；比纯 GT 类别原型能覆盖 ID0 异质性，比纯聚类原型更稳定/可解释。
3. **如何确保辅助分支能改变最终分割？** 解冻 `decoder.stages[-1]`，让 `L_proto` 通过投影头回传到该 stage 的特征与权重；该 stage 输出再经冻结的 `seg_layers[6]` 生成最终 ID6 logit，因此共享特征变化会直接改变分割输出。禁止只训练冻结主干上的独立输出头。
4. **如何保护 ID1–ID5 和 ID6 Recall？** Encoder 冻结；Teacher 对 ID1–ID5 的 KL 蒸馏；负样本排除 GT6 及 5 px 边界；正样本全保留 + 原 L_seg；评价以 ID1–ID5 Dice ±0.002 和 ID6 Recall Δ≥−0.002 为硬门槛；理论只降低风险，不能保证完全不变。
5. **是否值得进入 Fold 0 正式实验？** **值得，但需先满足一个前置条件：** 在真实 B2 上实测 `L_proto` 对 `decoder.stages[-1]` 参数的非零梯度，且零初始化/Teacher 等价性通过；之后只跑单一 Fold-0 方案（不做原型数量/解冻范围的多组搜索），以 Multicenter 远端 FP 面积/病例数与 Recall/ID1–ID5 为预注册 GO/NO-GO。
