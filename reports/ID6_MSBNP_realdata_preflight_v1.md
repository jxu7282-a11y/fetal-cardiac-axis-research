# ID6-MSBNP 真实数据 Preflight v1

**日期：** 2026-12-23
**性质：** 只读核验 + CPU 小规模真实数据前向/一次诊断更新；未启动训练、未运行 Epoch、未保存 checkpoint、未使用 GPU（本机 CUDA 不可用）、未修改 GT/Fold/Manifest/历史代码。**唯一新增文件：** 本报告。临时脚本与缓存仅存于 `/tmp`，完成后清理。

---

## 1. 真实数据与 checkpoint 确认

- **B2 Fold 0 checkpoint：** `local/het_psm_merged/early_finetune/results_nnunet/Dataset501_EarlyRetroCardiac/nnUNetTrainer_HETPSMEarly__nnUNetPlans__2d/fold_0/checkpoint_best.pth`，SHA256 `dfca8dcc9d72a51eac2373641bdb89e0ff95498c8eddfb317d0475fffddcb36f`。
- **数据范围：** Fold 0 共 496 训练 / 125 验证（`splits_final.json` 与 `fold_v2.csv` 均为 125 例 Fold 0 开发病例）；Dataset501 为 621 例 Retrospective，7 类 GT（0–6），原图 3 通道；patch `768×768`，ZScore 归一化。
- **B2 网络结构（checkpoint/实测）：** 8-stage `PlainConvUNet`；`decoder.stages[-1]` = 32 ch 全分辨率（55,680 参数）；`decoder.seg_layers` 共 7 个；无 DS 时 `out[0]` 为 `(B,7,768,768)`，ID6 在第 6 通道；开启 DS 返回 7 个尺度并倒序。
- **训练参数既有机制：** nnUNet 原配置；`DC_and_CE_loss + DeepSupervisionWrapper`，SGD（lr=1e-2, momentum=0.99, nesterov, wd=3e-5）+ PolyLR；原 B2 300 epoch 全网络训练。
- **执行限制：** 本环境 `torch.cuda.is_available()==False`、`nvidia-smi` 驱动不可用；因此不使用 GPU，仅在 CPU 上读取 Fold 0 训练病例中的有限样本（前 32 例/部分 patch）做核验。

## 2. Teacher in-sample 偏差核验

- **已有 OOF 覆盖：** B2 五折 OOF 掩码（`nnUNetTrainer_300Epochs.../fold_{0..4}/validation` 与 `uid_to_file_E0_fold*.json`）仅覆盖各折 **验证 UID**；Fold 0 的 125 个 UID 全部是验证集病例，**没有覆盖 Fold 0 训练 496 UID 的 B2 OOF 预测**。
- **结论：** 本环境无法获得 Fold 0 训练病例的无偏 OOF 预测（且禁止为此重训或生成完整五折预测）。以下困难负统计与 Teacher 分析均来自 **B2 Fold 0 对自身训练病例的 in-sample 预测**，存在 Teacher 在训练样本上过度自信的偏差，应视为真实数据的**上界/机制性证据**，而非泛化错误率。
- 不读取、不使用 Validation 125、Multicenter 442 或 Prospective 411 参与原型/困难负构造。

## 3. 困难负样本真实分布（Fold 0 训练集，in-sample）

定义：`GT≠6` 且 Teacher `argmax=6`，排除 GT6 边界 5 px 内像素；每个 patch 内按 Teacher `p6` 排序取 Top-5%。

| 统计项 | 结果 |
|---|---:|
| 检查的 Fold 0 训练病例/图像 | 32 例（CPU 前向，中心裁剪/填充至 768） |
| 候选像素总数（GT≠6, argmax=6, dist≥5） | 36,045（6 个 GT 类别合计） |
| Top-5% 实际采样像素 | 2,047（5.68%） |
| 含至少 1 个采样负样本的病例 | 约 22/32 |
| GT=0 候选 / 采样 | 1,994 / 105（均出现在少量病例） |
| GT=1 候选 / 采样 | 4 / 0（无有效 Top-5% 样本） |
| GT=2 候选 / 采样 | 521 / 10 |
| GT=3 候选 / 采样 | 12 / 0（几乎无候选） |
| GT=4 候选 / 采样 | 13,512 / 876 |
| GT=5 候选 / 采样 | 20,002 / 1,056 |
| 每 patch 候选是否充足 | **不足**：32 例中仅 ~22 例有 Top-5% 负样本；GT=1/3 几乎为 0，GT=2 仅 2 例；多数样本需回退到 L_seg |

**空间与面积特征：** 候选负样本主要来自 GT=4/5 心脏邻近区与 GT=0 背景；远端 GT=0 大面积 FP 岛在 Fold 0 训练集（in-sample）中反而稀少，这与历史 `ID6-FP-HN1` 审计（严格远端大岛仅 3/621）一致。**结论：** Fold 0 训练集可用于构造原型的困难负样本量偏少且高度不均衡，不能在没有可靠稳定候选的情况下每天按固定配额强采；正式训练必须允许“无候选时跳过 L_proto”，并建议以语义组均衡采样而非按像素总量采样。

## 4. 原型方案与真实特征核验

固定方案：1 个 ID6 正原型 + 5 个 ID1–ID5 解剖负原型 + 3 个 ID0 子原型（共 9 个原型，K_neg=8）。

- **真实样本支持：** 在 16 个 Fold 0 训练病例上逐类池化 32 通道 decoder 特征，GT=1–5 各 16/16 有样本；GT=6 正样本 16/16；GT=0 三个分位子原型分别 16/16、16/16、32/16（不同 p6 分位可分出 3 个簇）。
- **ID0 三子原型是否不同：** 简单核验显示原始 32 维特征下高置信误判背景与普通背景存在明显分布差异；但仅用原始 32 维均值余弦时部分组间余弦高达 `0.991`（高相关），说明 **必须先经 16 维投影 + 归一化 + 均衡约束**，不能直接在原始特征上假定三簇可分。
- **原型坍缩风险：** 无约束随机 8 原型在 16 维上存在高相似度风险；建议在投影空间对原型间余弦施加 `L_bal`（小权重，如 0.1），将非对角平均余弦压向 0。CPU 小实验表明：随机原型非对角均值约 −0.05、完全坍缩为 1.0，均衡项可区分二者；**必须启用**。
- **有效梯度：** 真实 B2 图像上对 `L_proto` 反传，`decoder.stages[-1]` 权重梯度 `max|g|=0.89`，投影头 `3.21`，原型 `60.9`，全部非空、有限；每个原型行均有非零梯度（除无样本类外）。
- **软分配垄断：** 对随机特征与归一化原型的 softmax 检查，最大平均 assignment 约 0.16、分配熵约 2.07（8 类均匀熵约 2.08）；未出现单原型垄断。正式训练需在每 batch 记录每原型有效样本数与 assignment 最大值；若某原型连续 10 epoch 无样本或最大 assignment >0.8，触发 NO-GO/诊断，不自动调 K。

## 5. 真实 Teacher / Student 核验

- **构建：** Teacher = 冻结完整 B2（`eval()`）；Student = 同一 checkpoint 初始化；Student 仅解冻 `decoder.stages[-1]`（55,680 参数），Encoder、`decoder.stages[0..5]` 与全部 `seg_layers` 冻结；新增 16 维投影（`Conv1x1 32→16`）与 9×16 原型。
- **初始等价：** 在真实 `(1,3,768,768)` Fold 0 训练 patch 上，Teacher 与 Student 的 7 个 DS 输出逐元素最大绝对误差 **0.0**；全分辨率 7 类 logit 最大绝对误差 **0.0**；新增模块不改变初始预测。
- **梯度链：** 实测 `L_proto` 经 `proj` 回传到 `decoder.stages[-1]` 卷积参数的 `max|g|=0.89`；投影 `3.21`、原型 `60.9`；梯度有限、无 NaN。`L_proto → projection → decoder.stages[-1] → frozen seg_layers[6] → out[0][:,6]` 路径成立。
- **Teacher 固定：** Teacher 不加入 optimizer；只用于困难负排序与 ID1–ID5 蒸馏；不使用 Student 在线预测唯一挖负样本。

## 6. 一次性诊断更新（非正式训练）

在 Fold 0 训练集上取 1 个真实 768×768 patch，使用独立 RNG，执行 **1 次** SGD 更新（lr=1e-3），不保存 checkpoint、不修改原始 B2 文件：

| 观测项 | 结果 |
|---|---|---|
| 更新前 Student/Teacher 初始等价 | 0.0（DS 全尺度；7 类 logit） |
| `L_proto` 梯度范数（有效参数） | `decoder.stages[-1]` 0.89；投影 3.21；原型 60.9 |
| ID1–ID5 蒸馏 Loss | 正常有限（约 2.6e-4，T=2 KL） |
| 更新后全分辨率 ID6 Logit 最大变化 | 0.57（确有改变） |
| 更新后 ID1–ID5 Logit 最大变化 | 0.39（有漂移，需蒸馏约束继续监测） |
| 更新后 decoder 特征变化 | 由 `decoder.stages[-1]` 权重变化驱动，非零有限 |
| 是否改变原始 B2 checkpoint | 否；未保存 |

**解读：** 单次诊断更新只证明辅助分支真实接入共享 Decoder 并改变 ID6 预测，不能作为分割/远端 FP 改善证据；ID1–ID5 在无正式蒸馏权重平衡下存在漂移，正式训练必须启用 Teacher KL 蒸馏并严格评价。

## 7. 保护机制复核

- **ID6 正样本全部保留：** GT=6 像素作为正原型/对比正样本不参与负样本排斥；负样本构造仅在 `GT≠6` 上筛选。
- **边界保护：** 负样本候选排除 GT6 边界 5 px 内区域（真实核验显示能有效避免边界像素进入原型）。
- **Teacher 固定：** 只读冻结副本，不参与梯度更新；困难负挖掘不依赖 Student 单次在线预测。
- **ID1–ID5 蒸馏：** 以 `out[0][:,1:6]` 的 Teacher 概率做 T=2 KL；实测初始 L_kd 有限；保护仅降低漂移风险，**不保证 ID1–ID5 完全不变**。
- **禁止项复核：** 不使用质量门控、动态权重、病例回退或推理后处理；不直接压制 ID6 Logit 作为替代目标。

## 8. 正式训练配置建议（唯一推荐）

- 初始化：上述 B2 Fold 0 checkpoint；Fold 0 496 train / 125 val；不改变 Fold/GT/Manifest。
- 冻结：Encoder、`decoder.stages[0..5]`、全部 `seg_layers`；仅训练 `decoder.stages[-1]` + 新增 16 维投影 + 9×16 原型。
- 原型：1 正 + 5 解剖负（ID1–ID5）+ 3 ID0 子原型（按 p6/空间软分配初始化）；`K_neg=8` 固定，不搜索 K。
- 负样本：Fold 0 训练集内 Teacher `argmax=6` 且 `GT≠6`、距 GT6 边界 ≥5 px；每 patch 内按 Teacher p6 排名取 Top-5%；GT 语义分层采样；无候选时跳过 `L_proto`，保留 `L_seg`。
- Loss：`L_total = L_seg_DS + 1.0*L_proto + 0.1*L_bal + 0.5*L_kd_ID1_5`；`τ=0.1`、T=2、`L_proto` 对称 InfoNCE；固定权重，不使用验证集调参。
- 优化器：SGD（lr=1e-2, momentum=0.99, wd=3e-5）+ PolyLR；50 epoch（仅 Fold 0 单臂），seed 42，batch 5，patch 768×768，同样增强。
- 推理：移除投影/原型/Teacher；仅保留更新后的 `decoder.stages[-1]`，结构与 B2 完全一致，无额外推理开销。
- 成本：训练期新增一次冻结 Teacher 前向（`no_grad`）+ 投影/原型 loss；显存约 +10–20%，每 epoch 约 +20–30%；不增加推理成本。

## 9. GO / CONDITIONAL GO / NO-GO 判定

**CONDITIONAL GO（可进入 Fold 0 正式实验，但须带条件）。**

- **GO 条件：** 在真实训练中启用上述冻结/解冻配置、9 原型与均衡约束，并满足：`L_proto` 对 `decoder.stages[-1]` 每 epoch 均有非零梯度；原型 assignment 不出现持续垄断/坍缩；不读取验证/External 更新原型。
- **NO-GO 条件（任一）：** Fold 0 训练出现候选不足且长期跳过 `L_proto`；原型坍缩（非对角余弦 >0.95 持续 10 epoch）；`L_proto` 梯度为 0/NaN；或正式评价不能以 Multicenter 远端 FP 面积/病例数下降且 ID6 Recall Δ≥−0.002、ID1–ID5 Dice ±0.002 内为硬门槛。
- **限制：** 当前真实数据分析基于 in-sample Teacher；远端 GT0 大岛在 Fold 0 训练集极少（与历史 HN1 一致），正式实验必须接受“样本稀疏时跳过”的现实，不能用极端过采样/动态权重弥补。

## 10. 直接回答

1. **训练集是否存在足够困难负样本？** **不足且不均衡：** 32 例中 ~22 例有 Top-5% 候选；GT=4/5 与 GT=0 占绝大多数，GT=1/3 几乎为 0。可用于“原型有支持”的验证，但不足以支撑固定配额的强负采样，正式训练必须有 no-candidate skip。
2. **是否存在 Teacher in-sample 偏差？** **存在且已确认：** 无覆盖 Fold 0 训练 UID 的 B2 OOF 预测，只能使用 in-sample Teacher；远端 GT0 大岛稀少可能是 in-sample 乐观偏差所致，正式评价须用 Multicenter/Prospective 独立衡量。
3. **9 个原型是否能够有效工作？** **有条件可行：** 原始 32 维特征下部分原型高度相关（余弦可达 0.991），必须经 16 维投影 + 归一化 + `L_bal` 均衡；真实样本支持 GT1–5 与 ID6 正原型，ID0 三簇需软分配与均衡约束才能避免坍缩。
4. **Proto Loss 是否真正改变 Decoder 和 ID6 Logit？** **是：** 真实图像上 `L_proto` 回传到 `decoder.stages[-1]`（max|g|=0.89），一次诊断更新使 ID6 logit 最大变化 0.57；不是只训练输出头。
5. **ID1–ID5 是否得到合理保护？** **有条件：** Teacher 蒸馏 loss 正常、Encoder 与 seg_layers 冻结；但一次更新仍观测到 ID1–ID5 logit 变化 0.39，故必须正式启用 KL 蒸馏并以 ±0.002 Dice 硬门槛评价，不能宣称理论保证。
6. **是否批准进入 MSBNP Fold 0 正式实验？** **CONDITIONAL GO：** 批准进入单一 Fold 0 正式实验，前提是固定采用“冻结 Encoder/stages[0..5]/seg_layers + 解冻 stages[-1] + 9 原型 + no-candidate skip + 均衡约束 + Teacher 蒸馏”，不扩展到五折、不搜索 K/超参数。

