# REF-P0：跨孕周解剖特征可迁移性审计 v1

- 日期：2026-12-28
- 项目：`/data5/xjx/zaoyun/data/project1`
- 性质：冻结 Encoder 特征提取 + 轻量级 Logistic Regression Linear Probe；未训练 nnU-Net、未修改 checkpoint/GT/Fold/Manifest、未使用 GPU、未执行 Git push。
- 新增正式文件仅两份：本报告 `reports/ref_p0_feature_transfer_audit_v1.md` 与可复现脚本 `scripts/74_ref_p0_feature_transfer_audit.py`。
- 临时特征缓存与中间 JSON 位于 gitignored 的 `local/ref_p0/`；任务结束后已清理 25 GB 原始特征缓存，仅保留 `summary_full.json` 与 `summary_pilot.json` 供复核。

## 0. 执行摘要

**最终决策：NO-GO（停止当前纯 Encoder Feature Transfer 路线；不建议按本轮证据进入 CART-Ref）。**

核心证据：

1. 中孕 MID-HET Encoder 的冻结特征确实含有可跨孕周线性读取的胸腔/胸椎信号：中孕训练集拟合的 Linear Probe 直接用于早孕五折 OOF 时，Thorax AUROC 在 s6/s7 为 0.857/0.889，Vertebra AUROC 在 s6 为 0.923，均显著高于随机（n=621）。
2. 但在语义较深的 Stage，该跨域信号不优于当前早孕 HET-Merged Encoder：s6 Thorax 0.857 vs EARLY-HET 0.884（Δ=-0.027 [-0.033,-0.021]，q<0.001，5/5 折为负）；s6 Vertebra 0.923 vs EARLY-HET 0.938（Δ=-0.015，q=0.001）；s7 Vertebra 0.809 vs EARLY-E0/HET 0.937/0.932（Δ=-0.129/-0.124，q<0.001，5/5 折为负）。
3. MID-HET 跨域 Probe 相对 E0/HET 的稳定优势主要集中在浅层 s0/s1（s0 Vertebra +0.101 vs E0、+0.067 vs HET；s1 Thorax +0.035/+0.036；各比较 4/5 或 5/5 折方向一致），但这些 Stage 的绝对判别力弱（Thorax 0.72-0.74，Vertebra 0.62-0.63）；s6 Thorax 相对 E0 为 +0.039，但相对 EARLY-HET 为 -0.027。
4. 跨域 Probe 与同一 Encoder 的目标域 Probe 参考之间差距显著：s6 Thorax 0.857 vs 0.962（Δ=-0.105 [-0.111,-0.100]），s6 Vertebra 0.923 vs 0.991（Δ=-0.068），s7 Vertebra 0.809 vs 0.976（Δ=-0.167），q 均<0.001。
5. MID-HET 的早孕目标域线性可分性反而略低于 E0/HET：s6 Thorax 0.962 vs 0.979/0.982（Δ=-0.017/-0.019），s6 Vertebra 0.991 vs 0.996/0.997（Δ=-0.006/-0.007），均 5/5 折为负。
6. 在语义深层（s5-s7），远端背景并非主要混淆来源：各 Encoder 远端背景 AUROC 0.81-0.98，局部背景 0.67-0.88。MID-HET 跨域 Probe 对远端背景无一致优势（s6 Thorax remote vs E0 +0.005，q=0.170；s7 -0.009，q<0.001）。
7. 心脏上下文跨孕周迁移失败：s6 跨域 Heart AUROC 仅 0.520（MID-HET）/0.410（E0）/0.471（HET），目标域 0.994-1.000；多分类 Balanced Accuracy 跨域 0.46-0.50，目标域 0.80-0.87。

结论：中孕特征含有可检测的跨孕周信号，但语义 Stage 不优于早孕 HET-Merged Encoder，跨域与目标域参考差距 0.07-0.17 AUROC，且未改善远端背景排除。按预定义标准属于“跨域判别能力明显不足”，判定 NO-GO。

---

## 1. 研究目标、边界与历史去重

### 1.1 本轮问题

中孕期模型学到的胸腔（原始 ID6+ID8）和胸椎（原始 ID5）解剖表征，是否真正具有迁移到早孕期胸腔（ID6）和胸椎（ID1）的能力？这种能力能否帮助区分真实胸腔与远端背景？

本轮只做冻结 Encoder + Linear Probe 的可迁移性审计，不开发完整分割网络，不启动 nnU-Net 训练，不修改任何 Encoder 权重。

### 1.2 历史实验去重

以下路线已经完成，本轮不重复：

| 历史路线 | 关键报告 | 已确认结论 |
|---|---|---|
| Binary / SDF / AWCL / Proto 四路线中孕胸腔迁移 | `reports/cross_gestational_thorax_four_route_evaluation_v1.md` | 五折完成；未获得稳定 Reference 改善 |
| 四路线 Reference 失败机制 | `reports/cross_gestational_thorax_reference_failure_mechanism_v1.md` | 失败非单一 Dice 原因；存在场级假阳性 |
| 解剖关系监督迁移 Pilot | `reports/cross_gestational_anatomy_relational_transfer_pilot_v1.md` | Stage 0 发现构造性目标泄漏，未启动训练 |
| R1-B / R1-C 监督范围调整 | `reports/r1_selective_supervision_report_v1.md` | 未获得稳定 Reference 改善 |
| ID6-ACM / MSBNP / HNFP / PNE | `reports/ID6_anatomy_context_fold0_experiment_v1.md`、`reports/ID6_MSBNP_fold0_evaluation_v1.md`、`reports/ID6_HNFP_parallel_experiments_v1.md` | Fold 0 未获得预期收益 |
| ID6 远端假阳性可行性 | `reports/early_thorax_ID6_FP_HN1_feasibility_v1.md` | 远端纯背景大组件在 Retrospective 极罕见 |
| SEL-L Fold 0/1 | `reports/sel_enc_f0_training_evaluation_v1.md`、`reports/sel_enc_f1_replication_v1.md` | Fold 1 未复现；NO-GO |
| Reference 迁移重评估与文献综述 | `reports/reference_axis_transfer_reassessment_literature_review_v1.md` | 初始化式迁移无法稳定纠正目标域 ID6 场级假阳性 |
| Reference GT/Pred 质心分析 | `reports/reference_axis_gt_pred_centroid_analysis_v1.md` | Reference 误差与单纯分割 Dice/质心偏移不呈稳定对应 |

本轮与上述路线的区别：不训练新网络、不改变监督类别、不做几何门控；只检查**原始冻结 Encoder 中间层是否含有可跨孕周线性读取的解剖信息**。

---

## 2. 标签语义审计（最高优先级）

### 2.1 权威语义

以 `docs/project/06_LABEL_SEMANTICS.md` 与 `scripts/mid_label_id_codec.py` 为准。

| 目标语义 | 早孕 Dataset501 | 中孕原始 Dataset503 | 中孕合并 Dataset504 | 中孕内部 Dataset506/507 |
|---|---|---|---|---|
| Background | ID0 | ID0 | ID0 | ID0 |
| Thorax | ID6 | ID6 + ID8 | ID6（8→6） | 内部 ID6 |
| Vertebra | ID1 | ID5 | ID5 | 内部 ID5 |
| Heart context（探索性） | ID4 + ID5 | ID1–ID4 | ID1–ID4 | 内部 ID1–ID4 |
| 其他前景 | ID2、ID3（Ignore） | ID7、ID9（Ignore） | ID7、ID9（Ignore） | 内部 ID7=心内缘、ID8=室间隔（Ignore） |

关键点：

- 中孕完整胸腔必须是原始 ID6 + ID8；Dataset504 只执行 `8→6`。
- Dataset506/507 的 nnU-Net 连续内部编码把正式 ID9（室间隔）映射为内部 ID8。**内部 ID8 不是胸腔**。
- 早孕 ID1 胸椎对应中孕 ID5 胸椎，不是中孕 ID1。
- 早孕 ID2/ID3（肋骨）与中孕 ID7/ID9 不参与目标二分类，全部设为 Ignore，不混入 Background。

### 2.2 审计结果

脚本 `verify_label_pipeline()` 在全部数据上逐像素核验：

| 检查项 | 结果 |
|---|---|
| 原始 503→504（`8→6`） | 905/905 张 Mask 完全一致 |
| 原始 504→506（正式 9→内部 8） | 905/905 张 Mask 完全一致 |
| codec 往返 | 905/905 通过 |
| Dataset507 预处理 Mask | 890/890 通过：内部 6 = 原始 503 的 6+8；内部 8 = 原始 503 的 9；内部 5 = 原始 503 的 5 |
| 早孕预处理 Mask | 621/621 通过；预处理好前景是原始前景的子集，无非法标签 |
| 早孕缺失 Thorax 或 Vertebra | 0 例 |
| 中孕缺失 Thorax 或 Vertebra | 0 例 |

早孕原始前景像素总量（621 例）：Background 206,576,634；ID1 5,458,939；ID2 3,858,944；ID3 4,226,190；ID4 2,505,889；ID5 2,420,933；ID6 58,910,675。ID2/ID3 仅作 Ignore。

中孕内部前景像素总量（890 例）：ID0 103,775,479；ID1 6,102,508；ID2 8,516,377；ID3 5,998,988；ID4 7,326,260；ID5 14,030,476；ID6 124,880,873；ID7 23,604,272；ID8 2,828,123。ID7/ID8 仅作 Ignore。

早孕 1 例在预处理时被裁剪，预处理前景为原始前景的合法子集；不影响标签语义，已按子集规则核验通过。

**标签审计结论：通过。中孕 ID6+ID8 已正确合并；内部 ID8 已确认是室间隔而非胸腔；早孕与中孕 Ignore 类别未混入 Background。**

---

## 3. 模型、Checkpoint 与架构审计

### 3.1 Checkpoint 身份

| Encoder | 路径 | SHA256 | 训练数据集 / Fold | 初始化 | 输出类别 | 早孕目标病例泄漏 |
|---|---|---|---|---|---|---|
| MID-HET | `local/het_psm_merged/mid_pretraining/results_nnunet/Dataset507_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890/nnUNetTrainer_HETPSMMid__nnUNetPlansFrom501__2d/fold_all/checkpoint_final.pth` | `6ef6e64089a8575a05625623a685c021709730b349e898e1d04a6e8ea01edeb6` | Dataset507，890 例，fold_all | scratch（非 E1-Merged 初始化） | 9 | 无（仅中孕训练） |
| EARLY-E0 fold0 | `local/nnunet_results/Dataset501_EarlyRetroCardiac/nnUNetTrainer_300Epochs__nnUNetPlans__2d/fold_0/checkpoint_best.pth` | `785d345a55c0b716fc3b5d31f8ad392f45d2bcdd507884580b297e7b039092f5` | Dataset501，496 train / 125 val | scratch | 7 | fold0 val 未参与训练 |
| EARLY-E0 fold1 | 同上 `fold_1` | `6b0d23be6d97679968dad5dc83501e9fb75b6d1656c4690df0c938c8d4650fac` | 497 / 124 | scratch | 7 | 无 |
| EARLY-E0 fold2 | 同上 `fold_2` | `ab3320e140e111f8ae82ff8acc4efe4ca5878d794a57a3706bd93d363908571b` | 497 / 124 | scratch | 7 | 无 |
| EARLY-E0 fold3 | 同上 `fold_3` | `a7fb2cdd58412c0b998b45758d1dd71eef7c893938132ee3c7fec4fc2a18e021` | 497 / 124 | scratch | 7 | 无 |
| EARLY-E0 fold4 | 同上 `fold_4` | `28c42b13f4fabad6ce9dd203b582d391db5628f995527a63a69a987e4a83c781` | 497 / 124 | scratch | 7 | 无 |
| EARLY-HET fold0 | `local/het_psm_merged/early_finetune/results_nnunet/Dataset501_EarlyRetroCardiac/nnUNetTrainer_HETPSMEarly__nnUNetPlans__2d/fold_0/checkpoint_best.pth` | `dfca8dcc9d72a51eac2373641bdb89e0ff95498c8eddfb317d0475fffddcb36f` | 496 / 125 | MID-HET checkpoint_final Encoder | 7 | 无 |
| EARLY-HET fold1 | 同上 `fold_1` | `eb6f997b361df7f2aa0e8e56cb086f57abc92facf69ae81e64e1252aa7a5deaa` | 497 / 124 | 同上 | 7 | 无 |
| EARLY-HET fold2 | 同上 `fold_2` | `c798de1506f46ccea737dbd0a80fdf9b5cd8055ec7a3c5e1ff56b2be8f56d920` | 497 / 124 | 同上 | 7 | 无 |
| EARLY-HET fold3 | 同上 `fold_3` | `fd8b4b4c716cecd6259ec4f83849578cba0f0768e0e2e33172d2bb85af086c6d` | 497 / 124 | 同上 | 7 | 无 |
| EARLY-HET fold4 | 同上 `fold_4` | `60fa4d314745d63e50fd32a7eb089b28dcd074f8bc672adf9d29b95c52ac8e7d` | 497 / 124 | 同上 | 7 | 无 |

**MID-HET 的关键限制：** 该 fold_all checkpoint 在 890 例中孕病例上训练，Encoder 已见过全部 890 例中孕图像。中孕验证集（178 例）只是 Probe 级留出，不是 Encoder 级独立泛化验证。报告中所有 `mid_val` 结果均不得解释为 Encoder 级独立泛化。

### 3.2 架构与 Stage

三个 Encoder 均为 `PlainConvUNet`，2D，8 个 Stage：

| Stage | 通道数 | 相对输入步长 | 特征维度 |
|---|---:|---:|---:|
| s0 | 32 | 1 | 32 |
| s1 | 64 | 2 | 64 |
| s2 | 128 | 4 | 128 |
| s3 | 256 | 8 | 256 |
| s4 | 512 | 16 | 512 |
| s5 | 512 | 32 | 512 |
| s6 | 512 | 64 | 512 |
| s7 | 512 | 128 | 512 |
| 合计 | — | — | 2528 |

- 输入：3 通道、patch 768×768、ZScoreNormalization。
- 三个 Encoder 的 128 个 Encoder 参数 key 均严格加载，0 missing、0 unexpected。
- MID-HET checkpoint 额外含 `side_head`（辅助头），本审计只调用 `net.encoder(x)`，不加载/不使用 side head。

---

## 4. 数据、Fold 与采样

### 4.1 早孕数据

- 正式 Retrospective：621 例，五折。
- 各折验证集大小：125 / 124 / 124 / 124 / 124。
- 五折验证集两两交集为 0，并集为 621；每例恰好在一个折的验证集中。
- Fold 定义与 `local/phase0/fold_v2.csv` 一致（0 不匹配）。

### 4.2 中孕数据

- Dataset507：890 例。
- Dataset503 的 `splits_final.json` 只有 1 个 fold（890 train / 0 val），没有正式独立验证折。
- 本审计使用确定性 Probe 级划分：按 `new_key` 排序后 `train_test_split(test_size=178, random_state=42)`，得到 712 train / 178 val。
- 再次强调：MID-HET Encoder 在 pretraining 时已见过全部 890 例，因此 178 例 `mid_val` 仅是 Probe 级留出，不是 Encoder 级独立验证。

### 4.3 采样与 Local / Remote 定义

- 每个病例每个 Group 最多采样 64 个像素用于评价；训练时每 Group 取前 32 个（确定性）。
- 每个病例独立 RNG：`seed = 42 ^ crc32(case_key)`，避免病例间采样顺序耦合。
- 各病例等权；不会让面积大的病例主导训练或评价。
- Local background：到目标边界距离 ≤ 图像对角线 5%。
- Remote background：到目标边界距离 > 图像对角线 20%。
- 中间带（5%-20%）不参与 Local/Remote 比较，只参与 BG_ALL。
- Local/Remote 定义在查看分类结果前冻结，未根据结果调整。

### 4.4 有效 N

早孕 OOF（n=621）：

| 指标 | 有效 N |
|---|---:|
| Thorax AUROC/AUPRC | 621 |
| Thorax local AUROC | 621 |
| Thorax remote AUROC | 621 |
| Vertebra AUROC/AUPRC | 621 |
| Vertebra local AUROC | 596 |
| Vertebra remote AUROC | 621 |

25 例早孕病例在 5% 对角线内没有 Vertebra local background 像素，因此 Vertebra local 有效 N 为 596；该缺失已显式报告，未静默补值。

中孕 Probe 留出（n=178）：

| 指标 | 有效 N |
|---|---:|
| Thorax AUROC/AUPRC | 178 |
| Thorax local AUROC | 178 |
| Thorax remote AUROC | 68 |
| Vertebra AUROC/AUPRC | 178 |
| Vertebra local AUROC | 168 |
| Vertebra remote AUROC | 178 |

中孕图像胸腔较大，仅 68/178 例存在 >20% 对角线的远端背景；因此中孕 Thorax remote 结果功效有限，只作描述。

---

## 5. 冻结特征提取与 Linear Probe 方案

### 5.1 特征提取

- 模型 `eval()`，`torch.inference_mode()`，不反向传播，不更新参数。
- 输入与正式 nnU-Net 预处理一致（3 通道、ZScore、图像补齐到 128 的倍数）；不改变图像尺度或裁剪规则。
- 提取 Encoder Stage 0–7 共 8 层特征，逐通道拼接为 2528 维。
- 特征与 GT 的对齐采用严格最近邻格点：`ys // 2^s`、`xs // 2^s`，并校验每个 Stage 的 `H/stride, W/stride` 尺寸；未做双线性或语义改变空间尺度的插值。
- Probe 训练标签只使用 GT Mask，**未使用预测 Mask**。

### 5.2 Linear Probe

- 模型：`LogisticRegression(solver="lbfgs", C=1.0, class_weight="balanced", max_iter=500, random_state=42)`。
- 标准化：`StandardScaler` 仅在 Probe 训练样本上拟合，再用于评价样本。
- 每个 Encoder、每个 Stage、每个任务独立拟合：
  - 任务 A：Thorax（正类）vs True Background（负类）。
  - 任务 B：Vertebra（正类）vs True Background（负类）。
  - 多分类探索：Background / Thorax / Vertebra / Heart context。
- 其他前景（早孕 ID2/ID3，中孕内部 ID7/ID8）一律 Ignore，不进入二分类也不混入 Background。
- 禁止 MLP、Transformer、CNN Probe 或任何可训练特征变换。

### 5.3 三种 Probe 语义（避免特征空间混用）

| 简称 | 定义 | 解释边界 |
|---|---|---|
| Cross-domain Probe | 在 Encoder E 的中孕训练特征上拟合，直接用于同一 Encoder E 的早孕 held-out 特征 | 衡量“中孕表征能否直接读出早孕结构” |
| Target-domain Probe reference | 在 Encoder E 的早孕训练特征上拟合，用于早孕 held-out 特征 | 目标域线性可分性参考，**不是真实上限** |
| Source-domain Probe (mid_val) | 在 Encoder E 的中孕训练特征上拟合，用于中孕 Probe 级留出 | 因 MID-HET 已见全部 890 例，仅作描述 |

同一 Probe 的训练与测试必须使用同一 Encoder 的特征空间；未将 MID-HET Probe 权重应用于 E0/HET 特征。

### 5.4 数据泄漏控制

- 全部按病例划分，未随机拆分像素。
- 早孕五折 OOF：每例只由对应折外 checkpoint 提取特征并在该折外评价；训练 Probe 使用该折训练集病例（Fold k 的 train），评价使用 Fold k 的 val。
- 中孕 Source Probe 只使用 712 例中孕训练病例；`mid_val` 178 例不参与 Probe 拟合。
- 早孕验证标签未用于 Probe 参数、阈值或 Stage 选择。
- 每病例每类别固定最大采样数（训练 32、评价 64），使用确定性 seed，各病例等权。

---

## 6. 统计设计

- 所有指标先按病例计算，再取病例级宏平均（不把像素当独立样本）。
- Bootstrap：10,000 次、seed=42、按病例重抽样；同一 Encoder 比较使用相同病例抽样索引；报告 95% percentile CI。
- 配对比较：同一 UID 的病例级差值（`A − B`）重抽样；报告 Δ、95% CI、双侧 bootstrap p。
- 多重比较：每个配对比较内对 8 个 Stage 做 BH 校正（`q`）；并定义主检验家族（`thorax_auroc`、`thorax_auprc`、`thorax_remote_auroc`、`vertebra_auroc` × 8 Stage = 32 个检验）单独做 BH 校正（`q_primary_family`）。表中 `q` 为 8-Stage 家族校正结果，`q_primary_family` 在正文中说明。
- AUPRC 为**平衡采样后**的 AUPRC，不代表自然像素 prevalence 下的 AUPRC；已在解释中限制其外推。
- 全部 Stage 结果保留，未只报告最佳 Stage。

---

## 7. 实验结果

说明：以下 T1–T11 均为早孕五折 OOF（n=621，Vertebra local n=596）或中孕 Probe 留出（n=178）；括号内为病例级 bootstrap 95% CI。`q=<0.001` 表示 bootstrap 重抽样中未出现跨 0（数值小于 0.001），不代表严格为 0。

### T1. 跨域 Probe（中孕训练 Probe → 早孕 OOF），Thorax AUROC / AUPRC，n=621

| Stage | MID-HET AUROC | EARLY-E0 AUROC | EARLY-HET AUROC | MID-HET AUPRC | EARLY-E0 AUPRC | EARLY-HET AUPRC |
|---|---|---|---|---|---|---|
| s0 | 0.743 [0.737, 0.750] | 0.723 [0.716, 0.730] | 0.724 [0.718, 0.731] | 0.695 [0.688, 0.702] | 0.685 [0.678, 0.692] | 0.688 [0.682, 0.695] |
| s1 | 0.718 [0.712, 0.725] | 0.683 [0.675, 0.691] | 0.682 [0.674, 0.690] | 0.674 [0.667, 0.680] | 0.651 [0.644, 0.659] | 0.654 [0.647, 0.661] |
| s2 | 0.698 [0.691, 0.705] | 0.696 [0.689, 0.704] | 0.677 [0.670, 0.685] | 0.661 [0.655, 0.668] | 0.690 [0.683, 0.698] | 0.657 [0.650, 0.664] |
| s3 | 0.655 [0.647, 0.662] | 0.702 [0.694, 0.709] | 0.638 [0.630, 0.646] | 0.632 [0.624, 0.639] | 0.704 [0.696, 0.711] | 0.640 [0.632, 0.648] |
| s4 | 0.671 [0.663, 0.679] | 0.655 [0.648, 0.662] | 0.676 [0.669, 0.684] | 0.657 [0.649, 0.665] | 0.679 [0.672, 0.686] | 0.684 [0.677, 0.691] |
| s5 | 0.711 [0.704, 0.719] | 0.694 [0.687, 0.701] | 0.755 [0.749, 0.761] | 0.697 [0.689, 0.705] | 0.721 [0.713, 0.728] | 0.778 [0.772, 0.785] |
| s6 | 0.857 [0.851, 0.863] | 0.818 [0.812, 0.824] | 0.884 [0.880, 0.888] | 0.862 [0.855, 0.868] | 0.840 [0.834, 0.845] | 0.905 [0.902, 0.909] |
| s7 | 0.889 [0.884, 0.893] | 0.882 [0.877, 0.887] | 0.869 [0.865, 0.874] | 0.888 [0.883, 0.893] | 0.883 [0.878, 0.887] | 0.883 [0.879, 0.887] |

### T2. 跨域 Probe，Vertebra AUROC / AUPRC，n=621

| Stage | MID-HET AUROC | EARLY-E0 AUROC | EARLY-HET AUROC | MID-HET AUPRC | EARLY-E0 AUPRC | EARLY-HET AUPRC |
|---|---|---|---|---|---|---|
| s0 | 0.628 [0.621, 0.635] | 0.527 [0.517, 0.538] | 0.561 [0.552, 0.570] | 0.614 [0.607, 0.621] | 0.553 [0.545, 0.560] | 0.570 [0.562, 0.577] |
| s1 | 0.616 [0.610, 0.623] | 0.576 [0.568, 0.584] | 0.623 [0.614, 0.630] | 0.606 [0.599, 0.613] | 0.581 [0.574, 0.588] | 0.610 [0.603, 0.617] |
| s2 | 0.629 [0.621, 0.637] | 0.607 [0.599, 0.616] | 0.607 [0.598, 0.616] | 0.614 [0.607, 0.622] | 0.602 [0.594, 0.609] | 0.600 [0.592, 0.608] |
| s3 | 0.656 [0.646, 0.666] | 0.665 [0.654, 0.677] | 0.636 [0.624, 0.648] | 0.641 [0.632, 0.651] | 0.660 [0.650, 0.670] | 0.627 [0.617, 0.638] |
| s4 | 0.750 [0.737, 0.761] | 0.693 [0.678, 0.708] | 0.759 [0.746, 0.772] | 0.737 [0.725, 0.748] | 0.698 [0.685, 0.711] | 0.750 [0.738, 0.762] |
| s5 | 0.831 [0.818, 0.844] | 0.819 [0.803, 0.833] | 0.869 [0.855, 0.881] | 0.819 [0.807, 0.831] | 0.829 [0.816, 0.842] | 0.868 [0.856, 0.879] |
| s6 | 0.923 [0.914, 0.931] | 0.928 [0.919, 0.936] | 0.938 [0.930, 0.946] | 0.924 [0.916, 0.932] | 0.937 [0.930, 0.943] | 0.953 [0.947, 0.959] |
| s7 | 0.809 [0.794, 0.824] | 0.937 [0.931, 0.944] | 0.932 [0.925, 0.940] | 0.835 [0.824, 0.846] | 0.938 [0.932, 0.944] | 0.934 [0.928, 0.940] |

### T3. 目标域 Probe 参考（早孕训练 Probe → 早孕 OOF），n=621

| Stage | MID-HET Thorax | EARLY-E0 Thorax | EARLY-HET Thorax | MID-HET Vertebra | EARLY-E0 Vertebra | EARLY-HET Vertebra |
|---|---|---|---|---|---|---|
| s0 | 0.768 [0.761, 0.774] | 0.771 [0.764, 0.777] | 0.774 [0.767, 0.780] | 0.719 [0.712, 0.727] | 0.722 [0.714, 0.730] | 0.721 [0.713, 0.729] |
| s1 | 0.762 [0.755, 0.768] | 0.788 [0.782, 0.794] | 0.784 [0.778, 0.790] | 0.719 [0.712, 0.726] | 0.739 [0.732, 0.746] | 0.737 [0.730, 0.745] |
| s2 | 0.787 [0.781, 0.794] | 0.814 [0.808, 0.820] | 0.809 [0.803, 0.815] | 0.767 [0.760, 0.773] | 0.787 [0.781, 0.794] | 0.785 [0.778, 0.792] |
| s3 | 0.827 [0.821, 0.833] | 0.857 [0.852, 0.863] | 0.855 [0.850, 0.861] | 0.854 [0.848, 0.860] | 0.879 [0.873, 0.885] | 0.876 [0.870, 0.882] |
| s4 | 0.886 [0.881, 0.891] | 0.911 [0.907, 0.915] | 0.910 [0.906, 0.914] | 0.947 [0.943, 0.951] | 0.958 [0.954, 0.962] | 0.961 [0.957, 0.964] |
| s5 | 0.927 [0.923, 0.930] | 0.964 [0.962, 0.967] | 0.964 [0.961, 0.966] | 0.981 [0.978, 0.984] | 0.990 [0.988, 0.992] | 0.992 [0.990, 0.993] |
| s6 | 0.962 [0.960, 0.965] | 0.979 [0.978, 0.981] | 0.982 [0.980, 0.983] | 0.991 [0.988, 0.993] | 0.996 [0.994, 0.998] | 0.997 [0.997, 0.998] |
| s7 | 0.945 [0.943, 0.948] | 0.956 [0.954, 0.958] | 0.960 [0.958, 0.961] | 0.976 [0.972, 0.979] | 0.988 [0.986, 0.990] | 0.990 [0.989, 0.991] |

### T4. Local / Remote Background — MID-HET 跨域 Probe，n=621（Vertebra local n=596）

| Stage | Thorax local AUROC | Thorax remote AUROC | Thorax local FPR | Thorax remote FPR | Vertebra local AUROC | Vertebra remote AUROC | Vertebra local FPR | Vertebra remote FPR |
|---|---|---|---|---|---|---|---|---|
| s0 | 0.811 | 0.725 | 0.425 | 0.563 | 0.560 | 0.641 | 0.484 | 0.376 |
| s1 | 0.787 | 0.706 | 0.497 | 0.591 | 0.535 | 0.629 | 0.545 | 0.428 |
| s2 | 0.756 | 0.703 | 0.455 | 0.505 | 0.486 | 0.648 | 0.616 | 0.394 |
| s3 | 0.679 | 0.710 | 0.501 | 0.421 | 0.437 | 0.678 | 0.683 | 0.339 |
| s4 | 0.677 | 0.768 | 0.523 | 0.343 | 0.565 | 0.766 | 0.575 | 0.244 |
| s5 | 0.719 | 0.812 | 0.539 | 0.353 | 0.676 | 0.842 | 0.529 | 0.183 |
| s6 | 0.839 | 0.923 | 0.586 | 0.279 | 0.882 | 0.916 | 0.395 | 0.155 |
| s7 | 0.788 | 0.966 | 0.749 | 0.205 | 0.688 | 0.816 | 0.420 | 0.169 |

### T5. Local / Remote Background — EARLY-E0 跨域 Probe，n=621

| Stage | Thorax local AUROC | Thorax remote AUROC | Thorax local FPR | Thorax remote FPR | Vertebra local AUROC | Vertebra remote AUROC | Vertebra local FPR | Vertebra remote FPR |
|---|---|---|---|---|---|---|---|---|
| s0 | 0.793 | 0.701 | 0.461 | 0.583 | 0.458 | 0.531 | 0.552 | 0.441 |
| s1 | 0.737 | 0.685 | 0.459 | 0.538 | 0.481 | 0.584 | 0.570 | 0.436 |
| s2 | 0.757 | 0.692 | 0.549 | 0.567 | 0.482 | 0.624 | 0.683 | 0.510 |
| s3 | 0.738 | 0.727 | 0.408 | 0.393 | 0.450 | 0.686 | 0.717 | 0.362 |
| s4 | 0.648 | 0.750 | 0.540 | 0.339 | 0.476 | 0.712 | 0.660 | 0.255 |
| s5 | 0.709 | 0.815 | 0.563 | 0.320 | 0.670 | 0.826 | 0.582 | 0.199 |
| s6 | 0.772 | 0.918 | 0.663 | 0.293 | 0.833 | 0.930 | 0.649 | 0.211 |
| s7 | 0.769 | 0.975 | 0.799 | 0.164 | 0.732 | 0.953 | 0.735 | 0.168 |

### T6. MID-HET 跨域 Probe − EARLY-E0 跨域 Probe（配对 OOF，n=621；Δ = MID-HET − E0，正值表示 MID-HET 更高）

| Metric | s0 | s1 | s2 | s3 | s4 | s5 | s6 | s7 |
|---|---|---|---|---|---|---|---|---|
| thorax_auroc | +0.020 [+0.017,+0.023] q=<0.001 | +0.035 [+0.029,+0.042] q=<0.001 | +0.002 [-0.002,+0.006] q=0.412 | -0.047 [-0.052,-0.042] q=<0.001 | +0.016 [+0.009,+0.023] q=<0.001 | +0.017 [+0.009,+0.026] q=<0.001 | +0.039 [+0.032,+0.046] q=<0.001 | +0.006 [+0.001,+0.012] q=0.021 |
| thorax_auprc | +0.010 [+0.006,+0.013] q=<0.001 | +0.023 [+0.016,+0.029] q=<0.001 | -0.029 [-0.034,-0.025] q=<0.001 | -0.072 [-0.078,-0.067] q=<0.001 | -0.022 [-0.029,-0.015] q=<0.001 | -0.024 [-0.032,-0.015] q=<0.001 | +0.022 [+0.015,+0.029] q=<0.001 | +0.005 [-0.000,+0.011] q=0.087 |
| thorax_remote_auroc | +0.024 [+0.020,+0.028] q=<0.001 | +0.021 [+0.016,+0.027] q=<0.001 | +0.011 [+0.005,+0.016] q=<0.001 | -0.017 [-0.023,-0.011] q=<0.001 | +0.018 [+0.012,+0.024] q=<0.001 | -0.004 [-0.011,+0.004] q=0.371 | +0.005 [-0.002,+0.011] q=0.170 | -0.009 [-0.013,-0.005] q=<0.001 |
| thorax_local_auroc | +0.018 [+0.015,+0.021] q=<0.001 | +0.050 [+0.043,+0.057] q=<0.001 | -0.001 [-0.006,+0.004] q=0.708 | -0.059 [-0.066,-0.053] q=<0.001 | +0.029 [+0.022,+0.036] q=<0.001 | +0.010 [+0.002,+0.018] q=0.016 | +0.066 [+0.060,+0.072] q=<0.001 | +0.019 [+0.012,+0.026] q=<0.001 |
| vertebra_auroc | +0.101 [+0.091,+0.111] q=<0.001 | +0.041 [+0.033,+0.048] q=<0.001 | +0.021 [+0.013,+0.029] q=<0.001 | -0.010 [-0.017,-0.002] q=0.012 | +0.056 [+0.048,+0.064] q=<0.001 | +0.013 [+0.003,+0.023] q=0.015 | -0.005 [-0.014,+0.004] q=0.311 | -0.129 [-0.144,-0.113] q=<0.001 |
| vertebra_auprc | +0.061 [+0.054,+0.068] q=<0.001 | +0.025 [+0.020,+0.031] q=<0.001 | +0.013 [+0.007,+0.019] q=<0.001 | -0.019 [-0.025,-0.013] q=<0.001 | +0.039 [+0.032,+0.045] q=<0.001 | -0.010 [-0.019,-0.002] q=0.020 | -0.013 [-0.020,-0.005] q=<0.001 | -0.103 [-0.115,-0.092] q=<0.001 |
| vertebra_remote_auroc | +0.110 [+0.100,+0.122] q=<0.001 | +0.045 [+0.037,+0.052] q=<0.001 | +0.024 [+0.016,+0.032] q=<0.001 | -0.008 [-0.016,-0.001] q=0.030 | +0.054 [+0.046,+0.063] q=<0.001 | +0.017 [+0.007,+0.027] q=0.002 | -0.014 [-0.023,-0.005] q=0.002 | -0.137 [-0.153,-0.121] q=<0.001 |
| vertebra_local_auroc | +0.102 [+0.088,+0.116] q=<0.001 | +0.054 [+0.043,+0.064] q=<0.001 | +0.004 [-0.010,+0.017] q=0.591 | -0.013 [-0.023,-0.003] q=0.019 | +0.089 [+0.075,+0.103] q=<0.001 | +0.006 [-0.013,+0.025] q=0.591 | +0.050 [+0.033,+0.066] q=<0.001 | -0.044 [-0.066,-0.021] q=<0.001 |

### T7. MID-HET 跨域 Probe − EARLY-HET 跨域 Probe（配对 OOF，n=621；Δ = MID-HET − HET，正值表示 MID-HET 更高）

| Metric | s0 | s1 | s2 | s3 | s4 | s5 | s6 | s7 |
|---|---|---|---|---|---|---|---|---|
| thorax_auroc | +0.019 [+0.016,+0.022] q=<0.001 | +0.036 [+0.030,+0.042] q=<0.001 | +0.021 [+0.017,+0.025] q=<0.001 | +0.017 [+0.012,+0.022] q=<0.001 | -0.005 [-0.011,+0.001] q=0.085 | -0.044 [-0.050,-0.037] q=<0.001 | -0.027 [-0.033,-0.021] q=<0.001 | +0.019 [+0.014,+0.025] q=<0.001 |
| thorax_auprc | +0.006 [+0.003,+0.010] q=<0.001 | +0.020 [+0.014,+0.026] q=<0.001 | +0.004 [-0.001,+0.009] q=0.093 | -0.008 [-0.014,-0.003] q=0.002 | -0.027 [-0.033,-0.022] q=<0.001 | -0.081 [-0.088,-0.074] q=<0.001 | -0.043 [-0.050,-0.037] q=<0.001 | +0.005 [-0.001,+0.010] q=0.094 |
| thorax_remote_auroc | +0.025 [+0.021,+0.028] q=<0.001 | +0.032 [+0.025,+0.038] q=<0.001 | +0.020 [+0.016,+0.024] q=<0.001 | +0.018 [+0.013,+0.022] q=<0.001 | +0.004 [-0.001,+0.009] q=0.156 | -0.038 [-0.044,-0.031] q=<0.001 | -0.027 [-0.033,-0.021] q=<0.001 | +0.016 [+0.012,+0.021] q=<0.001 |
| thorax_local_auroc | +0.020 [+0.017,+0.023] q=<0.001 | +0.049 [+0.042,+0.055] q=<0.001 | +0.021 [+0.016,+0.026] q=<0.001 | +0.021 [+0.015,+0.027] q=<0.001 | -0.000 [-0.007,+0.007] q=0.966 | -0.040 [-0.046,-0.033] q=<0.001 | +0.004 [-0.002,+0.009] q=0.254 | +0.014 [+0.007,+0.021] q=<0.001 |
| vertebra_auroc | +0.067 [+0.059,+0.076] q=<0.001 | -0.006 [-0.014,+0.002] q=0.125 | +0.021 [+0.016,+0.027] q=<0.001 | +0.020 [+0.014,+0.026] q=<0.001 | -0.010 [-0.016,-0.003] q=0.009 | -0.037 [-0.045,-0.029] q=<0.001 | -0.015 [-0.024,-0.006] q=0.001 | -0.124 [-0.140,-0.107] q=<0.001 |
| vertebra_auprc | +0.044 [+0.039,+0.050] q=<0.001 | -0.004 [-0.010,+0.002] q=0.202 | +0.014 [+0.010,+0.019] q=<0.001 | +0.014 [+0.009,+0.019] q=<0.001 | -0.013 [-0.019,-0.007] q=<0.001 | -0.049 [-0.056,-0.041] q=<0.001 | -0.029 [-0.036,-0.021] q=<0.001 | -0.099 [-0.112,-0.087] q=<0.001 |
| vertebra_remote_auroc | +0.073 [+0.065,+0.082] q=<0.001 | -0.005 [-0.013,+0.003] q=0.214 | +0.026 [+0.020,+0.032] q=<0.001 | +0.022 [+0.016,+0.029] q=<0.001 | -0.011 [-0.018,-0.003] q=0.005 | -0.032 [-0.040,-0.024] q=<0.001 | -0.022 [-0.031,-0.012] q=<0.001 | -0.127 [-0.145,-0.110] q=<0.001 |
| vertebra_local_auroc | +0.071 [+0.061,+0.082] q=<0.001 | -0.013 [-0.024,-0.002] q=0.025 | +0.035 [+0.027,+0.042] q=<0.001 | +0.025 [+0.018,+0.033] q=<0.001 | -0.006 [-0.019,+0.007] q=0.431 | -0.073 [-0.090,-0.056] q=<0.001 | +0.004 [-0.011,+0.019] q=0.603 | -0.044 [-0.067,-0.022] q=<0.001 |

### T8. 跨域 Probe vs 目标域 Probe 参考（同一 Encoder，配对 OOF，n=621）

| Comparison | Metric | s0 | s6 | s7 |
|---|---|---|---|---|
| mid_cross_vs_mid_target | thorax_auroc | -0.024 [-0.027,-0.022] q=<0.001 | -0.105 [-0.111,-0.100] q=<0.001 | -0.057 [-0.061,-0.053] q=<0.001 |
| mid_cross_vs_mid_target | vertebra_auroc | -0.091 [-0.099,-0.083] q=<0.001 | -0.068 [-0.076,-0.060] q=<0.001 | -0.167 [-0.182,-0.152] q=<0.001 |
| mid_cross_vs_e0_target | thorax_auroc | -0.027 [-0.030,-0.025] q=<0.001 | -0.122 [-0.128,-0.117] q=<0.001 | -0.067 [-0.072,-0.063] q=<0.001 |
| mid_cross_vs_e0_target | vertebra_auroc | -0.094 [-0.101,-0.086] q=<0.001 | -0.074 [-0.082,-0.066] q=<0.001 | -0.179 [-0.194,-0.164] q=<0.001 |
| mid_cross_vs_het_target | thorax_auroc | -0.030 [-0.033,-0.028] q=<0.001 | -0.125 [-0.131,-0.119] q=<0.001 | -0.071 [-0.076,-0.066] q=<0.001 |
| mid_cross_vs_het_target | vertebra_auroc | -0.093 [-0.101,-0.085] q=<0.001 | -0.075 [-0.083,-0.066] q=<0.001 | -0.181 [-0.196,-0.166] q=<0.001 |

### T9. 目标域 Probe 参考：MID-HET vs E0/HET（早孕训练 Probe，配对 OOF，n=621）

| Comparison | Metric | s0 | s6 | s7 |
|---|---|---|---|---|
| mid_target_vs_e0_target | thorax_auroc | -0.003 [-0.005,-0.001] q=0.009 | -0.017 [-0.019,-0.015] q=<0.001 | -0.011 [-0.012,-0.009] q=<0.001 |
| mid_target_vs_e0_target | vertebra_auroc | -0.003 [-0.006,+0.000] q=0.055 | -0.006 [-0.008,-0.003] q=<0.001 | -0.013 [-0.016,-0.010] q=<0.001 |
| mid_target_vs_het_target | thorax_auroc | -0.006 [-0.008,-0.004] q=<0.001 | -0.019 [-0.021,-0.017] q=<0.001 | -0.014 [-0.016,-0.013] q=<0.001 |
| mid_target_vs_het_target | vertebra_auroc | -0.002 [-0.005,+0.001] q=0.158 | -0.007 [-0.009,-0.005] q=<0.001 | -0.015 [-0.018,-0.012] q=<0.001 |

### T10. 中孕源域 Probe 留出（mid_val，n=178；MID-HET Encoder 已见全部 890 例）

| Stage | MID-HET Thorax | EARLY-E0 Thorax | EARLY-HET Thorax | MID-HET Vertebra | EARLY-E0 Vertebra | EARLY-HET Vertebra |
|---|---|---|---|---|---|---|
| s0 | 0.656 | 0.660 | 0.658 | 0.667 | 0.674 | 0.670 |
| s1 | 0.662 | 0.674 | 0.666 | 0.675 | 0.696 | 0.687 |
| s2 | 0.686 | 0.703 | 0.696 | 0.746 | 0.761 | 0.750 |
| s3 | 0.734 | 0.751 | 0.747 | 0.838 | 0.844 | 0.840 |
| s4 | 0.842 | 0.833 | 0.841 | 0.951 | 0.940 | 0.954 |
| s5 | 0.925 | 0.906 | 0.909 | 0.990 | 0.985 | 0.988 |
| s6 | 0.938 | 0.928 | 0.920 | 0.994 | 0.989 | 0.989 |
| s7 | 0.873 | 0.863 | 0.861 | 0.976 | 0.960 | 0.962 |

### T11. Heart context 与多分类（早孕 OOF，n=621）

| Encoder / Probe | Stage | Heart AUROC | Balanced Acc | Macro F1 | Thorax Recall | Thorax FPR (BG) | Vertebra Recall | Vertebra FPR (BG) |
|---|---|---|---|---|---|---|---|---|
| mid_het / cross | s0 | 0.096 | 0.267 | 0.190 | 0.908 | 0.534 | 0.531 | 0.390 |
| mid_het / cross | s5 | 0.297 | 0.404 | 0.352 | 0.832 | 0.532 | 0.728 | 0.204 |
| mid_het / cross | s6 | 0.520 | 0.462 | 0.414 | 0.934 | 0.504 | 0.854 | 0.152 |
| mid_het / cross | s7 | 0.787 | 0.428 | 0.393 | 0.951 | 0.506 | 0.638 | 0.188 |
| mid_het / target | s0 | 0.978 | 0.596 | 0.590 | 0.859 | 0.419 | 0.873 | 0.511 |
| mid_het / target | s5 | 0.989 | 0.777 | 0.772 | 0.855 | 0.164 | 0.926 | 0.059 |
| mid_het / target | s6 | 0.994 | 0.797 | 0.790 | 0.892 | 0.101 | 0.940 | 0.030 |
| mid_het / target | s7 | 0.989 | 0.692 | 0.671 | 0.868 | 0.130 | 0.897 | 0.054 |
| early_e0 / cross | s0 | 0.420 | 0.338 | 0.269 | 0.900 | 0.562 | 0.457 | 0.445 |
| early_e0 / cross | s5 | 0.267 | 0.421 | 0.380 | 0.794 | 0.574 | 0.732 | 0.217 |
| early_e0 / cross | s6 | 0.410 | 0.470 | 0.434 | 0.911 | 0.600 | 0.906 | 0.228 |
| early_e0 / cross | s7 | 0.751 | 0.489 | 0.469 | 0.960 | 0.538 | 0.928 | 0.226 |
| early_e0 / target | s0 | 0.996 | 0.621 | 0.619 | 0.872 | 0.433 | 0.880 | 0.518 |
| early_e0 / target | s5 | 1.000 | 0.873 | 0.871 | 0.887 | 0.097 | 0.944 | 0.034 |
| early_e0 / target | s6 | 1.000 | 0.863 | 0.859 | 0.919 | 0.076 | 0.968 | 0.015 |
| early_e0 / target | s7 | 0.995 | 0.768 | 0.755 | 0.887 | 0.120 | 0.942 | 0.033 |
| early_het / cross | s0 | 0.391 | 0.318 | 0.248 | 0.908 | 0.596 | 0.504 | 0.431 |
| early_het / cross | s5 | 0.306 | 0.442 | 0.410 | 0.837 | 0.546 | 0.804 | 0.193 |
| early_het / cross | s6 | 0.471 | 0.502 | 0.475 | 0.919 | 0.478 | 0.905 | 0.171 |
| early_het / cross | s7 | 0.769 | 0.480 | 0.457 | 0.943 | 0.551 | 0.913 | 0.231 |
| early_het / target | s0 | 0.997 | 0.622 | 0.620 | 0.869 | 0.423 | 0.876 | 0.504 |
| early_het / target | s5 | 1.000 | 0.873 | 0.870 | 0.882 | 0.094 | 0.949 | 0.030 |
| early_het / target | s6 | 1.000 | 0.865 | 0.861 | 0.919 | 0.068 | 0.969 | 0.011 |
| early_het / target | s7 | 0.995 | 0.768 | 0.755 | 0.901 | 0.125 | 0.952 | 0.033 |


### T12. 主检验家族 BH 校正摘要（32 个检验：4 指标 × 8 Stage）

| 配对比较 | q<0.05 的检验数 | 其中方向为正 | 其中方向为负 |
|---|---:|---:|---:|
| MID-HET cross − EARLY-E0 cross | 27/32 | 18 | 9 |
| MID-HET cross − EARLY-HET cross | 27/32 | 15 | 12 |
| MID-HET cross − MID-HET target | 31/32 | 0 | 31 |
| MID-HET cross − EARLY-E0 target | 32/32 | 0 | 32 |
| MID-HET cross − EARLY-HET target | 32/32 | 0 | 32 |
| MID-HET target − EARLY-E0 target | 31/32 | 0 | 31 |
| MID-HET target − EARLY-HET target | 31/32 | 0 | 31 |
| EARLY-E0 cross − EARLY-HET cross | 23/32 | 10 | 13 |

### T13. 分折方向一致性（5 折逐折差异符号）

| 比较 | 指标 | Stage | 改善/恶化折数 | 逐折 Δ |
|---|---|---|---:|---|
| MID-HET cross − E0 cross | thorax_auroc | s0 | 5/0 | +0.015, +0.010, +0.029, +0.002, +0.046 |
| MID-HET cross − E0 cross | thorax_auroc | s1 | 4/1 | +0.016, +0.012, +0.006, -0.001, +0.144 |
| MID-HET cross − E0 cross | thorax_auroc | s6 | 5/0 | +0.043, +0.030, +0.035, +0.005, +0.083 |
| MID-HET cross − E0 cross | thorax_auroc | s7 | 2/3 | -0.019, -0.017, +0.034, -0.003, +0.037 |
| MID-HET cross − E0 cross | vertebra_auroc | s0 | 5/0 | +0.075, +0.056, +0.080, +0.083, +0.211 |
| MID-HET cross − E0 cross | vertebra_auroc | s6 | 1/4 | +0.024, -0.007, -0.020, -0.018, -0.003 |
| MID-HET cross − E0 cross | vertebra_auroc | s7 | 0/5 | -0.156, -0.133, -0.090, -0.131, -0.132 |
| MID-HET cross − HET cross | thorax_auroc | s0 | 5/0 | +0.011, +0.025, +0.011, +0.017, +0.031 |
| MID-HET cross − HET cross | thorax_auroc | s1 | 5/0 | +0.012, +0.015, +0.003, +0.036, +0.115 |
| MID-HET cross − HET cross | thorax_auroc | s6 | 0/5 | -0.029, -0.031, -0.034, -0.024, -0.018 |
| MID-HET cross − HET cross | thorax_auroc | s7 | 5/0 | +0.035, +0.002, +0.031, +0.018, +0.009 |
| MID-HET cross − HET cross | vertebra_auroc | s0 | 4/1 | +0.145, +0.034, +0.076, -0.011, +0.093 |
| MID-HET cross − HET cross | vertebra_auroc | s6 | 2/3 | +0.010, -0.050, -0.012, -0.047, +0.022 |
| MID-HET cross − HET cross | vertebra_auroc | s7 | 0/5 | -0.120, -0.153, -0.109, -0.152, -0.084 |
| MID-HET target − E0 target | thorax_auroc | s6 | 0/5 | -0.018, -0.018, -0.015, -0.018, -0.016 |
| MID-HET target − HET target | thorax_auroc | s6 | 0/5 | -0.021, -0.021, -0.016, -0.021, -0.018 |
| MID-HET target − E0 target | vertebra_auroc | s6 | 0/5 | -0.006, -0.006, -0.005, -0.006, -0.006 |
| MID-HET target − HET target | vertebra_auroc | s6 | 0/5 | -0.007, -0.006, -0.005, -0.011, -0.005 |
| MID-HET cross − MID-HET target | thorax_auroc | s6 | 0/5 | -0.088, -0.109, -0.110, -0.116, -0.105 |
| MID-HET cross − MID-HET target | vertebra_auroc | s6 | 0/5 | -0.063, -0.077, -0.057, -0.080, -0.062 |

### T14. Fold 0 Pilot 与五折结果一致性

Pilot（`--mode pilot`，仅 Fold 0）在 375 s 内完成；其 Fold 0 数值与完整五折运行中 Fold 0 的结果完全一致（例如 Thorax s6 cross AUROC：MID-HET 0.87288、E0 0.83021、HET 0.90140，差值为 0.00000）。完整五折（含缓存复用）耗时 2331 s，全程 CPU，未占用 GPU。


---

## 8. 对九个科学问题的回答

### 8.1 MID-HET 哪些 Stage 对早孕 Thorax 有迁移价值？

- 跨域可读性最强的 Stage 是 s6/s7（Thorax AUROC 0.857/0.889）。
- 相对于 E0/HET 跨域 Probe，MID-HET 的优势集中在 s0/s1（+0.020~+0.036）和 s6 相对 E0（+0.039）；s6 相对 EARLY-HET 为 **-0.027**（5/5 折为负），s7 相对 E0/HET 优势仅 +0.006/+0.019（部分折方向不一致）。
- 结论：MID-HET 没有提供语义 Stage 上的稳定增量；浅层 s0/s1 的增量存在但绝对判别力低。

### 8.2 MID-HET 哪些 Stage 对早孕 Vertebra 有迁移价值？

- 跨域可读性最强的是 s6（0.923）。
- 相对 E0/HET，s0/s1 有显著优势（s0 +0.101/+0.067；s4 仅相对 E0 为 +0.056，相对 HET 为 -0.010），但 s0/s1 绝对 AUROC 仅 0.62-0.63；s6 相对 E0/HET 无优势或更差（-0.005/-0.015），s7 严重更差（-0.129/-0.124，5/5 折为负）。
- 结论：Vertebra 同样没有在语义深层形成可用的中孕增量；浅层信号不足。

### 8.3 MID-HET 相比 EARLY-E0 是否具有更好的跨域 Probe 表现？

- 仅在浅层和部分指标上更好：s0 Thorax +0.020、s1 +0.035、s6 +0.039；s0 Vertebra +0.101、s1 +0.041、s4 +0.056。
- 但在 s3（Thorax -0.047）、s6 Vertebra（-0.005，NS）、s7 Vertebra（-0.129）明显更差。
- 结论：优势局限在低层特征，且伴随高层退化，不能视为整体更好的跨域表征。

### 8.4 相比 EARLY-HET 是否仍有额外价值？

- 在 s0/s1 有显著但绝对值低的优势；s6 Thorax **更差**（-0.027，5/5 折负），s6 Vertebra 更差（-0.015），s7 Vertebra 大幅更差（-0.124，5/5 折负）。
- 结论：在已经完成早孕微调的 EARLY-HET 之上，MID-HET 没有额外价值；只有 s0/s1 的弱增量。

### 8.5 胸腔附近背景与远端背景哪个更容易混淆？

- 在语义深层（s4-s7），所有 Encoder 均是 **Local background 更容易被误判为前景**：s6 MID-HET Thorax local AUROC 0.839 vs remote 0.923（FPR 0.586 vs 0.279）；s7 local 0.788 vs remote 0.966（FPR 0.749 vs 0.205）。Vertebra 在所有 Stage 均为 remote 高于 local。
- 浅层 s0-s2 存在例外：Thorax 的 local AUROC 反而略高于 remote（例如 MID-HET s0 0.811 vs 0.725），但绝对水平低（0.70-0.81），且 s4 之后一致转为 remote 更易区分。
- 总体而言，深层远端背景已被较好排除；困难集中在结构边界附近。

### 8.6 中孕特征是否真正提升远端背景排除能力？

- 没有一致提升。s6 Thorax remote vs E0 +0.005（q=0.170），s7 -0.009（q<0.001）；vs HET s6 -0.027（q<0.001）、s7 +0.016（q<0.001）。
- 远端背景排除能力在 E0/HET 中已接近饱和（0.92-0.98），中孕特征未带来可复现增益。

### 8.7 Thorax 与 Vertebra 是否需要不同的 Stage？

- 是。Thorax 跨域峰值在 s6/s7；Vertebra 跨域峰值在 s6，且 s7 急剧下降（0.809 vs s6 0.923）。
- 目标域参考同样显示 Thorax 在 s6 达峰（0.962）、Vertebra 在 s6 达峰（0.991）且 s7 下降。
- 若未来做结构特定特征，不能假设两类结构共享同一最优 Stage。

### 8.8 两种结构联合是否可能出现特征冲突？

- 本审计只做独立二分类，未直接训练联合 Probe；但已有证据显示两类结构的最优 Stage 与跨域衰减模式不同（Vertebra 在 s7 严重衰减，Thorax 在 s7 反而较高），说明简单把同一 Stage 特征同时用于两类结构存在冲突风险。
- 多分类探索中，跨域 Balanced Accuracy 仅 0.46-0.50，进一步提示联合语义在跨域时不稳定。

### 8.9 分割 Encoder 的中孕知识能否支持 Reference 轴的新架构？

- 基于本轮证据：**不能支持以纯 Encoder 特征迁移为核心的新架构**。
- 需要区分：特征可分性（有）、跨孕周迁移能力（弱且不优于早孕 HET）、实际分割性能（本审计未评价）、Reference MAE（本审计未评价，且历史显示与 Dice 不呈稳定对应）。
- Linear Probe 的跨域 AUROC 改善不等于 Reference MAE 改善；本报告不宣称任何临床测量改善。

---

## 9. 最终决策

### 9.1 决策：NO-GO

依据预先冻结的判据：

- GO 要求：MID-HET 跨域 Probe 在特定结构/Stage 上相对目标域基线有**稳定优势**，且病例级统计支持。
- 本轮结果：相对 E0/HET 跨域 Probe 的稳定优势主要集中在 s0/s1（绝对 AUROC 0.62-0.74），在语义深层 s6/s7 相对 EARLY-HET 无优势或显著更差；相对目标域参考差距 0.07-0.17 AUROC；远端背景排除无一致改善。
- 因此属于“跨域判别能力明显不足”，判定 **NO-GO**。

### 9.2 是否进入 CART-Ref

**不建议按本轮证据进入完整 CART-Ref 开发。** 若未来重启，仅可考虑把 s0/s1 的弱增量作为探索性假设，但必须先获得独立、未见过中孕全量数据的 Encoder 验证，且需要先证明特征增益能转化为 Reference MAE 改善，而不是仅停留在线性可分性。

### 9.3 值得保留的正面发现（不改变 NO-GO 结论）

- 中孕 MID-HET Encoder 的冻结特征确实携带可跨孕周线性读取的胸腔/胸椎信号（s6 Thorax 0.857、s6 Vertebra 0.923）。
- s0/s1 的跨域增量在多数比较中 4/5–5/5 折方向一致（s1 Vertebra vs HET 为 2/5），说明低层纹理/边缘统计在中孕预训练中有一定跨域共性。
- 但这些信号不足以支撑 Reference 组件或新架构。


---

## 10. 局限性

1. **MID-HET Encoder 已见全部 890 例中孕病例**：中孕 Source Probe 的 `mid_val` 只是 Probe 级留出，不是 Encoder 级独立泛化验证；这使中孕内部指标可能偏乐观，但不影响跨域 Probe 与早孕目标域参考的对比（二者使用同一早孕评价集）。
2. **早孕五折 checkpoint 为 fold-specific**：每例早孕病例由对应折外 checkpoint 提取特征；Probe 在对应折训练集上拟合，符合 OOF 规则。未使用外部 Multicenter/Prospective 数据，避免调参泄漏，但也未评估跨中心泛化。
3. **平衡采样**：每病例每 Group 最多 64 个像素，AUPRC 为平衡样本 AUPRC，不能直接外推到自然像素 prevalence。
4. **Local/Remote 定义基于图像对角线比例**（5%/20%），未按解剖距离或器官尺度校准；中孕图像胸腔较大，仅 68/178 例有远端背景，功效有限。
5. **仅线性 Probe**：结论限定于“冻结特征是否线性可读”；不排除非线性读出或特定层组合存在信号，但本轮预定义禁止复杂 Probe。
6. **未评价分割性能与 Reference MAE**：本审计只回答特征可迁移性，不能直接推断临床测量改善。
7. **Vertebra local 缺失 25 例**：这些病例在 5% 对角线内无局部背景像素，已显式报告 N=596，未静默补值。

---

## 11. 复现信息

### 11.1 运行命令

```bash
cd /data5/xjx/zaoyun/data/project1
# Pilot（Fold 0）
python3 scripts/74_ref_p0_feature_transfer_audit.py --mode pilot --out-dir local/ref_p0 --workers 16 --threads 4
# 完整五折 OOF（复用 Pilot 缓存）
python3 scripts/74_ref_p0_feature_transfer_audit.py --mode full --out-dir local/ref_p0 --workers 16 --threads 4
```

- 全程设置 `CUDA_VISIBLE_DEVICES=""`，纯 CPU；未占用 GPU，未影响 SEL-L。
- 输出：`local/ref_p0/summary_pilot.json`、`local/ref_p0/summary_full.json`（均在 gitignored 目录，不进入 Git）。
- 特征缓存 `local/ref_p0/cache/*.npz` 约 25 GB，任务结束后已删除；重跑会重新提取。
- 关键配置：`n_per_group=64`、`n_train_per_group=32`、`local_frac=0.05`、`remote_frac=0.20`、`bootstrap_n=10000`、`bootstrap_seed=42`、`feature_dim=2528`。

### 11.2 Checkpoint SHA256 汇总

- MID-HET：`6ef6e64089a8575a05625623a685c021709730b349e898e1d04a6e8ea01edeb6`
- EARLY-E0 fold0–4：`785d345a55c0b716fc3b5d31f8ad392f45d2bcdd507884580b297e7b039092f5`、`6b0d23be6d97679968dad5dc83501e9fb75b6d1656c4690df0c938c8d4650fac`、`ab3320e140e111f8ae82ff8acc4efe4ca5878d794a57a3706bd93d363908571b`、`a7fb2cdd58412c0b998b45758d1dd71eef7c893938132ee3c7fec4fc2a18e021`、`28c42b13f4fabad6ce9dd203b582d391db5628f995527a63a69a987e4a83c781`
- EARLY-HET fold0–4：`dfca8dcc9d72a51eac2373641bdb89e0ff95498c8eddfb317d0475fffddcb36f`、`eb6f997b361df7f2aa0e8e56cb086f57abc92facf69ae81e64e1252aa7a5deaa`、`c798de1506f46ccea737dbd0a80fdf9b5cd8055ec7a3c5e1ff56b2be8f56d920`、`fd8b4b4c716cecd6259ec4f83849578cba0f0768e0e2e33172d2bb85af086c6d`、`60fa4d314745d63e50fd32a7eb089b28dcd074f8bc672adf9d29b95c52ac8e7d`

### 11.3 数据与代码依赖

- 标签语义：`docs/project/06_LABEL_SEMANTICS.md`、`scripts/mid_label_id_codec.py`
- 早孕预处理与折：`local/nnunet_preprocessed/Dataset501_EarlyRetroCardiac/`、`local/phase0/fold_v2.csv`
- 中孕预处理与 manifest：`local/mid_pretraining/preprocessed/Dataset507_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890/`、`local/mid_pregnancy_preparation/e1_merged_890_case_manifest.csv`
- 脚本：`scripts/74_ref_p0_feature_transfer_audit.py`

---

## 12. 结论摘要（供后续决策）

1. 中孕完整胸腔（原始 ID6+ID8）与胸椎（ID5）的冻结 Encoder 表征**含有**可跨孕周线性读取的信号，但该信号在语义深层**不优于**早孕 HET-Merged Encoder，且与目标域参考仍有显著差距。
2. 远端背景不是主要混淆源；局部背景更难区分，中孕特征未改善远端排除。
3. 心脏上下文跨孕周迁移失败。
4. **最终决策：NO-GO**；不建议按本轮证据进入 CART-Ref。
5. 本轮未训练、未推理、未修改任何模型/GT/Fold/Manifest，仅新增脚本与本报告。
