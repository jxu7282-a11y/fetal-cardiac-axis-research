# SEL-L Reference Axis 专项创新探索主报告 v1

- **日期：** 2026-12-29
- **范围：** Retrospective 621 only；未访问 Multicenter 442 或 Prospective 411。
- **当前状态：** 历史审计、候选筛选、CPU 几何/坐标预检、代码与 CPU 测试完成；**GPU 训练 NOT STARTED**。
- **当前阻塞：** 现有记录只能确认原有四张卡为 GPU 0/5/6/7，无法把“新增授权的第五张 H20”唯一映射到 UUID；按任务约束，未启动任何 GPU 训练。
- **本轮定位：** 在已完成的五折 SEL-L 基础上，寻找真正改善 Reference Axis 且保护 Card/Full Angle 的新方法；不重训、不修改、不覆盖 SEL-L。

## 1. 阶段结论

1. **历史去重已完成。** 已核对 SEL-L 五折结果、Reference 历史审计、M3、REF-P0、REF-CARE、M1/M1.1、JT-C、Ridge、R1–R4、G1 及 ID6 系列失败路线。以下方向不得换名重做：普通 GAP/4×4 空间池化双轴回归、普通 Side Head/Loss、ID6 Boundary/Residual Head、全图困难负样本/原型、普通 Ridge 残差、纯中孕 Encoder 特征迁移、简单质心/肋骨替换、面积门控、M3 直接部署、REF-CARE 原配置。
2. **本轮只保留一个正式候选：ACRAN（GO_FOR_PILOT）。** ACRAN 从 SEL-L decoder stage 3–5 特征和预测 ID1/ID6 点集出发，学习解剖点对应关系，再对对应位移方向做双角度投票。它既不是全图回归头，也不是普通角度残差头。
3. **L-MARG（学习多锚点 Reference 几何）保留为条件储备，不占第二个 GPU 槽位。** CPU 预检显示固定 hull-centroid 在 Reference 与 Full Angle 上都优于 B0，但它本质上是简单几何替换，且学习版与历史 R1/R2/R3、M3 ID1 重选存在机制重叠；在完成独立 CPU 可学习性验证前不启动训练。
4. **AHEN 未选入 GPU 实验。** 它与 ACRAN 同属方向证据/投票家族，同时训练两个相似机制不符合“互补实验”要求。
5. **COMPONENT_MIL 判定 NO-GO。** 自然训练折缺少大背景劫持负例，REF-CARE 合成 hard-hijack 抽样 `0/8`，不允许通过放宽约束或硬造数据强行训练。
6. **本轮未产生任何正式训练 checkpoint、训练 PID 或 OOF 结果。** 已完成 5 折各 1 例 CPU 特征 smoke、5 折 dry-run、单元测试与 621 例几何审计。

## 2. Git、工作区与 GPU 状态

### 2.1 Git

- 起始与审计时 `HEAD = origin/main = 76db875505e280f3cc8946f2c25536a0ffb1b09b`。
- 最新提交：`exp(sel-enc): complete SEL-L five-fold OOF evaluation`。
- 已执行 `git fetch origin main`；远端无新提交。
- 工作区存在其他任务未提交/未合并内容，包括 `docs/project/README_项目文档索引.md` 的未合并冲突，以及 `docs/project/03_EXPERIMENT_LOG.md`、`reports/experiment_archive_index_v1.md` 等已暂存修改。本轮未触碰、未暂存、未覆盖这些文件。
- `reports/experiment_archive_index_v1.md` 已有其他任务的已暂存改动；为避免把其他任务内容混入本轮提交，本轮**未修改**该索引，待其他任务提交后再补本轮条目。

### 2.2 GPU 与现有进程

2026-12-29 实时 `nvidia-smi` 检查：8 张 `NVIDIA H20-3e`，单卡 `143771 MiB`。

| GPU | UUID | 当前占用/利用率 | 本轮判断 |
|---:|---|---:|---|
| 0 | `GPU-e218fed1-6696-2014-07db-e5f15807647c` | 6858 MiB / 0% | 既有训练进程 PID 919994；不动 |
| 1 | `GPU-f4174f4f-a1b7-c88b-1eea-e8ec6688ecf3` | 331 MiB / 0% | 仅共享 PE worker PID 3725961；未确认是否为新增卡 |
| 2 | `GPU-f039d5f5-2b85-1055-5c5f-6683dca06d0d` | 333 MiB / 0% | 仅共享 PE worker PID 3725961；未确认是否为新增卡 |
| 3 | `GPU-60319272-1064-9771-9d89-b2a3e7232681` | 331 MiB / 0% | 仅共享 PE worker PID 3725961；未确认是否为新增卡 |
| 4 | `GPU-711e2a61-a407-7e23-3d36-a36bcfbd7fd2` | 337 MiB / 0% | 仅共享 PE worker PID 3725961；未确认是否为新增卡 |
| 5 | `GPU-7e06d3e5-053f-20cc-6a48-244f5b29c78d` | 6236 MiB / 0% | 既有训练进程 PID 3871002；不动 |
| 6 | `GPU-895a017d-5c3f-abf9-d43f-0bc49a484c44` | 6246 MiB / 0% | 既有训练进程 PID 920136；不动 |
| 7 | `GPU-a2edf374-bd80-aea4-c6fe-da8ec4ce38cf` | 6238 MiB / 50% | 既有训练进程 PID 920281；不动 |

- 现有训练 PID：`919994`、`3871002`、`920136`、`920281`（`/data1/ol/anaconda3/envs/xjx/bin/python3.10`）。
- 共享 PE worker：PID `3725961`（`/data1/hyl/software/miniforge3/envs/PE/bin/python`），分布 0–7 卡；禁止终止。
- `local/campaign_v1/run_manifest.json` 记录的原有四张卡为 `0,5,6,7`。GPU 1–4 当前空闲，但没有任何项目记录、环境变量或会话元数据能证明其中哪一张是用户新增授权的第五张 H20。
- 任务明确要求“通过 UUID 确认新增授权卡；不能明确识别时不启动训练”。因此本轮**不假设** GPU 1/2/3/4 中的任意一张为授权卡，不启动 GPU smoke 或训练。

## 3. 历史事实与禁止重做清单

### 3.1 已确认事实

- SEL-L 五折 OOF（历史正式口径）：Card MAE `2.4183°`（N=616），Reference MAE `2.5686°`（N=621），Full Angle MAE `2.9392°`（N=616）。历史 SEL-L vs E0-R 配对共同有效 N 为 615。
- SEL-L 相对 E0-R 的配对变化：Card `−0.1521°`（95% CI `[−0.3748, −0.0035]`）；Reference `−0.0008°`（`[−0.1475, +0.1467]`）；Full Angle `−0.1110°`（`[−0.2873, +0.0320]`）。SEL-L 是论文第一个正式深度学习模块，但不宣称已证明临床主方法。
- 预测 Mask 上的纯 B0（ID6 最大连通域质心 → ID1 最大连通域质心）：Reference MAE `2.5242°`，P95 `5.9421°`，Reference >10° 为 `5/621`，>20° 为 `1/621`。使用冻结 SEL-L Card 轴策略时，Full Angle MAE 为 `2.9392°`（N=616）。
- 正式历史 `D_ref` 是 `ref3` 口径，包含 2 个 `m3_changed=True` 病例，所以 `2.5686°` 与纯 B0 `2.5242°` 不可混用。本轮新 Reference 候选的主比较基线为**纯 B0**，同时保留历史正式 SEL-L 结果作背景对照。
- 历史 Card 轴策略为：Fold 0 使用 `B_card`，Fold 1–4 使用 `D_card`；本轮冻结该策略以精确保留历史 SEL-L Card 结果。这是审计发现的既有口径事实，不得静默改写。
- 人工监督来自 `local/phase0/fixed_gt_v1.csv` 的 `manual_ref_axis`。按 `02_GT_PROTOCOL.md`，它是 TAR 人工线经 Gold Mask 辅助语义分配后的固定人工方向，不是独立医生单轴 Reference 金标准；不得把 TAR 端点映射到分割图像，不得制作像素级人工 Reference 线标签。
- 质心偏移大小与 Reference 误差无稳定相关；方向误差几乎由质心相对偏移的垂直分量决定（三个队列 Spearman ρ≈0.983–0.989）。提高 ID1/ID6 Dice 不保证 Reference 改善。
- M3 仅在 HET-Merged + Multicenter 有正向信号；Prospective 出现 1 例新严重失败（Ref `1.34°→11.94°`，Full `2.63°→15.91°`），Retrospective 621 几乎无收益，不能直接部署。
- REF-CARE 为 NO-GO：497 例训练候选的自然大背景负例 `large_delete=0`；621 例中严格 A 与远端 ≥2% 背景分量均为 0；合成 hard-hijack 抽样 `0/8`，总抽样 `1/16`。

### 3.2 禁止换名重做

| 历史路线 | 关键证据 | 本轮处理 |
|---|---|---|
| M1 GAP 双轴回归 | Internal Ref 2.530 vs 2.575；External 2.747 vs 2.701；辅助头塌缩 | 禁止重做 |
| M1.1 4×4 空间池化双轴回归 | Internal Ref 2.603 vs 2.575；External 2.911 vs 2.701；弱于 Mask 几何 | 禁止重做；ACRAN 必须说明机制差异 |
| JT-C SoftCentroid | Fold 0 Ref 2.292→2.975 | 禁止重做 |
| JT-C ID1Heatmap | Fold 0 Ref 2.292→2.991；ID1 Dice 下降 | 禁止重做 |
| HET-ID1-CENTROID | ID1 Dice −0.0006；Ref B0 +0.087、M3 +0.064 | 禁止重做 |
| 普通 Side Head / Side Loss | 未形成可复现 Reference 收益 | 禁止重做 |
| ID6 Boundary Loss / Residual Head | 无 Reference/Full 改善 | 禁止重做 |
| ACM / HNFP / MSBNP | 远端 FP 未减少或 External 变差 | 禁止重做 |
| 普通 Ridge residual refinement | Ref 2.529 vs 2.575（ns）；Full 3.818 vs 3.639（显著恶化） | 禁止把普通残差头当创新 |
| REF-P0 纯中孕 Encoder 特征迁移 | 深层特征不优于早孕 HET；Heart context 跨域 AUROC 0.520 | 禁止重做 |
| R1/R2/R3 质心/肋骨替换 | GT 上即失败或配对更差；Full 均恶化 | 禁止重做 |
| R4 全前景质心 | GT 有信号，但 Pred Multi +0.975°（CI 不含 0） | 仅诊断，不部署 |
| G1 简单面积门控 | 触发集合与失败集合不相交 | 禁止重做 |
| M3 直接部署 | Multicenter 有效，Prospective 新增严重失败 | 仅作机制参考 |
| REF-CARE 原配置 | 自然大负例 0；hard-hijack 0/8 | NO-GO |

## 4. 候选池与准入

### 4.1 ACRAN（GO_FOR_PILOT）

**全称：** Anatomy-Correspondence Reference Axis Network。

**科学问题：** 在预测 Mask 已给出 ID1 与 ID6 的前提下，能否从 SEL-L 多尺度解码特征学习 ID1–ID6 的点级对应关系，使对应位移方向比简单质心连线更接近固定人工 Reference，同时不改变 Card？

**输入：**

- SEL-L decoder stage 3/4/5 特征，在 ID1/ID6 最大连通域上各确定性采样 64 个空间分层点；通道数 `256+128+64=448`。
- 每个点的 6 维几何特征（绝对位置、相对质心位置、距离变换、半径）。
- 每个结构的 10 维几何特征（质心、面积、bbox、长宽比、主轴双角度、平均 DT、solidity）。
- 所有点坐标采用等比归一化，避免非正方形图像上的方向角畸变。

**机制：**

1. 对 ID1 与 ID6 分别做 stage-wise LayerNorm + token 编码，并加入结构类型嵌入。
2. 2 层 masked self-attention + ID1↔ID6 双向 cross-attention，学习结构内与结构间上下文。
3. 由双向 correspondence attention 计算每个 ID1 点在 ID6 上的软对应分布，以及每个 ID6 点在 ID1 上的软对应分布。
4. 用软对应期望点计算逐点位移，转换为双角度向量 `[cos(2θ), sin(2θ)]`，再由逐点置信度加权聚合，得到最终 Reference 轴。
5. 当对应权重接近均匀时，该投票自然接近 B0 质心连线方向；模型学习的是“哪些点/哪些对应关系应被赋权”，而不是从零回归一个无几何先验的角度。

**监督：** 仅使用 `manual_ref_axis`，损失为 `1 − cos(2θ_pred − 2θ_target)`。Card 不参与训练，不修改 SEL-L。

**推理可部署性：** 仅需原始超声图像、冻结 SEL-L 前向产生的预测 Mask 与 decoder 特征、以及 ACRAN 自身输出；不使用医生输入、GT Mask、GT 几何或 `manual_ref_axis`。

**与 M1/M1.1/Ridge 的实质区别：**

- M1/M1.1 把整张特征图压成 1×1 或 4×4 网格后回归双轴，空间位置被固定池化；ACRAN 在预测解剖结构上显式建立 ID1–ID6 点对应，输出由逐点位移方向投票产生。
- JT-C/ID1-CENTROID 监督的是质心/热图位置；ACRAN 不要求像素级质心 GT，而是学习对应关系与方向证据。
- Ridge 直接学习角度残差；ACRAN 在几何空间学习对应权重、位移方向和双角度聚合，具有 B0 一致的归纳偏置。

**可证伪假设：** 在相同 621 例、相同 Fold、相同冻结 SEL-L 特征与相同评价代码下，ACRAN 应优于 SEL-L+B0 的 Reference MAE，且 Full Angle 不出现显著恶化；同时应优于参数规模匹配的全局池化基线。若 ACRAN 不能优于 B0 或不能优于全局池化基线，则“点级对应投票”机制不被支持。

**停止条件：**

- Pilot 在合理训练预算（60–100 epoch）内不能优于 B0，或明显弱于全局池化基线；
- Full Angle MAE 显著恶化；
- 有效输出率明显下降；
- 任一 Fold/UID/checkpoint SHA/坐标对齐检查失败。

### 4.2 L-MARG（CONDITIONAL_RESERVE_NOT_ACTIVATED）

**机制：** 对 ID1/ID6 分别生成 6 类可解释锚点（area centroid、DT centroid、OBB center、convex hull centroid、bbox center、skeleton centroid），再学习特征条件的锚点选择/融合。

**CPU 几何预检（621 例，冻结 SEL-L 预测 Mask；Full 使用冻结 SEL-L Card 轴策略）：**

| 锚点 | Reference MAE | Reference P95 | Reference >10° | Full MAE (N=616) | Full >10° |
|---|---:|---:|---:|---:|---:|
| B0 / area centroid | 2.5242° | 5.9421° | 5/621 | 2.9392° | 18/616 |
| hull centroid | **2.2677°** | **5.5712°** | 6/621 | **2.7659°** | 16/616 |
| bbox center | 2.8567° | 6.8473° | 4/621 | 3.2208° | 16/616 |
| OBB center | 3.7888° | 8.4765° | 17/621 | 4.0585° | 30/616 |
| skeleton centroid | 4.7197° | 11.8391° | 57/621 | 4.8368° | 60/616 |
| DT centroid | 5.2607° | 11.1256° | 55/621 | 5.6164° | 75/616 |

- hull-centroid vs B0 Reference：Δ `−0.2565°`，95% CI `[−0.3488, −0.1638]`，改善 363 / 恶化 258。
- hull-centroid vs B0 Full Angle：Δ `−0.1733°`，95% CI `[−0.2645, −0.0821]`，改善 347 / 恶化 269。
- 六锚点 oracle 下界：Reference MAE `1.0984°`；取同一 Reference 最优锚点时的 Full MAE `2.5495°`；独立 Full oracle `2.0804°`。

**未激活原因：** 固定 hull-centroid 是简单几何替换，不是新的深度学习模块；学习版锚点选择与历史 R1/R2/R3 的质心替代、M3 的 ID1 重选存在机制重叠。且 hull-centroid 的 Reference >10° 病例由 5 增至 6，尾部并未全面改善。必须先完成独立 CPU 可学习性验证（嵌套 CV、仅用训练折监督、证明优于固定 hull 与 B0、推理不依赖 GT），才决定是否占用第二个 GPU 槽位。

### 4.3 AHEN（NOT_SELECTED）

**机制：** 多尺度局部方向证据 + 不确定性感知 Hough/投票聚合。其核心与 ACRAN 同属方向证据投票家族；同时训练两个候选会重复同一机制，无法提供互补证据，因此不选入本轮 GPU 实验。

### 4.4 COMPONENT_MIL（NO_GO）

**机制：** 用多实例学习/组件级排序判断 ID1/ID6 候选连通域身份，重点处理大背景劫持分量。数据可行性审计表明自然训练折没有足够大背景负例，合成 hard-hijack `0/8`；若强行训练，模型只会退化为“保留最大分量/丢弃微小碎屑”，不能验证目标机制。按任务要求，不硬造数据，判定 NO-GO。

### 4.5 八项准入评价表

| 候选 | 科学问题匹配 | 历史机制差异 | 监督可用性 | 数据分布支持 | 推理可部署 | Card/Full 保护 | 计算成本 | 论文贡献 | 决策 |
|---|---|---|---|---|---|---|---|---|---|
| ACRAN | 高 | 高（点级对应+方向投票） | 高（仅 manual_ref_axis） | 高（621 例 64 点/结构） | 高（图像+SEL-L 特征+预测 Mask） | 高（Card 冻结） | 低（~0.88M 参数） | 高 | **GO_FOR_PILOT** |
| L-MARG | 中 | 中低（接近锚点替换/M3） | 高 | 高（固定几何信号明确） | 高 | 中高（固定 hull 改善 Full，但 >10° 增加） | 低 | 中（更适合几何后处理） | 条件保留，不启动 |
| AHEN | 高 | 中（与 ACRAN 同族） | 高 | 中 | 高 | 中 | 中 | 中 | 未选入，避免重复 |
| COMPONENT_MIL | 高 | 中 | 高 | 低（无大背景负例） | 中 | 高 | 中 | 高但不可验证 | **NO-GO** |

## 5. 数据、坐标与基线审计

### 5.1 数据与 Fold

- 队列：Retrospective 621，唯一 UID 621 个；Fold 计数 `125 / 124 / 124 / 124 / 124`。
- 与 `local/phase0/fold_v2.csv`、`local/nnunet_preprocessed/Dataset501_EarlyRetroCardiac/splits_final.json` 完全一致。
- 未发现重复 UID、Fold 不一致、Split 不一致、缺失预测、缺失 GT 或缺失 Manifest。
- 外层 Fold `f` 的训练集为其余四折；内部模型选择只用 `(f+1) mod 5`；外层 `f` 只在模型冻结后评价一次。UID 在训练、内层验证、外层验证之间严格不重叠。

### 5.2 坐标对齐

- 621/621 预测 Mask 与原图尺寸一致。
- 621/621 原图非零 bbox 与预处理 `.b2nd` 图像尺寸一致；两者唯一空间变换是裁去全黑外边框，无缩放、无仿射。
- 预测 Mask 统一通过 `load_label_mask()` 读取，拒绝非重复通道的三通道可视化 Mask。
- 本轮点坐标使用等比归一化，避免宽高分别归一化导致的非正方形图像方向角畸变。

### 5.3 SEL-L Checkpoint SHA256

所有 5 个 Fold checkpoint 均已严格校验；不同 Fold 不混用。

| Fold | Checkpoint（相对路径） | SHA256 |
|---:|---|---|
| 0 | `local/sel_enc_f0/results_nnunet/SELL_F0/Dataset501_EarlyRetroCardiac/nnUNetTrainer_SELL__nnUNetPlans__2d/fold_0/checkpoint_best.pth` | `f59b834a6cc7618b4d88d2ddc09a74d4c18091835802d87a4ba45430ba172324` |
| 1 | `local/sel_enc_f1/results_nnunet/SELL_F1/Dataset501_EarlyRetroCardiac/nnUNetTrainer_SELL__nnUNetPlans__2d/fold_1/checkpoint_best.pth` | `74b19cd9ede9d07095332e6df41b84cad8c0470374630b21eb3f46b07ed77064` |
| 2 | `local/sel_enc_f2_f4/results_nnunet/SELL_F2/Dataset501_EarlyRetroCardiac/nnUNetTrainer_SELL__nnUNetPlans__2d/fold_2/checkpoint_best.pth` | `511ad306b9dd0645c5eb27e5e89447fc00a760c0f71c5e795580bf8466f63d4c` |
| 3 | `local/sel_enc_f2_f4/results_nnunet/SELL_F3/Dataset501_EarlyRetroCardiac/nnUNetTrainer_SELL__nnUNetPlans__2d/fold_3/checkpoint_best.pth` | `2c6e8748810db1d209de3c38651b5411371f0a95fa3f7148f8a5e8924866e9fb` |
| 4 | `local/sel_enc_f2_f4/results_nnunet/SELL_F4/Dataset501_EarlyRetroCardiac/nnUNetTrainer_SELL__nnUNetPlans__2d/fold_4/checkpoint_best.pth` | `377301b66a41416a8c566c0d639af443bb54d47b2713e7780561c3c78932173e` |

### 5.4 基线口径

| 口径 | Reference MAE | Card MAE | Full Angle MAE | 有效 N | 说明 |
|---|---:|---:|---:|---|---|
| 历史正式 SEL-L（`D_ref/ref3`） | 2.5686° | 2.4183° | 2.9392° | Ref 621 / Card 616 / Full 616 | 含 2 个 `m3_changed=True`；历史 SEL-L vs E0-R 配对共同 N=615 |
| SEL-L 预测 Mask 纯 B0 | **2.5242°** | 冻结不变 | 2.9392° | Ref 621 / Full 616 | 新 Reference 方法的主比较基线 |
| 固定 hull-centroid（仅诊断） | 2.2677° | 冻结不变 | 2.7659° | Ref 621 / Full 616 | 几何预检，不作为深度学习候选 |

## 6. ACRAN 训练与评价设计

### 6.1 特征与监督

- 每个病例使用其 OOF Fold 对应的 SEL-L checkpoint，对预处理 `.b2nd` 图像做一次冻结前向，抓取 decoder stage 3/4/5 特征。
- 预测 Mask 来自对应 Fold 的 SEL-L OOF 预测；在 ID1/ID6 最大 8-连通域上各确定性采样 64 个点。
- 训练监督仅 `manual_ref_axis`；`manual_full_angle` 只用于评价；推理时禁止使用任何 GT。
- 第一版不做几何增强，固定 seed=42；若后续加入几何增强，必须对双角度做旋转/翻转一致性处理。

### 6.2 模型

- ACRAN：884,226 参数；d_model=128，4 heads，2 层；dropout=0.1。
- 匹配全局池化基线：同一 token encoder 与几何输入，全局 masked mean 后接 768 维 MLP；882,602 参数，与 ACRAN 相差 0.18%。该基线只用于消融，不作为论文候选。

### 6.3 训练协议

- AdamW，lr=1e-3，weight decay=0.01，余弦学习率，batch size=16，gradient clip=1.0。
- 默认 80 epoch（在 60–100 pilot 预算内），早停 patience=12，固定 seed=42。
- 内层验证按 `(Reference MAE, Full Angle MAE)` 选择 checkpoint；外层 Fold 不参与模型选择。
- 不做大规模超参数网格搜索。

### 6.4 评价协议

- 统一比较：SEL-L+B0、历史正式 SEL-L（背景对照）、SEL-L+ACRAN、匹配全局池化基线。
- 相同 GT、Fold、621 病例、预处理、评价代码与有效病例规则。
- 主要报告：Reference MAE / MedAE / P95 / >10° / >20°；Full Angle MAE / MedAE / P95 / >10° / >20°；有效输出率。
- 保护指标：Card MAE（冻结不变）、原始 SEL-L ID4/ID5 分割、ID1/ID6 分割、失败病例覆盖率。
- 统计：病例级配对 Bootstrap 10,000 次，seed=42；报告 95% CI、改善/恶化/持平病例数、每折结果、pooled OOF、有效分母；Ne/Po 分层中 Po 仅 50 例，标记探索性。

## 7. 已完成的 CPU 验证

1. `compileall`：通过。
2. CPU 单元测试：3 个测试文件、19 项检查全部通过；覆盖坐标裁剪、点采样确定性、等比归一化、B0 方向、ACRAN/全局基线前向反向、结构缺失掩码、双角度周期性、指标分母、配对 Bootstrap、checkpoint 目录布局。
3. 5 折各 1 例真实 SEL-L 特征 smoke：5/5 成功；特征维度 448，点集 64，几何维度 6/10，checkpoint SHA 全部匹配。
4. 5 折 ACRAN 与全局基线 dry-run：全部 Fold 的训练/内层/外层 UID 不重叠，损失有限，梯度可反传。
5. 621 例 CPU 审计：UID、Fold、Split、预测、GT、Manifest、坐标对齐、checkpoint SHA 全部通过；几何锚点与配对 Bootstrap 结果已写入 `local/sel_l_reference_round_v1/cpu_audit.json`。
6. 本地 smoke 产物：`local/sel_l_reference_round_v1/features_smoke_v2/`（5 例，仅本地，不提交 Git）。

## 8. 新增代码与文件

目录：`experiments/SEL_L_REFERENCE/`

- `config_v1.json`：唯一配置，含 checkpoint SHA、数据路径、ACRAN/全局基线参数、评价协议。
- `geometry.py`：双角度、坐标裁剪、连通域、点采样、几何特征、L-MARG 锚点、B0/Card 轴恢复。
- `features.py`：冻结 SEL-L 加载、decoder stage 3–5 特征采样、特征缓存。
- `dataset.py`：缓存读取、等比点归一化、UID 泄漏检查。
- `model.py`：ACRAN、参数规模匹配的全局池化基线、双角度损失。
- `metrics.py`：Reference/Full 指标与配对 Bootstrap。
- `train.py`：嵌套内层验证训练与 checkpoint 选择。
- `eval.py`：五折 OOF 评价、历史基线对照、逐 Fold 与 pooled 汇总。
- `audit.py`：621 例完整性、坐标对齐、checkpoint SHA、L-MARG 几何预检。
- `tests/`：3 个 CPU 测试文件。

## 9. 当前训练状态

- **GPU 训练：NOT STARTED**
- **新增训练 PID：无**
- **新增 checkpoint：无**
- **已完成正式 Fold：无**（仅 CPU smoke/dry-run）
- **正式五折 OOF：未开始**
- **尚未完成：** 全量 621 例特征缓存、GPU smoke、ACRAN Fold 0 pilot、匹配全局基线 Fold 0、Pilot 通过后的五折训练、五折 OOF 评价、最终论文归档与索引更新。
- **当前唯一阻塞：** 新增授权 H20 的 UUID 未确认。

## 10. 下一步精确命令

在用户确认新增授权卡的 UUID（记为 `<AUTHORIZED_GPU_UUID>`）后，先检查该卡无其他任务：

```bash
nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader
nvidia-smi pmon -c 1
```

GPU smoke：

```bash
CUDA_VISIBLE_DEVICES=<AUTHORIZED_GPU_UUID> python -m experiments.SEL_L_REFERENCE.features \
  --device cuda --folds 0,1,2,3,4 --limit-per-fold 1 \
  --out-dir local/sel_l_reference_round_v1/features_gpu_smoke_v1 --overwrite
```

全量 621 例特征缓存：

```bash
CUDA_VISIBLE_DEVICES=<AUTHORIZED_GPU_UUID> python -m experiments.SEL_L_REFERENCE.features \
  --device cuda --folds 0,1,2,3,4 \
  --out-dir local/sel_l_reference_round_v1/features_v1 --overwrite
```

ACRAN Fold 0 Pilot（80 epoch）：

```bash
CUDA_VISIBLE_DEVICES=<AUTHORIZED_GPU_UUID> python -m experiments.SEL_L_REFERENCE.train \
  --model acran --fold 0 --device cuda \
  --cache-dir local/sel_l_reference_round_v1/features_v1 \
  --out-dir local/sel_l_reference_round_v1/runs/acran
```

匹配全局池化基线 Fold 0：

```bash
CUDA_VISIBLE_DEVICES=<AUTHORIZED_GPU_UUID> python -m experiments.SEL_L_REFERENCE.train \
  --model global --fold 0 --device cuda \
  --cache-dir local/sel_l_reference_round_v1/features_v1 \
  --out-dir local/sel_l_reference_round_v1/runs/global
```

Pilot 通过后扩展完整五折：

```bash
CUDA_VISIBLE_DEVICES=<AUTHORIZED_GPU_UUID> python -m experiments.SEL_L_REFERENCE.train \
  --model acran --all-folds --device cuda \
  --cache-dir local/sel_l_reference_round_v1/features_v1 \
  --out-dir local/sel_l_reference_round_v1/runs/acran
```

五折 OOF 评价：

```bash
CUDA_VISIBLE_DEVICES=<AUTHORIZED_GPU_UUID> python -m experiments.SEL_L_REFERENCE.eval \
  --model acran \
  --checkpoint-dir local/sel_l_reference_round_v1/runs/acran \
  --cache-dir local/sel_l_reference_round_v1/features_v1 \
  --device cuda \
  --out-dir local/sel_l_reference_round_v1/evaluation/acran
```

全局基线 OOF 评价：

```bash
CUDA_VISIBLE_DEVICES=<AUTHORIZED_GPU_UUID> python -m experiments.SEL_L_REFERENCE.eval \
  --model global \
  --checkpoint-dir local/sel_l_reference_round_v1/runs/global \
  --cache-dir local/sel_l_reference_round_v1/features_v1 \
  --device cuda \
  --out-dir local/sel_l_reference_round_v1/evaluation/global
```

CPU 复检：

```bash
CUDA_VISIBLE_DEVICES='' python experiments/SEL_L_REFERENCE/tests/test_geometry.py
CUDA_VISIBLE_DEVICES='' python experiments/SEL_L_REFERENCE/tests/test_model.py
CUDA_VISIBLE_DEVICES='' python experiments/SEL_L_REFERENCE/tests/test_metrics_and_cache.py
CUDA_VISIBLE_DEVICES='' python -m experiments.SEL_L_REFERENCE.audit \
  --out local/sel_l_reference_round_v1/cpu_audit.json
```

## 11. 保护与交付说明

- 本轮未启动 GPU 训练，未修改任何 SEL-L checkpoint、预测、GT、Fold、Manifest 或原始数据。
- 未读取 Multicenter 442 或 Prospective 411。
- 未提交任何大型 checkpoint、原始图像、病例级 UID、特征缓存或中间 Mask；本地产物均在 `local/sel_l_reference_round_v1/` 与既有 `local/`，受 `.gitignore` 保护。
- 仅在 `reports/experiment_archive_index_v1.md` 与 `docs/project/03_EXPERIMENT_LOG.md` 追加本轮指针；未改动其他任务已有的暂存内容，也未解决或覆盖 `docs/project/README_项目文档索引.md` 的既有冲突。
- 本轮提交 `experiments/SEL_L_REFERENCE/`、`reports/sel_l_reference_exploration_v1.md` 以及上述两个共享文件中的本轮追加行；**不执行 git push**，由用户手动推送。
