# SEL-L Reference Axis 专项创新探索主报告 v1

- **日期：** 2026-12-29
- **范围：** Retrospective 621 only；未访问 Multicenter 442 或 Prospective 411。
- **当前状态：** 历史审计、候选筛选、CPU 预检、ACRAN v1 机制失败定位、ACRAN v1.1（B0 锚定点对应投票）修复、GPU 1 五折训练与 OOF 评价完成；匹配全局池化基线五折消融完成；L-MARG 五折 CPU 可学习性审计 NO-GO；第二 GPU 实验 AHEN 单折 Pilot NO-GO；后续多路线 CPU 几何/KNN/HASAR 探针均完成并判定 NO-GO；本地沙箱内无本轮活动训练进程（主机的 GPU 进程状态需在实际启动前重新核验）。
- **当前结论：** ACRAN v1.1 pooled OOF Reference MAE `2.4314°` 优于 SEL-L+B0 `2.5242°`（Δ `−0.0928°`，95% CI `[−0.1698, −0.0155]`）；Full Angle `2.8729°` 对 `2.9392°`（Δ `−0.0663°`，CI `[−0.1462, +0.0136]`）；Card 冻结不变。固定 hull-centroid 几何诊断达到 `2.2677°`，但学习版锚点选择（L-MARG）、HASAR、AHEN 均未稳定超过该几何基线；实验 1 为 ACRAN，实验 2 为失败的 AHEN Pilot，此后未启动第三个 GPU 实验。由于 Fold 0 被用于定位并修复 v1 的几何偏置，ACRAN 五折 OOF 标记为**探索性**，不是预注册正式外部验证。
- **当前阻塞：** 无训练阻塞；Multicenter 442 与 Prospective 411 继续封存，本轮未访问。
- **本轮定位：** 在已完成的五折 SEL-L 基础上，寻找真正改善 Reference Axis 且保护 Card/Full Angle 的新方法；不重训、不修改、不覆盖 SEL-L。

## 1. 阶段结论

1. **历史去重已完成。** 已核对 SEL-L 五折结果、Reference 历史审计、M3、REF-P0、REF-CARE、M1/M1.1、JT-C、Ridge、R1–R4、G1 及 ID6 系列失败路线。以下方向不得换名重做：普通 GAP/4×4 空间池化双轴回归、普通 Side Head/Loss、ID6 Boundary/Residual Head、全图困难负样本/原型、普通 Ridge 残差、纯中孕 Encoder 特征迁移、简单质心/肋骨替换、面积门控、M3 直接部署、REF-CARE 原配置。
2. **本轮只保留一个候选：ACRAN，已完成探索性五折 OOF。** ACRAN 从 SEL-L decoder stage 3–5 特征和预测 ID1/ID6 点集出发，学习解剖点对应关系，再对相对均匀对应的双角度方向偏移投票。v1 的绝对位移投票被 CPU 审计证明存在 `2.400°` B0 几何偏置；v1.1 改为精确 B0 锚定，均匀对应严格退化为 B0，随后五折 OOF 的 Reference 改善 CI 不含 0。
3. **L-MARG（学习多锚点 Reference 几何）判定 NO-GO。** 固定 hull-centroid 的 Reference/Full 为 `2.2677°/2.7659°`，优于 B0 的 `2.5242°/2.9392°`；但五折 CPU 可学习性审计中，最佳学习门控（RF geometry，hull vs B0）为 `2.2834°/2.7888°`，未超过固定 hull；六路学习选择为 `2.4827°/2.9722°`。Oracle 最优锚点在 621 例中分布接近均匀（各锚点 74–141 例），说明“每例最佳锚点”不可由现有输入稳定预测。因此不占 GPU 槽位。
4. **AHEN 作为第二个 GPU 实验完成 Fold 1 单折 60 epoch Pilot，判定 NO-GO。** 内层 Fold 2 在 epoch 10 选模；外层 Fold 1 Reference `2.5888°` vs B0 `2.3707°`，Full `3.2651°` vs B0 `2.8873°`，训练后期持续恶化，不能扩展五折。结果保存在 `local/sel_l_reference_round_v1/ahen_pilot_fold1_60ep.json`；未保留独立 PID/日志。
5. **COMPONENT_MIL 判定 NO-GO。** 自然训练折缺少大背景劫持负例，REF-CARE 合成 hard-hijack 抽样 `0/8`，不允许通过放宽约束或硬造数据强行训练。
6. **本轮已完成 GPU 1 上的 621 例特征缓存、ACRAN v1.1 五折训练与 OOF、匹配全局基线五折消融。** ACRAN v1 作为已证伪的 pilot 保留记录，不进入最终结果；全局池化基线严重过拟合，不作为候选。
7. **第二 GPU 槽位已由 AHEN 使用且失败，不再启动第三个 GPU 实验。** L-MARG、COMPONENT_MIL、REF-ID6-SAFE、HASAR 及多类几何方向均未达到继续训练的门槛；本轮不为了填满 GPU 追加训练。
8. **后续 CPU-only 机制筛查未发现可替代 hull 的深度候选。** 固定 hull/fill-holes 约 `2.26–2.27°`，R4 安全最大分量约 `2.30°`；ID1/ID6 形状轴、肋骨、心脏锚点、反射对称、Card 关系、HASAR 均退化或过拟合。REF-ID6-SAFE 在 SEL-L Retrospective 的 15 例多 ID6 中改变 `0` 例，无法产生候选信号。

## 2. Git、工作区与 GPU 状态

### 2.1 Git

- 起始与审计时 `HEAD = origin/main = 76db875505e280f3cc8946f2c25536a0ffb1b09b`。
- 本轮首个本地提交：`272aad5432af1439d26b75c1f676c7f9c5e5ddb6`；后续提交记录 ACRAN v1.1 修复、GPU 五折结果与报告更新。
- 未执行 `git push`；最终由用户手动推送。
- 工作区仍有其他任务未提交/未合并内容，包括 `docs/project/README_项目文档索引.md` 的未合并冲突，以及 `docs/project/03_EXPERIMENT_LOG.md`、`reports/experiment_archive_index_v1.md` 等已暂存修改。本轮只在两个共享文件末尾追加/更新本轮指针，未覆盖其他任务暂存内容，也未解决 README 冲突。

### 2.2 GPU 与现有进程

2026-12-29 实时 `nvidia-smi` 检查：8 张 `NVIDIA H20-3e`，单卡 `143771 MiB`。用户追加授权：若实验能在 08:00 前完成可使用 GPU 1–4；本轮实测全部特征提取、五折训练与评价在 `02:20 CST` 前完成，因此只使用 GPU 1，未使用 GPU 2–4，更未触碰原有四卡 0/5/6/7。

后续第二阶段在 `11:23 CST` 左右于 GPU 1 执行了 AHEN Fold 1 单折 60 epoch Pilot（耗时约 `100.1s`）；该次运行未保留独立 PID/日志文件。此后所有 L-MARG、几何、REF-ID6-SAFE 和 HASAR 工作均为 CPU-only。`2026-12-29 11:52 CST` 在本地沙箱内执行 `nvidia-smi` 无法访问驱动，因此本报告不声称当前 GPU 空闲；任何新任务启动前必须重新核验 GPU、PID 和显存。

| GPU | UUID | 当前占用/利用率 | 本轮判断 |
|---:|---|---:|---|
| 0 | `GPU-e218fed1-6696-2014-07db-e5f15807647c` | 6858 MiB / 0% | 既有训练进程 PID 919994；不动 |
| 1 | `GPU-f4174f4f-a1b7-c88b-1eea-e8ec6688ecf3` | 331 MiB / 0% | **本轮使用**；仅共享 PE worker PID 3725961；无其他计算进程 |
| 2 | `GPU-f039d5f5-2b85-1055-5c5f-6683dca06d0d` | 333 MiB / 0% | 用户允许的备用卡；本轮未使用 |
| 3 | `GPU-60319272-1064-9771-9d89-b2a3e7232681` | 331 MiB / 0% | 用户允许的备用卡；本轮未使用 |
| 4 | `GPU-711e2a61-a407-7e23-3d36-a36bcfbd7fd2` | 337 MiB / 0% | 用户允许的备用卡；本轮未使用 |
| 5 | `GPU-7e06d3e5-053f-20cc-6a48-244f5b29c78d` | 6236 MiB / 0% | 既有训练进程 PID 3871002；不动 |
| 6 | `GPU-895a017d-5c3f-abf9-d43f-0bc49a484c44` | 6246 MiB / 0% | 既有训练进程 PID 920136；不动 |
| 7 | `GPU-a2edf374-bd80-aea4-c6fe-da8ec4ce38cf` | 6238 MiB / 50% | 既有训练进程 PID 920281；不动 |

- 现有训练 PID：`919994`、`3871002`、`920136`、`920281`（`/data1/ol/anaconda3/envs/xjx/bin/python3.10`）。
- 共享 PE worker：PID `3725961`（`/data1/hyl/software/miniforge3/envs/PE/bin/python`），分布 0–7 卡；禁止终止。
- `local/campaign_v1/run_manifest.json` 记录的原有四张卡为 `0,5,6,7`；本轮未触碰这些卡及其进程。
- 用户明确允许在可在 08:00 前完成时使用 GPU 1–4，并允许两个实验共享一张 GPU。本轮只选取 GPU 1；所有训练进程在 `02:19 CST` 前结束。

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

### 4.1 ACRAN v1.1（EXPLORATORY_FIVEFOLD_POSITIVE）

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
4. 由 ID1/ID6 质心差构造精确 B0 双角度锚点；对每个点，将其软对应相对均匀对应的角度偏移转换为双角度偏差投票，再由点置信度加权聚合，并将聚合偏差旋转到 B0 锚点。
5. 当 correspondence gate 为 0 或对应权重严格均匀时，所有偏差投票均为单位零偏移，输出严格等于 B0；模型学习“哪些点/哪些对应关系相对均匀对应应产生角度修正”。这是 B0 锚定的对应证据投票，不是从零回归角度或普通全局残差头。

**v1 pilot 证伪与修复：** v1 使用绝对逐点位移投票，原报告误以为均匀对应接近 B0。621 例 CPU 审计显示，uniform point voting 相对 B0 自身偏 `2.400°`，Reference MAE `3.225°`（B0 `2.524°`）；Fold 0 pilot v1 Reference `2.967°`（B0 `2.211°`）、Full `3.558°`（B0 `3.088°`）。因此 v1 被判定机制失败，修改为 v1.1 的 B0 锚定偏差投票，并新增 CPU 不变量测试。v1.1 Fold 0 inner Reference `2.243°`（B0 `2.371°`），外层 `2.286°`（B0 `2.211°`）；随后冻结并补齐五折 OOF。由于 Fold 0 用于发现并修复该几何前提错误，ACRAN v1.1 的五折 OOF 标记为探索性。

**监督：** 仅使用 `manual_ref_axis`，损失为 `1 − cos(2θ_pred − 2θ_target)`。Card 不参与训练，不修改 SEL-L。

**推理可部署性：** 仅需原始超声图像、冻结 SEL-L 前向产生的预测 Mask 与 decoder 特征、以及 ACRAN 自身输出；不使用医生输入、GT Mask、GT 几何或 `manual_ref_axis`。

**与 M1/M1.1/Ridge 的实质区别：**

- M1/M1.1 把整张特征图压成 1×1 或 4×4 网格后回归双轴，空间位置被固定池化；ACRAN 在预测解剖结构上显式建立 ID1–ID6 点对应，输出由逐点位移方向投票产生。
- JT-C/ID1-CENTROID 监督的是质心/热图位置；ACRAN 不要求像素级质心 GT，而是学习对应关系与方向证据。
- Ridge 直接学习全局角度残差；ACRAN v1.1 的修正来自逐点 correspondence 相对 uniform 的角度偏移投票，并受精确 B0 锚点约束，不是同一特征-目标映射。

**可证伪假设：** 在相同 621 例、相同 Fold、相同冻结 SEL-L 特征与相同评价代码下，ACRAN v1.1 应优于 SEL-L+B0 的 Reference MAE，且 Full Angle 不出现显著恶化；同时应优于参数规模匹配的全局池化基线。实测 pooled Reference 改善 CI 不含 0、Full 方向改善但 CI 跨 0，且全局基线严重失败；正式论文结论仍需独立队列验证。

**停止条件：**

- Pilot 在合理训练预算（60–100 epoch）内不能优于 B0，或明显弱于全局池化基线；
- Full Angle MAE 显著恶化；
- 有效输出率明显下降；
- 任一 Fold/UID/checkpoint SHA/坐标对齐检查失败。

### 4.2 L-MARG（NO_GO_CPU_LEARNABILITY）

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

**五折 CPU 可学习性审计（仅用训练折，推理不使用 GT）：**

| 选择器 | Reference MAE | Full MAE (N=616) | Reference vs hull Δ（95% CI） | 说明 |
|---|---:|---:|---:|---|
| B0 / area centroid | 2.5242° | 2.9392° | +0.2565° | 主比较基线 |
| 固定 hull-centroid | **2.2677°** | **2.7659°** | 0° | 几何诊断，不是学习模块 |
| RF geometry gate（hull vs B0） | 2.2834° | 2.7888° | +0.0156° `[−0.0131, +0.0449]` | 542/621 选 hull；未超过 hull |
| RF geometry+decoder gate | 2.2923° | 2.7980° | +0.0246° `[+0.0005, +0.0499]` | 555/621 选 hull；未超过 hull |
| Logistic geometry gate | 2.3072° | 2.7954° | +0.0395° `[+0.0008, +0.0794]` | 486/621 选 hull；未超过 hull |
| RF geometry 六路锚点选择 | 2.4827° | 2.9722° | +0.2150° `[+0.1312, +0.3024]` | 未超过 hull |

- Oracle 最优锚点计数：area `130`、hull `141`、bbox `111`、OBB `90`、skeleton `75`、DT `74`（N=621）；最佳锚点几乎均匀分散，支持“oracle 上限不可由当前输入稳定学习”的判断。
- 所有学习选择器均未超过固定 hull；最佳学习门控仅略低于 B0，且与 hull 的差值 CI 跨 0。六路学习选择显著劣于固定 hull。

**NO-GO 原因：** 固定 hull-centroid 是简单几何替换，不是新的深度学习模块；学习版锚点选择没有超过固定 hull，且与历史 R1/R2/R3 的质心替代、M3 的 ID1 重选存在机制重叠。hull-centroid 的 Reference >10° 病例由 5 增至 6，尾部并未全面改善。按“不能超过简单基线即停止”的原则，不占用第二个 GPU 槽位。

### 4.3 AHEN（NO_GO_SINGLE_FOLD_PILOT）

**机制：** 多尺度局部方向证据 + 不确定性感知 Hough/投票聚合。作为第二个 GPU 实验在 GPU 1 上执行 Fold 1 单折 60 epoch Pilot（内层 Fold 2 选模，训练 folds 0/3/4，固定 seed 42）。

| 口径 | 方法 | Reference MAE | Full MAE | 说明 |
|---|---|---:|---:|---|
| 外层 Fold 1（N=124） | B0 | 2.3707° | 2.8873° | 对照 |
| 外层 Fold 1（N=124） | AHEN（epoch 10） | 2.5888° | 3.2651° | Reference 恶化 `+0.2181°`，Full 恶化 `+0.3779°` |
| 内层 Fold 2（N=124） | B0 | 2.5154° | 2.7192° | 训练内模型选择 |
| 内层 Fold 2（N=124） | AHEN（epoch 10） | 2.4525° | 2.7699° | 内层 Reference 小改善但 Full 恶化，外层不复现 |

训练至 epoch 30–60 时内层 Reference 已明显变差，属于典型短预算内过拟合/机制不稳定。该实验消耗第二个 GPU 槽位，判定 **NO-GO**，不扩展五折。

### 4.4 COMPONENT_MIL（NO_GO）

**机制：** 用多实例学习/组件级排序判断 ID1/ID6 候选连通域身份，重点处理大背景劫持分量。数据可行性审计表明自然训练折没有足够大背景负例，合成 hard-hijack `0/8`；若强行训练，模型只会退化为“保留最大分量/丢弃微小碎屑”，不能验证目标机制。按任务要求，不硬造数据，判定 NO-GO。

### 4.5 八项准入评价表

| 候选 | 科学问题匹配 | 历史机制差异 | 监督可用性 | 数据分布支持 | 推理可部署 | Card/Full 保护 | 计算成本 | 论文贡献 | 决策 |
|---|---|---|---|---|---|---|---|---|---|
| ACRAN | 高 | 高（B0 锚定点级对应+偏差投票） | 高（仅 manual_ref_axis） | 高（621 例 64 点/结构） | 高（图像+SEL-L 特征+预测 Mask） | 高（Card 冻结） | 低（~0.88M 参数） | 高 | **EXPLORATORY_FIVEFOLD_POSITIVE** |
| L-MARG | 中 | 中低（接近锚点替换/M3） | 高 | 高（固定几何信号明确） | 高 | 中高（固定 hull 改善 Full，但 >10° 增加） | 低 | 中（更适合几何后处理） | **NO-GO（学习选择未超过固定 hull）** |
| AHEN | 高 | 中（与 ACRAN 同族） | 高 | 中 | 高 | 低（外层 Full 恶化） | 中 | 中 | **NO-GO（单折 Pilot 失败）** |
| COMPONENT_MIL | 高 | 中 | 高 | 低（无大背景负例） | 中 | 高 | 中 | 高但不可验证 | **NO-GO** |

- 匹配全局池化基线（仅消融）五折 OOF：Reference `16.1513°`、Full `13.5813°`，严重过拟合；不作为候选。

### 4.6 后续 CPU-only 追加筛查（全部 NO-GO / 诊断性）

在 ACRAN/AHEN 之后未再启动 GPU 实验，只对 Retrospective 621 做 CPU 可学习性与几何证伪：

| 方向 | 实现/输入 | 主要结果 | 判定 |
|---|---|---|---|
| 稳健结构中心 | ID1/ID6 的 hull、fill-holes、ellipse、Steiner、min-circle；6×6 锚点组合 | hull `2.2677°/2.7659°`；fill-holes `2.2619°/2.7523°`；其余更差；6×6 无组合超过 hull | 诊断性，非深度模块 |
| R4 安全化 | ID2–ID6 最大连通域面积加权质心；子集/凸包变体 | 最大分量 R4 `2.2976°`；联合凸包 `2.3634°`；均差于 hull | NO-GO（历史 R4 远端假阳性风险仍在） |
| 方向/对称性几何 | ID6 PCA/OBB 长短期轴、单位置肋骨垂直方向、ID1→ID6 远端边界、反射对称轴 | 形状轴 `22–68°`；肋骨 `4.75°`；反射对称轴 `32.5–40.5°` | NO-GO |
| Card 关系耦合 | 冻结 SEL-L Card 轴与 hull 的夹角、周期特征 | 616 例有限样本：常数偏置 `2.2282°`；Card 特征的 Ridge `2.2312–2.2453°`，无新增信号 | NO-GO |
| 几何残差学习 | 60 维旋转等变形状/相对位置特征，五折 OOF Ridge/RF/ET | 常数偏置 `2.2479°`；Ridge `2.2852°`；ET `2.2767°`；RF `2.3277°`，无模型超过常数 | NO-GO |
| ACRAN 与 hull 融合 | 将 ACRAN 相对 B0 的偏差直接迁移到 hull，或固定权重混合 | hull + 1.0×ACRAN 偏差 `2.3542°/2.8933°`（恶化）；hull + 0.25×偏差 `2.2523°`，对 hull Δ CI `[−0.0363,+0.0058]` 跨 0 | 不成候选 |
| REF-ID6-SAFE | 训练折 GT 估计 `(d/R,ρ)` 先验；仅重选 ID6，固定 ID1 | 15/621 例有多个 ID6 分量，心脏锚点评分 **0 例改变**；Reference/Full 与 B0 完全相同 | Retrospective 上无激活信号；外部队列封存 |
| HASAR | Hull 锚定 + 点集自注意力，预测 ID1/ID6 相对 2D 位移，初值严格等于 hull | CPU Fold 1：内层 Ref `2.2714°` 优于 hull `2.3770°`；外层 Ref `2.0699°` 差于 hull `2.0157°`，Full `3.0118°` 差于 hull `2.7743°` | NO-GO（过拟合） |

核心判断：现有 SEL-L 点特征在固定折内可以拟合训练/内层信号，但无法稳定学习超过 hull 几何的校正；任何新模块必须先在严格外层 Fold 上同时保护 Reference 和 Full，不能用内层提升替代外层证据。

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
| SEL-L + ACRAN v1.1（探索性五折 OOF） | **2.4314°** | 冻结不变 2.4183° | **2.8729°** | Ref 621 / Full 616 | B0 锚定点对应投票；Reference vs B0 Δ `−0.0928°`，CI `[−0.1698, −0.0155]` |
| 固定 hull-centroid（仅诊断） | 2.2677° | 冻结不变 | 2.7659° | Ref 621 / Full 616 | 几何预检，不作为深度学习候选 |

## 6. ACRAN 训练与评价设计

### 6.1 特征与监督

- 每个病例使用其 OOF Fold 对应的 SEL-L checkpoint，对预处理 `.b2nd` 图像做一次冻结前向，抓取 decoder stage 3/4/5 特征。
- 预测 Mask 来自对应 Fold 的 SEL-L OOF 预测；在 ID1/ID6 最大 8-连通域上各确定性采样 64 个点。
- 训练监督仅 `manual_ref_axis`；`manual_full_angle` 只用于评价；推理时禁止使用任何 GT。
- 第一版不做几何增强，固定 seed=42；若后续加入几何增强，必须对双角度做旋转/翻转一致性处理。

### 6.2 模型

- ACRAN v1.1：884,227 参数；d_model=128，4 heads，2 层；dropout=0.1；correspondence gate 初始 0.1，均匀对应严格锚定 B0。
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
2. CPU 单元测试：4 个测试文件、23 项检查全部通过；覆盖坐标裁剪、点采样确定性、等比归一化、B0 方向、ACRAN/全局基线前向反向、结构缺失掩码、ACRAN 均匀对应严格等于 B0、双角度周期性、L-MARG 锚点轴/误差矩阵与几何特征维度、指标分母、配对 Bootstrap、checkpoint 目录布局。
3. 5 折各 1 例真实 SEL-L 特征 smoke：5/5 成功；特征维度 448，点集 64，几何维度 6/10，checkpoint SHA 全部匹配。
4. 5 折 ACRAN 与全局基线 dry-run：全部 Fold 的训练/内层/外层 UID 不重叠，损失有限，梯度可反传。
5. 621 例 CPU 审计：UID、Fold、Split、预测、GT、Manifest、坐标对齐、checkpoint SHA 全部通过；几何锚点与配对 Bootstrap 结果已写入 `local/sel_l_reference_round_v1/cpu_audit.json`。
6. 本地 smoke 产物：`local/sel_l_reference_round_v1/features_smoke_v2/`（5 例，仅本地，不提交 Git）。
7. 机制审计：621 例 uniform point voting Reference MAE `3.2250°`、相对 B0 自身偏移 `2.4004°`，证伪 v1 的“均匀对应近似 B0”前提。
8. L-MARG CPU 可学习性审计：621 例、五折 OOF、仅用训练折。固定 hull Reference `2.2677°`；最佳学习门控 RF geometry `2.2834°`（vs hull Δ `+0.0156°`，95% CI `[−0.0131, +0.0449]`）；六路学习选择 `2.4827°`。未超过固定 hull，判定 NO-GO；结果 `local/sel_l_reference_round_v1/lmarg_audit.json`。
9. 稳健中心/锚点组合 CPU 审计：hull `2.2677°/2.7659°`；fill-holes `2.2619°/2.7523°`；fit-ellipse `2.2692°/2.7577°`；Steiner `2.3620°`；min-enclosing-circle `3.2519°`；6×6 ID6/ID1 锚点组合无一项优于 hull。
10. R4 与方向几何 CPU 审计：最大连通域 R4 `2.2976°`；联合凸包 `2.3634°`；ID6/ID1 形状轴 `22–68°`；肋骨垂直方向 `4.75°`；反射对称轴 `32.5–40.5°`；均未形成可部署改进。
11. REF-ID6-SAFE CPU 审计（SEL-L Retrospective OOF）：15/621 例存在多个 ID6 连通域，心脏锚点评分选择原最大分量 `15/15`，实际改变 `0` 例，Reference `2.5242°`、Full `2.9392°` 与 B0 完全相同。外部队列未访问。
12. HASAR CPU 单折 Pilot：Fold 1 外层、Fold 2 内层、30 epoch、best epoch 17。内层 Reference `2.2714°` 对 hull `2.3770°`，但外层 Reference `2.0699°` 对 hull `2.0157°`、Full `3.0118°` 对 hull `2.7743°`，判定过拟合 NO-GO；未使用 GPU。

## 8. 新增代码与文件

目录：`experiments/SEL_L_REFERENCE/`

- `config_v1.json`：唯一配置，含 checkpoint SHA、数据路径、ACRAN/全局基线参数、评价协议。
- `geometry.py`：双角度、坐标裁剪、连通域、点采样、几何特征、L-MARG 锚点、B0/Card 轴恢复。
- `features.py`：冻结 SEL-L 加载、decoder stage 3–5 特征采样、特征缓存。
- `dataset.py`：缓存读取、等比点归一化、UID 泄漏检查。
- `model.py`：ACRAN v1.1（B0 锚定点对应偏差投票）、参数规模匹配的全局池化基线、双角度损失。
- `metrics.py`：Reference/Full 指标与配对 Bootstrap。
- `train.py`：嵌套内层验证训练与 checkpoint 选择。
- `eval.py`：五折 OOF 评价、历史基线对照、逐 Fold 与 pooled 汇总。
- `audit.py`：621 例完整性、坐标对齐、checkpoint SHA、L-MARG 几何预检。
- `lmarg_audit.py`：L-MARG 锚点数据集构建、固定锚点/ oracle 汇总、五折学习门控与六路选择审计。
- `tests/`：4 个 CPU 测试文件，23 项检查。

## 9. GPU 实验与五折 OOF 结果

### 9.1 资源与运行记录

- **GPU：** GPU 1，UUID `GPU-f4174f4f-a1b7-c88b-1eea-e8ec6688ecf3`；未使用 GPU 0/2/3/4/5/6/7，未终止任何既有进程。
- **621 例特征缓存：** PID `2331610`；耗时 `1:43.29`；显存约 `1.3–3.1 GB`，利用率约 `14–39%`，功耗约 `139–178 W`；输出 `local/sel_l_reference_round_v1/features_v1/`。
- **5 epoch 并行训练 smoke：** ACRAN `12.31s`，全局基线 `10.44s`；两进程共享 GPU 1 时可正常训练。
- **五折 ACRAN v1.1 训练 PID：** `2446302`（Fold 0）、`2491291`（Fold 1）、`2496451`（Fold 2）、`2502142`（Fold 3）、`2507589`（Fold 4）。
- **五折全局基线训练 PID：** `2393526`（Fold 0）、`2491292`（Fold 1）、`2496452`（Fold 2）、`2502143`（Fold 3）、`2507590`（Fold 4）。
- **完成时间：** 所有训练与 OOF 评价在 `2026-12-29 02:20 CST` 前结束，早于用户规定的 08:00 截止时间。

### 9.2 ACRAN v1 机制证伪与 v1.1 修复

- v1 绝对逐点位移投票在 621 例 CPU 审计中：uniform point voting Reference MAE `3.2250°`，B0 `2.5242°`，均匀投票相对 B0 自身偏 `2.4004°`。
- v1 Fold 0 pilot：Reference `2.9672°`（B0 `2.2109°`），Full `3.5575°`（B0 `3.0884°`），判定机制前提失败。
- v1.1 改为 B0 锚定的 correspondence 偏差投票：均匀对应严格退化为 B0；新增 CPU 不变量测试通过。

### 9.3 ACRAN v1.1 五折 OOF 主结果

| 方法 | Reference MAE | Reference P95 | Ref >10° / >20° | Full MAE | Full P95 | Full >10° / >20° | 有效 N |
|---|---:|---:|---:|---:|---:|---:|---|
| SEL-L + B0 | 2.5242° | 5.9421° | 5/621 / 1/621 | 2.9392° | 7.6756° | 18/616 / 3/616 | Ref 621 / Full 616 |
| SEL-L + ACRAN v1.1 | **2.4314°** | **5.3882°** | 5/621 / 1/621 | **2.8729°** | **7.6386°** | 18/616 / 3/616 | Ref 621 / Full 616 |
| 历史正式 SEL-L（背景对照） | 2.5686° | 5.9421° | 5/621 / 2/621 | 2.9392° | 7.6756° | 18/616 / 3/616 | Ref 621 / Full 616 |

- **ACRAN vs B0 Reference：** Δ `−0.0928°`，95% CI `[−0.1698, −0.0155]`；改善 332 / 恶化 289 / 持平 0（N=621）。
- **ACRAN vs B0 Full Angle：** Δ `−0.0663°`，95% CI `[−0.1462, +0.0136]`；改善 329 / 恶化 287 / 持平 0（N=616）。
- **ACRAN vs 历史正式 SEL-L Reference：** Δ `−0.1372°`，95% CI `[−0.2670, −0.0310]`；改善 332 / 恶化 289（N=621）。
- **保护指标：** Card 使用冻结 SEL-L Card 轴，MAE `2.4183°`（N=616）不变；未重新分割 ID1/ID6/ID4/ID5，原始 SEL-L 分割结果不变。
- **每折结果：**

| Fold | ACRAN Ref | B0 Ref | Δ Ref | ACRAN Full | B0 Full | Δ Full |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 2.2864° | 2.2109° | +0.0754° | 3.1525° | 3.0884° | +0.0641° |
| 1 | 2.1860° | 2.3707° | −0.1847° | 2.7996° | 2.8873° | −0.0877° |
| 2 | 2.2929° | 2.5154° | −0.2225° | 2.6716° | 2.7192° | −0.0476° |
| 3 | 2.7110° | 2.7053° | +0.0057° | 2.8832° | 3.0100° | −0.1268° |
| 4 | 2.6818° | 2.8212° | −0.1394° | 2.8526° | 2.9885° | −0.1359° |

- **Ne/Po 分层：** Ne（N=571）Reference `2.4145°` vs B0 `2.5168°`（Δ `−0.1023°`），Full `2.6456°` vs `2.6922°`（Δ `−0.0465°`，N=568）；Po（N=50，探索性）Reference `2.6238°` vs `2.6087°`（Δ `+0.0151°`），Full `5.5624°` vs `5.8627°`（Δ `−0.3003°`，N=48）。
- **匹配全局池化基线（消融）：** pooled Reference `16.1513°`、Full `13.5813°`，Reference >10° `333/621`，严重过拟合，不作为候选。

### 9.4 Checkpoint SHA256

| Fold | Checkpoint（相对路径） | SHA256 |
|---:|---|---|
| 0 | `local/sel_l_reference_round_v1/runs_v1_1/acran/fold_0/fold_0_best.pt` | `793a29512eaab9d06f8557885ae62402b5202cbb5814af704cf72b25ec1441ab` |
| 1 | `local/sel_l_reference_round_v1/runs_v1_1/acran/fold_1/fold_1_best.pt` | `453d0cbafbe4a75a9ea0dd999a1490eca3eaf54872e437ac9d748a050017ce2e` |
| 2 | `local/sel_l_reference_round_v1/runs_v1_1/acran/fold_2/fold_2_best.pt` | `80bed00f62c8bc8775341459ed178ea82a27b7cf8a05f8088471d615e2f2e655` |
| 3 | `local/sel_l_reference_round_v1/runs_v1_1/acran/fold_3/fold_3_best.pt` | `afc8f6199e02f150bac19225dc16f7332562b84c45a1c5effa98b616a0b056b3` |
| 4 | `local/sel_l_reference_round_v1/runs_v1_1/acran/fold_4/fold_4_best.pt` | `64e02269ee3ee4d4f127c16b847ffa8f44844302f3f833c20a057bca0ef5773a` |

### 9.5 当前状态

- **ACRAN v1.1：** 五折 OOF 已完成，Reference 改善 CI 不含 0，Full 方向改善但 CI 跨 0；因 Fold 0 参与 v1→v1.1 修复，标记为探索性。
- **第二 GPU 实验（AHEN）：** 已完成 Fold 1 单折 Pilot，Reference/Full 均显著差于 B0，判定 NO-GO；两个 GPU 实验槽位已耗尽。
- **后续 CPU-only 路线：** L-MARG、HASAR、REF-ID6-SAFE、R4 安全化、形状/肋骨/对称性/Card 关系探针均未产生可继续训练的候选。
- **当前活动训练：** 本地沙箱内无本轮活动训练进程；受驱动访问限制，未对主机全部 GPU 进程作实时断言。未启动第三个 GPU 实验，也未再使用 GPU 0/5/6/7。
- **外部验证：** 未访问 Multicenter 442 或 Prospective 411；本轮不宣称外部队列结论。

### 9.6 第二个 GPU 实验：AHEN Fold 1 Pilot（NO-GO）

- **资源与配置：** GPU 1；Fold 1 外层，Fold 2 内层选模，训练 Fold 0/3/4；60 epoch；单 seed 42；耗时 `100.14s`。该次运行未保存独立 PID/日志文件，结果 JSON 为 `local/sel_l_reference_round_v1/ahen_pilot_fold1_60ep.json`。
- **内层（Fold 2，N=124）：** AHEN Reference `2.4525°` vs B0 `2.5154°`；Full `2.7699°` vs B0 `2.7192°`。Reference 有内层信号，但 Full 已退化。
- **外层（Fold 1，N=124）：** AHEN Reference `2.5888°`（P95 `6.3563°`）vs B0 `2.3707°`（P95 `5.7521°`）；Full `3.2651°`（P95 `8.4084°`，>10° 5 例，>20° 1 例）vs B0 `2.8873°`（P95 `7.1464°`，>10° 3 例，>20° 1 例）。
- **优化轨迹：** best epoch 为 10；后续 epoch 内层 Reference 单调恶化至 60 epoch 的约 `3.4°` 量级，说明模型依赖少量训练样本的伪相关，不具备五折扩展条件。
- **判定：** `NO_GO_SINGLE_FOLD_PILOT`；不启动第三 GPU 实验。

### 9.7 后续 CPU-only 筛查结果

详见 §4.6；关键结果如下：

- 固定几何：hull `2.2677°/2.7659°`，fill-holes `2.2619°/2.7523°`；后者仅比 hull 好 `0.006°`，且 GT 上仍差于 hull，不能作为独立深度模块。
- R4 安全化最大分量 `2.2976°`；形状/肋骨/反射对称/Card 关系均未超过 hull 或常数偏置。
- 60 维旋转等变几何残差模型：常数偏置 `2.2479°`（诊断），Ridge `2.2852°`、ET `2.2767°`、RF `2.3277°`，无特征模型超过常数。
- REF-ID6-SAFE：15/621 多 ID6 分量，0 例改变，无法在 Retrospective SEL-L 上激活。
- HASAR 深度点集锚点模型：内层 `2.2714°` 优于 hull，但外层 Reference `2.0699°` 差于 hull `2.0157°`、Full `3.0118°` 差于 hull `2.7743°`，明确过拟合。

## 10. 复现与下一步命令

本轮 GPU 实验已结束，不需要继续占用 GPU。复现五折 OOF 评价：

```bash
CUDA_VISIBLE_DEVICES=GPU-f4174f4f-a1b7-c88b-1eea-e8ec6688ecf3 python -m experiments.SEL_L_REFERENCE.eval \
  --model acran \
  --checkpoint-dir local/sel_l_reference_round_v1/runs_v1_1/acran \
  --cache-dir local/sel_l_reference_round_v1/features_v1 \
  --device cuda \
  --out-dir local/sel_l_reference_round_v1/evaluation_v1_1/acran

CUDA_VISIBLE_DEVICES=GPU-f4174f4f-a1b7-c88b-1eea-e8ec6688ecf3 python -m experiments.SEL_L_REFERENCE.eval \
  --model global \
  --checkpoint-dir local/sel_l_reference_round_v1/runs/global \
  --cache-dir local/sel_l_reference_round_v1/features_v1 \
  --device cuda \
  --out-dir local/sel_l_reference_round_v1/evaluation_v1_1/global
```

CPU 复检：

```bash
CUDA_VISIBLE_DEVICES='' python experiments/SEL_L_REFERENCE/tests/test_geometry.py
CUDA_VISIBLE_DEVICES='' python experiments/SEL_L_REFERENCE/tests/test_model.py
CUDA_VISIBLE_DEVICES='' python experiments/SEL_L_REFERENCE/tests/test_metrics_and_cache.py
CUDA_VISIBLE_DEVICES='' python experiments/SEL_L_REFERENCE/tests/test_lmarg_audit.py
CUDA_VISIBLE_DEVICES='' python -m experiments.SEL_L_REFERENCE.audit \
  --out local/sel_l_reference_round_v1/cpu_audit.json
CUDA_VISIBLE_DEVICES='' PYTHONPATH=. python experiments/SEL_L_REFERENCE/lmarg_audit.py \
  --out local/sel_l_reference_round_v1/lmarg_audit.json
sha256sum local/sel_l_reference_round_v1/runs_v1_1/acran/fold_*/fold_*_best.pt
```

下一步：本轮不再启动新 GPU 训练。ACRAN v1.1 已冻结为探索性五折结果；若论文阶段继续，应在用户明确授权后对独立外部队列做一次性冻结验证，不得用 Fold 0 继续调参，不得重训或覆盖 SEL-L。L-MARG、AHEN、HASAR、REF-ID6-SAFE 和 R4 安全化均已判定 NO-GO/INACTIVE，不再激活；若未来要超过两个 GPU 实验，必须先获得用户明确授权并重新核验 GPU 资源。

## 11. 保护与交付说明

- 本轮仅在 GPU 1 启动并完成冻结 SEL-L 特征提取、ACRAN v1.1 五折训练与 OOF、匹配全局基线五折消融，以及第二个 GPU 实验 AHEN Fold 1 单折 Pilot；未触碰 GPU 0/5/6/7 或终止任何既有进程。此后 L-MARG、几何、REF-ID6-SAFE 和 HASAR 均为 CPU-only，未再占用 GPU。
- 未修改任何 SEL-L checkpoint、预测、GT、Fold、Manifest 或原始数据；未读取 Multicenter 442 或 Prospective 411。
- 未提交任何大型 checkpoint、原始图像、病例级 UID、特征缓存或中间 Mask；本地产物均在 `local/sel_l_reference_round_v1/` 与既有 `local/`，受 `.gitignore` 保护。
- 本轮早期结果已在 `reports/experiment_archive_index_v1.md` 与 `docs/project/03_EXPERIMENT_LOG.md` 留下指针；这些共享文件仍包含其他任务的已暂存改动，本次续作不暂存、不覆盖它们，也未解决 `docs/project/README_项目文档索引.md` 的既有冲突。
- 本次续作只提交 `experiments/SEL_L_REFERENCE/config_v1.json` 与 `reports/sel_l_reference_exploration_v1.md` 的状态更新；**不执行 git push**，由用户手动推送。
