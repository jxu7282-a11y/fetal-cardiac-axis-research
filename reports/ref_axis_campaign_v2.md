# REF-AXIS Campaign v2 — 主报告（统一 Hull 复核、候选排重与 HAIL 预注册）

| 项目 | 内容 |
|---|---|
| 日期 | 2026-12-29 创建；2026-12-30 更新至 v2.3 |
| 性质 | Campaign v2 恢复审计 + 候选池与 CPU 预检 + 统一 Hull 复核 + DAMR/AFR/PSF 排重 + HAIL 单折 Pilot 预注册 |
| 数据范围 | Retrospective 621 例及其冻结五折；External 853 只复用已完成 Hull 评价；HAIL Pilot 仅 Retrospective，外部队列不参与新训练、选模或调参 |
| GPU 使用 | 2026-12-30 v2.3 **未占用任何 GPU**；其他会话的 SideHead Spatial / MultiScale 训练未触碰、未中断 |
| 训练 | v2.3 **未启动任何训练**，未修改 checkpoint / GT / Fold / Manifest / 历史预测 |
| 主报告 | 本文件（`reports/ref_axis_campaign_v2.md`） |
| 代码目录 | `experiments/REF_AXIS_CAMPAIGN_V2/` |

> §0–§10 保留各轮在当时冻结边界下的原始状态；§11 是 2026-12-30 恢复后的最新统一状态。

---

## 0. 恢复审计（Phase 0–3）

### 0.1 Git 与远端

| 项目 | 值 |
|---|---|
| 分支 | `main` |
| 本地 HEAD | `87ad7786848e5a8f2571f40f5cebce9ded808d51`（`exp(sel-l-reference): close AHEN pilot and CPU follow-up audits`） |
| `origin/main` | `87ad778…`（`git fetch origin` 后与本地 HEAD 一致；恢复开始时为 `33e3938`，随后远端已包含 `87ad778`） |
| 工作区原有未提交内容 | `M` 3 个文件（`docs/project/03_EXPERIMENT_LOG.md`、`reports/dr_ultrasound_fold0_preflight_v1.md`、`reports/experiment_archive_index_v1.md`）、`UU` 1 个（`docs/project/README_项目文档索引.md` 合并冲突）、若干未跟踪文件（`experiments/SEL_ENC/`、`docs/project/08_EVALUATION_PROTOCOL.md`、多份 `reports/*_v1.md`、`scripts/77_train_dr_ultrasound_folds_parallel.sh`） |
| 本轮是否触碰 | **否**。未执行 pull / merge / rebase / reset / clean / stash；未修改、未暂存、未提交上述文件 |

注意：`docs/project/README_项目文档索引.md` 存在未解决的合并冲突（`UU`），属其他任务遗留，本轮未处理；后续任何提交只暂存本轮文件。

### 0.2 GPU 与训练进程

- `nvidia-smi`：8 张 `NVIDIA H20-3e`，显存均 `13 MiB / 14377 MiB`，GPU 利用率 `0%`，`nvidia-smi --query-compute-apps` 无任何进程。
- `ps`：无任何 Python 训练进程（仅系统 python / vscode-server / label-qa 服务）。
- `tmux` 未安装；`screen -ls` 无 socket；`/tmp` 无 acran 相关文件。
- **结论：服务器当前没有任何训练在跑；ACRAN 没有运行中的进程；也没有 REF-AXIS GPU 作业在跑。**

### 0.3 ACRAN 只读状态审计 → **COMPLETE**

审计对象：`local/sel_l_reference_round_v1/` 下的 ACRAN v1.1 五折训练与 OOF 评价（另一 Codex 负责）。

**训练配置（`experiments/SEL_L_REFERENCE/config_v1.json`）：** `epochs=80`，`patience=12`（early stopping），`batch_size=16`，`lr=1e-3`，`weight_decay=0.01`，`seed=42`，884,227 参数；外层 Fold 0–4，内层选模 fold 偏移 +1。

| Fold | inner val | epochs_run | best_epoch | 停止原因 | checkpoint | SHA256（实测 = 日志 = GitHub 报告） | 外层 Ref MAE（ACRAN vs B0） | 外层 Full MAE（ACRAN vs B0） |
|---:|---:|---:|---:|---|---|---|---:|---:|
| 0 | 1 | 23 | 11 | early stop（11+12=23） | `local/sel_l_reference_round_v1/runs_v1_1/acran/fold_0/fold_0_best.pt` | `793a29512eaab9d06f8557885ae62402b5202cbb5814af704cf72b25ec1441ab` | 2.2864 vs 2.2109 | 3.1525 vs 3.0884 |
| 1 | 2 | 25 | 13 | early stop（13+12=25） | `…/fold_1/fold_1_best.pt` | `453d0cbafbe4a75a9ea0dd999a1490eca3eaf54872e437ac9d748a050017ce2e` | 2.1860 vs 2.3707 | 2.7996 vs 2.8873 |
| 2 | 3 | 22 | 10 | early stop（10+12=22） | `…/fold_2/fold_2_best.pt` | `80bed00f62c8bc8775341459ed178ea82a27b7cf8a05f8088471d615e2f2e655` | 2.2929 vs 2.5154 | 2.6716 vs 2.7192 |
| 3 | 4 | 14 | 2 | early stop（2+12=14） | `…/fold_3/fold_3_best.pt` | `afc8f6199e02f150bac19225dc16f7332562b84c45a1c5effa98b616a0b056b3` | 2.7110 vs 2.7053 | 2.8832 vs 3.0100 |
| 4 | 0 | 22 | 10 | early stop（10+12=22） | `…/fold_4/fold_4_best.pt` | `64e02269ee3ee4d4f127c16b847ffa8f44844302f3f833c20a057bca0ef5773a` | 2.6818 vs 2.8212 | 2.8526 vs 2.9885 |

**退出状态判定：**

- 5 个 fold 日志（`local/sel_l_reference_round_v1/logs/acran_v1_1_fold{0..4}_80ep.log`）各仅含一条完整 JSON 汇总，无 `Traceback` / `Exception` / `error`（grep 计数均为 0）。
- 每个 fold 的 `epochs_run` **恰好等于** `best_epoch + patience`，与 early stopping 终止条件完全一致；说明训练是正常提前停止，而不是被截断或崩溃。
- 每个 fold 都写出了 `fold_*_summary.json`、`fold_*_history.csv`、`fold_*_outer_case_level.csv`（125/124/124/124/124 = 621 行）和 `fold_*_best.pt`。
- `torch.load(map_location="cpu")` 校验 5 个 checkpoint 均可加载，内部 `epoch` 与 best_epoch 一致（11/13/10/2/10）。
- 日志中**没有**显式 `END rc=0` 标记（当时由驱动脚本起进程，未落 rc 文件）；结合上述证据判定为正常完成。

**五折 OOF 评价：已完成**

- `local/sel_l_reference_round_v1/evaluation_v1_1/acran/summary.json`：`complete_five_fold_oof: true`，`n_cases: 621`，`n_unique_uids: 621`，`bootstrap_n: 10000`，`bootstrap_seed: 42`；
- 文件齐全：`case_level.csv`（622 行 = 621 例 + 表头）、`metrics_by_scope.csv`、`paired_bootstrap.csv`、`summary.json`（均在 02:21 生成）。
- 汇总指标（combined）：ACRAN Reference MAE `2.4314°` vs SEL-L+B0 `2.5242°`（Δ `−0.0928°`，95% CI `[−0.1698, −0.0155]`）；Full Angle `2.8729°` vs `2.9392°`（Δ `−0.0663°`，CI `[−0.1462, +0.0136]`）；Card 冻结 `2.4183°`；有效 Ref 621/621、Full 616/621。

**与 GitHub 已有 ACRAN v1.1 报告的关系：**

- `git show origin/main:reports/sel_l_reference_exploration_v1.md` 中的 checkpoint 路径与 5 个 SHA256 **与本轮实测完全一致**。
- 该报告由提交 `a35b0db`（2026-12-29 02:31）引入、`87ad778`（12:43）更新。
- 因此**本地这套 `runs_v1_1/acran` + `evaluation_v1_1/acran` 就是 GitHub 报告记载的那次 ACRAN v1.1 五折**，不存在“另行启动、尚未记录的新 ACRAN 训练”。
- 另有一个更早的 Fold 0 pilot（`runs/acran/fold_0/fold_0_best.pt`，epochs 17 / best 5，SHA `e34545e3be1ff6ec10b90e145ff585ab9c3abcaed04ea019843320ae90ecbed7`），已被五折运行取代，仅作历史记录保留。

**最终分类：`COMPLETE`** — 五折训练、checkpoint、OOF 评价全部完成；无需续训、无残留进程、无未完成任务。未修改任何 ACRAN 文件。

### 0.4 恢复出的 REF-AXIS 进度表（Phase 3）

| 工作 | 状态 | 证据 | 下一步 |
|---|---|---|---|
| GitHub 审计 | 已完成 | `git fetch`；HEAD=`87ad778`；origin/main=`87ad778`；工作区脏文件属其他任务 | 只暂存本轮文件 |
| 历史实验排重 | 已完成 | `reports/ref_research_v2_historical_audit_and_roadmap_v1.md`；本报告 §2 | 只按 §2 排重表执行 |
| 文献检索 | 已完成（v1）；v2 新机制核验 未开始 | `reports/reference_axis_transfer_reassessment_literature_review_v1.md`（16 条 DOI 已核验）；本报告 §3 引用 | 对 §3 中标注“待核验”的条目逐条核验 DOI/官方实现 |
| 候选方法池 | 进行中（本轮新增 v2 池，见 §3，11 个可评估 + 2 个排除） | 本报告 §3 | 从 §3 排序前 2 项开始 CPU 预检 |
| CPU 预检 | 进行中：UAF-Ref（§4）与 DHV-Ref（§4.1）均已完成并 NO-GO | `cpu_preflight_uaf.py`、`cpu_probe_dhv.py`；`local/ref_axis_campaign_v2/*.json` | EVD-Ref 不确定性判别性预检（§5 第 3 步） |
| 模型实现 | 未开始（v2 新模块）；v1 已实现的 ACRAN/Global 已归档 | `experiments/SEL_L_REFERENCE/model.py` | 待 CPU 预检通过后实现 |
| GPU Pilot | 未开始（v2）；ACRAN/AHEN 已完成 | 无进程、GPU 空闲 | 需 CPU 预检通过且用户授权 |
| 五折评价 | 未开始（v2）；ACRAN 五折已完成 | 见 §0.3 | 新候选 pilot 通过后冻结五折 |
| 综合评价 | 未开始 | — | 全候选池结束后统一汇总 |

---

## 1. 继承的既有结论（不得重复做）

- **ACRAN v1.1**：`EXPLORATORY_FIVEFOLD_POSITIVE` —— Reference `2.4314°` vs B0 `2.5242°`（CI 不含 0）；Full `2.8729°` vs `2.9392°`（CI 跨 0）；Card 冻结。五折 checkpoint SHA 见 §0.3。
- **已判定 NO-GO / INACTIVE**：L-MARG（学习选择未超过固定 hull）、AHEN（单折 pilot 外层恶化）、HASAR（过拟合）、REF-ID6-SAFE（Retrospective 上 0 例激活）、COMPONENT_MIL（无自然 hard-hijack 负例）、几何残差学习（Ridge/RF/ET 均不如常数偏置）、hull+ACRAN 固定权重融合（CI 跨 0）、R4 安全化、形状轴/肋骨/对称性/Card 关系探针。
- **历史全量 NO-GO**：M1/M1.1、JT-C/JT-J/Balanced、Side Head/Loss、ID1Heatmap、ID1-CENTROID、ID6 Residual Head、ID6 Boundary Loss、ID6 ACM/HNFP/MSBNP、Ridge residual、REF-P0、REF-CARE、M3（前瞻有伤害）、R1/R2/R3/R4、G1、FP-HN1、N1。
- **数据/评价协议冻结**：Retrospective 621 五折；`manual_ref_axis` 仅训练监督；`manual_full_angle` 仅评价；不使用 GT 推理；早孕 ID1=胸椎、ID6=胸腔；配对 Bootstrap 10,000 / seed 42 / 95% CI；评价同时报告 Ref MAE、Card MAE、Full MAE、MedAE、P95、严重误差率、有效输出率、改善/恶化例数。

---

## 2. 历史排重表（换名重复判定用）

| 历史方法 | 机制关键词 | 排重判定 |
|---|---|---|
| M1 / M1.1 | 全局池化角度头（1×1/4×4） | 任何“全局池化→角度回归”均视为重复 |
| JT-C | 双 decoder 联合训练 | 跨孕周联合目标重复 |
| Side Head | 左右侧辅助监督 | 辅助头监督重复 |
| ID1Heatmap / ID1-CENTROID | 质心/热图位置监督 | 质心/热图监督重复 |
| ID6 Residual / Boundary | 残差头、边界损失 | 残差回归/边界损失重复 |
| Ridge residual | 几何特征→角度残差线性模型 | 特征线性残差重复 |
| REF-P0 | 中孕深度特征可迁移性 | 中孕特征迁移重复 |
| REF-CARE | 合成 hard-negative 负样本训练 | 合成负样本重复 |
| M3 | 心脏锚点连通域选择（ID1+ID6） | 锚点选岛重复 |
| L-MARG | 学习式锚点选择/融合 | 学习锚点选择重复 |
| ACRAN | 点级对应 + B0 锚定偏差投票 | 对应投票机制已占 |
| AHEN | 多尺度方向证据 + Hough/投票 | 多尺度 Hough 投票已判 NO-GO |
| COMPONENT_MIL | 组件级 MIL | 组件级 MIL 已判 NO-GO |
| R1–R4 | 几何候选（面积/边界/外接/全前景质心） | 几何中心变体重复 |

---

## 3. REF-AXIS Campaign v2 候选池（11 个可评估 + 2 个排除）

按任务要求覆盖四类机制。**“历史差异”是本表的核心**：只有机制层面不同于 §2 才可进入评估。

### 3.1 局部解剖形态和边界特征学习

| # | 候选 | 论文依据 | 机制摘要 | 与历史的实质差异 | 数据/监督 | 成本 | 判定 |
|---|---|---|---|---|---|---|---|
| V1 | **SCP-Ref**（Star-convex polar shape descriptor） | Schmidt et al., MICCAI 2018（StarDist, arXiv:1806.03535） | 对 ID1/ID6 学习径向轮廓（极坐标距离回归），由轮廓导出稳健中心/方向与置信度 | 历史用固定的 PCA/OBB/hull/skeleton 中心（未学习）或 8×8 网格；不学习轮廓形状 | 仅用预测 Mask 字节与病例级角度 | 低（~0.3M 参数） | 候选 |
| V2 | **MA-Ref**（learned medial-axis representation） | Siddiqi & Pizer 2008, DOI 10.1007/978-1-4020-8658-8 | 学习胸腔中轴/中面表示，替代质心连线 | 历史只做固定骨架质心（4.72°，NO-GO），未学习中轴 | 需独立医生单轴 GT 验证；当前缺 | 中 | **暂缓（数据前提不满足）** |
| V3 | **OBB-DS**（anatomy-frame deformable sampling） | Ding et al., CVPR 2019（RoI Transformer, arXiv:1812.02784）；Han et al., TGRS 2021（S²A-Net） | 以预测 ID6 OBB 定义采样坐标系，学习局部特征采样位置 | 历史 OBB 只做后处理；本候选把解剖坐标系作为特征读取坐标 | 预测 Mask 可算 OBB | 中 | 候选（需与 ACRAN 采样比较） |

### 3.2 多尺度空间关系学习

| # | 候选 | 论文依据 | 机制摘要 | 与历史的实质差异 | 数据/监督 | 成本 | 判定 |
|---|---|---|---|---|---|---|---|
| V4 | **MSDA-Ref**（multi-scale deformable attention） | Zhu et al., ICLR 2021（Deformable DETR, arXiv:2010.04159） | 以解剖结构 token 为 query，在 decoder 多尺度特征上做可变形注意力，回归参考轴 | 历史 ACRAN 用固定 64 点 + 跨结构 cross-attention；本候选为可学习空间采样 + 多尺度 | 冻结 SEL-L 特征 | 中（+~0.6M） | 候选 |
| V5 | **STR-Ref**（Set Transformer with anatomical tokens） | Lee et al., ICML 2019（Set Transformer, arXiv:1810.00825） | 将 7 类结构组件/区域作为集合 token，做置换不变自注意力，输出参考轴 | 历史 ACRAN 只对 ID1/ID6 两组点做 cross-attention；无全解剖集合上下文 | 冻结 SEL-L 特征 | 中 | 候选 |
| V6 | **RRG-Ref**（region relation graph） | Scarselli et al. 2009；Santoro et al. 2017 | 6 区域描述子+相对位置做图消息传递 | **与 Card 轮 RRG 机制相同**（仅目标换为 Reference） | — | 中 | **排除（换名重复）** |

### 3.3 解剖结构条件化方向学习

| # | 候选 | 论文依据 | 机制摘要 | 与历史的实质差异 | 数据/监督 | 成本 | 判定 |
|---|---|---|---|---|---|---|---|
| V7 | **DHV-Ref**（Deep Hough line voting） | Han et al., TPAMI 2021（Deep Hough Transform for Semantic Line Detection, arXiv:2003.04838） | 在 decoder 特征上预测密集方向/偏移场，经可微 Hough 累积到 (θ,ρ) 空间取期望 | ACRAN 投票的是“跨结构点对应偏差”；DHV-Ref 不依赖 ID1–ID6 配对，直接对线参数空间投票 | 冻结 SEL-L 特征 + 预测 Mask | 低（+~0.3M） | **固定探针 NO-GO（§4.1）；不实现网络** |
| V8 | **HARM-Ref**（harmonic/orientation-equivariant features） | Worrall et al., CVPR 2017（Harmonic Networks, arXiv:1612.04604） | 用角度谐波（order-2）等变卷积/特征表示学习轴向 | 历史 D4 是离散 4 旋转几何实验（NO-GO）；本候选为连续谐波等变、可学习、作用于特征 | 冻结 SEL-L 特征 | 中 | 候选 |
| V9 | **ORF-Ref**（oriented response / active rotating filters） | Zhou et al., CVPR 2017（ORN, arXiv:1701.01833）；Jeon & Kim, CVPR 2017（ARF） | 方向选择性卷积核实现旋转鲁棒的方向表征 | 同上，为 ORN/ARF 路线而非 D4 离散群 | 冻结 SEL-L 特征 | 中 | 候选（与 V8 二选一） |
| V10 | **AHD-Ref**（angular hypothesis distribution） | 离散角度假设分布（受 Hough/方向 bin 启发） | K=36 个轴向 bin 分布，取期望方向 | **与 Card 轮 AHD 同机制** | — | 低 | **排除（换名重复）** |

### 3.4 不确定性感知的信息融合

| # | 候选 | 论文依据 | 机制摘要 | 与历史的实质差异 | 数据/监督 | 成本 | 判定 |
|---|---|---|---|---|---|---|---|
| V11 | **UAF-Ref**（uncertainty-aware fusion） | Prokudin et al., ECCV 2018（Deep Directional Statistics, arXiv:1803.01795）；Kendall & Gal, CVPR 2017（arXiv:1703.04977） | 几何先验（B0/hull）与学习修正分支各输出精度/方差，按预测精度融合 | 历史固定权重融合 `hull+α·δ` 已失败（CI 跨 0）；本候选为**逐病例学习式精度融合** | 已有 ACRAN OOF + 几何 | 低（CPU 可先验） | **已做 CPU 预检 → 见 §4，NO-GO（简单门控）** |
| V12 | **EVD-Ref**（evidential regression） | Amini et al., NeurIPS 2020（arXiv:1910.02600） | 输出角度+证据量，可校准不确定性并支持弃权（有效输出率保护） | 历史所有方法均为确定性回归，未建模不确定性与弃权 | 仅 manual_ref_axis | 低 | 候选（可与 V11 合并评估） |
| V13 | **MDN-Ref**（mixture of von Mises） | Bishop 1994（Mixture Density Networks）；Fisher & Lee 1992 | 预测混合 von Mises 角度分布，处理多峰歧义 | 历史均为单峰回归 | 仅 manual_ref_axis | 低 | 候选（低优先） |

### 3.5 排序（本报告建议）

1. **DHV-Ref（V7）** — 机制最新、成本最低、可与 ACRAN 形成互补；先做 CPU 可学习性/几何证伪。
2. **UAF-Ref（V11）+ EVD-Ref（V12）** — 唯一直接利用 ACRAN 已观测异质性（332 改善 / 289 恶化）的方向；但 §4 已显示“仅靠轴间分歧”的门控无效，需新的不确定性信号。
3. **MSDA-Ref（V4）** — 多尺度空间关系，成本中等。
4. **HARM-Ref / ORF-Ref（V8/V9）** — 方向等变特征，与 D4 历史不同但相近，需先排除“换名”质疑。
5. **SCP-Ref（V1）/ OBB-DS（V3）/ STR-Ref（V5）/ MDN-Ref（V13）** — 次优。
6. MA-Ref（V2）暂缓（缺独立医生单轴 GT）；V6、V10 排除（换名重复）。

---

## 4. 本轮 CPU 预检：UAF-Ref（不做 GPU 开销）

**脚本：** `experiments/REF_AXIS_CAMPAIGN_V2/cpu_preflight_uaf.py`
**输入（只读）：** `local/sel_l_reference_round_v1/geometry_explore/hull_acran_combo.csv`（621 例，冻结 SEL-L 预测 Mask 的 hull 几何 + ACRAN v1.1 OOF）
**输出：** `local/ref_axis_campaign_v2/uaf_ref_preflight.json`

| 方法 | Reference MAE | MedAE | P95 | >10° |
|---|---:|---:|---:|---:|
| SEL-L + B0 | 2.5242° | 1.8736° | 5.9421° | 5/621 |
| hull centroid（几何先验） | 2.2677° | 1.6969° | 5.5712° | 6/621 |
| SEL-L + ACRAN v1.1 | 2.4314° | 1.8963° | 5.3882° | 5/621 |
| **Oracle min(hull, ACRAN)**（上界，非可用方法） | **1.9106°** | 1.2483° | 4.8530° | 4/621 |
| 简单分歧门控（T=1.0°，诊断） | 2.2486° | 1.6149° | 5.6535° | 6/621 |
| 5-fold 交叉拟合 Logistic 门控（诊断） | 2.2704° | 1.7733° | 5.5411° | 6/621 |

- **胜出统计：** ACRAN 优于 hull 289/621（46.5%），hull 优于 ACRAN 332/621（53.5%）。
- **上界头部空间：** oracle 门控相对 hull 仅 `−0.3571°`，相对 ACRAN `−0.5208°`。
- **简单分歧门控 vs hull：** Δ `−0.0191°`，95% CI `[−0.0509, +0.0119]`（跨 0）；改善 198 / 恶化 172。
- **5-fold Logistic 门控 vs hull：** Δ `+0.0027°`，95% CI `[−0.0260, +0.0313]`（跨 0）；改善 133 / 恶化 125 / 持平 363。
- **结论：** 仅凭现有轴间几何量（分歧、相对 B0/Card 的差）**无法**学到稳定优于 hull 的门控；UAF-Ref 若继续，必须由深度分支输出**新的逐病例不确定性信号**（如 von Mises 精度 / evidential 证据量），不能只用后处理几何特征。
- **判定：** UAF-Ref 的“几何门控”版本 **NO-GO（CPU 预检）**；`EVD-Ref/MDN-Ref` 形式仍可作为下一候选，但需先证明其不确定性可区分“ACRAN 更好 vs hull 更好”的病例。


### 4.1 DHV-Ref 固定方向场 CPU 证伪探针（2026-12-29 执行 → **NO-GO**）

**脚本：** `experiments/REF_AXIS_CAMPAIGN_V2/cpu_probe_dhv.py`（固定几何方向场，无学习参数，推理不使用 GT）
**输入：** Retrospective 621 冻结 SEL-L 预测 Mask；UID 与有效集合与冻结 hull 表逐例一致（621/621）
**输出：** `local/ref_axis_campaign_v2/dhv_ref_probe.json`、`local/ref_axis_campaign_v2/dhv_ref_cases.csv`
**预声明主探针：** E1 = ID6 边界法向投票，以椎体质心为权心（σ = 0.25·R6，R6 = √(A6/π)）；E2（全边界法向投票）与 E3（ID6 中轴骨架近椎体端切向）为预声明敏感性对照，均不参与通过判定。

| 估计器 | Ref MAE | MedAE | P95 | 有效 | >10° | Full MAE (N=616) | vs hull Δ [95% CI] | 改善/恶化 |
|---|---:|---:|---:|---:|---:|---:|---|---|---|
| 冻结 hull-centroid（基准） | 2.2677° | 1.6969° | 5.5712° | 621/621 | 6 | 2.7659° | — | — |
| **E1 后壁法向投票（主探针）** | **4.3012°** | 3.4909° | 10.7625° | 621/621 | 38 | 4.6525° | **+2.0335 [1.7355, 2.3441]** | 170 / 451 |
| E2 全边界法向投票（敏感性） | 23.4787° | 16.4398° | 73.7413° | 621/621 | 425 | 17.7096° | +21.2110 [19.5314, 22.9696] | 45 / 576 |
| E3 中轴骨架切向（敏感性） | 52.2216° | 78.1202° | 89.1200° | 621/621 | 478 | 12.8634° | +49.9539 [47.0337, 52.8581] | 29 / 592 |

- **逐折一致性：** E1 在全部 5 折均劣于 hull（E1/hull MAE：Fold0 4.5546/2.0023、Fold1 3.3384/2.0157、Fold2 3.7271/2.3770、Fold3 4.8079/2.4419、Fold4 5.0759/2.5038；E1 胜出例数 34/41/41/25/29）。
- **独立性诊断：** E1 与 hull 的 |误差| Spearman ρ = 0.107，signed error ρ = 0.315 —— 方向场分量与质心几何**并非完全冗余**；但 E1 仅在 170/621（27.4%）例优于 hull，绝对误差过大。
- **互补性上界（oracle，仅诊断、不可部署）：** min(hull, E1) MAE = 1.8005°（MedAE 1.2552°，P95 4.4713°，>10° 4 例）；预声明等权 blend（hull+E1 轴向平均）= 2.7570°（反而更差）。上界空间存在，但固定方向场无法以任何固定形式利用。
- **机制审计摘要：** 后壁法向只刻画局部胸壁朝向，与“胸腔→椎体连线”的角度定义并不一致；固定方向场含有与质心独立的分量，但其绝对误差（4.30°）远大于质心几何（2.27°），不能作为独立方向估计使用。可学习方向场此前已由 ACRAN（点级对应投票，正向）与 AHEN（多尺度方向证据+Hough，NO-GO）两次检验，本探针不再支持任何固定/换名版本。
- **判定：NO-GO（预注册停止条件触发）** —— E1 的 4.3012° 未优于 hull 2.2677°；不实现 DHV-Ref 网络、不启动 Fold pilot、不占用 GPU。
- **测试：** `experiments/REF_AXIS_CAMPAIGN_V2/tests/test_dhv_probe.py`，8/8 通过（边界法向、旋转条带方向恢复、后壁投票、中轴切向、空成分 NaN、配对 Bootstrap 有效交集）。

## 5. 下一步（预注册，按顺序）

1. ~~DHV-Ref CPU 证伪探针~~ → **已执行，NO-GO（§4.1）**：E1 4.3012° vs hull 2.2677°，停止条件触发；不实现网络、不占 GPU。
2. ~~UAF-Ref 几何门控~~ → **已执行，NO-GO（§4）**：oracle 上界 −0.357° 但简单/Logistic 门控 CI 跨 0，未超过 hull。
3. **EVD-Ref 的不确定性判别性预检（CPU，下一步）：** 用现有 ACRAN 输出/特征检验是否存在可区分“ACRAN 优于 hull vs hull 优于 ACRAN”的逐病例信号；无信号则 EVD/MDN 同族不再进入训练。
4. **若第 3 步有信号：** 实现最小 EVD-Ref 只读模块 + 单元测试 + Fold 1 内层/外层 pilot（GPU 1，≤80 epoch，patience 12），外层同时保护 Reference 与 Full 才扩五折。
5. **其他候选（MSDA-Ref V4 / HARM-Ref V8 / SCP-Ref V1）** 仅在上述路线终止且有明确新机制假设时启动，且每个候选必须先 CPU 证伪、再决定是否实现。
6. **外部封存保持**：Multicenter 442 与 Prospective 411 继续不访问；所有新候选只用 Retrospective 621。
7. **与 SEL-L + Skeleton-mid 的组合**：所有候选最终评价必须报告与 SEL-L + Skeleton-mid 的组合结果（Final 评价沿用冻结协议）。

**预注册门槛（沿用项目既有规矩）：**
- 外层 Fold 必须同时满足：Reference MAE 改善且 95% CI 不含 0（或至少方向一致并具有头部空间证据）；Full Angle 不显著恶化；有效输出率不下降；>10°/>20° 严重误差不增加。
- 主指标：Reference MAE；次指标：Card MAE（冻结不变）、Full Angle MAE、MedAE、P95、严重误差率、有效输出率、配对 Bootstrap（10,000，seed 42）、改善/恶化例数。
- 不得用外层验证结果做模型选择；不得用 GT 作为推理输入；不得重新生成或修改 Fold / Manifest。

---

## 6. 复现与下一步命令

当前 CPU 预检（已运行，无 GPU）：

```bash
CUDA_VISIBLE_DEVICES='' PYTHONPATH=. python3 experiments/REF_AXIS_CAMPAIGN_V2/cpu_preflight_uaf.py
CUDA_VISIBLE_DEVICES='' PYTHONPATH=. python3 experiments/REF_AXIS_CAMPAIGN_V2/cpu_probe_dhv.py
CUDA_VISIBLE_DEVICES='' PYTHONPATH=. python3 experiments/REF_AXIS_CAMPAIGN_V2/tests/test_dhv_probe.py
```

ACRAN 审计复核（只读）：

```bash
sha256sum local/sel_l_reference_round_v1/runs_v1_1/acran/fold_*/fold_*_best.pt
python3 -c "import json;d=json.load(open('local/sel_l_reference_round_v1/evaluation_v1_1/acran/summary.json'));print(d['complete_five_fold_oof'],d['n_cases'],d['bootstrap_n'],d['bootstrap_seed'])"
```

下一次 GPU 使用前必须先检查（避免打扰其他任务）：

```bash
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
nvidia-smi --query-compute-apps=pid,process_name,used_memory,gpu_uuid --format=csv,noheader
ps -eo pid,etime,%cpu,cmd | grep -E "python.*train" | grep -v grep
```

---

## 7. 本轮新增文件

| 文件 | 说明 |
|---|---|
| `reports/ref_axis_campaign_v2.md` | 本报告（唯一主报告） |
| `experiments/REF_AXIS_CAMPAIGN_V2/__init__.py` | 包初始化 |
| `experiments/REF_AXIS_CAMPAIGN_V2/cpu_preflight_uaf.py` | UAF-Ref CPU 预检脚本 |
| `experiments/REF_AXIS_CAMPAIGN_V2/cpu_probe_dhv.py` | DHV-Ref 固定方向场 CPU 证伪探针 |
| `experiments/REF_AXIS_CAMPAIGN_V2/tests/test_dhv_probe.py` | 探针单元测试（8 项） |
| `experiments/REF_AXIS_CAMPAIGN_V2/campaign_state.json` | 机读状态（恢复用） |
| `local/ref_axis_campaign_v2/uaf_ref_preflight.json` | UAF-Ref 预检结果（gitignored local） |
| `local/ref_axis_campaign_v2/dhv_ref_probe.json` | DHV-Ref 预检结果（gitignored local） |
| `local/ref_axis_campaign_v2/dhv_ref_cases.csv` | DHV-Ref 病例级结果（gitignored local） |

## 8. 保护声明

- 未修改任何原始数据、GT、Fold、Manifest、checkpoint、历史预测、训练日志或评价结果。
- 未触碰 ACRAN 的任何文件；未重启、未终止、未覆盖、未重复训练 ACRAN。
- 未占用 GPU；未启动任何训练；未访问 Multicenter / Prospective。
- 未处理工作区中其他任务的未提交/冲突文件；本轮仅暂存并提交本报告与 `experiments/REF_AXIS_CAMPAIGN_V2/` 文件；未 push。

---

## 9. Campaign v2.1：双会话协调、统一候选登记与 R1–R4 新候选（2026-12-29 追加）

### 9.1 双会话协调（统一 Campaign ID：REF-AXIS-CAMPAIGN-V2）

| 项目 | 会话 A（Campaign v2） | 会话 B（本会话，Campaign v2.1） |
|---|---|---|
| 分支 / 工作区 | `ref-axis-campaign-v2-parallel`，worktree `local/worktrees/ref_axis_campaign_v2_parallel` | `main`，`/data5/xjx/zaoyun/data/project1` |
| 截至 2026-12-29 17:00 的状态 | worktree 于 16:40–16:49 建立（含 6 个 local 软链接），**无实验文件、无新提交、无锁** | 已建立登记表与锁；本轮完成 V14 CPU 预检 |
| 统一登记 | `local/ref_axis_campaign_v2/session_registry/registry.json` | 同左 |
| 锁机制 | `local/ref_axis_campaign_v2/session_registry/locks/<CandidateID>.lock/`（`mkdir` 原子认领） | 已认领 `V14-REG-Ref.lock` |

- **Git 状态**：`HEAD = origin/main = f90f448`（与恢复时一致）；本会话此前两个提交 `fa7821b`、`f90f448` 已在 `origin/main`。工作区其他任务的 `M`/`UU`（`docs/project/README_项目文档索引.md`）保持原样。
- **GPU 状态（启动前复核）**：8×H20-3e 全部空闲（13 MiB / 0%），`nvidia-smi --query-compute-apps` 无进程；`ps` 无训练进程；无 tmux/screen 会话。
- **跨会话观察**：会话 A 于 17:09–17:42 在其 worktree 中新建 DAMR-Ref（多尺度可变形注意力 + 双潜锚点，V4 的落地实现）；登记表已将 V4 归属改为 A、状态 CPU_PREFLIGHT，B 不重复该机制。双方 `local/ref_axis_campaign_v2` 已通过软链接共享同一 registry/locks。
- **协调规则**：同一候选只由认领会话实现与实验；共享文件（本报告、`campaign_state.json`）写入前先检查 `git status`/锁；GPU 启动前必须重新核对；最多 4 张物理 GPU；不得终止/修改其他进程。

### 9.2 统一候选登记表（摘要；完整字段见 `registry.json`）

| Candidate ID | Method | Mechanism | Owner | Status | Git commit | Report | GPU | Conclusion |
|---|---|---|---|---|---|---|---|---|
| HIST-ACRAN | ACRAN v1.1 | B0 锚定点对应偏差投票 | history | POSITIVE（探索性） | a35b0db | `reports/sel_l_reference_exploration_v1.md` | GPU 1 | Ref 2.4314 vs B0 2.5242；仍差于 hull 2.2677 |
| HIST-AHEN | AHEN | 多尺度方向证据 + Hough 投票 | history | NO-GO | 87ad778 | 同上 | GPU 1 | Fold1 Ref 2.5888 vs 2.3707 |
| HIST-LMARG | L-MARG | 学习式锚点选择 | history | NO-GO | 621c6bf | 同上 | CPU | 2.2834 vs hull 2.2677 |
| HIST-HASAR | HASAR | hull 锚定点集自注意力 | history | NO-GO | 87ad778 | 同上 | CPU | 外层过拟合 |
| HIST-REFID6SAFE | REF-ID6-SAFE | 心脏锚点选岛 | history | NO-GO | 87ad778 | 同上 | CPU | 0/621 激活 |
| HIST-COMPONENT-MIL | COMPONENT_MIL | 组件级 MIL | history | NO-GO | 87ad778 | 同上 | CPU | 无自然 hard-hijack 负例 |
| HIST-GEOM | M1/M1.1、R1–R4、G1、ID1/ID6 头、Side Head、Ridge、REF-P0、REF-CARE、M3 | 历史几何/辅助头/迁移 | history | NO-GO | pre-campaign | `reports/ref_research_v2_historical_audit_and_roadmap_v1.md` | mixed | 全部关闭 |
| V7-DHV-Ref | DHV-Ref | 固定边界法向/中轴切向投票 | B | NO-GO | f90f448 | 本报告 §4.1 | 无（CPU） | E1 4.3012 vs hull 2.2677 |
| V11-UAF-Ref | UAF-Ref | hull↔ACRAN 不确定性门控 | B | NO-GO | fa7821b | 本报告 §4 | 无（CPU） | 门控 CI 跨 0 |
| V1-SCP-Ref | SCP-Ref | 星凸极坐标形状描述子 | 未认领 | SEARCHING | — | 本报告 §3.1 | — | — |
| V2-MA-Ref | MA-Ref | 学习式中轴表示 | 未认领 | SEARCHING（受阻） | — | 本报告 §3.1 | — | 缺独立医生单轴 GT |
| V3-OBB-DS | OBB-DS | 解剖坐标系可变形采样 | 未认领 | SEARCHING | — | 本报告 §3.1 | — | — |
| V4-MSDA-Ref | MSDA-Ref → **DAMR-Ref（会话 A）** | 多尺度可变形注意力 + 双潜锚点（零位移=B0） | **A** | **CPU_PREFLIGHT**（A 工作区 17:09–17:42 已建 damr_*.py） | 未提交 | 本报告 §3.2 | 尚未 | A 实现中；B 不重复 |
| V5-STR-Ref | STR-Ref | 7 类解剖 token Set Transformer | 未认领 | SEARCHING | — | 本报告 §3.2 | — | — |
| V12-EVD-Ref | EVD-Ref | 证据回归 + 弃权 | 未认领 | SEARCHING | — | 本报告 §3.4 | — | — |
| V13-MDN-Ref | MDN-Ref | von Mises 混合分布 | 未认领 | SEARCHING | — | 本报告 §3.4 | — | — |
| V6-RRG-Ref | RRG-Ref | 区域关系图 | excluded | NO-GO | — | 本报告 §3.2 | — | 与 Card 轮 RRG 同机制 |
| V10-AHD-Ref | AHD-Ref | 角度假设分布 | excluded | NO-GO | — | 本报告 §3.3 | — | 与 Card 轮 AHD 同机制 |
| **V14-REG-Ref** | **REG-Ref（R1）** | **旋转等变解剖表征（C8/E(2) steerable + 双角度等变头 + 旋转一致性损失）** | **B** | **CPU_PREFLIGHT（本轮完成预检）** | 本轮提交 | 本报告 §9.3–9.4 | 无 | 见 §9.4 |
| V15-DSS-Ref | DSS-Ref（R2） | 双结构轮廓频谱（可学习 Fourier 描述子） | 未认领 | SEARCHING | — | 本报告 §9.3 | — | — |
| V16-CGE-Ref | CGE-Ref（R3） | 轮廓点图 E(2)/C8 等变消息传递 | 未认领 | SEARCHING | — | 本报告 §9.3 | — | — |
| V17-SCM-Ref | SCM-Ref（R4） | 频谱形状编码条件化调制 SEL-L 特征 | 未认领 | SEARCHING | — | 本报告 §9.3 | — | 需与 Card 轮 FiLM 排重 |
| V18-OAL-Ref | OAL-Ref（R4） | 局部→全局方向感知池化（等变角直方图） | 未认领 | SEARCHING | — | 本报告 §9.3 | — | — |

### 9.3 R1–R4 新候选（机制、差异与最小证伪）

| ID | 论文依据 | 核心数学机制 | 网络结构 | 输入 → 输出 | 监督 | 与历史差异 | 失败风险 | 最小证伪实验 |
|---|---|---|---|---|---|---|---|---|
| **V14 REG-Ref（R1）** | Cohen & Welling, ICML 2016（arXiv:1602.07576）；Weiler & Cesa, NeurIPS 2019（arXiv:1911.08251）；Worrall et al., CVPR 2017（arXiv:1612.04604）；Cesa et al., ICLR 2022（escnn） | 对 C8/E(2) 群的等变卷积特征；轴角度 α→α+θ 时双角度向量 v=(cos2α, sin2α)→R(2θ)v；训练加入旋转一致性 | SEL-L decoder 特征 + 预测 Mask → C8 steerable 卷积（群正则表示）→ 空间池化 → 双角度等变头 | 图像/特征+Mask → 2 维双角度向量 | 仅 `manual_ref_axis`（+ 旋转一致性正则，无额外标注） | **历史 D4 是冻结 E0 的 test-time 变换集成**（非等变网络）；ACRAN 是点对应投票；HARM/ORF 并入本候选 | 45° 核插值误差；ID1 小目标；621 例过拟合；等变约束降低表达力 | 先在 CPU 验证角度/群等变约定（已做，§9.4），再 Fold1 内层/外层 pilot 对比同参数量非等变基线 |
| **V15 DSS-Ref（R2）** | Zahn & Roskies, IEEE Trans. Comput. 1972（DOI 10.1109/TC.1972.5008974）；Belongie et al., TPAMI 2002（Shape Context） | 轮廓复数 Fourier 描述子（幅度旋转不变、相位携带朝向）→ 可学习形状编码器；两结构编码器 + 融合 | 轮廓采样 → FD 序列 → 1D 卷积/注意力编码 → 与 SEL-L 特征融合 → 双角度头 | 预测 Mask 轮廓 + 特征 → 双角度 | 仅 `manual_ref_axis` | Card 轮 Fourier M02/M03 是固定几何公式（Card 轴）；M04/M05 是边界/弦投影；本候选为可学习双结构频谱表征 | 轮廓噪声/断裂；FD 截断阶数选择；可能与固定几何强相关 | CPU：FD 描述子重建误差 + 与 target 的互信息/线性探针；通过才实现网络 |
| **V16 CGE-Ref（R3）** | Satorras et al., ICML 2021（EGNN, arXiv:2102.09844）；Deng et al., CVPR 2021（Vector Neurons） | 以 ID1/ID6 轮廓点为图节点，E(2)/C8 等变消息传递，输出等变双角度向量 | 轮廓图（坐标+特征）→ 等变 GNN → 双角度头 | 轮廓点集 + 特征 → 双角度 | 仅 `manual_ref_axis` | ACRAN 用固定 64 点采样+注意力投票；本候选为等变图消息传递，无 B0 锚定投票 | 图构建成本；点采样方差；小数据过拟合 | CPU：等变 GNN 前向/反向 + 小样本过拟合测试 |
| **V17 SCM-Ref（R4）** | Perez et al., AAAI 2018（FiLM, arXiv:1709.07871） | 用频谱形状编码生成 channel-wise scale/shift，调制 SEL-L decoder 特征后再回归轴 | 形状编码器 → FiLM 参数 → 调制特征 → 双角度头 | Mask 轮廓编码 + 特征 → 双角度 | 仅 `manual_ref_axis` | **需与 Card 轮 FiLM 排重**（Card 轮 FiLM 用区域上下文）；本候选条件为频谱形状码 | 与 Card FiLM 机制重叠风险；调制可能破坏分割特征 | 先做机制差异审查；不通过则合并/排除 |
| **V18 OAL-Ref（R4）** | 方向直方图池化/可解释方向通道（与 Harmonic/Steerable 特征配套） | 对方向通道做局部→全局的角度直方图池化（等变角分布），再做双角度回归 | 方向特征 → 局部角直方图 → 全局聚合 → 双角度头 | 方向特征 → 双角度 | 仅 `manual_ref_axis` | 与 REG-Ref 共用等变前端但池化不同；需与 V14 做消融区分 | 与 V14 机制重叠；可能被视为换名 | 作为 V14 的消融分支，不单独认领 |

### 9.4 V14 REG-Ref CPU 预检结果（本轮，CPU-only，无训练）

脚本：`experiments/REF_AXIS_CAMPAIGN_V2/cpu_preflight_reg_ref.py`；结果：`local/ref_axis_campaign_v2/reg_ref_preflight.json`；测试：`experiments/REF_AXIS_CAMPAIGN_V2/tests/test_reg_ref_preflight.py`（5/5 通过）。

| 检查项 | 结果 | 判定 |
|---|---|---|
| 真实 Mask 旋转约定（np.rot90 k=1..3，20 例×3） | max 误差 `4.3e-14°`；角度 α→α+90k（mod 180） | 通过 |
| 双角度向量变换（v=(cos2α,sin2α)） | max 误差 `1.7e-15`；奇数 k 时 v→−v | 通过 |
| 任意角度旋转（cv2 30°/45°，20 例） | 平均 `0.054°`，最大 `1.02°`（插值误差量级） | 通过 |
| C4 群卷积等变（随机特征） | shift+1 误差 `1.1e-6`；shift−1 误差 `3.01` | 通过（群位移方向确定） |
| 双角度头在 90° 旋转下的符号翻转 | 误差 `3.2e-8` | 通过 |
| 参数量/显存估计（464 输入通道、C8、base 64、3 层 3×3） | 约 `1.12M` 参数；128×128 激活 `32 MiB`/张量（反向约 192 MiB） | 可行 |
| 五折隔离审计（Dataset501 `splits_final.json`） | 5 折 train/val 重叠 0；val 并集 621 且唯一 | 通过 |

**预检结论：** 数学与工程约定（坐标系、y 轴方向、180° 周期、双角度向量、群等变位移、五折隔离）已验证通过，具备进入 **GPU Pilot** 的前置条件；但按 v2.1 协议，下一步仍需先写出 **Fold 1 内层/外层 pilot 的预注册假设与停止条件**，并在启动前重新核对 GPU 与另一会话状态。

**已知未解问题（进入 pilot 前必须解决）：**
1. 45° 旋转核的插值误差与 C8 vs C4 的收益差异（需先做 C4 pilot 对照或直接实现 C8 核采样）；
2. ID1（胸椎）Mask 面积极小（数十像素），等变特征下采样后可能丢失 → 需设计小目标保持路径；
3. 与 ACRAN 的关系：REG-Ref 是否在相同 SEL-L 特征上独立训练（主实验），以及是否与 ACRAN 叠加（次要实验）——不得用外层 OOF 选择。

### 9.5 v2.1 下一步（按协议）

1. 完成 V14 REG-Ref 的 **pilot 预注册**（Fold 1 外层、Fold 2 内层、seed 42、≤80 epoch、patience 12），并检查 GPU 与 A 会话状态；
2. 同步 `local/ref_axis_campaign_v2/session_registry/registry.json`，等待会话 A 认领/更新候选；
3. 对 V15 DSS-Ref 做 CPU 可行性（FD 重建 + 线性探针），决定是否认领；
4. 全部结论只写本报告与 `campaign_state.json`，不新建重复报告。

---

## 10. Campaign v2.2：REG-Ref 工程验证 → GPU Pilot（NO-GO）与 DSS-Ref CPU 预检（NO-GO）

### 10.1 Phase 0 状态与双会话协调

- Git：`HEAD = a804932`（本地 `main` 领先 `origin/main = f90f448` 2 个提交）；会话 A 的 worktree `ref-axis-campaign-v2-parallel` 仍基于 `f90f448`，有 26 个未提交文件（DAMR/AFR/PSF 代码与结果），无新提交；本会话未触碰。
- 会话 A（只读观察）：DAMR-Ref Fold 1 pilot 已完成（25 epochs, best 13）；pool 对照完成；AFR-Ref 特征与 `psf_deterministic/psf_mixture` Fold 1 pilot 在 21:03–21:04 运行。**A 仍未提交，B 不修改其任何文件。**
- GPU：本轮开始时 8×H20-3e 全部空闲；B 只使用 **GPU 1（UUID `GPU-f4174f4f-a1b7-c88b-1eea-e8ec6688ecf3`）**；训练结束时 GPU 上已有 A 的 job（`python3` 980 MiB ×2）与其他用户 job，均未受影响，无 OOM，最大并发 1 张 GPU。

### 10.2 Phase 1 REG-Ref 工程验证（发现并修复 3 个实现缺陷）

| 检查项 | 结果 |
|---|---|
| C4 群卷积通道排列（基础通道 × 群通道） | 原实现 base-major 展平导致 `in_base>1` 时等变失效（roll 交换误差 6.4）；改为 group-major 后 `roll` 交换 1.1e-6、`rot90→rot(roll1)` 7.2e-7 |
| InstanceNorm 维度重排 | 原 `reshape(N*G,C,H,W)` 混合 channel 与 group；改为 `permute→reshape→norm→reshape→permute` |
| 架构等变一致性 | 带残差/双层群卷积会把群位移加倍（T₁→T₂），与 ReLU 组合破坏等变（~1°）；改为**单层 C4 群卷积 + group-sum 池化**，全模型等变误差 5.7e-6 / 3.1e-5 / 1.5e-5°（k=1/2/3） |
| 0/90/180/270 全组等变 | 通过（`tests/test_reg_ref_model.py`） |
| 双角度周期 / dev 向量旋转不变 | 通过（1e-7） |
| 初始化输出 = B0 | 通过（head 末层零权重 → δ=0） |
| 损失 | 修复：原把“偏差向量”直接与“绝对目标向量”比较；现先合成绝对双角度向量再算 `1−cos(2Δθ)` |
| 图像/Mask/特征同步 | 复用既有 `align_prediction_mask`；grid 为正方形 ROI 内 S×S 均匀采样（bilinear 特征、nearest mask one-hot），旋转后网格自映射 |
| 推理输入审计 | 仅 SEL-L 冻结 decoder 特征 + 预测 Mask（+ 由预测 Mask 计算的 B0/ROI），不含 GT / manual / 医生输入 |
| 五折隔离 | 5 折 train/val 重叠 0，val 并集 621 唯一 |
| 单元测试 | `test_reg_ref_model.py` 7 PASS；`test_reg_ref_preflight.py` 5 PASS；`test_dhv_probe.py` 8 PASS |

### 10.3 Phase 2 REG-Ref Fold 1 GPU Pilot（外层 Fold 1 / 内层 Fold 2，seed 42）

- 特征缓存：`local/ref_axis_campaign_v2/reg_ref_features_v1`（621/621 有效，16×16 网格 × 457 通道 = 448 SEL-L + 7 mask one-hot + 2 坐标）。
- 模型：`REGRef`（C4 lift 3×3 → C4 group conv 3×3 → group-sum → InstanceNorm → mean+max 池化 → MLP → 双角度偏差；224,642 参数）。
- 尝试 1（已废弃并保留）：loss 向量 bug → inner Ref MAE 42–80°，目录 `reg_ref_runs/fold_1_failed_attempt1_loss_bug`。
- 尝试 2（最终）：`best_epoch=6`，`epochs_run=18`（early stop 6+12），耗时 26.35 s，checkpoint `local/ref_axis_campaign_v2/reg_ref_runs/fold_1/fold_1_best.pt`，SHA256 `05579b9bc7b266a45a7bfa1561d50bf2085330fbf00d7d14c3dffb3f68066d6d`。

| Fold 1 同 UID 对照 | Ref MAE | Ref MedAE | Ref P95 | Ref>10° | Full MAE | Full>10° | 有效 Ref |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 | 2.3707° | — | — | — | 2.8873° | 3 | 124/124 |
| Hull-centroid | 2.0157° | 1.7224° | 4.8846° | 0 | 2.7743° | 3 | 124/124 |
| ACRAN v1.1 | 2.1860° | 1.9248° | 4.9332° | 0 | 2.7996° | 3 | 124/124 |
| **REG-Ref（V14）** | **2.3206°** | 1.7968° | 5.7019° | 0 | 2.9245° | 4 | 124/124（Full 122） |

- 配对 Bootstrap（10,000, seed 42）：REG-Ref vs B0 Δ `−0.050°` CI `[−0.1825, +0.0840]`；vs Hull Δ `+0.305°` CI `[+0.0841, +0.5258]`；vs ACRAN Δ `+0.135°` CI `[−0.1018, +0.3749]`。
- **判定：Pilot 未通过，NO-GO。** Reference 相对 B0 仅方向性改善且 CI 跨 0；显著差于固定 Hull；Full Angle 略恶化为 2.9245°（>10° 4 例 vs B0 3 例）。按协议不进行超参数搜索挽救，不进入正式五折；结论：C4 等变特征在当前 621 例上未提供超过 hull/ACRAN 的方向信息。

### 10.4 Phase 3 DSS-Ref CPU 预检（V15，CPU-only，621 例）

- 轮廓数据：621/621 可用，ID1 轮廓点数中位 303（最小 74），ID6 中位 1105（最小 698）；无缺失 Mask、无坏轮廓。
- Fourier Descriptor 检验：起点平移不变（1.9e-8 ✓）、平移不变（9.4e-7 ✓）、尺度经归一化后不变（1.7e-9 ✓）；**遍历方向反序不不变（3.17）** → 需按有向面积规范化；旋转作用于相位而幅度不变（幅度不含绝对朝向）。
- 学习探针：5-fold 交叉拟合 Ridge（FD 对数幅度 + 质心几何 → 双角度）Ref MAE **12.81°**，远差于 B0 2.5242° 与 Hull 2.2677°。
- **判定：NO-GO。** 该频谱形态表示在 CPU 探针下没有可用的 Reference 方向信号，不进入 GPU pilot。

### 10.5 Phase 4 DAMR-Ref / 会话 A 协调（只读）

- 会话 A 已建立并运行 `damr_*`、`afr_*`、`psf_*` 系列（DAMR = 多尺度可变形注意力 + 双潜锚点；AFR = B0 对齐解剖坐标帧；PSF = 另一新候选）；Fold 1 log 显示 DAMR 25 epochs / best 13。B 未读取其结果数值作为结论、未修改其代码/配置/进程；A 仍未 commit。
- 全局 4 GPU 上限未突破：B 仅 1 张（GPU 1），A 当前使用 GPU 0/1/2 的小显存 job，互不干扰。

### 10.6 GPU / Git / 下一步

- GPU 记录：GPU 1 `GPU-f4174f4f-a1b7-c88b-1eea-e8ec6688ecf3`；特征提取（621 例，约 2 分钟）+ pilot（26.35 s）；无 OOM。
- 结论：本轮两条新候选均 NO-GO（V14 pilot；V15 CPU）。结合既有 ACRAN（探索性正向但差于 hull）、AHEN、HASAR 等，**尚无任何深度 Reference 模块超过固定 Hull-centroid（2.2677°）**。
- 下一步：等待/核对会话 A 的 DAMR/AFR/PSF 结果（只读），统一汇总后决定是否仍有值得投入五折的候选；若无，则如实记录“当前深度方法未超过几何 hull 基线”，不强行训练。

---

## 11. Campaign v2.3：统一 Hull 复核、DAMR/AFR/PSF 排重与 HAIL 预注册（2026-12-30）

### 11.1 恢复审计与阶段状态

本节从仓库实际落盘证据恢复，不依据旧对话末条消息推测进度，也不重复训练或推理。

| 阶段 | 状态 | 落盘证据 | 本轮动作 |
|---|---|---|---|
| 历史 SEL-L + Hull 外部评价 | **COMPLETE** | `reports/sel_l_hull_reference_external_evaluation_v1.md`、`local/sel_l_hull_reference_external_evaluation_v1/summary.json` | 只读复用 |
| 跨模型历史预测 Hull 复核（CAHE-Ref） | **COMPLETE（NO-GO）** | 分支 `ref-axis-campaign-v2-recovery` commit `594f1b1`；该分支的 `reports/ref_axis_campaign_v2_cahe_ref_preflight_v1.md`（工作树 `local/worktrees/ref_axis_campaign_v2_recovery/`） | 只读复用并汇总到主报告 |
| DAMR/AFR/PSF 实际产物核查 | **COMPLETE（均 NO-GO）** | `local/worktrees/ref_axis_campaign_v2_parallel/local/ref_axis_campaign_v2_parallel/` 下训练摘要、五折 OOF 与评价表 | 只读复用并完成排重登记 |
| HAIL 单折 Pilot 预注册设计 | **COMPLETE（DESIGN ONLY）** | 本节 §11.4；`campaign_state.json::hail_design` | 冻结设计，训练为 **NOT_STARTED** |
| 新 GPU 训练 / 外部新访问 | **NOT_STARTED** | 无新进程、无新预测、无外部队列访问 | 本轮不启动 |

**Git 安全状态：** 本轮恢复审计基线为 `HEAD = origin/main = 09a46c8ee1ba4742cfbd175e8480215ad4f3e732`，本地 `main` 与审计时的远端一致；本轮未执行 `git push`。工作区原有的 `UU`（`docs/project/README_项目文档索引.md`）及前序任务 staged/untracked 文件均与本轮无关，保持原样。SideHead Spatial（PID `3518810`）与 SideHead MultiScale（PID `3518811`）经 `ps` 核实仍在运行，本轮未发送信号、未占用 GPU。

### 11.2 Phase 1：历史预测与 Hull 统一评价

**Hull 定义冻结：** 对预测 Mask 的 ID1、ID6 分别取最大 8 连通域，提取 `cv2.convexHull`，以 `cv2.moments` 的凸包面积质心作为锚点，Reference 轴为 ID6 凸包质心到 ID1 凸包质心的无向直线。该定义与 `experiments/SEL_L_REFERENCE/geometry.py::anchor_candidates(...)[\"hull_centroid\"]` 一致。

#### 11.2.1 Retrospective 621：同协议历史 OOF 模型

下表全部来自已完成 CAHE-Ref 复核；Full Angle 使用同一冻结 SEL-L Card 轴，因此可在同一协议组内比较。`checkpoint_best + no-TTA` 主组与 `validation/TTA` 组**不得跨组排名**。

**主组（checkpoint_best + no-TTA，8 模型）**

| 模型 / 集成 | Ref Hull MAE | Ref N_valid | Ref >10° / >20° | Full MAE | Full N_valid |
|---|---:|---:|---:|---:|---:|
| E0-R | 2.2822° | 621 | 4 / 2 | 2.8075° | 616 |
| **SEL-L** | **2.2677°** | **621** | 6 / 1 | **2.7659°** | **616** |
| M1 | 2.2372° | 620 | 4 / 2 | 2.8451° | 615 |
| M1.1 | 2.3696° | 621 | 4 / 2 | 2.7224° | 616 |
| CG Binary | 2.2919° | 621 | 4 / 2 | 2.7411° | 616 |
| CG SDF | 2.3458° | 621 | 5 / 2 | 2.7674° | 616 |
| CG AWCL | 2.3939° | 621 | 6 / 3 | 2.7840° | 616 |
| CG Proto | 2.3853° | 621 | 5 / 3 | 2.8058° | 616 |
| 8 模型轴向均值集成 | 2.3198° | 621 | 5 / 2 | 2.7130° | 616 |
| 8 模型轴向中位数 | 2.3157° | 621 | 4 / 2 | 2.7049° | 616 |
| 8 模型 Mask 多数投票 | 2.3055° | 621 | 4 / 2 | 2.7227° | 616 |

**validation/TTA 组（仅组内参照，不与上表直接排名）**

| 模型 / 集成 | Ref Hull MAE | Ref N_valid | Full MAE | Full N_valid |
|---|---:|---:|---:|---:|
| E2 | 2.2179° | 621 | 2.7173° | 616 |
| E3 | **2.1417°** | 620 | 2.7108° | 615 |
| E3-Merged | 2.1966° | 621 | 2.7423° | 616 |
| HET-Merged | 2.2112° | 620 | 2.6708° | 615 |
| HET-PSM | 2.1686° | 620 | 2.6743° | 615 |
| R1-B | 2.2619° | 620 | 2.7192° | 615 |
| R1-C | 2.3302° | 621 | 2.6888° | 616 |
| 7 模型轴向中位数 | 2.1536° | 620 | 2.6753° | 615 |

**统一结论：**

1. 在主组内，M1 的 Reference 点估计最低（2.2372°，n=620），但其 Full Angle 为 2.8451°，弱于 SEL-L 的 2.7659°；任何单轴局部最优都不能替代 Full Angle 主终点。
2. 跨模型 Hull 集成没有超过组内最强单模型。主组集成相对 SEL-L Hull 的 Ref Δ 为 `+0.0520° [−0.0965, +0.3054]`；validation/TTA 组集成相对 E3 Hull 的 Ref Δ 为 `+0.0192° [−0.0386, +0.1075]`；均 NO-GO。
3. 最初 12 模型混合出现表面改善（Ref 2.1816°，CI 不含 0），协议审计证实其来自混合 `best/no-TTA` 与 `validation/TTA`，已作废，不得用作方法结论。
4. 在固定同协议对照下，**固定 Hull-centroid 仍是当前最强、最简单的 Reference 初始几何基准**；没有专用学习式 Reference 模块稳定超过它。分割模型差异可使个别模型（如 M1）的 Hull 点估计略低，但未同时改善 Full Angle，也不能替代固定几何基准。

#### 11.2.2 External 853：已完成 SEL-L / E0-R Hull 评价复用

| 模型 | Retrospective Ref Hull | Multicenter Ref B0 → Hull | Prospective Ref B0 → Hull | External Ref B0 → Hull | External Full（Skeleton-mid + Hull） |
|---|---:|---:|---:|---:|---:|
| E0-R | 2.2822° | 2.8100° → 2.6470° | 2.5452° → 2.2964° | 2.6824° → 2.4781° | 3.1102°（n=853） |
| SEL-L | 2.2677° | 3.0541° → 2.8479° | 2.5514° → 2.2967° | 2.8119° → 2.5823° | **3.0469°（n=853）** |

- 两个队列方向一致：Hull 对 Reference 均为改善；External 853 上 SEL-L Ref Δ 为 `−0.230° [−0.314, −0.144]`，E0-R 为 `−0.204° [−0.285, −0.121]`。
- 在冻结 Card 后处理为 Skeleton-mid 时，外部最优组合为 `SEL-L + Hull + Skeleton-mid`（Full 3.0469°，853/853 有效）；Hull 本身无失效病例。
- Hull 增益来自几何基准本身，不来自 SEL-L：SEL-L 相对 E0-R 在 Hull 下 Reference 仍为 `+0.104°`（CI 跨 0），Full 无显著差异。

#### 11.2.3 统一评价裁定

- **COMPLETE：** 现有历史预测的 Retrospective 协议分层 Hull 复核、External 853 SEL-L/E0-R Hull 复核与医生对照均已完成，可复用。
- **当前选择：** `SEL-L` 作为早孕特征基础，Card 分支保持冻结，`Hull-centroid` 作为 Reference 初始几何基准；后续参考轴研究只学习“对 Hull 的有界修正”，不重新选择 Card，不重新训练中孕模型。
- **禁止重复：** 不再追加重命名式 Hull 集成、普通概率凸包或未定义新信息源的学习头。若启动 HAIL，其唯一新增信息源必须是原始 B-mode 图像的局部解剖证据。

### 11.3 Phase 2：DAMR / AFR / PSF 实际核查与排重

以下结果直接读取会话 A 工作区已落盘代码、训练日志、五折/单折 summary 与 paired bootstrap，不重建 campaign，不重复训练，不改动其未提交文件。

| 方法 | 机制与状态 | 实际结果（Retrospective 621；DAMR 为 Fold 1） | 裁定与排重规则 |
|---|---|---|---|
| **DAMR-Ref** | SEL-L decoder 多尺度特征上的可变形注意力 + 双潜锚点；仅完成 Fold 1 pilot（25 epoch，best 13），无五折 | Ref **2.4782°** vs B0 2.3707°，Hull 2.0157°；匹配 pooled 对照 2.2910°；Full **3.0359°** vs B0 2.8873°、pooled 2.8726° | **NO-GO_STOP_PILOT**。学习式可变形采样/潜锚点回归已证伪；不扩五折，不与 REG-Ref / MSDA-Ref 换名重做 |
| **AFR-Ref** | 将多尺度 decoder 特征投影到 B0 对齐坐标帧；`aligned` 与 `image_frame` 两臂均完成五折 OOF（Ref 621/621，Full 616/621） | aligned Ref **2.5571°**，Δ vs B0 `+0.0329° [−0.0419, +0.1106]`；image Ref **2.5151°**，Δ `−0.0091° [−0.0741, +0.0545]`；Full 2.9490° / 2.9498° vs B0 2.9392° | **NO-GO**。CI 均跨 0 且远差于 Hull 2.2677°；B0 对齐 decoder 特征帧与 REG-Ref 机制重叠，不再扩展 |
| **PSF-Ref** | ID1/ID6 decoder 点集 DeepSets + 双角度 von Mises 混合；`deterministic_equal` 与 `mixture` 均完成五折 OOF（Ref 621/621，Full 616/621） | deterministic Ref **2.5038°**，Δ `−0.0204° [−0.0663, +0.0263]`；mixture Ref **2.5021°**，Δ `−0.0221° [−0.0577, +0.0130]`；Full 2.9435° / 2.9233° vs 2.9392°；mixture 平均门控 ID6 权重 **0.9941**、621/621 argmax 为 ID6，Full >10° 18→19 | **NO-GO_COLLAPSED_MIXTURE**。CI 跨 0、未超过 Hull，且概率混合退化为 ID6 专家；不再重做 MDN/EVD/DeepSets 同族 |

**旁证：** 会话 A 的 SCP-Ref 也完成五折 OOF（Ref 2.4738°，Δ vs B0 `−0.0504° [−0.1124, +0.0123]`；Full 2.8962°），CI 仍跨 0 且明显差于 Hull，不构成遗漏候选。

**排重结论：COMPLETE。** DAMR、AFR、PSF 均无任何候选超过固定 Hull（2.2677°），且均未显著超过 B0；相关代码与结果继续留在 `local/worktrees/ref_axis_campaign_v2_parallel/`，本任务只登记，不代为提交或覆盖。

### 11.4 Phase 3：HAIL 单折 Pilot 预注册设计

**状态：** `DESIGN_COMPLETE / PREREGISTERED_NOT_LAUNCHED`。本节仅冻结设计；本轮不实现 GPU 训练、不启动训练、不访问外部队列。

#### 11.4.1 研究假设与唯一新增信息源

**HAIL（Hull-Anchored Image-evidence Learning）** 检验以下可证伪假设：在冻结 SEL-L 分割与固定 Hull Reference 基准之上，原始 B-mode 图像在 ID1（胸椎）和 ID6 胸腔后壁附近的局部解剖证据，仍包含可学习的轴向修正信号；一个低容量、硬有界的证据聚合器可降低 Reference Axis MAE，同时不恶化 Full Angle。

**零假设：** 原始图像局部证据不提供超过 Hull 的稳定方向信息；HAIL 与 Hull 或图像盲对照无差异。该零假设与此前原始图像固定方向探针（强度/梯度/边缘/结构张量均远差于 B0）的阴性证据一致，因此本 Pilot 是高风险的机制检验，不是默认有效方法。

#### 11.4.2 数据与泄漏边界

| 项目 | 冻结设定 |
|---|---|
| 外层验证 | **Fold 1**，124 例；在 pilot 结束前不用于选 epoch、调超参数或改结构 |
| 内层选模 | **Fold 2**，124 例；仅按 Reference MAE 选最佳 epoch |
| 训练集 | **Fold 0 + Fold 3 + Fold 4**，373 例 |
| 推理输入 | 原始 B-mode `img` + 冻结 SEL-L Fold 1 预测硬 Mask 的 ID1/ID6 最大连通域 + 由其计算的 Hull 几何 |
| 禁止输入 | `label_gold`、TAR/人工线、医生标注、外部数据、中孕图像；仅在训练损失中使用 `manual_ref_axis` |
| Card 分支 | 完全冻结为既有 SEL-L 正式五折 Card 输出策略（`sel_l_card_axis_from_row`，Fold 0 `B_card` / Folds 1–4 `D_card`）；不重训、不重选 Card |
| Fold 1 冻结对照 | Hull Ref **2.0157°（n=124）**，冻结 Card + Hull Full **2.7743°（n=122）**；B0 Ref 2.3707°，Full 2.8873° |

**基座泄漏边界：** 复用标准五折 SEL-L OOF Mask，不重训 SEL-L；每个病例的 Mask 来自未训练该病例的 SEL-L，但基座各折在训练时使用过其余折（含外层 Fold 1）。这是 frozen-OOF stacking 的已知限制；外层 Fold 1 的 HAIL 标签、Full Angle、病例级结果均不得进入训练、增强、贪心选择或超参数决定。若 Pilot 为 GO，扩展到五折前必须先审计或解决该基座依赖。

#### 11.4.3 局部图像解剖证据与受限修正模型

1. 从冻结 SEL-L 预测 Mask 计算 `C1`、`C6`（最大 8 连通域）、凸包面积质心 `c1/c6`、等效半径 `R1 = sqrt(A1/pi)` / `R6 = sqrt(A6/pi)` 与初始 Hull 轴 `theta_H = axis(c6 -> c1) mod 180`；定义 `u_H = (c1 - c6) / ||c1 - c6||`，`v_H` 为 `u_H` 逆时针法向。
2. 原始 B-mode 按 `cv2.IMREAD_UNCHANGED` 读取；若有通道维则 `COLOR_BGR2GRAY`。先在未增广整图上固定 p1/p99，按 `clip((I - p1) / (p99 - p1), 0, 1)` 归一化（`p99 - p1 < 1e-6` 时全零），之后所有训练/推理窗共享该归一化。固定 7 个以锚点 `a_k` 为中心的方形证据窗，`h_k` 为半宽：
   - 胸椎中心 `c1` 2 窗：`h_k = 1x / 2x R1`；
   - 胸腔后壁交点 `p0`（`c6 -> c1` 射线首次穿出 ID6 凸包处）2 窗：`h_k = 0.30x / 0.60x R6`；
   - Hull 连线中点 `(c1 + c6)/2` 1 窗：`h_k = 0.40x R6`；
   - 以 `c6` 为极心，在 ID6 凸包边界上取极角 `angle(p0) +/- 30 deg` 的最近边界点 `p-/p+` 2 窗：`h_k = 0.45x R6`。
   窗内容双线性重采样到 `32 x 32`；越出图像支撑用 replicate padding；仅当锚点有限且在图像内时该 token 有效。
3. 每个证据窗由同一轻量 CNN 编码：`Conv3x3(1->16)-GN(4)-GELU-MaxPool2 -> Conv3x3(16->32)-GN(8)-GELU-MaxPool2 -> Conv3x3(32->64)-GN(8)-GELU-GAP`，输出 64 维。不读取 SEL-L decoder 特征，不旋转整幅图像。
4. 每窗拼接 9 维固定几何 token：4 类部位 one-hot（胸椎中心/后壁/中点/±30°上下文）、相对半宽 `h_k / max(R6, 1e-6)`、锚点相对 `c6` 的沿/垂直 Hull 归一化偏移 `((a_k-c6)·u_H/R6, (a_k-c6)·v_H/R6)`、双角度 `cos(2 theta_H)/sin(2 theta_H)`。
5. 每个证据 token（73 维）经共享 `Linear(73->64)-GELU-Dropout(0.1)-Linear(64->2)` 输出 `s_raw_k` 与可靠性 logit `g_k`；`s_k = tanh(s_raw_k) in (-1, 1)`。仅在有效 token 上计算 `w_k = softmax(g_k)`，融合残差 `t = sum_k w_k s_k in (-1, 1)`。全部卷积/GN bias 为零，最终 head 层零初始化，因此第 0 epoch 严格满足 `delta_HAIL = 0`、HAIL = Hull。
6. 最终修正严格有界：`delta_HAIL = 8 deg * t`，`theta_REF = (theta_H + delta_HAIL) mod 180`。`8 deg` 为固定 trust region，严格小于项目 10° 严重误差阈值；按 CAHE-Ref Fold 0/3/4 冻结 SEL-L Hull 残差（n=373）核对，`p98 = 7.22 deg`，`367/373 = 98.39%` 在 8° 内；不按外层结果调界。
7. 若 Hull/几何锚点无效或有效证据 token 少于 3 个，显式令 `delta_HAIL = 0`、回退 Hull 并记录 `hail_fallback`，不静默补造证据。共享 CNN+head 共 28,386 个可训练参数。

#### 11.4.4 训练、损失与对照

| 项目 | 预注册值 |
|---|---|
| 目标 | `delta* = wrap_axial(manual_ref_axis - theta_H)`；`t* = clip(delta* / 8 deg, -1, 1)` |
| 主损失 | `SmoothL1(t_pred, t*, beta=0.25) + 0.01 * mean(t_pred^2)`；第二项为 Hull 锚定正则 |
| 优化器 | AdamW，lr `3e-4`，weight decay `1e-2`，cosine 退火至 `1e-5`，grad clip `1.0` |
| 训练预算 | batch 16，最多 50 epoch，inner Fold 2 Reference MAE patience 10，seed 42 |
| 增强 | 仅训练集轻度整图强度扰动：gain `[0.9, 1.1]`、offset `[-0.03, +0.03]`；不做翻转、旋转或几何变形 |
| 选模 | 仅 inner Fold 2 Reference MAE；不得用 Full Angle、outer Fold 1 或外部队列选模 |
| 必需对照 | **HAIL-G（图像盲）**：结构和几何 token 完全相同，仅把图像窗置零；同训练折、同预算、同 seed，用于隔离原始图像证据的增量 |

#### 11.4.5 评价、统计与 GO / NO-GO

**主终点：** outer Fold 1 的共同有效 UID 上，`Delta Ref = HAIL - Hull`（配对 Bootstrap 10,000 次，seed 42，95% CI）。
**安全性/临床终点：** 冻结 Card 下的 Full Angle MAE 差值 `HAIL - Hull`、Ref/Full P95、>10°/>20° 计数、有效 N、回退数，以及 7 个证据窗的权重/修正诊断。

**GO 必须同时满足：**

1. 完整性通过：Fold/UID/图像-预测对应与 checkpoint/hash 审计通过；Ref 有效 `124/124`，Full 共同有效 `122/122`。
2. 主终点改善：`Delta Ref <= -0.05 deg`，且配对 95% CI 上界 `< 0 deg`。
3. 临床终点不恶化：`Delta Full` 的 95% CI 上界 `< +0.05 deg`，且 >10°/>20° 计数相对 Hull 不增加。
4. 图像证据归因：`Delta Ref(HAIL - HAIL-G) <= -0.05 deg`，且 95% CI 上界 `< +0.05 deg`。

任一条件不满足即 **NO-GO**。禁止在同一 Fold 1 上做超参数搜索、换 seed、换结构与二次补救；不得依据 Fold 1 的病例级表现修改任何预注册参数；只有 GO 且用户明确批准后，才讨论是否扩展到其余四折。

#### 11.4.6 与历史方法的机制排重

- 不是 **ACRAN / DAMR / AFR / REG / PSF / SCP**：不使用 SEL-L decoder 特征、点对应投票、可变形采样、B0 对齐帧、等变群卷积、点集 DeepSets 或概率混合。
- 不是 **AHEN / DHV / HASAR**：不做固定方向场/Hough 投票，也不只对 Mask/decoder 点集做 attention；唯一新增输入是原始 B-mode 像素局部证据。
- 不是简单混合：不学习权重去混合 Hull 与另一完整轴估计器；只在 Hull 周围学习一个硬有界、可逐窗审计的残差。
- 保持用户约束：SEL-L 为早孕特征基础；Card 分支冻结；Hull 为初始 Reference；本轮不重训中孕模型，不启动 HAIL GPU 训练。

### 11.5 本轮最终状态

| 交付项 | 状态 |
|---|---|
| 历史预测 + Hull 统一评价 | **COMPLETE**（复用既有 retrospective OOF、external 853 与 CAHE-Ref） |
| DAMR / AFR / PSF 排重 | **COMPLETE**（三者均 NO-GO） |
| HAIL 单折 Pilot 预注册 | **COMPLETE（design only）** |
| HAIL GPU 训练 | **NOT_STARTED**（本轮明确禁止） |
| 新 GPU 任务 / 外部调参 | **NONE** |

**交付验证（CPU-only）：** 使用各测试文件自带 `__main__` 入口（环境无 `pytest`）并通过：Campaign v2 既有 preflight/model 测试 20/20、CAHE-Ref 测试 7/7、会话 A 的 AFR/DAMR/PSF/SCP 测试 28/28；`campaign_state.json` 可解析且关键数值与冻结 summary 核对一致，`git diff --check` 通过。测试期间设置 `CUDA_VISIBLE_DEVICES=''`，未启动 GPU 或训练任务。

本轮仅更新本主报告与 `experiments/REF_AXIS_CAMPAIGN_V2/campaign_state.json`；未改任何原数据、GT、Fold、Manifest、checkpoint、历史预测或其他任务文件，未执行 `git push`。

---

## 12. HAIL 单折 Pilot 实施与评价（2026-12-30，COMPLETE / NO-GO）

> §11.4–§11.5 保留预注册冻结时的设计状态；本节记录随后一次、且仅一次预注册 Pilot 的实际实现与评价。未修改 §11.4 的结构、输入、边界、初始化、损失或 GO 规则。

### 12.1 实现与数据隔离

**Frozen-OOF 数据依赖：满足。** 使用既有 `local/sel_enc_f2_f4/evaluation/fivefold_case_level.csv` 中 `SELL` 五折 OOF 预测：

- 621/621 例的预测 key 与官方 `splits_final.json` validation 集合逐折完全一致（125/124/124/124/124）。
- 5 个 SEL-L `checkpoint_best.pth` 的 SHA256 与 `experiments/SEL_L_REFERENCE/config_v1.json` 一致，并在特征准备和 Pilot 结束后再次核验未变化。
- 每例仅使用未训练该病例的 SEL-L fold checkpoint 生成的预测 Mask；未使用 GT Mask 替代预测 Mask。
- 特征准备函数只接收原始 B-mode `img_path` 与 `pred_path`；未读取 `label_gold`、TAR、医生标注、manual axis 或外部队列。原始 B-mode 与预测 Mask 尺寸 621/621 匹配。
- 训练折固定为 Fold 0/3/4（373 例），内层选模固定为 Fold 2（124 例）；外层 Fold 1（124 例）不进入训练张量、损失或选模流程。训练/内层/外层 UID 无重叠。
- 已知基座依赖保留：标准五折 SEL-L OOF 的各基座模型在训练时见过其余折（含外层 Fold 1），这是预注册中已登记的 frozen-OOF stacking 限制；本轮没有重训或绕过 SEL-L 基座。

**冻结实现核对：** 7 个局部窗、p1/p99 归一化、Shared CNN + GroupNorm、9 维 Geometry Token、73→64→2 Evidence Head、8° 有界修正、有效 token <3 回退 Hull 均按 §11.4 实现；模型 28,386 个可训练参数。621/621 例均得到 7/7 个有效 token、0 个 Hull 无效、0 个回退。Hull 轴与 CAHE-Ref 冻结值最大轴差 `2.84e-14°`；Fold 1 的 Skeleton-mid 与 Midpoint TLS 复算结果与既有正式评价表最大轴差分别为 `2.84e-14°` 与 `1.42e-14°`。

**训练运行：** 仅使用物理 GPU 2（`GPU-f039d5f5-2b85-1055-5c5f-6683dca06d0d`，NVIDIA H20-3e）；启动前该卡有他任务约 1.6 GiB、利用率 0%，GPU 0/1 的 SideHead 子进程未触碰。训练配置固定 seed 42、batch 16、最多 50 epoch、inner Fold 2 Reference MAE patience 10；评价在 CPU 上执行，未访问 External 853。

| 臂 | epochs_run | best_epoch | inner Fold 2 Ref MAE | inner Ref valid | fallback | checkpoint |
|---|---:|---:|---:|---:|---:|---|
| **HAIL** | 20 | 10 | 2.3303° | 124/124 | 0 | `local/hail_pilot_v1/runs/hail/best.pt` |
| **HAIL-G** | 26 | 16 | 2.3301° | 124/124 | 0 | `local/hail_pilot_v1/runs/hail_g/best.pt` |

### 12.2 H0 / H1 Reference 对比（outer Fold 1）

同 UID 配对，Reference 有效 `124/124`；配对 Bootstrap 10,000 次、seed 42。

| 方法 | Ref MAE | MedAE | P95 | >5° | >10° | >20° | 有效 N | 改善 / 恶化（vs Hull） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| H0：SEL-L + Hull | 2.0157° | 1.7224° | 4.8846° | 6 | 0 | 0 | 124/124 | — |
| H1：SEL-L + HAIL | **1.9599°** | 1.7014° | 4.9658° | 6 | 0 | 0 | 124/124 | 68 / 56 |
| 图像盲对照：HAIL-G | 1.9571° | 1.7059° | 4.9699° | 6 | 0 | 0 | 124/124 | 68 / 56 |

**配对 Bootstrap（Δ = 后者 − 前者）：**

- HAIL − Hull：`−0.0558°`，95% CI `[−0.1264°, +0.0177°]`；点估计改善但 CI 跨 0。
- HAIL-G − Hull：`−0.0586°`，95% CI `[−0.1295°, +0.0154°]`；与 HAIL 几乎相同。
- HAIL − HAIL-G：`+0.0028°`，95% CI `[−0.0008°, +0.0065°]`；无图像证据增益。

### 12.3 Card 与 Full Angle（冻结 Card + 两种指定后处理）

Card 分支在 H0/H1 间完全冻结，以下为 outer Fold 1 的 Card 误差：

| Card 方法 | 有效 N | MAE | MedAE | P95 | >5° / >10° / >20° | 无效原因 |
|---|---:|---:|---:|---:|---:|---|
| **SEL-L 冻结 Card（D_card）** | 122/124 | 2.4435° | 2.0535° | 5.7507° | 8 / 2 / 1 | 2 例 D_card 不可用 |
| Fixed Skeleton-mid | 124/124 | 3.1445° | 2.0065° | 5.9711° | 12 / 3 / 2 | 无 |
| Midpoint Trajectory TLS | 122/124 | 2.6618° | 1.9570° | 5.4824° | 9 / 2 / 2 | 2 例互近邻配对仅 2 对（`pairs_2`） |

Full Angle 分别使用冻结 Card、Skeleton-mid 与 Midpoint TLS；每种 Card 方法与 H0/H1 使用相同有效 UID 配对：

| Card 方法 | Ref | 有效 N | Full MAE | MedAE | P95 | >5° / >10° / >20° | HAIL − Hull Δ [95% CI] |
|---|---|---:|---:|---:|---:|---:|---:|
| SEL-L 冻结 Card（预注册安全性终点） | H0 Hull | 122/124 | 2.7743° | 2.0495° | 7.0278° | 11 / 3 / 1 | +0.0385° `[−0.0345, +0.1112]` |
| SEL-L 冻结 Card | H1 HAIL | 122/124 | 2.8128° | 2.0079° | 7.3340° | 13 / 4 / 1 | 改善 57 / 恶化 65 |
| Fixed Skeleton-mid | H0 Hull | 124/124 | 2.9315° | 2.0783° | 8.5827° | 13 / 4 / 1 | +0.0191° `[−0.0544, +0.0918]` |
| Fixed Skeleton-mid | H1 HAIL | 124/124 | 2.9506° | 2.0076° | 8.6775° | 17 / 4 / 1 | 改善 58 / 恶化 66 |
| Midpoint Trajectory TLS | H0 Hull | 122/124 | 3.1100° | 2.2020° | 7.6580° | 15 / 4 / 2 | +0.0419° `[−0.0315, +0.1160]` |
| Midpoint Trajectory TLS | H1 HAIL | 122/124 | 3.1519° | 2.1910° | 7.3688° | 16 / 4 / 2 | 改善 56 / 恶化 66 |

HAIL-G 的 Full Angle 与 HAIL 几乎重合：冻结 Card 2.8136°、Skeleton-mid 2.9511°、Midpoint TLS 3.1521°；HAIL − HAIL-G 的 Full Δ 分别为 `−0.0008°`、`−0.0005°`、`−0.0002°`，CI 均跨 0。

### 12.4 GO / NO-GO 判定

| 预注册条件 | 结果 | 判定 |
|---|---|---|
| 完整性：Ref 124/124；冻结 Card Full 122/122 | 均满足 | PASS |
| Reference：Δ ≤ −0.05° 且 CI 上界 < 0 | Δ `−0.0558°`，CI 上界 `+0.0177°` | **FAIL** |
| 临床安全：Full CI 上界 < +0.05° 且 >10°/>20° 不增加 | Δ `+0.0385°`，CI 上界 `+0.1112°`；>10° `3→4` | **FAIL** |
| 图像证据归因：HAIL − HAIL-G Δ ≤ −0.05° | Δ `+0.0028°` | **FAIL** |

**最终裁定：NO-GO。** HAIL 学到的主要是约 `+0.42°` 的近常数修正（权重近均匀、HAIL 与 HAIL-G 轴差均值仅 `0.0173°`），原始局部图像证据没有带来可辨识增量；Reference 尾部也未改善，且冻结 Card 下的 Full Angle 点估计变差。按预注册规则停止：**不扩展到其余四折，不访问 External 853，不做超参数、seed 或结构补救。**

### 12.5 复现与交付

- 代码：`experiments/HAIL_PILOT_V1/`（`config.py`、`data.py`、`model.py`、`pilot.py`、`tests/test_hail.py`）。
- 本地产物（gitignored）：`local/hail_pilot_v1/features_v1/`、`local/hail_pilot_v1/runs/{hail,hail_g}/`、`local/hail_pilot_v1/evaluation/{summary.json,case_level_outer.csv,paired_bootstrap.csv}`。
- 单测：HAIL CPU 测试 9/9 通过；特征/OOF 隔离核查、Hull 与 Card 轴冻结值一致性核查、JSON 解析与 `git diff --check` 均通过。训练使用 GPU 2，评价未占用 GPU；SEL-L checkpoint 哈希在训练前后不变。
