# REF-AXIS Campaign v2 — 主报告（恢复审计 + 候选池 + 首个 CPU 预检）

| 项目 | 内容 |
|---|---|
| 日期 | 2026-12-29 |
| 性质 | 中断恢复审计（Git / GPU / 进程 / ACRAN 只读审计）+ Campaign v2 候选池重建 + 首个 CPU 预检 |
| 数据范围 | 仅 Retrospective 621 例及其冻结五折；Multicenter 442 与 Prospective 411 仍封存，未访问 |
| GPU 使用 | 本轮**未占用任何 GPU**（8 张 H20-3e 均空闲） |
| 训练 | 本轮**未启动任何训练**，未修改 checkpoint / GT / Fold / Manifest / 历史预测 |
| 主报告 | 本文件（`reports/ref_axis_campaign_v2.md`） |
| 代码目录 | `experiments/REF_AXIS_CAMPAIGN_V2/` |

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
