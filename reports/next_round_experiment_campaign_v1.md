# 下一轮创新方法探索与实验 Campaign v1

**日期：** 2026-12-29

**范围：** 本轮训练、验证、调参与模型筛选仅使用 Retrospective 621 例及其冻结五折；未使用 Multicenter 442 与 Prospective 411 的图像、Mask、预测或病例级指标，外部评价留待解封。

**状态：** 6 个单模块 Fold-0 实验（5 个有效 + STAG v1 NaN 异常）、4 个 A+B 组合 Fold-0 实验与 REF-ID6-SAFE 后处理均已完成并评价；当前无 campaign_v1 运行任务。组合总体无统计显著改善；`rrg_ahd` 仅作为 Card 与严重失败尾部的候选信号，不能宣称有效。

## 1. Git 基线与工作区

- 分支：`main`
- 本轮开始时 HEAD：`41a4864317e3318cbc7d3f276ef433f5d476b69f`
- 当前 HEAD（本报告收尾提交前）：`2e068b79b4e976db21981753c10cf9bb3f0feeff`（含其他任务提交 `621c6bf`、`2e068b7`；本轮上一提交为 `79322f018a5e87a49714d414cad88e31191d86cc`）
- `origin/main`：`a35b0db6205d3675f12725d5402cc28cef61c292`（本地 `main` 领先 2 个他人提交；本轮未执行 push）
- 远端同步：收尾阶段未重新 fetch；上述为当前本地可验证的远端跟踪引用，不声称已同步到远端最新状态。
- 工作区存在其他任务遗留的 staged/未跟踪文件及一个与本轮无关的未解决合并冲突（`docs/project/README_项目文档索引.md`，`UU`）；本轮未修改、未暂存、未提交这些文件。
- `docs/project/08_THESIS_RESEARCH_PRINCIPLES.md` 在仓库中不存在；缺失项如实记录，不臆造内容。

## 2. 历史排重结论（按 6 类状态）

| 方向/方法 | 状态分类 | 依据与结论 |
|---|---|---|
| OBB、PCA、Ellipse、Union PCA/Contour | 1 已完成，不重复 | 历史几何比较已完成；OBB 是当前形态法基线，Union PCA 几何定义与 Card 不等价 |
| Skeleton-mid | 1 已完成，仅诊断对照 | 历史五折/外部队列有局部收益但前瞻未复现且存在碎片级失败；不作为本轮新方法 |
| Radon、Fourier、Tensor Voting、M06-A/B/C、GVD | 1/5 已完成或 NO-GO | 作为独立 Card 方向源均未改善；M02 仅有尾部诊断价值，不重复相同机制 |
| D4 Equivariant | 5 明确 NO-GO | Fold 0 配对未改善，已终止 |
| C1-C3 原始图像方向估计 | 5 明确 NO-GO | 图像修正相对 OBB/Skeleton 净有害，已终止 |
| Side Head、Residual Head、Boundary Loss、Topology Loss | 5 明确 NO-GO | 历史单变量/结构实验未通过门槛，不重复相同机制 |
| ACM、HNFP、MSBNP、ID1 质心/热图 | 5 明确 NO-GO | 历史实现与评价均未支持继续 |
| HET-Merged、E2、E3、JT、SEL-L | 1 已完成 | HET-Merged 是中孕源域参考，不是早孕 E0-R 基线；SEL-L 不再增加同机制迁移训练 |
| Stage-wise 权重漂移 | 1 已完成审计 | 仅诊断，不重复 |
| REF-P0、REF-CARE 合成负样本 | 5 明确 NO-GO | 特征迁移/合成负样本预检未通过；外部验证受红线禁止 |
| M1/M3 ID6-only | 2/6 条件性证据 | 外部队列局部正向、Prospective 有伤害；不能外推为通用有效，不重复相同机制 |
| Card 特征适配与区域聚合 | 6 已有正向信号 | 历史 Fold 0 多 seed 稳定改善约 −1.26°，但仍落后 OBB/Skeleton；如实记录，不重新包装为新方法 |
| PVNet、PAF、Deep Hough Transform | 3 已设计未训练 | 仅有设计与可行性研究，无真实新监督训练；不得只借名称实现不同机制 |

## 3. 候选方法池（12–16 个，按机制区分）

候选池共 13 项：模块 A 6 项（其中 1 项与历史 MSBNP 机制重叠，明确排除）、模块 B 6 项、模块 C 1 项；12 项为机制不同的可评估候选。实际实施 5 个有效单模块、STAG（v1 异常）、4 个 A+B 组合和 1 个 C 后处理。

### 3.1 模块 A：关键解剖结构表征与关系建模

| 方法 | 原始论文/年份 | 核心机制 | 与历史差异 | 数据适配 | 预期终点 | 复杂度 | GPU 成本 | 是否实施 |
|---|---|---|---|---|---|---|---|---|
| RRG（Region Relation Graph） | 关系推理/图消息传递（Scarselli et al., 2009；Santoro et al., 2017） | 6 个解剖区域的描述子+相对位置做边消息传递，再回写 decoder 特征 | 历史 Side Head/区域聚合是单区域或全局池化；RRG 显式建模区域间关系 | 仅用现有 7 类分割 mask 的 soft 区域，无新标注 | Card/Full MAE、ID4/ID5 Dice | 中 | 低（+约 0.3M 参数） | 已实施，60 epoch 完成并评价（见 5.1） |
| Region-Conditioned FiLM | FiLM: Perez et al., AAAI 2018 | 全局 6 区域上下文生成通道级 scale/shift 调制 decoder 特征 | 与 RRG 不同：无成对消息传递，是全局条件化；与历史区域聚合不同：直接调制特征而非只聚合角度 | 现有 mask soft 区域 | Card/Full MAE | 低 | 低（+约 0.4M 参数） | 已实施，60 epoch 完成并评价（见 5.1） |
| Cross-Region Axial Attention | Attention U-Net: Oktay et al., MIDL 2018 | 以区域关系为 query/key 的轴向注意力聚合 | 历史未训练该机制；需与普通 attention 区分 | 现有 mask | Card MAE | 中 | 中 | 候选，未实施 |
| OBB-Conditioned Deformable Sampling | S²A-Net: Han et al., TGRS 2021；RoI Transformer: Ding et al., CVPR 2019 | 用预测 OBB 决定局部特征采样位置，减少轴对齐卷积混入背景 | 历史 OBB 只做后处理；本方法把 OBB 作为特征读取坐标系 | 需 Pred OBB（由 mask 计算） | Card/Full MAE | 高 | 中 | 候选，未实施 |
| Region-Aware Multi-Scale Pyramid | PSPNet: Zhao et al., CVPR 2017；DeepLabv3+: Chen et al., ECCV 2018 | 在多个 decoder 尺度用 soft 区域 mask 做空间金字塔池化与跨尺度融合，提供区域尺度上下文 | 与 FiLM 的全局通道调制、RRG 的成对关系不同；不改变损失函数，不重复历史区域聚合 | 现有 mask 的多尺度 soft 区域，无新标注 | Card/Full MAE | 中 | 中 | 候选，未实施 |
| Cross-Region Prototype Contrastive | 原型对比学习（与历史 MSBNP 有重叠） | 区域原型对比 | 历史 MSBNP 已 NO-GO，机制重叠 | 现有 mask | 不适用 | 中 | 中 | 不建议实施（避免重复） |

### 3.2 模块 B：Card 局部方向证据学习与轴线估计

| 方法 | 原始论文/年份 | 核心机制 | 与历史差异 | 数据适配 | 预期终点 | 复杂度 | GPU 成本 | 是否实施 |
|---|---|---|---|---|---|---|---|---|
| LAEA（Local Axial Evidence Aggregation） | 受 PVNet（Peng et al., CVPR 2019）关键点投票与项目 2026-12-05 设计启发 | 在最终 decoder 特征上预测空间双角方向场与可靠性，ID4/ID5 区域归一化池化，学习两区域可靠性融合；辅助监督不改分割输出 | 历史 M1/M1.1 是全局池化角度头且未进入正式几何；PVNet 原论文是关键点投票，本实现是方向场+区域池化适配，非原论文完整机制 | 由现有 mask 的 ID4/ID5 构造 soft 区域；监督为病例级 GT 角度的双角余弦，不假设存在像素级方向 GT | Card/Full MAE | 中 | 低（+约 0.6M 参数） | 已实施，60 epoch 完成并评价（见 5.1） |
| STAG（Axial Structure Gate） | 结构张量/相干性（Weickert, IJCV 1999）启发 | 从 decoder 特征计算局部结构张量、相位与相干性，学习连续方向条件门控 | 与历史 D4 推理集成不同：单次前向、连续可训练门控；与 C1-C3 不同：作用于特征而非原图灰度规则 | 现有图像与 mask，无新标注 | Card/Full MAE | 低 | 低（+约 0.1M 参数） | v1 训练在 Epoch 1 NaN；已修复平坦区域不可微点，未复训 |
| AHD（Angular Hypothesis Distribution） | 离散角度假设/分类分布（受 Hough/方向 bin 思想启发；非原论文完整机制） | 对 ID4/ID5 与全局预测 K=36 个轴向 bin 分布，期望方向用于辅助监督 | 与 LAEA 的密集向量场不同：区域级离散假设分布；与 Radon/Fourier 不同：可学习特征+监督 | 病例级 GT 角度构造 bin 软目标/余弦监督 | Card/Full MAE | 低 | 低（+约 0.2M 参数） | 已实施，60 epoch 完成并评价（见 5.1） |
| PAF-style Cross-Region Support Field | OpenPose PAF: Cao et al., CVPR 2017 | ID4/ID5 之间有限支持带上的方向一致性线积分 | 历史未训练；与 LAEA 的区域内证据不同 | 由 mask 构造支持带；无原始 PAF 标注 | Card MAE | 中 | 中 | 候选，未实施 |
| PVNet-style Line Parameter Voting | PVNet: Peng et al., CVPR 2019 | 像素方向投票到 (θ,ρ) 参数空间 | 历史仅设计；需真实投票训练，不能只借名 | 需构造弱监督，ρ 无 GT，仅 θ 可监督 | Card MAE | 高 | 中 | 候选，未实施 |
| DHT-style Learned Hough | Deep Hough Transform: Zhao et al., TPAMI 2021 | 可学习 Hough 参数空间累加 | 历史仅设计 | 需方向场监督 | Card MAE | 高 | 中 | 候选，未实施 |

### 3.3 模块 C：Reference 轴可靠恢复（最多一个后处理方向）

| 方法 | 原始论文/年份 | 核心机制 | 与历史差异 | 数据适配 | 预期终点 | 复杂度 | GPU 成本 | 是否实施 |
|---|---|---|---|---|---|---|---|---|
| REF-ID6-SAFE | 组件可靠选择（项目自有设计；参考连通域鲁棒统计） | 仅当 ID6 最大组件发生改变且面积占比通过 5% 安全门时替换；永不重选 ID1 | 与历史 REF-P0/REF-CARE 不同：不做特征迁移/合成负样本，只做安全门组件选择 | 现有 Pred Mask ID1/ID6 | Reference/Full MAE | 低 | 0（CPU 内部评价） | 已实现并完成内部 621 例与 campaign Fold-0 后处理评价（见 5.2） |

## 4. 本轮已实现与实验配置

### 4.1 深度模块与 Trainer

- `experiments/NEXT_ROUND_CAMPAIGN_V1/modules.py`：RRG、FiLM、STAG、LAEA、AHD 与 `CampaignUNet`。
- `src/nnunet_ext/campaign_v1.py`：6 个 Trainer，统一 60 epoch、seed 42、batch seed 1042、确定性训练、单线程 augmenter、关闭 `torch.compile`。
- 初始化：`local/sel_enc_f0/init/e0r_init_v1.pth`，只复制 396 个匹配的 `PlainConvUNet` 基础键；新模块随机初始化；缺失/多余基础键 fail-closed。
- 预检：`scripts/80_campaign_v1_preflight.py` 对 6 个 arm 全部通过 3 通道前向/反向/梯度/checkpoint round-trip；`local/campaign_v1/preflight/preflight.json` 状态 `PASS`。

### 4.2 训练预算与调度

- 数据：Dataset501_EarlyRetroCardiac，2d，Fold 0（496 训练 / 125 验证），3 通道 RGB，patch 768×768，batch 5。
- 预算：60 epoch（依据 E0-R 曲线：约 50 epoch 后 Pseudo Dice 进入平台；单 epoch 约 80–120 秒，60 epoch 约 1.5–2 小时/实验）。
- 评价：统一 `checkpoint_best.pth` + `--disable_tta` + `nnUNetv2_predict` + 官方 `evaluate_mask_dir`；不混用训练结束时的 `validation/`（final + mirroring TTA）。
- GPU 调度：仅使用用户指定的四张物理 GPU 0/5/6/7；识别并允许共享本项目 `nnUNetTrainer_E0R_DR`；不杀、不打断其他进程；同卡允许 2 个 campaign 实验，总物理 GPU 不超过 4。

## 5. 实验状态与结果

### 5.1 已完成：预检与 6 个单模块 Fold-0 实验

- 10 个网络（6 个单模块 + 4 个组合）真实 3 通道预检全部 `PASS`，包括前向、反向、有效梯度、checkpoint round-trip；STAG 另外通过了平坦输入梯度检查。产物：`local/campaign_v1/preflight/preflight.json`。
- 4 个组合 arm 的 1-epoch GPU smoke 全部正常结束并保存 checkpoint，1-epoch Mean Validation Dice 为 0.3701–0.3911；smoke checkpoint 已清理。
- 正式评价协议：Dataset501_EarlyRetroCardiac Fold 0，125 例；`checkpoint_best.pth`、`nnUNetv2_predict --disable_tta`、固定 GT `local/phase0/fixed_gt_v1.csv`、官方 `evaluate_mask_dir`、配对 bootstrap 10,000 次（seed 42）。

| Arm | N valid | Card MAE | Ref MAE | Full MAE | Full P95 | Full >10° | Full >20° | ID1 Dice | ID4 Dice | ID5 Dice | ID6 Dice |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 125 | 3.6141 | 2.3651 | **4.1549** | 11.2313 | 0.064 | 0.016 | 0.8978 | 0.9582 | 0.9513 | 0.9574 |
| rrg | 125 | **3.4736** | 2.6546 | 4.3482 | 11.7126 | 0.088 | 0.016 | 0.8951 | 0.9591 | 0.9537 | 0.9573 |
| film | 125 | 3.5582 | **2.3490** | **4.0803** | 11.8476 | 0.064 | 0.008 | 0.8972 | 0.9601 | **0.9540** | **0.9579** |
| laea | 125 | 3.6067 | 2.5347 | 4.2140 | **11.1308** | 0.096 | 0.016 | 0.8959 | 0.9596 | 0.9534 | 0.9571 |
| ahd | 125（Ref/Full n=124） | 3.5562 | 2.3731 | 4.1465 | 11.2016 | 0.073 | 0.008 | 0.8920 | **0.9602** | 0.9527 | 0.9577 |
| stag（v1 异常） | 125（Ref/Full n=0） | 29.9318 | — | — | — | — | — | 0.0000 | 0.0257 | 0.5748 | 0.7979 |

配对 bootstrap（相对 campaign baseline；负值表示改善）：

- RRG：Card Δ **−0.1405°** [−0.8624, +0.3958]；Ref Δ +0.2895° [−0.1666, +1.0686]；Full Δ +0.1932° [−0.6477, +1.0080]。
- FiLM：Card Δ −0.0559° [−0.7820, +0.4662]；Ref Δ −0.0161° [−0.1441, +0.1138]；Full Δ **−0.0747°** [−0.8517, +0.4905]；P95 反而升高。
- LAEA：Card Δ −0.0074° [−0.7114, +0.4966]；Ref Δ **+0.1696°** [+0.0070, +0.3545]（显著变差）；Full Δ +0.0590° [−0.6756, +0.5937]。
- AHD：Card Δ −0.0579° [−0.7196, +0.4321]；Ref Δ +0.0133° [−0.1208, +0.1542]；Full Δ +0.0133° [−0.6900, +0.5226]（Ref/Full n=124；1 例 Reference 轴不可计算）。
- STAG：Card Δ +26.3177° [+21.3160, +31.7019]；Ref/Full 无有效配对。

STAG 异常审计：正式日志显示 Epoch 0 正常、Epoch 1 `train_loss nan` / `val_loss nan`，此后所有 Pseudo Dice 为 0；`checkpoint_best.pth` 实际停留在 Epoch 1，因此不能视为正常 60-epoch 模型。根因定位为结构张量相干性中 `atan2(0,0)` 与 `sqrt(0)` 在平坦特征区的不可微梯度；已将实现改为归一化张量分量 + 平坦区安全分支，CPU 单测和 GPU 预检均通过有限梯度验证，但本轮未重新训练 v1。

与既有 E0 Fold-0 对照（125 例；E0 为 300 epoch 对照）比较：E0 Card 3.2454°、Ref 2.2141°、Full 3.6394°（P95 10.4056°）。campaign baseline Full Δ +0.5155° [−0.0935, +1.3553]；FiLM Full Δ +0.4408° [+0.0423, +0.8898]；RRG +0.7087° [+0.1266, +1.4320]；LAEA +0.5745° [+0.1371, +1.0210]；AHD +0.5309° [+0.1933, +0.8831]。因此 60-epoch campaign 单模块尚无证据超过 E0，亦不能把 FiLM 的宽 CI 小降幅宣称为有效。A+B 组合结果见 5.3。

### 5.2 已完成：REF-ID6-SAFE 内部 CPU 评价

- Retrospective 621 例 OOF 评价（n=621；Ref/Full 有效 620 例）：
  - ARM0 Ref MAE 2.4684°、Full MAE 3.6369°。
  - ARM1 与 ARM0 完全一致（`id6_selected_changed_n=0`，安全门未触发）。
  - ARM2 改变 13 例，Ref Δ −0.0014° [−0.0182, +0.0141]；Full Δ +0.0158° [0.0000, +0.0414]，无改善、略差。
  - 未对外部 GO/NO-GO 作判断；Multicenter 442 与 Prospective 411 始终未读取。
- 产物：`local/campaign_v1/ref_id6_safe/internal_summary.json`、`internal_case_level.csv`。
- 将同一 REF-ID6-SAFE 安全门应用到 9 个有效 campaign Fold-0 arm（5 个单模块 + 4 个 A+B 组合）：全部 `changed_mask_n=0`，Ref/Full Δ 均为 0；仅 `film_ahd` 有 1 例 ID6 候选组件被 5% 安全门拒绝，未改变 mask。产物：`local/campaign_v1/ref_id6_safe_campaign/summary.json`、`case_level.csv`；脚本：`scripts/85_eval_ref_id6_safe_campaign.py`。
- 因此在本轮 Fold 0 上，A+C、B+C、A+B+C 分别等价于 A、B、A+B；C 未提供额外增益，也未造成伤害。

### 5.3 已完成：4 个 A+B 组合 Fold-0 实验

组合设计为 2×2：模块 A 取 FiLM（单模块 Full 方向性最好）与 RRG（单模块 Card 最好、用于检验 B 能否抵消 Reference 退化）；模块 B 取 LAEA（密集局部方向证据）与 AHD（离散假设分布，单模块 Full 最好）。统一预算：60 epoch、seed 42、batch seed 1042、Fold 0、同一 E0R 基础初始化；A 模块先精修 decoder 特征并重算分割 logits，B 模块在精修后的特征/概率上计算辅助方向损失（推理时不改变分割张量）。

| Arm | 组合 | Trainer | GPU | PID | 状态 | 最终 Mean Validation Dice | 日志 |
|---|---|---|---:|---:|---|---:|---|
| film_laea | FiLM + LAEA | nnUNetTrainer_CampaignFiLM_LAEA | 0 | 2314436 | completed (rc=0) | 0.9281 | `local/campaign_v1/logs/formal_e60_s42_film_laea.log` |
| film_ahd | FiLM + AHD | nnUNetTrainer_CampaignFiLM_AHD | 5 | 2314437 | completed (rc=0) | 0.9264 | `local/campaign_v1/logs/formal_e60_s42_film_ahd.log` |
| rrg_laea | RRG + LAEA | nnUNetTrainer_CampaignRRG_LAEA | 6 | 2314438 | completed (rc=0) | 0.9261 | `local/campaign_v1/logs/formal_e60_s42_rrg_laea.log` |
| rrg_ahd | RRG + AHD | nnUNetTrainer_CampaignRRG_AHD | 7 | 2314439 | completed (rc=0) | 0.9288 | `local/campaign_v1/logs/formal_e60_s42_rrg_ahd.log` |

- 6 个单模块均按同一协议运行 60 epoch；日志均到达 `Validation complete`（STAG 的最终 Mean Validation Dice 为 0.0，见 5.1 异常审计），`run_manifest.json` 的 `running` 字段为启动时快照、未在结束后回写；收尾 `ps` 确认 PIDs 1297840–1297845 均已退出。
- 4 个组合均正常完成 60 epoch，`local/campaign_v1/run_manifest_combos.json` 状态 `completed`、`returncode=0`，完成时间 2026-12-29 03:49:43 CST。
- 评价协议与单模块一致：`checkpoint_best.pth` + `nnUNetv2_predict --disable_tta` + 固定 GT `local/phase0/fixed_gt_v1.csv` + 官方 `evaluate_mask_dir` + 配对 bootstrap 10,000 次（seed 42）。

| Arm | N valid | Card MAE | Ref MAE | Full MAE | Full P95 | Full >10° | Full >20° | ID1 Dice | ID4 Dice | ID5 Dice | ID6 Dice |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| film_laea | 125 | 3.4675 | 2.4182 | 4.1423 | 11.1576 | 0.072 | 0.008 | 0.8947 | 0.9614 | 0.9547 | 0.9576 |
| film_ahd | 125 | 3.5592 | 2.3081 | 4.2189 | 11.0743 | 0.080 | 0.016 | 0.8968 | 0.9571 | 0.9511 | 0.9569 |
| rrg_laea | 125 | 3.5746 | 2.3594 | 4.1357 | 10.1213 | 0.064 | 0.008 | 0.8969 | 0.9562 | 0.9505 | 0.9568 |
| rrg_ahd | 125 | **3.4012** | **2.3079** | **4.0825** | 11.0287 | 0.064 | 0.008 | **0.9002** | 0.9598 | 0.9553 | 0.9581 |

配对 bootstrap（相对 campaign baseline；负值表示改善）：

- film_laea：Card Δ −0.1466° [−0.8882, +0.3914]；Ref Δ +0.0531° [−0.0848, +0.2065]；Full Δ −0.0126° [−0.7721, +0.5403]。
- film_ahd：Card Δ −0.0549° [−0.8092, +0.6343]；Ref Δ −0.0570° [−0.2271, +0.1067]；Full Δ +0.0640° [−0.7293, +0.7708]（方向性变差）。
- rrg_laea：Card Δ −0.0395° [−0.7295, +0.4928]；Ref Δ −0.0057° [−0.1521, +0.1367]；Full Δ −0.0193° [−0.7156, +0.4903]。
- rrg_ahd：Card Δ **−0.2129°** [−0.9707, +0.3395]；Ref Δ −0.0571° [−0.2199, +0.0998]；Full Δ **−0.0724°** [−0.8842, +0.5113]。
- 所有组合的 Full 配对 CI 均跨 0；campaign 内部所有 arm 两两比较的 Full CI 也均跨 0，不能宣称任一组合显著优于 baseline 或单模块。

与既有 E0 Fold-0 对照：组合 Full 均显著差于 E0（正值表示更差）：film_laea +0.5029° [+0.1511, +0.8585]；film_ahd +0.5795° [+0.0314, +1.1909]；rrg_laea +0.4962° [+0.1180, +0.8777]；rrg_ahd +0.4431° [+0.0896, +0.7882]。因此 60 epoch 组合仍不能替代 300 epoch E0 对照。

尾部与类别分层（描述性，不作显著性宣称）：

- 以 baseline Full >10° 定义严重失败组（n=8），其余为典型组（n=117）。baseline 严重组 Full 18.6091°、典型组 3.1666°。
  - film_laea：严重组 13.2882°（Δ −5.3209°，7/8 改善）；典型组 3.5170°（Δ +0.3504°）。
  - film_ahd：严重组 13.8837°（Δ −4.7255°，5/8 改善）；典型组 3.5581°（Δ +0.3915°）。
  - rrg_laea：严重组 13.7790°（Δ −4.8302°，5/8 改善）；典型组 3.4763°（Δ +0.3097°）。
  - rrg_ahd：严重组 12.3004°（Δ −6.3088°，5/8 改善）；典型组 3.5206°（Δ +0.3540°）。
- baseline Full >20° 的 2 例：film_laea 两例均改善（均值 33.8772° → 14.3900°）；rrg_ahd 一例明显改善、一例略差（均值 16.2657°）。
- 类别分层（Ne n=115、Po n=10；Po 样本少，仅描述）：baseline Ne Full 3.7903°、Po 8.3481°。组合相对 baseline 的 Full 变化：film_laea Ne +0.0046° / Po −0.2099°；film_ahd Ne +0.0641° / Po +0.0623°；rrg_laea Ne +0.0110° / Po −0.3676°；rrg_ahd Ne −0.0196° / Po −0.6800°。
- 综合判断：组合的收益集中在严重失败尾部，但典型病例普遍变差；`rrg_ahd` 是组合中 Card、Reference、ID1 Dice 与 >10° 尾部最好的候选，单模块 `film` 的 Full 4.0803° 与 `rrg_ahd` 4.0825° 基本持平；`film_laea` 仅在 >20° 极端尾部有信号，`film_ahd`/`rrg_laea` 不优先。所有结论均来自 Fold 0、单 seed、60 epoch 筛选，不能外推为总体有效。

## 6. 下一步与断点恢复

1. 当前无 campaign_v1 训练或评价进程在运行；PIDs 2314436–2314439 均已 `returncode=0` 退出。不得重复启动同名 trainer，也不得打断 GPU 0/5/6/7 上其他任务。
2. 本轮结论为 Fold 0、seed 42、60 epoch 短预算筛选：不立即扩大到 Fold 1 或五折；所有 60 epoch arm 仍落后既有 300 epoch E0 对照。
3. 若继续扩展，优先验证 `rrg_ahd`（Card 最佳、严重尾部有信号），其次单独分析 `film_laea` 的 >20° 尾部机制；需在匹配 E0 的训练预算或预注册多 seed 方案下复现，不能把当前宽 CI 小降幅写成有效。
4. STAG v1 因 Epoch 1 NaN 无效；代码已修复并经过平坦区梯度测试，但优先级低于 `rrg_ahd` 复现，本轮不重训。
5. 复现命令（仅当需要重算，不要重新训练）：
   ```bash
   python scripts/83_evaluate_campaign_fold0.py \
     --results-root local/campaign_v1/results_nnunet \
     --out-dir local/campaign_v1/evaluation \
     --arms baseline,rrg,film,laea,ahd,film_laea,film_ahd,rrg_laea,rrg_ahd

   python scripts/85_eval_ref_id6_safe_campaign.py \
     --arms baseline,rrg,film,laea,ahd,film_laea,film_ahd,rrg_laea,rrg_ahd
   ```
6. 断点信息：主报告为本文件；实验配置与调度记录在 `local/campaign_v1/`；单模块与组合指标在 `local/campaign_v1/evaluation/`；REF-ID6-SAFE 结果在 `local/campaign_v1/ref_id6_safe_campaign/`；外部 Multicenter 442 / Prospective 411 保持封存，下一轮不得读取。
