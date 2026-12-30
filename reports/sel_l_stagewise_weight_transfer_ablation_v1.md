# SEL-L Stage-wise 与 SideLoss 权重迁移消融实验 v1（进行中）

**日期：** 2026-12-30

**状态：** Fold 1 六臂训练与统一评价完成；预注册门控 NO-GO，未启动下一批训练；Stage 3 维持历史 NO-GO

**主代码目录：** `experiments/SEL_L_STAGEWISE_TRANSFER_ABLATION_V1/`

**本地产物根目录：** `local/sel_l_stagewise_transfer_ablation_v1/`

---

## 1. 三个必须分开的因素

| 因素 | 定义 | 本实验处理 |
|---|---|---|
| A. 中孕 SideLoss 对 Encoder 的影响 | 中孕训练时 SideLoss 经 Decoder 回传到共享 Encoder，改变迁移源权重 | 四组 W000/W005/W010/W020，固定早孕迁移 Stage 0–2 |
| B. 中孕 SideHead 参数迁移 | 将 66 参数的 `1×1 Conv2d(32→2)` SideHead 加载到早孕网络 | 复用历史 A/B/C Fold 0；结论 NO-GO，不重训 |
| C. 早孕 SideLoss | 早孕阶段对 ID4/ID5 增加左右成员辅助监督 | 本轮所有新训练臂均不使用 |

所有新训练臂均不包含 SideHead，不使用早孕 SideLoss，不加载中孕 Decoder、中孕分割头或 SideHead。

---

## 2. 历史实验审计与排重

### 2.1 已完成的 SideLoss 中孕训练

`local/het_merged_sideloss_sensitivity/results_nnunet/.../fold_all/checkpoint_final.pth` 中四组均完整训练 300 Epoch：

| 组 | λ | 文件 SHA256 | 参数量 | SideHead |
|---|---:|---|---:|---|
| W000 | 0.00 | `06e793eb...2677` | 46,339,361 | 66 参数 |
| W005 | 0.05 | `0b0369a5...18b1` | 46,339,361 | 66 参数 |
| W010 | 0.10 | `a5cf0030...c35d` | 46,339,361 | 66 参数 |
| W020 | 0.20 | `ccec9638...f286` | 46,339,361 | 66 参数 |

四组共享同一初始化快照、seed 42 / batch seed 1042，Encoder 均为 18,881,184 参数；实际 checkpoint 已逐项加载复核。

### 2.2 已完成的 C-3b/C-3d 早孕迁移

- C-3b 已完成四组 Fold 0 早孕训练，每组仅迁移对应中孕全 Encoder，早孕 Decoder/7 类头重新初始化，无 SideHead、无早孕 SideLoss。
- C-3d 已完成 Fold 0 统一评价（125 例，旧固定 OBB 几何，2,000 次 Bootstrap）。结果无显著 λ 效应、无单调剂量趋势：
  - Card MAE：λ0 `3.327°`、λ0.05 `3.330°`、λ0.10 `3.200°`、λ0.20 `3.371°`。
  - λ0.10−λ0：`−0.127°`，95% CI `[−0.415,+0.178]`，跨 0。
  - λ0.20−λ0：Card `+0.044°`、Full `+0.210°`，多数指标恶化。
- C-3d 仅完成 Fold 0，且使用全 Encoder 迁移与旧固定几何评价；本轮不重复 Fold 0，也不把 C-3d 当作新确认实验的结果。

### 2.3 SideHead A/B/C（复用，不重训）

历史 S4b 已对 W010 SideHead 的 A/B/C 完成 Fold 0 评价并判定 NO-GO：B−A、C−B、C−A 的角度差异 CI 全跨 0；B/C 相对 A 的 ID1 Dice 均下降 0.0060，超过预设 0.005 保护门限。本轮不重新开展 SideHead 参数迁移。

### 2.4 关键源 checkpoint 不一致审计

现有 SEL-L 五折使用的中孕源是 `6ef6e640...`（`nnUNetTrainer_HETPSMMid`，SHA256 `6ef6e640...`），而 C-3d 四组 λ 系列的 W010 是 `a5cf0030...`（`nnUNetTrainer_HETMergedSideW010`）。两者均为 λ=0.10，但不是同一训练权重：

- 各 Encoder Stage 相对 L2 差 `1.194–1.277`；
- 余弦相似度仅 `0.178–0.265`；
- 四个 W 组共享同一受控初始化快照，`6ef6e640...` 是独立训练结果。

因此不能把 W010 的 Stage 3–7/全层结果直接与既有 SEL-L（`6ef6e640...` Stage 0–2）当成同源 Stage 对照。本实验采用受控且分阶段门控的方案：**Stage-wise 三臂全部固定 W010**；Stage 2 的 SideLoss 确认固定 Stage 0–2，并复用第一阶段 W010_S02。既有 SEL-L 五折结果继续作为历史方法对照保留，但不混作同源 Stage 基线。

---

## 3. 分阶段 GO/NO-GO 设计（Fold 1）

选择 **Fold 1**（C-3d 未使用；497 train / 124 val，E0-R 与历史 SEL-L 均有既有 checkpoint 可作外部参照）。

所有新臂共同配置：E0-R 初始化快照（文件 SHA256 `e479c9cf...2f72`，content SHA256 `605f4127...90a4`）、早孕 PlainConvUNet 7 类、Decoder/分割头与 E0-R 逐张量一致、seed 42 / batch seed 1042、300 Epoch、SGD lr 0.01、PolyLR、batch 5、patch 768×768、相同增强与确定性开关。

### 3.1 第一优先级：Stage-wise Transfer（Fold 1 已完成）

- 只开展 `W010_S02`、`W010_S37`、`W010_S07` 三臂。
- 复用既有 E0-R Fold 1 对照，不重复训练。
- 固定中孕源 W010、早孕 E0-R 初始化、训练配置与 seed。
- 完成后评价 Card、ID4/ID5、Reference 与 Full Angle；只有结果支持 Stage 0–2 的选择性迁移，才考虑细分 Stage 0–1 与 Stage 2，不预先增加实验。
- 当前运行分配：GPU 4 并行 `W010_S02`、`W010_S37`；GPU 5 运行 `W010_S07`，总物理 GPU 数 2。首 epoch 耗时 `78.16–89.03 s`，预计完成时间为 `09:08–10:03`，无法在 09:00 前完成，因此未采用单卡三并发。
- Fold 1 结果不支持 Stage 0–2 的选择性迁移，因此未细分 Stage 0–1/Stage 2，也未启动五折扩展。

### 3.2 第二优先级：SideLoss Ablation（Fold 1 已完成）

- 固定 Stage 0–2，使用同源 W000/W005/W010/W020。
- 复用 Stage 1 的 `W010_S02`，因此仅新增 `W000_S02`、`W005_S02`、`W020_S02` 三个训练实验。
- 早孕阶段不使用 SideLoss，也不加载 SideHead。
- 历史 C-3d Fold 0 直接复用但不重复训练；其全 Encoder 迁移和旧固定 OBB/2,000 次 Bootstrap 评价协议与本轮不同。
- 若四组无可信剂量趋势，不继续增加 λ 搜索。
- 用户于 `2026-12-30 03:08` 明确要求在 Stage 1 运行期间填充 GPU 5 剩余槽位及空闲 GPU 6–7，因此 Stage 2 提前启动；两轴仍分别分析，不混为 Stage × λ 全因子。
- Fold 1 未观察到可信 λ 剂量趋势，因此不扩大 λ 搜索，也不启动五折扩展。

### 3.3 第三优先级：SideHead（历史 NO-GO，当前不启动）

- 复用历史 A/B/C Fold 0 NO-GO 结果，不重复训练。
- 只有前两阶段出现值得进一步研究的证据，且提出与历史 A/B/C 不同的科学假设时，才重新设计 SideHead 实验。

### 3.4 实验臂与门控状态

| 实验臂 | 中孕源 | λ | 迁移 Stage | 参数占比（Encoder / 整网） | 门控状态 |
|---|---|---:|---|---:|---|
| W010_S02 | W010 | 0.10 | 0–2 | 1.525% / 0.621% | Fold 1 完成；Stage 1/2 共享 |
| W010_S37 | W010 | 0.10 | 3–7 | 98.475% / 40.128% | Fold 1 完成 |
| W010_S07 | W010 | 0.10 | 0–7 | 100.000% / 40.749% | Fold 1 完成 |
| W000_S02 | W000 | 0.00 | 0–2 | 1.525% / 0.621% | Fold 1 完成 |
| W005_S02 | W005 | 0.05 | 0–2 | 1.525% / 0.621% | Fold 1 完成 |
| W020_S02 | W020 | 0.20 | 0–2 | 1.525% / 0.621% | Fold 1 完成 |

不做 Stage × λ 全因子；SideHead 仍不得启动。

---

## 4. CPU 预检结果（PASS）

预检脚本：`experiments/SEL_L_STAGEWISE_TRANSFER_ABLATION_V1/preflight.py`

完整六臂兼容性预检（保留）：`local/sel_l_stagewise_transfer_ablation_v1/cpu_preflight/preflight.json`

Stage 1 三臂定向复核：`local/sel_l_stagewise_transfer_ablation_v1/cpu_preflight/stage1_reverify.json`

| 检查项 | 结果 |
|---|---|
| E0-R 初始化快照 SHA/content SHA | 通过 |
| W000/W005/W010/W020 源 SHA | 通过 |
| 目标 Stage 与源逐张量相等 | 六臂预检通过；Stage 1 三臂复核通过 |
| 非目标 Stage、Decoder、7 类头与 E0-R 逐位相等 | 六臂预检通过；Stage 1 三臂复核通过 |
| SideHead 泄漏检查 | 六臂均无 SideHead |
| 真实 `nnUNetTrainer_*` CPU `initialize()` | 六臂预检与 Stage 1 三臂复核均通过 |
| 网络签名 | 396 个 state_dict 项，46,335,249 个唯一参数 |
| 前向/反向传播 | 256×256 合成输入；每臂 7 个深度监督输出、148/148 梯度张量非零且有限 |
| Fold 隔离 | 与 `local/phase0/fold_v2.csv` 一致；497 train / 124 val，无重叠；External 853 不进入训练 |
| 去重检查 | 新六臂 Fold 1 均无既有 checkpoint；E0-R 与历史 SEL-L Fold 1 基线存在且 SHA 匹配 |

单元测试：`11/11` 通过。六臂预检仅用于保留兼容性证据，不代表 Stage 2 已获准训练。

---

## 5. Fold 1 统一评价结果

六个新臂均完成 300 Epoch、exit 0，`checkpoint_best` 对应 Epoch 300；评价使用 124 例 Fold 1、`checkpoint_best + --disable_tta`，全部病例有效。表中为 MAE（度），ID4/ID5 为 Dice。

| 模型 | Card OBB | Card Skel | Card TLS | Ref B0 | Ref Hull | Full Skel+B0 | Full Skel+Hull | Full TLS+B0 | Full TLS+Hull | ID4 | ID5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E0-R | 3.176 | 3.349 | 2.513 | 2.445 | 2.057 | 3.402 | 3.241 | 3.193 | 3.035 | 0.9621 | 0.9628 |
| SEL-L legacy | 3.587 | 3.145 | 2.662 | 2.371 | 2.016 | 3.044 | 2.932 | 3.263 | 3.110 | 0.9601 | 0.9597 |
| W010_S02 | 3.392 | 3.376 | 2.648 | 2.376 | 2.004 | 3.466 | 3.316 | 3.108 | 3.034 | 0.9643 | 0.9612 |
| W010_S37 | 3.367 | 3.659 | 2.467 | 2.329 | 1.972 | 3.395 | 3.253 | 2.967 | 2.849 | 0.9641 | 0.9630 |
| W010_S07 | 3.136 | 3.298 | 2.313 | 2.303 | 1.958 | 3.220 | 3.035 | 2.821 | 2.713 | 0.9662 | 0.9613 |
| W000_S02 | 3.296 | 3.118 | 2.428 | 2.373 | 2.064 | 3.133 | 2.998 | 2.935 | 2.806 | 0.9641 | 0.9624 |
| W005_S02 | 3.301 | 2.838 | 2.796 | 2.303 | 1.976 | 3.201 | 3.016 | 3.106 | 2.978 | 0.9624 | 0.9609 |
| W020_S02 | 3.598 | 2.355 | 2.426 | 2.283 | 1.994 | 2.763 | 2.668 | 2.869 | 2.737 | 0.9617 | 0.9628 |

### 5.1 Stage-wise 门控结果

- `W010_S02 − E0-R`：Card/Reference/Full 差异均不显著；Full Skel+B0 `+0.064°` CI `[-0.249,+0.418]`，Full TLS+B0 `-0.085°` CI `[-0.420,+0.219]`。不支持 Stage 0–2 优于早孕基线。
- `W010_S37 − W010_S02`：Full Skel+B0 `-0.071°` CI `[-0.446,+0.361]`，Full TLS+B0 `-0.142°` CI `[-0.395,+0.107]`，均跨 0。
- `W010_S07 − W010_S02`：Full TLS+Hull `-0.321°` CI `[-0.669,-0.022]`，原始 `p=0.037`，但 BH `q=0.295`；Skeleton 组合 CI 跨 0。
- `W010_S07 − E0-R`：Full TLS+B0 `-0.372°` CI `[-0.722,-0.065]`，原始 `p=0.016`、BH `q=0.263`；Full TLS+Hull `-0.322°`，原始 `p=0.041`、`q=0.295`；Full Skeleton 与 Card 未显示一致优势。

**判定：** 未支持 Stage 0–2 的选择性迁移，不启动 Stage 0–1/Stage 2 细分，不进入五折扩展。全 Encoder 的 Midpoint-TLS 信号仅为未通过 BH 的探索性观察。

### 5.2 SideLoss 门控结果

- 四组相对 `W000_S02` 无单调剂量趋势。`W020_S02 − W000_S02` 的 Full TLS+B0 为 `-0.066°` CI `[-0.263,+0.127]`，Full Skel+B0 为 `-0.371°` CI `[-0.971,+0.054]`，均跨 0。
- `W010_S02 − W005_S02` 的 Skeleton Card 反而恶化 `+0.538°` CI `[+0.025,+1.268]`，原始 `p=0.031`、BH `q=0.763`。
- `W020_S02 − E0-R` 虽有 Full TLS 名义改善（原始 `p=0.0068`），但相对 `W000_S02` 无显著差异；Skeleton Card 均值改善由单个极端病例驱动（均值 `-0.995°`、配对中位数仅 `-0.078°`），OBB Card 反而 `+0.421°`。

**判定：** 无可信 SideLoss 剂量趋势，停止 λ 搜索与五折扩展。

---

## 6. 正式评价与资源规则（后续若获明确覆盖授权）

1. **当前门控状态：** Stage 1 为 `NO-GO for expansion`，Stage 2 为 `NO-GO for lambda expansion`，Stage 3 SideHead 为 `CLOSED_HISTORICAL_NO_GO`；没有启动下一批训练。
2. **正式评价：** 若用户明确覆盖门控并指定五折候选，仍必须完成 Retrospective 五折 OOF，然后冻结候选并完成 External Multicenter 442、Prospective 411、External 853；Card 评价 Skeleton-mid/Midpoint-TLS，Reference 评价 B0/Hull，报告四种 Full Angle 组合，并与 D7/D8/D9 及 high_consensus 比较。External 不参与筛选、调参或训练轮次选择。
3. **统计：** UID 配对 Bootstrap 10,000 次、seed 42、95% CI、原始 p、BH 校正及改善/恶化/持平病例数。
4. **GPU 规则：** 当前六臂已结束，GPU 4–7 已释放。后续任何新一批训练严格执行最多四张物理 GPU、每张 GPU 只运行一个本轮实验；不为占满 GPU 而增加实验。

---

## 7. 当前状态

- Phase 0 只读审计：完成。
- Phase 1 分阶段门控配置：完成；Stage 1 启动脚本：`experiments/SEL_L_STAGEWISE_TRANSFER_ABLATION_V1/run_stage1_fold1.sh`。
- Phase 2 CPU 预检：完整六臂 PASS；Stage 1 三臂定向复核 PASS。
- 实验状态文件：`experiments/SEL_L_STAGEWISE_TRANSFER_ABLATION_V1/experiment_state.json`。
- GPU 训练：**六臂均已完成 300 Epoch、exit 0**；`W010_S02/W010_S37/W010_S07/W000_S02/W005_S02/W020_S02` 的 `checkpoint_best` 与 `checkpoint_final` 齐全，GPU 4–7 已释放。
- Fold 1 评价：完成。汇总、逐例表与配对统计分别位于 `local/sel_l_stagewise_transfer_ablation_v1/evaluation_fold1/{summary.json,case_level.csv,paired_bootstrap.csv}`。
- 后续训练：**未启动**。按预注册门控，没有满足扩展条件的候选；SideHead 仍为 `CLOSED_HISTORICAL_NO_GO`。若覆盖该门控扩展五折，需明确指定候选臂。
