# HET-Merged Phase 7.1：分母核对、局部 Oracle、边界带对照、Boundary Loss 公式核实与训练兼容性审计 v1

**日期：** 2026-12-17
**性质：** CPU 只读审计 + 冻结预测确定性重算 + `/tmp/p71*` 只读诊断 + 联网文献/DOI 核实。**未训练、未推理、未用 GPU；未修改 GT、预测、Fold、checkpoint、历史报告、正式训练代码；未执行任何 Git 写操作。**
**唯一新增文件：** 本报告。临时脚本在 `/tmp/p71*`，完成后清理。
**不重写、不改动** `reports/het_merged_segmentation_training_optimization_phase7_v1.md`（Phase 7）；本报告只做 Phase 7.1 的六项增量核实。

---

## 0. C-3b 运行状态（先检查，未干扰）

| 臂 | λ | 状态 | Mean Validation Dice |
|---|---|---|---|
| `early_w000` | 0.00 | **DONE** 300 epoch | 0.93424 |
| `early_w005` | 0.05 | **DONE** 300 epoch | 0.93567 |
| `early_w010` | 0.10 | **DONE** 300 epoch（19:32 结束，exit=0） | 0.93589 |
| `early_w020` | 0.20 | **运行中**（22:01 仍在推进，约 Epoch 76/300，属另一会话） | — |

- **C-3b 统一评价（`scripts/56_…`）尚未运行**；`local/het_merged_sideloss_sensitivity/` 下无任何逐例 CSV。
- 本沙箱 `nvidia-smi` 驱动不可达，无法读取 GPU；`early_w020` 进程不在本 shell 命名空间内。
- 本轮**未终止/未重启/未覆盖**任何文件；`early_w020` 仍在跑，本报告不触碰其结果目录。

---

## 1. 621/619 分母差异（逐例定位，已核实）

冻结输入（只读）：
- `local/evaluation_merged/skeleton_mid_reevaluation/case_level.csv` SHA256 `a5818e12…dbf98`
- `local/phase0/fold_v2.csv` SHA256 `88b29820…09d414`
- `local/phase0/manifest_local_v1.csv` SHA256 `b5481a04…64e0d56`

retrospective development_5fold 共 **621** 例。冻结基线（同 UID 配对，本轮独立重算一致）：

| 轴 | 有效分母 | MAE |
|---|---|---|
| Card | **621** | 2.6520 |
| Reference | **620** | 2.4670 |
| Full | **620** | 3.1008 |

**621→620 出局第 1 例：** `CASE-df5c316c67|Ne|retrospective`
- HET 预测**完全无 ID1 类**（`dice_id1=0.00098`，预测标签集 `{0,2,3,4,5,6}`，缺 1），`HET_ref_available=False` → Reference/Full 为 NaN。
- 这是 Reference/Full 分母 621→620 的唯一原因，属**真实无输出**，不是静默删除。

**620→619（Card oracle 子集）出局第 2 例：** `CASE-9ac1b96d3d`
- 该例 GT 的 ID6 骨架/`fixed_card(gold)` 非有限（骨架退化），只在“把某类整体替换为 GT”的 oracle 子集中进一步剔除；**不影响 band/oracle 主体**，也不影响 Card 621 基线分母。

**结论：** 正确共同分母为 Card 621、Reference 620、Full 620。所有逐例比较均按**同 UID 配对**，未跨分母直接相减。

---

## 2. 三组局部 Oracle（已核实，2000 次 UID 配对 bootstrap）

方法：保持 M3-H2 + Fixed Skeleton-mid 前置不变，仅把**单个类别的几何来源替换为 GT**，测量“该类完全正确时的上限”。
（前置已核实：M3-H2 在 Internal 仅改变 2 例，且这 2 例 `fixed_card(pred)==fixed_card(m3)`，故 Card oracle 直接用 pred 计算无误。）

### 2.1 Reference：ID1 / ID6 质心 → GT（分母 620）

| Oracle | ΔMAE | 95% CI | 判定 |
|---|---|---|---|
| ID1→GT 质心 | **+0.0099** | [−0.1311, +0.1581] | 无收益 |
| ID6→GT 质心 | **+0.0205** | [−0.3157, +0.2823] | 无收益 |
| ID1+ID6 同时→GT | **+0.0137** | [−0.3322, +0.2692] | 无收益 |

→ **Reference 已达 oracle 上限**：即使 ID1/ID6 质心完全正确，MAE 也只变化约 ±0.01–0.02°，CI 全部跨 0。**Reference 侧无可用空间。**

### 2.2 Card：ID4 / ID5 / ID6 单类替换 → GT

| Oracle | n | ΔMAE | 95% CI | 判定 |
|---|---|---|---|---|
| ID4→GT | 620 | +0.0898 | [−0.1981, +0.4367] | 无收益 |
| ID5→GT | 620 | −0.1576 | [−0.4256, +0.0921] | 不显著 |
| **ID6→GT** | 619 | **−0.3345** | **[−0.5839, −0.1283]** | **显著** |
| ID4+ID5→GT | 620 | −0.3206 | [−0.5997, −0.0787] | 显著 |
| ID4+ID6→GT | 618 | −0.2724 | [−0.5050, −0.0694] | 显著 |
| ID5+ID6→GT | 618 | −0.2551 | [−0.4894, −0.0442] | 显著 |
| ID4+ID5+ID6→GT | 618 | −0.2551 | [−0.4894, −0.0442] | 显著 |

→ **Card 侧唯一的显著 oracle 空间来自 ID6（胸腔）**，单类 −0.33°（CI 不含 0）。ID4/ID5 单独无显著空间。

---

## 3. 2/5/10 px 边界带对照与联合修正（已核实）

方法（**oracle 上界，非可部署算法**）：band = `dilate(GT,r) XOR erode(GT,r)`；把预测中落在 GT band 内的像素替换为 GT 值，再重算几何。**使用了 GT，因此是上限估计。**

### 3.1 Card band（分母 621）

| 半径 | ID4 | ID5 | ID6 | ID4+5 | ID4+5+6 |
|---|---|---|---|---|---|
| r=2 | −0.1340 | +0.0422 | **+0.0880** | +0.0931 | +0.0880 |
| r=5 | −0.1285 | −0.0504 | **−0.1061** | −0.1120 | −0.1061 |
| r=10 | −0.1415 | −0.0705 | **−0.1194** | −0.1194 | −0.1194 |

配对 bootstrap（r=5 ID6）：Δ−0.1061 [−0.3861, +0.1510]，改善 308 / 恶化 312 / 不变 1 → **不显著**。
**关键现象：r=2 的 ID6 band 使 Card 变差（+0.088），r=5/10 才转正。** 说明 Card 轴对贴近 GT 的窄带修正方向敏感；小半径 band 修正会反向推动骨架中轴。

### 3.2 Reference band（分母 620）

| 半径 | ID1 | ID6 | ID1+6 |
|---|---|---|---|
| r=2 | −0.0498 | −0.1485 | −0.1451 |
| r=5 | — | — | −0.1016 |
| r=10 | — | — | −0.0531 |

配对 bootstrap（r=5 ID1+6）：Δ−0.1006 [−0.4175, +0.1260] → **不显著**，且与 §2.1 的 Reference oracle“无空间”结论一致（band 收益不来自质心，而来自局部像素扰动，属 oracle 噪声级别）。

### 3.3 联合修正（Card band456 + Ref band16，分母 620，base Full 3.1008）

| 半径 | Full MAE | ΔFull | 95% CI | ΔRef |
|---|---|---|---|---|
| r=2 | 2.7382 | −0.3626 | [−0.6325, −0.1148] | −0.1436 |
| r=5 | 2.7611 | −0.3397 | [−0.5983, −0.0915] | −0.1006 |
| r=10 | 2.7518 | −0.3491 | [−0.6274, −0.0862] | −0.0528 |

**联合 ΔFull 的 CI 均不含 0，但这是“同时用 GT 像素替换 band”的 oracle 上界，不是可部署算法。** 不得据此宣称任何真实收益。

### 3.4 Fold 一致性（暴露不稳定性）

- Card band5 ID6 逐折 Δ：F0 −0.090 / F1 −0.175 / F2 −0.067 / F3 −0.494 / **F4 +0.295**（方向翻转）。
- Ref band5 ID1+6 逐折 Δ：F0 +0.260 / F1 +0.058 / F2 +0.063 / F3 −0.550 / F4 −0.334（方向翻转）。

→ band 收益**跨折方向不一致**，进一步支持“属 oracle 噪声 / 未证明可部署”。

---

## 4. Kervadec Boundary Loss 原始公式与 DOI 独立核实（已联网核实）

**DOI 更正（Phase 7 §5 有误）：** Phase 7 写作 `10.1016/j.media.2020.101701` 是**错误**的。
**正确 DOI：`10.1016/j.media.2020.101851`**（Kervadec, Bouchtiba, Desrosiers, Granger, Dolz, Ben Ayed, *Boundary loss for highly unbalanced segmentation*, Medical Image Analysis, Vol 67, 101851, 2021；Elsevier）。预印本 arXiv 1812.07032v4（MIDL 2019, PMLR 102:285–296）。

**原始公式（据原文与官方实现核实）：**

- 有符号距离函数：`φ_G(q) = −D_G(q)` if `q∈G`，否则 `+D_G(q)`（**无平方、无归一化**）。
- 损失：`L_B(θ) = ∫_Ω φ_G(q)·s_θ(q) dq`（原文 Eq.5）。
- 官方仓库 `LIVIAETS/surface-loss`：`SurfaceLoss = (probs * dc).mean()`；`one_hot2dist` 用 `dist_out*negmask − (dist_in−1)*posmask`（**内部为负**，与上式一致）。

**符号语义（§5 复核）：** `∂L_B/∂p(q) = φ_G(q)`。即 **GT 前景处（φ<0）损失把 p 往上推；GT 背景处（φ>0）把 p 往下推。**

---

## 5. 合成梯度方向验证（已核实）

对上述参考实现做 6 类合成测试（`/tmp/p71_synth_grad.py`、`/tmp/p71_synth_grad2.py`）：

| 测试 | 结果 | 期望 | 通过 |
|---|---|---|---|
| 完美 mask | loss −0.8119，梯度≈0 | ≈0 | ✅ |
| 过分割（外扩 7px 环） | 假环梯度 +0.0003 | >0（压 p） | ✅ |
| 欠分割（内缩 7px 环） | 缺失环梯度 −0.0001 | <0（抬 p） | ✅ |
| 局部外凸（FP 舌） | 凸区梯度 +0.0017 | >0 | ✅ |
| GT 内背景岛（FP 孔） | 孔内梯度 +0.0002 | >0 | ✅ |
| FN 缺失区 | 缺失区梯度 −0.0017 | <0 | ✅ |
| 旋转 90°/平移 7,−5 | loss 完全一致（−0.8119） | 不变 | ✅ |
| band r=2/5/10 裁剪 | 符号与全图一致 | 一致 | ✅ |
| 平移 1/2/4/8px | loss 单调 −0.7913→−0.7470→−0.5765→+0.1534 | 单调增 | ✅ |

> **说明：** Phase 7 遗留脚本把“孔内期望”注释为 `>0` 但打印 −0.0017；本轮用**语义明确的重建**（GT 内挖背景岛、预测不挖）复核，确认孔内梯度实为 **+0.0002（>0，方向正确）**，原脚本的“孔”构造实为“FN 缺失区”，注释错位，公式本身无误。

---

## 6. 真实 Fold 0 Batch 的 Loss 梯度与训练兼容性（CPU，已核实）

真实数据：`nnUNetPlans_2d/card_0000.b2nd` `(3,1,647,642)`；经**真实 `nnUNetDataLoader`** 取样得 patch `(1,3,768,768)`，target `(1,1,768,768)`，标签 `{−1,0,…,6}`，padding `−1` 占 310038/589824 px。

- **关键机制核实：** nnU-Net 训练管线含 `RemoveLabelTansform(-1, 0)`，把 padding `−1` 替换为背景后才进 loss。**直接对原始 target 调 `DC_and_CE_loss` 会因 `index -1 is out of bounds` 报错**（复现确认）；按管线语义 `−1→0` 后正常。任何新增边界损失**必须与 `RemoveLabelTansform` 顺序一致**，否则崩溃或把 padding 当类别。
- checkpoint `checkpoint_best.pth`（`current_epoch=300`）可严格 `load_state_dict(strict=True)`，前向输出 `(1,7,768,768)`。
- 真实 `L_seg`（`batch_dice=True`，与 2d 配置一致）：**−0.98852**（`L_dc −0.99253`，`L_ce 0.00402`）。
- 边界损失（ID1+ID6，按 §4 公式）：r=2 −0.4853 / r=5 −1.1731 / r=10 −2.1405。
- **梯度量级比（同权重）：** `‖g_seg‖=1.69e−4`，`‖g_boundary‖=4.41e-4` → **boundary 梯度约为 seg 的 2.6 倍**；λ 校准值 `λ≈‖g_seg‖/‖g_bd‖≈0.38` 才能使两者量级相当（供 B3 第 8 条“λ 用训练数据校准”参考，**非验证集调参**）。
- bf16 有限性：`L_seg`、`L_boundary` 在 CPU autocast bf16 下均有限。
- 可训练参数：**46335249 / 46335249 全部 requires_grad**——`experiments/HET_PSM/early_trainer.py` **无任何 `requires_grad=False`/冻结逻辑**，优化器为全参数 SGD。**B1 encoder 只作初始化来源，早孕训练时不被冻结**，与任务书一致。
- 类别像素量（本 patch）：ID1=6758、ID4=3843、ID5=3498、ID6=76421 → ID1/ID4/ID5 为**极小结构**，边界损失在这些类上会被少数像素主导，需谨慎加权。

> CPU 限制：本轮只做前向 + 单次 backward 的梯度量级检查，**未做 optimizer.step**，**未启动训练**。完整一步训练（含增强流、AMP scaler、多 iter）需 GPU，标记为未执行。

---

## 7. 决策

### 7.1 Reference 分支：**NO-GO**
- §2.1 oracle 显示 ID1/ID6 质心→GT 的 Δ 约 +0.01–0.02°，CI 全部跨 0 → **Reference 已达几何上限**。
- 因此任何以 ID1/ID6 边界/质心为目标的边界监督**无法改善最终 Reference/Full**；§3.2 band 收益不显著且跨折翻转。
- **结论：Reference 侧不再投入边界损失类训练优化。**

### 7.2 Card 分支：**CONDITIONAL GO（仅限 ID6 边界）**
- §2.2 唯一显著 oracle 空间来自 **ID6**：Δ−0.3345 [−0.5839, −0.1283]，CI 不含 0 → **存在真实可争取空间**。
- §3.1 band r=5/10 对 ID6 点估计 −0.11（约 oracle 的 1/3），但 **CI 不显著、跨折方向翻转、r=2 反向（+0.088）** → 可部署收益**尚未证明**。
- §6 证明边界损失在真实 Fold 0 batch 上可算、梯度方向正确、bf16 有限、与 `RemoveLabelTansform` 兼容；λ≈0.38 可对齐量级。
- **CONDITIONAL GO 判据：** 仅针对 ID6，λ 由训练数据校准；若 Fold 0 出现 ID6 边界改善且 **Card MAE 的配对 95% CI 不含 0**，则进入五折；否则 **NO-GO**。
- **明确 NO-GO 条件：** ① Card MAE 配对 CI 跨 0；② ID4/ID5/ID1 分割明显受损；③ 收益仅由少数极端病例驱动；④ 出现 r=2 式反向（窄带修正反而变差）。

### 7.3 可部署性提醒
§3.3 联合 ΔFull 的显著性来自**用 GT 像素替换 band** 的 oracle，**不得**当作真实系统收益。真实收益必须来自不含 GT 的训练/后处理算法，并在 Fold 0 配对评价中体现。

---

## 8. 未完成 / 未执行项（如实标记）

| 项 | 状态 |
|---|---|
| C-3b 统一评价（`scripts/56_…`） | **未运行**（`early_w020` 训练中，避免干扰） |
| 真实一步训练（增强流 + AMP + optimizer.step） | **未执行**（CPU 无 GPU） |
| 可部署边界损失算法的 Fold 0 训练 Pilot | **未执行**（需人工批准，且待 `early_w020` 结束） |
| External 853 任何使用 | **未使用** |

## 9. 文件与清理
- **新增：** 仅本报告 `reports/het_merged_segmentation_training_optimization_phase7_1_v1.md`。
- 临时文件 `/tmp/p71*`（含 `p71_core.csv`、`p71_band.csv`、`p71_summary.json`、`p71_bandci.json`、合成/真实 batch 脚本）为可复现证据，留在 `/tmp`，**未写入仓库**；清理在报告定稿后执行。
- **未修改** GT、预测、Fold、checkpoint、历史报告、正式训练代码；**未执行** Git 写操作。
