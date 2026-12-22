# HET-Merged 基线实现与版本边界审计 v1

只读审计（2026-12-13）。未训练、未推理、未改动任何文件；统计数字均引自既有报告，本轮只核验了实现与 SHA256。

---

## 1. HET-Merged 训练结构

### 1.1 中孕预训练（B1）

| 项 | 值 | 证据 |
|---|---|---|
| 数据集 | `Dataset507_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890`，890 例 | `local/.../Dataset507.../dataset.json`（`numTraining: 890`） |
| 标签 | 0–8，9 类含背景：`{0,1,2,3,4,5,6,7,9->8}`，ID8 并入 ID6 | 同上 `labels` |
| 网络 | `HETPSMPlainConvUNet` = 原版 PlainConvUNet（8 stage，32→512，768² patch，batch 5）+ 1×1 Side Head（32→2，66 参数） | `experiments/HET_PSM/het_psm_unet.py:16-48`；`nnUNetPlansFrom501.json` `architecture` |
| Side 目标 | ID1,2→Left(ch0)，ID3,4→Right(ch1)，其余（含 5–8）ignore | `side_membership.py:33-34`、`side_membership_targets()` |
| Side Loss | 逐像素 `BCEWithLogits`，掩码后按 case 求均值，再对有效 case 求均值；无有效像素时返回可微 0 | `side_membership.py` `masked_side_bce()` |
| 权重 | `SIDE_WEIGHT = 0.1`，`loss = l_seg + 0.1*l_side` 单次 backward | `mid_trainer.py:16, 93` |
| 梯度路径 | Side Head 通过 decoder 最后一 stage 的 forward hook 取特征；梯度经 decoder 回传到共享 encoder，与 L_seg 梯度相加后统一 `clip_grad_norm_(12)` | `mid_trainer.py:86-96`；`reports/het_psm_side_loss_audit_v1.md:20-24` |
| 训练 | 300 epoch，fold=all，**随机初始化（非 E1-Merged）** | `reports/e3_het_merged_training_report_v1.md:98-108` |
| checkpoint | `local/het_psm_merged/mid_pretraining/.../fold_all/checkpoint_final.pth`<br>SHA256 `6ef6e64089a8575a05625623a685c021709730b349e898e1d04a6e8ea01edeb6` | 本轮实测一致 |

结构图（中孕）：

```
image ─ encoder(8 stage) ─ decoder(7 upsample stage) ─┬─ seg head(9 类, 深监督) ─ L_seg
                                   │ hook: 最后 stage 特征  └─ side_head 1×1(32→2) ─ MaskedBCE(ID1-4) ─ 0.1·L_side
```

### 1.2 早孕微调（B2，5 折）

| 项 | 值 | 证据 |
|---|---|---|
| 迁移参数 | **仅 encoder**：256 个 state_dict 条目 / 64 个唯一张量，逐折与 B1 全部相等 | `local/het_psm_merged/encoder_audit/encoder_transfer_fold_{0..4}.json` |
| 丢弃 | 中孕 decoder（140 条、50.95M 参数）与 Mid side head（2 条） | 同上 `mid_decoder_entries_discarded:140`、`side_head_entries_in_mid_checkpoint:2` |
| 早孕网络 | 标准 PlainConvUNet，**无 side_head**（构建时显式断言） | `early_trainer.py:6, 86-88`；checkpoint 中 `side_head.` 键数 = 0（strings 核验） |
| Decoder/Seg Head | 随机初始化，迁移过程修改 0 条 | `early_trainer.py:3-6`；审计 `decoder_and_seg_entries_modified_by_transfer:0` |
| 早孕 Side Loss | **不使用** | `early_trainer.py:6` |
| 训练 | 300 epoch，E0 原始五折，优化器不恢复 | `early_trainer.py:30` |
| checkpoint（fold0 best） | `local/het_psm_merged/early_finetune/.../fold_0/checkpoint_best.pth`<br>SHA256 `dfca8dcc9d72a51eac2373641bdb89e0ff95498c8eddfb317d0475fffddcb36f` | 本轮实测一致 |

结构图（早孕）：

```
image ─ encoder(来自 B1, 可训练) ─ decoder(随机) ─ seg head(7 类早孕, 随机) ─ L_seg(仅此项)
                                         side head：不存在
```

历史 B2（`experiments/HET_PSM/config.json`）同样是 `side_head_in_early_network:false`、`early_side_loss:false`；Merged 版只把数据集换成 Dataset507、类别换成 9 类，训练协议不变。

---

## 2. M3-H2 定义（`scripts/50_cardiac_anchor_component_selection.py`）

| 问题 | 答案 | 行号 |
|---|---|---|
| ID4/ID5 如何构造锚点 | 各自取最大 8 连通分量，取并集 H；`R=sqrt(area/π)` | `anchor_h2()` 50-64 |
| 多分量如何处理 | 只用最大分量算锚点，**碎片不删除** | 同上 |
| ID6 如何选 | 与 ID1 一样：对每个候选分量算 `dn=距离锚点/R`、`rho=质心到锚点/R`，用训练折 GT 先验给 `score()`，取最高分 | `candidate_features` 67-87、`score` 100-106 |
| ID1 是否参与选择 | **是**，与 ID6 同规则（M3 = score 选 ID1 + score 选 ID6） | `evaluate_case` 165-172 |
| 先验来源 | 训练折 GT（内部按折留出；外部用全部 621 训练 GT） | `main()` 235-241 |
| 选不出时 | 若该标签无分量则 comp=None；`selected_mask` 清空该标签后不写回 | `selected_mask` 130-137 |
| 是否改原 Mask | 仅在内存副本上替换 ID1、ID6；ID4/5/6 之外像素不变 | 同上 |
| 参数 | 无阈值的调参项；`d/R、ρ/R` 高斯打分，σ 下限 1e-6 | `score` 102 |
| 与后续最大连通域实验的区别 | F/R/C/C2/C2S 会**删除** ID4/ID5/ID1 碎片（`scripts/51_...py`），不属于 M3-H2 | 见 §4 |

---

## 3. Card 轴方法

### 3.1 Fixed Skeleton-mid（`analyze_corridor.py`、`51_...py::fixed_card`）

- 输入：`(mask==6) & (D4<=18.78) & (D5<=18.78)` 的走廊二值图。
- 步骤：`skimage.skeletonize` → `_prune` 5 轮端点修剪（`SPUR_ROUNDS=5`）→ 保留最大 8 连通骨架 → 两遍 BFS 取最长路径 → 两端各裁 `MID_DROP=0.20` → 中段点集 TLS（SVD 主轴，180° 轴角）。
- 固定参数：**18.78 px 半径**、5 轮修剪、20% 裁边、路径最少 3 点。

### 3.2 Multi-scale（`scripts/37_card_axis_multiscale_persistence.py`）

- 尺度：`RADII=(4.695, 9.39, 14.085, 18.78, 23.475, 28.17)`，共 6 级，基线 `BASE_INDEX=3`（18.78）。
- 每级跑同一 Skeleton-mid 管道，保留中段路径点。
- 相邻尺度路径匹配：KD-tree，`MATCH_TOL=2.0 px`，双向覆盖均 ≥`MATCH_MIN=0.5` 视为连续。
- 轨迹：从基线向两侧扩展的极大连续区间；要求 ≥`MIN_SCALES=3` 级；选取准则 = 级数最多 → 与基线路径重叠最高 → 起点最小。
- 方向：区间内各尺度 TLS 角的**二倍角加权平均**（`axial_weighted_mean`，等权）。
- 参数分属：尺度半径与基线 18.78 由上一轮固定 Skeleton-mid 决定（纯经验，单位 px，**与图像分辨率绑定**）；2.0 px 容差、0.5 覆盖、3 级下限为工程/统计约定，无直接文献依据。

### 3.3 五种问题

1. 人为固定：18.78、5 轮、20%、2.0 px、0.5、3 级、6 级半径表。
2. 有依据的只有“骨架 + 主轴 TLS”这一数学构造；其余阈值均为经验。
3. 分辨率依赖：18.78、4.695–28.17、2.0 px 全部按像素给出；UIT 图像尺寸差异大时尺度含义不一致。
4. 病例间不稳定来源：ID4/5 锚点缺失或碎片、ID6 多连通分量导致最大连通骨架≠真实胸腔、20% 裁边在短路径上跳变、Multi-scale 选中区间在病例间宽度变化。
5. Multi-scale 实际增加的是“在不同走廊宽度下路径是否保持”的一致性约束，用来筛掉只在单一半径成立的骨架；在 External 上其增量 CI 跨 0（−0.018° [−0.069, +0.033]）。多尺度输出率：External 853→852 有效（1 例无输出）；Internal 621→619。

---

## 4. A/B/C/D 真实配置

来源 `reports/het_m3_multiscale_failure_analysis_v1.md:5`，并核对 `scripts/50`（M3）、`37`（Multi-scale）：

| 组 | 模型预测 | 分量选择 | Card | Reference |
|---|---|---|---|---|
| A | HET-Merged（Merged B2 ensemble / OOF） | 原始 | Fixed Skeleton-mid | 原始 ID6→ID1 最大分量质心 |
| B | 同上 | 原始 | Multi-scale | 原始 |
| C | 同上 | **M3-H2** | Fixed Skeleton-mid | M3 选出的 ID1/ID6 |
| **D** | 同上 | **M3-H2** | **Multi-scale** | M3 选出的 ID1/ID6 |

- M3 从 C 组开始启用；Multi-scale 从 B 组开始、D 组转用 M3 后的 Mask。
- A/B/C/D 全部使用**同一份 HET-Merged 预测**（`skeleton_mid_reevaluation/case_level.csv` 中 `HET_pred_path`）。
- Ref 与 Card 使用同一批病例；Multi-scale 3 例无输出时配对取共同 UID（852/853），描述性 MAE 用各自身分母。
- **D 组确认为 HET-Merged + M3-H2 + Multi-scale Skeleton。**
- 失败分析中的极端病例（`case_Prospective_Po_01`、`case_371ea3fff6`、`case_Multicenter_Po_02` 等）属 **D 组版本**；后续最大连通域实验（F/R/C2/C2S）未替换 D 的任何一例作为基线——它只给出独立的新增结论（`het_largest_component_anchor_pilot_v1.md`），两者不混用。

---

## 5. 下一阶段冻结基线

| 模块 | 状态 |
|---|---|
| HET-Merged checkpoint | **冻结**（B1 `checkpoint_final` SHA 6ef6e640…；B2 五折 `checkpoint_best` SHA 见 §1.2） |
| 数据集与 Fold | **冻结**（E0 五折；Internal 621 OOF / External 853 ensemble） |
| M3-H2 | **冻结**（`scripts/50` 现状） |
| Reference Axis | **冻结**（M3 后的 ID6→ID1 最大连通分量质心） |
| Card 后处理 | **可替换**（本阶段唯一研究变量） |
| Full Angle 计算 | **冻结**（`acute_angle_between_lines`） |
| 评价病例与统计口径 | **冻结**（同一 UID、10000 次 seed=42 配对 Bootstrap、95% CI） |

后续 Card 研究的问题域：在 M3-H2 的固定 ID1/ID6 与同一 HET-Merged 预测上，寻找比 Fixed Skeleton-mid / Multi-scale Skeleton 更稳健、固定参数更少（尤其是不依赖像素半径）的 Card 方向估计方法。本轮不指定具体算法。

---

## 6. 未解决 / 无法核实

- B1 的每 epoch `L_seg` 与 `L_side` 数值未落盘，Side Loss 实际贡献无法量化（`reports/het_psm_side_loss_audit_v1.md`）。
- Side Loss 权重敏感性实验（`experiments/HET_MERGED_SIDE_SENSITIVITY/`）只有就绪报告，**未运行**，0/0.05/0.10/0.20 四臂均无结果。
- 早孕新鲜 decoder 是否与 E0 的 `init` 分布完全一致，仅由代码保证（`net.apply(net.initialize)`），无独立快照对比。
