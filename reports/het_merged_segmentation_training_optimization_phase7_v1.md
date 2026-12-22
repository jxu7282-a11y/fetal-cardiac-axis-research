# HET-Merged Phase 7：分割训练优化空间审计与新方案设计 v1

**日期：** 2026-12-17
**性质：** CPU 只读审计 + 源码/checkpoint 核验 + `/tmp/p7` 只读诊断 + 针对性文献整理。**未训练、未推理、未用 GPU；未修改 GT、预测、Fold、checkpoint、历史报告、正式训练代码；未执行任何 Git 写操作。**
**唯一新增文件：** 本报告。临时脚本在 `/tmp/p7/`，已清理。

---

## 0. 执行状态（阶段 0）

| 项 | 实际状态 |
|---|---|
| GPU | 本沙箱 `nvidia-smi` 不可用（驱动不可达），无法直接读取 |
| 正在运行的训练 | **有**：`local/het_merged_sideloss_sensitivity/early_fold0_logs/early_w010.log` 在 15:26 仍推进到 **Epoch 146/300**，`checkpoint_latest.pth` 由官方 nnU-Net 每 epoch 轮转；进程不在本 shell 命名空间内（属另一会话） |
| 已完成的 C-3b 臂 | `W000`（λ=0，Dice 0.93212）、`W005`（λ=0.05，Dice 0.93335），均 300 epoch、`checkpoint_final` 存在、推理已完成 |
| 未完成 | `W010`（λ=0.10）训练中；`W020`（λ=0.20）尚未启动；**C-3b 的统一评价（`scripts/56_…`）尚未运行**，目录内无任何逐例 CSV |
| 本轮动作 | **仅只读**。未终止、未重启、未覆盖任何文件；全部诊断为 CPU 本地（不含该实验的结果目录） |

> 因此：**本轮不启动训练**，与任务书“只做审计与设计”一致。

---

## 1. HET-Merged 真实训练基线（源码 + checkpoint 核验）

### 1.1 中孕预训练 B1

| 项 | 值 | 证据 |
|---|---|---|
| 数据集 | `Dataset507_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890`，890 例 | `dataset.json` `numTraining: 890` |
| 标签 | 0–8，9 类（ID1–4 四心腔、5 胸椎、6 胸腔含原 8、7 心内缘、8 室间隔原 9） | 同上 `labels` |
| 网络 | `HETPSMPlainConvUNet` = PlainConvUNet（8 stage，32→512，patch 768²，batch 5）+ 1×1 Side Head(32→2, 66 参数) | `experiments/HET_PSM/het_psm_unet.py`、`mid_trainer.py:16,39` |
| Side 目标 | ID1,2→Left；ID3,4→Right；其余 ignore | `side_membership.py:33-34` |
| Side Loss | 逐像素 `BCEWithLogits`，掩码后按 case 均值，再对有效 case 均值；`L = L_seg + 0.1·L_side` 单次 backward | `mid_trainer.py:16,93` |
| 优化器 | SGD，`initial_lr=1e-2`，`momentum=0.99`（nesterov），`wd=3e-5`，PolyLR，梯度裁剪 12 | `nnUNetTrainer` 默认 + `debug.json` |
| 训练 | 300 epoch，`fold=all`（train==val 890），250 train / 50 val iter，oversample 0.33 | `debug.json`、训练日志 |
| 初始化 | **随机**（非 E1-Merged） | `reports/e3_het_merged_training_report_v1.md:98-108` |
| checkpoint | `…/NNUNetTrainer_HETPSMMid__nnUNetPlansFrom501__2d/fold_all/checkpoint_final.pth`，SHA256 `6ef6e640…edeb6` | 本轮 hash 一致 |

### 1.2 早孕微调 B2（五折）

| 项 | 值 | 证据 |
|---|---|---|
| 迁移 | **仅 encoder**：256 state_dict 条目 / 64 唯一张量，逐折与 B1 全等；跨折审计 JSON 存在 | `local/het_psm_merged/encoder_audit/encoder_transfer_fold_{0..4}.json` |
| 丢弃 | 中孕 decoder（140 条目）+ Mid Side Head（2 条目） | 同上 |
| 早孕网络 | 标准 `PlainConvUNet`，7 类，**无 side_head**（断言） | `early_trainer.py:6,86-88`；fold0 `checkpoint_best.pth` 实测 396 张量、`side_head` 键数 = 0 |
| Decoder/Seg Head | 随机初始化（`net.apply(net.initialize)`），迁移修改 0 条 | `early_trainer.py:3-6` |
| 早孕 Side Loss | **不使用** | `early_trainer.py:6` |
| 训练 | 300 epoch，E0 原始五折（125/124/124/124/124），优化器不恢复 | `early_trainer.py:30`、`debug.json`（batch 5、patch 768、250/50、deep supervision 开） |
| fold0 checkpoint | `…/nnUNetTrainer_HETPSMEarly__nnUNetPlans__2d/fold_0/checkpoint_best.pth`，SHA256 `dfca8dcc…dcb36f`，epoch 300，EMA 0.93402 | 本轮实测 |

### 1.3 冻结的下游与评价

- Reference = M3-H2（`scripts/51_het_m3_multiscale_joint_eval.py:217,303` 的 `connected_select` + `line_angle`）
- Card = Fixed Skeleton-mid（`scripts/51…:313-317`，18.78 px 走廊 + skeletonize + 5 轮修剪 + BFS 最长路径 + 中段 20% 裁剪 + TLS）
- Full = `acute_angle_between_lines`（`src/cardiac_axis/angles.py:47`）
- 冻结文件：预测 `local/evaluation_merged/skeleton_mid_reevaluation/case_level.csv`（SHA256 `a5818e12…`）、GT `local/phase0/fixed_gt_v1.csv`（`ca5edd88…`）、Fold `local/phase0/fold_v2.csv`（`88b29820…`）
- C 组基线：Internal Card 621 = 2.6520；Ref/Full 620 = 2.4670 / 3.1008。External 853：Card 2.5323、Ref 2.6343、Full 3.2035。High 医生 Full External = 2.8983

---

## 2. 历史训练实验去重表

状态口径：DONE＝正式训练并评价；PILOT＝真训练但单折/单种子；AUDIT＝只有数学或代码审计；LITERATURE；NOT_RUN；NO-GO＝已有明确终止结论。

| # | 实验 | 机制 | 数据/规模 | 真实状态 | 关键结果 |
|---|---|---|---|---|---|
| 1 | E2 全网络迁移 | 中孕全网络初始化 | 五折 | DONE | Dice Δ≈−0.001~−0.002；Full 与 E0 无显著差异（neutral）|
| 2 | E3 / E3-Merged Encoder-only | 仅 encoder 迁移 | 五折 | DONE | 逐层权重曲线与 Dice 与 E0 不可区分；Full CI 跨 0 |
| 3 | HET-PSM / HET-Merged B1+B2 | 中孕 + Side Head（λ=0.1）encoder 迁移 | 五折 | DONE | 类级 Dice：ID1 无变化、ID4/5/6 小幅但显著下降（−0.0014~−0.0041）；几何无稳定收益 |
| 4 | R1-C 选择性监督 | 中孕标签子集监督 | 五折 | DONE | 不优于 E3；与 E3 语义等价（Dataset 505 映射后逐像素一致）|
| 5 | M1 双轴辅助头（GAP） | Card/Ref 双 Linear 头 + 双角向量 | 五折 | DONE | 头塌缩为近常数；Internal Full 显著变差（NO-GO）|
| 6 | M1.1 双轴辅助头（4×4 池化） | 同上，仅改池化 | 五折 | DONE | 头能学到真轴（aux MAE 4.2–4.4°），但**mask 派生几何仍更好**；Full 无显著增益 |
| 7 | Side Loss 权重敏感性 C-2c（λ=0/0.05/0.10/0.20） | 中孕重新训练四组 | 300 ep ×4 | DONE（中孕） | 训练集 Dice 单调降（0.9767→0.9658，乐观指标）；Side 梯度 ~17 epoch 饱和；末期贡献 <1% |
| 8 | Side Loss 早孕迁移 C-3b | 四个中孕 ckpt → 早孕 Fold0 | 4×300 ep | **PILOT 未完成**：W000/W005 DONE，W010 训练中，W020 未启动；评价未运行 | W000 Dice 0.93212、W005 0.93335（均低于基线 0.93402）|
| 9 | ID1 Soft Centroid Loss（HET 早孕） | 可微质心 L2 | Fold0 300 ep | PILOT（DONE 单折） | ID1 Dice −0.0006、质心 −0.005px（均 CI 跨 0）；Ref +0.064；Full P95 3.14→8.76 |
| 10 | JT-C SoftCentroid | 同上（JT 架构） | Fold0 | PILOT（DONE） | ID1 定位无改善；Full +0.10（CI 跨 0）|
| 11 | JT-C-ID1Heatmap | 1×1 Conv 高斯热图（σ=5px） | Fold0 | PILOT（DONE） | Full +0.18；ID1 Dice −0.0045（显著但无意义）；Ref +0.70 |
| 12 | Topology Loss（跨孕周） | 持久同调/Betti 先验 | — | AUDIT → NO-GO | 早孕 GT 胸腔 100% 有孔、82.3% 单连通；惩罚孔洞=惩罚正确解剖 |
| 13 | 类别特异拓扑正则（ID1/4/5 无孔、ID6 环绕） | 同上细分 | — | AUDIT → NO-GO | ID1/4/5 预测新增真实孔洞 ≈0%；ID6 失败源于 FP 分量而非孔洞 |
| 14 | HN1 ID6 远端硬负样本 | `L + 0.01·(-log p_bg)` 在远端 HN 像素 | 代码+CPU 测试 | **NOT_RUN**（无正式训练） | 仅有可行性审计：严格远端纯背景岛 0/621 |
| 15 | 早孕困难负样本挖掘 | 同上，在线/离线池 | — | AUDIT → CONDITIONAL（单折在线） | 离线池不充分；仅批准单折在线机制 Pilot |
| 16 | 跨孕周解剖关系监督 T1 | 胸椎-胸腔关系 | — | **STOPPED at Stage 0** | 与正式 Reference 定义逐例差 2.84e−14（目标泄漏）|
| 17 | Source Sample Selection | 只用稳定核心集中孕样本 | — | AUDIT → CONDITIONAL（单折） | 相似度与收益 ρ<0.06；只能证伪 |
| 18 | AWCL / DSBN / ToMo / PCGrad | 各类域适应/冲突消解 | — | AUDIT → NO-GO | 标签语义不对应（心脏 MMD 最高），非统计分布问题 |
| 19 | D4 等变集成 | 8 变换概率平均 | Fold0 | DONE → gate FAILED | Full +0.119 [−0.087,+0.320]，Ref +0.029；索引 re-infer 后 Ref 反变差 |
| 20 | Side Head 直接迁入早孕 | 中孕 66 参数侧头 | — | AUDIT → CONDITIONAL | 权重可形状兼容，但输出特征空间不同，不能称“迁移” |
| 21 | Boundary / Surface / SDF / Distance-Transform Loss | — | — | **NOT_RUN** | 代码库中**没有任何实现**（只有后处理脚本里的 `signed_distance`）|
| 22 | Uncertainty-aware / Hard-example mining（早孕） | — | — | **NOT_RUN**（除 HN1 审计） | 无实现 |

**结论：** 真正跑完并评价过的训练改进只有 E2/E3/HET/R1-C（迁移族）、M1/M1.1（辅助头）、SideLoss C-2c（中孕）、三个 ID1 辅助监督 Pilot（#9–11）、D4（推理期）。**没有一条带来稳定收益。**

---

## 3. 历史方法为何失败（机制层面）

1. **迁移族（#1–4）**：早孕微调后与中孕初始化的余弦相似度只有 0.51–0.70，与"不同随机种子"同量级；心脏区 MMD 是胸腔/胸椎的 1.7–2.6 倍，**根源是标签语义不同**（中孕四心腔 vs 早孕左右心），任何对齐/正则都无法修复。
2. **辅助头（#5–6）**：#6 已证明辅助头能学到真轴，但**推理时不用它**，对 mask 几何零影响。
3. **ID1 质心/热图（#9–11）**：`/tmp/p7` 复核显示 ID1 误差形态本身不匹配这些目标——见 §4。
4. **拓扑（#12–13）**：早孕 GT 胸腔 100% 有孔（中位 5 孔），强惩罚即错。
5. **硬负样本（#14–15）**：严格远端纯背景岛在回顾队列几乎不存在（0/621），且 M3 后已修复 5/5 多中心劫持。

---

## 4. 本轮 `/tmp/p7` 只读诊断（全部用冻结预测，不训练）

### 4.1 Card 误差主要来自 ID6 掩膜，不是 ID4/ID5

对 Internal 621 例，用 GT 逐类替换预测掩膜后重跑**冻结** Fixed Skeleton-mid（仅替换该类，其余保持预测）：

| 配置 | n | Card MAE | Δ vs base |
|---|---:|---:|---:|
| base（全预测） | 619 | 2.5692 | — |
| 仅 ID6 换成 GT | 619 | **2.2347** | **−0.3345** |
| 仅 ID4/ID5 换成 GT | 619 | 2.3660 | −0.2032 |
| 全部换成 GT | 619 | 2.3045 | −0.2647 |

> ID6 单独替换的收益**大于**全替换（两者不完全可加，走廊定义非线性）。**ID6 边界质量是 Card 的第一目标。**

与之对照：把预测 ID6 再做 3px 腐蚀，Card MAE 从 2.5692 恶化到 **3.7175**（+1.15°），说明走廊对 ID6 边界位置高度敏感。

而"删除 ID6 远端假阳性分量"几乎没有作用：`clean_comp` 在 621 例上**改变了 0 例**（M3 后最大分量已含真胸腔），`clean_far`（删 >20px 远端点）只改变 3 例、Δ = −0.0117。**ID6 的问题不是分量选择，而是边界位置/面积。**

### 4.2 Reference：ID1 定位已到 Oracle 上限

| 配置（Internal 620） | Ref MAE | MedAE | P95 |
|---|---:|---:|---:|
| base | 2.4670 | 1.8447 | 5.9375 |
| ID1 换成 GT 质心 | 2.4769 | 1.9588 | 5.7344 |
| ID6 换成 GT 质心 | 2.4875 | 2.0395 | 5.7303 |
| **全 GT 掩膜（ref_gt）** | **2.4748** | 2.0597 | 5.7582 |

**把 ID1 或 ID6 换成完美 GT，Internal Reference MAE 都不会下降**（反而 +0.01°）。最大 10 例贡献总误差的 11.3%。这意味着：**在 Internal 上，Reference 后处理的输入已接近饱和；继续提升 ID1 分割精度不会再降低 Reference MAE。**

Full Angle 同样：`full_refGT`（用 GT Reference 方向）3.1684 vs `full_pred` 3.0660（+0.10）；只有 `full_bothGT`（Card 也用 GT）才降到 2.7442。

### 4.3 ID1 错误的真实形态：**不是远端岛，是"让位"到胸腔/相邻结构**

对 620 例 ID1 预测：

| 指标 | 值 |
|---|---|
| 预测/GT 面积中位 | 8236 / 8227（≈1.00，**无系统性膨胀**）|
| 主分量占比中位 | 1.000（**几乎从不碎裂**）|
| FP 像素中位距离 | **2.0 px**（**紧贴 GT 边界**）|
| FP 距 GT ≤10px 的比例：中位 / 病例占比>0.8 | 1.000 / 89.2% |
| FP 落在 GT 胸腔(ID6) 内的比例 | 中位 1.000（均值 0.987）|

即：**ID1 的假阳性几乎全部是把"胸腔/邻近组织"误标成胸椎，且发生在 GT 边界 10px 内。** 质心偏移 >10px 的 81 例中，Dice 中位 0.787，FP 比例中位 0.191；而分量数>1 的只占 3.7%。

> 这直接解释了为什么 #9–11（质心/热图）失败：它们调整的是"整体平移"，而正确目标是**边界归属**（该像素属于 1 还是 6），不是位置先验。

### 4.4 ID1 偏移与 Dice

| 偏移区间 | n | Dice 中位 | FP 比例中位 |
|---|---:|---:|---:|
| ≤2px | 164 | 0.961 | 0.033 |
| 2–10px | 375 | 0.925 | 0.064 |
| >10px | 81 | 0.787 | 0.191 |

corr(偏移, Dice) = −0.85；corr(偏移, FP 比例) = +0.51；corr(偏移, 面积比) = −0.04。**定位误差是"边界分数错配"的结果，而非几何平移。**

---

## 5. 文献（7 篇，DOI 沿用历史已核实记录；本轮无网络未复核）

| # | 文献 | DOI | 核心数学机制 | 与本项目关系 | 迁移限制 |
|---|---|---|---|---|---|
| 1 | Kervadec et al., *Boundary loss for highly unbalanced segmentation*, Medical Image Analysis 2021 (MIDL 2019) | `10.1016/j.media.2020.101701` | 用 GT 距离图对预测边界做**有符号距离积分**，只监督边界 | 直接对应 §4.3 的"边界归属"失败 | 需训练期计算 GT 距离图；对极度不规则边界要平滑 |
| 2 | Ma et al., *How distance transform maps boost segmentation networks?*, MIDL 2020 | 无 DOI（OpenReview） | 把距离图作为**额外输入通道** | 可让网络看到"距胸腔/胸椎边界多远" | 需改输入通道数与预处理，成本高，非首选 |
| 3 | Xue et al., *Shape-Aware Organ Segmentation by Predicting Signed Distance Maps*, AAAI 2020 | `10.1609/aaai.v34i07.6888` | 直接回归 SDF 再阈值化 | 形状/边界连续性 | 输出维度翻倍，推理路径改 |
| 4 | Shit et al., *clDice*, CVPR 2021 | `10.1109/CVPR46437.2021.01629` | 中心线 Dice（软骨架） | 仅对管状结构；ID1/ID6 不是管状 | 已判不适用 |
| 5 | Clough et al., *Topological Loss via Persistent Homology*, IEEE TPAMI 2020 | `10.1109/TPAMI.2020.3013679` | 可微 Betti 数 | 已由 #12–13 判 NO-GO（GT 本身有孔）| — |
| 6 | Isensee et al., *nnU-Net*, Nature Methods 2021 | `10.1038/s41592-020-01008-z` | 自配置基线 | 当前基线框架 | — |
| 7 | Oksuz et al., *Imbalance Problems in Object Detection: A Review*, IEEE TPAMI 2020 | `10.1109/TPAMI.2020.2979414` | 类不平衡的损失/采样分类学 | 为"类别特异监督"提供框架 | 目标检测，非分割 |

> 第 1 篇是本轮唯一直接对应已证实失败形态的机制；第 2–3 篇是它的两个工程变体。

---

## 6. 新训练候选（最多 3 个）

### 候选 A：**ID1 / ID6 类间边界损失（Boundary Loss，类别条件化）** — 推荐

1. **解决哪个问题？** §4.3 已证实：ID1 假阳性几乎全部落在 GT 胸腔内、边界 10px 内（FP 中位距离 2px，89% 病例 FP 距 GT ≤10px 占比 >0.8）。这是**类间边界归属**问题。
2. **类别**：ID1（胸椎）↔ ID6（胸腔）的共享边界；ID4/ID5↔ID6 次之。
3. **数学定义**（Kervadec 2021）：
   `L_bound = Σ_p s(p)·φ_G(p) / (Σ_p s(p))²`，其中 `s(p)` 为预测类别 c 的 softmax 概率，`φ_G` 为 GT 类别 c 的**截断有符号距离图**（内部负、外部正，截断 5–10 px）。类别条件化：只在 ID1 与 ID6 的**共享边界带宽**（GT 中两类距离均 ≤r）内计算，避免对 ID6 内部真实孔洞施加惩罚。
4. **与 Side Loss 区别**：Side Loss 是**区域级二分类**（左/右心），作用在中孕 decoder 末端；本候选是**边界级距离积分**，作用在早孕全分辨率输出，且直接针对类间共享边界。
5. **与 ID1 Centroid Loss 区别**：质心项是**全局平移**的标量目标（§4.2 已证明它到 Oracle 上限）；本候选是**逐像素边界位置**，能修正"整体不动但边界偏移"的病例（占 81 例 >10px 偏移中的多数）。
6. **与 Topology Loss 区别**：不涉及 Betti 数或孔洞，不惩罚 ID6 的真实孔洞。
7. **为何可能改善掩膜**：§4.1/§4.3 给出了明确的误差位置与幅度（ID6 边界错 → Card +0.33°；ID1 边界错 → Ref 无法通过后处理回收）。
8. **为何可能改善 Card/Reference**：Card 的走廊由 ID4/ID5 距离与 ID6 掩膜共同定义，ID6 边界直接决定走廊几何；ID1 边界决定 Reference 质心。**但必须接受 §4.2 的事实：Internal 上 Reference 已到 Oracle 上限，因此预期收益主要在 Card，而不是 Reference。**
9. **代码改动**：新增 `experiments/.../boundary_loss.py` + 一个 Trainer（复用 `nnUNetTrainer_HETPSMEarly`，仅覆盖 `_build_loss` / `train_step`）。不改网络结构、不加参数。
10. **参数量**：0 额外参数；3 个超参（λ、截断距离 r、边界带宽）。
11. **额外标注**：无（用现有 GT）。
12. **资源**：Fold 0 单折 300 epoch ≈ 6–9 h（与 C-3b 同量级），1 张 GPU。
13. **NO-GO 判据**：（a）ID1/ID6 的 Surface Dice 或 HD95 无改善；（b）Fold 0 Card MAE 未下降 ≥0.05°（配对 CI 不含 0）；（c）ID4/ID5 Dice 下降 >0.002；（d）Full P95 恶化 >0.5°。任一触发即终止。

### 候选 B：**ID6 距离图输入通道（Distance-map as extra input）** — 备用

- 同上失败机制，但把 GT 距离图作为**第 4 输入通道**（训练时用 GT，推理时用上一次预测的自蒸馏距离图——存在训练/推理不一致风险）。
- 优势：网络可直接感知"距胸腔边界多远"。
- 劣势：改输入通道数与预处理（需重建 nnU-Net plans），工程成本显著高于候选 A；自蒸馏闭环在超声上有失败前例。
- **判定：CONDITIONAL（仅在候选 A 的边界项无效时才考虑）**。

### 候选 C：**类别条件化的边界不确定性加权** — NO-GO（本轮）

- 需要可靠的 per-pixel 不确定性来源；项目中没有任何不确定性估计实现，且 §4.3 已显示误差集中在固定解剖位置（胸腔边界），不需要学习式不确定性。
- **不推荐**：会退化为候选 A 的一个加权变体，不构成独立机制。

---

## 7. 推荐 Fold 0 Pilot 设计（候选 A）

**预注册（训练前写死，不得依据验证集调整）**

| 项 | 规定 |
|---|---|
| 模型起点 | 冻结的 HET-Merged B1 中孕 encoder（SHA256 `6ef6e640…`），与基线**完全相同** |
| 早孕初始化 | `nnUNetTrainer_HETPSMEarly` 的 decoder/seg head 随机初始化路径不变 |
| Fold | E0 原始 Fold 0（496 训练 / 125 验证），与历史基线同 UID |
| 数据/增强/优化器 | 完全继承：batch 5、patch 768²、SGD lr 1e-2、PolyLR、300 epoch、250/50 iter、同 deep supervision、同 seed |
| 唯一变量 | `L = L_nnUNet + λ·L_boundary(ID1↔ID6 band)`，λ 由**训练 batch 梯度范数**校准（目标：边界项梯度 ≈ 5–10% 分割梯度），不看验证集 |
| 边界带宽 r | 预注册 2 个值（如 6px / 10px），在**训练集**上做梯度量级检查后固定 1 个，不扫参 |
| 产物目录 | 全新 `local/het_merged_boundary_pilot/`，绝不写入历史目录 |
| 评价 | 冻结 M3-H2 + Fixed Skeleton-mid；报告 ID1/ID4/ID5/ID6 Dice、HD95、Surface Dice、ID1/ID6 质心、Card/Ref/Full MAE、MedAE、P95、>5/10/20° 失败率、覆盖率、逐 UID 配对 Bootstrap CI |
| 分层 | Fold 0 整体 + Ne/Po（Po 仅探索） |
| 决策 | 若 Card MAE 降 ≥0.05° 且 ID1/ID6 Surface Dice 改善、其他类不退化 → 进入五折；否则 NO-GO |

**实施前必须完成的 3 项检查（不占用训练资源）：**
1. `boundary_loss` 在合成形状（圆/环/带孔矩形）上的数值自检：正确 GT 时损失 = 0，偏移时单调增加。
2. 在真实训练 batch 上做梯度范数比（与 #9 相同方法），确定 λ。
3. 确认 `L_boundary` 在 AMP 下无 NaN、无 `-1` 填充标签污染（`_seg.b2nd` 存在 `-1`，需排除）。

**同时必须接受的外部约束：** External 853 已在多轮使用，本轮**不用于任何选择**；仅在方案冻结后做一次描述性确认。

---

## 8. 最终决策

| 项 | 结论 |
|---|---|
| 当前基线 | HET-Merged（B1 中孕 λ=0.1 Side + B2 仅 encoder 迁移、早孕无 Side Loss、300ep、SGD 1e-2、五折） |
| 已真正完成 | E2/E3/HET/R1-C、M1/M1.1、SideLoss C-2c（中孕）、ID1 Centroid/SoftCentroid/Heatmap（Fold0）、D4（Fold0） |
| NO-GO | 迁移变体、AWCL/DSBN/ToMo/PCGrad、拓扑损失、类别特异拓扑、联合测量监督（目标泄漏）、D4 |
| NOT_RUN | HN1（代码+测试，未训练）、Boundary/Surface/SDF Loss、Uncertainty-aware |
| 真正未尝试 | **类间边界监督**（ID1↔ID6、ID4/5↔ID6 的共享边界） |
| 最推荐 | **候选 A：类别条件化 Boundary Loss（ID1↔ID6 带）Fold 0 Pilot** |
| 备用 | 候选 B：距离图输入通道（仅在 A 无效时） |
| 是否需要暂缓 | **不需要**：本轮有 1 个机制明确、与历史不重复、可单折验证的候选；但没有第二个独立候选，不应凑数 |

**关键警告（必须写入任何后续实验计划）：** §4.2 显示 **Internal 上 Reference 已到 Oracle 上限**（GT 替换 ID1/ID6 均不降 MAE）。因此**不应再把"改善 Reference MAE"作为训练目标**；训练的合理终点是 **Card MAE（经 ID6 边界）与 Full Angle 尾部**。若未来在 External 上 Reference 仍有空间，应先证明它不是测量定义问题（Phase 4：External GT-Mask Full 3.7109 > AI 3.2035 > High 2.8983）。

---

## 9. 合规声明

- 新增文件：**仅**本报告。
- 未新增 Trainer、未改网络、未保存 checkpoint、未新增 CSV/PNG/Notebook。
- `/tmp/p7` 已删除。
- 未修改 GT、预测、Fold、checkpoint、历史报告、正式训练代码。
- 未执行训练/推理/GPU；未执行 Git add/commit/push/reset/clean。
- 发现的活动训练（`early_w010`，Epoch 146）**未触碰**。
