# HET-Merged Post-processing Phase 5：跨领域方法发现与组合式后处理 v1

**日期：** 2026-12-17
**性质：** CPU 只读审计 + 合成验证 + Internal OOF 确定性筛查 + External 冻结描述性确认。未训练、未推理、未用 GPU；未修改 GT、预测、Fold、checkpoint、历史报告或正式算法代码；未执行 Git 写操作。
**唯一新增文件：** 本报告。临时脚本与中间表在 `/tmp/p5/`，已清理。

---

## 0. 执行状态与冻结基线

环境空闲（无训练/推理/评价进程，`nvidia-smi` 在本沙箱不可用，全部 CPU 计算）。未触碰 `het_merged_sideloss_stageC3a` 的 C-3b 目录（仍未启动，需单独授权）。

| 项 | 值 |
|---|---|
| 预测 | `local/evaluation_merged/skeleton_mid_reevaluation/case_level.csv`，SHA256 `a5818e12…adbf98` |
| GT | `local/phase0/fixed_gt_v1.csv`，SHA256 `ca5edd88…029f6` |
| Fold | `local/phase0/fold_v2.csv`，SHA256 `88b29820…d414` |
| Reference | M3-H2：`scripts/51_het_m3_multiscale_joint_eval.py:217,303` |
| Card | Fixed Skeleton-mid：`analyze_corridor.py:44-48,115,126,208-237` |

**C 组基线：** Internal Card 621=2.6520；Ref/Full 620：Ref 2.4670、Full 3.1008。External 853：Card 2.5323、Ref 2.6343、Full 3.2035。旧 `HET_*` 列是 A 组，不混用。

---

## 1. 历史去重

**Card 已 DONE/STOP（22 类）：** OBB 及加权变体、PCA/Trimmed-PCA/椭圆、质心连线、Union 整体形态、GVD（含法线/全局 TLS）、共享边界、多组件边界二阶矩、高阶弦、Fourier c2、Radon argmax、Tensor Voting/AOF/Ridge/SCF、BFA-0、Fixed/Multi-scale Skeleton、λ-MST、自适应半径、A1、OLG、C1 Axial-KDE、C2 Width Minima、Huber TLS、C-A 曲率路径、C-CC、C-MB、Hessian Ridge。

**Reference 已 DONE/STOP：** M3-H2、最大连通域 F/C2/C2S、N1、R-core、R-dw、R-soft、R-GM、ID1 Centroid/Soft-Centroid、Fold-wise 常量位移补偿。

**本轮新增筛查的机制（均与此前数学对象不同）：** Card 侧——走廊**全局矩**（PCA、EDT² 加权 PCA、Feret 直径）、骨架+OBB 的**轴向平均融合**、ID6 胸腔 PCA 作 Card 来源；Reference 侧——ID1∪ID6 **联合像素 TLS 直线**、骨架质心连线。

---

## 2. 关键前置量化：选择空间有多大（Oracle 上界）

在同一份 621 例预测上，把现存两个**独立**估计器（Fixed Skeleton-mid、Card OBB）逐例取优：

| 估计器 | Card MAE | P95 | >10° |
|---|---:|---:|---:|
| Fixed Skeleton-mid（基线） | **2.6520** | 6.147 | 12 |
| Card OBB | 3.1856 | 8.029 | 21 |
| 二者 **oracle 取优** | **2.0959** | 5.609 | 10 |

- **Headroom = 0.556°**，但**集中在少数病例**：增益 >1° 的仅 116 例（18.7%），贡献 84% 的总 headroom；增益 >3° 的仅 16 例，贡献 34%。
- 关键限制：**「该选谁」不可预测**。用推理可得特征（路径长、骨架分量数、面积、ID4/ID5 长宽比、走廊像素数）做**交叉拟合 logistic**，AUC = **0.512**（随机水平）；门控方案 Card MAE 仅 2.6487（−0.0034°）。
- 二者方向相关 0.989，误差相关 0.726——**它们是同一几何量的两个近似**，不是互补证据。

**结论：** 在现有估计器族内，“更好的选择器”路线**没有可用的信号**，与 A1（路径评分不可分）和 C-K1（门控只能救 2/6）一致。

---

## 3. Card：新机制筛查

### 3.1 合成验证（先于真实数据）

| 合成走廊 | 真值 | PCA | EDT²-w PCA | Feret |
|---|---:|---:|---:|---:|
| 直带 | 0° | 0.00 | 0.00 | 0.00 |
| C 形弯曲带（端点相距 90°） | 90° | 0.01 | 0.01 | 0.00 |
| 主带 + 宽短旁支 | 90° | **180（转 90°）** | **180** | 90.00 |
| 宽度渐变的带 | 90° | 90.00 | 90.00 | 81.58 |

直带/C 带都正确；**“主带 + 宽旁支”使全局矩方向整体翻转 90°**（旁支面积/宽度主导二阶矩），而这正是 Fixed Skeleton-mid 通过“最长路径”天然免疫的情形。

### 3.2 Internal OOF 621（真实预测）

| 候选 | Card MAE | Δ vs 基线 [95% CI] | P95 | >10° |
|---|---:|---|---:|---:|
| 走廊 PCA | 2.9948 | **+0.3427 [+0.1259,+0.5702]** | 7.104 | 13 |
| 走廊 EDT² 加权 PCA | 2.9802 | **+0.3281 [+0.1124,+0.5557]** | 6.940 | 13 |
| 走廊 Feret 直径 | 4.4217 | **+1.7696 [+1.4679,+2.0742]** | 10.093 | 33 |
| 0.5·(Skeleton + OBB) 轴向融合 | 2.7151 | +0.0631 [−0.0823,+0.2008] | 6.589 | 15 |
| ID6 胸腔 PCA 作 Card | 46.1835 | +43.5315 | 79.168 | 589 |
| （对照）Hessian Ridge（Phase 4） | 2.9787 | +0.3266 | 7.011 | 12 |

**External 853 冻结描述性确认：** 走廊 PCA 2.6064 vs 基线 2.5323，**Δ +0.0740**；多中心 +0.0788、前瞻 +0.0689——**方向与 Internal 一致**，不是内部特有现象。

### 3.3 Card 失败机制（已定位）

1. **全局二阶矩被“宽”而非“长”主导。** Card 走廊是细长、宽度沿程剧烈变化的带；宽旁支/局部增宽对二阶矩的贡献按面积×距离²增长，会压过长程方向。合成实验已复现翻转 90°。
2. **骨架路径之所以有效，正是因为它只用“长度”这一维。** 这与 C-MB（maximin 用宽度→失败）、Hessian Ridge（用最宽截面→失败）构成同一条证据链：**任何把“宽度”引入主方向判据的表示都会在真实走廊上失败**。
3. **ID6 胸腔轴与 Card 轴中位差 47.3°**，方向相关仅 0.116——胸腔长轴不是心脏长轴，二者解剖上本就不同。

**Card 判决：全部候选 NO-GO。**

---

## 4. Reference：新机制筛查

| 候选 | Ref MAE | Δ vs M3-H2 [95% CI] | P95 | >10° |
|---|---:|---|---:|---:|
| M3-H2（基线，619 有效） | 2.4638 | — | 5.945 | 4 |
| ID1∪ID6 联合像素 TLS 直线 | **43.8188** | **+41.3550 [+39.14,+43.57]** | 86.683 | 518 |
| 骨架质心连线（skeleton centroid 代替面积质心） | 4.4294 | **+1.9656 [+1.6778,+2.2501]** | 10.830 | 46 |

**失败机制：** ID1（胸椎）与 ID6（胸腔）**尺度差异极大**（ID6 面积约为 ID1 的 10 倍量级），联合像素 TLS 的主轴被 ID6 的扁长形态完全支配，退化为“胸腔长轴”而非“两区域连线”；骨架质心则因 ID1 骨架常碎裂/分叉而漂移（+1.97°）。

**Reference 判决：全部候选 NO-GO。**

---

## 5. 组合筛查

按任务要求检验“单模块无收益但组合有效”的可能性：

- **Card 侧组合**：Skeleton⊕OBB 轴向平均 **+0.0631°（CI 跨 0）**，P95 与 >10° 均变差。原因已在 §2 给出：二者方向相关 0.989，平均只会把准确的一方拉向较差的一方。
- **Card×Reference 组合**：本轮两个分支的候选各自**显著恶化**（Card +0.33~+1.77°、Reference +1.97~+41.36°），不存在“各自中性、组合互补”的前提。按任务书“只有机制互补且各自有积极证据才组合”，**不做完整 2×2 矩阵**。
- 与历史 C-K1 组合亦不成立：K1 只救 4 例尾部，而本轮候选在尾部（>10°）同样变差，属同向损害。

**组合判决：无可继续的组合。**

---

## 6. 文献依据（10 篇）

| 文献 | DOI | 机制 | 与本轮关系 |
|---|---|---|---|
| Lee, Kashyap & Chu, *Building Skeleton Models via 3-D Medial Surface/Axis Thinning*, GMIP 1994 | 10.1006/gmip.1994.1043 | 中轴/骨架 | Fixed Skeleton-mid 理论基础 |
| Siddiqi & Pizer, *Medial Representations*, Springer 2008 | 10.1007/978-1-4020-8658-8 | 中轴 + 径向函数 | 宽度是**局部**属性；本轮证实宽度不能作为长程方向判据 |
| Aylward & Bullitt, *Initialization, noise, singularities, and scale in height ridge traversal*, IEEE TMI 2002 | 10.1109/42.993136 | 高度脊线 | Phase 4 ridge 失败的理论对应（尺度敏感） |
| Frangi et al., *Multiscale vessel enhancement filtering*, MICCAI 1998 | 10.1007/BFb0056195 | Hessian 本征值 | 同上；对宽度变化敏感 |
| O'Rourke, *Computational Geometry in C*, CUP 1998 | 10.1017/CBO9780511804120 | 凸包/直径（rotating calipers） | Feret 候选来源；本轮证明其对旁支极不稳定 |
| Preparata & Shamos, *Computational Geometry*, Springer 1985 | 10.1007/978-1-4612-1098-6 | 凸包、最远点对 | 同上 |
| Cootes et al., *Active Shape Models*, CVIU 1995 | 10.1006/cviu.1995.1004 | 统计形状 | Reference 联合定位的依据；需可预测形变，本例不具备 |
| Heimann & Meinzer, *Statistical shape models for 3D medical image segmentation*, MedIA 2009 | 10.1016/j.media.2009.07.004 | SSM 综述 | 同上 |
| Belongie et al., *Shape Context: A new descriptor for shape matching*, NIPS 2000 | — | 形状上下文 | 区域定位替代特征；本轮未采用（需模板库，GT 依赖风险） |
| Mardia & Jupp, *Directional Statistics*, Wiley 2000 | 10.1002/9780470316979 | 180° 轴向统计 | 轴向平均/误差定义 |

**未核实项：** 本轮无网络，未做联网 DOI 校验；以上沿用历史已核实记录。Shape Context（NIPS 2000）无 DOI，属会议论文，标注为“未核实链接”。

---

## 7. 最终判决

| 路线 | 判决 | 依据 |
|---|---|---|
| Card 走廊全局矩（PCA / EDT²-PCA / Feret） | **NO-GO** | Internal +0.33/+0.33/+1.77°；External 同向 +0.074°；宽旁支使二阶矩翻转 90° |
| Card Skeleton⊕OBB 轴向融合 | **NO-GO** | +0.0631° CI 跨 0；二者相关 0.989，非互补 |
| Card 用 ID6 胸腔轴 | **NO-GO** | +43.5°；与 Card 中位差 47.3° |
| Reference 联合像素 TLS | **NO-GO** | +41.36°；被 ID6 扁长形态支配 |
| Reference 骨架质心连线 | **NO-GO** | +1.97°；ID1 骨架碎裂致漂移 |
| 估计器“选择/门控” | **NO-GO** | 交叉拟合 AUC 0.512，门控仅 −0.0034° |
| 组合式方法 | **NO-GO** | 无“各自中性”前提，两分支均显著恶化 |

**系统级结论：** 在**不改变测量定义**、**只允许后处理几何替换**的范围内，Card 与 Reference 的估计器空间已被系统性穷尽。现存约 0.56° 的 Card oracle headroom 是**不可学习的**（选择信号 AUC≈0.5），且集中于 18.7% 的病例——这些病例的问题不在几何提取，而在“骨架/测量对象本身与医生语义不一致”。

---

## 8. 下一轮建议

**不再新增后处理几何估计器。** 本轮与 Phase 1–4 共同给出明确边界：

1. **Card**：22 类估计器 + 本轮 6 类新机制全部不优于 Fixed Skeleton-mid；选择/融合/门控三种“元策略”均无可学习信号。
2. **Reference**：8 类质心/选岛/偏差补偿 + 本轮 2 类联合定位全部不优于 M3-H2。
3. 若仍要推进，**只能动测量定义**（Card 功能轴语义、Reference 解剖锚点）——这需要标注/临床方确认，不是算法问题。Phase 4 已量化：External 上 GT-Mask 定义误差 3.71° 高于 AI 3.20°。
4. 唯一保留的低风险动作：**C-K1 冻结确认**（尾部安全网，不宣称 MAE 提升）。

---

## 9. 文件与边界

- 新增：仅 `reports/het_merged_postprocessing_phase5_v1.md`。
- 未新增永久脚本、CSV、PNG、Notebook、checkpoint；`/tmp/p5/` 已清理。
- 未修改：GT、预测、Fold、checkpoint、历史报告、`analyze_corridor.py`、`scripts/50/51`、`src/cardiac_axis/*`。
- 未执行：训练、推理、GPU、Git add/commit/push/reset/clean。
