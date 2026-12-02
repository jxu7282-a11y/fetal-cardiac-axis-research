# JT-C-ID1Heatmap 实验评价报告(Fold 0)

**Version:** `jtc-id1heatmap-eval-v1.0`
**Date:** 2026-12-02
**Scope 警告:仅 Fold 0(125 例内部验证集,retrospective)。本文所有数字均为单折结果,不是五折结论,也不含外部队列(Multicenter 442 / Prospective 411)评价。**

---

## 0. 一句话结论

在 Fold 0 的 125 例内部验证上,**对 Early ID1(胸椎)增加 1x1-Conv 高斯热图辅助监督没有带来任何有意义的改善**:
Full Angle 点估计略变差(+0.18°,95% CI 跨 0);Card 基本持平;Reference 点估计变差(+0.70°,CI 跨 0);
ID1 Dice 与整体 Dice 出现**统计学显著但幅度极小**的下降(ID1 −0.0045,Dice 均值 −0.0035)。
**不推荐按现状保留 ID1Heatmap。** 这是单折阴性结果,不构成五折或泛化结论。

---

## 1. 实验实际完成情况(以文件为准)

| 项目 | 实际值 |
|---|---|
| Trainer | `experiments/JT_ID1Heatmap/jt_id1_heatmap_trainer.py::nnUNetTrainer_JTCID1Heatmap` |
| 唯一改动 | `L_total = L_JTC + λ · MSE(Sigmoid(head), GT_heatmap)`,Early ID1,仅训练期 |
| 辅助头 | `1x1 Conv(C→1) + Sigmoid`,挂在**最高分辨率 Early-Decoder** 特征上;推理时不运行 |
| 热图目标 | 最大 8-连通 ID1 质心 → σ=5 px、峰值=1 各向同性高斯;MSE 只在峰值周围 65×65 窗口(半径 32)内计 |
| λ | **7.1**(固定、预注册;梯度尺度探针 0.10×1.577/0.02215=7.12 取整,未在验证集搜索) |
| 共享初始化 | `local/phase0/jt_formal_init/fold_0_init.pth`,408 张量加载;2 个新头张量 seed=20261201 |
| Fold / Epoch | Fold 0 / **300/300**(epoch 0–299) |
| 训练时间 | 2026-12-01 23:24:12 → 2026-12-02 03:38:49,exit code 0 |
| best checkpoint | `checkpoint_best.pth`,epoch **299**,EMA pseudo-Dice **0.93437**,SHA256 `59c77dcb…a310` |
| 验证预测 | 125/125 完整,无缺失 / 无失败病例 |
| 失败病例 | 0(`measurement_failure_rate = 0.0`) |

> **评价 checkpoint 口径**:与 JT-C 基线一致,使用 **`checkpoint_best.pth`(EMA Validation 选模)**,
> 不做 TTA(`--disable_tta`),几何 / GT / Fold 完全不变(`scripts/32_evaluate_jt_c_id1heatmap.py`)。

### 1.1 一个被废弃的早期尝试(仅记录,不参与结论)

`local/phase0/jt_formal/JT-C-ID1Heatmap/invalidated_attempt1_20261201T2257/`(2026-12-01 22:57→23:10,epoch 0–7 手动停止)。
原因:第一版对**全图**做未归一化 MSE,σ=5 高斯总质量约 157 px,偏置梯度仅约 −5e-4,新头在第一个 epoch 内塌缩到 sigmoid≈0,
辅助项实际失效。修复方式:把 MSE 限制在峰值周围 65×65 窗口,并改用已预注册的 λ=7.1。
**该次 checkpoint 未使用**,其指标不进入本文任何表格。

### 1.2 数据划分与匹配审计

- GT:`local/phase0/fixed_gt_v1.csv`;Fold:`local/phase0/fold_v2.csv`(fold 0,125 例,**未重新生成**)。
- 与 JT-C 逐 UID 配对(same 125 cases),配对 bootstrap 10000 次、seed 42、2.5/97.5 百分位,Δ = Heatmap − JT-C。
- 分层:Ne 115 例 / Po 10 例(cohort 全为 retrospective)。
- **External**(Multicenter 442 / Prospective 411):本次未运行;历史 JT-C 归档同样没有外部评价,故无法回答 Internal/External 一致性。

---

## 2. 核心对照:JT-C vs JT-C-ID1Heatmap(Fold 0,125 例,checkpoint_best)

### 2.1 主表(角度 + 分割,全队列 ALL)

| 指标 | JT-C | ID1Heatmap | Δ(Heatmap−JT-C) | 95% CI | p |
|---|---:|---:|---:|---|---:|
| **Full Angle MAE (°)** | 3.580 | **3.760** | **+0.180** | [−0.092, +0.456] | 0.200 |
| Full MedAE (°) | 2.674 | 2.879 | +0.205 | — | — |
| Full P90 (°) | 7.841 | 7.553 | −0.288 | — | — |
| Full P95 (°) | 10.065 | 9.950 | −0.115 | — | — |
| Card MAE (°) | 3.341 | 3.310 | −0.031 | [−0.273, +0.206] | 0.818 |
| Ref MAE (°) | 2.292 | 2.991 | +0.698 | [−0.070, +2.133] | 0.275 |
| Dice ID1(胸椎) | 0.91266 | 0.90812 | **−0.00454** | [−0.00785, −0.00147] | **0.0036** |
| Dice 均值 | 0.93594 | 0.93242 | **−0.00352** | [−0.00491, −0.00222] | **<0.001** |
| ID1 质心距离(px,中位) | — | 3.994 | — | — | — |

配对单位:病例 UID。Full/Card/Ref 均 125 对;**所有角度指标 CI 跨 0**;仅 ID1 Dice 与 Dice 均值 CI 不含 0(方向为变差)。
P90/P95/MedAE 为描述性统计,未做配对检验。ID1 质心距离本文仅有 Heatmap 侧(详见 `summary.json`)。

### 2.2 配对方向计数(Full Angle,125 对)

- Heatmap **更好** 48 例、**更差** 77 例、持平 0 例;配对 Δ 均值 **+0.180°**(即整体略变差)。
- 改善/恶化呈双向高方差,未见一致的系统性收益;点估计变差主要由"更差"一侧略多驱动。

### 2.3 Ne / Po 分层(由既有病例级结果聚合,不含 UID)

| 层 | n | Full MAE | Card MAE | Ref MAE | ID1 Dice | Dice 均值 |
|---|---:|---:|---:|---:|---:|---:|
| Ne | 115 | 3.513 | 3.098 | 3.017 | 0.9129 | 0.9385 |
| Po | 10 | 6.594 | 5.752 | 2.689 | 0.8532 | 0.8630 |

- Po 仅 10 例,**任何 Po 结论均为探索性、不可据以选模型**。
- 表中为 Heatmap 单臂分层汇总;与 JT-C 的逐层 Δ 需另行配对,本文不据分层做推断。

---

## 3. 失败病例与误差来源

- **无测量失败病例**(125/125 均有效,`measurement_failure_rate=0`)。
- Heatmap 侧出现 **1 例 ID1 Dice=0**(胸椎完全消失);`summary.json` 记 `dice_zero_cases=1`。
  这与 JT-C/SoftCentroid 归档反复观察到的"ID1 单例脆弱"模式一致;由于该例被计入 125 例分母,
  会轻微拉低 ID1 Dice 与 Reference(Ref 由 ID6 质心→ID1 质心)。
- Ref 的 +0.70° 点估计与 ID1 的细微扰动同向;但 CI 宽(跨 0),不能据单折断言系统性恶化。
- 未做"剔除单例"敏感性重算(与 SoftCentroid 报告不同,本轮不新增分析口径);如需,可基于已有病例级 CSV 离线复核。

---

## 4. 对照结论(JT-C vs SoftCentroid vs ID1Heatmap,同口径 Fold 0)

| 臂 | Full MAE | Card MAE | Ref MAE | ID1 Dice | 对 JT-C 的判定 |
|---|---:|---:|---:|---:|---|
| JT-C(基线) | 3.580 | 3.341 | 2.292 | 0.91266 | — |
| JT-C-SoftCentroid | 3.682 | 3.351 | 2.975 | 0.91212 | 无改善(单折阴性) |
| JT-C-ID1Heatmap | 3.760 | 3.310 | 2.991 | 0.90812 | 无改善(单折阴性) |

两种"ID1 定位辅助监督"(软质心 vs 高斯热图)**均未把 ID1 定位改善转化为 Angle 改善**;
这与 CA-3 综合结论一致:**瓶颈不在 ID1 分割/定位本身,而在 Mask 几何定义与 Card 轴之间约 3° 的固有差距。**

---

## 5. 最终结论表

| 问题 | 回答 | 证据 |
|---|---|---|
| **1. Card Axis 是否改善?** | **否** | Card MAE −0.031°,95% CI [−0.273,+0.206],p=0.818 |
| **2. Full Angle 是否改善?** | **否(点估计略差)** | Full MAE +0.180°,95% CI [−0.092,+0.456],p=0.200;配对更差 77 / 更好 48 |
| **3. 分割质量是否改善?** | **否(且略降)** | ID1 Dice −0.0045(p=0.0036)、Dice 均值 −0.0035(p<0.001) |
| **4. 是否以分割换角度?** | **否** | 角度无改善、分割也略降,方向不支持"以分割换角度" |
| **5. Internal 与 External 是否一致?** | **无法回答** | 本次仅 Internal;External 未运行,JT-C 也无 External |
| **6. 是否值得保留 ID1Heatmap?** | **不推荐(按现状)** | 单折无角度改善,分割略降,并新增 1 例 ID1 崩塌 |

### 限制

- **仅 Fold 0,125 例内部验证**;Po n=10;无外部/前瞻;**不是五折结论,也不是泛化证据**。
- 单一随机种子、单一初始化快照;ID1 崩塌病例是否在其他 fold 复现未知。
- 结论仅针对"给 JT-C 加 1x1-Conv ID1 高斯热图辅助头、σ=5px、λ=7.1、65×65 窗口 MSE"这一具体配方,
  不外推到其他 λ、σ、窗口大小或监督形式。

### 复现

- 代码:`experiments/JT_ID1Heatmap/`(`jt_id1_heatmap.py`、`jt_id1_heatmap_dataloader.py`、`jt_id1_heatmap_trainer.py`)、
  `scripts/{29,30,31,32,33}_*`、`experiments/JT_ID1Heatmap/tests/test_jt_id1_heatmap.py`。
- 指标(不含 UID):`local/phase0/jt_formal/JT-C-ID1Heatmap/evaluation/summary.json` 与 `paired_bootstrap.csv`
  (**均在 local,未进入 Git**;本文表格为其去 UID 摘要)。
- 原始产物(权重 / 预测 / 含 UID 病例级 CSV / `invalidated_attempt1_*`):`local/phase0/jt_formal/JT-C-ID1Heatmap/`,**未进入 Git**。
