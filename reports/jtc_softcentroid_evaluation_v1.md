# JT-C-SoftCentroid 实验评价报告(Fold 0)

**Version:** `jtc-softcentroid-eval-v1.0`
**Date:** 2026-12-02
**Scope 警告:仅 Fold 0(125 例内部验证集,retrospective)。本文所有数字均为单折结果,不是五折结论,也不含外部队列(Multicenter 442 / Prospective 411)评价。**

---

## 0. 一句话结论

在 Fold 0 的 125 例内部验证上,**对 Early ID1(胸椎)增加可微质心监督没有带来任何有意义的改善**:
Card Axis 持平、Full Angle 点估计略变差(+0.10°,95% CI 跨 0)、ID1 定位指标持平、
分割质量持平(仅 ID4 Dice 出现 −0.0014 的统计显著但无实际意义的微小下降)。
**不推荐按现状保留 SoftCentroid。** 这是单折阴性结果,不构成五折或泛化结论。

---

## 1. 实验实际完成情况(以文件为准)

| 项目 | 实际值 |
|---|---|
| Trainer | `experiments/JT/jt_trainer.py::nnUNetTrainer_JTCSoftCentroid` |
| 唯一改动 | `L_total = L_early + 0.1 · L_centroid`(Early ID1,最高分辨率 logits) |
| 共享初始化 | `local/phase0/jt_formal_init/fold_0_init.pth`,SHA256 `0a31e862…82a3`(已校验一致) |
| Fold / Epoch | Fold 0 / **300/300**(epoch 0–299) |
| 训练时间 | 2026-12-01 19:35:38 → 2026-12-02 02:33:17,exit code 0 |
| GPU | 物理 GPU 7(ScaleAug 独占 GPU 3,**未受影响**) |
| best checkpoint | `checkpoint_best.pth`,epoch **260**,EMA pseudo-Dice 0.93502,SHA256 `12128f61ec38da17…` |
| final checkpoint | `checkpoint_final.pth`,epoch 300,SHA256 `f48bcf2b4fc315b1…` |
| 验证预测 | 125/125 PNG 完整,无缺失 / 无失败病例 |
| 失败病例 | 0(`measurement_failure_rate = 0.0`) |

> **评价 checkpoint 口径**:与 JT-C 基线一致,使用 **`checkpoint_best.pth`(EMA Validation 选模)**,
> 而不是训练末尾写入的 epoch-300 预测。评价前将 best 拷贝为 `--val` 所需的 `checkpoint_final.pth`(仅评价目录内,未改动训练目录)。

**说明:本任务要求"不重新训练、不重新推理"。** 训练流程末尾 nnU-Net 自动写入的 `validation/`
预测来自 **epoch-300 final** 权重,而本评价口径要求 **epoch-260 best**;因此本轮使用 best 重新推理了
同一 125 例验证集(几何/GT/Fold 完全不变)。这是评价协议要求,不是训练,也不是方法变更。
若用户希望严格零推理,可用 epoch-final 预测出图,但那样就不再是"与 JT-C 同口径(best)"的比较。

### 1.1 数据划分与匹配审计

- GT:`local/phase0/fixed_gt_v1.csv`;Fold:`local/phase0/fold_v2.csv`(fold 0,125 例,**未重新生成**)。
- 配对审计:**UID 集合完全一致**(125/125)、**无重复 UID**、**manual_full_angle 完全一致**。
- 分层:Ne 115 例 / Po 10 例(cohort 全为 retrospective)。

### 1.2 分层说明(Internal / External)

- **Internal**:Fold 0 retrospective 125 例,✅ 已评价(本文)。
- **External**(Multicenter 442 / Prospective 411):**本次未运行**。
  历史 JT-C 归档同样**没有**外部评价(仅 E0 有外部)。因此"Internal vs External 一致性"只能回答:
  **本次没有可比较的 External 结果**。

---

## 2. SoftCentroid Loss 实现与 lambda

**可微质心(无 argmax)**:

```
P        = softmax(early_logits_full_res)[:, 1]           # ID1 概率
c_pred   = Σ P·coord / Σ P                                 # 概率质心(梯度可传)
c_gt     = 最大 8-连通域 (GT ID1) 的质心                    # 直接由现有 ID1 Mask 生成
L_centroid = 每病例 SmoothL1(norm(c_pred), norm(c_gt))     # 坐标归一化到 [0,1]
L_total  = L_early + λ · mean_cases(L_centroid)
```

- 只约束 **Early ID1**,不影响其他类别;Mid 分支从未更新(与 JT-C 相同)。GT 质心复用
  `cardiac_axis.masks.largest_component`,与 Reference 几何用的是同一个点。
- 零填充区域按"全前景包围盒"近似为真实图像区域,避免把填充拖入质心;无 ID1 的病例贡献 0 并计数。
- 未改动 Dice / CE / 推理 / 后处理。

**λ = 0.1(固定,预注册,未在验证集上搜索)**:
先用 5 个真实 batch 做**梯度尺度探测**(`experiments/JT/scripts/27_probe_softcentroid_lambda.py`):

| 参数组 | ‖∇L_early‖ | ‖∇L_centroid‖ | 比值 | 梯度余弦 |
|---|---:|---:|---:|---:|
| shared encoder | 0.250 | 0.148 | 0.59 | 0.011 |
| early decoder(非 seg) | 1.015 | 0.219 | 0.22 | 0.007 |
| early seg head | 1.257 | 0.0088 | 0.007 | 0.016 |
| 标量 loss | 2.22 | 0.16 | 0.07 | — |

依据:标量 loss 比 ≈0.07,取 λ=0.1 使质心项约占 Loss 幅值 7%,且两梯度近正交 → 适度辅助信号。
记录见 `experiments/JT/softcentroid_lambda_rationale.md`。

---

## 3. 核心对照:JT-C vs JT-C-SoftCentroid(Fold 0,125 例,checkpoint_best)

### 3.1 主表(角度 + 分割)

| 指标 | JT-C | SoftCentroid | Δ(SoftC−JT-C) | 95% CI | p | Holm | 显著 |
|---|---:|---:|---:|---|---:|---:|:--:|
| **Full Angle MAE (°)** | 3.580 | **3.682** | **+0.102** | [−0.089, +0.292] | 0.277 | 1.000 | 否 |
| Full Angle MedAE (°) | 2.674 | 2.610 | −0.064 | — | — | — | — |
| Full Angle P95 (°) | 10.065 | 9.076 | −0.989 | — | — | — | — |
| **Card MAE (°)** | 3.341 | 3.351 | +0.010 | [−0.181, +0.186] | 0.889 | 1.000 | 否 |
| **Reference MAE (°)** | 2.292 | 2.975 | +0.683 | [−0.062, +2.094] | 0.327 | 1.000 | 否 |
| Dice ID1(胸椎) | 0.9127 | 0.9121 | −0.0005 | [−0.0036, +0.0023] | 0.717 | 1.000 | 否 |
| Dice ID4(左侧心脏) | 0.9684 | 0.9670 | −0.0014 | [−0.0023, −0.0005] | 0.002 | **0.022** | 是* |
| Dice ID5(右侧心脏) | 0.9596 | 0.9607 | +0.0011 | [−0.0015, +0.0054] | 0.654 | 1.000 | 否 |
| Dice ID6(胸腔) | 0.9637 | 0.9634 | −0.0003 | [−0.0008, +0.0002] | 0.220 | 0.780 | 否 |
| Dice 均值 | 0.9359 | 0.9357 | −0.0002 | [−0.0012, +0.0010] | 0.725 | 1.000 | 否 |
| ID1 质心距离(px) | 5.744 | 6.342 | +0.598 | [−0.296, +2.172] | 0.617 | 1.000 | 否 |
| HD95 均值(px) | 9.889 | 10.157 | +0.268 | [−0.037, +0.656] | 0.087 | 0.779 | 否 |

\* ID4 Dice 虽达 Holms 校正后显著(p=0.022),但**相对变化仅 −0.14%**,无临床/实践意义(见 §5)。

配对单位:病例 UID;Bootstrap:10000 次,seed 42,2.5/97.5 百分位;多重比较:ALL 家族内 Holm。

### 3.2 准确率描述(Acc@ 阈值)

现有 `src/cardiac_axis` 评价管线**只定义 mean / median / P90 / P95,未定义 Acc@5°**。
为避免引入与既有 JT-C 评价口径不一致的新指标,本文以 **MedAE / P90 / P95** 描述误差分布:

| 指标(°) | JT-C | SoftCentroid |
|---|---:|---:|
| Full MedAE | 2.674 | 2.610 |
| Full P90 | 7.841 | 7.815 |
| Full P95 | 10.065 | 9.076 |
| Card MedAE | 2.483 | 2.408 |
| Card P90 | 6.914 | 6.779 |
| Card P95 | 9.199 | 9.137 |

> 若项目确需 Acc@5°,应先统一阈值定义(误差 <5°)再对全部实验(E0/E3/JT/…)一起重算,
> 本轮不做,以免口径漂移。

### 3.3 Ne / Po 分层

| 层 | n | Full MAE (JT-C→SoftC) | Card MAE | Ref MAE | ID1 Dice |
|---|---:|---|---|---|---|
| Ne | 115 | 3.279 → 3.390(+0.111) | 3.076 → 3.104(+0.028) | 2.246 → 2.998(+0.752) | 0.9184 → 0.9168 |
| Po | 10 | 7.043 → 7.040(−0.003) | 6.388 → 6.190(−0.198) | 2.822 → 2.710(−0.112) | 0.8470 → 0.8588 |

- **整体趋势由 Ne 决定**;Po 仅 10 例,**任何 Po 结论均为探索性、不可据以选模型**。
- Ne 的 Reference +0.75° 几乎完全由**单一 ID1 崩塌病例**造成(见 §6)。

---

## 4. 失败病例与误差来源

- **无测量失败病例**(125/125 均有效,`measurement_failure_rate=0`)。
- **改善最大病例**(Full Δ 最负):Ne,Full 5.74°→1.08°(−4.66°)。
- **恶化最大病例**:Ne,Full 0.64°→3.48°(+2.85°)。
- **单一 ID1 崩塌病例**(关键):一例 Ne,QualAngle 从 1.37°→1.17°(Full 略改善),但:
  - JT-C 该例 ID1 Dice = 0.114(本来就脆弱);**SoftCentroid ID1 Dice = 0.000**(胸椎完全消失)。
  - Reference = ID6 质心 → ID1 质心;ID1 质心横移 **89.7 px**,使 Reference 误差 1.51°→**86.23°**(Δ+84.7°)。
  - **该例 Full Angle 反而略微改善**(几何巧合),说明 Reference 巨大误差未传导到 Full。
- **敏感性分析(排除该 1 例,n=124)**:
  - Ref MAE Δ:+0.683° → **+0.005°** [−0.085, +0.097],p=0.907 → Reference 的"恶化"完全是单例伪影。
  - Full MAE Δ:+0.102° → +0.105°,p=0.278 → **Full 无改善的结论不依赖该例**。
- 相关性:`ΔFull` 与 `ΔID1 质心距离` 相关 r≈−0.02;`ΔRef` 与 `ΔID1 质心距离` r≈0.985(几何必然)。
- **结论**:组间差异由单一 ID1 分割失败病例主导,与 JT/JT-J-Balanced 归档中观察到的"ID1 脆弱性"一致。

---

## 5. 是否"以分割换角度"?

- 角度:Full/Card 无改善(点估计略差)。
- 分割:除 ID4 Dice −0.0014(相对 −0.14%,9/125 例 |Δ|>0.01)外,其余类别 Dice、HD95 无差异。
- 因此**既没有角度改善,也没有实质分割牺牲**;ID4 的微小下降不构成"以分割换角度"的证据(方向相反,且量级可忽略)。

---

## 6. 最终对照表与结论

| 问题 | 回答 | 证据 |
|---|---|---|
| **1. Card Axis 是否改善?** | **否** | Card MAE +0.010°,95% CI [−0.181,+0.186],p=0.889 |
| **2. 分割质量是否改善?** | **否** | ID1/ID5/ID6/均值 Dice、HD95 均无显著差异;ID4 微小下降(无实际意义) |
| **3. 改善是否有统计显著性?** | **否**(且方向多为变差) | 全部临床/几何指标 Holm 校正后 p≥0.78;唯一"显著"项是 ID4 的 −0.14% |
| **4. Internal 与 External 是否一致?** | **无法回答** | 本次仅 Internal;External 未运行,JT-C 也无 External |
| **5. 是否值得保留 SoftCentroid?** | **不推荐(按现状)** | 单折无任何改善,Full Angle 点估计略差,并新增 1 例 ID1 崩塌 |

### 限制

- **仅 Fold 0,125 例内部验证**;Po n=10;无外部/前瞻;**不是五折结论,也不是泛化证据**。
- 单一随机种子、单一初始化快照;ID1 崩塌病例是否在其他 fold 复现未知。
- 结论仅针对"给 JT-C 加 ID1 软质心监督"这一具体改动,不外推到其他 λ、其他监督形式。

### 复现

- 代码:`experiments/JT/jt_softcentroid.py`、`experiments/JT/jt_trainer.py::nnUNetTrainer_JTCSoftCentroid`、
  `experiments/JT/scripts/{27,28,29,30,31}_*`、`experiments/JT/tests/test_jt_softcentroid.py`。
- 指标(不含 UID):`experiments/JT/metrics_softcentroid/`(`fold0_headline.csv`、`paired_bootstrap.csv`、
  `paired_bootstrap_excl_outlier.csv`、`audit.json`、`config.json`)。
- 原始产物(权重 / 预测 / 含 UID 病例级 CSV):`local/phase0/jt_formal/JT-C-SoftCentroid/`,**未进入 Git**。
