# JT-C / JT-J / JT-J-Balanced — 跨孕期共享 Encoder 联合训练（Fold 0）

**Version:** `jt-fold0-v1.0`
**Archived:** 2026-12-01
**Status:** Fold 0 三组各 300/300 Epoch 完成，正式评价与配对统计完成
**Scope 警告：仅 Fold 0（125 例内部验证集）。本文所有数字均为单折结果，不构成五折结论，也不构成泛化性证据。**

---

## 1. 研究目的与假设

M1/M1.1 走的是「早孕期单任务 + 角度辅助头」路线，失败了。JT 系列换一个方向：
**能否用中孕期数据做多任务联合训练，把中孕期解剖先验通过共享 encoder 迁移到早孕期分割与心轴测量？**

- 主假设（H1）：共享 encoder + 每步一个配对的 early/mid batch，能让中孕期表征改善早孕期 **Full Angle MAE**。
- 次级假设（H2）：如果 H1 不成立，是否只是中孕分支梯度过强（量级失衡）？用固定降权 0.37 是否能恢复收益。
- 阴性对照：**JT-C** 是同一网络、同一初始化、同一更新节奏，但中孕分支从不参与更新（纯早孕）。

## 2. 三组实验的架构、训练策略与唯一变量

三组共用完全相同的网络与数据管线：

- `JTPlainConvUNet`：一个共享 **encoder**（来自 E1-pre 中孕预训练）+ **两个独立 decoder**，
  `early_decoder`（7 类）与 `mid_decoder`（9 类），各自带独立 `seg_layers`。
- 一个 early batch 配对一个 mid batch，**每对只调用一次 `optimizer.step()`**。
- Early Loader 决定 epoch 长度；Mid Loader 循环使用（`CyclingLoader`）。
- 中孕标签在内存中重映射：raw 0–7 → 0–7，raw 9 → 8，raw 8 → **ignore 255**（不参与监督）。
- 分割 Loss：两分支均为 nnU-Net 原生 `DC_and_CE_loss` + `DeepSupervisionWrapper`，未重写。

| Arm | 中孕分支 | 总 Loss | Trainer |
|---|---|---|---|
| **JT-C** | 存在但不更新 | `L_early` | `nnUNetTrainer_JTC` |
| **JT-J** | 更新 | `L_early + 1.00 · L_mid` | `nnUNetTrainer_JTJ` |
| **JT-J-Balanced** | 更新 | `L_early + 0.37 · L_mid` | `nnUNetTrainer_JTJBalanced` |

**唯一变量：**
- JT-C → JT-J：中孕分支是否参与梯度更新。
- JT-J → JT-J-Balanced：`mid_loss_weight` 1.00 → 0.37（0.37 = 基于 Fold 0 前序梯度范数诊断选的固定常数，**不是**在验证集上扫出来的）。

## 3. 数据划分、初始化、Epoch 与选模规则

| 项 | 值 |
|---|---|
| Early 数据 | `Dataset501_EarlyRetroCardiac`，fold_0：496 train / 125 val |
| Mid 数据 | `Dataset503_MidPregnancyCardiac`，fold=all，890 例（无独立监控集） |
| Fold 来源 | E0 冻结 `fold_v2.csv` / `splits_final.json`，未重新生成 |
| GT | `fixed_gt_v1.csv`（仅 `label_gold`） |
| Plans | `nnUNetPlans`，2D，patch 768×768，batch 5，8 stage PlainConvUNet |
| 迭代数 | 250 train iterations / epoch，50 val iterations / epoch |
| Epoch | 300（`JTTrainerBase.num_epochs = 300`） |
| 优化器 | nnU-Net stock SGD，`initial_lr = 1e-2`，poly 调度，`weight_decay = 3e-5`；**三组各自独立初始化优化器状态** |
| 初始化 | `local/phase0/jt_formal_init/fold_0_init.pth`，SHA256 `0a31e8629bd462f5bbf3ef3821fc3cf66561b5e2f2ba2943e59c97fccd0c82a3` |
| 初始化构成 | 408 tensors = encoder 128 + early_decoder 140 + mid_decoder 140；parameter digest `f707d58aa1d6761ae3102348a95487ec876febddee33ebbe7c09ec195bbdff4d` |
| 选模 | **仅** Early Validation EMA Pseudo Dice；中孕验证（若有）与外部数据均不参与选择 |
| 评价 | `checkpoint_best.pth`，TTA 关闭，固定几何后处理 `src/cardiac_axis/evaluate.py` |

三组初始化审计文件（`audit/jt_init_jt*_fold_0.json`）均为 `missing=[] / unexpected=[] / shape_mismatch=[]`，digest 与 JT-C 一致 —— **没有任何一组使用 JT-C 训练后的权重初始化**。

### 3.1 训练完成情况

| Arm | 状态 | 起止 | 退出码 | 平均 epoch | Mean Val Dice（末轮） |
|---|---|---|---|---:|---:|
| JT-C | DONE 300/300 | 2026-11-30 11:50:52 → 13:48:18 | 0 | 22.1 s | 0.9361 |
| JT-J | DONE 300/300 | 2026-11-30 14:34:57 → 23:59:25 | 0 | 111.5 s | 0.9339 |
| JT-J-Balanced | DONE 300/300 | 2026-12-01 01:20:19 → 10:23:11 | 0 | 107.2 s | 0.9351 |

三组训练脚本均含 SHA256 前置校验与 checkpoint 存在性拒绝启动保护。

## 4. 三组最佳模型指标（Fold 0，n = 125，0 例测量失败）

### 4.1 临床测量（主指标）

| 指标（度） | JT-C | JT-J | JT-J-Balanced |
|---|---:|---:|---:|
| **Full Angle MAE** | **3.580** | 3.725 | 3.763 |
| Full MedAE | 2.674 | **2.402** | 2.766 |
| Full P90 | **7.841** | 8.232 | 8.070 |
| Full P95 | 10.065 | 9.391 | **9.035** |
| Card MAE | **3.341** | 3.577 | 3.429 |
| Reference MAE | **2.292** | 3.002 | 2.905 |

### 4.2 分割

| 指标 | JT-C | JT-J | JT-J-Balanced |
|---|---:|---:|---:|
| Dice（前景均值） | **0.9359** | 0.9337 | 0.9351 |
| IoU | **0.8888** | 0.8849 | 0.8873 |
| HD95（均值） | **9.889** | 10.485 | 10.271 |
| ID1 Dice（胸椎） | **0.9127** | 0.9125 | 0.9111 |
| ID6 Dice（胸腔） | **0.9637** | 0.9629 | 0.9632 |

HD95 分标签：ID1 14.67 / 15.00 / 15.50；ID6 7.82 / 7.84 / 7.88（C / J / B）。
ID1 是三组共同的误差瓶颈，ID6 三组基本持平。

### 4.3 最佳 Epoch 与 checkpoint

| Arm | Best Epoch | EMA Pseudo Dice | checkpoint_best SHA256 |
|---|---:|---:|---|
| JT-C | 278 | 0.93349 | `3503155125…7e38e7` |
| JT-J | 291 | 0.93292 | `87deaef341…d1276a` |
| JT-J-Balanced | 279 | 0.93457 | `e55c421736…0e7aeb51` |

完整 SHA256（含 `checkpoint_final`）见 `checkpoints_sha256/fold_0.sha256.csv`。**权重不入 Git。**

## 5. 三组配对比较与 Bootstrap 95% CI

配对单元为病例（`uid`），125 例三臂完全对齐（`uid_identical = true`，重复 0，有效 125/125/125）。
Δ 定义为 `前者 − 后者`；CI 为配对 Bootstrap 95% 百分位区间。

**Bootstrap 参数：重采样 10 000 次，随机种子 42，`numpy.random.default_rng(42)`，95% 百分位 CI，按病例配对。**

> **参数来源与核验。** `summary.json` / `comparison_summary.json` **本身不含** `n_resamples` 或 `seed` 字段，
> 因此这两个值取自**此前评价记录的明确陈述**（10000 / 42）。归档时做了只读核验：用
> `paired_case_level.csv` 的 125 例病例级数值按 `default_rng(42)`、10000 次重采样重算，
> **`paired_bootstrap.csv` 的 36/36 行与 `paired_bootstrap_excl_outlier.csv` 的 12/12 行 CI 均逐位精确复现**
> （seed 42 是 0–200 中唯一能复现的种子；10000 是唯一能复现的重采样次数；legacy `RandomState(42)` 不能复现）。
> 未重新计算或修改任何指标。生成该结果的脚本已不在磁盘上，参数集由上述逐位复现与历史记录共同确认。

### 5.1 全队列（n = 125）

| 比较 | 指标 | Δ | 95% CI | 跨 0 | 改善/恶化 |
|---|---|---:|---|---:|---:|
| JT-J − JT-C | Full | +0.145 | [−0.124, +0.422] | 是 | 64 / 61 |
| JT-J − JT-C | Card | +0.236 | [−0.002, +0.478] | 是 | 62 / 62 |
| JT-J − JT-C | Reference | +0.709 | [−0.069, +2.164] | 是 | 58 / 67 |
| B − JT-C | Full | +0.184 | [−0.043, +0.411] | 是 | 57 / 68 |
| B − JT-C | Card | +0.088 | [−0.109, +0.289] | 是 | 57 / 67 |
| B − JT-C | Reference | +0.612 | [−0.155, +2.061] | 是 | 63 / 62 |
| B − JT-J | Full | +0.038 | [−0.209, +0.276] | 是 | 51 / 74 |
| B − JT-J | Card | −0.148 | [−0.382, +0.079] | 是 | 59 / 63 |
| B − JT-J | Reference | −0.097 | [−0.198, +0.006] | 是 | 72 / 53 |

「改善/恶化」以列为准的相对计数（两种写法互补，可互相核对）。
**全队列没有任何一个比较的 CI 排除 0。** 三组在 Full Angle 上不可区分。

### 5.2 排除单一 ID1 失败病例后（n = 124，敏感性分析，非主口径）

| 比较 | 指标 | Δ | 95% CI | 跨 0 |
|---|---|---:|---|---:|
| JT-J − JT-C | Full | +0.153 | [−0.122, +0.436] | 是 |
| JT-J − JT-C | Reference | +0.016 | [−0.096, +0.129] | 是 |
| Balanced − JT-C | Full | +0.169 | [−0.059, +0.396] | 是 |
| Balanced − JT-C | Reference | **−0.083** | [−0.182, +0.019] | 是 |
| Balanced − JT-J | Full | +0.016 | [−0.231, +0.255] | 是 |
| Balanced − JT-J | Reference | −0.099 | [−0.199, +0.003] | 是 |

> 该表是敏感性分析，不是主口径；主口径始终是 n = 125，失败病例未删除。

排除该例后 Reference 均值：**Balanced 2.216 < JT-C 2.299 < JT-J 2.315**。
主表中「Balanced Reference 比 JT-C 差 +0.612°」的差距完全消失并反向 ——
说明 **全队列 Reference 的组间差异由一个病例主导**，不是系统性效应。

### 5.3 分层（Ne / Po）

**Ne（n = 115）** —— 唯一 CI 排除 0 的早孕主指标对比：

- B − JT-C Full = **+0.241 [+0.009, +0.476]**（CI 排除 0）：Balanced 在 Ne 上显著差于 JT-C。
- B − JT-C ID1 Dice = **−0.0026 [−0.0056, −0.0001]**（CI 排除 0）：JT-C 的 ID1 分割显著更好。
- B − JT-J Reference = **−0.116 [−0.214, −0.020]**（CI 排除 0）：Balanced 显著优于 JT-J。
- 其余 Ne 对比全部跨 0。

**Po（n = 10）** —— 仅探索性，不可作为结论：

- Balanced − JT-J Full = −1.531 [−2.792, −0.446]；Card = −1.252 [−2.545, −0.156]。
- Balanced − JT-C ID1 Dice = +0.010 [+0.003, +0.019]。
- **n = 10，单个病例即可翻转方向**，不得据此选模型或调参。

## 6. Ne / Po 分层结果

| Arm | 层 | n | Full MAE | Card MAE | Ref MAE | Dice |
|---|---|---:|---:|---:|---:|---:|
| JT-C | Ne | 115 | **3.279** | **3.076** | **2.246** | **0.9423** |
| JT-C | Po | 10 | 7.043 | 6.388 | 2.822 | 0.8630 |
| JT-J | Ne | 115 | 3.345 | 3.246 | 3.025 | 0.9402 |
| JT-J | Po | 10 | 8.098 | 7.389 | **2.734** | 0.8592 |
| JT-J-Balanced | Ne | 115 | 3.520 | 3.194 | 2.909 | 0.9413 |
| JT-J-Balanced | Po | 10 | **6.568** | **6.137** | 2.860 | **0.8635** |

- Ne（115/125）占绝对多数，**整体趋势由 Ne 决定**：JT-C 最优，Balanced 最差。
- Po 只有 10 例（8%），误差量级约为 Ne 的两倍；三组排序与 Ne 不一致，**不可据此选模型**。

## 7. ID1 极端失败病例的机制诊断（匿名）

Fold 0 验证集中的 **1 例 Ne 病例**（约占验证集 0.8%）主导了 Reference 的全部组间差异：

- 该例 GT 的 ID1（胸椎）本身很小且部分被遮挡，属分割最脆弱结构。
- **分割行为**：JT-C 检出 656 px（ID1 Dice 0.114）；两个联合 arm **ID1 Dice 均为 0.000**（只有零散碎片）。GT 为 1804 px。
- **几何后果**：参考轴 = ID6 质心 → ID1 质心。ID6 面积与质心三组几乎一致（45272 / 45198 / 43994 px），
  但 ID1 质心被横移约 143 px，使参考轴从约 127° 旋到约 41°，**单例 Reference 误差 88°**。
- **反事实验证**：用联合 arm 的 ID6 质心 + JT-C 的 ID1 质心重建参考轴，误差降为 **13.1°**（而非 88.2°）。
  → 失败几乎全部来自 **ID1 分割**，不是 ID6，也不是几何后处理。
- **剂量-反应**：队列内 `Δreference_error` 与 `ΔID1_Dice` 相关系数 **−0.596**；与 `ΔID6_Dice` 仅 +0.375。
  Card 变化与任何单结构 Dice 变化相关性都很弱（|r| ≤ 0.17）。

**结论：这不是「联合训练整体更差」，而是「联合训练在 ID1 上更容易塌陷到零 + Reference 几何对 ID1 极度敏感」。**
该病例**未被删除**，全部统计均以 n = 125 为主口径，n = 124 仅作敏感性分析。

### 7.1 梯度层面的机制（JT-J `checkpoint_best`，仅 forward/backward，未更新权重）

- Encoder 上 Early/Mid 梯度 **平均余弦 ≈ −0.016**（近正交，最负 −0.11）→ 两个任务对共享 encoder 的更新方向几乎不共享。
- **Mid 梯度范数约为 Early 的 2.7×**，深层达 3–5.6× → `L_total = L_e + L_m` 名义等权，实际中孕分支主导 encoder。
- 推断机制：中孕 ID1–4/7/9 与早孕无对应语义，却被当作同通道独立类做 Dice/CE，共享 encoder 被迫学习互相矛盾的通道含义。

Balanced 把 mid 权重降到 0.37，loss 量级已对齐（total ≈ L_e + 0.37·L_m），但 **早孕任务结果没有改变** ——
说明问题不是简单的标量失衡，而是**任务/标签语义冲突本身**。

## 8. 结论与下一阶段研究方向

### 统计事实

1. 三组在 Fold 0 的 **Full Angle MAE 无统计学差异**（所有全队列 CI 跨 0）。
2. 点估计方向上 **JT-C（3.580）优于 JT-J（3.725）与 Balanced（3.763）**；联合训练没有带来测量收益。
3. Balanced 的 0.37 降权**没有改善早孕任务**，只把 Po 的 Full MAE 拉低（n = 10，不可靠）。
4. 组间差异的**主因是单一 ID1 失败病例**；排除后三组在所有指标上差距 ≤ 0.17°。
5. 分割侧：JT-C 的 Dice / IoU / HD95 全面略优，ID1 Dice 三组几乎持平（0.911–0.913）。

### 机制推测（非统计结论）

- 联合训练的真正瓶颈是**标签语义的跨孕期错配 + Reference 几何对 ID1 的极端敏感性**，而不是 loss 权重标量。
- 单纯降权无法解决，因为它不改变「中孕 ID1=左心房 与 早孕 ID1=胸椎 共享同一输出通道」这一冲突。

### 下一阶段建议（按性价比排序）

1. **先解决 ID1 稳定性，而不是继续调 loss**：把 ID1 连通域/质心健全性纳入诊断，确认该极端病例是否在其他 fold 重复出现（这是决定 JT 是否值得继续的唯一关键问题）。
2. 若继续联合训练，应改为**语义对齐**：只对中孕与早孕真正同义的类别（中孕 ID5↔早孕 ID1 胸椎、中孕 ID6↔早孕 ID6 胸腔）建共享监督，其余通道解耦或屏蔽。
3. 只在上述两项有正面信号后，才值得投入剩余 4 折（约 40 h）。

## 9. 限制与复现

- **仅 Fold 0**，125 例内部验证集，未做外部/前瞻评价。**不得表述为五折实验或最终泛化结论。**
- Po 层 n = 10，任何 Po 结论均为探索性。
- 配对 Bootstrap 采用 **10 000 次重采样、seed 42、`default_rng`、95% 百分位 CI**。这两个参数**不在源 `summary.json` / `comparison_summary.json` 中**，取自此前评价记录，并通过从病例级数据逐位复现全部 48 条 CI 加以确认（详见第 5 节）。
- 复现代码见 `experiments/JT/*.py`、`experiments/JT/scripts/`；权重、日志、预测与病例级 CSV 全部保留在 `local/phase0/jt_formal/`、`local/phase0/jt_eval_best/`，不入 Git。
