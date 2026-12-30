# HAIL-G 五折补全与统一 OOF 评价 v1

| 项目 | 内容 |
|---|---|
| 日期 | 2026-12-30 |
| 状态 | **COMPLETE / NO-GO** |
| 范围 | Retrospective 621 例五折 OOF；External 853 未访问 |
| 模型 | 冻结 HAIL-G（图像盲）分支，结构与 Fold 1 pilot 完全一致 |
| 主报告 | 本文件（`reports/hail_g_fivefold_completion_v1.md`） |
| 状态记录 | `experiments/HAIL_PILOT_V1/experiment_state.json` |
| 代码 | `experiments/HAIL_PILOT_V1/`（含 `fivefold.py`） |
| 本地产物 | `local/hail_g_fivefold_v1/`、Fold 1 复用 `local/hail_pilot_v1/` |

## 1. 恢复与防重复审计

本轮没有重新训练 Fold 1。Fold 1 的 checkpoint、summary、history 和逐例评价均来自既有
`local/hail_pilot_v1/`；其余四折（0/2/3/4）的 checkpoint 和训练日志已存在，因此全部只读核验，
没有重复启动训练，也没有覆盖任何已完成产物。

- OOF 覆盖：621/621 个唯一 UID，每个 UID 仅出现一次；五折计数为
  `125/124/124/124/124`，与正式 `fold_v2.csv` 逐例一致。
- Fold 1 复用校验：`outer=1 / inner=2 / train=[0,3,4]`，checkpoint SHA256 与 pilot 登记一致；
  Fold 1 未重训。
- 训练隔离：每一折的外层验证折均不进入训练折或内层选模；train / inner / outer UID 无重叠。
- 基座依赖限制：输入 Mask 来自既有 SEL-L 五折 OOF。每例使用未训练该病例的 SEL-L checkpoint，
  但 SEL-L 基座训练时见过其余折（含外层折），这是 pilot 预注册中已登记的 frozen-OOF stacking 限制。
- 特征与评价只使用原始 B-mode、预测 Mask 和固定人工角度 GT；未用 `label_gold` 生成模型输入，
  未访问 Multicenter 442 或 Prospective 411。
- 621/621 例均有 7/7 个有效证据 token，Hull 无效 0 例，HAIL-G 回退 0 例。

## 2. 五折训练完成情况

| Outer Fold | Inner Fold | Train Folds | Train N | Inner N | Epochs Run | Best Epoch | Best Inner Ref MAE | GPU | Checkpoint SHA256 |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| 0 | 1 | 2,3,4 | 372 | 124 | 38 | 28 | 1.9548° | GPU 2 | `27594a7e9f770c4d87f4ecb6a0388541db67ebafbc81eeaf488f375b19db0b1f` |
| 1 | 2 | 0,3,4 | 373 | 124 | 26 | 16 | 2.3301° | GPU 2（pilot 复用） | `a2a1cec57e7b060e1bc6abcc6d6d53b94a23c8c2b3ce4bc42c1d0b5728afe19c` |
| 2 | 3 | 0,1,4 | 373 | 124 | 28 | 18 | 2.4268° | GPU 2 | `5acedb7b6573466ec7a20443a50584ba0dc8e5ba09f5d6c2f9a04ddeaef42a0d` |
| 3 | 4 | 0,1,2 | 373 | 124 | 19 | 9 | 2.4401° | GPU 3 | `6d66c5d1342b4da8dc82b3f209531af88930ff7cb79f8dfd50fd077cb0751cfa` |
| 4 | 0 | 1,2,3 | 372 | 125 | 42 | 32 | 1.9878° | GPU 3 | `7cd6472d59eeda6130ec035b8fdc2a917f4a4c39c91f8600ef61f771bfd6a35c` |

**资源偏差登记：** 任务指定使用物理 GPU 1 和 GPU 2；实际落盘的训练 summary 与日志记录
GPU 2（`GPU-f039d5f5-2b85-1055-5c5f-6683dca06d0d`）和 GPU 3
（`GPU-60319272-1064-9771-9d89-b2a3e7232681`）。恢复检查时 GPU 1 已有其他 nnUNet 任务占用，
未抢占或终止任何进程。该偏差不影响模型、数据划分或训练配方，但属于资源约束偏离；已完成产物未重训。

Fold 1 目录没有独立的控制台训练日志文件，保留的过程记录为 `history.csv` 与 `summary.json`；
其余四折保留 `local/hail_g_fivefold_v1/logs/fold_{0,2,3,4}.log`。

## 3. 统一 OOF 评价

### 3.1 Reference Axis

配对 Bootstrap：10,000 次，seed 42，95% CI；差值方向为 `HAIL-G − Hull`。

| 方法 | 有效 N | MAE | MedAE | P95 | >10° | >20° |
|---|---:|---:|---:|---:|---:|---:|
| H0：SEL-L + Hull | 621/621 (100.0%) | 2.2677° | 1.6969° | 5.5712° | 6 | 1 |
| H1：SEL-L + HAIL-G | 621/621 (100.0%) | **2.2353°** | **1.6841°** | 5.5878° | 6 | 1 |

- `Δ Ref = −0.0324°`，95% CI `[−0.0650°, +0.0004°]`；改善 332 例，恶化 289 例，持平 0 例。
- 五折点估计均为改善（5/5），但五折的单独 95% CI 均跨 0，且总体 CI 上界未低于 0。

| Fold | N | Hull Ref MAE | HAIL-G Ref MAE | Δ Ref | 95% CI | 改善 / 恶化 |
|---:|---:|---:|---:|---:|---|---:|
| 0 | 125 | 2.0023° | 1.9993° | −0.0030° | [−0.0799°, +0.0720°] | 61 / 64 |
| 1 | 124 | 2.0157° | 1.9571° | −0.0586° | [−0.1295°, +0.0154°] | 68 / 56 |
| 2 | 124 | 2.3770° | 2.3343° | −0.0427° | [−0.1114°, +0.0263°] | 70 / 54 |
| 3 | 124 | 2.4419° | 2.4377° | −0.0043° | [−0.0824°, +0.0742°] | 61 / 63 |
| 4 | 124 | 2.5038° | 2.4500° | −0.0538° | [−0.1178°, +0.0146°] | 72 / 52 |

### 3.2 Card Axis

Card 分支在 H0/H1 间完全冻结，未重训、未修改。

| Card 方法 | 有效 N | 有效率 | Card MAE | MedAE | P95 | 无效原因 |
|---|---:|---:|---:|---:|---:|---|
| 冻结 SEL-L Card | 616/621 | 99.19% | 2.4183° | 1.8089° | 6.1990° | 5 例 `D_card` 不可用（Fold 1 两例，Fold 2/3/4 各一例） |
| Fixed Skeleton-mid | 621/621 | 100.0% | 2.7825° | 1.9039° | 6.5527° | 无 |
| Midpoint Trajectory TLS | 615/621 | 99.03% | 2.5728° | 1.8614° | 6.5556° | 6 例互近邻配对不足（`pairs_0` 1 例、`pairs_1` 3 例、`pairs_2` 2 例） |

### 3.3 Full Angle

所有 Full Angle 配对均使用同一 Card 方法和同一人工 Full Angle GT。

| Card 方法 | 有效 N | Hull Full MAE | HAIL-G Full MAE | Δ Full [95% CI] | 改善 / 恶化 | >10° H0→H1 | >20° H0→H1 | 改善折数 |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| 冻结 SEL-L Card（主方法） | 616/621 | 2.7659° | 2.7610° | −0.0050° [−0.0382°, +0.0284°] | 320 / 296 | 16→19 | 3→3 | 3/5 |
| Fixed Skeleton-mid | 621/621 | 2.9826° | 2.9781° | −0.0046° [−0.0371°, +0.0278°] | 319 / 302 | 20→21 | 6→6 | 3/5 |
| Midpoint Trajectory TLS | 615/621 | 2.9177° | 2.9225° | +0.0048° [−0.0289°, +0.0369°] | 314 / 301 | 20→20 | 5→4 | 3/5 |

主方法（冻结 SEL-L Card）的 Full Angle 点估计仅改善 `0.0050°`，95% CI 跨 0，且 `>10°`
病例由 16 增至 19；Skeleton-mid 下 `>10°` 由 20 增至 21。Full Angle 未显示稳定临床收益。

## 4. 与 Hull、HAIL 及正式基线的公平比较

### 4.1 同锚点比较：HAIL-G vs Hull

这是唯一同时固定 SEL-L 预测 Mask、固定 Card、固定人工 GT 且仅替换 Reference 锚点的直接比较：
HAIL-G 相对 Hull 的 Reference `Δ = −0.0324°`，95% CI `[−0.0650°, +0.0004°]`；
冻结 Card 的 Full Angle `Δ = −0.0050°`，95% CI `[−0.0382°, +0.0284°]`。
点估计略好，但均未达到预注册的统计与临床门槛。

### 4.2 HAIL vs HAIL-G：Fold 1 同折对照

HAIL（使用图像证据）只完成了 Fold 1 pilot，没有五折结果；因此只能在 Fold 1 的同 124 例上比较，
不得将其外推为五折结论。

| 方法（Fold 1，N=124） | Ref MAE | 冻结 Card Full MAE (N=122) |
|---|---:|---:|
| Hull | 2.0157° | 2.7743° |
| HAIL（图像可见） | 1.9599° | 2.8128° |
| HAIL-G（图像盲） | 1.9571° | 2.8136° |

- `HAIL-G − HAIL` Reference：`−0.0028°`，95% CI `[−0.0065°, +0.0008°]`。
- `HAIL-G − HAIL` 冻结 Card Full：`+0.0008°`，95% CI `[−0.0029°, +0.0045°]`。
- 两者差异极小且 CI 跨 0，没有图像证据增量；该结论仅适用于 Fold 1。

### 4.3 项目正式基线

| 基线 | 定义 | Reference MAE | Full Angle MAE | 有效 N |
|---|---|---:|---:|---:|
| 项目正式 SEL-L | 历史正式 `D_ref` / 冻结 Card | 2.5686° | 2.9392° | Ref 621 / Full 616 |
| 纯 B0 几何基线 | 预测 Mask ID6→ID1 最大连通域质心 | 2.5242° | — | 621 |
| Hull 几何基线 | 预测 Mask ID1/ID6 最大连通域凸包面积质心 | 2.2677° | 2.7659° | Ref 621 / Full 616 |
| HAIL-G | Hull 锚定 + 图像盲几何残差 | **2.2353°** | **2.7610°** | Ref 621 / Full 616 |

相对项目正式 SEL-L，HAIL-G 的 Reference `Δ = −0.3333°`（95% CI `[−0.4691°, −0.2098°]`），
冻结 Card Full `Δ = −0.1783°`（95% CI `[−0.2783°, −0.0803°]`）；相对纯 B0，Reference
`Δ = −0.2889°`（95% CI `[−0.3890°, −0.1870°]`）。这些是方法级比较，Reference 锚点不同，
不能把全部差值归因于 HAIL-G 的学习分支；同锚点结论以 §4.1 的 Hull 比较为准。

## 5. 跨折稳定性与最终判定

1. **Reference 方向一致但幅度很小：** 五折点估计均为改善（5/5），但仅 Fold 1 与 Fold 4 的
   点估计改善超过 `0.05°`，所有单折 95% CI 均跨 0，总体 CI 上界为 `+0.0004°`。
2. **修正接近常数偏移：** HAIL-G 在 621/621 例上均为正修正，平均 `+0.4040°`、中位 `+0.4520°`、
   最大 `0.5649°`；7 个证据窗权重近似均匀（每窗约 `0.1427–0.1430`），绝对修正幅度与改善量
   的相关仅 `0.0541`。这更像学习到一个全局偏置，而不是稳定的逐例几何纠错。
3. **Full Angle 无稳定收益：** 三种 Card 口径的总体 CI 均跨 0；主方法下 `>10°` 由 16 增至 19，
   Skeleton-mid 下由 20 增至 21，五折仅 3/5 点估计改善。
4. **预注册 gate：** Reference 总体未满足 `Δ ≤ −0.05° 且 CI 上界 < 0`；主 Full、Skeleton-mid
   的严重误差计数未保持不增加。统一判定为 **NO-GO_STOP**。
5. **外部评价建议：** 不建议扩展 External 853。该队列保持封存，本轮未访问、未调参、未用于选择。

## 6. 产物与复核

- 五折 OOF 逐例表：`local/hail_g_fivefold_v1/evaluation/oof_case_level.csv`（621 行，local，不入 Git）。
- 统一评价：`local/hail_g_fivefold_v1/evaluation/summary.json`、`fold_summary.csv`、
  `paired_bootstrap.csv`（local，不入 Git）。
- Checkpoint：`local/hail_pilot_v1/runs/hail_g/best.pt`（Fold 1，复用）及
  `local/hail_g_fivefold_v1/runs/fold_{0,2,3,4}/hail_g/best.pt`。
- 日志：`local/hail_g_fivefold_v1/logs/fold_{0,2,3,4}.log`；各折 `history.csv` 与 `summary.json`。
- 单测：HAIL CPU 测试 13/13 通过；OOF 覆盖、fold 映射、checkpoint SHA、Hull/Card 轴一致性和
  训练隔离校验均通过。
- 本轮未修改原始数据、GT、Manifest、Fold、SEL-L checkpoint 或历史预测；未执行 `git push`。
