# DARL 失败归因、HAIL-G 核验与 SEL-L 概率场探索 v1

**日期：** 2027-01-01
**范围：** Retrospective 621；External 853 未访问；全程 CPU，GPU 使用 0。
**总体判定：** **NO-GO**。DARL V1 失败主要来自预测残差塌缩与冻结特征信息不足；HAIL-G 已完成五折但只验证图像盲对照；SEL-L 概率场相对硬 Mask 有增量，但仍未超过几何-only/Hull，停止简单概率统计路线，不进入 GPU Pilot。

## 1. 仓库与数据边界

- 当前主工作区 `main@41e40c9`（原有 staged/UU/未跟踪文件未触碰）；DARL V1 提交 `dbef684` 位于独立 `darl-pilot-v1` worktree；本任务在其上建立独立 `darl-failure-prob-v1` worktree。
- 本任务只新增 `experiments/PROBABILITY_FIELD_PROBE_V1/` 与本报告；所有中间结果位于 ignored `local/darl_failure_prob_v1/`。
- 数据隔离：Train Fold 0/3/4（373）、Inner Fold 2（124）、Outer Fold 1（124）；三者 UID 互斥；不访问 External 853；不以 GT Mask、医生标注或人工测量作为推理输入。

## 2. P0：DARL V1 失败归因

读取既有 `local/darl_pilot_v1/formal_v1/runs/E{1,2,3}/fold_1_outer_case_level.csv` 与 summary，不重训模型。

### 2.1 已有证据支持的原因

1. **预测残差塌缩。** Outer Fold 1 上预测修正几乎为常数：E1/E2/E3 的 Card 残差 std 为 `0.007/0.004/0.012°`，Reference 为 `0.010/0.005/0.006°`；与真实病例残差的相关性接近 0（E2 Card `−0.049`、Ref `−0.002`）。模型主要学到全局小偏置，没有学到病例级解剖关系。
2. **GB-CTA 没有产生有效病例级传递。** E2 的 Card/Ref gate 均值仅 `0.077/0.071`（初始值 `0.119`，中位数 `0.059/0.053`，95 分位 `0.164/0.174`），多数 token 接近关闭。E2−E1 的病例级轴差 std 仅 Card `0.005°`、Ref `0.009°`。
3. **Reference 改善未转化为 Full Angle。** E2 的 Reference 改善 `73/124`、恶化 `51/124`，但 Full 仅改善 `58/122`、恶化 `64/122`；在 122 个共同有效病例中，`24` 例 Reference 改善但 Full 恶化，`11` 例 Reference 恶化但 Full 改善，`40` 例两者均恶化；Reference/Full 改善相关性约 `0.44`。说明单轴改善被 Card/几何耦合部分抵消。
4. **不是系统性梯度冲突。** E2/E3 共享参数的 Card/Ref 梯度余弦均值约 `0`（`−2.4e−5/+2.2e−5`），梯度范数平衡；约 50% batch 冲突只是正负随机，不支持使用 PCGrad/CAGrad/GradNorm。
5. **E3 Full 约束无效且伤 Card。** E3 相对 E2 的 Card MAE 显著变差 `+0.0190°`（CI `[+0.0042,+0.0333]`），Full 点估计变差 `+0.0042°`；Full 几何损失没有提供有效联合优化。

### 2.2 可能的解释与 UNKNOWN

- **可能：** 冻结 SEL-L Stage 3/4/5 的 2×2 池化 Token 缺少细粒度轴向信息；小梯度（约 `1e−4`）、8° 有界残差、零初始化残差头和单折/短训练可能共同导致低修正塌缩。E1/E2/E3 都存在塌缩，说明不只是 GB-CTA gate 的问题。
- **UNKNOWN：** 换用更丰富的空间采样、不同 loss 权重或更长训练能否恢复信号未确定；不能由本结果推断“双轴联合学习永远不可行”。本结论仅针对 DARL V1 配方。

## 3. P1：HAIL-G 历史实验核验

核验 `local/hail_g_fivefold_v1/`、HAIL Pilot 产物和 checkpoint 哈希。

- **HAIL-G 已完成全部 5 折**；每个 outer Fold 的训练/内层/外层划分均按 `inner=(outer+1) mod 5` 冻结，train/inner/outer UID 无重叠；OOF 为 `621` 唯一 UID（125/124/124/124/124），与正式 `fold_v2.csv` 完全一致。
- 5 个 HAIL-G checkpoint 文件均存在，实测 SHA256 与各自 summary 记录完全一致；Fold 1 复用既有 pilot checkpoint，未重训。
- **HAIL（使用原始 B-mode 局部图像证据）只完成 Fold 1**；其余 Fold 0/2/3/4 只有 HAIL-G（图像盲）训练。五折结果不能验证原始图像证据分支。

| Outer fold | Inner | Train folds | Ref Hull → HAIL-G (MAE) | Ref Δ [95% CI] | Full Hull → HAIL-G (frozen Card) | Full Δ [95% CI] |
|---:|---:|---|---:|---|---:|---|
| 0 | 1 | 2/3/4 | 2.002 → 1.999 | −0.003 `[−0.080,+0.072]` | 2.961 → 2.953 | −0.008 `[−0.085,+0.070]` |
| 1 | 2 | 0/3/4 | 2.016 → 1.957 | −0.059 `[−0.129,+0.015]` | 2.774 → 2.814 | +0.039 `[−0.034,+0.112]` |
| 2 | 3 | 0/1/4 | 2.377 → 2.334 | −0.043 `[−0.111,+0.026]` | 2.552 → 2.560 | +0.007 `[−0.063,+0.077]` |
| 3 | 4 | 0/1/2 | 2.442 → 2.438 | −0.004 `[−0.082,+0.074]` | 2.806 → 2.782 | −0.025 `[−0.103,+0.054]` |
| 4 | 0 | 1/2/3 | 2.504 → 2.450 | −0.054 `[−0.118,+0.015]` | 2.732 → 2.694 | −0.038 `[−0.106,+0.029]` |

- OOF 总体：Reference `2.2677° → 2.2353°`，Δ `−0.0324°`（CI `[−0.0650,+0.0004]`，332/289）；五折点估计均改善但单独 CI 均跨 0。Full（冻结 SEL-L Card）`2.7659° → 2.7610°`，Δ `−0.0050°`（CI `[−0.0382,+0.0284]`），>10° `16→19`，>20° `3→3`。
- Fold 1 图像证据 vs 图像盲：HAIL Ref `1.9599°`，HAIL-G `1.9571°`，HAIL−HAIL-G `+0.0028°`（CI `[−0.0008,+0.0065]`）；Full 差异 `−0.0008°`。Fold 1 不支持图像证据增益，但其余四折未训练 HAIL 图像版本，故图像证据路线尚未被五折否定。
- **结论：** HAIL-G 五折为 **NO-GO**（Full 未改善）；原始 B-mode 图像证据分支仅有 Fold 1 证据，不能宣称失败或成功。

## 4. P2：SEL-L 概率场信息增量探针

### 4.1 概率数据与 OOF 核验

- 现有 `local/sel_enc_*` 只保存 PNG 硬 Mask，未发现完整 softmax `.npz/.npy` 缓存。本轮用官方 SEL-L 五折 `checkpoint_best.pth`（5 个 SHA256 全部核验）和 `nnUNetPlansFrom501` 的 768 patch、step 0.5、Gaussian、无镜像设置，在 CPU 上重新生成每例**其所属折的验证集**概率。
- 621/621 例的 key 均位于 `splits_final.json` 对应 Fold 的官方 val 集合；严格 OOF。argmax 与官方硬 Mask 的平均像素一致率 `99.9987%`（最小 `99.9892%`）；ID1/ID4/ID5/ID6 IoU 均值 `0.9999`，ID1 最小 `0.9931`。
- 未保存完整概率图；只保存紧凑的软/硬特征缓存。推理输入仅预测概率、预测 Mask 与允许几何，不使用 GT Mask、医生值或人工轴。

### 4.2 三组探针

- **G0 Geometry-only：** 沿用 DARL 86 维 geometry-only 特征与 Ridge；预测有界 Reference 残差（±8°），Card 冻结为 SEL-L Card0。
- **G1 Hard-mask + Geometry：** G0 + ID1/ID6 的二值 Mask 形状分布特征（连通域数、最大分量占比、半径 P10/P50/P90、周长/面积，共 12 维）。
- **G2 Soft-probability + Geometry：** G1 + ID1/ID6 软概率统计（Soft centroid、概率质量、空间协方差/方向、质量半径分位、二值熵、支持/核心/不确定比例、边界内外概率）及软质心关系，共 42 维。
- 所有组均使用 Train Fold 0/3/4 拟合；Inner Fold 2 仅用于在固定 alpha `{0.1,1,10,100,1000}` 中按 Full Angle MAE（tie Reference）选参；Outer Fold 1 只评价一次。

### 4.3 Outer Fold 1 结果（N=124；Full 有效 122/124，Ref 124/124，Card 固定 122/124）

| 方法 | 维度 | alpha | Ref MAE / MedAE / P95 | Ref >10°/>20° | Full MAE / MedAE / P95 | Full >10°/>20° |
|---|---:|---:|---:|---:|---:|---:|
| E0：SEL-L + Hull | — | — | 2.0157 / 1.7224 / 4.8846 | 0 / 0 | **2.7743** / 2.0495 / **7.0278** | 3 / 1 |
| G0 Geometry-only | 86 | 1000 | **1.9462** / 1.6963 / 5.1764 | 0 / 0 | 2.8434 / 2.0680 / 7.7681 | 3 / 1 |
| G1 Hard-mask + Geometry | 98 | 10 | 2.0148 / 1.7462 / 5.3064 | 0 / 0 | 2.9887 / 2.2776 / 7.9951 | 4 / 1 |
| G2 Soft-prob + Geometry | 140 | 100 | 1.9652 / 1.6686 / 5.3875 | 0 / 0 | 2.9209 / 2.1901 / 7.9432 | 3 / 1 |

**配对比较（Δ=后者−前者；10,000 次配对 Bootstrap，seed 42）：**

| 比较 | Reference Δ [95% CI]（改善/恶化） | Full Δ [95% CI]（改善/恶化） |
|---|---|---|
| G0 − E0 | −0.0695 `[−0.1554,+0.0175]`（65/59） | +0.0691 `[−0.0133,+0.1525]`（52/70） |
| G1 − E0 | −0.0009 `[−0.1251,+0.1257]`（61/63） | +0.2143 `[+0.0805,+0.3525]`（48/74） |
| G2 − E0 | −0.0505 `[−0.1617,+0.0605]`（60/64） | +0.1465 `[+0.0417,+0.2528]`（48/74） |
| G1 − G0 | +0.0686 `[−0.0271,+0.1616]`（53/71） | +0.1453 `[+0.0324,+0.2578]`（50/72） |
| G2 − G0 | +0.0190 `[−0.0419,+0.0799]`（59/65） | +0.0775 `[+0.0151,+0.1406]`（49/73） |
| **G2 − G1** | **−0.0495 `[−0.1168,+0.0167]`（68/56）** | **−0.0678 `[−0.1353,−0.0011]`（68/54）** |

- Card 分支在所有组完全固定，Card MAE `2.4435°`（122/124），无新增退化。
- **概率场相对硬 Mask 有增量：** G2 相对 G1 的 Full 改善 `−0.0678°`（CI 上界 `<0`），Reference 点估计改善 `−0.0495°`（CI 跨 0）。
- **但没有超过 G0/Hull：** G0 的 Full 仍比 G2 好 `0.0775°`（CI `[+0.0151,+0.1406]`）；G2 相对 E0 的 Full 反而显著差 `+0.1465°`。G0 的 Reference 虽改善 `−0.0695°`（CI 跨 0），Full 仍差 `+0.0691°`，再次显示 Reference 改善受 Card/几何耦合抵消。

## 5. 最终决策与下一步

**结论：NO-GO（情况 B）。** SEL-L 软概率场含有超出硬 Mask 的形状/不确定性信息（G2 优于 G1），但简单统计 Ridge 无法超过 geometry-only/Hull，且 Reference 改善不能转化为 Full Angle 收益；不进入 GPU Pilot，不访问 External 853，不进行医生比较。

**下一轮最值得做：**

1. **暂停简单概率统计路线**（Soft centroid/协方差/熵/边界均值等），不扩展特征数量或调参重试。
2. **优先补齐 HAIL 图像证据分支的其余四折**（现有 HAIL-G 已五折、HAIL 只有 Fold 1）；这是目前唯一已有五折图像盲对照、能直接检验“原始 B-mode 局部证据是否独立于 Hull”的路线。
3. 若要继续概率场，只能转向**联合 Full Angle 目标下的局部概率边界/不确定性建模**，并先做小规模 CPU 机制验证；不得只优化 Reference 单轴或重复当前软统计 Ridge。

## 6. 复现与产物

- 归因：`experiments/PROBABILITY_FIELD_PROBE_V1/darl_failure_analysis.py` → `local/darl_failure_prob_v1/darl_failure_analysis.json`
- HAIL-G 核验：`experiments/PROBABILITY_FIELD_PROBE_V1/hail_g_audit.py` → `local/darl_failure_prob_v1/hail_g_audit.json`
- 概率场探针：`experiments/PROBABILITY_FIELD_PROBE_V1/probability_probe.py` → `local/darl_failure_prob_v1/probability_probe_results.json`
- 紧凑特征缓存：`local/darl_failure_prob_v1/probability_features_v1.npz`（不保存完整概率图）
- 单元测试：`experiments/PROBABILITY_FIELD_PROBE_V1/tests/`
