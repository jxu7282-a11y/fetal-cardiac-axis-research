# Reference Axis Anatomy Transfer & SEL-L Specialization v1

| 项目 | 内容 |
|---|---|
| 范围 | Retrospective 621 例内部 OOF；External 853 未访问 |
| 当前状态 | **P0 COMPLETE / CONDITIONAL GO；P1 已冻结，待运行** |
| 代码目录 | `experiments/REF_AXIS_ANATOMY_TRANSFER_V1/` |
| 状态记录 | `experiments/REF_AXIS_ANATOMY_TRANSFER_V1/experiment_state.json` |
| P0 聚合结果 | `local/ref_axis_anatomy_transfer_v1/p0_audit_summary.json` |

## 1. P0：HET-Merged 逐层解剖迁移审计（COMPLETE）

### 1.1 审计范围与只读边界

P0 仅使用 Retrospective 621 例的既有 checkpoint、SEL-L 特征缓存、内部 OOF 预测 Mask 和固定 GT。
未训练模型、未读取外部队列、未修改任何 checkpoint、预测或数据划分。审计包含：

1. HET-Merged 中孕源、HET-Merged 早孕五折、SEL-L 早孕五折的逐层权重参数与相似度；
2. 8 例 Fold 0 验证病例（4 Ne / 4 Po）的逐层空间 CKA；
3. 621 例内部 OOF 的 ID1–ID6 分割 Dice 与完全同锚点的 Hull Reference 几何误差。

### 1.2 逐层权重与迁移保持度

下表为 encoder stage 0–7（`mid→HET`、`mid→SEL`、`HET→SEL` 为五折平均余弦；
`HET cross-fold`、`SEL cross-fold` 为相对 Fold 0 的四折平均余弦）。

| Stage | Channels | Params | mid→HET | mid→SEL | HET→SEL | HET cross-fold | SEL cross-fold |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 32 | 10,272 | 0.615 | 0.627 | 0.570 | 0.502 | 0.701 |
| 1 | 64 | 55,680 | 0.674 | 0.666 | 0.549 | 0.525 | 0.607 |
| 2 | 128 | 221,952 | **0.737** | **0.706** | **0.647** | 0.681 | 0.680 |
| 3 | 256 | 886,272 | 0.738 | 0.214 | 0.177 | 0.757 | 0.808 |
| 4 | 512 | 3,542,016 | 0.659 | 0.224 | 0.189 | 0.629 | 0.746 |
| 5 | 512 | 4,721,664 | 0.623 | 0.196 | 0.158 | 0.536 | 0.697 |
| 6 | 512 | 4,721,664 | 0.631 | 0.224 | 0.156 | 0.543 | 0.796 |
| 7 | 512 | 4,721,664 | 0.782 | 0.288 | 0.223 | 0.662 | 0.931 |

**读数：** stage 0–2 是 HET-Merged 与 SEL-L 之间最共享的区域，stage 2 在三组比较中均最高
（mid→HET `0.737`、mid→SEL `0.706`、HET→SEL `0.647`）。stage 3–7 的 mid→SEL 与 HET→SEL 余弦
仅约 `0.16–0.29`，表明 SEL-L 的深层 encoder 已明显偏离 HET-Merged 的深层表征。HET-Merged decoder
stage 0 与 SEL-L decoder stage 0 的权重余弦仅 `0.237`；mid side head 仅 66 参数，中孕 9 类分割头
18,207 参数，均属于任务/输出专用结构，不应迁移。

### 1.3 逐层空间 CKA（8 例诊断）

同一 8 例（4 Ne / 4 Po，Fold 0 验证）上，每个 encoder stage 先池化到 8×8，再以 64 个空间位置为
样本计算逐例线性 CKA，下表为病例均值。

| Stage | mid vs HET | mid vs SEL | HET vs SEL |
|---:|---:|---:|---:|
| 0 | 0.944 | 0.825 | 0.921 |
| 1 | 0.821 | 0.820 | **0.982** |
| 2 | 0.875 | 0.897 | **0.967** |
| 3 | 0.901 | 0.930 | 0.956 |
| 4 | 0.810 | 0.819 | 0.957 |
| 5 | 0.752 | 0.777 | 0.926 |
| 6 | 0.710 | 0.770 | 0.881 |
| 7 | 0.808 | 0.849 | 0.899 |

HET-Merged 与 SEL-L 在 stage 1–2 的空间表征最接近（CKA `0.982 / 0.967`），与逐层权重结论一致。
该 CKA 仅为 8 例工程诊断，不作统计推断，也不作为独立泛化证据。

### 1.4 解剖结构与同锚点 Hull Reference

在 621 例内部 OOF 上，HET-Merged 相对 SEL-L 的逐类 Dice（配对 Bootstrap 10,000 次、seed 42）：

| 结构 | HET-Merged | SEL-L | Δ | 95% CI | 改善 / 恶化 |
|---|---:|---:|---:|---|---:|
| ID1（胸椎，Reference） | 0.91513 | 0.91186 | **+0.00327** | [+0.00178, +0.00484] | 344 / 276 |
| ID2（左肋） | 0.87933 | 0.87769 | +0.00164 | [−0.00146, +0.00503] | 309 / 304 |
| ID3（右肋） | 0.91523 | 0.91452 | +0.00071 | [−0.00097, +0.00249] | 324 / 290 |
| ID4（左心，Card） | 0.96586 | 0.96370 | +0.00216 | [+0.00004, +0.00466] | 304 / 317 |
| ID5（右心，Card） | 0.96267 | 0.96180 | +0.00087 | [−0.00093, +0.00281] | 339 / 281 |
| ID6（胸腔，Reference） | 0.96295 | 0.96213 | **+0.00082** | [+0.00048, +0.00117] | 342 / 279 |

完全使用同一 Hull 定义（ID6/ID1 最大连通域凸包面积质心连线）重算 Reference 误差：

| 方法 | 有效 N | MAE | MedAE | P95 | >5° | >10° | >20° |
|---|---:|---:|---:|---:|---:|---:|---:|
| HET-Merged Hull | 620/621 | 2.2112° | 1.6250° | 5.3696° | 39 | 5 | 1 |
| SEL-L Hull | 621/621 | 2.2677° | 1.6969° | 5.5712° | 49 | 6 | 1 |
| Δ HET−SEL（共同 620） | 620 | **−0.0530°** | — | — | 改善 319 / 恶化 301 | CI [−0.1153°, +0.0077°] | 4/5 折改善 |

逐折 HET−SEL Hull Reference MAE 差值：Fold 0 `+0.0495°`、Fold 1 `−0.0788°`、Fold 2 `−0.0611°`、
Fold 3 `−0.0293°`、Fold 4 `−0.1456°`。总体 CI 仍跨 0，Fold 0 方向相反，因此只是**弱正向共享证据**，
不能称为稳定显著的 Reference 改善。ID1/ID6 Dice 与 Hull Reference 误差的 Spearman 相关均较弱
（HET：−0.062 / −0.075；SEL-L：−0.052 / −0.056），说明 Reference 定位并非只由单类 Dice 决定。

### 1.5 P0 GO / NO-GO

| 冻结检查 | 结果 |
|---|---|
| 同锚点 Hull Reference Δ < 0 | PASS（−0.0530°） |
| ≥4/5 折点估计改善 | PASS（4/5） |
| ID1 Dice Δ > 0 | PASS（+0.00327） |
| ID6 Dice Δ > 0 | PASS（+0.00082） |
| stage 2 mid→HET 权重余弦 ≥0.60 | PASS（0.737） |
| stage 2 HET→SEL 权重余弦 ≥0.50 | PASS（0.647） |

**P0 裁定：CONDITIONAL GO → P1 单折 Pilot。** 仅允许把 HET-Merged 早孕 encoder stage 2 的
点关系作为教师信号；禁止迁移 decoder、分割头、中孕 side head、encoder stage 3–7，以及任何 Card
输出或 Card 标签。理由：stage 2 是最稳定的共享层；stage 3–7 与 SEL-L 的权重相似度很低，且已有
SEL-LM 证据显示额外 stage 3–4 迁移使 Reference 变差（+0.234°）。

## 2. P1：HET-Merged + SEL-L 关系蒸馏单折 Pilot（已冻结，待运行）

**假设：** HET-Merged 早孕 encoder stage 2 的 ID1/ID6 点间关系包含 SEL-L decoder 特征未完全
覆盖的共享解剖信息；将其作为关系蒸馏目标，可改善 SEL-L 的 Reference Axis 而不修改 Card。

**教师：** 冻结 HET-Merged 早孕 encoder stage 2（128 通道），使用每例所属 fold 的 checkpoint；
在 SEL-L 特征缓存的同一 64 个 ID1 点与 64 个 ID6 坐标处采样。只迁移点间余弦 Gram 关系，不读取
教师 decoder、分割头、side head 或 Card 输出。

**学生：** 复用 ACRAN v1.1 架构（SEL-L decoder stage 3–5 的 448 维点特征、2 层交叉注意力、
d_model=128、4 heads、dropout 0.1），增加两个 448→128→128 关系投影头（ID1/ID6 各一）。

**损失：** `axial_vector_loss + 0.1 × relation_loss`；`relation_loss` 为有效 ID1/ID6 点上学生与
教师余弦 Gram 矩阵的 masked MSE（两结构取平均）。Card 分支与分割网络冻结不变。

**划分与训练：** outer Fold 1、inner Fold 2、train Fold 0/3/4；AdamW lr 1e-3、weight decay 0.01、
batch 16、最多 80 epoch、patience 12、seed 42；只按 inner Fold 2 Reference MAE 选模，outer Fold 1
只评价一次。保留既有 frozen-OOF 基座依赖限制并明确披露。

**GO 条件：** 相对 ACRAN v1.1 Fold 1，`Δ Ref ≤ −0.05°` 且 95% CI 上界 `<0`；相对 SEL-L+B0，
`Δ Ref ≤ −0.10°` 且 CI 上界 `<0`；Full Angle 相对 SEL-L+B0 的 CI 上界 `<+0.05°` 且严重误差计数
不增加；Card 分支保持完全不变。任一项不满足即 P1 NO-GO，不调参重试。

## 3. 当前产物与测试

- 审计代码：`experiments/REF_AXIS_ANATOMY_TRANSFER_V1/p0_audit.py`。
- 单元测试：`p0_audit` 3/3 通过；P0 全流程 CPU 审计通过并写出聚合 JSON。
- 本地 P0 结果：`local/ref_axis_anatomy_transfer_v1/p0_audit_summary.json`（聚合，无病例级 UID）。
- 本轮未修改原始数据、GT、Fold、Manifest、SEL-L checkpoint、HET-Merged checkpoint 或 External 853。
