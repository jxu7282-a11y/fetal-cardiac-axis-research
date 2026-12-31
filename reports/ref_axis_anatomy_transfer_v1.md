# Reference Axis Anatomy Transfer & SEL-L Specialization v1

| 项目 | 内容 |
|---|---|
| 范围 | Retrospective 621 例内部 OOF；External 853 未访问 |
| 当前状态 | **P0–P3 COMPLETE；P1–P3 NO-GO；P4 未启动；后置跨模型解耦预检 exploratory pass** |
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

## 2. P1：HET-Merged + SEL-L 关系蒸馏单折 Pilot（COMPLETE / NO-GO）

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

### 2.1 训练与结果

- 运行：GPU 4（`GPU-711e2a61-a407-7e23-3d36-a36bcfbd7fd2`），621 例 teacher 特征在内存中提取
  （15.2 s，无磁盘缓存），训练 33 epoch，inner Fold 2 最佳 epoch 21（Ref MAE `2.2511°`）。
- checkpoint：`local/ref_axis_anatomy_transfer_v1/p1/fold_1_best.pt`，SHA256
  `7eef7518fa87b9d2c47b9d6f75240e56d99962a83001b049d39be45441dbef7c`。

| 方法（Fold 1，N=124 Ref / 122 Full） | Ref MAE | Ref MedAE | Ref P95 | Full MAE | Full P95 | Full >10° / >20° |
|---|---:|---:|---:|---:|---:|---:|
| SEL-L + B0 | 2.3707° | 2.2075° | 5.7521° | 2.8873° | 7.1464° | 3 / 1 |
| ACRAN v1.1 | 2.1860° | — | — | 2.7996° | — | — |
| Hull | 2.0157° | 1.7224° | 4.8846° | 2.7743° | 7.0278° | 3 / 1 |
| **P1 RelationDistillACRAN** | 2.2017° | 1.8397° | 4.9442° | 2.8182° | 7.7238° | 3 / 1 |

- Reference vs SEL-L+B0：`Δ=-0.1689°`，95% CI `[-0.3620°, +0.0204°]`，改善 63 / 恶化 61。
- Reference vs ACRAN v1.1：`Δ=+0.0157°`，95% CI `[-0.1576°, +0.1864°]`，改善 60 / 恶化 64。
- Reference vs Hull：`Δ=+0.1860°`，95% CI `[-0.0455°, +0.4214°]`，改善 56 / 恶化 68。
- Full vs SEL-L+B0：`Δ=-0.0691°`，95% CI `[-0.2610°, +0.1176°]`，改善 63 / 恶化 59；
  `>10°` `3→3`、`>20°` `1→1`。Card 分支完全不变。
- **P1 裁定：NO-GO_STOP。** 未超过既有 ACRAN，Reference 相对 B0 的 CI 上界为正值，Full Angle
  CI 跨 0；按预注册规则停止，不调蒸馏权重、层或 epoch 后重试。

## 3. P2：SEL-L 七类解剖 Token 单折 Pilot（COMPLETE / NO-GO）

**假设：** 早孕 ID0–ID6 七类结构 Token 的多结构关系比原有 ID1/ID6 两结构关系提供更多
Reference Axis 信息。早孕标签语义严格采用：ID0 background / ID1 vertebra / ID2 left rib /
ID3 right rib / ID4 left heart / ID5 right heart / ID6 thorax；不得套用中孕 Label ID。

**对照：** P2-7 使用全部七个 class token；P2-2 为同架构、同损失、同 seed 的 ID1/ID6-only
对照（其余五个 token 永久 mask）。两臂均在 Fold 1 outer / Fold 2 inner / Fold 0/3/4 train 上训练，
只按 inner Fold 2 Reference MAE 选模，outer Fold 1 各评价一次。

**Token 定义：** 冻结 SEL-L fold-specific decoder stages 3–5 特征，在每个早期预测类别 Mask 内
做 masked mean（stage 3/4/5 合计 448 维），拼接 10 维类几何向量与 learned class embedding。
特征在内存中提取，不写磁盘缓存。类别缺失时该 Token 标记 invalid 并由 Transformer mask 掉。

**模型：** 7 个 class token + 1 个 CLS token；2 层 Transformer encoder、4 heads、d_model=128、
dropout=0.1；以 SEL-L B0 double-angle 向量为锚点，输出 learned deviation。冻结 Card/分割网络不变。

**训练与评价：** 同 P1/ACRAN 的单折协议（AdamW lr 1e-3、weight decay 0.01、batch 16、最多
80 epoch、patience 12、seed 42）；报告 Reference 与冻结 Card Full Angle、配对 Bootstrap 10,000 次/
seed 42、改善/恶化计数、各折有效率、逐类缺失数，以及在 inner Fold 2 上选模后做的 leave-one-token-out
诊断（不用于调参）。

**GO 条件：** P2-7 相对 P2-2 `Δ Ref ≤ −0.05°` 且 CI 上界 `<0`；相对 ACRAN `Δ Ref ≤ −0.05°`
且 CI 上界 `<0`；相对 SEL-L+B0 `Δ Ref ≤ −0.10°` 且 CI 上界 `<0`；Full Angle 相对 SEL-L+B0
CI 上界 `<+0.05°` 且严重误差计数不增加；Card 分支不变。任一不满足即 P2 NO-GO。

### 3.1 训练与结果

- 621 例 Token 提取 89.8 秒，内存完成、无磁盘缓存；类别存在数：ID0/1/3/4/5/6 均 621/621，
  ID2 为 619/621。
- P2-7：15 epoch，inner 最佳 epoch 3，outer Reference MAE `2.3049°`，Full `2.9031°`。
- P2-2：19 epoch，inner 最佳 epoch 7，outer Reference MAE `2.3049°`，Full `2.9008°`。

| 方法（Fold 1，N=124 Ref / 122 Full） | Ref MAE | Ref MedAE | Ref P95 | Full MAE | Full P95 | Full >10° / >20° |
|---|---:|---:|---:|---:|---:|---:|
| SEL-L + B0 | 2.3707° | 2.2075° | 5.7521° | 2.8873° | 7.1464° | 3 / 1 |
| ACRAN v1.1 | 2.1860° | — | — | 2.7996° | — | — |
| Hull | 2.0157° | 1.7224° | 4.8846° | 2.7743° | 7.0278° | 3 / 1 |
| P2-2（ID1/ID6-only Token） | 2.3049° | 1.8167° | 5.7848° | 2.9008° | 7.8384° | 4 / 1 |
| **P2-7（ID0–ID6 七类 Token）** | 2.3049° | 1.8023° | 5.7703° | 2.9031° | 7.8527° | 4 / 1 |

- P2-7 vs P2-2：`Δ Ref=+0.0001°`，95% CI `[-0.0025°, +0.0027°]`，改善 62 / 恶化 62；
  七类 Token 与 ID1/ID6-only 无可分辨差异。
- P2-7 vs SEL-L+B0：`Δ Ref=-0.0657°`，95% CI `[-0.1872°, +0.0590°]`，改善 67 / 恶化 57。
- P2-7 vs ACRAN v1.1：`Δ Ref=+0.1189°`，95% CI `[-0.1143°, +0.3535°]`，改善 60 / 恶化 64。
- P2-7 vs Hull：`Δ Ref=+0.2892°`，95% CI `[+0.0713°, +0.5078°]`，显著差于 Hull。
- Full vs SEL-L+B0：`Δ=+0.0158°`，95% CI `[-0.1058°, +0.1408°]`；`>10°` `3→4`，`>20°` `1→1`。
- inner Fold 2 leave-one-token-out 的 MAE 变化范围为 `[-0.00004°, +0.00012°]`，未发现有效解剖 Token。
- **P2 裁定：NO-GO_STOP。** 七类 Token 未超过两结构对照，也未超过 ACRAN，且 Full `>10°`
  增加；不调 Token 集、模型或损失后重试。

## 4. P3：SEL-L Reference 专用 Adapter 单折 Pilot（COMPLETE / NO-GO）

**假设：** 在冻结的 SEL-L 特征与 ACRAN v1.1 基座上，一个独立的 Reference 专用低秩残差 Adapter
可以修正 ID1/ID6 特征而保持基座行为和 Card 分支不变。

**基座：** 冻结 ACRAN v1.1 Fold 1 checkpoint（SHA256
`453d0cbafbe4a75a9ea0dd999a1490eca3eaf54872e437ac9d748a050017ce2e`）；基座参数与 SEL-L
特征均不更新。Adapter 只作用于 ID1/ID6 点特征：`LayerNorm(448) -> Linear(448,64) -> GELU ->
Linear(64,448)`，共享于两个结构，残差形式 `f + adapter(f)`，最后一层零初始化，初始严格等于无
Adapter 基座。

**训练与评价：** outer Fold 1、inner Fold 2、train Fold 0/3/4；只训练 Adapter，AdamW lr 1e-3、
weight decay 0.01、batch 16、最多 80 epoch、patience 12、seed 42；按 inner Fold 2 Reference MAE
选模，outer Fold 1 只评价一次。对照为同折 ACRAN v1.1 无 Adapter、SEL-L+B0 与 Hull；Card 完全
不变，Full Angle 使用同一冻结 Card。

**GO 条件：** 相对 ACRAN v1.1 `Δ Ref ≤ −0.05°` 且 CI 上界 `<0`；相对 SEL-L+B0
`Δ Ref ≤ −0.10°` 且 CI 上界 `<0`；Full 相对 SEL-L+B0 与 ACRAN 的 CI 上界均 `<+0.05°`；
严重误差计数不增加；Card 分支不变。任一不满足即 P3 NO-GO，并考虑是否进入 P4。

### 4.1 训练与结果

- 基座 ACRAN v1.1 Fold 1 SHA256 核验一致；Adapter 仅 58,752 参数，15 epoch 早停，inner Fold 2
  最佳 epoch 3，Reference MAE `2.3942°`（基座 inner 为 `2.3194°`）。
- outer Fold 1 Reference MAE `2.1796°`，MedAE `1.8657°`，P95 `5.0017°`；Full Angle（冻结 Card）
  `2.8184°`，MedAE `1.8917°`，P95 `8.0323°`。

| 方法（Fold 1，N=124 Ref / 122 Full） | Ref MAE | Ref MedAE | Ref P95 | Full MAE | Full P95 | Full >10° / >20° |
|---|---:|---:|---:|---:|---:|---:|
| SEL-L + B0 | 2.3707° | 2.2075° | 5.7521° | 2.8873° | 7.1464° | 3 / 1 |
| ACRAN v1.1 | 2.1860° | — | — | 2.7996° | — | — |
| Hull | 2.0157° | 1.7224° | 4.8846° | 2.7743° | 7.0278° | 3 / 1 |
| **P3 AdapterACRAN** | 2.1796° | 1.8657° | 5.0017° | 2.8184° | 8.0323° | 2 / 1 |

- Reference vs ACRAN：`Δ=-0.0064°`，95% CI `[-0.1169°, +0.0998°]`，改善 60 / 恶化 64。
- Reference vs SEL-L+B0：`Δ=-0.1910°`，95% CI `[-0.4505°, +0.0655°]`，改善 65 / 恶化 59。
- Reference vs Hull：`Δ=+0.1639°`，95% CI `[-0.1002°, +0.4258°]`，改善 54 / 恶化 70。
- Full vs SEL-L+B0：`Δ=-0.0688°`，95% CI `[-0.3201°, +0.1750°]`；`>10°` `3→2`、`>20°` `1→1`。
- Full vs ACRAN：`Δ=+0.0189°`，95% CI `[-0.0796°, +0.1218°]`。Card 分支完全不变。
- **P3 裁定：NO-GO_STOP。** Adapter 未在 inner 验证超过冻结基座，outer 相对 ACRAN 的改善很小且
  CI 跨 0；不调瓶颈宽度、学习率或训练长度后重试。

## 5. P4 与后置跨模型双轴解耦预检

### 5.1 P4 双轴任务解耦协同学习（NOT STARTED）

P1、P2、P3 均未获得明确有效收益，因此按任务规则不启动 P4 训练式双轴协同方案；未训练任何新
双轴网络或修改 SEL-L/HET-Merged checkpoint。

### 5.2 现有 OOF 模型的跨模型解耦推理预检（COMPLETE / EXPLORATORY PASS）

在用户允许继续推进后，做一个不训练模型的 CPU-only 后置预检：固定 SEL-L 冻结 Card 轴，
仅将 Reference 轴来源在 `SEL-L Hull` 与 `HET-Merged Hull` 之间切换，使用完全相同的
ID6/ID1 最大连通域凸包质心定义。该组合是观察内部结果后提出的 post-hoc exploratory 候选，
不作为确认性结果，也不访问 External 853。

| 方法（内部 621） | Ref 来源 | Card 来源 | Full 有效 N | Full MAE | MedAE | P95 | >10° | >20° |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Baseline | SEL-L Hull | SEL-L 冻结 Card | 616/621 | 2.7659° | 2.1334° | 6.9809° | 16 | 3 |
| **Decoupled** | **HET-Merged Hull** | SEL-L 冻结 Card | 615/621 | **2.6708°** | **2.0943°** | 7.0116° | **15** | 3 |

- 共同 615 例配对：baseline `2.7591°` → decoupled `2.6708°`，`Δ=-0.0883°`，
  95% CI `[-0.1526°, -0.0243°]`；改善 327 / 恶化 288。
- 逐折 MAE 差值（Hybrid−Baseline）：Fold 0 `−0.0096°`、Fold 1 `−0.1316°`、Fold 2 `−0.0941°`、
  Fold 3 `+0.0197°`、Fold 4 `−0.2271°`；4/5 折点估计改善。
- 有效率 `615/621 = 99.03%`（baseline `616/621 = 99.19%`）；额外 1 例为 HET-Merged ID1/ID6
  Hull 无效病例。P95 仅增加 `0.0307°`，`>10°` `16→15`、`>20°` `3→3`。
- 预检 gate：配对改善 CI 上界 `<0`、4/5 折改善、有效率 ≥98%、P95 退化 ≤0.10°、严重误差不增加；
  全部通过，记录为 **EXPLORATORY_PASS_FOR_PREREGISTERED_EXTERNAL_PLAN**。
- **边界：** 该结果使用既有 SEL-L 与 HET-Merged OOF 预测，是跨模型 Card/Reference 解耦组合；
  因属 post-hoc 探索，External 853 仍须在用户明确批准并冻结外部评价方案后才可一次性打开。

## 6. 当前产物与测试

- 审计代码：`experiments/REF_AXIS_ANATOMY_TRANSFER_V1/p0_audit.py`。
- P1 代码：`experiments/REF_AXIS_ANATOMY_TRANSFER_V1/p1_distill.py`；P1 本地结果在
  `local/ref_axis_anatomy_transfer_v1/p1/`，日志在 `local/ref_axis_anatomy_transfer_v1/logs/p1_fold_1.log`。
- P2 代码：`experiments/REF_AXIS_ANATOMY_TRANSFER_V1/p2_tokens.py`；P2 本地结果在
  `local/ref_axis_anatomy_transfer_v1/p2/`，日志在 `local/ref_axis_anatomy_transfer_v1/logs/p2_fold_1.log`。
- P3 代码：`experiments/REF_AXIS_ANATOMY_TRANSFER_V1/p3_adapter.py`；P3 本地结果在
  `local/ref_axis_anatomy_transfer_v1/p3/`，日志在 `local/ref_axis_anatomy_transfer_v1/logs/p3_fold_1.log`。
- 后置预检代码：`experiments/REF_AXIS_ANATOMY_TRANSFER_V1/p4_decoupled_preflight.py`；
  聚合结果：`local/ref_axis_anatomy_transfer_v1/p4_decoupled_preflight_summary.json`。
- 单元测试：P0 3/3、P1 3/3、P2 2/2、P3 2/2、后置预检 2/2 通过；P0 全流程 CPU 审计通过并写出聚合 JSON。
- 本地 P0 结果：`local/ref_axis_anatomy_transfer_v1/p0_audit_summary.json`（聚合，无病例级 UID）。
- 本轮未修改原始数据、GT、Fold、Manifest、SEL-L checkpoint、HET-Merged checkpoint 或 External 853。
