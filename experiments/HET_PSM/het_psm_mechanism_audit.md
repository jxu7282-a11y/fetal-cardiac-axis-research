# HET-PSM 无显著增益机制审计

**日期：** 2026-12-08
**性质：** 只读机制审计与现有结果复核；未训练、未推理、未修改 GT/Fold/权重/历史结果
**主对照：** E0（早孕 scratch）、E3（中孕 encoder-only transfer）、HET-PSM（中孕 side membership + encoder-only transfer）
**主终点：** Full Angle MAE；Card、Reference 为单轴误差，用于归因
**配套重评：** 第二阶段 OBB→Skeleton-mid 的离线评价见 `skeleton_reanalysis_report.md`；本轮不改变任何历史结果

---

## 0. 结论摘要

1. **Side Membership 监督确实实现并参与了训练，但没有证据表明它产生了稳定的、可随 Encoder 迁移的解剖表征收益。** ID1/2→Left、ID3/4→Right 的映射、Masked BCE、`L_seg + 0.1·L_side` 以及到 Encoder 的反向传播路径均可确认；但 B1 的 `L_side` 长期快速下降，最后 50 epoch 均值 `0.00160`、最大 `0.0099`；最终 `0.1·L_side` 约 `9×10⁻⁵`。辅助项在训练后段贡献极小。
2. **监督位置与迁移策略存在明确的不匹配。** Side Head 接在最终 Decoder 特征上，而早孕迁移只保留 Encoder，Mid Decoder 与 Side Head 全部丢弃。该设计使“左右成员表征可能在 Decoder/Side Head 被吸收”成为一个有证据支持的机制假设，但当前没有表征探针或梯度分解可以证明它。
3. **迁移实现本身没有发现错误。** B1 与 E1 在已检查的数据、Plans、2D、patch 768、batch 5、300 epoch、初始 LR、deep supervision 上一致；B2 五折均将 B1 的 256 个 Encoder state entries（64 个唯一张量）完整载入，Decoder/Seg 140 项未被 transfer 修改，Side Head 未进入早孕网络。
4. **HET-PSM 的收益是局部、非稳定的。** OBB 下 External Card MAE 显著优于 E0（`−0.177°`，CI `[−0.320,−0.006]`），但 Reference 显著更差（`+0.218°`，CI `[+0.011,+0.481]`），二者抵消后 Full Angle 不显著（`−0.091°`，CI `[−0.251,+0.091]`）。相对 E3，所有总体 Full Angle 差异均不显著。Skeleton 重评没有改变这一结论。
5. **应把“无稳定 Full Angle 增益”拆成两件事：** Side 监督可能只带来了很小的 Card/ID5 形态局部变化；这些变化没有稳定转化为 Full Angle，且被 Reference 的队列依赖变化与样本量/单 seed 波动进一步稀释。不能据此断言 Side 监督在解剖上学不到东西。

---

## 1. 审计证据与边界

### 1.1 已核对输入

- `experiments/HET_PSM/report.md`、`config.json`、`mid_trainer.py`、`early_trainer.py`、`side_membership.py`、`encoder_transfer.py`
- `experiments/E3_encoder_only_transfer/report.md`
- `experiments/E1_mid_pretraining/report.md` 与 `config.json`
- `docs/project/06_LABEL_SEMANTICS.md`
- `src/cardiac_axis/evaluate.py`
- B1 训练日志、B2 五折 Encoder 迁移审计 JSON
- 现有 E0/E3/HET-PSM 病例级预测与评价结果

### 1.2 三类结论口径

- **已证实：** 代码路径、审计 JSON、日志数值或可复算指标直接支持。
- **有证据支持、未证实：** 与已观察结果一致，但缺少直接表征/因果实验。
- **当前无法回答：** 没有相应日志、权重快照、重复种子或表征分析。

### 1.3 重要限制

- 本轮没有 GPU（`torch.cuda.is_available() == False`），无法做 Encoder 表征探针、逐层梯度范数或反事实重训。
- 没有保存 B2 训练开始前 Decoder 的逐参数随机初值快照；只能由代码路径证明 Decoder 是新建并初始化，不能从日志逐值证明随机初值。
- 单 seed、单架构、单入口；没有重复训练的方差估计。
- 中孕预训练为 890 例 fold=all，同数据监控 Dice 不能作为泛化证据。

---

## 2. Side Membership 监督是否真正有效？

### 2.1 标签映射：已证实正确

`side_membership.py` 与实际 GT 语义一致：

| 中孕 ID | 语义 | Side target |
|---:|---|---|
| 1 | 左心房 | Left |
| 2 | 左心室 | Left |
| 3 | 右心房 | Right |
| 4 | 右心室 | Right |
| 5–9 | 胸椎/胸腔/心内缘/未知/室间隔 | ignored |

`side_membership_targets()` 用 `ID1|ID2 → left`、`ID3|ID4 → right` 构造两通道目标，`valid = left|right`，其余像素不参与 BCE。该映射与 `06_LABEL_SEMANTICS.md` 一致，未发现左右互换。

### 2.2 Masked BCE：已证实实现正确，但有效支持并不大

- 损失为逐像素 `binary_cross_entropy_with_logits(reduction="none")` 乘以 valid mask；逐例按有效像素数求均值，再对有效例求均值。
- 无有效像素的病例不贡献梯度；整批无目标时返回可微零，不会 NaN。
- 890 例中孕 GT 的 side 有效像素比例：均值 `9.22%`，中位数 `9.11%`，5–95% 分位 `6.48%–12.34%`。
- 890/890 例均同时存在左右两侧；左右像素比均值约 `1.10`。
- side 有效区域 bbox 平均约占图像高/宽的 `43.4% / 39.5%`。

解释边界：Masked BCE 只在左右心房/心室像素上计算，不直接约束心脏长轴、心内缘、室间隔或左右心室的整体空间连续结构。它提供的是“这个像素属于左/右成员”的离散监督，而不是“轴应该指向哪里”。

### 2.3 Loss 权重与训练轨迹：已证实辅助项后段很弱

B1 日志解析 300/300 epoch：

| epoch | 监测 `train_loss` | `L_side` | `0.1×L_side` | 近似比值* |
|---:|---:|---:|---:|---:|
| 0 | 0.894 | 1.4009 | 0.1401 | 0.157 |
| 1 | 0.4167 | 1.3849 | 0.1385 | 0.332 |
| 5 | −0.4842 | 0.3781 | 0.0378 | 0.078 |
| 10 | −0.6400 | 0.1567 | 0.0157 | 0.024 |
| 25 | −0.7259 | 0.0832 | 0.0083 | 0.011 |
| 50 | −0.7803 | 0.0065 | 0.00065 | 0.00083 |
| 100 | −0.8086 | 0.0138 | 0.00138 | 0.0017 |
| 200 | −0.8579 | 0.0048 | 0.00048 | 0.00056 |
| 299 | −0.8985 | 0.0009 | 0.00009 | 0.00010 |

\* `train_loss` 是 nnU-Net 监测项，含 Dice/CE 组合且可为负；该比值只用于量级近似，不是精确的原始 `L_seg` 比例。

可证实的结论：

- `L_side` 从 epoch 0 的 1.4009 降至 epoch 299 的 0.0009；中位 0.00875。
- 该曲线不是逐 epoch 单调：共有 134 次小幅回升，最大回升 `0.0495`；但长期趋势明确下降。
- 更稳健的描述是：最后 50 epoch `L_side` 最大 `0.0099`、均值 `0.00160`；最后 100 epoch 最大 `0.0242`、均值 `0.00246`。后段辅助项已很小，但不是严格阈值以下。
- 按固定权重 0.1 计算，训练后段 `0.1·L_side` 已非常小；辅助项主要影响训练早期。

不能据此说 Side 分支“没有训练”。它早期从 1.40 降下来，说明 Side Head 确实在学习；但后期对总损失的加权贡献很小。

### 2.4 是否通过反向传播影响 Encoder：已证实路径存在，未证实实际幅度

- `_run_train_step` 计算 `loss = l_seg + side_weight * l_side`，对 `self.network.parameters()` 做 `backward()` 与梯度裁剪。
- Side Head 的输入由 `decoder.stages[-1]` forward hook 捕获；反向传播会沿该计算图到达 Decoder 和共享 Encoder。
- 因此“Side Loss 通过反向传播影响 Encoder”在计算图层面为真。

但当前没有：

- 单独记录 Encoder 上来自 `L_side` 的梯度范数；
- 分离 `L_seg` 与 `L_side` 对 Encoder 更新的贡献；
- 比较有无 Side 分支时 Encoder 表征的差异。

所以不能量化 Side Loss 对 Encoder 的实际影响，也不能排除它主要被 Side Head/Decoder 吸收。

---

## 3. 辅助监督是否作用在最合适的位置？

### 3.1 结构事实：已证实

- Side Head 位于**最终 Decoder 特征**：最后一 decoder stage 输出，运行时 `out_channels=32`。
- Head 为 `1×1 Conv2d(32→2)`，66 个参数，输出全分辨率 left/right logits。
- `network(x)` 仍返回原分割输出；side logits 只通过 `forward_with_side()` 暴露。
- 早孕迁移时只拷贝 Encoder；Mid Decoder、7 个分割头、Side Head 全部丢弃；早孕 Decoder 与分割头重新初始化，早孕没有 Side Loss。

### 3.2 位置与迁移策略的不匹配：有证据支持，未证实因果

不匹配是结构性的：

```text
B1 监督位置：最终 Decoder 特征 → Side Head
B2 迁移内容：仅 Encoder
被丢弃：Mid Decoder + Side Head
```

由此可以提出一个有证据支持的机制假设：

- 左右成员监督最直接的消费者是 Side Head 和最终 Decoder；
- 如果 Side 信息主要在 Decoder 的局部空间组合中被使用，而 Encoder 只保留通用纹理/边界/器官存在性特征，则 Encoder-only 迁移会丢掉大部分任务特定信息；
- 早孕 Decoder 重新初始化后，也没有任何机制要求它重建中孕的左右空间组织。

但这不是已证实的因果：没有 Encoder 表征探针，也没有“保留 Mid Decoder”或“迁移 Side Head”的对照实验。

### 3.3 左右成员监督是否过于粗糙：有证据支持

从监督目标本身可以确认：

- 每个像素只有 left/right 两个离散标签；没有方向、距离、轴端点或连续空间坐标。
- 不约束心脏长轴、心内缘、室间隔、心室腔形态或左右心室的相对排列。
- 中孕 GT 的 side 区域只占全图约 9%，且左右像素量接近（均值比 1.10）；类别极不平衡并不突出，但空间结构信息很有限。
- 早孕几何真正需要的是 ID4/ID5 团块的长轴方向，以及 ID6→ID1 的参考方向；Side membership 与这两个几何量都不是同一监督对象。

因此“左右侧成员监督过于粗糙，缺乏对长轴/心内缘/整体空间结构的约束”是有依据的机制解释，但当前不能证明它是无增益的唯一原因。

### 3.4 可检验的替代解释

- Side Loss 后段权重过小，等价于只在中孕训练早期加入一个弱正则。
- 单 seed 波动可能大于 Side 监督带来的差异。
- Encoder-only 迁移本身抹平了 B1 与 E3 的差异：E3 已证明总体不优于 E0，HET-PSM 再叠加一个弱辅助项，很难产生稳定可分辨的增益。
- Full Angle 由 Card 与 Reference 两个轴共同决定；即使 Card 有局部改善，Reference 的队列依赖变化也可能抵消。

---

## 4. 迁移阶段是否削弱了预训练收益？

### 4.1 B1 与 E1 的配置：已核对一致

| 项目 | E1-pre | B1 HET-PSM |
|---|---|---|
| Dataset | `Dataset503_MidPregnancyCardiac` | 同 |
| Plans | `nnUNetPlansFrom501` | 同 |
| 配置 | 2D | 同 |
| 网络基座 | `PlainConvUNet` | 同 + Side Head |
| patch / batch | 768×768 / 5 | 同 |
| 输入通道 | 3 | 同 |
| 类别 | 10 | 同 |
| epochs | 300 | 同 |
| 初始 LR | 0.01 | 同 |
| deep supervision | 是 | 同 |
| fold | all（890 例） | 同 |

B1 的唯一方法差异是加入 `SideMembershipHead` 与 `0.1·L_side`；未发现数据、Plans、优化器或训练轮数被改动。

### 4.2 B2 迁移：已证实完整且无越界写入

五折 Encoder 审计 JSON 一致：

- Encoder state entries：256
- Encoder 唯一参数对象：64
- 与 B1 不相等的 Encoder entries：0
- 早孕 Decoder/Seg state entries：140
- transfer 修改的 Decoder/Seg entries：0
- 早孕网络中 Side Head entries：0
- 丢弃的 Mid Decoder entries：140
- Encoder 张量数：18,881,184
- Mid Decoder 张量数：51,055,974

B2 与 E3 都是五折 × 300 epoch，每折独立从 B1 Encoder 初始化；没有跨折继承。未发现“迁移不完整”或“Side Head 误写入早孕网络”的实现错误。

### 4.3 早孕 Decoder 是否重新初始化：代码可证实，日志不能逐值证明

- `nnUNetTrainer_HETPSMEarly.build_network_architecture()` 从 Plans 构建普通 `PlainConvUNet`，并显式拒绝任何带 `side_head` 的网络。
- `transfer_encoder_weights()` 在拷贝前保存 Decoder/Seg 快照，拷贝后断言这些 140 项未被修改；审计 JSON 的 `decoder_and_seg_entries_modified_by_transfer = 0`。
- 因此“早孕 Decoder 是新建的、未被 B1 Decoder 覆盖”可由代码路径和前后快照证明。

但当前没有保存 B2 训练开始前的逐参数随机初值，无法从日志逐值证明“随机初始化”的具体数值；这是审计限制，不是已发现的实现错误。

### 4.4 迁移阶段是否本身削弱收益？

可证实的部分：

- Encoder-only 迁移在 E3 中已经表现为总体不优于 E0；HET-PSM 沿用同一迁移策略，因此其上限受同一结构限制。
- B2 只迁移 Encoder，Mid Decoder 与 Side Head 被丢弃；这是设计选择，不是实现 bug。
- B1 的 Side 监督在训练后段权重极小，迁移的 Encoder 可能主要反映分割主任务，而非 Side 任务。

不能证实的部分：

- 无法判断如果迁移 Mid Decoder 或保留 Side Head 是否会更好；
- 无法判断 B1 Encoder 中 Side 信息的比例；
- 无法把 HET-PSM 与 E3 的差异归因于 Side 监督本身，还是单 seed/训练随机性。

---

## 5. 分割与测量结果复核

### 5.1 评价口径

- Internal：621 例 Retrospective OOF；Ne 571 / Po 50。
- External：853 例；Multicenter 442（Ne 434 / Po 8）+ Prospective 411（Ne 400 / Po 11）。
- Card：OBB 或 Skeleton-mid；Reference：固定 ID6 质心→ID1 质心；Full：预测 Card 与预测 Reference 的锐角。
- 所有模型使用相同 UID、GT、Fold 与评价协议。
- 失败病例保留，不删除分母。

### 5.2 OBB 下的 Card / Reference / Full

| 数据 | 模型 | N Full | Card MAE | Ref MAE | Full MAE | Full MedAE | Full P95 | ≥10° |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Internal 621 | E0 | 621 | 3.088 | 2.575 | 3.639 | 2.665 | 9.923 | 4.99% |
| Internal 621 | E3 | 620 | 3.188 | 2.404 | 3.647 | 2.806 | 9.173 | 4.35% |
| Internal 621 | HET-PSM | 620 | 3.182 | 2.440 | 3.636 | 2.755 | 9.378 | 4.03% |
| External 853 | E0 | 853 | 2.906 | 2.701 | 3.739 | 3.077 | 9.351 | 3.87% |
| External 853 | E3 | 853 | 2.768 | 2.922 | 3.693 | 3.004 | 8.848 | 2.81% |
| External 853 | HET-PSM | 853 | 2.729 | 2.919 | 3.648 | 3.014 | 9.224 | 2.93% |

OBB 下的关键配对结果（HET − comparator；负值更好）：

| 数据 | 对比 | Card Δ [95% CI] | Ref Δ [95% CI] | Full Δ [95% CI] |
|---|---|---|---|---|
| Internal | HET vs E3 | `−0.006 [−0.175,+0.146]` | `+0.036 [−0.036,+0.126]` | `−0.011 [−0.197,+0.164]` |
| Internal | HET vs E0 | `+0.094 [−0.038,+0.232]` | `−0.139 [−0.383,+0.008]` | `+0.003 [−0.145,+0.150]` |
| External | HET vs E3 | `−0.039 [−0.134,+0.060]` | `−0.004 [−0.113,+0.084]` | `−0.045 [−0.178,+0.073]` |
| External | HET vs E0 | `−0.177 [−0.320,−0.006]` | `+0.218 [+0.011,+0.481]` | `−0.091 [−0.251,+0.091]` |

可证实结论：

- HET-PSM 在 External 的 Card 单轴上显著优于 E0（`−0.177°`）；Reference 单轴显著更差（`+0.218°`），但该差异主要出现在 OBB 评价中，需与第二阶段 Skeleton 结果对照解读；Full Angle 差异不显著。
- 相对 E3，Card/Ref/Full 的所有总体差异均不显著。
- Internal 的 Card/Full 差异均不显著。

### 5.3 Ne / Po 与队列分层

| 数据 | 模型 | Card MAE | Ref MAE | Full MAE | Full ≥10° |
|---|---|---:|---:|---:|---:|
| Internal Ne 571 | E0 | 2.712 | 2.569 | 3.290 | 3.15% |
| Internal Ne 571 | E3 | 2.824 | 2.399 | 3.407 | 3.16% |
| Internal Ne 571 | HET-PSM | 2.839 | 2.424 | 3.382 | 2.63% |
| Internal Po 50 | E0 | 7.379 | 2.643 | 7.619 | 26.00% |
| Internal Po 50 | E3 | 7.343 | 2.456 | 6.387 | 18.00% |
| Internal Po 50 | HET-PSM | 7.096 | 2.620 | 6.535 | 20.00% |
| External Ne 834 | E0 | 2.841 | 2.697 | 3.689 | 3.60% |
| External Ne 834 | E3 | 2.670 | 2.920 | 3.670 | 2.64% |
| External Ne 834 | HET-PSM | 2.616 | 2.894 | 3.617 | 2.76% |
| External Po 19 | E0 | 5.754 | 2.857 | 5.976 | 15.79% |
| External Po 19 | E3 | 7.061 | 3.039 | 4.713 | 10.53% |
| External Po 19 | HET-PSM | 7.676 | 4.014 | 5.004 | 10.53% |

（Ne 占 External 97.8%，Po 仅 19 例；Po 只能探索性解读。）

| 数据 | 模型 | Card MAE | Ref MAE | Full MAE | Full MedAE | Full P95 | ≥10° |
|---|---|---:|---:|---:|---:|---:|---:|
| Multicenter 442 | E0 | 3.205 | 2.856 | 4.088 | 3.304 | 10.507 | 6.11% |
| Multicenter 442 | E3 | 2.971 | 3.311 | 4.030 | 3.102 | 9.731 | 3.85% |
| Multicenter 442 | HET-PSM | 2.938 | 3.281 | 3.908 | 3.111 | 9.607 | 4.07% |
| Prospective 411 | E0 | 2.585 | 2.534 | 3.365 | 2.888 | 8.013 | 1.46% |
| Prospective 411 | E3 | 2.550 | 2.504 | 3.330 | 2.839 | 8.180 | 1.70% |
| Prospective 411 | HET-PSM | 2.504 | 2.530 | 3.369 | 2.872 | 8.214 | 1.70% |

HET-PSM 的队列表现：

- Multicenter：OBB Full `3.908`，数值上优于 E3 `4.030` / E0 `4.088`，但配对 CI 跨 0。
- Prospective：OBB Full `3.369`，略差于 E3 `3.330`，优于 E0 的方向不成立。
- Multicenter Po 仅 8 例、Prospective Po 仅 11 例，子组结论只能探索性解读。

### 5.4 逐类别分割：ID4/ID5/ID6 的局部形态差异

Internal（均值）：

| 模型 | ID4 Dice | ID4 HD95 | ID5 Dice | ID5 HD95 | ID6 Dice | ID6 HD95 |
|---|---:|---:|---:|---:|---:|---:|
| E0 | 0.9682 | 2.931 | 0.9667 | 2.870 | 0.9644 | 8.263 |
| E3 | 0.9660 | 3.032 | 0.9634 | 3.244 | 0.9631 | 8.071 |
| HET-PSM | 0.9652 | 3.174 | 0.9632 | 3.193 | 0.9633 | 8.049 |

External（均值）：

| 模型 | ID4 Dice | ID4 HD95 | ID5 Dice | ID5 HD95 | ID6 Dice | ID6 HD95 |
|---|---:|---:|---:|---:|---:|---:|
| E0 | 0.9648 | 5.837 | 0.9604 | 6.380 | 0.9552 | 17.945 |
| E3 | 0.9624 | 4.651 | 0.9583 | 7.969 | 0.9539 | 17.798 |
| HET-PSM | 0.9630 | 4.688 | 0.9583 | 6.257 | 0.9542 | 17.941 |

可证实：

- Internal 的 ID4/ID5 Dice 上，HET-PSM 没有优于 E0 或 E3；ID6 Dice/HD95 基本持平。
- External ID5 HD95：HET-PSM `6.257`，优于 E3 `7.969`，也略优于 E0 `6.380`；但 ID5 Dice 三者几乎相同（`0.9604/0.9583/0.9583`）。
- External ID4 HD95：E3/HET-PSM 都明显优于 E0（`4.651/4.688` vs `5.837`），但 HET-PSM 与 E3 基本无差异。
- ID6 Dice/HD95 三模型接近；HET-PSM 没有稳定改善 Reference 所依赖的 ID6 形态。

解释边界：HD95 下降可以来自少量困难病例的尾部改善，而 Dice 不变说明主体重叠没有明显增加；这支持“形态/尾部有局部变化”，但不能证明 Side 监督是直接原因。

### 5.5 ID4 / ID5 / ID6 的重点病例

- **ID5 形态收益：** External ID5 HD95 从 E3 `7.969` 降至 HET `6.257`，同时 Card MAE 从 `2.768` 降至 `2.729`；方向一致，但幅度小，且 Dice 不变。
- **ID4：** HET-PSM 在 External ID4 HD95 `4.688`，略差于 E3 `4.651`，远好于 E0 `5.837`；未显示 HET 特有优势。
- **ID6/Reference：** HET-PSM 的 ID6 HD95 `17.941` 略差于 E3 `17.798`；Reference MAE 也与 E3 基本持平（`2.919` vs `2.922`）。没有证据表明 Side 监督改善了 ID6 参考轴。
- **ID1：** 模型层面 ID1 Dice 接近（External `0.8952/0.8958/0.8952`），但 ID1 的小目标完全丢失会造成 Reference/Full 无法计算；这一尾部风险未因 HET-PSM 消失。

### 5.6 Full Angle 为什么没有稳定转化？

可证实的事实链：

1. HET-PSM 在部分 Card 指标上有局部改善（External OBB Card MAE 对 E0 显著；External ID5 HD95 对 E3 更好）。
2. Reference 轴没有同步改善；OBB 下 External 对 E0 显著更差，Skeleton 下仍为同方向但需按单轴解释。
3. Full Angle 是两轴差角的函数；Card 的小幅改善可以被 Reference 的变化抵消。
4. OBB 下相对 E3 的所有总体 Full 差异均不显著；Prospective 中 HET 的点估计为 `3.369`，略差于 E3 `3.330`，但该差异在 OBB 配对 CI 中不显著。

有证据但未证实的机制：

- Side membership 目标与 Card/Reference 几何不是同一监督对象；它可能只改善了与左右心室团块相关的局部边界，而没有改善长轴/参考轴。
- Encoder-only 迁移丢掉 Side Head 与 Mid Decoder，可能使 Side 信息无法进入早孕几何消费端。
- B1 Side Loss 后段过小，使 Encoder 主要被主分割任务塑造。

不能回答：

- Encoder 中保留了多少 Side 表征；
- 如果没有 OBB 后处理，HET 的局部形态收益是否能更充分体现（这由第二阶段 Skeleton-mid 重评回答）；
- 单 seed 差异是否大于方法差异。

---

## 6. 失败病例与有效 N

### 6.1 Internal

1. 匿名病例 `7ef4322c2840bfc2`（Internal Ne）
   - E3/HET 预测缺 ID1；Reference/Full 为 NaN。
   - E3：OBB Card `1.661`，Skeleton Card `3.868`；HET：OBB Card `1.859`，Skeleton Card `3.697`。
   - 因此 E3/HET 的 Internal Reference/Full 有效数为 620。

2. 匿名病例 `96f40678c68c7e44`（Internal Ne）
   - HET 预测缺 ID4；走廊为空，`corridor_pixels=0`，Skeleton Card 失败。
   - HET Internal Skeleton Card 有效 620/621，Full 有效 619/621。
   - OBB Full 约 `19.10`，Reference 约 `1.07`。

匿名记录：`results/skeleton_reanalysis/failure_case_inventory.csv`（仅 `case_hash`）。

### 6.2 External

- 853 例三模型预测均存在；Reference/Full 无缺失。
- 但 Skeleton 会产生“有输出但严重错误”的病例，不能只看缺失数。

### 6.3 典型 Skeleton 灾难性失败

| 队列 | 模型 | OBB Full | Skeleton Full | 骨架分量 |
|---|---|---:|---:|---:|
| Internal Po | HET-PSM | 16.63 | 65.52 | 6 |
| Multicenter Po | HET-PSM | 25.34 | 65.09 | 3 |
| Internal Po | HET-PSM | 0.44 | 31.52 | 2 |
| Internal Po | HET-PSM | 11.78 | 26.24 | 2 |

典型获益：

| 队列 | 模型 | OBB Full | Skeleton Full |
|---|---|---:|---:|
| Internal Po | HET-PSM | 33.02 | 12.07 |
| Multicenter Ne | HET-PSM | 13.76 | 3.37 |
| Multicenter Po | E0 | 19.40 | 7.28 |

这些病例说明：Skeleton 能修复部分 OBB 失败，但会把骨架分叉/断裂放大为严重错误；机制审计不能把 Skeleton 的总体 MAE 改善误写成 HET-PSM 的收益。

---

## 7. 明确的结论分层

### 7.1 已有实验数据能够证实的原因

- Side 标签映射、Masked BCE、Loss 权重和计算图连接均正确实现。
- Side Loss 在训练早期存在，但后段加权贡献很小（`0.1·L_side` 最终约 `9×10⁻⁵`）。
- Side Head 位于最终 Decoder 特征；早孕只迁移 Encoder，Mid Decoder/Side Head 全部丢弃。
- B1 与 E1 的主配置一致；B2 五折 Encoder 迁移完整，Decoder/Seg 未被修改，Side Head 未进入早孕网络。
- OBB 下 HET-PSM 相对 E3 的总体 Full Angle 无显著差异；相对 E0 在 External Card 显著更好、Reference 显著更差、Full 不显著。第二阶段 Skeleton 重评同样未发现 HET-PSM 相对 E3/E0 的稳定 Full 优势，Prospective 还显著差于 E3。
- 分割指标上存在局部形态差异（如 External ID5 HD95），但没有稳定的 ID4/ID5/ID6 Dice 优势。
- Internal 的 Reference 失败来自 ID1/ID6 几何缺失，Skeleton Card/Full 额外失败来自 ID4 走廊为空；失败病例均保留在分母中。

### 7.2 有证据支持但尚未证实的机制解释

- Side 监督可能主要被 Side Head/Mid Decoder 吸收，未迫使 Encoder 学出可迁移的左右解剖表征。
- 左右成员标签过于粗糙，缺少对心脏长轴、心内缘、室间隔和整体空间结构的直接约束。
- B1 Side Loss 后段过小，使辅助任务近似“早期弱正则”。
- Card 的局部改善可能被 Reference 的队列依赖变化抵消，导致 Full Angle 不稳定。
- Encoder-only 迁移本身可能限制了 Side 信息的可用性。

### 7.3 当前无法回答的问题

- Encoder 中保留了多少可迁移 Side 表征；
- 单 seed/训练随机性对 HET vs E3 差异的贡献；
- 是否存在未记录的 Encoder 梯度冲突或表征退化；
- 迁移 Mid Decoder、保留 Side Head 或改用更直接的轴/心内缘监督是否能产生稳定增益。

---

## 8. 对第二阶段与后续路线的含义

- 不应把 HET-PSM 的总体阴性结果解释为“Side 监督完全无效”；更准确的表述是“当前 Side Membership 设计没有产生稳定、可迁移、可转化为 Full Angle 的收益”。
- 第二阶段应重点检查：Skeleton-mid 是否能更充分利用 HET 的局部 Card/ID5 形态收益，以及是否会在 Reference 不变的前提下放大骨架拓扑失败。
- 若未来继续 Side/结构监督，优先设计直接约束 Card 长轴、心内缘、室间隔或整体空间连续性的目标，而不是重复当前离散左右成员任务。
- 在扩大训练前，应先做小规模表征/梯度审计与重复 seed，确认 Encoder 中确实存在可迁移的 Side 信息。

---

## 9. 产物

- 审计脚本：`experiments/HET_PSM/scripts/audit_side_supervision.py`
- 汇总：`experiments/HET_PSM/results/mechanism_audit/summary.json`
- B1 逐 epoch Loss：`.../b1_epoch_losses.csv`
- Loss 里程碑：`.../b1_loss_milestones.csv`
- 含文件名/病例几何的原始表：`local/het_psm/mechanism_audit_raw/`（不入 Git）
- 迁移审计：`local/het_psm/early_finetune/encoder_audit/encoder_transfer_fold_0.json` … `fold_4.json`
