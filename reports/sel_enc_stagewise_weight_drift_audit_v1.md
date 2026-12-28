# SEL-L Stage-wise Weight Drift 与迁移机制审计 v1

- 日期：2026-12-28
- 项目：fetal-cardiac-axis-research
- 审计对象：中孕 HET-Merged Encoder 初始化、早孕 E0-R / SEL-L Fold 0、Fold 1 的 `checkpoint_best.pth` 与 `checkpoint_final.pth`
- 性质：只读、CPU-only 的事后权重审计；未训练、未推理、未执行模型前向、未运行 CKA / Linear Probe、未使用 GPU
- 结论：**NO-GO（暂缓新增迁移训练）**。现有证据不足以证明某一 Stage 的漂移直接导致 Card 改善或不稳定；SEL-L 当前路线不再自动扩展新方法实验。

> 本报告中的“漂移”“余弦”只描述权重空间，不等于特征空间 CKA、解剖语义保留或临床因果关系。两个 Fold 的相关性不能替代机制实验。

---

## 1. 本轮任务范围与资源边界

本轮的正式问题是：

1. 中孕低层特征在早孕训练后保留了多少？
2. SEL-L Stage 0–2 是否发生明显权重漂移？
3. E0-R 与 SEL-L 的 Stage-wise 适应模式有什么区别？
4. 哪些 Stage 值得进一步研究？
5. Progressive Unfreezing、Discriminative LR、Weight Statistics Transfer 是否适合下一轮？

严格边界：

- 仅使用已完成的 Fold 0、Fold 1 资产；不读取、不修改、不中断 Fold 2–4 的写盘 checkpoint 或日志。
- 不修改 REF-oriented Transfer 相关报告、脚本或本地产物。
- 不创建训练任务，不执行推理，不加载完整模型做前向，不运行 GPU 命令。
- 每次只加载一个大型 checkpoint，提取 Stage 级张量后及时释放；不保存 checkpoint 副本。
- 临时计算文件只放在 `/tmp`，完成后清理。

本轮使用的模型资产：

- 中孕源模型：HET-Merged `checkpoint_final.pth`。
- 早孕固定初始化快照：`e0r_init_v1.pth`、`sel_l_init_v1.pth`。
- 四组已完成训练：Fold 0、Fold 1 的 E0-R 与 SEL-L，各含 best/final。

本轮不分析 SEL-LM 的训练后 Stage 漂移；它只作为历史评价中的辅助证据出现，避免把 Stage 0–4 的另一条路线混入本轮 E0-R/SEL-L 对照。

---

## 2. GitHub、仓库和历史实验检查

### 2.1 Git 与远端

审计起始状态：

- 当前分支：`main`
- 审计开始时本地 HEAD：`8c8f52ddf73d9e3f84267a0d43534f47355fdfeb`
- `git ls-remote origin refs/heads/main`：同一提交 `8c8f52ddf73d9e3f84267a0d43534f47355fdfeb`
- 审计进行中，另一个 Codex 任务提交了 REF-P0 审计 `40d3e0a`（`exp(REF-P0): audit cross-gestational encoder feature transferability`）。提交本报告前，本地 HEAD 为 `40d3e0a`，`origin/main` 仍为 `8c8f52ddf73d9e3f84267a0d43534f47355fdfeb`，本地领先 1 个提交。
- 因此没有发现远端 `main` 领先本地 HEAD 的证据；本轮没有 fetch/rebase/merge/push。

工作区已经存在其他任务的未提交内容，包括但不限于：

- `docs/project/03_EXPERIMENT_LOG.md`
- `docs/project/README_项目文档索引.md`
- `reports/experiment_archive_index_v1.md`
- `experiments/SEL_ENC/`
- `docs/project/08_EVALUATION_PROTOCOL.md` 及若干 SEL-ENC / evaluation 报告

REF-P0 的 `reports/ref_p0_feature_transfer_audit_v1.md` 和 `scripts/74_ref_p0_feature_transfer_audit.py` 已由上述 `40d3e0a` 提交；本轮没有修改或暂存该任务文件。其余未提交内容不是本轮创建的；本轮没有修改或暂存它们。由于 `reports/experiment_archive_index_v1.md` 已被其他任务修改，本轮不向该文件混写索引，以免把其他未提交内容带入本轮提交。

### 2.2 强制文档与历史去重

已核查：

- `docs/project/00_PROJECT_MASTER.md`
- `docs/project/01_DATA_SPEC.md`
- `docs/project/02_GT_PROTOCOL.md`
- `docs/project/03_EXPERIMENT_LOG.md`
- `docs/project/04_DECISION_LOG.md`
- `docs/project/05_OPEN_QUESTIONS.md`
- `docs/original_specs/CARDIAC_AXIS_DATA_READING_SPEC_v1.md`
- `docs/original_specs/CARDIAC_AXIS_METHOD_HISTORY.md`
- 数据契约：`docs/original_specs/cardiac_axis_data_contract_v1.yaml`；仓库根目录没有另一份同名契约
- `docs/project/08_EVALUATION_PROTOCOL.md`
- `reports/experiment_archive_index_v1.md`

已去重的历史工作：

- SEL-ENC-F0 已完成 E0-R / SEL-L / SEL-LM 的三组 Fold 0 评价；本轮不重跑评价。
- SEL-ENC-F1 已完成 E0-R / SEL-L 的 Fold 1 复现评价；本轮不重跑推理。
- SEL-L convergence audit 已分析训练曲线、最佳轮次、平台期和 best 选择；本轮不重复曲线审计。
- HET-Merged V2 side head / selective encoder design 已决定只验证 Stage 子集迁移；本轮不重新设计架构。
- REF-oriented Transfer 已有独立任务和 `ref_p0_feature_transfer_audit_v1.md`；本轮不触碰。

因此本轮新增工作只限于：对已完成 checkpoint 做 Stage 级权重统计、初始化来源核验、机制假设评价和下一轮方法适配性判断。

---

## 3. checkpoint 身份与 SHA 审计

### 3.1 中孕源与初始化快照

| 资产 | 文件 SHA256 | 内容 SHA / 状态 |
|---|---|---|
| HET-Merged 中孕源 | `6ef6e64089a8575a05625623a685c021709730b349e898e1d04a6e8ea01edeb6` | `current_epoch=300`；与历史指定值一致 |
| E0-R init | `e479c9cfb1a6c90b2a00105823136b67b6593e9ce40fd0329a338c45d3142f72` | `605f41273d039e4f7883e6fa8753f0970785ba00009cf05d043beba7a6c690a4` |
| SEL-L init | `42d8947fd0d74fd592ac58af538ab0df56a1b8d75c0afa934a4fd840437e793b` | `a3d2a034c0fec8df42a6b0e7361a73c7f3fc69e267de8d671b0877d90da13de1` |
| SEL-LM init（仅辅助核验） | `13747ec186bd917796ceb96b849e9c4f6a8724f441cb9ce79c060528b71b4f87` | `88a0ffa39b32114351563be864cb5068fc972131ded1e94b86f8d2ce5730e804` |

### 3.2 E0-R / SEL-L checkpoint

| Fold | 实验 | `checkpoint_best.pth` SHA256 | `checkpoint_final.pth` SHA256 |
|---|---|---|---|
| 0 | E0-R | `b0daf6818d9d26dd422b80990f2d127b05234705b6237ea8730122c63a94f4a0` | `19f215cab28f51cd27efb0f67766b541b2a0d2f781cc78bcbd94e9afc46c6208` |
| 0 | SEL-L | `f59b834a6cc7618b4d88d2ddc09a74d4c18091835802d87a4ba45430ba172324` | `03cfe37cf5fd360cf0a5977d8f837f2c1b56bc637d62ea64d1dbef6d79ff8f87` |
| 1 | E0-R | `b040b992848a872660b75cf9ee92c2c53e6a094fe19bd0bd328a245da0873967` | `d99f259c146167d2db97ace9d031558cab9b11b60176ec27854a0e4fa472cee9` |
| 1 | SEL-L | `74b19cd9ede9d07095332e6df41b84cad8c0470374630b21eb3f46b07ed77064` | `47cd7f5bec4639337321aa944bcc99947befba87982c59763a7575cdecfcdda4` |

上述文件均实际计算 SHA256，并与 `sel_enc_f0_training_evaluation_v1.md`、`sel_enc_f1_replication_v1.md` 的登记值一致。Fold 1 日志确认复用 Fold 0 的两份初始化快照；训练 seed 为 42，batch seed 为 1042。

---

## 4. 初始化关系核验

### 4.1 SEL-L 与 E0-R 的真实关系

从实际快照 payload 和 state_dict 核验：

- 两者 state_dict key 集合完全一致。
- SEL-L 的 `encoder.stages.0–2` 24 个唯一参数张量与被指定的中孕 HET-Merged 源逐张量 bitwise 相同。
- SEL-L 与 E0-R 在 `encoder.stages.0–2` 之外检查了 300 个 state_dict 条目，非同一项为 **0**。这些条目覆盖 Stage 3–7、Decoder 非 Encoder 部分、分割头及其别名。
- `decoder.encoder.*` 是 Encoder 的共享别名；`all_modules.*` 是 Sequential 的重复暴露。统计时排除二者，避免把同一张量重复计数。
- 因而可以确认：SEL-L 与 E0-R 的 Encoder Stage 3–7、Decoder、分割头具有相同初始化；SEL-L 的差异只来自 Encoder Stage 0–2。

### 4.2 参数与 Buffer

Encoder 的 canonical 网络张量共 64 个，对应 8 个 Stage、每 Stage 8 个参数张量。实际 state_dict 中未出现：

- `running_mean`
- `running_var`
- `num_batches_tracked`

本网络 Encoder 的 normalization 属于无 running-stat buffer 的 InstanceNorm 结构，因此本轮没有 Encoder running buffer 漂移可报告；Stage 统计全部是 parameter-only。Decoder 不在本轮 Stage 漂移统计范围。

---

## 5. Stage 0–7 参数数量

| Stage | 唯一参数张量数 | 参数数 | 占 Encoder 参数比例 |
|---|---:|---:|---:|
| 0 | 8 | 10,272 | 0.054% |
| 1 | 8 | 55,680 | 0.295% |
| 2 | 8 | 221,952 | 1.176% |
| 3 | 8 | 886,272 | 4.694% |
| 4 | 8 | 3,542,016 | 18.760% |
| 5 | 8 | 4,721,664 | 25.006% |
| 6 | 8 | 4,721,664 | 25.006% |
| 7 | 8 | 4,721,664 | 25.006% |
| **Encoder 合计** | **64** | **18,881,184** | **100%** |

Stage 0–2 共迁移 **287,904** 个参数，占 Encoder 的 **1.525%**；相对整网 46,335,249 个唯一参数仅约 **0.621%**。这是解释“为什么低层迁移可能有效或无效”的重要规模约束：即使低层漂移很大，被替换的也只是 Encoder 的一小部分。

---

## 6. Fold 0 Stage-wise Weight Drift

定义为：

```text
D_s       = ||W_final,s - W_init,s||_2 / (||W_init,s||_2 + eps)
Cos_s     = cosine(flatten(W_final,s), flatten(W_init,s))
```

参数按 Stage 聚合；先逐 Tensor 计算范数与内积，再合成 Stage 级范数。`checkpoint_best.pth` 是正式评价使用的权重；`checkpoint_final.pth` 单独报告，不能混为一谈。

### 6.1 Fold 0 相对自身初始化：Relative Drift

| Stage | E0-R best | E0-R final | SEL-L best | SEL-L final | Δ best（SEL−E0） | Δ final（SEL−E0） |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.6963 | 0.7201 | 0.7975 | 0.7975 | +0.1011 | +0.0774 |
| 1 | 0.6941 | 0.7212 | 0.7609 | 0.7609 | +0.0668 | +0.0397 |
| 2 | 0.6895 | 0.7182 | 0.7153 | 0.7153 | +0.0259 | −0.0029 |
| 3 | 0.6896 | 0.7190 | 0.7202 | 0.7202 | +0.0306 | +0.0012 |
| 4 | 0.6895 | 0.7186 | 0.7192 | 0.7192 | +0.0298 | +0.0006 |
| 5 | 0.6963 | 0.7242 | 0.7242 | 0.7242 | +0.0279 | −0.0000 |
| 6 | 0.6825 | 0.7118 | 0.7116 | 0.7116 | +0.0290 | −0.0002 |
| 7 | 0.6663 | 0.6985 | 0.6986 | 0.6986 | +0.0323 | +0.0000 |

### 6.2 Fold 0 相对自身初始化：Cosine Similarity

| Stage | E0-R best | E0-R final | SEL-L best | SEL-L final |
|---:|---:|---:|---:|---:|
| 0 | 0.7859 | 0.7808 | 0.6314 | 0.6314 |
| 1 | 0.8374 | 0.8310 | 0.6501 | 0.6501 |
| 2 | 0.8637 | 0.8570 | 0.7024 | 0.7024 |
| 3 | 0.8687 | 0.8606 | 0.8532 | 0.8532 |
| 4 | 0.8519 | 0.8411 | 0.8386 | 0.8386 |
| 5 | 0.8279 | 0.8175 | 0.8178 | 0.8178 |
| 6 | 0.8868 | 0.8828 | 0.8836 | 0.8836 |
| 7 | 0.9636 | 0.9626 | 0.9629 | 0.9629 |

### 6.3 SEL-L 相对中孕 HET 源权重（仅 Stage 0–2 有意义）

SEL-L 的 Stage 0–2 初始化就是中孕源，因此其“相对自身初始化”的 D/Cos 与“最终相对中孕源”的 D/Cos 相同。Stage 3–7 不能用中孕源比较，因为它们从未迁移中孕权重。

| Fold | Stage | D vs 中孕源 | Cos vs 中孕源 | 最终范数 / 源范数 |
|---|---:|---:|---:|---:|
| 0 | 0 | 0.7975 | 0.6314 | 0.8175 |
| 0 | 1 | 0.7609 | 0.6501 | 0.6906 |
| 0 | 2 | 0.7153 | 0.7024 | 0.6314 |
| 1 | 0 | 0.8208 | 0.6114 | 0.8291 |
| 1 | 1 | 0.7443 | 0.6682 | 0.6894 |
| 1 | 2 | 0.7096 | 0.7103 | 0.6202 |

解释：Stage 0–2 的源权重方向保留度为中等偏低；Stage 2 的方向余弦最高，但权重范数收缩最多。Stage 0 的权重范数保留率更高，但方向改变最大。仅凭这些指标不能说“中孕知识被保留/破坏”；它们只说明卷积参数空间发生了显著重定向。

### 6.4 Tensor 级变化分布（Fold 0 best）

下表给出每个 Stage 的 per-tensor 相对漂移中位数、P90，以及 per-tensor cosine 的中位数/最小值。相对漂移排除了初始 L2 小于 `1e-3` 的零初始化 Bias；否则分母接近零会产生无意义的极大值。

| Stage | E0-R rel median / P90 | SEL-L rel median / P90 | E0-R cos median / min | SEL-L cos median / min |
|---:|---:|---:|---:|---:|
| 0 | 0.670 / 0.733 | 0.852 / 1.807 | 0.894 / 0.673 | 0.513 / 0.242 |
| 1 | 0.694 / 0.706 | 0.816 / 1.031 | 0.902 / 0.774 | 0.587 / 0.395 |
| 2 | 0.692 / 0.705 | 0.760 / 0.902 | 0.923 / 0.800 | 0.652 / 0.048 |
| 3 | 0.690 / 0.707 | 0.721 / 0.736 | 0.933 / 0.796 | 0.927 / 0.776 |
| 4 | 0.675 / 0.704 | 0.708 / 0.731 | 0.930 / 0.765 | 0.923 / 0.750 |
| 5 | 0.684 / 0.712 | 0.715 / 0.736 | 0.900 / 0.757 | 0.895 / 0.745 |
| 6 | 0.679 / 0.691 | 0.709 / 0.718 | 0.924 / 0.846 | 0.922 / 0.842 |
| 7 | 0.665 / 0.670 | 0.698 / 0.701 | 0.974 / 0.945 | 0.974 / 0.944 |

E0-R Stage 0–7 每 Stage 有 4 个近零初始化张量被排除；SEL-L Stage 0–2 有 2 个近零张量被排除，Stage 3–7 为 4 个。逐 Tensor 的极大相对值来自零初始化 Bias，不能作为 Stage 级 Drift 解释。

### 6.5 权重类型分解（Stage 0–2，Fold 0 best）

| 模型 / Stage | Conv kernel D / Cos | Norm weight D / Cos | 备注 |
|---|---:|---:|---|
| E0-R S0 | 0.711 / 0.745 | 0.651 / 0.977 | Conv bias 与 norm bias 初始化近零；相对值不可解释 |
| E0-R S1 | 0.702 / 0.796 | 0.674 / 0.986 | 同上 |
| E0-R S2 | 0.692 / 0.829 | 0.683 / 0.987 | 同上 |
| SEL-L S0 | 0.856 / 0.569 | 0.422 / 0.921 | 中孕 Conv bias 近零；norm bias 非零且明显变化 |
| SEL-L S1 | 0.816 / 0.588 | 0.473 / 0.936 | 中孕 norm bias 继续改变 |
| SEL-L S2 | 0.762 / 0.648 | 0.496 / 0.963 | 中孕 norm bias 变化相对 Stage 0–1 较小 |

关键点：**变化最大的不是归一化权重，而是卷积核方向**。SEL-L Stage 0 的卷积核 cosine 仅 0.569，Stage 2 为 0.648；这说明中孕卷积核在早孕训练中被明显重定向，而不只是尺度或归一化统计发生变化。

---

## 7. Fold 1 Stage-wise Weight Drift

### 7.1 Fold 1 相对自身初始化：Relative Drift

| Stage | E0-R best/final | SEL-L best/final | Δ（SEL−E0） |
|---:|---:|---:|---:|
| 0 | 0.7116 | 0.8208 | +0.1092 |
| 1 | 0.7230 | 0.7443 | +0.0213 |
| 2 | 0.7164 | 0.7096 | −0.0068 |
| 3 | 0.7184 | 0.7209 | +0.0025 |
| 4 | 0.7181 | 0.7194 | +0.0013 |
| 5 | 0.7244 | 0.7257 | +0.0013 |
| 6 | 0.7114 | 0.7128 | +0.0014 |
| 7 | 0.6978 | 0.6987 | +0.0009 |

### 7.2 Fold 1 相对自身初始化：Cosine Similarity

| Stage | E0-R best/final | SEL-L best/final |
|---:|---:|---:|
| 0 | 0.8002 | 0.6114 |
| 1 | 0.8186 | 0.6682 |
| 2 | 0.8655 | 0.7103 |
| 3 | 0.8643 | 0.8503 |
| 4 | 0.8430 | 0.8372 |
| 5 | 0.8175 | 0.8112 |
| 6 | 0.8861 | 0.8774 |
| 7 | 0.9691 | 0.9620 |

### 7.3 Fold 1 相对中孕源（SEL-L Stage 0–2）

Fold 1 SEL-L 仍使用 Fold 0 的同一初始化快照；相对中孕源的结果与“相对自身初始化”相同：

| Stage | D vs 中孕源 | Cos vs 中孕源 | 最终范数 / 源范数 |
|---:|---:|---:|---:|
| 0 | 0.8208 | 0.6114 | 0.8291 |
| 1 | 0.7443 | 0.6682 | 0.6894 |
| 2 | 0.7096 | 0.7103 | 0.6202 |

Fold 1 的 per-tensor 分布与 Fold 0 同量级：SEL-L Stage 0–2 的 cosine 中位数约 0.517–0.664，最小值 0.070–0.392；Stage 3–7 的 cosine 中位数约 0.892–0.974，最低值约 0.737–0.943。完整逐 Tensor 列表不进入报告。

---

## 8. Best 与 Final 的差异

### 8.1 网络权重是否真正不同

对 canonical 唯一网络权重计算 148 张量摘要：

| Fold / 模型 | best 与 final 网络权重一致？ | best 对应轮次 | final 对应轮次 |
|---|---:|---:|---:|
| F0 E0-R | **否** | 217 | 300 |
| F0 SEL-L | **是** | 300 | 300 |
| F1 E0-R | **是** | 300 | 300 |
| F1 SEL-L | **是** | 300 | 300 |

F0 E0-R 的 final 比 best 多训练了 83 个 Epoch；其 `D` 在 Stage 0–7 全部上升约 0.024–0.032，Cosine 全部下降。F0 SEL-L、F1 E0-R、F1 SEL-L 的 best/final 文件元数据不同，但网络权重一致；因此“Best vs Final”的 Stage 漂移比较不会为这三组提供额外机制信息。

### 8.2 对 Fold 0 正式比较的含义

Fold 0 的正式评价使用 E0-R best（Epoch 217）与 SEL-L best（Epoch 300）。两组不是同一训练轮次，且 E0-R 的 final 权重漂移比 best 更大。因此：

- Fold 0 的 Card/Full 差异不能解释为“同一训练终点下迁移策略的纯效应”。
- 在 E0-R final 与 SEL-L final 的同轮次比较中，Stage 2–7 的 ΔD 接近 0；迁移诱导的额外漂移主要集中在 Stage 0–1。
- Fold 1 的 best/final 权重相同，且两组都到 Epoch 300，不能用 best/final 差异解释 Fold 1 的 Card 未复现。

---

## 9. 参数与 Buffer 分析

1. Encoder canonical 64 个张量全部是参数；没有 running mean/variance/num_batches_tracked buffer。
2. 所有 Stage 级 D/Cos 均只使用参数；Decoder 参数不混入 Encoder Stage 指标。
3. `decoder.encoder.*` 与 `all_modules.*` 只作为加载别名或实现细节，不参与重复计数。
4. Stage 0–2 中：
   - E0-R 的 conv bias 与 norm bias 多为零初始化；对这些张量计算相对漂移会产生病态极大值，报告只使用绝对变化或排除。
   - SEL-L 的 norm bias 在部分 Stage 非零且方向改变明显；这部分变化不是“running buffer”，而是可训练参数。
5. 因不存在 Encoder running buffer，本轮无法也没有报告“BN running mean/variance 漂移”；不能把这一缺失写成已有 buffer 分析结果。

---

## 10. ID4、ID5 与 Card MAE 结果对照

### 10.1 Fold 0（正式 `checkpoint_best + no-TTA`）

| 指标 | E0-R | SEL-L | SEL-L − E0-R |
|---|---:|---:|---:|
| ID4 Dice | 0.9676 | 0.9681 | +0.0005 |
| ID5 Dice | 0.9586 | 0.9608 | +0.0022 |
| Mean foreground Dice | 0.9320 | 0.9357 | +0.0037 |
| Card MAE | 2.508°（n=124） | 2.428°（n=125） | 配对 n=124：−0.101° [−0.264, +0.055] |
| Full Angle MAE | 3.124°（n=124） | 3.088°（n=125） | 配对 n=124：−0.021° [−0.229, +0.185] |

Fold 0 的 Card 点估计小幅改善，ID4/ID5 同时有小幅正向信号；但 Card 与 Full 的 CI 均跨 0，不能称为稳定改善。

### 10.2 Fold 1（正式 `checkpoint_best + no-TTA`）

| 指标 | E0-R | SEL-L | SEL-L − E0-R |
|---|---:|---:|---:|
| ID4 Dice | 0.9621 | 0.9601 | −0.0020 |
| ID5 Dice | 0.9628 | 0.9597 | −0.0031 |
| Mean foreground Dice | 0.9298 | 0.9289 | −0.0009 |
| Card MAE（共同有效 n=122） | 2.421° | 2.444° | +0.022° [−0.146, +0.191] |
| Full Angle MAE（共同有效 n=122） | 2.945° | 2.887° | −0.058° [−0.281, +0.162] |

Fold 1 的 Card 点估计方向反转，ID4/ID5 Dice 均下降；Full Angle 点估计虽略微下降，但 CI 跨 0，配对中位数反而恶化。两折部分 OOF 的 Card Δ 为 −0.040°（CI 跨 0），Full Δ 为 −0.039°（CI 跨 0），不能包装为稳定临床改善。

### 10.3 漂移与指标的同时出现，不等于因果

- Fold 0 的 Stage 0 Drift 较低（0.7975）但 Stage 1–2 仍有明显漂移；Fold 1 的 Stage 0 Drift 更高（0.8208），Stage 1–2 反而略低。
- Fold 0 Card 为 −0.101°，Fold 1 为 +0.022°；两折的 Stage-wise Drift 差异不足以形成单调解释。
- Stage 3–7 的 final Drift 在两个模型间几乎相同，说明这些高层主要由早孕数据与共享初始化驱动，不能把其变化归因于中孕迁移。
- 只有两个 Fold，且没有逐 Epoch 的 Card/Full 指标；不能从聚合指标反推病例级机制，也不能建立因果链。

---

## 11. 三种迁移机制假设的证据评价

### 假设 A：迁移特征在目标训练中被破坏

**获得弱支持，但不足以解释 Card 不稳定。**

支持证据：

- SEL-L Stage 0–2 最终相对中孕源的 D 为 0.71–0.82，Cosine 为 0.61–0.71；Stage 0 的卷积核 Cosine 仅约 0.55–0.57。
- 最终范数相对中孕源缩小至约 0.62–0.83，说明不仅是轻微尺度变化。
- Stage 0 的 SEL-L Drift 比 E0-R 高约 0.08–0.11；Stage 1 高约 0.02–0.07；Stage 2 在 Fold 0 best 仅高 +0.026，而在 Fold 0 final 与 Fold 1 均略低于 E0-R（−0.003 / −0.007）。

限制：

- 权重空间 Cosine 不能等同于“语义特征被破坏”；没有 CKA/Probe，不能直接说解剖知识被破坏。
- Fold 0 与 Fold 1 的 Stage 0–2 漂移差异没有与 Card 方向形成一致关系。
- 高层 Stage 3–7 的最终适应在 E0-R 与 SEL-L 之间几乎相同，不能把整体测量差异全部归因于低层迁移被破坏。

### 假设 B：迁移特征被保留，但不适合 Card 任务

**不支持“高保留”版本。**

Stage 0–2 的 Cosine 仅约 0.61–0.71，Stage 0 卷积核 Cosine 约 0.55–0.57，且参数范数明显缩小；这更像“显著重定向”，不是“原样保留”。同时，Card 结果本就没有稳定改善，因此不能把失败简单归因于“保留了但不适合”。若要证明 B，需要先证明迁移特征在权重和特征空间都高度保留；当前证据不足。

### 假设 C：迁移层与非迁移层之间存在适应不匹配

**证据有限，不能判定为已支持。**

可能的线索是 Stage 0–1 的额外漂移与 Stage 3–7 的近似同步；但：

- 所有 Stage 都在训练中发生约 0.67–0.82 的相对变化，不存在“低层大漂移、高层几乎不动”的明显断裂。
- Stage 2 在 Fold 0 best 仅略高（+0.026），在 Fold 0 final 与 Fold 1 不高于 E0-R；Stage 3–7 的 ΔD 很小。
- 两个 Fold 的低层漂移差异方向不一致，且 Card 效应很小。

因此可把 C 保留为待检验假设，但不能据此直接支持 Discriminative LR 或 Progressive Unfreezing 的训练投入。

---

## 12. Progressive Unfreezing 适配性

### 12.1 方法在 nnU-Net 3D/2D Residual Encoder 上的可实现形式

对当前 2D PlainConvUNet，“Progressive Unfreezing”应实现为：

1. 先固定 `encoder.stages.0–2`（或仅 Stage 0–1）的 `requires_grad=False`；
2. 让 Decoder、分割头及未迁移 Stage 3–7 正常训练；
3. 在预注册的 Epoch 区间解冻 Stage 0–2，并使用较小的学习率；
4. 记录每阶段梯度范数、参数范数和训练曲线，避免把冻结造成的欠拟合误判为“保护了迁移特征”。

### 12.2 适配性判断

**不建议下一轮立即做。**

- 支持它的证据是 Stage 0–1 确实发生了额外漂移；但“漂移大”不等于“冻结会改善临床终点”。
- Stage 0–2 仅占 Encoder 1.525%；即使完全保护，也不一定补齐缺失的中层/高层 Card 相关表示。
- Wald et al. 的 3D MAE/nnU-Net 微调消融显示冻结 Encoder 通常有害，warm-up 和可微调的较低学习率更有依据；这与“先冻结低层”并不等价，且其预训练/目标是 MRI 分割，不能直接外推到本项目。
- 当前训练在约 150–200 Epoch 已接近平台，在线 ID4/ID5 没有持续改善；没有证据表明需要复杂的解冻调度。

因此：**Progressive Unfreezing 保留为未来假设，不作为下一轮首选。**

---

## 13. Discriminative LR 适配性

### 13.1 可实现形式

在 nnU-Net 优化器中按参数组设置：

- `encoder.stages.0–2`（或 Stage 0–1）：较低 base LR，并保持 warm-up；
- `encoder.stages.3–7`：默认 LR；
- Decoder 与 seg head：默认 LR；
- 记录每组实际步数、梯度范数和最终 Stage D/Cos。

### 13.2 适配性判断

**有条件保留，但不是当前证据支持的立即 GO。**

- Stage 0 的 SEL-L Drift 与 E0-R 差异最大（+0.08–0.11），Stage 1 次之（+0.02–0.07），Stage 2 差异较小且方向不一致（Fold 0 best +0.026，Fold 0 final 与 Fold 1 为 −0.003 / −0.007）；因此如果未来要做，目标应仅限 Stage 0–1，而不是笼统的 Stage 0–2。
- 但两折 Card 变化很小且方向不一致；没有剂量—反应关系，也没有证据表明降低 LR 会改善 Card 而不是只减少漂移。
- 直接提出大量 LR 比例搜索会违反最小实验原则。

本轮不支持“马上进行 Discriminative LR 比例搜索”。若未来在完整 Fold 2–4 评价后重新立项，唯一可考虑的最小形式是：**仅 Stage 0–1 的低 LR + warm-up**，并与同预算 E0-R / SEL-L 严格配对；当前不启动。

---

## 14. Weight Statistics Transfer 适配性

### 14.1 WT、ST、RI 的区别

依据 Matsoukas et al., CVPR 2022（arXiv:2203.01825）的原文定义：

- **WT（Weight Transfer）**：直接加载源模型预训练权重。
- **ST（Statistics Transfer）**：不使用源卷积核的具体空间排列，而是从逐层源权重的正态分布 `N(μ_i, σ_i²)` 采样初始化。
- **RI（Random Initialization）**：目标数据从头随机初始化。
- **WT−ST** 的差值用于估计“实际源权重/特征复用”相对“仅匹配权重统计”的额外贡献；论文还使用 CKA 等方法研究特征复用。

该论文的结论有明确边界：主要实验是 ImageNet 到多个医学分类数据集，且研究数据规模、域距离、模型归纳偏置和特征复用；不能把它直接外推为“我们的中孕卷积核包含可验证的胎儿心脏解剖知识”。ST 能验证的是“源权重统计是否足够”，不能证明“源卷积核的解剖结构被保留”。

### 14.2 对本项目的适配性

**不推荐作为下一轮首选。**

- 当前 SEL-L 的源卷积核方向已经明显改变；在没有稳定 Card 收益的情况下，先做 ST 会把一个不稳定的迁移现象拆成更复杂的初始化对照。
- ST 需要新的初始化和至少一组训练，成本明显高于继续完成现有 Fold 2–4 的统一评价。
- 即使 ST 优于 RI，也只能说明统计初始化有效，不能说明中孕解剖知识有效；若 ST 与 WT 相近，也不能单凭此判定特征复用。
- 若未来要研究“卷积核空间排列是否有价值”，ST 可作为机制对照，但必须与 WT、RI 同预算、同 Fold、同评价协议，并预先规定不能把 ST 结果解释成临床知识迁移。

---

## 15. 下一轮唯一推荐实验

### 最终判定：NO-GO（暂缓新增训练）

现有证据不足以支持立即新增：

- Progressive Unfreezing；
- Discriminative LR 比例搜索；
- Weight Statistics Transfer；
- 新的 Stage 组合。

理由：

1. SEL-L Stage 0–2 确实发生了明显权重重定向，但不是所有 Stage 都出现额外漂移；Stage 0–1 最明显，Stage 2 差异较小且方向不一致。
2. 两个 Fold 的 Card 方向不一致，Drift 的 Fold 间差异与 Card 改善没有稳定对应关系。
3. Stage 3–7 的最终 Drift 在两组间几乎相同，不能把 Card 变化归因于迁移层。
4. 当前只有两个 Fold 的部分 OOF，且 Fold 0 的 best 选择存在 E0-R Epoch 217 vs SEL-L Epoch 300 的混杂。
5. 现有训练已接近平台；新增方法前应先获得完整 Fold 2–4 的统一评价，而不是用两个 Fold 的权重相关性推动新的训练。

因此本轮唯一建议的“下一步”是：

**不启动新实验；等待原计划的 Fold 2–4 完成并按冻结协议统一评价。** 只有完整五折结果和新的、预注册的特征层证据出现后，才允许重新考虑 Stage 0–1 的极小化干预；当前不把该候选升级为 GO。

---

## 16. 数据缺失、限制和不能得出的结论

### 16.1 数据与资源限制

- 只有 Fold 0、Fold 1 的完整 E0-R/SEL-L 训练结果；Fold 2–4 尚未形成可用于本轮的统一评价。
- 没有 CKA 特征提取、Linear Probe、逐 Epoch Card/Full MAE 或逐病例特征统计；这些在本轮被明确禁止。
- 没有 Encoder running buffer，因此不能报告 BN buffer 漂移。
- Fold 0 的 E0-R best 是 Epoch 217，SEL-L best 是 Epoch 300；正式评价不是同轮次比较。
- Fold 1 的 SEL-L 与 E0-R best/final 网络权重均相同，不能从 best/final 差异解释 Fold 1 结果。

### 16.2 不能得出的结论

- 不能把权重 Cosine 较低直接写成“中孕特征已经被破坏”；权重方向变化不是特征语义的充分证据。
- 不能把 Fold 0 的 Card 点估计改善写成迁移机制已经成立。
- 不能把 Fold 1 的 Card 轻微恶化写成中孕迁移无效的最终结论；CI 跨 0，且只有两折。
- 不能从聚合 Dice/Card MAE 反推逐病例的 Stage 响应。
- 不能把 Weight Statistics Transfer 的结果解释为真实解剖知识迁移。
- 不能把当前 NO-GO 写成对 SEL-L 思想的永久否定；它只否定在现有证据和当前训练预算下立即扩大实验。

### 16.3 文献边界

- Yosinski et al., NeurIPS 2014（arXiv:1411.1792）表明层位置、任务距离和 co-adaptation 会影响迁移；其自然图像分类设置不能直接决定本项目哪个 Stage 有效。
- Matsoukas et al., CVPR 2022（arXiv:2203.01825）表明特征复用在多数医学迁移场景中重要，但其主要任务是分类；WT/ST/RI 是机制对照，不是解剖知识证明。
- Wald et al., CVPR 2025（arXiv:2410.23132）在 39k 3D MRI、Residual Encoder U-Net/nnU-Net 上研究 MAE 预训练与微调；其 warm-up、较低峰值 LR、避免冻结 Encoder 的结论有参考价值，但不能直接外推到本项目的中孕监督迁移、2D 超声和低层 Stage 0–2。
- 用户提到的 Zhang et al. 2021 分阶段冻结/解冻研究，本轮未能定位到唯一、可核实的原文记录；因此不在本报告中编造其方法和结论，也不把它作为本轮判断依据。

---

## 17. 证据文件

代码与协议：

- `experiments/SEL_ENC/init_snapshot.py`
- `experiments/SEL_ENC/stage_transfer.py`
- `experiments/SEL_ENC/trainer.py`
- `docs/project/08_EVALUATION_PROTOCOL.md`

历史评价：

- `reports/sel_enc_f0_training_evaluation_v1.md`
- `reports/sel_enc_f1_replication_v1.md`
- `reports/sel_enc_convergence_audit_v1.md`
- `reports/sel_enc_f0_implementation_preparation_v1.md`

本地 checkpoint 路径只用于只读核验；不复制、不移动、不加入 Git。
