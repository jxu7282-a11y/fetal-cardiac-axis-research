# ID6-ACM-0.1：实现前技术核验

**日期：** 2026-12-20
**性质：** 只读技术核验（CPU、合成输入；未训练、未数据集推理、未使用 GPU、未修改任何代码/配置/checkpoint/GT/Manifest/Fold、未执行 Git 操作）。
**唯一新增文件：** 本报告。临时脚本置于 `/tmp`，已删除。
**核验对象：** `reports/ID6_anatomy_context_module_design_v1.md` 设计的 ID6-ACM 模块，接入现有 HET-Merged B2（`PlainConvUNet`，`Dataset501_EarlyRetroCardiac`，Fold 0）。
**证据来源：** `plans.json`、`dataset.json`、`fold_0/checkpoint_best.pth`、`experiments/HET_ID6_RESIDUAL/network.py`、`experiments/HET_ID6_RESIDUAL/trainer.py`、`experiments/HET_PSM/early_trainer.py`，以及 `dynamic_network_architectures` 中 `PlainConvUNet`/`UNetDecoder` 的实际实现。

---

## 0. 先说结论

**判定：CONDITIONAL GO。**

设计中的模块结构（1×1 → DW3×3 d=2 → DW3×3 d=4 → Sigmoid 门控 × 逐点证据，仅修正全分辨率 ID6 logit）**可以安全接入**，零初始化可保证与 B2 输出**逐元素完全一致**，梯度可正常传递。但设计报告中有 4 处与实际网络不符的事实错误，必须在实现前按本报告修正（均为接入层/维度/统计口径修正，不改变设计思想）：

| 设计报告原文 | 实测事实 | 修正 |
|---|---|---|
| 输入为**单通道**图像 | 实际为 **3 通道**（R/G/B；`dataset.json` channel_names 0/1/2；checkpoint 首层权重 `(32,3,3,3)`） | 测试/训练输入按 3 通道 |
| `decoder.stages[-1]` 输出 **512 通道** | 实际为 **32 通道**（decoder 各 stage 通道 `[512,512,512,256,128,64,32]`；768 输入下 shape `(B,32,768,768)`） | ACM 为 `Conv1x1(32→32)` |
| ID6 logit 在 `seg_layers[0]` | DS 开启时 `forward` 返回 **7 个输出并倒序**；全分辨率主输出在 `out[0]`，其 ID6 通道来自 **`seg_layers[6]`**（`32→7`） | 只对 `out[0][:, 6:7]` 加 `Δ6` |
| Deep Supervision 为 5 个尺度 | 实际为 **7 个尺度**：768/384/192/96/48/24/12 | 仅最高分辨率 `out[0]` 注入 `Δ6`，其余 6 个尺度保持不变 |
| ACM 约 **17,122 参数** | 按实际 32ch 输入：**1,762 参数**（hidden=64 时 3,522） | 更正参数与 MACs |

**一个需要如实记录的科学性限制（不构成 NO-GO）：** ACM 新增的感受野仅约 13×13 全分辨率像素（等价原始图像 13×13 px），显著小于 Multicenter 已观测到的 130,985 px 远端假阳性岛（等效直径 ~408 px）。ACM 真正依赖的不是"看到整座岛"，而是 `decoder.stages[-1]` 特征本身已经汇总的图像上下文（encoder 最深层 RF 767 px、decoder 末端理论 RF 1275 px，均覆盖整幅 768 输入）。因此 ACM 的机制应准确表述为"**用已含全局上下文的特征做局部一致性门控/细化**"，而非"靠扩大感受野覆盖远端岛"。这一假设是否成立，需要在前瞻训练实验中检验，而不是由本核验证明。

---

## 1. 核验 A：实际感受野

### 1.1 接入位置的实际尺寸与下采样倍数

以 patch `768×768`、3 通道输入为例，实测各 decoder stage 输出（含 hook 验证）：

| decoder stage | 输出通道 | 输出空间尺寸 | 相对输入下采样 |
|---|---:|---:|---:|
| stages[0]（最粗） | 512 | 12×12 | 1/64 |
| stages[1] | 512 | 24×24 | 1/32 |
| stages[2] | 512 | 48×48 | 1/16 |
| stages[3] | 256 | 96×96 | 1/8 |
| stages[4] | 128 | 192×192 | 1/4 |
| stages[5] | 64 | 384×384 | 1/2 |
| **stages[6] = stages[-1]** | **32** | **768×768** | **1（全分辨率）** |

> 注：decoder 有 7 个 stage（`n_stages=8` 的 encoder 去掉 bottleneck），因此 `decoder.stages[-1]` 对应 encoder stage 0 的全分辨率输出，通道为 32，**不是** 512。

### 1.2 Encoder / Decoder 的理论感受野（单位：原始图像像素；diameter）

网络全部卷积为 3×3、padding=1、dilation=1；上采样为 `ConvTranspose2d(k=2, s=2, p=0)`；每 stage 2 个 conv。按标准公式 `RF ← RF + (k−1)·jump`、`jump ← jump·stride` 逐层计算（转置卷积 k=2,s=2 无重叠，生长贡献为 0、jump 减半）：

| 位置 | 理论 RF（px） | jump（px） | 分辨率 |
|---|---:|---:|---:|
| encoder stage 0 | 5 | 1 | 768 |
| encoder stage 1 | 11 | 2 | 384 |
| encoder stage 2 | 23 | 4 | 192 |
| encoder stage 3 | 47 | 8 | 96 |
| encoder stage 4 | 95 | 16 | 48 |
| encoder stage 5 | 191 | 32 | 24 |
| encoder stage 6 | 383 | 64 | 12 |
| encoder stage 7（bottleneck） | 767 | 128 | 6 |
| decoder.stages[0] | 1023 | 64 | 12 |
| decoder.stages[1] | 1151 | 32 | 24 |
| decoder.stages[2] | 1215 | 16 | 48 |
| decoder.stages[3] | 1247 | 8 | 96 |
| decoder.stages[4] | 1263 | 4 | 192 |
| decoder.stages[5] | 1271 | 2 | 384 |
| **decoder.stages[-1] 输出** | **1275** | **1** | **768** |

其他三层 skip connection 分别带来 RF 383（stage 6）、191（stage 5）、95（stage 4）等路径贡献，但均小于主路径的 1023–1275 px。**结论：`decoder.stages[-1]` 单个位置的理论感受野（1275 px）已大于整幅 768×768 输入，覆盖全图。** 这是 PlainConvUNet 深层语义本来就具备的全局上下文。把理论 RF 等同于"模型真正利用了全图信息"仍不成立（有效 RF 受数据、训练、权重影响），但至少从架构上，ACM 的输入特征**已经包含**覆盖全图的上下文通道。

### 1.3 ACM 新增的感受野

ACM 串行：`DWConv3×3(d=2)` 有效核 5×5（对全分辨率特征，jump=1），随后 `DWConv3×3(d=4)` 有效核 9×9。按标准 RF 公式：

- 输入 `f` 的一个位置先经 1×1（不变）；
- d=2 层：`+ (5−1)×1 = +4` → 5；
- d=4 层：`+ (9−1)×1 = +8` → 13。

**ACM 新增 13×13 个全分辨率特征位置，等价原始图像约 13×13 px（面积 169 px）。** 若叠加到 decoder 末端的理论 RF，则总理论 RF 为 1275 + 12 = **1287 px**。与设计报告的"约 13×13"一致。

**Multicenter 130,985 px 假阳性岛对照：** 该岛等效圆直径约 **408 px**（`2·sqrt(130985/π)`）。ACM 的 13×13 新增窗口（169 px）仅占该岛面积的 ~0.13%，**单靠 ACM 的空洞卷积不可能"看全"整座岛**。但 ACM 的 `f` 来自 RF=1275 px 的深层特征；如果该特征已经在岛内表现为与真胸腔不同的全局语义（例如远隔的、与心脏/胸椎缺乏对应关系的区域），ACM 可以在局部 13×13 范围内对已有的全局语义做门控/校正。**这是需要实验验证的机制假设，而非由感受野计算即可保证的结论。**

### 1.4 理论 / 新增 / 有效感受野的区分

| 概念 | 数值/含义 | 对 ACM 的意义 |
|---|---|---|
| 理论 RF（主干末端） | 1275 px（>768 全图） | 主干每点理论可达全图；这是 ACM 能"有条件看全图"的基础 |
| ACM 新增 RF | +12 px（总覆盖 13×13 = 169 px） | 只能做局部一致性/门控，不能单靠它覆盖大岛 |
| 实际有效 RF | 未在本轮测量（需数据驱动）；预计显著小于理论 RF | 远端假阳性是否可分，取决于有效 RF 是否学到区分特征，而非理论 RF 大不大 |

**对研究假设的判断：** 现有特征在理论上具有足够大的空间范围（1275 px），因此 ACM 不会因为"架构上看不到全图"而必然失败；但 ACM 新增的局部 13×13 窗口远小于大岛，所以**不要预期 ACM 靠增大感受野来解决远离真胸腔的整片假阳性岛**。它能做的是：在已聚合全局语义的全分辨率特征上，学习"局部证据与周围上下文是否一致"的门控，从而对边界附近/孤立小区域的误报进行抑制或纠正。若希望在特征层显式注入更大范围上下文，应保持原设计（不随意加大 dilation/堆叠），先通过 Fold 0 对照实验检验该机制是否有效。

---

## 2. 核验 B：网络接入与零初始化

### 2.1 实际网络接入点（按代码修正）

- `PlainConvUNet.forward`：`skips = encoder(x)` → `decoder(skips)`。
- `UNetDecoder.forward`：按 s=0..6 处理 7 个 stage；当 `deep_supervision=True` 时每个 stage 都写入 `seg_outputs`，最后 **`seg_outputs[::-1]` 倒序返回**。因此：
  - `out[0]`：全分辨率 `(B,7,768,768)`，对应 `decoder.stages[6]` 的 32ch 特征经 `seg_layers[6]`（`32→7`）；
  - `out[1]`…`out[6]`：384、192、96、48、24、12 分辨率；
  - `out[0][:, 6:7]` 就是 ID6 的全分辨率 logit。
- `decoder.stages[-1]` 输出通道为 32，**不是** 512；`seg_layers[0]` 对应最粗的 12×12 尺度，**不是**最终主输出。

**推荐接入（与设计一致，仅改维度/索引）：**

```text
f  = decoder.stages[-1] 输出 ∈ R^{B×32×H×W}（全分辨率）
Δ6 = ACM(f) ∈ R^{B×1×H×W}
out[0][:, 6:7] ← out[0][:, 6:7] + Δ6
其余类别与其余 6 个 DS 尺度逐元素不变
```

与旧 `PlainConvUNetID6Residual` 的接入方式在位置上一致（均在 `decoder.stages[-1]` 取特征、只改 `out[0]` 的第 6 通道），但 ACM 用 d=2/d=4 空洞深度卷积 + sigmoid 门控，且参数量为 1,762（旧 Residual Head 为 857），主干建议解冻并与 B2-Finetune 对照（见 §6）。

### 2.2 零初始化等价性实测（CPU、eval、256×256 合成输入）

实现约定：
- `ev`（最终证据 1×1）权重与偏置**置零**（设计要求的"输出投影零初始化"）；
- `att`（门控 1×1）保留默认初始化（PyTorch Kaiming uniform），也可同样置零——两者都保证初始 `Δ6 ≡ 0`；
- 其余 `pw/dw2/dw4` 默认初始化。

在真实 `PlainConvUNet`（`input_channels=3, num_classes=7`）上加载 B2 Fold 0 `checkpoint_best.pth`（396 个 tensor，`strict` 校验 0 missing / 0 unexpected），仅在 `decoder.stages[-1]` 后挂 ACM，比较原始模型与 ACM 模型对同一 `(1,3,256,256)` 随机输入的全部 7 个 DS 输出：

| 比较项 | 最大绝对误差 |
|---|---:|
| 全部 7 个输出、全部 7 类 | **0.0** |
| 各尺度 classes 0–5（全部尺度） | **0.0** |
| DS scales 1–6（全部类别） | **0.0** |
| scale 0 的 class 6（ID6 全分辨率） | **0.0** |
| ACM 初始 `Δ6` 最大绝对值 | **0.0** |

**结论：零初始化下，加入 ACM 后的模型输出与原始 B2 模型在 CPU eval 下逐元素完全一致（bit-exact，max abs diff = 0.0）。** 可直接复用 B2 Fold 0 checkpoint 作为三组对照的同一初始化起点。

### 2.3 加载路径说明

- 新网络加载 B2 时：过滤 `acm.*` 键后，主干键全部严格一致（0 missing 非 ACM 键、0 unexpected 键）；新 ACM 参数为 `acm.*`（10 个 tensor）。
- `experiments/HET_ID6_RESIDUAL/trainer.py::load_b2_into_network` 的校验逻辑（仅允许 `residual_head.*` 缺失）可直接改为允许 `acm.*` 缺失，其余主干 tensor 逐项 `torch.equal` 校验保持不变。

---

## 3. 核验 C：梯度传播（CPU 合成特征）

### 3.1 独立 ACM 模块（输入 `(1,32,32,32)` 随机特征，MSE+mean loss）

**第 0 次 backward（ev 零初始化）：**

| 参数 | grad 是否为 None | max abs | 是否非零 |
|---|---|---:|---|
| `ev.weight` | False | 2.323e-02 | **True** |
| `ev.bias` | False | 4.991e-02 | **True** |
| `pw/dw2/dw4/att` | False | 0.0 | False（符合预期，因 ev=0 切断了前级梯度） |
| 输入 `f.grad` | False | 0.0 | False（同上，预期） |

**一次 optimizer step（Adam, lr=1e-3）后第 1 次 backward：**

| 参数 | grad None? | max abs | 非零 | 有限 |
|---|---|---|---:|---|
| `pw.weight/bias` | False | 2.34e-06 / 7.48e-06 | **True** | True |
| `dw2.weight/bias` | False | 9.92e-06 / 3.52e-05 | **True** | True |
| `dw4.weight/bias` | False | 1.77e-05 / 6.11e-05 | **True** | True |
| `att.weight/bias` | False | 4.25e-05 / 9.14e-05 | **True** | True |
| `ev.weight/bias` | False | 2.20e-02 / 4.80e-02 | **True** | True |
| 输入 `f2.grad` | False | 1.89e-08 | **True** | True |

**结论：** 零初始化导致第 0 次 backward 时前级（pw/dw/att）梯度为 0，这是输出投影零初始化的预期现象；更新一次 `ev` 后，前级所有分支均恢复有限且非零梯度，无 NaN、无梯度阻断。

### 3.2 端到端网络（合成 `(2,3,256,256)` 输入，Deep Supervision 7 尺度交叉熵）

- 第 0 次 backward：`ev.weight` grad max = 0.0652、`ev.bias` = 0.1294；`pw/dw4/att` 为 0（符合零初始化预期）；encoder 全部梯度有限。
- 一次 SGD step 后再次 backward：`acm.pw.weight` grad max = 3.78e-07（非零）；`ev.weight` grad max = 0.2738；encoder 梯度全部有限。

**结论：梯度可正常回传至新增模块与主干，未发现 NaN/梯度阻断。**

---

## 4. 参数量与计算量（实测）

### 4.1 参数量

| 组件 | 形状 | 参数量 |
|---|---|---:|
| `pw` 1×1 32→32 | 32×32×1×1 + 32 | 1,056 |
| `dw2` 3×3 d=2 groups=32 | 32×1×3×3 + 32 | 320 |
| `dw4` 3×3 d=4 groups=32 | 32×1×3×3 + 32 | 320 |
| `att` 1×1 32→1 | 32 + 1 | 33 |
| `ev` 1×1 32→1 | 32 + 1 | 33 |
| **合计** | | **1,762** |

- 若 hidden=64：3,522 参数。
- 原始网络总参数：**46,335,249（46.34 M）**（B2，7 类）。
- ACM 占比：1,762 / 46,335,249 = **0.0038%**（约 0.004%）。
- 对比旧 Residual Head（857 参数）：ACM 约 2.06 倍，仍为极小量级。
- 设计报告中的 17,122 参数是基于"512 通道输入"的错误估算，应按本报告更正为 1,762。

### 4.2 MACs

- 原网络（768×768 单张、Deep Supervision 开启、3 通道）：前向钩子实测 **134.644 G MACs**（conv 129.020 G + transconv 5.625 G；注：thop 的返回值 1032.37 G 系其内部对共享子模块重复统计导致的 2.67 倍重复计数，已用前向钩子核算为准）。
- ACM（768×768，32ch，B=1）：1×1 32→32 = 622.85 M + 2×DW3×3 = 339.74 M + att/ev 1×1 = 37.75 M ≈ **1,000.34 M MACs（1.000 G）**（按仅乘加、不含 bias 的标准口径；粗算 0.981 G 不含部分细节）。
- 增量比例：1.000 / 134.644 = **0.74%**（<1%）。若按 thop 的 1032 G 口径对比则为 0.097%。两种口径都说明增量极小。
- 存储/计算代价可忽略；相对旧 Residual Head（3×3 普通卷积、更小通道）略大，但仍不影响训练成本。

---

## 5. 对三个核心问题的直接回答

1. **现有特征是否有足够的全局空间感受野？**
   - 架构上**是**：`decoder.stages[-1]` 的理论 RF 为 1275 px，已覆盖 768×768 全图；encoder 最深层 RF 为 767 px、6×6 特征图。ACM 新增 RF 仅 13×13 px（169 px），远小于 130,985 px（等效直径 ~408 px）的远端假阳性岛。
   - 因此 ACM 的合理定位是"在已含全局上下文的特征上做局部一致性门控"，而不是依靠自身 RF 覆盖整岛；**不能把理论 RF 直接等同于有效 RF**，远端岛是否可分需训练实验验证。现有特征**在理论容量上**具备机会，但不对实验成败作保证。

2. **零初始化能否保证与原 B2 输出完全一致？**
   - **能。** 在 CPU eval、真实 B2 checkpoint、合成输入下，原始模型与加入 ACM 的模型在全部 7 个 DS 输出、全部 7 个类别上最大绝对误差 = **0.0**（逐元素完全一致）；ACM 初始 `Δ6` 严格为 0。
   - 需按实测修正接入点：ACM 输入为 **32 通道**（`decoder.stages[-1]`），输出加到 **`out[0][:, 6:7]`**（`seg_layers[6]` 生成的全分辨率输出），其余 6 个 DS 尺度和 classes 0–5 保持不变。

3. **模块是否能够正常获得梯度并参与训练？**
   - **能。** 第 0 次 backward 时只有 `ev` 获得梯度（预期），一次 optimizer step 后前级 `pw/dw2/dw4/att` 以及输入特征均获得有限、非零梯度；端到端网络（7 尺度 DS loss）中新增参数与 encoder 梯度均有限、无 NaN。

---

## 6. 最终判定与下一阶段

**GO / CONDITIONAL GO / NO-GO：CONDITIONAL GO。**

- **条件：** 实现时必须按本报告 §2 修正接入维度与索引（3 通道输入、`decoder.stages[-1]` 32ch 特征、`out[0][:, 6:7]` 注入、仅最高分辨率输出加 `Δ6`），并按 §4 更正参数量（1,762）与计算量（约 0.74% MACs）。这些是维度/口径修正，不改变设计思想，也不影响模块可行性。
- **必须保留的限制判断：** ACM 新增 RF 仅 13×13 px，不能单独覆盖 130,985 px 量级的远端假阳性岛；其机制只能依赖主干已汇聚的全局上下文进行局部门控。若 Fold 0 结果显示远端假阳性岛未减少，不应通过盲目增大 dilation/堆叠来"补感受野"，而应回到特征层上下文表达或联合类别上下文的方向评估。
- **若获批准，下一阶段三组对照（本轮不启动）：**
  1. **Original B2**：原始 checkpoint，不继续训练（仅作推理基线）；
  2. **B2-Finetune**：相同 checkpoint，相同 Fold 0/Seed/训练数据/增强/Loss，继续训练；
  3. **B2 + ACM**：相同 checkpoint，在 `decoder.stages[-1]` 后加 ACM（1,762 参数，输出层 zero-init），其余训练协议与 B2-Finetune 完全一致。
  - 三组必须使用相同 768×768 输入、3 通道、7 类 Deep Supervision loss 和相同 TTA 评价口径；重点终点为 ID6 远端假阳性面积、ID6 Precision、ID6 多分量发生率及 Reference B0 MAE，同时核查 ID1–ID5 Dice 是否出现负迁移。
