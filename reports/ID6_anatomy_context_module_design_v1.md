# ID6-ACM-0：ID6 专项解剖上下文模块设计 v1

**日期：** 2026-12-20
**性质：** 只读架构审计与方案设计。未训练、未推理、未使用 GPU、未修改任何网络代码 / 训练配置 / checkpoint / 历史报告；未执行 Git 操作。
**唯一新增文件：** 本报告。
**设计约束：** 仅 ID6；输入只用图像特征（不用 ID1–ID5 的 logit 或 GT Mask）；不改其他类别预测头；不重复 ID6 Residual Head、ID6 Boundary Loss、强制单连通、后处理删岛。

---

## 1. 现有网络结构摘要

来源：`local/het_psm_merged/early_finetune/.../plans.json`、`experiments/HET_PSM/early_trainer.py`、`experiments/HET_ID6_RESIDUAL/network.py`。

| 项目 | 实际结构 |
|---|---|
| 网络 | `dynamic_network_architectures.architectures.unet.PlainConvUNet`（nnUNetv2 2D） |
| 输入 | 单通道图像，patch 768×768，batch 5 |
| Encoder | 8 个 stage；通道 `[32,64,128,256,512,512,512,512]`；每 stage 2 个 conv；strides `[1,2,2,2,2,2,2,2]`（最深层 1/128 分辨率：768→6×6） |
| Decoder | 7 个 stage（对应倒数第 2–8 层）；每 stage 2 个 conv；最终 decoder 输出通道 **512** |
| 分割头 | 标准 `PlainConvUNet.seg_layers`：每级 1×1 conv `C→7`（0 背景 / 1 胸椎 / 2 左肋 / 3 右肋 / 4 左心 / 5 右心 / 6 胸腔） |
| ID6 logit 位置 | `seg_layers[0]` 的第 6 通道（全分辨率输出） |
| Deep Supervision | 开启；5 个分辨率尺度输出（`enable_deep_supervision=True`） |
| 训练 | 300 epoch，原 nnUNetv2 Adam/polyLR，原数据增强、原 Fold |
| 预训练初始化 | B1 中孕 checkpoint 提供 **Encoder** 权重；Decoder/Seg 随机初始化；Encoder 正常更新（不冻结） |
| 现有 B2 checkpoint | `local/het_psm_merged/early_finetune/results_nnunet/Dataset501_EarlyRetroCardiac/nnUNetTrainer_HETPSMEarly__nnUNetPlans__2d/fold_{0..4}/checkpoint_best.pth` |

**共享特征是否已有全局上下文？** 有——PlainConvUNet 的 8 级 encoder-decoder 已覆盖 1/128 感受野（约 6×6 最深层 + 逐级上采样）。但 **Decoder 末端 512 通道特征在最近几层已被细化到全分辨率，全局语义信息会随上采样稀释**；现有分割头只是逐像素 1×1 conv，缺少一个**显式聚合大范围空间上下文再做 ID6 判别**的环节。

---

## 2. 新模块：ID6 Feature-level Context Module（ID6-ACM）

### 2.1 定义

在 `PlainConvUNet` 的**最终 decoder 输出特征**上挂一个轻量上下文分支，仅修正 ID6 logit：

```text
f   ∈ R^{512 × H × W}          # decoder.stages[-1] 的输出，已有特征
z   = ReLU( Conv1x1(512→32)(f) )
z   = ReLU( DWConv3x3(dilation=2, groups=32)(z) )   # 局部中程上下文
z   = ReLU( DWConv3x3(dilation=4, groups=32)(z) )   # 更大范围上下文
a   = Sigmoid( Conv1x1(32→1)(z) )                   # 空间注意力/上下文置信图 (H,W)
g   = Conv1x1(32→1)(z)                              # 候选 ID6 证据
Δ6  = a ⊙ g                                         # ID6 专项上下文调制
logit6' = logit6 + Δ6                               # 只改第 6 通道
logit0..5 不变
```

- `Δ6` 的最后一层（`g` 与 `a` 的输入）**零初始化**，使初始化时 `logit6' ≡ logit6`，网络输出与冻结基线逐元素一致。
- 输入**只有图像特征 f**；不使用 ID1–ID5 的 logit 或 Mask，不使用 GT Mask，不引入固定解剖坐标。
- 作用于**除最粗尺度外的全分辨率输出**；Deep Supervision 下只对最高分辨率输出加 `Δ6`，其余尺度保持原样（与 Residual Head 的接入方式一致）。

### 2.2 为什么能抑制远端 ID6 假阳性

ID6 远端假阳性的特征是：**局部像素外观像胸腔（纹理/回声），但空间上与真实胸腔大面积分离**。仅靠逐像素 1×1 分割头无法判断"这个证据是否属于同一连续区域"。

- 现有的 `f` 已含多尺度 encoder 上下文，但 decoder 末端把它细化成逐像素局部证据。
- 模块中的**空洞深度卷积（dilation 2, 4，3×3 有效感受野分别 5×5、9×9，叠加后约 13×13 于全分辨率；对应 encoder 深层约 1/8–1/4 视野）** 会汇聚**更大范围的证据**，让 `g` 只有在"一大片区域持续支持 ID6"时才高，而孤立的远端小岛即使局部像胸腔，其邻域上下文为背景 → 被 `a` 门控抑制。
- 空间注意力 `a` 让模块可以**学习"ID6 只应出现在大范围一致区域内"**；孤立小岛的 `a` 自然趋近 0，从而 `Δ6` 极小，抑制假阳性。同时真实胸腔内部 `a≈1`、`g>0`，补齐被弱化的边界（保留 Recall）。

### 2.3 为什么不只是重复 ID6 Residual Head

| 维度 | Phase 7.5 ID6 Residual Head（已 NO-GO） | ID6-ACM（本设计） |
|---|---|---|
| 结构 | `1×1(512→8) → 3×3 → 1×1(8→1)`，**普通 3×3** | `1×1(512→32) → 空洞 3×3(d=2) → 空洞 3×3(d=4) → 注意力门控 + 证据` |
| 感受野（全分辨率等效） | 仅约 3×3（局部） | 约 13×13（含 d=2/4 的远程上下文） |
| 机制 | 局部 logit 微调 | **上下文一致性门控**：区分"连片胸腔"与"远端孤立岛" |
| 训练方式 | **主干全冻结**，只训 857 参数 | 建议**主干解冻微调**（或原 B2 从 checkpoint 初始化、全网络正常训练） |
| 为何失败 | 冻结主干 + 极小局部残差无法表达"全局上下文"；统一 TTA 后效应近零 | 显式引入大范围上下文；且主干可协同适应 |

> 关键区别：Residual Head 的失败报告明确建议"若继续应转向**联合类别上下文**而非单通道修正"（`phase_7_5_1_tta_consistent_evaluation_v1.md` §167）。ID6-ACM 虽然**不输入其他类别预测**，但它在特征层（而非 logit 层）用**大感受野上下文**做门控，属于该建议的"上下文"方向，而非重复旧 Residual Head。

### 2.4 放置层与参数量/计算量

- **放置层**：`decoder.stages[-1]` 输出（512 通道，全分辨率 H×W）之后、`seg_layers[0]` 之前。理由：(a) 全分辨率保留边界信息；(b) 该特征已是 encoder-decoder 最高语义层，通道 512 足以承载上下文；(c) 与 Residual Head 的接入点一致，便于用相同 B2 checkpoint 初始化并对比。
- **参数量**（按 512→32，dilation 深度卷积）：
  - 1×1(512→32): 16,416；DW3×3(d=2): 32×9=288；DW3×3(d=4): 288；attention 1×1(32→1): 33；evidence 1×1(32→1): 33；总 **≈17.1k 参数**（隐藏层取 64 时 ≈34.2k）。仅为 **原网络数千万参数的 <0.1%**。
  - 对比 Residual Head 的 857 参数，本模块约 20 倍但仍在极小量级。
- **计算量**：整幅 768×768 上 3 个 1×1/DW 卷积，约 `16,416×589k + 2×288×589k + 2×33×589k ≈ 1.0×10^10` MACs；相对于 PlainConvUNet 主干的 ~10^11–10^12 MACs，增量 **<2%**（DW 卷积极轻）。**仅最高分辨率输出加 Δ6**，不增加其他尺度。
- **初始化**：可直接从现有 B2 Fold 0 `checkpoint_best.pth` 加载主干所有权重（`load_state_dict(strict=False)`，与 Residual Head 的 `load_b2_into_network` 完全同一路径），新模块最后输出层零初始化保证初始等价。

---

## 3. 最小训练实验方案

| 项目 | 设计 |
|---|---|
| Baseline | 原始 HET-Merged（B2）Fold 0 |
| New | HET-Merged + ID6-ACM |
| 数据/Fold | 同一 Fold 0（125 验证），同数据划分、Seed、增强、采样 |
| 初始化 | 两者都从 B2 Fold 0 `checkpoint_best.pth` 加载主干；New 的新模块零初始化 |
| 可训练参数 | **建议解冻全网络正常训练**（不冻结 Encoder/Decoder）；仅新增 ACM 参数额外 |
| Loss | **保持原 nnUNet Loss 不变**（不加 ID6 专项 Loss、不加辅助 Loss） |
| 训练预算 | 单折 Fold 0；先做短程 smoke 验证（少量 epoch）确认梯度与无 NaN，再决定全 300 epoch（若采用"从 B2 继续微调"，可用较小 LR，需另行锁定） |
| 对照公平性 | Baseline 与 New 使用**同一预测管线、同一 TTA（镜像）设置**；不得用旧 TTA 不一致的历史数字 |
| 评价 | 冻结几何：Reference B0（主）、Reference M3（补充）；Internal / Multicenter / Prospective 分开；配对 Bootstrap 10,000 次、seed=42 |

### 评价指标（按要求）

**ID6 分割（主要终点）**
1. **GT 背景中的 ID6 假阳性面积**（Interior FP：Pred=6 ∧ GT=0）——**第一主终点**。
2. **远端假阳性面积**（距 GT 最大 ID6 连通域 > 预设阈值，例如 >50 px 的 Pred ID6 像素面积）——**第二主终点**。
3. **ID6 多连通分量发生率**（Pred ID6 ≥2 分量）。
4. ID6 Precision（主）、Recall（保护性，不得大幅下降）、Dice（参考，不作唯一判据）。
5. 其他类别 ID1–ID5 Dice（负迁移检查）。

**下游测量（次要终点）**
6. Reference B0 MAE（Internal / Multicenter / Prospective 分开；主）。
7. Reference M3 MAE（补充；M3 在本设计中不作机制输入）。

### 成功标准（预注册）

- **优先区间**：ID6-ACM 相对 baseline 在**同一 Fold/队列**上：
  - GT 背景 ID6 假阳性面积显著下降（配对 CI 排除 0），且
  - 远端假阳性面积显著下降，
  - 同时 ID6 Recall 下降不超过预设容忍度（如 <1 个百分点）且 ID1–ID5 Dice 无显著恶化。
- **可接受但非充分**：仅 Precision 或多分量率改善、远端 FP 未降 → 记录但不宣布成功。
- **明确 NO-GO**：ID6 Recall 明显下降（如 >2 个百分点）或 ID1–ID5 Dice 显著恶化；或远端 FP 面积无变化。**不以 Dice 单一指标作为成功依据。**

---

## 4. 为什么该设计可能改善 Reference（但不承诺）

- 本轮 `ID6_topology_component_audit_v1.md` 已确认：Multicenter 的 R4 恶化主要来自**远端背景假阳性岛**（189 个额外 ID6 分量中 86% 在 GT 背景），且 ID6 多分量率 Multicenter 9.5% vs 其他 0.5–1.9%。
- 若 ID6-ACM 能压制这些远端岛，则 (a) ID6 最大分量更可能就是真胸腔；(b) B0 的 ID6 质心不再被假阳性拉偏；(c) Reference B0 MAE 应随之改善——这是模块的**可检验机制假设**，不是已证明的结论。
- 若只改善 ID6 Dice 而远端 FP 面积不变，则**不构成**对 Reference 的机制支持，应如实判为无效。

---

## 5. 风险与边界

1. **空洞卷积对填补远端岛的能力依赖数据中"真胸腔 vs 假阳性岛"在大范围上下文上可分**；如果部分假阳性岛面积很大（>10^4 px，本轮见过 130985 px），d=4 的有效视野（约 13×13 于全分辨率）可能不足以覆盖其整体，需在真实数据上验证感受野是否够；这是本设计的首要不确定点。
2. **解冻全网络 vs 只训新模块**：Residual Head 的失败部分源自冻结主干。本方案推荐解冻，但需与 baseline 严格同训练预算/初始化对照，否则无法区分收益来自 ACM 还是来自继续训练本身。**最小可行对照必须同时包含"仅继续训练 baseline"这一控制臂**（若资源允许）。
3. 不引入 ID1–ID5 条件输入是硬约束；若最终证明纯图像特征的上下文不足，那将是对"仅 ID6 专项模块"路线的否定，而不是回到类别条件输入。
4. 本轮不训练、不推理、不修改代码；以上为设计文档，待人工批准后才进入实现。

---

**边界声明：** 本报告仅做架构审计与方案设计；未训练、未推理、未用 GPU；未修改网络代码、训练配置、GT、checkpoint 或历史报告；未做质量门控/动态权重/自动回退；未执行 Git 操作。
