# REF-CARE V1：组件感知 ID6 修复工程实现、训练数据准备与 Fold 3 留出验证预检

| 项目 | 内容 |
|---|---|
| 日期 | 2026-12-28 |
| 范围 | REF-CARE 工程实现、标签/数据/OOF 审计、合成困难负样本预检、M1 对照复现、CPU 单元测试 |
| 训练 | **未执行** |
| 真实病例模型推理 | **未执行**（仅对现有 OOF Mask 做非模型安全接口检查） |
| GPU | **未使用；实际使用 0 张** |
| 评价协议 | `docs/project/08_EVALUATION_PROTOCOL.md`（未修改） |
| 结论 | **NO-GO（当前训练数据构造不满足 Fold 3 正式训练前提）** |

## A. GitHub 核验与历史实验去重

### A.1 仓库与远端状态

| 项目 | 结果 |
|---|---|
| 当前分支 | `main` |
| 本地 HEAD | `f0119db`（`docs(ref): design component-aware ID6 learning experiment`） |
| 本地记录的 `origin/main` | `f0119db`（与本地 HEAD 相同） |
| `git fetch origin` | **失败**：`GnuTLS recv error (-110): The TLS connection was non-properly terminated.` |
| 远端新鲜核验 | **未完成**；不能声称已核验 GitHub 最新提交 |
| 其他任务未提交文件 | `docs/project/03_EXPERIMENT_LOG.md`、`docs/project/README_项目文档索引.md`、`reports/experiment_archive_index_v1.md`、`docs/project/08_EVALUATION_PROTOCOL.md`、`experiments/SEL_ENC/` 及若干 SEL-ENC/REF 报告等；本轮均未触碰、未暂存 |

由于 `fetch` 失败，本轮所有结论均以当前仓库真实代码和本地文件为依据，不把本地记录的 `origin/main` 当作远端最新状态。

### A.2 已核验的历史依据与去重

已按需核验：

- `reports/ref_component_aware_learning_design_v1.md`
- `reports/ref_research_v2_historical_audit_and_roadmap_v1.md`
- `reports/ref_p0_feature_transfer_audit_v1.md`
- `reports/current_candidate_vs_baseline_doctor_stratified_evaluation_v1.md`
- `docs/project/08_EVALUATION_PROTOCOL.md`
- `reports/experiment_archive_index_v1.md`
- `docs/project/06_LABEL_SEMANTICS.md`
- `docs/original_specs/CARDIAC_AXIS_DATA_READING_SPEC_v1.md`
- `docs/original_specs/CARDIAC_AXIS_METHOD_HISTORY.md`
- `docs/original_specs/cardiac_axis_data_contract_v1.yaml`
- 历史 M1 实际代码 `scripts/50_cardiac_anchor_component_selection.py`

本轮没有重复历史已失败的普通 Side Head、全图 Residual、像素级 Hard Negative、Proto、AWCL、跨孕周特征迁移或重训分割网络路线。REF-CARE 仍限定为：冻结 HET-Merged，预测后只对 ID6 连通域做组件级保留/删除决策，不改 ID1–ID5，不改 Card 轴。

## B. REF-CARE 标签语义及数据划分审计

### B.1 标签语义

核验入口：`docs/project/06_LABEL_SEMANTICS.md`、`scripts/mid_label_id_codec.py`、`experiments/REF_CARE/preflight.py::audit_label_semantics`。

| 数据集/编码 | 结论 |
|---|---|
| 早孕期 Dataset501 | 标签集合 `{0,1,2,3,4,5,6}`；ID1 = 胸椎；ID6 = 胸腔 |
| 中孕原始 Dataset503 | 原始 ID6 与原始 ID8 合并为正式胸腔；ID9 = 室间隔 |
| 中孕正式 Dataset504 | 仅执行 `8 → 6`；正式标签集合 `{0,1,2,3,4,5,6,7,9}` |
| 中孕 nnU-Net 内部 Dataset506/507 | 内部 ID6 = 胸腔；内部 ID8 = 正式 ID9 = 室间隔，**不是胸腔** |
| 映射版本 | `merged_thorax_8to6__septum_formal9_internal8__v1` |

全量 621 例 Retrospective 早孕 GT 的标签审计未发现早孕集合之外的 ID，未发现内部中孕 ID8 混入。

### B.2 数据集边界

| 队列 | 数量 | 本轮用途 |
|---|---:|---|
| Retrospective | 621 | 仅此队列可进入训练候选、内部模型选择与合成负样本构造 |
| Multicenter | 442 | 外部测试；禁止训练、合成负样本、阈值/模型/超参数选择 |
| Prospective | 411 | 外部测试；禁止训练、合成负样本、阈值/模型/超参数选择 |
| External Combined | 853 | 外部测试；本轮仅核对已有预测文件名，不读取外部 GT 调参 |

## C. Fold 0、1、2、4 训练候选与 Fold 3 留出隔离

### C.1 Fold 审计

实际读取 `local/phase0/fold_v2.csv` 与正式 Manifest 得到：

| 项目 | 结果 |
|---|---:|
| 总行数 / 唯一 UID | 1474 / 1474 |
| 重复 UID 行 | 0 |
| 同一 case_id 跨 fold | 0 |
| Retrospective | 621 |
| 训练候选（Fold 0、1、2、4） | 497 |
| 留出 Fold 3 | 124 |
| External | 853（Multicenter 442 + Prospective 411） |
| 各折大小 | 125 / 124 / 124 / 124 / 124 |
| 训练候选 Ne / Po | 457 / 40 |
| Fold 3 Ne / Po | 114 / 10 |

**Fold 3 是留出验证折，不是训练折。** Fold 3 不进入组件网络训练、内部模型选择、合成负样本目标或供体池。

### C.2 内部训练/验证划分

为 Fold 0、1、2、4 建立确定性 UID 分组内部划分（seed `20261228`，验证比例 `0.2`，按 `(fold, class)` 分层）：

| 子集 | 数量 | Fold 0/1/2/4 | Ne / Po |
|---|---:|---|---|
| `inner_train` | 397 | 100 / 99 / 99 / 99 | 365 / 32 |
| `inner_val` | 100 | 25 / 25 / 25 / 25 | 92 / 8 |

同一 UID 的全部组件只能位于同一侧；Fold 3 与全部外部队列被显式拒绝。内部验证仅用于未来预注册的模型选择，不用于 Fold 3 调参。

### C.3 1% 小分量阈值核验

对 621 例 Retrospective GT 的 ID6 连通域统计：

- `620/621` 例恰好有 1 个面积占比 ≥1% 的 ID6 分量。
- `1/621` 例有 3 个面积占比 ≥1% 的 ID6 分量。
- 非最大分量面积占比的 P95 为 `5.47e-5`，最大值为 `0.0288`。

因此 1% 仅作为候选“大分量”门限记录，**尚未经过 Fold 3 或外部验证其最优性**；任何后续训练前仍需保留安全保护并报告该阈值的影响。

## D. HET-Merged OOF 来源与 checkpoint 身份核验

### D.1 OOF 来源

对 621 例 Retrospective 的 `HET_pred_path` 逐一核验：

| 项目 | 结果 |
|---|---:|
| Retrospective 例数 | 621 |
| 唯一 OOF 路径 | 621 |
| Fold 路径不匹配 | 0 |
| 缺失 OOF Mask | 0 |
| 缺失 checkpoint | 0 |
| 各折路径数 | Fold 0/1/2/3/4 = 125/124/124/124/124 |

每条路径均匹配其病例所属的 `fold_N/validation/...`，即每个病例的 OOF 预测来自训练时未见过该病例的分割模型。

### D.2 Checkpoint SHA256

| Fold | `checkpoint_best.pth` SHA256 |
|---|---|
| Fold 0 | `dfca8dcc9d72a51eac2373641bdb89e0ff95498c8eddfb317d0475fffddcb36f` |
| Fold 1 | `eb6f997b361df7f2aa0e8e56cb086f57abc92facf69ae81e64e1252aa7a5deaa` |
| Fold 2 | `c798de1506f46ccea737dbd0a80fdf9b5cd8055ec7a3c5e1ff56b2be8f56d920` |
| Fold 3 | `fd8b4b4c716cecd6259ec4f83849578cba0f0768e0e2e33172d2bb85af086c6d` |
| Fold 4 | `60fa4d314745d63e50fd32a7eb089b28dcd074f8bc672adf9d29b95c52ac8e7d` |

外部集成目录 `local/evaluation_merged/het_merged/external_pred_ensemble` 含 853 个唯一 PNG 文件名，与 853 例外部队列数量一致。本轮未重生成任何 OOF 或外部预测。

## E. 组件提取与组件级监督实现

### E.1 组件提取

实现：`experiments/REF_CARE/components.py`。

- 采用 8-连通域，不采用“只取最大面积”规则。
- 提取面积、面积占比、质心、Bounding Box、周长、紧致度、solidity、extent、eccentricity、PCA 长宽比、边界接触。
- 计算与 ID1 胸椎、ID4/ID5 心脏、ID2/ID3 肋骨的相对位置和距离。
- 计算候选组件之间的最近距离和面积比。
- 计算组件内部及周围环带的灰度、梯度、Laplacian 纹理统计。
- 输出 44 维固定顺序上下文特征，以及 `[5, 64, 64]` 裁剪（灰度、候选 Mask、ID1、心脏、肋骨）。
- 未固定 ID1→ID6 方位角；使用相对坐标和局部图像上下文，由模型学习，而不是硬编码方向或位置。

### E.2 组件级身份监督

实现：`experiments/REF_CARE/supervision.py`。

以训练折 GT 的 ID6 为监督来源，对预测 ID6 分量建立身份标签：

| 类别 | 判定 | 监督 |
|---|---|---|
| 真正胸腔 | IoU ≥0.5（整体或任一 GT 分量），或 precision ≥0.8 且 recall ≥0.5 | keep |
| 纯背景 | 与 GT ID6 零重叠 | delete |
| 与真实胸腔相连/合并 | recall ≥0.5 且 precision <0.5 | ignore |
| 部分匹配 / 模糊 | 其余重叠情形；GT 缺失也 ignore | ignore |

该规则允许 GT 连通域拆分、合并和边界偏差，不把无法确定的样本强行赋为正/负标签。

### E.3 自然监督分布

在 497 例训练候选 HET-Merged OOF 上：

| 项目 | 数量 |
|---|---:|
| 预测 ID6 组件总数 | 503 |
| keep（真正胸腔） | 496 |
| delete（纯背景） | 5 |
| ignore（合并/部分匹配） | 2 |
| 大分量 keep | 496 |
| 大分量 delete | **0** |

全量 621 例 HET-Merged OOF 的组件审计（定义如下）：

- 多分量病例：10。
- 严格 A（最大分量完全为 GT 背景，且另一分量覆盖 ≥50% GT）：**0/621**。
- 非最大分量中存在纯背景分量（不设面积门限）：8/621。
- 非最大分量中纯背景分量 ≥2% 预测 ID6 场面积：**0/621**。
- 最大分量为 GT 背景：**0/621**。

按 Fold：

| Fold | n | 多分量 | 严格 A | 纯背景额外分量 | 远端背景 ≥2% | 最大分量为背景 |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 125 | 1 | 0 | 0 | 0 | 0 |
| 1 | 124 | 1 | 0 | 1 | 0 | 0 |
| 2 | 124 | 0 | 0 | 0 | 0 | 0 |
| 3（留出） | 124 | 5 | 0 | 4 | 0 | 0 |
| 4 | 124 | 3 | 0 | 3 | 0 | 0 |
| 合计 | 621 | 10 | 0 | 8 | 0 | 0 |

注：本轮“纯背景额外分量”不设面积门限，因此 Fold 3 为 4 例；历史报告中 Fold 3 的 2 例使用不同定义，不能直接混用分母。Fold 3 是本轮压力最高的内部折，但所有训练折均没有大背景劫持自然负例。

结论：组件级身份监督在代码和 GT 对齐上可以成立，但自然训练分布中**没有可供学习的目标失败模式（大背景分量劫持）**。若直接训练，分类器只会退化为“保留最大分量/丢弃微小碎屑”。

## F. 合成困难负样本质量与捷径风险审计

### F.1 构造策略

实现：`experiments/REF_CARE/synthetic.py`、`experiments/REF_CARE/preflight.py`。

- 目标病例与供体均限定为同 outer fold 的 `inner_train`。
- 禁止 Fold 3、Multicenter、Prospective、自供体及跨折供体。
- 供体只复制 GT ID6 及窄图像邻域，不复制其他解剖 Mask。
- 通过旋转、翻转、面积缩放和 Poisson `seamlessClone` 降低粘贴边缘捷径。
- 放置约束：不越界、不与 GT/预测前景及心脏/胸椎锚点重叠、支持区域与前景保持 3 px 间隔；hard-hijack 还要求面积 ≥1.2× 真实 GT ID6、距心脏锚点 ≥2.5× H2 半径，并成为最大 ID6 分量。
- 当前配置三种模式：`hard_hijack`、`large_near`、`small_far`；训练计划冻结比例为 0.5 / 0.25 / 0.25。

### F.2 抽样质量结果

CPU 预检实际抽样 16 个目标（每训练折 4 例）：

| 模式 | 尝试数 | 成功数 | 失败原因 |
|---|---:|---:|---|
| `hard_hijack` | 8 | **0** | 全部 `no_eligible_placement` |
| `large_near` | 4 | **0** | 全部 `no_eligible_placement` |
| `small_far` | 4 | 1 | 其余 `no_eligible_placement` |

成功样本的越界错误 `0`、与禁止区域重叠错误 `0`；但成功样本仅有 1 例，且只覆盖 1/8 个方位扇区，不能支撑训练分布。该样本的接缝梯度比（相对 GT 边界）为 `0.432`，强度差中位数为 `0.090`，纹理标准差比为 `0.997`；单例不足以证明合成纹理无捷径。

### F.3 几何可行性上界式扫描（5 供体/折）

为排除“只换一个供体形状”的偶然性，对每个 inner-training 折取 5 个确定性供体（共 20 个），对 397 例 inner_train 逐一检查几何可行位置。该扫描**未施加接缝/纹理质量检查**，因此是比真实生成更宽松的几何可行性估计，不是对任意形状的严格数学上界。

| 目标面积比 | 可行病例 | 可行比例 | 覆盖方位扇区 | 可行位置中位数（每例） | 最大位置数 |
|---:|---:|---:|---:|---:|---:|
| 1.2× GT ID6 | 12 / 397 | **3.02%** | 8/8 | 1017 | 310718 |
| 2.0× GT ID6 | 4 / 397 | **1.01%** | 6/8 | 15240 | 74140 |

几何约束本身已经把大尺寸远端劫持限制在极少数病例；叠加无接缝、无前景污染、多供体和面积/方位多样性后，实际生成成功率进一步降到 `0/8`（hard-hijack）。因此“用当前 Retrospective 训练折构造大胸腔样远端假分量”的数据可行性不足。

### F.4 捷径风险结论

当前风险不是模型结构，而是训练分布：

1. 自然训练折中 `large_delete = 0`，模型没有见过大背景分量应被删除的正例。
2. 合成 hard-hijack 抽样 `0/8` 成功，无法提供目标负例。
3. 几何扫描仅有 `12/397`（1.2×）和 `4/397`（2.0×）可行，且未包含接缝质量；若降低约束，又会增加“模型识别粘贴边缘/面积/固定位置”的捷径风险。
4. 当前 44 维特征包含绝对质心位置和面积统计；若训练，必须额外做去掉绝对位置、面积消融和方位分层检查，不能直接假定模型学到了解剖关系。

**结论：合成困难负样本质量与覆盖率不足，不能进入正式训练。**

## G. REF-CARE 模型、训练方案冻结与 M1 对照实现

### G.1 REF-CARE 模型

实现：`experiments/REF_CARE/model.py`。

- 小型共享权重 CNN：3 个卷积块，输入 5×64×64，通道 16/32/48，GroupNorm + ReLU + MaxPool。
- 全局平均池化 + 全局最大池化，连接 44 维上下文 MLP（44→64→64），头部 160→64→1。
- 参数量：**36,753**，低于冻结预算 250,000。
- 不增加大型 Encoder，不复制分割 Decoder，不增加像素级 Side Head，不修改 HET-Merged。
- 损失：组件 BCE（权重 1.0）+ 病例内大分量 softmax 排序损失（权重 0.5）；ignore 标签 `-1` 不参与监督。

### G.2 冻结训练计划（未执行）

| 项目 | 冻结值 |
|---|---|
| 优化器 | AdamW |
| 学习率 | `3e-4` |
| weight decay | `1e-4` |
| 最大 epoch | 60 |
| batch size | 8 例 |
| 随机种子 | `20261228` |
| 合成/原始比例 | 1.0 |
| 模型选择主指标 | inner-val 大分量 top-1 accuracy（最大化） |
| 平局指标 | inner-val rank NLL（最小化） |
| 早停 | patience 15，恢复最佳 checkpoint |
| 推理绝对阈值 | 不设置（`null`） |
| 单大分量动作 | no-op |
| 非法分数动作 | no-op，fail closed |

停止条件已写入 `experiments/REF_CARE/config_v1.json`：训练前若 hard-hijack 合成在四个训练折中零成功、或自然/合成均无大背景负例、或几何约束无法支撑，则 NO-GO；训练中若 inner-val top-1 不超过面积基线、或安全测试改变保护标签/小分量，则停止；Fold 3 只在模型冻结后评价一次，不得用于调参。当前预检已经触发训练前 NO-GO 条件。

### G.3 历史 M1 对照的真实实现核验

实现：`experiments/REF_CARE/baselines.py`，直接 import 真实历史文件 `scripts/50_cardiac_anchor_component_selection.py`，未复制重写。

核验发现：

- 历史 M1 定义为 `choices["M1"] = (cur1, a6)`：ID1 固定为最大 ID1 分量，ID6 用 ID4/ID5 锚点 `(d/R, ρ)` 高斯先验评分选择。
- 历史 M1 的 ID6 选择不使用 1% 面积阈值，也不按面积直接选择。
- 历史 `selected_mask(pred, cur1, selected6)` 会同时清除并重写 ID1 和 ID6；因此历史 M1 **并非严格 ID1 像素不变**，当 ID1 有多个分量时可能删除小 ID1 碎片。
- 历史代码在锚点缺失时会调用 `selected_mask` 清空 ID1/ID6；这是实现边界行为，不是安全接口。

因此提供两个接口：

1. `apply_m1_exact_historical`：直接复现历史 `selected_mask` 行为（含 ID1 清理和锚点缺失边界）。
2. `apply_m1_id6_only`：复用同一历史锚点/先验评分，但只改 ID6，ID1 逐像素不变；锚点缺失或非法输入时 fail closed。

### G.4 Fold 3 上的 M1 对照审计

先验只用 Fold 0/1/2/4 的 497 例训练候选 GT 拟合，Fold 3 仅做评价：

| 项目 | 结果 |
|---|---:|
| Fold 3 病例数 | 124 |
| 先验拟合病例数 | 497 |
| 历史锚点存在 | 124/124 |
| ID6-only 包装器改变病例 | 5 |
| ID6-only 包装器 ID1 逐像素保持 | 124/124 |
| ID6-only 包装器删除小 ID6 分量的病例 | 4 |
| 精确历史 M1 ID1 逐像素保持 | 123/124 |
| 精确历史 M1 删除 ID1 碎片的病例 | 1 |
| 精确历史与 ID6-only 结果不同病例 | 1 |

这确认了历史报告中的“M1 仅改 ID6”描述与实际代码不完全一致。未来三臂评价中，ARM-1 应冻结为 `apply_m1_id6_only`（与 ID6-only 安全约束一致）；精确历史实现保留为诊断，避免把实现差异误当成方法差异。

### G.5 评价臂与指标

| 评价臂 | 定义 |
|---|---|
| ARM-0 | 原始 HET-Merged OOF/外部预测 |
| ARM-1 | HET-Merged + 固定历史 M1 先验/评分的 ID6-only 包装器（ID1 不变） |
| ARM-2 | HET-Merged + REF-CARE 组件修复 |

后续若获准训练与推理，必须按 `docs/project/08_EVALUATION_PROTOCOL.md` 同时报告：ID6 Recall、Dice、IoU、HD95；ID1 Dice、IoU、HD95；Reference MAE；Full Angle MAE、MedAE、P95；>10°、>20° 严重误差比例；新增严重失败病例数；Card 指标与逐类有效样本数。配对 Bootstrap 采用 10,000 次、seed 42，外部队列只作冻结评价，不参与任何选择。

## H. 安全接口与其他类别不变性测试

实现：`experiments/REF_CARE/repair.py`。

接口规则：

- 只处理 ID6 连通域；只有至少两个面积占比 ≥1% 的 ID6 大分量时才允许修复。
- 保留得分最高的大分量及全部 <1% 小分量；删除其余大分量。
- 不设置未经数据验证的绝对概率阈值。
- 非法分数或分数数量不匹配时 fail closed（数量不匹配显式报错）。
- 不增加任何 ID6 像素，不改变保留分量边界，不改变 ID1–ID5 任何像素。

不变性检查覆盖：同形状、同 dtype、ID1–ID5 逐像素不变、背景不被填充、无新 ID6 像素、无新标签、保留分量不被侵蚀或合并。

在 Fold 3 的 124 个真实 OOF Mask 上使用确定性占位分数（非模型推理）检查安全接口：

| 项目 | 结果 |
|---|---:|
| Mask 数 | 124 |
| 不变性全部通过 | **124/124** |
| 未改变（no-op） | 123 |
| 触发组件删除的病例 | 1 |

该检查只验证安全接口，不代表 REF-CARE 模型效果。

## I. 测试结果

执行命令：

```bash
python -m py_compile experiments/REF_CARE/*.py tests/test_ref_care.py
python -m unittest tests.test_ref_care tests.test_midline_tls -v
python -m experiments.REF_CARE.preflight --synthetic-per-fold 4 > /tmp/ref_care_preflight.json
```

结果：

- `py_compile`：通过。
- `unittest`：**29/29 通过**（18 个 REF-CARE 测试 + 11 个既有 Midpoint TLS 回归测试），耗时约 0.15 s。
- 预检：退出码 0，CPU 运行约 4 分 52 秒；未使用 GPU。
- `pytest` 在当前环境不可用，使用标准库 `unittest`。

覆盖项目包括：空 Mask、单组件、多组件、8-连通接触、组件合并、小分量保护、真正分量误删保护、ID1–ID5 逐像素不变、UID 重复、Fold 3 泄漏、外部队列泄漏、合成组件越界/重叠、预测与 GT 不匹配、M1 与 REF-CARE 接口一致性、模型 shape/参数量/CPU 前向、损失与排序指标、冻结配置与停止条件。

## J. Fold 3 正式训练准备结论

**结论：NO-GO。**

不是代码或安全接口失败，而是训练数据前提失败：

1. 497 例训练候选的自然 HET-Merged OOF 中，大背景负例 `large_delete = 0`；621 例中严格 A 和远端 ≥2% 背景分量均为 0。
2. 合成 hard-hijack 抽样 `0/8` 成功，全部因无合法位置失败；总抽样仅 `1/16` 成功。
3. 多供体几何可行性扫描在 1.2× GT 面积下仅 `12/397`（3.02%），2.0× 下仅 `4/397`（1.01%），且尚未施加接缝/纹理质量检查。
4. 若在此分布上训练，模型只会学到“最大面积优先/固定位置/接缝识别”，无法验证组件级解剖身份学习，无法满足 REF-CARE 的科学目标。

因此本轮不进入正式训练。只有在重新设计合成困难负样本构造，并重新完成 CPU 预检，证明 hard-hijack 在四个训练折有足够覆盖、无明显接缝捷径、且不引入 Fold 3/外部队列泄漏后，才可重新评估是否 GO。

## K. 新增文件与 Git 提交

本轮新增/实现文件：

- `experiments/REF_CARE/__init__.py`
- `experiments/REF_CARE/components.py`
- `experiments/REF_CARE/supervision.py`
- `experiments/REF_CARE/repair.py`
- `experiments/REF_CARE/model.py`
- `experiments/REF_CARE/data.py`
- `experiments/REF_CARE/synthetic.py`
- `experiments/REF_CARE/baselines.py`
- `experiments/REF_CARE/config_v1.json`
- `experiments/REF_CARE/preflight.py`
- `tests/test_ref_care.py`
- `reports/ref_care_engineering_preflight_v1.md`

未修改 GT、Fold、Manifest、历史 checkpoint、历史预测、评价协议或其他任务文件；`reports/experiment_archive_index_v1.md` 未追加重复索引。临时预检 JSON 保存在 `/tmp/ref_care_preflight.json`，不进入 Git。Git commit SHA 由本轮最终交付消息记录（提交内容不能自引用自身 SHA）。

## L. GPU 使用审计

| 项目 | 结果 |
|---|---|
| 本轮 GPU 预算 | 0 |
| 实际使用 GPU 数 | **0** |
| 实际 GPU UUID / 任务映射 | 无（N/A） |
| 是否执行模型训练 | 否 |
| 是否执行真实病例模型前向推理 | 否 |
| 是否使用 CUDA 进行模型计算 | 否 |
| 预检与单元测试 | CPU-only |

## M. 下一步需要用户批准的事项

1. **不批准训练**：当前 NO-GO；先批准一次 CPU-only 的合成困难负样本再设计预检，重点解决远端大胸腔样分量在无重叠、无接缝、无捷径前提下的构造覆盖率问题。
2. 若未来合成数据方案通过预检，需再次获得明确批准后，才可启动 Fold 0/1/2/4 的组件模块训练与内部模型选择。
3. 正式训练若获批准，需遵守 GPU 规则：最多同时使用 4 张确认空闲 GPU，使用前至少两次间隔约 30 秒观察，记录 UUID 与任务映射，不抢占他人任务。
4. 训练与模型冻结后，需另行批准 Fold 3 留出评价及外部 Multicenter/Prospective 冻结评价；Fold 3 不得用于反复调参或模型选择。
5. `git fetch origin` 失败导致远端状态未新鲜核验；如需确认远端最新历史，需批准重新联网 fetch。**本轮禁止且未执行 `git push`。**
