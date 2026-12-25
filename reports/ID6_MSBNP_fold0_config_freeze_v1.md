# ID6-MSBNP Fold 0 配置冻结 v1

**日期：** 2026-12-24  
**性质：** 只读配置冻结与宿主机 GPU 确认；未训练、未做 GPU 实验、未新增代码/CSV/JSON、未修改历史 checkpoint / GT / Fold / Manifest、未执行 Git 操作。  
**唯一新增文件：** 本报告。  
**依据：** `reports/ID6_MSBNP_design_precheck_v1.md`、`reports/ID6_MSBNP_realdata_preflight_v1.md`（历史真实数据 Preflight、梯度链与诊断更新已核验，不重复）。

---

## 1. 宿主机 GPU 与运行环境确认

检查方式：沙箱外执行 `nvidia-smi` 与项目实际 Python 环境只读查询。沙箱内 `nvidia-smi` 无法与驱动通信属受限环境表现，不作为宿主机 GPU 不可用证据。

| 项目 | 实测 |
|---|---|
| 宿主机 | `amax` |
| GPU 数量 / 型号 | 8 × NVIDIA H20-3e |
| 驱动版本 | 535.216.03 |
| 单卡总显存 | 143,771 MiB |
| 当前显存占用（GPU0–7） | 953 / 18,632 / 18,636 / 2,198 / 8,114 / 7,508 / 6,258 / 6,248 MiB |
| 当前利用率（GPU0–7） | 0 / 84 / 87 / 0 / 29 / 0 / 46 / 51 % |
| 项目 Python | `/data1/ol/anaconda3/envs/xjx/bin/python` |
| PyTorch / CUDA | 2.7.1+cu118 / 11.8 |
| `torch.cuda.is_available()` | True |
| `torch.cuda.device_count()` | 8（均为 NVIDIA H20-3e） |

GPU1、GPU2 有较高占用且利用率 84–87%，不干扰；GPU0 空闲最多（143 GB 中仅用 953 MiB）。正式训练只使用单卡（Fold 0 单臂），GPU 分配由启动命令的 `CUDA_VISIBLE_DEVICES` 决定，不改变训练语义。

---

## 2. 保留的固定结构（已核验，不再变更）

- 初始化：`local/het_psm_merged/early_finetune/results_nnunet/Dataset501_EarlyRetroCardiac/nnUNetTrainer_HETPSMEarly__nnUNetPlans__2d/fold_0/checkpoint_best.pth`，SHA256 `dfca8dcc9d72a51eac2373641bdb89e0ff95498c8eddfb317d0475fffddcb36f`。
- 网络：8-stage `PlainConvUNet`，Encoder 通道 `[32,64,128,256,512,512,512,512]`，`decoder.stages[-1]` 输出 32 通道全分辨率 `768×768`；`decoder.seg_layers` 共 7 个；`out[0]` 为 `(B,7,768,768)`，ID6 为通道 6。
- 原型数量：**共 9 个** = 1 个 ID6 正原型 + 5 个 ID1–ID5 解剖负原型 + 3 个 ID0 背景子原型（`K_neg=8`）。
- 投影：新增训练期 `1×1 Conv(32→16) → ReLU` 投影头，输出 16 维单位向量；推理时移除。
- 冻结：Encoder 全部、`decoder.stages[0..5]`、全部 `seg_layers`；Teacher（原始 B2 冻结副本，`eval()`，`torch.no_grad()`，不进 optimizer）。
- 解冻/训练：仅 `decoder.stages[-1]`（55,680 参数）+ 16 维投影头 + 9×16 原型。
- Teacher 困难负采样：Fold 0 训练集内 `GT≠6` 且 Teacher `argmax==6`，排除 GT ID6 边界 5 px 内，每 patch 按 Teacher `p6` 排名取 Top-5%。
- 蒸馏：Teacher 对 `out[0][:,1:6]` 做温度 `T=2` KL 蒸馏。

---

## 3. 本次冻结的唯一参数

以下参数全部唯一确定，无“例如/可选”，不做超参搜索。

### 3.1 9 个原型的初始化

- 原型矩阵 `P ∈ R^{9×16}`，行 L2 归一化；索引固定：`0`=ID6 正原型，`1..5`=ID1–ID5 负原型，`6..8`=ID0 三个背景子原型。
- **ID1–ID5 与 ID6 原型初始化：** 用固定种子 `seed=42` 创建的独立 RNG，从 `N(0,1)` 采样 16 维向量并 L2 归一化。不依赖数据统计，不读取验证/External，不保存样本依赖文件。实现要求：初始化在加载 B2 checkpoint 之后、任何 optimizer 构造之前完成；同一 seed 重跑逐元素一致。
- **ID0 三个背景子原型的确定性初始化：** 同上，用 `seed=42` 的同一 RNG 连续生成 3 个 16 维单位向量，并在初始化后做一次正交化投影（Gram–Schmidt，按行 `6→7→8` 顺序，仅在其分量范数 `<1e-6` 时才重采样，保证三者初始余弦严格 <0.5，避免三子原型初始重合）。该三个原型不绑定任何聚类/文件，仅作为可学习初始化锚点；不读取验证/External。
- 初始化不改变网络前向输出（投影/原型仅用于辅助 loss）；Student 与 Teacher 初始 7 个 DS 输出误差 0.0（已在真实 B2 上核验）。

### 3.2 原型更新机制

- **更新方式：** 每个 batch 内，对参与 `L_proto` 的样本，按分配权重计算该原型的 batch 均值向量 `v_k`（L2 归一化后），采用**固定 EMA 更新**：
  `p_k ← normalize( m * p_k + (1−m) * v_k )`，`m = 0.99` 固定；仅更新本 batch 有有效观测的原型，其余原型保持不变（不衰减、不重置）。
- **更新位置：** 原型矩阵 `P` **不进入 optimizer**，梯度不直接更新原型；`L_proto`/`L_bal` 的梯度只回传到投影头与 `decoder.stages[-1]`。EMA 更新在每次 `optimizer.step()` 之后、以 `torch.no_grad()` 执行。
- **最小观测保护：** 某原型在一个 batch 内有效观测权重和 `< 2.0` 时，该原型本 batch 不更新（沿用历史设计“观测数 <2 不更新”）。
- **ID1–ID5 与 ID6 原型：** 仅由对应 GT 语义组样本更新（ID1 原型只由 GT=1 候选更新，依此类推；ID6 正原型只由 GT=6 像素更新）。
- **ID0 三子原型：** 由 GT=0 候选样本按**软分配**更新——对每个 GT=0 候选投影特征 `z`，计算其对三个 ID0 原型的余弦 logits 并经温度 `τ=0.1` 的 softmax 得到权重 `a_{j}`，再用加权均值更新三个子原型；若某子原型权重和 `< 2.0`，该子原型本 batch 不更新。

### 3.3 是否使用 EMA 及固定参数

- **使用 EMA。** 固定动量 `m = 0.99`（上述原型 EMA）；原型 EMA 为唯一 EMA 机制，**不增设** Student 权重 EMA、Teacher EMA 或推理 EMA 权重平均（Teacher 为固定原始 B2 副本，不随训练更新）。

### 3.4 每 Batch 困难负样本上限

- 每个 patch 内候选负像素：`GT≠6`、Teacher `argmax==6`、距 GT ID6 边界 `≥5 px`（即排除 `<5 px`），按 Teacher `p6` 在 patch 内降序排名取 **Top-5%**。
- **每 Batch 困难负样本硬上限：4096 像素**（`B=5` 个 patch 合计，非每 patch；候选顺序为：先各 patch Top-5%，再按 `p6` 全局降序截断到 4096，截断后保持原 patch/GT 组别记录）。
- 该 4096 为 `L_proto` 负样本参与上限，不改变 `L_seg_DS` 使用全部像素。

### 3.5 ID0 与 ID1–ID5 采样配额及类别缺失处理

- **采样单位与时序：** 每个 batch 先合并 `B=5` 个 patch 的候选池，再按固定配额采样。
- **配额（占本 batch 实际采样的 4096 上限，按可用量归一化）：**
  - **ID0（3 个子原型）：60%**（合计上限 2458；三个子原型不预设硬配额，由 3.5 软分配权重自然分摊）。
  - **ID1–ID5（5 个解剖原型）：合计 40%**（合计上限 1638），按**语义组均衡**分配：每个有候选的 ID1–ID5 组先获得相等基础配额 `1638 / n_present`（`n_present` = 本 batch 有候选的解剖组数，固定计算，不搜索），某组候选不足时其剩余配额按其他有候选组**均匀**再分配，直到用完或全部用尽；组内按 Teacher `p6` 降序取。
- **类别缺失处理：** 某 GT 类别（含 ID0 任一子原型）本 batch 无候选时，该组配额为 0，不合成、不重采样、不替换为其他 GT 类，该组原型本 batch 不更新；其余组按上述规则继续。若整个 batch 无任何困难负样本候选，跳过 `L_proto` 与 `L_bal`（见 3.9）。
- **正样本：** 全部 GT=6 像素保留（不设上限、不被负样本配额挤占）；若本 batch 无 GT=6 正样本，跳过 `L_proto`（保留 `L_seg_DS`）。

### 3.6 软分配温度

- **ID0 三子原型软分配温度 `τ_assign = 0.1` 固定。** 仅用于 GT=0 候选在 3 个 ID0 子原型上的 softmax 权重；ID1–ID5 与 ID6 正样本为硬语义归属，不参与软分配。
- 软分配后记录每原型有效观测权重和与最大 assignment；不因验证集结果调温度。

### 3.7 唯一的正负原型对比损失公式（`L_proto`）

对每个参与样本的 L2 归一化投影特征 `z_i ∈ R^{16}` 与 L2 归一化原型 `p_k ∈ R^{16}`（`k=0..8`）：

`logit_{i,k} = z_i · p_k / τ_proto`，`τ_proto = 0.1` 固定。

- **正样本（GT=6，归属原型 `k=0`）：**
  `L_pos = mean_{i∈GT6} [ −log( exp(logit_{i,0}) / Σ_{k=0}^{8} exp(logit_{i,k}) ) ]`。
- **负样本（GT=1–5，归属各自语义原型 `k=1..5`）：** 对每个负样本以所属语义原型为正目标，其余 8 个原型（含 ID6 正原型与其余负原型）为对比项：
  `L_neg = mean_{i∈neg} [ −log( exp(logit_{i,y_i}) / Σ_{k=0}^{8} exp(logit_{i,k}) ) ]`。
- **ID0 负样本（GT=0，无唯一目标）：** 按软分配权重 `a_j`（`j=6..8`）对三个 ID0 子原型的 log-softmax 做加权：
  `L_id0 = mean_{i∈GT0} [ −Σ_{j=6}^{8} a_{i,j} · log( exp(logit_{i,j}) / Σ_{k=0}^{8} exp(logit_{i,k}) ) ]`。
- **合成：** `L_proto = L_pos + L_neg + L_id0`（三项均非空时等权直接相加；无对应样本的项在 batch 内省略，不做重新加权/不动态缩放）。
- 不使用其他对比损失形式；正负样本共用同一组归一化原型、同一温度 `τ_proto=0.1`。

### 3.8 `L_bal` 唯一公式及权重

- 对 9 个 L2 归一化原型 `p_0..p_8`，定义非对角平均余弦：
  `L_bal = (1 / (K(K−1))) Σ_{k=0}^{8} Σ_{j≠k} max(0, p_k · p_j)`，`K=9`（即 72 个非对角对）。
- 权重固定：`λ_bal = 0.1`，即总损失中加 `0.1 * L_bal`；权重固定，不做验证集调参。`L_bal` 作用于全部 9 个原型（含 ID6 正原型），仅对余弦为正值部分惩罚，负相关/正交不惩罚。

### 3.9 无候选样本时跳过对应 Proto Loss

- 若一个 batch 中**任一**下列条件成立，则该 batch **跳过 `L_proto` 与 `L_bal`**（`L_total = L_seg_DS + 0.5 * L_kd_ID1_5`），并记录跳过原因：
  1. 无 GT=6 正样本像素；
  2. 无任何合格困难负样本候选（`GT≠6`、Teacher `argmax=6`、距 GT6 边界 ≥5 px、Top-5%）；
  3. 候选负样本与正样本采样后任一为空。
- 若仅部分 GT 类别缺失（如 ID1/ID3 无候选），**不跳过整个 `L_proto`**：按 3.5 用现有组继续计算，缺失组的原型不更新。
- 不执行任何病例回退、重采样或延迟补采；跳过次数与跳过原因每 epoch 计入日志，供 NO-GO 监测。

---

## 4. 总损失与固定权重

`L_total = L_seg_DS + 1.0 * L_proto + 0.1 * L_bal + 0.5 * L_kd_ID1_5`

- `L_seg_DS`：原 B2 `DC_and_CE_loss(batch_dice=True)` + `DeepSupervisionWrapper`（7 尺度，原权重），不变。
- `L_proto`：3.7 唯一公式，权重 `1.0`。
- `L_bal`：3.8 唯一公式，权重 `0.1`。
- `L_kd_ID1_5`：Teacher→Student 在 `out[0][:,1:6]`（ID1–ID5，5 通道）上的 `T=2` KL 散度，权重 `0.5`；Teacher 输出 `argmax`/softmax 均 `no_grad`。
- 无质量门控、无动态权重、无病例回退、无推理后处理。

---

## 5. 训练配置（唯一确定值）

| 项目 | 冻结值 |
|---|---|
| 数据集 | Dataset501_EarlyRetroCardiac，7 类，3 通道 RGB，ZScore，patch `768×768` |
| Fold / 数据 | Fold 0：496 train / 125 val（沿用 `splits_final.json` 与 `fold_v2.csv`，不重划分，不读 External） |
| 初始化 | B2 Fold 0 `checkpoint_best.pth`（SHA256 前缀 `dfca8dcc9d72a51e`） |
| Epoch | **50**（单 Fold 0 单臂，不扩展五折） |
| Seed | **42**（原型初始化、投影头初始化与 DataLoader/训练 RNG 统一固定；不改变既有数据增强内容） |
| Batch size | 5（`oversample_foreground_percent=0.33`，沿用原 B2 计划） |
| Validation / epoch | 50 iterations |
| Optimizer | **SGD**：`initial_lr=1e-2`，`momentum=0.99`，`nesterov=True`，`weight_decay=3e-5`；只纳入可训练参数（`decoder.stages[-1]` + 投影头），不含原型与冻结参数 |
| Scheduler | `PolyLRScheduler`，`initial_lr=1e-2`，`num_epochs=50`（原 nnUNet 多项式衰减） |
| 梯度裁剪 | `clip_grad_norm_(..., 12)`（沿用原 Trainer） |
| 损失 | 见第 4 节 |
| 保存频率 | 每 50 epoch 与最后 epoch 保存（沿用 `save_every=50`；50 epoch 单折仅末 epoch 保存） |
| 选模 | 仅 Fold 0 验证集；最终按预注册 GO/NO-GO 指标评价，不以验证集调超参 |
| 推理 | 移除投影头、原型与 Teacher；仅保留更新后的 `decoder.stages[-1]`，结构与 B2 完全一致，无额外推理开销 |

---

## 6. 阻断与下一步

- **当前阻断：无。** 宿主机 GPU 已确认可用（8× H20-3e，`torch.cuda.is_available()==True`）；历史真实数据 Preflight、梯度链、Teacher/Student 初始等价性均已核验通过；本报告已把全部未定参数冻结为唯一值。
- **待人工批准后：** 可进入下一轮 MSBNP Fold 0 正式训练（单 Fold 0、50 epoch、seed 42，按本报告配置与预注册 GO/NO-GO 评价）。本轮未启动任何训练。
