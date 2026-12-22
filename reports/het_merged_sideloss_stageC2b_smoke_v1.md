# HET-Merged SideLoss 阶段 C-2b：GPU Smoke 验证

日期：2026-12-14
对象：HET-Merged 中孕预训练（`Dataset507_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890`，非 HET-PSM）
性质：只读 GPU 诊断。**未训练、未更新参数、未保存 checkpoint、未推理、未改 GT/Manifest/Fold/历史 checkpoint、未改官方 nnU-Net、未执行 Git。** 临时脚本均在 `/tmp` 并已删除。

## 1. 总结论：**READY（附两条必须带入 C-2c 的说明）**

全部 7 条通过标准满足。但本轮 smoke 暴露出两项在 C-2a 未预见、且会影响“权重敏感性实验是否干净”的事实，必须由人工在进入 C-2c 前裁定：

1. **实验环境非独占且被并发占用。** GPU 3 上有他人任务常驻（`nvidia-smi` 显示多卡 53 GiB 常驻），且 `local/het_merged_sideloss_sensitivity/results_nnunet/` 下出现 **10:43、19:54 两个不属于本 agent 时段的训练日志**，说明有其它进程曾以本套 Trainer 入口运行。本轮所有结论在**当前条件下重跑可复现**，但不能保证“训练时无人并发”这一前提，训练期梯度监测会受他人进程的调度/资源竞争影响（详见 §7）。
2. **AMP 下 monitor 的拆分梯度是数值近似，而非严格可加。** `autograd.grad(L_seg+λL_side)` 与 `autograd.grad(L_seg)+λ·autograd.grad(L_side)` 在 FP32 下仅差 `5e-6`，但**在 AMP 下稳定相差约 18.5%**（确定性、可复现）。monitor 用后者计算 `cosine` 与 `r=|0.1∇L_side|/|∇L_seg|`，因此这两项在 AMP 下是**近似指标**；`总梯度范数` 走训练真实路径，是准的（§4.4、§5）。

## 2. 运行环境与对象

| 项 | 值 |
|---|---|
| GPU | `NVIDIA H20-3e`（`CUDA_VISIBLE_DEVICES=3`，H20 单卡视角） |
| torch / CUDA | `2.7.1+cu118` |
| Snapshot | `local/het_merged_sideloss_sensitivity/init/het_merged_init_v1.pth` |
| Snapshot SHA256 | `1812e189c574196ae46bfd421d4ead4000af941132e4ddc11af618ece207e7c2`（与 C-2a 一致 ✅） |
| seed / batch_seed | 42 / 1042 |
| 数据 | Dataset507 真实训练数据，经原始训练增强管线 |
| Arm | A λ=0 / B 0.05 / C 0.10 / D 0.20 |

**C-2a 代码逐字节未改**（`trainer.py` `f85fa8eb…`、`gradient_monitor.py` `cd57a042…`），快照未改。

诊断方法：forward + `torch.autograd.grad`，正式 AMP（`autocast('cuda', enabled=True)`）与正式训练增强；固定 Batch 复用 `fixed_training_batch`（seed 1042 / 1043 / 1045 等）；**eval 模式前向**避免更新 BN 运行统计（保护 buffers）。诊断前后逐张量比对全部参数与 buffers。

## 3. 必需验证项结果

### 3.1 A. 初始化一致性 — ✅
四组完整 `state_dict` 逐张量哈希一致（`param_hash` 全相同）；参数总数均为 **46,339,361**；Side Head 均存在、**66** 参数（`weight [2,32,1,1]` + `bias [2]`）；快照文件 SHA256 正确、内容哈希 `8e798872…` 由 Trainer 自校验通过。

### 3.2 B. 数据增强确定性 — ✅（含一处重要澄清）
在**固定 `torch.manual_seed(42)` 于进程启动**（模拟 `reseed_for_batch` 的正常训练时序）后，四组在同一 batch_seed 下：**病例顺序相同、增强后 image 逐比特相同、segmentation 逐比特相同**；同一 seed 重复生成 Batch 结果一致。
跨多进程（3 次独立进程）验证 seed 1043 / 1045 / 7000 均 **per-arm 重复一致且 cross-arm 一致**。真实训练持久 loader（`get_dataloaders()` 产物、`reseed_for_batch` 后 `next()`）在 **60 个连续训练 step 上 0 mismatch**；另在 epoch 0→299 的 12 个采样点全部一致。

**澄清（非 BLOCKER）**：早期 smoke 脚本（`/tmp` 临时实现）按“每个 Batch 现场新建 loader”的方式调用，出现偶发的单 Arm image 不一致。定位根因：①批次生成依赖 `skimage.resize` 与 `random.uniform` 等**全局 RNG**；torch 启动时的 bootstrap seed 在无固定时每次进程不同 → 二次进程内若 `torch.manual_seed` 被其它构造覆盖，`skimage.resize` 的表现会漂移。当进程启动处先 `torch.manual_seed(42)` 或走 `reseed_for_batch` 正常路径时**完全可复现**。这是**诊断脚本**的用法差异，不是训练代码缺陷；真实训练在 `trainer.py` 中每个 batch 前 `reseed_for_batch` 已固定。该澄清须在 C-2c 落实为“训练入口的第一行 `torch.manual_seed(seed)` 不可被覆盖”。

### 3.3 C. Loss 与梯度 — ✅
四组在同一 Batch：`L_seg=2.604568`、`L_side=1.514889`（权重无关，四组一致）；加权 `λ·L_side` 分别为 `0.0 / 0.0757 / 0.1515 / 0.3029`。**Loss 无 NaN/Inf**；Encoder Stage 0–7 与 Side Head 梯度全部完成、**无 NaN/Inf**。λ 生效性：`||g_side||` 四组恒为 `1.12214`（梯度规模与权重无关），而**组合梯度 `||∇(L_seg+λL_side)||` 随 λ 单调增**：`0.64825 → 0.65954 → 0.68149 → 0.71083`（λ=0/0.05/0.1/0.2），与理论 `λ·∇L_side` 叠加方向一致。四组唯一差异为 λ（结构、初始化、Batch 全同）。**`G_total` 与 `L_seg+λL_side` 的梯度在 FP32 下恒等（误差 5e-6，仅舍入）；AMP 下 18.5% 见 §4.4。**

### 3.4 D. CUDA 确定性 — ⚠️ 部分（已定位、已记录）
- 同模型/同 Batch/同 seed 重复诊断：`L_side`、`g_seg`、`g_side`、`g_total`、余弦、各 Stage **差异 0.0**；`L_seg` 差异 `4.8e-7`（FP32 归约顺序，可忽略）。
- `torch.are_deterministic_algorithms_enabled=True`；`cudnn.deterministic=True`、`benchmark=False`、`allow_tf32=False`、`matmul.allow_tf32=False` 全部生效。
- **确定性算子告警（记录、非致命）**：`nll_loss2d_forward_out_cuda_template` 在 `use_deterministic_algorithms(True, warn_only=True)` 下告警“无确定性实现”。该算子在**主分割 CE 路径**（BatchNorm/Dice 相关亦然），意味着 **GPU 上并非逐比特可复现**，只能做到统计可复现；这是 CUDA 算子层面的已知限制，本轮**不宣称完全位级确定**。
- AMP 数值稳定：前向重复评估输出**逐比特相同、无 NaN/Inf**；前向 `|seg_out|max≈30`（远低于 fp16 上界 65504），安全。

### 3.5 E. 状态保护 — ✅
仅用 `autograd.grad`，**未调用 `backward()`/`optimizer.step()`/`scheduler.step()`**；诊断前后**全部参数与 buffers 逐张量不变**；诊断后 RNG（python/np/torch/cuda）**完整复原**（`random.getstate`/`np.random.get_state`/`torch.get_rng_state`/`torch.cuda.get_rng_state_all` 前后相等）；未保存 checkpoint。

## 4. 关键附带发现（供判定）

### 4.1 真实训练数据路径确定性
`reseed_for_batch` → `next(persistent_loader)`：**60 连续训练 step cross-arm 0 mismatch**；图像与分割目标逐比特一致。这是四组“唯一变量为 λ”的**核心前提，已验证成立**。

### 4.2 进程启动 bootstrap seed 必须固定
torch 启动初始 seed 每进程随机。C-2a 的 `trainer.py` 在 `__init__` 顶部 `set_global_determinism(seed)`，因此正式训练不受此影响；但**任何绕过 Trainer 构造的诊断/推理脚本**都必须在 import 后立即 `torch.manual_seed(42)`，否则出现本轮此类 image 漂移。

### 4.3 Stage 映射（Amp 下亦验证）
`encoder.stages.0..7`，每 Stage 8 张量，共 **64** 唯一 Encoder 张量，**全部 64 个在 AMP 下均收到 Side 梯度**（`g_seg` 与 `g_side` 均非空）。

### 4.4 Monitor 的拆分梯度是近似（重要）
`||∇(L_seg+λL_side) - (∇L_seg + λ∇L_side)|| / ||∇(…)||`：FP32 `5.3e-6`、AMP `1.85e-1`（λ≥0.01 时饱和，λ=0 时为 0）。原因：AMP 前向在 fp16 张量与 autocast 插入的 fp32 节点间重建，反向图与 `backward()` 路径不完全一致。**monitor 的 `总梯度` 用 `autograd.grad(L_seg+λL_side)`，与训练一致、准确；拆分 `cosine`/`r` 用 `g_seg`,`g_side` 两路 grad，在 AMP 下有约 18% 噪声。** 若 C-2c 需要严格量化 `r`/`cosine`，应在 monitor 内对该 Batch 关闭 autocast（仅诊断，FP32），不影响训练（训练仍 AMP）。

## 5. 通过标准逐项

| # | 标准 | 结果 |
|---|---|---|
| 1 | 四组初始化逐张量一致 | ✅ |
| 2 | 四组增强后 Batch 一致 | ✅（真实训练路径、固定 bootstrap seed 下） |
| 3 | Loss/梯度无 NaN/Inf | ✅ |
| 4 | Stage 0–7 均正常完成监测 | ✅（64 张量全有梯度） |
| 5 | SideLoss 权重正确生效 | ✅（`g_total` 随 λ 单调增；λ=0 时无 Side 前向影响） |
| 6 | 模型参数与 buffers 无变化 | ✅ |
| 7 | CUDA 确定性问题明确记录 | ✅（记录 `nll_loss2d` 无确定性实现） |

## 6. 遗留风险（必须由人工裁定）

1. **实验环境非独占**：GPU 3 与整套结果目录存在他人进程消耗与残留日志（10:43 / 19:54）。正式训练前需确认“独占 GPU + 独占结果根”。
2. **`nll_loss2d` 无确定性实现**：GPU 训练非位级可复现；若要求严格位级，需改用支持确定性实现的 CE 或接受统计一致。
3. **Monitor AMP 拆分梯度 18% 噪声**：若 C-2c 依赖 `r/cosine` 做权重判断，建议 monitor 对该计算局部 `autocast(enabled=False)`。
4. **启动 bootstrap seed**：训练入口在 import 后必须 `torch.manual_seed(seed)` 且不被后续构造覆盖（C-2a 已满足；须写入 C-2c 检查清单）。

## 7. 最终判定

**READY**：C-2a 的四组实现与真实训练数据路径在 GPU 上验证通过；四组唯一变量确为 λ；参数/buffer 状态保护正确；Loss/梯度数值健康。进入 **C-2c 正式权重敏感性训练**前，需人工确认 §6 的 1–4 项（尤其是独占 GPU 与 monitor AMP 处置）。本轮不自动进入 C-2c。
