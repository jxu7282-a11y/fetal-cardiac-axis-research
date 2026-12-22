# HET-Merged SideLoss 阶段 C-2a：确定性训练代码实现

日期：2026-12-13
对象：HET-Merged 中孕预训练（`Dataset507_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890`，非 HET-PSM）
性质：只做代码实现 + 静态 / CPU 验证。**未训练、未推理、未使用 GPU、未做 Smoke、未改动历史 Trainer/checkpoint/GT/Manifest/Fold、未改动官方 nnU-Net、未执行 Git。**

## 1. 结论

**状态：READY（可进入 C-2b Smoke）。**

四组权重 `0 / 0.05 / 0.10 / 0.20` 已实现为四个 Trainer 子类，共用同一网络结构（含 Side Head）、同一初始化快照、同一随机种子与数据顺序。四组之间唯一改变的训练超参是 `side_weight`，Side Head 的 `weight_decay` 四组均为 0。CPU 侧已确认：四组初始化逐张量一致、优化器分组一致、配置除权重外一致、固定诊断 Batch 的 RNG 隔离有效、Stage 0–7 梯度监测入口齐全、四个 Trainer 可被 nnU-Net 官方发现流程解析。

实现过程中发现并修复了一个会影响监测完整性的缺陷：nnU-Net 内部 Epoch 为 **0 基**（`range(current_epoch, num_epochs)`，日志打印 `current_epoch`），原 `_maybe_monitor` 用 `current_epoch == 300` 判定，会导致 300 Epoch 终点监测**永不触发**。已改为按训练 Epoch 1 基编号判定，使 `10/25/50/100/300` 全部命中（300 对应 `current_epoch == 299`，即最后一个训练 epoch）。

## 2. 交付文件

| 文件 | 作用 |
|---|---|
| `experiments/HET_MERGED_SIDE_SENSITIVITY/__init__.py` | 包导出 |
| `experiments/HET_MERGED_SIDE_SENSITIVITY/trainer.py` | 四个 Trainer 子类 + 确定性控制 + 监测触发 |
| `experiments/HET_MERGED_SIDE_SENSITIVITY/gradient_monitor.py` | 固定诊断 Batch 的只读梯度归因 |
| `experiments/HET_MERGED_SIDE_SENSITIVITY/make_init_snapshot.py` | 生成统一初始化快照（一次性） |
| `scripts/53_train_het_merged_sideloss_sensitivity.sh` | 四组统一启动入口 |
| `local/het_merged_sideloss_sensitivity/init/het_merged_init_v1.pth` | 统一初始化快照（唯一 `.pth` 产物） |
| `reports/het_merged_sideloss_stageC2a_implementation_v1.md` | 本报告 |

未新增 CSV / JSON / PNG / Notebook / 临时脚本 / checkpoint 副本；临时验证脚本均在 `/tmp` 且已删除。未修改历史代码，新逻辑全部收敛在独立目录内，通过 `nnUNet_extTrainer=$PWD/experiments` 由官方流程发现。

## 3. 四组 Trainer 与权重

| 组 | Trainer 类 | side_weight |
|---|---|---|
| A | `nnUNetTrainer_HETMergedSideW000` | 0.0 |
| B | `nnUNetTrainer_HETMergedSideW005` | 0.05 |
| C | `nnUNetTrainer_HETMergedSideW010` | 0.10 |
| D | `nnUNetTrainer_HETMergedSideW020` | 0.20 |

四组均继承 `nnUNetTrainer_HETPSMMid`，保留 `HETPSMPlainConvUNet` 与 1×1 Side Head（2 通道）。0 权重组**不是** E3-Merged，仍完整构建 Side Head，仅令 `L_total = L_seg + 0.0 * L_side`，避免把结构差异混入权重比较。CPU 验证确认 `side_weight=[0.0,0.05,0.1,0.2]`（修复前 `.pth` 内元数据/日志也已对齐）。

## 4. 统一初始化快照

快照为**全新按 seed 42 构建**，绝不复制历史 0.1 checkpoint。

- 路径：`local/het_merged_sideloss_sensitivity/init/het_merged_init_v1.pth`
- 文件大小：`506,447,615` bytes
- 文件 **SHA256**：`1812e189c574196ae46bfd421d4ead4000af941132e4ddc11af618ece207e7c2`
- 参数内容 **SHA256**（有序参数张量）：`8e7988724f7e5b21e0bc0ba838248ea47d36133b2d86d23fab55ed1c46679162`
- 初始化 seed：`42`；batch seed：`1042`
- 网络：`HETPSMPlainConvUNet`，输入通道 3，输出 9 类，Encoder Stage 数 8
- 参数总数：`46,339,361`；Side Head 参数：`66`（`conv.weight [2,32,1,1]` + `conv.bias [2]`）
- Plans/配置：`nnUNetPlansFrom501` / `2d`

加载机制：四组在 `initialize()` 中构建网络后，从快照 `load_state_dict(strict=True)`，并**逐张量** `torch.equal` 复核；任一缺失/多余/形状不符/未生效即抛错终止。优化器与调度器由各组在加载后**独立重新初始化**（不恢复任何历史优化器状态）。

> 注：`.pth` 内部另存 `content_sha256`（上表参数内容哈希）。因文件哈希无法嵌入自身字节，Trainer 加载时以张量内容哈希做自校验，报告同时给出文件级 SHA256 供人工比对。

## 5. 确定性保障

实现层面的控制（在 `trainer.py`）：

- **种子**：Python `random` / NumPy / Torch / CUDA 统一置 seed（`HET_SIDE_SEED`，默认 42）。
- **cuDNN**：`deterministic=True`、`benchmark=False`、`allow_tf32=False`；`cuda.matmul.allow_tf32=False`。
- **确定性算子**：`torch.use_deterministic_algorithms(True, warn_only=True)`；`CUBLAS_WORKSPACE_CONFIG=:4096:8`。
- **关闭 `torch.compile`**：`_do_i_compile()` 返回 False，规避图缓存/后台线程改变随机流。
- **单线程增强**：`get_dataloaders()` 用 `SingleThreadedAugmenter`（无预取、无 worker 进程）。
- **逐 step 重播种**：每个训练 batch 前 `reseed_for_batch(batch_seed, epoch, iteration)`，种子由 `(batch_seed, epoch, iteration)` 唯一确定；四组因此消费**相同病例顺序 + 相同增强随机序列**。
- **对抗 nnU-Net 覆写**：官方 `run_training()` 在 `initialize()` 之后会置 `cudnn.benchmark=True`，本类在 `run_training()`/`train_step()`/`_run_train_step()` 内再次强制 `deterministic=True/benchmark=False`。
- **环境**：脚本导出 `PYTHONHASHSEED=42`、`OMP/MKL/OPENBLAS_NUM_THREADS=1`、`nnUNet_n_proc_DA=0`、`nnUNet_compile=0`。

CPU 验证（`/tmp` 脚本，已删）：

- 四组各 `initialize()` 后，`network.state_dict()` 逐张量与 A 组比较 **全部一致**（bad=[]）。
- `random.seed(999); np.seed(999); torch.manual_seed(999)` 后调用 `fixed_training_batch` 构造诊断 Batch，返回后三套 RNG 状态**完整复原**（`RNG_RESTORED=True`）。
- 相同 `(batch_seed, epoch, iteration)` 在两组 Trainer 上采样得到**相同 case 顺序**（`keys=['mid_0494','mid_0653','mid_0657','mid_0182','mid_0674']`）。
- 构造 Batch 前后所有参数逐张量不变（`params_unchanged=True`）。

**确定性局限（须写入 C-2b 结论）**：`warn_only=True` 是有意选择——若某个 CUDA 算子缺少确定性实现，会告警而非崩溃，此时该算子路径的**逐比特复现不保证**。真正的位级可复现性需在 C-2b Smoke 中用实际 GPU 日志确认无相关告警，本阶段 CPU 静态检查无法替代。`fold_all` 下 `tr_keys == val_keys`（nnU-Net `do_split()`），验证集即训练集，属既有协议，未改动。

## 6. 梯度监测（固定诊断 Batch）

触发 Epoch（1 基）：`10, 25, 50, 100, 300`。每次用**独立诊断 loader**（`make_diagnostic_loader`，全新 `nnUNetDataLoader`）构造固定 Batch，**不推进真实训练 loader**，因此不改变训练数据顺序。

每个监测点使用 2 个固定诊断 Batch（seed = `batch_seed + 7000 + index`），记录：

- `L_seg`、`L_side`、加权 `side_weight * L_side`
- Encoder 全局：`‖∇L_seg‖`、`‖∇L_side‖`、`‖∇(w·L_side)‖`、合成范数、比值 `w‖∇L_side‖/‖∇L_seg‖`、余弦相似度
- **Stage 0–7** 分层：各自的 `seg_norm`、`side_norm`、`weighted_side_norm`、`cosine`、张量数
- Side Head：各参数组梯度范数
- 有效监督：`valid_cases`、`valid_pixels`、`left_pixels`、`right_pixels`、`batch_keys`

安全保证：`torch.autograd.grad(...)` 分别求两组梯度，**不调用 `backward()`/optimizer/scheduler**；进入前克隆全部参数、退出后逐张量 `torch.equal` 校验，变更即抛错；`net.train(was_training)` 复原训练/评估标志；诊断前后 RNG 复原；结束后 `empty_cache()`。结果追加到各结果目录 `gradient_monitor.jsonl`。

Stage 映射（依据真实 Encoder 结构）：`encoder.stages.{i}`（i=0…7），每 Stage 8 个张量（`convs.*.conv` + `norm` 成对），Encoder 唯一张量共 **64** 个；`unique_encoder_parameters()` 按 `id(param)` 去重，避免共享/别名重复统计。侧头 `side_head.*` 单独归组。

## 7. 优化器 / Side Head weight_decay

`configure_optimizers()`：按参数名把参数分为 backbone 与 `side_head.` 两组；backbone 用 `weight_decay=self.weight_decay`（=3e-5），**Side Head 固定 `weight_decay=0.0`**；统一 SGD（`lr=1e-2, momentum=0.99, nesterov=True`）+ `PolyLRScheduler`（300 epoch）。CPU 验证：四组优化器分组均为 `[(148 params, 3e-05), (2 params, 0.0)]`。

## 8. 统一配置核对（CPU）

四组除 `side_weight` 外完全一致：`num_epochs=300`、`batch=5`、`lr=1e-2`、`wd=3e-5`、`oversample=0.33`、`250 train / 50 val iter`、`compile=False`。`CONFIG_ONLY_WEIGHT_DIFFERS=True`。

## 9. Trainer 发现与启动

`recursive_find_trainer_class_by_name(...)`（设 `nnUNet_extTrainer=$PWD/experiments`）可解析全部四个类，`side_weight` 分别为 `0.0 / 0.05 / 0.1 / 0.2`。启动脚本 `scripts/53_...sh` 校验快照存在、拒绝覆盖已有 `checkpoint_final.pth`、写 `seed_manifest.json`（快照哈希 + seed + cudnn 设置）、单臂失败时记录真实退出码并中止。

## 10. 遗留与风险

1. `warn_only=True` 的位级可复现性需在 C-2b 实际 GPU 日志确认（见 §5）。
2. 本阶段仅 CPU 静态验证，未验证 GPU 上 `autocast` 下 `autograd.grad` 数值稳定性；须在 C-2b 用真实 GPU 跑一次诊断确认无 NaN。
3. 诊断 Batch 走训练增强管线（与原训练一致），非「无增强验证式」Batch；这保留了真实训练分布，但诊断值随 Batch 内容波动，报告应以批量中位数为主。

## 11. 下一步

进入 **C-2b Smoke**：在 GPU 上对一组做极短步数前向/反传 + 一次监测触发，确认无 NaN、无确定性算子告警、参数量与快照一致、监测 JSON 正常落盘。**本轮结束，等待批准启动 C-2b，不自动开始训练。**
