# HET-Merged Side Head 早孕迁移 S2 真实数据 GPU Smoke 报告 v1

日期：2026-12-17
性质：真实 Fold 0 数据的 GPU forward/backward Smoke；**未训练、未推理、未调用 `optimizer.step()`、未保存 checkpoint、未使用 Git**。
依据：`reports/het_merged_sidehead_transfer_S0_protocol_v1.md`、`reports/het_merged_sidehead_transfer_S1_implementation_v1.md`。
实现冻结：`experiments/HET_MERGED_SIDEHEAD_TRANSFER/`（本轮只读，未修改任何文件）。

## 1. 结论

**READY。** A/B/C 三组在真实早孕 Fold 0 数据上均完成 forward/backward：主网络初始化逐张量一致，C 组仅加载 66 个 Side Head 参数，主输出 7 类、Side 输出 2 类，ID4→左 / ID5→右映射正确，Loss 与梯度有限无 NaN/Inf，B/C 的 Side Head 与共享 Decoder 均有有效梯度，Side Head 不改变主分割输出，AMP 数值稳定；运行前后参数/buffer 与中孕 checkpoint 哈希均无持久改变。可进入正式训练立项（待人工批准）。

## 2. GPU 环境与保护

- 环境：`NVIDIA H20-3e`，驱动 535.216.03，CUDA 12.2，PyTorch 2.7.1+cu118。沙箱内 NVML 不可用，故在沙箱外只读查询并运行。
- 设备：`CUDA_VISIBLE_DEVICES=3`（Smoke 前 index 3 仅占用 1123 MiB / 143771 MiB，剩余显存最多）。未干扰其他进程。
- 峰值显存：约 5650 MiB（batch=5，patch 768×768）。
- C-3b：运行前只读确认其训练仍在进行（W010 结果目录 17:xx 仍更新），**未访问/修改其代码、checkpoint、结果目录**。
- 中孕 checkpoint SHA256 运行前/后一致：`a5cf00307d36d95aae47e5b68131172ee7aeb5d6de98a40316bc420146c35d56`，与 S0/S1 一致。

## 3. 输入核对

- `Dataset501_EarlyRetroCardiac`，configuration `2d`，patch `[768,768]`，batch_size 5。
- Fold 0 划分（`splits_final.json`）：496 train / 125 val，与 C-3b 一致。
- 真实 Fold 0 训练 DataLoader：每个 arm 各取 2 个 batch。逐 bit 校验 A/B/C 三个 DataLoader 在同一 `reseed_for_batch(seed,0,it)` 下产出的 `data` 与 `target` **完全一致**（`BATCH0/1_IDENTICAL_ACROSS_DATALOADERS = True`）。
- 真实 GT 标签集 `{0,1,2,3,4,5,6}`；batch0 中 ID4=17175 px、ID5=17440 px，可用于 Side Loss。

## 4. 逐项检查结果

| # | 检查项 | 结果 |
|---|---|---|
| 1 | A/B/C 主网络初始化逐张量一致 | **通过**：官方 `main_network_content_sha256` 三组均为 `dccc4682d672e473c21e9c0f3b0f497acab4faa6bde19fb96bd12aa736bb5494`；全 state_dict（含 encoder）逐键相等 |
| 2 | C 仅加载 66 个 Side Head 参数 | **通过**：`side_head.conv.weight(2,32,1,1)`+`bias(2,)`=66 参数，逐值等于 W010 checkpoint；B 的 Side Head 与 C 不同 |
| 3 | 主输出 7 类、Side 输出 2 类 | **通过**：主输出深监督列表 7 个尺度 `[7×768,7×384,…,7×12]`；Side `(5,2,768,768)` |
| 4 | ID4→左、ID5→右 | **通过**：`valid_cases=5`、`valid_pixels≈34615/34102`（与 batch 中 ID4/ID5 像素一致），其余标签忽略 |
| 5 | Loss 有限、梯度无 NaN/Inf | **通过**：A seg≈1.989/1.983；B total≈2.133/2.127（side≈1.446/1.434）；C total≈2.216/2.200（side≈2.268/2.168）；`nonfinite_grads=0` |
| 6 | B/C Side Head 与共享 Decoder 均有有效梯度 | **通过**：Side Head 梯度有限非零（B≈0.0053/0.0043，C≈0.0090/0.0086）；Decoder 82 张量梯度均有限非零 |
| 7 | Side Head 不改变主分割输出 | **通过**：`forward` 与 `forward_with_side` 的主输出逐元素相等 |
| 8 | AMP 数值稳定 | **通过**：官方配置 `autocast(enabled=True)`+GradScaler，scale=65536，两步均无溢出/NaN |

## 5. 保护性核对

- 仅 forward/backward：Smoke 脚本使用临时 GradScaler 并**从不调用** `scaler.step()`/`scaler.update()`/`optimizer.step()`。
- 运行前后 C 组网络全部参数逐张量不变（`PARAMS_UNCHANGED_NO_STEP=True`）；buffers 变化数 **0**。
- 中孕 checkpoint 文件 SHA256 运行后一致（未写入）。
- 结果目录指向 `/tmp`，未写入项目；C-3b 结果目录未被触碰。

## 6. 观察项（非阻断）

- 训练反向传播后，`decoder.seg_layers.0.weight/bias` 两个参数梯度为 `None`（`missing_grads=2`）。**该现象在纯 A 基线（无 Side Head）中完全相同**，属 nnUNet 深监督既有行为，与 Side Head 无关，不影响本轮判定。
- 与 C-2c/C-3b 已知一致：`nll_loss2d` CUDA 无确定性实现（`torch.use_deterministic_algorithms(warn_only=True)` 仅告警），确定性仅具统计意义。
- 遗留待人工批准项沿用 S0/S1：`λ_early=0.10` 仍为候选值。

## 7. 最终判断

**READY**：A/B/C 三组在真实 Fold 0 GPU 上 forward/backward 全部通过，接口、初始化、标签映射、Loss、梯度与 AMP 均符合 S0/S1 约定，且无持久副作用。可在人工批准后进入正式训练。本轮结束，不自动启动训练。
