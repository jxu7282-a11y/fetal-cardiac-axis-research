# ID6-ACM-1：Controlled Fold-0 Experiment（B2 / B2-Finetune / B2+ID6-ACM）

**日期：** 2026-12-21
**性质：** Fold-0 受控训练 + 同一镜像 TTA 评价。未启动五折、未做参数搜索/变体/质量门控；未修改 GT / Fold / Manifest / 原始 B2 checkpoint / 历史代码与报告；未执行 Git 操作。
**唯一新增正式报告：** 本文件。
**代码与配置：**
- 模块：`experiments/HET_ID6_ACM/network.py`（`ID6ACM`、`PlainConvUNetID6ACM`）
- 训练器：`experiments/HET_ID6_ACM/trainer.py`（`nnUNetTrainer_ID6ACMFinetune`、`nnUNetTrainer_HETID6ACM`）
- 启动脚本：`scripts/60_train_id6_acm_fold0.sh`
- 训练输出：`local/id6_acm_fold0/results_nnunet/Dataset501_EarlyRetroCardiac/`
- 训练日志：`local/id6_acm_fold0/logs/b2_finetune_fold0.log`、`b2_acm_fold0.log`

---

## 1. 实验配置

| 项目 | 设置 |
|---|---|
| 基线 checkpoint | `local/het_psm_merged/early_finetune/results_nnunet/.../nnUNetTrainer_HETPSMEarly__nnUNetPlans__2d/fold_0/checkpoint_best.pth`（SHA256 `dfca8dcc…cb36f`，epoch 300，EMA 0.93402） |
| 分组 | A Original B2（不训练）；B B2-Finetune（全网络续训）；C B2+ID6-ACM（全网络续训 + ACM） |
| Fold | Fold 0（`splits_final.json`：496 train / 125 val） |
| 训练协议 | 50 epoch；SGD lr=1e-2、momentum 0.99、wd 3e-5、PolyLR；nnU-Net Deep Supervision（7 尺度）；stock loss；bs=5；patch 768×768；`nnUNet_n_proc_DA=0` |
| 随机性 | `HET_EARLY_SEED=42`；`HET_EARLY_BATCH_SEED=1042`；`PYTHONHASHSEED=42`；每个 epoch 开始时重新 seed（`42*10000+epoch`），dataloader 与全局 RNG 同步，B/C 样本顺序与增强一致 |
| ACM 结构 | `Conv1x1(32→32)` → ReLU → `DWConv3x3 d=2` → ReLU → `DWConv3x3 d=4` → ReLU → Gate `1x1→1 Sigmoid` × Evidence `1x1→1`（输出层零初始化）；仅 `out[0][:,6:7] += Δ6`；1,762 参数；10 个新 tensor |
| 推理 | 三组均使用相同镜像 TTA（`nnUNetv2_predict`，不传 `--disable_tta`，logit 域 2-轴镜像融合），`checkpoint_best.pth` |
| 评价 UID | Internal Fold-0 125；Multicenter 442；Prospective 411（共 1,474） |

**实现核验：** B2 396 个 tensor 严格加载；零初始化时 ACM 输出与 B2 逐元素一致（max abs diff 0.0，7 个 DS 尺度类别 0–5 不变）；训练后 ACM 权重非零。B2 作为 Original 基线时使用同一 `checkpoint_best.pth`。

**训练完整性说明：** 首次启动后为修正 RNG 公平性曾重新启动，但旧进程未按预期退出，导致两个进程在一段时间内并发写入同一目录。经 `epoch_start_timestamps` 与日志逐 epoch 比对，保存的 `checkpoint_best.pth` 的 50 个 epoch 时间戳与确定性运行日志 **50/50 完全一致**（非旧进程产物），故本报告采用该组 checkpoint。旧进程残留日志已移除。B2 在训练终点与 best 权重完全相同（epoch 300，权重最大差 0.0）。

**Checkpoint：**

| 组 | 路径 | SHA256 前 32 位 | epoch | best EMA |
|---|---|---:|---:|---:|
| B2 (Original) | `.../nnUNetTrainer_HETPSMEarly__nnUNetPlans__2d/fold_0/checkpoint_best.pth` | `dfca8dcc9d72a51eac2373641bdb89e0` | 300 | 0.93402 |
| B2-Finetune | `.../nnUNetTrainer_ID6ACMFinetune__nnUNetPlans__2d/fold_0/checkpoint_best.pth` | `970a752b442d3bcf651c662c7073cfd2` | 49 | 0.93044 |
| B2+ID6-ACM | `.../nnUNetTrainer_HETID6ACM__nnUNetPlans__2d/fold_0/checkpoint_best.pth` | `0d76a2f700e6a07ff851a8847857fed3` | 49 | 0.92865 |

---

## 2. 评价口径

- **ID6 指标：** Dice、Precision、Recall（全图，类别 6）；GT 背景（label 0）中的 ID6 FP 面积（阈值无关的总像素）；Pred ID6 多连通分量率（8-连通）。
- **远端假阳性定义：** 严格复用 `reports/ID6_topology_component_audit_v1.md`：8-连通的 Pred ID6 非最大分量中，与 GT ID6 重叠为 0 的分量。已在旧预测上复现审计给出的病例数（Internal 9、Multicenter 33、Prospective 1）。
- **其他类别：** ID1–ID5 Dice。
- **下游测量：** Reference B0（最大 ID6 质心 → 最大 ID1 质心）为主终点；Reference M3（复用 `scripts/51_het_m3_multiscale_joint_eval.py` 的冻结实现与 Fold-0 以外训练 GT 先验）为补充。
- **统计：** 同病例配对；Bootstrap 10,000 次，seed=42；报告 ΔMAE 及 95% CI。

**评价校准：** 本管线在 B2 Fold-0 上与历史 TTA 结果逐例一致（ID1–ID6 Dice 最大差 0.0；Reference 误差最大差 4.4e-16），与历史 no-TTA B2 也一致（2.2612°）。TTA 本身改变了外部 B2 的 Reference MAE（no-TTA 2.904° → TTA 3.122°）；因此本轮所有对比均在**同一 TTA 口径**内进行，不可与历史 no-TTA 数值直接混比。

---

## 3. 核心结果

### 3.1 ID6 分割与远端假阳性

| 队列 | 组 | n | ID6 Dice | Precision | Recall | FP_bg 中位 | 远端 FP 均值(px) | 远端 FP P95 | 远端 FP 病例率 | 多分量率 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Internal | B2 | 125 | 0.9638 | 0.9635 | 0.9644 | 917 | 0.0 | 0.0 | 0.0% (0) | 0.8% |
| Internal | FT | 125 | 0.9630 | 0.9626 | 0.9636 | 919 | 0.5 | 0.0 | 0.8% (1) | 0.8% |
| Internal | ACM | 125 | 0.9621 | 0.9618 | 0.9627 | 1084 | 0.0 | 0.0 | 0.8% (1) | 1.6% |
| Multicenter | B2 | 442 | 0.9456 | 0.9368 | 0.9587 | 2998 | 1898.6 | 814.3 | 8.14% (36) | 9.50% |
| Multicenter | FT | 442 | 0.9458 | 0.9372 | 0.9585 | 2886 | 1729.1 | 38.6 | 7.01% (31) | 8.14% |
| Multicenter | ACM | 442 | 0.9444 | 0.9367 | 0.9564 | 3086 | **2893.9** | **2217.7** | 7.47% (33) | 8.60% |
| Prospective | B2 | 411 | 0.9569 | 0.9529 | 0.9614 | 1019 | 0.0 | 0.0 | 0.0% (0) | 0.2% |
| Prospective | FT | 411 | 0.9557 | 0.9513 | 0.9605 | 1079 | 0.2 | 0.0 | 0.24% (1) | 1.0% |
| Prospective | ACM | 411 | 0.9550 | 0.9510 | 0.9595 | 1165 | 0.2 | 0.0 | 0.97% (4) | 1.0% |

**配对 Bootstrap（ACM − FT，10,000 次，seed=42）：**

| 队列 | ID6 Dice Δ | ID6 Recall Δ | FP_bg Δ | 远端 FP 面积 Δ |
|---|---:|---:|---:|---:|
| Internal (125) | −0.0009 [−0.0013, −0.0005] | −0.0009 [−0.0015, −0.0003] | +94.4 [+46.0, +141.9] | −0.51 [−1.58, +0.05] |
| Multicenter (442) | −0.0014 [−0.0023, −0.0007] | −0.0021 [−0.0030, −0.0014] | +280.2 [−31.0, +626.8] | **+1164.7 [+197.6, +2488.2]** |
| Prospective (411) | −0.0007 [−0.0009, −0.0004] | −0.0010 [−0.0014, −0.0006] | +76.6 [+48.4, +103.1] | +0.05 [−0.41, +0.50] |

**关键观察：**
- **ACM 没有减少远端 ID6 假阳性。** 在唯一有大量远端 FP 的 Multicenter，远端 FP 面积反而 **+1164.7 px**（CI 不含 0）；均值由 1729 升到 2894，P95 由 38.6 升到 2217.7。病例数 31→33，多分量率 8.1%→8.6%，均未改善。
- 这种均值上升由少数大面积假阳性岛驱动（8 例 ACM 增加 ≥1.2 万 px，其中 2 例增加 ≥10 万 px）；绝大多数病例（401/442）两种方法远端 FP 均为 0。
- **ID6 整体轻微变差，Recall 同步下降：** Multicenter Dice −0.0014、Recall −0.0021；Internal/Prospective 同样为负且 CI 不含 0。没有出现"Precision 提升但 Recall 不变"的理想模式。
- B2-Finetune 相对 B2：Multicenter 远端 FP 病例 36→31、FP_bg 均值 −485（CI 不含 0）、Dice 持平；提示**继续训练本身有轻微副作用改善**，但幅度很小，方向与 ACM 相反。ACM 相对 Original B2 在 Multicenter 的 ID6 Dice 也略差（−0.0012 [−0.0023,−0.0002]）。

### 3.2 其他类别保护（ID1–ID5 Dice）

| 队列 | 组 | ID1 | ID2 | ID3 | ID4 | ID5 |
|---|---|---:|---:|---:|---:|---:|
| Internal | B2 | 0.9110 | 0.8899 | 0.9235 | 0.9667 | 0.9596 |
| Internal | FT | 0.9105 | 0.8856 | 0.9240 | 0.9638 | 0.9574 |
| Internal | ACM | 0.9091 | 0.8825 | 0.9227 | 0.9635 | 0.9563 |
| Multicenter | B2 | 0.8914 | 0.8725 | 0.9011 | 0.9542 | 0.9469 |
| Multicenter | FT | 0.8907 | 0.8761 | 0.8999 | 0.9530 | 0.9436 |
| Multicenter | ACM | 0.8918 | 0.8711 | 0.8953 | 0.9522 | 0.9424 |
| Prospective | B2 | 0.8904 | 0.8886 | 0.9063 | 0.9654 | 0.9629 |
| Prospective | FT | 0.8893 | 0.8835 | 0.9023 | 0.9633 | 0.9610 |
| Prospective | ACM | 0.8892 | 0.8818 | 0.9023 | 0.9624 | 0.9597 |

**配对 Δ（ACM − FT）：** Multicenter ID3 −0.0045 [−0.0101, −0.0003]；Internal ID2 −0.0031 [−0.0078, +0.0003]；其余类别差异均在 0.005 以内。**没有明显的大幅类别损害，但也没有任何类别获益；多数点估计为轻微负向。** ACM 对 ID3 有统计显著的小幅负迁移（Multicenter）。

### 3.3 下游测量：Reference B0（主终点）与 M3（补充）

| 队列 | 组 | n(有效) | B0 MAE | B0 MedAE | B0 P95 | B0 >5° | B0 >10° | M3 MAE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Internal | B2 | 124 | 2.2611 | 1.7128 | 6.5131 | 8.8% | 0.0% | 2.2846 |
| Internal | FT | 124 | 2.3287 | 1.8117 | 6.0729 | 8.0% | 0.8% | 2.3287 |
| Internal | ACM | 124 | 2.3726 | 1.8623 | 6.2912 | 8.0% | 0.8% | 2.3726 |
| Multicenter | B2 | 442 | 3.7376 | 2.4622 | 7.5112 | 17.0% | 2.0% | 3.2584 |
| Multicenter | FT | 442 | 3.6809 | 2.6639 | 7.2842 | 18.1% | 2.5% | 3.2700 |
| Multicenter | ACM | 442 | 3.5438 | 2.5888 | 6.9462 | 17.4% | 2.0% | **3.0499** |
| Prospective | B2 | 411 | 2.4594 | 2.1763 | 5.5955 | 9.7% | 0.5% | 2.4931 |
| Prospective | FT | 411 | 2.5141 | 2.3262 | 5.7718 | 10.0% | 0.5% | 2.5141 |
| Prospective | ACM | 411 | 2.4924 | 2.1980 | 5.8907 | 10.0% | 0.2% | 2.4924 |

（Internal 的 1 例无效为 `card_0102`：ID1 预测为 0 像素，三组一致。）

**配对 Δ（ACM − FT，10,000 次 Bootstrap，seed=42）：**

| 队列 | Reference B0 ΔMAE | Reference M3 ΔMAE |
|---|---:|---:|
| Internal (124) | +0.0439 [−0.0324, +0.1221] | +0.0439 [−0.0305, +0.1180] |
| Multicenter (442) | −0.1370 [−0.6494, +0.3123] | −0.2202 [−0.5733, +0.0343] |
| Prospective (411) | −0.0217 [−0.0765, +0.0319] | −0.0217 [−0.0760, +0.0319] |
| External 853 | −0.0815 [−0.3371, +0.1518] | −0.1245 [−0.3124, +0.0098] |

**所有队列的 Reference ΔMAE 的 95% CI 均跨 0。** Multicenter 点估计略偏向改善（B0 −0.137°、M3 −0.220°），但完全被尾部病例波动主导（改善 217 例 / 恶化 225 例，中位差 +0.014°），不构成可靠改善。M3 与 B0 的结论一致。

---

## 4. 主要判断（对照任务第 6 节）

1. **ACM 是否真正减少 ID6 远端假阳性？** **否。** Multicenter（唯一有系统远端 FP 的队列）远端 FP 面积 ACM 比 FT 高 +1164.7 px（CI [+197.6, +2488.2]），P95 由 38.6→2217.7；病例数 31→33。
2. **是否优于单纯继续训练？** **否。** ACM 相对 FT 在三个队列的 ID6 Dice、Recall 均为负（CI 不含 0），Precision 无改善；仅远端 FP 的尾部显著变差。
3. **是否保持 ID6 Recall？** **否。** 三个队列 Recall 均显著下降（−0.0009 至 −0.0021）。
4. **是否损害其他类别？** **无大幅损害，但无获益。** Multicenter ID3 轻微显著下降（−0.0045），其余变化在 ±0.005 内；ID5 在三个队列均轻微负向。
5. **是否改善 Reference B0？** **否（未达统计支持）。** 所有队列 CI 跨 0；External 853 点估计 −0.082°，不显著。
6. **是否值得进入五折验证？** **否。**

---

## 5. 结论与后续

**判定：NO-GO。**

ID6-ACM 在 Fold-0 上没有实现其核心假设：它既未减少远端 ID6 假阳性（反而是均值和 P95 显著变差），也未在保持 Recall 的前提下改善 Precision，且下游 Reference 测量无统计支持改善。ACM 相对 B2-Finetune 的差异不足以支持五折扩展。本轮也未发现"ACM 只在某队列有效"的证据。

**建议：** 停止该 ID6-ACM 架构路线，不扩展五折；若继续 ID6 远端假阳性研究，应回到机制问题（为什么远端大岛在低分辨率全局特征下仍被预测为 ID6，而非特征层门控不足），并优先考虑对 2D 全局空间先验的结构性建模，而不是继续堆叠局部空洞卷积门控。

**已清理：** 临时预测、脚本与中间评价文件均在 `/tmp`，评价完成后已清理。
