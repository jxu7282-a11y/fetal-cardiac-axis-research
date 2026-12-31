# HET-Merged 中孕 SideHead 架构消融 → Stage 0–2 迁移 → 外部评价 v1

**日期：** 2026-12-30（进行中）
**状态：** 三个中孕源全部完成（Spatial val Dice 0.97241 / Multi-scale 0.97332 / W010 复用）；Spatial 早孕 Stage 0–2 五折已完成；Multi-scale 早孕 5 折 + Baseline 早孕 4 折（Fold 1 复用 SEL_L stagewise）正在运行。
**范围：** 固定非架构变量的中孕 SideHead 架构消融；早孕仅迁移 Encoder Stage 0–2（Stage 3–7 用 E0-R 初始化）；不重复训练 ACRAN/REF-AXIS 任务，不触碰其他任务文件。
**代码：** `experiments/HET_MERGED_SIDEHEAD_ARCH_V1/`；启动脚本：`scripts/87_train_het_sidehead_arch_mid.sh`

---

## 1. 研究问题与固定协议

**问题：** 不同的中孕辅助解剖预测头（SideHead）结构是否会改变共享 Encoder 学到的特征，并影响其迁移到早孕后的 Card / Reference / Full Angle 测量？

**固定变量（与历史 W010 完全一致）：**
- Dataset507 中孕 890 例；材质语义与编码不变（ID1/2 左，ID3/4 右；其余忽略）。
- 网络：PlainConvUNet（8 stage，32→512）+ 1×1/新 SideHead；同一初始化快照 `het_merged_init_v1.pth`（SHA `1812e189…e7c2`）的 backbone 权重；seed 42 / batch seed 1042；相同增强、优化器、LR、300 epoch、checkpoint 选择；`HET_SIDE_SEED=42`、`HET_SIDE_BATCH_SEED=1042`、`PYTHONHASHSEED=42`、`nnUNet_n_proc_DA=0`、`nnUNet_compile=0`。
- SideLoss：`masked_side_bce`，**λ = 0.10**（固定，不扫描）。
- 唯一变化：`side_head` 结构。

**早孕迁移（本轮新增、固定）：**
- **仅迁移 Encoder Stage 0–2**（来自对应中孕模型 checkpoint 的 `encoder.stages.0..2`）；
- Encoder Stage 3–7 用 **E0-R** 初始化（E0-R snapshot `e0r_init_v1.pth`，SHA `e479c9cf…2f72`，content `605f4127…90a4`）；
- 早孕 Decoder / 7 类主分割头重新初始化（与 E0-R 相同）；
- **不加载中孕 SideHead，不使用早孕 SideLoss**（`hasattr(net,'side_head')` 断言为 False）；
- 不迁移中孕 Decoder / 分割头；不改变早孕网络结构、数据划分与训练预算（300 epoch）。
- 固定做 5 折（Fold 0–4）；正式评价沿用既有协议。

## 2. 历史边界与排重

- 已有：1×1 Conv2d(32→2) SideHead（66 参数）→ 历史 W010（`nnUNetTrainer_HETMergedSideW010`，λ=0.10，SHA `a5cf0030…c35d56`）。
- C-2c/C-3d：SideLoss 权重（λ）扫描已做，不重复。
- 早孕 S4 A/B/C 添加早孕 SideHead —— NO-GO，不重复。
- 中孕 SideHead 作为 Teacher 的跨域左右分类 T1 —— NO-GO，不重复。
- 本轮唯一新增：**中孕 SideHead 结构本身**（Spatial / Multi-scale）；不改变 λ、不改变早孕网络结构。
- 无既有实现冲突（`SpatialSideHead` / `MultiScaleSideHead` 全仓检索无匹配）。

## 3. 三个实验组（A/B/C）

| 组 | SideHead 结构 | 参数量（SideHead） | 说明 |
|---|---|---:|---|
| A（baseline，复用 W010） | `1×1 Conv2d(32→2)` | 66 | 历史 W010（`nnUNetTrainer_HETMergedSideW010`）直接复用，不重训 |
| B（spatial） | `3×3 Conv(32→32) → BatchNorm → ReLU → 1×1 Conv(32→2)`，作用于最后 decoder stage 特征 | 9,378 | 局部空间关系建模 |
| C（multiscale） | 最后 3 个 decoder stage（32/64/128 ch）各 1×1 投影到 32 → 对齐到最高分辨率 → concat(96) → `3×3 Conv(96→32) → BN → ReLU → 1×1 Conv(32→2)` | 35,074 | 多尺度解剖特征融合（**真多尺度**：来自 `decoder.stages[-1]/[-2]/[-3]`，channel = 32/64/128） |

- 端到端总参数量：baseline `46,339,361`；Spatial `46,348,673`；Multi-scale `46,374,369`（差异仅在 side_head）。
- `encoder.*` / `decoder.*` 的 state_dict 键与 baseline 完全一致（预检验证）。

## 4. CPU 预检（< 10 分钟，全部通过）

`local/het_merged_sidehead_arch_v1/preflight.json`：

| 检查 | 结果 |
|---|---|
| 输出尺寸 | Spatial / Multi-scale side logits `[B,2,H,W]` 与最后 decoder stage 同分辨率（256×256 冒烟） |
| Backbone 键一致性 | 两新架构的 `encoder/decoder` 键集合与 baseline 完全一致 |
| 初始化快照兼容 | 非 `side_head.*` 的 snapshot 键与两新架构完全匹配；backbone 逐张量相等 |
| SideHead 初始化确定性 | 相同 seed 两次构建完全一致（CPU 采样后拷贝到 device） |
| forward/backward | `masked_side_bce` 有限；side_head 梯度有限；encoder 梯度有限 |
| `forward_with_side` 不改分割输出 | 与 `forward` 输出逐元素一致 |
| Stage 0–2 迁移（用 W010） | `transfer_encoder_stages(..., (0,1,2))` 迁移 `287,904` 参数；早孕网络无 `side_head` 键；7 类头 |
| 数据集 | Dataset507 890 例 |

单元测试：`experiments/HET_MERGED_SIDEHEAD_ARCH_V1/tests/test_side_heads.py` 7/7 PASS（参数计数 66/9,378/35,074、形状、多尺度必需 stage、确定性初始化等）。

## 5. 训练启动记录（2026-12-30 15:15）

| 臂 | Trainer | GPU | GPU UUID | PID（python） | 日志 | 当前进度 |
|---|---|---|---|---|---|---|
| Spatial | `nnUNetTrainer_HETArchSideSpatial` | 0 | `GPU-e218fed1-6696-2014-07db-e5f15807647c` | `3518829`（启动器 3518810） | `local/het_merged_sidehead_arch_v1/logs/mid_spatial.nohup.log` | 15:46 Epoch 20，84.5 s/epoch |
| Multi-scale | `nnUNetTrainer_HETArchSideMultiScale` | 1 | `GPU-f4174f4f-a1b7-c88b-1eea-e8ec6688ecf3` | `3518827`（启动器 3518811） | `local/het_merged_sidehead_arch_v1/logs/mid_multiscale.nohup.log` | 15:46 Epoch 12，137 s/epoch |

- 预计完成：Spatial ≈ 7.0 h（约 22:50）；Multi-scale ≈ 11.4 h（次日 03:15）。
- GPU 使用：本项目当前 2 张（GPU 0/1），每卡 1 个本项目实验；未超 4 张上限；未干扰他人任务（GPU 4 为他人 lhw 28 GB/100% 任务）。
- **事故与处置（已记录）：** 因沙箱内 `ps` 看不到宿主机进程，15:30 误判前次训练已死，用 `screen` 重复启动了同一实验约 7 分钟（3569320/3569326 两个 python 进程）；发现后立即 `screen -S … -X quit` 并 `kill -9` 重复进程。原始进程未受影响；重复进程在 fold 目录留下 `training_log_*_15_30_08.txt` 与 `gradient_monitor.jsonl` 追加记录；`checkpoint_best.pth` 已被原始进程于 15:39/15:38 重写并可 `torch.load`（Spatial epoch 15、MultiScale epoch 9）。
- 后续 `ps` 检查必须使用升级权限（宿主机视角），避免再次误判。

## 6. 早孕 Stage 0–2 迁移（训练完成后执行）

已实现 `experiments/HET_MERGED_SIDEHEAD_ARCH_V1/early_trainer.py`：
- `nnUNetTrainer_HETArchEarlyW010S02`（baseline，E0-R init + W010 stage 0–2）
- `nnUNetTrainer_HETArchEarlySpatialS02`
- `nnUNetTrainer_HETArchEarlyMultiScaleS02`
- 逻辑：严格加载 E0-R snapshot → 校验 source SHA256 → `transfer_encoder_stages(net, source, (0,1,2))` → 断言无 side_head 且初始化被改变。

**尚需：** 待两个中孕 checkpoint 完成后，把它们的 SHA256 写入 `config.py` 的 `NEW_MID_SOURCES`（当前为 `pending`，early trainer 会拒绝 `pending`），再按 Fold 0–4 启动（早孕 300 epoch ≈ 6.7 h/fold；需按轮次逐一排队并在 4 GPU 上限内调度）。

## 7. 下一步（按顺序）

1. 监控两个中孕训练至 300 epoch 完成（`tail -f` 日志；确认 `checkpoint_final.pth` 存在、记录 SHA256）。
2. 将两个 checkpoint 的 SHA256 冻结进 `config.py`。
3. 早孕 Stage 0–2 迁移 5 折训练（每臂 5 fold；baseline 可用 W010-S02 结果复用）。
4. 五折 OOF 评价（Card / Reference / Full Angle；配对 Bootstrap 10,000 / seed 42；BH 校正）；外部评价按既有协议。

## 8. 文件清单

| 文件 | 说明 |
|---|---|
| `experiments/HET_MERGED_SIDEHEAD_ARCH_V1/{config,side_heads,network,trainer,early_trainer,preflight}.py` | 实验实现 |
| `experiments/HET_MERGED_SIDEHEAD_ARCH_V1/tests/test_side_heads.py` | 单元测试 |
| `scripts/87_train_het_sidehead_arch_mid.sh` | 中孕启动脚本 |
| `local/het_merged_sidehead_arch_v1/` | 结果、日志、checkpoint（gitignored） |

---

## 9. 2026-12-30 22:47 早孕 Stage 0–2 迁移启动（Spatial）

**Spatial 中孕训练完成：** `exit=0`，300 epoch，`Mean Validation Dice 0.9724123947585768`；
checkpoint：`local/het_merged_sidehead_arch_v1/results_nnunet/Dataset507_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890/nnUNetTrainer_HETArchSideSpatial__nnUNetPlansFrom501__2d/fold_all/checkpoint_final.pth`，
SHA256 `ac4ef2295b38a4e6b1a3a5fd296c0bf6cb81e696b1700e191ebd649ce4ad477b`（已冻结进 `config.py`）。

**早孕 Stage 0–2 迁移（spatial）已启动**（`nnUNetTrainer_HETArchEarlySpatialS02`）：

- 初始化日志：`HET SideHead-Arch early init: arm=E0R source=SPATIAL source_sha256=ac4ef229… stages=[0, 1, 2] transferred_params=287904 content_sha256=7f163b96…`
- 迁移内容：仅 Encoder Stage 0–2（287,904 参数）；Stage 3–7 与 decoder/7 类头来自 E0-R 初始化；无 SideHead、无早孕 SideLoss。
- 运行记录：

| Fold | 启动 | PID | GPU | 速度 | 预计完成 |
|---|---|---|---|---:|---|
| 0 | 22:47 | 973806 | 0 | ~77 s/epoch | ≈05:15 |
| 1 | 23:14 | 1142174 | 2 | — | ≈06:00 |
| 2 | 23:14 | 1142153 | 3 | — | ≈06:00 |
| 3 | 23:24 | 1171142 | 0 | — | ≈07:00 |
| 4 | 23:24 | 1171144 | 2 | — | ≈07:00 |

- 当前项目 GPU 占用：4 张（GPU 0/2/3 早孕 spatial + GPU 1 Multi-scale 中孕），未超 4 张上限。
- **23:24 补齐 Fold 3（GPU 0，PID 1171142）与 Fold 4（GPU 2，PID 1171144）**（新 GPU 规则：总数 ≤4 张、每卡可并行 3 个实验）。5 折均已通过早期初始化校验（`transferred_params=287904`、`content_sha256=7f163b96…`）。
- 20:47→23:24 期间 GPU 分配：GPU 0 = Fold 0 + Fold 3；GPU 2 = Fold 2 + Fold 4；GPU 3 = Fold 1；GPU 1 = Multi-scale 中孕（Epoch ~215，预计 ~02:35 完成）。每卡 ≤2 个本项目实验。

**下一步：**
1. Multi-scale 中孕完成后冻结其 SHA256，按同样 Stage 0–2 方式启动早孕 5 折。
2. Spatial Fold 3/4 启动。
3. 全部完成后做五折 OOF 评价（Card / Reference / Full Angle；配对 Bootstrap / BH）与外部评价。

---

## 10. 2026-12-31：Multi-scale 中孕完成 + 早孕五折与 Baseline 补齐

- **Multi-scale 中孕完成：** `exit=0`，300 epoch，`Mean Validation Dice 0.9733219434709115`；SHA256 `d9457ca47828ef062d12abf0ef272119c5f37c4cdfd66bf16217b79cb2c046a4`（已冻结进 `config.py`）。
- **Spatial 早孕 Stage 0–2 五折全部完成：**

| Fold | Mean Val Dice |
|---|---|
| 0 | 0.93709 |
| 1 | 0.93275 |
| 2 | 0.93527 |
| 3 | 0.93739 |
| 4 | 0.93167 |

- **Multi-scale 早孕 Stage 0–2 Five-fold 启动（11:29）**：GPU 0 = f0+f4；GPU 1 = f1；GPU 2 = f2；GPU 3 = f3；均校验 `source=MULTISCALE`、`stages=[0,1,2]`、`transferred_params=287904`。
- **Baseline 决定（2026-12-31 12:40，用户指示）：改用 SEL-L 五折作为对照**（`nnUNetTrainer_SELL`，中孕源 `6ef6e640…`，Stage 0–2 迁移，5 折齐全、已存在）。此前 12:16 启动的 4 个 W010 baseline 折（Fold 0/2/3/4，`nnUNetTrainer_HETArchEarlyW010S02`）已 **停止并归档** 到 `local/het_merged_sidehead_arch_v1/early_results_nnunet/Dataset501_EarlyRetroCardiac/nnUNetTrainer_HETArchEarlyW010S02__nnUNetPlans__2d_aborted_w010_baseline_20261231/`（各跑约 15 分钟，无 checkpoint_final）。W010+Stage 0–2 的 Fold 1（`nnUNetTrainer_SEL_Abl_W010_S02`）保留但不再作为主对照。
- **对照口径说明（限制）：** SEL-L 的中孕源 `6ef6e640` 与 W010 系列不是同一训练权重（初始化快照/随机流/优化器参数分组不同；见 `reports/sel_l_stagewise_weight_transfer_ablation_v1.md` §2.4）。因此本轮“Spatial/MultiScale vs SEL-L”的比较同时包含 SideHead 结构差异与中孕训练管线差异，结论需按“相对当前最佳早孕迁移基线 SEL-L”的口径解读，不能单独归因于 SideHead 结构。
- **当前 GPU 分配（5 个进程，≤2/卡）：** GPU 0：multiscale f0 + f4；GPU 1：multiscale f1（PID 3167913）；GPU 2：multiscale f2（PID 3167915）；GPU 3：multiscale f3（PID 3167894）。
- 预计 MultiScale 5 折完成：约 18:00（11:29 起，约 6.5 h/折）。
- **下一步：** 完成后统一五折 OOF 评价（A: baseline 1×1 vs B: spatial vs C: multiscale），按 Card / Reference / Full Angle + 配对 Bootstrap + BH，再做外部评价。

---

## 11. 五折 OOF 评价结果（2027-01-01）

**评价设置：** 621 例 Retrospective，严格五折 OOF（每例仅用其外层折模型）；Spatial/MultiScale 使用 `checkpoint_best.pth` + `--disable_tta` 预测（`scripts/89_predict_het_sidehead_arch_fivefold.sh`）→ 10 个预测目录各 621/621 有效。评价脚本 `scripts/90_eval_het_sidehead_arch_fivefold.py`（复用 `scripts/84` 冻结的指标/Bootstrap/BH 函数）；配对 Bootstrap 10,000、seed 42、UID 配对、共同有效分母、BH q 值。

**四臂：** E0-R（早孕基线）、**SEL-L（主对照，中孕源 `6ef6e640`）**、Spatial SideHead（中孕源 `ac4ef229`）、MultiScale SideHead（中孕源 `d9457ca4`）。Card 方法：OBB / Skeleton-mid / Midpoint-TLS；Reference：B0 / Hull。

### 11.1 主要指标（MAE，单位 °）

| 臂 | Card OBB | Card Skeleton-mid | Card TLS | Ref B0 | Ref Hull | Full Skel+B0 | Full Skel+Hull | Full TLS+B0 | Full TLS+Hull | Dice(mean) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E0-R | 3.330 | 2.859 | 2.678 | 2.516 | 2.282 | 3.179 | 3.023 | 3.134 | 2.963 | 0.9319 |
| SEL-L | 3.224 | 2.783 | 2.573 | 2.524 | **2.268** | 3.168 | 2.983 | 3.122 | 2.918 | 0.9320 |
| Spatial | **3.149** | **2.760** | 2.592 | 2.541 | 2.317 | **3.097** | **2.944** | **3.100** | 2.923 | **0.9321** |
| MultiScale | 3.277 | 2.910 | **2.536** | 2.681 | 2.328 | 3.280 | 2.983 | 3.130 | 2.922 | 0.9316 |

MedAE/P95/Acc@5/Acc@7/>10° 见 `local/het_merged_sidehead_arch_v1/evaluation_fivefold/summary.json`；三臂有效预测均 621/621（Midpoint-TLS 有效：E0-R 618、SEL-L 615、Spatial 617、MultiScale 615）。

### 11.2 配对比较（Δ = left − right；负数=left 更好；Bootstrap 10,000 / seed 42 / BH）

**主对照：vs SEL-L（621 例）**

| 比较 | 指标 | Δ | 95% CI | p | q(BH) | 改善/恶化 |
|---|---|---:|---|---:|---:|---|
| Spatial − SEL-L | Card OBB | −0.076 | [−0.318, +0.112] | 0.525 | 0.840 | 279 / 334 |
| Spatial − SEL-L | Card Skeleton-mid | −0.023 | [−0.206, +0.216] | 0.782 | 0.840 | 323 / 298 |
| Spatial − SEL-L | Ref B0 | +0.017 | [−0.055, +0.091] | 0.678 | 0.840 | 328 / 293 |
| Spatial − SEL-L | Ref Hull | +0.049 | [−0.023, +0.125] | 0.198 | 0.840 | 305 / 316 |
| Spatial − SEL-L | Full Skel+B0 | −0.071 | [−0.217, +0.073] | 0.320 | 0.840 | 307 / 314 |
| Spatial − SEL-L | Full Skel+Hull | −0.039 | [−0.182, +0.105] | 0.582 | 0.840 | 301 / 320 |
| Spatial − SEL-L | Full TLS+Hull | −0.020 | [−0.171, +0.120] | 0.800 | 0.840 | 283 / 330 |
| Spatial − SEL-L | Dice mean | +0.0001 | [−0.0011, +0.0013] | 0.840 | 0.840 | 290 / 331 |
| MultiScale − SEL-L | Card OBB | +0.053 | [−0.147, +0.270] | 0.615 | 0.862 | 296 / 318 |
| MultiScale − SEL-L | Card Skeleton-mid | +0.127 | [−0.218, +0.540] | 0.518 | 0.862 | 328 / 293 |
| MultiScale − SEL-L | Card TLS | +0.007 | [−0.150, +0.155] | 0.932 | 1.000 | 299 / 315 |
| MultiScale − SEL-L | Ref B0 | +0.157 | [−0.032, +0.422] | 0.141 | 0.862 | 291 / 330 |
| MultiScale − SEL-L | Ref Hull | +0.060 | [−0.041, +0.173] | 0.270 | 0.862 | 285 / 336 |
| MultiScale − SEL-L | Full Skel+Hull | +0.000 | [−0.223, +0.231] | 1.000 | 1.000 | 341 / 280 |
| MultiScale − SEL-L | Full TLS+Hull | +0.052 | [−0.135, +0.237] | 0.580 | 0.862 | 305 / 309 |
| MultiScale − SEL-L | Dice mean | −0.0003 | [−0.0011, +0.0005] | 0.427 | 0.862 | 296 / 325 |

**其余对照（关键项）：**
- Spatial − E0-R：Full Skel+Hull −0.079 [−0.293, +0.125]（q=0.595）；Ref Hull +0.035（q=0.595）——均不显著。
- MultiScale − E0-R：Full Skel+Hull −0.040 [−0.253, +0.161]（q=0.973）；Ref B0 +0.165（q=0.524）——不显著。
- Spatial − MultiScale：Full Skel+B0 −0.184 [−0.400, −0.002]，p=0.048，**q=0.336**（未过 BH）；Full Skel+Hull −0.039（q=0.824）；Card Skeleton-mid −0.150（q=0.528）——点估计偏向 Spatial，但校正后不显著。
- SEL-L − E0-R：全部不显著（q≥0.935）。

### 11.3 结论

1. **两个新 SideHead 架构均未在五折 OOF 上显著优于 SEL-L 对照**（所有主指标 95% CI 跨 0，BH 校正后 q 全部 > 0.8）。
2. **Spatial SideHead** 点估计方向较好：Card OBB 3.149（vs SEL-L 3.224）、Card Skeleton-mid 2.760（vs 2.783）、Full Skel+B0 3.097（vs 3.168）、Full Skel+Hull 2.944（vs 2.983），但差异均不显著；Reference 略差（Hull 2.317 vs 2.268）。
3. **MultiScale SideHead** 未显示全面优势：Card TLS 最好（2.536）但 Card Skeleton-mid（2.910）与 Reference B0（2.681）差于 SEL-L；无显著改善。
4. **Reference 轴**：Hull 相对 B0 的改善在四臂均一致（E0-R −0.234、SEL-L −0.256、Spatial −0.224、MultiScale −0.353，均为点估计改善），但本轮主问题（SideHead 结构）对 Reference 无显著影响。
5. 结论：**SideHead 结构（Spatial / MultiScale）在当前 621 例五折 OOF 上未能带来统计可靠的早孕测量改善**；Spatial 有弱正向点估计信号，可作为探索性记录，但不支持替换 SEL-L 或宣称新方法有效。

**产物：** `local/het_merged_sidehead_arch_v1/evaluation_fivefold/{case_level.csv, paired_bootstrap.csv, summary.json}`；评估脚本 `scripts/90_eval_het_sidehead_arch_fivefold.py`；预测脚本 `scripts/89_predict_het_sidehead_arch_fivefold.sh`。

---

## 12. 外部数据评价（External 853 = Multicenter 442 + Prospective 411，2027-01-01）

**设置：** Spatial / MultiScale 五折 `checkpoint_best.pth` ensemble + `--disable_tta`（`scripts/91_predict_het_sidehead_arch_external.sh`，两臂各 853/853 有效）；E0-R / SEL-L 复用既有 external 预测。评价脚本 `scripts/92_eval_het_sidehead_arch_external.py`（复用 84/90 冻结函数）：Card（OBB / Skeleton-mid / Midpoint-TLS）× Reference（B0 / Hull）、Full Angle、Dice；配对 Bootstrap 10,000 / seed 42 / BH；医生 Full Angle 对照（D7–D9 与三人共识）。

### 12.1 三队列 MAE（°，Card / Reference / Full）

| 队列 | 臂 | Card OBB | Card Skel | Card TLS | Ref B0 | Ref Hull | Full Skel+B0 | Full Skel+Hull | Full TLS+Hull | Dice |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Multicenter 442** | E0-R | 3.145 | 2.913 | 2.758 | 2.810 | 2.647 | 3.526 | 3.366 | 3.367 | 0.9242 |
| | SEL-L | 3.013 | 2.737 | 2.656 | 3.054 | 2.848 | 3.466 | 3.280 | 3.306 | 0.9250 |
| | Spatial | 3.175 | **2.658** | 2.660 | 3.182 | 2.956 | 3.554 | 3.334 | **3.297** | 0.9255 |
| | MultiScale | 3.068 | 2.735 | 2.764 | **3.009** | **2.781** | 3.520 | 3.297 | 3.472 | **0.9263** |
| **Prospective 411** | E0-R | 2.586 | 2.448 | 2.453 | 2.545 | 2.296 | 3.035 | 2.835 | 2.912 | 0.9320 |
| | SEL-L | 2.599 | **2.377** | 2.504 | 2.551 | 2.297 | **3.002** | **2.796** | 2.917 | 0.9314 |
| | Spatial | 2.568 | 2.550 | 2.504 | 2.565 | 2.304 | 3.096 | 2.881 | 2.937 | 0.9314 |
| | MultiScale | **2.499** | 2.410 | **2.448** | **2.546** | **2.289** | 3.080 | 2.860 | **2.869** | **0.9317** |
| **External 853** | E0-R | 2.876 | 2.689 | 2.610 | 2.682 | 2.478 | 3.289 | 3.110 | 3.146 | 0.9279 |
| | SEL-L | 2.813 | **2.564** | **2.582** | 2.812 | 2.582 | **3.242** | **3.047** | **3.118** | 0.9281 |
| | Spatial | 2.883 | 2.606 | 2.585 | 2.885 | 2.642 | 3.333 | 3.116 | 3.123 | 0.9283 |
| | MultiScale | **2.794** | 2.579 | 2.612 | **2.786** | **2.544** | 3.308 | 3.087 | 3.181 | **0.9289** |

Midpoint-TLS 有效 N（External）：E0-R 844、SEL-L 847、Spatial 850、MultiScale 848（总分母 853）；Card OBB/Skeleton-mid 与 Reference/Full 其余组合均 853/853 有效。

### 12.2 配对比较（External 853；Δ = left − right，负数=left 更好）

**vs SEL-L（主对照）**

| 比较 | 指标 | Δ | 95% CI | p | q(BH) | 改善/恶化 |
|---|---|---:|---|---:|---:|---|
| Spatial − SEL-L | Card OBB | +0.070 | [−0.054, +0.246] | 0.389 | 0.530 | 450 / 379 |
| Spatial − SEL-L | Card Skeleton-mid | +0.042 | [−0.161, +0.308] | 0.776 | 0.776 | 426 / 427 |
| Spatial − SEL-L | Card TLS | −0.012 | [−0.112, +0.115] | 0.774 | 0.776 | 430 / 413 |
| Spatial − SEL-L | Ref B0 | +0.073 | [−0.023, +0.212] | 0.204 | 0.530 | 389 / 464 |
| Spatial − SEL-L | Ref Hull | +0.060 | [−0.040, +0.212] | 0.416 | 0.530 | 418 / 435 |
| Spatial − SEL-L | Full Skel+B0 | +0.091 | [−0.045, +0.251] | 0.220 | 0.530 | 419 / 434 |
| Spatial − SEL-L | Full Skel+Hull | +0.069 | [−0.062, +0.226] | 0.357 | 0.530 | 426 / 427 |
| Spatial − SEL-L | Full TLS+Hull | −0.041 | [−0.134, +0.048] | 0.385 | 0.530 | 411 / 434 |
| Spatial − SEL-L | Dice mean | +0.0003 | [−0.0002, +0.0007] | 0.317 | 0.530 | 425 / 428 |
| MultiScale − SEL-L | Card OBB | −0.019 | [−0.126, +0.118] | 0.702 | 0.863 | 430 / 397 |
| MultiScale − SEL-L | Card Skeleton-mid | +0.015 | [−0.086, +0.144] | 0.863 | 0.863 | 437 / 415 |
| MultiScale − SEL-L | Ref B0 | −0.026 | [−0.216, +0.139] | 0.790 | 0.863 | 436 / 417 |
| MultiScale − SEL-L | Ref Hull | −0.038 | [−0.227, +0.127] | 0.678 | 0.863 | 429 / 424 |
| MultiScale − SEL-L | Full Skel+Hull | +0.040 | [−0.103, +0.214] | 0.663 | 0.863 | 429 / 424 |
| MultiScale − SEL-L | Full TLS+Hull | +0.026 | [−0.093, +0.172] | 0.731 | 0.863 | 416 / 429 |
| MultiScale − SEL-L | Dice mean | +0.0008 | [+0.0000, +0.0016] | 0.049 | 0.683 | 457 / 396 |

**其余（External，关键项）**
- Spatial − E0-R：Ref Hull +0.164 [0.009, 0.378]（q=0.092）；Full Skel+Hull +0.006（q=0.985）。
- MultiScale − E0-R：Card Skel −0.110（q=0.431）；Ref Hull +0.066（q=0.481）；Full Skel+Hull −0.024（q=0.802）。
- SEL-L − E0-R：Card Skeleton-mid −0.126 [−0.236, −0.019]（p<0.05，q=0.139）；Full Skel+Hull −0.063（q=0.429）。
- Spatial − MultiScale：均不显著（q≥0.53）。

### 12.3 医生对照（External 853，Full Angle；Δ = AI − 医生，负=AI 更好）

| 组合 | vs D7 | vs D8 | vs D9 | vs 三医生个体均值 | vs 三人共识 |
|---|---|---|---|---|---|
| SEL-L + Skeleton-mid + B0 | −0.305 (p=.012) | −0.229 (p=.070) | −0.261 (p=.032) | −0.265 (p=.009) | +0.344 (p=.0008) |
| SEL-L + Skeleton-mid + Hull | −0.500 (p=.0002) | −0.425 (p=.0004) | −0.457 (p=.0002) | −0.461 (p=.0002) | +0.149 (p=.154) |
| Spatial + Skeleton-mid + Hull | −0.431 (p=.003) | −0.356 (p=.010) | −0.388 (p=.005) | −0.392 (p=.003) | +0.218 (p=.065) |
| MultiScale + Skeleton-mid + Hull | −0.460 (p=.002) | −0.385 (p=.008) | −0.417 (p=.006) | −0.421 (p=.002) | +0.189 (p=.119) |
| Spatial + Midpoint-TLS + Hull | −0.418 | −0.342 | −0.379 | −0.380 | +0.232 (p=.025) |
| MultiScale + Midpoint-TLS + Hull | −0.358 | −0.280 | −0.323 | −0.320 | +0.293 (p=.017) |

### 12.4 外部结论

1. **两个新 SideHead 架构在 External 853 上均未显著优于 SEL-L**：全部主指标 95% CI 跨 0，BH 后 q 均 > 0.5。与内部五折方向不一致（内部 Spatial 点估计更好；外部 Spatial 点估计略差）。
2. **MultiScale** 外部点估计略好：Card OBB 2.794（最好）、Ref B0 2.786、Ref Hull 2.544（最好）、Dice 0.9289（+0.0008，原始 p=0.049，但 q=0.683 不显著）；但 Full Angle 仍差于 SEL-L（Skel+Hull 3.087 vs 3.047，不显著）。
3. **Spatial** 外部整体略差于 SEL-L（Card OBB +0.070、Ref Hull +0.060、Full Skel+Hull +0.069，均不显著）；仅 Card Skeleton-mid 在 Multicenter 队列点估计最好（2.658）。
4. **SEL-L 仍是目前外部 Full Angle 最佳组合**（Skeleton-mid + Hull = 3.047；SEL-L vs E0-R 的 Card Skeleton-mid −0.126，原始 p<0.05、q=0.139）。
5. **医生对照**：SEL-L + Skeleton-mid + Hull 与三人共识差异 +0.149（不显著），为最佳；Spatial/MultiScale 略差但仍不显著优于共识；B0 版本显著劣于共识（+0.344）。
6. 结论：**SideHead 结构改变（Spatial / MultiScale）在外部 853 上同样未带来统计可靠收益**；不替换 SEL-L，保留为探索性记录。

**产物：** `local/het_merged_sidehead_arch_v1/external_preds/{spatial,multiscale}_ensemble_best_notta/`（各 853 PNG）；`local/het_merged_sidehead_arch_v1/evaluation_external/{case_level_external.csv, paired_bootstrap_external.csv, summary.json}`；脚本 `scripts/91_predict_het_sidehead_arch_external.sh`、`scripts/92_eval_het_sidehead_arch_external.py`。
