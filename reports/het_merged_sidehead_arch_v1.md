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
