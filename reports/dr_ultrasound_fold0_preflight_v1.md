# DR-ULTRASOUND Fold 0 预检与启动审计 v1

- 日期：2026-12-28
- 仓库：`/data5/xjx/zaoyun/data/project1`
- 分支：`main`
- 本地 HEAD / 远端跟踪基线：`275c1cb51293ed247bda6e042d127f32782c6968`
- 范围：本轮只执行最新证据更新要求的状态保护、模型谱系核验、GPU 检查、增强覆盖审计、ID4/ID5 类别竞争 CPU 预检，并在通过后启动单变量 DR-ULTRASOUND Fold 0 筛查。未访问 Multicenter 442 或 Prospective 411。

## 1. GitHub、历史证据与工作区状态

- 本地 `main` 与 `origin/main` 均指向 `275c1cb51293ed247bda6e042d127f32782c6968`，该提交新增 `reports/sel_l_card_feature_space_audit_v1.md` 与 `scripts/75_sel_l_card_feature_space_audit.py`。
- 已读取最新 Card-oriented feature audit 结论：SEL-L 两折 Card MAE 方向不一致，联合 `Δ=-0.03970°`，95% CI `[-0.15994, +0.07383]`，n=246，改善/恶化 128/118；ID4/ID5 Probe 改善未稳定转化为 AUPRC、空间定位或 Card MAE 改善。因此继续维持 **SEL-L / 当前 Encoder 迁移机制 NO-GO**，不开展 SEL-L 延长训练、新 Stage 搜索或同机制改名实验。
- 本轮尝试 `git fetch origin`，但沙箱下 `.git/FETCH_HEAD` 为只读，fetch 失败；因此不宣称已完成新的远端抓取。可核验事实为：用户提供的最新远端基线、本地 `origin/main` 跟踪引用与本地 HEAD 三者一致。
- 工作区存在其他 Codex 任务未提交文件，包括 `docs/project/03_EXPERIMENT_LOG.md`、`docs/project/README_项目文档索引.md`、`reports/experiment_archive_index_v1.md`、`docs/project/08_EVALUATION_PROTOCOL.md` 及未跟踪的 `experiments/SEL_ENC/` 等。本轮未修改、未暂存、未提交这些文件。
- `experiments/SEL_ENC/` 当前未纳入 Git；本轮新增 DR 代码不导入该目录，避免形成不可复现依赖。
- 因 `reports/experiment_archive_index_v1.md` 已存在其他任务未提交修改，本轮未追加索引，避免混入其他任务文件。

## 2. Fold 2–4 训练与后处理保护状态

- Fold 2–4 的 E0-R 与 SEL-L 原定 300 Epoch 训练均已完成且 `END ... rc=0`：
  - Fold 2：SEL-L 09:10 完成；E0-R 09:33 完成。
  - Fold 3：E0-R 10:14 完成；SEL-L 10:33 完成。
  - Fold 4：SEL-L 16:26 完成；E0-R 16:46 完成。
- `local/sel_enc_f2_f4/evaluation/checkpoint_audit.json` 显示 `all_init_sha_match=true`、`all_training_done=true`、`all_end_rc_zero=true`、`all_strict_load_ok=true`。
- 后处理流水线已完成 Fold 2–4 的 `checkpoint_best.pth` no-TTA 预测与病例级评价；随后在五折汇总分析阶段因 NaN 不能序列化为 JSON 而失败：`FIVEFOLD_ANALYSIS_FAILED`（`ValueError: Out of range float values are not JSON compliant: nan`）。
- 本轮未修改该流水线、未重启、未修复、未覆盖其日志/预测/评价，也未中断任何训练。Fold 2–4 的既有产物保持原样。
- Fold 4 训练完成后，后处理流水线曾独占 GPU 4 与 GPU 7；DR 启动前已确认该流水线不再占用 GPU，且 DR 仍避开 GPU 4/7。

## 3. 模型谱系与 checkpoint 完整性

### 3.1 角色区分

| 角色 | 模型/来源 | 用途 | 关键身份 |
|---|---|---|---|
| 中孕源域模型 | HET-Merged | 中孕源域参考；不是早孕主干初始化 | `checkpoint_final.pth`，SHA256 `6ef6e64089a8575a05625623a685c021709730b349e898e1d04a6e8ea01edeb6` |
| 早孕目标域基线 | E0-R | 本轮 DR 的正确初始化与对照基线 | 初始化快照 `local/sel_enc_f0/init/e0r_init_v1.pth`，文件 SHA256 `e479c9cfb1a6c90b2a00105823136b67b6593e9ce40fd0329a338c45d3142f72`，内容 SHA256 `605f41273d039e4f7883e6fa8753f0970785ba00009cf05d043beba7a6c690a4`；`arm=E0R`、`stage_indices=[]` |
| 早孕迁移候选 | SEL-L | 仅作为历史 NO-GO 结论；本轮不训练 | 初始化内容 SHA256 `a3d2a034c0fec8df42a6b0e7361a73c7f3fc69e267de8d671b0877d90da13de1`；`stage_indices=[0,1,2]` |

DR 实验只使用 E0-R 快照，不使用 HET-Merged 权重作为早孕主干初始化。DR Trainer 在加载时同时校验 payload 的 `content_sha256` 和重算的张量内容 SHA256，必须等于 `605f41273d039e4f7883e6fa8753f0970785ba00009cf05d043beba7a6c690a4`。

### 3.2 早孕分析 checkpoint SHA256

| 模型 | Fold | 文件 | SHA256 |
|---|---:|---|---|
| E0-R | 0 | `checkpoint_best.pth` | `b0daf6818d9d26dd422b80990f2d127b05234705b6237ea8730122c63a94f4a0` |
| SEL-L | 0 | `checkpoint_best.pth` | `f59b834a6cc7618b4d88d2ddc09a74d4c18091835802d87a4ba45430ba172324` |
| E0-R | 1 | `checkpoint_best.pth` | `b040b992848a872660b75cf9ee92c2c53e6a094fe19bd0bd328a245da0873967` |
| SEL-L | 1 | `checkpoint_best.pth` | `74b19cd9ede9d07095332e6df41b84cad8c0470374630b21eb3f46b07ed77064` |

### 3.3 架构与输入兼容性

- 早孕 Dataset501 与中孕源 Dataset507 均使用 2D `PlainConvUNet`，8 个 Stage，Stage 通道 `[32,64,128,256,512,512,512,512]`，stride `[1,2,2,2,2,2,2,2]`，输入 3 通道；早孕为 7 类输出，中孕源为 9 类输出。
- 最新 Card feature audit 已确认三组 Encoder 结构、输入通道和类别语义兼容；本轮 DR 只从 E0-R 快照出发，不涉及跨源结构转换。

## 4. GPU 与资源审计

- 机器实际有 8 张 NVIDIA H20-3e，单卡显存 143,771 MiB。
- 启动前进行了至少两次间隔超过 30 秒的 `nvidia-smi` 检查，记录型号、UUID、显存、利用率与进程。
- 启动前最后一次全卡状态：

| GPU | 显存占用 | 利用率 | 说明 |
|---:|---:|---:|---|
| 0 | 953 MiB | 0% | 仅共享 worker |
| 1 | 36,196 MiB | 21% | 其他任务占用，避开 |
| 2 | 333 MiB | 0% | 仅共享 worker |
| 3 | 331 MiB | 0% | 空闲 |
| 4 | 337 MiB | 0% | 保留给既有 SEL-ENC 流水线，避开 |
| 5 | 331 MiB | 0% | 仅共享 `pilot.gpu_worker`，选为本轮单卡 |
| 6 | 341 MiB | 0% | 空闲 |
| 7 | 333 MiB | 0% | 保留给既有 SEL-ENC 流水线，避开 |

- 共享 `pilot.gpu_worker`（PID 3725961）在各卡占用约 320 MiB（GPU 0 约 936 MiB）；未终止、未干扰。GPU 1 上另有其他任务进程（约 35.9 GiB），未抢占。
- 本轮项目任务启动前 GPU 占用为 0 张（仅其他用户/共享 worker）；启动 DR 后项目任务合计占用 1 张 GPU（物理 GPU 5，UUID `GPU-7e06d3e5-053f-20cc-6a48-244f5b29c78d`），严格低于用户授权的 4 张上限。
- 启动后核验：GPU 5 显存约 6,236 MiB、利用率 58%，DR 进程 PID 3871002 使用 5,900 MiB；无冲突。

## 5. 现有增强覆盖审计

实际检查 nnU-Net 2.8.1 `nnUNetTrainer.get_training_transforms` 与 Dataset501 配置，而非仅依据文档：

### 5.1 已有增强

| 机制 | 当前配置 |
|---|---|
| 几何空间变换 | `SpatialTransform`：p_elastic_deform=0；rotation p=0.2、范围 `(-π, π)`；scaling p=0.2、范围 `0.7–1.4` |
| 镜像 | `MirrorTransform`，允许轴 `(0, 1)` |
| 高斯噪声 | p=0.1，`noise_variance=(0, 0.1)`，三通道同步 |
| 高斯模糊 | p=0.2，`blur_sigma=(0.5, 1.0)` |
| 全局亮度 | p=0.15，乘性范围 `0.75–1.25` |
| 全局对比度 | p=0.15，范围 `0.75–1.25`，保留范围 |
| 低分辨率模拟 | p=0.25，scale `0.5–1.0` |
| Gamma | p=0.1 反相、p=0.3 非反相，gamma `0.7–1.5` |

### 5.2 未被现有增强覆盖的超声成像机制

- 空间相关、信号依赖的乘性超声斑点（speckle）。
- 沿图像纵向的平滑深度增益变化（TGC 类）与平滑局部增益不均匀。
- 区域性声影衰减带。

因此 DR-ULTRASOUND 只追加上述三类图像域变换，不重复几何、全局亮度/对比度、Gamma、模糊、噪声或低分辨率增强。

## 6. ID4/ID5 类别竞争 CPU 预检

本轮以已有 Fold 0/1 预测与 GT 做 CPU-only 审计，未运行模型推理。所有统计只输出聚合值，不输出病例标识。

### 6.1 GT 几何关系

- Fold 0/1 验证集共 249 个唯一病例：ID4 与 ID5 在 4-neighbor 意义下直接接触仅 4/249（1.61%）；全部 621 个 Retrospective 病例中仅 11/621（1.77%）。
- ID4 与 ID5 的最小像素距离中位数为 9 px（249 例验证集与 621 例 Retrospective 均相同）。
- ID4 与 ID6 直接相邻的病例为 249/249（100%）；ID5 与 ID6 直接相邻也为 249/249（100%）。

### 6.2 已有预测的混淆方向

| 模型/Fold | ID4→ID5（占 GT ID4） | ID5→ID4（占 GT ID5） | ID4→ID6（占 GT ID4） | ID5→ID6（占 GT ID5） | 心-胸边界预测为 ID6 | 质心混淆（ID4/ID5 例数） |
|---|---:|---:|---:|---:|---:|---:|
| E0-R F0 | 0.018% | 0.072% | 3.136% | 2.941% | 28.9% | 0 / 0 |
| SEL-L F0 | 0.015% | 0.094% | 2.704% | 3.057% | 28.2% | 0 / 0 |
| E0-R F1 | 0.601% | 0.109% | 2.967% | 3.660% | 28.6% | 1 / 0 |
| SEL-L F1 | 0.658% | 0.450% | 2.854% | 3.648% | 29.8% | 2 / 0 |

### 6.3 决策

- ID4 与 ID5 在解剖上几乎不直接接触，预测中的左右心直接互混也很小（最高 0.658%），质心混淆仅 0–2 例。
- 主要边界竞争发生在 ID4/ID5 与 ID6 胸腔之间：约 2.7–3.7% 的心脏 GT 面积被预测为 ID6，心-胸边界像素中 28.2–29.8% 被预测为 ID6。
- 因此，**局部对称 ID4↔ID5 Pairwise Loss：NO-GO**。不存在足够的真实局部左右心竞争证据；若后续研究 ID4/ID5 与 ID6 的边界竞争，它属于 Reference/胸腔上下文问题，不能宣称为 Card 优化。本轮不实现 Pairwise Loss。

## 7. DR-ULTRASOUND 实验决策与冻结配置

### 7.1 决策

- **GO：启动 DR-ULTRASOUND Fold 0 单变量筛查。**
- 依据：SEL-L 当前机制已为 NO-GO；Domain Randomization 是最新证据更新中的第一优先级候选；现有 nnU-Net 默认增强确实缺少超声斑点、深度/局部增益与声影机制；本轮 DR 从真实 E0-R 训练流程与 E0-R 初始化快照出发，只改变训练期图像增强。
- 本轮 DR 是独立单变量实验，不混入 Stage 搜索、Side Head、Decoder、Loss、后处理或外部数据。

### 7.2 对照与初始化

- 对照臂：既有 E0-R Fold 0（`nnUNetTrainer_SELE0R`，`checkpoint_best.pth` SHA256 `b0daf6818d9d26dd422b80990f2d127b05234705b6237ea8730122c63a94f4a0`）。
- 实验臂：`nnUNetTrainer_E0R_DR`，从同一 E0-R 初始化快照出发。
- 除追加三类 DR 变换外，初始化、损失、优化器、调度器、batch、patch、随机种子与确定性层保持一致。

### 7.3 冻结训练配置

| 项目 | 值 |
|---|---|
| Dataset / configuration / fold | Dataset501_EarlyRetroCardiac / 2d / Fold 0 |
| Epoch | 300（日志 Epoch 0–299） |
| Batch size / patch | 5 / 768×768 |
| 优化器 | SGD，initial_lr=0.01，momentum=0.99，nesterov=true，weight_decay=3e-5 |
| Scheduler | PolyLRScheduler，随 300 Epoch 预算衰减 |
| Loss | nnU-Net 默认 DC+CE + deep supervision |
| Seed / batch seed | 42 / 1042 |
| 确定性 | 单线程 augmenter，逐 step reseed，deterministic cuDNN，`torch.compile=0` |
| 初始化内容 SHA256 | `605f41273d039e4f7883e6fa8753f0970785ba00009cf05d043beba7a6c690a4` |

### 7.4 冻结 DR 变换

| 变换 | 概率 | 参数 | 约束 |
|---|---:|---|---|
| `UltrasoundSpeckleTransform` | 0.5 | sigma 0.8–1.8 px；strength 0.15–0.35 | 空间相关、信号依赖、对数正态乘性场；三通道共享；背景 floor 保持；field clamp `[0.5, 2.0]` |
| `DepthGainTransform` | 0.5 | slope -0.20–0.20；局部场强度 0–0.25；sigma 0.15–0.35 × 图像短边 | 图像纵向平滑增益 + 平滑局部增益；背景 floor 保持；gain clamp `[0.5, 1.5]` |
| `AcousticShadowTransform` | 0.3 | attenuation 0.20–0.45；带宽 5–12% 宽度；倾角 ±10°；起始深度 0–35% | 平滑纵向衰减带；背景 floor 保持 |

三类变换均为 image-only，不改变 segmentation；相同种子下可复现。`DepthGainTransform` 的“深度”指当前 2D 图像纵向轴，不假定固定解剖方位。

### 7.5 预注册评价与门控

- 主模型：`checkpoint_best.pth`；no-TTA；沿用既有冻结 M3 + multi-scale 评价流水线。
- 主要终点：Card MAE、Full Angle MAE、ID4 Dice、ID5 Dice、ID4/ID5 AUPRC、ID4/ID5 Recall/Precision、ID4/ID5 质心定位误差、Cross-overlap、左右心质心混淆率、严重测量失败病例。
- 次要终点：Reference MAE、Mean Dice、ID6 Dice、ID1 Dice、HD95。
- 统计：相同 UID 配对；病例级 Bootstrap 10,000 次；seed=42；95% CI；报告改善/恶化病例数；按预注册检验家族做 BH 校正。
- 评价必须同时报告原始 Epoch 300 预算基线，不单独挑选有利 Epoch 或阈值。
- 门控：先完成 Fold 0 筛查；只有 Fold 0 出现 Card/Full 与 ID4/ID5 的同向、连贯改善且无明确退化时，才进行 Fold 1 配对复现。Fold 2–4 不因本轮 DR 改动而调整。

## 8. 实际启动状态

- 启动脚本：`scripts/76_train_dr_ultrasound_fold0.sh`。
- 输出目录：`local/dr_ultrasound_f0/`（日志、PID、状态与 checkpoint 均在 gitignored 的 `local/` 下）。
- 启动时间：2026-12-28 17:40:59。
- 绑定 GPU：物理 GPU 5，UUID `GPU-7e06d3e5-053f-20cc-6a48-244f5b29c78d`；启动前脚本再次校验 UUID，并拒绝除共享 `pilot.gpu_worker` 外的未知计算进程。
- 实际状态：脚本 PID 3870878，训练子进程 PID 3871002；状态 `RUNNING`；17:41:05 完成 E0-R 快照 SHA 校验并进入 Epoch 0，17:45:05 进入 Epoch 2，训练持续运行。
- 启动前已确认目标输出目录不存在历史 checkpoint，脚本拒绝覆盖非空日志或已有 checkpoint。

## 9. 验证记录

- CPU 单元测试：`experiments/DR_ULTRASOUND/tests/test_dr_transforms.py` 共 9 项全部通过，覆盖形状/有限值/零参数恒等/背景 floor/共享通道/确定性/不改变分割/Trainer 继承与单变量覆盖。
- 真实预处理器 batch 冒烟：成功构造 `nnUNetTrainer_E0R_DR`，加载并校验 E0-R 快照，读取 Dataset501 Fold 0 的 496 训练 / 125 验证 split；取得真实 batch `(5,3,768,768)`，7 级 deep supervision target 值域 `0..6`，图像有限，Epoch=300、batch=5。
- nnU-Net 外部 Trainer 发现测试：`nnUNetTrainer_E0R_DR` 可从 `$nnUNet_extTrainer` 正确发现。
- 启动脚本通过 `bash -n` 语法检查。

## 10. 限制与缺失数据

- `git fetch origin` 因 `.git/FETCH_HEAD` 只读失败，未能独立刷新远端引用；本报告不声称已实时确认远端最新提交。
- 既有 SEL-ENC 五折汇总流水线在分析阶段因 NaN JSON 序列化失败；本轮不修改该流水线，Fold 2–4 的完整五折汇总结论仍缺失。
- DR 变换参数为预注册的工程域随机化范围，并非由设备配对元数据拟合的精确物理模型；其价值必须由配对临床指标检验。
- 本报告生成时 DR Fold 0 仍在训练，尚无训练完成后的性能结果；不得预判 DR 有效。
- 未读取或使用任何外部测试队列数据；未执行模型推理；未修改 GT、Fold、Manifest、checkpoint 或其他任务文件。

## 11. 本轮文件与提交范围

- 新增：`experiments/DR_ULTRASOUND/__init__.py`
- 新增：`experiments/DR_ULTRASOUND/trainer.py`
- 新增：`experiments/DR_ULTRASOUND/transforms.py`
- 新增：`experiments/DR_ULTRASOUND/config_v1.json`
- 新增：`experiments/DR_ULTRASOUND/tests/__init__.py`
- 新增：`experiments/DR_ULTRASOUND/tests/test_dr_transforms.py`
- 新增：`scripts/76_train_dr_ultrasound_fold0.sh`
- 新增：`reports/dr_ultrasound_fold0_preflight_v1.md`

以上文件与本报告作为同一独立 commit 提交；不执行 `git push`。未暂存其他 Codex 任务文件或 `experiments/SEL_ENC/`。
