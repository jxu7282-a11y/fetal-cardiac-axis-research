# 跨孕周胸腔知识迁移：四路线并行实验可行性审计 v1

## 1. 审计范围与冻结约束

- 本轮只读；未训练、未推理、未使用 GPU、未改代码/GT/Fold/Manifest/checkpoint、未执行 Git 操作。
- 标签语义固定：早孕 ID6=胸腔；中孕 ID6∪ID8=胸腔正类，其余类别和背景为负类；不把 ID8 当背景。
- 数据固定：中孕 Dataset507 890 例（内部编码 0–8，正式 ID8 已在 Dataset507 合并进内部 6；正式 9 在内部 8）；早孕 Dataset501 621 例，沿用正式 5 折（Fold 0：125 验证/496 训练）。
- 统一协议：中孕预训练 300 epoch；早孕适配沿用 E0/E3 的 300 epoch、2D PlainConvUNet、batch 5、patch 768×768、SGD(0.01/0.99)、PolyLR、DC+CE（含 deep supervision）、nnUNet 默认增强、seed=42 和同 UID 配对 Bootstrap 10,000 次。历史 E0、E3-Merged、HET-Merged 直接复用，不重训。

## 2. 历史查重与本轮新增价值

历史材料核对：`reports/cross_gestational_thoracic_pretraining_history_audit_v1.md`、`reports/ID6_HNFP_parallel_experiments_v1.md`、`reports/ID6_anatomy_context_fold0_experiment_v1.md`、`reports/ID6_topology_component_audit_v1.md`、`reports/het_merged_sideloss_stageC3a_readiness_v1.md`。

- **B1（中孕多类别语义预训练→早孕适配）**：已被 E1-Merged/E3-Merged/HET-PSM/HET-Merged 覆盖，NO-GO，不重复。
- **B2（二分类胸腔预训练）**：尚未做过；历史中孕训练均为多类别，R1-B 是 3 类（背景/胸椎/胸腔）而非二分类。具备新增价值。
- **B2-SDF**：未做。已有 ID6 后处理/边界实验不属于预训练阶段距离场辅助任务。
- **B2-AWCL**：未做跨病例像素级监督对比预训练；历史 PNE 是冻结早孕 B2 上的局部后训练头（fold-0 内像素对比，NO-GO），不是中孕胸腔预训练特征的监督对比学习，不能等价。
- **B2-Proto**：历史 FPR 仅在冻结早孕 B2 的最后解码特征上使用折内正负原型（EMA），未做中孕→早孕跨孕周胸腔原型对齐；C3a 迁移明确要求不加载 Side Head，但原型对齐属于新辅助训练目标而非 Side Head，需隔离主模型 RNG 与权重初始化。因此具有表格差异。
- **潜在重复风险**：若 B2 只保留二分类 CE 而不改变 encoder 的迁移协议，必须与 E3-Merged 的类别数差异、R1-B 的多类竞争严格区分；四条路线必须共享同一初始化与数据顺序，否则比较无效。

## 3. 现有实现接口核查

| 检查项 | 实测事实 | 对四路线的影响 |
|---|---|---|
| 网络 | `dynamic_network_architectures.architectures.unet.PlainConvUNet`；输入 3 通道 RGB；8 stages，features `[32,64,128,256,512,512,512,512]`；2D 卷积、InstanceNorm2d、LeakyReLU；decoder 输出 7 类（早孕）或 1/2 类（中孕 pretrain） | A/B/SDF 可直接用同一 Encoder；C/D 需在 Encoder 中间层加投影头或原型损失，不改变主干结构 |
| 数据与标签 | Dataset507 已把正式 ID8 合并进内部 ID6，去重 890 例；Dataset501 621 例，官方 `splits_final.json` 为固定 5 折，Fold 0 验证 125 例 | B2 无需改原始 GT/标签映射；只需训练时构造目标：内部 ID6 及原正式 ID8 已合并为胸腔正类 |
| 训练入口 | E0/E3/HET 复用 nnU-Net `nnUNetTrainer` + `nnUNetDataLoader`；E3 用专用 `src/nnunet_ext/...E3EncoderOnly.py::transfer_encoder_weights` 仅加载 encoder，decoder/head 重初始化 | B2/B2-SDF/B2-AWCL 的预训练应先产出 encoder-only checkpoint；D 的 prototype 损失需挂到早孕适配 trainer 的 train_step/loss hook，不改变数据加载 |
| 数据增强 | nnU-Net `SpatialTransform` 对 image/segmentation 同步几何增强；但 SDF 不是离散标签，不能自动随 segmentation 变换，必须在同一增强随机流下对 SDF 做同参数重采样/重算 | **B2-SDF 高危**：若直接预生成 SDF 并在后续随机旋转/缩放后使用，标签会与图像错位；需自定义同步 transform 或每 batch 对增强后 mask 重新计算 SDF |
| RNG | 历史 PNE 证实 `torch.randperm` 会扰动 nnU-Net 全局 RNG，导致增强流分叉；`HET_ID6_HNFP/trainer.py` 用独立 `np.random.RandomState(seed*10000+epoch+7)` 纠正 | 四路线的采样、投影、原型更新必须使用独立 RNG；不得消耗全局 torch/numpy RNG，否则破坏公平增强流 |
| GPU/显存 | 本机 `nvidia-smi` 当前不可用（驱动通信失败），仅有 `/proc/driver/nvidia/gpus/*` 设备节点；无法确认实时占用、显存空闲量和运行进程 | 并行安排必须按“先探测空闲卡再启动”执行；当前审计不能声称 GPU 0/3 可用或空闲 |
| 迁移兼容性 | 中孕 9 类 Decoder 与早孕 7 类 Decoder 不能直接加载；E3 已定义 encoder-only 迁移，64 个唯一 encoder 张量/256 state-dict entries | 四路线均只迁 encoder，且必须逐张量核对；D 的 prototype 头不迁移 |

## 4. 四条路线逐项可行性

### A. B2：Binary Thorax Pretraining

**可行，最低风险。**

- 中孕改造：新建独立 Dataset（建议 Dataset508，不修改 503/507）或 dataset 映射，将内部胸腔（正式 ID6+ID8）映射为 1，其余为 0；不改原始 GT；按 890 例、300 epoch、E3 同款 `PlainConvUNet` 训练二分类。
- 需修改/新增：Dataset 构造与 dataset.json、二分类 trainer（Loss 可沿用 nnU-Net BCE/CE；最稳妥为 2-channel CE + deep supervision）、encoder-only 导出/校验脚本。
- 迁移：用 E3 的 encoder transfer 逻辑加载 encoder；早孕 decoder/7 类头从同一 seed 新初始化；早孕全网络 300 epoch。
- 预期成本：中孕预训练约 300 epoch 单卡；早孕 Fold 0 每折 300 epoch；显存与 E3 同量级（batch 5, 768²，2D PlainConvUNet）。
- 方法差异：纯二分类监督，不与心脏/胸椎/肋骨竞争，直接对应早孕 ID6。
- 主要风险：二分类任务可能只学胸腔轮廓而丢失早孕需要的多类别上下文；中孕与早孕图像域差异；早期 ID6 本身已有 99.99% 主连通域统计，但预测远端假阳性仍可能受训练目标影响。

### B. B2-SDF：Shape-aware Pretraining

**有条件可行，不能直接复用官方增强。**

- 目标：共享 Encoder + 二分类分割头 + 距离场回归辅助头；SDF 由二分类胸腔 mask 计算（归一化固定，如 signed distance / 最大距离或固定像素尺度，需在实现前冻结，不调参）。
- 需修改/新增：在 trainer 的 `train_step` 前构造 SDF；关键问题是增强同步：nnU-Net 的 `SpatialTransform` 只对 image/seg 同步，不会自动变换 SDF。可行方案是给 DataLoader/transform 增加自定义同步 SDF 通道，或先对增强后的 `segmentation` 在 GPU/CPU 上重算 SDF（会改变训练计算图但无数据泄漏）。后者每个 batch 重算 768² 距离变换成本高但可实现；前者需改 batchgenerators 外部代码，不推荐。
- 迁移：仅保留 Encoder 到早孕；辅助 SDF 头不迁移。
- 成本：二分类头 + 一个 SDF 回归分支，显存约增加 5–15%（小于单层高分辨率头）；若每 batch 重算 SDF，CPU/GPU 额外开销明显。
- 方法差异：显式加入连续距离形状监督，理论上能约束胸腔边界/远端孤岛，但当前没有历史证据证明其能改善早孕 Card/Reference。
- 关键阻断：当前 `nnUNetDataLoader.generate_train_batch` 的 `transforms` 只返回 image/segmentation；未实现 SDF 同步变换。必须先做 CPU smoke 验证“图像/分割/SDF 在同一随机旋转缩放后几何一致”，否则不能进入训练。

### C. B2-AWCL：Anatomy-aware Contrastive Learning

**有条件可行，工程风险最高，需限制采样规模。**

- 目标：在 B2 二分类监督 + 中孕 encoder 中间特征上增加像素级监督对比；正样本来自同一病例内胸腔像素（以及不同病例的胸腔特征），负样本为非胸腔特征；在中间层（例如 Stage 4/5，特征分辨率约 48²/24²）加投影头；训练后移除投影头。
- 需修改/新增：在 PlainConvUNet 增加 forward hook 取中间特征；投影 MLP（如 1×1 conv → 16/32 维）；自定义 contrastive loss（InfoNCE 或 supervised contrastive）；每 batch 的像素采样器（固定 max pixels/batch，类别平衡）；独立 RNG。
- 跨病例正负样本：官方 batch=5，每 batch 最多 5 个病例；不可能把所有病例的特征放入同一对比矩阵。可行做法是正样本=胸腔像素（同一病例不同位置 + batch 内不同病例），负样本=非胸腔/背景像素，使用 batch 内对比（如 256–1024 个抽样像素），禁止全像素两两矩阵。若强制跨 batch 病例级正样本，需要额外 memory bank/队列，复杂度显著上升，不建议本轮实现。
- 显存：中间层 32–64 通道 × 采样 512–1024 像素的投影/相似度矩阵仅数 MB；主要显存仍是现有 768² backbone。若在 768² 层做像素两两对比会爆炸，绝不可行。
- 方法差异：利用像素级对比结构，不直接改变分割头；但历史 PNE 已证明该机制在早孕冻结 B2 上 NO-GO，因此只能作为“中孕预训练阶段”的新假设，不能预期重现 PNE。

### D. B2-Proto：Cross-gestational Prototype Alignment

**有条件可行，数据泄漏和配对方式需严格限制。**

- 目标：以 B2 预训练 Encoder 为起点，在早孕完整网络适配期间，同时输入中孕胸腔样本（ID6+ID8）和当前 Fold 的早孕训练样本；在共同 Encoder 特征空间计算两域胸腔原型并做固定对齐损失。
- 额外数据与计算：每个早孕训练 batch 需额外前向中孕样本（建议复用 B2 预训练数据 loader 的一个固定中孕 batch，不参与早孕梯度优化以外的 GT）；计算成本约增加一个中孕 batch 的 encoder 前向（不反传 decoder/头），显存需求约增加一个 batch 的中间特征；不得用早孕验证/测试样本。
- 泄漏风险：只允许当前 Fold 的早孕训练病例；中孕数据无早孕 GT，不存在标签泄漏；但必须禁止按验证集表现选择原型对齐权重/温度/层。原型统计不得跨 Fold 共享。
- 需修改/新增：早孕 trainer 增加双数据源迭代器、一个固定中孕 batch loader、原型计算与对齐 loss；prototype head 不稳定地改变 encoder 权重时需保存为独立实验，不覆盖历史 E3。
- 方法差异：仅在早孕适配阶段引入跨孕周域特征对齐；与 B2 的差异是增加额外约束而非改分割头。

## 5. 统一实现接口清单

| 模块 | B2 | B2-SDF | B2-AWCL | B2-Proto |
|---|---|---|---|---|
| 中孕 Dataset 二分类映射 | 必需（新建独立 Dataset） | 必需 | 必需 | 复用 B2 预训练 Encoder，早孕阶段加中孕 batch |
| PlainConvUNet 主干 | 不改 | 不改 | 不改（加中间层 hook） | 不改 |
| 预训练分割头 | 2 类（背景/胸腔） | 2 类 + SDF 回归头 | 2 类 + 投影头 | B2 已训练 Encoder + 早孕 7 类头 |
| 早孕迁移 | encoder only | encoder only | encoder only | encoder + 早孕 decoder/头，额外 proto loss |
| 数据增强 | 官方同步 image/seg | 必须同步 SDF（高危） | 官方同步；采样独立 RNG | 早孕官方同步 + 固定中孕 batch |
| 额外 RNG 隔离 | 不需要 | SDF 重算不涉随机 | 必需（采样器） | 必需（中孕样本选择/原型） |
| 主要新增代码量 | 低 | 中–高 | 中–高 | 中 |
| 显存增量 | 基准 | 小（头）+ 可能大（SDF 重算） | 小（采样向量） | 中（额外 batch 前向） |

## 6. 并行训练可行性判断

- **硬件现状**：本审计时 `nvidia-smi` 无法通信，`CUDA_VISIBLE_DEVICES` 未设置，系统存在 8 个 NVIDIA GPU 设备节点但无法读取占用/显存；不能确认 GPU 0/3 当前是否空闲。禁止在确认前启动任何训练。
- **可实现并行安排**：确认可用 GPU 后，四条路线的中孕预训练可并行占用不同 GPU（每卡一个任务），但每任务必须独立 `CUDA_VISIBLE_DEVICES` 和 `nnUNet_results` 目录；早孕适配同样一卡一组。不得共享同一输出目录，不得终止其他进程。
- **推荐并行批次**：先做 CPU smoke（四路线各 1 个 batch，检查 shape、NaN、RNG 不污染）→ GPU 0/3/其他空闲卡并行中孕 B2 与 B2-SDF（轻量）；B2-AWCL 待 B2 二分类基线和采样 smoke 通过后再上；B2-Proto 不单独中孕预训练，复用 B2 encoder，在早孕 Fold 0 适配期与 B2 并行或串行。
- **成本**：与 C2c/C3b 的历史 300 epoch 训练相比，B2 二分类 300 epoch 成本同量级（略低于 9 类多可分类因为输出头更小）；SDF 增加反向/距离变换成本；AWCL 增加采样向量运算但远小于 backbone；Proto 增加一个中孕 batch 的 encoder 前向，约增加 20–40% 早孕适配步时，具体受 batch/patch 和 GPU 共享影响。

## 7. 评价与统计口径（实现前冻结）

- 主要：ID6 远端假阳性面积、发生例数、ID6 Dice/Precision/Recall；保护性：ID1–ID5 Dice、ID6 漏分；下游：Reference B0/M3 MAE、Card MAE、Full Angle MAE。
- 队列分开：Internal（621 OOF）、Multicenter（442）、Prospective（411）；仅使用正式 Fold，不把外部测试用于模型选择。
- 所有对比同 UID 配对 Bootstrap 10,000 次、seed=42、95% CI；报告有效病例分母、改善/恶化/持平数、P95 和失败率；不得用降 Recall 换 FP 减少，不做质量门控或自动回退。

## 8. 最终判断与建议矩阵

**结论：CONDITIONAL GO（仅进入实现设计，不批准训练）。**

1. **B2 二分类胸腔预训练**：GO 优先级最高。新增价值明确，接口风险最低；先实现独立 Dataset508/二分类 trainer，做 CPU smoke 后再申请 GPU 训练。
2. **B2-SDF**：CONDITIONAL（实现前必须先解决增强同步）。若不采用自定义 SDF 同步 transform，则禁止启动；若在 batch 内由增强后 mask 重算 SDF，必须通过 CPU/GPU 几何一致性 smoke。
3. **B2-AWCL**：CONDITIONAL（低预算探索）。只允许 batch 内抽样像素对比、固定采样上限、独立 RNG；不接受全像素矩阵或跨 batch memory bank；预期按历史 PNE 结果谨慎解读。
4. **B2-Proto**：CONDITIONAL（依赖 B2 encoder）。只允许当前 Fold 早孕训练样本 + 固定中孕 batch；先做内存/显存与 RNG 隔离 smoke；与 B2/B2-SDF 共用同一早孕初始化与数据顺序。

**推荐最小并行实验矩阵（获批后）**

| 组 | 中孕预训练 | 早孕 Fold 0 适配 | 预算 | 关键新增 |
|---|---|---|---|---|
| B2 | 二分类胸腔 300 ep | Encoder-only + 全网络 300 ep | 同 E3 | 二分类 Dataset508 |
| B2-SDF | 二分类 + SDF 300 ep | Encoder-only + 全网络 300 ep | 同 E3 + SDF 头 | 同步 SDF 实现 |
| B2-AWCL | 二分类 + 像素对比 300 ep | Encoder-only + 全网络 300 ep | 同 E3 | 采样上限 + 独立 RNG |
| B2-Proto | 复用 B2 二分类 encoder | Encoder + 早孕 decoder/头 + prototype alignment | 同 E3 + 中孕 batch 前向 | 仅当前 Fold 训练病例 |

**禁止事项**：不修改 503/507/501 原始 GT、fold、manifest；不覆盖 E0/E3/HET 历史 checkpoint；不做参数搜索；不使用验证/测试数据做原型或早孕适配；不在确认 GPU 资源前启动训练。下一步最小动作是申请实现 B2 独立二分类 Dataset 与 CPU smoke；B2-SDF 只有在 SDF 增强同步验证通过后才可进入 GPU。
