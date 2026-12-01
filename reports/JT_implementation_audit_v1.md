# JT-C / JT-J Implementation Feasibility Audit v1

**范围:** 仅只读检查 E1-pre checkpoint、nnU-Net 2.8.1 接口、现有 E3/HET Trainer、预处理数据与 plans。未训练、未推理、未改代码/数据/GT/Fold。  
**结论先行:** 可直接基于现有 nnU-Net 扩展实现，无 checkpoint 障碍；正式编码前需冻结 3 个接口决策（见 §6）。

## 1. E1-pre 权重加载方案

**源 checkpoint（唯一）:** `local/mid_pretraining/results/checkpoint_final.pth`，SHA256 `df94a1d9…cd9f`，epoch 300，trainer `nnUNetTrainer_300Epochs`；与 `results_nnunet/.../fold_all/checkpoint_final.pth` 同名同内容。  
**结构:** `network_weights` 共 396 键；encoder 区 256 项（=`encoder.*` 128 + 别名 `decoder.encoder.*` 128，对应 64 个唯一 Parameter），decoder/seg 区 140 键（`stages` 112、`transpconvs` 14、`seg_layers` 14）。
**逐键核对（E1-pre vs E3 fold0）:** 382 键同形、14 键不同、0 缺失；不同者全部是 `decoder.seg_layers.{0..6}.{weight,bias}`，仅因 10 类→7 类（如 `(10,512,1,1)`→`(7,512,1,1)`）。  
**加载方案:** 复用 `src/nnunet_ext/nnUNetTrainer_E3EncoderOnly.py::transfer_encoder_weights(net, mid_sd)`。它按 `encoder.*` + `decoder.encoder.*` 识别 encoder，按 `Parameter` 对象原地覆盖，并断言 encoder 256 项逐位相等、decoder/seg 140 项保持不变。**无需修改加载逻辑。**  
**Mid Decoder 复用:** 可以。`decoder.stages.*`（112 键）与 `decoder.transpconvs.*`（14 键）全部同形，可直接用 E1-pre 值初始化；`decoder.seg_layers.*`（14 键）不能跨孕周直接复用，原因是类别数/语义不同（10 vs 7）。若新网络中的 Mid Decoder 与 E1-pre 拓扑一致，则直接用其 `decoder.*`（排除 `seg_layers`）；否则按同名同形键加载并显式报告缺失/不匹配。
**Early Decoder 初始化:** 全新随机初始化，严格沿用 E3/HET 的 `net.apply(net.initialize)` 路径；不得从 E1-pre 复制 decoder，也不得从 E1-pre 复制 seg head。  
**可能的不匹配:**  
- 7 个 `seg_layers` 的 10→7 通道差（预期，必须跳过）；  
- 若新网络为双 Decoder，E1-pre 的 `decoder.encoder.*` 别名不再存在，需改用显式 `net.early_decoder` / `net.mid_decoder` 命名（见 §2）；  
- 若采用 `nnUNetPlansFrom501` 以外的 plans，`features_per_stage`/`n_stages` 必须与 checkpoint 完全一致，否则 encoder 形状不匹配；  
- `torch.compile`/DDP 包装需先 `unwrap_network`（现有函数已处理）。

## 2. 双 Decoder 实现方案

**版本:** nnU-Net 2.8.1；`dynamic_network_architectures` 0.4.4；`PlainConvUNet` 8 stages、`features_per_stage=[32,64,128,256,512,512,512,512]`、`n_conv_per_stage_decoder` 7 项。  
**推荐结构（子类化，不包装）:**

```text
JTPlainConvUNet(PlainConvUNet)
  self.encoder          # 复用 PlainConvEncoder，唯一共享
  self.early_decoder    # UNetDecoder(encoder, num_classes=7, ...)
  self.mid_decoder      # UNetDecoder(encoder, num_classes=10, ...)
  forward(x, branch)    # branch ∈ {"early","mid"}
```

`UNetDecoder.__init__(encoder, num_classes, n_conv_per_stage, deep_supervision, ...)` 可直接复用；两个 decoder 共享同一个 `encoder` 对象即可获得共享 skip/bottleneck，无需改 `PlainConvUNet` 源码。  
**不要**沿用 `PlainConvUNet` 的单一 `self.decoder` 字段后动态替换，否则 `state_dict` 键名、`set_deep_supervision_enabled()`、推理与权重加载都会混淆。  
**需要新增:** `src/nnunet_ext/JTPlainConvUNet.py`（网络）、`src/nnunet_ext/nnUNetTrainer_JT.py`（Trainer）、`src/nnunet_ext/jt_labels.py`（标签/聚合/Loss 工具）。  
**需要修改:** 无现有文件需要改；E3 的 `transfer_encoder_weights` 可原样复用，但其 `decoder.encoder` 断言需在新网络中显式满足或改为“两个 decoder 共享同一 encoder”的断言（这是新增 Trainer 内的适配点，不是改 E3 文件）。  
**需保持的接口:** nnU-Net 基类的 `set_deep_supervision_enabled()` 只设置 `mod.decoder.deep_supervision`；本网络没有 `decoder` 字段，必须在新 Trainer 中覆盖该方法，同时设置 `early_decoder.deep_supervision` 与 `mid_decoder.deep_supervision`。`build_network_architecture()` 需返回新网络；推理时 `forward` 必须默认走 early 分支，避免改变现有评价管线。

## 3. 数据和 Loss 实现方案

**数据现状（已核对）:**  
- Early: `Dataset501_EarlyRetroCardiac`，621 例，`nnUNetPlans_2d`，`numTraining=621`；dataset.json 为 7 类（0–6）。  
- Mid: `Dataset503_MidPregnancyCardiac`，890 例，`nnUNetPlansFrom501_2d`，`numTraining=890`；dataset.json 为 10 类（0–9）。  
- 两套均已预处理为 `.b2nd`：Early 1863 文件（621 例 × data+seg+pkl），Mid 2670 文件（890 例 × 3）；`local/nnunet_preprocessed/Dataset503_MidPregnancyCardiac` 是指向 `local/mid_pretraining/preprocessed/...` 的符号链接，不是副本。patch 768×768、batch 5、`batch_dice=True`、`ZScoreNormalization` 一致；`data_identifier` 不同。  
- Early 的 `splits_final.json` 为原五折，5 折均覆盖 621 例；Mid 目录虽有 `splits_final.json`，但 E1-pre 实际按 fold=all 训练；JT-J 应显式使用 Mid 全部 890 例，以 Early fold 作为唯一评价 split。

**如何进入各自 Decoder:** 联合 batch 需带 `branch` 标记（`early`/`mid`），Trainer 的 `train_step` 按标记分别调用 `net(data, branch="early")` 与 `net(data, branch="mid")`；Early 只走 `early_decoder`，Mid 只走 `mid_decoder`。不能用“同一样本同时过两个 decoder”代替，否则 Mid Loss 会错误回传到 Early 分支的采样样本。

**已验证的接缝（决定实现方式）:**  
- `run_training()` 每 epoch 固定循环 `num_iterations_per_epoch`（=250）次，每次 `next(self.dataloader_train)`；因此最小改动是在 Trainer 中把 `self.dataloader_train` 换成“按 step 交替返回 Early/Mid batch 的 wrapper”，无需改 `run_training`。  
- `nnUNetDataLoader.generate_train_batch()` 返回 `{'data','target','keys'}`；`keys` 是 case identifier，可用于在每个 batch 上直接判定 branch，而不必只依赖外部计数器。  
- `nnUNetBaseDataset.__init__(folder, identifiers=...)` 支持显式传入标识列表，因此可构造“Early train keys + Mid keys”的两套 dataset/loader，并保持各自 transform 与 class_locations。  

**两套 Loss:**  
- Early: `DC_and_CE_loss(..., ignore_label=None)`，7 类 softmax；`do_bg=False` 表示 Dice 只对前景 1–6 求平均（类别 0 被排除），而 CE 仍把类别 0 当作真实背景类；与 E0/E3 完全一致。  
- Mid: 同一 `DC_and_CE_loss`，10 类 softmax；仅 ID8（未知区域）应按“排除/忽略”处理，不得当背景。nnU-Net 的 `LabelManager` 要求 ignore label 必须是最大 ID+1，因此**不要**直接把 ID8 标成 `ignore`；应在 batch 构造或 Loss 前将 ID8 像素替换为 `ignore_label=255`，并在 `dataset.json` 中显式登记 `ignore: 255` 或使用自定义 `loss_mask`。若不做这一步，ID8 会被当作有效第 8 类参与 softmax，违背“未标注不当背景”的要求。  
- 未标注类别（Mid 的类别若在个别 patch 中缺失）必须用 `loss_mask` 屏蔽，不能只依赖“像素不存在”；否则 Dice 分母会把缺失类当负样本。  
- **聚合 ID1+2、ID3+4:** 不在原始 mask 上改写像素，而是在 Loss 前构造聚合 target：  
  - `left = (y==1)|(y==2)`，`right = (y==3)|(y==4)`；  
  - 聚合分支只对 left/right 两类做 CE/Dice，其他类别（5–9、背景）用 `loss_mask=0` 屏蔽；  
  - 原始 10 类分割头仍保留，聚合分支是额外的层次监督，不替代 Mid 10 类 head。  
- **不增加简单左右侧辅助头:** 上述聚合应作为 Mid Decoder 的“四腔细粒度监督”之一，不新建独立 left/right 二分类头；若需要层次一致性，按下一段实现。

**层次一致性 Loss（建议，但权重未定）:**  
设 Early 分支输出对 Early 7 类的概率 `p^E`，Mid 分支输出对 Mid 10 类的概率 `p^M`；对同一 patch 的共享解剖区域（胸椎、胸腔）定义映射 `M: mid ID5→early ID1, mid ID6→early ID6`。建议：

```text
L_hier = mean_{x∈Ω_shared} [ -log p^E_{M(y^M)}(x) ]
       + λ * mean_{x∈Ω_card} [ -log p^E_{card_side}(x) ]
```

其中 `Ω_shared` 只含人工标注的胸椎/胸腔像素，`Ω_card` 只含 Mid ID1–4 像素(按已确认关系 mid {1,2}→early ID4 左心脏、mid {3,4}→early ID5 右心脏)；`λ` 不预设，需在 Internal OOF 上单独冻结。该 Loss 的监督来源是 Mid 的原始 10 类 mask 经语义映射，不是 HET-PSM 的 decoder 末端 2 通道 side logits；它不需要额外 66 参数头，也不把“左/右心”简化为整图二分类。

## 4. JT-C / JT-J 训练公平性设计

**初始化（两组完全相同）:** 同一 E1-pre checkpoint、同一 `transfer_encoder_weights`、同一 Early Decoder 随机种子；Mid Decoder 在 JT-C 中不参与前向/不产生梯度（可保留但冻结，或完全不建），JT-J 中从 E1-pre 的 `decoder.stages/transpconvs` 初始化、`seg_layers` 重新初始化。  
**数据:** 同一 Early fold（`fold_v2.csv` / `splits_final.json`，不重生成）；JT-J 的 Mid 数据仅来自 890 例预训练集，不得使用 External/Prospective。  
**更新次数:** 以 Early 样本的 optimizer step 数为基准。JT-C 每个 step = 1 个 Early batch；JT-J 采用交替 batch（Early, Mid, Early, Mid…）或每 step 一个 Early + 一个 Mid 的联合 Loss，但两者都需保证**每个 Early epoch 的 Early 更新次数与 JT-C 完全一致**。推荐“固定 Early batch + 按比例插入 Mid batch”，并记录 `n_early_steps`、`n_mid_steps`、`n_total_steps`。  
**优化器:** 同一 SGD（momentum 0.99、nesterov、wd 3e-5）、同一初始 LR 0.01、同一 PolyLR horizon（按 Early step 数计）；不得因 JT-J 多一个分支而改变 Early 分支的 LR。  
**Loss 权重:** JT-J 的 `L_total = L_early + α·L_mid + β·L_hier`；`α`、`β` 必须在看到 External 前冻结，且 JT-C 与 JT-J 的 `L_early` 定义完全一致。  
**Deep supervision:** 基类 `_build_loss()` 按 `_get_deep_supervision_scales()` 自动生成权重（`1/2^i`，末两层权重置 0 后归一化）。双 Decoder 若都开 DS，需分别对 early/mid 输出应用同样的 DS 权重；`DeepSupervisionWrapper` 是现成组件，可复用。
**评价:** 同一 `fixed_gt_v1.csv`、同一几何后处理、同一 `checkpoint_best`/`--disable_tta`/五折集成规则；JT-C 与 JT-J 均只评价 Early。  
**公平性陷阱:** 若 JT-J 的 Mid batch 使 Early 分支的有效 batch/LR 改变，或 Mid Loss 回传到 Early 样本，比较即不公平；必须在日志中分别记录两分支的 step 数与 loss。

## 5. 需要新增/修改的代码文件清单

**新增:**  
- `src/nnunet_ext/JTPlainConvUNet.py` — 共享 encoder + `early_decoder`/`mid_decoder` + `forward(branch)`。  
- `src/nnunet_ext/nnUNetTrainer_JT.py` — 双分支 batch 路由、联合 Loss、JT-C/JT-J 开关。  
- `src/nnunet_ext/jt_labels.py` — Mid ID8 ignore、ID1+2/ID3+4 聚合、胸椎/胸腔映射、`loss_mask`。  
- `src/nnunet_ext/jt_sampler.py` — 交替 batch/采样器（若不复用 `nnUNetDataLoader` 的双 dataset 拼接）。  
- `experiments/JT/config_jtc.json`、`experiments/JT/config_jtj.json` — 仅配置，不含权重。  
- `experiments/JT/tests/test_jt_network.py`、`test_jt_loss.py` — CPU 形状/忽略类/梯度路由单测。  

**修改:** 无。E3 的 `nnUNetTrainer_E3EncoderOnly.py` 保持只读复用；HET-PSM 的 `side_membership.py` 不再使用。  
**不改:** dataset.json、plans、fold、GT、原始 mask、checkpoint。

## 6. 尚未解决的技术问题

1. **双 dataset 的联合 batch 接口未在 nnU-Net 中现成提供。** 现有 `nnUNetDataLoader` 绑定单一 `nnUNetBaseDataset`；需自定义 sampler/包装 dataset，或每个 step 分别取 Early/Mid loader。前者改动小但需保证 patch 增强、前景 oversampling、`batch_dice` 统计不被 mixed batch 破坏；后者需显式两次 forward/backward。正式编码前应选定一种并写 CPU 单测。  
   **两条硬约束:** (i) 不能把 Early/Mid GT 直接 `torch.cat` 成一个 batch——7 类与 10 类 softmax 空间不同,会破坏 Loss 与 `batch_dice`;(ii) 基类 `set_deep_supervision_enabled()` 假设 `network.decoder` 存在,JT 网络必须覆盖,否则 `on_train_start` 即 `AttributeError`。
2. **Mid ID8 的“未标注”表示尚未在 dataset.json 中落地。** 当前 Mid dataset.json 仍为 `label_8: 8`；若直接训练，ID8 会被当有效类。需确认是“ID8 全部忽略”还是“仅部分病例忽略”，并决定用 `ignore: 255` + mask 重映射，还是自定义 `loss_mask`；这会改变预处理产物，必须先经用户批准。  
3. **JT-J 的 Mid 输入归一化指纹与 Early 不同。** 两者均 ZScore，但统计量来自各自 dataset；共享 encoder 同时接收两种分布时，是否需要统一 normalization 或仅依赖 InstanceNorm，尚无实验证据。不得在 JT-C/JT-J 之间单独改动此项。  
4. **`checkpoint_best` 的选择准则需在两组间统一。** nnU-Net 默认按 validation loss；JT-J 的 validation 若混入 Mid，会改变 Early 模型选择。必须固定“只用 Early validation loss 选 best”，并在正式训练前写入配置。

## 结论

- **可以直接基于现有 nnU-Net 扩展实现。** 共享 Encoder 可由 `PlainConvUNet.encoder` 复用；两个 `UNetDecoder` 共享同一 encoder 即可；E3 的 encoder 加载函数已验证可用。  
- **不存在权重兼容障碍。** E1-pre 与 Early 仅 7 个 `seg_layers` 的 10→7 通道差，属预期且可跳过；encoder 382/382 键同形。  
- **正式编码前必须确认:** (a) 联合 batch 用“双 loader 交替”还是“自定义 sampler”；(b) Mid ID8 的 ignore 表示及是否允许重写预处理 mask；(c) `checkpoint_best` 只用 Early validation 的规则。  
- **不建议**在未解决上述三项前开始正式训练；可先做 CPU 级网络/ Loss 单测和 1 个 batch 的 smoke test（不启动 GPU 长训练）。
