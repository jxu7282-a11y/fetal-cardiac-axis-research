# 中孕完整 Side Head Teacher 早孕 Fold 0 左右心脏识别诊断（T1）v1

**日期：** 2026-12-19
**状态：** READY（完整评价完成）
**性质：** 只读 CPU 前向诊断；未训练、未反向、未使用 GPU；未修改 Trainer、网络、GT、Fold、Manifest、历史 checkpoint 与 S4b 结果；未执行 Git 操作。

---

## 0. 核心结论

- **Teacher（中孕 W010 完整 Encoder+Decoder+Side Head）在早孕 ID4/ID5 上不具备跨域左右分类能力：**
  pooled BA **0.5076**（95% CI 0.4860–0.5286），case-mean BA **0.5060**（0.4868–0.5242），pooled AUROC **0.5198**（0.4789–0.5593）。
- **达到预设 NO-GO 门限：Teacher BA ≤ 0.55。** 不支持“直接使用中孕教师做早孕左右分类”的路线。
- 该结果由**预测塌缩为几乎全判 Left**驱动：Left Recall 0.8237、Right Recall 0.1915，错误率 0.4907，接近随机；而非简单的“方向反了”（AUROC ≈ 0.5）。
- 对照 B/C（早孕同域训练侧头）BA 0.9975/0.9980，AUROC 0.9996/0.9997，显著高于 Teacher（BA 差约 +0.49，CI 排除 0）；说明早孕 ID4/ID5 的侧头任务本身可被 32 通道末端特征完美解决，Teacher 失败来自**跨孕周特征语义失配**，不是标签映射或评价口径问题。
- **Card 误差关联：** Teacher 逐例 BA 与 A 组 Card 误差 Spearman ρ=0.049（p=0.586），|ρ|<0.2；无关联证据。B/C 也仅弱相关（B ρ=−0.203，C ρ=−0.120），不构成支持性证据。
- **最终判定：NO-GO（Teacher 跨域左右分类路线终止）**，不据此延伸侧头迁移或角度校正实验。

---

## 1. 资产核对（已全部 SHA256 校验通过）

| 角色 | Checkpoint | SHA256 | Epoch |
|---|---|---|---|
| Teacher | `local/het_merged_sideloss_sensitivity/results_nnunet/Dataset507_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890/nnUNetTrainer_HETMergedSideW010__nnUNetPlansFrom501__2d/fold_all/checkpoint_final.pth` | `a5cf00307d36d95aae47e5b68131172ee7aeb5d6de98a40316bc420146c35d56` | 300 |
| B | `local/het_merged_sidehead_transfer/S3_fold0_results/Dataset501_EarlyRetroCardiac/nnUNetTrainer_HETMergedSideHeadEarlyB__nnUNetPlans__2d/fold_0/checkpoint_best.pth` | `3b338e5fb4da96d366cc744f1b85ec12d3d7e0c5ae056f498b8962140ec637d4` | 217 |
| C | 同上 `...EarlyC.../checkpoint_best.pth` | `a899b85b7f1f07df56a45089bd3fc669e90e01fd4d0eb9fc8c6ceaab86c9bb17` | 300 |

- 网络：`experiments/HET_PSM/het_psm_unet.py::HETPSMPlainConvUNet`，`forward_with_side` 返回 `(seg, side_logits)`；仅使用 `side_logits`（2 通道，`side_head.conv.weight (2,32,1,1)`），忽略主分割头。
- Teacher 按中孕 Plans（`num_out=9`）构造，B/C 按早孕 Plans（`num_out=7`）构造；`load_state_dict(strict=False)` 后仅允许 `side_head.*` 差异，所有非 side 权重与 checkpoint 完整匹配（无 missing/unexpected）。
- 输入：早孕 Fold 0 验证集 **125 例**，全部使用相同早孕预processed tensor（3 通道 RGB，ZScore，均值≈0、标准差≈1），统一 pad 到 768×768（若更大则向上取 128 倍数），GT 用相同 padding（0=背景）；三模型输入张量完全一致。
- 标签映射已从代码确认：早孕 GT **ID4=Left、ID5=Right**（`early_side_membership.py`）；中孕 Side Head **ch0=Left、ch1=Right**（`side_membership.py`）。评价仅在 GT ID4/ID5 像素上进行。
- 分布：125 例全部有效，均同时含 ID4 与 ID5 像素，无空病例；GT 总像素 Left 497,631、Right 492,508。

---

## 2. 全病例结果（像素汇总 + 病例等权）

判定分数 `score = logit_left − logit_right`；预测 Left 当 `score>0`。2×2 CM 行为 GT（Left/Right），列为预测（Left/Right）。

| 模型 | TP(L) | FN(L) | FP(R→L) | TN(R) | Pooled BA [95% CI] | Left Recall [CI] | Right Recall [CI] | Error Rate | Case-mean BA [CI] | Case-mean AUROC [CI] |
|---|---:|---:|---:|---:|---|---|---|---:|---|---|
| Teacher | 409,918 | 87,713 | 398,183 | 94,325 | **0.5076** [0.4860, 0.5286] | 0.8237 [0.7782, 0.8663] | 0.1915 [0.1443, 0.2423] | 0.4907 | 0.5060 [0.4868, 0.5242] | 0.5198 [0.4789, 0.5593] |
| B | 497,123 | 508 | 1,944 | 490,564 | 0.9975 [0.9945, 0.9995] | 0.9990 [0.9981, 0.9997] | 0.9961 [0.9900, 0.9999] | 0.0025 | 0.9978 [0.9956, 0.9994] | 0.9996 [0.9990, 1.0000] |
| C | 497,249 | 382 | 1,569 | 490,939 | 0.9980 [0.9956, 0.9996] | 0.9992 [0.9984, 0.9998] | 0.9968 [0.9920, 0.9998] | 0.0020 | 0.9982 [0.9964, 0.9995] | 0.9997 [0.9994, 1.0000] |

### 2.1 逐病例分布

| 模型 | BA 中位数 | BA P5–P95 | AUROC 中位数 | AUROC P5–P95 | BA<0.5 例数 | BA<0.55 例数 | AUROC<0.5 例数 |
|---|---:|---|---:|---|---:|---:|---:|
| Teacher | 0.500 | 0.327–0.677 | 0.517 | 0.114–0.891 | 41 | 98 | 59 |
| B | 1.000 | 0.990–1.000 | 1.000 | 1.000–1.000 | 0 | 0 | 0 |
| C | 1.000 | 0.992–1.000 | 1.000 | 1.000–1.000 | 0 | 0 | 0 |

- Teacher 77/125 例 BA 落在 0.45–0.55，且 41 例低于 0.5；无稳定偏侧方向（部分病例甚至 AUROC≈0.11，属通道语义不稳定）。
- 配对差异（场景级 Bootstrap 10,000 次，seed=42）：
  - Pooled BA：B−Teacher = **+0.4899** [0.4690, 0.5112]；C−Teacher = **+0.4904** [0.4694, 0.5118]。
  - Case-mean BA：B−Teacher = **+0.4918** [0.4738, 0.5112]；C−Teacher = **+0.4922** [0.4741, 0.5116]。
  - Case-mean AUROC：B−Teacher = **+0.4798** [0.4403, 0.5207]；C−Teacher = **+0.4799** [0.4404, 0.5209]。
- **Sanity（前 10 例）**：水平翻转输入、GT 65px 平移、预测图平移后，B/C 的 BA 由 1.000 降至 0.470–0.540、AUROC 降至 0.43–0.48；Teacher 原始本就接近随机（0.487）。排除“预测/GT 错位或标签翻转造成的假满分”。

---

## 3. Card Axis 误差关联（探索性）

复用 `local/het_merged_sidehead_transfer/case_level.csv`，经 `local/phase0/nnunet_case_map.csv` 将 `card_xxxx` 映射到完整 UID，严格一对一匹配（有效 n=125/组，均 `valid_pred=True`）。

| 模型（对照臂） | n | BA–Card ρ (p) | AUROC–Card ρ (p) | BA–Reference ρ (p) | BA–Full ρ (p) |
|---|---:|---|---|---|---|
| Teacher (A) | 125 | **0.0491** (0.586) | 0.1203 (0.181) | −0.0407 (0.653) | −0.0016 (0.986) |
| B (B) | 125 | −0.2033 (0.023) | −0.1213 (0.178) | 0.0367 (0.685) | −0.1950 (0.029) |
| C (C) | 125 | −0.1196 (0.184) | −0.2106 (0.018) | 0.0937 (0.299) | −0.1502 (0.095) |

- 所有关联均为探索性，不解释为因果。
- Teacher 两项主判据均不满足：**BA ≤ 0.55（0.506）** 且 **|ρ| < 0.2（0.049）**。B/C 虽然分类接近满分，其逐例 BA 与 Card 误差也没有稳定、方向一致的中等强度关联（B 的 ρ 仅 −0.20，且与 Teacher 无一致性），不支持“左右分类精度驱动 Card 误差”的解释。

---

## 4. 预设判据与判定

T0 预注册门限：
1. Teacher BA ≤ 0.55 → 不支持直接跨域左右分类路线。
2. |ρ| < 0.2 → 缺少左右分类能力与测量误差相关的证据。

本轮实际：
- Teacher pooled BA = 0.5076（case-mean 0.5060，上界 CI 0.5286，仍低于 0.55）；
- |ρ_BA,Card| = 0.0491。

**判定：NO-GO（直接跨域 Teacher 左右分类路线）。**

区分两种失败：
- 本结果显示 Teacher **分类能力本身不足**（BA≈0.51，预测塌缩），并非“已具备左右分类能力但无测量价值”。
- 中孕侧头学到的 Left/Right 表征不能零样本迁移到早孕图像；此前 S4b 早孕侧头微调路线 NO-GO 的机制解释得到支持：需要跨域重新学习，而非复用中孕侧头权重。

**后续建议：** 终止“中孕完整 Side Head 直接用于早孕左右分类”方向；不基于该结果开展角度校正、侧头权重迁移或五折实验。

---

## 5. 复现与文件清单

**保留文件（仅以下 3 个）：**
- `reports/het_merged_sidehead_teacher_cross_domain_T1_v1.md`（本报告）
- `local/het_merged_sidehead_teacher_cross_domain/case_level.csv`（375 行 = 125 例 × 3 模型；列含逐例 Left/Right Recall、BA、Error Rate、AUROC、n_left、n_right、valid；**未保存 logits/掩膜**）
- `scripts/58_sidehead_teacher_cross_domain_diagnostic.py`（唯一正式 CPU 评价脚本；支持 `--start/--end` 与断点续跑）

**运行环境：** CPU（`CUDA_VISIBLE_DEVICES=""`），`torch.set_num_threads(4)`，`torch.inference_mode()`，逐例前向；Bootstrap 10,000 次（seed=42，按病例重采样）。

**未保存：** logits、逐像素数组、预测掩膜、checkpoint 副本、重复汇总文件、PNG、Notebook。

**未修改：** Trainer、网络结构、GT、Fold、Manifest、历史 checkpoint、S4b 原始结果、历史报告。
