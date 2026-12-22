# Phase 7.5.1：统一 TTA 后的 Residual Head 公平复评

日期：2026-12-19  
性质：只读复评 + 统一 TTA 镜像推理（不训练、不改 checkpoint/网络/GT/历史文件）。  
数据：Fold 0，125 例，原始 B2 vs Phase 7.5 ID6 Residual Head。

## 1. TTA 方案选择与原因

**采用方案 A：两组均使用镜像 TTA（`use_mirroring=True`），重新生成两组 125 例预测。**

原因：
1. 实际安装版本 nnU-Net 的镜像 TTA 在 **Logit 域**累加并平均（`predict_logits_from_preprocessed_data` 对 `predict_sliding_window_return_logits` 的多视图输出直接相加，再除以视图数；`_internal_maybe_mirror_and_predict` 翻转、前向、逆翻转后相加）。不是 Softmax 概率平均。
2. 两组 checkpoint 都记录了 `inference_allowed_mirroring_axes=(0, 1)`；Residual Head 只在 `PlainConvUNetID6Residual.forward` 中对 ID6 logit 加残差，对每个翻转视图逐视图生效，TTA 实现完全兼容。
3. 历史 B2 `validation/` 与 Residual `validation_final_notta/` 的差异同时改变 TTA 与模型两个变量，必须统一。方案 A 保留正式历史 TTA 设定，与原 B2 评价口径一致。

### 推理配置（完全相同）

| 项目 | 配置 |
|---|---|
| 输入 | `local/m1_1_spatial_dual_axis/evaluation/internal_inputs/fold_0`（125 例） |
| 命令 | `nnUNetv2_predict -d 501 -c 2d -f 0 -p nnUNetPlans -chk <ckpt> -npp 2 -nps 2 --disable_progress_bar`（**未加 `--disable_tta`**） |
| 预处理 / 推理 | 同一 `nnUNetPlans`、`tile_step_size=0.5`、`use_gaussian=True`、`use_mirroring=True`、eval 模式、同一 B2/Residual 环境 |
| 融合方式 | Logit 域逐像素高斯加权累加后平均，再 argmax |
| B2 checkpoint | `local/het_psm_merged/early_finetune/results_nnunet/Dataset501_EarlyRetroCardiac/nnUNetTrainer_HETPSMEarly__nnUNetPlans__2d/fold_0/checkpoint_best.pth`，SHA256 `dfca8dcc9d72a51eac2373641bdb89e0ff95498c8eddfb317d0475fffddcb36f` |
| Residual checkpoint | `local/het_id6_residual_fold0/results_nnunet/Dataset501_EarlyRetroCardiac/nnUNetTrainer_HETID6Residual__nnUNetPlans__2d/fold_0/checkpoint_final.pth`，SHA256 `92c97fe60799fae7cfeb6b77415db6a315502f3e3d16d6e7686b42e4ff316c13` |
| 新预测 | `local/phase_7_5_1_tta_consistent/b2_validation_tta/`、`local/phase_7_5_1_tta_consistent/residual_validation_tta/`（各 125 PNG） |
| 评价 | 冻结 `scripts/51_het_m3_multiscale_joint_eval.py` 的 M3-H2（`connected_select` + `line_angle(cur6,cur1)`）+ Fixed Skeleton-mid（`fixed_card`：18.78 px 走廊 + skeletonize + 5 轮修剪 + BFS 最长路径 + 中段 20% + TLS）；ID6 边界指标 8 连通 surface |

新推理与历史目录核对：
- 新 B2 TTA 与历史 B2 `validation/`：117 文件共 356 px 差异（单像素级，来自推理环境/线程浮点差异）；整体一致。
- 新 Residual TTA 与旧 Residual `validation_final_notta/`：125 文件 229,667 px 差异（符合 TTA 影响量级）。
- 同进程对同一病例重复 B2 TTA 两次：Logit max diff = 0.0，确认单次推理链确定性。

## 2. Logit 不变量审计

对全部 125 例，使用相同预处理张量和完全相同镜像 TTA 路径（滑动窗口、高斯、镜像翻转平均），比较 `Z^{B2}_{0:5}` 与 `Z^{Residual}_{0:5}`：

| 指标 | 结果 |
|---|---:|
| ID0–ID5 Logit 最大绝对误差（125 例全部） | **0.0** |
| ID0–ID5 Logit 差 >1e-5 的元素数 | **0** |
| ID0–ID5 Logit 差 >1e-4 的元素数 | **0** |
| ID6 Logit 最大绝对误差 | 0.1172 |
| ID6 Logit 差 >1e-5 的元素数（单例示例） | 430k+ |

结论：Residual Head 确实严格只修改 ID6 Logit，ID0–ID5 Logit 在相同输入和相同 TTA 视图下逐元素完全一致。因为 TTA 融合的是 Logit，非 ID6 类别间理论上不应出现直接预测转换；若出现，仅可能来自 argmax 并列/浮点边界等极少数情况。

## 3. 统一 TTA 后的逐像素结果

### 3.1 7×7 类别转换矩阵（125 例合计）

| P0 \ P1 | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 41,505,695 | 0 | 0 | 0 | 0 | 2 | 1,111 |
| 1 | 0 | 1,121,739 | 0 | 0 | 0 | 0 | 295 |
| 2 | 0 | 0 | 817,807 | 0 | 0 | 0 | 280 |
| 3 | 0 | 0 | 0 | 873,628 | 0 | 0 | 0 |
| 4 | 0 | 0 | 0 | 0 | 503,467 | 0 | 0 |
| 5 | 0 | 0 | 0 | 0 | 0 | 503,561 | 40 |
| 6 | 0 | 1 | 0 | 455 | 46 | 2 | 12,281,703 |

- 总变化 **2,232 px**（Phase 7.6 为 229,574 px）。
- 非 ID6 类别之间直接转换仅 **2 px（0→5）**，占变化 0.09%，发生在单例 `CASE-cb3f8309055caaa1`。这与“Logit 域 TTA 融合”一致，属极少数 argmax/浮点边界，不构成类别逻辑变异；Phase 7.6 的 2,249 px 非 ID6 转换几乎全部是 TTA 口径差异造成的假象。
- 125 例中每例均有变化，但最大仅 151 px、中位 15 px（Phase 7.6 最大 8,261 px、中位 1,535 px）。变化高度局部化。

### 3.2 ID6 新增像素（P0≠6 → P1=6，共 1,726 px）

| 原预测 P0 | 总新增 | GT=6（修复） | GT≠6（FP） | 修复率 |
|---|---:|---:|---:|---:|
| 0 | 1,111 | 588 | 523 | 52.9% |
| 1 | 295 | 153 | 142 | 51.9% |
| 2 | 280 | 132 | 148 | 47.1% |
| 3 | 0 | 0 | 0 | — |
| 4 | 0 | 0 | 0 | — |
| 5 | 40 | 20 | 20 | 50.0% |
| **合计** | **1,726** | **893** | **833** | **51.7%** |

### 3.3 ID6 丢失像素（P0=6 → P1≠6，共 504 px）

| 改到类别 P1 | 总丢失 | GT=6（原正确被改错） | GT≠6（原 FP 被清除） | 清除率 |
|---|---:|---:|---:|---:|
| 1 | 1 | 0 | 1 | 100% |
| 3 | 455 | 220 | 235 | 51.6% |
| 4 | 46 | 28 | 18 | 39.1% |
| 5 | 2 | 1 | 1 | 50% |
| **合计** | **504** | **249** | **255** | **50.6%** |

- ID6 净 TP 变化：+893（修复）−249（损失）= **+644 px**；ID6 FP：+833（新增）−255（清除）= **+578 px**；FN：−893+249=−644。ID6 面积净 +10 px/例平均（总 +1,222 px）。
- ID6 Dice 125 例均值：0.963796 → **0.963801**（Δ +0.000004，CI [+0.000003, +0.000006]）。提升存在但**量级几乎为零**（远小于预注册 0.002 门槛）。
- ID6 HD95：7.7944 → 7.7900（Δ −0.0044，CI [−0.0062, −0.0027]）；ASSD −0.0003；Surface Dice 1px +0.00005、2px +0.00009。所有边界指标变化都在 10⁻³ 以下。

### 3.4 ID2 保护情况

| 指标 | 结果 |
|---|---:|
| GT=2、P0=2（B2 正确 ID2 像素） | 725,215 |
| 其中被 Residual 改为 ID6 | **147 px** |
| 其中被 Residual 改为其他类别 | 0 px |
| GT=2、P0≠2、P1=2（新增修复） | 0 px |
| GT=2、P0=6、P1=2 | 0 px |
| ID2 净 TP 变化 | **−147 px** |
| ID2 Dice 均值 | 0.889868 → 0.889843（Δ −0.000025，CI [−0.000033, −0.000016]） |

结论：统一 TTA 后 Residual 对原本正确的 ID2 仍存在**统计显著但极量的侵蚀**（147 px，占 725k 的 0.02%），ID2 Dice 下降 0.000025；与 Phase 7.6 的 12,596 px / −0.00703 相比下降了两个数量级以上，不再具有实质损害。

### 3.5 空间分布

| 距离阈值 | ID6 新增距 GT ID6 边界 | ID6 新增距 GT ID1 | 距 GT ID2 | 距 GT ID3 | ID6 丢失距 GT ID6 边界 | 丢失距 GT ID1 | 距 GT ID3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ≤1 px | 37.3% | 9.1% | 10.9% | 0.1% | 50.8% | 0.4% | 61.9% |
| ≤3 px | 61.5% | 11.7% | 12.4% | 0.1% | 72.0% | 0.4% | 74.6% |
| ≤5 px | 73.1% | 13.5% | 13.0% | 0.1% | 79.2% | 0.4% | 76.4% |

- 61.5% 的 ID6 新增、72.0% 的 ID6 丢失在 GT ID6 边界 3 px 内；丢失像素中 61.9% 紧邻 GT ID3（≤1 px），显示最明显的残余交互发生在 ID6–ID3 边界。
- 但绝对量极小（ID3 新增为 0、ID2 仅 147 px），不足以支持“全面类别竞争”的强结论。

## 4. 病例级结果（统一 TTA，125 例）

- **新增有效病例**：无。Reference/Full 基线 124/125、Residual 124/125；唯一无效 UID 均为 `CASE-7ef4322c2840bfc2`（B2 与 Residual 中 ID1 均预测为 0，仍无法构造 Reference）。Phase 7.6 所报“Residual 新增 1 例有效”来自旧 Residual `--disable_tta` 下该例碰巧出现 621 px ID1，**统一 TTA 后消失**。
- ID6 Dice 改善 78 例 / 恶化 46 例 / 不变 1 例（最大增益 +7.7e-5，最大损失 −8.1e-5）。
- ID2 Dice 改善 44 例 / 恶化 59 例 / 不变 22 例（最大增益 +4.7e-4，最大损失 −1.01e-3）。
- ID6 与 ID2 同时改善 32 例，同时恶化 27 例。
- Card MAE：B2 2.5237° → Residual 2.5188°（Δ −0.0049°，CI [−0.0068, −0.0033]；改善 10 例/恶化 5 例，其余 110 例相同）。
- Reference MAE（124 例配对）：2.2611° → 2.2607°（Δ −0.0004°，CI [−0.0007, −0.0001]）。
- Full Angle MAE（124 例配对）：3.0945° → 3.0958°（Δ +0.0014°，CI [−0.0006, +0.0029]，跨 0）。
- M3-H2 后处理：两组各 1/125 例触发选岛（同一 UID `CASE-78b3cd7fc59de37d`）；所有 2,232 个原始变化像素在 M3-H2 后完整保留（0 吸收）。
- M3/几何变化很小的原因：Card 通道 125 例中 110 例误差未变，Card 变化幅度均在 ±0.33° 内。

## 5. 与 Phase 7.6 历史结论的差异

| 项目 | Phase 7.6（TTA 不一致） | Phase 7.5.1（统一 TTA） | 是否保留 |
|---|---:|---:|---|
| 总变化像素 | 229,574 | 2,232 | 推翻（差 100 倍） |
| 非 ID6 直接转换 | 2,249 px（15 例） | 2 px（1 例） | 推翻：主要为 TTA 口径假象 |
| ID6 新增修复率 | 44.2% | 51.7% | 数值略变高，但样本仅 1,726 px |
| ID6 净 TP | −18,428 | +644 | 方向反转（均不显著） |
| ID6 Dice Δ | −0.00149（显著下降） | +0.000004（微不足道） | 推翻“ID6 退化”结论 |
| ID2 受损 | 12,596 px / Dice −0.00703 | 147 px / Dice −0.000025 | 推翻“ID2 严重受损”结论 |
| 新增有效病例 | 1 例（`20240406…`） | 0 例 | 推翻（旧 Residual 无 TTA 的偶发产物） |
| Card MAE Δ | +0.039°（CI 跨 0） | −0.0049°（CI 不跨 0，但量级极小） | 方向反转，实际意义近零 |
| Full MAE Δ | +0.0049° | +0.0014°（CI 跨 0） | 基本一致（无变化） |
| Logit 不变量 | 无法核验 | ID0–ID5 完全一致（max 0.0） | 新增确证 |

保留的结论：
- Residual Head 确实只修改 ID6 Logit，ID0–ID5 Logit 严格冻结（Logit 级确证）。
- 改动仍集中于 GT ID6 边界带（约 60–70% 在 3 px 内），与 ID3 边界交互最多。
- M3-H2 不吸收边界变化（0 吸收）。
- 整体效应量极小，不足以对临床测量产生实质影响。

## 6. 研究判断与决策

1. **统一 TTA 后 Residual Head 是否真正改善 ID6？** 否。ID6 Dice +0.000004（远低于 0.002 预注册门槛），HD95/ASSD/Surface Dice 变化均在 10⁻³ 以下；实际预测差异只有 2,232 px（125 例平均 18 px），不构成有临床意义的改善。
2. **ID6 新增像素真实修复比例**：51.7%（893/1,726 落 GT=6），其余 48.3%（833 px）为新增 FP。相比 Phase 7.6 的 44.2%，比率因 TTA 统一而略高，但绝对量从 113,564 降至 1,726，完全是量级不同的现象。
3. **ID6 假阳性是否受控？** 在绝对量上已极小（833 px / 125 例 = 6.7 px/例），但相对修复仍有 48% 新增为假阳性，ID6 净 TP 仅 +644 px。不能说假阳性被“解决”，只能说 TTA 统一后整体扰动极小。
4. **ID2 原本正确像素是否仍受明显损害？** 否。只侵蚀 147 px（0.02%），ID2 Dice Δ −0.000025；远小于 7.6 错误的 12,596 px/−0.00703。
5. **非 ID6 类别直接转换是否仍存在？** 仅 2 px（0→5，单例），与 Logit 域 TTA 融合的数学性质一致（非 ID6 Logit 逐元素相同，仅 argmax 边界极少数并列/舍入）。Phase 7.6 的 2,249 px 非 ID6 转换不能归因于 Residual Head。
6. **哪些结论保留/推翻**：见 §5。核心是 Phase 7.6 关于 ID6 修复比例/FP/ID2 受损/新增有效病例的定量结论几乎全部由 TTA 不一致驱动，**Residual Head 的真实效应是极小的边界微调**，不是此前描述的“大规模侵占与类别竞争”。
7. **Residual Head 是否值得继续？** 不值得以当前形式继续。

**最终决策：NO-GO。**

理由：
- 统一 TTA 后，Residual Head 对 ID6 Dice 的改善仅 +0.000004（量级近零），远未达到任何有意义的阈值；对 ID2 仍有轻微侵蚀，Card/Ref/Full 变化在万分位到千分位，不能支持继续投入。
- Phase 7.6 所见的“ID6 与骨性结构大规模类别竞争”是 TTA 不一致放大的伪影；在公平条件下，学习到的残差几乎不改变最终分割结果。
- 预注册的 GO 判据（ID6 Dice ≥0.002、Card MAE 配对 CI 不跨 0 等）在统一口径下仍不满足（ID6 +0.000004；Card CI 虽不跨 0 但 Δ −0.0049° 无实际意义，且 Full CI 跨 0）。

建议：终止当前 ID6 单通道 Residual Head 路线；若后续仍需研究 ID6 边界误差，应转向联合类别上下文（ID1/ID2/ID3）而非单 ID6 logit 修正，但须先以统一 TTA 口径重新建立基线，不能沿用本轮已被推翻的 7.6 量化结论。

## 7. 文件与交付

- 本报告：`reports/phase_7_5_1_tta_consistent_evaluation_v1.md`
- 逐病例表：`reports/phase_7_5_1_case_metrics_v1.csv`（125 例，含 B2/Residual 的 Card/Ref/Full、Dice、HD95/ASSD/Surface Dice、像素变化字段）
- 新镜像 TTA 预测（如无其他可靠位置保留）：
  - `local/phase_7_5_1_tta_consistent/b2_validation_tta/`（125 PNG）
  - `local/phase_7_5_1_tta_consistent/residual_validation_tta/`（125 PNG）
- 未修改：checkpoint、网络结构、GT、Fold、历史报告/预测；无 Git 操作。
- 临时文件 `/tmp/p751*` 已清理。
