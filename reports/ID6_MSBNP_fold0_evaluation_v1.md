# ID6-MSBNP Fold 0 三臂统一评价 v1

**日期：** 2026-12-25
**性质：** 只读评价；未训练、未调参、未改 GT/Fold/Manifest/checkpoint、未执行 Git 操作。
**协议：** `checkpoint_best.pth` + `nnUNetv2_predict --disable_tta`；GT `local/phase0/fixed_gt_v1.csv`；几何/分割指标 `src/cardiac_axis/evaluate.py::evaluate_mask_dir`；配对 Bootstrap 10,000 次、seed 42。
**三臂：** Original B2 / Plain Adapter（`nnUNetTrainer_ID6Plain`）/ MSBNP（`nnUNetTrainer_ID6MSBNP`）。

---

## 1. 队列与有效例数

| 队列 | B2 | Plain Adapter | MSBNP |
|---|---:|---:|---:|
| Internal Fold 0（retrospective） | 125/125 | 125/125 | 125/125 |
| Multicenter | 442/442 | 442/442 | 442/442 |
| Prospective | 411/411 | 411/411 | 411/411 |

无预测缺失、无几何失败。

---

## 2. 角度误差（MAE，°；Δ = 该臂 − B2，负值更好）

| 指标 | 队列 | B2 | Plain | MSBNP | ΔPlain [95% CI] | ΔMSBNP [95% CI] |
|---|---|---:|---:|---:|---|---|
| Full | Internal | 3.703 | 3.739 | 3.715 | +0.012 [−0.023,+0.051] | +0.005 [−0.021,+0.033] |
| Full | Multicenter+Prospective | 3.722 | 3.892 | 3.974 | +0.170 [−0.030,+0.379] | **+0.252 [+0.070,+0.436]** |
| Card | Internal | 3.356 | 3.356 | 3.356 | +0.015 [−0.020,+0.054] | +0.010 [−0.019,+0.040] |
| Card | External | 2.713 | 2.863 | 2.937 | **+0.150 [+0.022,+0.298]** | **+0.224 [+0.092,+0.370]** |
| Reference | Internal | 2.257 | 2.259 | 2.275 | −0.002 [−0.004,+0.001] | +0.014 [−0.006,+0.034] |
| Reference | External | 2.882 | 3.053 | 2.986 | +0.171 [−0.046,+0.427] | +0.104 [−0.048,+0.280] |

**分队列点估计（无 CI）**

| 队列 | 臂 | Full | Card | Reference |
|---|---|---:|---:|---:|
| Multicenter | B2 | 4.080 | 2.865 | 3.281 |
| Multicenter | Plain | 4.311 | 3.037 | 3.602 |
| Multicenter | MSBNP | 4.387 | 3.135 | 3.486 |
| Prospective | B2 | 3.339 | 2.549 | 2.498 |
| Prospective | Plain | 3.444 | 2.675 | 2.507 |
| Prospective | MSBNP | 3.531 | 2.723 | 2.493 |

---

## 3. 分割指标

| 指标 | 队列 | B2 | Plain | MSBNP | ΔMSBNP [95% CI] |
|---|---|---:|---:|---:|---|
| ID6 Dice | Internal | 0.9638 | 0.9638 | 0.9632 | −0.0006 [−0.0009,−0.0003] |
| ID6 Dice | External | 0.9531 | 0.9479 | 0.9473 | −0.0058 [−0.0067,−0.0050] |
| ID6 Recall | External | 0.9609 | 0.9579 | 0.9570 | **−0.0039 [−0.0044,−0.0034]** |
| ID6 Precision | External | 0.9456 | 0.9388 | 0.9384 | **−0.0072 [−0.0085,−0.0060]** |
| Mean Dice | External | 0.9263 | 0.9204 | 0.9195 | −0.0068（含 ID1–ID5 全线下滑） |

ID1–ID5 Dice 在 External 全部下降，Δ 范围 −0.004 ~ −0.013，均 CI 不含 0。

---

## 4. 远端 FP（8 连通非最大连通域且与 GT6 无重叠）

| 队列 | 臂 | 平均面积 | 病例数 | Δ病例数 [95% CI] |
|---|---|---:|---:|---|
| Multicenter | B2 | 1670.9 | 29/442 | — |
| Multicenter | Plain | 2388.4 | 48/442 | — |
| Multicenter | MSBNP | **2082.0** | **79/442** | — |
| Prospective | B2 | 0.012 | 2/411 | — |
| Prospective | Plain | 0.012 | 4/411 | — |
| Prospective | MSBNP | **1.757** | **12/411** | — |
| External 合并 | B2 | — | 31/853 | — |
| External 合并 | Plain | — | 52/853 | +0.165 [−0.061,+0.395] |
| External 合并 | MSBNP | — | **91/853** | **+1.756 [+1.086,+2.541]** |

MSBNP 远端 FP 病例数在 Multicenter（29→79）与 Prospective（2→12）均显著恶化，面积均值同向上升。

---

## 5. 预注册 GO / NO-GO 判定

**NO-GO（不进入五折，不扩展）**，触发以下独立条款：

1. Multicenter 远端 FP 病例数未下降（29→79，显著上升）；
2. Multicenter 远端 FP 面积均值未下降（1670.9→2082.0）；
3. External ID6 Recall Δ = −0.0039，超过 −0.002 上限；
4. ID1–ID5 Dice 全部下降且 CI 不含 0，超出 ±0.002 容差；
5. Prospective 新增远端 FP 病例（2→12）；Multicenter Reference MAE 上升（3.281→3.486），Prospective Reference 仅微降（2.498→2.493），不足以抵消；
6. 训练期 `L_bal` 由 0.110 持续升至 0.561，原型区分度下降趋势未被约束住。

**结论：MSBNP 在本配置下未能降低远端 FP，反而系统性削弱 ID1–ID5 与 ID6 精度。** 该结论仅针对已冻结的单臂配置，不支持参数微调后重试同一路线；如需继续，应先单独诊断“原型对比梯度对共享 decoder 的副作用”，而不是直接调权重。

---

## 6. 与 Plain Adapter 的对照解读

Plain Adapter 仅有 33 参数零初始化输出头，External 角度与 Dice 也有轻微恶化（Full +0.170、Mean Dice −0.006），说明**任何**额外监督在该数据上都会引入漂移；但 MSBNP 的远端 FP 病例数（91 vs 52）与 Card MAE（+0.224 vs +0.150）明显更差，可归因于解冻 `decoder.stages[-1]` 的原型对比更新，而非单纯的多任务扰动。

---

## 7. 产物与后续

- Internal 逐例：`/tmp/eval_{B2,PlainAdapter,MSBNP}_internal_cases.csv`（临时，未入 Git）
- External 逐例：同上 `_external_cases.csv`；远端 FP 汇总 `/tmp/remote_fp_all.csv`；Bootstrap `/tmp/boot_ci.json`
- 外部预测：`local/id6_msnbp_fold0/external_pred/`（853）、`local/id6_hnfp_fold0/external_pred_plain/`（853）
- B2 外部预测复用 `local/evaluation_merged/het_merged/external_pred_ensemble/`
- 未保存逐例 CSV/JSON 到仓库；如需长期留档，请人工指定路径后再落盘。
- **不启动五折。** 等待人工决定是否终止 MSBNP 路线或重新设计。
