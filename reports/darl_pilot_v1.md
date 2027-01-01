# DARL Frozen-Feature Probe 与单折 Pilot 报告 v1

**日期：** 2027-01-01
**范围：** Retrospective 621；outer Fold 1（124），inner Fold 2（124），train Fold 0/3/4（373）；External 853 未访问。
**最终判定：** **NO-GO**。DARL V1 未改善最终 Full Angle；预测残差近似常数，双向交互未带来有意义的病例级收益；不扩五折、不做外部/医生优越性宣称。

## 1. Frozen Feature Residual Probe

从既有 SEL-L 冻结缓存构建 Stage 3/4/5 的 2×2 区域 Token（ID1/4/5/6；621 例、每结构 4 Token/Stage 全部有效），仅用 train Fold 0/3/4 拟合、inner Fold 2 评价；outer Fold 1 不参与探针。主 Ridge alpha=10000，预测相对 Card0/Hull 的 ±8° 有界 signed residual。

| 方法（inner Fold 2，N=124） | Card MAE | Ref MAE | Full MAE | Full 有效 N |
|---|---:|---:|---:|---:|
| E0：SEL-L + Hull | 2.331 | 2.377 | 2.552 | 123/124 |
| 图像盲常数残差对照 | 2.334 | 2.335 | 2.540 | 123/124 |
| Geometry-only 联合 Ridge | 2.326 | 2.315 | 2.523 | 123/124 |
| Feature-only Ridge | 2.629 | 2.380 | 2.678 | 123/124 |
| Feature + Geometry Ridge | 2.611 | 2.366 | 2.673 | 123/124 |

- alpha=1000/10000/100000 的 Full MAE：geometry-only `2.536/2.523/2.538`；feature+geometry `3.436/2.673/2.558`。特征模型始终未超过 E0。
- Feature+geometry 相对 E0：Card `+0.280°`（CI `[+0.111,+0.446]`，显著变差）、Ref `−0.011°`（CI `[−0.073,+0.050]`）、Full `+0.121°`（CI `[−0.040,+0.280]`）；相对 geometry-only 的 Full 为 `+0.150°`（CI `[+0.029,+0.267]`，显著更差）。
- **判断：** 线性探针没有发现 SEL-L 特征增量；geometry-only 仅有 `−0.029°` Full 点估计改善。由于线性探针不能检验非线性双向交互，且无明确灾难性退化，按预授权规则进入低成本 Pilot，而非宣称探针正向通过。

## 2. Pilot 配置与 GPU

- 冻结配置：outer Fold 1、inner Fold 2、train 0/3/4；seed 42；batch 16；AdamW lr `1e-3`、wd `0.01`、cosine；最多 80 epoch、patience 12；按 inner Fold 2 Full Angle MAE 选模（Reference 为 tie-breaker）。
- 初始化：残差头末层零初始化，epoch 0 严格等于 SEL-L + Hull；SEL-L 全部权重冻结，不使用 HET-Merged。
- GPU：E1 使用 GPU1（`GPU-f4174f4f-a1b7-c88b-1eea-e8ec6688ecf3`，PID `3234152`）；E2 使用 GPU2（`GPU-f039d5f5-2b85-1055-5c5f-6683dca06d0d`，PID `3234234`）；E3 使用 GPU3（`GPU-60319272-1064-9771-9d89-b2a3e7232681`，PID `3234326`）。未触碰 GPU0/4–7 其他任务，当前无本轮残留进程。

## 3. 单折 Pilot 结果

| 方法 | 参数量 | Epochs / best | Card MAE | Ref MAE | Full MAE | Full MedAE | Full P95 | Full >10°/>20° | Ref/Card/Full N |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E0：SEL-L + Hull | 0 | — | 2.4435 | 2.0157 | **2.7743** | 2.0495 | **7.0278** | 3 / 1 | 124/122/122 |
| Geometry-only Ridge | 86 特征 | — | 2.4324 | 1.9688 | 2.8064 | — | — | 3 / 1 | 124/122/122 |
| E1：独立双轴 Adapter | 259,202 | 16 / 4 | 2.4500 | 1.9935 | 2.7831 | 2.1442 | 7.1510 | 3 / 1 | 124/122/122 |
| E2：E1 + GB-CTA | 592,138 | 27 / 15 | 2.4439 | 1.9961 | 2.7811 | 2.1091 | 7.1387 | 3 / 1 | 124/122/122 |
| E3：E2 + Full 一致性 | 592,138 | 20 / 8 | 2.4628 | 1.9989 | 2.7853 | 2.1439 | 7.2063 | 3 / 1 | 124/122/122 |

**关键配对比较（Δ = 候选 − 基线；10,000 次配对 Bootstrap，seed 42）：**

| 比较 | Card Δ [95% CI] | Reference Δ [95% CI] | Full Δ [95% CI] | Full 改善/恶化 |
|---|---|---|---|---:|
| E1 − E0 | +0.0064 `[+0.0005,+0.0122]` | −0.0222 `[−0.0418,−0.0017]` | +0.0088 `[−0.0170,+0.0349]` | 57 / 65 |
| E2 − E0 | +0.0003 `[−0.0006,+0.0012]` | −0.0196 `[−0.0383,−0.0003]` | +0.0068 `[−0.0127,+0.0262]` | 58 / 64 |
| E3 − E0 | +0.0193 `[+0.0042,+0.0342]` | −0.0168 `[−0.0328,−0.0004]` | +0.0109 `[−0.0209,+0.0429]` | 57 / 65 |
| **E2 − E1** | **−0.0061 `[−0.0114,−0.0007]`** | +0.0026 `[+0.0007,+0.0044]` | **−0.0020 `[−0.0087,+0.0047]`** | 65 / 57 |
| **E3 − E2** | **+0.0190 `[+0.0042,+0.0333]`** | +0.0028 `[−0.0002,+0.0058]` | **+0.0042 `[−0.0084,+0.0167]`** | 57 / 65 |
| E2 − Geometry | +0.0114 `[−0.0117,+0.0346]` | +0.0273 `[−0.0172,+0.0716]` | −0.0253 `[−0.0707,+0.0205]` | 65 / 57 |

- 相对 E0 的改善/恶化病例数：Reference 在 E1/E2/E3 均为 `73/51`；Card 分别为 `48/74`、`52/70`、`47/75`；Full 见表。E2−E1 的 Card/Ref 为 `74/48` 与 `46/78`，E3−E2 为 `47/75` 与 `51/73`。
- E2 相比 E1 仅带来 `−0.0020°` 的 Full 点估计变化（CI 跨 0），同时 Card 略好、Reference 略差；双向交互没有形成稳定的 Full 收益。
- E1/E2/E3 相对 E0 的 Full 点估计均略差（`+0.0068°` 至 `+0.0109°`，CI 均跨 0）；Reference 的约 `0.02°` 改善未转化为 Full 改善，Card 在 E1/E3 出现小幅显著退化。
- E3 的 Full 几何一致性监督相对 E2 使 Card 显著变差 `+0.0190°`，Full 点估计变差 `+0.0042°`，未显示联合优化价值。
- 所有方法 Full >10°/>20° 计数均为 `3/1`，无严重误差增加；Ref/Card/Full 有效 N 与 E0 完全一致。

## 4. 机制诊断

- **预测残差近似常数：** outer Fold 1 上 Card 残差 std 为 E1 `0.007°`、E2 `0.004°`、E3 `0.012°`；Reference 残差 std 为 `0.010/0.005/0.006°`。与真实病例残差的相关性接近 0（E2 Card `−0.049`、Ref `−0.002`）。模型主要学到全局小偏置，而非病例级解剖关系。
- **梯度冲突：** E2/E3 共享 GB-CTA 参数 334,088 个；Card/Ref 梯度余弦均值分别 `−2.4e−5` / `+2.2e−5`，范数约 `1.0–1.3e−4` 与 `1.0e−4`，近似正交，冲突 batch 比例约 50%（符号随机）。没有系统性梯度冲突，PCGrad/CAGrad/GradNorm 不应引入。
- **复杂度：** E2 比 E1 多 332,936 参数，但 Full 仅改善 `0.002°` 且 CI 跨 0；新增复杂度没有换取临床终点收益。

## 5. 最终结论与下一步

**NO-GO。** DARL V1 未改善 Full Angle，未超过 Hull 基线，Reference 的小幅改善被 Card/几何耦合抵消；E2−E1 与 E3−E2 均无有意义的 Full 收益，残差近似常数。按预注册规则停止：

1. 不扩展到其余四折，不访问 External 853，不进行医生优越性评价。
2. 不调整 learning rate、层数、gate、loss 权重或 seed 后在同一 Fold 1 重试。
3. 若继续 DARL 路线，必须提出新的独立信息源（如模型概率图/原始 B-mode 局部证据）并重新预注册；当前 SEL-L 2×2 Token + 双向交互方案关闭。
4. 本结果仅代表单折可行性，受 frozen-OOF stacking 基座依赖限制，不构成五折或外部结论。

## 6. 产物

- Probe 汇总：`local/darl_pilot_v1/probe_summary.json`
- 区域 Token 缓存：`local/darl_pilot_v1/region_tokens_v1.npz`（audit：`region_tokens_v1_audit.json`）
- Pilot 汇总：`local/darl_pilot_v1/formal_v1/pilot_comparison.json`
- 日志：`local/darl_pilot_v1/formal_v1/logs/`
- Checkpoint：
  - E1：`local/darl_pilot_v1/formal_v1/runs/E1/fold_1_best.pt`，SHA256 `f6199a110a770fba00d39a8b8297c45057258975aee1466f9df80551a83a657a`
  - E2：`local/darl_pilot_v1/formal_v1/runs/E2/fold_1_best.pt`，SHA256 `49f69f478dcc11c35a6f32bf0461cc7717b6dc58097631e1c46b98125bb2ee9b`
  - E3：`local/darl_pilot_v1/formal_v1/runs/E3/fold_1_best.pt`，SHA256 `9bbcf856160037923681c7aa568b920fd69aa49a3c6431bea1060cd5262ed9df`
