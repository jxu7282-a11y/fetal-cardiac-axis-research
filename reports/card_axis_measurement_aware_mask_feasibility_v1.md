# Measurement-aware Mask 变形可行性审计（v1）

日期：2026-12-07
状态：**DONE / 可行性证据整理；未训练、未推理新模型、未修改 GT/Fold/Manifest/Mask**

## 1. 研究问题

如果分割网络在训练时直接受 Card/Reference 角度监督，只改变同一张预测 Mask
并继续使用官方固定几何（ID4/ID5 各自 OBB 长轴按 `area × max(aspect−1,0.05)`
融合，ID6→ID1 质心连线为 Reference），官方 Card/Reference/Full 误差是否能
沿预期方向移动，以及需要多大幅度的 Mask 变形？

这是对“官方几何是否对可控 Mask 变形敏感”的**神谕可行性探针**，不是可部署的
模型，也不是新的结果排行榜。扰动方向由医生 GT 角选择，仅用于测量反向传播
所能见到的敏感性上界。

## 2. 评价一致性与自检

### 2.1 冻结数据划分（D-062）

本轮及后续所有早孕实验只使用 `local/phase0/fold_v2.csv`：

- MD5 `d4eb396bcb0befb3f8e62e26458767a2`；
- SHA256 `88b29820a45fd12715d9c911d3c3b93f9d6569c1c837ea11400e59714409d414`；
- `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`；
- Retrospective 621 例，Fold `0:125, 1:124, 2:124, 3:124, 4:124`；
- Multicenter 442 + Prospective 411 = 853 例，`fold=-1`、`external_test`。

不要使用 `/data5/xjx/zaoyun/data/j/manifest/fold.csv` 替换它：该原始文件采用
`StratifiedGroupKFold(..., random_state=2026)`，与 `fold_v2.csv` 在 621 例中
有 **481 例分配不同**。脚本加载时已写死上述计数、方法名与外部 `fold=-1`
检查，防止静默漂移。

- 数据：Retrospective 621 例；冻结 `fixed_gt_v1.csv`、`fold_v2.csv`；
  外部 Multicenter 442 与 Prospective 411 **完全未读取**。
- Mask：冻结 E0 OOF `local/phase12/card_axis_latent_corridor_pred_validation/pred_geometry_frozen.csv`
  中的 `pred_path`；未修改任何原始 Mask、GT 或 Fold。
- 官方链路：`load_label_mask` → `axes_from_mask` →
  `evaluate.py::evaluate_mask_dir`；Full 角为
  `acute_angle_between_lines(card, ref)`，轴误差为无向轴误差。
- 冻结基线自检：621 例重算与历史 E0 的 `pred_card_axis`/`pred_ref_axis`/
  `pred_full_angle` 逐例比较，最大差 `2.84e-14°` / `7.11e-15°`。
- 官方入口自检：同一 621 例经 `evaluate_mask_dir` 重算，Tolerance `1e-6°`
  通过；每类扰动另抽 20 例，用官方入口重新评价，28/28 组 `max_gap=0`。
- 统计：配对 Bootstrap 10000 次、seed 42，95% 百分位区间；与历史配对比较
  口径一致。所有病例级输出仅存于 `local/measurement_aware_mask_feasibility/`，
  不入 Git。

## 3. 变形探针

每个探针只作用于一个结构，保留原标签与背景，使用最近邻插值。

- `elong4/elong5`：沿该区域自身长轴各向异性缩放，按“哪个单区域轴更接近
  医生 Card 轴”决定增减该区域在 OBB 融合中的权重；步长 1/2/4/8%。
- `rotate4/rotate5`：绕区域质心小幅旋转 1/2/4/8°，方向朝向医生 Card 轴。
  旋转符号已用独立几何单测固定：OpenCV 图像坐标 `+10°` 对应规范角
  约 `−10°`。
- `shift4/shift5`：沿区域自身法向平移 1/2/4/8 px，方向朝向医生 Card 轴。
- `ref_id1_shift/ref_id6_shift`：沿当前 Reference 轴法向平移 1/2 px。

## 4. 全量结果（N=621）

冻结 E0：Card MAE `3.08796°`，Reference MAE `2.57487°`，
Full MAE `3.63862°`。

| 探针 | 步长 | Full MAE | ΔFull vs E0 | 95% CI | 改善比例 | Card MAE | Ref MAE | ID4 Dice | ID5 Dice |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| elong4 | 8% | 3.57870° | −0.05992° | [−0.09536, −0.02511] | 58.5% | 2.98663° | 2.57487° | 0.9731 | 1.0000 |
| elong5 | 8% | 3.60657° | −0.03205° | [−0.06411, +0.00161] | 60.9% | 3.03673° | 2.57487° | 1.0000 | 0.9733 |
| rotate4 | 2° | 3.51367° | −0.12495° | [−0.18717, −0.06460] | 60.1% | 2.83427° | 2.57487° | 0.9879 | 1.0000 |
| rotate4 | 4° | 3.47167° | −0.16696° | [−0.25862, −0.07909] | 58.0% | 2.71983° | 2.57487° | 0.9768 | 1.0000 |
| rotate4 | 8° | 3.48879° | −0.14983° | [−0.31359, +0.00733] | 55.2% | 2.65460° | 2.57487° | 0.9532 | 1.0000 |
| rotate5 | 2° | 3.54789° | −0.09074° | [−0.14160, −0.04026] | 58.5% | 2.95469° | 2.57487° | 1.0000 | 0.9886 |
| shift4 | 2 px | 3.59673° | −0.04189° | [−0.07774, −0.01157] | 50.7% | 3.05855° | 2.57487° | 0.9691 | 1.0000 |
| shift5 | 2 px | 3.62699° | −0.01164° | [−0.04964, +0.01912] | 47.2% | 3.11034° | 2.57487° | 1.0000 | 0.9703 |
| ref_id1_shift | 2 px | 3.50237° | −0.13626° | [−0.17411, −0.09897] | 64.3% | 3.08796° | 2.20621° | 1.0000 | 1.0000 |
| ref_id6_shift | 2 px | 3.42215° | −0.21647° | [−0.30189, −0.13345] | 61.2% | 3.08796° | 1.95630° | 1.0000 | 1.0000 |

完整 28 行见 `local/measurement_aware_mask_feasibility/summary.csv`；
每个探针的 621 例逐例结果见同目录 `cases_*.csv`。

## 5. 解读

1. **官方几何确实可被小幅、标签保持的 Mask 变形驱动。** ID4 旋转 2–4°
   使 Card MAE 下降 `0.17–0.25°`，Full MAE 配对下降 `0.125–0.167°`，
   95% CI 不含 0，且 ID4 Dice 仍为 `0.977–0.988`。这不是“分割完全不变”
   的几何后处理，而是分割输出本身可被角监督塑形。
2. **Card 比 Reference 更难驱动，且收益会饱和。** 平移、拉伸的收益小且
   非单调；ID4 旋转 4° 是本轮最佳 Card 探针，8° 反而回落。说明 OBB 对
   外轮廓方向并非线性响应，简单的“整体转 Mask”不能无限外推。
3. **Reference 端点位移比 Card 区域变形更有效。** 2 px 的 ID6 法向位移
   可把 Reference MAE 降到 `1.956°`、Full MAE 降到 `3.422°`，但这部分
   改善来自 ID6/ID1 质心几何，不能证明 Card 瓶颈已解决。
4. **单区域神谕仍不足以超过高年资三人共识。** 全量最佳单探针 Full MAE 为
   `3.422°`，仍高于共识 `2.898°`；即使同时把最佳 Card 和最佳 Reference
   探针的收益直接相加，也只是把两个各自的神谕上界拼在一起；这不是可部署
   的联合模型，且没有证据证明两种改善能在同一病例、同一 Mask 上同时发生。
   因此这批证据支持“值得做单一端到端角度约束模型”，但不支持直接声称
   该模型能超过医生共识，更不能把神谕扰动当作结果。
5. **与历史结论一致。** 之前 CA-2 的 GT ID4/ID5 置换只把 Full 从
   `3.580°` 降到 `3.347–3.414°`，且 CI 跨 0；本轮在 621 例上看到
   **分割形状可被驱动** 的新信号，但驱动幅度与历史 Oracle 上界同量级。
   这解释了为什么“只提升 Dice”无效，而“直接优化测量终点”仍值得作为
   下一个单模型假设，前提是它必须同时学习 Card 和 Reference，而不是
   推理时回退/拼接候选。

## 6. 判定

- **保留**：Measurement-aware 单一分割模型的可微代理训练假设。可微 PCA
  只允许作为训练代理，正式推理仍必须走官方 OBB/质心几何；不得把代理轴
  当作部署轴。
- **保留前置门槛**：Fold 0 预注册成功条件必须先于五折与外部评价；外部
  Multicenter/Prospective 不得参与选 epoch、阈值、loss 权重或模型。
- **不启动**：基于神谕方向、候选池、OBB/Skeleton 切换或区域可靠性融合的
  推理层。它们不能构成论文中的单一系统。

## 7. 复现

```bash
python scripts/47_measurement_aware_mask_feasibility.py --steps 1,2,4,8
```

输出：`local/measurement_aware_mask_feasibility/`（病例级 UID，仅本地）。
