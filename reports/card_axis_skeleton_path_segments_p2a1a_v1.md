# Skeleton-mid Next — P2-A1a：层次化分组与 Junction / Cycle 修正

**状态：DONE（仅限合成图结构与局部关系）；未运行 125 例，未计算角度指标。**
**日期：** 2026-12-07
**基线：** P2-A0、Phase 1 的 frozen Topology-aware 压缩图。

## 1. 本轮结论

P2-A0 的三个结构问题均已在合成图上修正并验证：

1. L1/L4 的连续主链现在可以跨多个 junction 形成有序链；L1 主链由 11 px + 8 px 组织为 19 px，L4 由 7 px + 6 px 组织为 13 px。
2. Figure-eight 的两个自环获得独立 `CycleIdentity`，共享的 `('J', (6, 6))` 仍记录在两个环上；环 rank 保持为 2。
3. L9 的 6 个端口对均通过 zone 内部原始像素路径验证；`(0, 1)` 形成了 17 px 穿越链，并保留了每组 3–4 条内部路径的差异。

本轮没有选择唯一主路径，没有设置角度或长度剪枝阈值，没有跨分量连接，也没有把图环解释为真实解剖环。

## 2. P2-A0 问题与修复机制

### 2.1 Level-1 主链被拆分

**P2-A0 的原因：** Level-1 只是“在本 junction 上看起来能直通”的边组，形成后不再跨 junction 追踪有序关系。L1 的 19 px 主干和 L4 的 13 px 主干因此被切在 junction 两侧。

**A1a 修复：**

- 原始压缩段全部保留，不删除、不重编号；
- 对每个 junction 端口枚举已验证的 `JunctionCrossing`；
- 每个段端只与“双向互选”的另一端建立有序连接；
- 互选基于无向轴向转向角，角小者为直通候选；长度只作为角度并列时的确定性次序，不作为剪枝条件；
- 非互选的所有组合仍完整保存在 crossing inventory 中，不因未进入主链而丢失；
- 一个开放链可跨越任意多个 junction；一个基础段最多归属一个开放链，分支臂保留为独立链。

**结果：** L1 得到 `(1, 2)` 19 px 链，L4 得到 `(5, 6)` 13 px 链；L2/L3 的对称与非对称 Y 不被迫指定唯一主干，仍保留多个转向假设。

### 2.2 Figure-eight 环身份合并

**P2-A0 的原因：** 两个自环的压缩边都与同一 junction 相连，简单边分组会把它们放入同一组。

**A1a 修复：**

- 自环直接建立一条独立 `CycleIdentity`，记录 `cycle_id`、共享 junction、原始段 ID 和像素边集合；
- 非自环环使用“先细分候选边、再取 biconnected block”的方式识别；
- 环不进入开放链，避免为形成开放路径而切断闭环；
- 原始 `cycle_rank` 保持不变。

**结果：** L6 输出两个独立环身份，junction 均为 `('J', (6, 6))`，开放链为 0，β1 = 2。L7 纯环保持闭环且不制造端点。

### 2.3 L9 只验证拓扑、没有验证穿越

**P2-A0 的原因：** 只检查了 zone 内部边与 β1 是否保留，没有回答“哪两个端口真的能穿过 zone”。

**A1a 修复：**

- 对每个 junction zone 枚举其端口；
- 只在原始 zone 子图中搜索端口像素间的 `all_simple_paths`；
- 每条 crossing 记录进入端口、离开端口、内部像素序列、转向角和内部路径条数；
- 若同一端口对有多条内部路径，保留完整候选库存，代表记录中的 `alternatives` 记录其数量；
- 不跨 zone、不跨分量，不绘制骨架中不存在的直线。

**结果：** L9 产生 6 个已验证端口对、每组 3–4 条内部路径，形成 17 px 穿越链；所有内部像素都属于原 zone。

## 3. 数据结构和数学定义

```text
SegmentPort
  segment_id, side ("u"/"v"), node, pixel,
  outward_tangent, tangent_pixels

JunctionCrossing
  junction_id, entry_port, exit_port,
  internal_pixels, internal_pixel_edges,
  forward_angle_deg, reverse_angle_deg,
  alternatives, zone_ambiguous

CycleIdentity
  cycle_id, junction_id, segment_ids,
  pixel_edges, status, uniqueness

PathChain
  chain_id, start_port, end_port,
  segment_ids, crossing_ids, pixels, length,
  continuation_rationale

OrderedHierarchy
  component_id, base_components,
  zone_nodes, ports, crossings, cycles, chains, cycle_rank
```

### 3.1 外向切线与转向角

端口切线取该段从 junction 向外的连续像素窗口；默认窗口最多 9 个像素。若段太短或端点不匹配，切线记为缺失，不补值。

对两个外向切线 \(t_a, t_b\)，使用无向轴向差：

\[
\theta(a,b) = \left|((\operatorname{atan2}(t_{a,y},t_{a,x})
 - \operatorname{atan2}(t_{b,y},t_{b,x}) + 90^\circ) \bmod 180^\circ) - 90^\circ\right|
\]

范围为 \(0^\circ\)–\(90^\circ\)。**直线延续对应 0°，不是 180°。** 原任务中“两外向切线接近 180°”的表述若指“方向相反”，应改写为无向轴向差接近 0°；本实现采用后者。

### 3.2 双向互选

对段端 \(e\) 的每个已验证 crossing，按
\((\theta, -(\ell_a+\ell_b), \text{端口键}, \text{内部像素序列})\)
排序。只有 \(e\) 选中的另一端也反向选中 \(e\) 时，才建立开放链连接。该规则不设置绝对角度阈值；转向角较大的组合仍可能存在于 crossing inventory，但不会自动并入主链。

### 3.3 Cycle Identity

- 自环：一个压缩自环对应一个独立 cycle identity；
- 非自环：把候选边细分为两条辅助边后，搜索包含该候选边的 biconnected block；
- block 的 β1 = 边数 − 节点数 + 1；
- β1 = 1 标记 `simple_cycle`；β1 > 1 标记 `cycle_block`，并明确记为 `non_unique`，不强拆成多个简单环。

这保留了“两个环共享 junction 不等于同一个环”的身份信息，同时承认复杂 block 的唯一分解并不总是存在。

## 4. APP2 思想与二维适配

| 原始 APP2 机制 | 当前二维适配 |
|---|---|
| 从 soma/root 开始的层次追踪 | 无根；以端点、junction 端口、纯环锚点组织 |
| long-segment-first | 先保留原始段，再以互选 transition 形成连续链；不以长度删除短段 |
| 局部图像块证据决定延续 | 用骨架外向切线、已验证像素穿越和图结构决定局部关系 |
| 单一追踪路径 | 多假设 inventory；不选唯一主路径 |
| 分支剪枝 | 仅区分开放链与环身份；不设剪枝阈值 |

关键保留：**长段优先的组织顺序、局部连续性、多假设并存。**
关键修改：**无 soma 根、无综合评分、无唯一主路径、无阈值剪枝。**

## 5. 合成测试

复用 P2-A0 的 L1、L2、L3、L4、L5、L6、L7、L8、L9 原始结构；新增 L10（两个连续 junction 的主链）和 L11（两个有桥连接的环）。

```bash
python scripts/card_axis_skeleton_path_segments_p2a1a.py
```

| 测试 | 分量 | 段 | zone | crossing | 开放链 | 环 | 最长链 | 无损 | 顺序不变 |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| L1 长直线 + 短侧枝 | 1 | 3 | 1 | 3 | 2 | 0 | 19.00 | 是 | 是 |
| L2 非对称 Y | 1 | 3 | 1 | 3 | 2 | 0 | 5.83 | 是 | 是 |
| L3 对称 Y | 1 | 3 | 1 | 3 | 2 | 0 | 4.83 | 是 | 是 |
| L4 多级分叉 | 1 | 7 | 3 | 9 | 5 | 0 | 13.00 | 是 | 是 |
| L5 主路径 + 侧环 | 1 | 4 | 2 | 3 | 2 | 1 | 15.00 | 是 | 是 |
| L6 Figure-eight | 1 | 2 | 1 | 0 | 0 | 2 | 0.00 | 是 | 是 |
| L7 纯闭环 | 1 | 1 | 0 | 0 | 0 | 1 | 0.00 | 是 | 是 |
| L8 两个独立分量 | 2 | 2 | 0 | 0 | 2 | 0 | 8.00 | 是 | 是 |
| L9 密集 junction zone | 1 | 6 | 1 | 6 | 3 | 2 | 17.00 | 是 | 是 |
| L10 连续两个 junction | 1 | 5 | 2 | 6 | 4 | 0 | 12.00 | 是 | 是 |
| L11 两环有桥连接 | 1 | 3 | 2 | 0 | 1 | 2 | 5.00 | 是 | 是 |

每类测试同时通过以下结构检查：

- 原始像素边 = 压缩段边 ∪ zone 内部边，且二者不重叠；
- 所有压缩段均保留（开放链或环身份中）；
- 每条链的每一对相邻像素都是原始像素边；
- 每条 crossing 的内部像素均在原 junction zone 内；
- `cycle_rank` 保持不变；
- 输入像素顺序反转后，层次签名完全一致。

### 5.1 关键验收结果

1. **L1/L4 主链跨 junction：** 是。L1 为 19 px，L4 为 13 px。
2. **Figure-eight 两个独立 Cycle Identity：** 是。两个自环各有独立 ID，均关联共享 junction。
3. **L9 原始骨架验证穿越：** 是。6 个端口对全部由 zone 内部真实像素路径验证，最长穿越链 17 px。
4. **无法处理的复杂结构：** 无“静默失败”；但 L5/L6 的复杂共享 junction 会保留为非唯一 `cycle_block`，这是有记录的限制，不是强行拆分。
5. **是否进入 P2-A1b：** 有条件具备。图结构、局部链接和环身份已具备，但完整候选生成前仍需明确跨 junction 的分支组合和复杂 cycle block 的评估隔离。

## 6. 已知失败与限制

1. **未在 125 例真实 Mask 上运行。** 本轮只验证固定合成结构；真实骨架的噪声、短段方向不稳定和多个邻近 zone 尚未评估。
2. **未做全局候选选择。** `PathChain` 是结构链，不是评分后的主路径；A1-0 的“短路径支配”在组织层被阻断，但尚未用真实候选比较验证。
3. **共享 junction 的多个闭环可能形成非唯一 `cycle_block`。** L5/L6 的结构保留完整，但当一个 biconnected block 含多个独立环时，cycle identity 不是唯一简单环分解；P2-A1b 需按 block 处理，不能假装得到唯一的两个环。
4. **L11 的两环通过真实桥连接，但不共享同一 junction。** 两个环身份独立；该测试不替代 Figure-eight 的共享 junction 测试。
5. **L9 的内部路径选择只在局部进行。** 同一端口对可能有多条内部像素路径；当前保留全部路径库存，尚未决定哪条应进入完整主路径。
6. **短段切线不稳定。** 2–3 px 段的切线分辨率有限；本轮不依赖短段角度的绝对值作最终判决。
7. **单例合成规模有限。** 尚未覆盖真实 Mask 的大规模边界噪声、非平面粗细变化和复杂多重 junction。

## 7. 是否具备进入 P2-A1b

**有条件具备。**

支持条件：

- L1/L4 主链可跨多个 junction 组织；
- Figure-eight 已有独立 cycle identity 与共享 junction 关联；
- L9 已产生经过原始像素验证的局部穿越候选；
- 所有测试无损、顺序不变、无跨分量连接；
- 原始段、像素边和 cycle rank 均可回溯。

P2-A1b 前必须明确：

1. **完整候选定义：** 如何从多个开放链、分支臂和 ring block 组合成可比较的完整候选，而不是单链自动当主路径。
2. **复杂 cycle block 策略：** 对 β1 > 1 的 block，保留 block 级候选，不强行唯一分解。
3. **局部穿越选择：** 多内部路径时，何者进入候选必须有预注册规则，不能按真实角度误差调参。
4. **评估隔离：** 不得在 Fold 0 125 例上按 GT/医生角度选择阈值或规则。
5. **临床边界：** 本轮结果只支持“结构表达可行”，不支持任何 Card/Full Angle 改善结论。

## 8. 文件与复现

只新增：

- `scripts/card_axis_skeleton_path_segments_p2a1a.py`
- `reports/card_axis_skeleton_path_segments_p2a1a_v1.md`

复现：

```bash
python scripts/card_axis_skeleton_path_segments_p2a1a.py
```

脚本不读取 125 例 Pred Mask、GT 或医生角度，不保存 CSV/JSON/图片/日志，不执行 Git 写操作。
