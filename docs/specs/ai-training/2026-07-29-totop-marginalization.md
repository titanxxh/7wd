# toTop 边缘化：choose_divinity_from_deck 隔离 56 局回收

状态：已实施并验证（2026-07-29）；取舍决策选项 A（用户拍板）

## 问题

v1 canonical gate 剩余 56 局隔离全部定性为同一种数据固有缺失（调查记录
见 `2026-07-28-demonstration-corpus-v3-policy-scale.md` 第三至六批与回收
终账）：`choose_divinity_from_deck`（BGA state 62）之后，玩家把剩余神系
牌中一张放回堆顶（动作第二参 `divinityIdToTop`）。该私有选择在 BGA
replay 通知流中完全不披露（`returnDivinities` 只有 types 无顺序），分叉
后该神系牌堆整局再未被观测 → 多个兼容世界的训练轨迹哈希不同 →
`ambiguous_training_trajectory` 隔离。

toTop 本就无监督信号（策略学不到它），但它污染了整局其余样本的准入。
最纯净案例桌 881439281：分歧仅在整局最后一个动作（d127/128），候选
2299（toTop=8）与 2300（toTop=9）均兼容、128 个信息状态张量逐位一致，
仅终局动作标签不唯一，128 个样本全部丢弃。其余 55 局分叉后行动玩家
后续张量也有 toTop 派生差异（事件区 kind 21 字段 5–8、placement 区
field 1 值 123–138 的顺序位）。

## 先例与补记：choose_payment_symbol 训练侧过滤

`_training_trajectory_hash`（`tools/ai/bga_canonical.py:1179`）与
`convert_capture` 的样本导出均把 `choose_payment_symbol` 子决策样本
整个过滤掉；单测 `tools/ai/tests/test_bga_canonical.py:160`。设计出处
`2026-07-14-02-php-cpp-rule-parity.md:114-116`，此前无正式 spec 记录，
本票在此补记：**payment 符号选择对信息状态张量零影响且无监督价值，
训练轨迹等价性与样本导出均将其排除。**

toTop 与该先例的两个结构差异，决定本票不能照抄丢样本：

1. toTop 不是独立子决策，是打包进 `choose_divinity_from_deck` 动作 id
   的参数（registry 家族 45 个动作 = 15 个 divinityId × toTop 变体，
   如 2298=缺省、2299=toTop=8、2300=toTop=9 同属一个决策）。不能丢
   样本，只能把动作 id 按 divinityId 折叠成等价类。
2. toTop 是行动玩家的真实私有知识，合法进入他后续的信息状态张量；
   payment 符号对张量零影响。

## 方案（只动转换器 `tools/ai/bga_canonical.py`）

1. **轨迹哈希归一化**（`_training_trajectory_hash`）：
   - 动作折叠：`choose_divinity_from_deck` 样本的 `expert_action_id` 与
     `legal_action_ids` 经 registry（`_registry()["entries"]` 的
     `data["divinityId"]`）折叠为该 divinityId 等价类的最小 action_id。
   - 张量掩码：`information_state` 哈希前掩掉 toTop 派生位——事件区
     kind 21 条目的字段 5–8 置零；placement 区 field 1 值 123–138
     （divinity 材料）的条目从原槽位序中剥离、按规范序（条目 6 字段
     字典序）排序后并入哈希，即对这些条目取多重集语义、丢弃槽序。
     张量布局常量：HEADER=138、每 placement 条目 6 字段、183 材料、
     事件区每条 14 宽（与 `tools/ai/diagnostics/classify_isolated_games.py`
     一致）。
2. **代表世界**：`convert_capture` 取 `completed[0]` 不变。现有遍历序
   （分叉子世界按 action id 升序追加）保证这等价于每个歧义分叉点取
   最小兼容动作 id（toTop 最小），确定性成立。
3. **与第六批真值剪枝的兼容性**：有后续披露的局（第六批 9 局，
   `_divinity_selection_matches`，commit 36cb93c）的错误世界在
   `_compatible_state` 阶段即被剪掉，先于终局哈希比较；折叠只作用于
   存活世界的哈希，不改变这 9 局的样本内容。无需显式"分叉已消解"
   判定，以验收标准（既有 66 局回收样本不变）兜底。
4. **取舍决策（已拍板：选项 A）**：代表世界张量中行动玩家后续状态的
   toTop 派生位是编造值（低频低信息特征），照原值导出，不置零。
   弃选 B（导出置零）的理由：置零使张量与引擎生成值不再逐位一致，
   破坏 golden 对拍语义。

## 边界（明确不改）

- C++ 引擎、动作 registry、张量布局、BC/评测代码、v1/v2 冻结物。
- 重路线（引擎拆 toTop 为独立子决策）已评估为不建议：动作空间变化
  连带 checkpoint/bots/golden 全失效，且与 v3 票"抓取期间不改引擎"
  边界冲突。
- 宁隔离不编造原则的适用界定：本票折叠的是**无监督信号且策略不学**
  的参数位，样本监督目标（divinityId）全部有真值；不编造监督信号。

## 成功标准

1. golden replay gate dataset/manifest 语义哈希与冻结存档逐位一致
   （golden 五局不含该场景）。
2. 122 局隔离审计重跑（`classify_isolated_games.py`）：56 局
   `divinityIdToTop` 类全部转 admitted；既有 66 局回收不变（含第六批
   9 局仍走真值剪枝、样本逐位不变）。
3. 转换器单测全绿（当前 12 个 + 本票新增折叠/掩码单测，含桌
   881439281 场景的最小复现）。
4. 回收在阶段二 v3 重转换时统一生效，v1/v2 冻结语料不动。

## 实施顺序

1. 改 `_training_trajectory_hash`（折叠 + 掩码）→ 新增单测 → 全部单测。
2. golden gate 重跑，哈希逐位对拍。
3. 122 局审计重跑（长运行，逐桌落盘打点），核对成功标准 2。
4. spec 回填新鲜证据（审计计数、golden 哈希结论、commit id）。

## 新鲜证据（2026-07-29 实施回填，commit `1dc9dc5`）

### 实施与预注册的三处偏差（均已定性）

1. **掩码精化**：placement 区掩码从"多重集语义"精化为——条目满足
   `field1∈[123,138] 且 zone==kDeck(张量值 2)` 才剥离，剥离时 position
   字段置零后按条目字典序排序并入哈希。限定 zone 是因为 pantheon 等
   区的 divinity 位置是公开真值，不得折叠；置零 position 是因为排序键
   `(zone, owner, position, flags, material)` 使 toTop 分叉表现为同槽位
   material 互换，纯多重集不消歧。事件区掩码照预注册（kind 21 条目
   字段 5–8 置零）。`next_information_state` 改为 `_finish_sample` 存
   原张量、哈希时掩码、`convert_capture` 导出前转回 sha256（导出行与
   manifest 逐位不变）。
2. **新增 fromTopCards 展示披露真值剪枝**（预注册未含，实施中发现）：
   审计首轮 3 桌（878963830、784730481、884586772）折叠后仍歧义，
   归因为 toTop 分叉牌进入后续 `chooseDivinityFromTopCards` 的堆顶
   展示窗口，两世界合法动作集不同（真实信息差异，不可折叠）。但该
   决策的 `_private.divinityIds` 完整披露了玩家所见堆顶神 id 集合，
   此前未被利用。照第六批先例在 `_compatible_state` 注入集合对比
   剪枝（合法动作解码的 divinityId 集合 != 披露集合则剪世界），
   3 桌全部转为真值剪枝回收。真值剪枝先于终局哈希折叠，优先级正确。
3. **56 局中 1 桌（873383700）未转 admitted**：toTop 歧义消解后暴露
   为 `expert_decision_count_mismatch`——缺失样本的决策是 wonder 13
   的 `actionSkipTriggerUnpreparedConspiracy` 空决策（第四五批双向
   容错的"BGA 多出空 skip 决策"路径不产生样本，与 count gate 冲突）。
   与既有同类 3 桌（879205528、872644359、878777238）完全同源，属
   独立既有缺陷类，超本票边界，保持隔离，另立票处理。

### 验证结果

- 转换器单测 15/15（新增 3 个：动作折叠等价类、张量掩码语义、
  fromTopCards 映射）。
- golden gate：`artifacts/bga-canonical/golden/` 的 dataset.jsonl
  （sha256 `5ea0d50e…`）与 manifest.json（sha256 `f8ee788b…`）均与
  冻结存档**文件级逐位一致**，折叠+掩码后与剪枝补丁后各复验一次。
- 122 局隔离对比审计（`tools/ai/diagnostics/audit_totop_marginalization.py`，
  基线=HEAD c2f13ff 转换器，逐桌落盘 `.scratch/totop-audit.jsonl`）：
  - **63 桌 recovered_unchanged**：新旧均 admitted 且 trajectory_sha256
    逐位相同（含第六批 9 局真值剪枝，无一回归）。
  - **55 桌 newly_admitted**：toTop 类回收（含最纯净案例 881439281，
    128 决策/128 样本全部回收；含 fromTopCards 剪枝回收的 3 桌）。
  - **4 桌 expert_decision_count_mismatch**：3 桌新旧一致（终账
    "66 局回收"是 classify 口径；这 3 桌在 convert 全程口径下本就被
    count gate 拦，非本票引入）+ 873383700 新暴露（见偏差 3）。
- 净效果：122 局 canonical 隔离在 convert 全程口径下 admitted
  63 → **118**（+55 局 ≈ 现有 242 局训练集的 +22.7%）；回收在阶段二
  v3 重转换时统一生效，v1/v2 冻结语料未动。
