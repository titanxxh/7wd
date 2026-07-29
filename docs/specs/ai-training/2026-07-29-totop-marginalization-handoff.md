# Handoff：toTop 边缘化票（问题背景与解决思路）

日期：2026-07-29。分支 `develop`。
状态：调研交接文档（非预注册票）。下一步是据此起草正式 spec 票并经用户
确认后实施。

## 一、问题背景

### 回收史（细节见 spec，勿重复调查）

v1 canonical gate 曾隔离 122 局。经六批转换器/引擎修复，admitted 0 → 66，
`no_compatible_world` 清零。全部记录在：
`docs/specs/ai-training/2026-07-28-demonstration-corpus-v3-policy-scale.md`
（"v3 冻结前的 bug 修复记录"各节，commit 3f56dcc…3745c6f 区间）。

**剩余 56 局全部定性为同一种数据固有缺失**：`choose_divinity_from_deck`
（BGA state 62，整堆查看神系牌堆选 1 张）之后，玩家把剩余牌中一张放回堆顶
（动作第二参 `divinityIdToTop`）。这是玩家私有选择，BGA replay 通知流完全
不披露（`returnDivinities` 通知只有 types 无顺序）。分叉后该神系牌堆整局
再未被观测 → 多个兼容世界的训练轨迹哈希不同 → 按"宁隔离不编造"gate 隔离。

（对比：若分叉后该牌堆**又**被抽 2 张进 selection，`_private.divinities`
的展示序可剪掉错误世界——这是第六批修复 `_divinity_selection_matches`，
commit 36cb93c，已回收 9 局。那 9 局有真值，不属于本票范围，且本票改动
不得破坏它们的真值剪枝。）

### 案例桌（原始 json 在 `training-games/bga/<tableid>.json`，私有勿外传）

- **881439281**：最纯净案例。分歧仅在整局最后一个动作（决策 127/128）：
  玩家 fromDeck 看到神 7/8/9 选了 7，剩余 8/9 的 toTop 不可知，候选动作
  2299（toTop=8）与 2300（toTop=9）均兼容；128 个信息状态张量逐位一致，
  仅终局动作标签不唯一，整局 128 个样本因此全部丢弃。
- 其余 55 局：分叉后行动玩家后续决策的信息状态张量也有差异（分类
  `choose_from_deck_args+divinity_order`），因为 toTop 是行动玩家的真实
  私有知识，合法地进入他自己的张量（事件历史区 + placement 区）。

### 与 payment 先例的两个结构差异（本票的核心难点）

先例：`_training_trajectory_hash`（`tools/ai/bga_canonical.py:1179`）把
`choose_payment_symbol` 子决策样本整个过滤掉；单测
`tools/ai/tests/test_bga_canonical.py:160`。设计出处：
`docs/specs/ai-training/2026-07-14-02-php-cpp-rule-parity.md:114-116`。
注意：该训练侧过滤行为目前**没有**正式 spec 记录，本票应顺手补记。

差异 1：toTop 不是独立子决策，是打包进 `choose_divinity_from_deck` 动作
id 的参数（如 2298=toTop 缺省、2299=toTop=8、2300=toTop=9，同一决策的
不同动作）。不能丢样本，只能把动作 id 按 divinityId 折叠成等价类。

差异 2：toTop 会进行动玩家后续的信息状态张量（payment 符号对张量零影响）。
差异位：事件区 kind 21 的字段 5–8（choose_from_deck 动作参数）、placement
区 field 1 值 123–138（divinity 材料）的顺序位。张量布局常量：HEADER=138、
每 placement 条目 6 字段、183 材料，事件区每条 14 宽（见
`tools/ai/diagnostics/classify_isolated_games.py`）。

## 二、拟议方案（最小方案）

只动转换器 `tools/ai/bga_canonical.py`，不动引擎/动作空间/张量布局：

1. `_training_trajectory_hash` 规范化：`choose_divinity_from_deck` 样本的
   `expert_action_id`/`legal_action_ids` 按 divinityId 折叠等价类；
   `information_state` 哈希前掩码上述 toTop 派生位。
2. 样本导出：轨迹归一后选确定性代表世界（如 toTop 取最小 id）；须有
   "该分叉已被后续披露消解"的判定，保证第六批 9 局仍走真值剪枝不折叠。
3. **预注册取舍决策（最大分歧点，需用户拍板）**：代表世界张量中行动玩家
   后续状态的 toTop 位是编造值。选项 A：接受（低频低信息特征，风险是策略
   以假特征为条件）；选项 B：导出时置零（更诚实，但张量与引擎生成值不再
   逐位一致，破坏 golden 对拍语义）。
4. 明确不改：C++ 引擎、动作 registry、BC/评测代码、v1/v2 冻结物。
   重路线（引擎拆独立子决策）已评估为不建议——动作空间变化连带 checkpoint/
   bots/golden 全失效，且与 v3 票"抓取期间不改引擎"边界冲突。

成功标准：golden replay gate dataset/manifest 哈希逐位不变（五局不含该
场景）；122 局隔离审计重跑 56 局全部转 admitted、既有 66 局回收不变；
转换器单测全绿（当前 12 个）。

## 三、环境与工具（踩过的坑）

- Python 跑转换器需要：
  `PYTHONPATH=/tmp/seven-wonders-duel-clang/open_spiel-build/python:. .venv/bin/python ...`
  （pyspiel 是构建产物不在 venv；见 AGENTS.md）。
- 诊断脚本（已收进 repo，`tools/ai/diagnostics/`，均需上述 PYTHONPATH
  且从 repo 根运行）：
  - `classify_isolated_games.py`：122 局隔离逐桌张量级分类审计
    （admitted / ambiguous+差异位种类），最近一轮输出记录在 v3 spec 终账。
  - `dig_trajectory_divergence.py [tableid]`：对比一局两组兼容世界的
    样本序列，打印首个分歧样本的动作/合法集差异。
  - `decode_divergent_decision.py [tableid] [decision_index]`：解码指定
    决策的候选动作语义与 `_private` 披露内容。
- 审计脚本 bypass 轨迹哈希的手法：临时替换 `bc._training_trajectory_hash`
  取全部 worlds 再分组（见 classify_isolated_games.py）。
- 转换器测试：`PYTHONPATH=... .venv/bin/python -m unittest
  tools.ai.tests.test_bga_canonical`。

## 四、项目纪律（必须遵守）

- 宁隔离不编造；Test/Validation 集与已消费评估根域保持未读。
- v3 票边界：抓取期间修 bug 须记录并重跑受影响 gate（见 v3 spec"边界"节）。
- 每次转换器/引擎改动后 golden gate 哈希必须逐位一致才算过。
- spec 先行：先立票预注册方案与取舍，经用户确认再实施。
- 长运行必须有进度汇报（逐步落盘/打点）。

## 五、下一步建议顺序

1. 读 v3 spec 第六批与终账两节 + 本文档，确认背景。
2. 起草新 spec 票（含取舍决策 A/B 供用户选择），路径按惯例
   `docs/specs/ai-training/2026-07-29-totop-marginalization-*.md`。
3. 用户确认后实施：改 `_training_trajectory_hash` → 单测 → golden gate →
   122 局审计重跑 → spec 回填新鲜证据。
