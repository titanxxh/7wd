# 示范语料 v3 扩容与 BC Policy 起点抬升

状态：预注册冻结（2026-07-28）；抓取进行中

## 问题

value warm-up 排除链完成后（#17–#24、shrinkage 票、streaming 票），policy
侧是唯一有已证明正向信号的方向：policy NLL 在 33 → 129 → 242 局上单调
改善且未饱和，而现有 BC Policy 对 `one_step:v1` 的 Development paired
score 仅 `0.17578125`（D0 基线）。本票把示范语料从 v2 的 563 份来源扩到
候选池上限，重建 canonical corpus v3，重训 policy-only BC，并以 OneStep
Development 对战直接度量起点是否被抬高。

## 阶段一：抓取（机械，多天）

- 队列：`training-games/bga/scheduled-replay-queue.txt`，冻结时 3,660 桌。
- 工具：`tools/ai/run_bga_capture_cycle.cjs`，3 账号轮转，每账号抓到
  BGA 每日 replay 限额，队列原子消费；每天至多一轮 cycle。
- 抓取只新增私有来源文件；v1/v2 来源清单与一切既有冻结物不变。
- 停止条件：队列耗尽，或连续两轮 cycle 消费为零（账号会话/限额异常时
  修复会话后继续，不改队列内容）。

## 阶段二：corpus v3 冻结

- 抓取停止后，冻结 v3 来源清单及 SHA256，用**不变的** canonical 转换器
  （SHA256 必须等于 v1/v2 的 `bd4ec379…`）重跑资格与 canonical gate；
  报告 admitted/quarantined 逐类计数。
- **v3 恢复监督 held-out**：只从此前从未进入任何训练、选模或诊断的
  示范划分组中冻结，至少 40 局且 30 个全新组；在 BC 训练合同冻结前
  保持未读。已消费 held-out（v1 `bc_holdout`、38 局恢复 held-out）及
  其同组新增对局永久排除。
- 其余全部 canonical 准入组进入 v3 `bc_train`。

## 阶段三：policy-only BC 重训门禁

- 沿用 #14/#15 两步模式：先在 v3 `bc_train` 内部按 HMAC group ID 划分
  内部诊断 holdout 选 fixed epoch（policy-only、NLL 选模、patience 5），
  再以该 fixed epoch 在全部 v3 `bc_train` 上双复跑训练（held-out 前
  权重精确一致），然后一次性读取 v3 恢复 held-out。
- held-out 门禁：masked NLL 严格低于同批 uniform-legal NLL，illegal
  probability mass 为 0，fresh value head 精确为零。
- **强度门禁（本票新增）**：通过 held-out 的 checkpoint 在新预注册
  Development 根域 `[31920,32047]`（128-root 双座位，此前未消费）对
  `one_step:v1` 评估一次，paired mean score 必须严格大于 D0 基线
  `0.17578125`。通过则该 checkpoint 获得下一张 PPO 票的初始化资格；
  未通过则记录 no-go，不追加训练或调参。
- Tune/Holdout/Validation/Test 及一切已消费根域保持未读；不运行 PPO。

## 边界

- 原始 replay、玩家身份、凭据仅存 ignored/private 本地文件。
- value 训练在本票内禁止（排除链已关闭该方向）；value head 保持全零。
- 抓取期间不修改转换器、训练代码或评测协议；若必须修 bug，v3 冻结前
  记录并重跑受影响 gate。

## v3 冻结前的引擎 bug 修复记录（2026-07-28）

- 桌 747860277 的 `no_compatible_world_at_decision_32` 归因：BGA 在
  moveInfluence 移入含面朝下法令的议事厅时翻开法令（Agora 语义，
  `decreeControlChanged` 通知佐证），随后 Decree 1 的蓝建筑金币奖励生效；
  引擎的 `ApplyMoveInfluence` 缺 `RevealDecreesForPlace` 调用，法令保持
  面朝下导致奖励不结算、金币校验剪光全部兼容世界。
- 修复 commit `6232c1f`：`ApplyMoveInfluence` 移入后翻开目标议事厅法令。
  旧测试 `OnlyPlaceInfluenceRevealsEveryDecreeInChamber` 断言与 BGA 语义
  相反，更名为 `PlaceAndMoveInfluenceRevealEveryDecreeInChamber` 并反转
  move 断言；`duel_bot_test` 预录 locator 中 `swap_building` 重定位为
  `{100083, 89}`（SplitMix64 复刻搜索验证其余 40 个仍有效）。
- 复跑验证：引擎测试 31/31 全绿；golden replay gate 通过且
  dataset/manifest 语义哈希与冻结存档逐位一致（golden 五局不含该场景）。
- 只读回收审计（v1 的 122 局 canonical 隔离逐桌重跑 `replay_worlds`）：
  57 局 `no_compatible_world_*` 中 **33 局完整准入**、7 局推进为
  `ambiguous_training_trajectory`、17 局仍不可重建；65 局原 ambiguous
  维持不变。v1/v2 冻结语料不动；回收在阶段二 v3 重转换时统一生效。

## v3 冻结前的引擎/转换器 bug 修复记录·第二批（2026-07-29）

- 桌 875074032 深挖（原 `no_compatible_world_at_decision_32`）发现两个
  同源缺陷并修复：
  1. commit `9206a58`（转换器）：`decreeReveal` 解析按 chamber 做字典键，
     `move_decree` 揭示（目的地 slot 2）会覆盖该 chamber slot 1 的正确
     记录且把身份归错议事厅；改为 move_decree 揭示归属 source chamber、
     slot 1 揭示 `setdefault` 防覆盖（提取 `_decree_setup_layout` 并单测）。
  2. commit `f2c62cc`（引擎）：`ApplyMoveDecree` 移动面朝下法令只改位置
     不翻开，BGA 会翻开（`decreeReveal` 通知佐证）；移动后翻开并记入
     可见历史。
- 排除的误诊：曾假设 Decree 5–8 不可忽略金币符号并改支付规则，golden
  gate 立即失败证明真实局允许忽略金币；该方向全部改动已回滚，未提交。
- 复跑验证：引擎测试 31/31 全绿；golden gate dataset/manifest 语义哈希
  与冻结存档逐位一致（golden 五局不含受影响场景）；转换器测试 8/8。
- 回收审计更新：admitted 33 → **34**，`no_compatible_world_*` 17 → 15
  （875074032 推进为 ambiguous，另一桌完整准入）；ambiguous 72 → 73，
  为当前最大隔离类。
- 已定位的下一修复（未实施）：`ambiguous_training_trajectory` 的主要
  成因是 `chooseDivinityFromDeck` 的神牌堆排列歧义，而 player-scope
  state 的 `_private.divinities` 完整披露了行动玩家所见神牌 id 与
  selection 位置（桌 784730481 六次选神全有记录）；照
  `_private_conspiracy_id` 先例把该披露注入兼容世界约束即可消歧。

## v3 冻结前的 bug 修复记录·第三批与歧义定性（2026-07-29）

- 张量级分类审计（122 局隔离逐桌对比兼容世界轨迹分歧维度）把
  ambiguous 拆成三类：
  1. **58 局 `choose_divinity_from_deck` 放回顺序歧义——数据固有缺失，
     隔离正确且不可回收**。深挖修正了前一批的推断：`_private.divinities`
     已被转换器解析；真正的歧义源是动作第二参 `divinityIdToTop`
     （选神后剩余牌放回牌堆顶的选择）。BGA 界面确有该两步交互
     （`client_chooseDivinityForTopOfDeck`），但 replay 通知流完全不
     披露该私有选择（`returnDivinities` 仅含 types），无后续揭示时
     不可恢复；"宁隔离不编造"判定正确。
  2. **12 局 Zeus 类暗牌弃置歧义——已修复全部回收**（commit
     `7199eed`）：Zeus 等效果把金字塔面朝下的牌直接弃入弃牌堆，其
     身份由 `discardBuilding` 效果通知顶层的
     buildingId/buildingRow/buildingColumn 披露，但 `_draft_constraints`
     只收集 `draftpool.cards`，丢失该证据导致金字塔暗牌排列分叉；
     修复为将该披露并入布局约束（附单测；桌 876086088 验证回收）。
  3. 剩余小类：3 局 `event_f9+placement_f1` 与 1 局无状态差异的
     轨迹分歧，待逐桌归因；`no_compatible_world` 亦降至 14 局。
- 复跑验证：转换器测试 9/9，golden gate dataset/manifest 语义哈希与
  冻结存档逐位一致。
- 回收总账：122 局 canonical 隔离中 admitted 0 → **46**（三批修复合计，
  +46 局真实高手对局 ≈ 现有 242 局训练集的 +19%）；剩余 58 局为数据
  固有缺失、18 局待继续归因。

## v3 冻结前的 bug 修复记录·第四五批与回收终账（2026-07-29）

- commit `9ecf317`（转换器）：`_progress_selection` 被 Enki 神位常驻的
  `enkiProgressTokenIds` 污染，Great Library / Obscurantism 场景
  （chance scope 26/27/30）改为优先读本决策的
  `_private.progressTokensFromBox`；另将 `_private.buildingsFromBox`
  （盒中建筑披露）并入金字塔补集约束、`discardBuilding` 效果通知的
  暗牌披露并入布局约束（Zeus 类）。
- commit `4ad5169`（转换器）：wonder 13 的"触发未准备阴谋"确认窗口在
  BGA 服务端的开启条件与其 UI 语义矛盾（桌 879205528 无 unprepared
  却开窗、桌 882588136 有 unprepared 却不开）；转换器双向容错——BGA
  多出的空 skip 决策允许世界原样通过，引擎多出的窗口自动 skip（均为
  零信息动作，不产生样本）。
- 每批修复后 golden gate dataset/manifest 语义哈希均与冻结存档逐位
  一致；转换器测试 11/11。
- 回收中账（第五批后）：admitted 0 → 57，其余 65 局初判为
  `divinityIdToTop` 数据固有缺失；`no_compatible_world` 清零。

## v3 冻结前的 bug 修复记录·第六批与回收终账（2026-07-29）

- 用户质疑第五批"65 局全部固有缺失"的定性：若后续再次触发神牌堆抽取
  或整堆查看，理论上可反推 toTop 选择。审计证实：65 局中 **9 局**在
  toTop 分叉后同一神系再次抽 2 张进 selection，分叉的两张同框展示
  （ORDER-REVEALING），顺序信息可用。
- 映射实证（admitted 局 747860277，5/5 对拍无一例外）：BGA
  `_private.divinities` 按 `location_arg` 升序的展示序，与引擎
  selection 区按 position 升序的序列是**确定的反序关系**（如 BGA
  [9,7] ↔ 引擎 [(1,7),(2,9)]）。
- commit `36cb93c`（转换器）：新增 `_divinity_selection_matches`
  纯函数并挂入 `_compatible_state`——当私有披露的神牌集合与世界的
  selection 区一致但反序映射不成立时剪掉该世界；toTop 分叉产生的
  两个世界在下次抽取时槽序相反，披露只与其一相容，歧义消除（附单测）。
- 复跑验证：转换器测试 12/12；golden gate dataset/manifest 语义哈希
  与冻结存档逐位一致。
- **回收终账（122 局 v1 canonical 隔离）**：admitted 0 → **66**
  （六批合计，+66 局 ≈ 现有 242 局训练集的 +27.3%）；剩余 **56 局全部
  为 `divinityIdToTop` 固有缺失**（分叉后该神系牌堆再未被观测，不可
  恢复）；`no_compatible_world` 保持清零。回收在阶段二 v3 重转换时
  统一生效。
- 其中 1 局（桌 881439281）曾报"无状态差异的轨迹分歧"，深挖归因为
  toTop 歧义的终局形态：整局最后一个动作（d127/128）是
  `chooseDivinityFromDeck`，剩余两神（8/9）的 toTop 选择无任何后续
  观测，两候选动作（2299/2300）均兼容且 128 个信息状态逐位一致，
  仅终局动作标签不唯一——分类脚本只对比状态张量故报无差异。
- 已识别的可选设计变更（未实施，另立票）：照 `choose_payment_symbol`
  先例把 toTop 子选择从监督目标与训练轨迹哈希中边缘化，可回收全部
  56 局（策略不学 toTop——本就无监督信号）；代价是改样本生成、重跑
  golden gate，且须保证有后续披露的局（第六批 9 局）仍用真值剪枝。

## 新鲜证据

- 抓取 2026-07-28 首日：3 账号消费 133 桌（captured 115），队列
  3,660 → 3,527；单账号日限额实测约 100 桌。
- （后续阶段推进时回填：每轮 cycle 的消费计数、v3 来源清单 SHA256、
  canonical 准入统计、held-out 冻结物、BC 双复跑与 held-out 指标、
  Development 对战结果与全部报告哈希。）
