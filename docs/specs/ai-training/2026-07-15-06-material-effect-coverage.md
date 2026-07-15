# C++ 材料效果覆盖账本

## 判定方式

材料覆盖必须同时满足三层门禁：

1. `seven_wonders_duel_generated_test` 锁定 PHP 导出的 183 个材料 ID、字段顺序与 schema hash；
2. 各规则域测试锁定费用、生产、固定价格、选择资源、金币、分数、科学、军事和状态栈等共享 handler；
3. 特殊材料必须由命名定向 fixture 触发，不能只靠完整对局经过或 placement 断言。

Task 19 的所有 fixture 都使用固定材料位置，不调用 PRNG。`duel_buildings_progress_test` 还逐一执行 91 张 Building 与 15 个 Progress Token；任一 ID 无法形成合法动作、无法结算或未进入玩家区域都会失败。

## Building：91/91

| ID | 数量 | 规则路径 | 定向门禁 |
| --- | ---: | --- | --- |
| 1–55、61–66 | 61 | 生成字段驱动的费用、生产、固定价、选择资源、即时金币、VP、科学、军事和连锁 | `duel_payment_test` 的共享支付边界、`duel_base_game_test` 的科学/军事/计分流程、`EveryBuildingAndProgressTokenHasAnExecutableDirectFixture` 的逐 ID 建造 |
| 56–60 | 5 | 按已建奇迹或指定颜色建筑数量获得金币 | `DynamicBuildingCoinsUseTheConstructionSnapshot` |
| 67–73 | 7 | Guild 即时金币与终局动态 VP | `GuildCoinsUseTheLargerSingleCityCount`、`DynamicEndGameEffectsAreScoredExactlyOnce` |
| 74–86 | 13 | Politician、Conspirator、Senator 递增费用与 Corruption 免费 | `duel_agora_flow_test`、`duel_payment_test`、`OrganizedCrimeHandlesEveryDeckBoundaryWithoutLeakingCards` |
| 87–91 | 5 | Mythology chain、Engineering 与 Grand Temple 5/12/21 VP | `duel_payment_test`、`TheologyAndUrbanismAffectOnlyFutureMatchingConstruction`、`DynamicEndGameEffectsAreScoredExactlyOnce` |

Guild 67–73 在默认 Pantheon + Agora 牌堆中为 `variant_excluded`，不是 `effect_skipped`：默认完整轨迹不会抽到它们，但上述定向 fixture 必须持续验证其规则效果。

## Progress Token：15/15

| ID | 效果 | 定向门禁 |
| --- | --- | --- |
| P1 Agriculture | 立即 6 金币、4 VP | `ImmediateProgressScalarsAreAppliedExactlyOnce` |
| P2 Architecture | 未来奇迹少付最多两个资源 | `ArchitectureDiscountsAtMostTwoFutureWonderResources` |
| P3 Economy | 只获得对手实际贸易金币 | `EconomyReceivesOnlyActualBankTradeCoins`、`EconomyPreservesPlayerDistinguishableDecreePaymentChoices` |
| P4 Law | 科学符号 | `ImmediateProgressScalarsAreAppliedExactlyOnce` |
| P5 Masonry | 未来蓝色建筑少付最多两个资源 | `MasonryDiscountsAtMostTwoFutureBlueBuildingResources` |
| P6 Mathematics | 每个己方 Progress Token 3 VP | `DynamicEndGameEffectsAreScoredExactlyOnce` |
| P7 Philosophy | 7 VP | `ImmediateProgressScalarsAreAppliedExactlyOnce` |
| P8 Strategy | 未来红色建筑额外 1 Shield | `StrategyAndPoliorceticsApplyPerFutureRedShield`、`MarsMovesTwoStepsWithPoliorceticsButWithoutStrategyEnhancement` |
| P9 Theology | 未来奇迹获得一次额外回合 | `TheologyAndUrbanismAffectOnlyFutureMatchingConstruction` |
| P10 Urbanism | 立即 6 金币，真实免费链再得 4 | `ImmediateProgressScalarsAreAppliedExactlyOnce`、`TheologyAndUrbanismAffectOnlyFutureMatchingConstruction` |
| P11 Corruption | 两类 Senator 均免费 | `CorruptionMakesFutureSenatorsFree` |
| P12 Organized Crime | 保留抽到的全部 Conspiracy | `OrganizedCrimeHandlesEveryDeckBoundaryWithoutLeakingCards` |
| P13 Mysticism | 每个仍持有的 Mythology/Offering 2 VP | `DynamicEndGameEffectsAreScoredExactlyOnce` |
| P14 Poliorcetics | 每实际前进一格令对手失去 1 金币 | `StrategyAndPoliorceticsApplyPerFutureRedShield`、Mars/Coup/Decree 9 跨域测试 |
| P15 Engineering | 未满足链且正常费用大于 1 时改付 1 金币 | `EngineeringOverridesOnlyPaidLinkedConstructionsAboveOne`、`TheologyAndUrbanismAffectOnlyFutureMatchingConstruction` |

## 完整材料状态

| 类别 | 覆盖 | 主要测试目标 |
| --- | ---: | --- |
| Wonder | 16/16 | `duel_wonders_01_08_test`、`duel_wonders_09_12_test`、`duel_wonders_13_16_test` |
| Building | 91/91 | `duel_buildings_progress_test`、`duel_base_game_test`、`duel_agora_flow_test` |
| Progress Token | 15/15 | `duel_buildings_progress_test`、`duel_payment_test` |
| Divinity | 16/16 | `duel_divinities_01_08_test`、`duel_divinities_09_16_test` |
| Conspiracy | 16/16 | `duel_conspiracies_01_08_test`、`duel_conspiracies_09_16_test` |
| Decree | 16/16 | `duel_decrees_test`、`duel_agora_flow_test` |
| Mythology Token | 10/10 | Pantheon setup、payment 与 Mysticism 定向测试 |
| Offering Token | 3/3 | Pantheon activation、payment 与 Mysticism 定向测试 |
| 合计 | 183/183 | `seven_wonders_duel_generated_test` 固定总量与 ID 守恒 |

状态标签为：`effect_reachable=183`、`variant_excluded=7`、`effect_skipped=0`、`unknown=0`。`variant_excluded` 的 7 张 Guild 已由定向 fixture 覆盖，因此仍计入 `effect_reachable`。

完整固定 seed 对局、五类胜利与单局全部扩展机制属于后续完整轨迹和 PHP/C++ 差分门禁；本账本只证明材料 handler 与定向规则 fixture 已就位，不能替代这些终局验收。
