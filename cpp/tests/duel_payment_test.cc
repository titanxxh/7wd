#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <source_location>
#include <string>
#include <vector>

#include "cpp/game/duel_rules.h"
#include "cpp/testing/duel_fixture_builder.h"
#include "open_spiel/spiel.h"

namespace duel = open_spiel::seven_wonders_duel;
namespace rules = open_spiel::seven_wonders_duel::rules;
namespace testing = open_spiel::seven_wonders_duel::testing;
using Resource = open_spiel::seven_wonders_duel::generated::Resource;

void Check(bool condition,
           std::source_location location = std::source_location::current()) {
  if (!condition) {
    std::fprintf(stderr, "check failed at line %u\n", location.line());
    std::abort();
  }
}

duel::MaterialRef Building(std::int16_t id) {
  return {duel::MaterialKind::kBuilding, id};
}

duel::MaterialRef Wonder(std::int16_t id) {
  return {duel::MaterialKind::kWonder, id};
}

duel::MaterialIndex Index(duel::MaterialRef material) {
  const auto index = duel::ToMaterialIndex(material);
  Check(index.has_value());
  return *index;
}

void PlaceBuilt(testing::DuelFixtureBuilder& builder, open_spiel::Player player,
                duel::MaterialRef material) {
  builder.SetPlacement(
      material,
      {duel::Zone::kPlayerArea, static_cast<std::int16_t>(Index(material)),
       static_cast<std::int8_t>(player), duel::kKnownToBoth,
       static_cast<duel::MaterialFlags>(duel::MaterialFlag::kConstructed)});
}

void PlaceOwnedMythology(testing::DuelFixtureBuilder& builder,
                         open_spiel::Player player, std::int16_t id) {
  builder.SetPlacement(
      {duel::MaterialKind::kMythology, id},
      {duel::Zone::kPlayerArea, id, static_cast<std::int8_t>(player),
       duel::kKnownToBoth,
       static_cast<duel::MaterialFlags>(duel::MaterialFlag::kFaceUp)});
}

void PlaceOwnedProgress(testing::DuelFixtureBuilder& builder,
                        open_spiel::Player player, std::int16_t id) {
  builder.SetPlacement(
      {duel::MaterialKind::kProgress, id},
      {duel::Zone::kPlayerArea, id, static_cast<std::int8_t>(player),
       duel::kKnownToBoth,
       static_cast<duel::MaterialFlags>(duel::MaterialFlag::kFaceUp)});
}

void PlaceControlledDecree(testing::DuelFixtureBuilder& builder,
                           open_spiel::Player player, std::int16_t id,
                           bool face_up = true) {
  builder.SetSenate(player, {1, 0, 0, 0, 0, 0}, 11)
      .SetSenate(1 - player, {0, 0, 0, 0, 0, 0}, 12)
      .SetPlacement({duel::MaterialKind::kDecree, id},
                    {duel::Zone::kBoard, 11, -1,
                     face_up ? duel::kKnownToBoth : duel::kKnownToNone,
                     face_up ? static_cast<duel::MaterialFlags>(
                                   duel::MaterialFlag::kFaceUp)
                             : duel::MaterialFlags{0}});
}

rules::PaymentPlan Quote(const testing::DuelFixtureBuilder& builder,
                         duel::MaterialRef target,
                         open_spiel::Player player = 0) {
  const auto state = builder.Build();
  const auto& data = testing::DuelFixtureBuilder::Data(*state);
  const auto plan = rules::MinimumPayment(data, player, Index(target));
  Check(rules::PaymentTable(data, player).Quote(Index(target)) ==
        rules::PaymentQuote{plan.coin_cost, plan.chain_free});
  return plan;
}

std::vector<rules::PaymentPlan> QuotePlans(
    const testing::DuelFixtureBuilder& builder, duel::MaterialRef target,
    open_spiel::Player player = 0) {
  const auto state = builder.Build();
  return rules::MinimumPaymentPlans(testing::DuelFixtureBuilder::Data(*state),
                                    player, Index(target));
}

void CheckSamePlan(const rules::PaymentPlan& left,
                   const rules::PaymentPlan& right) {
  Check(left.coin_cost == right.coin_cost);
  Check(left.trade_cost == right.trade_cost);
  Check(left.chain_free == right.chain_free);
  Check(left.choice_resources == right.choice_resources);
}

void PrintedCoinsArePartOfTheMinimumCost() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  testing::DuelFixtureBuilder builder(game);
  const auto plan = Quote(builder, Building(51));
  Check(plan.coin_cost == 8);
  Check(plan.trade_cost == 0);
  Check(!plan.chain_free);
  Check(plan.choice_resources.empty());
}

void ResourcePurchasesAreTrackedSeparatelyFromPrintedCoins() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  testing::DuelFixtureBuilder builder(game);
  PlaceBuilt(builder, 0, Building(1));
  PlaceBuilt(builder, 0, Building(7));
  const auto plan = Quote(builder, Building(44));
  Check(plan.coin_cost == 2);
  Check(plan.trade_cost == 2);
}

void ObservableTradeCostTiesRemainStableMinimumPlans() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  testing::DuelFixtureBuilder builder(game);
  PlaceControlledDecree(builder, 0, 5);
  PlaceBuilt(builder, 1, Building(3));
  PlaceOwnedProgress(builder, 1, 3);

  const auto plans = QuotePlans(builder, Building(39));
  Check(plans.size() == 2);
  Check(plans[0].coin_cost == 3);
  Check(plans[0].trade_cost == 3);
  Check(plans[1].coin_cost == 3);
  Check(plans[1].trade_cost == 0);
  CheckSamePlan(Quote(builder, Building(39)), plans.front());

  for (int repetition = 0; repetition < 16; ++repetition) {
    const auto repeated = QuotePlans(builder, Building(39));
    Check(repeated == plans);
  }
}

void ArchitectureDiscountsAtMostTwoFutureWonderResources() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  testing::DuelFixtureBuilder builder(game);
  PlaceOwnedProgress(builder, 0, 2);

  const auto wonder = Quote(builder, Wonder(1));
  Check(wonder.coin_cost == 4);
  Check(wonder.trade_cost == 4);
  const auto mixed = Quote(builder, Wonder(4));
  Check(mixed.coin_cost == 4);
  Check(mixed.trade_cost == 4);
  Check(Quote(builder, Building(51)).coin_cost == 8);

  testing::DuelFixtureBuilder expensive_stone(game);
  PlaceOwnedProgress(expensive_stone, 0, 2);
  PlaceBuilt(expensive_stone, 1, Building(25));
  const auto optimized = Quote(expensive_stone, Wonder(1));
  Check(optimized.coin_cost == 6);
  Check(optimized.trade_cost == 6);
}

void MasonryDiscountsAtMostTwoFutureBlueBuildingResources() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  testing::DuelFixtureBuilder builder(game);
  PlaceOwnedProgress(builder, 0, 5);

  const auto blue = Quote(builder, Building(45));
  Check(blue.coin_cost == 2);
  Check(blue.trade_cost == 2);
  Check(Quote(builder, Building(56)).coin_cost == 6);
}

void CorruptionMakesFutureSenatorsFree() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  testing::DuelFixtureBuilder builder(game);
  PlaceBuilt(builder, 0, Building(75));
  PlaceBuilt(builder, 0, Building(81));
  PlaceBuilt(builder, 0, Building(86));
  PlaceOwnedProgress(builder, 0, 11);

  const auto plan = Quote(builder, Building(74));
  Check(plan.coin_cost == 0);
  Check(plan.trade_cost == 0);
  Check(!plan.chain_free);
  Check(Quote(builder, Building(81)).coin_cost == 0);
}

void EngineeringOverridesOnlyPaidLinkedConstructionsAboveOne() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  {
    testing::DuelFixtureBuilder builder(game);
    PlaceOwnedProgress(builder, 0, 15);
    const auto positive = Quote(builder, Building(29));
    Check(positive.coin_cost == 1);
    Check(positive.trade_cost == 0);
    Check(!positive.chain_free);
    const auto mythology = Quote(builder, Building(87));
    Check(mythology.coin_cost == 1);
    Check(mythology.trade_cost == 0);
    Check(!mythology.chain_free);
    Check(Quote(builder, Building(48)).coin_cost == 10);
  }
  {
    testing::DuelFixtureBuilder builder(game);
    PlaceOwnedProgress(builder, 0, 15);
    PlaceBuilt(builder, 0, Building(9));
    const auto chain = Quote(builder, Building(29));
    Check(chain.coin_cost == 0);
    Check(chain.trade_cost == 0);
    Check(chain.chain_free);
  }
  {
    testing::DuelFixtureBuilder builder(game);
    PlaceOwnedProgress(builder, 0, 15);
    PlaceOwnedMythology(builder, 0, 1);
    const auto chain = Quote(builder, Building(87));
    Check(chain.coin_cost == 0);
    Check(chain.trade_cost == 0);
    Check(chain.chain_free);
  }
  {
    testing::DuelFixtureBuilder builder(game);
    PlaceOwnedProgress(builder, 0, 15);
    PlaceBuilt(builder, 0, Building(1));
    PlaceBuilt(builder, 0, Building(19));
    const auto one_coin = Quote(builder, Building(29));
    Check(one_coin.coin_cost == 1);
    Check(one_coin.trade_cost == 1);
    Check(!one_coin.chain_free);
  }
  {
    testing::DuelFixtureBuilder builder(game);
    PlaceOwnedProgress(builder, 0, 15);
    PlaceBuilt(builder, 0, Wonder(3));
    PlaceBuilt(builder, 0, Wonder(7));
    PlaceBuilt(builder, 0, Building(40));
    const auto free_without_chain = Quote(builder, Building(29));
    Check(free_without_chain.coin_cost == 0);
    Check(free_without_chain.trade_cost == 0);
    Check(!free_without_chain.chain_free);
  }
}

void OwnBrownAndGreyProductionIsConsumedBeforeTrading() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  testing::DuelFixtureBuilder builder(game);
  PlaceBuilt(builder, 0, Building(1));
  PlaceBuilt(builder, 0, Building(7));
  const auto plan = Quote(builder, Building(44));
  Check(plan.coin_cost == 2);
  Check(!plan.chain_free);
  Check(plan.choice_resources.empty());
}

void OpponentBrownAndGreyProductionSetsEveryUnitPrice() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  testing::DuelFixtureBuilder builder(game);
  PlaceBuilt(builder, 1, Building(25));
  const auto plan = Quote(builder, Building(31));
  Check(plan.coin_cost == 8);
  Check(!plan.chain_free);
}

void OwnFixedPriceBeatsTheOpponentMarketPrice() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  testing::DuelFixtureBuilder builder(game);
  PlaceBuilt(builder, 0, Building(18));
  PlaceBuilt(builder, 1, Building(25));
  const auto plan = Quote(builder, Building(31));
  Check(plan.coin_cost == 2);
  Check(!plan.chain_free);
}

void ChoiceSourcesUseTheGlobalMinimumAndCanonicalTieBreak() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  testing::DuelFixtureBuilder forward(game);
  PlaceBuilt(forward, 0, Wonder(3));
  PlaceBuilt(forward, 0, Wonder(7));
  PlaceBuilt(forward, 0, Building(40));
  const auto expected =
      std::vector<Resource>{Resource::kClay, Resource::kCount, Resource::kWood};
  const auto first = Quote(forward, Building(29));
  Check(first.coin_cost == 0);
  Check(!first.chain_free);
  Check(first.choice_resources == expected);

  testing::DuelFixtureBuilder reverse(game);
  PlaceBuilt(reverse, 0, Building(40));
  PlaceBuilt(reverse, 0, Wonder(7));
  PlaceBuilt(reverse, 0, Wonder(3));
  const auto reversed = Quote(reverse, Building(29));
  CheckSamePlan(first, reversed);
  for (int repetition = 0; repetition < 16; ++repetition) {
    CheckSamePlan(first, Quote(forward, Building(29)));
  }
}

void PositiveBuildingChainMakesConstructionFree() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  testing::DuelFixtureBuilder unlinked(game);
  const auto paid = Quote(unlinked, Building(29));
  Check(paid.coin_cost == 4);
  Check(!paid.chain_free);

  testing::DuelFixtureBuilder linked(game);
  PlaceBuilt(linked, 0, Building(9));
  const auto free = Quote(linked, Building(29));
  Check(free.coin_cost == 0);
  Check(free.chain_free);
  Check(free.choice_resources.empty());
}

void SenatorPriceCountsOnlyThePlayersBuiltSenators() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  testing::DuelFixtureBuilder none(game);
  Check(Quote(none, Building(74)).coin_cost == 0);

  testing::DuelFixtureBuilder builder(game);
  PlaceBuilt(builder, 0, Building(75));
  PlaceBuilt(builder, 0, Building(81));
  PlaceBuilt(builder, 0, Building(86));
  PlaceBuilt(builder, 1, Building(76));
  const auto plan = Quote(builder, Building(74));
  Check(plan.coin_cost == 3);
  Check(!plan.chain_free);
}

void DecreesFiveThroughEightIgnoreOneAllowedPrintedSymbol() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  {
    testing::DuelFixtureBuilder builder(game);
    PlaceControlledDecree(builder, 0, 5);
    Check(Quote(builder, Building(39)).coin_cost == 2);
    Check(Quote(builder, Building(60)).coin_cost == 4);
    Check(QuotePlans(builder, Building(56)).size() == 1);
    Check(Quote(builder, Building(51)).coin_cost == 8);
  }
  {
    testing::DuelFixtureBuilder builder(game);
    PlaceControlledDecree(builder, 0, 6);
    Check(Quote(builder, Building(51)).coin_cost == 0);
    Check(Quote(builder, Building(48)).coin_cost == 8);
    Check(Quote(builder, Building(39)).coin_cost == 5);
  }
  {
    testing::DuelFixtureBuilder builder(game);
    PlaceControlledDecree(builder, 0, 7);
    Check(Quote(builder, Building(15)).coin_cost == 0);
    Check(Quote(builder, Building(54)).coin_cost == 6);
    Check(Quote(builder, Building(51)).coin_cost == 8);
  }
  {
    testing::DuelFixtureBuilder builder(game);
    PlaceControlledDecree(builder, 0, 8);
    Check(Quote(builder, Wonder(1)).coin_cost == 6);
    Check(Quote(builder, Building(51)).coin_cost == 8);
  }
}

void DecreePaymentEffectsRequireFaceUpStrictControl() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  struct Boundary {
    std::int16_t decree;
    duel::MaterialRef target;
    int full_cost;
  };
  const std::vector<Boundary> boundaries{
      {5, Building(39), 5}, {6, Building(51), 8},  {7, Building(15), 2},
      {8, Wonder(1), 8},    {10, Building(31), 4}, {11, Building(57), 4}};
  for (const Boundary& boundary : boundaries) {
    testing::DuelFixtureBuilder builder(game);
    PlaceControlledDecree(builder, 0, boundary.decree, false);
    Check(Quote(builder, boundary.target).coin_cost == boundary.full_cost);

    testing::DuelFixtureBuilder tied(game);
    PlaceControlledDecree(tied, 0, boundary.decree);
    tied.SetSenate(0, {1, 0, 0, 0, 0, 0}, 11)
        .SetSenate(1, {1, 0, 0, 0, 0, 0}, 11);
    Check(Quote(tied, boundary.target).coin_cost == boundary.full_cost);

    testing::DuelFixtureBuilder opponent(game);
    PlaceControlledDecree(opponent, 1, boundary.decree);
    Check(Quote(opponent, boundary.target).coin_cost == boundary.full_cost);
  }
}

void DecreesTenAndElevenDiscountOnlyMatchingBankPurchasesToOne() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  {
    testing::DuelFixtureBuilder builder(game);
    PlaceControlledDecree(builder, 0, 10);
    Check(Quote(builder, Building(56)).coin_cost == 3);
    Check(Quote(builder, Building(40)).coin_cost == 6);
    Check(Quote(builder, Building(31)).coin_cost == 2);
  }
  {
    testing::DuelFixtureBuilder builder(game);
    PlaceBuilt(builder, 1, Building(25));
    PlaceControlledDecree(builder, 0, 10);
    Check(Quote(builder, Building(31)).coin_cost == 6);
  }
  {
    testing::DuelFixtureBuilder builder(game);
    PlaceBuilt(builder, 0, Building(18));
    PlaceControlledDecree(builder, 0, 10);
    Check(Quote(builder, Building(31)).coin_cost == 2);
  }
  {
    testing::DuelFixtureBuilder builder(game);
    PlaceControlledDecree(builder, 0, 11);
    Check(Quote(builder, Building(40)).coin_cost == 4);
    Check(Quote(builder, Building(56)).coin_cost == 6);
    Check(Quote(builder, Building(57)).coin_cost == 2);
  }
  {
    testing::DuelFixtureBuilder builder(game);
    PlaceBuilt(builder, 1, Building(8));
    PlaceControlledDecree(builder, 0, 11);
    Check(Quote(builder, Building(57)).coin_cost == 4);
    Check(Quote(builder, Building(31)).coin_cost == 4);
  }
}

void DecreeFifteenUsesOpponentBuildingAndMythologyChains() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  {
    testing::DuelFixtureBuilder builder(game);
    PlaceBuilt(builder, 1, Building(9));
    PlaceControlledDecree(builder, 0, 15);
    const auto plan = Quote(builder, Building(29));
    Check(plan.coin_cost == 0);
    Check(plan.chain_free);
  }
  {
    testing::DuelFixtureBuilder builder(game);
    PlaceOwnedMythology(builder, 1, 1);
    PlaceControlledDecree(builder, 0, 15);
    const auto plan = Quote(builder, Building(87));
    Check(plan.coin_cost == 0);
    Check(plan.chain_free);
  }
  {
    testing::DuelFixtureBuilder builder(game);
    PlaceBuilt(builder, 1, Building(9));
    const auto plan = Quote(builder, Building(29));
    Check(plan.coin_cost == 4);
    Check(!plan.chain_free);
  }
  {
    testing::DuelFixtureBuilder builder(game);
    builder.SetPlacement(
        Building(9),
        {duel::Zone::kPlayerArea, 9, 1, duel::kKnownToBoth,
         static_cast<duel::MaterialFlags>(duel::MaterialFlag::kFaceUp)});
    PlaceControlledDecree(builder, 0, 15);
    const auto plan = Quote(builder, Building(29));
    Check(plan.coin_cost == 4);
    Check(!plan.chain_free);
  }
  for (int control : {0, 1, 2}) {
    testing::DuelFixtureBuilder builder(game);
    PlaceBuilt(builder, 1, Building(9));
    PlaceControlledDecree(builder, control == 2 ? 1 : 0, 15, control != 0);
    if (control == 1) {
      builder.SetSenate(0, {1, 0, 0, 0, 0, 0}, 11)
          .SetSenate(1, {1, 0, 0, 0, 0, 0}, 11);
    }
    const auto plan = Quote(builder, Building(29));
    Check(plan.coin_cost == 4);
    Check(!plan.chain_free);
  }
}

void AffordabilityBoundaryIsExact() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  testing::DuelFixtureBuilder exact_builder(game);
  exact_builder.SetCoins(0, 8);
  const auto exact_state = exact_builder.Build();
  const auto exact = rules::MinimumPayment(
      testing::DuelFixtureBuilder::Data(*exact_state), 0, Index(Building(51)));
  Check(testing::DuelFixtureBuilder::Data(*exact_state).players[0].coins >=
        exact.coin_cost);

  testing::DuelFixtureBuilder short_builder(game);
  short_builder.SetCoins(0, 7);
  const auto short_state = short_builder.Build();
  const auto one_short = rules::MinimumPayment(
      testing::DuelFixtureBuilder::Data(*short_state), 0, Index(Building(51)));
  CheckSamePlan(exact, one_short);
  Check(testing::DuelFixtureBuilder::Data(*short_state).players[0].coins <
        one_short.coin_cost);
}

struct ExpectedSpielError {};

void ThrowSpielError(const std::string&) { throw ExpectedSpielError{}; }

void ExpectSpielError(const std::function<void()>& operation) {
  try {
    operation();
  } catch (const ExpectedSpielError&) {
    return;
  }
  Check(false);
}

void InvalidPlayersAreRejectedByEveryRuleHelper() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  const auto state = testing::DuelFixtureBuilder(game).Build();
  const auto& data = testing::DuelFixtureBuilder::Data(*state);
  open_spiel::SetErrorHandler(ThrowSpielError);
  ExpectSpielError([&] {
    rules::BuiltBuildingCount(data, -1, duel::generated::BuildingType::kBlue);
  });
  ExpectSpielError([&] { rules::DistinctScientificSymbols(data, -1); });
  ExpectSpielError([&] { rules::ControlsAllSenateChambers(data, -1); });
  ExpectSpielError([&] { rules::CivilianScore(data, -1); });
  ExpectSpielError([&] { rules::BlueVictoryPoints(data, -1); });
  open_spiel::SetErrorHandler([](const std::string&) { std::abort(); });
}

int main() {
  PrintedCoinsArePartOfTheMinimumCost();
  ResourcePurchasesAreTrackedSeparatelyFromPrintedCoins();
  ObservableTradeCostTiesRemainStableMinimumPlans();
  ArchitectureDiscountsAtMostTwoFutureWonderResources();
  MasonryDiscountsAtMostTwoFutureBlueBuildingResources();
  CorruptionMakesFutureSenatorsFree();
  EngineeringOverridesOnlyPaidLinkedConstructionsAboveOne();
  OwnBrownAndGreyProductionIsConsumedBeforeTrading();
  OpponentBrownAndGreyProductionSetsEveryUnitPrice();
  OwnFixedPriceBeatsTheOpponentMarketPrice();
  ChoiceSourcesUseTheGlobalMinimumAndCanonicalTieBreak();
  PositiveBuildingChainMakesConstructionFree();
  SenatorPriceCountsOnlyThePlayersBuiltSenators();
  DecreesFiveThroughEightIgnoreOneAllowedPrintedSymbol();
  DecreePaymentEffectsRequireFaceUpStrictControl();
  DecreesTenAndElevenDiscountOnlyMatchingBankPurchasesToOne();
  DecreeFifteenUsesOpponentBuildingAndMythologyChains();
  AffordabilityBoundaryIsExact();
  InvalidPlayersAreRejectedByEveryRuleHelper();
  return 0;
}
