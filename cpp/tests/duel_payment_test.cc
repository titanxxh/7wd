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

rules::PaymentPlan Quote(const testing::DuelFixtureBuilder& builder,
                         duel::MaterialRef target,
                         open_spiel::Player player = 0) {
  const auto state = builder.Build();
  return rules::MinimumPayment(testing::DuelFixtureBuilder::Data(*state),
                               player, Index(target));
}

void CheckSamePlan(const rules::PaymentPlan& left,
                   const rules::PaymentPlan& right) {
  Check(left.coin_cost == right.coin_cost);
  Check(left.chain_free == right.chain_free);
  Check(left.choice_resources == right.choice_resources);
}

void PrintedCoinsArePartOfTheMinimumCost() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  testing::DuelFixtureBuilder builder(game);
  const auto plan = Quote(builder, Building(51));
  Check(plan.coin_cost == 8);
  Check(!plan.chain_free);
  Check(plan.choice_resources.empty());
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
  OwnBrownAndGreyProductionIsConsumedBeforeTrading();
  OpponentBrownAndGreyProductionSetsEveryUnitPrice();
  OwnFixedPriceBeatsTheOpponentMarketPrice();
  ChoiceSourcesUseTheGlobalMinimumAndCanonicalTieBreak();
  PositiveBuildingChainMakesConstructionFree();
  SenatorPriceCountsOnlyThePlayersBuiltSenators();
  AffordabilityBoundaryIsExact();
  InvalidPlayersAreRejectedByEveryRuleHelper();
  return 0;
}
