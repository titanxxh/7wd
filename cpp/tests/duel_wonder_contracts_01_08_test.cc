#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <memory>
#include <source_location>
#include <vector>

#include "cpp/game/duel_rules.h"
#include "cpp/testing/duel_fixture_builder.h"
#include "open_spiel/spiel.h"

namespace duel = open_spiel::seven_wonders_duel;
namespace generated = open_spiel::seven_wonders_duel::generated;
namespace rules = open_spiel::seven_wonders_duel::rules;
namespace testing = open_spiel::seven_wonders_duel::testing;

void Check(bool condition,
           std::source_location location = std::source_location::current()) {
  if (!condition) {
    std::fprintf(stderr, "check failed at line %u\n", location.line());
    std::abort();
  }
}

duel::MaterialFlags Flags(std::initializer_list<duel::MaterialFlag> flags) {
  duel::MaterialFlags value = 0;
  for (duel::MaterialFlag flag : flags) {
    value |= static_cast<duel::MaterialFlags>(flag);
  }
  return value;
}

duel::MaterialIndex Material(duel::MaterialKind kind, int id) {
  const auto material =
      duel::ToMaterialIndex({kind, static_cast<std::int16_t>(id)});
  Check(material.has_value());
  return *material;
}

const duel::MaterialPlacement& Placement(const duel::DuelState& state,
                                         duel::MaterialKind kind, int id) {
  return testing::DuelFixtureBuilder::Data(state).materials[Material(kind, id)];
}

open_spiel::Action Action(generated::ActionKind kind,
                          std::initializer_list<std::int16_t> arguments = {}) {
  generated::CanonicalAction canonical{
      kind,
      {{generated::kUnusedArgument, generated::kUnusedArgument,
        generated::kUnusedArgument, generated::kUnusedArgument}},
      static_cast<std::uint8_t>(arguments.size())};
  std::copy(arguments.begin(), arguments.end(), canonical.arguments.begin());
  const auto action = generated::EncodeAction(canonical);
  Check(action.has_value());
  return *action;
}

duel::MaterialPlacement Owned(int position, open_spiel::Player player,
                              bool constructed) {
  return {duel::Zone::kPlayerArea, static_cast<std::int16_t>(position),
          static_cast<std::int8_t>(player), duel::kKnownToBoth,
          constructed ? Flags({duel::MaterialFlag::kFaceUp,
                               duel::MaterialFlag::kConstructed})
                      : Flags({duel::MaterialFlag::kFaceUp})};
}

duel::GlobalTracks Tracks(int conflict = 0,
                          std::array<duel::MilitaryTokenState, 4> tokens = {}) {
  duel::GlobalTracks tracks;
  tracks.age = 2;
  tracks.game_start_player = 0;
  tracks.age_start_player = 0;
  tracks.conflict_position = static_cast<std::int8_t>(conflict);
  tracks.military_tokens = tokens;
  return tracks;
}

testing::DuelFixtureBuilder TurnBuilder(
    const std::shared_ptr<const open_spiel::Game>& game, int conflict = 0) {
  testing::DuelFixtureBuilder builder(game);
  builder.SetCurrent({duel::NodeKind::kPlayerTurn, 0})
      .SetTracks(Tracks(conflict))
      .SetTerminal({duel::TerminalReason::kNone, open_spiel::kInvalidPlayer})
      .SetCoins(0, 100)
      .SetCoins(1, 100)
      .SetPlacement({duel::MaterialKind::kBuilding, 3},
                    {duel::Zone::kDraftPool, 2505, -1, duel::kKnownToBoth,
                     Flags({duel::MaterialFlag::kFaceUp})})
      .SetPlacement({duel::MaterialKind::kBuilding, 4},
                    {duel::Zone::kDraftPool, 2507, -1, duel::kKnownToBoth,
                     Flags({duel::MaterialFlag::kFaceUp})});
  return builder;
}

void PlaceWonder(testing::DuelFixtureBuilder& builder, int id,
                 open_spiel::Player player, bool constructed) {
  builder.SetPlacement(
      {duel::MaterialKind::kWonder, static_cast<std::int16_t>(id)},
      Owned(id, player, constructed));
}

void PlaceFoundation(testing::DuelFixtureBuilder& builder, int building_id,
                     int wonder_id, open_spiel::Player player) {
  builder.SetPlacement(
      {duel::MaterialKind::kBuilding,
       static_cast<std::int16_t>(building_id)},
      {duel::Zone::kWonderFoundation,
       static_cast<std::int16_t>(wonder_id),
       static_cast<std::int8_t>(player), duel::kKnownToBoth,
       Flags({duel::MaterialFlag::kFaceUp})});
}

void PlaceAnubis(testing::DuelFixtureBuilder& builder) {
  builder.SetPlacement(
      {duel::MaterialKind::kDivinity, 10},
      {duel::Zone::kPantheon, 6, -1, duel::kKnownToBoth,
       Flags({duel::MaterialFlag::kFaceUp})});
}

void PlaceDiscard(testing::DuelFixtureBuilder& builder, int building_id) {
  builder.SetPlacement(
      {duel::MaterialKind::kBuilding,
       static_cast<std::int16_t>(building_id)},
      {duel::Zone::kDiscard, static_cast<std::int16_t>(building_id), -1,
       duel::kKnownToBoth, Flags({duel::MaterialFlag::kFaceUp})});
}

std::unique_ptr<duel::DuelState> ConstructedWonderForAnubis(
    const std::shared_ptr<const open_spiel::Game>& game, int wonder_id,
    int foundation_id, int coins = 100, int conflict = 0) {
  auto builder = TurnBuilder(game, conflict);
  builder.SetCoins(1, coins);
  PlaceAnubis(builder);
  PlaceWonder(builder, wonder_id, 1, true);
  PlaceFoundation(builder, foundation_id, wonder_id, 1);
  auto state = builder.BuildWithChanceLedger();
  state->ApplyAction(Action(generated::ActionKind::kActivateDivinity, {10}));
  state->ApplyAction(
      Action(generated::ActionKind::kDeconstructWonder,
             {static_cast<std::int16_t>(wonder_id)}));
  return state;
}

void W01RemovalSubtractsAndRebuildRestoresNinePoints() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = TurnBuilder(game);
  PlaceAnubis(builder);
  PlaceWonder(builder, 1, 1, true);
  PlaceFoundation(builder, 21, 1, 1);
  auto state = builder.BuildWithChanceLedger();
  const auto score_without_coins = [&] {
    const auto& data = testing::DuelFixtureBuilder::Data(*state);
    return rules::CivilianScore(data, 1) - data.players[1].coins / 3;
  };
  const int built_score = score_without_coins();
  state->ApplyAction(Action(generated::ActionKind::kActivateDivinity, {10}));
  state->ApplyAction(Action(generated::ActionKind::kDeconstructWonder, {1}));
  Check(score_without_coins() == built_score - 9);
  state->ApplyAction(Action(generated::ActionKind::kConstructWonder, {3, 1}));
  Check(score_without_coins() == built_score);
  Check(Placement(*state, duel::MaterialKind::kBuilding, 3).zone ==
        duel::Zone::kWonderFoundation);
}

void W02ColossusPausesForAgoraMilitaryTokenBeforeResuming() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  const std::array<duel::MilitaryTokenState, 4> tokens{
      duel::MilitaryTokenState::kDiscarded,
      duel::MilitaryTokenState::kDiscarded,
      duel::MilitaryTokenState::kAvailable,
      duel::MilitaryTokenState::kDiscarded};
  auto builder = TurnBuilder(game, 2);
  builder.SetTracks(Tracks(2, tokens));
  PlaceWonder(builder, 2, 0, false);
  auto state = builder.BuildWithChanceLedger();
  state->ApplyAction(Action(generated::ActionKind::kConstructWonder, {3, 2}));
  const auto& paused = testing::DuelFixtureBuilder::Data(*state);
  Check(paused.tracks.conflict_position == 3);
  Check(paused.tracks.military_tokens[2] ==
        duel::MilitaryTokenState::kApplied);
  Check(paused.current.kind == duel::NodeKind::kPlaceInfluenceForced);
  state->ApplyAction(Action(generated::ActionKind::kPlaceInfluence, {6}));
  const auto& resolved = testing::DuelFixtureBuilder::Data(*state);
  Check(resolved.tracks.conflict_position == 4);
  Check(resolved.current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
}

void W02RemovalDoesNotReverseResolvedMilitaryMovement() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto state = ConstructedWonderForAnubis(game, 2, 21, 100, -2);
  Check(testing::DuelFixtureBuilder::Data(*state).tracks.conflict_position ==
        -2);
}

void W03RemovalDisablesAndRebuildRestoresRawChoice() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = TurnBuilder(game);
  PlaceAnubis(builder);
  PlaceWonder(builder, 3, 1, true);
  PlaceFoundation(builder, 21, 3, 1);
  auto state = builder.BuildWithChanceLedger();
  auto quote = [&] {
    return rules::MinimumPayment(testing::DuelFixtureBuilder::Data(*state), 1,
                                 Material(duel::MaterialKind::kBuilding, 31));
  };
  Check(quote().coin_cost == 2);
  state->ApplyAction(Action(generated::ActionKind::kActivateDivinity, {10}));
  state->ApplyAction(Action(generated::ActionKind::kDeconstructWonder, {3}));
  Check(quote().coin_cost == 4);
  state->ApplyAction(Action(generated::ActionKind::kConstructWonder, {3, 3}));
  Check(quote().coin_cost == 2);
}

void W04RemovalKeepsCoinsAndRebuildGrantsTwelveAgain() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto state = ConstructedWonderForAnubis(game, 4, 21, 112);
  Check(testing::DuelFixtureBuilder::Data(*state).players[1].coins == 112);
  state->ApplyAction(Action(generated::ActionKind::kConstructWonder, {3, 4}));
  Check(testing::DuelFixtureBuilder::Data(*state).players[1].coins == 116);
}

void W05FreeDiscardedBuildingsResolveEveryNestedFamily() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  const auto build = [&](int building_id, int conflict = 0,
                         int paired_science_id = 0) {
    auto builder = TurnBuilder(game, conflict);
    PlaceWonder(builder, 5, 0, false);
    PlaceDiscard(builder, building_id);
    if (paired_science_id != 0) {
      builder.SetPlacement(
          {duel::MaterialKind::kBuilding,
           static_cast<std::int16_t>(paired_science_id)},
          Owned(paired_science_id, 0, true));
      builder.SetPlacement(
          {duel::MaterialKind::kProgress, 1},
          {duel::Zone::kBoard, 1, -1, duel::kKnownToBoth,
           Flags({duel::MaterialFlag::kFaceUp})});
    }
    auto state = builder.BuildWithChanceLedger();
    state->ApplyAction(Action(generated::ActionKind::kConstructWonder, {3, 5}));
    const int coins = testing::DuelFixtureBuilder::Data(*state).players[0].coins;
    state->ApplyAction(
        Action(generated::ActionKind::kChooseDiscardedBuilding,
               {static_cast<std::int16_t>(building_id)}));
    Check(testing::DuelFixtureBuilder::Data(*state).players[0].coins == coins);
    return state;
  };

  auto resource = build(1);
  Check(Placement(*resource, duel::MaterialKind::kBuilding, 1).zone ==
        duel::Zone::kPlayerArea);
  auto military = build(9, 8);
  Check(military->IsTerminal());
  Check(testing::DuelFixtureBuilder::Data(*military).terminal.reason ==
        duel::TerminalReason::kMilitary);
  auto science = build(37, 0, 13);
  Check(testing::DuelFixtureBuilder::Data(*science).current.kind ==
        duel::NodeKind::kChooseProgressToken);
  auto politician = build(74);
  Check(testing::DuelFixtureBuilder::Data(*politician).current.kind ==
        duel::NodeKind::kSenateActionsLeft);
  auto conspirator = build(81);
  Check(testing::DuelFixtureBuilder::Data(*conspirator).current.kind ==
        duel::NodeKind::kChooseConspiratorAction);
}

void W07RemovalDisablesManufacturedChoiceUntilRebuild() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = TurnBuilder(game);
  PlaceAnubis(builder);
  PlaceWonder(builder, 7, 1, true);
  PlaceFoundation(builder, 21, 7, 1);
  auto state = builder.BuildWithChanceLedger();
  auto quote = [&] {
    return rules::MinimumPayment(testing::DuelFixtureBuilder::Data(*state), 1,
                                 Material(duel::MaterialKind::kBuilding, 16));
  };
  Check(quote().coin_cost == 0);
  state->ApplyAction(Action(generated::ActionKind::kActivateDivinity, {10}));
  state->ApplyAction(Action(generated::ActionKind::kDeconstructWonder, {7}));
  Check(quote().coin_cost == 2);
  state->ApplyAction(Action(generated::ActionKind::kConstructWonder, {3, 7}));
  Check(quote().coin_cost == 0);
}

void W08RemovalKeepsCoinsAndRebuildRestoresThreePointsAndSixCoins() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto state = ConstructedWonderForAnubis(game, 8, 21, 106);
  const auto score_without_coins = [&] {
    const auto& data = testing::DuelFixtureBuilder::Data(*state);
    return rules::CivilianScore(data, 1) - data.players[1].coins / 3;
  };
  const int removed_score = score_without_coins();
  Check(testing::DuelFixtureBuilder::Data(*state).players[1].coins == 106);
  state->ApplyAction(Action(generated::ActionKind::kConstructWonder, {3, 8}));
  Check(testing::DuelFixtureBuilder::Data(*state).players[1].coins == 104);
  Check(score_without_coins() == removed_score + 3);
}

void EconomyWonderPaymentEntersConstructionChain() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = TurnBuilder(game);
  builder.SetCoins(0, 10).SetCoins(1, 10).SetPlacement(
      {duel::MaterialKind::kProgress, 3},
      {duel::Zone::kPlayerArea, 3, 1, duel::kKnownToBoth,
       Flags({duel::MaterialFlag::kFaceUp})});
  PlaceWonder(builder, 2, 0, false);
  auto state = builder.Build();
  state->ApplyAction(Action(generated::ActionKind::kConstructWonder, {3, 2}));
  const auto& data = testing::DuelFixtureBuilder::Data(*state);
  Check(data.players[0].coins == 2);
  Check(data.players[1].coins == 18);
  Check(Placement(*state, duel::MaterialKind::kWonder, 2).flags &
        static_cast<duel::MaterialFlags>(duel::MaterialFlag::kConstructed));
  const auto& foundation = Placement(*state, duel::MaterialKind::kBuilding, 3);
  Check(foundation.zone == duel::Zone::kWonderFoundation);
  Check(foundation.owner == 0);
  Check(foundation.position == 2);
}

int main() {
  EconomyWonderPaymentEntersConstructionChain();
  W01RemovalSubtractsAndRebuildRestoresNinePoints();
  W02ColossusPausesForAgoraMilitaryTokenBeforeResuming();
  W02RemovalDoesNotReverseResolvedMilitaryMovement();
  W03RemovalDisablesAndRebuildRestoresRawChoice();
  W04RemovalKeepsCoinsAndRebuildGrantsTwelveAgain();
  W05FreeDiscardedBuildingsResolveEveryNestedFamily();
  W07RemovalDisablesManufacturedChoiceUntilRebuild();
  W08RemovalKeepsCoinsAndRebuildRestoresThreePointsAndSixCoins();
}
