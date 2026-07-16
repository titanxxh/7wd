#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <memory>
#include <source_location>
#include <string>
#include <vector>

#include "cpp/game/duel_rules.h"
#include "cpp/testing/duel_fixture_builder.h"
#include "open_spiel/spiel.h"
#include "open_spiel/spiel_utils.h"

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
                          std::initializer_list<std::int16_t> arguments) {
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

std::int16_t DraftPosition(int age, int row, int column) {
  return static_cast<std::int16_t>(age * 1000 + row * 100 + column);
}

duel::MaterialPlacement Draft(int age, int row, int column) {
  return {duel::Zone::kDraftPool, DraftPosition(age, row, column), -1,
          duel::kKnownToBoth, Flags({duel::MaterialFlag::kFaceUp})};
}

duel::MaterialPlacement Owned(int position, open_spiel::Player player,
                              bool constructed) {
  return {duel::Zone::kPlayerArea, static_cast<std::int16_t>(position),
          static_cast<std::int8_t>(player), duel::kKnownToBoth,
          constructed ? Flags({duel::MaterialFlag::kFaceUp,
                               duel::MaterialFlag::kConstructed})
                      : Flags({duel::MaterialFlag::kFaceUp})};
}

testing::DuelFixtureBuilder
TurnBuilder(const std::shared_ptr<const open_spiel::Game>& game,
            open_spiel::Player actor, int age, int conflict = 0) {
  duel::GlobalTracks tracks;
  tracks.age = age;
  tracks.game_start_player = 0;
  tracks.age_start_player = actor;
  tracks.conflict_position = conflict;
  testing::DuelFixtureBuilder builder(game);
  builder.SetCurrent({duel::NodeKind::kPlayerTurn, actor})
      .SetTracks(tracks)
      .SetTerminal({duel::TerminalReason::kNone, open_spiel::kInvalidPlayer})
      .SetCoins(0, 100)
      .SetCoins(1, 100);
  return builder;
}

void PlaceWonder(testing::DuelFixtureBuilder& builder, int id,
                 open_spiel::Player player, bool constructed = false) {
  builder.SetPlacement(
      {duel::MaterialKind::kWonder, static_cast<std::int16_t>(id)},
      Owned(id, player, constructed));
}

void PlaceDraftPair(testing::DuelFixtureBuilder& builder) {
  builder.SetPlacement({duel::MaterialKind::kBuilding, 1}, Draft(1, 5, 1))
      .SetPlacement({duel::MaterialKind::kBuilding, 3}, Draft(1, 5, 3));
}

int ScoreWithWonder(const std::shared_ptr<const open_spiel::Game>& game,
                    int id) {
  testing::DuelFixtureBuilder builder(game);
  builder.SetCoins(0, 0).SetCoins(1, 0);
  PlaceWonder(builder, id, 0, true);
  const auto state = builder.Build();
  return rules::CivilianScore(testing::DuelFixtureBuilder::Data(*state), 0);
}

void CheckRoundTrip(const std::shared_ptr<const open_spiel::Game>& game,
                    const duel::DuelState& state) {
  const std::string serialized = state.Serialize();
  const auto clone = state.Clone();
  const auto restored = game->DeserializeState(serialized);
  Check(clone->Serialize() == serialized);
  Check(restored->Serialize() == serialized);
  Check(clone->LegalActions() == state.LegalActions());
  Check(restored->LegalActions() == state.LegalActions());
  for (open_spiel::Player player = 0; player < 2; ++player) {
    Check(clone->ObservationString(player) == state.ObservationString(player));
    Check(restored->ObservationString(player) ==
          state.ObservationString(player));
    Check(clone->InformationStateString(player) ==
          state.InformationStateString(player));
    Check(restored->InformationStateString(player) ==
          state.InformationStateString(player));
    Check(clone->ObservationTensor(player) == state.ObservationTensor(player));
    Check(restored->ObservationTensor(player) ==
          state.ObservationTensor(player));
    Check(clone->InformationStateTensor(player) ==
          state.InformationStateTensor(player));
    Check(restored->InformationStateTensor(player) ==
          state.InformationStateTensor(player));
  }
}

void CheckLegalActionsExecutable(const duel::DuelState& state) {
  for (open_spiel::Action action : state.LegalActions()) {
    auto child = state.Clone();
    child->ApplyAction(action);
  }
}

struct ExpectedSpielError {};

void ThrowSpielError(const std::string&) { throw ExpectedSpielError{}; }
void AbortSpielError(const std::string&) { std::abort(); }

void CheckRejectedAtomically(duel::DuelState& state,
                             open_spiel::Action action) {
  const std::string serialized = state.Serialize();
  const auto history = state.FullHistory();
  const auto legal_actions = state.LegalActions();
  const int move_number = state.MoveNumber();
  const std::array<std::string, 2> observations{state.ObservationString(0),
                                                state.ObservationString(1)};
  const std::array<std::string, 2> information_states{
      state.InformationStateString(0), state.InformationStateString(1)};
  const std::array<std::vector<float>, 2> observation_tensors{
      state.ObservationTensor(0), state.ObservationTensor(1)};
  const std::array<std::vector<float>, 2> information_state_tensors{
      state.InformationStateTensor(0), state.InformationStateTensor(1)};
  open_spiel::SetErrorHandler(ThrowSpielError);
  bool rejected = false;
  try {
    state.ApplyAction(action);
  } catch (const ExpectedSpielError&) {
    rejected = true;
  }
  open_spiel::SetErrorHandler(AbortSpielError);
  Check(rejected);
  Check(state.Serialize() == serialized);
  Check(state.FullHistory() == history);
  Check(state.LegalActions() == legal_actions);
  Check(state.MoveNumber() == move_number);
  for (open_spiel::Player player = 0; player < 2; ++player) {
    Check(state.ObservationString(player) == observations[player]);
    Check(state.InformationStateString(player) == information_states[player]);
    Check(state.ObservationTensor(player) == observation_tensors[player]);
    Check(state.InformationStateTensor(player) ==
          information_state_tensors[player]);
  }
}

std::size_t PublicActionCount(const duel::DuelState& state,
                              open_spiel::Player viewer,
                              open_spiel::Action action) {
  const auto& events =
      testing::DuelFixtureBuilder::Data(state).visible_history[viewer];
  return std::count_if(events.begin(), events.end(), [&](const auto& event) {
    return event.kind == duel::VisibleEventKind::kObservedAction &&
           event.action == action;
  });
}

void OpponentBuildingTargetsAreExactPublicAndAtomic() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  struct TargetCase {
    int wonder;
    std::array<int, 2> targets;
    int wrong_color;
    int own;
    int unconstructed;
  };
  for (const TargetCase& test : std::array<TargetCase, 2>{
           {{9, {2, 24}, 7, 25, 26}, {12, {7, 27}, 2, 8, 28}}}) {
    auto builder = TurnBuilder(game, 0, 1);
    PlaceDraftPair(builder);
    PlaceWonder(builder, test.wonder, 0);
    for (int id : test.targets) {
      builder.SetPlacement(
          {duel::MaterialKind::kBuilding, static_cast<std::int16_t>(id)},
          Owned(id, 1, true));
    }
    builder
        .SetPlacement({duel::MaterialKind::kBuilding,
                       static_cast<std::int16_t>(test.wrong_color)},
                      Owned(test.wrong_color, 1, true))
        .SetPlacement({duel::MaterialKind::kBuilding,
                       static_cast<std::int16_t>(test.own)},
                      Owned(test.own, 0, true))
        .SetPlacement({duel::MaterialKind::kBuilding,
                       static_cast<std::int16_t>(test.unconstructed)},
                      Owned(test.unconstructed, 1, false));
    auto state = builder.Build();
    state->ApplyAction(Action(generated::ActionKind::kConstructWonder,
                              {1, static_cast<std::int16_t>(test.wonder)}));

    Check(testing::DuelFixtureBuilder::Data(*state).current ==
          duel::NodeFrame{
              duel::NodeKind::kChooseOpponentBuilding, 0,
              duel::MaterialNodeSource(
                  Material(duel::MaterialKind::kWonder, test.wonder))});
    Check(state->LegalActions() ==
          std::vector<open_spiel::Action>({
              Action(generated::ActionKind::kChooseOpponentBuilding,
                     {static_cast<std::int16_t>(test.targets[0])}),
              Action(generated::ActionKind::kChooseOpponentBuilding,
                     {static_cast<std::int16_t>(test.targets[1])}),
          }));
    Check(testing::DuelFixtureBuilder::Data(*state).tracks.conflict_position ==
          1);
    CheckRoundTrip(game, *state);
    CheckLegalActionsExecutable(*state);
    for (int id : {test.wrong_color, test.own, test.unconstructed, 91}) {
      CheckRejectedAtomically(
          *state, Action(generated::ActionKind::kChooseOpponentBuilding,
                         {static_cast<std::int16_t>(id)}));
    }

    const auto choose = Action(generated::ActionKind::kChooseOpponentBuilding,
                               {static_cast<std::int16_t>(test.targets[1])});
    state->ApplyAction(choose);
    const auto& discarded =
        Placement(*state, duel::MaterialKind::kBuilding, test.targets[1]);
    Check(discarded ==
          duel::MaterialPlacement{
              duel::Zone::kDiscard, static_cast<std::int16_t>(test.targets[1]),
              -1, duel::kKnownToBoth, Flags({duel::MaterialFlag::kFaceUp})});
    Check(Placement(*state, duel::MaterialKind::kBuilding, test.targets[0]) ==
          Owned(test.targets[0], 1, true));
    Check(testing::DuelFixtureBuilder::Data(*state).current ==
          duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
    Check(!testing::DuelFixtureBuilder::Data(*state).pending_turn.has_value());
    Check(PublicActionCount(*state, 0, choose) == 1);
    Check(PublicActionCount(*state, 1, choose) == 1);
    Check(ScoreWithWonder(game, test.wonder) == 3);
    CheckRoundTrip(game, *state);
  }
}

void OpponentBuildingEffectsAutoSkipWithoutATarget() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  for (int wonder : {9, 12}) {
    auto builder = TurnBuilder(game, 0, 1);
    PlaceDraftPair(builder);
    PlaceWonder(builder, wonder, 0);
    auto state = builder.Build();
    state->ApplyAction(Action(generated::ActionKind::kConstructWonder,
                              {1, static_cast<std::int16_t>(wonder)}));
    const auto& data = testing::DuelFixtureBuilder::Data(*state);
    Check(data.current == duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
    Check(data.tracks.conflict_position == 1);
    Check(!data.pending_turn.has_value());
    Check(ScoreWithWonder(game, wonder) == 3);
    CheckRoundTrip(game, *state);
  }
}

void OpponentBuildingChoicePrecedesMilitaryTokenEffect() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  for (const auto& [wonder, target] :
       std::array<std::array<int, 2>, 2>{{{{9, 2}}, {{12, 7}}}}) {
    auto builder = TurnBuilder(game, 0, 1, 2);
    PlaceDraftPair(builder);
    PlaceWonder(builder, wonder, 0);
    builder.SetPlacement(
        {duel::MaterialKind::kBuilding, static_cast<std::int16_t>(target)},
        Owned(target, 1, true));
    auto state = builder.Build();
    state->ApplyAction(Action(generated::ActionKind::kConstructWonder,
                              {1, static_cast<std::int16_t>(wonder)}));

    Check(testing::DuelFixtureBuilder::Data(*state).current ==
          duel::NodeFrame{
              duel::NodeKind::kChooseOpponentBuilding, 0,
              duel::MaterialNodeSource(
                  Material(duel::MaterialKind::kWonder, wonder))});
    Check(testing::DuelFixtureBuilder::Data(*state).tracks.conflict_position ==
          3);
    CheckRoundTrip(game, *state);

    state->ApplyAction(Action(generated::ActionKind::kChooseOpponentBuilding,
                              {static_cast<std::int16_t>(target)}));
    Check(testing::DuelFixtureBuilder::Data(*state).current ==
          duel::NodeFrame{duel::NodeKind::kPlaceInfluenceForced, 0,
                          duel::MilitaryTokenNodeSource(2)});
    CheckRoundTrip(game, *state);
  }
}

void OpponentBuildingEffectsShortCircuitOnMilitaryVictory() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  for (const auto& [wonder, target] :
       std::array<std::array<int, 2>, 2>{{{{9, 2}}, {{12, 7}}}}) {
    for (open_spiel::Player actor = 0; actor < 2; ++actor) {
      auto builder = TurnBuilder(game, actor, 1, actor == 0 ? 8 : -8);
      PlaceDraftPair(builder);
      PlaceWonder(builder, wonder, actor);
      builder.SetPlacement(
          {duel::MaterialKind::kBuilding, static_cast<std::int16_t>(target)},
          Owned(target, 1 - actor, true));
      auto state = builder.Build();
      const duel::MaterialPlacement before =
          Placement(*state, duel::MaterialKind::kBuilding, target);
      state->ApplyAction(Action(generated::ActionKind::kConstructWonder,
                                {1, static_cast<std::int16_t>(wonder)}));
      const auto& data = testing::DuelFixtureBuilder::Data(*state);
      Check(state->IsTerminal());
      Check(data.terminal ==
            duel::TerminalResult{duel::TerminalReason::kMilitary, actor});
      Check(data.tracks.conflict_position == (actor == 0 ? 9 : -9));
      Check(Placement(*state, duel::MaterialKind::kBuilding, target) == before);
      Check(state->LegalActions().empty());
      Check(!data.pending_turn.has_value());
      CheckRoundTrip(game, *state);
    }
  }
}

void SphinxGrantsSixPointsAndExactlyOneUsableExtraTurn() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = TurnBuilder(game, 0, 1);
  PlaceDraftPair(builder);
  PlaceWonder(builder, 10, 0);
  auto state = builder.Build();
  state->ApplyAction(Action(generated::ActionKind::kConstructWonder, {1, 10}));
  const auto& data = testing::DuelFixtureBuilder::Data(*state);
  Check(data.players[0].coins == 92);
  Check(data.current == duel::NodeFrame{duel::NodeKind::kPlayerTurn, 0});
  Check(ScoreWithWonder(game, 10) == 6);
  CheckRoundTrip(game, *state);

  auto age_end_builder = TurnBuilder(game, 0, 1);
  age_end_builder
      .SetPlacement({duel::MaterialKind::kBuilding, 1}, Draft(1, 5, 1))
      .SetPlacement({duel::MaterialKind::kBuilding, 24},
                    {duel::Zone::kDraftPool, DraftPosition(2, 5, 5), -1,
                     duel::kKnownToNone, 0});
  PlaceWonder(age_end_builder, 10, 0);
  auto age_end = age_end_builder.Build();
  age_end->ApplyAction(
      Action(generated::ActionKind::kConstructWonder, {1, 10}));
  const auto& age_end_data = testing::DuelFixtureBuilder::Data(*age_end);
  Check(age_end_data.tracks.age == 2);
  Check(age_end_data.current.kind == duel::NodeKind::kSelectStartPlayer);
  CheckRoundTrip(game, *age_end);
}

void AppianWayChangesOnlyTreasuriesAndKeepsTheExtraTurn() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  for (open_spiel::Player actor = 0; actor < 2; ++actor) {
    const open_spiel::Player opponent = 1 - actor;
    for (int opponent_coins : {0, 1, 2, 3, 7}) {
      auto builder = TurnBuilder(game, actor, 1);
      PlaceDraftPair(builder);
      PlaceWonder(builder, 11, actor);
      const duel::MaterialPlacement astarte{
          duel::Zone::kPlayerArea, 4, static_cast<std::int8_t>(opponent),
          duel::kKnownToBoth, Flags({duel::MaterialFlag::kFaceUp})};
      builder.SetCoins(actor, 100)
          .SetCoins(opponent, opponent_coins)
          .SetPlacement({duel::MaterialKind::kDivinity, 4}, astarte);
      auto state = builder.Build();
      state->ApplyAction(
          Action(generated::ActionKind::kConstructWonder, {1, 11}));
      const auto& data = testing::DuelFixtureBuilder::Data(*state);
      Check(data.players[actor].coins == 93);
      Check(data.players[opponent].coins == std::max(0, opponent_coins - 3));
      Check(Placement(*state, duel::MaterialKind::kDivinity, 4) == astarte);
      Check(data.current ==
            duel::NodeFrame{duel::NodeKind::kPlayerTurn, actor});
      CheckRoundTrip(game, *state);
    }
  }
  {
    auto builder = TurnBuilder(game, 0, 2);
    builder.SetPlacement({duel::MaterialKind::kBuilding, 24}, Draft(2, 5, 5))
        .SetPlacement({duel::MaterialKind::kBuilding, 26}, Draft(2, 5, 7));
    PlaceWonder(builder, 11, 0);
    builder.SetCoins(1, 2)
        .SetSenate(1, {1, 0, 0, 0, 0, 0}, 11)
        .SetPlacement(
            {duel::MaterialKind::kDecree, 14},
            {duel::Zone::kBoard, 11, -1, duel::kKnownToBoth,
             Flags({duel::MaterialFlag::kFaceUp})});
    auto state = builder.Build();
    state->ApplyAction(
        Action(generated::ActionKind::kConstructWonder, {24, 11}));
    Check(testing::DuelFixtureBuilder::Data(*state).players[1].coins == 2);
    CheckRoundTrip(game, *state);
  }
  Check(ScoreWithWonder(game, 11) == 3);
}

void SphinxRemovalAndRebuildRestoreExactlySixPoints() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = TurnBuilder(game, 0, 2);
  builder
      .SetPlacement({duel::MaterialKind::kBuilding, 1}, Draft(2, 5, 5))
      .SetPlacement({duel::MaterialKind::kBuilding, 3},
                    {duel::Zone::kBox, 0, -1, duel::kKnownToNone, 0})
      .SetPlacement({duel::MaterialKind::kDivinity, 10},
                    {duel::Zone::kPantheon, 6, -1, duel::kKnownToBoth,
                     Flags({duel::MaterialFlag::kFaceUp})})
      .SetPlacement({duel::MaterialKind::kBuilding, 25},
                    {duel::Zone::kWonderFoundation, 10, 1,
                     duel::kKnownToBoth,
                     Flags({duel::MaterialFlag::kFaceUp})});
  PlaceWonder(builder, 10, 1, true);
  auto state = builder.BuildWithChanceLedger();
  Check(rules::ScoreCategories(testing::DuelFixtureBuilder::Data(*state),
                               1)[5] == 6);
  state->ApplyAction(Action(generated::ActionKind::kActivateDivinity, {10}));
  state->ApplyAction(Action(generated::ActionKind::kDeconstructWonder, {10}));
  Check(rules::ScoreCategories(testing::DuelFixtureBuilder::Data(*state),
                               1)[5] == 0);
  state->ApplyAction(Action(generated::ActionKind::kConstructWonder, {1, 10}));
  Check(rules::ScoreCategories(testing::DuelFixtureBuilder::Data(*state),
                               1)[5] == 6);
  CheckRoundTrip(game, *state);
}

void AppianWayTheologyAndAgeEndNeverStackExtraTurns() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = TurnBuilder(game, 0, 1);
  PlaceDraftPair(builder);
  builder
      .SetPlacement({duel::MaterialKind::kBuilding, 5}, Draft(1, 5, 5))
      .SetPlacement({duel::MaterialKind::kProgress, 9},
                    {duel::Zone::kPlayerArea, 9, 0, duel::kKnownToBoth,
                     Flags({duel::MaterialFlag::kFaceUp})});
  PlaceWonder(builder, 11, 0);
  auto state = builder.Build();
  state->ApplyAction(Action(generated::ActionKind::kConstructWonder, {1, 11}));
  Check(state->CurrentPlayer() == 0);
  state->ApplyAction(Action(generated::ActionKind::kDiscardBuilding, {3}));
  Check(state->CurrentPlayer() == 1);

  auto age_end_builder = TurnBuilder(game, 0, 1);
  age_end_builder
      .SetPlacement({duel::MaterialKind::kBuilding, 1}, Draft(1, 5, 1))
      .SetPlacement({duel::MaterialKind::kBuilding, 24},
                    {duel::Zone::kDraftPool, DraftPosition(2, 5, 5), -1,
                     duel::kKnownToNone, 0})
      .SetPlacement({duel::MaterialKind::kProgress, 9},
                    {duel::Zone::kPlayerArea, 9, 0, duel::kKnownToBoth,
                     Flags({duel::MaterialFlag::kFaceUp})});
  PlaceWonder(age_end_builder, 11, 0);
  auto age_end = age_end_builder.Build();
  age_end->ApplyAction(
      Action(generated::ActionKind::kConstructWonder, {1, 11}));
  const auto& data = testing::DuelFixtureBuilder::Data(*age_end);
  Check(data.tracks.age == 2);
  Check(data.current.kind == duel::NodeKind::kSelectStartPlayer);
  CheckRoundTrip(game, *age_end);
}

int main() {
  SphinxRemovalAndRebuildRestoreExactlySixPoints();
  AppianWayTheologyAndAgeEndNeverStackExtraTurns();
  AppianWayChangesOnlyTreasuriesAndKeepsTheExtraTurn();
  OpponentBuildingChoicePrecedesMilitaryTokenEffect();
  OpponentBuildingTargetsAreExactPublicAndAtomic();
  OpponentBuildingEffectsAutoSkipWithoutATarget();
  OpponentBuildingEffectsShortCircuitOnMilitaryVictory();
  SphinxGrantsSixPointsAndExactlyOneUsableExtraTurn();
}
