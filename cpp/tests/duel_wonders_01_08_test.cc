#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <initializer_list>
#include <limits>
#include <memory>
#include <source_location>
#include <string>
#include <utility>
#include <vector>

#include "cpp/game/duel_rules.h"
#include "cpp/testing/duel_fixture_builder.h"
#include "open_spiel/json/include/nlohmann/json.hpp"
#include "open_spiel/spiel.h"
#include "open_spiel/spiel_utils.h"

namespace duel = open_spiel::seven_wonders_duel;
namespace generated = open_spiel::seven_wonders_duel::generated;
namespace rules = open_spiel::seven_wonders_duel::rules;
namespace testing = open_spiel::seven_wonders_duel::testing;
using Json = nlohmann::json;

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

duel::DuelState& AsDuel(open_spiel::State& state) {
  auto* duel_state = dynamic_cast<duel::DuelState*>(&state);
  Check(duel_state != nullptr);
  return *duel_state;
}

const duel::DuelState& AsDuel(const open_spiel::State& state) {
  const auto* duel_state = dynamic_cast<const duel::DuelState*>(&state);
  Check(duel_state != nullptr);
  return *duel_state;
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

duel::MaterialPlacement Discarded(int id) {
  return {duel::Zone::kDiscard, static_cast<std::int16_t>(id), -1,
          duel::kKnownToBoth, Flags({duel::MaterialFlag::kFaceUp})};
}

testing::DuelFixtureBuilder
TurnBuilder(const std::shared_ptr<const open_spiel::Game>& game,
            open_spiel::Player actor, int age, int conflict = 0,
            open_spiel::Player game_start_player = 0) {
  duel::GlobalTracks tracks;
  tracks.age = age;
  tracks.game_start_player = game_start_player;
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
                 open_spiel::Player player, bool constructed) {
  builder.SetPlacement(
      {duel::MaterialKind::kWonder, static_cast<std::int16_t>(id)},
      Owned(id, player, constructed));
}

void PlaceBuilding(testing::DuelFixtureBuilder& builder, int id,
                   open_spiel::Player player) {
  builder.SetPlacement(
      {duel::MaterialKind::kBuilding, static_cast<std::int16_t>(id)},
      Owned(id, player, true));
}

void PlaceDraftPair(testing::DuelFixtureBuilder& builder) {
  builder.SetPlacement({duel::MaterialKind::kBuilding, 1}, Draft(1, 5, 1))
      .SetPlacement({duel::MaterialKind::kBuilding, 3}, Draft(1, 5, 3));
}

rules::PaymentPlan Quote(testing::DuelFixtureBuilder builder,
                         duel::MaterialKind kind, int id) {
  const auto state = builder.Build();
  return rules::MinimumPayment(testing::DuelFixtureBuilder::Data(*state), 0,
                               Material(kind, id));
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
  Check(AsDuel(*clone).CurrentChanceDescriptor() ==
        state.CurrentChanceDescriptor());
  Check(AsDuel(*restored).CurrentChanceDescriptor() ==
        state.CurrentChanceDescriptor());
  if (state.CurrentPlayer() == open_spiel::kChancePlayerId) {
    Check(clone->ChanceOutcomes() == state.ChanceOutcomes());
    Check(restored->ChanceOutcomes() == state.ChanceOutcomes());
  }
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
  const bool ledger_enabled = state.ChanceLedgerEnabled();
  const auto ledger = ledger_enabled ? state.ChanceInvocationsSince(0)
                                     : std::vector<duel::ChanceInvocation>{};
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
  if (ledger_enabled) Check(state.ChanceInvocationsSince(0) == ledger);
  for (open_spiel::Player player = 0; player < 2; ++player) {
    Check(state.ObservationString(player) == observations[player]);
    Check(state.InformationStateString(player) == information_states[player]);
    Check(state.ObservationTensor(player) == observation_tensors[player]);
    Check(state.InformationStateTensor(player) ==
          information_state_tensors[player]);
  }
}

void CheckDeserializeRejected(
    const std::shared_ptr<const open_spiel::Game>& game,
    const duel::DuelState& state, const std::function<void(Json&)>& mutate) {
  Json invalid = Json::parse(state.Serialize());
  mutate(invalid);
  open_spiel::SetErrorHandler(ThrowSpielError);
  bool rejected = false;
  try {
    game->DeserializeState(invalid.dump());
  } catch (const ExpectedSpielError&) {
    rejected = true;
  }
  open_spiel::SetErrorHandler(AbortSpielError);
  Check(rejected);
}

int DriveFirstChanceSlots(duel::DuelState& state) {
  int actions = 0;
  while (state.CurrentPlayer() == open_spiel::kChancePlayerId) {
    const auto outcomes = state.ChanceOutcomes();
    Check(!outcomes.empty());
    state.ApplyAction(outcomes.front().first);
    ++actions;
  }
  return actions;
}

void PlaceProgressBox(testing::DuelFixtureBuilder& builder,
                      const std::vector<int>& box_ids) {
  int deck_position = 1;
  for (int id = 1; id <= 15; ++id) {
    if (std::find(box_ids.begin(), box_ids.end(), id) != box_ids.end()) {
      builder.SetPlacement(
          {duel::MaterialKind::kProgress, static_cast<std::int16_t>(id)},
          {duel::Zone::kBox, 0, -1, duel::kKnownToNone, 0});
    } else {
      builder.SetPlacement(
          {duel::MaterialKind::kProgress, static_cast<std::int16_t>(id)},
          {duel::Zone::kDeck, static_cast<std::int16_t>(deck_position++), -1,
           duel::kKnownToNone, 0});
    }
  }
}

std::size_t EventCount(const duel::DuelState& state, open_spiel::Player viewer,
                       duel::VisibleEventKind kind,
                       duel::MaterialIndex material = duel::kNoMaterialIndex,
                       open_spiel::Action action = open_spiel::kInvalidAction) {
  const auto& events =
      testing::DuelFixtureBuilder::Data(state).visible_history[viewer];
  return std::count_if(events.begin(), events.end(), [&](const auto& event) {
    return event.kind == kind && event.material == material &&
           event.action == action;
  });
}

void PyramidsPaymentFoundationAndVictoryPointsAreExact() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto insufficient_builder = TurnBuilder(game, 0, 1);
  PlaceDraftPair(insufficient_builder);
  PlaceWonder(insufficient_builder, 1, 0, false);
  insufficient_builder.SetCoins(0, 7);
  auto insufficient = insufficient_builder.Build();
  CheckRejectedAtomically(
      *insufficient, Action(generated::ActionKind::kConstructWonder, {1, 1}));

  auto builder = TurnBuilder(game, 0, 1);
  PlaceDraftPair(builder);
  PlaceWonder(builder, 1, 0, false);
  builder.SetCoins(0, 8);
  auto state = builder.Build();
  state->ApplyAction(Action(generated::ActionKind::kConstructWonder, {1, 1}));
  const auto& data = testing::DuelFixtureBuilder::Data(*state);
  Check(data.players[0].coins == 0);
  Check(Placement(*state, duel::MaterialKind::kBuilding, 1).zone ==
        duel::Zone::kWonderFoundation);
  Check(Placement(*state, duel::MaterialKind::kBuilding, 1).position == 1);
  Check(Placement(*state, duel::MaterialKind::kBuilding, 1).owner == 0);
  Check(data.current == duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
  Check(ScoreWithWonder(game, 1) == 9);
  CheckRoundTrip(game, *state);
}

void ColossusMovesBothDirectionsAndCanWinImmediately() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  for (open_spiel::Player player = 0; player < 2; ++player) {
    auto builder = TurnBuilder(game, player, 1);
    PlaceDraftPair(builder);
    PlaceWonder(builder, 2, player, false);
    builder.SetCoins(player, 8);
    auto state = builder.Build();
    state->ApplyAction(Action(generated::ActionKind::kConstructWonder, {1, 2}));
    Check(testing::DuelFixtureBuilder::Data(*state).tracks.conflict_position ==
          (player == 0 ? 2 : -2));
    CheckRoundTrip(game, *state);
  }
  Check(ScoreWithWonder(game, 2) == 3);

  auto terminal_builder = TurnBuilder(game, 0, 1, 8);
  terminal_builder
      .SetPlacement({duel::MaterialKind::kBuilding, 1}, Draft(1, 5, 1))
      .SetPlacement({duel::MaterialKind::kBuilding, 3}, Draft(1, 5, 7))
      .SetPlacement({duel::MaterialKind::kBuilding, 24},
                    {duel::Zone::kDraftPool, DraftPosition(1, 4, 2), -1,
                     duel::kKnownToNone, 0});
  PlaceWonder(terminal_builder, 2, 0, false);
  terminal_builder.SetCoins(0, 8);
  auto terminal = terminal_builder.Build();
  terminal->ApplyAction(
      Action(generated::ActionKind::kConstructWonder, {1, 2}));
  Check(terminal->IsTerminal());
  Check(testing::DuelFixtureBuilder::Data(*terminal).terminal ==
        duel::TerminalResult{duel::TerminalReason::kMilitary, 0});
  const auto& covered =
      Placement(*terminal, duel::MaterialKind::kBuilding, 24);
  Check(covered.known_to == duel::kKnownToNone);
  Check(covered.flags == 0);
  CheckRoundTrip(game, *terminal);
}

void ColossusPaysDecreeFourteenBeforeAgeChangeOrScoring() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  for (int age : {1, 2, 3}) {
    for (open_spiel::Player actor : {0, 1}) {
      const auto card = static_cast<std::int16_t>(age == 1 ? 1 : age == 2 ? 42 : 52);
      auto builder = TurnBuilder(game, actor, age);
      PlaceWonder(builder, 2, actor, false);
      builder.SetCoins(actor, 8)
          .SetCoins(1 - actor, 12)
          .SetSenate(1 - actor, {1, 0, 0, 0, 0, 0}, 11)
          .SetPlacement({duel::MaterialKind::kDecree, 14},
                        {duel::Zone::kBoard, 11, -1, duel::kKnownToBoth,
                         Flags({duel::MaterialFlag::kFaceUp})})
          .SetPlacement({duel::MaterialKind::kBuilding, card},
                        Draft(age, 1, age == 3 ? 6 : 5));
      if (age < 3) {
        builder.SetPlacement(
            {duel::MaterialKind::kBuilding, 47},
            {duel::Zone::kDraftPool, DraftPosition(age + 1, 1, age == 1 ? 5 : 6),
             -1, duel::kKnownToNone, 0});
      }
      auto state = builder.BuildWithChanceLedger();
      CheckRejectedAtomically(
          *state, Action(generated::ActionKind::kConstructWonder, {card, 3}));
      state->ApplyAction(
          Action(generated::ActionKind::kConstructWonder, {card, 2}));
      const auto& data = testing::DuelFixtureBuilder::Data(*state);
      Check(data.players[actor].coins == 0);
      Check(data.players[1 - actor].coins == 12 + age);
      if (age < 3) {
        Check(data.tracks.age == age + 1);
        Check(data.current.kind == duel::NodeKind::kSelectStartPlayer);
      } else {
        // The reward turns a 5-5 tie into a 5-6 win for the controller.
        Check(rules::CivilianScore(data, actor) == 5);
        Check(rules::CivilianScore(data, 1 - actor) == 6);
        Check(data.terminal ==
              duel::TerminalResult{duel::TerminalReason::kCivilian, 1 - actor});
      }
      CheckRoundTrip(game, *state);
    }
  }
}

void GreatLighthouseProvidesOneRawResourceOnlyAfterConstruction() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  testing::DuelFixtureBuilder built(game);
  PlaceWonder(built, 3, 0, true);
  for (const auto& [building, resource] :
       std::vector<std::pair<int, generated::Resource>>{
           {9, generated::Resource::kWood},
           {10, generated::Resource::kClay},
           {23, generated::Resource::kStone}}) {
    const auto plan = Quote(built, duel::MaterialKind::kBuilding, building);
    Check(plan.coin_cost == 0);
    Check(plan.choice_resources ==
          std::vector<generated::Resource>({resource}));
  }
  const auto raw = Quote(built, duel::MaterialKind::kWonder, 2);
  Check(raw.coin_cost == 6);
  Check(raw.choice_resources ==
        std::vector<generated::Resource>({generated::Resource::kClay}));
  const auto manufactured = Quote(built, duel::MaterialKind::kBuilding, 14);
  Check(manufactured.coin_cost == 2);
  Check(manufactured.choice_resources ==
        std::vector<generated::Resource>({generated::Resource::kCount}));
  const auto built_state = built.Build();
  CheckRoundTrip(game, *built_state);

  testing::DuelFixtureBuilder unbuilt(game);
  PlaceWonder(unbuilt, 3, 0, false);
  Check(Quote(unbuilt, duel::MaterialKind::kWonder, 2).coin_cost == 8);
  Check(Quote(unbuilt, duel::MaterialKind::kWonder, 3).coin_cost == 8);
  Check(ScoreWithWonder(game, 3) == 4);
}

void TempleOfArtemisPaysThenGrantsCoinsAndOneExtraTurn() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = TurnBuilder(game, 0, 1);
  PlaceDraftPair(builder);
  PlaceWonder(builder, 4, 0, false);
  builder.SetCoins(0, 8);
  auto state = builder.Build();
  state->ApplyAction(Action(generated::ActionKind::kConstructWonder, {1, 4}));
  const auto& data = testing::DuelFixtureBuilder::Data(*state);
  Check(data.players[0].coins == 12);
  Check(data.current == duel::NodeFrame{duel::NodeKind::kPlayerTurn, 0});
  Check(ScoreWithWonder(game, 4) == 0);
  CheckRoundTrip(game, *state);

  auto age_end_builder = TurnBuilder(game, 0, 1);
  age_end_builder
      .SetPlacement({duel::MaterialKind::kBuilding, 1}, Draft(1, 5, 1))
      .SetPlacement({duel::MaterialKind::kBuilding, 24},
                    {duel::Zone::kDraftPool, DraftPosition(2, 5, 5), -1,
                     duel::kKnownToNone, 0});
  PlaceWonder(age_end_builder, 4, 0, false);
  age_end_builder.SetCoins(0, 8);
  auto age_end = age_end_builder.Build();
  age_end->ApplyAction(Action(generated::ActionKind::kConstructWonder, {1, 4}));
  Check(testing::DuelFixtureBuilder::Data(*age_end).current.kind ==
        duel::NodeKind::kSelectStartPlayer);
  CheckRoundTrip(game, *age_end);
}

void MausoleumSkipsEmptyDiscardAndBuildsOnePublicCandidateForFree() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto empty_builder = TurnBuilder(game, 0, 1);
  PlaceDraftPair(empty_builder);
  PlaceWonder(empty_builder, 5, 0, false);
  empty_builder.SetCoins(0, 10);
  auto empty = empty_builder.Build();
  empty->ApplyAction(Action(generated::ActionKind::kConstructWonder, {1, 5}));
  Check(testing::DuelFixtureBuilder::Data(*empty).current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});

  auto single_builder = TurnBuilder(game, 0, 1);
  PlaceDraftPair(single_builder);
  PlaceWonder(single_builder, 5, 0, false);
  single_builder.SetCoins(0, 10).SetPlacement(
      {duel::MaterialKind::kBuilding, 9}, Discarded(9));
  auto single = single_builder.Build();
  single->ApplyAction(Action(generated::ActionKind::kConstructWonder, {1, 5}));
  Check(single->LegalActions() ==
        std::vector<open_spiel::Action>(
            {Action(generated::ActionKind::kChooseDiscardedBuilding, {9})}));
  CheckRoundTrip(game, *single);

  auto builder = TurnBuilder(game, 0, 1);
  PlaceDraftPair(builder);
  PlaceWonder(builder, 5, 0, false);
  builder.SetCoins(0, 10)
      .SetPlacement({duel::MaterialKind::kBuilding, 9}, Discarded(9))
      .SetPlacement({duel::MaterialKind::kBuilding, 17}, Discarded(17));
  auto state = builder.Build();
  state->ApplyAction(Action(generated::ActionKind::kConstructWonder, {1, 5}));
  Check(testing::DuelFixtureBuilder::Data(*state).current ==
        duel::NodeFrame{
            duel::NodeKind::kChooseDiscardedBuilding, 0,
            duel::MaterialNodeSource(Material(duel::MaterialKind::kWonder, 5))});
  Check(state->LegalActions() ==
        std::vector<open_spiel::Action>(
            {Action(generated::ActionKind::kChooseDiscardedBuilding, {9}),
             Action(generated::ActionKind::kChooseDiscardedBuilding, {17})}));
  CheckRoundTrip(game, *state);
  CheckLegalActionsExecutable(*state);
  CheckDeserializeRejected(game, *state, [](Json& json) {
    json["data"]["materials"][Material(duel::MaterialKind::kBuilding, 9)][3] =
        duel::kKnownToNone;
  });
  CheckDeserializeRejected(game, *state, [](Json& json) {
    json["data"]["materials"][Material(duel::MaterialKind::kBuilding, 9)][4] =
        0;
  });
  CheckRejectedAtomically(
      *state, Action(generated::ActionKind::kChooseDiscardedBuilding, {10}));
  state->ApplyAction(
      Action(generated::ActionKind::kChooseDiscardedBuilding, {17}));
  const auto& built = Placement(*state, duel::MaterialKind::kBuilding, 17);
  Check(built.zone == duel::Zone::kPlayerArea);
  Check(built.owner == 0);
  Check((built.flags & static_cast<duel::MaterialFlags>(
                           duel::MaterialFlag::kConstructed)) != 0);
  Check(testing::DuelFixtureBuilder::Data(*state).players[0].coins == 4);
  Check(testing::DuelFixtureBuilder::Data(*state).current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
  Check(ScoreWithWonder(game, 5) == 2);
  CheckRoundTrip(game, *state);
}

void MausoleumFreeBuildingPreservesScientificAndMilitaryChains() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto science_builder = TurnBuilder(game, 0, 1);
  PlaceDraftPair(science_builder);
  PlaceWonder(science_builder, 5, 0, false);
  PlaceBuilding(science_builder, 13, 0);
  science_builder.SetCoins(0, 10)
      .SetPlacement({duel::MaterialKind::kBuilding, 37}, Discarded(37))
      .SetPlacement({duel::MaterialKind::kProgress, 2},
                    {duel::Zone::kBoard, 1, -1, duel::kKnownToBoth,
                     Flags({duel::MaterialFlag::kFaceUp})});
  auto science = science_builder.Build();
  science->ApplyAction(Action(generated::ActionKind::kConstructWonder, {1, 5}));
  science->ApplyAction(
      Action(generated::ActionKind::kChooseDiscardedBuilding, {37}));
  Check(testing::DuelFixtureBuilder::Data(*science).current ==
        duel::NodeFrame{
            duel::NodeKind::kChooseProgressToken, 0,
            duel::MaterialNodeSource(
                Material(duel::MaterialKind::kBuilding, 37))});

  auto military_builder = TurnBuilder(game, 0, 1, 8);
  PlaceDraftPair(military_builder);
  PlaceWonder(military_builder, 5, 0, false);
  military_builder.SetCoins(0, 10).SetPlacement(
      {duel::MaterialKind::kBuilding, 9}, Discarded(9));
  auto military = military_builder.Build();
  military->ApplyAction(
      Action(generated::ActionKind::kConstructWonder, {1, 5}));
  military->ApplyAction(
      Action(generated::ActionKind::kChooseDiscardedBuilding, {9}));
  Check(military->IsTerminal());
  Check(testing::DuelFixtureBuilder::Data(*military).terminal ==
        duel::TerminalResult{duel::TerminalReason::kMilitary, 0});
}

void MausoleumCoinBoundClosesAfterBuildingADiscardedYellowCard() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = TurnBuilder(game, 0, 1);
  PlaceDraftPair(builder);
  PlaceWonder(builder, 5, 0, false);
  builder.SetCoins(0, 10)
      .SetPlacement({duel::MaterialKind::kBuilding, 9}, Discarded(9))
      .SetPlacement({duel::MaterialKind::kBuilding, 17}, Discarded(17));
  auto intermediate = builder.Build();
  intermediate->ApplyAction(
      Action(generated::ActionKind::kConstructWonder, {1, 5}));
  const Json serialized = Json::parse(intermediate->Serialize());

  open_spiel::SetErrorHandler(ThrowSpielError);
  const auto accepts = [&](std::int32_t coins) {
    Json candidate = serialized;
    candidate["data"]["players"][0][0] = coins;
    try {
      game->DeserializeState(candidate.dump());
      return true;
    } catch (const ExpectedSpielError&) {
      return false;
    }
  };
  std::int64_t low = 0;
  std::int64_t high = std::numeric_limits<std::int32_t>::max();
  while (low < high) {
    const std::int64_t middle = low + (high - low + 1) / 2;
    if (accepts(static_cast<std::int32_t>(middle))) {
      low = middle;
    } else {
      high = middle - 1;
    }
  }
  Json boundary_json = serialized;
  boundary_json["data"]["players"][0][0] = low;
  std::unique_ptr<open_spiel::State> boundary_base;
  try {
    boundary_base = game->DeserializeState(boundary_json.dump());
  } catch (const ExpectedSpielError&) {
    open_spiel::SetErrorHandler(AbortSpielError);
    Check(false);
  }
  open_spiel::SetErrorHandler(AbortSpielError);
  duel::DuelState& boundary = AsDuel(*boundary_base);
  boundary.ApplyAction(
      Action(generated::ActionKind::kChooseDiscardedBuilding, {17}));
  Check(static_cast<std::int64_t>(
            testing::DuelFixtureBuilder::Data(boundary).players[0].coins) ==
        low + 4);
  CheckRoundTrip(game, boundary);
}

void GreatLibraryUsesTwoChanceScopesAndAPrivateExactChoice() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = TurnBuilder(game, 0, 1);
  PlaceDraftPair(builder);
  PlaceWonder(builder, 6, 0, false);
  PlaceProgressBox(builder, {1, 2, 3, 4});
  builder.SetCoins(0, 10);
  auto state = builder.BuildWithChanceLedger();
  state->ApplyAction(Action(generated::ActionKind::kConstructWonder, {1, 6}));
  Check(state->CurrentPlayer() == open_spiel::kChancePlayerId);
  CheckRoundTrip(game, *state);
  CheckDeserializeRejected(
      game, *state, [](Json& json) { json["data"]["pending_turn"] = nullptr; });
  int chance_actions = 0;
  state->ApplyAction(0);
  ++chance_actions;
  CheckRoundTrip(game, *state);
  while (state->CurrentChanceDescriptor()->scope ==
         duel::ChanceScope::kGreatLibraryBox) {
    state->ApplyAction(0);
    ++chance_actions;
  }
  Check(state->CurrentChanceDescriptor()->scope ==
        duel::ChanceScope::kGreatLibrarySelection);
  state->ApplyAction(0);
  ++chance_actions;
  CheckRoundTrip(game, *state);
  CheckDeserializeRejected(
      game, *state, [](Json& json) { json["data"]["pending_turn"] = nullptr; });
  while (state->CurrentPlayer() == open_spiel::kChancePlayerId) {
    state->ApplyAction(0);
    ++chance_actions;
  }
  Check(chance_actions == 5);
  const auto ledger = state->ChanceInvocationsSince(0);
  Check(ledger.size() == 2);
  Check(ledger[0].scope == duel::ChanceScope::kGreatLibraryBox);
  Check(ledger[1].scope == duel::ChanceScope::kGreatLibrarySelection);
  Check(testing::DuelFixtureBuilder::Data(*state).current ==
        duel::NodeFrame{
            duel::NodeKind::kChooseProgressTokenFromBox, 0,
            duel::MaterialNodeSource(Material(duel::MaterialKind::kWonder, 6))});
  Check(state->LegalActions() ==
        std::vector<open_spiel::Action>(
            {Action(generated::ActionKind::kChooseProgressTokenFromBox, {1}),
             Action(generated::ActionKind::kChooseProgressTokenFromBox, {2}),
             Action(generated::ActionKind::kChooseProgressTokenFromBox, {3})}));
  CheckLegalActionsExecutable(*state);
  for (int id = 1; id <= 3; ++id) {
    const duel::MaterialIndex material =
        Material(duel::MaterialKind::kProgress, id);
    Check(Placement(*state, duel::MaterialKind::kProgress, id).known_to ==
          duel::KnownToPlayer(0));
    Check(EventCount(*state, 0, duel::VisibleEventKind::kMaterialDiscovered,
                     material) == 1);
    Check(EventCount(*state, 1, duel::VisibleEventKind::kMaterialDiscovered,
                     material) == 0);
  }
  CheckRoundTrip(game, *state);
  CheckDeserializeRejected(
      game, *state, [](Json& json) { json["data"]["pending_turn"] = nullptr; });
  CheckDeserializeRejected(game, *state, [](Json& json) {
    json["data"]["materials"][Material(duel::MaterialKind::kProgress, 4)] =
        Json::array({static_cast<int>(duel::Zone::kSelection), 2604, -1,
                     duel::KnownToPlayer(0), 0});
  });
  CheckDeserializeRejected(game, *state, [](Json& json) {
    const auto first = Material(duel::MaterialKind::kProgress, 1);
    const auto second = Material(duel::MaterialKind::kProgress, 2);
    json["data"]["materials"][second][1] = json["data"]["materials"][first][1];
  });
  CheckDeserializeRejected(game, *state, [](Json& json) {
    json["data"]["materials"][Material(duel::MaterialKind::kProgress, 1)][2] =
        0;
  });
  CheckDeserializeRejected(game, *state, [](Json& json) {
    json["data"]["materials"][Material(duel::MaterialKind::kProgress, 1)][4] =
        static_cast<int>(duel::MaterialFlag::kFaceUp);
  });
  CheckRejectedAtomically(
      *state, Action(generated::ActionKind::kChooseProgressTokenFromBox, {4}));

  const auto choose =
      Action(generated::ActionKind::kChooseProgressTokenFromBox, {1});
  state->ApplyAction(choose);
  const auto& chosen = Placement(*state, duel::MaterialKind::kProgress, 1);
  Check(chosen.zone == duel::Zone::kPlayerArea);
  Check(chosen.owner == 0);
  Check(chosen.known_to == duel::kKnownToBoth);
  for (int id : {2, 3}) {
    const auto& returned = Placement(*state, duel::MaterialKind::kProgress, id);
    Check(returned.zone == duel::Zone::kBox);
    Check(returned.known_to == duel::kKnownToNone);
    Check(EventCount(*state, 0, duel::VisibleEventKind::kMaterialDiscovered,
                     Material(duel::MaterialKind::kProgress, id)) == 1);
    Check(EventCount(*state, 1, duel::VisibleEventKind::kMaterialDiscovered,
                     Material(duel::MaterialKind::kProgress, id)) == 0);
  }
  Check(EventCount(*state, 0, duel::VisibleEventKind::kObservedAction,
                   duel::kNoMaterialIndex, choose) == 1);
  Check(EventCount(*state, 1, duel::VisibleEventKind::kPrivateActionOccurred) ==
        1);
  Check(EventCount(*state, 1, duel::VisibleEventKind::kObservedAction,
                   duel::kNoMaterialIndex, choose) == 0);
  Check(EventCount(*state, 1, duel::VisibleEventKind::kMaterialDiscovered,
                   Material(duel::MaterialKind::kProgress, 1)) == 1);
  Check(rules::CivilianScore(testing::DuelFixtureBuilder::Data(*state), 0) ==
        10);
  Check(testing::DuelFixtureBuilder::Data(*state).current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
  Check(ScoreWithWonder(game, 6) == 4);
  CheckRoundTrip(game, *state);
}

void GreatLibraryChanceTransitionRejectsAtomicallyAtCounterLimit() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = TurnBuilder(game, 0, 1);
  PlaceDraftPair(builder);
  PlaceWonder(builder, 6, 0, false);
  PlaceProgressBox(builder, {1, 2});
  builder.SetCoins(0, 10);
  auto state = builder.BuildWithChanceLedger();
  state->ApplyAction(Action(generated::ActionKind::kConstructWonder, {1, 6}));
  testing::DuelFixtureBuilder::SetChanceInvocationCount(
      *state, duel::ChanceScope::kGreatLibrarySelection,
      std::numeric_limits<std::uint32_t>::max());
  CheckRejectedAtomically(*state, 0);
}

void GreatLibraryHandlesSmallAndEmptyBoxesWithoutADeadEnd() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  for (int count = 1; count <= 3; ++count) {
    auto small_builder = TurnBuilder(game, 0, 1);
    PlaceDraftPair(small_builder);
    PlaceWonder(small_builder, 6, 0, false);
    std::vector<int> ids;
    std::vector<open_spiel::Action> expected;
    for (int id = 1; id <= count; ++id) {
      ids.push_back(id);
      expected.push_back(
          Action(generated::ActionKind::kChooseProgressTokenFromBox,
                 {static_cast<std::int16_t>(id)}));
    }
    PlaceProgressBox(small_builder, ids);
    small_builder.SetCoins(0, 10);
    auto small = small_builder.BuildWithChanceLedger();
    small->ApplyAction(Action(generated::ActionKind::kConstructWonder, {1, 6}));
    Check(DriveFirstChanceSlots(*small) == 2 * (count - 1));
    Check(small->LegalActions() == expected);
    CheckRoundTrip(game, *small);
  }

  auto empty_builder = TurnBuilder(game, 0, 1);
  PlaceDraftPair(empty_builder);
  PlaceWonder(empty_builder, 6, 0, false);
  PlaceProgressBox(empty_builder, {});
  empty_builder.SetCoins(0, 10);
  auto empty = empty_builder.BuildWithChanceLedger();
  empty->ApplyAction(Action(generated::ActionKind::kConstructWonder, {1, 6}));
  Check(empty->CurrentPlayer() == 1);
  Check(empty->InvocationCount(duel::ChanceScope::kGreatLibraryBox) == 1);
  Check(empty->InvocationCount(duel::ChanceScope::kGreatLibrarySelection) == 1);
  const auto ledger = empty->ChanceInvocationsSince(0);
  Check(ledger.size() == 2);
  Check(!ledger[0].is_random && !ledger[1].is_random);
}

void GreatLibraryProgressScienceCanWinImmediately() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = TurnBuilder(game, 0, 1);
  PlaceDraftPair(builder);
  PlaceWonder(builder, 6, 0, false);
  for (int id : {13, 14, 15, 16, 52}) {
    PlaceBuilding(builder, id, 0);
  }
  PlaceProgressBox(builder, {4});
  builder.SetCoins(0, 10);
  auto state = builder.Build();
  state->ApplyAction(Action(generated::ActionKind::kConstructWonder, {1, 6}));
  state->ApplyAction(
      Action(generated::ActionKind::kChooseProgressTokenFromBox, {4}));
  Check(state->IsTerminal());
  Check(testing::DuelFixtureBuilder::Data(*state).terminal ==
        duel::TerminalResult{duel::TerminalReason::kScientific, 0});
}

void GreatLibraryPrivateCandidatesRemainInPerfectRecall() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = TurnBuilder(game, 0, 1);
  PlaceDraftPair(builder);
  PlaceWonder(builder, 6, 0, false);
  PlaceProgressBox(builder, {1, 2, 3, 4});
  builder.SetCoins(0, 10);
  auto root = builder.Build();
  root->ApplyAction(Action(generated::ActionKind::kConstructWonder, {1, 6}));
  auto left_base = root->Clone();
  auto right_base = game->DeserializeState(root->Serialize());
  duel::DuelState& left = AsDuel(*left_base);
  duel::DuelState& right = AsDuel(*right_base);
  for (open_spiel::Action action : {0, 0, 0, 0, 0}) {
    left.ApplyAction(action);
  }
  for (open_spiel::Action action : {0, 0, 1, 0, 0}) {
    right.ApplyAction(action);
  }

  Check(left.ObservationString(0) != right.ObservationString(0));
  Check(left.ObservationTensor(0) != right.ObservationTensor(0));
  Check(left.InformationStateString(0) != right.InformationStateString(0));
  Check(left.InformationStateTensor(0) != right.InformationStateTensor(0));
  Check(left.ObservationString(1) == right.ObservationString(1));
  Check(left.ObservationTensor(1) == right.ObservationTensor(1));
  Check(left.InformationStateString(1) == right.InformationStateString(1));
  Check(left.InformationStateTensor(1) == right.InformationStateTensor(1));

  const auto choose =
      Action(generated::ActionKind::kChooseProgressTokenFromBox, {1});
  left.ApplyAction(choose);
  right.ApplyAction(choose);
  for (open_spiel::Player player = 0; player < 2; ++player) {
    Check(left.ObservationString(player) == right.ObservationString(player));
    Check(left.ObservationTensor(player) == right.ObservationTensor(player));
  }
  Check(left.InformationStateString(0) != right.InformationStateString(0));
  Check(left.InformationStateTensor(0) != right.InformationStateTensor(0));
  Check(left.InformationStateString(1) == right.InformationStateString(1));
  Check(left.InformationStateTensor(1) == right.InformationStateTensor(1));
  Check(left.LegalActions() == right.LegalActions());
}

void PiraeusProvidesManufacturedGoodsAndOneExtraTurn() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  testing::DuelFixtureBuilder built(game);
  PlaceWonder(built, 7, 0, true);
  const auto manufactured = Quote(built, duel::MaterialKind::kWonder, 2);
  Check(manufactured.coin_cost == 6);
  Check(manufactured.choice_resources ==
        std::vector<generated::Resource>({generated::Resource::kGlass}));
  const auto papyrus = Quote(built, duel::MaterialKind::kBuilding, 14);
  Check(papyrus.coin_cost == 0);
  Check(papyrus.choice_resources ==
        std::vector<generated::Resource>({generated::Resource::kPapyrus}));
  const auto raw = Quote(built, duel::MaterialKind::kBuilding, 10);
  Check(raw.coin_cost == 2);
  Check(raw.choice_resources ==
        std::vector<generated::Resource>({generated::Resource::kCount}));
  const auto built_state = built.Build();
  CheckRoundTrip(game, *built_state);

  auto builder = TurnBuilder(game, 0, 1);
  PlaceDraftPair(builder);
  PlaceWonder(builder, 7, 0, false);
  builder.SetCoins(0, 8);
  auto state = builder.Build();
  state->ApplyAction(Action(generated::ActionKind::kConstructWonder, {1, 7}));
  Check(testing::DuelFixtureBuilder::Data(*state).current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 0});
  Check(ScoreWithWonder(game, 7) == 2);
  CheckRoundTrip(game, *state);

  auto age_end_builder = TurnBuilder(game, 0, 1);
  age_end_builder
      .SetPlacement({duel::MaterialKind::kBuilding, 1}, Draft(1, 5, 1))
      .SetPlacement({duel::MaterialKind::kBuilding, 24},
                    {duel::Zone::kDraftPool, DraftPosition(2, 5, 5), -1,
                     duel::kKnownToNone, 0});
  PlaceWonder(age_end_builder, 7, 0, false);
  age_end_builder.SetCoins(0, 8);
  auto age_end = age_end_builder.Build();
  age_end->ApplyAction(Action(generated::ActionKind::kConstructWonder, {1, 7}));
  Check(testing::DuelFixtureBuilder::Data(*age_end).current.kind ==
        duel::NodeKind::kSelectStartPlayer);
  CheckRoundTrip(game, *age_end);
}

void HangingGardensGrantsCoinsPointsAndOneExtraTurn() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = TurnBuilder(game, 0, 1);
  PlaceDraftPair(builder);
  PlaceWonder(builder, 8, 0, false);
  builder.SetCoins(0, 8);
  auto state = builder.Build();
  state->ApplyAction(Action(generated::ActionKind::kConstructWonder, {1, 8}));
  const auto& data = testing::DuelFixtureBuilder::Data(*state);
  Check(data.players[0].coins == 6);
  Check(data.current == duel::NodeFrame{duel::NodeKind::kPlayerTurn, 0});
  Check(ScoreWithWonder(game, 8) == 3);
  CheckRoundTrip(game, *state);

  auto age_end_builder = TurnBuilder(game, 0, 1);
  age_end_builder
      .SetPlacement({duel::MaterialKind::kBuilding, 1}, Draft(1, 5, 1))
      .SetPlacement({duel::MaterialKind::kBuilding, 24},
                    {duel::Zone::kDraftPool, DraftPosition(2, 5, 5), -1,
                     duel::kKnownToNone, 0});
  PlaceWonder(age_end_builder, 8, 0, false);
  age_end_builder.SetCoins(0, 8);
  auto age_end = age_end_builder.Build();
  age_end->ApplyAction(Action(generated::ActionKind::kConstructWonder, {1, 8}));
  Check(testing::DuelFixtureBuilder::Data(*age_end).current.kind ==
        duel::NodeKind::kSelectStartPlayer);
  CheckRoundTrip(game, *age_end);
}

int main() {
  PyramidsPaymentFoundationAndVictoryPointsAreExact();
  ColossusMovesBothDirectionsAndCanWinImmediately();
  ColossusPaysDecreeFourteenBeforeAgeChangeOrScoring();
  GreatLighthouseProvidesOneRawResourceOnlyAfterConstruction();
  TempleOfArtemisPaysThenGrantsCoinsAndOneExtraTurn();
  MausoleumSkipsEmptyDiscardAndBuildsOnePublicCandidateForFree();
  MausoleumFreeBuildingPreservesScientificAndMilitaryChains();
  MausoleumCoinBoundClosesAfterBuildingADiscardedYellowCard();
  GreatLibraryUsesTwoChanceScopesAndAPrivateExactChoice();
  GreatLibraryChanceTransitionRejectsAtomicallyAtCounterLimit();
  GreatLibraryHandlesSmallAndEmptyBoxesWithoutADeadEnd();
  GreatLibraryProgressScienceCanWinImmediately();
  GreatLibraryPrivateCandidatesRemainInPerfectRecall();
  PiraeusProvidesManufacturedGoodsAndOneExtraTurn();
  HangingGardensGrantsCoinsPointsAndOneExtraTurn();
}
