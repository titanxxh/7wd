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
  duel::MaterialFlags result = 0;
  for (duel::MaterialFlag flag : flags) {
    result |= static_cast<duel::MaterialFlags>(flag);
  }
  return result;
}

bool HasFlag(const duel::MaterialPlacement& placement,
             duel::MaterialFlag flag) {
  return (placement.flags & static_cast<duel::MaterialFlags>(flag)) != 0;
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

duel::DuelState& AsDuel(open_spiel::State& state) {
  auto* duel_state = dynamic_cast<duel::DuelState*>(&state);
  Check(duel_state != nullptr);
  return *duel_state;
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

std::vector<open_spiel::Action>
Sorted(std::initializer_list<open_spiel::Action> actions) {
  std::vector<open_spiel::Action> result(actions);
  std::sort(result.begin(), result.end());
  return result;
}

std::int16_t DraftPosition(int age, int row, int column) {
  return static_cast<std::int16_t>(age * 1000 + row * 100 + column);
}

duel::MaterialPlacement Draft(int age, int row, int column) {
  return {duel::Zone::kDraftPool, DraftPosition(age, row, column), -1,
          duel::kKnownToBoth, Flags({duel::MaterialFlag::kFaceUp})};
}

duel::MaterialPlacement OwnedWonder(int position, open_spiel::Player player,
                                    bool constructed) {
  return {duel::Zone::kPlayerArea, static_cast<std::int16_t>(position),
          static_cast<std::int8_t>(player), duel::kKnownToBoth,
          constructed ? Flags({duel::MaterialFlag::kFaceUp,
                               duel::MaterialFlag::kConstructed})
                      : Flags({duel::MaterialFlag::kFaceUp})};
}

testing::DuelFixtureBuilder
TurnBuilder(const std::shared_ptr<const open_spiel::Game>& game,
            open_spiel::Player actor = 0) {
  duel::GlobalTracks tracks;
  tracks.age = 1;
  tracks.game_start_player = 0;
  tracks.age_start_player = actor;
  testing::DuelFixtureBuilder builder(game);
  builder.SetCurrent({duel::NodeKind::kPlayerTurn, actor})
      .SetTracks(tracks)
      .SetTerminal({duel::TerminalReason::kNone, open_spiel::kInvalidPlayer})
      .SetCoins(0, 100)
      .SetCoins(1, 100)
      .SetPlacement({duel::MaterialKind::kBuilding, 1}, Draft(1, 5, 1))
      .SetPlacement({duel::MaterialKind::kBuilding, 3}, Draft(1, 5, 3));
  return builder;
}

void PlaceWonder(testing::DuelFixtureBuilder& builder, int id,
                 open_spiel::Player player, int position, bool constructed) {
  builder.SetPlacement(
      {duel::MaterialKind::kWonder, static_cast<std::int16_t>(id)},
      OwnedWonder(position, player, constructed));
}

void PlaceWonderSelection(testing::DuelFixtureBuilder& builder, int id,
                          int position, bool face_up) {
  builder.SetPlacement(
      {duel::MaterialKind::kWonder, static_cast<std::int16_t>(id)},
      {duel::Zone::kSelection, static_cast<std::int16_t>(position), -1,
       face_up ? duel::kKnownToBoth : duel::kKnownToNone,
       face_up ? Flags({duel::MaterialFlag::kFaceUp})
               : duel::MaterialFlags{0}});
}

void PlaceConspiracyDeck(testing::DuelFixtureBuilder& builder) {
  for (int id = 1; id <= 16; ++id) {
    builder.SetPlacement(
        {duel::MaterialKind::kConspiracy, static_cast<std::int16_t>(id)},
        {duel::Zone::kDeck, static_cast<std::int16_t>(17 - id), -1,
         duel::kKnownToNone, 0});
  }
}

void PlaceConspiracy(testing::DuelFixtureBuilder& builder, int id,
                     open_spiel::Player player, duel::MaterialFlags flags = 0) {
  const bool triggered = (flags & static_cast<duel::MaterialFlags>(
                                      duel::MaterialFlag::kTriggered)) != 0;
  if (triggered) {
    flags |= static_cast<duel::MaterialFlags>(duel::MaterialFlag::kFaceUp);
  }
  builder.SetPlacement(
      {duel::MaterialKind::kConspiracy, static_cast<std::int16_t>(id)},
      {duel::Zone::kPlayerArea, static_cast<std::int16_t>(id),
       static_cast<std::int8_t>(player),
       triggered ? duel::kKnownToBoth : duel::KnownToPlayer(player), flags});
}

void PlaceConstructedBuilding(testing::DuelFixtureBuilder& builder, int id,
                              open_spiel::Player player, int position) {
  builder.SetPlacement(
      {duel::MaterialKind::kBuilding, static_cast<std::int16_t>(id)},
      {duel::Zone::kPlayerArea, static_cast<std::int16_t>(position),
       static_cast<std::int8_t>(player), duel::kKnownToBoth,
       Flags({duel::MaterialFlag::kFaceUp, duel::MaterialFlag::kConstructed})});
}

void PlaceDivinityDeck(testing::DuelFixtureBuilder& builder, int type,
                       const std::vector<int>& ids) {
  for (std::size_t index = 0; index < ids.size(); ++index) {
    builder.SetPlacement(
        {duel::MaterialKind::kDivinity, static_cast<std::int16_t>(ids[index])},
        {duel::Zone::kDeck,
         static_cast<std::int16_t>(type * 10 + ids.size() - index), -1,
         duel::kKnownToNone, 0});
  }
}

void PlaceProgressBox(testing::DuelFixtureBuilder& builder,
                      const std::vector<int>& box_ids) {
  for (int id = 1; id <= 15; ++id) {
    const bool in_box =
        std::find(box_ids.begin(), box_ids.end(), id) != box_ids.end();
    builder.SetPlacement(
        {duel::MaterialKind::kProgress, static_cast<std::int16_t>(id)},
        in_box ? duel::MaterialPlacement{duel::Zone::kBox, 0, -1,
                                         duel::kKnownToNone, 0}
               : duel::MaterialPlacement{duel::Zone::kDeck,
                                         static_cast<std::int16_t>(id), -1,
                                         duel::kKnownToNone, 0});
  }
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
  const auto actions = state.LegalActions();
  Check(!actions.empty());
  Check(std::is_sorted(actions.begin(), actions.end()));
  Check(std::adjacent_find(actions.begin(), actions.end()) == actions.end());
  for (open_spiel::Action action : actions) {
    auto child = state.Clone();
    child->ApplyAction(action);
  }
}

struct ExpectedSpielError {};

void ThrowSpielError(const std::string&) { throw ExpectedSpielError{}; }
void AbortSpielError(const std::string&) { std::abort(); }

template <typename Operation> void ExpectSpielError(Operation operation) {
  open_spiel::SetErrorHandler(ThrowSpielError);
  bool rejected = false;
  try {
    operation();
  } catch (const ExpectedSpielError&) {
    rejected = true;
  }
  open_spiel::SetErrorHandler(AbortSpielError);
  Check(rejected);
}

void CheckRejectedAtomically(duel::DuelState& state,
                             open_spiel::Action action) {
  const std::string serialized = state.Serialize();
  const auto history = state.FullHistory();
  const auto legal = state.LegalActions();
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
  Check(state.LegalActions() == legal);
  Check(state.MoveNumber() == move_number);
  if (ledger_enabled)
    Check(state.ChanceInvocationsSince(0) == ledger);
  for (open_spiel::Player player = 0; player < 2; ++player) {
    Check(state.ObservationString(player) == observations[player]);
    Check(state.InformationStateString(player) == information_states[player]);
    Check(state.ObservationTensor(player) == observation_tensors[player]);
    Check(state.InformationStateTensor(player) ==
          information_state_tensors[player]);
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

void CuriaSelectionIsPrivateOrderedAndResumesDraft() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  testing::DuelFixtureBuilder builder(game);
  builder.SetCurrent({duel::NodeKind::kSelectWonder, 0})
      .SetTerminal({duel::TerminalReason::kNone, open_spiel::kInvalidPlayer});
  PlaceWonderSelection(builder, 13, 4, true);
  PlaceWonderSelection(builder, 1, 3, true);
  PlaceConspiracyDeck(builder);
  auto state = builder.BuildWithChanceLedger();
  state->ApplyAction(Action(generated::ActionKind::kSelectWonder, {13}));

  Check(testing::DuelFixtureBuilder::Data(*state).current ==
        duel::NodeFrame{
            duel::NodeKind::kChooseConspiracy, 0,
            duel::MaterialNodeSource(Material(duel::MaterialKind::kWonder, 13))});
  Check(state->ChanceInvocationsSince(0).empty());
  Check(state->LegalActions() ==
        Sorted({Action(generated::ActionKind::kChooseConspiracy, {1}),
                Action(generated::ActionKind::kChooseConspiracy, {2})}));
  for (int id : {1, 2}) {
    const auto& candidate =
        Placement(*state, duel::MaterialKind::kConspiracy, id);
    Check(candidate.zone == duel::Zone::kSelection);
    Check(candidate.position == 1303 - id);
    Check(candidate.known_to == duel::KnownToPlayer(0));
    Check(candidate.flags == 0);
    Check(EventCount(*state, 0, duel::VisibleEventKind::kMaterialDiscovered,
                     Material(duel::MaterialKind::kConspiracy, id)) == 1);
    Check(EventCount(*state, 1, duel::VisibleEventKind::kMaterialDiscovered,
                     Material(duel::MaterialKind::kConspiracy, id)) == 0);
  }
  CheckRoundTrip(game, *state);
  CheckLegalActionsExecutable(*state);
  CheckRejectedAtomically(
      *state, Action(generated::ActionKind::kChooseConspiracy, {3}));

  auto left_base = state->Clone();
  auto right_base = state->Clone();
  auto& left = AsDuel(*left_base);
  auto& right = AsDuel(*right_base);
  left.ApplyAction(Action(generated::ActionKind::kChooseConspiracy, {1}));
  right.ApplyAction(Action(generated::ActionKind::kChooseConspiracy, {2}));
  Check(testing::DuelFixtureBuilder::Data(left).current ==
        duel::NodeFrame{
            duel::NodeKind::kChooseConspireRemnantPosition, 0,
            duel::MaterialNodeSource(Material(duel::MaterialKind::kWonder, 13))});
  Check(left.LegalActions() ==
        Sorted(
            {Action(generated::ActionKind::kChooseConspireRemnantPosition, {0}),
             Action(generated::ActionKind::kChooseConspireRemnantPosition,
                    {1})}));
  Check(left.ObservationString(0) != right.ObservationString(0));
  Check(left.InformationStateString(0) != right.InformationStateString(0));
  Check(left.ObservationTensor(0) != right.ObservationTensor(0));
  Check(left.InformationStateTensor(0) != right.InformationStateTensor(0));
  Check(left.ObservationString(1) == right.ObservationString(1));
  Check(left.InformationStateString(1) == right.InformationStateString(1));
  Check(left.ObservationTensor(1) == right.ObservationTensor(1));
  Check(left.InformationStateTensor(1) == right.InformationStateTensor(1));
  Check(left.LegalActions() == right.LegalActions());
  CheckRoundTrip(game, left);
  CheckLegalActionsExecutable(left);
  CheckRejectedAtomically(
      left, Action(generated::ActionKind::kChooseConspiracy, {1}));

  const auto return_top =
      Action(generated::ActionKind::kChooseConspireRemnantPosition, {1});
  left.ApplyAction(return_top);
  right.ApplyAction(return_top);
  Check(testing::DuelFixtureBuilder::Data(left).current ==
        duel::NodeFrame{duel::NodeKind::kSelectWonder, 1});
  Check(Placement(left, duel::MaterialKind::kConspiracy, 2).position == 15);
  Check(Placement(right, duel::MaterialKind::kConspiracy, 1).position == 15);
  Check(Placement(left, duel::MaterialKind::kConspiracy, 1).zone ==
        duel::Zone::kPlayerArea);
  Check(Placement(left, duel::MaterialKind::kConspiracy, 1).known_to ==
        duel::KnownToPlayer(0));
  Check(left.ObservationString(1) == right.ObservationString(1));
  Check(left.InformationStateString(1) == right.InformationStateString(1));
  Check(left.ObservationTensor(1) == right.ObservationTensor(1));
  Check(left.InformationStateTensor(1) == right.InformationStateTensor(1));
  Check(left.LegalActions() == right.LegalActions());
  Check(EventCount(left, 0, duel::VisibleEventKind::kObservedAction,
                   duel::kNoMaterialIndex, return_top) == 1);
  Check(EventCount(left, 1, duel::VisibleEventKind::kObservedAction,
                   duel::kNoMaterialIndex, return_top) == 1);

  auto bottom_base = state->Clone();
  auto& bottom = AsDuel(*bottom_base);
  bottom.ApplyAction(Action(generated::ActionKind::kChooseConspiracy, {1}));
  bottom.ApplyAction(
      Action(generated::ActionKind::kChooseConspireRemnantPosition, {0}));
  Check(Placement(bottom, duel::MaterialKind::kConspiracy, 2).position == 1);
  Check(Placement(bottom, duel::MaterialKind::kConspiracy, 3).position == 15);
}

void SelectionContinuationsRequireTheSameActor() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  testing::DuelFixtureBuilder curia(game);
  curia.SetCurrent(
           {duel::NodeKind::kChooseConspiracy, 0,
            duel::MaterialNodeSource(Material(duel::MaterialKind::kWonder, 13))})
      .SetPending({{duel::NodeKind::kSelectWonder, 1}})
      .SetTerminal({duel::TerminalReason::kNone, open_spiel::kInvalidPlayer})
      .SetPlacement(
          {duel::MaterialKind::kConspiracy, 1},
          {duel::Zone::kSelection, 1302, -1, duel::KnownToPlayer(0), 0})
      .SetPlacement(
          {duel::MaterialKind::kConspiracy, 2},
          {duel::Zone::kSelection, 1301, -1, duel::KnownToPlayer(0), 0});
  ExpectSpielError([&] { curia.Build(); });

  testing::DuelFixtureBuilder remnant(game);
  remnant.SetCurrent(
             {duel::NodeKind::kChooseConspireRemnantPosition, 0,
              duel::MaterialNodeSource(
                  Material(duel::MaterialKind::kWonder, 13))})
      .SetPending({{duel::NodeKind::kSelectWonder, 1}})
      .SetTerminal({duel::TerminalReason::kNone, open_spiel::kInvalidPlayer})
      .SetPlacement(
          {duel::MaterialKind::kConspiracy, 1},
          {duel::Zone::kSelection, 1301, -1, duel::KnownToPlayer(0), 0});
  ExpectSpielError([&] { remnant.Build(); });

  testing::DuelFixtureBuilder knossos(game);
  knossos.SetCurrent(
              {duel::NodeKind::kPlaceInfluence, 0,
               duel::MaterialNodeSource(
                   Material(duel::MaterialKind::kWonder, 14))})
      .SetPending({{duel::NodeKind::kSelectWonder, 1}})
      .SetTerminal({duel::TerminalReason::kNone, open_spiel::kInvalidPlayer});
  ExpectSpielError([&] { knossos.Build(); });
}

void CuriaAutomaticSelectionWaitsForItsPrivateChain() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  testing::DuelFixtureBuilder builder(game);
  builder.SetCurrent({duel::NodeKind::kSelectWonder, 1})
      .SetTerminal({duel::TerminalReason::kNone, open_spiel::kInvalidPlayer});
  PlaceWonder(builder, 2, 0, 1, false);
  PlaceWonder(builder, 3, 1, 1, false);
  PlaceWonderSelection(builder, 4, 4, true);
  PlaceWonderSelection(builder, 13, 3, true);
  for (int id = 5; id <= 8; ++id) {
    PlaceWonderSelection(builder, id, id, false);
  }
  PlaceConspiracyDeck(builder);
  auto state = builder.BuildWithChanceLedger();
  state->ApplyAction(Action(generated::ActionKind::kSelectWonder, {4}));
  Check(Placement(*state, duel::MaterialKind::kWonder, 13).owner == 0);
  Check(testing::DuelFixtureBuilder::Data(*state).current ==
        duel::NodeFrame{
            duel::NodeKind::kChooseConspiracy, 0,
            duel::MaterialNodeSource(Material(duel::MaterialKind::kWonder, 13))});
  Check(Placement(*state, duel::MaterialKind::kWonder, 5).known_to ==
        duel::kKnownToNone);
  state->ApplyAction(Action(generated::ActionKind::kChooseConspiracy, {1}));
  state->ApplyAction(
      Action(generated::ActionKind::kChooseConspireRemnantPosition, {1}));
  Check(testing::DuelFixtureBuilder::Data(*state).current ==
        duel::NodeFrame{duel::NodeKind::kSelectWonder, 1});
  for (int id = 5; id <= 8; ++id) {
    Check(Placement(*state, duel::MaterialKind::kWonder, id).known_to ==
          duel::kKnownToBoth);
    Check(HasFlag(Placement(*state, duel::MaterialKind::kWonder, id),
                  duel::MaterialFlag::kFaceUp));
  }
  Check(state->ChanceInvocationsSince(0).empty());
  CheckRoundTrip(game, *state);
}

void ConsecutiveSpecialWondersWorkInTheSecondDraftRound() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  for (const auto& [manual, automatic] :
       std::array<std::array<int, 2>, 2>{{{{13, 14}}, {{14, 13}}}}) {
    auto builder = TurnBuilder(game);
    builder.SetCurrent({duel::NodeKind::kSelectWonder, 0});
    for (int id = 1; id <= 6; ++id) {
      PlaceWonder(builder, id, (id - 1) % 2, (id + 1) / 2, false);
    }
    PlaceWonderSelection(builder, manual, 2, true);
    PlaceWonderSelection(builder, automatic, 1, true);
    PlaceConspiracyDeck(builder);
    auto state = builder.Build();
    state->ApplyAction(Action(generated::ActionKind::kSelectWonder,
                              {static_cast<std::int16_t>(manual)}));
    if (manual == 13) {
      state->ApplyAction(Action(generated::ActionKind::kChooseConspiracy, {1}));
      state->ApplyAction(
          Action(generated::ActionKind::kChooseConspireRemnantPosition, {1}));
    } else {
      state->ApplyAction(Action(generated::ActionKind::kSkipMoveInfluence));
    }
    Check(Placement(*state, duel::MaterialKind::kWonder, automatic).owner == 1);
    Check(testing::DuelFixtureBuilder::Data(*state).current ==
          (automatic == 13
               ? duel::NodeFrame{
                     duel::NodeKind::kChooseConspiracy, 1,
                     duel::MaterialNodeSource(
                         Material(duel::MaterialKind::kWonder, 13))}
               : duel::NodeFrame{
                     duel::NodeKind::kPlaceInfluence, 1,
                     duel::MaterialNodeSource(
                         Material(duel::MaterialKind::kWonder, 14))}));
    if (automatic == 13) {
      state->ApplyAction(Action(generated::ActionKind::kChooseConspiracy, {1}));
      state->ApplyAction(
          Action(generated::ActionKind::kChooseConspireRemnantPosition, {1}));
    } else {
      state->ApplyAction(Action(generated::ActionKind::kSkipMoveInfluence));
    }
    const auto& data = testing::DuelFixtureBuilder::Data(*state);
    Check(data.tracks.age == 1);
    Check(data.current == duel::NodeFrame{duel::NodeKind::kPlayerTurn, 0});
    Check(data.pending.empty());
    CheckRoundTrip(game, *state);
  }
}

void CuriaConstructionOffersOnlyOwnedUnpreparedConspiracies() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = TurnBuilder(game);
  PlaceWonder(builder, 13, 0, 1, false);
  PlaceConspiracy(builder, 1, 0);
  PlaceConspiracy(builder, 2, 0, Flags({duel::MaterialFlag::kPrepared}));
  PlaceConspiracy(builder, 3, 1);
  PlaceConspiracy(builder, 4, 0, Flags({duel::MaterialFlag::kTriggered}));
  auto state = builder.Build();
  state->ApplyAction(Action(generated::ActionKind::kConstructWonder, {1, 13}));
  Check(testing::DuelFixtureBuilder::Data(*state).current ==
        duel::NodeFrame{
            duel::NodeKind::kTriggerUnpreparedConspiracy, 0,
            duel::MaterialNodeSource(Material(duel::MaterialKind::kWonder, 13))});
  Check(state->LegalActions() ==
        Sorted(
            {Action(generated::ActionKind::kTriggerConspiracy, {1}),
             Action(generated::ActionKind::kSkipTriggerUnpreparedConspiracy)}));
  Check(testing::DuelFixtureBuilder::Data(*state).players[0].coins == 96);
  CheckRoundTrip(game, *state);
  CheckLegalActionsExecutable(*state);
  CheckRejectedAtomically(
      *state, Action(generated::ActionKind::kTriggerConspiracy, {2}));
  CheckRejectedAtomically(
      *state, Action(generated::ActionKind::kTriggerConspiracy, {4}));

  auto skipped_base = state->Clone();
  auto& skipped = AsDuel(*skipped_base);
  skipped.ApplyAction(
      Action(generated::ActionKind::kSkipTriggerUnpreparedConspiracy));
  const auto& skipped_data = testing::DuelFixtureBuilder::Data(skipped);
  Check(skipped_data.current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 0});
  Check(skipped_data.may_trigger_prepared_conspiracy);
  const auto skipped_actions = skipped.LegalActions();
  Check(std::find(
            skipped_actions.begin(), skipped_actions.end(),
            Action(generated::ActionKind::kTriggerConspiracy, {2})) !=
        skipped_actions.end());

  const auto trigger = Action(generated::ActionKind::kTriggerConspiracy, {1});
  state->ApplyAction(trigger);
  const auto& conspiracy =
      Placement(*state, duel::MaterialKind::kConspiracy, 1);
  Check(conspiracy.known_to == duel::kKnownToBoth);
  Check(HasFlag(conspiracy, duel::MaterialFlag::kFaceUp));
  Check(HasFlag(conspiracy, duel::MaterialFlag::kTriggered));
  const auto& triggered_data = testing::DuelFixtureBuilder::Data(*state);
  Check(triggered_data.current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 0});
  Check(triggered_data.may_trigger_prepared_conspiracy);
  for (open_spiel::Player viewer = 0; viewer < 2; ++viewer) {
    Check(EventCount(*state, viewer,
                     duel::VisibleEventKind::kMaterialDiscovered,
                     Material(duel::MaterialKind::kConspiracy, 1)) == 1);
  }

  auto no_candidate_builder = TurnBuilder(game);
  PlaceWonder(no_candidate_builder, 13, 0, 1, false);
  PlaceConspiracy(no_candidate_builder, 1, 0,
                  Flags({duel::MaterialFlag::kPrepared}));
  PlaceConspiracy(no_candidate_builder, 2, 0,
                  Flags({duel::MaterialFlag::kTriggered}));
  auto no_candidate = no_candidate_builder.Build();
  no_candidate->ApplyAction(
      Action(generated::ActionKind::kConstructWonder, {1, 13}));
  const auto& no_candidate_data =
      testing::DuelFixtureBuilder::Data(*no_candidate);
  Check(no_candidate_data.current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 0});
  Check(no_candidate_data.may_trigger_prepared_conspiracy);
  Check(!no_candidate_data.pending_turn.has_value());
}

void KnossosSelectionSupportsPlaceSkipAndAutomaticAcquisition() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  testing::DuelFixtureBuilder builder(game);
  builder.SetCurrent({duel::NodeKind::kSelectWonder, 0})
      .SetTerminal({duel::TerminalReason::kNone, open_spiel::kInvalidPlayer});
  PlaceWonderSelection(builder, 14, 4, true);
  PlaceWonderSelection(builder, 1, 3, true);
  auto state = builder.Build();
  state->ApplyAction(Action(generated::ActionKind::kSelectWonder, {14}));
  Check(testing::DuelFixtureBuilder::Data(*state).current ==
        duel::NodeFrame{
            duel::NodeKind::kPlaceInfluence, 0,
            duel::MaterialNodeSource(Material(duel::MaterialKind::kWonder, 14))});
  std::vector<open_spiel::Action> place_actions{
      Action(generated::ActionKind::kSkipMoveInfluence)};
  for (int chamber = 1; chamber <= 6; ++chamber) {
    place_actions.push_back(Action(generated::ActionKind::kPlaceInfluence,
                                   {static_cast<std::int16_t>(chamber)}));
  }
  std::sort(place_actions.begin(), place_actions.end());
  Check(state->LegalActions() == place_actions);
  CheckRoundTrip(game, *state);
  CheckLegalActionsExecutable(*state);
  CheckRejectedAtomically(
      *state, Action(generated::ActionKind::kMoveInfluence, {1, 2}));

  auto skipped_base = state->Clone();
  auto& skipped = AsDuel(*skipped_base);
  skipped.ApplyAction(Action(generated::ActionKind::kSkipMoveInfluence));
  Check(testing::DuelFixtureBuilder::Data(skipped).current ==
        duel::NodeFrame{duel::NodeKind::kSelectWonder, 1});
  state->ApplyAction(Action(generated::ActionKind::kPlaceInfluence, {3}));
  const auto& placed = testing::DuelFixtureBuilder::Data(*state);
  Check(placed.senate_influence[0][2] == 1);
  Check(placed.senate_reserve[0] == 11);
  Check(placed.current == duel::NodeFrame{duel::NodeKind::kSelectWonder, 1});

  testing::DuelFixtureBuilder empty_reserve(game);
  empty_reserve.SetCurrent({duel::NodeKind::kSelectWonder, 0})
      .SetTerminal({duel::TerminalReason::kNone, open_spiel::kInvalidPlayer})
      .SetSenate(0, {2, 2, 2, 2, 2, 2}, 0);
  PlaceWonderSelection(empty_reserve, 14, 4, true);
  PlaceWonderSelection(empty_reserve, 1, 3, true);
  auto no_reserve = empty_reserve.Build();
  no_reserve->ApplyAction(Action(generated::ActionKind::kSelectWonder, {14}));
  Check(testing::DuelFixtureBuilder::Data(*no_reserve).current ==
        duel::NodeFrame{duel::NodeKind::kSelectWonder, 1});

  testing::DuelFixtureBuilder automatic(game);
  automatic.SetCurrent({duel::NodeKind::kSelectWonder, 1})
      .SetTerminal({duel::TerminalReason::kNone, open_spiel::kInvalidPlayer});
  PlaceWonder(automatic, 2, 0, 1, false);
  PlaceWonder(automatic, 3, 1, 1, false);
  PlaceWonderSelection(automatic, 4, 4, true);
  PlaceWonderSelection(automatic, 14, 3, true);
  for (int id = 5; id <= 8; ++id) {
    PlaceWonderSelection(automatic, id, id, false);
  }
  auto auto_state = automatic.Build();
  auto_state->ApplyAction(Action(generated::ActionKind::kSelectWonder, {4}));
  Check(Placement(*auto_state, duel::MaterialKind::kWonder, 14).owner == 0);
  Check(testing::DuelFixtureBuilder::Data(*auto_state).current ==
        duel::NodeFrame{
            duel::NodeKind::kPlaceInfluence, 0,
            duel::MaterialNodeSource(Material(duel::MaterialKind::kWonder, 14))});
  auto_state->ApplyAction(Action(generated::ActionKind::kSkipMoveInfluence));
  Check(testing::DuelFixtureBuilder::Data(*auto_state).current ==
        duel::NodeFrame{duel::NodeKind::kSelectWonder, 1});
}

void KnossosConstructionPlacesThenMovesAdjacentInfluence() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = TurnBuilder(game);
  PlaceWonder(builder, 14, 0, 1, false);
  builder.SetSenate(0, {1, 0, 0, 0, 0, 0}, 11);
  auto state = builder.Build();
  state->ApplyAction(Action(generated::ActionKind::kConstructWonder, {1, 14}));
  Check(testing::DuelFixtureBuilder::Data(*state).current ==
        duel::NodeFrame{
            duel::NodeKind::kPlaceInfluence, 0,
            duel::MaterialNodeSource(Material(duel::MaterialKind::kWonder, 14))});

  auto skipped_base = state->Clone();
  auto& skipped = AsDuel(*skipped_base);
  skipped.ApplyAction(Action(generated::ActionKind::kSkipMoveInfluence));
  Check(testing::DuelFixtureBuilder::Data(skipped).current ==
        duel::NodeFrame{
            duel::NodeKind::kMoveInfluence, 0,
            duel::MaterialNodeSource(Material(duel::MaterialKind::kWonder, 14))});
  skipped.ApplyAction(Action(generated::ActionKind::kSkipMoveInfluence));
  Check(testing::DuelFixtureBuilder::Data(skipped).current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});

  state->ApplyAction(Action(generated::ActionKind::kPlaceInfluence, {3}));
  Check(testing::DuelFixtureBuilder::Data(*state).current ==
        duel::NodeFrame{
            duel::NodeKind::kMoveInfluence, 0,
            duel::MaterialNodeSource(Material(duel::MaterialKind::kWonder, 14))});
  Check(state->LegalActions() ==
        Sorted({Action(generated::ActionKind::kMoveInfluence, {1, 2}),
                Action(generated::ActionKind::kMoveInfluence, {3, 2}),
                Action(generated::ActionKind::kMoveInfluence, {3, 4}),
                Action(generated::ActionKind::kSkipMoveInfluence)}));
  CheckRoundTrip(game, *state);
  CheckLegalActionsExecutable(*state);
  CheckRejectedAtomically(
      *state, Action(generated::ActionKind::kMoveInfluence, {2, 1}));
  state->ApplyAction(Action(generated::ActionKind::kMoveInfluence, {3, 4}));
  const auto& moved = testing::DuelFixtureBuilder::Data(*state);
  Check(moved.senate_influence[0] ==
        std::array<std::uint8_t, 6>{1, 0, 0, 1, 0, 0});
  Check(moved.senate_reserve[0] == 10);
  Check(moved.current == duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});

  auto no_cube_builder = TurnBuilder(game);
  PlaceWonder(no_cube_builder, 14, 0, 1, false);
  auto no_cube = no_cube_builder.Build();
  no_cube->ApplyAction(
      Action(generated::ActionKind::kConstructWonder, {1, 14}));
  no_cube->ApplyAction(Action(generated::ActionKind::kSkipMoveInfluence));
  Check(testing::DuelFixtureBuilder::Data(*no_cube).current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
}

void KnossosControlRevealsTheDecreePublicly() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = TurnBuilder(game);
  PlaceWonder(builder, 14, 0, 1, false);
  builder.SetPlacement({duel::MaterialKind::kDecree, 1},
                       {duel::Zone::kBoard, 31, -1, duel::kKnownToNone, 0});
  auto state = builder.Build();
  state->ApplyAction(Action(generated::ActionKind::kConstructWonder, {1, 14}));
  state->ApplyAction(Action(generated::ActionKind::kPlaceInfluence, {3}));
  const auto& decree = Placement(*state, duel::MaterialKind::kDecree, 1);
  Check(decree.known_to == duel::kKnownToBoth);
  Check(HasFlag(decree, duel::MaterialFlag::kFaceUp));
  for (open_spiel::Player viewer = 0; viewer < 2; ++viewer) {
    Check(EventCount(*state, viewer,
                     duel::VisibleEventKind::kMaterialDiscovered,
                     Material(duel::MaterialKind::kDecree, 1)) == 1);
  }
  CheckRoundTrip(game, *state);
}

void KnossosPoliticalVictoryStopsBeforeMove() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = TurnBuilder(game);
  PlaceWonder(builder, 14, 0, 1, false);
  builder.SetSenate(0, {1, 1, 1, 1, 1, 0}, 7)
      .SetSenate(1, {0, 0, 0, 0, 0, 0}, 12);
  auto state = builder.Build();
  state->ApplyAction(Action(generated::ActionKind::kConstructWonder, {1, 14}));
  state->ApplyAction(Action(generated::ActionKind::kPlaceInfluence, {6}));
  Check(state->IsTerminal());
  Check(testing::DuelFixtureBuilder::Data(*state).terminal ==
        duel::TerminalResult{duel::TerminalReason::kPolitical, 0});
  Check(state->LegalActions().empty());
  CheckRoundTrip(game, *state);
}

void SanctuaryCostAppliesGateThenDiscountsThenFloor() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  testing::DuelFixtureBuilder built_builder(game);
  PlaceWonder(built_builder, 15, 0, 1, true);
  auto built = built_builder.Build();
  const auto& built_data = testing::DuelFixtureBuilder::Data(*built);
  for (int printed = 3; printed <= 8; ++printed) {
    Check(rules::PantheonActivationCost(built_data, 0, printed, false, 0) ==
          printed - 2);
    Check(rules::PantheonActivationCost(built_data, 0, printed, true, 0) ==
          printed * 2 - 2);
    for (int offering : {2, 3, 4, 5, 6, 7, 9}) {
      Check(rules::PantheonActivationCost(built_data, 0, printed, false,
                                          offering) ==
            std::max(0, printed - 2 - offering));
      Check(rules::PantheonActivationCost(built_data, 0, printed, true,
                                          offering) ==
            std::max(0, printed * 2 - 2 - offering));
    }
  }
  Check(rules::PantheonActivationCost(built_data, 0, 5, true, 3) == 5);
  Check(rules::PantheonActivationCost(built_data, 0, 2, false, 0) == 0);
  Check(rules::PantheonActivationCost(built_data, 0, 1, false, 3) == 0);
  Check(rules::PantheonActivationCost(built_data, 1, 5, false, 0) == 5);

  testing::DuelFixtureBuilder unbuilt_builder(game);
  PlaceWonder(unbuilt_builder, 15, 0, 1, false);
  auto unbuilt = unbuilt_builder.Build();
  Check(rules::PantheonActivationCost(
            testing::DuelFixtureBuilder::Data(*unbuilt), 0, 5, false, 0) == 5);

  testing::DuelFixtureBuilder removed_builder(game);
  removed_builder.SetPlacement({duel::MaterialKind::kWonder, 15},
                               {duel::Zone::kBox, 0, -1, duel::kKnownToBoth,
                                Flags({duel::MaterialFlag::kFaceUp})});
  auto removed = removed_builder.Build();
  Check(rules::PantheonActivationCost(
            testing::DuelFixtureBuilder::Data(*removed), 0, 5, false, 0) == 5);

  auto turn_builder = TurnBuilder(game);
  PlaceWonder(turn_builder, 15, 0, 1, false);
  auto turn = turn_builder.Build();
  turn->ApplyAction(Action(generated::ActionKind::kConstructWonder, {1, 15}));
  Check(testing::DuelFixtureBuilder::Data(*turn).current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 0});

  auto age_end_builder = TurnBuilder(game);
  PlaceWonder(age_end_builder, 15, 0, 1, false);
  age_end_builder.SetPlacement(
      {duel::MaterialKind::kBuilding, 3},
      {duel::Zone::kBox, 0, -1, duel::kKnownToNone, 0});
  auto age_end = age_end_builder.Build();
  age_end->ApplyAction(
      Action(generated::ActionKind::kConstructWonder, {1, 15}));
  const auto& age_end_data = testing::DuelFixtureBuilder::Data(*age_end);
  Check(age_end_data.tracks.age == 2);
  Check(age_end_data.current.kind == duel::NodeKind::kSelectStartPlayer);
  CheckRoundTrip(game, *age_end);
}

std::unique_ptr<duel::DuelState>
DivineTheaterRoot(const std::shared_ptr<const open_spiel::Game>& game) {
  auto builder = TurnBuilder(game);
  PlaceWonder(builder, 16, 0, 1, false);
  PlaceDivinityDeck(builder, 1, {2});
  PlaceDivinityDeck(builder, 2, {4, 5});
  PlaceDivinityDeck(builder, 3, {7, 8, 9});
  builder.SetPlacement({duel::MaterialKind::kDivinity, 16},
                       {duel::Zone::kDeck, 61, -1, duel::kKnownToNone, 0});
  for (int id = 1; id <= 3; ++id) {
    builder.SetPlacement(
        {duel::MaterialKind::kOffering, static_cast<std::int16_t>(id)},
        {duel::Zone::kPlayerArea, static_cast<std::int16_t>(id), 0,
         duel::kKnownToBoth, Flags({duel::MaterialFlag::kFaceUp})});
  }
  auto state = builder.Build();
  state->ApplyAction(Action(generated::ActionKind::kConstructWonder, {1, 16}));
  return state;
}

void DivineTheaterUsesOnlyNonemptyDecksAndPublicOrder() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto root = DivineTheaterRoot(game);
  Check(testing::DuelFixtureBuilder::Data(*root).current ==
        duel::NodeFrame{
            duel::NodeKind::kChooseDivinityDeck, 0,
            duel::MaterialNodeSource(Material(duel::MaterialKind::kWonder, 16))});
  Check(root->LegalActions() ==
        Sorted({Action(generated::ActionKind::kChooseDivinityDeck, {1}),
                Action(generated::ActionKind::kChooseDivinityDeck, {2}),
                Action(generated::ActionKind::kChooseDivinityDeck, {3})}));
  const auto& root_data = testing::DuelFixtureBuilder::Data(*root);
  Check(rules::CivilianScore(root_data, 0) - root_data.players[0].coins / 3 ==
        2);
  CheckRoundTrip(game, *root);
  CheckLegalActionsExecutable(*root);
  CheckRejectedAtomically(
      *root, Action(generated::ActionKind::kChooseDivinityDeck, {4}));

  const std::array<std::vector<int>, 3> decks{{{2}, {4, 5}, {7, 8, 9}}};
  const std::array<std::size_t, 3> action_counts{{1, 2, 6}};
  for (int type = 1; type <= 3; ++type) {
    auto candidate_base = root->Clone();
    auto& candidates = AsDuel(*candidate_base);
    candidates.ApplyAction(Action(generated::ActionKind::kChooseDivinityDeck,
                                  {static_cast<std::int16_t>(type)}));
    Check(testing::DuelFixtureBuilder::Data(candidates).current ==
          duel::NodeFrame{
              duel::NodeKind::kChooseDivinityFromDeck, 0,
              duel::MaterialNodeSource(
                  Material(duel::MaterialKind::kWonder, 16))});
    Check(candidates.LegalActions().size() == action_counts[type - 1]);
    for (std::size_t index = 0; index < decks[type - 1].size(); ++index) {
      const int id = decks[type - 1][index];
      const auto& candidate =
          Placement(candidates, duel::MaterialKind::kDivinity, id);
      Check(candidate.zone == duel::Zone::kSelection);
      Check(candidate.position ==
            1600 + static_cast<int>(decks[type - 1].size() - index));
      Check(candidate.known_to == duel::kKnownToBoth);
      Check(HasFlag(candidate, duel::MaterialFlag::kFaceUp));
      for (open_spiel::Player viewer = 0; viewer < 2; ++viewer) {
        Check(EventCount(candidates, viewer,
                         duel::VisibleEventKind::kMaterialDiscovered,
                         Material(duel::MaterialKind::kDivinity, id)) == 1);
      }
    }
    CheckRoundTrip(game, candidates);
    CheckLegalActionsExecutable(candidates);
  }

  auto two_base = root->Clone();
  auto& two = AsDuel(*two_base);
  two.ApplyAction(Action(generated::ActionKind::kChooseDivinityDeck, {2}));
  CheckRejectedAtomically(
      two, Action(generated::ActionKind::kChooseDivinityFromDeck, {4, 5}));

  auto three_base = root->Clone();
  auto& three = AsDuel(*three_base);
  three.ApplyAction(Action(generated::ActionKind::kChooseDivinityDeck, {3}));
  auto top_eight_base = three.Clone();
  auto top_nine_base = three.Clone();
  auto& top_eight = AsDuel(*top_eight_base);
  auto& top_nine = AsDuel(*top_nine_base);
  top_eight.ApplyAction(
      Action(generated::ActionKind::kChooseDivinityFromDeck, {7, 8}));
  top_nine.ApplyAction(
      Action(generated::ActionKind::kChooseDivinityFromDeck, {7, 9}));
  for (open_spiel::Player viewer = 0; viewer < 2; ++viewer) {
    Check(top_eight.ObservationString(viewer) !=
          top_nine.ObservationString(viewer));
    Check(top_eight.InformationStateString(viewer) !=
          top_nine.InformationStateString(viewer));
    Check(top_eight.ObservationTensor(viewer) !=
          top_nine.ObservationTensor(viewer));
    Check(top_eight.InformationStateTensor(viewer) !=
          top_nine.InformationStateTensor(viewer));
  }
  CheckRejectedAtomically(
      three, Action(generated::ActionKind::kChooseDivinityFromDeck, {4}));
  CheckRejectedAtomically(
      three, Action(generated::ActionKind::kChooseDivinityFromDeck, {7}));
  CheckRejectedAtomically(
      three, Action(generated::ActionKind::kChooseDivinityFromDeck, {4, 5}));
  const int coins_before =
      testing::DuelFixtureBuilder::Data(three).players[0].coins;
  const std::array<duel::MaterialPlacement, 3> offerings_before{{
      Placement(three, duel::MaterialKind::kOffering, 1),
      Placement(three, duel::MaterialKind::kOffering, 2),
      Placement(three, duel::MaterialKind::kOffering, 3),
  }};
  const auto choose =
      Action(generated::ActionKind::kChooseDivinityFromDeck, {7, 9});
  three.ApplyAction(choose);
  const auto& selected = Placement(three, duel::MaterialKind::kDivinity, 7);
  Check(selected.zone == duel::Zone::kPlayerArea);
  Check(selected.owner == 0);
  Check(selected.known_to == duel::kKnownToBoth);
  Check(Placement(three, duel::MaterialKind::kDivinity, 9).position >
        Placement(three, duel::MaterialKind::kDivinity, 8).position);
  for (int id : {8, 9}) {
    const auto& returned = Placement(three, duel::MaterialKind::kDivinity, id);
    Check(returned.zone == duel::Zone::kDeck);
    Check(returned.known_to == duel::kKnownToBoth);
    Check(!HasFlag(returned, duel::MaterialFlag::kFaceUp));
  }
  Check(testing::DuelFixtureBuilder::Data(three).players[0].coins ==
        coins_before);
  for (int id = 1; id <= 3; ++id) {
    Check(Placement(three, duel::MaterialKind::kOffering, id) ==
          offerings_before[id - 1]);
  }
  const auto& three_data = testing::DuelFixtureBuilder::Data(three);
  Check(rules::CivilianScore(three_data, 0) - three_data.players[0].coins / 3 ==
        11);
  Check(testing::DuelFixtureBuilder::Data(three).current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
  for (open_spiel::Player viewer = 0; viewer < 2; ++viewer) {
    Check(EventCount(three, viewer, duel::VisibleEventKind::kObservedAction,
                     duel::kNoMaterialIndex, choose) == 1);
  }
  CheckRoundTrip(game, three);
}

void DivineTheaterSkipsEmptyDecksAndHidesThemUntilReveal() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto empty_builder = TurnBuilder(game);
  PlaceWonder(empty_builder, 16, 0, 1, false);
  auto empty = empty_builder.Build();
  empty->ApplyAction(Action(generated::ActionKind::kConstructWonder, {1, 16}));
  const auto& empty_data = testing::DuelFixtureBuilder::Data(*empty);
  Check(empty_data.current == duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
  Check(!empty_data.pending_turn.has_value());

  const auto make_hidden_root = [&](const std::vector<int>& ids) {
    auto builder = TurnBuilder(game);
    PlaceWonder(builder, 16, 0, 1, false);
    PlaceDivinityDeck(builder, 3, ids);
    auto state = builder.Build();
    state->ApplyAction(
        Action(generated::ActionKind::kConstructWonder, {1, 16}));
    return state;
  };
  auto left = make_hidden_root({7, 8, 9});
  auto right = make_hidden_root({9, 8, 7});
  Check(left->LegalActions() == right->LegalActions());
  for (open_spiel::Player viewer = 0; viewer < 2; ++viewer) {
    Check(left->ObservationString(viewer) == right->ObservationString(viewer));
    Check(left->InformationStateString(viewer) ==
          right->InformationStateString(viewer));
    Check(left->ObservationTensor(viewer) == right->ObservationTensor(viewer));
    Check(left->InformationStateTensor(viewer) ==
          right->InformationStateTensor(viewer));
  }
  left->ApplyAction(Action(generated::ActionKind::kChooseDivinityDeck, {3}));
  right->ApplyAction(Action(generated::ActionKind::kChooseDivinityDeck, {3}));
  for (open_spiel::Player viewer = 0; viewer < 2; ++viewer) {
    Check(left->ObservationString(viewer) != right->ObservationString(viewer));
    Check(left->InformationStateString(viewer) !=
          right->InformationStateString(viewer));
    Check(left->ObservationTensor(viewer) != right->ObservationTensor(viewer));
    Check(left->InformationStateTensor(viewer) !=
          right->InformationStateTensor(viewer));
  }
  CheckRoundTrip(game, *left);
  CheckRoundTrip(game, *right);
}

void DivineTheaterEnkiCandidatesAndRewardArePublic() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = TurnBuilder(game);
  PlaceWonder(builder, 16, 0, 1, false);
  PlaceDivinityDeck(builder, 1, {1, 2, 3});
  PlaceProgressBox(builder, {1, 2});
  auto state = builder.BuildWithChanceLedger();
  state->ApplyAction(Action(generated::ActionKind::kConstructWonder, {1, 16}));
  state->ApplyAction(Action(generated::ActionKind::kChooseDivinityDeck, {1}));
  Check(state->CurrentPlayer() == open_spiel::kChancePlayerId);
  Check(state->CurrentChanceDescriptor()->scope == duel::ChanceScope::kEnkiBox);
  state->ApplyAction(0);
  Check(testing::DuelFixtureBuilder::Data(*state).current ==
        duel::NodeFrame{
            duel::NodeKind::kChooseDivinityFromDeck, 0,
            duel::MaterialNodeSource(Material(duel::MaterialKind::kWonder, 16))});
  Check(state->ChanceInvocationsSince(0).size() == 1);
  Check(state->ChanceInvocationsSince(0)[0].scope ==
        duel::ChanceScope::kEnkiBox);
  for (int id : {1, 2}) {
    const auto& token = Placement(*state, duel::MaterialKind::kProgress, id);
    Check(token.zone == duel::Zone::kSelection);
    Check(token.position == 2803 - id);
    Check(token.known_to == duel::kKnownToBoth);
    Check(HasFlag(token, duel::MaterialFlag::kFaceUp));
    for (open_spiel::Player viewer = 0; viewer < 2; ++viewer) {
      Check(EventCount(*state, viewer,
                       duel::VisibleEventKind::kMaterialDiscovered,
                       Material(duel::MaterialKind::kProgress, id)) == 1);
    }
  }
  CheckRoundTrip(game, *state);

  auto unselected_base = state->Clone();
  auto& unselected = AsDuel(*unselected_base);
  unselected.ApplyAction(
      Action(generated::ActionKind::kChooseDivinityFromDeck, {2, 3}));
  for (int id : {1, 2}) {
    const auto& token =
        Placement(unselected, duel::MaterialKind::kProgress, id);
    Check(token.zone == duel::Zone::kBox);
    Check(token.known_to == duel::kKnownToBoth);
    Check(token.flags == 0);
  }

  state->ApplyAction(
      Action(generated::ActionKind::kChooseDivinityFromDeck, {1, 2}));
  Check(testing::DuelFixtureBuilder::Data(*state).current ==
        duel::NodeFrame{
            duel::NodeKind::kChooseEnkiProgressToken, 0,
            duel::MaterialNodeSource(Material(duel::MaterialKind::kDivinity, 1))});
  Check(state->LegalActions() ==
        Sorted({Action(generated::ActionKind::kChooseEnkiProgressToken, {1}),
                Action(generated::ActionKind::kChooseEnkiProgressToken, {2})}));
  CheckRoundTrip(game, *state);
  CheckLegalActionsExecutable(*state);
  CheckRejectedAtomically(
      *state, Action(generated::ActionKind::kChooseEnkiProgressToken, {3}));
  auto token_one_base = state->Clone();
  auto token_two_base = state->Clone();
  auto& token_one = AsDuel(*token_one_base);
  auto& token_two = AsDuel(*token_two_base);
  token_one.ApplyAction(
      Action(generated::ActionKind::kChooseEnkiProgressToken, {1}));
  token_two.ApplyAction(
      Action(generated::ActionKind::kChooseEnkiProgressToken, {2}));
  for (open_spiel::Player viewer = 0; viewer < 2; ++viewer) {
    Check(token_one.ObservationString(viewer) !=
          token_two.ObservationString(viewer));
    Check(token_one.InformationStateString(viewer) !=
          token_two.InformationStateString(viewer));
    Check(token_one.ObservationTensor(viewer) !=
          token_two.ObservationTensor(viewer));
    Check(token_one.InformationStateTensor(viewer) !=
          token_two.InformationStateTensor(viewer));
  }
  const auto choose =
      Action(generated::ActionKind::kChooseEnkiProgressToken, {1});
  state->ApplyAction(choose);
  const auto& selected = Placement(*state, duel::MaterialKind::kProgress, 1);
  const auto& returned = Placement(*state, duel::MaterialKind::kProgress, 2);
  Check(selected.zone == duel::Zone::kPlayerArea);
  Check(selected.owner == 0);
  Check(selected.known_to == duel::kKnownToBoth);
  Check(returned.zone == duel::Zone::kBox);
  Check(returned.known_to == duel::kKnownToBoth);
  Check(testing::DuelFixtureBuilder::Data(*state).current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
  for (open_spiel::Player viewer = 0; viewer < 2; ++viewer) {
    Check(EventCount(*state, viewer, duel::VisibleEventKind::kObservedAction,
                     duel::kNoMaterialIndex, choose) == 1);
  }
  CheckRoundTrip(game, *state);
}

void DivineTheaterReturnsEnkiRewardsBeforeImmediateVictory() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = TurnBuilder(game);
  PlaceWonder(builder, 16, 0, 1, false);
  PlaceDivinityDeck(builder, 1, {1, 2});
  PlaceProgressBox(builder, {1, 2});
  int position = 1;
  for (int id : {13, 14, 15, 16, 52}) {
    PlaceConstructedBuilding(builder, id, 0, position++);
  }
  auto state = builder.Build();
  state->ApplyAction(Action(generated::ActionKind::kConstructWonder, {1, 16}));
  state->ApplyAction(Action(generated::ActionKind::kChooseDivinityDeck, {1}));
  state->ApplyAction(0);
  state->ApplyAction(
      Action(generated::ActionKind::kChooseDivinityFromDeck, {2}));
  Check(state->IsTerminal());
  const auto& data = testing::DuelFixtureBuilder::Data(*state);
  Check(data.terminal ==
        duel::TerminalResult{duel::TerminalReason::kScientific, 0});
  Check(data.pending.empty());
  Check(!data.pending_turn.has_value());
  for (int id : {1, 2}) {
    Check(Placement(*state, duel::MaterialKind::kProgress, id) ==
          duel::MaterialPlacement{duel::Zone::kBox, 0, -1, duel::kKnownToBoth,
                                  0});
  }
  CheckRoundTrip(game, *state);
}

void DivineTheaterPreservesRewardsFromPreviouslyRevealedEnki() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = TurnBuilder(game);
  PlaceWonder(builder, 16, 0, 1, false);
  PlaceDivinityDeck(builder, 3, {7});
  builder.SetPlacement({duel::MaterialKind::kDivinity, 1},
                       {duel::Zone::kPantheon, 1, -1, duel::kKnownToBoth,
                        Flags({duel::MaterialFlag::kFaceUp})});
  for (int id : {1, 2}) {
    builder.SetPlacement(
        {duel::MaterialKind::kProgress, static_cast<std::int16_t>(id)},
        {duel::Zone::kSelection, static_cast<std::int16_t>(2803 - id), -1,
         duel::kKnownToBoth, Flags({duel::MaterialFlag::kFaceUp})});
  }
  auto state = builder.Build();
  const std::array<duel::MaterialPlacement, 2> rewards{{
      Placement(*state, duel::MaterialKind::kProgress, 1),
      Placement(*state, duel::MaterialKind::kProgress, 2),
  }};
  state->ApplyAction(Action(generated::ActionKind::kConstructWonder, {1, 16}));
  state->ApplyAction(Action(generated::ActionKind::kChooseDivinityDeck, {3}));
  state->ApplyAction(
      Action(generated::ActionKind::kChooseDivinityFromDeck, {7}));
  for (int id : {1, 2}) {
    Check(Placement(*state, duel::MaterialKind::kProgress, id) ==
          rewards[id - 1]);
  }
  CheckRoundTrip(game, *state);
}

void CuriaUsefulnessAdjudicationKeepsNoTargetConspiraciesOptional() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = TurnBuilder(game);
  PlaceWonder(builder, 13, 0, 13, false);
  PlaceConspiracy(builder, 13, 0);
  PlaceConspiracy(builder, 16, 0);
  auto state = builder.Build();
  state->ApplyAction(
      Action(generated::ActionKind::kConstructWonder, {1, 13}));
  Check(state->LegalActions() ==
        Sorted({Action(generated::ActionKind::kTriggerConspiracy, {13}),
                Action(generated::ActionKind::kTriggerConspiracy, {16}),
                Action(generated::ActionKind::kSkipTriggerUnpreparedConspiracy)}));
  for (int id : {13, 16}) {
    auto child_base = state->Clone();
    auto& child = AsDuel(*child_base);
    child.ApplyAction(Action(generated::ActionKind::kTriggerConspiracy,
                             {static_cast<std::int16_t>(id)}));
    Check(HasFlag(Placement(child, duel::MaterialKind::kConspiracy, id),
                  duel::MaterialFlag::kTriggered));
    CheckRoundTrip(game, child);
  }
}

void DivineTheaterActivatesEveryMythologyDivinityForFree() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  const std::array<duel::NodeKind, 16> expected{{
      duel::NodeKind::kPlayerTurn,
      duel::NodeKind::kChooseEnkiProgressToken,
      duel::NodeKind::kPlayerTurn,
      duel::NodeKind::kPlaceSnakeToken,
      duel::NodeKind::kPlayerTurn,
      duel::NodeKind::kTakeBuilding,
      duel::NodeKind::kPlayerTurn,
      duel::NodeKind::kPlayerTurn,
      duel::NodeKind::kChooseDiscardedBuilding,
      duel::NodeKind::kDiscardAgeCard,
      duel::NodeKind::kDeconstructWonder,
      duel::NodeKind::kConstructWonderWithDiscardedBuilding,
      duel::NodeKind::kTakeUnconstructedWonder,
      duel::NodeKind::kPlayerTurn,
      duel::NodeKind::kPlaceMinervaToken,
      duel::NodeKind::kDiscardMilitaryToken,
  }};
  for (int id = 1; id <= 15; ++id) {
    auto builder = TurnBuilder(game);
    PlaceWonder(builder, 16, 0, 16, false);
    PlaceWonder(builder, 10, 1, 10, true);
    PlaceWonder(builder, 11, 0, 11, false);
    PlaceWonder(builder, 12, 1, 12, false);
    PlaceDivinityDeck(builder, (id - 1) / 3 + 1, {id});
    PlaceConstructedBuilding(builder, 2, 1, 2);
    PlaceConstructedBuilding(builder, 13, 1, 13);
    builder
        .SetPlacement({duel::MaterialKind::kBuilding, 24},
                      {duel::Zone::kDiscard, 24, -1, duel::kKnownToBoth,
                       Flags({duel::MaterialFlag::kFaceUp})})
        .SetPlacement({duel::MaterialKind::kBuilding, 25},
                      {duel::Zone::kWonderFoundation, 10, 1,
                       duel::kKnownToBoth,
                       Flags({duel::MaterialFlag::kFaceUp})});
    for (int offering = 1; offering <= 3; ++offering) {
      builder.SetPlacement(
          {duel::MaterialKind::kOffering,
           static_cast<std::int16_t>(offering)},
          {duel::Zone::kPlayerArea, static_cast<std::int16_t>(offering), 0,
           duel::kKnownToBoth, Flags({duel::MaterialFlag::kFaceUp})});
    }
    if (id == 1) PlaceProgressBox(builder, {1, 2});
    auto state = id == 1 ? builder.BuildWithChanceLedger() : builder.Build();
    state->ApplyAction(
        Action(generated::ActionKind::kConstructWonder, {1, 16}));
    state->ApplyAction(Action(generated::ActionKind::kChooseDivinityDeck,
                              {static_cast<std::int16_t>((id - 1) / 3 + 1)}));
    while (state->CurrentPlayer() == open_spiel::kChancePlayerId) {
      state->ApplyAction(0);
    }
    const int coins = testing::DuelFixtureBuilder::Data(*state).players[0].coins;
    const std::array<duel::MaterialPlacement, 3> offerings{{
        Placement(*state, duel::MaterialKind::kOffering, 1),
        Placement(*state, duel::MaterialKind::kOffering, 2),
        Placement(*state, duel::MaterialKind::kOffering, 3),
    }};
    state->ApplyAction(Action(generated::ActionKind::kChooseDivinityFromDeck,
                              {static_cast<std::int16_t>(id)}));
    const auto& data = testing::DuelFixtureBuilder::Data(*state);
    Check(Placement(*state, duel::MaterialKind::kDivinity, id).owner == 0);
    Check(data.players[0].coins == coins + (id == 6 ? 12 : 0));
    for (int offering = 1; offering <= 3; ++offering) {
      Check(Placement(*state, duel::MaterialKind::kOffering, offering) ==
            offerings[offering - 1]);
    }
    Check(data.current.kind == expected[id]);
    if (id == 2) Check(rules::DistinctScientificSymbols(data, 0) == 1);
    if (id == 4) Check(data.players[0].astarte_coins == 7);
    if (id == 7) {
      Check(rules::ScoreCategories(data, 0)[4] == 9);
    }
    if (id == 13) Check(data.tracks.conflict_position == 2);
    CheckRoundTrip(game, *state);
  }

  auto terminal_builder = TurnBuilder(game);
  PlaceWonder(terminal_builder, 16, 0, 16, false);
  PlaceDivinityDeck(terminal_builder, 1, {2});
  for (int id : {13, 14, 15, 16, 52}) {
    PlaceConstructedBuilding(terminal_builder, id, 0, id);
  }
  auto terminal = terminal_builder.Build();
  terminal->ApplyAction(
      Action(generated::ActionKind::kConstructWonder, {1, 16}));
  terminal->ApplyAction(
      Action(generated::ActionKind::kChooseDivinityDeck, {1}));
  terminal->ApplyAction(
      Action(generated::ActionKind::kChooseDivinityFromDeck, {2}));
  Check(terminal->IsTerminal());
  Check(testing::DuelFixtureBuilder::Data(*terminal).terminal ==
        duel::TerminalResult{duel::TerminalReason::kScientific, 0});
}

testing::DuelFixtureBuilder
AgeEndWonderBuilder(const std::shared_ptr<const open_spiel::Game>& game,
                    int wonder_id) {
  auto builder = TurnBuilder(game);
  builder
      .SetPlacement({duel::MaterialKind::kBuilding, 3},
                    {duel::Zone::kBox, 0, -1, duel::kKnownToNone, 0})
      .SetPlacement({duel::MaterialKind::kBuilding, 24}, Draft(2, 5, 5))
      .SetPlacement({duel::MaterialKind::kProgress, 9},
                    {duel::Zone::kPlayerArea, 9, 0, duel::kKnownToBoth,
                     Flags({duel::MaterialFlag::kFaceUp})});
  PlaceWonder(builder, wonder_id, 0, wonder_id, false);
  return builder;
}

void CheckAgeEndSelection(const duel::DuelState& state) {
  const auto& data = testing::DuelFixtureBuilder::Data(state);
  Check(data.tracks.age == 2);
  Check(data.current == duel::NodeFrame{duel::NodeKind::kSelectStartPlayer, 0});
  Check(!data.pending_turn.has_value());
}

void AgeEndPrivateChoiceCompletesBeforeExtraTurnExpires() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = AgeEndWonderBuilder(game, 6);
  PlaceProgressBox(builder, {1});
  auto state = builder.Build();
  state->ApplyAction(Action(generated::ActionKind::kConstructWonder, {1, 6}));
  Check(testing::DuelFixtureBuilder::Data(*state).current.kind ==
        duel::NodeKind::kChooseProgressTokenFromBox);
  state->ApplyAction(
      Action(generated::ActionKind::kChooseProgressTokenFromBox, {1}));
  CheckAgeEndSelection(*state);
}

void AgeEndConspiracyCompletesBeforeExtraTurnExpires() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = AgeEndWonderBuilder(game, 13);
  PlaceConspiracy(builder, 1, 0);
  auto state = builder.Build();
  state->ApplyAction(Action(generated::ActionKind::kConstructWonder, {1, 13}));
  Check(testing::DuelFixtureBuilder::Data(*state).current.kind ==
        duel::NodeKind::kTriggerUnpreparedConspiracy);
  state->ApplyAction(
      Action(generated::ActionKind::kSkipTriggerUnpreparedConspiracy));
  CheckAgeEndSelection(*state);
}

void AgeEndDivinityCompletesBeforeExtraTurnExpires() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = AgeEndWonderBuilder(game, 16);
  PlaceDivinityDeck(builder, 2, {4});
  auto state = builder.Build();
  state->ApplyAction(Action(generated::ActionKind::kConstructWonder, {1, 16}));
  Check(testing::DuelFixtureBuilder::Data(*state).current.kind ==
        duel::NodeKind::kChooseDivinityDeck);
  state->ApplyAction(Action(generated::ActionKind::kChooseDivinityDeck, {2}));
  Check(testing::DuelFixtureBuilder::Data(*state).current.kind ==
        duel::NodeKind::kChooseDivinityFromDeck);
  state->ApplyAction(
      Action(generated::ActionKind::kChooseDivinityFromDeck, {4}));
  CheckAgeEndSelection(*state);
}

void AgeEndSenateCompletesBeforeExtraTurnExpires() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = AgeEndWonderBuilder(game, 14);
  builder.SetSenate(0, {1, 0, 0, 0, 0, 0}, 11);
  auto state = builder.Build();
  state->ApplyAction(Action(generated::ActionKind::kConstructWonder, {1, 14}));
  Check(testing::DuelFixtureBuilder::Data(*state).current.kind ==
        duel::NodeKind::kPlaceInfluence);
  state->ApplyAction(Action(generated::ActionKind::kSkipMoveInfluence));
  Check(testing::DuelFixtureBuilder::Data(*state).current.kind ==
        duel::NodeKind::kMoveInfluence);
  state->ApplyAction(Action(generated::ActionKind::kSkipMoveInfluence));
  CheckAgeEndSelection(*state);
}

int main() {
  CuriaUsefulnessAdjudicationKeepsNoTargetConspiraciesOptional();
  DivineTheaterActivatesEveryMythologyDivinityForFree();
  AgeEndPrivateChoiceCompletesBeforeExtraTurnExpires();
  AgeEndConspiracyCompletesBeforeExtraTurnExpires();
  AgeEndDivinityCompletesBeforeExtraTurnExpires();
  AgeEndSenateCompletesBeforeExtraTurnExpires();
  CuriaSelectionIsPrivateOrderedAndResumesDraft();
  SelectionContinuationsRequireTheSameActor();
  CuriaAutomaticSelectionWaitsForItsPrivateChain();
  ConsecutiveSpecialWondersWorkInTheSecondDraftRound();
  CuriaConstructionOffersOnlyOwnedUnpreparedConspiracies();
  KnossosSelectionSupportsPlaceSkipAndAutomaticAcquisition();
  KnossosConstructionPlacesThenMovesAdjacentInfluence();
  KnossosControlRevealsTheDecreePublicly();
  KnossosPoliticalVictoryStopsBeforeMove();
  SanctuaryCostAppliesGateThenDiscountsThenFloor();
  DivineTheaterUsesOnlyNonemptyDecksAndPublicOrder();
  DivineTheaterSkipsEmptyDecksAndHidesThemUntilReveal();
  DivineTheaterEnkiCandidatesAndRewardArePublic();
  DivineTheaterReturnsEnkiRewardsBeforeImmediateVictory();
  DivineTheaterPreservesRewardsFromPreviouslyRevealedEnki();
}
