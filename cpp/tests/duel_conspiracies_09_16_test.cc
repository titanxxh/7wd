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

bool HasFlag(const duel::MaterialPlacement &placement,
             duel::MaterialFlag flag) {
  return (placement.flags & static_cast<duel::MaterialFlags>(flag)) != 0;
}

duel::MaterialIndex Material(duel::MaterialKind kind, int id) {
  const auto material =
      duel::ToMaterialIndex({kind, static_cast<std::int16_t>(id)});
  Check(material.has_value());
  return *material;
}

duel::NodeSource Source(duel::MaterialKind kind, int id) {
  return duel::MaterialNodeSource(Material(kind, id));
}

const duel::DuelStateData &Data(const duel::DuelState &state) {
  return testing::DuelFixtureBuilder::Data(state);
}

const duel::MaterialPlacement &Placement(const duel::DuelState &state,
                                         duel::MaterialKind kind, int id) {
  return Data(state).materials[Material(kind, id)];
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

bool Contains(const std::vector<open_spiel::Action> &actions,
              open_spiel::Action action) {
  return std::binary_search(actions.begin(), actions.end(), action);
}

duel::GlobalTracks Tracks(int age, open_spiel::Player actor, int conflict = 0) {
  duel::GlobalTracks tracks;
  tracks.age = age;
  tracks.game_start_player = 0;
  tracks.age_start_player = actor;
  tracks.conflict_position = static_cast<std::int8_t>(conflict);
  return tracks;
}

duel::MaterialPlacement DraftAt(int age, int row, int column,
                                bool face_up = true) {
  return {duel::Zone::kDraftPool,
          static_cast<std::int16_t>(age * 1000 + row * 100 + column), -1,
          face_up ? duel::kKnownToBoth : duel::kKnownToNone,
          face_up ? Flags({duel::MaterialFlag::kFaceUp})
                  : duel::MaterialFlags{0}};
}

duel::MaterialPlacement OwnedBuilding(open_spiel::Player player, int id,
                                      bool snake = false) {
  duel::MaterialFlags flags =
      Flags({duel::MaterialFlag::kFaceUp, duel::MaterialFlag::kConstructed});
  if (snake)
    flags |= static_cast<duel::MaterialFlags>(duel::MaterialFlag::kSnakeMarked);
  return {duel::Zone::kPlayerArea, static_cast<std::int16_t>(id),
          static_cast<std::int8_t>(player), duel::kKnownToBoth, flags};
}

void PlacePreparedConspiracy(testing::DuelFixtureBuilder &builder, int id,
                             open_spiel::Player actor) {
  builder
      .SetPlacement(
          {duel::MaterialKind::kConspiracy, static_cast<std::int16_t>(id)},
          {duel::Zone::kPlayerArea, static_cast<std::int16_t>(id),
           static_cast<std::int8_t>(actor), duel::KnownToPlayer(actor),
           Flags({duel::MaterialFlag::kPrepared})})
      .SetPlacement({duel::MaterialKind::kBuilding, 91},
                    {duel::Zone::kConspiracyFoundation,
                     static_cast<std::int16_t>(id),
                     static_cast<std::int8_t>(actor), duel::kKnownToBoth,
                     Flags({duel::MaterialFlag::kFaceUp})});
}

void PlaceUnpreparedConspiracy(testing::DuelFixtureBuilder &builder, int id,
                               open_spiel::Player actor) {
  builder.SetPlacement(
      {duel::MaterialKind::kConspiracy, static_cast<std::int16_t>(id)},
      {duel::Zone::kPlayerArea, static_cast<std::int16_t>(id),
       static_cast<std::int8_t>(actor), duel::KnownToPlayer(actor), 0});
}

void PlaceSupportDraft(testing::DuelFixtureBuilder &builder, int age) {
  constexpr std::array<std::int16_t, 3> columns{{9, 13, 8}};
  builder.SetPlacement(
      {duel::MaterialKind::kBuilding, 74},
      DraftAt(age, 1, columns.at(static_cast<std::size_t>(age - 1))));
}

testing::DuelFixtureBuilder
PreparedBuilder(const std::shared_ptr<const open_spiel::Game> &game,
                int conspiracy, open_spiel::Player actor = 0, int age = 1,
                int conflict = 0) {
  testing::DuelFixtureBuilder builder(game);
  builder.SetCurrent({duel::NodeKind::kTriggerPreparedConspiracy, actor})
      .SetPending({{duel::NodeKind::kPlayerTurn, actor}})
      .SetTracks(Tracks(age, actor, conflict))
      .SetTerminal({duel::TerminalReason::kNone, open_spiel::kInvalidPlayer})
      .SetCoins(0, 20)
      .SetCoins(1, 20)
      .SetSenate(0, {1, 0, 0, 0, 0, 0}, 11)
      .SetSenate(1, {0, 0, 0, 0, 0, 0}, 12);
  PlacePreparedConspiracy(builder, conspiracy, actor);
  PlaceSupportDraft(builder, age);
  return builder;
}

testing::DuelFixtureBuilder
CuriaBuilder(const std::shared_ptr<const open_spiel::Game> &game,
             int conspiracy, open_spiel::Player actor = 0, int age = 1,
             int conflict = 0) {
  testing::DuelFixtureBuilder builder(game);
  builder.SetCurrent({duel::NodeKind::kTriggerUnpreparedConspiracy, actor,
                      Source(duel::MaterialKind::kWonder, 13)})
      .SetPendingTurn({actor, false})
      .SetTracks(Tracks(age, actor, conflict))
      .SetTerminal({duel::TerminalReason::kNone, open_spiel::kInvalidPlayer})
      .SetCoins(0, 20)
      .SetCoins(1, 20)
      .SetSenate(0, {1, 0, 0, 0, 0, 0}, 11)
      .SetSenate(1, {0, 0, 0, 0, 0, 0}, 12)
      .SetPlacement(
          {duel::MaterialKind::kWonder, 13},
          {duel::Zone::kPlayerArea, 1, static_cast<std::int8_t>(actor),
           duel::kKnownToBoth,
           Flags({duel::MaterialFlag::kFaceUp,
                  duel::MaterialFlag::kConstructed})});
  PlaceUnpreparedConspiracy(builder, conspiracy, actor);
  PlaceSupportDraft(builder, age);
  return builder;
}

void PlaceDecree(testing::DuelFixtureBuilder &builder, int id, int chamber,
                 int slot = 1, bool face_up = true) {
  builder.SetPlacement(
      {duel::MaterialKind::kDecree, static_cast<std::int16_t>(id)},
      {duel::Zone::kBoard, static_cast<std::int16_t>(chamber * 10 + slot), -1,
       face_up ? duel::kKnownToBoth : duel::kKnownToNone,
       face_up ? Flags({duel::MaterialFlag::kFaceUp})
               : duel::MaterialFlags{0}});
}

void MoveAllProgressToDeck(testing::DuelFixtureBuilder &builder) {
  for (int id = 1; id <= 15; ++id) {
    builder.SetPlacement(
        {duel::MaterialKind::kProgress, static_cast<std::int16_t>(id)},
        {duel::Zone::kDeck, 0, -1, duel::kKnownToNone, 0});
  }
}

void PlaceBoxProgress(testing::DuelFixtureBuilder &builder, int id) {
  builder.SetPlacement(
      {duel::MaterialKind::kProgress, static_cast<std::int16_t>(id)},
      {duel::Zone::kBox, 0, -1, duel::kKnownToNone, 0});
}

void PlaceBoardProgress(testing::DuelFixtureBuilder &builder, int id) {
  builder.SetPlacement(
      {duel::MaterialKind::kProgress, static_cast<std::int16_t>(id)},
      {duel::Zone::kBoard, static_cast<std::int16_t>(id), -1,
       duel::kKnownToBoth, Flags({duel::MaterialFlag::kFaceUp})});
}

void PlaceOffering(testing::DuelFixtureBuilder &builder, int id, int slot) {
  builder.SetPlacement(
      {duel::MaterialKind::kOffering, static_cast<std::int16_t>(id)},
      {duel::Zone::kBoard, static_cast<std::int16_t>(slot), -1,
       duel::kKnownToNone, 0});
}

void PlaceConstructedWonder(testing::DuelFixtureBuilder &builder, int id,
                            open_spiel::Player owner, int position,
                            int foundation) {
  builder
      .SetPlacement(
          {duel::MaterialKind::kWonder, static_cast<std::int16_t>(id)},
          {duel::Zone::kPlayerArea, static_cast<std::int16_t>(position),
           static_cast<std::int8_t>(owner), duel::kKnownToBoth,
           Flags({duel::MaterialFlag::kFaceUp,
                  duel::MaterialFlag::kConstructed})})
      .SetPlacement({duel::MaterialKind::kBuilding,
                     static_cast<std::int16_t>(foundation)},
                    {duel::Zone::kWonderFoundation,
                     static_cast<std::int16_t>(id),
                     static_cast<std::int8_t>(owner), duel::kKnownToBoth,
                     Flags({duel::MaterialFlag::kFaceUp})});
}

void CheckRoundTrip(const std::shared_ptr<const open_spiel::Game> &game,
                    const duel::DuelState &state) {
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

static void CheckLegalActionsExecutable(const duel::DuelState &state) {
  const auto actions = state.LegalActions();
  Check(!actions.empty());
  Check(std::is_sorted(actions.begin(), actions.end()));
  Check(std::adjacent_find(actions.begin(), actions.end()) == actions.end());
  for (open_spiel::Action action : actions) {
    auto clone = state.Clone();
    clone->ApplyAction(action);
  }
}

struct ExpectedSpielError {};

void ThrowSpielError(const std::string &) { throw ExpectedSpielError{}; }

void AbortSpielError(const std::string &) { std::abort(); }

void CheckRejectedAtomically(
    duel::DuelState &state, std::initializer_list<open_spiel::Action> actions) {
  open_spiel::SetErrorHandler(ThrowSpielError);
  for (open_spiel::Action action : actions) {
    const std::string serialized = state.Serialize();
    const auto history = state.FullHistory();
    const auto legal = state.LegalActions();
    const int move_number = state.MoveNumber();
    const bool ledger_enabled = state.ChanceLedgerEnabled();
    const auto ledger = ledger_enabled
                            ? state.ChanceInvocationsSince(0)
                            : std::vector<duel::ChanceInvocation>{};
    const std::array<std::string, 2> observations{state.ObservationString(0),
                                                  state.ObservationString(1)};
    const std::array<std::string, 2> information{
        state.InformationStateString(0), state.InformationStateString(1)};
    const std::array<std::vector<float>, 2> observation_tensors{
        state.ObservationTensor(0), state.ObservationTensor(1)};
    const std::array<std::vector<float>, 2> information_tensors{
        state.InformationStateTensor(0), state.InformationStateTensor(1)};
    bool rejected = false;
    try {
      state.ApplyAction(action);
    } catch (const ExpectedSpielError &) {
      rejected = true;
    }
    Check(rejected);
    Check(state.Serialize() == serialized);
    Check(state.FullHistory() == history);
    Check(state.LegalActions() == legal);
    Check(state.MoveNumber() == move_number);
    if (ledger_enabled)
      Check(state.ChanceInvocationsSince(0) == ledger);
    for (open_spiel::Player player = 0; player < 2; ++player) {
      Check(state.ObservationString(player) == observations[player]);
      Check(state.InformationStateString(player) == information[player]);
      Check(state.ObservationTensor(player) == observation_tensors[player]);
      Check(state.InformationStateTensor(player) ==
            information_tensors[player]);
    }
  }
  open_spiel::SetErrorHandler(AbortSpielError);
}

void DriveFirstChanceSlots(duel::DuelState &state) {
  while (state.CurrentPlayer() == open_spiel::kChancePlayerId) {
    const auto outcomes = state.ChanceOutcomes();
    Check(!outcomes.empty());
    state.ApplyAction(outcomes.front().first);
  }
}

void CheckPoliticalManeuver() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = PreparedBuilder(game, 9);
  builder.SetSenate(0, {0, 0, 0, 0, 0, 0}, 12)
      .SetSenate(1, {1, 0, 0, 0, 0, 0}, 11);
  PlaceDecree(builder, 9, 1);
  auto state = builder.Build();
  state->ApplyAction(Action(generated::ActionKind::kTriggerConspiracy, {9}));
  Check(Data(*state).current ==
        duel::NodeFrame{duel::NodeKind::kPlaceInfluence, 0,
                        Source(duel::MaterialKind::kConspiracy, 9)});
  Check(Data(*state).pending ==
        std::vector<duel::NodeFrame>(
            {{duel::NodeKind::kPlayerTurn, 0},
             {duel::NodeKind::kMoveInfluence, 0,
              Source(duel::MaterialKind::kConspiracy, 9)},
             {duel::NodeKind::kRemoveInfluence, 0,
              Source(duel::MaterialKind::kConspiracy, 9)}}));
  Check(Contains(state->LegalActions(),
                 Action(generated::ActionKind::kSkipMoveInfluence)));
  CheckRejectedAtomically(
      *state, {Action(generated::ActionKind::kRemoveInfluence, {1})});
  state->ApplyAction(Action(generated::ActionKind::kPlaceInfluence, {1}));
  Check(Data(*state).tracks.conflict_position == 1);
  Check(Data(*state).current ==
        duel::NodeFrame{duel::NodeKind::kRemoveInfluence, 0,
                        Source(duel::MaterialKind::kConspiracy, 9)});
  Check(state->LegalActions() ==
        Sorted({Action(generated::ActionKind::kRemoveInfluence, {1})}));
  CheckRejectedAtomically(
      *state, {Action(generated::ActionKind::kRemoveInfluence, {2})});
  state->ApplyAction(Action(generated::ActionKind::kRemoveInfluence, {1}));
  Check(Data(*state).tracks.conflict_position == 2);
  Check(Data(*state).senate_reserve[1] == 12);
  Check(Data(*state).current ==
        duel::NodeFrame{duel::NodeKind::kMoveInfluence, 0,
                        Source(duel::MaterialKind::kConspiracy, 9)});
  CheckRejectedAtomically(
      *state, {Action(generated::ActionKind::kMoveInfluence, {2, 1})});
  state->ApplyAction(Action(generated::ActionKind::kMoveInfluence, {1, 2}));
  Check(Data(*state).tracks.conflict_position == 1);
  Check(Data(*state).current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 0});
  CheckRoundTrip(game, *state);

  auto empty_builder = PreparedBuilder(game, 9);
  empty_builder.SetSenate(0, {0, 0, 0, 0, 0, 0}, 12)
      .SetSenate(1, {0, 0, 0, 0, 0, 0}, 12);
  auto empty = empty_builder.Build();
  empty->ApplyAction(Action(generated::ActionKind::kTriggerConspiracy, {9}));
  empty->ApplyAction(Action(generated::ActionKind::kSkipMoveInfluence));
  Check(Data(*empty).current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 0});

  auto curia_builder = CuriaBuilder(game, 9);
  curia_builder.SetSenate(0, {1, 0, 0, 0, 0, 0}, 11)
      .SetSenate(1, {0, 1, 0, 0, 0, 0}, 11);
  auto curia = curia_builder.Build();
  curia->ApplyAction(Action(generated::ActionKind::kTriggerConspiracy, {9}));
  curia->ApplyAction(Action(generated::ActionKind::kSkipMoveInfluence));
  curia->ApplyAction(Action(generated::ActionKind::kRemoveInfluence, {2}));
  curia->ApplyAction(Action(generated::ActionKind::kSkipMoveInfluence));
  Check(Data(*curia).current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
}

std::unique_ptr<duel::DuelState>
EspionageState(const std::shared_ptr<const open_spiel::Game> &game,
               std::initializer_list<int> candidates, bool curia = false) {
  auto builder = curia ? CuriaBuilder(game, 10) : PreparedBuilder(game, 10);
  MoveAllProgressToDeck(builder);
  for (int id : candidates)
    PlaceBoxProgress(builder, id);
  auto state = builder.BuildWithChanceLedger();
  state->ApplyAction(Action(generated::ActionKind::kTriggerConspiracy, {10}));
  DriveFirstChanceSlots(*state);
  return state;
}

void CheckEspionage() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto left = EspionageState(game, {1, 2, 3});
  auto right = EspionageState(game, {2, 3, 4});
  Check(Data(*left).current ==
        duel::NodeFrame{duel::NodeKind::kChooseProgressTokenFromBox, 0,
                        Source(duel::MaterialKind::kConspiracy, 10)});
  Check(left->LegalActions() ==
        Sorted(
            {Action(generated::ActionKind::kChooseProgressTokenFromBox, {1}),
             Action(generated::ActionKind::kChooseProgressTokenFromBox, {2}),
             Action(generated::ActionKind::kChooseProgressTokenFromBox, {3})}));
  Check(left->ObservationString(0) != right->ObservationString(0));
  Check(left->InformationStateString(0) != right->InformationStateString(0));
  Check(left->ObservationString(1) == right->ObservationString(1));
  Check(left->InformationStateString(1) == right->InformationStateString(1));
  CheckRejectedAtomically(
      *left, {Action(generated::ActionKind::kChooseProgressTokenFromBox, {4})});
  left->ApplyAction(
      Action(generated::ActionKind::kChooseProgressTokenFromBox, {1}));
  right->ApplyAction(
      Action(generated::ActionKind::kChooseProgressTokenFromBox, {4}));
  Check(Placement(*left, duel::MaterialKind::kProgress, 1).zone ==
        duel::Zone::kPlayerArea);
  Check(Placement(*left, duel::MaterialKind::kProgress, 1).owner == 0);
  Check(
      Placement(*left, duel::MaterialKind::kProgress, 2) ==
      duel::MaterialPlacement{duel::Zone::kBox, 0, -1, duel::kKnownToNone, 0});
  Check(left->ObservationString(1) != right->ObservationString(1));
  Check(Data(*left).current == duel::NodeFrame{duel::NodeKind::kPlayerTurn, 0});
  const auto ledger = left->ChanceInvocationsSince(0);
  Check(ledger.size() == 1);
  Check(ledger[0].scope == duel::ChanceScope::kEspionageSelection);
  Check(ledger[0].initial_candidates ==
        std::vector<duel::MaterialIndex>{
            Material(duel::MaterialKind::kProgress, 1),
            Material(duel::MaterialKind::kProgress, 2),
            Material(duel::MaterialKind::kProgress, 3)});
  CheckRoundTrip(game, *left);

  auto empty_builder = PreparedBuilder(game, 10);
  MoveAllProgressToDeck(empty_builder);
  auto empty = empty_builder.BuildWithChanceLedger();
  empty->ApplyAction(Action(generated::ActionKind::kTriggerConspiracy, {10}));
  Check(Data(*empty).current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 0});

  auto curia = EspionageState(game, {1}, true);
  curia->ApplyAction(
      Action(generated::ActionKind::kChooseProgressTokenFromBox, {1}));
  Check(Data(*curia).current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
}

void CheckTurnOfEvents() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = PreparedBuilder(game, 11, 0, 2);
  builder.SetPlacement({duel::MaterialKind::kBuilding, 74}, {})
      .SetPlacement({duel::MaterialKind::kBuilding, 22}, DraftAt(2, 5, 5))
      .SetPlacement({duel::MaterialKind::kBuilding, 18}, DraftAt(2, 4, 4, false))
      .SetPlacement({duel::MaterialKind::kBuilding, 24}, DraftAt(2, 5, 9))
      .SetCoins(0, 11);
  PlaceOffering(builder, 1, 22);
  PlaceOffering(builder, 2, 18);
  PlaceOffering(builder, 3, 18);
  auto state = builder.Build();
  state->ApplyAction(Action(generated::ActionKind::kTriggerConspiracy, {11}));
  Check(Data(*state).current ==
        duel::NodeFrame{duel::NodeKind::kDiscardAvailableCardRequired, 0,
                        Source(duel::MaterialKind::kConspiracy, 11)});
  CheckLegalActionsExecutable(*state);
  Check(Data(*state).pending ==
        std::vector<duel::NodeFrame>(
            {{duel::NodeKind::kPlayerTurn, 0},
             {duel::NodeKind::kMoveInfluence, 0,
              Source(duel::MaterialKind::kConspiracy, 11)},
             {duel::NodeKind::kDiscardAvailableCardOptional, 0,
              Source(duel::MaterialKind::kConspiracy, 11)}}));
  Check(state->LegalActions() ==
        Sorted({Action(generated::ActionKind::kDiscardAvailableCard, {22}),
                Action(generated::ActionKind::kDiscardAvailableCard, {24})}));
  CheckRejectedAtomically(
      *state, {Action(generated::ActionKind::kDiscardAvailableCard, {18}),
               Action(generated::ActionKind::kSkipDiscardAvailableCard)});
  state->ApplyAction(
      Action(generated::ActionKind::kDiscardAvailableCard, {22}));
  Check(Data(*state).players[0].coins == 11);
  Check(Placement(*state, duel::MaterialKind::kBuilding, 22).zone ==
        duel::Zone::kDiscard);
  for (int id = 1; id <= 3; ++id) {
    Check(Placement(*state, duel::MaterialKind::kOffering, id).zone ==
          duel::Zone::kPlayerArea);
    Check(Placement(*state, duel::MaterialKind::kOffering, id).owner == 0);
  }
  Check(Placement(*state, duel::MaterialKind::kBuilding, 18).known_to ==
        duel::kKnownToBoth);
  Check(HasFlag(Placement(*state, duel::MaterialKind::kBuilding, 18),
                duel::MaterialFlag::kFaceUp));
  Check(Data(*state).current ==
        duel::NodeFrame{duel::NodeKind::kDiscardAvailableCardOptional, 0,
                        Source(duel::MaterialKind::kConspiracy, 11)});
  CheckLegalActionsExecutable(*state);
  Check(Contains(state->LegalActions(),
                 Action(generated::ActionKind::kDiscardAvailableCard, {18})));
  Check(Contains(state->LegalActions(),
                 Action(generated::ActionKind::kSkipDiscardAvailableCard)));
  CheckRejectedAtomically(
      *state, {Action(generated::ActionKind::kDiscardAvailableCard, {1})});
  state->ApplyAction(
      Action(generated::ActionKind::kDiscardAvailableCard, {18}));
  Check(Data(*state).players[0].coins == 11);
  Check(Data(*state).current ==
        duel::NodeFrame{duel::NodeKind::kMoveInfluence, 0,
                        Source(duel::MaterialKind::kConspiracy, 11)});
  state->ApplyAction(Action(generated::ActionKind::kSkipMoveInfluence));
  Check(Data(*state).current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 0});
  CheckRoundTrip(game, *state);

  auto age_end_builder = PreparedBuilder(game, 11, 0, 2);
  age_end_builder.SetPlacement({duel::MaterialKind::kBuilding, 74}, {})
      .SetPlacement({duel::MaterialKind::kBuilding, 22}, DraftAt(2, 5, 5));
  auto age_end = age_end_builder.Build();
  age_end->ApplyAction(Action(generated::ActionKind::kTriggerConspiracy, {11}));
  age_end->ApplyAction(
      Action(generated::ActionKind::kDiscardAvailableCard, {22}));
  Check(Data(*age_end).current ==
        duel::NodeFrame{duel::NodeKind::kMoveInfluence, 0,
                        Source(duel::MaterialKind::kConspiracy, 11)});
  age_end->ApplyAction(Action(generated::ActionKind::kSkipMoveInfluence));
  Check(Data(*age_end).current.kind == duel::NodeKind::kSelectStartPlayer);
  Check(Data(*age_end).pending.empty());
  Check(!Data(*age_end).pending_turn.has_value());

  auto curia_builder = CuriaBuilder(game, 11, 0, 2);
  curia_builder.SetPlacement({duel::MaterialKind::kBuilding, 22},
                             DraftAt(2, 5, 5));
  auto curia = curia_builder.Build();
  curia->ApplyAction(Action(generated::ActionKind::kTriggerConspiracy, {11}));
  curia->ApplyAction(
      Action(generated::ActionKind::kDiscardAvailableCard, {22}));
  curia->ApplyAction(Action(generated::ActionKind::kSkipDiscardAvailableCard));
  curia->ApplyAction(Action(generated::ActionKind::kSkipMoveInfluence));
  Check(Data(*curia).current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
}

void CheckTurnOfEventsCuriaResolvesReleasedMythologyBeforeDiscard() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = CuriaBuilder(game, 11);
  builder
      .SetPlacement(
          {duel::MaterialKind::kBuilding, 1},
          {duel::Zone::kWonderFoundation, 13, 0, duel::kKnownToBoth,
           Flags({duel::MaterialFlag::kFaceUp})})
      .SetPlacement({duel::MaterialKind::kBuilding, 2},
                    DraftAt(1, 4, 12, false))
      .SetPlacement({duel::MaterialKind::kMythology, 1},
                    {duel::Zone::kBoard, 17, -1, duel::kKnownToBoth,
                     Flags({duel::MaterialFlag::kFaceUp})})
      .SetPlacement({duel::MaterialKind::kDivinity, 1},
                    {duel::Zone::kDeck, 13, -1, duel::kKnownToNone, 0})
      .SetPlacement({duel::MaterialKind::kDivinity, 2},
                    {duel::Zone::kDeck, 12, -1, duel::kKnownToNone, 0})
      .SetPlacement({duel::MaterialKind::kDivinity, 3},
                    {duel::Zone::kDeck, 11, -1, duel::kKnownToNone, 0});
  auto state = builder.Build();

  state->ApplyAction(Action(generated::ActionKind::kTriggerConspiracy, {11}));
  Check(Data(*state).current ==
        duel::NodeFrame{
            duel::NodeKind::kChooseAndPlaceDivinity, 0,
            Source(duel::MaterialKind::kMythology, 1)});
  Check(Data(*state).pending ==
        std::vector<duel::NodeFrame>(
            {{duel::NodeKind::kMoveInfluence, 0,
              Source(duel::MaterialKind::kConspiracy, 11)},
             {duel::NodeKind::kDiscardAvailableCardOptional, 0,
              Source(duel::MaterialKind::kConspiracy, 11)},
             {duel::NodeKind::kDiscardAvailableCardOptional, 0,
              Source(duel::MaterialKind::kConspiracy, 11)},
             {duel::NodeKind::kRevealDraftAfterConspiracyDiscard, 0,
              Source(duel::MaterialKind::kConspiracy, 11)}}));
  Check(Placement(*state, duel::MaterialKind::kMythology, 1) ==
        duel::MaterialPlacement{duel::Zone::kPlayerArea, 1, 0,
                                duel::kKnownToBoth,
                                Flags({duel::MaterialFlag::kFaceUp})});
  for (int id : {1, 2}) {
    const auto& candidate =
        Placement(*state, duel::MaterialKind::kDivinity, id);
    Check(candidate.zone == duel::Zone::kSelection);
    Check(candidate.known_to == duel::KnownToPlayer(0));
  }
  Check(Placement(*state, duel::MaterialKind::kBuilding, 2).known_to ==
        duel::kKnownToNone);
  CheckRoundTrip(game, *state);

  state->ApplyAction(
      Action(generated::ActionKind::kChooseAndPlaceDivinity, {1, 1}));
  Check(Data(*state).current ==
        duel::NodeFrame{duel::NodeKind::kDiscardAvailableCardRequired, 0,
                        Source(duel::MaterialKind::kConspiracy, 11)});
  Check(Placement(*state, duel::MaterialKind::kBuilding, 2).known_to ==
        duel::kKnownToBoth);
  Check(HasFlag(Placement(*state, duel::MaterialKind::kBuilding, 2),
                duel::MaterialFlag::kFaceUp));
  Check(state->LegalActions() ==
        Sorted({Action(generated::ActionKind::kDiscardAvailableCard, {2}),
                Action(generated::ActionKind::kDiscardAvailableCard, {74})}));
  CheckRoundTrip(game, *state);
}

void CheckEmbezzlement() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = PreparedBuilder(game, 12);
  builder.SetCoins(0, 5)
      .SetCoins(1, 2)
      .SetAstarteCoins(1, 7)
      .SetPlacement({duel::MaterialKind::kDivinity, 4},
                    {duel::Zone::kPlayerArea, 4, 1,
                     duel::kKnownToBoth,
                     Flags({duel::MaterialFlag::kFaceUp})})
      .SetSenate(0, {2, 1, 0, 0, 0, 0}, 9)
      .SetSenate(1, {1, 0, 2, 1, 0, 0}, 8);
  auto state = builder.Build();
  state->ApplyAction(Action(generated::ActionKind::kTriggerConspiracy, {12}));
  Check(Data(*state).players[0].coins == 8);
  Check(Data(*state).players[1].coins == 0);
  Check(Data(*state).players[1].astarte_coins == 7);
  Check(Data(*state).current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 0});

  auto empty_builder = PreparedBuilder(game, 12);
  empty_builder.SetCoins(0, 5)
      .SetCoins(1, 6)
      .SetSenate(0, {0, 0, 0, 0, 0, 0}, 12)
      .SetSenate(1, {0, 0, 0, 0, 0, 0}, 12);
  auto empty = empty_builder.Build();
  empty->ApplyAction(Action(generated::ActionKind::kTriggerConspiracy, {12}));
  Check(Data(*empty).players[0].coins == 5);
  Check(Data(*empty).players[1].coins == 6);

  auto curia_builder = CuriaBuilder(game, 12);
  curia_builder.SetCoins(0, 1)
      .SetCoins(1, 3)
      .SetSenate(0, {2, 0, 0, 0, 0, 0}, 10)
      .SetSenate(1, {0, 1, 0, 0, 0, 0}, 11);
  auto curia = curia_builder.Build();
  curia->ApplyAction(Action(generated::ActionKind::kTriggerConspiracy, {12}));
  Check(Data(*curia).players[0].coins == 3);
  Check(Data(*curia).players[1].coins == 2);
  Check(Data(*curia).current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
}

void CheckForeclosure() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = PreparedBuilder(game, 13);
  builder.SetPlacement({duel::MaterialKind::kBuilding, 1}, OwnedBuilding(1, 1))
      .SetPlacement({duel::MaterialKind::kBuilding, 7}, OwnedBuilding(1, 7))
      .SetPlacement({duel::MaterialKind::kBuilding, 2}, OwnedBuilding(0, 2))
      .SetPlacement({duel::MaterialKind::kBuilding, 9}, OwnedBuilding(1, 9));
  auto state = builder.Build();
  state->ApplyAction(Action(generated::ActionKind::kTriggerConspiracy, {13}));
  Check(Data(*state).current ==
        duel::NodeFrame{duel::NodeKind::kTakeBuilding, 0,
                        Source(duel::MaterialKind::kConspiracy, 13)});
  Check(state->LegalActions() ==
        Sorted({Action(generated::ActionKind::kTakeBuilding, {1}),
                Action(generated::ActionKind::kTakeBuilding, {7})}));
  CheckRejectedAtomically(*state,
                          {Action(generated::ActionKind::kTakeBuilding, {2}),
                           Action(generated::ActionKind::kTakeBuilding, {9})});
  state->ApplyAction(Action(generated::ActionKind::kTakeBuilding, {1}));
  Check(Placement(*state, duel::MaterialKind::kBuilding, 1).owner == 0);
  Check(HasFlag(Placement(*state, duel::MaterialKind::kBuilding, 1),
                duel::MaterialFlag::kConstructed));
  Check(Data(*state).current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 0});

  auto empty_builder = PreparedBuilder(game, 13);
  empty_builder.SetPlacement({duel::MaterialKind::kBuilding, 9},
                             OwnedBuilding(1, 9));
  auto empty = empty_builder.Build();
  empty->ApplyAction(Action(generated::ActionKind::kTriggerConspiracy, {13}));
  Check(Data(*empty).current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 0});

  auto curia_builder = CuriaBuilder(game, 13);
  curia_builder.SetPlacement({duel::MaterialKind::kBuilding, 7},
                             OwnedBuilding(1, 7));
  auto curia = curia_builder.Build();
  curia->ApplyAction(Action(generated::ActionKind::kTriggerConspiracy, {13}));
  curia->ApplyAction(Action(generated::ActionKind::kTakeBuilding, {7}));
  Check(Placement(*curia, duel::MaterialKind::kBuilding, 7).owner == 0);
  Check(Data(*curia).current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
}

void CheckCoercionMembershipAndSnake() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = PreparedBuilder(game, 14);
  builder
      .SetPlacement({duel::MaterialKind::kBuilding, 21}, OwnedBuilding(0, 21))
      .SetPlacement({duel::MaterialKind::kBuilding, 34}, OwnedBuilding(0, 34))
      .SetPlacement({duel::MaterialKind::kBuilding, 42}, OwnedBuilding(1, 42))
      .SetPlacement({duel::MaterialKind::kBuilding, 35},
                    OwnedBuilding(1, 35, true))
      .SetPlacement({duel::MaterialKind::kDivinity, 3},
                    {duel::Zone::kPlayerArea, 3, 0,
                     duel::kKnownToBoth,
                     Flags({duel::MaterialFlag::kFaceUp})});
  auto state = builder.Build();
  state->ApplyAction(Action(generated::ActionKind::kTriggerConspiracy, {14}));
  Check(Data(*state).current ==
        duel::NodeFrame{duel::NodeKind::kSwapBuilding, 0,
                        Source(duel::MaterialKind::kConspiracy, 14)});
  CheckLegalActionsExecutable(*state);
  Check(Data(*state).pending ==
        std::vector<duel::NodeFrame>(
            {{duel::NodeKind::kPlayerTurn, 0},
             {duel::NodeKind::kMoveInfluence, 0,
              Source(duel::MaterialKind::kConspiracy, 14)}}));
  Check(state->LegalActions() ==
        Sorted({Action(generated::ActionKind::kSwapBuilding, {42, 21}),
                Action(generated::ActionKind::kSwapBuilding, {35, 34})}));
  CheckRejectedAtomically(
      *state, {Action(generated::ActionKind::kSwapBuilding, {21, 42}),
               Action(generated::ActionKind::kSwapBuilding, {21, 43}),
               Action(generated::ActionKind::kSwapBuilding, {34, 36})});
  state->ApplyAction(Action(generated::ActionKind::kSwapBuilding, {35, 34}));
  Check(Placement(*state, duel::MaterialKind::kBuilding, 35).owner == 0);
  Check(Placement(*state, duel::MaterialKind::kBuilding, 34).owner == 1);
  Check(!HasFlag(Placement(*state, duel::MaterialKind::kBuilding, 35),
                 duel::MaterialFlag::kSnakeMarked));
  Check(Data(*state).current ==
        duel::NodeFrame{duel::NodeKind::kMoveInfluence, 0,
                        Source(duel::MaterialKind::kConspiracy, 14)});
  state->ApplyAction(Action(generated::ActionKind::kSkipMoveInfluence));
  Check(Data(*state).current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 0});
}

void CheckCoercionPairsAndCuria() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = PreparedBuilder(game, 14);
  builder
      .SetPlacement({duel::MaterialKind::kBuilding, 14}, OwnedBuilding(0, 14))
      .SetPlacement({duel::MaterialKind::kBuilding, 34}, OwnedBuilding(0, 34))
      .SetPlacement({duel::MaterialKind::kBuilding, 16}, OwnedBuilding(1, 16))
      .SetPlacement({duel::MaterialKind::kBuilding, 35}, OwnedBuilding(1, 35));
  MoveAllProgressToDeck(builder);
  PlaceBoardProgress(builder, 1);
  PlaceBoardProgress(builder, 2);
  auto state = builder.Build();
  state->ApplyAction(Action(generated::ActionKind::kTriggerConspiracy, {14}));
  state->ApplyAction(Action(generated::ActionKind::kSwapBuilding, {35, 34}));
  Check(Data(*state).current ==
        duel::NodeFrame{duel::NodeKind::kChooseProgressToken, 0,
                        Source(duel::MaterialKind::kConspiracy, 14)});
  state->ApplyAction(Action(generated::ActionKind::kChooseProgressToken, {1}));
  Check(Data(*state).current ==
        duel::NodeFrame{duel::NodeKind::kChooseProgressToken, 1,
                        Source(duel::MaterialKind::kConspiracy, 14)});
  state->ApplyAction(Action(generated::ActionKind::kChooseProgressToken, {2}));
  Check(Data(*state).current ==
        duel::NodeFrame{duel::NodeKind::kMoveInfluence, 0,
                        Source(duel::MaterialKind::kConspiracy, 14)});
  state->ApplyAction(Action(generated::ActionKind::kSkipMoveInfluence));
  Check(Data(*state).current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 0});
  CheckRoundTrip(game, *state);

  auto curia_builder = CuriaBuilder(game, 14);
  curia_builder
      .SetPlacement({duel::MaterialKind::kBuilding, 21}, OwnedBuilding(0, 21))
      .SetPlacement({duel::MaterialKind::kBuilding, 42}, OwnedBuilding(1, 42));
  auto curia = curia_builder.Build();
  curia->ApplyAction(Action(generated::ActionKind::kTriggerConspiracy, {14}));
  curia->ApplyAction(Action(generated::ActionKind::kSwapBuilding, {42, 21}));
  curia->ApplyAction(Action(generated::ActionKind::kSkipMoveInfluence));
  Check(Data(*curia).current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
}

void CheckCoercionOpponentProgressCanCreateAnotherPair() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = PreparedBuilder(game, 14);
  builder
      .SetPlacement({duel::MaterialKind::kBuilding, 14}, OwnedBuilding(0, 14))
      .SetPlacement({duel::MaterialKind::kBuilding, 34}, OwnedBuilding(0, 34))
      .SetPlacement({duel::MaterialKind::kBuilding, 16}, OwnedBuilding(1, 16))
      .SetPlacement({duel::MaterialKind::kBuilding, 35}, OwnedBuilding(1, 35))
      .SetPlacement({duel::MaterialKind::kDivinity, 2},
                    {duel::Zone::kPlayerArea, 2, 1, duel::kKnownToBoth,
                     Flags({duel::MaterialFlag::kFaceUp})});
  MoveAllProgressToDeck(builder);
  PlaceBoardProgress(builder, 1);
  PlaceBoardProgress(builder, 2);
  PlaceBoardProgress(builder, 4);
  auto state = builder.Build();
  state->ApplyAction(Action(generated::ActionKind::kTriggerConspiracy, {14}));
  state->ApplyAction(Action(generated::ActionKind::kSwapBuilding, {35, 34}));
  state->ApplyAction(Action(generated::ActionKind::kChooseProgressToken, {1}));
  Check(Data(*state).current ==
        duel::NodeFrame{duel::NodeKind::kChooseProgressToken, 1,
                        Source(duel::MaterialKind::kConspiracy, 14)});
  state->ApplyAction(Action(generated::ActionKind::kChooseProgressToken, {4}));
  Check(Data(*state).current ==
        duel::NodeFrame{duel::NodeKind::kChooseProgressToken, 1,
                        Source(duel::MaterialKind::kProgress, 4)});
  CheckRoundTrip(game, *state);
  CheckLegalActionsExecutable(*state);
  state->ApplyAction(Action(generated::ActionKind::kChooseProgressToken, {2}));
  Check(Data(*state).current ==
        duel::NodeFrame{duel::NodeKind::kMoveInfluence, 0,
                        Source(duel::MaterialKind::kConspiracy, 14)});
  CheckRoundTrip(game, *state);
}

void CheckCoercionDoesNotRepeatNisabaPair() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = PreparedBuilder(game, 14);
  builder
      .SetPlacement({duel::MaterialKind::kBuilding, 14}, OwnedBuilding(0, 14))
      .SetPlacement({duel::MaterialKind::kBuilding, 34}, OwnedBuilding(0, 34))
      .SetPlacement({duel::MaterialKind::kBuilding, 35},
                    OwnedBuilding(1, 35, true))
      .SetPlacement({duel::MaterialKind::kDivinity, 3},
                    {duel::Zone::kPlayerArea, 3, 0, duel::kKnownToBoth,
                     Flags({duel::MaterialFlag::kFaceUp})});
  MoveAllProgressToDeck(builder);
  PlaceBoardProgress(builder, 1);
  auto state = builder.Build();
  state->ApplyAction(Action(generated::ActionKind::kTriggerConspiracy, {14}));
  state->ApplyAction(Action(generated::ActionKind::kSwapBuilding, {35, 34}));
  Check(Data(*state).current ==
        duel::NodeFrame{duel::NodeKind::kMoveInfluence, 0,
                        Source(duel::MaterialKind::kConspiracy, 14)});
}

void CheckCoercionSixScienceDraw() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = PreparedBuilder(game, 14);
  for (int id : {53, 55, 52, 15, 14, 13}) {
    builder.SetPlacement(
        {duel::MaterialKind::kBuilding, static_cast<std::int16_t>(id)},
        OwnedBuilding(0, id));
  }
  for (int id : {16, 34, 54, 36, 35, 37}) {
    builder.SetPlacement(
        {duel::MaterialKind::kBuilding, static_cast<std::int16_t>(id)},
        OwnedBuilding(1, id));
  }
  auto state = builder.Build();
  Check(rules::DistinctScientificSymbols(Data(*state), 0) == 5);
  Check(rules::DistinctScientificSymbols(Data(*state), 1) == 5);
  state->ApplyAction(Action(generated::ActionKind::kTriggerConspiracy, {14}));
  state->ApplyAction(Action(generated::ActionKind::kSwapBuilding, {16, 53}));
  Check(Data(*state).terminal ==
        duel::TerminalResult{duel::TerminalReason::kDraw,
                             open_spiel::kInvalidPlayer});
  Check(rules::DistinctScientificSymbols(Data(*state), 0) == 6);
  Check(rules::DistinctScientificSymbols(Data(*state), 1) == 6);
}

void CheckInsiderInfluence() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = PreparedBuilder(game, 15);
  builder.SetSenate(0, {2, 0, 0, 0, 0, 0}, 10)
      .SetSenate(1, {0, 2, 0, 0, 0, 0}, 10);
  PlaceDecree(builder, 9, 1);
  PlaceDecree(builder, 1, 2);
  auto state = builder.Build();
  state->ApplyAction(Action(generated::ActionKind::kTriggerConspiracy, {15}));
  Check(Data(*state).current ==
        duel::NodeFrame{duel::NodeKind::kMoveDecree, 0,
                        Source(duel::MaterialKind::kConspiracy, 15)});
  CheckLegalActionsExecutable(*state);
  Check(Data(*state).pending ==
        std::vector<duel::NodeFrame>(
            {{duel::NodeKind::kPlayerTurn, 0},
             {duel::NodeKind::kMoveInfluence, 0,
              Source(duel::MaterialKind::kConspiracy, 15)}}));
  Check(state->LegalActions() ==
        Sorted({Action(generated::ActionKind::kMoveDecree, {1, 2}),
                Action(generated::ActionKind::kMoveDecree, {2, 1})}));
  CheckRejectedAtomically(*state,
                          {Action(generated::ActionKind::kMoveDecree, {3, 2}),
                           Action(generated::ActionKind::kMoveDecree, {1, 3})});
  state->ApplyAction(Action(generated::ActionKind::kMoveDecree, {1, 2}));
  Check(Placement(*state, duel::MaterialKind::kDecree, 9).position == 22);
  Check(Placement(*state, duel::MaterialKind::kDecree, 1).position == 21);
  Check(Data(*state).tracks.conflict_position == -2);
  Check(Data(*state).current ==
        duel::NodeFrame{duel::NodeKind::kMoveInfluence, 0,
                        Source(duel::MaterialKind::kConspiracy, 15)});
  state->ApplyAction(Action(generated::ActionKind::kSkipMoveInfluence));
  Check(Data(*state).current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 0});
  CheckRoundTrip(game, *state);

  auto empty_builder = PreparedBuilder(game, 15);
  PlaceDecree(empty_builder, 1, 1);
  auto empty = empty_builder.Build();
  empty->ApplyAction(Action(generated::ActionKind::kTriggerConspiracy, {15}));
  Check(Data(*empty).current ==
        duel::NodeFrame{duel::NodeKind::kMoveInfluence, 0,
                        Source(duel::MaterialKind::kConspiracy, 15)});
  empty->ApplyAction(Action(generated::ActionKind::kSkipMoveInfluence));
  Check(Data(*empty).current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 0});

  auto curia_builder = CuriaBuilder(game, 15);
  PlaceDecree(curia_builder, 1, 1);
  PlaceDecree(curia_builder, 2, 2);
  auto curia = curia_builder.Build();
  curia->ApplyAction(Action(generated::ActionKind::kTriggerConspiracy, {15}));
  curia->ApplyAction(Action(generated::ActionKind::kMoveDecree, {1, 2}));
  curia->ApplyAction(Action(generated::ActionKind::kSkipMoveInfluence));
  Check(Data(*curia).current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
}

void CheckSabotage() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = PreparedBuilder(game, 16, 0, 1, 3);
  builder.SetCoins(1, 17);
  PlaceConstructedWonder(builder, 3, 1, 1, 1);
  PlaceConstructedWonder(builder, 4, 0, 1, 2);
  builder.SetPlacement({duel::MaterialKind::kWonder, 5},
                       {duel::Zone::kPlayerArea, 2, 1, duel::kKnownToBoth,
                        Flags({duel::MaterialFlag::kFaceUp})});
  auto state = builder.Build();
  const int score_before = rules::CivilianScore(Data(*state), 1);
  const int payment_before =
      rules::MinimumPayment(Data(*state), 1,
                            Material(duel::MaterialKind::kBuilding, 9))
          .coin_cost;
  state->ApplyAction(Action(generated::ActionKind::kTriggerConspiracy, {16}));
  Check(Data(*state).current ==
        duel::NodeFrame{duel::NodeKind::kDestroyConstructedWonder, 0,
                        Source(duel::MaterialKind::kConspiracy, 16)});
  CheckLegalActionsExecutable(*state);
  Check(
      state->LegalActions() ==
      Sorted({Action(generated::ActionKind::kDestroyConstructedWonder, {3})}));
  CheckRejectedAtomically(
      *state, {Action(generated::ActionKind::kDestroyConstructedWonder, {4}),
               Action(generated::ActionKind::kDestroyConstructedWonder, {5})});
  state->ApplyAction(
      Action(generated::ActionKind::kDestroyConstructedWonder, {3}));
  Check(
      Placement(*state, duel::MaterialKind::kWonder, 3) ==
      duel::MaterialPlacement{duel::Zone::kBox, 0, -1, duel::kKnownToBoth,
                              Flags({duel::MaterialFlag::kFaceUp})});
  Check(Placement(*state, duel::MaterialKind::kBuilding, 1) ==
        duel::MaterialPlacement{duel::Zone::kDiscard, 1, -1, duel::kKnownToBoth,
                                Flags({duel::MaterialFlag::kFaceUp})});
  Check(Data(*state).players[1].coins == 17);
  Check(Data(*state).tracks.conflict_position == 3);
  Check(score_before - rules::CivilianScore(Data(*state), 1) == 4);
  Check(payment_before == 0);
  Check(rules::MinimumPayment(Data(*state), 1,
                              Material(duel::MaterialKind::kBuilding, 9))
            .coin_cost == 2);
  Check(Data(*state).current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 0});
  CheckRoundTrip(game, *state);

  auto empty_builder = PreparedBuilder(game, 16);
  empty_builder.SetPlacement({duel::MaterialKind::kWonder, 1},
                             {duel::Zone::kPlayerArea, 1, 1, duel::kKnownToBoth,
                              Flags({duel::MaterialFlag::kFaceUp})});
  auto empty = empty_builder.Build();
  empty->ApplyAction(Action(generated::ActionKind::kTriggerConspiracy, {16}));
  Check(Data(*empty).current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 0});

  auto curia_builder = CuriaBuilder(game, 16);
  PlaceConstructedWonder(curia_builder, 1, 1, 1, 1);
  auto curia = curia_builder.Build();
  curia->ApplyAction(Action(generated::ActionKind::kTriggerConspiracy, {16}));
  curia->ApplyAction(
      Action(generated::ActionKind::kDestroyConstructedWonder, {1}));
  Check(Data(*curia).current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
}

void CheckSabotageDoesNotRestoreTheEighthWonder() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = PreparedBuilder(game, 16);
  for (int id = 1; id <= 7; ++id) {
    const open_spiel::Player owner = id % 2;
    PlaceConstructedWonder(builder, id, owner, (id + 1) / 2, id);
  }
  builder.SetPlacement({duel::MaterialKind::kWonder, 8},
                       {duel::Zone::kBox, 0, -1, duel::kKnownToNone, 0});
  auto state = builder.Build();
  Check(rules::BuiltWonderCount(Data(*state)) == 7);
  state->ApplyAction(Action(generated::ActionKind::kTriggerConspiracy, {16}));
  state->ApplyAction(
      Action(generated::ActionKind::kDestroyConstructedWonder, {1}));
  Check(rules::BuiltWonderCount(Data(*state)) == 6);
  Check(
      Placement(*state, duel::MaterialKind::kWonder, 8) ==
      duel::MaterialPlacement{duel::Zone::kBox, 0, -1, duel::kKnownToNone, 0});
}

int main() {
  CheckPoliticalManeuver();
  CheckEspionage();
  CheckTurnOfEvents();
  CheckTurnOfEventsCuriaResolvesReleasedMythologyBeforeDiscard();
  CheckEmbezzlement();
  CheckForeclosure();
  CheckCoercionMembershipAndSnake();
  CheckCoercionPairsAndCuria();
  CheckCoercionOpponentProgressCanCreateAnotherPair();
  CheckCoercionDoesNotRepeatNisabaPair();
  CheckCoercionSixScienceDraw();
  CheckInsiderInfluence();
  CheckSabotage();
  CheckSabotageDoesNotRestoreTheEighthWonder();
  return 0;
}
