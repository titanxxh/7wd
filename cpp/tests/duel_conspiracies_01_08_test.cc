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

duel::GlobalTracks Tracks(int age, open_spiel::Player actor, int conflict = 0) {
  duel::GlobalTracks tracks;
  tracks.age = age;
  tracks.game_start_player = 0;
  tracks.age_start_player = actor;
  tracks.conflict_position = static_cast<std::int8_t>(conflict);
  return tracks;
}

duel::MaterialPlacement Draft(int age, int row, int column) {
  return {duel::Zone::kDraftPool,
          static_cast<std::int16_t>(age * 1000 + row * 100 + column), -1,
          duel::kKnownToBoth, Flags({duel::MaterialFlag::kFaceUp})};
}

duel::MaterialPlacement OwnedBuilding(open_spiel::Player player, int id) {
  return {
      duel::Zone::kPlayerArea, static_cast<std::int16_t>(id),
      static_cast<std::int8_t>(player), duel::kKnownToBoth,
      Flags({duel::MaterialFlag::kFaceUp, duel::MaterialFlag::kConstructed})};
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
      Draft(age, 1, columns.at(age - 1)));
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
             int conspiracy, open_spiel::Player actor = 0, int age = 1) {
  testing::DuelFixtureBuilder builder(game);
  builder.SetCurrent({duel::NodeKind::kTriggerUnpreparedConspiracy, actor,
                      Source(duel::MaterialKind::kWonder, 13)})
      .SetPendingTurn({actor, false})
      .SetTracks(Tracks(age, actor))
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

void PlaceWonder(testing::DuelFixtureBuilder &builder, int id,
                 open_spiel::Player owner, int position, bool constructed) {
  builder.SetPlacement(
      {duel::MaterialKind::kWonder, static_cast<std::int16_t>(id)},
      {duel::Zone::kPlayerArea, static_cast<std::int16_t>(position),
       static_cast<std::int8_t>(owner), duel::kKnownToBoth,
       constructed ? Flags({duel::MaterialFlag::kFaceUp,
                            duel::MaterialFlag::kConstructed})
                   : Flags({duel::MaterialFlag::kFaceUp})});
}

void PlaceOwnedProgress(testing::DuelFixtureBuilder &builder, int id,
                        open_spiel::Player owner) {
  builder.SetPlacement(
      {duel::MaterialKind::kProgress, static_cast<std::int16_t>(id)},
      {duel::Zone::kPlayerArea, static_cast<std::int16_t>(id),
       static_cast<std::int8_t>(owner), duel::kKnownToBoth,
       Flags({duel::MaterialFlag::kFaceUp})});
}

void PlaceOwnedDivinity(testing::DuelFixtureBuilder &builder, int id,
                        open_spiel::Player owner) {
  builder.SetPlacement(
      {duel::MaterialKind::kDivinity, static_cast<std::int16_t>(id)},
      {duel::Zone::kPlayerArea, static_cast<std::int16_t>(id),
       static_cast<std::int8_t>(owner), duel::kKnownToBoth,
       Flags({duel::MaterialFlag::kFaceUp})});
}

void MoveAllProgressToDeck(testing::DuelFixtureBuilder &builder) {
  for (int id = 1; id <= 15; ++id) {
    builder.SetPlacement(
        {duel::MaterialKind::kProgress, static_cast<std::int16_t>(id)},
        {duel::Zone::kDeck, 0, -1, duel::kKnownToNone, 0});
  }
}

void MoveAllBuildingsToDeck(testing::DuelFixtureBuilder &builder) {
  for (int id = 1; id <= 91; ++id) {
    builder.SetPlacement(
        {duel::MaterialKind::kBuilding, static_cast<std::int16_t>(id)},
        {duel::Zone::kDeck, 0, -1, duel::kKnownToNone, 0});
  }
}

void PlaceBoardProgress(testing::DuelFixtureBuilder &builder, int id) {
  builder.SetPlacement(
      {duel::MaterialKind::kProgress, static_cast<std::int16_t>(id)},
      {duel::Zone::kBoard, static_cast<std::int16_t>(id), -1,
       duel::kKnownToBoth, Flags({duel::MaterialFlag::kFaceUp})});
}

void PlaceBoxProgress(testing::DuelFixtureBuilder &builder, int id) {
  builder.SetPlacement(
      {duel::MaterialKind::kProgress, static_cast<std::int16_t>(id)},
      {duel::Zone::kBox, 0, -1, duel::kKnownToNone, 0});
}

void PlaceBoxBuilding(testing::DuelFixtureBuilder &builder, int id) {
  builder.SetPlacement(
      {duel::MaterialKind::kBuilding, static_cast<std::int16_t>(id)},
      {duel::Zone::kBox, 0, -1, duel::kKnownToNone, 0});
}

void RestorePreparedScaffold(testing::DuelFixtureBuilder &builder,
                             int conspiracy, open_spiel::Player actor,
                             int age) {
  PlacePreparedConspiracy(builder, conspiracy, actor);
  PlaceSupportDraft(builder, age);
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

void CheckRejectedAtomically(
    duel::DuelState &state, std::initializer_list<open_spiel::Action> actions) {
  struct ExpectedSpielError {};
  open_spiel::SetErrorHandler(
      [](const std::string &) { throw ExpectedSpielError{}; });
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
    if (ledger_enabled) Check(state.ChanceInvocationsSince(0) == ledger);
    for (open_spiel::Player player = 0; player < 2; ++player) {
      Check(state.ObservationString(player) == observations[player]);
      Check(state.InformationStateString(player) == information[player]);
      Check(state.ObservationTensor(player) == observation_tensors[player]);
      Check(state.InformationStateTensor(player) ==
            information_tensors[player]);
    }
  }
  open_spiel::SetErrorHandler([](const std::string &) { std::abort(); });
}

void CheckExtortion() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = PreparedBuilder(game, 1);
  PlaceWonder(builder, 1, 0, 1, false);
  PlaceWonder(builder, 2, 0, 3, false);
  PlaceWonder(builder, 13, 1, 1, false);
  PlaceWonder(builder, 4, 1, 2, true);
  auto state = builder.Build();
  state->ApplyAction(Action(generated::ActionKind::kTriggerConspiracy, {1}));
  Check(Data(*state).current ==
        duel::NodeFrame{duel::NodeKind::kTakeUnconstructedWonder, 0,
                        Source(duel::MaterialKind::kConspiracy, 1)});
  Check(Data(*state).pending ==
        std::vector<duel::NodeFrame>(
            {{duel::NodeKind::kPlayerTurn, 0},
             {duel::NodeKind::kMoveInfluence, 0,
              Source(duel::MaterialKind::kConspiracy, 1)}}));
  Check(
      state->LegalActions() ==
      Sorted({Action(generated::ActionKind::kTakeUnconstructedWonder, {13})}));
  CheckRejectedAtomically(
      *state, {Action(generated::ActionKind::kTakeUnconstructedWonder, {1}),
               Action(generated::ActionKind::kTakeUnconstructedWonder, {4})});
  state->ApplyAction(
      Action(generated::ActionKind::kTakeUnconstructedWonder, {13}));
  Check(Placement(*state, duel::MaterialKind::kWonder, 13).owner == 0);
  Check(Placement(*state, duel::MaterialKind::kWonder, 13).position == 2);
  Check(!HasFlag(Placement(*state, duel::MaterialKind::kWonder, 13),
                 duel::MaterialFlag::kConstructed));
  Check(Data(*state).current ==
        duel::NodeFrame{duel::NodeKind::kMoveInfluence, 0,
                        Source(duel::MaterialKind::kConspiracy, 1)});
  state->ApplyAction(Action(generated::ActionKind::kSkipMoveInfluence));
  Check(Data(*state).current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 0});
  CheckRoundTrip(game, *state);

  auto empty_builder = PreparedBuilder(game, 1);
  PlaceWonder(empty_builder, 4, 1, 1, true);
  auto empty = empty_builder.Build();
  empty->ApplyAction(Action(generated::ActionKind::kTriggerConspiracy, {1}));
  Check(Data(*empty).current ==
        duel::NodeFrame{duel::NodeKind::kMoveInfluence, 0,
                        Source(duel::MaterialKind::kConspiracy, 1)});
  empty->ApplyAction(Action(generated::ActionKind::kSkipMoveInfluence));
  Check(Data(*empty).current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 0});
}

void CheckBlackmail() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = PreparedBuilder(game, 2);
  builder.SetCoins(0, 4).SetCoins(1, 5).SetAstarteCoins(1, 7);
  PlaceOwnedDivinity(builder, 4, 1);
  auto state = builder.Build();
  state->ApplyAction(Action(generated::ActionKind::kTriggerConspiracy, {2}));
  Check(Data(*state).players[0].coins == 7);
  Check(Data(*state).players[1].coins == 2);
  Check(Data(*state).players[1].astarte_coins == 7);
  Check(Data(*state).current ==
        duel::NodeFrame{duel::NodeKind::kMoveInfluence, 0,
                        Source(duel::MaterialKind::kConspiracy, 2)});
  state->ApplyAction(Action(generated::ActionKind::kSkipMoveInfluence));
  Check(Data(*state).current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 0});

  auto empty_builder = PreparedBuilder(game, 2);
  empty_builder.SetCoins(1, 0).SetSenate(0, {0, 0, 0, 0, 0, 0}, 12);
  auto empty = empty_builder.Build();
  empty->ApplyAction(Action(generated::ActionKind::kTriggerConspiracy, {2}));
  Check(Data(*empty).players[0].coins == 20);
  Check(Data(*empty).players[1].coins == 0);
  Check(Data(*empty).current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 0});
}

void CheckExpropriationAndSwindle() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  {
    auto builder = PreparedBuilder(game, 3);
    builder
        .SetPlacement({duel::MaterialKind::kBuilding, 21}, OwnedBuilding(1, 21))
        .SetPlacement({duel::MaterialKind::kBuilding, 17}, OwnedBuilding(1, 17))
        .SetPlacement({duel::MaterialKind::kBuilding, 22},
                      OwnedBuilding(0, 22));
    auto state = builder.Build();
    Check(rules::BlueVictoryPoints(Data(*state), 1) == 3);
    state->ApplyAction(Action(generated::ActionKind::kTriggerConspiracy, {3}));
    Check(Data(*state).current ==
          duel::NodeFrame{duel::NodeKind::kChooseOpponentBuilding, 0,
                          Source(duel::MaterialKind::kConspiracy, 3)});
    Check(
        state->LegalActions() ==
        Sorted({Action(generated::ActionKind::kChooseOpponentBuilding, {21})}));
    CheckRejectedAtomically(
        *state, {Action(generated::ActionKind::kChooseOpponentBuilding, {17}),
                 Action(generated::ActionKind::kChooseOpponentBuilding, {22})});
    state->ApplyAction(
        Action(generated::ActionKind::kChooseOpponentBuilding, {21}));
    Check(Placement(*state, duel::MaterialKind::kBuilding, 21).zone ==
          duel::Zone::kDiscard);
    Check(rules::BlueVictoryPoints(Data(*state), 1) == 0);
    Check(Data(*state).current ==
          duel::NodeFrame{duel::NodeKind::kMoveInfluence, 0,
                          Source(duel::MaterialKind::kConspiracy, 3)});
    state->ApplyAction(Action(generated::ActionKind::kSkipMoveInfluence));
    Check(Data(*state).current ==
          duel::NodeFrame{duel::NodeKind::kPlayerTurn, 0});
  }
  {
    auto builder = PreparedBuilder(game, 4);
    builder
        .SetPlacement({duel::MaterialKind::kBuilding, 17}, OwnedBuilding(1, 17))
        .SetPlacement({duel::MaterialKind::kBuilding, 21},
                      OwnedBuilding(1, 21));
    auto state = builder.Build();
    state->ApplyAction(Action(generated::ActionKind::kTriggerConspiracy, {4}));
    Check(Data(*state).current ==
          duel::NodeFrame{duel::NodeKind::kChooseOpponentBuilding, 0,
                          Source(duel::MaterialKind::kConspiracy, 4)});
    Check(
        state->LegalActions() ==
        Sorted({Action(generated::ActionKind::kChooseOpponentBuilding, {17})}));
    CheckRejectedAtomically(
        *state, {Action(generated::ActionKind::kChooseOpponentBuilding, {21})});
    state->ApplyAction(
        Action(generated::ActionKind::kChooseOpponentBuilding, {17}));
    Check(Placement(*state, duel::MaterialKind::kBuilding, 17).zone ==
          duel::Zone::kDiscard);
    Check(Data(*state).current ==
          duel::NodeFrame{duel::NodeKind::kMoveInfluence, 0,
                          Source(duel::MaterialKind::kConspiracy, 4)});
    state->ApplyAction(Action(generated::ActionKind::kSkipMoveInfluence));
    Check(Data(*state).current ==
          duel::NodeFrame{duel::NodeKind::kPlayerTurn, 0});
  }
  for (int conspiracy : {3, 4}) {
    auto builder = PreparedBuilder(game, conspiracy);
    auto state = builder.Build();
    state->ApplyAction(Action(generated::ActionKind::kTriggerConspiracy,
                              {static_cast<std::int16_t>(conspiracy)}));
    Check(Data(*state).current ==
          duel::NodeFrame{duel::NodeKind::kMoveInfluence, 0,
                          Source(duel::MaterialKind::kConspiracy,
                                 conspiracy)});
    state->ApplyAction(Action(generated::ActionKind::kSkipMoveInfluence));
    Check(Data(*state).current ==
          duel::NodeFrame{duel::NodeKind::kPlayerTurn, 0});
  }
}

void CheckObscurantismPublicSourcesAndLockedEffect() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  {
    auto builder = PreparedBuilder(game, 5);
    MoveAllProgressToDeck(builder);
    PlaceBoardProgress(builder, 7);
    auto state = builder.BuildWithChanceLedger();
    state->ApplyAction(Action(generated::ActionKind::kTriggerConspiracy, {5}));
    Check(Data(*state).current ==
          duel::NodeFrame{duel::NodeKind::kLockProgressToken, 0,
                          Source(duel::MaterialKind::kConspiracy, 5)});
    CheckLegalActionsExecutable(*state);
    Check(state->LegalActions() ==
          Sorted({Action(generated::ActionKind::kLockProgressToken, {7})}));
    state->ApplyAction(Action(generated::ActionKind::kLockProgressToken, {7}));
    const auto &locked = Placement(*state, duel::MaterialKind::kProgress, 7);
    Check(locked.zone == duel::Zone::kConspiracyFoundation);
    Check(locked.position == 5);
    Check(locked.known_to == duel::kKnownToBoth);
    Check(HasFlag(locked, duel::MaterialFlag::kLocked));
    Check(!HasFlag(locked, duel::MaterialFlag::kFaceUp));
    Check(Data(*state).current ==
          duel::NodeFrame{duel::NodeKind::kPlayerTurn, 0});
    const auto ledger = state->ChanceInvocationsSince(0);
    Check(ledger.size() == 1);
    Check(ledger[0].scope == duel::ChanceScope::kObscurantismSelection);
    Check(ledger[0].initial_candidates.empty());
  }
  {
    auto builder = PreparedBuilder(game, 5);
    MoveAllProgressToDeck(builder);
    PlaceOwnedProgress(builder, 4, 1);
    auto state = builder.BuildWithChanceLedger();
    Check(rules::DistinctScientificSymbols(Data(*state), 1) == 1);
    state->ApplyAction(Action(generated::ActionKind::kTriggerConspiracy, {5}));
    Check(state->LegalActions() ==
          Sorted({Action(generated::ActionKind::kLockProgressToken, {4})}));
    state->ApplyAction(Action(generated::ActionKind::kLockProgressToken, {4}));
    Check(rules::DistinctScientificSymbols(Data(*state), 1) == 0);
    Check(Data(*state).players[1].coins == 20);
    Check(HasFlag(Placement(*state, duel::MaterialKind::kProgress, 4),
                  duel::MaterialFlag::kLocked));
  }
}

std::unique_ptr<duel::DuelState>
ObscurantismBoxState(const std::shared_ptr<const open_spiel::Game> &game,
                     std::array<int, 2> candidates) {
  auto builder = PreparedBuilder(game, 5);
  MoveAllProgressToDeck(builder);
  for (int id : candidates)
    PlaceBoxProgress(builder, id);
  auto state = builder.BuildWithChanceLedger();
  state->ApplyAction(Action(generated::ActionKind::kTriggerConspiracy, {5}));
  return state;
}

void CheckObscurantismBoxPrivacyAndMembership() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto left = ObscurantismBoxState(game, {4, 7});
  auto right = ObscurantismBoxState(game, {6, 8});
  Check(left->CurrentPlayer() == open_spiel::kChancePlayerId);
  Check(right->CurrentPlayer() == open_spiel::kChancePlayerId);
  Check(left->CurrentChanceDescriptor()->scope ==
        duel::ChanceScope::kObscurantismSelection);
  Check(right->CurrentChanceDescriptor()->scope ==
        duel::ChanceScope::kObscurantismSelection);
  Check(left->ObservationString(0) != right->ObservationString(0));
  Check(left->InformationStateString(0) != right->InformationStateString(0));
  Check(left->ObservationString(1) == right->ObservationString(1));
  Check(left->InformationStateString(1) == right->InformationStateString(1));
  left->ApplyAction(0);
  right->ApplyAction(0);
  Check(Data(*left).current ==
        duel::NodeFrame{duel::NodeKind::kLockProgressToken, 0,
                        Source(duel::MaterialKind::kConspiracy, 5)});
  Check(Data(*right).current ==
        duel::NodeFrame{duel::NodeKind::kLockProgressToken, 0,
                        Source(duel::MaterialKind::kConspiracy, 5)});
  Check(left->LegalActions() ==
        Sorted({Action(generated::ActionKind::kLockProgressToken, {4}),
                Action(generated::ActionKind::kLockProgressToken, {7})}));
  Check(right->LegalActions() ==
        Sorted({Action(generated::ActionKind::kLockProgressToken, {6}),
                Action(generated::ActionKind::kLockProgressToken, {8})}));
  CheckRejectedAtomically(
      *left, {Action(generated::ActionKind::kLockProgressToken, {1})});
  left->ApplyAction(Action(generated::ActionKind::kLockProgressToken, {4}));
  right->ApplyAction(Action(generated::ActionKind::kLockProgressToken, {6}));
  Check(left->ObservationString(1) == right->ObservationString(1));
  Check(left->InformationStateString(1) == right->InformationStateString(1));
  Check(Placement(*left, duel::MaterialKind::kProgress, 4).known_to ==
        duel::KnownToPlayer(0));
  Check(HasFlag(Placement(*left, duel::MaterialKind::kProgress, 4),
                duel::MaterialFlag::kLocked));
  Check(
      Placement(*left, duel::MaterialKind::kProgress, 7) ==
      duel::MaterialPlacement{duel::Zone::kBox, 0, -1, duel::kKnownToNone, 0});
  const auto ledger = left->ChanceInvocationsSince(0);
  Check(ledger.size() == 1);
  Check(ledger[0].initial_candidates ==
        std::vector<duel::MaterialIndex>(
            {Material(duel::MaterialKind::kProgress, 4),
             Material(duel::MaterialKind::kProgress, 7)}));

  auto empty_builder = PreparedBuilder(game, 5);
  MoveAllProgressToDeck(empty_builder);
  auto empty = empty_builder.BuildWithChanceLedger();
  empty->ApplyAction(Action(generated::ActionKind::kTriggerConspiracy, {5}));
  Check(Data(*empty).current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 0});
  const auto empty_ledger = empty->ChanceInvocationsSince(0);
  Check(empty_ledger.size() == 1);
  Check(empty_ledger[0].initial_candidates.empty());
}

void CheckCoup() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  for (open_spiel::Player actor : {0, 1}) {
    auto builder = PreparedBuilder(game, 6, actor);
    builder.SetCoins(1 - actor, 2);
    PlaceOwnedProgress(builder, 14, actor);
    auto state = builder.Build();
    state->ApplyAction(Action(generated::ActionKind::kTriggerConspiracy, {6}));
    Check(Data(*state).tracks.conflict_position == (actor == 0 ? 2 : -2));
    Check(Data(*state).players[1 - actor].coins == 0);
    Check(Data(*state).current ==
          duel::NodeFrame{duel::NodeKind::kPlayerTurn, actor});
  }

  auto token_builder = PreparedBuilder(game, 6, 0, 1, 2);
  auto token = token_builder.Build();
  token->ApplyAction(Action(generated::ActionKind::kTriggerConspiracy, {6}));
  Check(Data(*token).tracks.military_tokens[2] ==
        duel::MilitaryTokenState::kApplied);
  Check(Data(*token).current ==
        duel::NodeFrame{duel::NodeKind::kPlaceInfluenceForced, 0,
                        duel::MilitaryTokenNodeSource(2)});
  Check(Data(*token).pending ==
        std::vector<duel::NodeFrame>(
            {{duel::NodeKind::kPlayerTurn, 0},
             {duel::NodeKind::kCheckImmediateTerminal, 0,
              Source(duel::MaterialKind::kConspiracy, 6)},
             {duel::NodeKind::kEndMilitaryBatch, 0,
              Source(duel::MaterialKind::kConspiracy, 6)},
             {duel::NodeKind::kResolveMilitaryStep, 0,
              Source(duel::MaterialKind::kConspiracy, 6)}}));
  token->ApplyAction(Action(generated::ActionKind::kPlaceInfluence, {2}));
  Check(Data(*token).tracks.conflict_position == 4);
  Check(Data(*token).senate_influence[0][1] == 1);
  Check(Data(*token).current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 0});
  CheckRoundTrip(game, *token);
}

void CheckPropertyFraud() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  {
    auto builder = PreparedBuilder(game, 7);
    builder.SetCoins(0, 0)
        .SetPlacement({duel::MaterialKind::kBuilding, 9}, Draft(1, 1, 5))
        .SetPlacement({duel::MaterialKind::kBuilding, 17}, Draft(1, 2, 4));
    auto state = builder.Build();
    state->ApplyAction(Action(generated::ActionKind::kTriggerConspiracy, {7}));
    Check(Data(*state).current ==
          duel::NodeFrame{duel::NodeKind::kConstructLastRowBuilding, 0,
                          Source(duel::MaterialKind::kConspiracy, 7)});
    CheckLegalActionsExecutable(*state);
    Check(state->LegalActions() ==
          Sorted({Action(generated::ActionKind::kConstructBuilding, {9})}));
    CheckRejectedAtomically(
        *state, {Action(generated::ActionKind::kConstructBuilding, {17}),
                 Action(generated::ActionKind::kConstructBuilding, {74})});
    state->ApplyAction(Action(generated::ActionKind::kConstructBuilding, {9}));
    Check(Data(*state).players[0].coins == 0);
    Check(Data(*state).tracks.conflict_position == 1);
    Check(Placement(*state, duel::MaterialKind::kBuilding, 9).zone ==
          duel::Zone::kPlayerArea);
    Check(HasFlag(Placement(*state, duel::MaterialKind::kBuilding, 9),
                  duel::MaterialFlag::kConstructed));
    Check(Data(*state).current ==
          duel::NodeFrame{duel::NodeKind::kPlayerTurn, 0});
  }
  {
    auto builder = PreparedBuilder(game, 7);
    MoveAllProgressToDeck(builder);
    builder.SetCoins(0, 10)
        .SetPlacement({duel::MaterialKind::kBuilding, 13}, Draft(1, 1, 5))
        .SetPlacement({duel::MaterialKind::kBuilding, 37},
                      OwnedBuilding(0, 37));
    PlaceBoardProgress(builder, 1);
    auto state = builder.Build();
    state->ApplyAction(Action(generated::ActionKind::kTriggerConspiracy, {7}));
    state->ApplyAction(Action(generated::ActionKind::kConstructBuilding, {13}));
    Check(Data(*state).players[0].coins == 10);
    Check(Data(*state).current ==
          duel::NodeFrame{duel::NodeKind::kChooseProgressToken, 0,
                          Source(duel::MaterialKind::kBuilding, 13)});
    Check(state->LegalActions() ==
          Sorted({Action(generated::ActionKind::kChooseProgressToken, {1})}));
    state->ApplyAction(
        Action(generated::ActionKind::kChooseProgressToken, {1}));
    Check(Data(*state).players[0].coins == 16);
    Check(Data(*state).current ==
          duel::NodeFrame{duel::NodeKind::kPlayerTurn, 0});
  }
  {
    auto builder = PreparedBuilder(game, 7);
    auto state = builder.Build();
    state->ApplyAction(Action(generated::ActionKind::kTriggerConspiracy, {7}));
    Check(Data(*state).current ==
          duel::NodeFrame{duel::NodeKind::kPlayerTurn, 0});
  }
}

testing::DuelFixtureBuilder
TreasonBuilder(const std::shared_ptr<const open_spiel::Game> &game,
               bool curia = false) {
  auto builder =
      curia ? CuriaBuilder(game, 8, 0, 2) : PreparedBuilder(game, 8, 0, 2);
  MoveAllBuildingsToDeck(builder);
  if (curia) {
    PlaceUnpreparedConspiracy(builder, 8, 0);
  } else {
    PlacePreparedConspiracy(builder, 8, 0);
  }
  PlaceSupportDraft(builder, 2);
  return builder;
}

void CheckTreasonMembershipAndResolver() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  {
    auto builder = TreasonBuilder(game);
    builder.SetCoins(0, 0);
    PlaceBoxBuilding(builder, 29);
    PlaceBoxBuilding(builder, 47);
    PlaceBoxBuilding(builder, 75);
    PlaceBoxBuilding(builder, 87);
    auto state = builder.Build();
    state->ApplyAction(Action(generated::ActionKind::kTriggerConspiracy, {8}));
    Check(Data(*state).current ==
          duel::NodeFrame{duel::NodeKind::kConstructBuildingFromBox, 0,
                          Source(duel::MaterialKind::kConspiracy, 8)});
    CheckLegalActionsExecutable(*state);
    Check(state->LegalActions() ==
          Sorted({Action(generated::ActionKind::kConstructBuildingFromBox,
                         {29})}));
    CheckRejectedAtomically(
        *state,
        {Action(generated::ActionKind::kConstructBuildingFromBox, {47}),
         Action(generated::ActionKind::kConstructBuildingFromBox, {75}),
         Action(generated::ActionKind::kConstructBuildingFromBox, {87})});
    state->ApplyAction(
        Action(generated::ActionKind::kConstructBuildingFromBox, {29}));
    Check(Data(*state).players[0].coins == 0);
    Check(Data(*state).tracks.conflict_position == 1);
    Check(Placement(*state, duel::MaterialKind::kBuilding, 29).zone ==
          duel::Zone::kPlayerArea);
    Check(HasFlag(Placement(*state, duel::MaterialKind::kBuilding, 29),
                  duel::MaterialFlag::kConstructed));
    Check(Data(*state).current ==
          duel::NodeFrame{duel::NodeKind::kPlayerTurn, 0});
  }
  {
    auto builder = TreasonBuilder(game);
    MoveAllProgressToDeck(builder);
    builder.SetCoins(0, 10).SetPlacement({duel::MaterialKind::kBuilding, 16},
                                         OwnedBuilding(0, 16));
    PlaceBoxBuilding(builder, 34);
    PlaceBoardProgress(builder, 1);
    auto state = builder.Build();
    state->ApplyAction(Action(generated::ActionKind::kTriggerConspiracy, {8}));
    state->ApplyAction(
        Action(generated::ActionKind::kConstructBuildingFromBox, {34}));
    Check(Data(*state).players[0].coins == 10);
    Check(Data(*state).current ==
          duel::NodeFrame{duel::NodeKind::kChooseProgressToken, 0,
                          Source(duel::MaterialKind::kBuilding, 34)});
    state->ApplyAction(
        Action(generated::ActionKind::kChooseProgressToken, {1}));
    Check(Data(*state).players[0].coins == 16);
    Check(Data(*state).current ==
          duel::NodeFrame{duel::NodeKind::kPlayerTurn, 0});
  }
  {
    auto builder = TreasonBuilder(game, true);
    PlaceBoxBuilding(builder, 29);
    auto state = builder.Build();
    state->ApplyAction(Action(generated::ActionKind::kTriggerConspiracy, {8}));
    state->ApplyAction(
        Action(generated::ActionKind::kConstructBuildingFromBox, {29}));
    Check(Data(*state).current ==
          duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
  }
  {
    auto builder = TreasonBuilder(game);
    auto state = builder.Build();
    state->ApplyAction(Action(generated::ActionKind::kTriggerConspiracy, {8}));
    Check(Data(*state).current ==
          duel::NodeFrame{duel::NodeKind::kPlayerTurn, 0});
  }
}

std::unique_ptr<duel::DuelState>
TreasonPrivateState(const std::shared_ptr<const open_spiel::Game> &game,
                    int candidate, int hidden) {
  auto builder = TreasonBuilder(game);
  PlaceBoxBuilding(builder, candidate);
  builder.SetPlacement(
      {duel::MaterialKind::kBuilding, static_cast<std::int16_t>(hidden)},
      {duel::Zone::kDeck, 0, -1, duel::kKnownToNone, 0});
  auto state = builder.Build();
  state->ApplyAction(Action(generated::ActionKind::kTriggerConspiracy, {8}));
  return state;
}

void CheckTreasonPrivacy() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto left = TreasonPrivateState(game, 29, 31);
  auto right = TreasonPrivateState(game, 31, 29);
  Check(left->ObservationString(0) != right->ObservationString(0));
  Check(left->InformationStateString(0) != right->InformationStateString(0));
  Check(left->ObservationString(1) == right->ObservationString(1));
  Check(left->InformationStateString(1) == right->InformationStateString(1));
  left->ApplyAction(
      Action(generated::ActionKind::kConstructBuildingFromBox, {29}));
  right->ApplyAction(
      Action(generated::ActionKind::kConstructBuildingFromBox, {31}));
  Check(left->ObservationString(1) != right->ObservationString(1));
  Check(Placement(*left, duel::MaterialKind::kBuilding, 31).known_to ==
        duel::kKnownToNone);
  CheckRoundTrip(game, *left);
}

int main() {
  CheckExtortion();
  CheckBlackmail();
  CheckExpropriationAndSwindle();
  CheckObscurantismPublicSourcesAndLockedEffect();
  CheckObscurantismBoxPrivacyAndMembership();
  CheckCoup();
  CheckPropertyFraud();
  CheckTreasonMembershipAndResolver();
  CheckTreasonPrivacy();
  return 0;
}
