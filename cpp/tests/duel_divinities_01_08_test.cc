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
#include <vector>

#include "cpp/game/duel_rules.h"
#include "cpp/testing/duel_fixture_builder.h"
#include "nlohmann/json.hpp"
#include "open_spiel/spiel.h"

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

duel::MaterialIndex Material(duel::MaterialKind kind, int id) {
  const auto material =
      duel::ToMaterialIndex({kind, static_cast<std::int16_t>(id)});
  Check(material.has_value());
  return *material;
}

duel::MaterialFlags FaceUp() {
  return static_cast<duel::MaterialFlags>(duel::MaterialFlag::kFaceUp);
}

duel::MaterialFlags Flags(
    std::initializer_list<duel::MaterialFlag> flags) {
  duel::MaterialFlags value = 0;
  for (duel::MaterialFlag flag : flags) {
    value |= static_cast<duel::MaterialFlags>(flag);
  }
  return value;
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

struct ExpectedSpielError {};

void ThrowSpielError(const std::string&) { throw ExpectedSpielError{}; }
void AbortSpielError(const std::string&) { std::abort(); }

void CheckRejectedAtomically(duel::DuelState& state,
                             open_spiel::Action action) {
  const std::string serialized = state.Serialize();
  const auto history = state.FullHistory();
  const auto legal = state.LegalActions();
  const int move_number = state.MoveNumber();
  const auto ledger = state.ChanceInvocationsSince(0);
  const std::array<std::string, 2> observations{
      state.ObservationString(0), state.ObservationString(1)};
  const std::array<std::string, 2> information_states{
      state.InformationStateString(0), state.InformationStateString(1)};
  const std::array<std::vector<float>, 2> observation_tensors{
      state.ObservationTensor(0), state.ObservationTensor(1)};
  const std::array<std::vector<float>, 2> information_tensors{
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
  Check(state.ChanceInvocationsSince(0) == ledger);
  for (open_spiel::Player player = 0; player < 2; ++player) {
    Check(state.ObservationString(player) == observations[player]);
    Check(state.InformationStateString(player) ==
          information_states[player]);
    Check(state.ObservationTensor(player) == observation_tensors[player]);
    Check(state.InformationStateTensor(player) ==
          information_tensors[player]);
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

void CheckLegalActionsExecutable(const duel::DuelState& state) {
  const auto legal = state.LegalActions();
  Check(!legal.empty());
  Check(std::is_sorted(legal.begin(), legal.end()));
  Check(std::adjacent_find(legal.begin(), legal.end()) == legal.end());
  for (open_spiel::Action action : legal) {
    auto clone = state.Clone();
    clone->ApplyAction(action);
  }
}

testing::DuelFixtureBuilder TurnBuilder(
    const std::shared_ptr<const open_spiel::Game>& game,
    open_spiel::Player actor = 0, int conflict = 0) {
  duel::GlobalTracks tracks;
  tracks.age = 2;
  tracks.game_start_player = 0;
  tracks.age_start_player = actor;
  tracks.conflict_position = static_cast<std::int8_t>(conflict);
  testing::DuelFixtureBuilder builder(game);
  builder.SetCurrent({duel::NodeKind::kPlayerTurn, actor})
      .SetTracks(tracks)
      .SetTerminal(
          {duel::TerminalReason::kNone, open_spiel::kInvalidPlayer})
      .SetCoins(0, 20)
      .SetCoins(1, 20)
      .SetPlacement({duel::MaterialKind::kBuilding, 1},
                    {duel::Zone::kDraftPool, 2505, -1,
                     duel::kKnownToBoth, FaceUp()});
  return builder;
}

testing::DuelFixtureBuilder FreeDivinityBuilder(
    const std::shared_ptr<const open_spiel::Game>& game, int divinity_id,
    open_spiel::Player actor = 0) {
  duel::GlobalTracks tracks;
  tracks.age = 2;
  tracks.game_start_player = 0;
  tracks.age_start_player = actor;
  testing::DuelFixtureBuilder builder(game);
  builder.SetCurrent(
             {duel::NodeKind::kChooseDivinityFromDeck, actor,
              duel::MaterialNodeSource(
                  Material(duel::MaterialKind::kWonder, 16))})
      .SetPendingTurn({actor, false})
      .SetTracks(tracks)
      .SetTerminal(
          {duel::TerminalReason::kNone, open_spiel::kInvalidPlayer})
      .SetCoins(0, 20)
      .SetCoins(1, 20)
      .SetPlacement({duel::MaterialKind::kBuilding, 1},
                    {duel::Zone::kDraftPool, 2505, -1,
                     duel::kKnownToBoth, FaceUp()})
      .SetPlacement(
          {duel::MaterialKind::kWonder, 16},
          {duel::Zone::kPlayerArea, 16, static_cast<std::int8_t>(actor),
           duel::kKnownToBoth,
           Flags({duel::MaterialFlag::kFaceUp,
                  duel::MaterialFlag::kConstructed})})
      .SetPlacement(
          {duel::MaterialKind::kDivinity,
           static_cast<std::int16_t>(divinity_id)},
          {duel::Zone::kSelection, 1601, -1, duel::kKnownToBoth,
           FaceUp()});
  return builder;
}

void PlacePantheonDivinity(testing::DuelFixtureBuilder& builder, int id,
                           int space = 6) {
  builder.SetPlacement(
      {duel::MaterialKind::kDivinity, static_cast<std::int16_t>(id)},
      {duel::Zone::kPantheon, static_cast<std::int16_t>(space), -1,
       duel::kKnownToBoth, FaceUp()});
}

void PlaceOwnedDivinity(testing::DuelFixtureBuilder& builder, int id,
                        open_spiel::Player player) {
  builder.SetPlacement(
      {duel::MaterialKind::kDivinity, static_cast<std::int16_t>(id)},
      {duel::Zone::kPlayerArea, static_cast<std::int16_t>(id),
       static_cast<std::int8_t>(player), duel::kKnownToBoth, FaceUp()});
}

void PlaceEnkiReward(testing::DuelFixtureBuilder& builder, int id,
                     int position) {
  builder.SetPlacement(
      {duel::MaterialKind::kProgress, static_cast<std::int16_t>(id)},
      {duel::Zone::kSelection, static_cast<std::int16_t>(2800 + position),
       -1, duel::kKnownToBoth, FaceUp()});
}

void PlaceOwnedProgress(testing::DuelFixtureBuilder& builder, int id,
                        open_spiel::Player player) {
  builder.SetPlacement(
      {duel::MaterialKind::kProgress, static_cast<std::int16_t>(id)},
      {duel::Zone::kPlayerArea, static_cast<std::int16_t>(id),
       static_cast<std::int8_t>(player), duel::kKnownToBoth, FaceUp()});
}

void PlaceBoardProgress(testing::DuelFixtureBuilder& builder, int id,
                        int position) {
  builder.SetPlacement(
      {duel::MaterialKind::kProgress, static_cast<std::int16_t>(id)},
      {duel::Zone::kBoard, static_cast<std::int16_t>(position), -1,
       duel::kKnownToBoth, FaceUp()});
}

void PlaceConstructedBuilding(testing::DuelFixtureBuilder& builder, int id,
                              open_spiel::Player player) {
  builder.SetPlacement(
      {duel::MaterialKind::kBuilding, static_cast<std::int16_t>(id)},
      {duel::Zone::kPlayerArea, static_cast<std::int16_t>(id),
       static_cast<std::int8_t>(player), duel::kKnownToBoth,
       static_cast<duel::MaterialFlags>(duel::MaterialFlag::kFaceUp) |
           static_cast<duel::MaterialFlags>(
               duel::MaterialFlag::kConstructed)});
}

void PlaceDiscardedBuilding(testing::DuelFixtureBuilder& builder, int id) {
  builder.SetPlacement(
      {duel::MaterialKind::kBuilding, static_cast<std::int16_t>(id)},
      {duel::Zone::kDiscard, static_cast<std::int16_t>(id), -1,
       duel::kKnownToBoth, FaceUp()});
}

void CheckRoundTrip(const std::shared_ptr<const open_spiel::Game>& game,
                    const duel::DuelState& state) {
  const auto restored = game->DeserializeState(state.Serialize());
  Check(restored->Serialize() == state.Serialize());
  Check(restored->LegalActions() == state.LegalActions());
  for (open_spiel::Player player = 0; player < 2; ++player) {
    Check(restored->ObservationString(player) ==
          state.ObservationString(player));
    Check(restored->InformationStateString(player) ==
          state.InformationStateString(player));
    Check(restored->ObservationTensor(player) ==
          state.ObservationTensor(player));
    Check(restored->InformationStateTensor(player) ==
          state.InformationStateTensor(player));
  }
}

void PaidEnkiChoosesOneRewardAndReturnsTheOther() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = TurnBuilder(game);
  PlacePantheonDivinity(builder, 1);
  PlaceEnkiReward(builder, 1, 1);
  PlaceEnkiReward(builder, 2, 2);
  auto state = builder.BuildWithChanceLedger();

  const auto activate =
      Action(generated::ActionKind::kActivateDivinity, {1});
  const auto legal = state->LegalActions();
  Check(std::binary_search(legal.begin(), legal.end(), activate));
  state->ApplyAction(activate);

  const auto& choosing = testing::DuelFixtureBuilder::Data(*state);
  Check(choosing.current ==
        duel::NodeFrame{
            duel::NodeKind::kChooseEnkiProgressToken, 0,
            duel::MaterialNodeSource(Material(duel::MaterialKind::kDivinity, 1))});
  Check(choosing.pending_turn == duel::PendingTurn{0, false});
  Check(choosing.players[0].coins == 17);
  CheckRoundTrip(game, *state);
  CheckDeserializeRejected(game, *state, [](Json& json) {
    json["data"]["materials"][Material(duel::MaterialKind::kDivinity, 1)] =
        Json::array({static_cast<int>(duel::Zone::kPantheon), 6, -1,
                     duel::kKnownToBoth, FaceUp()});
  });

  const auto choose =
      Action(generated::ActionKind::kChooseEnkiProgressToken, {1});
  Check(state->LegalActions() ==
        std::vector<open_spiel::Action>{
            choose,
            Action(generated::ActionKind::kChooseEnkiProgressToken, {2})});
  state->ApplyAction(choose);

  const auto& resolved = testing::DuelFixtureBuilder::Data(*state);
  Check(resolved.current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
  Check(resolved.materials[Material(duel::MaterialKind::kProgress, 1)] ==
        duel::MaterialPlacement{duel::Zone::kPlayerArea, 1, 0,
                                duel::kKnownToBoth, FaceUp()});
  Check(resolved.materials[Material(duel::MaterialKind::kProgress, 2)] ==
        duel::MaterialPlacement{duel::Zone::kBox, 0, -1,
                                duel::kKnownToNone, 0});
}

void EnkiProgressChoiceAppliesNormalImmediateCoins() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = TurnBuilder(game);
  PlacePantheonDivinity(builder, 1);
  PlaceEnkiReward(builder, 1, 1);
  PlaceEnkiReward(builder, 2, 2);
  auto state = builder.BuildWithChanceLedger();

  state->ApplyAction(
      Action(generated::ActionKind::kActivateDivinity, {1}));
  const int coins_after_activation =
      testing::DuelFixtureBuilder::Data(*state).players[0].coins;
  state->ApplyAction(
      Action(generated::ActionKind::kChooseEnkiProgressToken, {1}));

  Check(testing::DuelFixtureBuilder::Data(*state).players[0].coins ==
        coins_after_activation + 6);
}

void EnkiLawPairsWithOwnedIshtar() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = TurnBuilder(game);
  PlacePantheonDivinity(builder, 1);
  PlaceOwnedDivinity(builder, 2, 0);
  PlaceEnkiReward(builder, 4, 1);
  PlaceEnkiReward(builder, 1, 2);
  PlaceBoardProgress(builder, 5, 1);
  auto state = builder.BuildWithChanceLedger();

  state->ApplyAction(
      Action(generated::ActionKind::kActivateDivinity, {1}));
  state->ApplyAction(
      Action(generated::ActionKind::kChooseEnkiProgressToken, {4}));

  const auto& data = testing::DuelFixtureBuilder::Data(*state);
  Check(data.current ==
        duel::NodeFrame{
            duel::NodeKind::kChooseProgressToken, 0,
            duel::MaterialNodeSource(Material(duel::MaterialKind::kProgress, 4))});
  Check(data.pending_turn == duel::PendingTurn{0, false});
}

void EnkiLawCanWinScientificVictoryImmediately() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = TurnBuilder(game);
  PlacePantheonDivinity(builder, 1);
  PlaceEnkiReward(builder, 4, 1);
  PlaceEnkiReward(builder, 1, 2);
  for (int id : {13, 14, 15, 52, 53}) {
    PlaceConstructedBuilding(builder, id, 0);
  }
  auto state = builder.BuildWithChanceLedger();

  state->ApplyAction(
      Action(generated::ActionKind::kActivateDivinity, {1}));
  state->ApplyAction(
      Action(generated::ActionKind::kChooseEnkiProgressToken, {4}));

  const auto& data = testing::DuelFixtureBuilder::Data(*state);
  Check(data.terminal == duel::TerminalResult{
                             duel::TerminalReason::kScientific, 0});
  Check(data.pending.empty());
  Check(!data.pending_turn.has_value());
}

void EnkiRevealAndActivationHandleZeroOneAndManyRewards() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  for (int candidate_count : {0, 1, 3}) {
    auto builder = TurnBuilder(game);
    PlacePantheonDivinity(builder, 1);
    auto state = builder.BuildWithChanceLedger();
    std::vector<duel::MaterialIndex> candidates;
    for (int id = 1; id <= candidate_count; ++id) {
      candidates.push_back(Material(duel::MaterialKind::kProgress, id));
    }
    testing::DuelFixtureBuilder::StartEnkiShuffle(*state, 0, candidates);
    while (state->CurrentPlayer() == open_spiel::kChancePlayerId) {
      state->ApplyAction(0);
    }
    int rewards = 0;
    int returned = 0;
    for (int id = 1; id <= candidate_count; ++id) {
      const auto& placement = testing::DuelFixtureBuilder::Data(*state)
                                  .materials[Material(
                                      duel::MaterialKind::kProgress, id)];
      if (placement.zone == duel::Zone::kSelection) ++rewards;
      if (placement.zone == duel::Zone::kBox) ++returned;
    }
    Check(rewards == std::min(candidate_count, 2));
    Check(returned == std::max(0, candidate_count - 2));
    CheckRoundTrip(game, *state);
  }

  auto empty_builder = TurnBuilder(game);
  PlacePantheonDivinity(empty_builder, 1);
  auto empty = empty_builder.BuildWithChanceLedger();
  empty->ApplyAction(
      Action(generated::ActionKind::kActivateDivinity, {1}));
  Check(testing::DuelFixtureBuilder::Data(*empty).current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});

  auto one_builder = TurnBuilder(game);
  PlacePantheonDivinity(one_builder, 1);
  PlaceEnkiReward(one_builder, 2, 1);
  auto one = one_builder.BuildWithChanceLedger();
  one->ApplyAction(
      Action(generated::ActionKind::kActivateDivinity, {1}));
  Check(one->LegalActions() ==
        std::vector<open_spiel::Action>{Action(
            generated::ActionKind::kChooseEnkiProgressToken, {2})});
  CheckLegalActionsExecutable(*one);
}

void IshtarPairsWithLawBeforeTheTurnEnds() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = TurnBuilder(game);
  PlacePantheonDivinity(builder, 2);
  PlaceOwnedProgress(builder, 4, 0);
  PlaceBoardProgress(builder, 5, 1);
  auto state = builder.BuildWithChanceLedger();

  state->ApplyAction(
      Action(generated::ActionKind::kActivateDivinity, {2}));
  const auto& choosing = testing::DuelFixtureBuilder::Data(*state);
  Check(choosing.current ==
        duel::NodeFrame{
            duel::NodeKind::kChooseProgressToken, 0,
            duel::MaterialNodeSource(Material(duel::MaterialKind::kDivinity, 2))});
  Check(choosing.pending_turn == duel::PendingTurn{0, false});
  CheckRoundTrip(game, *state);

  state->ApplyAction(
      Action(generated::ActionKind::kChooseProgressToken, {5}));
  const auto& resolved = testing::DuelFixtureBuilder::Data(*state);
  Check(resolved.current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
  Check(resolved.materials[Material(duel::MaterialKind::kProgress, 5)] ==
        duel::MaterialPlacement{duel::Zone::kPlayerArea, 5, 0,
                                duel::kKnownToBoth, FaceUp()});
}

void IshtarCanWinScientificVictoryImmediately() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = TurnBuilder(game);
  PlacePantheonDivinity(builder, 2);
  for (int id : {13, 14, 15, 52, 53}) {
    PlaceConstructedBuilding(builder, id, 0);
  }
  auto state = builder.BuildWithChanceLedger();

  state->ApplyAction(
      Action(generated::ActionKind::kActivateDivinity, {2}));
  const auto& data = testing::DuelFixtureBuilder::Data(*state);
  Check(data.current == duel::NodeFrame{duel::NodeKind::kTerminal,
                                        open_spiel::kTerminalPlayerId});
  Check(data.terminal == duel::TerminalResult{
                             duel::TerminalReason::kScientific, 0});
  Check(!data.pending_turn.has_value());
  Check(data.pending.empty());
}

void NisabaMarksAnOpponentGreenBuildingAndCopiesItsScience() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = TurnBuilder(game);
  PlacePantheonDivinity(builder, 3);
  PlaceConstructedBuilding(builder, 14, 0);
  PlaceConstructedBuilding(builder, 13, 1);
  PlaceConstructedBuilding(builder, 35, 1);
  PlaceConstructedBuilding(builder, 9, 1);
  PlaceBoardProgress(builder, 1, 1);
  auto state = builder.BuildWithChanceLedger();

  state->ApplyAction(
      Action(generated::ActionKind::kActivateDivinity, {3}));
  const auto place_snake =
      Action(generated::ActionKind::kPlaceSnakeToken, {35});
  const auto& choosing = testing::DuelFixtureBuilder::Data(*state);
  Check(choosing.current ==
        duel::NodeFrame{
            duel::NodeKind::kPlaceSnakeToken, 0,
            duel::MaterialNodeSource(Material(duel::MaterialKind::kDivinity, 3))});
  Check(choosing.pending_turn == duel::PendingTurn{0, false});
  Check(state->LegalActions() ==
        std::vector<open_spiel::Action>{
            Action(generated::ActionKind::kPlaceSnakeToken, {13}),
            place_snake});
  CheckRoundTrip(game, *state);
  CheckLegalActionsExecutable(*state);
  CheckRejectedAtomically(
      *state, Action(generated::ActionKind::kPlaceSnakeToken, {9}));
  CheckRejectedAtomically(
      *state, Action(generated::ActionKind::kPlaceSnakeToken, {14}));

  state->ApplyAction(place_snake);
  const auto& paired = testing::DuelFixtureBuilder::Data(*state);
  Check(paired.materials[Material(duel::MaterialKind::kBuilding, 35)] ==
        duel::MaterialPlacement{
            duel::Zone::kPlayerArea, 35, 1, duel::kKnownToBoth,
            Flags({duel::MaterialFlag::kFaceUp,
                   duel::MaterialFlag::kConstructed,
                   duel::MaterialFlag::kSnakeMarked})});
  Check(paired.current ==
        duel::NodeFrame{
            duel::NodeKind::kChooseProgressToken, 0,
            duel::MaterialNodeSource(Material(duel::MaterialKind::kDivinity, 3))});

  state->ApplyAction(
      Action(generated::ActionKind::kChooseProgressToken, {1}));
  Check(testing::DuelFixtureBuilder::Data(*state).current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
}

void NisabaWithoutOpponentGreenBuildingEndsTheTurn() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = TurnBuilder(game);
  PlacePantheonDivinity(builder, 3);
  PlaceConstructedBuilding(builder, 9, 1);
  auto state = builder.BuildWithChanceLedger();

  state->ApplyAction(
      Action(generated::ActionKind::kActivateDivinity, {3}));
  const auto& data = testing::DuelFixtureBuilder::Data(*state);
  Check(data.current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
  Check(!data.pending_turn.has_value());
}

void NisabaCopiedScienceCanWinImmediately() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = TurnBuilder(game);
  PlacePantheonDivinity(builder, 3);
  for (int id : {14, 15, 16, 52, 53}) {
    PlaceConstructedBuilding(builder, id, 0);
  }
  PlaceConstructedBuilding(builder, 13, 1);
  auto state = builder.BuildWithChanceLedger();

  state->ApplyAction(
      Action(generated::ActionKind::kActivateDivinity, {3}));
  state->ApplyAction(
      Action(generated::ActionKind::kPlaceSnakeToken, {13}));

  const auto& data = testing::DuelFixtureBuilder::Data(*state);
  Check(data.terminal == duel::TerminalResult{
                             duel::TerminalReason::kScientific, 0});
  Check(data.pending.empty());
  Check(!data.pending_turn.has_value());
}

void BaalTransfersOnlyOpponentBrownAndGreyWithoutRebuilding() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = TurnBuilder(game);
  PlacePantheonDivinity(builder, 5);
  PlaceConstructedBuilding(builder, 2, 1);
  PlaceConstructedBuilding(builder, 7, 1);
  PlaceConstructedBuilding(builder, 9, 1);
  PlaceConstructedBuilding(builder, 3, 0);
  auto state = builder.BuildWithChanceLedger();

  state->ApplyAction(
      Action(generated::ActionKind::kActivateDivinity, {5}));
  const auto take_brown =
      Action(generated::ActionKind::kTakeBuilding, {2});
  const auto take_grey =
      Action(generated::ActionKind::kTakeBuilding, {7});
  const auto& choosing = testing::DuelFixtureBuilder::Data(*state);
  Check(choosing.current ==
        duel::NodeFrame{
            duel::NodeKind::kTakeBuilding, 0,
            duel::MaterialNodeSource(Material(duel::MaterialKind::kDivinity, 5))});
  Check(state->LegalActions() ==
        std::vector<open_spiel::Action>{take_brown, take_grey});
  const int coins_after_activation = choosing.players[0].coins;
  CheckRoundTrip(game, *state);
  CheckLegalActionsExecutable(*state);
  CheckRejectedAtomically(
      *state, Action(generated::ActionKind::kTakeBuilding, {9}));
  CheckRejectedAtomically(
      *state, Action(generated::ActionKind::kTakeBuilding, {3}));

  state->ApplyAction(take_brown);
  const auto& resolved = testing::DuelFixtureBuilder::Data(*state);
  Check(resolved.players[0].coins == coins_after_activation);
  Check(resolved.materials[Material(duel::MaterialKind::kBuilding, 2)] ==
        duel::MaterialPlacement{
            duel::Zone::kPlayerArea, 2, 0, duel::kKnownToBoth,
            Flags({duel::MaterialFlag::kFaceUp,
                   duel::MaterialFlag::kConstructed})});
  Check(resolved.current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
}

void BaalWithoutOpponentResourceBuildingEndsTheTurn() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = TurnBuilder(game);
  PlacePantheonDivinity(builder, 5);
  PlaceConstructedBuilding(builder, 9, 1);
  auto state = builder.BuildWithChanceLedger();

  state->ApplyAction(
      Action(generated::ActionKind::kActivateDivinity, {5}));
  Check(testing::DuelFixtureBuilder::Data(*state).current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
}

void HadesBuildsOnePublicDiscardedBuildingForFree() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = TurnBuilder(game);
  PlacePantheonDivinity(builder, 8);
  PlaceDiscardedBuilding(builder, 17);
  auto state = builder.BuildWithChanceLedger();

  state->ApplyAction(
      Action(generated::ActionKind::kActivateDivinity, {8}));
  const auto construct =
      Action(generated::ActionKind::kChooseDiscardedBuilding, {17});
  const auto& choosing = testing::DuelFixtureBuilder::Data(*state);
  Check(choosing.current ==
        duel::NodeFrame{
            duel::NodeKind::kChooseDiscardedBuilding, 0,
            duel::MaterialNodeSource(Material(duel::MaterialKind::kDivinity, 8))});
  Check(state->LegalActions() ==
        std::vector<open_spiel::Action>{construct});
  const int coins_after_activation = choosing.players[0].coins;
  CheckRoundTrip(game, *state);
  CheckLegalActionsExecutable(*state);
  CheckRejectedAtomically(
      *state,
      Action(generated::ActionKind::kChooseDiscardedBuilding, {9}));

  state->ApplyAction(construct);
  const auto& resolved = testing::DuelFixtureBuilder::Data(*state);
  Check(resolved.players[0].coins == coins_after_activation + 4);
  Check(resolved.materials[Material(duel::MaterialKind::kBuilding, 17)] ==
        duel::MaterialPlacement{
            duel::Zone::kPlayerArea, 17, 0, duel::kKnownToBoth,
            Flags({duel::MaterialFlag::kFaceUp,
                   duel::MaterialFlag::kConstructed})});
  Check(resolved.current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
}

void HadesWithoutDiscardedBuildingEndsTheTurn() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = TurnBuilder(game);
  PlacePantheonDivinity(builder, 8);
  auto state = builder.BuildWithChanceLedger();

  state->ApplyAction(
      Action(generated::ActionKind::kActivateDivinity, {8}));
  Check(testing::DuelFixtureBuilder::Data(*state).current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
}

void HadesUsesNormalSciencePairAndImmediateVictoryChains() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");

  auto pair_builder = TurnBuilder(game);
  PlacePantheonDivinity(pair_builder, 8);
  PlaceConstructedBuilding(pair_builder, 13, 0);
  PlaceDiscardedBuilding(pair_builder, 37);
  PlaceBoardProgress(pair_builder, 1, 1);
  auto pair = pair_builder.BuildWithChanceLedger();
  pair->ApplyAction(
      Action(generated::ActionKind::kActivateDivinity, {8}));
  pair->ApplyAction(
      Action(generated::ActionKind::kChooseDiscardedBuilding, {37}));
  Check(testing::DuelFixtureBuilder::Data(*pair).current ==
        duel::NodeFrame{
            duel::NodeKind::kChooseProgressToken, 0,
            duel::MaterialNodeSource(
                Material(duel::MaterialKind::kBuilding, 37))});

  auto science_builder = TurnBuilder(game);
  PlacePantheonDivinity(science_builder, 8);
  for (int id : {13, 14, 15, 16, 52}) {
    PlaceConstructedBuilding(science_builder, id, 0);
  }
  PlaceDiscardedBuilding(science_builder, 53);
  auto science = science_builder.BuildWithChanceLedger();
  science->ApplyAction(
      Action(generated::ActionKind::kActivateDivinity, {8}));
  science->ApplyAction(
      Action(generated::ActionKind::kChooseDiscardedBuilding, {53}));
  const auto& scientific = testing::DuelFixtureBuilder::Data(*science);
  Check(scientific.terminal == duel::TerminalResult{
                                   duel::TerminalReason::kScientific, 0});
  Check(scientific.pending.empty());
  Check(!scientific.pending_turn.has_value());

  auto military_builder = TurnBuilder(game, 0, 8);
  PlacePantheonDivinity(military_builder, 8);
  PlaceDiscardedBuilding(military_builder, 9);
  auto military = military_builder.BuildWithChanceLedger();
  military->ApplyAction(
      Action(generated::ActionKind::kActivateDivinity, {8}));
  military->ApplyAction(
      Action(generated::ActionKind::kChooseDiscardedBuilding, {9}));
  const auto& won = testing::DuelFixtureBuilder::Data(*military);
  Check(won.terminal ==
        duel::TerminalResult{duel::TerminalReason::kMilitary, 0});
  Check(won.pending.empty());
  Check(!won.pending_turn.has_value());
}

void ScalarDivinitiesApplyExactlyForPaidAndFreeEntry() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  for (int id : {4, 6, 7}) {
    auto paid_builder = TurnBuilder(game);
    PlacePantheonDivinity(paid_builder, id);
    auto paid = paid_builder.BuildWithChanceLedger();
    paid->ApplyAction(
        Action(generated::ActionKind::kActivateDivinity,
               {static_cast<std::int16_t>(id)}));
    const auto& paid_data = testing::DuelFixtureBuilder::Data(*paid);
    Check(paid_data.current ==
          duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
    if (id == 4) {
      Check(paid_data.players[0].coins == 17);
      Check(paid_data.players[0].astarte_coins == 7);
    } else if (id == 6) {
      Check(paid_data.players[0].coins == 29);
    } else {
      Check(paid_data.players[0].coins == 17);
      Check(rules::CivilianScore(paid_data, 0) -
                paid_data.players[0].coins / 3 ==
            9);
    }

    auto free_builder = FreeDivinityBuilder(game, id);
    auto free = free_builder.BuildWithChanceLedger();
    const int free_score_before = rules::CivilianScore(
        testing::DuelFixtureBuilder::Data(*free), 0);
    free->ApplyAction(
        Action(generated::ActionKind::kChooseDivinityFromDeck,
               {static_cast<std::int16_t>(id)}));
    const auto& free_data = testing::DuelFixtureBuilder::Data(*free);
    Check(free_data.current ==
          duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
    if (id == 4) {
      Check(free_data.players[0].coins == 20);
      Check(free_data.players[0].astarte_coins == 7);
    } else if (id == 6) {
      Check(free_data.players[0].coins == 32);
    } else {
      Check(free_data.players[0].coins == 20);
      Check(rules::CivilianScore(free_data, 0) - free_score_before == 9);
    }
  }
}

void FreeEntryUsesTheSameD01ToD08Followups() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");

  auto enki_builder = FreeDivinityBuilder(game, 1);
  PlaceEnkiReward(enki_builder, 1, 1);
  PlaceEnkiReward(enki_builder, 2, 2);
  auto enki = enki_builder.BuildWithChanceLedger();
  enki->ApplyAction(
      Action(generated::ActionKind::kChooseDivinityFromDeck, {1}));
  Check(testing::DuelFixtureBuilder::Data(*enki).current ==
        duel::NodeFrame{
            duel::NodeKind::kChooseEnkiProgressToken, 0,
            duel::MaterialNodeSource(Material(duel::MaterialKind::kDivinity, 1))});
  Check(testing::DuelFixtureBuilder::Data(*enki).players[0].coins == 20);

  auto ishtar_builder = FreeDivinityBuilder(game, 2);
  PlaceOwnedProgress(ishtar_builder, 4, 0);
  PlaceBoardProgress(ishtar_builder, 5, 1);
  auto ishtar = ishtar_builder.BuildWithChanceLedger();
  ishtar->ApplyAction(
      Action(generated::ActionKind::kChooseDivinityFromDeck, {2}));
  Check(testing::DuelFixtureBuilder::Data(*ishtar).current ==
        duel::NodeFrame{
            duel::NodeKind::kChooseProgressToken, 0,
            duel::MaterialNodeSource(Material(duel::MaterialKind::kDivinity, 2))});

  auto nisaba_builder = FreeDivinityBuilder(game, 3);
  PlaceConstructedBuilding(nisaba_builder, 35, 1);
  auto nisaba = nisaba_builder.BuildWithChanceLedger();
  nisaba->ApplyAction(
      Action(generated::ActionKind::kChooseDivinityFromDeck, {3}));
  Check(testing::DuelFixtureBuilder::Data(*nisaba).current ==
        duel::NodeFrame{
            duel::NodeKind::kPlaceSnakeToken, 0,
            duel::MaterialNodeSource(Material(duel::MaterialKind::kDivinity, 3))});

  auto baal_builder = FreeDivinityBuilder(game, 5);
  PlaceConstructedBuilding(baal_builder, 2, 1);
  auto baal = baal_builder.BuildWithChanceLedger();
  baal->ApplyAction(
      Action(generated::ActionKind::kChooseDivinityFromDeck, {5}));
  Check(testing::DuelFixtureBuilder::Data(*baal).current ==
        duel::NodeFrame{
            duel::NodeKind::kTakeBuilding, 0,
            duel::MaterialNodeSource(Material(duel::MaterialKind::kDivinity, 5))});

  auto hades_builder = FreeDivinityBuilder(game, 8);
  PlaceDiscardedBuilding(hades_builder, 17);
  auto hades = hades_builder.BuildWithChanceLedger();
  hades->ApplyAction(
      Action(generated::ActionKind::kChooseDivinityFromDeck, {8}));
  Check(testing::DuelFixtureBuilder::Data(*hades).current ==
        duel::NodeFrame{
            duel::NodeKind::kChooseDiscardedBuilding, 0,
            duel::MaterialNodeSource(Material(duel::MaterialKind::kDivinity, 8))});
}

void D01ToD08RejectInvalidActivationMembershipAtomically() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  for (int id = 1; id <= 8; ++id) {
    const auto activate = Action(
        generated::ActionKind::kActivateDivinity,
        {static_cast<std::int16_t>(id)});
    const auto reject = [&](testing::DuelFixtureBuilder builder) {
      auto state = builder.BuildWithChanceLedger();
      const auto legal = state->LegalActions();
      Check(!std::binary_search(legal.begin(), legal.end(), activate));
      CheckRejectedAtomically(*state, activate);
    };

    auto hidden = TurnBuilder(game);
    hidden.SetPlacement(
        {duel::MaterialKind::kDivinity, static_cast<std::int16_t>(id)},
        {duel::Zone::kPantheon, 1, -1, duel::KnownToPlayer(0), 0});
    reject(std::move(hidden));

    auto deck = TurnBuilder(game);
    const int type = generated::kDivinities[id - 1].type;
    deck.SetPlacement(
        {duel::MaterialKind::kDivinity, static_cast<std::int16_t>(id)},
        {duel::Zone::kDeck, static_cast<std::int16_t>(type * 10 + 1), -1,
         duel::kKnownToNone, 0});
    reject(std::move(deck));

    auto owned = TurnBuilder(game);
    PlaceOwnedDivinity(owned, id, 0);
    reject(std::move(owned));

    auto wrong_node = TurnBuilder(game);
    PlacePantheonDivinity(wrong_node, id);
    PlaceBoardProgress(wrong_node, 1, 1);
    PlaceConstructedBuilding(wrong_node, 13, 0);
    wrong_node.SetCurrent(
                  {duel::NodeKind::kChooseProgressToken, 0,
                   duel::MaterialNodeSource(
                       Material(duel::MaterialKind::kBuilding, 13))})
        .SetPendingTurn({0, false});
    reject(std::move(wrong_node));
  }
}

void SnakeStateBoundariesRejectInvalidAcceptedStates() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = TurnBuilder(game);
  PlaceOwnedDivinity(builder, 3, 0);
  PlaceConstructedBuilding(builder, 9, 1);
  PlaceConstructedBuilding(builder, 13, 1);
  PlaceConstructedBuilding(builder, 35, 1);
  builder.SetPlacement(
      {duel::MaterialKind::kBuilding, 13},
      {duel::Zone::kPlayerArea, 13, 1, duel::kKnownToBoth,
       Flags({duel::MaterialFlag::kFaceUp,
              duel::MaterialFlag::kConstructed,
              duel::MaterialFlag::kSnakeMarked})});
  auto state = builder.BuildWithChanceLedger();
  CheckRoundTrip(game, *state);

  CheckDeserializeRejected(game, *state, [](Json& json) {
    json["data"]["materials"][Material(duel::MaterialKind::kBuilding, 13)]
        [1] = 99;
  });
  CheckDeserializeRejected(game, *state, [](Json& json) {
    json["data"]["materials"][Material(duel::MaterialKind::kBuilding, 13)]
        [3] = duel::KnownToPlayer(0);
  });
  CheckDeserializeRejected(game, *state, [](Json& json) {
    json["data"]["materials"][Material(duel::MaterialKind::kBuilding, 13)]
        [4] = Flags({duel::MaterialFlag::kFaceUp,
                     duel::MaterialFlag::kConstructed,
                     duel::MaterialFlag::kPrepared,
                     duel::MaterialFlag::kSnakeMarked});
  });
  CheckDeserializeRejected(game, *state, [](Json& json) {
    json["data"]["materials"][Material(duel::MaterialKind::kBuilding, 13)]
        [4] = Flags({duel::MaterialFlag::kFaceUp,
                     duel::MaterialFlag::kConstructed});
    json["data"]["materials"][Material(duel::MaterialKind::kBuilding, 9)]
        [4] = Flags({duel::MaterialFlag::kFaceUp,
                     duel::MaterialFlag::kConstructed,
                     duel::MaterialFlag::kSnakeMarked});
  });
  CheckDeserializeRejected(game, *state, [](Json& json) {
    json["data"]["materials"][Material(duel::MaterialKind::kDivinity, 3)] =
        Json::array({static_cast<int>(duel::Zone::kBox), 0, -1,
                     duel::kKnownToNone, 0});
  });
  CheckDeserializeRejected(game, *state, [](Json& json) {
    json["data"]["materials"][Material(duel::MaterialKind::kBuilding, 35)]
        [4] = Flags({duel::MaterialFlag::kFaceUp,
                     duel::MaterialFlag::kConstructed,
                     duel::MaterialFlag::kSnakeMarked});
  });
  CheckDeserializeRejected(game, *state, [](Json& json) {
    json["data"]["materials"][Material(duel::MaterialKind::kBuilding, 13)]
        [2] = 0;
  });
  CheckDeserializeRejected(game, *state, [](Json& json) {
    json["data"]["current"] = Json::array(
        {static_cast<int>(duel::NodeKind::kPlaceSnakeToken), 0,
         duel::MaterialNodeSource(Material(duel::MaterialKind::kDivinity, 3))});
    json["data"]["pending_turn"] = Json::array({0, 0});
  });
}

void ProgressCoinGainIsReservedInAcceptedStateBound() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto unowned = TurnBuilder(game).BuildWithChanceLedger();
  auto owned_builder = TurnBuilder(game);
  PlaceOwnedProgress(owned_builder, 1, 0);
  auto owned = owned_builder.BuildWithChanceLedger();

  const auto max_accepted_coins = [&](const duel::DuelState& state) {
    const Json serialized = Json::parse(state.Serialize());
    std::int64_t low = 0;
    std::int64_t high = std::numeric_limits<std::int32_t>::max();
    open_spiel::SetErrorHandler(ThrowSpielError);
    while (low < high) {
      const std::int64_t middle = low + (high - low + 1) / 2;
      Json candidate = serialized;
      candidate["data"]["players"][0][0] =
          static_cast<std::int32_t>(middle);
      try {
        game->DeserializeState(candidate.dump());
        low = middle;
      } catch (const ExpectedSpielError&) {
        high = middle - 1;
      }
    }
    open_spiel::SetErrorHandler(AbortSpielError);
    return low;
  };

  Check(max_accepted_coins(*owned) == max_accepted_coins(*unowned) + 6);
}

int main() {
  PaidEnkiChoosesOneRewardAndReturnsTheOther();
  EnkiProgressChoiceAppliesNormalImmediateCoins();
  EnkiLawPairsWithOwnedIshtar();
  EnkiLawCanWinScientificVictoryImmediately();
  EnkiRevealAndActivationHandleZeroOneAndManyRewards();
  IshtarPairsWithLawBeforeTheTurnEnds();
  IshtarCanWinScientificVictoryImmediately();
  NisabaMarksAnOpponentGreenBuildingAndCopiesItsScience();
  NisabaWithoutOpponentGreenBuildingEndsTheTurn();
  NisabaCopiedScienceCanWinImmediately();
  BaalTransfersOnlyOpponentBrownAndGreyWithoutRebuilding();
  BaalWithoutOpponentResourceBuildingEndsTheTurn();
  HadesBuildsOnePublicDiscardedBuildingForFree();
  HadesWithoutDiscardedBuildingEndsTheTurn();
  HadesUsesNormalSciencePairAndImmediateVictoryChains();
  ScalarDivinitiesApplyExactlyForPaidAndFreeEntry();
  FreeEntryUsesTheSameD01ToD08Followups();
  D01ToD08RejectInvalidActivationMembershipAtomically();
  SnakeStateBoundariesRejectInvalidAcceptedStates();
  ProgressCoinGainIsReservedInAcceptedStateBound();
  return 0;
}
