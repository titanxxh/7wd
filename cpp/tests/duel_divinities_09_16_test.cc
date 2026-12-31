#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <memory>
#include <optional>
#include <source_location>
#include <span>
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
  duel::MaterialFlags value = 0;
  for (duel::MaterialFlag flag : flags) {
    value |= static_cast<duel::MaterialFlags>(flag);
  }
  return value;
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

const duel::MaterialPlacement &Placement(const duel::DuelState &state,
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

std::vector<open_spiel::Action>
Sorted(std::initializer_list<open_spiel::Action> actions) {
  std::vector<open_spiel::Action> result(actions);
  std::sort(result.begin(), result.end());
  return result;
}

duel::MaterialPlacement Owned(int position, open_spiel::Player player,
                              bool constructed) {
  return {duel::Zone::kPlayerArea, static_cast<std::int16_t>(position),
          static_cast<std::int8_t>(player), duel::kKnownToBoth,
          constructed ? Flags({duel::MaterialFlag::kFaceUp,
                               duel::MaterialFlag::kConstructed})
                      : Flags({duel::MaterialFlag::kFaceUp})};
}

duel::GlobalTracks
Tracks(int age = 2, open_spiel::Player actor = 0, int conflict = 0,
       std::array<duel::MilitaryTokenState, 4> military_tokens = {}) {
  duel::GlobalTracks tracks;
  tracks.age = age;
  tracks.game_start_player = 0;
  tracks.age_start_player = actor;
  tracks.conflict_position = static_cast<std::int8_t>(conflict);
  tracks.military_tokens = military_tokens;
  return tracks;
}

testing::DuelFixtureBuilder
TurnBuilder(const std::shared_ptr<const open_spiel::Game> &game, int age = 2,
            open_spiel::Player actor = 0, int conflict = 0) {
  testing::DuelFixtureBuilder builder(game);
  builder.SetCurrent({duel::NodeKind::kPlayerTurn, actor})
      .SetTracks(Tracks(age, actor, conflict))
      .SetTerminal({duel::TerminalReason::kNone, open_spiel::kInvalidPlayer})
      .SetCoins(0, 100)
      .SetCoins(1, 100)
      .SetPlacement({duel::MaterialKind::kBuilding, 1},
                    {duel::Zone::kDraftPool,
                     static_cast<std::int16_t>(age == 1 ? 1505 : 2505), -1,
                     duel::kKnownToBoth, Flags({duel::MaterialFlag::kFaceUp})});
  return builder;
}

void PlacePantheonDivinity(testing::DuelFixtureBuilder &builder, int id) {
  builder.SetPlacement(
      {duel::MaterialKind::kDivinity, static_cast<std::int16_t>(id)},
      {duel::Zone::kPantheon, 6, -1, duel::kKnownToBoth,
       Flags({duel::MaterialFlag::kFaceUp})});
}

void PlaceOwnedDivinity(testing::DuelFixtureBuilder &builder, int id,
                        open_spiel::Player player) {
  builder.SetPlacement(
      {duel::MaterialKind::kDivinity, static_cast<std::int16_t>(id)},
      {duel::Zone::kPlayerArea, static_cast<std::int16_t>(id),
       static_cast<std::int8_t>(player), duel::kKnownToBoth,
       Flags({duel::MaterialFlag::kFaceUp})});
}

void PlaceOwnedProgress(testing::DuelFixtureBuilder &builder, int id,
                        open_spiel::Player player) {
  builder.SetPlacement(
      {duel::MaterialKind::kProgress, static_cast<std::int16_t>(id)},
      {duel::Zone::kPlayerArea, static_cast<std::int16_t>(id),
       static_cast<std::int8_t>(player), duel::kKnownToBoth,
       Flags({duel::MaterialFlag::kFaceUp})});
}

void PlaceWonder(testing::DuelFixtureBuilder &builder, int id,
                 open_spiel::Player player, int position, bool constructed) {
  builder.SetPlacement(
      {duel::MaterialKind::kWonder, static_cast<std::int16_t>(id)},
      Owned(position, player, constructed));
}

void PlaceFoundation(testing::DuelFixtureBuilder &builder, int building_id,
                     int wonder_id, open_spiel::Player player) {
  builder.SetPlacement(
      {duel::MaterialKind::kBuilding, static_cast<std::int16_t>(building_id)},
      {duel::Zone::kWonderFoundation, static_cast<std::int16_t>(wonder_id),
       static_cast<std::int8_t>(player), duel::kKnownToBoth,
       Flags({duel::MaterialFlag::kFaceUp})});
}

void PlaceDiscardedBuilding(testing::DuelFixtureBuilder &builder, int id) {
  builder.SetPlacement(
      {duel::MaterialKind::kBuilding, static_cast<std::int16_t>(id)},
      {duel::Zone::kDiscard, static_cast<std::int16_t>(id), -1,
       duel::kKnownToBoth, Flags({duel::MaterialFlag::kFaceUp})});
}

void PlaceConspiracyDeck(testing::DuelFixtureBuilder &builder) {
  for (int id = 1; id <= 16; ++id) {
    builder.SetPlacement(
        {duel::MaterialKind::kConspiracy, static_cast<std::int16_t>(id)},
        {duel::Zone::kDeck, static_cast<std::int16_t>(17 - id), -1,
         duel::kKnownToNone, 0});
  }
}

void PlaceDivinityDeck(testing::DuelFixtureBuilder &builder, int type,
                       const std::vector<int> &ids) {
  for (std::size_t index = 0; index < ids.size(); ++index) {
    builder.SetPlacement(
        {duel::MaterialKind::kDivinity, static_cast<std::int16_t>(ids[index])},
        {duel::Zone::kDeck,
         static_cast<std::int16_t>(type * 10 + ids.size() - index), -1,
         duel::kKnownToNone, 0});
  }
}

void PlaceProgressBox(testing::DuelFixtureBuilder &builder,
                      const std::vector<int> &box_ids) {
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

void CheckLegalActionsExecutable(const duel::DuelState &state) {
  const auto legal = state.LegalActions();
  Check(!legal.empty());
  Check(std::is_sorted(legal.begin(), legal.end()));
  Check(std::adjacent_find(legal.begin(), legal.end()) == legal.end());
  for (open_spiel::Action action : legal) {
    auto clone = state.Clone();
    clone->ApplyAction(action);
  }
}

struct ExpectedSpielError {};

void ThrowSpielError(const std::string &) { throw ExpectedSpielError{}; }
void AbortSpielError(const std::string &message) {
  std::fprintf(stderr, "spiel error: %s\n", message.c_str());
  std::abort();
}

void CheckRejectedAtomically(duel::DuelState &state,
                             open_spiel::Action action) {
  const std::string serialized = state.Serialize();
  const auto history = state.FullHistory();
  const auto legal = state.LegalActions();
  const int move_number = state.MoveNumber();
  const auto ledger = state.ChanceInvocationsSince(0);
  const std::array<std::string, 2> observations{state.ObservationString(0),
                                                state.ObservationString(1)};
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
  } catch (const ExpectedSpielError &) {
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
    Check(state.InformationStateString(player) == information_states[player]);
    Check(state.ObservationTensor(player) == observation_tensors[player]);
    Check(state.InformationStateTensor(player) == information_tensors[player]);
  }
}

void ApplyLegal(
    duel::DuelState &state, open_spiel::Action action,
    std::source_location location = std::source_location::current()) {
  const auto legal = state.LegalActions();
  Check(std::binary_search(legal.begin(), legal.end(), action), location);
  state.ApplyAction(action);
}

void ZeusTargetsFaceUpFaceDownAndCoveredCardsByLocation() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  const auto build = [&](int hidden_id, int boxed_id) {
    auto builder = TurnBuilder(game);
    PlacePantheonDivinity(builder, 9);
    builder
        .SetPlacement({duel::MaterialKind::kBuilding, 1},
                      {duel::Zone::kDraftPool, 2509, -1, duel::kKnownToBoth,
                       Flags({duel::MaterialFlag::kFaceUp})})
        .SetPlacement({duel::MaterialKind::kBuilding, 47},
                      {duel::Zone::kDraftPool, 2101, -1, duel::kKnownToBoth,
                       Flags({duel::MaterialFlag::kFaceUp})})
        .SetPlacement({duel::MaterialKind::kBuilding,
                       static_cast<std::int16_t>(hidden_id)},
                      {duel::Zone::kDraftPool, 2202, -1, duel::kKnownToNone, 0})
        .SetPlacement({duel::MaterialKind::kBuilding,
                       static_cast<std::int16_t>(boxed_id)},
                      {duel::Zone::kBox, 0, -1, duel::kKnownToNone, 0});
    return builder.BuildWithChanceLedger();
  };

  auto left = build(24, 25);
  auto right = build(25, 24);
  Check(left->Serialize() != right->Serialize());
  for (open_spiel::Player player = 0; player < 2; ++player) {
    Check(left->ObservationString(player) == right->ObservationString(player));
    Check(left->InformationStateString(player) ==
          right->InformationStateString(player));
    Check(left->ObservationTensor(player) == right->ObservationTensor(player));
    Check(left->InformationStateTensor(player) ==
          right->InformationStateTensor(player));
  }

  const auto activate = Action(generated::ActionKind::kActivateDivinity, {9});
  left->ApplyAction(activate);
  right->ApplyAction(activate);
  const auto expected =
      Sorted({Action(generated::ActionKind::kDiscardAgeCard, {0}),
              Action(generated::ActionKind::kDiscardAgeCard, {7}),
              Action(generated::ActionKind::kDiscardAgeCard, {24})});
  Check(left->LegalActions() == expected);
  Check(right->LegalActions() == expected);
  for (open_spiel::Player player = 0; player < 2; ++player) {
    Check(left->ObservationString(player) == right->ObservationString(player));
    Check(left->InformationStateString(player) ==
          right->InformationStateString(player));
    Check(left->ObservationTensor(player) == right->ObservationTensor(player));
    Check(left->InformationStateTensor(player) ==
          right->InformationStateTensor(player));
  }
  CheckRoundTrip(game, *left);
  CheckLegalActionsExecutable(*left);
  CheckRejectedAtomically(*left,
                          Action(generated::ActionKind::kDiscardAgeCard, {23}));
}

void ZeusTakesAnAttachedMythologyTokenBeforeDraftReveal() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  const auto build = [&](int hidden_id, int boxed_id) {
    duel::GlobalTracks tracks;
    tracks.age = 1;
    tracks.game_start_player = 0;
    tracks.age_start_player = 0;
    testing::DuelFixtureBuilder builder(game);
    builder.SetCurrent(
               {duel::NodeKind::kChooseDivinityFromDeck, 0,
                duel::MaterialNodeSource(
                    Material(duel::MaterialKind::kWonder, 16))})
        .SetPendingTurn({0, false})
        .SetTracks(tracks)
        .SetTerminal({duel::TerminalReason::kNone, open_spiel::kInvalidPlayer})
        .SetCoins(0, 100)
        .SetCoins(1, 100)
        .SetPlacement({duel::MaterialKind::kBuilding,
                       static_cast<std::int16_t>(hidden_id)},
                      {duel::Zone::kDraftPool, 1206, -1, duel::kKnownToNone, 0})
        .SetPlacement({duel::MaterialKind::kBuilding,
                       static_cast<std::int16_t>(boxed_id)},
                      {duel::Zone::kBox, 0, -1, duel::kKnownToNone, 0})
        .SetPlacement({duel::MaterialKind::kBuilding, 3},
                      {duel::Zone::kDraftPool, 1305, -1, duel::kKnownToNone, 0})
        .SetPlacement({duel::MaterialKind::kMythology, 1},
                      {duel::Zone::kBoard, 4, -1, duel::kKnownToBoth,
                       Flags({duel::MaterialFlag::kFaceUp})})
        .SetPlacement({duel::MaterialKind::kDivinity, 9},
                      {duel::Zone::kSelection, 1601, -1, duel::kKnownToBoth,
                       Flags({duel::MaterialFlag::kFaceUp})})
        .SetPlacement({duel::MaterialKind::kDivinity, 1},
                      {duel::Zone::kDeck, 11, -1, duel::kKnownToNone, 0});
    PlaceWonder(builder, 16, 0, 16, true);
    return builder.BuildWithChanceLedger();
  };

  auto left = build(24, 25);
  auto right = build(25, 24);
  left->ApplyAction(
      Action(generated::ActionKind::kChooseDivinityFromDeck, {9}));
  right->ApplyAction(
      Action(generated::ActionKind::kChooseDivinityFromDeck, {9}));
  for (open_spiel::Player player = 0; player < 2; ++player) {
    Check(left->ObservationString(player) == right->ObservationString(player));
    Check(left->InformationStateString(player) ==
          right->InformationStateString(player));
    Check(left->ObservationTensor(player) == right->ObservationTensor(player));
    Check(left->InformationStateTensor(player) ==
          right->InformationStateTensor(player));
  }

  const auto discard = Action(generated::ActionKind::kDiscardAgeCard, {4});
  const auto legal = left->LegalActions();
  Check(std::binary_search(legal.begin(), legal.end(), discard));
  left->ApplyAction(discard);
  const auto &discarded = Placement(*left, duel::MaterialKind::kBuilding, 24);
  Check(discarded == duel::MaterialPlacement{
                         duel::Zone::kDiscard, 24, -1, duel::kKnownToBoth,
                         Flags({duel::MaterialFlag::kFaceUp})});
  Check(Placement(*left, duel::MaterialKind::kMythology, 1) ==
        duel::MaterialPlacement{duel::Zone::kPlayerArea, 1, 0,
                                duel::kKnownToBoth,
                                Flags({duel::MaterialFlag::kFaceUp})});
  std::vector<open_spiel::Action> expected;
  for (std::int16_t space = 1; space <= 6; ++space) {
    expected.push_back(
        Action(generated::ActionKind::kChooseAndPlaceDivinity, {1, space}));
  }
  std::sort(expected.begin(), expected.end());
  Check(left->LegalActions() == expected);
  Check(Placement(*left, duel::MaterialKind::kBuilding, 3).known_to ==
        duel::kKnownToNone);
  CheckRoundTrip(game, *left);
  CheckLegalActionsExecutable(*left);
}

void AnubisDeconstructsEitherPlayersWonderAndAllowsRebuilding() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = TurnBuilder(game, 2, 0, 2);
  builder.SetCoins(1, 112);
  PlacePantheonDivinity(builder, 10);
  PlaceWonder(builder, 2, 0, 1, true);
  PlaceFoundation(builder, 22, 2, 0);
  PlaceWonder(builder, 4, 1, 1, true);
  PlaceFoundation(builder, 21, 4, 1);
  PlaceWonder(builder, 3, 1, 2, false);
  auto state = builder.BuildWithChanceLedger();

  state->ApplyAction(Action(generated::ActionKind::kActivateDivinity, {10}));
  Check(state->LegalActions() ==
        Sorted({Action(generated::ActionKind::kDeconstructWonder, {2}),
                Action(generated::ActionKind::kDeconstructWonder, {4})}));
  CheckRoundTrip(game, *state);
  CheckLegalActionsExecutable(*state);
  CheckRejectedAtomically(
      *state, Action(generated::ActionKind::kDeconstructWonder, {3}));

  state->ApplyAction(Action(generated::ActionKind::kDeconstructWonder, {4}));
  const auto &deconstructed = Placement(*state, duel::MaterialKind::kWonder, 4);
  Check(deconstructed == Owned(1, 1, false));
  Check(Placement(*state, duel::MaterialKind::kBuilding, 21) ==
        duel::MaterialPlacement{duel::Zone::kDiscard, 21, -1,
                                duel::kKnownToBoth,
                                Flags({duel::MaterialFlag::kFaceUp})});
  Check(testing::DuelFixtureBuilder::Data(*state).players[1].coins == 112);
  Check(testing::DuelFixtureBuilder::Data(*state).tracks.conflict_position ==
        2);
  CheckRoundTrip(game, *state);

  const auto &before = testing::DuelFixtureBuilder::Data(*state);
  const int payment =
      rules::MinimumPayment(before, 1, Material(duel::MaterialKind::kWonder, 4))
          .coin_cost;
  state->ApplyAction(Action(generated::ActionKind::kConstructWonder, {1, 4}));
  Check(HasFlag(Placement(*state, duel::MaterialKind::kWonder, 4),
                duel::MaterialFlag::kConstructed));
  Check(Placement(*state, duel::MaterialKind::kBuilding, 1).zone ==
        duel::Zone::kWonderFoundation);
  Check(testing::DuelFixtureBuilder::Data(*state).players[1].coins ==
        112 - payment + 12);
  Check(testing::DuelFixtureBuilder::Data(*state).tracks.conflict_position ==
        2);
  CheckRoundTrip(game, *state);
}

void AnubisDoesNotRestoreTheEighthWonder() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = TurnBuilder(game);
  PlacePantheonDivinity(builder, 10);
  for (int id = 1; id <= 7; ++id) {
    const open_spiel::Player owner = (id - 1) % 2;
    PlaceWonder(builder, id, owner, (id + 1) / 2, true);
    PlaceFoundation(builder, 20 + id, id, owner);
  }
  builder.SetPlacement({duel::MaterialKind::kWonder, 8},
                       {duel::Zone::kBox, 0, -1, duel::kKnownToNone, 0});
  auto state = builder.BuildWithChanceLedger();

  state->ApplyAction(Action(generated::ActionKind::kActivateDivinity, {10}));
  state->ApplyAction(Action(generated::ActionKind::kDeconstructWonder, {1}));
  Check(
      Placement(*state, duel::MaterialKind::kWonder, 8) ==
      duel::MaterialPlacement{duel::Zone::kBox, 0, -1, duel::kKnownToNone, 0});
  CheckRoundTrip(game, *state);
}

void AnubisWithoutAConstructedWonderEndsTheTurn() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = TurnBuilder(game);
  PlacePantheonDivinity(builder, 10);
  PlaceWonder(builder, 3, 1, 1, false);
  auto state = builder.BuildWithChanceLedger();

  state->ApplyAction(Action(generated::ActionKind::kActivateDivinity, {10}));
  const auto &data = testing::DuelFixtureBuilder::Data(*state);
  Check(data.current == duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
  Check(!data.pending_turn.has_value());
  CheckRoundTrip(game, *state);
}

void IsisBuildsEveryDiscardAndOwnedWonderPairForFree() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = TurnBuilder(game);
  PlacePantheonDivinity(builder, 11);
  PlaceDiscardedBuilding(builder, 17);
  PlaceDiscardedBuilding(builder, 24);
  PlaceWonder(builder, 1, 0, 1, false);
  PlaceWonder(builder, 3, 0, 2, false);
  PlaceWonder(builder, 2, 1, 1, false);
  PlaceWonder(builder, 4, 0, 3, true);
  PlaceFoundation(builder, 22, 4, 0);
  auto state = builder.BuildWithChanceLedger();

  state->ApplyAction(Action(generated::ActionKind::kActivateDivinity, {11}));
  Check(state->LegalActions() ==
        Sorted({Action(generated::ActionKind::kConstructWonder, {17, 1}),
                Action(generated::ActionKind::kConstructWonder, {17, 3}),
                Action(generated::ActionKind::kConstructWonder, {24, 1}),
                Action(generated::ActionKind::kConstructWonder, {24, 3})}));
  CheckRoundTrip(game, *state);
  CheckLegalActionsExecutable(*state);
  CheckRejectedAtomically(
      *state, Action(generated::ActionKind::kConstructWonder, {1, 1}));
  CheckRejectedAtomically(
      *state, Action(generated::ActionKind::kConstructWonder, {17, 2}));
  CheckRejectedAtomically(
      *state, Action(generated::ActionKind::kConstructWonder, {17, 4}));

  const int coins = testing::DuelFixtureBuilder::Data(*state).players[0].coins;
  state->ApplyAction(Action(generated::ActionKind::kConstructWonder, {17, 1}));
  Check(Placement(*state, duel::MaterialKind::kBuilding, 17) ==
        duel::MaterialPlacement{duel::Zone::kWonderFoundation, 1, 0,
                                duel::kKnownToBoth,
                                Flags({duel::MaterialFlag::kFaceUp})});
  Check(Placement(*state, duel::MaterialKind::kWonder, 1) == Owned(1, 0, true));
  Check(testing::DuelFixtureBuilder::Data(*state).players[0].coins == coins);
  Check(Placement(*state, duel::MaterialKind::kBuilding, 24).zone ==
        duel::Zone::kDiscard);
  CheckRoundTrip(game, *state);
}

void IsisEndsTheTurnWhenEitherCandidateSetIsEmpty() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  {
    auto builder = TurnBuilder(game);
    PlacePantheonDivinity(builder, 11);
    PlaceWonder(builder, 1, 0, 1, false);
    auto state = builder.BuildWithChanceLedger();
    state->ApplyAction(Action(generated::ActionKind::kActivateDivinity, {11}));
    Check(testing::DuelFixtureBuilder::Data(*state).current ==
          duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
    CheckRoundTrip(game, *state);
  }
  {
    auto builder = TurnBuilder(game);
    PlacePantheonDivinity(builder, 11);
    PlaceDiscardedBuilding(builder, 17);
    PlaceWonder(builder, 2, 1, 1, false);
    auto state = builder.BuildWithChanceLedger();
    state->ApplyAction(Action(generated::ActionKind::kActivateDivinity, {11}));
    Check(testing::DuelFixtureBuilder::Data(*state).current ==
          duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
    CheckRoundTrip(game, *state);
  }
}

void RaTransfersAnOpponentWonderAsTheFifthWithoutSelectionEffects() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = TurnBuilder(game);
  PlacePantheonDivinity(builder, 12);
  for (int id = 1; id <= 4; ++id) {
    PlaceWonder(builder, id, 0, id, false);
  }
  PlaceWonder(builder, 13, 1, 1, false);
  PlaceWonder(builder, 5, 1, 2, true);
  PlaceFoundation(builder, 21, 5, 1);
  PlaceConspiracyDeck(builder);
  auto state = builder.BuildWithChanceLedger();

  state->ApplyAction(Action(generated::ActionKind::kActivateDivinity, {12}));
  Check(state->LegalActions() ==
        std::vector<open_spiel::Action>{
            Action(generated::ActionKind::kTakeUnconstructedWonder, {13})});
  CheckRoundTrip(game, *state);
  CheckLegalActionsExecutable(*state);
  CheckRejectedAtomically(
      *state, Action(generated::ActionKind::kTakeUnconstructedWonder, {1}));
  CheckRejectedAtomically(
      *state, Action(generated::ActionKind::kTakeUnconstructedWonder, {5}));

  state->ApplyAction(
      Action(generated::ActionKind::kTakeUnconstructedWonder, {13}));
  Check(Placement(*state, duel::MaterialKind::kWonder, 13) ==
        Owned(5, 0, false));
  int owned_wonders = 0;
  for (int id = 1; id <= 16; ++id) {
    const auto &placement = Placement(*state, duel::MaterialKind::kWonder, id);
    if (placement.zone == duel::Zone::kPlayerArea && placement.owner == 0) {
      ++owned_wonders;
    }
  }
  Check(owned_wonders == 5);
  for (int id = 1; id <= 16; ++id) {
    Check(Placement(*state, duel::MaterialKind::kConspiracy, id) ==
          duel::MaterialPlacement{duel::Zone::kDeck,
                                  static_cast<std::int16_t>(17 - id), -1,
                                  duel::kKnownToNone, 0});
  }
  const auto &data = testing::DuelFixtureBuilder::Data(*state);
  Check(data.current == duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
  Check(data.pending.empty());
  Check(!data.pending_turn.has_value());
  CheckRoundTrip(game, *state);
}

void RaWithoutAnOpponentUnbuiltWonderEndsTheTurn() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = TurnBuilder(game);
  PlacePantheonDivinity(builder, 12);
  PlaceWonder(builder, 5, 1, 1, true);
  PlaceFoundation(builder, 21, 5, 1);
  auto state = builder.BuildWithChanceLedger();

  state->ApplyAction(Action(generated::ActionKind::kActivateDivinity, {12}));
  const auto &data = testing::DuelFixtureBuilder::Data(*state);
  Check(data.current == duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
  Check(!data.pending_turn.has_value());
  CheckRoundTrip(game, *state);
}

void MarsMovesTwoStepsWithPoliorceticsButWithoutStrategyEnhancement() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  const std::array<duel::MilitaryTokenState, 4> discarded{
      duel::MilitaryTokenState::kDiscarded,
      duel::MilitaryTokenState::kDiscarded,
      duel::MilitaryTokenState::kDiscarded,
      duel::MilitaryTokenState::kDiscarded};
  for (open_spiel::Player actor = 0; actor < 2; ++actor) {
    auto builder = TurnBuilder(game, 2, actor);
    builder.SetTracks(Tracks(2, actor, 0, discarded))
        .SetCoins(1 - actor, 2);
    PlacePantheonDivinity(builder, 13);
    PlaceOwnedProgress(builder, 8, actor);
    PlaceOwnedProgress(builder, 14, actor);
    auto state = builder.BuildWithChanceLedger();

    state->ApplyAction(Action(generated::ActionKind::kActivateDivinity, {13}));
    const auto &data = testing::DuelFixtureBuilder::Data(*state);
    Check(data.tracks.conflict_position == (actor == 0 ? 2 : -2));
    Check(data.players[1 - actor].coins == 0);
    Check(data.current ==
          duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1 - actor});
    Check(data.pending.empty());
    Check(!data.pending_turn.has_value());
    CheckRoundTrip(game, *state);
  }
}

void MarsPausesAtSmallMilitaryTokenAndForcesInfluencePlacement() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  const std::array<duel::MilitaryTokenState, 4> tokens{
      duel::MilitaryTokenState::kDiscarded,
      duel::MilitaryTokenState::kDiscarded,
      duel::MilitaryTokenState::kAvailable,
      duel::MilitaryTokenState::kDiscarded};
  auto builder = TurnBuilder(game, 2, 0, 2);
  builder.SetTracks(Tracks(2, 0, 2, tokens));
  PlacePantheonDivinity(builder, 13);
  auto state = builder.BuildWithChanceLedger();

  state->ApplyAction(Action(generated::ActionKind::kActivateDivinity, {13}));
  const auto &paused = testing::DuelFixtureBuilder::Data(*state);
  Check(paused.current ==
        duel::NodeFrame{duel::NodeKind::kPlaceInfluenceForced, 0,
                        duel::MilitaryTokenNodeSource(2)});
  Check(paused.tracks.conflict_position == 3);
  Check(paused.tracks.military_tokens[2] == duel::MilitaryTokenState::kApplied);
  Check(paused.pending_turn == duel::PendingTurn{0, false});
  Check(paused.pending ==
        std::vector<duel::NodeFrame>(
            {{duel::NodeKind::kCheckImmediateTerminal, 0,
              duel::MaterialNodeSource(
                  Material(duel::MaterialKind::kDivinity, 13))},
             {duel::NodeKind::kEndMilitaryBatch, 0,
              duel::MaterialNodeSource(
                  Material(duel::MaterialKind::kDivinity, 13))},
             {duel::NodeKind::kResolveMilitaryStep, 0,
              duel::MaterialNodeSource(
                  Material(duel::MaterialKind::kDivinity, 13))}}));
  std::vector<open_spiel::Action> expected;
  for (std::int16_t chamber = 1; chamber <= 6; ++chamber) {
    expected.push_back(
        Action(generated::ActionKind::kPlaceInfluence, {chamber}));
  }
  std::sort(expected.begin(), expected.end());
  Check(state->LegalActions() == expected);
  CheckRoundTrip(game, *state);
  CheckLegalActionsExecutable(*state);
  CheckRejectedAtomically(*state,
                          Action(generated::ActionKind::kSkipMoveInfluence));

  state->ApplyAction(Action(generated::ActionKind::kPlaceInfluence, {6}));
  const auto &resolved = testing::DuelFixtureBuilder::Data(*state);
  Check(resolved.senate_influence[0][5] == 1);
  Check(resolved.senate_reserve[0] == 11);
  Check(resolved.tracks.conflict_position == 4);
  Check(resolved.current == duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
  Check(resolved.pending.empty());
  Check(!resolved.pending_turn.has_value());
  CheckRoundTrip(game, *state);
}

void SmallMilitaryTokenAllowsZeroRemainingStepsAndRoundTrips() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  const std::array<duel::MilitaryTokenState, 4> tokens{
      duel::MilitaryTokenState::kDiscarded,
      duel::MilitaryTokenState::kDiscarded, duel::MilitaryTokenState::kApplied,
      duel::MilitaryTokenState::kDiscarded};
  auto builder = TurnBuilder(game, 2, 0, 3);
  builder.SetCurrent({duel::NodeKind::kPlaceInfluenceForced, 0,
                      duel::MilitaryTokenNodeSource(2)})
      .SetTracks(Tracks(2, 0, 3, tokens))
      .SetPendingTurn({0, false})
      .SetPending({{duel::NodeKind::kCheckImmediateTerminal, 0,
                    duel::MaterialNodeSource(
                        Material(duel::MaterialKind::kDivinity, 13))},
                   {duel::NodeKind::kEndMilitaryBatch, 0,
                    duel::MaterialNodeSource(
                        Material(duel::MaterialKind::kDivinity, 13))}});
  PlaceOwnedDivinity(builder, 13, 0);
  auto state = builder.BuildWithChanceLedger();

  const auto &data = testing::DuelFixtureBuilder::Data(*state);
  Check(data.pending ==
        std::vector<duel::NodeFrame>(
            {{duel::NodeKind::kCheckImmediateTerminal, 0,
              duel::MaterialNodeSource(
                  Material(duel::MaterialKind::kDivinity, 13))},
             {duel::NodeKind::kEndMilitaryBatch, 0,
              duel::MaterialNodeSource(
                  Material(duel::MaterialKind::kDivinity, 13))}}));
  std::vector<open_spiel::Action> expected;
  for (std::int16_t chamber = 1; chamber <= 6; ++chamber) {
    expected.push_back(
        Action(generated::ActionKind::kPlaceInfluence, {chamber}));
  }
  std::sort(expected.begin(), expected.end());
  Check(state->LegalActions() == expected);
  CheckRoundTrip(game, *state);
  CheckLegalActionsExecutable(*state);
  state->ApplyAction(Action(generated::ActionKind::kPlaceInfluence, {1}));
  const auto &resolved = testing::DuelFixtureBuilder::Data(*state);
  Check(resolved.tracks.conflict_position == 3);
  Check(resolved.current == duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
  Check(resolved.pending.empty());
  Check(!resolved.pending_turn.has_value());
}

void MinervaExcludesOnlyTheConflictPawnSpace() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  for (open_spiel::Player actor : {0, 1}) {
    for (std::int16_t conflict = -8; conflict <= 8; ++conflict) {
      auto builder = TurnBuilder(game, 2, actor, conflict);
      PlacePantheonDivinity(builder, 14);
      auto state = builder.BuildWithChanceLedger();
      state->ApplyAction(Action(generated::ActionKind::kActivateDivinity, {14}));

      const auto mask = state->LegalActionsMask();
      std::vector<open_spiel::Action> expected;
      for (std::int16_t position = -9; position <= 9; ++position) {
        const auto action =
            Action(generated::ActionKind::kPlaceMinervaToken, {position});
        Check(mask[action] == (position != conflict));
        if (position != conflict) expected.push_back(action);
      }
      Check(state->LegalActions() == expected);
      CheckRejectedAtomically(
          *state, Action(generated::ActionKind::kPlaceMinervaToken, {conflict}));
      CheckRoundTrip(game, *state);
      CheckLegalActionsExecutable(*state);

      const std::int16_t capital = actor == 0 ? -9 : 9;
      state->ApplyAction(
          Action(generated::ActionKind::kPlaceMinervaToken, {capital}));
      const auto &data = testing::DuelFixtureBuilder::Data(*state);
      Check(data.tracks.minerva_position == capital);
      Check(data.tracks.conflict_position == conflict);
      Check(data.current ==
            duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1 - actor});
      CheckRoundTrip(game, *state);
    }
  }
}

void MinervaStopsBeforeItsTargetAndCanBlockTheCapital() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  const std::array<duel::MilitaryTokenState, 4> discarded{
      duel::MilitaryTokenState::kDiscarded,
      duel::MilitaryTokenState::kDiscarded,
      duel::MilitaryTokenState::kDiscarded,
      duel::MilitaryTokenState::kDiscarded};
  for (const auto &[conflict, target] :
       std::array<std::array<int, 2>, 2>{{{{0, 1}}, {{8, 9}}}}) {
    auto builder = TurnBuilder(game, 2, 0, conflict);
    duel::GlobalTracks tracks = Tracks(2, 0, conflict, discarded);
    tracks.minerva_position = static_cast<std::int8_t>(target);
    builder.SetTracks(tracks);
    PlacePantheonDivinity(builder, 13);
    PlaceOwnedDivinity(builder, 14, 1);
    auto state = builder.BuildWithChanceLedger();

    state->ApplyAction(Action(generated::ActionKind::kActivateDivinity, {13}));
    const auto &data = testing::DuelFixtureBuilder::Data(*state);
    Check(data.tracks.conflict_position == conflict);
    Check(!data.tracks.minerva_position.has_value());
    Check(!state->IsTerminal());
    Check(data.current == duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
    Check(data.pending.empty());
    CheckRoundTrip(game, *state);
  }
}

void LargeMilitaryTokenForcesRemoveThenOffersMoveBeforeResuming() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  const std::array<duel::MilitaryTokenState, 4> tokens{
      duel::MilitaryTokenState::kDiscarded,
      duel::MilitaryTokenState::kDiscarded,
      duel::MilitaryTokenState::kDiscarded,
      duel::MilitaryTokenState::kAvailable};
  auto builder = TurnBuilder(game, 2, 0, 5);
  builder.SetTracks(Tracks(2, 0, 5, tokens))
      .SetSenate(0, {1, 0, 0, 0, 0, 0}, 11)
      .SetSenate(1, {0, 0, 1, 0, 0, 0}, 11);
  PlacePantheonDivinity(builder, 13);
  auto state = builder.BuildWithChanceLedger();

  state->ApplyAction(Action(generated::ActionKind::kActivateDivinity, {13}));
  const auto &removing = testing::DuelFixtureBuilder::Data(*state);
  Check(removing.current ==
        duel::NodeFrame{duel::NodeKind::kRemoveInfluence, 0,
                        duel::MilitaryTokenNodeSource(3)});
  Check(removing.tracks.conflict_position == 6);
  Check(removing.tracks.military_tokens[3] ==
        duel::MilitaryTokenState::kApplied);
  Check(removing.pending ==
        std::vector<duel::NodeFrame>(
            {{duel::NodeKind::kCheckImmediateTerminal, 0,
              duel::MaterialNodeSource(
                  Material(duel::MaterialKind::kDivinity, 13))},
             {duel::NodeKind::kEndMilitaryBatch, 0,
              duel::MaterialNodeSource(
                  Material(duel::MaterialKind::kDivinity, 13))},
             {duel::NodeKind::kResolveMilitaryStep, 0,
              duel::MaterialNodeSource(
                  Material(duel::MaterialKind::kDivinity, 13))},
             {duel::NodeKind::kMoveInfluence, 0,
              duel::MilitaryTokenNodeSource(3)}}));
  Check(state->LegalActions() ==
        std::vector<open_spiel::Action>{
            Action(generated::ActionKind::kRemoveInfluence, {3})});
  CheckRoundTrip(game, *state);
  CheckLegalActionsExecutable(*state);
  CheckRejectedAtomically(*state,
                          Action(generated::ActionKind::kSkipMoveInfluence));

  state->ApplyAction(Action(generated::ActionKind::kRemoveInfluence, {3}));
  const auto &moving = testing::DuelFixtureBuilder::Data(*state);
  Check(moving.senate_influence[1][2] == 0);
  Check(moving.senate_reserve[1] == 12);
  Check(moving.current ==
        duel::NodeFrame{duel::NodeKind::kMoveInfluence, 0,
                        duel::MilitaryTokenNodeSource(3)});
  Check(moving.pending ==
        std::vector<duel::NodeFrame>(
            {{duel::NodeKind::kCheckImmediateTerminal, 0,
              duel::MaterialNodeSource(
                  Material(duel::MaterialKind::kDivinity, 13))},
             {duel::NodeKind::kEndMilitaryBatch, 0,
              duel::MaterialNodeSource(
                  Material(duel::MaterialKind::kDivinity, 13))},
             {duel::NodeKind::kResolveMilitaryStep, 0,
              duel::MaterialNodeSource(
                  Material(duel::MaterialKind::kDivinity, 13))}}));
  Check(state->LegalActions() ==
        Sorted({Action(generated::ActionKind::kMoveInfluence, {1, 2}),
                Action(generated::ActionKind::kSkipMoveInfluence)}));
  CheckRoundTrip(game, *state);
  CheckLegalActionsExecutable(*state);

  state->ApplyAction(Action(generated::ActionKind::kSkipMoveInfluence));
  const auto &resolved = testing::DuelFixtureBuilder::Data(*state);
  Check(resolved.tracks.conflict_position == 7);
  Check(resolved.senate_influence[0] ==
        std::array<std::uint8_t, 6>{1, 0, 0, 0, 0, 0});
  Check(resolved.current == duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
  Check(resolved.pending.empty());
  Check(!resolved.pending_turn.has_value());
  CheckRoundTrip(game, *state);
}

void PoliticalVictoryFromMilitaryTokenPrecedesRemainingCapitalMovement() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  const std::array<duel::MilitaryTokenState, 4> tokens{
      duel::MilitaryTokenState::kDiscarded,
      duel::MilitaryTokenState::kDiscarded,
      duel::MilitaryTokenState::kDiscarded, duel::MilitaryTokenState::kApplied};
  auto builder = TurnBuilder(game, 2, 0, 6);
  builder.SetCurrent({duel::NodeKind::kRemoveInfluence, 0,
                      duel::MilitaryTokenNodeSource(3)})
      .SetTracks(Tracks(2, 0, 6, tokens))
      .SetPendingTurn({0, false})
      .SetPending({{duel::NodeKind::kCheckImmediateTerminal, 0,
                    duel::MaterialNodeSource(
                        Material(duel::MaterialKind::kDivinity, 13))},
                   {duel::NodeKind::kEndMilitaryBatch, 0,
                    duel::MaterialNodeSource(
                        Material(duel::MaterialKind::kDivinity, 13))},
                   {duel::NodeKind::kResolveMilitaryStep, 0,
                    duel::MaterialNodeSource(
                        Material(duel::MaterialKind::kDivinity, 13))},
                   {duel::NodeKind::kMoveInfluence, 0,
                    duel::MilitaryTokenNodeSource(3)}})
      .SetSenate(0, {1, 1, 1, 1, 1, 1}, 6)
      .SetSenate(1, {1, 0, 0, 0, 0, 0}, 11);
  PlaceOwnedDivinity(builder, 13, 0);
  auto state = builder.BuildWithChanceLedger();

  Check(state->LegalActions() ==
        std::vector<open_spiel::Action>{
            Action(generated::ActionKind::kRemoveInfluence, {1})});
  CheckRoundTrip(game, *state);
  state->ApplyAction(Action(generated::ActionKind::kRemoveInfluence, {1}));
  const auto &data = testing::DuelFixtureBuilder::Data(*state);
  Check(data.terminal ==
        duel::TerminalResult{duel::TerminalReason::kPolitical, 0});
  Check(data.tracks.conflict_position == 6);
  Check(data.current == duel::NodeFrame{duel::NodeKind::kTerminal,
                                        open_spiel::kTerminalPlayerId});
  Check(data.pending.empty());
  Check(!data.pending_turn.has_value());
  Check(state->LegalActions().empty());
  CheckRoundTrip(game, *state);
}

void NeptuneWithNoAvailableMilitaryTokenEndsTheTurn() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  const std::array<duel::MilitaryTokenState, 4> tokens{
      duel::MilitaryTokenState::kDiscarded,
      duel::MilitaryTokenState::kDiscarded,
      duel::MilitaryTokenState::kDiscarded,
      duel::MilitaryTokenState::kDiscarded};
  auto builder = TurnBuilder(game);
  builder.SetTracks(Tracks(2, 0, 0, tokens));
  PlacePantheonDivinity(builder, 15);
  auto state = builder.BuildWithChanceLedger();

  state->ApplyAction(Action(generated::ActionKind::kActivateDivinity, {15}));
  const auto &data = testing::DuelFixtureBuilder::Data(*state);
  Check(data.current == duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
  Check(data.pending.empty());
  Check(!data.pending_turn.has_value());
  CheckRoundTrip(game, *state);
}

void NeptuneWithOneAvailableMilitaryTokenOnlyDiscardsIt() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  const std::array<duel::MilitaryTokenState, 4> tokens{
      duel::MilitaryTokenState::kDiscarded,
      duel::MilitaryTokenState::kAvailable,
      duel::MilitaryTokenState::kDiscarded,
      duel::MilitaryTokenState::kDiscarded};
  auto builder = TurnBuilder(game, 2, 0, -3);
  builder.SetTracks(Tracks(2, 0, -3, tokens));
  PlacePantheonDivinity(builder, 15);
  auto state = builder.BuildWithChanceLedger();

  state->ApplyAction(Action(generated::ActionKind::kActivateDivinity, {15}));
  Check(testing::DuelFixtureBuilder::Data(*state).current ==
        duel::NodeFrame{
            duel::NodeKind::kDiscardMilitaryToken, 0,
            duel::MaterialNodeSource(Material(duel::MaterialKind::kDivinity, 15))});
  Check(state->LegalActions() ==
        std::vector<open_spiel::Action>{
            Action(generated::ActionKind::kDiscardMilitaryToken, {2})});
  CheckRoundTrip(game, *state);
  CheckLegalActionsExecutable(*state);
  CheckRejectedAtomically(
      *state, Action(generated::ActionKind::kApplyMilitaryToken, {2}));

  state->ApplyAction(Action(generated::ActionKind::kDiscardMilitaryToken, {2}));
  const auto &data = testing::DuelFixtureBuilder::Data(*state);
  Check(data.tracks.military_tokens[1] == duel::MilitaryTokenState::kDiscarded);
  Check(data.tracks.conflict_position == -3);
  Check(data.current == duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
  Check(data.pending.empty());
  Check(!data.pending_turn.has_value());
  CheckRoundTrip(game, *state);
}

void NeptuneWithTwoAvailableTokensDiscardsOneAndAppliesSmallAgora() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  const std::array<duel::MilitaryTokenState, 4> tokens{
      duel::MilitaryTokenState::kAvailable,
      duel::MilitaryTokenState::kApplied,
      duel::MilitaryTokenState::kAvailable,
      duel::MilitaryTokenState::kApplied};
  auto builder = TurnBuilder(game);
  builder.SetTracks(Tracks(2, 0, 0, tokens));
  PlacePantheonDivinity(builder, 15);
  auto state = builder.BuildWithChanceLedger();

  state->ApplyAction(Action(generated::ActionKind::kActivateDivinity, {15}));
  Check(state->LegalActions() ==
        Sorted({Action(generated::ActionKind::kDiscardMilitaryToken, {1}),
                Action(generated::ActionKind::kDiscardMilitaryToken, {3})}));
  state->ApplyAction(Action(generated::ActionKind::kDiscardMilitaryToken, {1}));
  Check(testing::DuelFixtureBuilder::Data(*state).current ==
        duel::NodeFrame{
            duel::NodeKind::kApplyMilitaryToken, 0,
            duel::MaterialNodeSource(Material(duel::MaterialKind::kDivinity, 15))});
  Check(state->LegalActions() ==
        std::vector<open_spiel::Action>{
            Action(generated::ActionKind::kApplyMilitaryToken, {3})});
  CheckRoundTrip(game, *state);
  CheckLegalActionsExecutable(*state);
  CheckRejectedAtomically(
      *state, Action(generated::ActionKind::kApplyMilitaryToken, {1}));

  state->ApplyAction(Action(generated::ActionKind::kApplyMilitaryToken, {3}));
  const auto &placing = testing::DuelFixtureBuilder::Data(*state);
  Check(placing.current ==
        duel::NodeFrame{duel::NodeKind::kPlaceInfluenceForced, 0,
                        duel::MilitaryTokenNodeSource(2)});
  Check(placing.tracks.military_tokens[0] ==
        duel::MilitaryTokenState::kDiscarded);
  Check(placing.tracks.military_tokens[2] ==
        duel::MilitaryTokenState::kApplied);
  Check(placing.pending.empty());
  std::vector<open_spiel::Action> expected;
  for (std::int16_t chamber = 1; chamber <= 6; ++chamber) {
    expected.push_back(
        Action(generated::ActionKind::kPlaceInfluence, {chamber}));
  }
  std::sort(expected.begin(), expected.end());
  Check(state->LegalActions() == expected);
  CheckRoundTrip(game, *state);
  CheckLegalActionsExecutable(*state);
  CheckRejectedAtomically(*state,
                          Action(generated::ActionKind::kSkipMoveInfluence));

  state->ApplyAction(Action(generated::ActionKind::kPlaceInfluence, {4}));
  const auto &resolved = testing::DuelFixtureBuilder::Data(*state);
  Check(resolved.senate_influence[0][3] == 1);
  Check(resolved.senate_reserve[0] == 11);
  Check(resolved.tracks.conflict_position == 0);
  Check(resolved.current == duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
  Check(resolved.pending.empty());
  Check(!resolved.pending_turn.has_value());
  CheckRoundTrip(game, *state);
}

void NeptuneWithFourAvailableTokensAppliesLargeAgora() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  const std::array<duel::MilitaryTokenState, 4> tokens{
      duel::MilitaryTokenState::kAvailable,
      duel::MilitaryTokenState::kAvailable,
      duel::MilitaryTokenState::kAvailable,
      duel::MilitaryTokenState::kAvailable};
  auto builder = TurnBuilder(game);
  builder.SetTracks(Tracks(2, 0, 0, tokens))
      .SetSenate(0, {0, 1, 0, 0, 0, 0}, 11)
      .SetSenate(1, {0, 0, 0, 0, 1, 0}, 11);
  PlacePantheonDivinity(builder, 15);
  auto state = builder.BuildWithChanceLedger();

  state->ApplyAction(Action(generated::ActionKind::kActivateDivinity, {15}));
  Check(state->LegalActions() ==
        Sorted({Action(generated::ActionKind::kDiscardMilitaryToken, {1}),
                Action(generated::ActionKind::kDiscardMilitaryToken, {2}),
                Action(generated::ActionKind::kDiscardMilitaryToken, {3}),
                Action(generated::ActionKind::kDiscardMilitaryToken, {4})}));
  state->ApplyAction(Action(generated::ActionKind::kDiscardMilitaryToken, {2}));
  Check(state->LegalActions() ==
        Sorted({Action(generated::ActionKind::kApplyMilitaryToken, {1}),
                Action(generated::ActionKind::kApplyMilitaryToken, {3}),
                Action(generated::ActionKind::kApplyMilitaryToken, {4})}));
  CheckRoundTrip(game, *state);

  state->ApplyAction(Action(generated::ActionKind::kApplyMilitaryToken, {4}));
  const auto &removing = testing::DuelFixtureBuilder::Data(*state);
  Check(removing.current ==
        duel::NodeFrame{duel::NodeKind::kRemoveInfluence, 0,
                        duel::MilitaryTokenNodeSource(3)});
  Check(removing.tracks.military_tokens[1] ==
        duel::MilitaryTokenState::kDiscarded);
  Check(removing.tracks.military_tokens[3] ==
        duel::MilitaryTokenState::kApplied);
  Check(removing.pending == std::vector<duel::NodeFrame>(
                                 {{duel::NodeKind::kMoveInfluence, 0,
                                   duel::MilitaryTokenNodeSource(3)}}));
  Check(removing.tracks.conflict_position == 0);
  Check(state->LegalActions() ==
        std::vector<open_spiel::Action>{
            Action(generated::ActionKind::kRemoveInfluence, {5})});
  CheckRoundTrip(game, *state);
  CheckLegalActionsExecutable(*state);

  state->ApplyAction(Action(generated::ActionKind::kRemoveInfluence, {5}));
  Check(state->LegalActions() ==
        Sorted({Action(generated::ActionKind::kMoveInfluence, {2, 1}),
                Action(generated::ActionKind::kMoveInfluence, {2, 3}),
                Action(generated::ActionKind::kSkipMoveInfluence)}));
  CheckRoundTrip(game, *state);
  CheckLegalActionsExecutable(*state);
  state->ApplyAction(Action(generated::ActionKind::kMoveInfluence, {2, 3}));
  const auto &resolved = testing::DuelFixtureBuilder::Data(*state);
  Check(resolved.senate_influence[0] ==
        std::array<std::uint8_t, 6>{0, 0, 1, 0, 0, 0});
  Check(resolved.senate_influence[1] ==
        std::array<std::uint8_t, 6>{0, 0, 0, 0, 0, 0});
  Check(resolved.senate_reserve[1] == 12);
  Check(resolved.tracks.conflict_position == 0);
  Check(resolved.current == duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
  Check(resolved.pending.empty());
  Check(!resolved.pending_turn.has_value());
  CheckRoundTrip(game, *state);
}

void NeptuneLargeTokenSurvivesNestedDecreeNineBatch() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  const std::array<duel::MilitaryTokenState, 4> tokens{
      duel::MilitaryTokenState::kAvailable,
      duel::MilitaryTokenState::kAvailable,
      duel::MilitaryTokenState::kAvailable,
      duel::MilitaryTokenState::kAvailable};
  auto builder = TurnBuilder(game, 2, 0, 2);
  builder.SetTracks(Tracks(2, 0, 2, tokens))
      .SetSenate(0, {1, 0, 0, 0, 1, 0}, 10)
      .SetSenate(1, {0, 0, 0, 0, 1, 0}, 11)
      .SetPlacement(
          {duel::MaterialKind::kDecree, 9},
          {duel::Zone::kBoard, 51, -1, duel::kKnownToBoth,
           Flags({duel::MaterialFlag::kFaceUp})});
  PlacePantheonDivinity(builder, 15);
  auto state = builder.BuildWithChanceLedger();

  state->ApplyAction(Action(generated::ActionKind::kActivateDivinity, {15}));
  state->ApplyAction(
      Action(generated::ActionKind::kDiscardMilitaryToken, {2}));
  state->ApplyAction(
      Action(generated::ActionKind::kApplyMilitaryToken, {1}));
  Check(testing::DuelFixtureBuilder::Data(*state).current ==
        duel::NodeFrame{duel::NodeKind::kRemoveInfluence, 0,
                        duel::MilitaryTokenNodeSource(0)});

  state->ApplyAction(Action(generated::ActionKind::kRemoveInfluence, {5}));
  const auto &paused = testing::DuelFixtureBuilder::Data(*state);
  Check(paused.tracks.conflict_position == 3);
  Check(paused.current ==
        duel::NodeFrame{duel::NodeKind::kPlaceInfluenceForced, 0,
                        duel::MilitaryTokenNodeSource(2)});
  Check(paused.pending == std::vector<duel::NodeFrame>(
                              {{duel::NodeKind::kMoveInfluence, 0,
                                duel::MilitaryTokenNodeSource(0)},
                               {duel::NodeKind::kCheckImmediateTerminal, 0,
                                duel::MaterialNodeSource(Material(
                                    duel::MaterialKind::kDecree, 9))},
                               {duel::NodeKind::kEndMilitaryBatch, 0,
                                duel::MaterialNodeSource(Material(
                                    duel::MaterialKind::kDecree, 9))}}));
  CheckRoundTrip(game, *state);

  state->ApplyAction(Action(generated::ActionKind::kPlaceInfluence, {1}));
  Check(testing::DuelFixtureBuilder::Data(*state).current ==
        duel::NodeFrame{duel::NodeKind::kMoveInfluence, 0,
                        duel::MilitaryTokenNodeSource(0)});
  CheckRoundTrip(game, *state);
}

void NeptuneLargeTokenMovesInfluenceGainedDuringRemoval() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  const std::array<duel::MilitaryTokenState, 4> tokens{
      duel::MilitaryTokenState::kAvailable,
      duel::MilitaryTokenState::kAvailable,
      duel::MilitaryTokenState::kAvailable,
      duel::MilitaryTokenState::kAvailable};
  auto builder = TurnBuilder(game, 2, 0, 2);
  builder.SetTracks(Tracks(2, 0, 2, tokens))
      .SetSenate(0, {0, 0, 0, 0, 0, 0}, 12)
      .SetSenate(1, {0, 0, 0, 0, 1, 0}, 11)
      .SetPlacement(
          {duel::MaterialKind::kDecree, 9},
          {duel::Zone::kBoard, 51, -1, duel::kKnownToBoth,
           Flags({duel::MaterialFlag::kFaceUp})});
  PlacePantheonDivinity(builder, 15);
  auto state = builder.BuildWithChanceLedger();

  state->ApplyAction(Action(generated::ActionKind::kActivateDivinity, {15}));
  state->ApplyAction(
      Action(generated::ActionKind::kDiscardMilitaryToken, {2}));
  state->ApplyAction(
      Action(generated::ActionKind::kApplyMilitaryToken, {1}));
  state->ApplyAction(Action(generated::ActionKind::kRemoveInfluence, {5}));
  state->ApplyAction(Action(generated::ActionKind::kPlaceInfluence, {1}));

  const auto &moving = testing::DuelFixtureBuilder::Data(*state);
  Check(moving.current ==
        duel::NodeFrame{duel::NodeKind::kMoveInfluence, 0,
                        duel::MilitaryTokenNodeSource(0)});
  Check(state->LegalActions() ==
        Sorted({Action(generated::ActionKind::kMoveInfluence, {1, 2}),
                Action(generated::ActionKind::kSkipMoveInfluence)}));
  CheckRoundTrip(game, *state);
}

void GateWithNoNonemptyMythologyDeckEndsTheTurn() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = TurnBuilder(game);
  PlacePantheonDivinity(builder, 16);
  auto state = builder.BuildWithChanceLedger();

  state->ApplyAction(Action(generated::ActionKind::kActivateDivinity, {16}));
  const auto &data = testing::DuelFixtureBuilder::Data(*state);
  Check(data.current == duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
  Check(!data.pending_turn.has_value());
  Check(Placement(*state, duel::MaterialKind::kDivinity, 16).owner == 0);
  CheckRoundTrip(game, *state);
}

void GateWithOneNonemptyDeckRevealsAndAppliesItsTopDivinity() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = TurnBuilder(game);
  PlacePantheonDivinity(builder, 16);
  PlaceDivinityDeck(builder, 2, {6, 5});
  auto state = builder.BuildWithChanceLedger();

  state->ApplyAction(Action(generated::ActionKind::kActivateDivinity, {16}));
  const auto &choosing = testing::DuelFixtureBuilder::Data(*state);
  Check(choosing.current ==
        duel::NodeFrame{
            duel::NodeKind::kChooseDivinityFromTopCards, 0,
            duel::MaterialNodeSource(Material(duel::MaterialKind::kDivinity, 16))});
  Check(state->LegalActions() ==
        std::vector<open_spiel::Action>{
            Action(generated::ActionKind::kChooseDivinityFromTopCards, {6})});
  const auto &top = Placement(*state, duel::MaterialKind::kDivinity, 6);
  Check(top.zone == duel::Zone::kSelection);
  Check(top.known_to == duel::kKnownToBoth);
  Check(HasFlag(top, duel::MaterialFlag::kFaceUp));
  Check(Placement(*state, duel::MaterialKind::kDivinity, 5) ==
        duel::MaterialPlacement{duel::Zone::kDeck, 21, -1, duel::kKnownToNone,
                                0});
  CheckRoundTrip(game, *state);
  CheckLegalActionsExecutable(*state);
  CheckRejectedAtomically(
      *state, Action(generated::ActionKind::kChooseDivinityFromTopCards, {5}));
  const int coins_before = choosing.players[0].coins;

  state->ApplyAction(
      Action(generated::ActionKind::kChooseDivinityFromTopCards, {6}));
  const auto &resolved = testing::DuelFixtureBuilder::Data(*state);
  Check(Placement(*state, duel::MaterialKind::kDivinity, 6).zone ==
        duel::Zone::kPlayerArea);
  Check(Placement(*state, duel::MaterialKind::kDivinity, 6).owner == 0);
  Check(resolved.players[0].coins == coins_before + 12);
  Check(resolved.current == duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
  Check(!resolved.pending_turn.has_value());
  CheckRoundTrip(game, *state);
}

void GateWithFiveNonemptyDecksUsesPublicCandidatesAndReturnsEachTop() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = TurnBuilder(game);
  PlacePantheonDivinity(builder, 16);
  PlaceDivinityDeck(builder, 1, {2, 3});
  PlaceDivinityDeck(builder, 2, {6, 5});
  PlaceDivinityDeck(builder, 3, {7, 8});
  PlaceDivinityDeck(builder, 4, {10, 11});
  PlaceDivinityDeck(builder, 5, {13, 14});
  auto state = builder.BuildWithChanceLedger();

  state->ApplyAction(Action(generated::ActionKind::kActivateDivinity, {16}));
  Check(testing::DuelFixtureBuilder::Data(*state).current ==
        duel::NodeFrame{
            duel::NodeKind::kChooseDivinityFromTopCards, 0,
            duel::MaterialNodeSource(Material(duel::MaterialKind::kDivinity, 16))});
  Check(
      state->LegalActions() ==
      Sorted(
          {Action(generated::ActionKind::kChooseDivinityFromTopCards, {2}),
           Action(generated::ActionKind::kChooseDivinityFromTopCards, {6}),
           Action(generated::ActionKind::kChooseDivinityFromTopCards, {7}),
           Action(generated::ActionKind::kChooseDivinityFromTopCards, {10}),
           Action(generated::ActionKind::kChooseDivinityFromTopCards, {13})}));
  for (int id : {2, 6, 7, 10, 13}) {
    const auto &candidate =
        Placement(*state, duel::MaterialKind::kDivinity, id);
    Check(candidate.zone == duel::Zone::kSelection);
    Check(candidate.known_to == duel::kKnownToBoth);
    Check(HasFlag(candidate, duel::MaterialFlag::kFaceUp));
  }
  CheckRoundTrip(game, *state);
  CheckLegalActionsExecutable(*state);
  CheckRejectedAtomically(
      *state, Action(generated::ActionKind::kChooseDivinityFromTopCards, {3}));

  state->ApplyAction(
      Action(generated::ActionKind::kChooseDivinityFromTopCards, {7}));
  Check(Placement(*state, duel::MaterialKind::kDivinity, 7).zone ==
        duel::Zone::kPlayerArea);
  Check(Placement(*state, duel::MaterialKind::kDivinity, 7).owner == 0);
  for (const auto &[id, position] : std::array<std::array<int, 2>, 4>{
           {{{2, 12}}, {{6, 22}}, {{10, 42}}, {{13, 52}}}}) {
    Check(Placement(*state, duel::MaterialKind::kDivinity, id) ==
          duel::MaterialPlacement{duel::Zone::kDeck,
                                  static_cast<std::int16_t>(position), -1,
                                  duel::kKnownToBoth, 0});
  }
  for (const auto &[id, position] : std::array<std::array<int, 2>, 5>{
           {{{3, 11}}, {{5, 21}}, {{8, 31}}, {{11, 41}}, {{14, 51}}}}) {
    Check(Placement(*state, duel::MaterialKind::kDivinity, id) ==
          duel::MaterialPlacement{duel::Zone::kDeck,
                                  static_cast<std::int16_t>(position), -1,
                                  duel::kKnownToNone, 0});
  }
  const auto &resolved = testing::DuelFixtureBuilder::Data(*state);
  Check(resolved.current == duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
  Check(!resolved.pending_turn.has_value());
  CheckRoundTrip(game, *state);
}

void GateEnkiUsesFixedPublicChanceTape() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = TurnBuilder(game);
  PlacePantheonDivinity(builder, 16);
  PlaceDivinityDeck(builder, 1, {1, 2});
  PlaceDivinityDeck(builder, 2, {6});
  PlaceProgressBox(builder, {1, 2, 3});
  auto state = builder.BuildWithChanceLedger();

  state->ApplyAction(Action(generated::ActionKind::kActivateDivinity, {16}));
  Check(state->CurrentPlayer() == open_spiel::kChancePlayerId);
  Check(state->CurrentChanceDescriptor().has_value());
  Check(state->CurrentChanceDescriptor()->scope == duel::ChanceScope::kEnkiBox);
  Check(state->CurrentChanceDescriptor()->sorted_material_ids ==
        std::vector<duel::MaterialIndex>{
            Material(duel::MaterialKind::kProgress, 1),
            Material(duel::MaterialKind::kProgress, 2),
            Material(duel::MaterialKind::kProgress, 3)});
  Check(state->LegalActions() == std::vector<open_spiel::Action>{0, 1, 2});
  CheckRoundTrip(game, *state);
  CheckLegalActionsExecutable(*state);

  state->ApplyAction(2);
  Check(state->LegalActions() == std::vector<open_spiel::Action>{0, 1});
  CheckRoundTrip(game, *state);
  state->ApplyAction(0);
  Check(testing::DuelFixtureBuilder::Data(*state).current ==
        duel::NodeFrame{
            duel::NodeKind::kChooseDivinityFromTopCards, 0,
            duel::MaterialNodeSource(Material(duel::MaterialKind::kDivinity, 16))});
  const auto invocations = state->ChanceInvocationsSince(0);
  Check(invocations.size() == 1);
  Check(invocations[0].scope == duel::ChanceScope::kEnkiBox);
  Check(invocations[0].initial_candidates ==
        std::vector<duel::MaterialIndex>{
            Material(duel::MaterialKind::kProgress, 1),
            Material(duel::MaterialKind::kProgress, 2),
            Material(duel::MaterialKind::kProgress, 3)});
  Check(invocations[0].outcome ==
        std::vector<duel::MaterialIndex>{
            Material(duel::MaterialKind::kProgress, 3),
            Material(duel::MaterialKind::kProgress, 1),
            Material(duel::MaterialKind::kProgress, 2)});
  Check(state->LegalActions() ==
        Sorted(
            {Action(generated::ActionKind::kChooseDivinityFromTopCards, {1}),
             Action(generated::ActionKind::kChooseDivinityFromTopCards, {6})}));
  for (const auto &[id, position] :
       std::array<std::array<int, 2>, 2>{{{{3, 2802}}, {{1, 2801}}}}) {
    Check(Placement(*state, duel::MaterialKind::kProgress, id) ==
          duel::MaterialPlacement{
              duel::Zone::kSelection, static_cast<std::int16_t>(position), -1,
              duel::kKnownToBoth, Flags({duel::MaterialFlag::kFaceUp})});
  }
  Check(
      Placement(*state, duel::MaterialKind::kProgress, 2) ==
      duel::MaterialPlacement{duel::Zone::kBox, 0, -1, duel::kKnownToNone, 0});
  CheckRoundTrip(game, *state);

  state->ApplyAction(
      Action(generated::ActionKind::kChooseDivinityFromTopCards, {1}));
  Check(testing::DuelFixtureBuilder::Data(*state).current ==
        duel::NodeFrame{
            duel::NodeKind::kChooseEnkiProgressToken, 0,
            duel::MaterialNodeSource(Material(duel::MaterialKind::kDivinity, 1))});
  Check(state->LegalActions() ==
        Sorted({Action(generated::ActionKind::kChooseEnkiProgressToken, {1}),
                Action(generated::ActionKind::kChooseEnkiProgressToken, {3})}));
  CheckRoundTrip(game, *state);
  CheckLegalActionsExecutable(*state);
  state->ApplyAction(
      Action(generated::ActionKind::kChooseEnkiProgressToken, {3}));
  const auto &acquired = Placement(*state, duel::MaterialKind::kProgress, 3);
  Check(acquired.zone == duel::Zone::kPlayerArea);
  Check(acquired.owner == 0);
  Check(acquired.known_to == duel::kKnownToBoth);
  Check(HasFlag(acquired, duel::MaterialFlag::kFaceUp));
  Check(Placement(*state, duel::MaterialKind::kProgress, 1) ==
        duel::MaterialPlacement{duel::Zone::kBox, 0, -1,
                                duel::kKnownToBoth, 0});
  Check(Placement(*state, duel::MaterialKind::kProgress, 2) ==
        duel::MaterialPlacement{duel::Zone::kBox, 0, -1,
                                duel::kKnownToNone, 0});
  Check(Placement(*state, duel::MaterialKind::kDivinity, 6) ==
        duel::MaterialPlacement{duel::Zone::kDeck, 21, -1, duel::kKnownToBoth,
                                0});
  const auto &resolved = testing::DuelFixtureBuilder::Data(*state);
  Check(resolved.current == duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
  Check(!resolved.pending_turn.has_value());
  CheckRoundTrip(game, *state);
}

enum class DivinityEntry { kPaid, kGate, kDivineTheater };

struct EnteredDivinity {
  std::unique_ptr<duel::DuelState> state;
  std::array<duel::PlayerState, 2> players_before;
  std::array<std::size_t, 2> history_sizes_before;
  std::array<std::uint32_t, duel::kChanceScopeCount> chance_counts_before;
  int paid_cost;
};

struct DivinityEntryCase {
  int id;
  duel::NodeKind initial_node;
  std::optional<open_spiel::Action> followup;
};

void ConfigureDivinityEffect(testing::DuelFixtureBuilder &builder, int id) {
  if (id == 1) {
    PlaceProgressBox(builder, {});
  } else if (id == 2) {
    PlaceOwnedProgress(builder, 4, 0);
    builder.SetPlacement({duel::MaterialKind::kProgress, 5},
                         {duel::Zone::kBoard, 1, -1, duel::kKnownToBoth,
                          Flags({duel::MaterialFlag::kFaceUp})});
  } else if (id == 3) {
    builder.SetPlacement({duel::MaterialKind::kBuilding, 35},
                         Owned(35, 1, true));
  } else if (id == 5) {
    builder.SetPlacement({duel::MaterialKind::kBuilding, 2}, Owned(2, 1, true));
  } else if (id == 8) {
    PlaceDiscardedBuilding(builder, 17);
  } else if (id == 9) {
    builder.SetPlacement({duel::MaterialKind::kBuilding, 2},
                         {duel::Zone::kDraftPool, 2509, -1, duel::kKnownToBoth,
                          Flags({duel::MaterialFlag::kFaceUp})});
  } else if (id == 10) {
    PlaceWonder(builder, 2, 0, 2, true);
    PlaceFoundation(builder, 22, 2, 0);
  } else if (id == 11) {
    PlaceDiscardedBuilding(builder, 17);
    PlaceWonder(builder, 2, 0, 2, false);
  } else if (id == 12) {
    PlaceWonder(builder, 2, 1, 1, false);
  } else if (id == 15) {
    builder.SetTracks(Tracks(2, 0, 0,
                             {duel::MilitaryTokenState::kDiscarded,
                              duel::MilitaryTokenState::kAvailable,
                              duel::MilitaryTokenState::kDiscarded,
                              duel::MilitaryTokenState::kDiscarded}));
  }
}

EnteredDivinity
EnterDivinity(const std::shared_ptr<const open_spiel::Game> &game, int id,
              DivinityEntry entry) {
  auto builder = TurnBuilder(game);
  builder.SetPlacement({duel::MaterialKind::kBuilding, 3},
                       {duel::Zone::kDraftPool, 2101, -1, duel::kKnownToBoth,
                        Flags({duel::MaterialFlag::kFaceUp})});
  ConfigureDivinityEffect(builder, id);

  if (entry == DivinityEntry::kDivineTheater) {
    PlaceWonder(builder, 16, 0, 1, false);
  } else {
    PlaceWonder(builder, 16, 0, 1, true);
    PlaceFoundation(builder, 1, 16, 0);
  }
  if (entry == DivinityEntry::kGate) {
    PlacePantheonDivinity(builder, 16);
  } else {
    PlaceOwnedDivinity(builder, 16, 0);
  }
  if (entry == DivinityEntry::kPaid) {
    PlacePantheonDivinity(builder, id);
  } else {
    PlaceDivinityDeck(builder, generated::kDivinities[id - 1].type, {id});
  }

  auto state = builder.BuildWithChanceLedger();
  const auto apply = [&](open_spiel::Action action) {
    const auto legal = state->LegalActions();
    Check(std::binary_search(legal.begin(), legal.end(), action));
    state->ApplyAction(action);
  };

  int paid_cost = 0;
  if (entry == DivinityEntry::kGate) {
    apply(Action(generated::ActionKind::kActivateDivinity, {16}));
    Check(testing::DuelFixtureBuilder::Data(*state).current ==
          duel::NodeFrame{
              duel::NodeKind::kChooseDivinityFromTopCards, 0,
              duel::MaterialNodeSource(
                  Material(duel::MaterialKind::kDivinity, 16))});
  } else if (entry == DivinityEntry::kDivineTheater) {
    apply(Action(generated::ActionKind::kConstructWonder, {1, 16}));
    Check(testing::DuelFixtureBuilder::Data(*state).current ==
          duel::NodeFrame{
              duel::NodeKind::kChooseDivinityDeck, 0,
              duel::MaterialNodeSource(
                  Material(duel::MaterialKind::kWonder, 16))});
    apply(Action(generated::ActionKind::kChooseDivinityDeck,
                 {generated::kDivinities[id - 1].type}));
    Check(testing::DuelFixtureBuilder::Data(*state).current ==
          duel::NodeFrame{
              duel::NodeKind::kChooseDivinityFromDeck, 0,
              duel::MaterialNodeSource(
                  Material(duel::MaterialKind::kWonder, 16))});
  }

  const auto &before = testing::DuelFixtureBuilder::Data(*state);
  const std::array<duel::PlayerState, 2> players_before = before.players;
  const std::array<std::size_t, 2> history_sizes_before{
      before.visible_history[0].size(), before.visible_history[1].size()};
  const auto chance_counts_before = before.chance_invocation_counters;
  if (entry == DivinityEntry::kPaid) {
    paid_cost = rules::PantheonActivationCost(
        before, 0, Material(duel::MaterialKind::kDivinity, id),
        std::span<const duel::MaterialIndex>{});
    apply(Action(generated::ActionKind::kActivateDivinity,
                 {static_cast<std::int16_t>(id)}));
  } else if (entry == DivinityEntry::kGate) {
    apply(Action(generated::ActionKind::kChooseDivinityFromTopCards,
                 {static_cast<std::int16_t>(id)}));
  } else {
    apply(Action(generated::ActionKind::kChooseDivinityFromDeck,
                 {static_cast<std::int16_t>(id)}));
  }
  return {std::move(state), players_before, history_sizes_before,
          chance_counts_before, paid_cost};
}

duel::DuelStateData NormalizedEffect(const EnteredDivinity &entry) {
  duel::DuelStateData normalized =
      testing::DuelFixtureBuilder::Data(*entry.state);
  for (open_spiel::Player player = 0; player < 2; ++player) {
    normalized.players[player].coins -= entry.players_before[player].coins;
    normalized.players[player].astarte_coins -=
        entry.players_before[player].astarte_coins;
    auto &history = normalized.visible_history[player];
    Check(history.size() > entry.history_sizes_before[player]);
    history.erase(history.begin(),
                  history.begin() + entry.history_sizes_before[player]);
    Check(history.front().kind == duel::VisibleEventKind::kObservedAction);
    history.erase(history.begin());
  }
  normalized.players[0].coins += entry.paid_cost;
  for (std::size_t index = 0; index < duel::kChanceScopeCount; ++index) {
    Check(normalized.chance_invocation_counters[index] >=
          entry.chance_counts_before[index]);
    normalized.chance_invocation_counters[index] -=
        entry.chance_counts_before[index];
  }
  return normalized;
}

void CheckEntrySpecificEffect(int id, const duel::DuelStateData &data) {
  if (id == 4) {
    Check(data.players[0].astarte_coins == 7);
  } else if (id == 6) {
    Check(data.players[0].coins == 12);
  } else if (id == 7) {
    Check(rules::CivilianScore(data, 0) == 11);
  } else if (id == 13) {
    Check(data.tracks.conflict_position == 2);
  }
}

void CheckFollowupEffect(int id, const duel::DuelState &state) {
  const auto &data = testing::DuelFixtureBuilder::Data(state);
  if (id == 2) {
    Check(Placement(state, duel::MaterialKind::kProgress, 5).owner == 0);
  } else if (id == 3) {
    Check(HasFlag(Placement(state, duel::MaterialKind::kBuilding, 35),
                  duel::MaterialFlag::kSnakeMarked));
  } else if (id == 5) {
    Check(Placement(state, duel::MaterialKind::kBuilding, 2).owner == 0);
  } else if (id == 8) {
    const auto &building = Placement(state, duel::MaterialKind::kBuilding, 17);
    Check(building.owner == 0);
    Check(HasFlag(building, duel::MaterialFlag::kConstructed));
  } else if (id == 9) {
    Check(Placement(state, duel::MaterialKind::kBuilding, 2).zone ==
          duel::Zone::kDiscard);
  } else if (id == 10) {
    Check(!HasFlag(Placement(state, duel::MaterialKind::kWonder, 2),
                   duel::MaterialFlag::kConstructed));
    Check(Placement(state, duel::MaterialKind::kBuilding, 22).zone ==
          duel::Zone::kDiscard);
  } else if (id == 11) {
    Check(HasFlag(Placement(state, duel::MaterialKind::kWonder, 2),
                  duel::MaterialFlag::kConstructed));
    Check(Placement(state, duel::MaterialKind::kBuilding, 17).zone ==
          duel::Zone::kWonderFoundation);
  } else if (id == 12) {
    Check(Placement(state, duel::MaterialKind::kWonder, 2).owner == 0);
  } else if (id == 14) {
    Check(data.tracks.minerva_position == 4);
  } else if (id == 15) {
    Check(data.tracks.military_tokens[1] ==
          duel::MilitaryTokenState::kDiscarded);
  }
}

void D01ToD15HaveEquivalentPaidGateAndDivineTheaterEffects() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  const std::array<DivinityEntryCase, 15> cases{{
      {1, duel::NodeKind::kPlayerTurn, std::nullopt},
      {2, duel::NodeKind::kChooseProgressToken,
       Action(generated::ActionKind::kChooseProgressToken, {5})},
      {3, duel::NodeKind::kPlaceSnakeToken,
       Action(generated::ActionKind::kPlaceSnakeToken, {35})},
      {4, duel::NodeKind::kPlayerTurn, std::nullopt},
      {5, duel::NodeKind::kTakeBuilding,
       Action(generated::ActionKind::kTakeBuilding, {2})},
      {6, duel::NodeKind::kPlayerTurn, std::nullopt},
      {7, duel::NodeKind::kPlayerTurn, std::nullopt},
      {8, duel::NodeKind::kChooseDiscardedBuilding,
       Action(generated::ActionKind::kChooseDiscardedBuilding, {17})},
      {9, duel::NodeKind::kDiscardAgeCard,
       Action(generated::ActionKind::kDiscardAgeCard, {24})},
      {10, duel::NodeKind::kDeconstructWonder,
       Action(generated::ActionKind::kDeconstructWonder, {2})},
      {11, duel::NodeKind::kConstructWonderWithDiscardedBuilding,
       Action(generated::ActionKind::kConstructWonder, {17, 2})},
      {12, duel::NodeKind::kTakeUnconstructedWonder,
       Action(generated::ActionKind::kTakeUnconstructedWonder, {2})},
      {13, duel::NodeKind::kPlayerTurn, std::nullopt},
      {14, duel::NodeKind::kPlaceMinervaToken,
       Action(generated::ActionKind::kPlaceMinervaToken, {4})},
      {15, duel::NodeKind::kDiscardMilitaryToken,
       Action(generated::ActionKind::kDiscardMilitaryToken, {2})},
  }};

  for (const auto &test : cases) {
    std::array<EnteredDivinity, 3> entries{
        EnterDivinity(game, test.id, DivinityEntry::kPaid),
        EnterDivinity(game, test.id, DivinityEntry::kGate),
        EnterDivinity(game, test.id, DivinityEntry::kDivineTheater)};
    for (const auto &entry : entries) {
      const auto &data = testing::DuelFixtureBuilder::Data(*entry.state);
      Check(data.current ==
            duel::NodeFrame{
                test.initial_node,
                test.initial_node == duel::NodeKind::kPlayerTurn ? 1 : 0,
                test.initial_node == duel::NodeKind::kPlayerTurn
                    ? duel::kNoNodeSource
                    : duel::MaterialNodeSource(
                          Material(duel::MaterialKind::kDivinity, test.id))});
      Check(Placement(*entry.state, duel::MaterialKind::kDivinity, test.id) ==
            Owned(test.id, 0, false));
      Check(Placement(*entry.state, duel::MaterialKind::kDivinity, 16) ==
            Owned(16, 0, false));
      Check(Placement(*entry.state, duel::MaterialKind::kWonder, 16) ==
            Owned(1, 0, true));
      CheckEntrySpecificEffect(test.id, NormalizedEffect(entry));
    }
    const duel::DuelStateData initial = NormalizedEffect(entries[0]);
    Check(NormalizedEffect(entries[1]) == initial);
    Check(NormalizedEffect(entries[2]) == initial);

    if (!test.followup.has_value())
      continue;
    for (auto &entry : entries) {
      const auto legal = entry.state->LegalActions();
      Check(std::binary_search(legal.begin(), legal.end(), *test.followup));
      entry.state->ApplyAction(*test.followup);
      CheckFollowupEffect(test.id, *entry.state);
    }
    const duel::DuelStateData completed = NormalizedEffect(entries[0]);
    Check(NormalizedEffect(entries[1]) == completed);
    Check(NormalizedEffect(entries[2]) == completed);
  }
}

void CheckEnkiChance(const duel::DuelState &state,
                     std::uint32_t invocation_index) {
  Check(state.CurrentPlayer() == open_spiel::kChancePlayerId);
  const auto descriptor = state.CurrentChanceDescriptor();
  Check(descriptor.has_value());
  Check(descriptor->scope == duel::ChanceScope::kEnkiBox);
  Check(descriptor->invocation_index == invocation_index);
  Check(descriptor->sorted_material_ids ==
        std::vector<duel::MaterialIndex>{
            Material(duel::MaterialKind::kProgress, 1),
            Material(duel::MaterialKind::kProgress, 2),
            Material(duel::MaterialKind::kProgress, 3)});
  Check(state.LegalActions() == std::vector<open_spiel::Action>{0, 1, 2});
}

void DriveFixedEnkiChance(duel::DuelState &state) {
  ApplyLegal(state, 2);
  Check(state.LegalActions() == std::vector<open_spiel::Action>{0, 1});
  ApplyLegal(state, 0);
}

void EnkiRewardsReturnToBoxAndSecondPublicRevealReshuffles() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  for (bool gate_first : {false, true}) {
    auto builder = TurnBuilder(game);
    PlacePantheonDivinity(builder, 16);
    PlaceWonder(builder, 16, gate_first ? 1 : 0, 1, false);
    PlaceDivinityDeck(builder, 1, {1, 2});
    PlaceDivinityDeck(builder, 2, {6});
    PlaceProgressBox(builder, {1, 2, 3});
    builder.SetPlacement({duel::MaterialKind::kBuilding, 3},
                         {duel::Zone::kDraftPool, 2509, -1, duel::kKnownToBoth,
                          Flags({duel::MaterialFlag::kFaceUp})});
    auto state = builder.BuildWithChanceLedger();

    if (gate_first) {
      ApplyLegal(*state,
                 Action(generated::ActionKind::kActivateDivinity, {16}));
    } else {
      ApplyLegal(*state,
                 Action(generated::ActionKind::kConstructWonder, {1, 16}));
      ApplyLegal(*state,
                 Action(generated::ActionKind::kChooseDivinityDeck, {1}));
    }
    CheckEnkiChance(*state, 0);
    DriveFixedEnkiChance(*state);
    ApplyLegal(*state,
               Action(gate_first
                          ? generated::ActionKind::kChooseDivinityFromTopCards
                          : generated::ActionKind::kChooseDivinityFromDeck,
                      {static_cast<std::int16_t>(gate_first ? 6 : 2)}));

    for (int id : {1, 3}) {
      Check(Placement(*state, duel::MaterialKind::kProgress, id) ==
            duel::MaterialPlacement{duel::Zone::kBox, 0, -1, duel::kKnownToBoth,
                                    0});
    }
    Check(Placement(*state, duel::MaterialKind::kProgress, 2) ==
          duel::MaterialPlacement{duel::Zone::kBox, 0, -1, duel::kKnownToNone,
                                  0});
    Check(
        Placement(*state, duel::MaterialKind::kDivinity, 1) ==
        duel::MaterialPlacement{duel::Zone::kDeck,
                                static_cast<std::int16_t>(gate_first ? 12 : 11),
                                -1, duel::kKnownToBoth, 0});

    if (gate_first) {
      ApplyLegal(*state,
                 Action(generated::ActionKind::kConstructWonder, {1, 16}));
      ApplyLegal(*state,
                 Action(generated::ActionKind::kChooseDivinityDeck, {1}));
    } else {
      ApplyLegal(*state,
                 Action(generated::ActionKind::kActivateDivinity, {16}));
    }
    CheckEnkiChance(*state, 1);
    CheckRoundTrip(game, *state);
    DriveFixedEnkiChance(*state);
    const auto invocations = state->ChanceInvocationsSince(0);
    Check(invocations.size() == 2);
    Check(invocations[1].scope == duel::ChanceScope::kEnkiBox);
    Check(invocations[1].invocation_index == 1);
    Check(invocations[1].outcome ==
          std::vector<duel::MaterialIndex>{
              Material(duel::MaterialKind::kProgress, 3),
              Material(duel::MaterialKind::kProgress, 1),
              Material(duel::MaterialKind::kProgress, 2)});
    CheckRoundTrip(game, *state);
  }
}

void ZeusTakesAttachedOfferingBeforeDraftReveal() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  testing::DuelFixtureBuilder builder(game);
  builder.SetCurrent(
             {duel::NodeKind::kChooseDivinityFromDeck, 0,
              duel::MaterialNodeSource(
                  Material(duel::MaterialKind::kWonder, 16))})
      .SetPendingTurn({0, false})
      .SetTracks(Tracks(2))
      .SetTerminal({duel::TerminalReason::kNone, open_spiel::kInvalidPlayer})
      .SetCoins(0, 100)
      .SetCoins(1, 100)
      .SetPlacement({duel::MaterialKind::kBuilding, 24},
                    {duel::Zone::kDraftPool, 2202, -1, duel::kKnownToNone, 0})
      .SetPlacement({duel::MaterialKind::kBuilding, 3},
                    {duel::Zone::kDraftPool, 2101, -1, duel::kKnownToNone, 0})
      .SetPlacement({duel::MaterialKind::kOffering, 1},
                    {duel::Zone::kBoard, 7, -1, duel::kKnownToBoth,
                     Flags({duel::MaterialFlag::kFaceUp})})
      .SetPlacement({duel::MaterialKind::kDivinity, 9},
                    {duel::Zone::kSelection, 1601, -1, duel::kKnownToBoth,
                     Flags({duel::MaterialFlag::kFaceUp})});
  PlaceWonder(builder, 16, 0, 16, true);
  auto state = builder.BuildWithChanceLedger();

  state->ApplyAction(
      Action(generated::ActionKind::kChooseDivinityFromDeck, {9}));
  const auto legal = state->LegalActions();
  Check(
      std::binary_search(legal.begin(), legal.end(),
                         Action(generated::ActionKind::kDiscardAgeCard, {7})));
  state->ApplyAction(Action(generated::ActionKind::kDiscardAgeCard, {7}));
  Check(Placement(*state, duel::MaterialKind::kOffering, 1) ==
        duel::MaterialPlacement{duel::Zone::kPlayerArea, 1, 0,
                                duel::kKnownToBoth,
                                Flags({duel::MaterialFlag::kFaceUp})});
  Check(Placement(*state, duel::MaterialKind::kBuilding, 3).known_to ==
        duel::kKnownToBoth);
  for (open_spiel::Player viewer = 0; viewer < 2; ++viewer) {
    const auto &history =
        testing::DuelFixtureBuilder::Data(*state).visible_history[viewer];
    const auto offering = std::find_if(
        history.begin(), history.end(), [](const duel::VisibleEvent &event) {
          return event.kind == duel::VisibleEventKind::kMaterialDiscovered &&
                 event.material == Material(duel::MaterialKind::kOffering, 1);
        });
    const auto revealed = std::find_if(
        history.begin(), history.end(), [](const duel::VisibleEvent &event) {
          return event.kind == duel::VisibleEventKind::kMaterialDiscovered &&
                 event.material == Material(duel::MaterialKind::kBuilding, 3);
        });
    Check(offering != history.end());
    Check(revealed != history.end());
    Check(offering < revealed);
  }
  CheckRoundTrip(game, *state);
}

void AnubisLeavesImmediateEffectsAndStopsConstructedEffects() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  {
    auto builder = TurnBuilder(game);
    PlacePantheonDivinity(builder, 10);
    PlaceWonder(builder, 14, 0, 1, true);
    PlaceFoundation(builder, 22, 14, 0);
    builder.SetSenate(0, {0, 2, 0, 1, 0, 0}, 9)
        .SetSenate(1, {1, 0, 0, 0, 0, 0}, 11);
    auto state = builder.BuildWithChanceLedger();
    const auto influence =
        testing::DuelFixtureBuilder::Data(*state).senate_influence;
    const auto reserve =
        testing::DuelFixtureBuilder::Data(*state).senate_reserve;
    state->ApplyAction(Action(generated::ActionKind::kActivateDivinity, {10}));
    state->ApplyAction(Action(generated::ActionKind::kDeconstructWonder, {14}));
    const auto &data = testing::DuelFixtureBuilder::Data(*state);
    Check(data.senate_influence == influence);
    Check(data.senate_reserve == reserve);
    CheckRoundTrip(game, *state);
  }
  {
    auto builder = TurnBuilder(game);
    PlacePantheonDivinity(builder, 10);
    PlaceWonder(builder, 3, 0, 1, true);
    PlaceFoundation(builder, 22, 3, 0);
    auto state = builder.BuildWithChanceLedger();
    state->ApplyAction(Action(generated::ActionKind::kActivateDivinity, {10}));
    const int score =
        rules::CivilianScore(testing::DuelFixtureBuilder::Data(*state), 0);
    state->ApplyAction(Action(generated::ActionKind::kDeconstructWonder, {3}));
    Check(rules::CivilianScore(testing::DuelFixtureBuilder::Data(*state), 0) ==
          score - generated::kWonders[2].item.victory_points);
    CheckRoundTrip(game, *state);
  }
  {
    auto builder = TurnBuilder(game);
    PlacePantheonDivinity(builder, 10);
    PlaceWonder(builder, 15, 0, 1, true);
    PlaceFoundation(builder, 22, 15, 0);
    auto state = builder.BuildWithChanceLedger();
    state->ApplyAction(Action(generated::ActionKind::kActivateDivinity, {10}));
    Check(rules::PantheonActivationCost(
              testing::DuelFixtureBuilder::Data(*state), 0, 5, false, 0) == 3);
    state->ApplyAction(Action(generated::ActionKind::kDeconstructWonder, {15}));
    Check(rules::PantheonActivationCost(
              testing::DuelFixtureBuilder::Data(*state), 0, 5, false, 0) == 5);
    CheckRoundTrip(game, *state);
  }
}

void MarsReachesBothCapitalsWithoutMinerva() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  const std::array<duel::MilitaryTokenState, 4> discarded{
      duel::MilitaryTokenState::kDiscarded,
      duel::MilitaryTokenState::kDiscarded,
      duel::MilitaryTokenState::kDiscarded,
      duel::MilitaryTokenState::kDiscarded};
  for (open_spiel::Player actor = 0; actor < 2; ++actor) {
    const int conflict = actor == 0 ? 7 : -7;
    auto builder = TurnBuilder(game, 2, actor, conflict);
    builder.SetTracks(Tracks(2, actor, conflict, discarded));
    PlacePantheonDivinity(builder, 13);
    auto state = builder.BuildWithChanceLedger();
    state->ApplyAction(Action(generated::ActionKind::kActivateDivinity, {13}));
    const auto &data = testing::DuelFixtureBuilder::Data(*state);
    Check(data.tracks.conflict_position == (actor == 0 ? 9 : -9));
    Check(data.terminal ==
          duel::TerminalResult{duel::TerminalReason::kMilitary, actor});
    Check(data.current == duel::NodeFrame{duel::NodeKind::kTerminal,
                                          open_spiel::kTerminalPlayerId});
    Check(data.pending.empty());
    Check(!data.pending_turn.has_value());
    Check(state->LegalActions().empty());
    CheckRoundTrip(game, *state);
  }
}

void NeptuneSkipsUnavailableInfluenceEffects() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  const std::array<duel::MilitaryTokenState, 4> available{
      duel::MilitaryTokenState::kAvailable,
      duel::MilitaryTokenState::kAvailable,
      duel::MilitaryTokenState::kApplied,
      duel::MilitaryTokenState::kApplied};
  const auto choose = [](duel::DuelState &state, int discarded, int applied) {
    state.ApplyAction(Action(generated::ActionKind::kActivateDivinity, {15}));
    state.ApplyAction(Action(generated::ActionKind::kDiscardMilitaryToken,
                             {static_cast<std::int16_t>(discarded)}));
    state.ApplyAction(Action(generated::ActionKind::kApplyMilitaryToken,
                             {static_cast<std::int16_t>(applied)}));
  };
  {
    auto builder = TurnBuilder(game);
    builder.SetTracks(Tracks(2, 0, 0, available))
        .SetSenate(0, {1, 0, 0, 0, 0, 0}, 11);
    PlacePantheonDivinity(builder, 15);
    auto state = builder.BuildWithChanceLedger();
    choose(*state, 2, 1);
    const auto &moving = testing::DuelFixtureBuilder::Data(*state);
    Check(moving.current ==
          duel::NodeFrame{duel::NodeKind::kMoveInfluence, 0,
                          duel::MilitaryTokenNodeSource(0)});
    Check(moving.pending.empty());
    Check(state->LegalActions() ==
          Sorted({Action(generated::ActionKind::kMoveInfluence, {1, 2}),
                  Action(generated::ActionKind::kSkipMoveInfluence)}));
    state->ApplyAction(Action(generated::ActionKind::kSkipMoveInfluence));
    const auto &resolved = testing::DuelFixtureBuilder::Data(*state);
    Check(resolved.current == duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
    Check(resolved.pending.empty());
    Check(!resolved.pending_turn.has_value());
    CheckRoundTrip(game, *state);
  }
  {
    auto builder = TurnBuilder(game);
    builder.SetTracks(Tracks(2, 0, 0, available));
    PlacePantheonDivinity(builder, 15);
    auto state = builder.BuildWithChanceLedger();
    choose(*state, 2, 1);
    const auto &resolved = testing::DuelFixtureBuilder::Data(*state);
    Check(resolved.current == duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
    Check(resolved.pending.empty());
    Check(!resolved.pending_turn.has_value());
    CheckRoundTrip(game, *state);
  }
  {
    auto builder = TurnBuilder(game);
    builder.SetTracks(Tracks(2, 0, 0, available))
        .SetSenate(0, {12, 0, 0, 0, 0, 0}, 0);
    PlacePantheonDivinity(builder, 15);
    auto state = builder.BuildWithChanceLedger();
    choose(*state, 1, 2);
    const auto &resolved = testing::DuelFixtureBuilder::Data(*state);
    Check(resolved.current == duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
    Check(resolved.pending.empty());
    Check(!resolved.pending_turn.has_value());
    CheckRoundTrip(game, *state);
  }
}

void D09ToD16RejectInvalidActivationAndFollowupActionsAtomically() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  for (std::int16_t id = 9; id <= 16; ++id) {
    auto builder = TurnBuilder(game);
    auto state = builder.BuildWithChanceLedger();
    CheckRejectedAtomically(
        *state, Action(generated::ActionKind::kActivateDivinity, {id}));
  }

  const std::array<std::pair<int, open_spiel::Action>, 7> invalid{{
      {9, Action(generated::ActionKind::kDiscardAgeCard, {23})},
      {10, Action(generated::ActionKind::kDeconstructWonder, {3})},
      {11, Action(generated::ActionKind::kConstructWonder, {17, 3})},
      {12, Action(generated::ActionKind::kTakeUnconstructedWonder, {3})},
      {13, Action(generated::ActionKind::kPlaceInfluence, {1})},
      {14, Action(generated::ActionKind::kTakeUnconstructedWonder, {1})},
      {15, Action(generated::ActionKind::kDiscardMilitaryToken, {1})},
  }};
  for (const auto &[id, action] : invalid) {
    EnteredDivinity entry = EnterDivinity(game, id, DivinityEntry::kPaid);
    CheckRejectedAtomically(*entry.state, action);
  }

  auto builder = TurnBuilder(game);
  PlacePantheonDivinity(builder, 16);
  PlaceDivinityDeck(builder, 2, {6});
  auto state = builder.BuildWithChanceLedger();
  state->ApplyAction(Action(generated::ActionKind::kActivateDivinity, {16}));
  CheckRejectedAtomically(
      *state, Action(generated::ActionKind::kChooseDivinityFromTopCards, {1}));
}

int main() {
  D09ToD16RejectInvalidActivationAndFollowupActionsAtomically();
  EnkiRewardsReturnToBoxAndSecondPublicRevealReshuffles();
  ZeusTakesAttachedOfferingBeforeDraftReveal();
  AnubisLeavesImmediateEffectsAndStopsConstructedEffects();
  MarsReachesBothCapitalsWithoutMinerva();
  NeptuneSkipsUnavailableInfluenceEffects();
  D01ToD15HaveEquivalentPaidGateAndDivineTheaterEffects();
  GateWithNoNonemptyMythologyDeckEndsTheTurn();
  GateWithOneNonemptyDeckRevealsAndAppliesItsTopDivinity();
  GateWithFiveNonemptyDecksUsesPublicCandidatesAndReturnsEachTop();
  GateEnkiUsesFixedPublicChanceTape();
  NeptuneWithNoAvailableMilitaryTokenEndsTheTurn();
  NeptuneWithOneAvailableMilitaryTokenOnlyDiscardsIt();
  NeptuneWithTwoAvailableTokensDiscardsOneAndAppliesSmallAgora();
  NeptuneWithFourAvailableTokensAppliesLargeAgora();
  NeptuneLargeTokenSurvivesNestedDecreeNineBatch();
  NeptuneLargeTokenMovesInfluenceGainedDuringRemoval();
  LargeMilitaryTokenForcesRemoveThenOffersMoveBeforeResuming();
  PoliticalVictoryFromMilitaryTokenPrecedesRemainingCapitalMovement();
  MarsPausesAtSmallMilitaryTokenAndForcesInfluencePlacement();
  SmallMilitaryTokenAllowsZeroRemainingStepsAndRoundTrips();
  MarsMovesTwoStepsWithPoliorceticsButWithoutStrategyEnhancement();
  MinervaExcludesOnlyTheConflictPawnSpace();
  MinervaStopsBeforeItsTargetAndCanBlockTheCapital();
  ZeusTargetsFaceUpFaceDownAndCoveredCardsByLocation();
  ZeusTakesAnAttachedMythologyTokenBeforeDraftReveal();
  AnubisDeconstructsEitherPlayersWonderAndAllowsRebuilding();
  AnubisDoesNotRestoreTheEighthWonder();
  AnubisWithoutAConstructedWonderEndsTheTurn();
  IsisBuildsEveryDiscardAndOwnedWonderPairForFree();
  IsisEndsTheTurnWhenEitherCandidateSetIsEmpty();
  RaTransfersAnOpponentWonderAsTheFifthWithoutSelectionEffects();
  RaWithoutAnOpponentUnbuiltWonderEndsTheTurn();
}
