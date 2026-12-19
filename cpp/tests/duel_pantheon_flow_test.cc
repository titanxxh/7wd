#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

constexpr std::array<int, 10> kExpectedMythologyTypes{1, 1, 2, 2, 3,
                                                       3, 4, 4, 5, 5};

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
  const bool ledger_enabled = state.ChanceLedgerEnabled();
  const auto ledger = ledger_enabled
                          ? state.ChanceInvocationsSince(0)
                          : std::vector<duel::ChanceInvocation>{};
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
  } catch (const ExpectedSpielError&) {
    rejected = true;
  }
  open_spiel::SetErrorHandler(AbortSpielError);
  Check(rejected);
  Check(state.Serialize() == serialized);
  Check(state.FullHistory() == history);
  Check(state.LegalActions() == legal);
  Check(state.MoveNumber() == move_number);
  if (ledger_enabled) Check(state.ChanceInvocationsSince(0) == ledger);
  for (open_spiel::Player player = 0; player < 2; ++player) {
    Check(state.ObservationString(player) == observations[player]);
    Check(state.InformationStateString(player) == information_states[player]);
    Check(state.ObservationTensor(player) == observation_tensors[player]);
    Check(state.InformationStateTensor(player) == information_tensors[player]);
  }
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

void PantheonCostUsesSpaceDirectionAndOfferingSubset() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  for (bool gate : {false, true}) {
    for (open_spiel::Player player = 0; player < 2; ++player) {
      for (int space = 1; space <= 6; ++space) {
        duel::GlobalTracks tracks;
        tracks.age = 2;
        tracks.game_start_player = 0;
        tracks.age_start_player = player;
        const int divinity_id = gate ? 16 : 7;
        testing::DuelFixtureBuilder builder(game);
        builder.SetCurrent({duel::NodeKind::kPlayerTurn, player})
            .SetTracks(tracks)
            .SetTerminal(
                {duel::TerminalReason::kNone, open_spiel::kInvalidPlayer})
            .SetPlacement({duel::MaterialKind::kBuilding, 1},
                          {duel::Zone::kDraftPool, 2505, -1,
                           duel::kKnownToBoth, FaceUp()})
            .SetPlacement(
                {duel::MaterialKind::kDivinity,
                 static_cast<std::int16_t>(divinity_id)},
                {duel::Zone::kPantheon, static_cast<std::int16_t>(space), -1,
                 duel::kKnownToBoth, FaceUp()});
        auto state = builder.Build();
        const int printed = player == 0 ? 9 - space : space + 2;
        Check(rules::PantheonActivationCost(
                  testing::DuelFixtureBuilder::Data(*state), player,
                  Material(duel::MaterialKind::kDivinity, divinity_id), {}) ==
              printed * (gate ? 2 : 1));
      }
    }
  }

  duel::GlobalTracks tracks;
  tracks.age = 2;
  tracks.game_start_player = 0;
  tracks.age_start_player = 0;
  testing::DuelFixtureBuilder builder(game);
  builder.SetCurrent({duel::NodeKind::kPlayerTurn, 0})
      .SetTracks(tracks)
      .SetTerminal(
          {duel::TerminalReason::kNone, open_spiel::kInvalidPlayer})
      .SetPlacement({duel::MaterialKind::kBuilding, 1},
                    {duel::Zone::kDraftPool, 2505, -1, duel::kKnownToBoth,
                     FaceUp()})
      .SetPlacement({duel::MaterialKind::kDivinity, 16},
                    {duel::Zone::kPantheon, 6, -1, duel::kKnownToBoth,
                     FaceUp()})
      .SetPlacement(
          {duel::MaterialKind::kWonder, 15},
          {duel::Zone::kPlayerArea, 15, 0, duel::kKnownToBoth,
           static_cast<duel::MaterialFlags>(duel::MaterialFlag::kFaceUp) |
               static_cast<duel::MaterialFlags>(
                   duel::MaterialFlag::kConstructed)});
  for (int id = 1; id <= 3; ++id) {
    builder.SetPlacement(
        {duel::MaterialKind::kOffering, static_cast<std::int16_t>(id)},
        {duel::Zone::kPlayerArea, static_cast<std::int16_t>(id), 0,
         duel::kKnownToBoth, FaceUp()});
  }
  auto state = builder.Build();
  const auto& data = testing::DuelFixtureBuilder::Data(*state);
  for (int mask = 0; mask < 8; ++mask) {
    std::vector<duel::MaterialIndex> offerings;
    int discount = 0;
    for (int id = 1; id <= 3; ++id) {
      if ((mask & (1 << (id - 1))) == 0) continue;
      offerings.push_back(Material(duel::MaterialKind::kOffering, id));
      discount += generated::kOfferingTokens[id - 1].discount;
    }
    Check(rules::PantheonActivationCost(
              data, 0, Material(duel::MaterialKind::kDivinity, 16),
              offerings) == std::max(0, 4 - discount));
  }
}

void PaidTanitActivationConsumesAFullTurn() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  duel::GlobalTracks tracks;
  tracks.age = 2;
  tracks.game_start_player = 0;
  tracks.age_start_player = 0;
  testing::DuelFixtureBuilder builder(game);
  builder.SetCurrent({duel::NodeKind::kPlayerTurn, 0})
      .SetTracks(tracks)
      .SetCoins(0, 10)
      .SetCoins(1, 10)
      .SetTerminal(
          {duel::TerminalReason::kNone, open_spiel::kInvalidPlayer})
      .SetPlacement({duel::MaterialKind::kBuilding, 1},
                    {duel::Zone::kDraftPool, 2505, -1, duel::kKnownToBoth,
                     FaceUp()})
      .SetPlacement({duel::MaterialKind::kDivinity, 6},
                    {duel::Zone::kPantheon, 6, -1, duel::kKnownToBoth,
                     FaceUp()})
      .SetPlacement({duel::MaterialKind::kOffering, 1},
                    {duel::Zone::kPlayerArea, 1, 0, duel::kKnownToBoth,
                     FaceUp()});
  auto state = builder.Build();
  const auto activate =
      Action(generated::ActionKind::kActivateDivinity, {6, 1});
  const auto legal = state->LegalActions();
  Check(std::binary_search(legal.begin(), legal.end(), activate));

  state->ApplyAction(activate);
  const auto& data = testing::DuelFixtureBuilder::Data(*state);
  Check(data.current == duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
  Check(data.players[0].coins == 21);
  Check(data.materials[Material(duel::MaterialKind::kDivinity, 6)].zone ==
        duel::Zone::kPlayerArea);
  Check(data.materials[Material(duel::MaterialKind::kDivinity, 6)].owner == 0);
  Check(data.materials[Material(duel::MaterialKind::kOffering, 1)].zone ==
        duel::Zone::kDiscard);
  Check(data.materials[Material(duel::MaterialKind::kBuilding, 1)].zone ==
        duel::Zone::kDraftPool);
}

void AstarteCoinsPayAfterTreasuryAndScoreIndividually() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  duel::GlobalTracks tracks;
  tracks.age = 2;
  tracks.game_start_player = 0;
  tracks.age_start_player = 0;
  testing::DuelFixtureBuilder builder(game);
  builder.SetCurrent({duel::NodeKind::kPlayerTurn, 0})
      .SetTracks(tracks)
      .SetCoins(0, 1)
      .SetAstarteCoins(0, 7)
      .SetTerminal(
          {duel::TerminalReason::kNone, open_spiel::kInvalidPlayer})
      .SetPlacement({duel::MaterialKind::kBuilding, 1},
                    {duel::Zone::kDraftPool, 2505, -1, duel::kKnownToBoth,
                     FaceUp()})
      .SetPlacement({duel::MaterialKind::kDivinity, 4},
                    {duel::Zone::kPlayerArea, 4, 0, duel::kKnownToBoth,
                     FaceUp()})
      .SetPlacement({duel::MaterialKind::kDivinity, 7},
                    {duel::Zone::kPantheon, 6, -1, duel::kKnownToBoth,
                     FaceUp()});
  auto state = builder.Build();
  const auto activate = Action(generated::ActionKind::kActivateDivinity, {7});
  const auto legal = state->LegalActions();
  Check(std::binary_search(legal.begin(), legal.end(), activate));
  state->ApplyAction(activate);
  const auto& data = testing::DuelFixtureBuilder::Data(*state);
  Check(data.players[0].coins == 0);
  Check(data.players[0].astarte_coins == 5);
  Check(rules::CivilianScore(data, 0) == 14);
  CheckRoundTrip(game, *state);
}

void AstarteCoinsIgnoreOpponentCoinLoss() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  duel::GlobalTracks tracks;
  tracks.age = 2;
  tracks.game_start_player = 0;
  tracks.age_start_player = 0;
  testing::DuelFixtureBuilder builder(game);
  builder.SetCurrent({duel::NodeKind::kPlayerTurn, 0})
      .SetTracks(tracks)
      .SetCoins(0, 20)
      .SetCoins(1, 3)
      .SetAstarteCoins(1, 7)
      .SetTerminal(
          {duel::TerminalReason::kNone, open_spiel::kInvalidPlayer})
      .SetPlacement({duel::MaterialKind::kBuilding, 1},
                    {duel::Zone::kDraftPool, 2505, -1, duel::kKnownToBoth,
                     FaceUp()})
      .SetPlacement({duel::MaterialKind::kDivinity, 4},
                    {duel::Zone::kPlayerArea, 4, 1, duel::kKnownToBoth,
                     FaceUp()})
      .SetPlacement({duel::MaterialKind::kWonder, 11},
                    {duel::Zone::kPlayerArea, 11, 0, duel::kKnownToBoth,
                     FaceUp()});
  auto state = builder.Build();
  state->ApplyAction(
      Action(generated::ActionKind::kConstructWonder, {1, 11}));
  const auto& data = testing::DuelFixtureBuilder::Data(*state);
  Check(data.players[1].coins == 0);
  Check(data.players[1].astarte_coins == 7);
  CheckRoundTrip(game, *state);
}

void AstarteCoinsDecideCivilianTerminal() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  duel::GlobalTracks tracks;
  tracks.age = 3;
  tracks.game_start_player = 0;
  tracks.age_start_player = 0;
  testing::DuelFixtureBuilder builder(game);
  builder.SetCurrent({duel::NodeKind::kPlayerTurn, 0})
      .SetTracks(tracks)
      .SetAstarteCoins(0, 7)
      .SetTerminal(
          {duel::TerminalReason::kNone, open_spiel::kInvalidPlayer})
      .SetPlacement({duel::MaterialKind::kBuilding, 1},
                    {duel::Zone::kDraftPool, 3708, -1, duel::kKnownToBoth,
                     FaceUp()})
      .SetPlacement({duel::MaterialKind::kDivinity, 4},
                    {duel::Zone::kPlayerArea, 4, 0, duel::kKnownToBoth,
                     FaceUp()});
  auto state = builder.Build();
  state->ApplyAction(Action(generated::ActionKind::kDiscardBuilding, {1}));
  const auto& data = testing::DuelFixtureBuilder::Data(*state);
  Check(data.terminal ==
        duel::TerminalResult{duel::TerminalReason::kCivilian, 0});
  Check(state->Returns() == std::vector<double>({1, -1}));
  CheckRoundTrip(game, *state);
}

void MythologyTokenResolvesPrivatelyBeforeDraftReveal() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  duel::GlobalTracks tracks;
  tracks.age = 1;
  tracks.game_start_player = 0;
  tracks.age_start_player = 0;
  testing::DuelFixtureBuilder builder(game);
  builder.SetCurrent({duel::NodeKind::kPlayerTurn, 0})
      .SetTracks(tracks)
      .SetCoins(0, 10)
      .SetCoins(1, 10)
      .SetTerminal(
          {duel::TerminalReason::kNone, open_spiel::kInvalidPlayer})
      .SetPlacement({duel::MaterialKind::kBuilding, 1},
                    {duel::Zone::kDraftPool, 1513, -1, duel::kKnownToBoth,
                     FaceUp()})
      .SetPlacement({duel::MaterialKind::kBuilding, 2},
                    {duel::Zone::kDraftPool, 1412, -1,
                     duel::kKnownToNone, 0})
      .SetPlacement({duel::MaterialKind::kMythology, 1},
                    {duel::Zone::kBoard, 17, -1, duel::kKnownToBoth,
                     FaceUp()})
      .SetPlacement({duel::MaterialKind::kDivinity, 1},
                    {duel::Zone::kDeck, 13, -1, duel::kKnownToNone, 0})
      .SetPlacement({duel::MaterialKind::kDivinity, 2},
                    {duel::Zone::kDeck, 12, -1, duel::kKnownToNone, 0})
      .SetPlacement({duel::MaterialKind::kDivinity, 3},
                    {duel::Zone::kDeck, 11, -1, duel::kKnownToNone, 0});
  auto state = builder.Build();
  state->ApplyAction(Action(generated::ActionKind::kDiscardBuilding, {1}));
  const auto& selecting = testing::DuelFixtureBuilder::Data(*state);
  Check(selecting.current ==
        duel::NodeFrame{
            duel::NodeKind::kChooseAndPlaceDivinity, 0,
            duel::MaterialNodeSource(
                Material(duel::MaterialKind::kMythology, 1))});
  Check(selecting.materials[Material(duel::MaterialKind::kMythology, 1)] ==
        duel::MaterialPlacement{duel::Zone::kPlayerArea, 1, 0,
                                duel::kKnownToBoth, FaceUp()});
  for (int id : {1, 2}) {
    const auto& candidate =
        selecting.materials[Material(duel::MaterialKind::kDivinity, id)];
    Check(candidate.zone == duel::Zone::kSelection);
    Check(candidate.known_to == duel::KnownToPlayer(0));
  }
  const auto& covered =
      selecting.materials[Material(duel::MaterialKind::kBuilding, 2)];
  Check(covered.known_to == duel::kKnownToNone);
  Check(state->LegalActions().size() == 12);

  const auto choose =
      Action(generated::ActionKind::kChooseAndPlaceDivinity, {1, 3});
  auto first_choice = state->Clone();
  auto second_choice = state->Clone();
  auto fourth_space = state->Clone();
  first_choice->ApplyAction(choose);
  second_choice->ApplyAction(
      Action(generated::ActionKind::kChooseAndPlaceDivinity, {2, 3}));
  fourth_space->ApplyAction(
      Action(generated::ActionKind::kChooseAndPlaceDivinity, {1, 4}));
  Check(first_choice->ObservationString(0) !=
        second_choice->ObservationString(0));
  Check(first_choice->InformationStateString(0) !=
        second_choice->InformationStateString(0));
  Check(first_choice->ObservationString(1) ==
        second_choice->ObservationString(1));
  Check(first_choice->InformationStateString(1) ==
        second_choice->InformationStateString(1));
  Check(first_choice->ObservationTensor(1) ==
        second_choice->ObservationTensor(1));
  Check(first_choice->InformationStateTensor(1) ==
        second_choice->InformationStateTensor(1));
  Check(first_choice->ObservationString(1) !=
        fourth_space->ObservationString(1));
  Check(first_choice->InformationStateString(1) !=
        fourth_space->InformationStateString(1));
  Check(first_choice->ObservationTensor(1) !=
        fourth_space->ObservationTensor(1));
  Check(first_choice->InformationStateTensor(1) !=
        fourth_space->InformationStateTensor(1));
  state->ApplyAction(choose);
  const auto& resolved = testing::DuelFixtureBuilder::Data(*state);
  Check(resolved.current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
  Check(resolved.materials[Material(duel::MaterialKind::kDivinity, 1)] ==
        duel::MaterialPlacement{duel::Zone::kPantheon, 3, -1,
                                duel::KnownToPlayer(0), 0});
  Check(resolved.materials[Material(duel::MaterialKind::kDivinity, 2)].zone ==
        duel::Zone::kDeck);
  Check(resolved.materials[Material(duel::MaterialKind::kDivinity, 2)]
            .known_to == duel::KnownToPlayer(0));
  Check(resolved.materials[Material(duel::MaterialKind::kBuilding, 2)]
            .known_to == duel::kKnownToBoth);
  const auto public_private_event = std::find_if(
      resolved.visible_history[1].rbegin(),
      resolved.visible_history[1].rend(), [](const duel::VisibleEvent& event) {
        return event.kind == duel::VisibleEventKind::kPrivateActionOccurred;
      });
  Check(public_private_event != resolved.visible_history[1].rend());
  Check(public_private_event->zone == duel::Zone::kPantheon);
  Check(public_private_event->position == 3);
  CheckRoundTrip(game, *state);
}

void EveryMythologyTypeSupportsOneAndTwoPrivateCandidates() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  const std::array<int, 5> first_divinities{1, 4, 7, 10, 13};
  for (open_spiel::Player actor = 0; actor < 2; ++actor) {
    for (int token_id = 1; token_id <= 10; ++token_id) {
      const int type = kExpectedMythologyTypes[token_id - 1];
      Check(generated::kMythologyTokens[token_id - 1].type == type);
      for (int count = 1; count <= 2; ++count) {
        duel::GlobalTracks tracks;
        tracks.age = 1;
        tracks.game_start_player = 0;
        tracks.age_start_player = actor;
        testing::DuelFixtureBuilder builder(game);
        builder.SetCurrent({duel::NodeKind::kPlayerTurn, actor})
            .SetTracks(tracks)
            .SetCoins(0, 10)
            .SetCoins(1, 10)
            .SetTerminal(
                {duel::TerminalReason::kNone, open_spiel::kInvalidPlayer})
            .SetPlacement({duel::MaterialKind::kBuilding, 1},
                          {duel::Zone::kDraftPool, 1513, -1,
                           duel::kKnownToBoth, FaceUp()})
            .SetPlacement({duel::MaterialKind::kBuilding, 2},
                          {duel::Zone::kDraftPool, 1412, -1,
                           duel::kKnownToNone, 0})
            .SetPlacement(
                {duel::MaterialKind::kMythology,
                 static_cast<std::int16_t>(token_id)},
                {duel::Zone::kBoard, 17, -1, duel::kKnownToBoth, FaceUp()});
        const int deck_size = count == 2 ? 3 : 1;
        for (int index = 0; index < count; ++index) {
          builder.SetPlacement(
              {duel::MaterialKind::kDivinity,
               static_cast<std::int16_t>(first_divinities[type - 1] + index)},
              {duel::Zone::kDeck,
               static_cast<std::int16_t>(type * 10 + deck_size - index), -1,
               duel::kKnownToNone, 0});
        }
        if (count == 2) {
          builder.SetPlacement(
              {duel::MaterialKind::kDivinity,
               static_cast<std::int16_t>(first_divinities[type - 1] + 2)},
              {duel::Zone::kDeck,
               static_cast<std::int16_t>(type * 10 + 1), -1,
               duel::kKnownToNone, 0});
        }
        auto state = builder.Build();
        state->ApplyAction(
            Action(generated::ActionKind::kDiscardBuilding, {1}));
        const auto& selecting = testing::DuelFixtureBuilder::Data(*state);
        Check(selecting.current ==
              duel::NodeFrame{
                  duel::NodeKind::kChooseAndPlaceDivinity, actor,
                  duel::MaterialNodeSource(Material(
                      duel::MaterialKind::kMythology, token_id))});
        Check(selecting.materials[Material(duel::MaterialKind::kMythology,
                                           token_id)] ==
              duel::MaterialPlacement{
                  duel::Zone::kPlayerArea,
                  static_cast<std::int16_t>(token_id),
                  static_cast<std::int8_t>(actor), duel::kKnownToBoth,
                  FaceUp()});
        for (int index = 0; index < count; ++index) {
          const auto& candidate = selecting.materials[Material(
              duel::MaterialKind::kDivinity,
              first_divinities[type - 1] + index)];
          Check(candidate.zone == duel::Zone::kSelection);
          Check(candidate.known_to == duel::KnownToPlayer(actor));
        }
        const auto legal = state->LegalActions();
        Check(legal.size() == static_cast<std::size_t>(count * 6));
        Check(std::is_sorted(legal.begin(), legal.end()));
        Check(std::adjacent_find(legal.begin(), legal.end()) == legal.end());
        CheckRoundTrip(game, *state);
        for (open_spiel::Action action : legal) {
          auto clone = state->Clone();
          clone->ApplyAction(action);
        }
        const int selected_id = first_divinities[type - 1];
        state->ApplyAction(Action(
            generated::ActionKind::kChooseAndPlaceDivinity,
            {static_cast<std::int16_t>(selected_id), 6}));
        const auto& resolved = testing::DuelFixtureBuilder::Data(*state);
        Check(resolved.current ==
              duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1 - actor});
        Check(resolved.materials[Material(duel::MaterialKind::kDivinity,
                                          selected_id)] ==
              duel::MaterialPlacement{duel::Zone::kPantheon, 6, -1,
                                      duel::KnownToPlayer(actor), 0});
        if (count == 2) {
          Check(resolved.materials[Material(duel::MaterialKind::kDivinity,
                                            selected_id + 1)] ==
                duel::MaterialPlacement{
                    duel::Zone::kDeck,
                    static_cast<std::int16_t>(type * 10 + 2), -1,
                    duel::KnownToPlayer(actor), 0});
          Check(resolved.materials[Material(duel::MaterialKind::kDivinity,
                                            selected_id + 2)] ==
                duel::MaterialPlacement{
                    duel::Zone::kDeck,
                    static_cast<std::int16_t>(type * 10 + 1), -1,
                    duel::kKnownToNone, 0});
        }
        CheckRoundTrip(game, *state);
      }
    }
  }
}

void PrivateMythologyChoiceHidesBothDestinationsUntilReveal() {
  using M = duel::MaterialKind;
  using A = generated::ActionKind;
  enum class Prior { kTopCard, kPublicPair, kLastCard };
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  for (int actor : {0, 1}) {
    const int viewer = 1 - actor;
    for (Prior prior : {Prior::kTopCard, Prior::kPublicPair, Prior::kLastCard}) {
      const bool single = prior == Prior::kLastCard;
      const bool both = prior == Prior::kPublicPair;
      duel::GlobalTracks tracks;
      tracks.age = 1;
      tracks.game_start_player = 0;
      tracks.age_start_player = actor;
      testing::DuelFixtureBuilder builder(game);
      builder.SetCurrent({duel::NodeKind::kPlayerTurn, actor})
          .SetTracks(tracks)
          .SetCoins(0, 10)
          .SetCoins(1, 10)
          .SetTerminal(
              {duel::TerminalReason::kNone, open_spiel::kInvalidPlayer})
          .SetPlacement({M::kBuilding, 1},
                        {duel::Zone::kDraftPool, 1513, -1, duel::kKnownToBoth,
                         FaceUp()})
          .SetPlacement({M::kBuilding, 2},
                        {duel::Zone::kDraftPool, 1412, -1, duel::kKnownToNone, 0})
          .SetPlacement({M::kBuilding, 24},
                        {duel::Zone::kDraftPool, 2505, -1, duel::kKnownToNone, 0})
          .SetPlacement({M::kMythology, 3},
                        {duel::Zone::kBoard, 17, -1, duel::kKnownToBoth, FaceUp()})
          .SetPlacement({M::kDivinity, 4},
                        {duel::Zone::kDeck,
                         static_cast<std::int16_t>(single ? 21 : 22), -1,
                         both ? duel::kKnownToBoth : duel::KnownToPlayer(viewer),
                         0});
      if (!single) {
        builder.SetPlacement({M::kDivinity, 5},
                             {duel::Zone::kDeck, 21, -1,
                              both ? duel::kKnownToBoth : duel::kKnownToNone, 0});
      }
      auto left = builder.BuildWithChanceLedger();
      left->ApplyAction(Action(A::kDiscardBuilding, {1}));
      const auto& drawn = testing::DuelFixtureBuilder::Data(*left);
      Check(drawn.materials[Material(M::kDivinity, 4)].known_to ==
            duel::kKnownToBoth);
      Check(left->LegalActions().size() == (single ? 6 : 12));
      CheckRejectedAtomically(*left,
                              Action(A::kChooseAndPlaceDivinity, {6, 1}));
      left->ApplyAction(Action(A::kChooseAndPlaceDivinity, {4, 1}));
      if (single) {
        // The space is public and there was only one possible identity.
        const auto& data = testing::DuelFixtureBuilder::Data(*left);
        Check(data.materials[Material(M::kDivinity, 4)].known_to ==
              duel::kKnownToBoth);
        CheckRoundTrip(game, *left);
        continue;
      }

      // Condition on the same draw and space 1. These are the only two
      // possible choices, even if both cards were public previously.
      auto right = builder.BuildWithChanceLedger();
      right->ApplyAction(Action(A::kDiscardBuilding, {1}));
      right->ApplyAction(Action(A::kChooseAndPlaceDivinity, {5, 1}));
      Check(left->CurrentPlayer() == viewer && right->CurrentPlayer() == viewer);
      Check(left->LegalActions() == right->LegalActions());
      Check(left->ObservationTensor(viewer) == right->ObservationTensor(viewer));
      Check(left->ObservationString(viewer) == right->ObservationString(viewer));
      Check(left->InformationStateTensor(viewer) ==
            right->InformationStateTensor(viewer));
      Check(left->InformationStateString(viewer) ==
            right->InformationStateString(viewer));
      Check(left->InformationStateHashTensor(viewer) ==
            right->InformationStateHashTensor(viewer));
      Check(left->ObservationTensor(actor) != right->ObservationTensor(actor));
      Check(left->InformationStateString(actor) !=
            right->InformationStateString(actor));
      for (auto* state : {left.get(), right.get()}) {
        const auto& data = testing::DuelFixtureBuilder::Data(*state);
        for (int id : {4, 5}) {
          Check(data.materials[Material(M::kDivinity, id)].known_to ==
                duel::KnownToPlayer(actor));
        }
        CheckRoundTrip(game, *state);
        state->ApplyAction(Action(A::kDiscardBuilding, {2}));
        Check(testing::DuelFixtureBuilder::Data(*state).tracks.age == 2);
      }
      Check(left->ObservationTensor(viewer) != right->ObservationTensor(viewer));
    }
  }
}

void MultipleMythologyTokensResolveByIdBeforeAnyReveal() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  duel::GlobalTracks tracks;
  tracks.age = 1;
  tracks.game_start_player = 0;
  tracks.age_start_player = 1;
  testing::DuelFixtureBuilder builder(game);
  builder.SetCurrent({duel::NodeKind::kPlayerTurn, 1})
      .SetTracks(tracks)
      .SetCoins(0, 10)
      .SetCoins(1, 10)
      .SetTerminal(
          {duel::TerminalReason::kNone, open_spiel::kInvalidPlayer})
      .SetPlacement({duel::MaterialKind::kBuilding, 1},
                    {duel::Zone::kDraftPool, 1206, -1,
                     duel::kKnownToNone, 0})
      .SetPlacement({duel::MaterialKind::kBuilding, 2},
                    {duel::Zone::kDraftPool, 1210, -1,
                     duel::kKnownToNone, 0})
      .SetPlacement({duel::MaterialKind::kBuilding, 3},
                    {duel::Zone::kDraftPool, 1513, -1,
                     duel::kKnownToBoth, FaceUp()})
      .SetPlacement({duel::MaterialKind::kMythology, 1},
                    {duel::Zone::kBoard, 6, -1, duel::kKnownToBoth,
                     FaceUp()})
      .SetPlacement({duel::MaterialKind::kMythology, 3},
                    {duel::Zone::kBoard, 4, -1, duel::kKnownToBoth,
                     FaceUp()})
      .SetPlacement({duel::MaterialKind::kDivinity, 1},
                    {duel::Zone::kDeck, 11, -1, duel::kKnownToNone, 0})
      .SetPlacement({duel::MaterialKind::kDivinity, 4},
                    {duel::Zone::kDeck, 21, -1, duel::kKnownToNone, 0});
  auto state = builder.Build();
  state->ApplyAction(Action(generated::ActionKind::kDiscardBuilding, {3}));
  const auto& first = testing::DuelFixtureBuilder::Data(*state);
  Check(first.current ==
        duel::NodeFrame{
            duel::NodeKind::kChooseAndPlaceDivinity, 1,
            duel::MaterialNodeSource(
                Material(duel::MaterialKind::kMythology, 1))});
  Check(first.materials[Material(duel::MaterialKind::kMythology, 1)].owner ==
        1);
  Check(first.materials[Material(duel::MaterialKind::kMythology, 3)].zone ==
        duel::Zone::kBoard);
  state->ApplyAction(
      Action(generated::ActionKind::kChooseAndPlaceDivinity, {1, 1}));
  const auto& second = testing::DuelFixtureBuilder::Data(*state);
  Check(second.current ==
        duel::NodeFrame{
            duel::NodeKind::kChooseAndPlaceDivinity, 1,
            duel::MaterialNodeSource(
                Material(duel::MaterialKind::kMythology, 3))});
  Check(second.materials[Material(duel::MaterialKind::kMythology, 3)].owner ==
        1);
  for (int building_id : {1, 2}) {
    Check(second.materials[Material(duel::MaterialKind::kBuilding,
                                    building_id)]
              .known_to == duel::kKnownToNone);
  }
  state->ApplyAction(
      Action(generated::ActionKind::kChooseAndPlaceDivinity, {4, 2}));
  const auto& resolved = testing::DuelFixtureBuilder::Data(*state);
  Check(resolved.current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 0});
  for (int building_id : {1, 2}) {
    Check(resolved.materials[Material(duel::MaterialKind::kBuilding,
                                      building_id)]
              .known_to == duel::kKnownToBoth);
  }
  const auto token_one = Material(duel::MaterialKind::kMythology, 1);
  const auto token_three = Material(duel::MaterialKind::kMythology, 3);
  const auto& history = resolved.visible_history[0];
  const auto first_discovery = std::find_if(
      history.begin(), history.end(), [&](const duel::VisibleEvent& event) {
        return event.kind == duel::VisibleEventKind::kMaterialDiscovered &&
               event.material == token_one;
      });
  const auto second_discovery = std::find_if(
      history.begin(), history.end(), [&](const duel::VisibleEvent& event) {
        return event.kind == duel::VisibleEventKind::kMaterialDiscovered &&
               event.material == token_three;
      });
  Check(first_discovery != history.end());
  Check(second_discovery != history.end());
  Check(first_discovery < second_discovery);
  CheckRoundTrip(game, *state);
}

void AstarteActivationCreatesProtectedCoins() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  duel::GlobalTracks tracks;
  tracks.age = 2;
  tracks.game_start_player = 0;
  tracks.age_start_player = 0;
  testing::DuelFixtureBuilder builder(game);
  builder.SetCurrent({duel::NodeKind::kPlayerTurn, 0})
      .SetTracks(tracks)
      .SetCoins(0, 3)
      .SetTerminal(
          {duel::TerminalReason::kNone, open_spiel::kInvalidPlayer})
      .SetPlacement({duel::MaterialKind::kBuilding, 1},
                    {duel::Zone::kDraftPool, 2505, -1, duel::kKnownToBoth,
                     FaceUp()})
      .SetPlacement({duel::MaterialKind::kDivinity, 4},
                    {duel::Zone::kPantheon, 6, -1, duel::kKnownToBoth,
                     FaceUp()});
  auto state = builder.Build();
  state->ApplyAction(Action(generated::ActionKind::kActivateDivinity, {4}));
  const auto& data = testing::DuelFixtureBuilder::Data(*state);
  Check(data.players[0].coins == 0);
  Check(data.players[0].astarte_coins == 7);
}

void AgeTwoRevealsPantheonAndPlacesGateBeforeStartPlayerChoice() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  duel::GlobalTracks tracks;
  tracks.age = 1;
  tracks.game_start_player = 0;
  tracks.age_start_player = 0;
  testing::DuelFixtureBuilder builder(game);
  builder.SetCurrent({duel::NodeKind::kPlayerTurn, 0})
      .SetTracks(tracks)
      .SetCoins(0, 10)
      .SetCoins(1, 10)
      .SetTerminal(
          {duel::TerminalReason::kNone, open_spiel::kInvalidPlayer})
      .SetPlacement({duel::MaterialKind::kBuilding, 1},
                    {duel::Zone::kDraftPool, 1513, -1, duel::kKnownToBoth,
                     FaceUp()})
      .SetPlacement({duel::MaterialKind::kBuilding, 24},
                    {duel::Zone::kDraftPool, 2505, -1,
                     duel::kKnownToNone, 0})
      .SetPlacement({duel::MaterialKind::kDivinity, 16},
                    {duel::Zone::kDeck, 61, -1, duel::kKnownToNone, 0});
  const std::array<int, 3> offering_slots{7, 9, 12};
  for (std::size_t index = 0; index < offering_slots.size(); ++index) {
    builder.SetPlacement(
        {duel::MaterialKind::kOffering,
         static_cast<std::int16_t>(index + 1)},
        {duel::Zone::kBoard,
         static_cast<std::int16_t>(offering_slots[index]), -1,
         duel::kKnownToNone, 0});
  }
  const std::array<int, 5> divinities{2, 4, 7, 10, 13};
  for (std::size_t index = 0; index < divinities.size(); ++index) {
    builder.SetPlacement(
        {duel::MaterialKind::kDivinity,
         static_cast<std::int16_t>(divinities[index])},
        {duel::Zone::kPantheon, static_cast<std::int16_t>(index + 1), -1,
         duel::KnownToPlayer(index % 2), 0});
  }
  auto state = builder.Build();
  state->ApplyAction(Action(generated::ActionKind::kDiscardBuilding, {1}));
  const auto& data = testing::DuelFixtureBuilder::Data(*state);
  Check(data.tracks.age == 2);
  Check(data.current ==
        duel::NodeFrame{duel::NodeKind::kSelectStartPlayer, 0});
  for (int id : divinities) {
    const auto& placement =
        data.materials[Material(duel::MaterialKind::kDivinity, id)];
    Check(placement.zone == duel::Zone::kPantheon);
    Check(placement.known_to == duel::kKnownToBoth);
    Check(placement.flags == FaceUp());
  }
  Check(data.materials[Material(duel::MaterialKind::kDivinity, 16)] ==
        duel::MaterialPlacement{duel::Zone::kPantheon, 6, -1,
                                duel::kKnownToBoth, FaceUp()});
  for (std::size_t index = 0; index < offering_slots.size(); ++index) {
    Check(data.materials[Material(duel::MaterialKind::kOffering,
                                  static_cast<int>(index + 1))] ==
          duel::MaterialPlacement{
              duel::Zone::kBoard,
              static_cast<std::int16_t>(offering_slots[index]), -1,
              duel::kKnownToBoth, FaceUp()});
  }
}

void AgeTwoPublicEnkiChancePrecedesStartPlayerChoice() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  duel::GlobalTracks tracks;
  tracks.age = 1;
  tracks.game_start_player = 0;
  tracks.age_start_player = 0;
  testing::DuelFixtureBuilder builder(game);
  builder.SetCurrent({duel::NodeKind::kPlayerTurn, 0})
      .SetTracks(tracks)
      .SetCoins(0, 10)
      .SetCoins(1, 10)
      .SetTerminal(
          {duel::TerminalReason::kNone, open_spiel::kInvalidPlayer})
      .SetPlacement({duel::MaterialKind::kBuilding, 1},
                    {duel::Zone::kDraftPool, 1513, -1, duel::kKnownToBoth,
                     FaceUp()})
      .SetPlacement({duel::MaterialKind::kBuilding, 24},
                    {duel::Zone::kDraftPool, 2505, -1,
                     duel::kKnownToNone, 0})
      .SetPlacement({duel::MaterialKind::kDivinity, 16},
                    {duel::Zone::kDeck, 61, -1, duel::kKnownToNone, 0});
  const std::array<int, 5> divinities{1, 4, 7, 10, 13};
  for (std::size_t index = 0; index < divinities.size(); ++index) {
    builder.SetPlacement(
        {duel::MaterialKind::kDivinity,
         static_cast<std::int16_t>(divinities[index])},
        {duel::Zone::kPantheon, static_cast<std::int16_t>(index + 1), -1,
         duel::KnownToPlayer(index % 2), 0});
  }
  for (int id = 1; id <= 15; ++id) {
    builder.SetPlacement(
        {duel::MaterialKind::kProgress, static_cast<std::int16_t>(id)},
        id <= 3
            ? duel::MaterialPlacement{duel::Zone::kBox, 0, -1,
                                      duel::kKnownToNone, 0}
            : duel::MaterialPlacement{duel::Zone::kBoard, 0, -1,
                                      duel::kKnownToBoth, FaceUp()});
  }
  auto state = builder.BuildWithChanceLedger();
  state->ApplyAction(Action(generated::ActionKind::kDiscardBuilding, {1}));
  Check(state->CurrentPlayer() == open_spiel::kChancePlayerId);
  Check(state->CurrentChanceDescriptor().has_value());
  Check(state->CurrentChanceDescriptor()->scope == duel::ChanceScope::kEnkiBox);
  Check(testing::DuelFixtureBuilder::Data(*state)
            .materials[Material(duel::MaterialKind::kDivinity, 1)] ==
        duel::MaterialPlacement{duel::Zone::kPantheon, 1, -1,
                                duel::kKnownToBoth, FaceUp()});
  const auto chance_actions = state->LegalActions();
  Check(!chance_actions.empty());
  Check(std::is_sorted(chance_actions.begin(), chance_actions.end()));
  Check(std::adjacent_find(chance_actions.begin(), chance_actions.end()) ==
        chance_actions.end());
  for (open_spiel::Action action : chance_actions) {
    auto clone = state->Clone();
    clone->ApplyAction(action);
  }
  state->ApplyAction(0);
  Check(state->CurrentPlayer() == open_spiel::kChancePlayerId);
  Check(state->CurrentChanceDescriptor().has_value());
  Check(state->CurrentChanceDescriptor()->scope == duel::ChanceScope::kEnkiBox);
  CheckRoundTrip(game, *state);
  state->ApplyAction(0);
  const auto& data = testing::DuelFixtureBuilder::Data(*state);
  Check(data.current ==
        duel::NodeFrame{duel::NodeKind::kSelectStartPlayer, 0});
  Check(state->ChanceInvocationsSince(0).size() == 1);
  Check(state->ChanceInvocationsSince(0)[0].scope ==
        duel::ChanceScope::kEnkiBox);
  for (int id : {1, 2}) {
    Check(data.materials[Material(duel::MaterialKind::kProgress, id)].zone ==
          duel::Zone::kSelection);
    Check(data.materials[Material(duel::MaterialKind::kProgress, id)]
              .known_to == duel::kKnownToBoth);
    Check(data.materials[Material(duel::MaterialKind::kProgress, id)].flags ==
          FaceUp());
  }
  Check(data.materials[Material(duel::MaterialKind::kProgress, 3)] ==
        duel::MaterialPlacement{duel::Zone::kBox, 0, -1,
                                duel::kKnownToNone, 0});
  const auto start_actions = state->LegalActions();
  Check(!start_actions.empty());
  Check(std::is_sorted(start_actions.begin(), start_actions.end()));
  Check(std::adjacent_find(start_actions.begin(), start_actions.end()) ==
        start_actions.end());
  for (open_spiel::Action action : start_actions) {
    auto clone = state->Clone();
    clone->ApplyAction(action);
  }
  CheckRoundTrip(game, *state);
}

void AgeThreeKeepsUnactivatedPantheonAvailable() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  duel::GlobalTracks tracks;
  tracks.age = 2;
  tracks.game_start_player = 0;
  tracks.age_start_player = 0;
  testing::DuelFixtureBuilder builder(game);
  builder.SetCurrent({duel::NodeKind::kPlayerTurn, 0})
      .SetTracks(tracks)
      .SetCoins(0, 10)
      .SetCoins(1, 10)
      .SetTerminal(
          {duel::TerminalReason::kNone, open_spiel::kInvalidPlayer})
      .SetPlacement({duel::MaterialKind::kBuilding, 1},
                    {duel::Zone::kDraftPool, 2505, -1, duel::kKnownToBoth,
                     FaceUp()})
      .SetPlacement({duel::MaterialKind::kBuilding, 47},
                    {duel::Zone::kDraftPool, 3106, -1,
                     duel::kKnownToNone, 0})
      .SetPlacement({duel::MaterialKind::kDivinity, 7},
                    {duel::Zone::kPantheon, 1, -1, duel::kKnownToBoth,
                     FaceUp()});
  auto state = builder.Build();
  state->ApplyAction(Action(generated::ActionKind::kDiscardBuilding, {1}));
  const auto& selecting = testing::DuelFixtureBuilder::Data(*state);
  Check(selecting.tracks.age == 3);
  Check(selecting.current ==
        duel::NodeFrame{duel::NodeKind::kSelectStartPlayer, 0});
  Check(selecting.materials[Material(duel::MaterialKind::kDivinity, 7)] ==
        duel::MaterialPlacement{duel::Zone::kPantheon, 1, -1,
                                duel::kKnownToBoth, FaceUp()});
  state->ApplyAction(
      Action(generated::ActionKind::kSelectStartPlayer, {0}));
  const auto activate = Action(generated::ActionKind::kActivateDivinity, {7});
  const auto legal = state->LegalActions();
  Check(std::binary_search(legal.begin(), legal.end(), activate));
  Check(std::is_sorted(legal.begin(), legal.end()));
  Check(std::adjacent_find(legal.begin(), legal.end()) == legal.end());
  for (open_spiel::Action action : legal) {
    auto clone = state->Clone();
    clone->ApplyAction(action);
  }
  state->ApplyAction(activate);
  const auto& resolved = testing::DuelFixtureBuilder::Data(*state);
  Check(resolved.current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
  Check(resolved.materials[Material(duel::MaterialKind::kDivinity, 7)].zone ==
        duel::Zone::kPlayerArea);
  CheckRoundTrip(game, *state);
}

void EveryMythologyTokenMakesItsGrandTempleFreeWithoutConsumption() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  for (int token_id = 1; token_id <= 10; ++token_id) {
    duel::GlobalTracks tracks;
    tracks.age = 3;
    tracks.game_start_player = 0;
    tracks.age_start_player = 0;
    const int type = kExpectedMythologyTypes[token_id - 1];
    Check(generated::kMythologyTokens[token_id - 1].type == type);
    const int temple_id = 86 + type;
    testing::DuelFixtureBuilder builder(game);
    builder.SetCurrent({duel::NodeKind::kPlayerTurn, 0})
        .SetTracks(tracks)
        .SetCoins(0, 0)
        .SetCoins(1, 0)
        .SetTerminal(
            {duel::TerminalReason::kNone, open_spiel::kInvalidPlayer})
        .SetPlacement(
            {duel::MaterialKind::kBuilding,
             static_cast<std::int16_t>(temple_id)},
            {duel::Zone::kDraftPool, 3706, -1, duel::kKnownToBoth,
             FaceUp()})
        .SetPlacement({duel::MaterialKind::kBuilding, 1},
                      {duel::Zone::kDraftPool, 3708, -1,
                       duel::kKnownToBoth, FaceUp()})
        .SetPlacement(
            {duel::MaterialKind::kMythology,
             static_cast<std::int16_t>(token_id)},
            {duel::Zone::kPlayerArea, static_cast<std::int16_t>(token_id), 0,
             duel::kKnownToBoth, FaceUp()});
    auto state = builder.Build();
    const auto temple = Material(duel::MaterialKind::kBuilding, temple_id);
    const auto payment = rules::MinimumPayment(
        testing::DuelFixtureBuilder::Data(*state), 0, temple);
    Check(payment.coin_cost == 0);
    Check(payment.chain_free);
    const auto construct = Action(generated::ActionKind::kConstructBuilding,
                                  {static_cast<std::int16_t>(temple_id)});
    const auto legal = state->LegalActions();
    Check(std::binary_search(legal.begin(), legal.end(), construct));
    state->ApplyAction(construct);
    const auto& data = testing::DuelFixtureBuilder::Data(*state);
    Check(data.materials[Material(duel::MaterialKind::kMythology, token_id)] ==
          duel::MaterialPlacement{duel::Zone::kPlayerArea,
                                  static_cast<std::int16_t>(token_id), 0,
                                  duel::kKnownToBoth, FaceUp()});
  }
}

void EveryOfferingTokenIsTakenBeforeRevealWithItsExactDiscount() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  const std::array<int, 3> slots{7, 9, 12};
  const std::array<int, 3> targets{2202, 2206, 2212};
  const std::array<int, 3> blockers{2303, 2307, 2311};
  const std::array<int, 3> discounts{2, 3, 4};
  for (int token_id = 1; token_id <= 3; ++token_id) {
    duel::GlobalTracks tracks;
    tracks.age = 2;
    tracks.game_start_player = 0;
    tracks.age_start_player = 0;
    testing::DuelFixtureBuilder builder(game);
    builder.SetCurrent({duel::NodeKind::kPlayerTurn, 0})
        .SetTracks(tracks)
        .SetCoins(0, 10)
        .SetCoins(1, 10)
        .SetTerminal(
            {duel::TerminalReason::kNone, open_spiel::kInvalidPlayer})
        .SetPlacement({duel::MaterialKind::kBuilding, 1},
                      {duel::Zone::kDraftPool,
                       static_cast<std::int16_t>(blockers[token_id - 1]), -1,
                       duel::kKnownToBoth, FaceUp()})
        .SetPlacement({duel::MaterialKind::kBuilding, 2},
                      {duel::Zone::kDraftPool,
                       static_cast<std::int16_t>(targets[token_id - 1]), -1,
                       duel::kKnownToNone, 0})
        .SetPlacement(
            {duel::MaterialKind::kOffering,
             static_cast<std::int16_t>(token_id)},
            {duel::Zone::kBoard,
             static_cast<std::int16_t>(slots[token_id - 1]), -1,
             duel::kKnownToNone, 0})
        .SetPlacement({duel::MaterialKind::kDivinity, 7},
                      {duel::Zone::kPantheon, 1, -1,
                       duel::kKnownToBoth, FaceUp()});
    auto state = builder.Build();
    state->ApplyAction(Action(generated::ActionKind::kDiscardBuilding, {1}));
    const auto& data = testing::DuelFixtureBuilder::Data(*state);
    const auto offering = Material(duel::MaterialKind::kOffering, token_id);
    Check(data.materials[offering] ==
          duel::MaterialPlacement{duel::Zone::kPlayerArea,
                                  static_cast<std::int16_t>(token_id), 0,
                                  duel::kKnownToBoth, FaceUp()});
    Check(data.materials[Material(duel::MaterialKind::kBuilding, 2)]
              .known_to == duel::kKnownToBoth);
    const auto& history = data.visible_history[0];
    const auto offering_discovery = std::find_if(
        history.begin(), history.end(), [&](const duel::VisibleEvent& event) {
          return event.kind == duel::VisibleEventKind::kMaterialDiscovered &&
                 event.material == offering;
        });
    const auto building_discovery = std::find_if(
        history.begin(), history.end(), [&](const duel::VisibleEvent& event) {
          return event.kind == duel::VisibleEventKind::kMaterialDiscovered &&
                 event.material ==
                                      Material(duel::MaterialKind::kBuilding,
                                               2);
        });
    Check(offering_discovery != history.end());
    Check(building_discovery != history.end());
    Check(offering_discovery < building_discovery);
    const std::array<duel::MaterialIndex, 1> used{offering};
    Check(rules::PantheonActivationCost(
              data, 0, Material(duel::MaterialKind::kDivinity, 7), used) ==
          8 - discounts[token_id - 1]);
  }
}

void EveryOfferingSubsetIsPaidAndConsumedExactly() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  for (int mask = 0; mask < 8; ++mask) {
    duel::GlobalTracks tracks;
    tracks.age = 2;
    tracks.game_start_player = 0;
    tracks.age_start_player = 0;
    testing::DuelFixtureBuilder builder(game);
    builder.SetCurrent({duel::NodeKind::kPlayerTurn, 0})
        .SetTracks(tracks)
        .SetCoins(0, 20)
        .SetCoins(1, 10)
        .SetTerminal(
            {duel::TerminalReason::kNone, open_spiel::kInvalidPlayer})
        .SetPlacement({duel::MaterialKind::kBuilding, 1},
                      {duel::Zone::kDraftPool, 2505, -1,
                       duel::kKnownToBoth, FaceUp()})
        .SetPlacement({duel::MaterialKind::kDivinity, 7},
                      {duel::Zone::kPantheon, 1, -1,
                       duel::kKnownToBoth, FaceUp()});
    for (int id = 1; id <= 3; ++id) {
      builder.SetPlacement(
          {duel::MaterialKind::kOffering, static_cast<std::int16_t>(id)},
          {duel::Zone::kPlayerArea, static_cast<std::int16_t>(id), 0,
           duel::kKnownToBoth, FaceUp()});
    }
    auto state = builder.Build();
    generated::CanonicalAction canonical{
        generated::ActionKind::kActivateDivinity,
        {{7, generated::kUnusedArgument, generated::kUnusedArgument,
          generated::kUnusedArgument}},
        1};
    int discount = 0;
    for (int id = 1; id <= 3; ++id) {
      if ((mask & (1 << (id - 1))) == 0) continue;
      canonical.arguments[canonical.argument_count++] = id;
      discount += generated::kOfferingTokens[id - 1].discount;
    }
    const auto action = generated::EncodeAction(canonical);
    Check(action.has_value());
    const auto legal = state->LegalActions();
    Check(std::binary_search(legal.begin(), legal.end(), *action));
    state->ApplyAction(*action);
    const auto& data = testing::DuelFixtureBuilder::Data(*state);
    Check(data.players[0].coins == 20 - std::max(0, 8 - discount));
    for (int id = 1; id <= 3; ++id) {
      const auto& offering =
          data.materials[Material(duel::MaterialKind::kOffering, id)];
      if ((mask & (1 << (id - 1))) != 0) {
        Check(offering ==
              duel::MaterialPlacement{duel::Zone::kDiscard,
                                      static_cast<std::int16_t>(id), -1,
                                      duel::kKnownToBoth, FaceUp()});
      } else {
        Check(offering ==
              duel::MaterialPlacement{duel::Zone::kPlayerArea,
                                      static_cast<std::int16_t>(id), 0,
                                      duel::kKnownToBoth, FaceUp()});
      }
    }
    CheckRoundTrip(game, *state);
  }
}

void NonOwnedOfferingIsRejectedAtomically() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  duel::GlobalTracks tracks;
  tracks.age = 2;
  tracks.game_start_player = 0;
  tracks.age_start_player = 0;
  testing::DuelFixtureBuilder builder(game);
  builder.SetCurrent({duel::NodeKind::kPlayerTurn, 0})
      .SetTracks(tracks)
      .SetCoins(0, 10)
      .SetCoins(1, 10)
      .SetTerminal(
          {duel::TerminalReason::kNone, open_spiel::kInvalidPlayer})
      .SetPlacement({duel::MaterialKind::kBuilding, 1},
                    {duel::Zone::kDraftPool, 2505, -1, duel::kKnownToBoth,
                     FaceUp()})
      .SetPlacement({duel::MaterialKind::kDivinity, 6},
                    {duel::Zone::kPantheon, 6, -1, duel::kKnownToBoth,
                     FaceUp()})
      .SetPlacement({duel::MaterialKind::kOffering, 1},
                    {duel::Zone::kPlayerArea, 1, 1, duel::kKnownToBoth,
                     FaceUp()});
  auto state = builder.BuildWithChanceLedger();
  const auto invalid =
      Action(generated::ActionKind::kActivateDivinity, {6, 1});
  const auto legal = state->LegalActions();
  Check(!std::binary_search(legal.begin(), legal.end(), invalid));
  CheckRejectedAtomically(*state, invalid);
}

void InvalidPantheonActionsAreRejectedAtomically() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  duel::GlobalTracks tracks;
  tracks.age = 2;
  tracks.game_start_player = 0;
  tracks.age_start_player = 0;
  const auto activate = Action(generated::ActionKind::kActivateDivinity, {7});

  testing::DuelFixtureBuilder hidden_builder(game);
  hidden_builder.SetCurrent({duel::NodeKind::kPlayerTurn, 0})
      .SetTracks(tracks)
      .SetCoins(0, 20)
      .SetTerminal(
          {duel::TerminalReason::kNone, open_spiel::kInvalidPlayer})
      .SetPlacement({duel::MaterialKind::kBuilding, 1},
                    {duel::Zone::kDraftPool, 2505, -1, duel::kKnownToBoth,
                     FaceUp()})
      .SetPlacement({duel::MaterialKind::kDivinity, 7},
                    {duel::Zone::kPantheon, 1, -1,
                     duel::KnownToPlayer(0), 0});
  auto hidden = hidden_builder.BuildWithChanceLedger();
  const auto hidden_legal = hidden->LegalActions();
  Check(!std::binary_search(hidden_legal.begin(), hidden_legal.end(),
                            activate));
  CheckRejectedAtomically(*hidden, activate);
  CheckRejectedAtomically(
      *hidden,
      Action(generated::ActionKind::kChooseAndPlaceDivinity, {1, 2}));

  testing::DuelFixtureBuilder poor_builder(game);
  poor_builder.SetCurrent({duel::NodeKind::kPlayerTurn, 0})
      .SetTracks(tracks)
      .SetCoins(0, 7)
      .SetTerminal(
          {duel::TerminalReason::kNone, open_spiel::kInvalidPlayer})
      .SetPlacement({duel::MaterialKind::kBuilding, 1},
                    {duel::Zone::kDraftPool, 2505, -1, duel::kKnownToBoth,
                     FaceUp()})
      .SetPlacement({duel::MaterialKind::kDivinity, 7},
                    {duel::Zone::kPantheon, 1, -1, duel::kKnownToBoth,
                     FaceUp()});
  auto poor = poor_builder.BuildWithChanceLedger();
  const auto poor_legal = poor->LegalActions();
  Check(!std::binary_search(poor_legal.begin(), poor_legal.end(), activate));
  CheckRejectedAtomically(*poor, activate);

  tracks.age = 1;
  testing::DuelFixtureBuilder choosing_builder(game);
  choosing_builder
      .SetCurrent(
          {duel::NodeKind::kChooseAndPlaceDivinity, 0,
           duel::MaterialNodeSource(
               Material(duel::MaterialKind::kMythology, 1))})
      .SetPendingTurn({0, false})
      .SetTracks(tracks)
      .SetTerminal(
          {duel::TerminalReason::kNone, open_spiel::kInvalidPlayer})
      .SetPlacement({duel::MaterialKind::kDivinity, 1},
                    {duel::Zone::kSelection, 1701, -1,
                     duel::KnownToPlayer(0), 0})
      .SetPlacement({duel::MaterialKind::kMythology, 1},
                    {duel::Zone::kPlayerArea, 1, 0, duel::kKnownToBoth,
                     FaceUp()})
      .SetPlacement({duel::MaterialKind::kDivinity, 7},
                    {duel::Zone::kPantheon, 1, -1, duel::kKnownToBoth,
                     FaceUp()});
  auto choosing = choosing_builder.BuildWithChanceLedger();
  CheckRejectedAtomically(
      *choosing,
      Action(generated::ActionKind::kChooseAndPlaceDivinity, {2, 2}));
  CheckRejectedAtomically(
      *choosing,
      Action(generated::ActionKind::kChooseAndPlaceDivinity, {1, 1}));
  CheckRejectedAtomically(*choosing, activate);

  const generated::CanonicalAction duplicate{
      generated::ActionKind::kActivateDivinity,
      {{7, 1, 1, generated::kUnusedArgument}}, 3};
  const generated::CanonicalAction descending{
      generated::ActionKind::kActivateDivinity,
      {{7, 2, 1, generated::kUnusedArgument}}, 3};
  Check(!generated::EncodeAction(duplicate).has_value());
  Check(!generated::EncodeAction(descending).has_value());
}

void MixedMythologySelectionIsRejectedAtStateBoundary() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  duel::GlobalTracks tracks;
  tracks.age = 1;
  tracks.game_start_player = 0;
  tracks.age_start_player = 0;
  testing::DuelFixtureBuilder builder(game);
  builder
      .SetCurrent(
          {duel::NodeKind::kChooseAndPlaceDivinity, 0,
           duel::MaterialNodeSource(
               Material(duel::MaterialKind::kMythology, 1))})
      .SetPendingTurn({0, false})
      .SetTracks(tracks)
      .SetTerminal(
          {duel::TerminalReason::kNone, open_spiel::kInvalidPlayer})
      .SetPlacement({duel::MaterialKind::kDivinity, 1},
                    {duel::Zone::kSelection, 1702, -1,
                     duel::KnownToPlayer(0), 0})
      .SetPlacement({duel::MaterialKind::kDivinity, 4},
                    {duel::Zone::kSelection, 1701, -1,
                     duel::KnownToPlayer(0), 0})
      .SetPlacement({duel::MaterialKind::kMythology, 1},
                    {duel::Zone::kPlayerArea, 1, 0, duel::kKnownToBoth,
                     FaceUp()});
  open_spiel::SetErrorHandler(ThrowSpielError);
  bool rejected = false;
  try {
    static_cast<void>(builder.Build());
  } catch (const ExpectedSpielError&) {
    rejected = true;
  }
  open_spiel::SetErrorHandler(AbortSpielError);
  Check(rejected);
}

void AstarteCoinsWithoutOwnedAstarteAreRejectedAtStateBoundary() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  testing::DuelFixtureBuilder builder(game);
  builder.SetAstarteCoins(0, 1);
  open_spiel::SetErrorHandler(ThrowSpielError);
  bool rejected = false;
  try {
    static_cast<void>(builder.Build());
  } catch (const ExpectedSpielError&) {
    rejected = true;
  }
  open_spiel::SetErrorHandler(AbortSpielError);
  Check(rejected);
}

int main() {
  PantheonCostUsesSpaceDirectionAndOfferingSubset();
  PaidTanitActivationConsumesAFullTurn();
  AstarteCoinsPayAfterTreasuryAndScoreIndividually();
  AstarteCoinsIgnoreOpponentCoinLoss();
  AstarteCoinsDecideCivilianTerminal();
  MythologyTokenResolvesPrivatelyBeforeDraftReveal();
  EveryMythologyTypeSupportsOneAndTwoPrivateCandidates();
  PrivateMythologyChoiceHidesBothDestinationsUntilReveal();
  MultipleMythologyTokensResolveByIdBeforeAnyReveal();
  AstarteActivationCreatesProtectedCoins();
  AgeTwoRevealsPantheonAndPlacesGateBeforeStartPlayerChoice();
  AgeTwoPublicEnkiChancePrecedesStartPlayerChoice();
  AgeThreeKeepsUnactivatedPantheonAvailable();
  EveryMythologyTokenMakesItsGrandTempleFreeWithoutConsumption();
  EveryOfferingTokenIsTakenBeforeRevealWithItsExactDiscount();
  EveryOfferingSubsetIsPaidAndConsumedExactly();
  NonOwnedOfferingIsRejectedAtomically();
  InvalidPantheonActionsAreRejectedAtomically();
  MixedMythologySelectionIsRejectedAtStateBoundary();
  AstarteCoinsWithoutOwnedAstarteAreRejectedAtStateBoundary();
  return 0;
}
