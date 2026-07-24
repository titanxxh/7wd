#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <memory>
#include <set>
#include <source_location>
#include <string>
#include <vector>

#include "cpp/game/seven_wonders_duel.h"
#include "cpp/testing/duel_fixture_builder.h"
#include "open_spiel/spiel.h"
#include "open_spiel/spiel_utils.h"

namespace duel = open_spiel::seven_wonders_duel;
namespace generated = open_spiel::seven_wonders_duel::generated;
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

bool HasFlag(const duel::MaterialPlacement& placement,
             duel::MaterialFlag flag) {
  return (placement.flags & static_cast<duel::MaterialFlags>(flag)) != 0;
}

const duel::MaterialPlacement& Placement(const duel::DuelState& state,
                                         duel::MaterialKind kind, int id) {
  const auto index =
      duel::ToMaterialIndex({kind, static_cast<std::int16_t>(id)});
  Check(index.has_value());
  return testing::DuelFixtureBuilder::Data(state).materials[*index];
}

duel::MaterialIndex Material(duel::MaterialKind kind, int id) {
  const auto index =
      duel::ToMaterialIndex({kind, static_cast<std::int16_t>(id)});
  Check(index.has_value());
  return *index;
}

void AppendDiscovery(testing::DuelFixtureBuilder& builder,
                     duel::MaterialIndex material,
                     const duel::MaterialPlacement& placement) {
  for (open_spiel::Player player = 0; player < 2; ++player) {
    builder.AppendVisibleEvent(
        player, {duel::VisibleEventKind::kMaterialDiscovered,
                 open_spiel::kChancePlayerId, open_spiel::kInvalidAction,
                 material, placement.zone, placement.position, placement.owner,
                 static_cast<duel::MaterialFlags>(placement.flags &
                                                  duel::kPublicMaterialFlags)});
  }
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

bool Contains(const std::vector<open_spiel::Action>& actions,
              open_spiel::Action action) {
  return std::find(actions.begin(), actions.end(), action) != actions.end();
}

std::int16_t DraftPosition(int age, int row, int column) {
  const auto position =
      static_cast<std::int16_t>(age * 1000 + row * 100 + column);
  Check(duel::DecodeDraftPosition(position).has_value());
  return position;
}

duel::MaterialPlacement Draft(int age, int row, int column, bool face_up) {
  return {duel::Zone::kDraftPool, DraftPosition(age, row, column), -1,
          face_up ? duel::kKnownToBoth : duel::kKnownToNone,
          face_up ? Flags({duel::MaterialFlag::kFaceUp})
                  : duel::MaterialFlags{0}};
}

duel::MaterialPlacement Owned(int position, open_spiel::Player player,
                              bool constructed = true) {
  return {duel::Zone::kPlayerArea, static_cast<std::int16_t>(position),
          static_cast<std::int8_t>(player), duel::kKnownToBoth,
          constructed ? Flags({duel::MaterialFlag::kFaceUp,
                               duel::MaterialFlag::kConstructed})
                      : Flags({duel::MaterialFlag::kFaceUp})};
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

void PlaceOwnedBuilding(testing::DuelFixtureBuilder& builder, int id,
                        open_spiel::Player player, int position) {
  builder.SetPlacement(
      {duel::MaterialKind::kBuilding, static_cast<std::int16_t>(id)},
      Owned(position, player));
}

void PlaceOwnedWonder(testing::DuelFixtureBuilder& builder, int id,
                      open_spiel::Player player, int position,
                      bool constructed) {
  builder.SetPlacement(
      {duel::MaterialKind::kWonder, static_cast<std::int16_t>(id)},
      Owned(position, player, constructed));
}

std::uint64_t Next(std::uint64_t& value) {
  value += 0x9e3779b97f4a7c15ULL;
  std::uint64_t result = value;
  result = (result ^ (result >> 30)) * 0xbf58476d1ce4e5b9ULL;
  result = (result ^ (result >> 27)) * 0x94d049bb133111ebULL;
  return result ^ (result >> 31);
}

std::unique_ptr<duel::DuelState>
CompleteFixedSetup(const std::shared_ptr<const open_spiel::Game>& game) {
  auto state =
      testing::DuelFixtureBuilder::NewInitialStateWithChanceLedger(game);
  std::uint64_t seed = 0x7d14b3a2c91e506fULL;
  int chance_actions = 0;
  while (state->CurrentPlayer() == open_spiel::kChancePlayerId) {
    const auto outcomes = state->ChanceOutcomes();
    Check(!outcomes.empty());
    const std::size_t slot = Next(seed) % outcomes.size();
    state->ApplyAction(outcomes[slot].first);
    ++chance_actions;
  }
  Check(chance_actions == 274);
  return state;
}

void CheckRoundTrip(const std::shared_ptr<const open_spiel::Game>& game,
                    const duel::DuelState& state) {
  const std::string serialized = state.Serialize();
  auto clone = state.Clone();
  auto restored = game->DeserializeState(serialized);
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
  if (state.IsTerminal()) {
    Check(actions.empty());
    return;
  }
  Check(!actions.empty());
  Check(std::is_sorted(actions.begin(), actions.end()));
  Check(std::adjacent_find(actions.begin(), actions.end()) == actions.end());
  for (open_spiel::Action action : actions) {
    auto child = state.Clone();
    const int move_number = child->MoveNumber();
    child->ApplyAction(action);
    Check(child->MoveNumber() == move_number + 1);
  }
}

void CheckRejectedAtomically(duel::DuelState& state,
                             const std::vector<open_spiel::Action>& actions) {
  open_spiel::SetErrorHandler([](const std::string&) { throw 1; });
  for (open_spiel::Action action : actions) {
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
    bool threw = false;
    try {
      state.ApplyAction(action);
    } catch (int) {
      threw = true;
    }
    Check(threw);
    Check(state.Serialize() == serialized);
    Check(state.FullHistory() == history);
    Check(state.LegalActions() == legal);
    Check(state.MoveNumber() == move_number);
    if (ledger_enabled)
      Check(state.ChanceInvocationsSince(0) == ledger);
    for (open_spiel::Player player = 0; player < 2; ++player) {
      Check(state.ObservationString(player) == observations[player]);
      Check(state.InformationStateString(player) == information_states[player]);
    }
  }
  open_spiel::SetErrorHandler([](const std::string&) { std::abort(); });
}

bool HasObservedAction(const duel::DuelState& state, open_spiel::Player viewer,
                       open_spiel::Player actor, open_spiel::Action action) {
  const auto& events =
      testing::DuelFixtureBuilder::Data(state).visible_history[viewer];
  return std::find(events.begin(), events.end(),
                   duel::VisibleEvent{duel::VisibleEventKind::kObservedAction,
                                      actor, action, duel::kNoMaterialIndex}) !=
         events.end();
}

std::size_t MaterialDiscoveryCount(const duel::DuelState& state,
                                   open_spiel::Player viewer,
                                   duel::MaterialIndex material) {
  const auto& events =
      testing::DuelFixtureBuilder::Data(state).visible_history[viewer];
  return std::count_if(events.begin(), events.end(), [&](const auto& event) {
    return event.kind == duel::VisibleEventKind::kMaterialDiscovered &&
           event.material == material;
  });
}

void FixedSetupSelectsEightWondersAndStartsAgeOne() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto state = CompleteFixedSetup(game);
  int public_wonders = 0;
  int hidden_wonders = 0;
  for (int id = 1; id <= 16; ++id) {
    const auto& placement = Placement(*state, duel::MaterialKind::kWonder, id);
    if (placement.zone != duel::Zone::kSelection)
      continue;
    if (placement.known_to == duel::kKnownToBoth) {
      Check(HasFlag(placement, duel::MaterialFlag::kFaceUp));
      ++public_wonders;
    } else {
      Check(placement.known_to == duel::kKnownToNone);
      ++hidden_wonders;
    }
  }
  Check(public_wonders == 4);
  Check(hidden_wonders == 4);
  CheckRoundTrip(game, *state);
  CheckRejectedAtomically(
      *state, {duel::kNumDistinctActions,
               Action(generated::ActionKind::kDiscardBuilding, {1})});
  const std::array<open_spiel::Player, 6> actors{{0, 1, 1, 1, 0, 0}};
  for (std::size_t index = 0; index < actors.size(); ++index) {
    Check(state->CurrentPlayer() == actors[index]);
    const auto legal = state->LegalActions();
    CheckLegalActionsExecutable(*state);
    Check(!legal.empty());
    for (open_spiel::Action action : legal) {
      const auto* decoded = generated::DecodeAction(action);
      Check(decoded != nullptr);
      Check(decoded->kind == generated::ActionKind::kSelectWonder);
    }
    const auto* selected = generated::DecodeAction(legal.front());
    Check(selected != nullptr);
    const int selected_id = selected->arguments[0];
    int automatic_id = 0;
    std::array<std::size_t, 2> automatic_discoveries{};
    if (index == 2 || index == 5) {
      Check(legal.size() == 2);
      const auto* automatic = generated::DecodeAction(legal.back());
      Check(automatic != nullptr);
      automatic_id = automatic->arguments[0];
      for (open_spiel::Player viewer = 0; viewer < 2; ++viewer) {
        automatic_discoveries[viewer] = MaterialDiscoveryCount(
            *state, viewer,
            Material(duel::MaterialKind::kWonder, automatic_id));
      }
    }
    const open_spiel::Action selected_action = legal.front();
    state->ApplyAction(selected_action);
    Check(Placement(*state, duel::MaterialKind::kWonder, selected_id).owner ==
          actors[index]);
    for (open_spiel::Player viewer = 0; viewer < 2; ++viewer) {
      Check(HasObservedAction(*state, viewer, actors[index], selected_action));
    }
    if (automatic_id != 0) {
      const open_spiel::Player automatic_owner = index == 2 ? 0 : 1;
      Check(
          Placement(*state, duel::MaterialKind::kWonder, automatic_id).owner ==
          automatic_owner);
      for (open_spiel::Player viewer = 0; viewer < 2; ++viewer) {
        Check(MaterialDiscoveryCount(
                  *state, viewer,
                  Material(duel::MaterialKind::kWonder, automatic_id)) ==
              automatic_discoveries[viewer] + 1);
      }
    }
    if (index == 2) {
      int visible_second_round = 0;
      for (int id = 1; id <= 16; ++id) {
        const auto& placement =
            Placement(*state, duel::MaterialKind::kWonder, id);
        if (placement.zone == duel::Zone::kSelection) {
          Check(placement.known_to == duel::kKnownToBoth);
          Check(HasFlag(placement, duel::MaterialFlag::kFaceUp));
          ++visible_second_round;
        }
      }
      Check(visible_second_round == 4);
    }
  }

  std::array<int, 2> owned{};
  std::array<std::set<int>, 2> positions;
  for (int id = 1; id <= 16; ++id) {
    const auto& placement = Placement(*state, duel::MaterialKind::kWonder, id);
    if (placement.zone == duel::Zone::kPlayerArea) {
      Check(placement.owner == 0 || placement.owner == 1);
      Check(!HasFlag(placement, duel::MaterialFlag::kConstructed));
      ++owned[placement.owner];
      positions[placement.owner].insert(placement.position);
    }
  }
  Check(owned == std::array<int, 2>({4, 4}));
  Check(positions[0] == std::set<int>({1, 2, 3, 4}));
  Check(positions[1] == std::set<int>({1, 2, 3, 4}));
  const auto& data = testing::DuelFixtureBuilder::Data(*state);
  Check(data.current.kind == duel::NodeKind::kPlayerTurn);
  Check(data.current.actor == 0);
  Check(data.tracks.age == 1);
  Check(state->MoveNumber() == 280);
  const auto first_actions = state->LegalActions();
  Check(!first_actions.empty());
  CheckRoundTrip(game, *state);
  CheckLegalActionsExecutable(*state);
  auto child = state->Clone();
  child->ApplyAction(first_actions.front());
  Check(child->MoveNumber() == state->MoveNumber() + 1);
}

void DraftBlockingRevealAndAgeTransitionsAreExact() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = TurnBuilder(game, 0, 1);
  builder
      .SetPlacement({duel::MaterialKind::kBuilding, 1}, Draft(1, 2, 6, false))
      .SetPlacement({duel::MaterialKind::kBuilding, 2}, Draft(1, 3, 5, true))
      .SetPlacement({duel::MaterialKind::kBuilding, 3}, Draft(1, 3, 7, true));
  auto state = builder.Build();
  Check(!Contains(state->LegalActions(),
                  Action(generated::ActionKind::kDiscardBuilding, {1})));
  state->ApplyAction(Action(generated::ActionKind::kDiscardBuilding, {2}));
  Check(!Contains(state->LegalActions(),
                  Action(generated::ActionKind::kDiscardBuilding, {1})));
  Check(Placement(*state, duel::MaterialKind::kBuilding, 1).known_to ==
        duel::kKnownToNone);
  state->ApplyAction(Action(generated::ActionKind::kDiscardBuilding, {3}));
  Check(Contains(state->LegalActions(),
                 Action(generated::ActionKind::kDiscardBuilding, {1})));
  const auto& revealed = Placement(*state, duel::MaterialKind::kBuilding, 1);
  Check(revealed.known_to == duel::kKnownToBoth);
  Check(HasFlag(revealed, duel::MaterialFlag::kFaceUp));

  for (int age : {1, 2}) {
    for (open_spiel::Player game_start : {0, 1}) {
      for (int conflict : {-1, 0, 1}) {
        const open_spiel::Player actor = (age + game_start) % 2;
        const open_spiel::Player decider = conflict == 0  ? actor
                                           : conflict > 0 ? 1 - game_start
                                                          : game_start;
        const open_spiel::Player selected =
            (age + game_start + conflict + 1) % 2;
        auto transition = TurnBuilder(game, actor, age, conflict, game_start);
        const int current_id = age == 1 ? 1 : 24;
        const int next_id = age == 1 ? 24 : 47;
        const int current_column = age == 1 ? 1 : 5;
        const int next_row = age == 1 ? 5 : 7;
        const int next_column = age == 1 ? 5 : 6;
        transition
            .SetPlacement({duel::MaterialKind::kBuilding,
                           static_cast<std::int16_t>(current_id)},
                          Draft(age, 5, current_column, true))
            .SetPlacement({duel::MaterialKind::kBuilding,
                           static_cast<std::int16_t>(next_id)},
                          Draft(age + 1, next_row, next_column, false));
        auto age_state = transition.Build();
        age_state->ApplyAction(Action(generated::ActionKind::kDiscardBuilding,
                                      {static_cast<std::int16_t>(current_id)}));
        const auto& deciding = testing::DuelFixtureBuilder::Data(*age_state);
        Check(deciding.current.kind == duel::NodeKind::kSelectStartPlayer);
        Check(deciding.current.actor == decider);
        Check(deciding.tracks.age == age + 1);
        const auto& next =
            Placement(*age_state, duel::MaterialKind::kBuilding, next_id);
        Check(next.known_to == duel::kKnownToBoth);
        Check(HasFlag(next, duel::MaterialFlag::kFaceUp));
        const std::vector<open_spiel::Action> expected{
            Action(generated::ActionKind::kSelectStartPlayer, {0}),
            Action(generated::ActionKind::kSelectStartPlayer, {1}),
        };
        Check(age_state->LegalActions() == expected);
        CheckRoundTrip(game, *age_state);
        CheckLegalActionsExecutable(*age_state);
        CheckRejectedAtomically(*age_state,
                                {duel::kNumDistinctActions,
                                 Action(generated::ActionKind::kDiscardBuilding,
                                        {static_cast<std::int16_t>(next_id)})});
        const auto select_start =
            Action(generated::ActionKind::kSelectStartPlayer,
                   {static_cast<std::int16_t>(selected)});
        age_state->ApplyAction(select_start);
        const auto& started = testing::DuelFixtureBuilder::Data(*age_state);
        Check(started.current.kind == duel::NodeKind::kPlayerTurn);
        Check(started.current.actor == selected);
        Check(started.tracks.age_start_player == selected);
        for (open_spiel::Player viewer = 0; viewer < 2; ++viewer) {
          Check(HasObservedAction(*age_state, viewer, decider, select_start));
        }
      }
    }
  }

  auto full_builder = TurnBuilder(game, 0, 1);
  full_builder
      .SetPlacement({duel::MaterialKind::kBuilding, 1}, Draft(1, 5, 1, true))
      .SetPlacement({duel::MaterialKind::kBuilding, 24}, Draft(2, 5, 5, false))
      .SetPlacement({duel::MaterialKind::kBuilding, 47}, Draft(3, 7, 6, false));
  auto full = full_builder.Build();
  CheckLegalActionsExecutable(*full);
  full->ApplyAction(Action(generated::ActionKind::kDiscardBuilding, {1}));
  Check(testing::DuelFixtureBuilder::Data(*full).current.kind ==
        duel::NodeKind::kSelectStartPlayer);
  full->ApplyAction(Action(generated::ActionKind::kSelectStartPlayer, {1}));
  CheckLegalActionsExecutable(*full);
  full->ApplyAction(Action(generated::ActionKind::kDiscardBuilding, {24}));
  Check(testing::DuelFixtureBuilder::Data(*full).current.kind ==
        duel::NodeKind::kSelectStartPlayer);
  full->ApplyAction(Action(generated::ActionKind::kSelectStartPlayer, {1}));
  CheckLegalActionsExecutable(*full);
  full->ApplyAction(Action(generated::ActionKind::kDiscardBuilding, {47}));
  Check(full->IsTerminal());
  Check(testing::DuelFixtureBuilder::Data(*full).tracks.age == 3);
  Check(testing::DuelFixtureBuilder::Data(*full).terminal ==
        duel::TerminalResult{duel::TerminalReason::kDraw,
                             open_spiel::kInvalidPlayer});
}

void PublicDraftLayoutRemainsInPerfectRecallAfterCardsLeave() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  const duel::MaterialPlacement left_nine = Draft(1, 5, 1, true);
  const duel::MaterialPlacement left_ten = Draft(1, 5, 3, true);
  const duel::MaterialPlacement right_nine = Draft(1, 5, 3, true);
  const duel::MaterialPlacement right_ten = Draft(1, 5, 1, true);
  auto left_builder = TurnBuilder(game, 0, 1);
  left_builder.SetPlacement({duel::MaterialKind::kBuilding, 9}, left_nine)
      .SetPlacement({duel::MaterialKind::kBuilding, 10}, left_ten);
  AppendDiscovery(left_builder, Material(duel::MaterialKind::kBuilding, 9),
                  left_nine);
  AppendDiscovery(left_builder, Material(duel::MaterialKind::kBuilding, 10),
                  left_ten);
  auto right_builder = TurnBuilder(game, 0, 1);
  right_builder.SetPlacement({duel::MaterialKind::kBuilding, 9}, right_nine)
      .SetPlacement({duel::MaterialKind::kBuilding, 10}, right_ten);
  AppendDiscovery(right_builder, Material(duel::MaterialKind::kBuilding, 9),
                  right_nine);
  AppendDiscovery(right_builder, Material(duel::MaterialKind::kBuilding, 10),
                  right_ten);
  auto left = left_builder.Build();
  auto right = right_builder.Build();

  for (open_spiel::Player player = 0; player < 2; ++player) {
    Check(left->ObservationString(player) != right->ObservationString(player));
    Check(left->ObservationTensor(player) != right->ObservationTensor(player));
    Check(left->InformationStateString(player) !=
          right->InformationStateString(player));
    Check(left->InformationStateTensor(player) !=
          right->InformationStateTensor(player));
  }

  for (std::int16_t building_id : {9, 10}) {
    const open_spiel::Action discard =
        Action(generated::ActionKind::kDiscardBuilding, {building_id});
    Check(Contains(left->LegalActions(), discard));
    Check(Contains(right->LegalActions(), discard));
    left->ApplyAction(discard);
    right->ApplyAction(discard);
  }

  for (open_spiel::Player player = 0; player < 2; ++player) {
    Check(left->ObservationString(player) == right->ObservationString(player));
    Check(left->ObservationTensor(player) == right->ObservationTensor(player));
    Check(left->InformationStateString(player) !=
          right->InformationStateString(player));
    Check(left->InformationStateTensor(player) !=
          right->InformationStateTensor(player));
  }
}

void ThreeMainActionsHaveCanonicalStateChanges() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  std::vector<open_spiel::Action> expected{
      Action(generated::ActionKind::kConstructBuilding, {1}),
      Action(generated::ActionKind::kConstructBuilding, {3}),
      Action(generated::ActionKind::kDiscardBuilding, {1}),
      Action(generated::ActionKind::kDiscardBuilding, {3}),
      Action(generated::ActionKind::kConstructWonder, {1, 1}),
      Action(generated::ActionKind::kConstructWonder, {3, 1}),
  };
  std::sort(expected.begin(), expected.end());
  const std::array<generated::ActionKind, 3> kinds{{
      generated::ActionKind::kConstructBuilding,
      generated::ActionKind::kDiscardBuilding,
      generated::ActionKind::kConstructWonder,
  }};
  for (generated::ActionKind kind : kinds) {
    auto builder = TurnBuilder(game, 0, 1);
    builder
        .SetPlacement({duel::MaterialKind::kBuilding, 1}, Draft(1, 5, 1, true))
        .SetPlacement({duel::MaterialKind::kBuilding, 3}, Draft(1, 5, 3, true));
    PlaceOwnedWonder(builder, 1, 0, 1, false);
    auto state = builder.Build();
    const auto legal = state->LegalActions();
    Check(legal == expected);
    CheckRoundTrip(game, *state);
    CheckLegalActionsExecutable(*state);
    const open_spiel::Action action =
        kind == generated::ActionKind::kConstructWonder ? Action(kind, {1, 1})
                                                        : Action(kind, {1});
    state->ApplyAction(action);
    const auto& building = Placement(*state, duel::MaterialKind::kBuilding, 1);
    if (kind == generated::ActionKind::kConstructBuilding) {
      Check(building.zone == duel::Zone::kPlayerArea);
      Check(building.owner == 0);
      Check(HasFlag(building, duel::MaterialFlag::kConstructed));
      Check(testing::DuelFixtureBuilder::Data(*state).players[0].coins == 100);
    } else if (kind == generated::ActionKind::kDiscardBuilding) {
      Check(building.zone == duel::Zone::kDiscard);
      Check(building.owner == -1);
      Check(testing::DuelFixtureBuilder::Data(*state).players[0].coins == 102);
    } else {
      Check(building.zone == duel::Zone::kWonderFoundation);
      Check(building.owner == 0);
      const auto& wonder = Placement(*state, duel::MaterialKind::kWonder, 1);
      Check(wonder.zone == duel::Zone::kPlayerArea);
      Check(HasFlag(wonder, duel::MaterialFlag::kConstructed));
      Check(testing::DuelFixtureBuilder::Data(*state).players[0].coins == 92);
    }
    const auto& data = testing::DuelFixtureBuilder::Data(*state);
    Check(data.current.kind == duel::NodeKind::kPlayerTurn);
    Check(data.current.actor == 1);
    for (open_spiel::Player viewer = 0; viewer < 2; ++viewer) {
      Check(HasObservedAction(*state, viewer, 0, action));
    }
  }

  auto wide_coins_builder = TurnBuilder(game, 0, 1);
  wide_coins_builder.SetCoins(0, std::numeric_limits<std::int16_t>::max())
      .SetPlacement({duel::MaterialKind::kBuilding, 1}, Draft(1, 5, 1, true));
  auto wide_coins = wide_coins_builder.Build();
  wide_coins->ApplyAction(Action(generated::ActionKind::kDiscardBuilding, {1}));
  Check(testing::DuelFixtureBuilder::Data(*wide_coins).players[0].coins ==
        static_cast<std::int32_t>(std::numeric_limits<std::int16_t>::max()) +
            2);

  auto seventh_builder = TurnBuilder(game, 0, 1);
  seventh_builder
      .SetPlacement({duel::MaterialKind::kBuilding, 1}, Draft(1, 5, 1, true))
      .SetPlacement({duel::MaterialKind::kBuilding, 3}, Draft(1, 5, 3, true));
  for (int id = 1; id <= 6; ++id) {
    PlaceOwnedWonder(seventh_builder, id, (id - 1) % 2, (id + 1) / 2, true);
  }
  PlaceOwnedWonder(seventh_builder, 7, 0, 4, false);
  PlaceOwnedWonder(seventh_builder, 8, 1, 4, false);
  auto seventh = seventh_builder.Build();
  seventh->ApplyAction(Action(generated::ActionKind::kConstructWonder, {1, 7}));
  Check(HasFlag(Placement(*seventh, duel::MaterialKind::kWonder, 7),
                duel::MaterialFlag::kConstructed));
  const auto& removed = Placement(*seventh, duel::MaterialKind::kWonder, 8);
  Check(removed.zone == duel::Zone::kBox);
  Check(removed.owner == -1);

  auto information_left = TurnBuilder(game, 0, 1);
  information_left
      .SetPlacement({duel::MaterialKind::kBuilding, 1}, Draft(1, 5, 1, true))
      .SetPlacement({duel::MaterialKind::kBuilding, 3}, Draft(1, 5, 3, true))
      .SetPlacement({duel::MaterialKind::kWonder, 15},
                    {duel::Zone::kDeck, 1, -1, duel::kKnownToNone, 0})
      .SetPlacement({duel::MaterialKind::kWonder, 16},
                    {duel::Zone::kDeck, 2, -1, duel::kKnownToNone, 0});
  PlaceOwnedWonder(information_left, 1, 0, 1, false);
  auto information_right = TurnBuilder(game, 0, 1);
  information_right
      .SetPlacement({duel::MaterialKind::kBuilding, 1}, Draft(1, 5, 1, true))
      .SetPlacement({duel::MaterialKind::kBuilding, 3}, Draft(1, 5, 3, true))
      .SetPlacement({duel::MaterialKind::kWonder, 15},
                    {duel::Zone::kDeck, 2, -1, duel::kKnownToNone, 0})
      .SetPlacement({duel::MaterialKind::kWonder, 16},
                    {duel::Zone::kDeck, 1, -1, duel::kKnownToNone, 0});
  PlaceOwnedWonder(information_right, 1, 0, 1, false);
  const auto left = information_left.Build();
  const auto right = information_right.Build();
  Check(left->Serialize() != right->Serialize());
  Check(left->InformationStateString(0) == right->InformationStateString(0));
  Check(left->InformationStateTensor(0) == right->InformationStateTensor(0));
  Check(left->LegalActions() == right->LegalActions());
}

void ProgressChoiceAndExtraTurnsRestoreTheRightContinuation() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto progress_builder = TurnBuilder(game, 0, 2);
  PlaceOwnedBuilding(progress_builder, 13, 0, 1);
  progress_builder
      .SetPlacement({duel::MaterialKind::kBuilding, 37}, Draft(2, 5, 5, true))
      .SetPlacement({duel::MaterialKind::kBuilding, 24}, Draft(2, 5, 7, true))
      .SetPlacement({duel::MaterialKind::kProgress, 2},
                    {duel::Zone::kBoard, 1, -1, duel::kKnownToBoth,
                     Flags({duel::MaterialFlag::kFaceUp})});
  auto progress = progress_builder.Build();
  progress->ApplyAction(
      Action(generated::ActionKind::kConstructBuilding, {37}));
  const auto& choosing = testing::DuelFixtureBuilder::Data(*progress);
  Check(choosing.current.kind == duel::NodeKind::kChooseProgressToken);
  Check(choosing.current.actor == 0);
  Check(choosing.pending.empty());
  Check(choosing.pending_turn ==
        std::optional<duel::PendingTurn>(duel::PendingTurn{0, false}));
  Check(progress->LegalActions() ==
        std::vector<open_spiel::Action>(
            {Action(generated::ActionKind::kChooseProgressToken, {2})}));
  CheckRoundTrip(game, *progress);
  CheckLegalActionsExecutable(*progress);
  CheckRejectedAtomically(
      *progress, {duel::kNumDistinctActions,
                  Action(generated::ActionKind::kChooseProgressToken, {3}),
                  Action(generated::ActionKind::kSelectStartPlayer, {0})});
  const auto choose_progress =
      Action(generated::ActionKind::kChooseProgressToken, {2});
  std::array<std::size_t, 2> progress_discoveries{};
  for (open_spiel::Player viewer = 0; viewer < 2; ++viewer) {
    progress_discoveries[viewer] = MaterialDiscoveryCount(
        *progress, viewer, Material(duel::MaterialKind::kProgress, 2));
  }
  progress->ApplyAction(choose_progress);
  Check(progress->CurrentPlayer() == 1);
  const auto& continued = testing::DuelFixtureBuilder::Data(*progress);
  Check(continued.current.kind == duel::NodeKind::kPlayerTurn);
  Check(continued.current.actor == 1);
  Check(continued.pending.empty());
  Check(!continued.pending_turn.has_value());
  const auto& progress_token =
      Placement(*progress, duel::MaterialKind::kProgress, 2);
  Check(progress_token.zone == duel::Zone::kPlayerArea);
  Check(progress_token.owner == 0);
  Check(progress_token.known_to == duel::kKnownToBoth);
  Check(HasFlag(progress_token, duel::MaterialFlag::kFaceUp));
  for (open_spiel::Player viewer = 0; viewer < 2; ++viewer) {
    Check(HasObservedAction(*progress, viewer, 0, choose_progress));
    Check(MaterialDiscoveryCount(*progress, viewer,
                                 Material(duel::MaterialKind::kProgress, 2)) ==
          progress_discoveries[viewer] + 1);
  }

  auto win_builder = TurnBuilder(game, 0, 2);
  int position = 1;
  for (int id : {13, 14, 15, 16, 52}) {
    PlaceOwnedBuilding(win_builder, id, 0, position++);
  }
  win_builder
      .SetPlacement({duel::MaterialKind::kBuilding, 37}, Draft(2, 5, 5, true))
      .SetPlacement({duel::MaterialKind::kBuilding, 24}, Draft(2, 5, 7, true))
      .SetPlacement({duel::MaterialKind::kProgress, 4},
                    {duel::Zone::kBoard, 1, -1, duel::kKnownToBoth,
                     Flags({duel::MaterialFlag::kFaceUp})});
  auto win = win_builder.Build();
  win->ApplyAction(Action(generated::ActionKind::kConstructBuilding, {37}));
  CheckLegalActionsExecutable(*win);
  win->ApplyAction(Action(generated::ActionKind::kChooseProgressToken, {4}));
  Check(win->IsTerminal());
  Check(testing::DuelFixtureBuilder::Data(*win).terminal ==
        duel::TerminalResult{duel::TerminalReason::kScientific, 0});

  auto victory_points_builder = TurnBuilder(game, 0, 3);
  victory_points_builder.SetCoins(0, 0).SetCoins(1, 0);
  PlaceOwnedBuilding(victory_points_builder, 13, 0, 1);
  PlaceOwnedBuilding(victory_points_builder, 36, 1, 1);
  victory_points_builder
      .SetPlacement({duel::MaterialKind::kBuilding, 37}, Draft(3, 7, 6, true))
      .SetPlacement({duel::MaterialKind::kProgress, 7},
                    {duel::Zone::kBoard, 1, -1, duel::kKnownToBoth,
                     Flags({duel::MaterialFlag::kFaceUp})});
  auto victory_points = victory_points_builder.Build();
  victory_points->ApplyAction(
      Action(generated::ActionKind::kConstructBuilding, {37}));
  victory_points->ApplyAction(
      Action(generated::ActionKind::kChooseProgressToken, {7}));
  Check(victory_points->IsTerminal());
  Check(testing::DuelFixtureBuilder::Data(*victory_points).terminal ==
        duel::TerminalResult{duel::TerminalReason::kCivilian, 0});

  auto extra_builder = TurnBuilder(game, 0, 1);
  extra_builder
      .SetPlacement({duel::MaterialKind::kBuilding, 1}, Draft(1, 5, 1, true))
      .SetPlacement({duel::MaterialKind::kBuilding, 3}, Draft(1, 5, 3, true));
  PlaceOwnedWonder(extra_builder, 4, 0, 1, false);
  auto extra = extra_builder.Build();
  extra->ApplyAction(Action(generated::ActionKind::kConstructWonder, {1, 4}));
  Check(extra->CurrentPlayer() == 0);
  Check(testing::DuelFixtureBuilder::Data(*extra).current.kind ==
        duel::NodeKind::kPlayerTurn);

  auto expired_builder = TurnBuilder(game, 0, 1);
  expired_builder
      .SetPlacement({duel::MaterialKind::kBuilding, 1}, Draft(1, 5, 1, true))
      .SetPlacement({duel::MaterialKind::kBuilding, 24}, Draft(2, 5, 5, false));
  PlaceOwnedWonder(expired_builder, 4, 0, 1, false);
  auto expired = expired_builder.Build();
  expired->ApplyAction(Action(generated::ActionKind::kConstructWonder, {1, 4}));
  const auto& expired_data = testing::DuelFixtureBuilder::Data(*expired);
  Check(expired_data.current.kind == duel::NodeKind::kSelectStartPlayer);
  Check(expired_data.current.actor == 0);
}

void TerminalKindsAndIllegalActionsAreExactAndAtomic() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  const auto check_terminal =
      [](const duel::DuelState& state, duel::TerminalReason reason,
         open_spiel::Player winner, std::vector<double> returns) {
        Check(state.IsTerminal());
        Check(testing::DuelFixtureBuilder::Data(state).terminal ==
              duel::TerminalResult{reason, winner});
        Check(state.Returns() == returns);
        Check(state.LegalActions().empty());
      };
  const auto finish_age_three = [](testing::DuelFixtureBuilder builder) {
    builder.SetPlacement({duel::MaterialKind::kBuilding, 47},
                         Draft(3, 7, 6, true));
    auto state = builder.Build();
    state->ApplyAction(Action(generated::ActionKind::kDiscardBuilding, {47}));
    return state;
  };

  auto military_builder = TurnBuilder(game, 0, 1, 8);
  military_builder.SetPlacement({duel::MaterialKind::kBuilding, 12},
                                Draft(1, 5, 1, true));
  auto military = military_builder.Build();
  military->ApplyAction(
      Action(generated::ActionKind::kConstructBuilding, {12}));
  check_terminal(*military, duel::TerminalReason::kMilitary, 0, {1, -1});

  auto science_builder = TurnBuilder(game, 0, 3);
  int science_position = 1;
  for (int id : {13, 14, 15, 16, 52}) {
    PlaceOwnedBuilding(science_builder, id, 0, science_position++);
  }
  science_builder.SetPlacement({duel::MaterialKind::kBuilding, 53},
                               Draft(3, 7, 6, true));
  auto science = science_builder.Build();
  science->ApplyAction(Action(generated::ActionKind::kConstructBuilding, {53}));
  check_terminal(*science, duel::TerminalReason::kScientific, 0, {1, -1});

  auto political_builder = TurnBuilder(game, 0, 1);
  political_builder
      .SetPlacement({duel::MaterialKind::kBuilding, 1}, Draft(1, 5, 1, true))
      .SetSenate(0, {1, 1, 1, 1, 1, 1}, 6)
      .SetSenate(1, {0, 0, 0, 0, 0, 0}, 12);
  auto political = political_builder.Build();
  political->ApplyAction(Action(generated::ActionKind::kDiscardBuilding, {1}));
  check_terminal(*political, duel::TerminalReason::kPolitical, 0, {1, -1});

  auto civilian_builder = TurnBuilder(game, 0, 3);
  civilian_builder.SetCoins(0, 0).SetCoins(1, 0);
  PlaceOwnedWonder(civilian_builder, 2, 0, 1, true);
  auto civilian = finish_age_three(civilian_builder);
  check_terminal(*civilian, duel::TerminalReason::kCivilian, 0, {1, -1});

  auto two_coins_builder = TurnBuilder(game, 1, 3);
  two_coins_builder.SetCoins(0, 0).SetCoins(1, 0);
  auto two_coins = finish_age_three(two_coins_builder);
  check_terminal(*two_coins, duel::TerminalReason::kDraw,
                 open_spiel::kInvalidPlayer, {0, 0});

  auto three_coins_builder = TurnBuilder(game, 1, 3);
  three_coins_builder.SetCoins(0, 3).SetCoins(1, 0);
  PlaceOwnedBuilding(three_coins_builder, 14, 1, 1);
  auto three_coins = finish_age_three(three_coins_builder);
  check_terminal(*three_coins, duel::TerminalReason::kDraw,
                 open_spiel::kInvalidPlayer, {0, 0});

  struct MilitaryScoreCase {
    int conflict;
    int opponent_wonder;
    duel::TerminalReason reason;
    open_spiel::Player winner;
  };
  const std::array<MilitaryScoreCase, 3> military_scores{{
      {1, 5, duel::TerminalReason::kDraw, open_spiel::kInvalidPlayer},
      {3, 3, duel::TerminalReason::kCivilian, 0},
      {6, 1, duel::TerminalReason::kCivilian, 0},
  }};
  for (const auto& item : military_scores) {
    auto score_builder = TurnBuilder(game, 0, 3, item.conflict);
    score_builder.SetCoins(0, 0).SetCoins(1, 0);
    PlaceOwnedWonder(score_builder, item.opponent_wonder, 1, 1, true);
    auto score = finish_age_three(score_builder);
    check_terminal(*score, item.reason, item.winner,
                   item.winner == open_spiel::kInvalidPlayer
                       ? std::vector<double>{0, 0}
                       : std::vector<double>{1, -1});
  }

  const std::array<int, 6> chamber_scores{{1, 2, 3, 3, 2, 1}};
  for (int chamber = 0; chamber < 6; ++chamber) {
    auto senate_builder = TurnBuilder(game, 0, 3);
    senate_builder.SetCoins(0, 0).SetCoins(1, 0);
    std::array<std::uint8_t, 6> influence{};
    influence[chamber] = 1;
    senate_builder.SetSenate(0, influence, 11);
    if (chamber_scores[chamber] == 1) {
      PlaceOwnedBuilding(senate_builder, 14, 1, 1);
    } else {
      PlaceOwnedWonder(senate_builder, chamber_scores[chamber] == 2 ? 5 : 2, 1,
                       1, true);
    }
    auto senate = finish_age_three(senate_builder);
    check_terminal(*senate, duel::TerminalReason::kDraw,
                   open_spiel::kInvalidPlayer, {0, 0});
  }

  auto blue_builder = TurnBuilder(game, 0, 3);
  blue_builder.SetCoins(0, 0).SetCoins(1, 0);
  PlaceOwnedBuilding(blue_builder, 21, 0, 1);
  PlaceOwnedWonder(blue_builder, 2, 1, 1, true);
  auto blue = finish_age_three(blue_builder);
  check_terminal(*blue, duel::TerminalReason::kCivilian, 0, {1, -1});

  auto draw_builder = TurnBuilder(game, 0, 3);
  draw_builder.SetCoins(0, 0).SetCoins(1, 0);
  auto draw = finish_age_three(draw_builder);
  check_terminal(*draw, duel::TerminalReason::kDraw, open_spiel::kInvalidPlayer,
                 {0, 0});

  auto simultaneous_builder = TurnBuilder(game, 0, 1);
  simultaneous_builder.SetPlacement({duel::MaterialKind::kBuilding, 1},
                                    Draft(1, 5, 1, true));
  int owned_position = 1;
  for (int id : {13, 14, 15, 16, 52, 53}) {
    PlaceOwnedBuilding(simultaneous_builder, id, 0, owned_position++);
  }
  owned_position = 1;
  for (int id : {34, 35, 36, 37, 54, 55}) {
    PlaceOwnedBuilding(simultaneous_builder, id, 1, owned_position++);
  }
  auto simultaneous = simultaneous_builder.Build();
  simultaneous->ApplyAction(
      Action(generated::ActionKind::kDiscardBuilding, {1}));
  check_terminal(*simultaneous, duel::TerminalReason::kDraw,
                 open_spiel::kInvalidPlayer, {0, 0});

  auto illegal_builder = TurnBuilder(game, 0, 1);
  illegal_builder.SetCoins(0, 0).SetPlacement(
      {duel::MaterialKind::kBuilding, 1}, Draft(1, 5, 1, true));
  PlaceOwnedWonder(illegal_builder, 4, 0, 1, false);
  auto illegal = illegal_builder.BuildWithChanceLedger();
  const std::vector<open_spiel::Action> rejected{
      duel::kNumDistinctActions,
      duel::PaymentAction(generated::Resource::kCoin),
      Action(generated::ActionKind::kConstructBuilding, {2}),
      Action(generated::ActionKind::kDiscardBuilding, {2}),
      Action(generated::ActionKind::kConstructWonder, {1, 5}),
      Action(generated::ActionKind::kConstructWonder, {1, 4}),
      Action(generated::ActionKind::kSelectWonder, {4}),
  };
  CheckRejectedAtomically(*illegal, rejected);
}

int main() {
  FixedSetupSelectsEightWondersAndStartsAgeOne();
  DraftBlockingRevealAndAgeTransitionsAreExact();
  PublicDraftLayoutRemainsInPerfectRecallAfterCardsLeave();
  ThreeMainActionsHaveCanonicalStateChanges();
  ProgressChoiceAndExtraTurnsRestoreTheRightContinuation();
  TerminalKindsAndIllegalActionsAreExactAndAtomic();
}
