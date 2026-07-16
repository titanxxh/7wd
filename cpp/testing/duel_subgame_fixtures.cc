#include "cpp/testing/duel_subgame_fixtures.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "cpp/game/seven_wonders_duel.h"
#include "cpp/generated/action_registry.h"
#include "cpp/testing/duel_fixture_builder.h"
#include "cpp/testing/duel_subgame.h"
#include "open_spiel/spiel.h"
#include "open_spiel/spiel_utils.h"

namespace open_spiel::seven_wonders_duel::testing {
namespace {

constexpr std::size_t kNodeLimit = 1000000;

enum class FixtureBoundary {
  kPrivateConspiracy,
  kPantheonPrivateSelection,
  kAgoraSenateEndgame,
};

enum class SetupReplacement {
  kAgeThreeBuilding,
  kHiddenDecree,
};

struct WorldCandidate {
  std::vector<std::unique_ptr<DuelState>> worlds;
  int draft_count = 0;
  std::size_t history_size = 0;
};

using SetupOutcomes =
    std::array<std::vector<MaterialIndex>, kSetupChanceScopeCount>;

struct RecordedSetup {
  std::unique_ptr<DuelState> state;
  SetupOutcomes outcomes;
  std::uint64_t chance_seed = 0;
  bool ensure_divine_theater = false;
};

std::uint64_t Next(std::uint64_t& value) {
  value += 0x9e3779b97f4a7c15ULL;
  std::uint64_t result = value;
  result = (result ^ (result >> 30)) * 0xbf58476d1ce4e5b9ULL;
  result = (result ^ (result >> 27)) * 0x94d049bb133111ebULL;
  return result ^ (result >> 31);
}

Action SetupPlayerAction(const DuelState& state,
                         bool ensure_divine_theater) {
  const auto actions = state.LegalActions();
  SPIEL_CHECK_FALSE(actions.empty());
  if (!ensure_divine_theater) return actions.front();
  for (Action action : actions) {
    const auto* canonical = generated::DecodeAction(action);
    if (canonical != nullptr &&
        canonical->kind == generated::ActionKind::kSelectWonder &&
        canonical->arguments[0] == 16) {
      return action;
    }
  }
  return actions.front();
}

RecordedSetup RecordSetup(const std::shared_ptr<const Game>& game,
                          bool ensure_divine_theater = false) {
  auto state = DuelFixtureBuilder::NewInitialStateWithChanceLedger(game);
  std::uint64_t chance_seed = 100000;
  while (DuelFixtureBuilder::Data(*state).current.kind !=
         NodeKind::kPlayerTurn) {
    Action action;
    if (state->IsChanceNode()) {
      const auto outcomes = state->ChanceOutcomes();
      SPIEL_CHECK_FALSE(outcomes.empty());
      const std::uint64_t random = Next(chance_seed);
      action = outcomes[random % outcomes.size()].first;
      const auto descriptor = state->CurrentChanceDescriptor();
      SPIEL_CHECK_TRUE(descriptor.has_value());
      if (ensure_divine_theater &&
          descriptor->scope == ChanceScope::kSetupWonderInitialPool &&
          descriptor->sorted_material_ids.size() ==
              generated::kWonders.size()) {
        const auto wonder = ToMaterialIndex({MaterialKind::kWonder, 16});
        SPIEL_CHECK_TRUE(wonder.has_value());
        const auto selected = std::find(
            descriptor->sorted_material_ids.begin(),
            descriptor->sorted_material_ids.end(), *wonder);
        SPIEL_CHECK_TRUE(selected != descriptor->sorted_material_ids.end());
        action = selected - descriptor->sorted_material_ids.begin();
      }
    } else {
      action = SetupPlayerAction(*state, ensure_divine_theater);
    }
    state->ApplyAction(action);
  }
  SetupOutcomes outcomes;
  for (const ChanceInvocation& invocation : state->ChanceInvocationsSince(0)) {
    const std::size_t scope = static_cast<std::size_t>(invocation.scope);
    if (scope < kSetupChanceScopeCount) outcomes[scope] = invocation.outcome;
  }
  for (const auto& outcome : outcomes) SPIEL_CHECK_FALSE(outcome.empty());
  return {std::move(state), std::move(outcomes), chance_seed,
          ensure_divine_theater};
}

std::unique_ptr<DuelState> ReplaySetupWithReplacement(
    const std::shared_ptr<const Game>& game, const SetupOutcomes& outcomes,
    MaterialIndex included, MaterialIndex excluded,
    SetupReplacement replacement, bool ensure_divine_theater) {
  auto state = DuelFixtureBuilder::NewInitialStateWithChanceLedger(game);
  std::array<std::size_t, kSetupChanceScopeCount> cursors{};
  while (DuelFixtureBuilder::Data(*state).current.kind !=
         NodeKind::kPlayerTurn) {
    Action action;
    if (state->IsChanceNode()) {
      const auto descriptor = state->CurrentChanceDescriptor();
      SPIEL_CHECK_TRUE(descriptor.has_value());
      const std::size_t scope = static_cast<std::size_t>(descriptor->scope);
      SPIEL_CHECK_LT(scope, kSetupChanceScopeCount);
      MaterialIndex desired = outcomes[scope][cursors[scope]++];
      const ChanceScope selection_scope =
          replacement == SetupReplacement::kAgeThreeBuilding
              ? ChanceScope::kSetupAge3Base
              : ChanceScope::kSetupDecreeInitialPool;
      const ChanceScope placement_scope =
          replacement == SetupReplacement::kAgeThreeBuilding
              ? ChanceScope::kSetupAge3Senators
              : ChanceScope::kSetupDecreeBoard;
      if (descriptor->scope == selection_scope) {
        if (desired == included) {
          desired = excluded;
        } else if (desired == excluded) {
          desired = included;
        }
      } else if (((replacement == SetupReplacement::kAgeThreeBuilding &&
                   descriptor->scope ==
                       ChanceScope::kSetupAge3GrandTemples) ||
                  descriptor->scope == placement_scope) &&
                 desired == included) {
        desired = excluded;
      }
      const auto material =
          std::find(descriptor->sorted_material_ids.begin(),
                    descriptor->sorted_material_ids.end(), desired);
      SPIEL_CHECK_TRUE(material != descriptor->sorted_material_ids.end());
      action = material - descriptor->sorted_material_ids.begin();
    } else {
      action = SetupPlayerAction(*state, ensure_divine_theater);
    }
    state->ApplyAction(action);
  }
  return state;
}

bool EquivalentForBothPlayers(const DuelState& left, const DuelState& right) {
  if (left.CurrentPlayer() != right.CurrentPlayer() ||
      left.LegalActions() != right.LegalActions()) {
    return false;
  }
  for (Player player = 0; player < 2; ++player) {
    if (left.ObservationString(player) != right.ObservationString(player) ||
        left.InformationStateString(player) !=
            right.InformationStateString(player) ||
        left.ObservationTensor(player) != right.ObservationTensor(player) ||
        left.InformationStateTensor(player) !=
            right.InformationStateTensor(player)) {
      return false;
    }
  }
  return true;
}

bool EquivalentForBothPlayersLight(const DuelState& left,
                                   const DuelState& right) {
  if (left.CurrentPlayer() != right.CurrentPlayer() ||
      left.LegalActions() != right.LegalActions()) {
    return false;
  }
  for (Player player = 0; player < 2; ++player) {
    if (left.ObservationString(player) != right.ObservationString(player) ||
        left.InformationStateString(player) !=
            right.InformationStateString(player)) {
      return false;
    }
  }
  return true;
}

Action PublicProgressAction(const DuelState& state) {
  const auto actions = state.LegalActions();
  SPIEL_CHECK_FALSE(actions.empty());
  if (state.IsChanceNode()) return actions.front();
  for (const Action action : actions) {
    const auto* canonical = generated::DecodeAction(action);
    if (canonical != nullptr &&
        canonical->kind == generated::ActionKind::kConstructWonder) {
      return action;
    }
  }
  for (const Action action : actions) {
    const auto* canonical = generated::DecodeAction(action);
    if (canonical != nullptr &&
        (canonical->kind == generated::ActionKind::kActivateDivinity ||
         canonical->kind == generated::ActionKind::kTriggerConspiracy)) {
      return action;
    }
  }
  for (const Action action : actions) {
    const auto* canonical = generated::DecodeAction(action);
    if (canonical != nullptr &&
        canonical->kind == generated::ActionKind::kDiscardBuilding) {
      return action;
    }
  }
  return actions.front();
}

int DraftCount(const DuelState& state) {
  int count = 0;
  for (const MaterialPlacement& placement :
       DuelFixtureBuilder::Data(state).materials) {
    if (placement.zone == Zone::kDraftPool) ++count;
  }
  return count;
}

std::unique_ptr<DuelState> CloneDuel(const DuelState& state) {
  auto clone = state.Clone();
  auto* duel_state = dynamic_cast<DuelState*>(clone.release());
  SPIEL_CHECK_TRUE(duel_state != nullptr);
  return std::unique_ptr<DuelState>(duel_state);
}

bool HasActionKind(const DuelState& state, generated::ActionKind kind) {
  const auto actions = state.LegalActions();
  return std::any_of(actions.begin(), actions.end(), [kind](Action action) {
    const auto* canonical = generated::DecodeAction(action);
    return canonical != nullptr && canonical->kind == kind;
  });
}

bool HasImmediatePoliticalChoice(const DuelState& state) {
  bool wins = false;
  bool continues = false;
  for (Action action : state.LegalActions()) {
    const auto child = state.Child(action);
    const auto* duel_child = dynamic_cast<const DuelState*>(child.get());
    SPIEL_CHECK_TRUE(duel_child != nullptr);
    if (DuelFixtureBuilder::Data(*duel_child).terminal.reason ==
        TerminalReason::kPolitical) {
      wins = true;
    } else {
      continues = true;
    }
  }
  return wins && continues;
}

bool MatchesBoundary(const DuelState& state, FixtureBoundary boundary) {
  const DuelStateData& data = DuelFixtureBuilder::Data(state);
  if (state.CurrentPlayer() < 0) return false;
  switch (boundary) {
    case FixtureBoundary::kPrivateConspiracy:
      return HasActionKind(
          state, generated::ActionKind::kTriggerConspiracy);
    case FixtureBoundary::kPantheonPrivateSelection:
      return data.current.kind == NodeKind::kChooseDivinityFromDeck;
    case FixtureBoundary::kAgoraSenateEndgame:
      return data.tracks.age == 3 &&
             HasImmediatePoliticalChoice(state) &&
             (HasActionKind(state,
                            generated::ActionKind::kPlaceInfluence) ||
              HasActionKind(state,
                            generated::ActionKind::kMoveInfluence));
  }
  return false;
}

bool EquivalentWorlds(
    const std::vector<std::unique_ptr<DuelState>>& worlds) {
  SPIEL_CHECK_GE(worlds.size(), 2);
  for (std::size_t index = 1; index < worlds.size(); ++index) {
    if (!EquivalentForBothPlayers(*worlds.front(), *worlds[index])) {
      return false;
    }
  }
  for (std::size_t left = 0; left < worlds.size(); ++left) {
    for (std::size_t right = left + 1; right < worlds.size(); ++right) {
      if (DuelFixtureBuilder::Data(*worlds[left]).materials ==
          DuelFixtureBuilder::Data(*worlds[right]).materials) {
        return false;
      }
    }
  }
  return true;
}

bool EquivalentWorldsLight(
    const std::vector<std::unique_ptr<DuelState>>& worlds) {
  SPIEL_CHECK_GE(worlds.size(), 2);
  for (std::size_t index = 1; index < worlds.size(); ++index) {
    if (!EquivalentForBothPlayersLight(*worlds.front(), *worlds[index])) {
      return false;
    }
  }
  return true;
}

std::vector<std::unique_ptr<DuelState>> CloneWorlds(
    const std::vector<std::unique_ptr<DuelState>>& worlds) {
  std::vector<std::unique_ptr<DuelState>> clones;
  clones.reserve(worlds.size());
  for (const auto& world : worlds) clones.push_back(CloneDuel(*world));
  return clones;
}

std::vector<MaterialIndex> ExcludedAgeThreeBuildings(
    const SetupOutcomes& outcomes) {
  const auto& age_three =
      outcomes[static_cast<std::size_t>(ChanceScope::kSetupAge3Base)];
  SPIEL_CHECK_EQ(age_three.size(), 20);
  return {age_three.begin(), age_three.begin() + 3};
}

std::vector<MaterialIndex> IncludedAgeThreeBuildings(
    const SetupOutcomes& outcomes) {
  std::vector<MaterialIndex> included;
  const auto& final_order =
      outcomes[static_cast<std::size_t>(ChanceScope::kSetupAge3Senators)];
  for (MaterialIndex material : final_order) {
    const auto ref = ToMaterialRef(material);
    if (ref && ref->kind == MaterialKind::kBuilding &&
        generated::kBuildings[ref->id - 1].age == 3) {
      included.push_back(material);
    }
  }
  SPIEL_CHECK_EQ(included.size(), 17);
  return included;
}

std::vector<std::unique_ptr<DuelState>> BuildCompatibleWorlds(
    const std::shared_ptr<const Game>& game, const RecordedSetup& setup,
    MaterialIndex included) {
  std::vector<std::unique_ptr<DuelState>> worlds;
  worlds.push_back(CloneDuel(*setup.state));
  for (MaterialIndex excluded : ExcludedAgeThreeBuildings(setup.outcomes)) {
    worlds.push_back(ReplaySetupWithReplacement(
        game, setup.outcomes, included, excluded,
        SetupReplacement::kAgeThreeBuilding,
        setup.ensure_divine_theater));
  }
  SPIEL_CHECK_EQ(worlds.size(), 4);
  SPIEL_CHECK_TRUE(EquivalentWorlds(worlds));
  return worlds;
}

std::vector<MaterialIndex> HiddenBoardDecrees(
    const SetupOutcomes& outcomes) {
  const auto& board =
      outcomes[static_cast<std::size_t>(ChanceScope::kSetupDecreeBoard)];
  SPIEL_CHECK_EQ(board.size(), 6);
  return {board[0], board[2], board[4]};
}

std::vector<MaterialIndex> ExcludedDecrees(const SetupOutcomes& outcomes) {
  const auto& selection = outcomes[static_cast<std::size_t>(
      ChanceScope::kSetupDecreeInitialPool)];
  SPIEL_CHECK_EQ(selection.size(), 16);
  return {selection.begin() + 6, selection.end()};
}

std::vector<std::unique_ptr<DuelState>> BuildDecreeWorlds(
    const std::shared_ptr<const Game>& game, const RecordedSetup& setup,
    MaterialIndex included) {
  std::vector<std::unique_ptr<DuelState>> worlds;
  worlds.push_back(CloneDuel(*setup.state));
  for (MaterialIndex excluded : ExcludedDecrees(setup.outcomes)) {
    worlds.push_back(ReplaySetupWithReplacement(
        game, setup.outcomes, included, excluded,
        SetupReplacement::kHiddenDecree,
        setup.ensure_divine_theater));
  }
  SPIEL_CHECK_EQ(worlds.size(), 11);
  SPIEL_CHECK_TRUE(EquivalentWorlds(worlds));
  return worlds;
}

std::vector<Action> SharedProgressActions(
    const std::vector<std::unique_ptr<DuelState>>& worlds,
    FixtureBoundary boundary) {
  std::vector<Action> shared = worlds.front()->LegalActions();
  for (std::size_t index = 1; index < worlds.size(); ++index) {
    SPIEL_CHECK_EQ(worlds[index]->LegalActions(), shared);
  }
  if (boundary == FixtureBoundary::kPantheonPrivateSelection) {
    std::vector<Action> divine_theater;
    std::copy_if(shared.begin(), shared.end(),
                 std::back_inserter(divine_theater), [](Action action) {
                   const auto* canonical = generated::DecodeAction(action);
                   return canonical != nullptr &&
                          canonical->kind ==
                              generated::ActionKind::kConstructWonder &&
                          canonical->arguments[1] == 16;
                 });
    if (!divine_theater.empty() && DraftCount(*worlds.front()) <= 3) {
      return divine_theater;
    }
    if (DraftCount(*worlds.front()) > 3) {
      std::erase_if(shared, [](Action action) {
        const auto* canonical = generated::DecodeAction(action);
        return canonical != nullptr &&
               canonical->kind ==
                   generated::ActionKind::kConstructWonder;
      });
    }
  }
  if (boundary == FixtureBoundary::kPrivateConspiracy) {
    const generated::ActionKind mechanism =
        generated::ActionKind::kTriggerConspiracy;
    std::vector<Action> mechanism_actions;
    std::vector<std::int16_t> mechanism_materials;
    std::copy_if(shared.begin(), shared.end(),
                 std::back_inserter(mechanism_actions),
                 [mechanism, &mechanism_materials](Action action) {
                   const auto* canonical = generated::DecodeAction(action);
                   if (canonical == nullptr ||
                       canonical->kind != mechanism) {
                     return false;
                   }
                   mechanism_materials.push_back(canonical->arguments[0]);
                   return true;
                 });
    std::sort(mechanism_materials.begin(), mechanism_materials.end());
    mechanism_materials.erase(
        std::unique(mechanism_materials.begin(), mechanism_materials.end()),
        mechanism_materials.end());
    if (mechanism_materials.size() > 1) {
      std::erase_if(mechanism_actions, [&](Action action) {
        return generated::DecodeAction(action)->arguments[0] !=
               mechanism_materials.front();
      });
      return mechanism_actions;
    }
  }
  if (DraftCount(*worlds.front()) <= 1) return shared;
  const generated::ActionKind deferred =
      generated::ActionKind::kTriggerConspiracy;
  if (boundary == FixtureBoundary::kAgoraSenateEndgame) return shared;
  if (boundary == FixtureBoundary::kPantheonPrivateSelection) return shared;
  std::vector<Action> filtered;
  std::copy_if(shared.begin(), shared.end(), std::back_inserter(filtered),
               [deferred](Action action) {
                 const auto* canonical = generated::DecodeAction(action);
                 return canonical == nullptr || canonical->kind != deferred;
               });
  return filtered.empty() ? shared : filtered;
}

bool PreservesWorldEquivalence(
    const std::vector<std::unique_ptr<DuelState>>& worlds, Action action) {
  auto left = CloneDuel(*worlds[0]);
  auto right = CloneDuel(*worlds[1]);
  left->ApplyAction(action);
  right->ApplyAction(action);
  return EquivalentForBothPlayersLight(*left, *right);
}

std::vector<Action> PreservingActions(
    const std::vector<std::unique_ptr<DuelState>>& worlds,
    const std::vector<Action>& actions) {
  std::vector<Action> preserving;
  std::copy_if(actions.begin(), actions.end(),
               std::back_inserter(preserving), [&](Action action) {
                 return PreservesWorldEquivalence(worlds, action);
               });
  return preserving;
}

std::vector<WorldCandidate> ReachWorldCandidates(
    const std::shared_ptr<const Game>& game, FixtureBoundary boundary) {
  const RecordedSetup setup = RecordSetup(
      game, boundary == FixtureBoundary::kPantheonPrivateSelection);
  std::vector<WorldCandidate> candidates;
  const auto hidden_decrees = HiddenBoardDecrees(setup.outcomes);
  for (MaterialIndex included : hidden_decrees) {
    auto worlds = BuildDecreeWorlds(game, setup, included);
    std::uint64_t chance_seed = setup.chance_seed;
    std::uint64_t action_seed = 1100000;
    std::optional<WorldCandidate> latest;
    while (std::none_of(worlds.begin(), worlds.end(),
                        [](const auto& world) { return world->IsTerminal(); }) &&
           EquivalentWorldsLight(worlds)) {
      if (worlds.front()->IsChanceNode()) {
        const auto outcomes = worlds.front()->ChanceOutcomes();
        SPIEL_CHECK_FALSE(outcomes.empty());
        std::vector<Action> actions;
        actions.reserve(outcomes.size());
        for (const auto& [action, probability] : outcomes) {
          static_cast<void>(probability);
          actions.push_back(action);
        }
        actions = PreservingActions(worlds, actions);
        if (actions.empty()) break;
        const Action action = actions[Next(chance_seed) % actions.size()];
        for (auto& world : worlds) world->ApplyAction(action);
        continue;
      }
      const bool matches = std::all_of(
          worlds.begin(), worlds.end(), [boundary](const auto& world) {
            return MatchesBoundary(*world, boundary);
          });
      if (matches) {
        SPIEL_CHECK_TRUE(EquivalentWorlds(worlds));
        latest = WorldCandidate{CloneWorlds(worlds),
                                DraftCount(*worlds.front()),
                                worlds.front()->FullHistory().size()};
      }
      const auto actions = PreservingActions(
          worlds, SharedProgressActions(worlds, boundary));
      if (actions.empty()) break;
      const Action action = actions[Next(action_seed) % actions.size()];
      for (auto& world : worlds) world->ApplyAction(action);
    }
    if (latest.has_value()) candidates.push_back(std::move(*latest));
  }
  std::sort(candidates.begin(), candidates.end(),
            [](const WorldCandidate& left, const WorldCandidate& right) {
              if (left.draft_count != right.draft_count) {
                return left.draft_count < right.draft_count;
              }
              return left.history_size > right.history_size;
            });
  return candidates;
}

std::size_t CountSubgameNodesBounded(const State& state,
                                     std::size_t limit) {
  if (limit == 0) return 1;
  std::size_t count = 1;
  if (state.IsTerminal()) return count;
  for (const Action action : state.LegalActions()) {
    if (count > limit) return limit + 1;
    const std::size_t child_count =
        CountSubgameNodesBounded(*state.Child(action), limit - count);
    if (child_count > limit - count) return limit + 1;
    count += child_count;
  }
  return count;
}

DuelSubgameFixture BuildWorldFixture(
    const std::shared_ptr<const Game>& underlying, FixtureBoundary boundary,
    std::string name) {
  std::vector<WorldCandidate> candidates =
      ReachWorldCandidates(underlying, boundary);
  for (WorldCandidate& candidate : candidates) {
    if (boundary == FixtureBoundary::kPrivateConspiracy) {
      for (auto& world : candidate.worlds) {
        DuelFixtureBuilder::SetCoins(*world, 0, 0);
        DuelFixtureBuilder::SetCoins(*world, 1, 0);
      }
      SPIEL_CHECK_TRUE(EquivalentWorlds(candidate.worlds));
    }
    std::vector<DuelSubgameWorld> worlds;
    const double probability = 1.0 / candidate.worlds.size();
    for (std::size_t index = 0; index < candidate.worlds.size(); ++index) {
      worlds.push_back({name + "_" + std::to_string(index),
                        candidate.worlds[index]->Serialize(), probability});
    }
    auto game = std::make_shared<DuelSubgame>(
        underlying, std::move(worlds));
    const std::size_t node_count =
        CountSubgameNodes(*game->NewInitialState(), kNodeLimit);
    if (node_count <= kNodeLimit) {
      return {std::move(name), std::move(game), node_count,
              candidate.draft_count};
    }
  }
  SpielFatalError("No bounded world fixture for " + name);
}

WorldCandidate ReachLateAgeThreeWorlds(
    const std::shared_ptr<const Game>& game) {
  const RecordedSetup setup = RecordSetup(game);
  WorldCandidate best;
  best.draft_count = 1000;
  for (MaterialIndex included : IncludedAgeThreeBuildings(setup.outcomes)) {
    auto worlds = BuildCompatibleWorlds(game, setup, included);
    while (std::none_of(worlds.begin(), worlds.end(),
                        [](const auto& world) { return world->IsTerminal(); }) &&
           EquivalentWorldsLight(worlds)) {
      const auto& data = DuelFixtureBuilder::Data(*worlds.front());
      if (data.tracks.age == 3 && worlds.front()->CurrentPlayer() >= 0) {
        const int candidate_count = DraftCount(*worlds.front());
        if (candidate_count < best.draft_count) {
          SPIEL_CHECK_TRUE(EquivalentWorlds(worlds));
          best = {CloneWorlds(worlds), candidate_count,
                  worlds.front()->FullHistory().size()};
        }
      }
      const Action action = PublicProgressAction(*worlds.front());
      for (auto& world : worlds) world->ApplyAction(action);
    }
  }
  SPIEL_CHECK_FALSE(best.worlds.empty());
  return best;
}

std::unique_ptr<DuelState> BuildAgoraPoliticalWorld(
    const std::shared_ptr<const Game>& game, std::int16_t hidden_decree) {
  const auto wonder = ToMaterialIndex({MaterialKind::kWonder, 14});
  SPIEL_CHECK_TRUE(wonder.has_value());
  const NodeSource source = MaterialNodeSource(*wonder);
  GlobalTracks tracks;
  tracks.age = 3;
  tracks.game_start_player = 0;
  tracks.age_start_player = 0;
  const MaterialFlags face_up =
      static_cast<MaterialFlags>(MaterialFlag::kFaceUp);
  DuelFixtureBuilder builder(game);
  builder.SetCurrent({NodeKind::kPlaceInfluence, 0, source})
      .SetPending({{NodeKind::kMoveInfluence, 0, source}})
      .SetPendingTurn({0, false})
      .SetTracks(tracks)
      .SetTerminal({TerminalReason::kNone, kInvalidPlayer})
      .SetCoins(0, 0)
      .SetCoins(1, 60)
      .SetSenate(0, {1, 1, 1, 1, 1, 0}, 7)
      .SetSenate(1, {0, 0, 0, 0, 0, 0}, 12)
      .SetPlacement(
          {MaterialKind::kWonder, 14},
          {Zone::kPlayerArea, 14, 0, kKnownToBoth,
           static_cast<MaterialFlags>(
               face_up |
               static_cast<MaterialFlags>(MaterialFlag::kConstructed))})
      .SetPlacement({MaterialKind::kDecree, hidden_decree},
                    {Zone::kBoard, 61, -1, kKnownToNone, 0});
  constexpr std::array<std::int16_t, 5> kPositions{51, 41, 31, 21, 11};
  for (std::size_t index = 0; index < kPositions.size(); ++index) {
    builder.SetPlacement(
        {MaterialKind::kDecree,
         static_cast<std::int16_t>(12 + index)},
        {Zone::kBoard, kPositions[index], -1, kKnownToBoth, face_up});
  }
  return builder.Build();
}

}

std::size_t CountSubgameNodes(const State& state, std::size_t limit) {
  SPIEL_CHECK_GT(limit, 0);
  return CountSubgameNodesBounded(state, limit);
}

DuelSubgameFixture BuildAgeThreeHiddenBuildingFixture(
    const std::shared_ptr<const Game>& underlying) {
  WorldCandidate candidate = ReachLateAgeThreeWorlds(underlying);
  std::vector<DuelSubgameWorld> worlds;
  const double probability = 1.0 / candidate.worlds.size();
  for (std::size_t index = 0; index < candidate.worlds.size(); ++index) {
    worlds.push_back({"age_three_hidden_" + std::to_string(index),
                      candidate.worlds[index]->Serialize(), probability});
  }
  auto game = std::make_shared<DuelSubgame>(
      underlying, std::move(worlds));
  const std::size_t node_count =
      CountSubgameNodes(*game->NewInitialState(), kNodeLimit);
  return {"age_three_hidden_building", std::move(game), node_count,
          candidate.draft_count};
}

DuelSubgameFixture BuildPrivateConspiracyFixture(
    const std::shared_ptr<const Game>& underlying) {
  return BuildWorldFixture(underlying, FixtureBoundary::kPrivateConspiracy,
                           "private_conspiracy");
}

DuelSubgameFixture BuildPantheonPrivateSelectionFixture(
    const std::shared_ptr<const Game>& underlying) {
  return BuildWorldFixture(
      underlying, FixtureBoundary::kPantheonPrivateSelection,
      "pantheon_private_selection");
}

DuelSubgameFixture BuildAgoraSenateEndgameFixture(
    const std::shared_ptr<const Game>& underlying) {
  std::vector<std::unique_ptr<DuelState>> states;
  for (std::int16_t decree = 1; decree <= 11; ++decree) {
    states.push_back(BuildAgoraPoliticalWorld(underlying, decree));
  }
  SPIEL_CHECK_TRUE(EquivalentWorlds(states));
  SPIEL_CHECK_TRUE(HasImmediatePoliticalChoice(*states.front()));
  std::vector<DuelSubgameWorld> worlds;
  for (std::size_t index = 0; index < states.size(); ++index) {
    worlds.push_back({"agora_senate_endgame_" + std::to_string(index),
                      states[index]->Serialize(), 1.0 / states.size()});
  }
  auto game = std::make_shared<DuelSubgame>(underlying, std::move(worlds));
  const std::size_t node_count = game->CachedNodeCount();
  SPIEL_CHECK_LE(node_count, kNodeLimit);
  return {"agora_senate_endgame", std::move(game), node_count, 0};
}

}
