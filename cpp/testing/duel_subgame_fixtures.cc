#include "cpp/testing/duel_subgame_fixtures.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iterator>
#include <memory>
#include <numeric>
#include <optional>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "cpp/game/duel_rules.h"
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
  kFutureDivinityOrder,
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
  std::int16_t required_wonder = 0;
};

std::uint64_t Next(std::uint64_t& value) {
  value += 0x9e3779b97f4a7c15ULL;
  std::uint64_t result = value;
  result = (result ^ (result >> 30)) * 0xbf58476d1ce4e5b9ULL;
  result = (result ^ (result >> 27)) * 0x94d049bb133111ebULL;
  return result ^ (result >> 31);
}

std::uint64_t StableHash(std::string_view text) {
  std::uint64_t hash = 1469598103934665603ULL;
  for (unsigned char byte : text) {
    hash ^= byte;
    hash *= 1099511628211ULL;
  }
  return hash;
}

void AppendNode(std::ostringstream& output, const NodeFrame& node) {
  output << static_cast<int>(node.kind) << ',' << node.actor << ','
         << node.source << ';';
}

std::string BuildPublicStateHash(const DuelState& state) {
  const DuelStateData& data = DuelFixtureBuilder::Data(state);
  std::ostringstream payload;
  payload << kObservationSchemaSha256 << ';';
  AppendNode(payload, data.current);
  for (const NodeFrame& node : data.pending) AppendNode(payload, node);
  payload << '|';
  for (const PlayerState& player : data.players) {
    payload << player.coins << ',' << player.astarte_coins << ';';
  }
  std::vector<std::array<std::int64_t, 5>> hidden_placements;
  for (MaterialIndex material = 0; material < data.materials.size();
       ++material) {
    const MaterialPlacement& placement = data.materials[material];
    const std::array<std::int64_t, 5> public_placement{
        static_cast<std::int64_t>(placement.zone), placement.position,
        placement.owner, placement.known_to,
        static_cast<std::int64_t>(placement.flags & kPublicMaterialFlags)};
    if (placement.known_to == kKnownToBoth) {
      payload << 'm' << material;
      for (std::int64_t value : public_placement) payload << ',' << value;
      payload << ';';
    } else {
      hidden_placements.push_back(public_placement);
    }
  }
  std::sort(hidden_placements.begin(), hidden_placements.end());
  payload << '|';
  for (const auto& placement : hidden_placements) {
    payload << 'h';
    for (std::int64_t value : placement) payload << ',' << value;
    payload << ';';
  }
  payload << '|';
  for (const auto& player : data.senate_influence) {
    for (std::uint8_t influence : player) {
      payload << static_cast<int>(influence) << ',';
    }
  }
  payload << static_cast<int>(data.senate_reserve[0]) << ','
          << static_cast<int>(data.senate_reserve[1]) << ';'
          << static_cast<int>(data.tracks.age) << ','
          << data.tracks.game_start_player << ','
          << data.tracks.age_start_player << ','
          << static_cast<int>(data.tracks.conflict_position) << ',';
  if (data.tracks.minerva_position.has_value()) {
    payload << static_cast<int>(*data.tracks.minerva_position);
  } else {
    payload << 'n';
  }
  for (MilitaryTokenState token : data.tracks.military_tokens) {
    payload << ',' << static_cast<int>(token);
  }
  payload << ';' << static_cast<int>(data.terminal.reason) << ','
          << data.terminal.winner << ';';
  if (data.pending_turn.has_value()) {
    payload << data.pending_turn->actor << ',' << data.pending_turn->extra_turn;
  } else {
    payload << 'n';
  }
  payload << ';' << data.may_trigger_prepared_conspiracy << ','
          << static_cast<int>(data.pending_opponent_building_type) << ';';
  for (Action action : state.LegalActions()) payload << action << ',';
  std::ostringstream result;
  result << "public-v1:" << std::hex << std::setfill('0') << std::setw(16)
         << StableHash(payload.str());
  return result.str();
}

std::size_t ObservedActionCount(const DuelStateData& data, Player viewer,
                                Player actor, Action action) {
  return std::count_if(
      data.visible_history[viewer].begin(), data.visible_history[viewer].end(),
      [actor, action](const VisibleEvent& event) {
        return event.kind == VisibleEventKind::kObservedAction &&
               event.actor == actor && event.action == action;
      });
}

std::vector<State::PlayerAction> PublicActionPrefix(const DuelState& state) {
  const DuelStateData& data = DuelFixtureBuilder::Data(state);
  std::vector<State::PlayerAction> result;
  std::vector<State::PlayerAction> seen;
  for (const State::PlayerAction& entry : state.FullHistory()) {
    if (entry.player < 0) continue;
    const std::size_t public_count =
        std::min(ObservedActionCount(data, 0, entry.player, entry.action),
                 ObservedActionCount(data, 1, entry.player, entry.action));
    const std::size_t seen_count = std::count(seen.begin(), seen.end(), entry);
    seen.push_back(entry);
    if (seen_count < public_count) result.push_back(entry);
  }
  return result;
}

std::vector<ChanceTapeEntry> ChancePrefix(const DuelState& state) {
  SPIEL_CHECK_TRUE(state.ChanceLedgerEnabled());
  std::vector<ChanceTapeEntry> result;
  for (const ChanceInvocation& invocation : state.ChanceInvocationsSince(0)) {
    SPIEL_CHECK_TRUE(invocation.complete);
    result.push_back({invocation.scope, invocation.invocation_index,
                      invocation.initial_candidates, invocation.outcome});
  }
  return result;
}

std::unique_ptr<DuelState> ReplayPrefix(
    const std::shared_ptr<const Game>& underlying,
    const std::vector<State::PlayerAction>& prefix,
    double* log_chance_reach_probability) {
  auto replay = DuelFixtureBuilder::NewInitialStateWithChanceLedger(underlying);
  double log_probability = 0;
  for (const State::PlayerAction& entry : prefix) {
    SPIEL_CHECK_EQ(replay->CurrentPlayer(), entry.player);
    if (entry.player == kChancePlayerId) {
      const ActionsAndProbs outcomes = replay->ChanceOutcomes();
      const auto selected = std::find_if(
          outcomes.begin(), outcomes.end(),
          [&](const auto& outcome) { return outcome.first == entry.action; });
      SPIEL_CHECK_TRUE(selected != outcomes.end());
      SPIEL_CHECK_GT(selected->second, 0);
      log_probability += std::log(selected->second);
    }
    replay->ApplyAction(entry.action);
  }
  if (log_chance_reach_probability != nullptr) {
    *log_chance_reach_probability = log_probability;
  }
  return replay;
}

Action SetupPlayerAction(const DuelState& state, std::int16_t required_wonder) {
  const auto actions = state.LegalActions();
  SPIEL_CHECK_FALSE(actions.empty());
  if (required_wonder == 0) return actions.front();
  for (Action action : actions) {
    const auto* canonical = generated::DecodeAction(action);
    if (canonical != nullptr &&
        canonical->kind == generated::ActionKind::kSelectWonder &&
        canonical->arguments[0] == required_wonder &&
        (required_wonder != 14 || state.CurrentPlayer() == 1) &&
        (required_wonder != 16 || state.CurrentPlayer() == 0)) {
      return action;
    }
    if (required_wonder == 14 && canonical != nullptr &&
        canonical->kind == generated::ActionKind::kPlaceInfluence &&
        canonical->arguments[0] == 1) {
      return action;
    }
  }
  if (required_wonder == 14 || required_wonder == 16) {
    for (Action action : actions) {
      const auto* canonical = generated::DecodeAction(action);
      if (canonical != nullptr &&
          canonical->kind == generated::ActionKind::kSelectWonder &&
          canonical->arguments[0] != 13 &&
          canonical->arguments[0] != required_wonder) {
        return action;
      }
    }
  }
  return actions.front();
}

RecordedSetup RecordSetup(const std::shared_ptr<const Game>& game,
                          std::int16_t required_wonder = 0) {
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
      if (required_wonder != 0 &&
          descriptor->scope == ChanceScope::kSetupWonderInitialPool &&
          descriptor->sorted_material_ids.size() ==
              generated::kWonders.size()) {
        const auto wonder =
            ToMaterialIndex({MaterialKind::kWonder, required_wonder});
        SPIEL_CHECK_TRUE(wonder.has_value());
        const auto selected =
            std::find(descriptor->sorted_material_ids.begin(),
                      descriptor->sorted_material_ids.end(), *wonder);
        SPIEL_CHECK_TRUE(selected != descriptor->sorted_material_ids.end());
        action = selected - descriptor->sorted_material_ids.begin();
      } else if (required_wonder == 14 &&
                 descriptor->scope == ChanceScope::kSetupWonderInitialPool &&
                 descriptor->sorted_material_ids.size() > 8) {
        const auto curia = ToMaterialIndex({MaterialKind::kWonder, 13});
        SPIEL_CHECK_TRUE(curia.has_value());
        if (descriptor->sorted_material_ids[action] == *curia) {
          const auto replacement = std::find_if(
              descriptor->sorted_material_ids.begin(),
              descriptor->sorted_material_ids.end(),
              [&](MaterialIndex material) { return material != *curia; });
          SPIEL_CHECK_TRUE(replacement !=
                           descriptor->sorted_material_ids.end());
          action = replacement - descriptor->sorted_material_ids.begin();
        }
      } else if (required_wonder == 16 &&
                 descriptor->scope == ChanceScope::kSetupMythologyDeck1) {
        const auto enki = ToMaterialIndex({MaterialKind::kDivinity, 1});
        SPIEL_CHECK_TRUE(enki.has_value());
        const auto selected =
            std::find(descriptor->sorted_material_ids.begin(),
                      descriptor->sorted_material_ids.end(), *enki);
        if (selected != descriptor->sorted_material_ids.end()) {
          action = selected - descriptor->sorted_material_ids.begin();
        }
      } else if (required_wonder == 16 &&
                 descriptor->scope ==
                     ChanceScope::kSetupMythologyTokenInitialPool) {
        const auto token = ToMaterialIndex({MaterialKind::kMythology, 1});
        SPIEL_CHECK_TRUE(token.has_value());
        const auto selected =
            std::find(descriptor->sorted_material_ids.begin(),
                      descriptor->sorted_material_ids.end(), *token);
        if (selected != descriptor->sorted_material_ids.end()) {
          action = selected - descriptor->sorted_material_ids.begin();
        }
      }
    } else {
      action = SetupPlayerAction(*state, required_wonder);
    }
    state->ApplyAction(action);
  }
  SetupOutcomes outcomes;
  for (const ChanceInvocation& invocation : state->ChanceInvocationsSince(0)) {
    const std::size_t scope = static_cast<std::size_t>(invocation.scope);
    if (scope < kSetupChanceScopeCount) outcomes[scope] = invocation.outcome;
  }
  for (const auto& outcome : outcomes) SPIEL_CHECK_FALSE(outcome.empty());
  return {std::move(state), std::move(outcomes), chance_seed, required_wonder};
}

std::unique_ptr<DuelState> ReplaySetupWithReplacement(
    const std::shared_ptr<const Game>& game, const SetupOutcomes& outcomes,
    MaterialIndex included, MaterialIndex excluded,
    SetupReplacement replacement, std::int16_t required_wonder) {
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
      ChanceScope selection_scope = ChanceScope::kSetupAge3Base;
      std::optional<ChanceScope> placement_scope;
      if (replacement == SetupReplacement::kAgeThreeBuilding) {
        placement_scope = ChanceScope::kSetupAge3Senators;
      } else if (replacement == SetupReplacement::kHiddenDecree) {
        selection_scope = ChanceScope::kSetupDecreeInitialPool;
        placement_scope = ChanceScope::kSetupDecreeBoard;
      } else {
        const auto ref = ToMaterialRef(included);
        SPIEL_CHECK_TRUE(ref.has_value());
        SPIEL_CHECK_TRUE(ref->kind == MaterialKind::kDivinity);
        const int type = generated::kDivinities[ref->id - 1].type;
        selection_scope = static_cast<ChanceScope>(
            static_cast<int>(ChanceScope::kSetupMythologyDeck1) + type - 1);
      }
      if (descriptor->scope == selection_scope) {
        if (desired == included) {
          desired = excluded;
        } else if (desired == excluded) {
          desired = included;
        }
      } else if (((replacement == SetupReplacement::kAgeThreeBuilding &&
                   descriptor->scope == ChanceScope::kSetupAge3GrandTemples) ||
                  (placement_scope.has_value() &&
                   descriptor->scope == *placement_scope)) &&
                 desired == included) {
        desired = excluded;
      }
      const auto material =
          std::find(descriptor->sorted_material_ids.begin(),
                    descriptor->sorted_material_ids.end(), desired);
      SPIEL_CHECK_TRUE(material != descriptor->sorted_material_ids.end());
      action = material - descriptor->sorted_material_ids.begin();
    } else {
      action = SetupPlayerAction(*state, required_wonder);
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

bool EquivalentForPlayer(const DuelState& left, const DuelState& right,
                         Player player) {
  return left.CurrentPlayer() == right.CurrentPlayer() &&
         left.ObservationString(player) == right.ObservationString(player) &&
         left.InformationStateString(player) ==
             right.InformationStateString(player) &&
         left.ObservationTensor(player) == right.ObservationTensor(player) &&
         left.InformationStateTensor(player) ==
             right.InformationStateTensor(player);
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

int ControlledChambers(const DuelStateData& data, Player player) {
  int count = 0;
  for (std::size_t chamber = 0; chamber < 6; ++chamber) {
    if (data.senate_influence[player][chamber] >
        data.senate_influence[1 - player][chamber]) {
      ++count;
    }
  }
  return count;
}

bool IsBuildingType(Action action, generated::BuildingType type) {
  const auto* canonical = generated::DecodeAction(action);
  if (canonical == nullptr ||
      canonical->kind != generated::ActionKind::kConstructBuilding) {
    return false;
  }
  const std::int16_t id = canonical->arguments[0];
  return id > 0 && id <= generated::kBuildings.size() &&
         generated::kBuildings[id - 1].type == type;
}

bool IsSenator(Action action) {
  const auto* canonical = generated::DecodeAction(action);
  if (canonical == nullptr) return false;
  if (canonical->kind != generated::ActionKind::kConstructBuilding &&
      canonical->kind != generated::ActionKind::kDiscardBuilding &&
      canonical->kind != generated::ActionKind::kPrepareConspiracy) {
    return false;
  }
  const std::int16_t id = canonical->arguments[0];
  return id > 0 && id <= generated::kBuildings.size() &&
         generated::kBuildings[id - 1].type ==
             generated::BuildingType::kSenator;
}

std::optional<Action> ScoreDirectedConstruction(
    const DuelState& state, std::optional<bool> maximize_score,
    bool avoid_forced_influence = false) {
  const DuelStateData& data = DuelFixtureBuilder::Data(state);
  std::optional<Action> result;
  int selected_score = rules::CivilianScore(data, data.current.actor);
  std::int32_t lowest_coin_balance = data.players[data.current.actor].coins;
  for (Action action : state.LegalActions()) {
    const auto* canonical = generated::DecodeAction(action);
    if (canonical == nullptr ||
        canonical->kind != generated::ActionKind::kConstructBuilding ||
        IsSenator(action)) {
      continue;
    }
    const auto child = state.Child(action);
    if (child->IsTerminal()) continue;
    const auto* duel_child = dynamic_cast<const DuelState*>(child.get());
    SPIEL_CHECK_TRUE(duel_child != nullptr);
    const DuelStateData& child_data = DuelFixtureBuilder::Data(*duel_child);
    if (avoid_forced_influence &&
        child_data.current.kind == NodeKind::kPlaceInfluenceForced) {
      continue;
    }
    const int score = rules::CivilianScore(child_data, data.current.actor);
    const std::int32_t coins = child_data.players[data.current.actor].coins;
    const bool better_score =
        maximize_score.has_value() &&
        (*maximize_score ? score > selected_score : score < selected_score);
    const bool tied_score =
        !maximize_score.has_value() || score == selected_score;
    if (!result.has_value() || better_score ||
        (tied_score && coins < lowest_coin_balance)) {
      result = action;
      selected_score = score;
      lowest_coin_balance = coins;
    }
  }
  return result;
}

std::vector<Action> PrivateConspiracyProgressActions(const DuelState& state) {
  const DuelStateData& data = DuelFixtureBuilder::Data(state);
  if (data.current.kind != NodeKind::kPlayerTurn) return {};
  if (!HasActionKind(state, generated::ActionKind::kTriggerConspiracy)) {
    for (Action action : state.LegalActions()) {
      const auto* canonical = generated::DecodeAction(action);
      if (canonical != nullptr &&
          canonical->kind == generated::ActionKind::kPrepareConspiracy) {
        return {action};
      }
    }
  }
  if (const std::optional<Action> spending =
          ScoreDirectedConstruction(state, std::nullopt)) {
    return {*spending};
  }
  return {};
}

int ProtectedHiddenDecreeChamber(
    const std::vector<std::unique_ptr<DuelState>>& worlds) {
  SPIEL_CHECK_GE(worlds.size(), 2);
  const auto& left = DuelFixtureBuilder::Data(*worlds[0]).materials;
  const auto& right = DuelFixtureBuilder::Data(*worlds[1]).materials;
  for (MaterialIndex material = 0; material < left.size(); ++material) {
    if (left[material] == right[material]) continue;
    for (const MaterialPlacement& placement :
         {left[material], right[material]}) {
      const auto ref = ToMaterialRef(material);
      if (ref.has_value() && ref->kind == MaterialKind::kDecree &&
          placement.zone == Zone::kBoard &&
          placement.known_to == kKnownToNone) {
        return placement.position / 10;
      }
    }
  }
  SpielFatalError("No protected hidden decree chamber");
}

std::vector<Action> AgoraProgressActions(
    const std::vector<std::unique_ptr<DuelState>>& worlds) {
  const DuelState& state = *worlds.front();
  const DuelStateData& data = DuelFixtureBuilder::Data(state);
  const int protected_chamber = ProtectedHiddenDecreeChamber(worlds);
  const auto wonder = ToMaterialIndex({MaterialKind::kWonder, 14});
  SPIEL_CHECK_TRUE(wonder.has_value());
  const Player owner = data.materials[*wonder].owner;
  if (owner < 0) return {};
  const std::vector<Action> actions = state.LegalActions();
  const auto skip =
      std::find_if(actions.begin(), actions.end(), [](Action action) {
        const auto* canonical = generated::DecodeAction(action);
        return canonical != nullptr &&
               canonical->kind == generated::ActionKind::kSkipMoveInfluence;
      });
  if (data.current.kind == NodeKind::kMoveInfluence) {
    if (data.current.actor == owner && ControlledChambers(data, owner) < 5) {
      for (Action action : actions) {
        const auto* canonical = generated::DecodeAction(action);
        if (canonical == nullptr ||
            canonical->kind != generated::ActionKind::kMoveInfluence) {
          continue;
        }
        const int source = canonical->arguments[0] - 1;
        const int destination = canonical->arguments[1] - 1;
        if (destination + 1 == protected_chamber ||
            data.senate_influence[owner][destination] >
                data.senate_influence[1 - owner][destination] ||
            data.senate_influence[owner][source] - 1 <=
                data.senate_influence[1 - owner][source]) {
          continue;
        }
        return {action};
      }
    }
    return skip == actions.end() ? std::vector<Action>{}
                                 : std::vector<Action>{*skip};
  }
  if (data.current.kind == NodeKind::kSelectStartPlayer &&
      data.tracks.age >= 2) {
    for (Action action : actions) {
      const auto* canonical = generated::DecodeAction(action);
      if (canonical != nullptr &&
          canonical->kind == generated::ActionKind::kSelectStartPlayer &&
          canonical->arguments[0] == owner) {
        return {action};
      }
    }
  }
  if (data.current.kind == NodeKind::kPlaceInfluence ||
      data.current.kind == NodeKind::kPlaceInfluenceForced ||
      data.current.kind == NodeKind::kSenateActionsLeft ||
      data.current.kind == NodeKind::kSenateActionsCenter ||
      data.current.kind == NodeKind::kSenateActionsRight) {
    if (data.current.actor != owner) {
      return skip == actions.end() ? std::vector<Action>{}
                                   : std::vector<Action>{*skip};
    }
    if (ControlledChambers(data, owner) >= 5 && skip != actions.end()) {
      return {*skip};
    }
    for (Action action : actions) {
      const auto* canonical = generated::DecodeAction(action);
      if (canonical == nullptr ||
          canonical->kind != generated::ActionKind::kPlaceInfluence) {
        continue;
      }
      const int chamber = canonical->arguments[0] - 1;
      if (chamber + 1 == protected_chamber) continue;
      if (data.senate_influence[owner][chamber] <=
          data.senate_influence[1 - owner][chamber]) {
        return {action};
      }
    }
    for (Action action : actions) {
      const auto* canonical = generated::DecodeAction(action);
      if (canonical == nullptr ||
          canonical->kind != generated::ActionKind::kMoveInfluence) {
        continue;
      }
      const int source = canonical->arguments[0] - 1;
      const int destination = canonical->arguments[1] - 1;
      if (destination + 1 != protected_chamber &&
          data.senate_influence[owner][destination] <=
              data.senate_influence[1 - owner][destination] &&
          data.senate_influence[owner][source] - 1 >
              data.senate_influence[1 - owner][source]) {
        return {action};
      }
    }
    return skip == actions.end() ? std::vector<Action>{}
                                 : std::vector<Action>{*skip};
  }
  if (data.current.kind != NodeKind::kPlayerTurn) return {};
  if (data.current.actor == owner && data.tracks.age == 3 &&
      DraftCount(state) == 1 && ControlledChambers(data, owner) == 5) {
    for (Action action : actions) {
      const auto* canonical = generated::DecodeAction(action);
      if (canonical != nullptr &&
          canonical->kind == generated::ActionKind::kConstructWonder &&
          canonical->arguments[1] == 14) {
        return {action};
      }
    }
  }
  if (data.current.actor == owner && ControlledChambers(data, owner) < 5) {
    for (Action action : actions) {
      if (IsBuildingType(action, generated::BuildingType::kSenator)) {
        const auto* canonical = generated::DecodeAction(action);
        if (generated::kBuildings[canonical->arguments[0] - 1].subtype ==
            generated::BuildingSubtype::kPolitician) {
          return {action};
        }
      }
    }
    for (Action action : actions) {
      if (IsBuildingType(action, generated::BuildingType::kBlue)) {
        return {action};
      }
    }
  }
  if (data.current.actor != owner || ControlledChambers(data, owner) >= 5) {
    if (const std::optional<Action> spending = ScoreDirectedConstruction(
            state, data.current.actor != owner, data.current.actor != owner)) {
      return {*spending};
    }
  }
  for (Action action : actions) {
    const auto* canonical = generated::DecodeAction(action);
    if (canonical != nullptr &&
        canonical->kind == generated::ActionKind::kDiscardBuilding &&
        !IsSenator(action)) {
      return {action};
    }
  }
  for (Action action : actions) {
    const auto* canonical = generated::DecodeAction(action);
    if (canonical != nullptr &&
        canonical->kind == generated::ActionKind::kDiscardBuilding) {
      return {action};
    }
  }
  return {};
}

bool MatchesBoundary(const DuelState& state, FixtureBoundary boundary) {
  const DuelStateData& data = DuelFixtureBuilder::Data(state);
  if (state.CurrentPlayer() < 0) return false;
  switch (boundary) {
    case FixtureBoundary::kPrivateConspiracy:
      return HasActionKind(state, generated::ActionKind::kTriggerConspiracy);
    case FixtureBoundary::kPantheonPrivateSelection:
      return data.current.kind == NodeKind::kChooseDivinityDeck &&
             data.tracks.age == 3 && DraftCount(state) == 0 &&
             (data.materials[*ToMaterialIndex({MaterialKind::kWonder, 16})]
                  .flags &
              static_cast<MaterialFlags>(MaterialFlag::kConstructed)) != 0;
    case FixtureBoundary::kAgoraSenateEndgame:
      return data.tracks.age == 3 && HasImmediatePoliticalChoice(state) &&
             (HasActionKind(state, generated::ActionKind::kPlaceInfluence) ||
              HasActionKind(state, generated::ActionKind::kMoveInfluence));
  }
  return false;
}

bool EquivalentWorlds(const std::vector<std::unique_ptr<DuelState>>& worlds) {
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
        SetupReplacement::kAgeThreeBuilding, setup.required_wonder));
  }
  SPIEL_CHECK_EQ(worlds.size(), 4);
  SPIEL_CHECK_TRUE(EquivalentWorlds(worlds));
  return worlds;
}

std::vector<MaterialIndex> HiddenBoardDecrees(const SetupOutcomes& outcomes) {
  const auto& board =
      outcomes[static_cast<std::size_t>(ChanceScope::kSetupDecreeBoard)];
  SPIEL_CHECK_EQ(board.size(), 6);
  return {board[0], board[2], board[4]};
}

std::vector<MaterialIndex> ExcludedDecrees(const SetupOutcomes& outcomes) {
  const auto& selection =
      outcomes[static_cast<std::size_t>(ChanceScope::kSetupDecreeInitialPool)];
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
        SetupReplacement::kHiddenDecree, setup.required_wonder));
  }
  SPIEL_CHECK_EQ(worlds.size(), 11);
  SPIEL_CHECK_TRUE(EquivalentWorlds(worlds));
  return worlds;
}

std::vector<std::vector<std::unique_ptr<DuelState>>> BuildDivinityDeckPairs(
    const std::shared_ptr<const Game>& game, const RecordedSetup& setup) {
  std::vector<std::vector<std::unique_ptr<DuelState>>> pairs;
  for (int type = 2; type <= 5; ++type) {
    const ChanceScope scope = static_cast<ChanceScope>(
        static_cast<int>(ChanceScope::kSetupMythologyDeck1) + type - 1);
    const std::vector<MaterialIndex>& outcome =
        setup.outcomes[static_cast<std::size_t>(scope)];
    SPIEL_CHECK_EQ(outcome.size(), 3);
    for (std::size_t index = 1; index < outcome.size(); ++index) {
      std::vector<std::unique_ptr<DuelState>> worlds;
      worlds.push_back(CloneDuel(*setup.state));
      worlds.push_back(ReplaySetupWithReplacement(
          game, setup.outcomes, outcome.front(), outcome[index],
          SetupReplacement::kFutureDivinityOrder, setup.required_wonder));
      SPIEL_CHECK_TRUE(EquivalentWorlds(worlds));
      pairs.push_back(std::move(worlds));
    }
  }
  SPIEL_CHECK_EQ(pairs.size(), 8);
  return pairs;
}

std::vector<Action> SharedProgressActions(
    const std::vector<std::unique_ptr<DuelState>>& worlds,
    FixtureBoundary boundary) {
  std::vector<Action> shared = worlds.front()->LegalActions();
  for (std::size_t index = 1; index < worlds.size(); ++index) {
    const std::vector<Action> legal = worlds[index]->LegalActions();
    std::erase_if(shared, [&](Action action) {
      return !std::binary_search(legal.begin(), legal.end(), action);
    });
  }
  if (boundary == FixtureBoundary::kPantheonPrivateSelection) {
    const DuelStateData& data = DuelFixtureBuilder::Data(*worlds.front());
    if (data.current.kind == NodeKind::kChooseAndPlaceDivinity) {
      std::vector<Action> enki;
      std::copy_if(
          shared.begin(), shared.end(), std::back_inserter(enki),
          [](Action action) {
            const auto* canonical = generated::DecodeAction(action);
            return canonical != nullptr &&
                   canonical->kind ==
                       generated::ActionKind::kChooseAndPlaceDivinity &&
                   canonical->arguments[0] == 1;
          });
      if (!enki.empty()) return enki;
    }
    std::vector<Action> divine_theater;
    std::copy_if(shared.begin(), shared.end(),
                 std::back_inserter(divine_theater), [](Action action) {
                   const auto* canonical = generated::DecodeAction(action);
                   return canonical != nullptr &&
                          canonical->kind ==
                              generated::ActionKind::kConstructWonder &&
                          canonical->arguments[1] == 16;
                 });
    if (!divine_theater.empty() && data.tracks.age == 3 &&
        DraftCount(*worlds.front()) == 1) {
      return divine_theater;
    }
    if (data.tracks.age < 3 || DraftCount(*worlds.front()) != 1) {
      std::erase_if(shared, [](Action action) {
        const auto* canonical = generated::DecodeAction(action);
        return canonical != nullptr &&
               canonical->kind == generated::ActionKind::kConstructWonder;
      });
    }
    if (data.current.kind == NodeKind::kPlayerTurn) {
      const Player actor = data.current.actor;
      const bool construct = rules::CivilianScore(data, actor) <=
                             rules::CivilianScore(data, 1 - actor);
      std::vector<Action> preferred;
      std::copy_if(
          shared.begin(), shared.end(), std::back_inserter(preferred),
          [&](Action action) {
            const auto* canonical = generated::DecodeAction(action);
            if (canonical == nullptr) return false;
            if (!construct) {
              return canonical->kind == generated::ActionKind::kDiscardBuilding;
            }
            if (canonical->kind != generated::ActionKind::kConstructBuilding) {
              return false;
            }
            const generated::BuildingData& building =
                generated::kBuildings[canonical->arguments[0] - 1];
            return building.item.victory_points > 0 &&
                   building.item.military == 0 &&
                   building.item.scientific_symbol == 0 &&
                   building.type != generated::BuildingType::kSenator;
          });
      if (!preferred.empty()) return preferred;
      if (construct) {
        std::copy_if(shared.begin(), shared.end(),
                     std::back_inserter(preferred), [](Action action) {
                       const auto* canonical = generated::DecodeAction(action);
                       if (canonical == nullptr ||
                           canonical->kind !=
                               generated::ActionKind::kConstructBuilding) {
                         return false;
                       }
                       const generated::BuildingData& building =
                           generated::kBuildings[canonical->arguments[0] - 1];
                       return building.item.military == 0 &&
                              building.item.scientific_symbol == 0 &&
                              building.type !=
                                  generated::BuildingType::kSenator;
                     });
        if (!preferred.empty()) return preferred;
      }
      std::copy_if(shared.begin(), shared.end(), std::back_inserter(preferred),
                   [](Action action) {
                     const auto* canonical = generated::DecodeAction(action);
                     return canonical != nullptr &&
                            canonical->kind ==
                                generated::ActionKind::kDiscardBuilding;
                   });
      if (!preferred.empty()) return preferred;
    }
  }
  if (boundary == FixtureBoundary::kAgoraSenateEndgame) {
    const std::vector<Action> preferred = AgoraProgressActions(worlds);
    if (!preferred.empty()) return preferred;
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
                   if (canonical == nullptr || canonical->kind != mechanism) {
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
    const std::vector<Action> preferred =
        PrivateConspiracyProgressActions(*worlds.front());
    if (!preferred.empty()) return preferred;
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
  std::copy_if(
      actions.begin(), actions.end(), std::back_inserter(preserving),
      [&](Action action) { return PreservesWorldEquivalence(worlds, action); });
  return preserving;
}

std::vector<Action> PreservingActionsForPlayer(
    const std::vector<std::unique_ptr<DuelState>>& worlds,
    const std::vector<Action>& actions, Player player) {
  std::vector<Action> preserving;
  std::copy_if(actions.begin(), actions.end(), std::back_inserter(preserving),
               [&](Action action) {
                 auto left = CloneDuel(*worlds[0]);
                 auto right = CloneDuel(*worlds[1]);
                 left->ApplyAction(action);
                 right->ApplyAction(action);
                 return EquivalentForPlayer(*left, *right, player);
               });
  return preserving;
}

bool HasDirectInformationSplit(
    const std::vector<std::unique_ptr<DuelState>>& worlds, Player player) {
  SPIEL_CHECK_EQ(worlds.size(), 2);
  SPIEL_CHECK_EQ(worlds[0]->LegalActions(), worlds[1]->LegalActions());
  for (Action action : worlds[0]->LegalActions()) {
    const auto left = worlds[0]->Child(action);
    const auto right = worlds[1]->Child(action);
    if (left->InformationStateString(player) !=
        right->InformationStateString(player)) {
      return true;
    }
  }
  return false;
}

std::vector<WorldCandidate> ReachWorldCandidates(
    const std::shared_ptr<const Game>& game, FixtureBoundary boundary) {
  const std::int16_t required_wonder =
      boundary == FixtureBoundary::kPantheonPrivateSelection ? 16
      : boundary == FixtureBoundary::kAgoraSenateEndgame     ? 14
                                                             : 0;
  const RecordedSetup setup = RecordSetup(game, required_wonder);
  std::vector<WorldCandidate> candidates;
  if (boundary == FixtureBoundary::kPantheonPrivateSelection) {
    const auto wonder = ToMaterialIndex({MaterialKind::kWonder, 16});
    SPIEL_CHECK_TRUE(wonder.has_value());
    const Player viewer =
        DuelFixtureBuilder::Data(*setup.state).materials[*wonder].owner;
    SPIEL_CHECK_GE(viewer, 0);
    for (auto& worlds : BuildDivinityDeckPairs(game, setup)) {
      std::uint64_t chance_seed = setup.chance_seed;
      std::uint64_t action_seed = 1100000;
      while (
          std::none_of(worlds.begin(), worlds.end(),
                       [](const auto& world) { return world->IsTerminal(); }) &&
          EquivalentForPlayer(*worlds[0], *worlds[1], viewer)) {
        if (worlds.front()->IsChanceNode()) {
          const auto outcomes = worlds.front()->ChanceOutcomes();
          SPIEL_CHECK_FALSE(outcomes.empty());
          std::vector<Action> actions;
          for (const auto& [action, probability] : outcomes) {
            static_cast<void>(probability);
            actions.push_back(action);
          }
          actions = PreservingActionsForPlayer(worlds, actions, viewer);
          if (actions.empty()) break;
          const Action action = actions[Next(chance_seed) % actions.size()];
          for (auto& world : worlds) world->ApplyAction(action);
          continue;
        }
        if (std::all_of(worlds.begin(), worlds.end(),
                        [boundary](const auto& world) {
                          return MatchesBoundary(*world, boundary);
                        })) {
          SPIEL_CHECK_EQ(worlds[0]->CurrentPlayer(), viewer);
          SPIEL_CHECK_EQ(worlds[0]->LegalActions(), worlds[1]->LegalActions());
          if (!HasDirectInformationSplit(worlds, viewer)) break;
          candidates.push_back({CloneWorlds(worlds),
                                DraftCount(*worlds.front()),
                                worlds.front()->FullHistory().size()});
          return candidates;
        }
        const auto actions = PreservingActionsForPlayer(
            worlds, SharedProgressActions(worlds, boundary), viewer);
        if (actions.empty()) break;
        const Action action = actions[Next(action_seed) % actions.size()];
        for (auto& world : worlds) world->ApplyAction(action);
      }
    }
    return candidates;
  }
  const auto hidden_decrees = HiddenBoardDecrees(setup.outcomes);
  for (MaterialIndex included : hidden_decrees) {
    auto worlds = BuildDecreeWorlds(game, setup, included);
    std::uint64_t chance_seed = setup.chance_seed;
    std::uint64_t action_seed = 1100000;
    std::optional<WorldCandidate> latest;
    while (
        std::none_of(worlds.begin(), worlds.end(),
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
        WorldCandidate match{CloneWorlds(worlds), DraftCount(*worlds.front()),
                             worlds.front()->FullHistory().size()};
        if (boundary == FixtureBoundary::kAgoraSenateEndgame) {
          candidates.push_back(std::move(match));
        } else {
          latest = std::move(match);
        }
      }
      const auto actions =
          PreservingActions(worlds, SharedProgressActions(worlds, boundary));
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

std::size_t CountSubgameNodesBounded(const State& state, std::size_t limit) {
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

int PlayerZeroReturnMask(const State& state) {
  if (state.IsTerminal()) {
    const double value = state.Returns()[0];
    return value < 0 ? 1 : value > 0 ? 4 : 2;
  }
  int mask = 0;
  for (Action action : state.LegalActions()) {
    mask |= PlayerZeroReturnMask(*state.Child(action));
    if ((mask & 5) == 5) break;
  }
  return mask;
}

DuelSubgameWorldProvenance BuildProvenance(
    const std::shared_ptr<const Game>& underlying, const DuelState& state,
    std::vector<std::pair<std::string, std::string>> conditions) {
  DuelSubgameWorldProvenance provenance;
  provenance.replay_prefix = state.FullHistory();
  auto replay = ReplayPrefix(underlying, provenance.replay_prefix,
                             &provenance.log_chance_reach_probability);
  SPIEL_CHECK_EQ(replay->Serialize(), state.Serialize());
  provenance.public_action_prefix = PublicActionPrefix(*replay);
  provenance.chance_prefix = ChancePrefix(*replay);
  provenance.public_state_hash = BuildPublicStateHash(*replay);
  provenance.conditioning_variables = std::move(conditions);
  return provenance;
}

DuelSubgameFixture FinalizeFixture(
    const std::shared_ptr<const Game>& underlying,
    const WorldCandidate& candidate, const std::string& name,
    const std::string& boundary_description, const std::string& hidden_axis,
    const std::string& enumeration_rule, const GameParameters& params) {
  const std::vector<std::pair<std::string, std::string>> root_conditions{
      {"boundary", boundary_description},
      {"public_state_hash", BuildPublicStateHash(*candidate.worlds.front())},
      {"hidden_axis", hidden_axis},
      {"fixed_outside_axis", "true"},
      {"enumeration_rule", enumeration_rule},
      {"enumerated_worlds", std::to_string(candidate.worlds.size())},
      {"setup_seed", "100000"},
      {"progress_action_seed", "1100000"}};
  std::ostringstream root;
  root << "conditional-root-v1;boundary=" << boundary_description
       << ";public_state_hash=" << root_conditions[1].second
       << ";hidden_axis=" << hidden_axis
       << ";fixed_outside_axis=true;enumeration_rule=" << enumeration_rule
       << ";enumerated_worlds=" << candidate.worlds.size();
  std::vector<DuelSubgameWorldProvenance> provenance;
  provenance.reserve(candidate.worlds.size());
  for (std::size_t index = 0; index < candidate.worlds.size(); ++index) {
    auto conditions = root_conditions;
    conditions.push_back({"fixture", name});
    conditions.push_back({"conditional_root", root.str()});
    conditions.push_back({"world_index", std::to_string(index)});
    provenance.push_back(BuildProvenance(
        underlying, *candidate.worlds[index], std::move(conditions)));
  }
  const double max_log_probability =
      std::max_element(provenance.begin(), provenance.end(),
                       [](const auto& left, const auto& right) {
                         return left.log_chance_reach_probability <
                                right.log_chance_reach_probability;
                       })
          ->log_chance_reach_probability;
  double weight_sum = 0;
  std::vector<double> scaled_weights;
  scaled_weights.reserve(provenance.size());
  for (DuelSubgameWorldProvenance& entry : provenance) {
    entry.unnormalized_chance_reach_weight =
        std::exp(entry.log_chance_reach_probability);
    SPIEL_CHECK_GT(entry.unnormalized_chance_reach_weight, 0);
    scaled_weights.push_back(
        std::exp(entry.log_chance_reach_probability - max_log_probability));
    weight_sum += scaled_weights.back();
  }
  SPIEL_CHECK_GT(weight_sum, 0);
  std::vector<DuelSubgameWorld> worlds;
  worlds.reserve(candidate.worlds.size());
  for (std::size_t index = 0; index < candidate.worlds.size(); ++index) {
    worlds.push_back(
        {name + "_" + std::to_string(index),
         candidate.worlds[index]->Serialize(),
         scaled_weights[index] / weight_sum});
  }
  auto game = std::make_shared<DuelSubgame>(underlying, std::move(worlds),
                                            root.str(), params);
  DuelSubgameFixture fixture;
  fixture.name = name;
  fixture.game = std::move(game);
  fixture.node_count = fixture.game->CachedNodeCount();
  fixture.draft_count = candidate.draft_count;
  fixture.conditional_root = root.str();
  fixture.root_conditioning_variables = root_conditions;
  fixture.provenance = std::move(provenance);
  return fixture;
}

DuelSubgameFixture BuildWorldFixture(
    const std::shared_ptr<const Game>& underlying, FixtureBoundary boundary,
    std::string name, const GameParameters& params) {
  std::vector<WorldCandidate> candidates =
      ReachWorldCandidates(underlying, boundary);
  const std::string hidden_axis =
      boundary == FixtureBoundary::kPrivateConspiracy ? "hidden_decree"
      : boundary == FixtureBoundary::kPantheonPrivateSelection
          ? "future_divinity_deck_order"
          : "hidden_decree";
  std::optional<std::size_t> smallest_node_count;
  int return_mask_union = 0;
  for (const WorldCandidate& candidate : candidates) {
    std::size_t bounded_node_count = 1;
    for (const auto& world : candidate.worlds) {
      if (bounded_node_count > kNodeLimit) break;
      const std::size_t remaining = kNodeLimit - bounded_node_count;
      const std::size_t world_node_count =
          CountSubgameNodesBounded(*world, remaining);
      if (world_node_count > remaining) {
        bounded_node_count = kNodeLimit + 1;
        break;
      }
      bounded_node_count += world_node_count;
    }
    if (!smallest_node_count.has_value() ||
        bounded_node_count < *smallest_node_count) {
      smallest_node_count = bounded_node_count;
    }
    if (bounded_node_count > kNodeLimit) continue;
    const int return_mask = PlayerZeroReturnMask(*candidate.worlds.front());
    return_mask_union |= return_mask;
    if ((return_mask & 5) != 5) {
      continue;
    }
    std::string enumeration_rule;
    if (boundary == FixtureBoundary::kPantheonPrivateSelection) {
      enumeration_rule =
          "both_values_in_fixed_binary_future_divinity_order_domain";
    } else {
      enumeration_rule =
          "baseline_plus_all_10_excluded_decree_replacements_for_one_hidden_"
          "board_slot";
    }
    DuelSubgameFixture fixture = FinalizeFixture(
        underlying, candidate, name,
        "reachable_fixed_seed_public_boundary_for_" + name, hidden_axis,
        enumeration_rule, params);
    if (fixture.node_count <= kNodeLimit) return fixture;
  }
  SpielFatalError("No bounded world fixture for " + name + "; candidates=" +
                  std::to_string(candidates.size()) + "; smallest_nodes=" +
                  (smallest_node_count.has_value()
                       ? std::to_string(*smallest_node_count)
                       : "none") +
                  "; return_mask_union=" + std::to_string(return_mask_union));
}

bool OnlyMaterialKindDiffers(const DuelState& left, const DuelState& right,
                             MaterialKind kind) {
  const auto& left_materials = DuelFixtureBuilder::Data(left).materials;
  const auto& right_materials = DuelFixtureBuilder::Data(right).materials;
  SPIEL_CHECK_EQ(left_materials.size(), right_materials.size());
  bool differs = false;
  for (MaterialIndex material = 0; material < left_materials.size();
       ++material) {
    if (left_materials[material] == right_materials[material]) continue;
    const auto ref = ToMaterialRef(material);
    SPIEL_CHECK_TRUE(ref.has_value());
    if (ref->kind != kind) return false;
    differs = true;
  }
  return differs;
}

std::string MaterialDelta(const DuelState& left, const DuelState& right,
                          MaterialKind kind) {
  const auto& left_materials = DuelFixtureBuilder::Data(left).materials;
  const auto& right_materials = DuelFixtureBuilder::Data(right).materials;
  std::ostringstream delta;
  delta << "kind=" << static_cast<int>(kind) << ",ids=";
  bool first = true;
  for (MaterialIndex material = 0; material < left_materials.size();
       ++material) {
    if (left_materials[material] == right_materials[material]) continue;
    const auto ref = ToMaterialRef(material);
    SPIEL_CHECK_TRUE(ref.has_value());
    if (!first) delta << ':';
    delta << ref->id;
    first = false;
  }
  SPIEL_CHECK_FALSE(first);
  return delta.str();
}

std::unique_ptr<DuelState> ChildDuel(const DuelState& state, Action action) {
  auto child = state.Child(action);
  auto* duel = dynamic_cast<DuelState*>(child.release());
  SPIEL_CHECK_TRUE(duel != nullptr);
  return std::unique_ptr<DuelState>(duel);
}

std::vector<std::array<Action, 2>> ConspiracyRevealActions(
    const DuelState& left, const DuelState& right, Player viewer) {
  const std::vector<Action> right_actions = right.LegalActions();
  for (Action public_action : left.LegalActions()) {
    const auto* public_canonical = generated::DecodeAction(public_action);
    if (public_canonical == nullptr ||
        public_canonical->kind !=
            generated::ActionKind::kDiscardBuilding ||
        !std::binary_search(right_actions.begin(), right_actions.end(),
                            public_action)) {
      continue;
    }
    auto left_turn = ChildDuel(left, public_action);
    auto right_turn = ChildDuel(right, public_action);
    if (!EquivalentForPlayer(*left_turn, *right_turn, viewer) ||
        left_turn->CurrentPlayer() == viewer) {
      continue;
    }
    for (Action left_trigger : left_turn->LegalActions()) {
      const auto* left_canonical = generated::DecodeAction(left_trigger);
      if (left_canonical == nullptr ||
          left_canonical->kind !=
              generated::ActionKind::kTriggerConspiracy) {
        continue;
      }
      for (Action right_trigger : right_turn->LegalActions()) {
        const auto* right_canonical = generated::DecodeAction(right_trigger);
        if (right_canonical == nullptr ||
            right_canonical->kind !=
                generated::ActionKind::kTriggerConspiracy) {
          continue;
        }
        auto left_reveal = ChildDuel(*left_turn, left_trigger);
        auto right_reveal = ChildDuel(*right_turn, right_trigger);
        if (left_reveal->InformationStateString(viewer) !=
            right_reveal->InformationStateString(viewer)) {
          return {{public_action, public_action},
                  {left_trigger, right_trigger}};
        }
      }
    }
  }
  return {};
}

DuelCounterfactualPair FinalizeCounterfactual(
    const std::shared_ptr<const Game>& underlying, const DuelState& left,
    const DuelState& right, std::string hidden_axis, MaterialKind kind,
    std::vector<std::array<Action, 2>> reveal_actions) {
  SPIEL_CHECK_EQ(left.CurrentPlayer(), right.CurrentPlayer());
  const Player viewer = left.CurrentPlayer();
  SPIEL_CHECK_TRUE(viewer == 0 || viewer == 1);
  SPIEL_CHECK_TRUE(EquivalentForPlayer(left, right, viewer));
  SPIEL_CHECK_EQ(left.LegalActions(), right.LegalActions());
  SPIEL_CHECK_TRUE(OnlyMaterialKindDiffers(left, right, kind));
  SPIEL_CHECK_EQ(BuildPublicStateHash(left), BuildPublicStateHash(right));
  DuelCounterfactualPair pair;
  pair.hidden_axis = std::move(hidden_axis);
  pair.hidden_material_kind = kind;
  pair.viewer = viewer;
  pair.serialized_states = {left.Serialize(), right.Serialize()};
  pair.reveal_actions = std::move(reveal_actions);
  const std::string delta = MaterialDelta(left, right, kind);
  pair.provenance = {BuildProvenance(underlying, left,
                                     {{"counterfactual_axis", pair.hidden_axis},
                                      {"counterfactual_side", "left"},
                                      {"hidden_delta", delta},
                                      {"setup_seed", "100000"},
                                      {"progress_action_seed", "1100000"}}),
                     BuildProvenance(underlying, right,
                                     {{"counterfactual_axis", pair.hidden_axis},
                                      {"counterfactual_side", "right"},
                                      {"hidden_delta", delta},
                                      {"setup_seed", "100000"},
                                      {"progress_action_seed", "1100000"}})};
  for (auto& provenance : pair.provenance) {
    provenance.unnormalized_chance_reach_weight =
        std::exp(provenance.log_chance_reach_probability);
    SPIEL_CHECK_GT(provenance.unnormalized_chance_reach_weight, 0);
  }
  auto left_reveal = CloneDuel(left);
  auto right_reveal = CloneDuel(right);
  std::ostringstream witness;
  witness << "player=" << viewer << ",depth=" << pair.reveal_actions.size()
          << ",via=";
  for (std::size_t index = 0; index < pair.reveal_actions.size(); ++index) {
    if (index > 0) witness << '|';
    const auto actions = pair.reveal_actions[index];
    witness << left_reveal->ActionToString(left_reveal->CurrentPlayer(),
                                           actions[0]);
    if (actions[0] != actions[1]) {
      witness << '/'
              << right_reveal->ActionToString(right_reveal->CurrentPlayer(),
                                              actions[1]);
    }
    left_reveal->ApplyAction(actions[0]);
    right_reveal->ApplyAction(actions[1]);
  }
  SPIEL_CHECK_NE(left_reveal->InformationStateString(viewer),
                 right_reveal->InformationStateString(viewer));
  witness << ",left=" << std::hex
          << StableHash(left_reveal->InformationStateString(viewer))
          << ",right="
          << StableHash(right_reveal->InformationStateString(viewer));
  pair.reveal_witness = witness.str();
  return pair;
}

DuelCounterfactualPair FindRootCounterfactual(
    const std::shared_ptr<const Game>& underlying,
    const DuelSubgameFixture& fixture, std::string hidden_axis,
    MaterialKind kind, bool require_opponent_private) {
  for (std::size_t left_index = 0;
       left_index < fixture.game->Worlds().size(); ++left_index) {
    const auto* left = dynamic_cast<const DuelState*>(
        fixture.game->WorldState(left_index).get());
    SPIEL_CHECK_TRUE(left != nullptr);
    for (std::size_t right_index = left_index + 1;
         right_index < fixture.game->Worlds().size(); ++right_index) {
      const auto* right = dynamic_cast<const DuelState*>(
          fixture.game->WorldState(right_index).get());
      SPIEL_CHECK_TRUE(right != nullptr);
      const Player viewer = left->CurrentPlayer();
      if (left->LegalActions() != right->LegalActions() ||
          !EquivalentForPlayer(*left, *right, viewer) ||
          !OnlyMaterialKindDiffers(*left, *right, kind) ||
          BuildPublicStateHash(*left) != BuildPublicStateHash(*right) ||
          (require_opponent_private &&
           left->InformationStateString(1 - viewer) ==
               right->InformationStateString(1 - viewer))) {
        continue;
      }
      for (Action action : left->LegalActions()) {
        auto left_child = ChildDuel(*left, action);
        auto right_child = ChildDuel(*right, action);
        if (left_child->InformationStateString(viewer) !=
            right_child->InformationStateString(viewer)) {
          return FinalizeCounterfactual(
              underlying, *left, *right, std::move(hidden_axis), kind,
              {{action, action}});
        }
      }
    }
  }
  SpielFatalError("No root counterfactual pair for " + hidden_axis);
}

Action SwapConspiracyAction(Action action, std::int16_t left_id,
                            std::int16_t right_id) {
  const auto* decoded = generated::DecodeAction(action);
  if (decoded == nullptr) return action;
  generated::CanonicalAction canonical = *decoded;
  std::int16_t* conspiracy_id = nullptr;
  if (canonical.kind == generated::ActionKind::kPrepareConspiracy) {
    conspiracy_id = &canonical.arguments[1];
  } else if (canonical.kind == generated::ActionKind::kTriggerConspiracy ||
             canonical.kind == generated::ActionKind::kChooseConspiracy) {
    conspiracy_id = &canonical.arguments[0];
  }
  if (conspiracy_id == nullptr) return action;
  if (*conspiracy_id == left_id) {
    *conspiracy_id = right_id;
  } else if (*conspiracy_id == right_id) {
    *conspiracy_id = left_id;
  } else {
    return action;
  }
  const auto swapped = generated::EncodeAction(canonical);
  SPIEL_CHECK_TRUE(swapped.has_value());
  return *swapped;
}

std::unique_ptr<DuelState> ReplayWithConspiracySwap(
    const std::shared_ptr<const Game>& underlying,
    const std::vector<State::PlayerAction>& prefix, MaterialIndex left_material,
    MaterialIndex right_material) {
  const auto left_ref = ToMaterialRef(left_material);
  const auto right_ref = ToMaterialRef(right_material);
  SPIEL_CHECK_TRUE(left_ref.has_value());
  SPIEL_CHECK_TRUE(right_ref.has_value());
  SPIEL_CHECK_TRUE(left_ref->kind == MaterialKind::kConspiracy);
  SPIEL_CHECK_TRUE(right_ref->kind == MaterialKind::kConspiracy);
  auto baseline =
      DuelFixtureBuilder::NewInitialStateWithChanceLedger(underlying);
  auto variant =
      DuelFixtureBuilder::NewInitialStateWithChanceLedger(underlying);
  for (const State::PlayerAction& entry : prefix) {
    SPIEL_CHECK_EQ(baseline->CurrentPlayer(), entry.player);
    SPIEL_CHECK_EQ(variant->CurrentPlayer(), entry.player);
    Action variant_action = entry.action;
    if (entry.player == kChancePlayerId) {
      const auto baseline_descriptor = baseline->CurrentChanceDescriptor();
      const auto variant_descriptor = variant->CurrentChanceDescriptor();
      SPIEL_CHECK_TRUE(baseline_descriptor.has_value());
      SPIEL_CHECK_TRUE(variant_descriptor.has_value());
      SPIEL_CHECK_LT(entry.action,
                     baseline_descriptor->sorted_material_ids.size());
      MaterialIndex desired =
          baseline_descriptor->sorted_material_ids[entry.action];
      if (baseline_descriptor->scope == ChanceScope::kSetupConspiracyDeck) {
        if (desired == left_material) {
          desired = right_material;
        } else if (desired == right_material) {
          desired = left_material;
        }
      }
      const auto selected =
          std::find(variant_descriptor->sorted_material_ids.begin(),
                    variant_descriptor->sorted_material_ids.end(), desired);
      SPIEL_CHECK_TRUE(selected !=
                       variant_descriptor->sorted_material_ids.end());
      variant_action =
          selected - variant_descriptor->sorted_material_ids.begin();
    } else {
      variant_action =
          SwapConspiracyAction(entry.action, left_ref->id, right_ref->id);
    }
    baseline->ApplyAction(entry.action);
    variant->ApplyAction(variant_action);
  }
  return variant;
}

DuelCounterfactualPair BuildOpponentConspiracyCounterfactual(
    const std::shared_ptr<const Game>& underlying,
    const DuelSubgameFixture& fixture) {
  const auto* root =
      dynamic_cast<const DuelState*>(fixture.game->WorldState(0).get());
  SPIEL_CHECK_TRUE(root != nullptr);
  const std::vector<State::PlayerAction> history = root->FullHistory();
  std::size_t prepare_actions = 0;
  std::size_t replacements = 0;
  for (std::size_t history_index = 0; history_index < history.size();
       ++history_index) {
    const State::PlayerAction entry = history[history_index];
    if (entry.player < 0) continue;
    const auto* prepared = generated::DecodeAction(entry.action);
    if (prepared == nullptr ||
        prepared->kind != generated::ActionKind::kPrepareConspiracy) {
      continue;
    }
    ++prepare_actions;
    const std::vector<State::PlayerAction> prefix(
        history.begin(), history.begin() + history_index);
    auto before = ReplayPrefix(underlying, prefix, nullptr);
    SPIEL_CHECK_EQ(before->CurrentPlayer(), entry.player);
    const MaterialIndex selected =
        *ToMaterialIndex({MaterialKind::kConspiracy, prepared->arguments[1]});
    for (std::int16_t id = 1; id <= generated::kConspiracies.size(); ++id) {
      const MaterialIndex replacement =
          *ToMaterialIndex({MaterialKind::kConspiracy, id});
      if (replacement == selected ||
          DuelFixtureBuilder::Data(*before).materials[replacement].zone !=
              Zone::kDeck) {
        continue;
      }
      ++replacements;
      auto left = CloneDuel(*before);
      auto right =
          ReplayWithConspiracySwap(underlying, prefix, selected, replacement);
      left->ApplyAction(entry.action);
      const Action alternative =
          SwapConspiracyAction(entry.action, prepared->arguments[1], id);
      const std::vector<Action> right_legal = right->LegalActions();
      if (!std::binary_search(right_legal.begin(), right_legal.end(),
                              alternative)) {
        continue;
      }
      right->ApplyAction(alternative);
      const Player viewer = 1 - entry.player;
      for (int step = 0; step < 8 && left->CurrentPlayer() != viewer; ++step) {
        if (left->CurrentPlayer() != right->CurrentPlayer() ||
            !EquivalentForPlayer(*left, *right, viewer)) {
          break;
        }
        const std::vector<Action> left_actions = left->LegalActions();
        const std::vector<Action> right_actions = right->LegalActions();
        const auto common = std::find_if(
            left_actions.begin(), left_actions.end(), [&](Action action) {
              return std::binary_search(right_actions.begin(),
                                        right_actions.end(), action);
            });
        if (common == left_actions.end()) break;
        left->ApplyAction(*common);
        right->ApplyAction(*common);
      }
      if (left->CurrentPlayer() != viewer || right->CurrentPlayer() != viewer ||
          left->LegalActions() != right->LegalActions() ||
          !EquivalentForPlayer(*left, *right, viewer) ||
          !OnlyMaterialKindDiffers(*left, *right, MaterialKind::kConspiracy) ||
          BuildPublicStateHash(*left) != BuildPublicStateHash(*right)) {
        continue;
      }
      auto reveal_actions = ConspiracyRevealActions(*left, *right, viewer);
      if (!reveal_actions.empty()) {
        return FinalizeCounterfactual(
            underlying, *left, *right, "opponent_private_conspiracy",
            MaterialKind::kConspiracy, std::move(reveal_actions));
      }
    }
  }
  SpielFatalError("No opponent conspiracy counterfactual; prepare_actions=" +
                  std::to_string(prepare_actions) +
                  "; replacements=" + std::to_string(replacements));
}

DuelCounterfactualPair BuildFutureDivinityOrderCounterfactual(
    const std::shared_ptr<const Game>& underlying) {
  const RecordedSetup setup = RecordSetup(underlying);
  for (auto& worlds : BuildDivinityDeckPairs(underlying, setup)) {
    std::uint64_t chance_seed = setup.chance_seed;
    std::uint64_t action_seed = 1200000;
    for (int step = 0;
         step < 200 && EquivalentForBothPlayersLight(*worlds[0], *worlds[1]) &&
         !worlds[0]->IsTerminal();
         ++step) {
      std::vector<Action> actions;
      if (worlds[0]->IsChanceNode()) {
        for (const auto& [action, probability] : worlds[0]->ChanceOutcomes()) {
          static_cast<void>(probability);
          actions.push_back(action);
        }
      } else {
        actions = SharedProgressActions(
            worlds, FixtureBoundary::kPantheonPrivateSelection);
      }
      const std::vector<Action> right_legal = worlds[1]->LegalActions();
      std::erase_if(actions, [&](Action action) {
        return !std::binary_search(right_legal.begin(), right_legal.end(),
                                   action);
      });
      if (actions.empty()) break;
      const Action action =
          actions[(worlds[0]->IsChanceNode() ? Next(chance_seed)
                                             : Next(action_seed)) %
                  actions.size()];
      auto hidden = CloneWorlds(worlds);
      for (auto& world : worlds) world->ApplyAction(action);
      for (Player player = 0; player < 2; ++player) {
        if (hidden[0]->CurrentPlayer() == player &&
            hidden[0]->LegalActions() == hidden[1]->LegalActions() &&
            hidden[0]->InformationStateString(player) ==
                hidden[1]->InformationStateString(player) &&
            worlds[0]->InformationStateString(player) !=
                worlds[1]->InformationStateString(player)) {
          return FinalizeCounterfactual(
              underlying, *hidden[0], *hidden[1], "future_divinity_deck_order",
              MaterialKind::kDivinity, {{action, action}});
        }
      }
    }
  }
  SpielFatalError("No future divinity order counterfactual pair");
}

DuelContractPrefixEvidence FinalizeContractPrefix(
    const std::shared_ptr<const Game>& underlying, std::string contract,
    const DuelState& state,
    std::vector<std::pair<std::string, std::string>> conditions) {
  conditions.push_back({"wonder_contract", contract});
  DuelContractPrefixEvidence evidence;
  evidence.contract = std::move(contract);
  evidence.boundary = DuelFixtureBuilder::Data(state).current.kind;
  evidence.serialized_state = state.Serialize();
  evidence.provenance =
      BuildProvenance(underlying, state, std::move(conditions));
  evidence.provenance.unnormalized_chance_reach_weight =
      std::exp(evidence.provenance.log_chance_reach_probability);
  SPIEL_CHECK_GT(evidence.provenance.unnormalized_chance_reach_weight, 0);
  return evidence;
}

std::unique_ptr<DuelState> FindContractBoundary(
    const std::shared_ptr<const Game>& underlying,
    const std::vector<State::PlayerAction>& history, NodeKind boundary,
    MaterialRef source) {
  auto replay = DuelFixtureBuilder::NewInitialStateWithChanceLedger(underlying);
  for (const State::PlayerAction& entry : history) {
    const DuelStateData& data = DuelFixtureBuilder::Data(*replay);
    const auto material = DecodeMaterialNodeSource(data.current.source);
    if (data.current.kind == boundary && material.has_value() &&
        ToMaterialRef(*material) == source) {
      return replay;
    }
    SPIEL_CHECK_EQ(replay->CurrentPlayer(), entry.player);
    replay->ApplyAction(entry.action);
  }
  SpielFatalError("No contract boundary in replay history");
}

DuelContractPrefixEvidence BuildCuriaContractPrefix(
    const std::shared_ptr<const Game>& underlying) {
  const RecordedSetup setup = RecordSetup(underlying, 13);
  auto state = FindContractBoundary(underlying, setup.state->FullHistory(),
                                    NodeKind::kChooseConspiracy,
                                    {MaterialKind::kWonder, 13});
  return FinalizeContractPrefix(
      underlying, "W13", *state,
      {{"contract_boundary", "private_conspiracy_candidates"},
       {"setup_seed", "100000"}});
}

DuelContractPrefixEvidence BuildGreatLibraryContractPrefix(
    const std::shared_ptr<const Game>& underlying) {
  RecordedSetup setup = RecordSetup(underlying, 6);
  const auto wonder = ToMaterialIndex({MaterialKind::kWonder, 6});
  SPIEL_CHECK_TRUE(wonder.has_value());
  const Player owner =
      DuelFixtureBuilder::Data(*setup.state).materials[*wonder].owner;
  SPIEL_CHECK_TRUE(owner == 0 || owner == 1);
  std::uint64_t chance_seed = setup.chance_seed;
  for (int step = 0; step < 1000 && !setup.state->IsTerminal(); ++step) {
    const DuelStateData& data = DuelFixtureBuilder::Data(*setup.state);
    if (data.current.kind == NodeKind::kChooseProgressTokenFromBox &&
        DecodeMaterialNodeSource(data.current.source) == wonder) {
      return FinalizeContractPrefix(
          underlying, "W06", *setup.state,
          {{"contract_boundary", "private_progress_candidates"},
           {"setup_seed", "100000"},
           {"contract_action_seed", "1300000"}});
    }
    const std::vector<Action> actions = setup.state->LegalActions();
    SPIEL_CHECK_FALSE(actions.empty());
    Action selected = actions.front();
    if (setup.state->IsChanceNode()) {
      selected = actions[Next(chance_seed) % actions.size()];
    } else if (data.current.kind == NodeKind::kPlayerTurn) {
      const auto construct =
          std::find_if(actions.begin(), actions.end(), [&](Action action) {
            const auto* canonical = generated::DecodeAction(action);
            return data.current.actor == owner && canonical != nullptr &&
                   canonical->kind == generated::ActionKind::kConstructWonder &&
                   canonical->arguments[1] == 6;
          });
      if (construct != actions.end()) {
        selected = *construct;
      } else {
        const auto discard =
            std::find_if(actions.begin(), actions.end(), [](Action action) {
              const auto* canonical = generated::DecodeAction(action);
              return canonical != nullptr &&
                     canonical->kind == generated::ActionKind::kDiscardBuilding;
            });
        if (discard != actions.end()) selected = *discard;
      }
    }
    setup.state->ApplyAction(selected);
  }
  SpielFatalError("No reachable W06 private selection boundary");
}

std::vector<DuelContractPrefixEvidence> BuildWonderContractPrefixes(
    const std::shared_ptr<const Game>& underlying,
    const DuelSubgameFixture& pantheon) {
  const auto* divine_theater =
      dynamic_cast<const DuelState*>(pantheon.game->WorldState(0).get());
  SPIEL_CHECK_TRUE(divine_theater != nullptr);
  std::vector<DuelContractPrefixEvidence> evidence;
  evidence.push_back(BuildGreatLibraryContractPrefix(underlying));
  evidence.push_back(BuildCuriaContractPrefix(underlying));
  evidence.push_back(FinalizeContractPrefix(
      underlying, "W16", *divine_theater,
      {{"contract_boundary", "public_divinity_deck_choice"},
       {"setup_seed", "100000"},
       {"progress_action_seed", "1100000"}}));
  return evidence;
}

WorldCandidate ReachLateAgeThreeWorlds(
    const std::shared_ptr<const Game>& game) {
  const RecordedSetup setup = RecordSetup(game);
  WorldCandidate best;
  best.draft_count = 1000;
  for (MaterialIndex included : IncludedAgeThreeBuildings(setup.outcomes)) {
    auto worlds = BuildCompatibleWorlds(game, setup, included);
    while (
        std::none_of(worlds.begin(), worlds.end(),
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

}

std::size_t CountSubgameNodes(const State& state, std::size_t limit) {
  SPIEL_CHECK_GT(limit, 0);
  return CountSubgameNodesBounded(state, limit);
}

DuelSubgameFixture BuildAgeThreeHiddenBuildingFixture(
    const std::shared_ptr<const Game>& underlying, GameParameters params) {
  WorldCandidate candidate = ReachLateAgeThreeWorlds(underlying);
  DuelSubgameFixture fixture =
      FinalizeFixture(underlying, candidate, "age_three_hidden_building",
                      "reachable_age_3_boundary_with_five_draft_cards",
                      "unrevealed_age_three_building",
                      "baseline_plus_all_3_excluded_age_3_building_"
                      "replacements_for_one_hidden_draft_slot",
                      params);
  fixture.counterfactuals.push_back(
      FindRootCounterfactual(underlying, fixture, "unrevealed_building",
                             MaterialKind::kBuilding, false));
  return fixture;
}

DuelSubgameFixture BuildPrivateConspiracyFixture(
    const std::shared_ptr<const Game>& underlying, GameParameters params) {
  DuelSubgameFixture fixture = BuildWorldFixture(
      underlying, FixtureBoundary::kPrivateConspiracy, "private_conspiracy",
      params);
  fixture.counterfactuals.push_back(
      BuildOpponentConspiracyCounterfactual(underlying, fixture));
  return fixture;
}

DuelSubgameFixture BuildPantheonPrivateSelectionFixture(
    const std::shared_ptr<const Game>& underlying, GameParameters params) {
  DuelSubgameFixture fixture =
      BuildWorldFixture(underlying, FixtureBoundary::kPantheonPrivateSelection,
                        "pantheon_private_selection", params);
  fixture.counterfactuals.push_back(FindRootCounterfactual(
      underlying, fixture, "opponent_private_divinity_candidates",
      MaterialKind::kDivinity, true));
  fixture.counterfactuals.push_back(
      BuildFutureDivinityOrderCounterfactual(underlying));
  fixture.contract_prefixes = BuildWonderContractPrefixes(underlying, fixture);
  return fixture;
}

DuelSubgameFixture BuildAgoraSenateEndgameFixture(
    const std::shared_ptr<const Game>& underlying, GameParameters params) {
  DuelSubgameFixture fixture = BuildWorldFixture(
      underlying, FixtureBoundary::kAgoraSenateEndgame, "agora_senate_endgame",
      params);
  fixture.counterfactuals.push_back(FindRootCounterfactual(
      underlying, fixture, "unrevealed_decree", MaterialKind::kDecree, false));
  return fixture;
}

std::unique_ptr<DuelState> ReplayFixtureWorld(
    const std::shared_ptr<const Game>& underlying,
    const DuelSubgameWorldProvenance& provenance) {
  double log_probability = 0;
  auto replay =
      ReplayPrefix(underlying, provenance.replay_prefix, &log_probability);
  SPIEL_CHECK_LE(
      std::abs(log_probability - provenance.log_chance_reach_probability),
      1e-12);
  SPIEL_CHECK_TRUE(ChancePrefix(*replay) == provenance.chance_prefix);
  return replay;
}

std::string PublicStateHash(const DuelState& state) {
  return BuildPublicStateHash(state);
}

}
