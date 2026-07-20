#include "cpp/testing/duel_subgame.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <memory>
#include <numeric>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "cpp/generated/action_registry.h"
#include "cpp/testing/duel_subgame_fixtures.h"
#include "open_spiel/policy.h"
#include "open_spiel/spiel.h"
#include "open_spiel/spiel_utils.h"

namespace open_spiel::seven_wonders_duel::testing {
namespace {

const GameType kSubgameType = [] {
  GameType type{
      "seven_wonders_duel_subgame",
      "7 Wonders Duel information-closed subgame",
      GameType::Dynamics::kSequential,
      GameType::ChanceMode::kExplicitStochastic,
      GameType::Information::kImperfectInformation,
      GameType::Utility::kZeroSum,
      GameType::RewardModel::kTerminal,
      2,
      2,
      true,
      true,
      true,
      true,
      {{"fixture",
        GameParameter(GameParameter::Type::kString, true)}}};
  type.default_loadable = false;
  type.is_concrete = false;
  return type;
}();

std::shared_ptr<const Game> Factory(const GameParameters& params) {
  const std::string fixture = params.at("fixture").string_value();
  const auto underlying = LoadGame("seven_wonders_duel");
  if (fixture == "age_three_hidden_building") {
    return BuildAgeThreeHiddenBuildingFixture(underlying, params).game;
  }
  if (fixture == "private_conspiracy") {
    return BuildPrivateConspiracyFixture(underlying, params).game;
  }
  if (fixture == "pantheon_private_selection") {
    return BuildPantheonPrivateSelectionFixture(underlying, params).game;
  }
  if (fixture == "agora_senate_endgame") {
    return BuildAgoraSenateEndgameFixture(underlying, params).game;
  }
  SpielFatalError("Unknown Duel subgame fixture: " + fixture);
}

REGISTER_SPIEL_GAME(kSubgameType, Factory);

std::string StableHash(std::string_view value) {
  std::uint64_t hash = 1469598103934665603ULL;
  for (unsigned char byte : value) {
    hash ^= byte;
    hash *= 1099511628211ULL;
  }
  std::ostringstream output;
  output << std::hex << std::setfill('0') << std::setw(16) << hash;
  return output.str();
}

std::vector<std::string> CanonicalMeanings(const DuelSubgameCachedNode& node) {
  std::vector<std::string> meanings;
  meanings.reserve(node.legal_actions.size());
  for (Action action : node.legal_actions) {
    const generated::CanonicalAction* canonical =
        generated::DecodeAction(action);
    if (canonical == nullptr) {
      meanings.push_back(
          node.prototype->ActionToString(node.current_player, action));
    } else {
      meanings.emplace_back(generated::ActionToString(action));
    }
  }
  return meanings;
}

std::string RevealWitnessFromPair(const DuelSubgame& game, std::size_t left,
                                  std::size_t right, Player player,
                                  std::size_t depth) {
  const DuelSubgameCachedNode& left_node = game.CachedNode(left);
  const DuelSubgameCachedNode& right_node = game.CachedNode(right);
  const std::string left_information =
      left_node.prototype->InformationStateString(player);
  const std::string right_information =
      right_node.prototype->InformationStateString(player);
  if (left_information != right_information) {
    return "player=" + std::to_string(player) +
           ",depth=" + std::to_string(depth) +
           ",left=" + StableHash(left_information) +
           ",right=" + StableHash(right_information);
  }
  if (left_node.current_player == kTerminalPlayerId ||
      right_node.current_player == kTerminalPlayerId) {
    return {};
  }
  SPIEL_CHECK_EQ(left_node.current_player, right_node.current_player);
  SPIEL_CHECK_EQ(left_node.legal_actions, right_node.legal_actions);
  for (std::size_t action_index = 0;
       action_index < left_node.legal_actions.size(); ++action_index) {
    const std::string witness = RevealWitnessFromPair(
        game, left_node.children[action_index],
        right_node.children[action_index], player, depth + 1);
    if (!witness.empty()) {
      if (witness.find(",via=") != std::string::npos) return witness;
      return witness + ",via=" +
             left_node.prototype->ActionToString(
                 left_node.current_player,
                 left_node.legal_actions[action_index]);
    }
  }
  return {};
}

std::string FindRevealWitness(const DuelSubgame& game,
                              const std::vector<std::size_t>& group,
                              Player player) {
  for (std::size_t left = 0; left < group.size(); ++left) {
    const DuelSubgameCachedNode& left_node = game.CachedNode(group[left]);
    for (std::size_t right = left + 1; right < group.size(); ++right) {
      const DuelSubgameCachedNode& right_node = game.CachedNode(group[right]);
      if (left_node.prototype->Serialize() ==
          right_node.prototype->Serialize()) {
        continue;
      }
      const std::string witness =
          RevealWitnessFromPair(game, group[left], group[right], player, 0);
      if (!witness.empty()) return witness;
    }
  }
  return {};
}

class DuelSubgameState final : public State {
 public:
  explicit DuelSubgameState(std::shared_ptr<const DuelSubgame> game)
      : State(game), game_(std::move(game)) {}

  DuelSubgameState(const DuelSubgameState& other)
      : State(other), game_(other.game_), node_(other.node_) {}

  Player CurrentPlayer() const override {
    return Node().current_player;
  }

  std::vector<Action> LegalActions() const override {
    return Node().legal_actions;
  }

  ActionsAndProbs ChanceOutcomes() const override {
    return Node().chance_outcomes;
  }

  std::string ActionToString(Player player, Action action) const override {
    if (node_ != 0) return Node().prototype->ActionToString(player, action);
    SPIEL_CHECK_GE(action, 0);
    SPIEL_CHECK_LT(action, game_->Worlds().size());
    return game_->Worlds()[action].label;
  }

  std::string ToString() const override {
    return node_ == 0 ? "duel_subgame:root"
                      : "duel_subgame:node=" + std::to_string(node_);
  }

  bool IsTerminal() const override {
    return Node().current_player == kTerminalPlayerId;
  }

  std::vector<double> Returns() const override {
    return Node().returns;
  }

  std::unique_ptr<State> Clone() const override {
    return std::make_unique<DuelSubgameState>(*this);
  }

  std::string ObservationString(Player player) const override {
    SPIEL_CHECK_GE(player, 0);
    SPIEL_CHECK_LT(player, 2);
    return node_ == 0
               ? "duel_subgame:root:player=" + std::to_string(player)
               : Node().prototype->ObservationString(player);
  }

  void ObservationTensor(Player player,
                         absl::Span<float> values) const override {
    SPIEL_CHECK_GE(player, 0);
    SPIEL_CHECK_LT(player, 2);
    if (node_ == 0) {
      std::fill(values.begin(), values.end(), 0);
    } else {
      Node().prototype->ObservationTensor(player, values);
    }
  }

  std::string InformationStateString(Player player) const override {
    SPIEL_CHECK_GE(player, 0);
    SPIEL_CHECK_LT(player, 2);
    return Node().information_states[player];
  }

  void InformationStateTensor(Player player,
                              absl::Span<float> values) const override {
    SPIEL_CHECK_GE(player, 0);
    SPIEL_CHECK_LT(player, 2);
    if (node_ == 0) {
      std::fill(values.begin(), values.end(), 0);
    } else {
      Node().prototype->InformationStateTensor(player, values);
    }
  }

 private:
  void DoApplyAction(Action action) override {
    const auto selected = std::lower_bound(
        Node().legal_actions.begin(), Node().legal_actions.end(), action);
    SPIEL_CHECK_TRUE(selected != Node().legal_actions.end());
    SPIEL_CHECK_EQ(*selected, action);
    const std::size_t index = selected - Node().legal_actions.begin();
    SPIEL_CHECK_LT(index, Node().children.size());
    node_ = Node().children[index];
  }

  const DuelSubgameCachedNode& Node() const {
    return game_->CachedNode(node_);
  }

  std::shared_ptr<const DuelSubgame> game_;
  std::size_t node_ = 0;
};

}

DuelSubgame::DuelSubgame(std::shared_ptr<const Game> underlying,
                         std::vector<DuelSubgameWorld> worlds,
                         std::string conditional_root, GameParameters params)
    : Game(kSubgameType, std::move(params)),
      underlying_(std::move(underlying)),
      worlds_(std::move(worlds)),
      conditional_root_(std::move(conditional_root)) {
  SPIEL_CHECK_TRUE(underlying_ != nullptr);
  SPIEL_CHECK_GE(worlds_.size(), 2);
  SPIEL_CHECK_FALSE(conditional_root_.empty());
  double probability_sum = 0;
  std::unordered_map<std::string, std::vector<Action>> legal_actions;
  std::optional<Player> current_player;
  for (const DuelSubgameWorld& world : worlds_) {
    SPIEL_CHECK_FALSE(world.label.empty());
    SPIEL_CHECK_GT(world.probability, 0);
    probability_sum += world.probability;
    auto state = underlying_->DeserializeState(world.serialized_state);
    SPIEL_CHECK_FALSE(state->IsTerminal());
    SPIEL_CHECK_GE(state->CurrentPlayer(), 0);
    if (!current_player.has_value()) current_player = state->CurrentPlayer();
    SPIEL_CHECK_EQ(state->CurrentPlayer(), *current_player);
    const std::string information =
        state->InformationStateString(state->CurrentPlayer());
    const auto [entry, inserted] =
        legal_actions.emplace(information, state->LegalActions());
    if (!inserted) SPIEL_CHECK_EQ(entry->second, state->LegalActions());
    world_information_states_.push_back(
        {state->InformationStateString(0),
         state->InformationStateString(1)});
    world_prototypes_.push_back(
        std::shared_ptr<const State>(state.release()));
  }
  SPIEL_CHECK_LE(std::abs(probability_sum - 1), 1e-12);

  DuelSubgameCachedNode root;
  root.current_player = kChancePlayerId;
  root.legal_actions.resize(worlds_.size());
  std::iota(root.legal_actions.begin(), root.legal_actions.end(), 0);
  root.returns = {0, 0};
  root.information_states = {"duel_subgame:root:player=0",
                             "duel_subgame:root:player=1"};
  for (std::size_t index = 0; index < worlds_.size(); ++index) {
    root.chance_outcomes.push_back(
        {static_cast<Action>(index), worlds_[index].probability});
  }
  cached_nodes_.push_back(std::move(root));
  for (const auto& prototype : world_prototypes_) {
    const std::size_t child = BuildCachedTree(prototype);
    cached_nodes_[0].children.push_back(child);
  }
}

std::string DuelSubgame::CompactInformationState(
    Player player, const std::string& information) {
  SPIEL_CHECK_GE(player, 0);
  SPIEL_CHECK_LT(player, 2);
  auto& ids = information_state_ids_[player];
  const auto found = ids.find(information);
  std::size_t id;
  if (found == ids.end()) {
    id = ids.size();
    ids.emplace(information, id);
  } else {
    id = found->second;
  }
  return "duel_subgame:player=" + std::to_string(player) +
         ":information=" + std::to_string(id);
}

std::size_t DuelSubgame::BuildCachedTree(
    std::shared_ptr<const State> state) {
  DuelSubgameCachedNode node;
  node.current_player = state->CurrentPlayer();
  node.legal_actions = state->LegalActions();
  if (state->IsChanceNode()) node.chance_outcomes = state->ChanceOutcomes();
  node.returns = state->IsTerminal() ? state->Returns()
                                     : std::vector<double>{0, 0};
  for (Player player = 0; player < 2; ++player) {
    node.information_states[player] = CompactInformationState(
        player, state->InformationStateString(player));
  }
  node.prototype = std::move(state);
  const std::size_t index = cached_nodes_.size();
  cached_nodes_.push_back(std::move(node));
  std::vector<std::size_t> children;
  const std::vector<Action> actions = cached_nodes_[index].legal_actions;
  children.reserve(actions.size());
  for (Action action : actions) {
    std::unique_ptr<State> child =
        cached_nodes_[index].prototype->Child(action);
    children.push_back(BuildCachedTree(
        std::shared_ptr<const State>(std::move(child))));
  }
  cached_nodes_[index].children = std::move(children);
  return index;
}

int DuelSubgame::NumDistinctActions() const {
  return underlying_->NumDistinctActions();
}

std::unique_ptr<State> DuelSubgame::NewInitialState() const {
  const auto self = std::dynamic_pointer_cast<const DuelSubgame>(
      shared_from_this());
  SPIEL_CHECK_TRUE(self != nullptr);
  return std::make_unique<DuelSubgameState>(self);
}

int DuelSubgame::NumPlayers() const { return underlying_->NumPlayers(); }
double DuelSubgame::MinUtility() const { return underlying_->MinUtility(); }
double DuelSubgame::MaxUtility() const { return underlying_->MaxUtility(); }
absl::optional<double> DuelSubgame::UtilitySum() const {
  return underlying_->UtilitySum();
}
int DuelSubgame::MaxGameLength() const {
  return underlying_->MaxGameLength();
}
int DuelSubgame::MaxChanceNodesInHistory() const {
  return underlying_->MaxChanceNodesInHistory() + 1;
}
int DuelSubgame::MaxChanceOutcomes() const {
  return std::max(underlying_->MaxChanceOutcomes(),
                  static_cast<int>(worlds_.size()));
}
std::vector<int> DuelSubgame::ObservationTensorShape() const {
  return underlying_->ObservationTensorShape();
}
std::vector<int> DuelSubgame::InformationStateTensorShape() const {
  return underlying_->InformationStateTensorShape();
}
const std::shared_ptr<const Game>& DuelSubgame::Underlying() const {
  return underlying_;
}
const std::vector<DuelSubgameWorld>& DuelSubgame::Worlds() const {
  return worlds_;
}
std::unique_ptr<State> DuelSubgame::NewWorldState(std::size_t index) const {
  SPIEL_CHECK_LT(index, world_prototypes_.size());
  return world_prototypes_[index]->Clone();
}
const std::shared_ptr<const State>& DuelSubgame::WorldState(
    std::size_t index) const {
  SPIEL_CHECK_LT(index, world_prototypes_.size());
  return world_prototypes_[index];
}
const std::string& DuelSubgame::WorldInformationState(
    std::size_t index, Player player) const {
  SPIEL_CHECK_LT(index, world_information_states_.size());
  SPIEL_CHECK_GE(player, 0);
  SPIEL_CHECK_LT(player, 2);
  return world_information_states_[index][player];
}

const DuelSubgameCachedNode& DuelSubgame::CachedNode(
    std::size_t index) const {
  SPIEL_CHECK_LT(index, cached_nodes_.size());
  return cached_nodes_[index];
}

std::size_t DuelSubgame::CachedNodeCount() const {
  return cached_nodes_.size();
}

const std::string& DuelSubgame::ConditionalRoot() const {
  return conditional_root_;
}

DuelInformationSetAudit DuelSubgame::AuditInformationSets() const {
  DuelInformationSetAudit audit;
  audit.conditional_root = conditional_root_;
  std::unordered_map<std::string, std::vector<std::size_t>> groups;
  for (std::size_t index = 1; index < cached_nodes_.size(); ++index) {
    const DuelSubgameCachedNode& node = cached_nodes_[index];
    if (node.current_player < 0) continue;
    ++audit.player_decision_nodes;
    const std::string information =
        node.prototype->InformationStateString(node.current_player);
    groups[std::to_string(node.current_player) + "\n" + information].push_back(
        index);
  }
  audit.information_sets = groups.size();
  UniformPolicy state_policy;
  for (const auto& [key, group] : groups) {
    static_cast<void>(key);
    audit.max_group_size = std::max(audit.max_group_size, group.size());
    if (group.size() < 2) continue;
    ++audit.non_singleton_information_sets;
    const DuelSubgameCachedNode& expected = cached_nodes_[group.front()];
    const Player player = expected.current_player;
    const std::vector<std::string> meanings = CanonicalMeanings(expected);
    const std::vector<float> tensor =
        expected.prototype->InformationStateTensor(player);
    const ActionsAndProbs policy =
        state_policy.GetStatePolicy(*expected.prototype, player);
    for (std::size_t index : group) {
      const DuelSubgameCachedNode& node = cached_nodes_[index];
      SPIEL_CHECK_EQ(node.current_player, player);
      SPIEL_CHECK_EQ(node.legal_actions, expected.legal_actions);
      SPIEL_CHECK_EQ(CanonicalMeanings(node), meanings);
      SPIEL_CHECK_EQ(node.prototype->InformationStateTensor(player), tensor);
      SPIEL_CHECK_EQ(state_policy.GetStatePolicy(*node.prototype, player),
                     policy);
    }
    if (audit.reveal_witness.empty()) {
      audit.reveal_witness = FindRevealWitness(*this, group, player);
    }
  }
  return audit;
}

}
