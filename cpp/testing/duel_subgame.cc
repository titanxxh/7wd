#include "cpp/testing/duel_subgame.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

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
      {}};
  type.default_loadable = false;
  type.is_concrete = false;
  return type;
}();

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
                         std::vector<DuelSubgameWorld> worlds)
    : Game(kSubgameType, {}),
      underlying_(std::move(underlying)),
      worlds_(std::move(worlds)) {
  SPIEL_CHECK_TRUE(underlying_ != nullptr);
  SPIEL_CHECK_GE(worlds_.size(), 2);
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

}
