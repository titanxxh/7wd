#include "cpp/ai/sampled_belief_subgame.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "open_spiel/spiel.h"
#include "open_spiel/spiel_utils.h"

namespace duel::ai {
namespace {

const open_spiel::GameType kSampledBeliefSubgameType = [] {
  return open_spiel::GameType{
      "seven_wonders_duel_sampled_belief_subgame",
      "7 Wonders Duel sampled-belief lazy subgame",
      open_spiel::GameType::Dynamics::kSequential,
      open_spiel::GameType::ChanceMode::kExplicitStochastic,
      open_spiel::GameType::Information::kImperfectInformation,
      open_spiel::GameType::Utility::kZeroSum,
      open_spiel::GameType::RewardModel::kTerminal,
      2,
      2,
      true,
      true,
      true,
      true,
      {}};
}();

class SampledBeliefSubgameState final : public open_spiel::State {
 public:
  explicit SampledBeliefSubgameState(
      std::shared_ptr<const SampledBeliefSubgame> game)
      : State(game), game_(std::move(game)) {}

  SampledBeliefSubgameState(const SampledBeliefSubgameState& other)
      : State(other), game_(other.game_), at_root_(other.at_root_) {
    if (other.state_) state_ = other.state_->Clone();
  }

  open_spiel::Player CurrentPlayer() const override {
    return at_root_ ? open_spiel::kChancePlayerId
                    : state_->CurrentPlayer();
  }

  std::vector<open_spiel::Action> LegalActions() const override {
    if (!at_root_) return state_->LegalActions();
    std::vector<open_spiel::Action> actions(game_->Worlds().size());
    std::iota(actions.begin(), actions.end(), 0);
    return actions;
  }

  open_spiel::ActionsAndProbs ChanceOutcomes() const override {
    if (!at_root_) return state_->ChanceOutcomes();
    open_spiel::ActionsAndProbs outcomes;
    outcomes.reserve(game_->Worlds().size());
    for (std::size_t index = 0; index < game_->Worlds().size(); ++index) {
      outcomes.push_back({static_cast<open_spiel::Action>(index),
                          game_->Worlds()[index].probability});
    }
    return outcomes;
  }

  std::string ActionToString(open_spiel::Player player,
                             open_spiel::Action action) const override {
    if (!at_root_) return state_->ActionToString(player, action);
    SPIEL_CHECK_GE(action, 0);
    SPIEL_CHECK_LT(action, game_->Worlds().size());
    return game_->Worlds()[action].label;
  }

  std::string ToString() const override {
    return at_root_ ? "sampled_belief_subgame:root"
                    : state_->ToString();
  }

  bool IsTerminal() const override {
    return !at_root_ && state_->IsTerminal();
  }

  std::vector<double> Returns() const override {
    return at_root_ ? std::vector<double>{0, 0} : state_->Returns();
  }

  std::unique_ptr<open_spiel::State> Clone() const override {
    return std::make_unique<SampledBeliefSubgameState>(*this);
  }

  std::string ObservationString(open_spiel::Player player) const override {
    SPIEL_CHECK_GE(player, 0);
    SPIEL_CHECK_LT(player, 2);
    return at_root_
               ? "sampled_belief_subgame:root:player=" +
                     std::to_string(player)
               : state_->ObservationString(player);
  }

  void ObservationTensor(open_spiel::Player player,
                         absl::Span<float> values) const override {
    SPIEL_CHECK_GE(player, 0);
    SPIEL_CHECK_LT(player, 2);
    if (at_root_) {
      std::fill(values.begin(), values.end(), 0);
    } else {
      state_->ObservationTensor(player, values);
    }
  }

  std::string InformationStateString(
      open_spiel::Player player) const override {
    SPIEL_CHECK_GE(player, 0);
    SPIEL_CHECK_LT(player, 2);
    return at_root_
               ? "sampled_belief_subgame:root:player=" +
                     std::to_string(player)
               : state_->InformationStateString(player);
  }

  void InformationStateTensor(open_spiel::Player player,
                              absl::Span<float> values) const override {
    SPIEL_CHECK_GE(player, 0);
    SPIEL_CHECK_LT(player, 2);
    if (at_root_) {
      std::fill(values.begin(), values.end(), 0);
    } else {
      state_->InformationStateTensor(player, values);
    }
  }

 private:
  void DoApplyAction(open_spiel::Action action) override {
    if (at_root_) {
      SPIEL_CHECK_GE(action, 0);
      SPIEL_CHECK_LT(action, game_->Worlds().size());
      state_ = game_->NewWorldState(static_cast<std::size_t>(action));
      at_root_ = false;
      return;
    }
    state_->ApplyAction(action);
  }

  std::shared_ptr<const SampledBeliefSubgame> game_;
  bool at_root_ = true;
  std::unique_ptr<open_spiel::State> state_;
};

}  // namespace

SampledBeliefSubgame::SampledBeliefSubgame(
    std::shared_ptr<const open_spiel::Game> underlying,
    std::vector<SampledBeliefWorld> worlds,
    std::string conditional_root,
    open_spiel::GameParameters parameters)
    : Game(kSampledBeliefSubgameType, std::move(parameters)),
      underlying_(std::move(underlying)),
      worlds_(std::move(worlds)),
      conditional_root_(std::move(conditional_root)) {
  SPIEL_CHECK_TRUE(underlying_ != nullptr);
  SPIEL_CHECK_GE(worlds_.size(), 2);
  SPIEL_CHECK_FALSE(conditional_root_.empty());
  double probability_sum = 0;
  for (const SampledBeliefWorld& world : worlds_) {
    SPIEL_CHECK_FALSE(world.label.empty());
    SPIEL_CHECK_FALSE(world.serialized_state.empty());
    SPIEL_CHECK_GT(world.probability, 0);
    probability_sum += world.probability;
    std::unique_ptr<open_spiel::State> state =
        underlying_->DeserializeState(world.serialized_state);
    SPIEL_CHECK_FALSE(state->IsTerminal());
    SPIEL_CHECK_GE(state->CurrentPlayer(), 0);
    if (root_actor_ == open_spiel::kInvalidPlayer) {
      root_actor_ = state->CurrentPlayer();
      root_legal_actions_ = state->LegalActions();
      root_information_state_ = state->InformationStateString(root_actor_);
      root_information_tensor_ = state->InformationStateTensor(root_actor_);
    } else {
      SPIEL_CHECK_EQ(state->CurrentPlayer(), root_actor_);
      SPIEL_CHECK_EQ(state->LegalActions(), root_legal_actions_);
      SPIEL_CHECK_EQ(state->InformationStateString(root_actor_),
                     root_information_state_);
      SPIEL_CHECK_EQ(state->InformationStateTensor(root_actor_),
                     root_information_tensor_);
    }
  }
  SPIEL_CHECK_LE(std::abs(probability_sum - 1), 1e-12);
}

int SampledBeliefSubgame::NumDistinctActions() const {
  return std::max(underlying_->NumDistinctActions(),
                  static_cast<int>(worlds_.size()));
}

std::unique_ptr<open_spiel::State>
SampledBeliefSubgame::NewInitialState() const {
  const auto self =
      std::dynamic_pointer_cast<const SampledBeliefSubgame>(
          shared_from_this());
  SPIEL_CHECK_TRUE(self != nullptr);
  return std::make_unique<SampledBeliefSubgameState>(self);
}

int SampledBeliefSubgame::NumPlayers() const {
  return underlying_->NumPlayers();
}

double SampledBeliefSubgame::MinUtility() const {
  return underlying_->MinUtility();
}

double SampledBeliefSubgame::MaxUtility() const {
  return underlying_->MaxUtility();
}

absl::optional<double> SampledBeliefSubgame::UtilitySum() const {
  return underlying_->UtilitySum();
}

int SampledBeliefSubgame::MaxGameLength() const {
  return underlying_->MaxGameLength() + 1;
}

int SampledBeliefSubgame::MaxChanceNodesInHistory() const {
  return underlying_->MaxChanceNodesInHistory() + 1;
}

int SampledBeliefSubgame::MaxChanceOutcomes() const {
  return std::max(underlying_->MaxChanceOutcomes(),
                  static_cast<int>(worlds_.size()));
}

std::vector<int> SampledBeliefSubgame::ObservationTensorShape() const {
  return underlying_->ObservationTensorShape();
}

std::vector<int>
SampledBeliefSubgame::InformationStateTensorShape() const {
  return underlying_->InformationStateTensorShape();
}

std::unique_ptr<open_spiel::State>
SampledBeliefSubgame::NewWorldState(std::size_t index) const {
  SPIEL_CHECK_LT(index, worlds_.size());
  return underlying_->DeserializeState(worlds_[index].serialized_state);
}

const std::vector<SampledBeliefWorld>&
SampledBeliefSubgame::Worlds() const noexcept {
  return worlds_;
}

open_spiel::Player SampledBeliefSubgame::RootActor() const noexcept {
  return root_actor_;
}

const std::vector<open_spiel::Action>&
SampledBeliefSubgame::RootLegalActions() const noexcept {
  return root_legal_actions_;
}

const std::string&
SampledBeliefSubgame::RootInformationState() const noexcept {
  return root_information_state_;
}

const std::string& SampledBeliefSubgame::ConditionalRoot() const noexcept {
  return conditional_root_;
}

std::size_t SampledBeliefSubgame::CachedNodeCount() const noexcept {
  return 0;
}

}  // namespace duel::ai
