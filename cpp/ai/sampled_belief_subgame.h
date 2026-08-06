#ifndef SEVEN_WONDERS_DUEL_CPP_AI_SAMPLED_BELIEF_SUBGAME_H_
#define SEVEN_WONDERS_DUEL_CPP_AI_SAMPLED_BELIEF_SUBGAME_H_

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "open_spiel/spiel.h"

namespace duel::ai {

struct SampledBeliefWorld {
  std::string label;
  std::string serialized_state;
  double probability = 0;
};

class SampledBeliefSubgame final : public open_spiel::Game {
 public:
  SampledBeliefSubgame(
      std::shared_ptr<const open_spiel::Game> underlying,
      std::vector<SampledBeliefWorld> worlds,
      std::string conditional_root,
      open_spiel::GameParameters parameters = {});

  int NumDistinctActions() const override;
  std::unique_ptr<open_spiel::State> NewInitialState() const override;
  int NumPlayers() const override;
  double MinUtility() const override;
  double MaxUtility() const override;
  absl::optional<double> UtilitySum() const override;
  int MaxGameLength() const override;
  int MaxChanceNodesInHistory() const override;
  int MaxChanceOutcomes() const override;
  std::vector<int> ObservationTensorShape() const override;
  std::vector<int> InformationStateTensorShape() const override;

  std::unique_ptr<open_spiel::State> NewWorldState(std::size_t index) const;
  const std::vector<SampledBeliefWorld>& Worlds() const noexcept;
  open_spiel::Player RootActor() const noexcept;
  const std::vector<open_spiel::Action>& RootLegalActions() const noexcept;
  const std::string& RootInformationState() const noexcept;
  const std::string& ConditionalRoot() const noexcept;
  std::size_t CachedNodeCount() const noexcept;

 private:
  std::shared_ptr<const open_spiel::Game> underlying_;
  std::vector<SampledBeliefWorld> worlds_;
  std::string conditional_root_;
  open_spiel::Player root_actor_ = open_spiel::kInvalidPlayer;
  std::vector<open_spiel::Action> root_legal_actions_;
  std::string root_information_state_;
  std::vector<float> root_information_tensor_;
};

}  // namespace duel::ai

#endif
