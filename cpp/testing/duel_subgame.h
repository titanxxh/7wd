#ifndef SEVEN_WONDERS_DUEL_CPP_TESTING_DUEL_SUBGAME_H_
#define SEVEN_WONDERS_DUEL_CPP_TESTING_DUEL_SUBGAME_H_

#include <array>
#include <cstddef>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "open_spiel/spiel.h"

namespace open_spiel::seven_wonders_duel::testing {

struct DuelSubgameWorld {
  std::string label;
  std::string serialized_state;
  double probability = 0;
};

struct DuelSubgameCachedNode {
  Player current_player = kInvalidPlayer;
  std::vector<Action> legal_actions;
  std::vector<std::size_t> children;
  ActionsAndProbs chance_outcomes;
  std::vector<double> returns;
  std::array<std::string, 2> information_states;
  std::shared_ptr<const State> prototype;
};

struct DuelInformationSetAudit {
  std::string conditional_root;
  std::size_t player_decision_nodes = 0;
  std::size_t information_sets = 0;
  std::size_t non_singleton_information_sets = 0;
  std::size_t max_group_size = 0;
  std::string reveal_witness;
};

class DuelSubgame final : public Game {
 public:
  DuelSubgame(std::shared_ptr<const Game> underlying,
              std::vector<DuelSubgameWorld> worlds,
              std::string conditional_root, GameParameters params = {});

  int NumDistinctActions() const override;
  std::unique_ptr<State> NewInitialState() const override;
  int NumPlayers() const override;
  double MinUtility() const override;
  double MaxUtility() const override;
  absl::optional<double> UtilitySum() const override;
  int MaxGameLength() const override;
  int MaxChanceNodesInHistory() const override;
  int MaxChanceOutcomes() const override;
  std::vector<int> ObservationTensorShape() const override;
  std::vector<int> InformationStateTensorShape() const override;

  const std::shared_ptr<const Game>& Underlying() const;
  const std::vector<DuelSubgameWorld>& Worlds() const;
  std::unique_ptr<State> NewWorldState(std::size_t index) const;
  const std::shared_ptr<const State>& WorldState(std::size_t index) const;
  const std::string& WorldInformationState(std::size_t index,
                                           Player player) const;
  const DuelSubgameCachedNode& CachedNode(std::size_t index) const;
  std::size_t CachedNodeCount() const;
  const std::string& ConditionalRoot() const;
  DuelInformationSetAudit AuditInformationSets() const;

 private:
  std::size_t BuildCachedTree(std::shared_ptr<const State> state);
  std::string CompactInformationState(Player player,
                                      const std::string& information);

  std::shared_ptr<const Game> underlying_;
  std::vector<DuelSubgameWorld> worlds_;
  std::string conditional_root_;
  std::vector<std::shared_ptr<const State>> world_prototypes_;
  std::vector<std::array<std::string, 2>> world_information_states_;
  std::vector<DuelSubgameCachedNode> cached_nodes_;
  std::array<std::unordered_map<std::string, std::size_t>, 2>
      information_state_ids_;
};

}

#endif
