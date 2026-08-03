#ifndef SEVEN_WONDERS_DUEL_CPP_BOTS_DUEL_SEARCH_H_
#define SEVEN_WONDERS_DUEL_CPP_BOTS_DUEL_SEARCH_H_

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

#include "cpp/bots/duel_belief.h"

namespace open_spiel::seven_wonders_duel {

enum class RootTacticalProof {
  kProvenImmediateWin,
  kProvenImmediateLoss,
  kUnresolved,
};

struct RootTacticalResult {
  Action action;
  RootTacticalProof proof;
  std::uint64_t transitions;
};

std::vector<WeightedWorld> SampleValidatedBelief(
    const DuelState& state, Player player,
    std::size_t world_limit = kBeliefWorldLimit);

std::vector<RootTacticalResult> ProveRootTacticalActions(
    Player player, std::span<const Action> actions,
    std::span<const WeightedWorld> worlds,
    std::uint64_t transitions_per_action);

std::string_view RootTacticalProofName(RootTacticalProof proof);

}  // namespace open_spiel::seven_wonders_duel

#endif
