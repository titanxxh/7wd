#ifndef SEVEN_WONDERS_DUEL_CPP_BOTS_DUEL_BELIEF_H_
#define SEVEN_WONDERS_DUEL_CPP_BOTS_DUEL_BELIEF_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "cpp/game/seven_wonders_duel.h"

namespace open_spiel::seven_wonders_duel {

inline constexpr std::size_t kBeliefWorldLimit = 16;

struct WeightedWorld {
  std::unique_ptr<DuelState> state;
  double weight;
  std::uint64_t id;
};

std::uint64_t KnowledgeHash(const DuelState& state, Player viewer);

class DuelBeliefSampler {
 public:
  std::vector<WeightedWorld> Sample(const DuelState& state,
                                    Player viewer,
                                    std::size_t world_limit =
                                        kBeliefWorldLimit) const;
};

std::uint64_t BeliefHash(std::span<const WeightedWorld> worlds);

}

#endif
