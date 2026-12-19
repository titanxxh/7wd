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
  // The deterministic first assignment of hidden materials. The other
  // player's history is derived only after a cache miss.
  class Projection {
   public:
    std::size_t Bucket() const;
    bool operator==(const Projection&) const = default;

   private:
    friend class DuelBeliefSampler;
    explicit Projection(const DuelStateData& data) : data_(data) {}
    DuelStateData data_;
  };
  Projection Project(const DuelState& state, Player viewer) const;
  // Equivalent to Sample(..., 1), without hashing an unused world ID.
  std::unique_ptr<DuelState> CanonicalWorld(
      const DuelState& state, Projection projection) const;
  static bool SameKnowledge(const DuelState& left, const DuelState& right,
                            Player viewer);
  static bool SameKnowledge(const DuelState& root,
                            std::span<const DuelState* const> worlds,
                            Player viewer);
  static std::uint64_t WorldId(const DuelState& state);
  std::vector<WeightedWorld> Sample(const DuelState& state,
                                    Player viewer,
                                    std::size_t world_limit =
                                        kBeliefWorldLimit) const;
};

std::uint64_t BeliefHash(std::span<const WeightedWorld> worlds);

}

#endif
