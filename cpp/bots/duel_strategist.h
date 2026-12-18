#ifndef SEVEN_WONDERS_DUEL_CPP_BOTS_DUEL_STRATEGIST_H_
#define SEVEN_WONDERS_DUEL_CPP_BOTS_DUEL_STRATEGIST_H_

#include <cstddef>
#include <string_view>

#include "cpp/bots/duel_heuristic.h"

namespace open_spiel::seven_wonders_duel {

// Methodology evaluator for the full Duel + Pantheon + Agora ruleset. It
// encodes docs/specs/ai-training/2026-12-17-strategist-bot-design.md:
// victory-route pressure, Senate power, reveal (card-opening) parity,
// extra-turn reserve, resource continuity and tier-list item priors.
//
// Every term is measured in victory-point equivalents from the given
// player's point of view; the weights are hand-set from that methodology.
class StrategistEvaluator final : public DuelEvaluator {
 public:
  static constexpr std::string_view kVersion = "strategist-eval:v8";

  EvaluationBreakdown EvaluateState(const DuelState& state,
                                    Player player) const override;
  bool HasImmediateWinPotential(const DuelState& state,
                                Player player) const override;
};

// Opening fights this thread has filed in its cache (tests only).
std::size_t StrategistFightCacheSizeForTesting();
// Sends this thread's opening fights through the cache, small ones too
// (tests only).
void StrategistSkipQuickFightForTesting(bool skip);

}  // namespace open_spiel::seven_wonders_duel

#endif
