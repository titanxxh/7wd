#ifndef SEVEN_WONDERS_DUEL_CPP_BOTS_DUEL_STRATEGIST_H_
#define SEVEN_WONDERS_DUEL_CPP_BOTS_DUEL_STRATEGIST_H_

#include <array>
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
// Inputs of the immediate-threat term for both players (tests only).
struct StrategistRoutes {
  std::array<double, 2> sudden_death_weight{};
  // 1 - (1 - military)(1 - science)(1 - politics).
  std::array<double, 2> route_threat{};
  std::array<double, 2> military_threat{};
};

class StrategistEvaluator final : public DuelEvaluator {
 public:
  static constexpr std::string_view kVersion = "strategist-eval:v11";

  EvaluationBreakdown EvaluateState(const DuelState& state,
                                    Player player) const override;
  bool HasImmediateWinPotential(const DuelState& state,
                                Player player) const override;

  // Cards of the current age still in its structure, face up or down (the
  // Strategist's end-of-age search starts at or below a threshold).
  static int CurrentAgeCardsLeft(const DuelState& state);

  // The route inputs this evaluator reads in `state` (tests only).
  static StrategistRoutes RoutesForTesting(const DuelState& state);
};

// Opening fights this thread has filed in its cache (tests only).
std::size_t StrategistFightCacheSizeForTesting();
// Sends this thread's opening fights through the cache, small ones too
// (tests only).
void StrategistSkipQuickFightForTesting(bool skip);
// Checks every opening fight found in a cache, on any thread, against a
// fresh uncached search and throws std::logic_error on a difference (tests
// only).
void StrategistVerifyFightCacheForTesting(bool verify);
// Replaces every opener in this thread's cache with a wrong one: nobody or
// player 1 becomes player 0, player 0 becomes player 1 (tests only).
void StrategistCorruptFightCacheForTesting();

}  // namespace open_spiel::seven_wonders_duel

#endif
