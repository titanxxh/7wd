#ifndef SEVEN_WONDERS_DUEL_CPP_BOTS_DUEL_HEURISTIC_H_
#define SEVEN_WONDERS_DUEL_CPP_BOTS_DUEL_HEURISTIC_H_

#include <array>
#include <optional>

#include "cpp/game/seven_wonders_duel.h"

namespace open_spiel::seven_wonders_duel {

struct EvaluationBreakdown {
  double terminal = 0;
  double immediate_threat = 0;
  double economy = 0;
  double military = 0;
  double science = 0;
  double politics = 0;
  double pantheon = 0;
  double conspiracy = 0;
  double wonders = 0;
  double tempo = 0;
  double card_access = 0;
  double victory_points = 0;

  double Total() const;
};

enum class TacticalRank {
  kTerminalLoss,
  kAllowsForcedWin,
  kSafe,
  kBlocksForcedWin,
  kImmediateWin,
};

struct ActionEvaluation {
  TacticalRank rank = TacticalRank::kSafe;
  EvaluationBreakdown breakdown;
};

// Leaf evaluator used by the Greedy and one-step searches.
class DuelEvaluator {
 public:
  virtual ~DuelEvaluator() = default;
  virtual EvaluationBreakdown EvaluateState(const DuelState& state,
                                            Player player) const = 0;
  virtual bool HasImmediateWinPotential(const DuelState& state,
                                        Player player) const = 0;

 protected:
  static const DuelStateData& Data(const DuelState& state) {
    return state.data_;
  }
};

class DuelHeuristic final : public DuelEvaluator {
 public:
  // The nonterminal fields of EvaluationBreakdown, in declaration order.
  using Multipliers = std::array<double, 11>;
  DuelHeuristic() = default;
  explicit DuelHeuristic(Multipliers weights) : weights_(weights) {}

  EvaluationBreakdown EvaluateState(const DuelState& state,
                                    Player player) const override;
  bool HasImmediateWinPotential(const DuelState& state,
                                Player player) const override;

 private:
  std::optional<Multipliers> weights_;
};

const DuelHeuristic& DefaultDuelHeuristic();

}

#endif
