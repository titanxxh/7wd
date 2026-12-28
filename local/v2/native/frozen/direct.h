#pragma once
#include "structured.h"
#include "cpp/bots/duel_heuristic.h"
namespace arch::direct {
using namespace open_spiel::seven_wonders_duel;
class Projection : private DuelEvaluator {
 public:
  static View Encode(const DuelState& s);
  // Public fields only. Neither the search key nor the guard is an identity oracle.
  static std::uint64_t Bucket(const DuelState&);
  static bool Possible(const DuelState&);
};
void Compare(const View& a,const View& b);
} // namespace arch::direct
