#ifndef SEVEN_WONDERS_DUEL_CPP_BOTS_DUEL_BOTS_H_
#define SEVEN_WONDERS_DUEL_CPP_BOTS_DUEL_BOTS_H_

#include <cstdint>
#include <string_view>
#include <utility>

#include "open_spiel/spiel_bots.h"

namespace open_spiel::seven_wonders_duel {

std::uint64_t GreedyPolicyId();
std::string_view GreedyPolicyHash();
std::uint64_t OneStepPolicyId();
std::string_view OneStepPolicyHash();

class GreedyBot final : public open_spiel::Bot {
 public:
  Action Step(const State& state) override;
  std::pair<Action, std::string> StepVerbose(
      const State& state) override;
};

class OneStepBot final : public open_spiel::Bot {
 public:
  Action Step(const State& state) override;
  std::pair<Action, std::string> StepVerbose(
      const State& state) override;
};

}

#endif
