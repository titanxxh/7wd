#ifndef SEVEN_WONDERS_DUEL_CPP_BOTS_DUEL_BOTS_H_
#define SEVEN_WONDERS_DUEL_CPP_BOTS_DUEL_BOTS_H_

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>

#include "open_spiel/spiel_bots.h"
#include "cpp/bots/duel_heuristic.h"
#include "cpp/bots/duel_strategist.h"

namespace open_spiel::seven_wonders_duel {

enum class IsmctsProfile : std::uint8_t {
  kL0,
  kL1,
  kL2,
  kL3,
};

struct IsmctsConfig {
  std::string_view token;
  std::uint64_t simulations;
  std::uint64_t maximum_choice_depth;
  std::uint64_t proof_transitions_per_root_action;
  std::uint64_t root_action_limit;
  std::uint64_t root_sample_rounds;
  double root_override_margin;
  double uct_exploration;
  double leaf_scale;

  friend constexpr bool operator==(const IsmctsConfig&,
                                   const IsmctsConfig&) = default;
};

const IsmctsConfig& GetIsmctsConfig(IsmctsProfile profile);
std::string IsmctsPolicyCanonicalBytes(IsmctsProfile profile);
std::string_view IsmctsPolicyContractSha256(IsmctsProfile profile);
std::uint64_t IsmctsPolicyId(IsmctsProfile profile);

std::uint64_t GreedyPolicyId();
std::string_view GreedyPolicyHash();
std::uint64_t OneStepPolicyId();
std::string_view OneStepPolicyHash();
std::uint64_t StrategistPolicyId();
std::string_view StrategistPolicyHash();

class IsmctsBot final : public open_spiel::Bot {
 public:
  explicit IsmctsBot(IsmctsProfile profile);

  Action Step(const State& state) override;
  std::pair<Action, std::string> StepVerbose(
      const State& state) override;

 private:
  IsmctsProfile profile_;
};

class GreedyBot final : public open_spiel::Bot {
 public:
  Action Step(const State& state) override;
  std::pair<Action, std::string> StepVerbose(
      const State& state) override;
};

inline constexpr std::string_view kTunedGreedyPrefix = "greedy-tuned:v1:";

class TunedGreedyBot final : public open_spiel::Bot {
 public:
  explicit TunedGreedyBot(std::string_view token);
  std::uint64_t PolicyId() const { return policy_id_; }
  Action Step(const State& state) override;
  std::pair<Action, std::string> StepVerbose(const State& state) override;

 private:
  DuelHeuristic heuristic_;
  std::uint64_t policy_id_;
  std::string policy_hash_;
};

class OneStepBot final : public open_spiel::Bot {
 public:
  Action Step(const State& state) override;
  std::pair<Action, std::string> StepVerbose(
      const State& state) override;
  std::pair<Action, std::string> StepAllActionsVerbose(
      const State& state);
};

inline constexpr std::string_view kStrategistToken = "strategist:v1";

// The one-step search of OneStepBot with the methodology evaluator in every
// leaf: root actions, the modelled opponent response and continuations.
class StrategistBot final : public open_spiel::Bot {
 public:
  Action Step(const State& state) override;
  std::pair<Action, std::string> StepVerbose(
      const State& state) override;
  std::pair<Action, std::string> StepAllActionsVerbose(
      const State& state);

 private:
  StrategistEvaluator evaluator_;
};

}

#endif
