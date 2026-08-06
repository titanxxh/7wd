#ifndef SEVEN_WONDERS_DUEL_CPP_AI_NEURAL_INFORMATION_SET_SEARCH_H_
#define SEVEN_WONDERS_DUEL_CPP_AI_NEURAL_INFORMATION_SET_SEARCH_H_

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "cpp/game/seven_wonders_duel.h"

namespace duel::ai {

struct NeuralPolicyContract {
  std::uint64_t policy_id;
  std::string policy_sha256;
  std::string algorithm_id;
  std::string search_contract;
};

struct NeuralGuideRequest {
  std::uint64_t game_seed;
  std::uint64_t decision_index;
  int search_worker;
  std::uint64_t simulation_index;
  std::vector<float> information_state;
  std::vector<std::uint8_t> legal_mask;
};

struct NeuralGuideOutput {
  std::vector<float> masked_policy_logits;
  float actor_value;
};

class NeuralInferenceRoute {
 public:
  virtual ~NeuralInferenceRoute() = default;
  virtual NeuralGuideOutput Evaluate(NeuralGuideRequest request) = 0;
};

struct NeuralRootAction {
  open_spiel::Action action;
  double prior;
  std::string tactical_proof;
  std::uint64_t proof_transitions;
  bool retained;
  double search_prior;
  double value_mean;
  std::uint64_t visits;
};

struct NeuralSearchDecision {
  open_spiel::Action action;
  std::vector<NeuralRootAction> root_actions;
  std::string trace;
};

enum class NeuralSearchExecution {
  kParallelRelease,
  kSequentialTraining,
};

class NeuralInformationSetSearchGame final {
 public:
  static NeuralInformationSetSearchGame Open(
      NeuralPolicyContract contract, std::uint64_t game_seed,
      std::shared_ptr<NeuralInferenceRoute> route,
      NeuralSearchExecution execution);

  NeuralInformationSetSearchGame(NeuralInformationSetSearchGame&&) noexcept;
  NeuralInformationSetSearchGame& operator=(
      NeuralInformationSetSearchGame&&) noexcept;
  ~NeuralInformationSetSearchGame();

  NeuralInformationSetSearchGame(const NeuralInformationSetSearchGame&) = delete;
  NeuralInformationSetSearchGame& operator=(
      const NeuralInformationSetSearchGame&) = delete;

  const NeuralPolicyContract& contract() const noexcept;
  std::uint64_t game_seed() const noexcept;
  std::uint64_t decision_count() const noexcept;
  NeuralSearchDecision Decide(
      const open_spiel::seven_wonders_duel::DuelState& state);

 private:
  struct Impl;

  explicit NeuralInformationSetSearchGame(std::unique_ptr<Impl> impl);

  std::unique_ptr<Impl> impl_;
};

}  // namespace duel::ai

#endif
