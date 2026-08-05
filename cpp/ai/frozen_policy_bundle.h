#ifndef SEVEN_WONDERS_DUEL_CPP_AI_FROZEN_POLICY_BUNDLE_H_
#define SEVEN_WONDERS_DUEL_CPP_AI_FROZEN_POLICY_BUNDLE_H_

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>

#include "cpp/ai/neural_information_set_search.h"
#include "cpp/game/seven_wonders_duel.h"

namespace duel::ai {

std::string CanonicalSha256(std::string_view value);

struct FrozenPolicyIdentity {
  std::uint64_t policy_id;
  std::string bundle_sha256;
  std::string candidate_kind;
  std::string algorithm_id;
  std::string search_contract;
  std::filesystem::path bundle_path;
  int generation;
  std::uint64_t run_seed;
};

using FrozenPolicyDecision = NeuralSearchDecision;

class FrozenPolicyBundle final {
 public:
  static FrozenPolicyBundle Open(const std::filesystem::path& bundle_path);

  FrozenPolicyBundle(FrozenPolicyBundle&&) noexcept;
  FrozenPolicyBundle& operator=(FrozenPolicyBundle&&) noexcept;
  ~FrozenPolicyBundle();

  FrozenPolicyBundle(const FrozenPolicyBundle&) = delete;
  FrozenPolicyBundle& operator=(const FrozenPolicyBundle&) = delete;

  const FrozenPolicyIdentity& identity() const noexcept;
  std::string_view runtime_model_transform() const noexcept;
  int information_state_size() const noexcept;
  int action_count() const noexcept;
  NeuralInformationSetSearchGame OpenGame(
      std::uint64_t game_seed,
      NeuralSearchExecution execution =
          NeuralSearchExecution::kParallelRelease) const;
  FrozenPolicyDecision Decide(
      const open_spiel::seven_wonders_duel::DuelState& state);

 private:
  struct Impl;

  explicit FrozenPolicyBundle(std::unique_ptr<Impl> impl);

  std::unique_ptr<Impl> impl_;
};

}  // namespace duel::ai

#endif
