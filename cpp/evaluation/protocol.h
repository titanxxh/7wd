#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

namespace duel::evaluation {

inline constexpr std::uint64_t kChanceSplitId = 0x4348414E43450001ULL;
inline constexpr std::uint64_t kPolicySplitId = 0x504F4C4943590001ULL;
inline constexpr std::uint64_t kSelfPlayPolicySplitId =
    0x53454C46504C0001ULL;
inline constexpr std::uint64_t kBeliefSplitId = 0x42454C4945460001ULL;
inline constexpr std::uint64_t kPlanningChanceSplitId =
    0x504C414E43480001ULL;
inline constexpr std::uint64_t kIsmctsSplitId =
    0x49534D4354530001ULL;
inline constexpr std::uint64_t kIsmctsScheduleId =
    0x5343484544554C31ULL;
inline constexpr std::uint64_t kIsmctsBeliefLane =
    0x42454C4945460001ULL;
inline constexpr std::uint64_t kIsmctsChanceLane =
    0x4348414E43450001ULL;
inline constexpr std::uint64_t kUniformPolicyId =
    0x554E49464F524D01ULL;

inline constexpr std::uint64_t SplitMix64(std::uint64_t value) {
  std::uint64_t mixed = value + 0x9E3779B97F4A7C15ULL;
  mixed = (mixed ^ (mixed >> 30)) * 0xBF58476D1CE4E5B9ULL;
  mixed = (mixed ^ (mixed >> 27)) * 0x94D049BB133111EBULL;
  return mixed ^ (mixed >> 31);
}

inline constexpr std::uint64_t StableBytesHashUpdate(std::uint64_t hash,
                                                     std::string_view value) {
  for (unsigned char byte : value) {
    hash ^= byte;
    hash *= 0x100000001B3ULL;
  }
  return hash;
}

inline constexpr std::uint64_t StableBytesHash(std::string_view value) {
  return StableBytesHashUpdate(0xCBF29CE484222325ULL, value);
}

inline constexpr std::uint64_t kRapidV34TerminalChanceRunSeed = 20260805ULL;
inline constexpr std::uint64_t kRapidV34TerminalChanceDomainId =
    StableBytesHash("rapid-v34-terminal-chance-v1");

inline std::uint64_t RapidV34TerminalChanceWord(
    std::uint32_t generation, std::uint32_t pair_index,
    std::uint32_t quantile_index, std::uint32_t chance_ordinal,
    std::uint32_t semantic_scope_id, std::uint32_t invocation_index,
    const std::vector<std::uint16_t>& sorted_candidate_ids) {
  if (generation < 1 || generation > 4 || quantile_index >= 4 ||
      !std::is_sorted(sorted_candidate_ids.begin(),
                      sorted_candidate_ids.end())) {
    throw std::invalid_argument("Rapid v34 terminal chance identity is invalid");
  }
  std::uint64_t word = SplitMix64(
      kRapidV34TerminalChanceDomainId ^ kRapidV34TerminalChanceRunSeed);
  for (std::uint64_t value : std::array<std::uint64_t, 7>{
           generation, pair_index, quantile_index, chance_ordinal,
           semantic_scope_id, invocation_index, sorted_candidate_ids.size()}) {
    word = SplitMix64(word ^ value);
  }
  for (std::uint16_t candidate : sorted_candidate_ids) {
    word = SplitMix64(word ^ candidate);
  }
  return word;
}

inline constexpr std::uint64_t kRapidV39LateFullOneStepChanceRunSeed =
    20260805ULL;
inline constexpr std::uint64_t kRapidV39LateFullOneStepChanceDomainId =
    StableBytesHash("rapid-v39-late-full-onestep-chance-v1");

inline std::uint64_t RapidV39LateFullOneStepChanceWord(
    std::uint32_t generation, std::uint32_t pair_index,
    std::uint32_t world_index, std::uint32_t chance_ordinal,
    std::uint32_t semantic_scope_id, std::uint32_t invocation_index,
    const std::vector<std::uint16_t>& sorted_candidate_ids) {
  if (generation < 1 || generation > 4 || world_index >= 16 ||
      sorted_candidate_ids.empty() ||
      !std::is_sorted(sorted_candidate_ids.begin(),
                      sorted_candidate_ids.end())) {
    throw std::invalid_argument(
        "Rapid v39 late full-OneStep chance identity is invalid");
  }
  std::uint64_t word = SplitMix64(
      kRapidV39LateFullOneStepChanceDomainId ^
      kRapidV39LateFullOneStepChanceRunSeed);
  for (std::uint64_t value : std::array<std::uint64_t, 7>{
           generation, pair_index, world_index, chance_ordinal,
           semantic_scope_id, invocation_index, sorted_candidate_ids.size()}) {
    word = SplitMix64(word ^ value);
  }
  for (std::uint16_t candidate : sorted_candidate_ids) {
    word = SplitMix64(word ^ candidate);
  }
  return word;
}

inline constexpr std::uint64_t StableTraceStart() {
  return StableBytesHash("evaluation-trace:v2");
}

inline constexpr std::uint64_t StableTraceAppend(std::uint64_t hash,
                                                 std::string_view record) {
  const std::uint64_t length = record.size();
  for (int shift = 56; shift >= 0; shift -= 8) {
    hash ^= static_cast<unsigned char>(length >> shift);
    hash *= 0x100000001B3ULL;
  }
  return StableBytesHashUpdate(hash, record);
}

enum class PolicyKind {
  kBuiltinStochastic,
  kBuiltinDeterministic,
  kTorchscriptStochastic,
  kTorchscriptLogitsStochastic,
  kNeuralSearchDeterministic,
};

struct PolicyRuntime {
  std::string_view name;
  bool probability_sampling;
  bool verbose_trace;
  bool information_inference_timing;

  friend constexpr bool operator==(const PolicyRuntime&,
                                   const PolicyRuntime&) = default;
};

inline constexpr PolicyRuntime PolicyRuntimeContract(PolicyKind kind) {
  switch (kind) {
  case PolicyKind::kBuiltinStochastic:
    return {"builtin_stochastic", true, false, false};
  case PolicyKind::kBuiltinDeterministic:
    return {"builtin_deterministic", false, true, false};
  case PolicyKind::kTorchscriptStochastic:
    return {"torchscript_stochastic", true, false, true};
  case PolicyKind::kTorchscriptLogitsStochastic:
    return {"torchscript_logits_stochastic", true, false, true};
  case PolicyKind::kNeuralSearchDeterministic:
    return {"neural_search_deterministic", false, true, false};
  }
  throw std::invalid_argument("unknown policy kind");
}

inline bool IsTimingField(std::string_view name) {
  return name == "timing" || name == "thread_schedule" ||
         name.ends_with("_ns");
}

inline void RemoveTimingFields(nlohmann::json& value) {
  if (value.is_object()) {
    for (auto field = value.begin(); field != value.end();) {
      if (IsTimingField(field.key())) {
        field = value.erase(field);
      } else {
        RemoveTimingFields(field.value());
        ++field;
      }
    }
  } else if (value.is_array()) {
    for (nlohmann::json& entry : value) RemoveTimingFields(entry);
  }
}

inline std::string CanonicalTraceRecord(std::uint64_t decision_index,
                                        nlohmann::json verbose) {
  RemoveTimingFields(verbose);
  return nlohmann::json{{"decision_index", decision_index},
                        {"verbose", std::move(verbose)}}
      .dump();
}

enum class EvaluationSet {
  kDevelopment,
  kTune,
  kHoldout,
  kValidation,
  kRapidTrend,
  kRapidConfirmation,
  kLearnerAblationV1Screen,
  kLearnerAblationV1Confirmation,
  kLearnerAblationV2Screen,
  kLearnerAblationV2Confirmation,
  kLearnerReplicationV1,
  kLearnerRecoveryV1Screen,
  kLearnerRecoveryV1Confirmation,
  kLearnerRecoveryV2Screen,
  kLearnerRecoveryV2Confirmation,
  kLearnerMultigenerationV1Confirmation,
  kLearnerMultigenerationV2Confirmation,
  kLearnerMultigenerationReplicationV1,
  kLearnerSuccessConditioningV1Screen,
  kLearnerSuccessConditioningV1Confirmation,
  kLearnerOneStepDaggerV1Screen,
  kLearnerOneStepDaggerV1Confirmation,
  kLearnerOneStepCrossfitV1Screen,
  kLearnerOneStepCrossfitV1Confirmation,
  kLearnerOneStepHalfstepV1Screen,
  kLearnerOneStepHalfstepV1Confirmation,
  kLearnerSeatRouterV1Screen,
  kLearnerSeatRouterV1Confirmation,
  kLearnerResidualCompositionV1Screen,
  kLearnerResidualCompositionV1Confirmation,
  kLearnerNeuralPriorHeuristicLeafV1Screen,
  kLearnerNeuralPriorHeuristicLeafV1Confirmation,
  kLearnerOneStepPreferenceV1Screen,
  kLearnerOneStepPreferenceV1Confirmation,
  kLearnerOneStepPreferenceV1Replication,
  kLearnerPublicAgeRouterV1Screen,
  kLearnerPublicAgeRouterV1Confirmation,
  kLearnerPublicAgeRouterV1Replication,
  kLearnerAnchoredStructuredV1Screen,
  kLearnerAnchoredStructuredV1Confirmation,
  kLearnerAnchoredStructuredV1Replication,
  kLearnerAnchoredFrozenV1Screen,
  kLearnerAnchoredFrozenV1Confirmation,
  kLearnerAnchoredFrozenV1Replication,
  kLearnerAnchoredRuntimeFrozenV1Screen,
  kLearnerAnchoredRuntimeFrozenV1Confirmation,
  kLearnerAnchoredRuntimeFrozenV1Replication,
  kLearnerPopulationCrossplayV1Development,
  kLearnerPopulationCrossplayV1Confirmation,
  kLearnerRegularizedPgV1Calibration,
  kLearnerRegularizedPgV1Development,
  kSelection,
  kNeuralValidation,
  kTestV1,
};

struct RootDomain {
  std::uint64_t begin;
  std::uint64_t end;

  friend constexpr bool operator==(const RootDomain&,
                                   const RootDomain&) = default;
};

inline constexpr RootDomain EvaluationRootDomain(EvaluationSet set) {
  switch (set) {
  case EvaluationSet::kDevelopment:
    return {31280, 31408};
  case EvaluationSet::kTune:
    return {31408, 31536};
  case EvaluationSet::kHoldout:
    return {31536, 31664};
  case EvaluationSet::kValidation:
    return {31664, 31920};
  case EvaluationSet::kRapidTrend:
    return {50000, 50032};
  case EvaluationSet::kRapidConfirmation:
    return {50128, 50192};
  case EvaluationSet::kLearnerAblationV1Screen:
    return {50256, 50272};
  case EvaluationSet::kLearnerAblationV1Confirmation:
    return {50384, 50416};
  case EvaluationSet::kLearnerAblationV2Screen:
    return {50512, 50528};
  case EvaluationSet::kLearnerAblationV2Confirmation:
    return {50640, 50672};
  case EvaluationSet::kLearnerReplicationV1:
    return {50800, 50864};
  case EvaluationSet::kLearnerRecoveryV1Screen:
    return {50928, 50944};
  case EvaluationSet::kLearnerRecoveryV1Confirmation:
    return {51056, 51088};
  case EvaluationSet::kLearnerRecoveryV2Screen:
    return {51200, 51216};
  case EvaluationSet::kLearnerRecoveryV2Confirmation:
    return {51328, 51360};
  case EvaluationSet::kLearnerMultigenerationV1Confirmation:
    return {51456, 51488};
  case EvaluationSet::kLearnerMultigenerationV2Confirmation:
    return {51584, 51616};
  case EvaluationSet::kLearnerMultigenerationReplicationV1:
    return {51712, 51776};
  case EvaluationSet::kLearnerSuccessConditioningV1Screen:
    return {51840, 51856};
  case EvaluationSet::kLearnerSuccessConditioningV1Confirmation:
    return {51968, 52000};
  case EvaluationSet::kLearnerOneStepDaggerV1Screen:
    return {52096, 52112};
  case EvaluationSet::kLearnerOneStepDaggerV1Confirmation:
    return {52224, 52256};
  case EvaluationSet::kLearnerOneStepCrossfitV1Screen:
    return {52352, 52368};
  case EvaluationSet::kLearnerOneStepCrossfitV1Confirmation:
    return {52480, 52512};
  case EvaluationSet::kLearnerOneStepHalfstepV1Screen:
    return {52608, 52624};
  case EvaluationSet::kLearnerOneStepHalfstepV1Confirmation:
    return {52736, 52768};
  case EvaluationSet::kLearnerSeatRouterV1Screen:
    return {52864, 52880};
  case EvaluationSet::kLearnerSeatRouterV1Confirmation:
    return {52992, 53024};
  case EvaluationSet::kLearnerResidualCompositionV1Screen:
    return {53120, 53136};
  case EvaluationSet::kLearnerResidualCompositionV1Confirmation:
    return {53248, 53280};
  case EvaluationSet::kLearnerNeuralPriorHeuristicLeafV1Screen:
    return {53376, 53392};
  case EvaluationSet::kLearnerNeuralPriorHeuristicLeafV1Confirmation:
    return {53504, 53536};
  case EvaluationSet::kLearnerOneStepPreferenceV1Screen:
    return {53632, 53648};
  case EvaluationSet::kLearnerOneStepPreferenceV1Confirmation:
    return {53760, 53792};
  case EvaluationSet::kLearnerOneStepPreferenceV1Replication:
    return {53888, 53952};
  case EvaluationSet::kLearnerPublicAgeRouterV1Screen:
    return {54016, 54032};
  case EvaluationSet::kLearnerPublicAgeRouterV1Confirmation:
    return {54144, 54176};
  case EvaluationSet::kLearnerPublicAgeRouterV1Replication:
    return {54272, 54336};
  case EvaluationSet::kLearnerAnchoredStructuredV1Screen:
    return {54400, 54416};
  case EvaluationSet::kLearnerAnchoredStructuredV1Confirmation:
    return {54528, 54560};
  case EvaluationSet::kLearnerAnchoredStructuredV1Replication:
    return {54656, 54720};
  case EvaluationSet::kLearnerAnchoredFrozenV1Screen:
    return {54784, 54800};
  case EvaluationSet::kLearnerAnchoredFrozenV1Confirmation:
    return {54912, 54944};
  case EvaluationSet::kLearnerAnchoredFrozenV1Replication:
    return {55040, 55104};
  case EvaluationSet::kLearnerAnchoredRuntimeFrozenV1Screen:
    return {55168, 55184};
  case EvaluationSet::kLearnerAnchoredRuntimeFrozenV1Confirmation:
    return {55296, 55328};
  case EvaluationSet::kLearnerAnchoredRuntimeFrozenV1Replication:
    return {55424, 55488};
  case EvaluationSet::kLearnerPopulationCrossplayV1Development:
    return {57216, 57280};
  case EvaluationSet::kLearnerPopulationCrossplayV1Confirmation:
    return {57280, 57344};
  case EvaluationSet::kLearnerRegularizedPgV1Calibration:
    return {57344, 57360};
  case EvaluationSet::kLearnerRegularizedPgV1Development:
    return {57360, 57424};
  case EvaluationSet::kSelection:
    return {60000, 60512};
  case EvaluationSet::kNeuralValidation:
    return {60512, 61536};
  case EvaluationSet::kTestV1:
    return {40000, 48192};
  }
  throw std::invalid_argument("unknown evaluation set");
}

inline constexpr bool IsRootRangeInDomain(RootDomain domain,
                                          std::uint64_t root_start,
                                          std::uint64_t root_count) {
  return root_count > 0 && root_start >= domain.begin &&
         root_start < domain.end && root_count <= domain.end - root_start;
}

inline constexpr bool IsRootRangeInDomain(EvaluationSet set,
                                          std::uint64_t root_start,
                                          std::uint64_t root_count) {
  return IsRootRangeInDomain(EvaluationRootDomain(set), root_start,
                             root_count);
}

inline constexpr std::uint64_t BeliefWord(std::uint64_t knowledge_hash,
                                          std::uint64_t sample_index) {
  return SplitMix64(
      SplitMix64(knowledge_hash ^ kBeliefSplitId) ^ sample_index);
}

inline constexpr std::uint64_t PlanningChanceWord(
    std::uint64_t knowledge_hash, std::uint64_t action_id,
    std::uint64_t world_id, std::uint64_t depth,
    std::uint64_t invocation_index) {
  std::uint64_t word =
      SplitMix64(knowledge_hash ^ kPlanningChanceSplitId);
  word = SplitMix64(word ^ action_id);
  word = SplitMix64(word ^ world_id);
  word = SplitMix64(word ^ depth);
  return SplitMix64(word ^ invocation_index);
}

inline constexpr std::uint64_t IsmctsBeliefWord(
    std::uint64_t schedule_id, std::uint64_t knowledge_hash,
    std::uint64_t simulation_index) {
  std::uint64_t word = SplitMix64(schedule_id ^ kIsmctsSplitId);
  word = SplitMix64(word ^ knowledge_hash);
  word = SplitMix64(word ^ simulation_index);
  return SplitMix64(word ^ kIsmctsBeliefLane);
}

inline std::uint64_t IsmctsChanceWord(
    std::uint64_t schedule_id, std::uint64_t knowledge_hash,
    std::uint64_t simulation_index, std::uint64_t semantic_scope_id,
    std::uint64_t invocation_index, std::uint64_t chance_ordinal,
    const std::vector<std::uint16_t>& sorted_candidate_ids) {
  if (!std::is_sorted(sorted_candidate_ids.begin(),
                      sorted_candidate_ids.end())) {
    throw std::invalid_argument("ISMCTS chance candidate IDs must be sorted");
  }
  std::uint64_t word = SplitMix64(schedule_id ^ kIsmctsSplitId);
  word = SplitMix64(word ^ knowledge_hash);
  word = SplitMix64(word ^ simulation_index);
  word = SplitMix64(word ^ kIsmctsChanceLane);
  word = SplitMix64(word ^ semantic_scope_id);
  word = SplitMix64(word ^ invocation_index);
  word = SplitMix64(word ^ chance_ordinal);
  word = SplitMix64(word ^ sorted_candidate_ids.size());
  for (std::uint16_t candidate : sorted_candidate_ids) {
    word = SplitMix64(word ^ candidate);
  }
  return word;
}

inline std::uint64_t ChanceWord(
    std::uint64_t root_seed, std::uint32_t semantic_scope_id,
    std::uint32_t invocation_index,
    const std::vector<std::uint16_t>& sorted_candidate_ids) {
  if (!std::is_sorted(sorted_candidate_ids.begin(),
                      sorted_candidate_ids.end())) {
    throw std::invalid_argument("chance candidate IDs must be sorted");
  }
  std::uint64_t word = SplitMix64(root_seed ^ kChanceSplitId);
  word = SplitMix64(word ^ semantic_scope_id);
  word = SplitMix64(word ^ invocation_index);
  word = SplitMix64(word ^ sorted_candidate_ids.size());
  for (std::uint16_t candidate : sorted_candidate_ids) {
    word = SplitMix64(word ^ candidate);
  }
  return word;
}

inline std::uint64_t PolicyWord(std::uint64_t root_seed, int seat,
                                std::uint64_t policy_id,
                                std::uint64_t decision_index) {
  if (seat < 0 || seat > 1) {
    throw std::invalid_argument("policy seat must be zero or one");
  }
  std::uint64_t word = SplitMix64(root_seed ^ kPolicySplitId);
  word = SplitMix64(word ^ static_cast<std::uint64_t>(seat));
  word = SplitMix64(word ^ policy_id);
  return SplitMix64(word ^ decision_index);
}

inline std::uint64_t SelfPlayPolicyWord(
    std::uint64_t root_seed, int logical_seat, std::uint64_t policy_id,
    std::uint64_t branching_index) {
  if (logical_seat < 0 || logical_seat > 1) {
    throw std::invalid_argument("self-play logical seat must be zero or one");
  }
  std::uint64_t word = SplitMix64(root_seed ^ kSelfPlayPolicySplitId);
  word = SplitMix64(word ^ static_cast<std::uint64_t>(logical_seat));
  word = SplitMix64(word ^ policy_id);
  return SplitMix64(word ^ branching_index);
}

inline double UnitInterval(std::uint64_t word) {
  return static_cast<double>(word >> 11) / 9007199254740992.0;
}

inline constexpr double kMaskedPolicyLogit = -1.0e9;

inline std::vector<double> MaskedLogitsToProbabilities(
    const std::vector<double>& logits, const std::vector<bool>& legal) {
  if (logits.empty() || logits.size() != legal.size()) {
    throw std::invalid_argument("masked logits shape mismatch");
  }
  double maximum = -std::numeric_limits<double>::infinity();
  std::size_t legal_count = 0;
  for (std::size_t action = 0; action < logits.size(); ++action) {
    if (!std::isfinite(logits[action])) {
      throw std::invalid_argument("masked logits are not finite");
    }
    if (!legal[action]) {
      if (logits[action] != kMaskedPolicyLogit) {
        throw std::invalid_argument("masked logits have an illegal-action value");
      }
      continue;
    }
    maximum = std::max(maximum, logits[action]);
    ++legal_count;
  }
  if (legal_count == 0) {
    throw std::invalid_argument("masked logits have no legal action");
  }
  std::vector<double> probabilities;
  probabilities.reserve(legal_count);
  double total = 0.0;
  for (std::size_t action = 0; action < logits.size(); ++action) {
    if (!legal[action]) continue;
    const double probability = std::exp(logits[action] - maximum);
    probabilities.push_back(probability);
    total += probability;
  }
  if (!std::isfinite(total) || total <= 0.0) {
    throw std::invalid_argument("masked logits probability sum is invalid");
  }
  for (double& probability : probabilities) probability /= total;
  return probabilities;
}

inline std::size_t SampleIndex(const std::vector<double>& probabilities,
                               double unit) {
  if (probabilities.empty() || unit < 0.0 || unit >= 1.0) {
    throw std::invalid_argument("invalid categorical input");
  }
  double total = 0.0;
  for (double probability : probabilities) {
    if (!std::isfinite(probability) || probability < 0.0) {
      throw std::invalid_argument("invalid categorical probability");
    }
    total += probability;
  }
  if (!std::isfinite(total) || total <= 0.0) {
    throw std::invalid_argument("invalid categorical probability sum");
  }
  double cumulative = 0.0;
  for (std::size_t index = 0; index < probabilities.size(); ++index) {
    cumulative += probabilities[index] / total;
    if (cumulative > unit) return index;
  }
  return probabilities.size() - 1;
}

}
