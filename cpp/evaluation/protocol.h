#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace duel::evaluation {

inline constexpr std::uint64_t kChanceSplitId = 0x4348414E43450001ULL;
inline constexpr std::uint64_t kPolicySplitId = 0x504F4C4943590001ULL;
inline constexpr std::uint64_t kBeliefSplitId = 0x42454C4945460001ULL;
inline constexpr std::uint64_t kPlanningChanceSplitId =
    0x504C414E43480001ULL;
inline constexpr std::uint64_t kIsmctsSplitId =
    0x49534D4354530001ULL;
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

inline constexpr std::uint64_t StableBytesHash(std::string_view value) {
  std::uint64_t hash = 0xCBF29CE484222325ULL;
  for (unsigned char byte : value) {
    hash ^= byte;
    hash *= 0x100000001B3ULL;
  }
  return hash;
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
    std::uint64_t policy_id, std::uint64_t knowledge_hash,
    std::uint64_t simulation_index) {
  std::uint64_t word = SplitMix64(policy_id ^ kIsmctsSplitId);
  word = SplitMix64(word ^ knowledge_hash);
  word = SplitMix64(word ^ simulation_index);
  return SplitMix64(word ^ kIsmctsBeliefLane);
}

inline std::uint64_t IsmctsChanceWord(
    std::uint64_t policy_id, std::uint64_t knowledge_hash,
    std::uint64_t simulation_index, std::uint64_t semantic_scope_id,
    std::uint64_t invocation_index, std::uint64_t chance_ordinal,
    const std::vector<std::uint16_t>& sorted_candidate_ids) {
  if (!std::is_sorted(sorted_candidate_ids.begin(),
                      sorted_candidate_ids.end())) {
    throw std::invalid_argument("ISMCTS chance candidate IDs must be sorted");
  }
  std::uint64_t word = SplitMix64(policy_id ^ kIsmctsSplitId);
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

inline double UnitInterval(std::uint64_t word) {
  return static_cast<double>(word >> 11) / 9007199254740992.0;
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
