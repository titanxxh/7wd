#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace duel::evaluation {

inline constexpr std::uint64_t kChanceSplitId = 0x4348414E43450001ULL;
inline constexpr std::uint64_t kPolicySplitId = 0x504F4C4943590001ULL;

inline constexpr std::uint64_t SplitMix64(std::uint64_t value) {
  std::uint64_t mixed = value + 0x9E3779B97F4A7C15ULL;
  mixed = (mixed ^ (mixed >> 30)) * 0xBF58476D1CE4E5B9ULL;
  mixed = (mixed ^ (mixed >> 27)) * 0x94D049BB133111EBULL;
  return mixed ^ (mixed >> 31);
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
