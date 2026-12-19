#pragma once

#include <cstdint>
#include <deque>
#include <string_view>
#include <vector>

#include "cpp/bots/duel_belief.h"

namespace open_spiel::seven_wonders_duel::ladder {

inline constexpr int kReplyBudget = 256;
enum class ReplyMode { kOff, kOn, kUncached };
enum class ReplyStatus {
  kNotChecked, kImmediate, kPhase, kNoSenator, kHiddenDecree,
  kDepth, kDeficit, kOutside, kExhausted, kLimit, kPolitical
};

std::string_view ReplyName(ReplyStatus status);

// Deterministic per-trial accounting, separate from timings and tree visits.
struct ReplyTrace {
  ReplyStatus status = ReplyStatus::kNotChecked;
  int offset = 0;
  int depth = 0;
  int advances = 0;
  int pruned = 0;
  int merged = 0;
  int excluded = 0;
  int cached_trial = -1;
  int checked = 0;
  friend bool operator==(const ReplyTrace&, const ReplyTrace&) = default;
};

struct ReplyTiming {
  std::uint64_t canonical_ns = 0;
  std::uint64_t enumerate_ns = 0;
  std::uint64_t cache_ns = 0;
};

struct ReplyProof {
  std::vector<Action> line;
  int choices = 0;
};

struct ReplyOptions {
  int budget = kReplyBudget;
  bool prune = true;
  bool merge = true;
};

// The caller has already excluded a one-action win. A supplied canonical
// state must be the acting player's projection used by that check.
ReplyProof PoliticalReply(const DuelState& state, int remaining, ReplyTrace& trace,
                          ReplyTiming& timing, const DuelState* canonical = nullptr,
                          ReplyOptions options = {});

// Lifetime is one real root. A proof may terminate a trial before an
// inference request, so it need not have a corresponding policy node.
class ReplyCache {
 public:
  const ReplyProof* Find(const DuelState& state, std::uint64_t key, int remaining,
                         ReplyTrace& trace) const;
  void Store(const DuelState& state, std::uint64_t key, int trial,
             const ReplyTrace& trace, const ReplyProof& proof);

 private:
  struct Entry {
    std::uint64_t key;
    DuelState representative;
    int trial;
    int checked;
    ReplyProof proof;
  };
  std::deque<Entry> entries_;
};

}  // namespace open_spiel::seven_wonders_duel::ladder
