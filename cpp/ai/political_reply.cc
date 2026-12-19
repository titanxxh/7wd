#include "cpp/ai/political_reply.h"

#include <algorithm>
#include <array>
#include <bitset>
#include <chrono>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <utility>

#include "cpp/ai/ladder_search.h"

namespace open_spiel::seven_wonders_duel::ladder {
namespace {

using generated::ActionKind;
using generated::BuildingSubtype;
using Clock = std::chrono::steady_clock;
using Observation = std::array<float, kObservationTensorSize>;
using KnownSet = std::bitset<generated::kMaterialCount>;
using Differences = std::array<int, 6>;

int Deficit(const Differences& d) {
  int result = 0;
  for (int lead : d) result += std::max(0, 1 - lead);
  return result;
}

struct PublicBoard {
  // Offsets from WriteObservationHeader. Never inspect serialized referee
  // state or infer a decree from a canonical assignment to a hidden slot.
  explicit PublicBoard(const DuelState& state, Player p) {
    static_assert(kObservationHeaderWidth == 138 && kPlacementTensorWidth == 6);
    state.ObservationTensor(p, absl::MakeSpan(obs));
    for (int i = 0; i < 6; ++i) {
      lead[i] = obs[22 + 6*p + i] - obs[22 + 6*(1-p) + i];
    }
    reserve = obs[34 + p];
    for (int i = kObservationHeaderWidth; i < obs.size(); i += kPlacementTensorWidth) {
      if (!obs[i+1]) continue;
      const MaterialIndex index = static_cast<int>(obs[i+1]) - 1;
      known.set(index);
      const auto ref = ToMaterialRef(index).value();
      const auto zone = static_cast<Zone>(static_cast<int>(obs[i+2]) - 1);
      const auto flags = static_cast<MaterialFlags>(obs[i+5]);
      if (ref.kind == MaterialKind::kBuilding) {
        if (zone == Zone::kPlayerArea && obs[i+4] == p + 2 &&
            (flags & static_cast<MaterialFlags>(MaterialFlag::kConstructed)) &&
            generated::kBuildings[ref.id-1].type == generated::BuildingType::kBlue) {
          ++blue;
        }
      } else if (ref.kind == MaterialKind::kDecree && zone == Zone::kBoard &&
                 (flags & static_cast<MaterialFlags>(MaterialFlag::kFaceUp))) {
        ++decrees;
        const int d = lead.at(static_cast<int>(obs[i+3])/10 - 1);
        if (ref.id == 9) nine = (d > 0) - (d < 0);
        if (ref.id == 12 && d > 0) blue += 2;
      }
    }
  }

  int Operations() const { return blue >= 4 ? 3 : blue >= 2 ? 2 : 1; }

  // Count the current Senate operation and contiguous pending operations
  // from this senator, not operations from an intervening military token.
  int Remaining(NodeKind kind, Player p, NodeSource source) const {
    if (obs[5] != source) return 0;
    switch (kind) {
      case NodeKind::kChooseConspiratorAction:
      case NodeKind::kPlaceInfluence:
        return 1;
      case NodeKind::kSenateActionsLeft:
      case NodeKind::kSenateActionsCenter:
      case NodeKind::kSenateActionsRight:
        break;
      default:
        return 0;
    }
    int count = 1;
    for (int i = static_cast<int>(obs[41]) - 1; i >= 0; --i) {
      const int base = 42 + 3*i;
      if (obs[base] != static_cast<int>(kind)+1 || obs[base+1] != p+5 ||
          obs[base+2] != source) break;
      ++count;
    }
    return count;
  }

  Observation obs;
  KnownSet known;
  Differences lead;
  int reserve = 0, decrees = 0, blue = 0, nine = 0;
};

struct Senator {
  Action action;
  NodeSource source;
  bool conspirator;
};

std::vector<Senator> Candidates(const DuelState& state) {
  std::vector<Senator> senators;
  for (Action a : state.LegalActionList()) {
    const auto* move = generated::DecodeAction(a);
    if (move->kind != ActionKind::kConstructBuilding) continue;
    const auto id = move->arguments[0];
    const auto& card = generated::kBuildings[id-1];
    if (card.subtype != BuildingSubtype::kPolitician &&
        card.subtype != BuildingSubtype::kConspirator) continue;
    senators.push_back({a, MaterialNodeSource(*ToMaterialIndex({MaterialKind::kBuilding, id})),
                        card.subtype == BuildingSubtype::kConspirator});
  }
  return senators;
}

struct Edge {
  std::shared_ptr<const DuelState> parent;
  std::vector<Action> line;
  int remaining;  // Non-forced choices left after playing this edge.
  bool pure;
};

struct Seen {
  Observation obs;
  std::vector<Action> legal;
  int remaining;
};

// A stack per senator permits deterministic round-robin scheduling even if
// a single senator has hundreds of continuations. Siblings share one parent.
struct Cursor {
  Senator senator;
  std::vector<Edge> stack;
  std::vector<Seen> seen;

  bool Duplicate(const PublicBoard& board, const std::vector<Action>& legal, int c) {
    for (const auto& entry : seen) {
      if (entry.remaining == c && entry.obs == board.obs && entry.legal == legal) {
        return true;
      }
    }
    seen.push_back({board.obs, legal, c});
    return false;
  }
};

class Enumeration {
 public:
  Enumeration(const DuelState& root, const PublicBoard& initial, ReplyTrace& trace,
              ReplyOptions options)
      : root_(root), initial_(initial), trace_(trace), options_(options),
        p_(root.CurrentPlayer()) {}

  ReplyProof Run(const std::vector<Senator>& senators, int remaining) {
    for (int h = 2; h <= std::min(remaining, 4); ++h) {
      for (bool conspirator : {true, false}) {
        std::vector<Cursor> cursors;
        for (const auto& senator : senators) {
          if (senator.conspirator != conspirator) continue;
          const int d = Deficit(initial_.lead);
          if (options_.prune && (conspirator ? (d != 1 || !initial_.reserve)
                                             : d > std::min(initial_.Operations(), h-1))) {
            ++trace_.pruned;
            continue;
          }
          cursors.push_back({senator, {{nullptr, {senator.action}, h-1, true}}, {}});
        }
        bool active;
        do {
          active = false;
          for (auto& cursor : cursors) {
            if (cursor.stack.empty()) continue;
            if (trace_.advances == options_.budget) {
              trace_.status = ReplyStatus::kLimit;
              return {};
            }
            ++trace_.advances;
            auto proof = Advance(cursor, h);
            if (!proof.line.empty()) {
              trace_.status = ReplyStatus::kPolitical;
              return proof;
            }
            active |= !cursor.stack.empty();
          }
        } while (active);
      }
      if (!trace_.excluded) trace_.checked = h;
    }
    trace_.status = trace_.excluded ? ReplyStatus::kOutside : ReplyStatus::kExhausted;
    return {};
  }

 private:
  ReplyProof Advance(Cursor& cursor, int h) {
    auto edge = std::move(cursor.stack.back());
    cursor.stack.pop_back();
    auto state = std::make_shared<DuelState>(edge.parent ? *edge.parent : root_,
                                             edge.line.back());
    const PublicBoard board(*state, p_);
    if ((board.known & ~initial_.known).any() || state->IsChanceNode()) {
      ++trace_.excluded;
      return {};
    }
    if (state->IsTerminal()) {
      if (state->Terminal().reason == TerminalReason::kPolitical &&
          state->Terminal().winner == p_ && state->Returns()[p_] == 1) {
        return {std::move(edge.line), h - edge.remaining};
      }
      return {};
    }
    const auto kind = state->CurrentNodeKind();
    const int ops = board.Remaining(kind, p_, cursor.senator.source);
    if (state->CurrentPlayer() != p_ || state->Age() != root_.Age() || !ops) {
      ++trace_.excluded;
      return {};
    }
    if (edge.line.size() == 4) return {};
    const int c = edge.remaining;
    if (options_.prune && Deficit(board.lead) > std::min(ops, c)) {
      ++trace_.pruned;
      return {};
    }
    const auto& legal = state->LegalActionList();
    const int next = c - (legal.size() > 1);
    if (next < 0) return {};
    // In these phases the only side effect of moving cubes apart from
    // revealing decrees (excluded above) is a change of decree 9 control.
    // Never merge any descendant after such a change, even if reversed.
    const bool pure = edge.pure && board.nine == initial_.nine;
    if (options_.merge && pure && cursor.Duplicate(board, legal, c)) {
      ++trace_.merged;
      return {};
    }
    std::vector<std::pair<int, Action>> moves;
    for (Action a : legal) {
      const auto* move = generated::DecodeAction(a);
      auto lead = board.lead;
      int left = ops;
      switch (move->kind) {
        case ActionKind::kChooseConspiratorPlaceInfluence:
          break;
        case ActionKind::kPlaceInfluence:
          ++lead.at(move->arguments[0]-1);
          --left;
          break;
        case ActionKind::kMoveInfluence:
          --lead.at(move->arguments[0]-1);
          ++lead.at(move->arguments[1]-1);
          --left;
          break;
        default:
          continue;
      }
      const int d = Deficit(lead);
      if (options_.prune && d > std::min(left, next)) {
        ++trace_.pruned;
      } else {
        moves.emplace_back(d, a);
      }
    }
    std::sort(moves.rbegin(), moves.rend());
    for (auto [d, a] : moves) {
      auto& branch = cursor.stack.emplace_back(Edge{state, edge.line, next, pure});
      branch.line.push_back(a);
    }
    return {};
  }

  const DuelState& root_;
  const PublicBoard& initial_;
  ReplyTrace& trace_;
  ReplyOptions options_;
  Player p_;
};

}  // namespace

std::string_view ReplyName(ReplyStatus status) {
  switch (status) {
    case ReplyStatus::kNotChecked: return "none";
    case ReplyStatus::kImmediate: return "immediate";
    case ReplyStatus::kPhase: return "phase";
    case ReplyStatus::kNoSenator: return "no_senator";
    case ReplyStatus::kHiddenDecree: return "hidden_decree";
    case ReplyStatus::kDepth: return "depth";
    case ReplyStatus::kDeficit: return "deficit";
    case ReplyStatus::kOutside: return "outside";
    case ReplyStatus::kExhausted: return "exhausted";
    case ReplyStatus::kLimit: return "limit";
    case ReplyStatus::kPolitical: return "political_reply";
  }
  throw std::logic_error("unknown reply status");
}

ReplyProof PoliticalReply(const DuelState& state, int remaining, ReplyTrace& trace,
                          ReplyTiming& timing, const DuelState* canonical,
                          ReplyOptions options) {
  if (remaining < 1 || remaining >= kChoiceDepth || options.budget < 1 ||
      state.IsTerminal() || state.IsChanceNode() || state.LegalActionList().size() < 2) {
    throw std::invalid_argument("expected a non-forced internal decision");
  }
  const auto skip = [&](ReplyStatus reason) {
    trace.status = reason;
    return ReplyProof{};
  };
  if (state.CurrentNodeKind() != NodeKind::kPlayerTurn) return skip(ReplyStatus::kPhase);
  if (remaining < 2) return skip(ReplyStatus::kDepth);
  const auto senators = Candidates(state);
  if (senators.empty()) return skip(ReplyStatus::kNoSenator);
  const auto p = state.CurrentPlayer();
  const PublicBoard board(state, p);
  if (board.decrees != 6) return skip(ReplyStatus::kHiddenDecree);
  if (options.prune && Deficit(board.lead) > 3) return skip(ReplyStatus::kDeficit);
  for (const auto& senator : senators) {
    if (!board.known.test(senator.source - 1)) return skip(ReplyStatus::kOutside);
  }
  std::unique_ptr<DuelState> view;
  if (!canonical) {
    const auto start = Clock::now();
    DuelBeliefSampler sampler;
    view = sampler.CanonicalWorld(state, sampler.Project(state, p));
    timing.canonical_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
        Clock::now() - start).count();
    canonical = view.get();
  }
  const auto start = Clock::now();
  auto result = Enumeration(*canonical, board, trace, options).Run(senators, remaining);
  timing.enumerate_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
      Clock::now() - start).count();
  return result;
}

const ReplyProof* ReplyCache::Find(const DuelState& state, std::uint64_t key,
                                   int remaining, ReplyTrace& trace) const {
  for (const auto& entry : entries_) {
    if (entry.key != key || !SameNode(entry.representative, state)) continue;
    const bool won = !entry.proof.line.empty() && entry.proof.choices <= remaining;
    if (!won && remaining > entry.checked) continue;
    trace.status = won ? ReplyStatus::kPolitical : ReplyStatus::kExhausted;
    trace.cached_trial = entry.trial;
    trace.checked = entry.checked;
    static const ReplyProof empty;
    return won ? &entry.proof : &empty;
  }
  return nullptr;
}

void ReplyCache::Store(const DuelState& state, std::uint64_t key, int trial,
                       const ReplyTrace& trace, const ReplyProof& proof) {
  if (!proof.line.empty() || trace.checked > 0) {
    entries_.push_back({key, state, trial, trace.checked, proof});
  }
}

}  // namespace open_spiel::seven_wonders_duel::ladder
