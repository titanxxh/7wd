// Rules and state transitions stay in the frozen engine. Nodes carry one scale per real seat.
#pragma once
#include "cpp/ai/ladder_search.h"
#include "halving.h"
#include "direct.h"
namespace open_spiel::seven_wonders_duel::engine16 {
using ladder::Scores;
using ladder::Trial;
using ladder::Stop;
using ladder::ReplyMode;
struct Decision {
  explicit Decision(const DuelState& state) : root(state) {}
  Node root;
  std::uint64_t word = 0;
  std::uint64_t knowledge = 0;
  std::uint64_t belief = 0;
  std::vector<Action> wins;
  std::vector<Trial> trials;
  Scores target;
  Action action = kInvalidAction;
};
using ladder::ReplyCache;
using ladder::ReplyProof;
using ladder::ReplyStatus;
struct Switches {
  Config geometry;
  int tier;
  bool strict;
  double c_scale=0.10;
};
struct Metrics : ladder::Metrics {
  std::uint64_t cut=0,cut_actions=0,verified=0,checks=0,filtered=0,lookups=0,compares=0;
  std::uint64_t reply_ns=0,hash_find_ns=0,fast_branches=0;
};
class Search {
 public:
  Search(const DuelState& state, std::uint64_t word, bool enabled,
         bool audit, bool save_leaves, Metrics& metrics, const Switches&, DuelState::ChildBuffer&,
         ReplyMode reply = ReplyMode::kOff);

  const DuelState& Request() const;
  // True once the real action and the supervision target are both ready.
  bool Predict(std::span<const float> logits, float value);
  const Decision& Result() const { return decision_; }

 private:
  struct Branch {
    Branch(const DuelState& state,std::uint64_t k,Branch* chain)
        : key(k), next(chain), representative(state), node(state) {}
    std::uint64_t key;
    Branch* next;
    DuelState representative;
    Node node;
  };
  bool Start();
  bool Descend();
  void Finish(Stop reason, Player from, double result);
  Branch* Find(const DuelState& state,std::uint64_t key);
  std::vector<Action> Wins(const DuelState&,std::unique_ptr<DuelState>* world=nullptr);
  Switches opt_;
  DuelState::ChildBuffer& scratch_;
  std::array<Branch*,128> buckets_{};

  const DuelState& state_;
  const bool enabled_;
  const bool audit_;
  const bool save_leaves_;
  Metrics& metrics_;
  const ReplyMode reply_mode_;
  ReplyCache replies_;
  Decision decision_;
  Halving schedule_;
  std::vector<WeightedWorld> worlds_;
  Scores weights_;
  std::deque<Branch> tree_;
  std::vector<std::pair<Node*, int>> path_;
  std::unique_ptr<DuelState> owned_;
  DuelState* simulation_ = nullptr;
  Node* pending_ = nullptr;
};

}  // namespace open_spiel::seven_wonders_duel::engine16
