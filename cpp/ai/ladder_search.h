#pragma once

#include <array>
#include <cstdint>
#include <deque>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "cpp/ai/political_reply.h"

namespace open_spiel::seven_wonders_duel::ladder {

inline constexpr int kSimulations = 16;
inline constexpr int kChoiceDepth = 5;

using Scores = std::vector<double>;

struct Node {
  explicit Node(const DuelState& state);
  Node(Player player, std::vector<Action> legal);
  void Predict(std::span<const float> logits, float value);
  void Backup(int index, Player from, double result);
  Scores Improved() const;
  int Select() const;
  double Scale() const;

  Player player;
  std::vector<Action> legal;
  Scores logits;
  double value = 0;
  int count = 0;
  std::vector<int> visits;
  Scores sums;
};

// One draw per legal action, reused in both rounds and for the final move.
struct Halving {
  void Start(const Node& node, std::uint64_t word);
  int Next(const Node& node);
  int Winner(const Node& node) const;
  Scores perturbed;
  std::vector<int> order;
};

struct Metrics {
  std::uint64_t belief_ns = 0;
  std::uint64_t proof_ns = 0;
  std::uint64_t transition_ns = 0;
  std::uint64_t backup_ns = 0;
  std::uint64_t checked_actions = 0;
  std::uint64_t winning_actions = 0;
  std::uint64_t internal_hits = 0;
  std::uint64_t collisions = 0;
  ReplyTiming reply;
};

std::vector<Action> ImmediateWins(const DuelState& state, Metrics& metrics,
                                  std::unique_ptr<DuelState>* projection = nullptr);
bool SameNode(const DuelState& left, const DuelState& right);
void CheckWorlds(const DuelState& state, std::span<const WeightedWorld> worlds,
                 bool audit);
Action RealChance(const DuelState& state, std::uint64_t seed);

enum class Stop { kTerminal, kProof, kNew, kLimit, kPoliticalReply };

struct Trial {
  int world;
  int depth;
  std::vector<Action> actions;
  Stop stop;
  Player from;
  double result;
  Scores leaf_logits;
  ReplyTrace reply;
  friend bool operator==(const Trial&, const Trial&) = default;
};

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

// A search owns exactly one real decision. Prediction requests stop at
// the root or the first new leaf. No second simulation can be in flight.
class Search {
 public:
  Search(const DuelState& state, std::uint64_t word, bool enabled,
         bool audit, bool save_leaves, Metrics& metrics,
         ReplyMode reply = ReplyMode::kOff);

  const DuelState& Request() const;
  // True once the real action and the supervision target are both ready.
  bool Predict(std::span<const float> logits, float value);
  const Decision& Result() const { return decision_; }

 private:
  struct Branch {
    explicit Branch(const DuelState& state)
        : key(KnowledgeHash(state, state.CurrentPlayer())),
          representative(state), node(state) {}
    std::uint64_t key;
    DuelState representative;
    Node node;
  };
  bool Start();
  bool Descend();
  void Finish(Stop reason, Player from, double result);
  Branch* Find(const DuelState& state);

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
  std::unique_ptr<DuelState> simulation_;
  Node* pending_ = nullptr;
};

}  // namespace open_spiel::seven_wonders_duel::ladder
