#include "cpp/ai/ladder_search.h"

#include <algorithm>
#include <bitset>
#include <chrono>
#include <cmath>
#include <numeric>
#include <stdexcept>

#include "cpp/bots/duel_search.h"
#include "cpp/evaluation/protocol.h"

namespace open_spiel::seven_wonders_duel::ladder {
namespace {

namespace protocol = ::duel::evaluation;
using Clock = std::chrono::steady_clock;

struct Timer {
  explicit Timer(std::uint64_t& ns) : total(ns) {}
  ~Timer() {
    total += std::chrono::duration_cast<std::chrono::nanoseconds>(
                 Clock::now() - start).count();
  }
  std::uint64_t& total;
  Clock::time_point start = Clock::now();
};

Scores Softmax(Scores scores) {
  const double top = *std::max_element(scores.begin(), scores.end());
  double sum = 0;
  for (double& x : scores) {
    x = std::exp(x - top);
    sum += x;
  }
  if (!std::isfinite(sum) || sum <= 0) {
    throw std::runtime_error("non-finite search policy");
  }
  for (double& x : scores) x /= sum;
  return scores;
}

double Gumbel(std::uint64_t word, Action action) {
  const auto bits = protocol::SplitMix64(word ^ action) >> 12;
  const double u = (static_cast<double>(bits) + 0.5) * 0x1p-52;
  return -std::log(-std::log(u));
}

double Uniform(std::uint64_t knowledge, std::uint64_t lane, int trial,
               int ordinal) {
  auto word = protocol::SplitMix64(knowledge ^ lane);
  word = protocol::SplitMix64(word ^ trial);
  return protocol::UnitInterval(protocol::SplitMix64(word ^ ordinal));
}

Action ChooseChance(ActionsAndProbs choices, double u) {
  std::sort(choices.begin(), choices.end());
  Scores p;
  p.reserve(choices.size());
  for (const auto& [action, weight] : choices) p.push_back(weight);
  return choices.at(protocol::SampleIndex(p, u)).first;
}

std::bitset<generated::kMaterialCount> Known(const DuelState& state, Player p) {
  std::array<float, kObservationTensorSize> observation;
  state.ObservationTensor(p, absl::MakeSpan(observation));
  std::bitset<generated::kMaterialCount> known;
  for (int i = kObservationHeaderWidth + 1; i < kObservationTensorSize;
       i += kPlacementTensorWidth) {
    if (observation[i]) known.set(static_cast<int>(observation[i]) - 1);
  }
  return known;
}

}  // namespace

Action RealChance(const DuelState& state, std::uint64_t seed) {
  const auto info = state.CurrentChanceDescriptor();
  const auto choices = state.ChanceOutcomes();
  if (!info || choices.size() != info->sorted_material_ids.size()) {
    throw std::logic_error("missing real chance descriptor");
  }
  const auto word = protocol::ChanceWord(
      seed, static_cast<std::uint32_t>(info->scope), info->invocation_index,
      info->sorted_material_ids);
  return ChooseChance(choices, protocol::UnitInterval(word));
}

Node::Node(const DuelState& state)
    : Node(state.CurrentPlayer(), state.LegalActionList()) {}

Node::Node(Player p, std::vector<Action> actions)
    : player(p), legal(std::move(actions)), visits(legal.size()),
      sums(legal.size()) {
  if ((p != 0 && p != 1) || legal.empty() ||
      std::adjacent_find(legal.begin(), legal.end(), std::greater_equal<>()) !=
          legal.end()) {
    throw std::invalid_argument("expected a player and sorted legal actions");
  }
}

void Node::Predict(std::span<const float> scores, float v) {
  if (scores.size() != legal.size() || !logits.empty() ||
      !std::isfinite(v) || std::abs(v) > 1 ||
      std::any_of(scores.begin(), scores.end(),
                  [](float x) { return !std::isfinite(x); })) {
    throw std::invalid_argument("invalid or duplicate search prediction");
  }
  logits.assign(scores.begin(), scores.end());
  value = v;
}

void Node::Backup(int index, Player from, double result) {
  ++count;
  ++visits.at(index);
  sums[index] += player == from ? result : -result;
}

double Node::Scale() const {
  return 0.1 * (50 + *std::max_element(visits.begin(), visits.end()));
}

Scores Node::Improved() const {
  if (count == 0) return Softmax(logits);
  // Normalize on visited actions only. Their total prior may be tiny.
  double high = -INFINITY;
  for (std::size_t i = 0; i < legal.size(); ++i) {
    if (visits[i]) high = std::max(high, logits[i]);
  }
  double sum = 0, weighted = 0;
  for (std::size_t i = 0; i < legal.size(); ++i) {
    if (!visits[i]) continue;
    const double weight = std::exp(logits[i] - high);
    weighted += weight * (sums[i] / visits[i]);
    sum += weight;
  }
  const double mix = (value + count * weighted / sum) / (1 + count);
  const double scale = Scale();
  Scores scores = logits;
  for (std::size_t i = 0; i < legal.size(); ++i) {
    scores[i] += scale * (visits[i] ? sums[i] / visits[i] : mix);
  }
  return Softmax(std::move(scores));
}

int Node::Select() const {
  auto scores = Improved();
  for (std::size_t i = 0; i < legal.size(); ++i) {
    scores[i] -= double(visits[i]) / (1 + count);
  }
  return std::max_element(scores.begin(), scores.end()) - scores.begin();
}

void Halving::Start(const Node& node, std::uint64_t word) {
  perturbed = node.logits;
  order.resize(node.legal.size());
  std::iota(order.begin(), order.end(), 0);
  for (int i : order) perturbed[i] += Gumbel(word, node.legal[i]);
  const auto size = std::min<std::size_t>(4, order.size());
  std::partial_sort(order.begin(), order.begin() + size, order.end(),
                    [&](int a, int b) {
                      return perturbed[a] == perturbed[b] ? a < b
                                                          : perturbed[a] > perturbed[b];
                    });
  order.resize(size);
}

static bool Better(const Node& node, const Scores& perturbed, int a, int b) {
  const double scale = node.Scale();
  const auto score = [&](int i) {
    return perturbed[i] + scale * (node.sums.at(i) / node.visits.at(i));
  };
  const auto first = score(a), second = score(b);
  return first == second ? a < b : first > second;
}

int Halving::Next(const Node& node) {
  // K=4: 4x2 + 2x4. K=3: 3x2 + 2x5. K=2: 2x8.
  if (order.size() > 2 && node.count == 2 * order.size()) {
    std::sort(order.begin(), order.end(),
              [&](int a, int b) { return Better(node, perturbed, a, b); });
    order.resize(2);
  }
  return order.at(node.count % order.size());
}

int Halving::Winner(const Node& node) const {
  if (node.count != kSimulations || order.size() != 2) {
    throw std::logic_error("unfinished root");
  }
  return Better(node, perturbed, order[0], order[1]) ? order[0] : order[1];
}

std::vector<Action> ImmediateWins(const DuelState& state, Metrics& metrics,
                                  std::unique_ptr<DuelState>* projection) {
  Timer timer(metrics.proof_ns);
  const auto& legal = state.LegalActionList();
  metrics.checked_actions += legal.size();
  if (state.Age() == 0) return {};  // Only the initial draft.
  const Player p = state.CurrentPlayer();
  // Never probe a real hidden assignment. In this ruleset an action can
  // change science, conflict or control through public tracks, known items
  // and its public pending effects. Unknown items have to be revealed to
  // contribute (in particular decree 9 can interrupt a Senate action).
  // Refuse any newly discovered identity, chance or follow-up decision.
  DuelBeliefSampler sampler;
  const auto start = Clock::now();
  auto view = sampler.CanonicalWorld(state, sampler.Project(state, p));
  if (projection) {
    metrics.reply.canonical_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
        Clock::now() - start).count();
  }
  DuelState::ChildBuffer scratch;
  std::vector<Action> wins;
  for (Action a : legal) {
    const auto& child = scratch.Play(*view, a);
    if (!child.IsTerminal() || child.Terminal().winner != p) continue;
    const auto reason = child.Terminal().reason;
    if (reason != TerminalReason::kMilitary &&
        reason != TerminalReason::kScientific &&
        reason != TerminalReason::kPolitical) continue;
    if ((Known(child, p) & ~Known(state, p)).none()) wins.push_back(a);
  }
  metrics.winning_actions += wins.size();
  if (projection) *projection = std::move(view);
  return wins;
}

void CheckWorlds(const DuelState& state, std::span<const WeightedWorld> worlds,
                 bool audit) {
  const Player p = state.CurrentPlayer();
  if (worlds.empty() || worlds.size() > kBeliefWorldLimit) {
    throw std::runtime_error("invalid world count");
  }
  long double sum = 0;
  std::array<const DuelState*, kBeliefWorldLimit> states;
  for (std::size_t i = 0; i < worlds.size(); ++i) {
    const auto& w = worlds[i];
    if (!w.state || !std::isfinite(w.weight) || w.weight <= 0 ||
        (i && w.id <= worlds[i - 1].id) || w.state->CurrentPlayer() != p ||
        w.state->LegalActionList() != state.LegalActionList()) {
      throw std::runtime_error("invalid search world");
    }
    states[i] = w.state.get();
    sum += w.weight;
  }
  if (!DuelBeliefSampler::SameKnowledge(state, {states.data(), worlds.size()}, p)) {
    throw std::runtime_error("invalid search world information");
  }
  if (std::abs(sum - 1.0L) > 1e-12L) {
    throw std::runtime_error("invalid search world weights");
  }
  if (!audit) return;
  const auto reference = SampleValidatedBelief(state, p, kBeliefWorldLimit);
  if (reference.size() != worlds.size()) {
    throw std::runtime_error("reference belief size differs");
  }
  for (std::size_t i = 0; i < worlds.size(); ++i) {
    if (reference[i].id != worlds[i].id ||
        reference[i].weight != worlds[i].weight ||
        reference[i].state->Serialize() != worlds[i].state->Serialize()) {
      throw std::runtime_error("reference belief differs");
    }
  }
}

Search::Search(const DuelState& state, std::uint64_t word, bool enabled,
               bool audit, bool save_leaves, Metrics& metrics, ReplyMode reply)
    : state_(state), enabled_(enabled), audit_(audit),
      save_leaves_(save_leaves), metrics_(metrics), reply_mode_(reply), decision_(state) {
  decision_.word = word;
}

const DuelState& Search::Request() const {
  if (decision_.action != kInvalidAction) throw std::logic_error("finished root");
  return simulation_ ? *simulation_ : state_;
}

bool Search::Start() {
  auto& d = decision_;
  auto& root = d.root;
  if (!enabled_ || root.legal.size() == 1) {
    d.target = root.Improved();
    d.action = root.legal.at(protocol::SampleIndex(
        d.target, protocol::UnitInterval(d.word)));
    return true;
  }
  d.wins = ImmediateWins(state_, metrics_);
  if (!d.wins.empty()) {
    Scores subset;
    double best = -INFINITY;
    for (Action a : d.wins) {
      const int i = std::lower_bound(root.legal.begin(), root.legal.end(), a) -
                    root.legal.begin();
      subset.push_back(root.logits[i]);
      const double score = root.logits[i] + Gumbel(d.word, a);
      if (score > best) {
        best = score;
        d.action = a;
      }
    }
    subset = Softmax(std::move(subset));
    d.target.resize(root.legal.size());
    for (std::size_t i = 0; i < d.wins.size(); ++i) {
      d.target[std::lower_bound(root.legal.begin(), root.legal.end(), d.wins[i]) -
               root.legal.begin()] = subset[i];
    }
    return true;
  }
  schedule_.Start(root, d.word);
  d.trials.reserve(kSimulations);
  path_.reserve(kChoiceDepth);
  Timer timer(metrics_.belief_ns);
  d.knowledge = KnowledgeHash(state_, root.player);
  worlds_ = DuelBeliefSampler().Sample(state_, root.player, kBeliefWorldLimit);
  CheckWorlds(state_, worlds_, audit_);
  d.belief = BeliefHash(worlds_);
  for (const auto& w : worlds_) weights_.push_back(w.weight);
  return false;
}

bool SameNode(const DuelState& left, const DuelState& right) {
  const auto p = left.CurrentPlayer();
  return p == right.CurrentPlayer() &&
         DuelBeliefSampler::SameKnowledge(left, right, p) &&
         left.LegalActionList() == right.LegalActionList();
}

Search::Branch* Search::Find(const DuelState& state) {
  const auto p = state.CurrentPlayer();
  const auto key = KnowledgeHash(state, p);
  for (auto& b : tree_) {
    if (b.key != key || b.node.player != p) continue;
    if (SameNode(b.representative, state)) {
      ++metrics_.internal_hits;
      return &b;
    }
    ++metrics_.collisions;
  }
  return nullptr;
}

void Search::Finish(Stop reason, Player from, double result) {
  Timer timer(metrics_.backup_ns);
  auto& trial = decision_.trials.back();
  trial.stop = reason;
  trial.from = from;
  trial.result = result;
  for (auto it = path_.rbegin(); it != path_.rend(); ++it) {
    it->first->Backup(it->second, from, result);
  }
  path_.clear();
  simulation_.reset();
  pending_ = nullptr;
}

// Return true only when the GPU must supply a leaf. All other simulations
// back up immediately, before the next root selection.
bool Search::Descend() {
  auto& d = decision_;
  const int index = schedule_.Next(d.root);
  const int ordinal = d.root.count;
  auto& trial = d.trials.emplace_back();
  trial.world = protocol::SampleIndex(
      weights_, Uniform(d.knowledge, protocol::kIsmctsBeliefLane, ordinal, 0));
  trial.actions.push_back(d.root.legal[index]);
  trial.depth = 1;
  path_.emplace_back(&d.root, index);
  {
    Timer timer(metrics_.transition_ns);
    simulation_ = std::make_unique<DuelState>(
        *worlds_[trial.world].state, trial.actions.front());
  }
  const auto play = [&](Action a) {
    Timer timer(metrics_.transition_ns);
    trial.actions.push_back(a);
    if (trial.actions.size() > kMaxGameLength + kMaxChanceNodesInHistory) {
      throw std::runtime_error("search path exceeded history limit");
    }
    simulation_->ApplyAction(a);
  };
  int draw = 0;
  bool check_reply = reply_mode_ != ReplyMode::kOff;
  auto& s = *simulation_;
  for (;;) {
    if (s.IsTerminal()) {
      Finish(Stop::kTerminal, d.root.player, s.Returns().at(d.root.player));
      return false;
    }
    if (s.IsChanceNode()) {
      play(ChooseChance(s.ChanceOutcomes(),
                        Uniform(d.knowledge, protocol::kIsmctsChanceLane,
                                ordinal, draw++)));
      continue;
    }
    const auto& legal = s.LegalActionList();
    if (legal.size() == 1) {
      play(legal[0]);
      continue;
    }
    if (trial.depth == kChoiceDepth) return true;
    auto* b = Find(s);
    const bool first = check_reply && s.CurrentPlayer() != d.root.player;
    const bool cache = first && reply_mode_ == ReplyMode::kOn;
    const int remaining = kChoiceDepth - trial.depth;
    auto& trace = trial.reply;
    const ReplyProof* cached = nullptr;
    if (first) {
      check_reply = false;
      trace.offset = trial.actions.size();
      trace.depth = trial.depth;
      if (cache) {
        Timer timer(metrics_.reply.cache_ns);
        cached = replies_.Find(s, KnowledgeHash(s, s.CurrentPlayer()), remaining, trace);
      }
    }
    std::unique_ptr<DuelState> projection;
    // Both an expanded branch and a verified cache entry already ruled
    // out an immediate win at exactly this information set.
    if (!b && !cached) {
      const auto wins = ImmediateWins(s, metrics_, first ? &projection : nullptr);
      if (!wins.empty()) {
        if (first) trace.status = ReplyStatus::kImmediate;
        trial.actions.push_back(wins.front());
        ++trial.depth;
        Finish(Stop::kProof, s.CurrentPlayer(), 1);
        return false;
      }
    }
    if (first) {
      ReplyProof found;
      if (!cached) {
        found = PoliticalReply(s, remaining, trace, metrics_.reply, projection.get());
        if (cache && (!found.line.empty() || trace.checked > 0)) {
          Timer timer(metrics_.reply.cache_ns);
          replies_.Store(s, KnowledgeHash(s, s.CurrentPlayer()), ordinal, trace, found);
        }
      }
      const auto& proof = cached ? *cached : found;
      if (!proof.line.empty()) {
        trial.actions.insert(trial.actions.end(), proof.line.begin(), proof.line.end());
        trial.depth += proof.choices;
        Finish(Stop::kPoliticalReply, s.CurrentPlayer(), 1);
        return false;
      }
    }
    if (b) {
      const int j = b->node.Select();
      path_.emplace_back(&b->node, j);
      ++trial.depth;
      play(legal[j]);
      continue;
    }
    pending_ = &tree_.emplace_back(s).node;
    return true;
  }
}

bool Search::Predict(std::span<const float> logits, float value) {
  if (logits.size() != Request().LegalActionList().size() ||
      !std::isfinite(value) || std::abs(value) > 1 ||
      std::any_of(logits.begin(), logits.end(),
                  [](float x) { return !std::isfinite(x); })) {
    throw std::invalid_argument("invalid leaf prediction");
  }
  auto& d = decision_;
  if (!simulation_) {
    d.root.Predict(logits, value);
    if (Start()) return true;
  } else {
    if (pending_) pending_->Predict(logits, value);
    if (save_leaves_) {
      d.trials.back().leaf_logits.assign(logits.begin(), logits.end());
    }
    Finish(pending_ ? Stop::kNew : Stop::kLimit,
           simulation_->CurrentPlayer(), value);
  }
  while (d.root.count < kSimulations) {
    if (Descend()) return false;
  }
  d.target = d.root.Improved();
  d.action = d.root.legal[schedule_.Winner(d.root)];
  return true;
}

}  // namespace open_spiel::seven_wonders_duel::ladder
