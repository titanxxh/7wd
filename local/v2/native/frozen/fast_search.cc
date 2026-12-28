#include "fast_search.h"

#include <algorithm>
#include <bitset>
#include <chrono>
#include <cmath>
#include <numeric>
#include <stdexcept>

#include "cpp/bots/duel_search.h"
#include "cpp/evaluation/protocol.h"

namespace open_spiel::seven_wonders_duel::engine16 {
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

// Sample(...,16) has already checked the legal list, acting player and
// MatchesInformation at append time. Keep all cheap invariants on the hot
// path. The strict run exercises the frozen stronger check on every world.
void CheckShape(const DuelState& s,const std::vector<WeightedWorld>& w){
  if(w.empty()||w.size()>kBeliefWorldLimit)throw std::logic_error("size");
  long double mass=0;
  for(size_t i=0;i<w.size();++i) {
    if(!w[i].state||w[i].weight<=0||!std::isfinite(w[i].weight)||
       (i&&w[i].id<=w[i-1].id)||w[i].state->CurrentPlayer()!=s.CurrentPlayer()||
       w[i].state->LegalActionList()!=s.LegalActionList())throw std::logic_error("sample");
    mass+=w[i].weight;
  }
  if(std::abs(1.0L-mass)>1e-12L)throw std::logic_error("weights");
}
} // namespace

ReplyProof ExtendedReply(const DuelState&,int,ladder::ReplyTrace&,ladder::ReplyTiming&,
                         const DuelState*,ladder::ReplyOptions);
std::vector<Action> Search::Wins(const DuelState& state,std::unique_ptr<DuelState>* view){
  if(opt_.tier<1||arch::direct::Projection::Possible(state))return ladder::ImmediateWins(state,metrics_,view);
  ++metrics_.cut;
  auto n=state.LegalActionList().size();
  metrics_.cut_actions+=n;
  metrics_.checked_actions+=n;
  if(opt_.strict) {
    ladder::Metrics ref;
    if(!ladder::ImmediateWins(state,ref).empty())throw std::logic_error("skipped a win");
    ++metrics_.verified;
  }
  return {};
}
double Node::Scale() const {
  return c_scale * (50 + *std::max_element(visits.begin(), visits.end()));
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
    // Match the two FP64 FMADD sites in the frozen pyspiel Node::Improved.
    weighted = std::fma(weight, sums[i] / visits[i], weighted);
    sum += weight;
  }
  const double mix = (value + count * weighted / sum) / (1 + count);
  const double scale = Scale();
  Scores scores = logits;
  for (std::size_t i = 0; i < legal.size(); ++i) {
    scores[i] = std::fma(scale, visits[i] ? sums[i] / visits[i] : mix, scores[i]);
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

Search::Search(const DuelState& state, std::uint64_t word, bool enabled,
               bool audit, bool save_leaves, Metrics& metrics, const Switches& opt, DuelState::ChildBuffer& scratch, ReplyMode reply)
    : opt_(opt), scratch_(scratch), state_(state), enabled_(enabled), audit_(audit),
      save_leaves_(save_leaves), metrics_(metrics), reply_mode_(reply), decision_(state), schedule_(opt.geometry) {
  decision_.word = word;
  decision_.root.c_scale=opt_.c_scale;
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
  d.wins = Wins(state_);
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
  d.trials.reserve(opt_.geometry.budget);
  path_.reserve(opt_.geometry.depth);
  Timer timer(metrics_.belief_ns);
  d.knowledge = KnowledgeHash(state_, root.player);
  worlds_ = DuelBeliefSampler().Sample(state_, root.player, kBeliefWorldLimit);
  if(opt_.strict||opt_.tier<3||audit_){
    ladder::CheckWorlds(state_,worlds_,audit_);
    ++metrics_.checks;
  } else CheckShape(state_,worlds_);
  d.belief = BeliefHash(worlds_);
  for (const auto& w : worlds_) weights_.push_back(w.weight);
  return false;
}

Search::Branch* Search::Find(const DuelState& state,std::uint64_t key){
  auto p=state.CurrentPlayer();
  ++metrics_.lookups;
  for(auto* b=buckets_[key&127];b;b=b->next){
    if(b->key!=key||b->node.player!=p)continue;
    ++metrics_.compares;
    if(ladder::SameNode(b->representative,state)){
      if(opt_.strict&&KnowledgeHash(b->representative,p)!=KnowledgeHash(state,p))
        throw std::logic_error("alias key");
      ++metrics_.internal_hits;
      return b;
    }
    ++metrics_.filtered;
    if(opt_.tier<2||opt_.strict){
      if(KnowledgeHash(b->representative,p)==KnowledgeHash(state,p))++metrics_.collisions;
    }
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
  simulation_=nullptr;
  owned_.reset();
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
    const auto& parent=*worlds_[trial.world].state;
    if(opt_.tier>=2)simulation_=&scratch_.Play(parent,trial.actions.front());
    else{
      owned_=std::make_unique<DuelState>(parent,trial.actions.front());
      simulation_=owned_.get();
    }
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
    if (trial.depth == opt_.geometry.depth) return true;
    std::uint64_t key;
    Branch* b;
    {
      Timer timer(metrics_.hash_find_ns);
      key=opt_.tier>=2?arch::direct::Projection::Bucket(s):KnowledgeHash(s,s.CurrentPlayer());
      b=Find(s,key);
    }
    const bool first = check_reply && s.CurrentPlayer() != d.root.player;
    const bool cache = first && reply_mode_ == ReplyMode::kOn;
    const int remaining = opt_.geometry.depth - trial.depth;
    auto& trace = trial.reply;
    const ReplyProof* cached = nullptr;
    if (first) {
      check_reply = false;
      trace.offset = trial.actions.size();
      trace.depth = trial.depth;
      if (cache) {
        Timer timer(metrics_.reply.cache_ns);
        cached = replies_.Find(s, key, remaining, trace);
      }
    }
    std::unique_ptr<DuelState> projection;
    // Both an expanded branch and a verified cache entry already ruled
    // out an immediate win at exactly this information set.
    if (!b && !cached) {
      const auto wins = Wins(s, first ? &projection : nullptr);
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
        {
          Timer timer(metrics_.reply_ns);
          found = remaining<5 ? ladder::PoliticalReply(s,remaining,trace,metrics_.reply,projection.get())
                              : ExtendedReply(s,remaining,trace,metrics_.reply,projection.get(),{});
        }
        if (cache && (!found.line.empty() || trace.checked > 0)) {
          Timer timer(metrics_.reply.cache_ns);
          replies_.Store(s, key, ordinal, trace, found);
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
      if(b->node.c_scale!=opt_.c_scale)throw std::logic_error("mixed branch scale");
      const int j = b->node.Select();
      path_.emplace_back(&b->node, j);
      ++trial.depth;
      play(legal[j]);
      continue;
    }
    auto& head=buckets_[key&127];
    head=&tree_.emplace_back(s,key,head);
    pending_=&head->node;
    pending_->c_scale=opt_.c_scale;
    ++metrics_.fast_branches;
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
  while (d.root.count < opt_.geometry.budget) {
    if (Descend()) return false;
  }
  d.target = d.root.Improved();
  d.action = d.root.legal[schedule_.Winner(d.root)];
  return true;
}

}  // namespace open_spiel::seven_wonders_duel::engine16
