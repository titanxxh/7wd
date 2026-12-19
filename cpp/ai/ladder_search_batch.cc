#include "cpp/ai/duel_ladder.h"

#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <atomic>
#include <barrier>
#include <bit>
#include <chrono>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "cpp/ai/ladder_search.h"
#include "cpp/bots/duel_bots.h"
#include "cpp/bots/duel_search.h"
#include "cpp/evaluation/protocol.h"

namespace open_spiel::seven_wonders_duel {
namespace {

namespace py = pybind11;
namespace protocol = ::duel::evaluation;
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
using Floats = py::array_t<float, py::array::c_style>;
using Ids = py::array_t<std::int64_t, py::array::c_style>;

std::uint64_t Elapsed(Clock::time_point start) {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             Clock::now() - start).count();
}

// The calling thread is a worker. The others share neither states nor
// random streams, and write only their assigned rows before the barrier.
class Workers {
 public:
  explicit Workers(int jobs) : barrier_(CheckJobs(jobs)) {
    try {
      for (int i = 1; i < jobs; ++i) {
        threads_.emplace_back([this] {
          for (;;) {
            barrier_.arrive_and_wait();
            if (stopping_) return;
            Run();
            barrier_.arrive_and_wait();
          }
        });
      }
    } catch (...) {
      stopping_ = true;
      for (int i = threads_.size() + 1; i < jobs; ++i) barrier_.arrive_and_drop();
      barrier_.arrive_and_wait();
      throw;
    }
  }

  ~Workers() {
    stopping_ = true;
    barrier_.arrive_and_wait();
  }

  void For(std::size_t size, std::function<void(std::size_t)> fn) {
    // Independent batches can borrow this pool while another batch's CUDA
    // response is in flight. Never run two barrier rounds concurrently.
    std::lock_guard lock(dispatch_);
    size_ = size;
    work_ = std::move(fn);
    error_ = nullptr;
    next_ = 0;
    barrier_.arrive_and_wait();
    Run();
    barrier_.arrive_and_wait();
    work_ = nullptr;
    if (error_) std::rethrow_exception(error_);
  }

 private:
  static int CheckJobs(int jobs) {
    if (jobs < 1 || jobs > 18) throw std::invalid_argument("invalid worker count");
    return jobs;
  }

  void Run() {
    try {
      for (;;) {
        const auto index = next_.fetch_add(1, std::memory_order_relaxed);
        if (index >= size_) return;
        work_(index);
      }
    } catch (...) {
      std::lock_guard lock(mutex_);
      if (!error_) error_ = std::current_exception();
      next_ = size_;
    }
  }

  std::barrier<> barrier_;
  std::mutex dispatch_;
  std::size_t size_ = 0;
  std::atomic<std::size_t> next_{0};
  std::function<void(std::size_t)> work_;
  std::mutex mutex_;
  std::exception_ptr error_;
  bool stopping_ = false;
  std::vector<std::jthread> threads_;
};

std::string Reason(TerminalReason reason) {
  switch (reason) {
    case TerminalReason::kScientific: return "science";
    case TerminalReason::kPolitical: return "political";
    case TerminalReason::kMilitary: return "military";
    case TerminalReason::kCivilian: return "civilian";
    case TerminalReason::kDraw: return "draw";
    default: throw std::runtime_error("missing terminal reason");
  }
}

Json Record(const ladder::Decision& d, bool enabled, bool replies) {
  const auto& root = d.root;
  const char* type = root.legal.size() == 1 ? "forced" :
                     !enabled ? "policy" : d.wins.empty() ? "search" : "win";
  Json row{{"kind", type}, {"player", root.player}, {"action", d.action},
           {"legal", root.legal}, {"L", root.logits}, {"v", root.value},
           {"N", root.visits}, {"W", root.sums}, {"target", d.target},
           {"word", d.word}, {"wins", d.wins}};
  if (!d.trials.empty()) {
    row["knowledge"] = d.knowledge;
    row["belief"] = d.belief;
    Json trials = Json::array();
    Json checks = Json::array();
    for (const auto& t : d.trials) {
      Json trial = Json::array({t.world, t.actions, t.depth, t.stop,
                                t.from, t.result});
      if (!t.leaf_logits.empty()) trial.push_back(t.leaf_logits);
      trials.push_back(std::move(trial));
      if (replies) {
        const auto& c = t.reply;
        if (c.status == ladder::ReplyStatus::kNotChecked) {
          checks.push_back(nullptr);
        } else {
          checks.push_back(Json::array({c.offset, c.depth, ladder::ReplyName(c.status),
                                       c.advances, c.pruned, c.merged, c.excluded,
                                       c.cached_trial, c.checked}));
        }
      }
    }
    row["trials"] = std::move(trials);
    if (replies) row["replies"] = std::move(checks);
  }
  return row;
}

// Keep real-game sampling separate from the information-set search. Neither
// the deal stream nor the final labels are accessible to a simulation.
struct Training {
  struct Example {
    explicit Example(const DuelState& state, const ladder::Decision& d)
        : observation(kObservationTensorSize), seat(d.root.player),
          legal(d.root.legal), logits(d.root.logits), target(d.target),
          visits(d.root.visits), win(!d.wins.empty()) {
      state.ObservationTensor(seat, {observation.data(), observation.size()});
    }

    std::vector<float> observation;
    Player seat;
    std::vector<Action> legal;
    ladder::Scores logits, target;
    std::vector<int> visits;
    bool win;
  };

  Training(std::string bytes, const std::string& token)
      : bytes(std::move(bytes)), name(token) {
    if (token == "greedy") {
      bot = std::make_unique<GreedyBot>();
    } else if (token == "one_step") {
      bot = std::make_unique<OneStepBot>();
    } else if (token.starts_with(kTunedGreedyPrefix)) {
      bot = std::make_unique<TunedGreedyBot>(token);
      name = "tuned_greedy";
    } else if (token != "self" && token != "history") {
      throw std::invalid_argument("unknown S3b opponent");
    }
  }

  // Python Random(seed).randbytes(4 * n) stores consecutive getrandbits(32)
  // draws little-endian. Use exactly the high bits and rejection of
  // _randbelow, including its draw for a one-element chance outcome.
  Action Chance(const DuelState& state) {
    const auto outcomes = state.ChanceOutcomes();
    const auto n = outcomes.size();
    if (!n || n > UINT32_MAX) throw std::logic_error("invalid chance node");
    for (;;) {
      if (offset + 4 > bytes.size()) {
        throw std::runtime_error("exhausted real chance stream");
      }
      std::uint32_t word = 0;
      for (int i = 0; i < 4; ++i) {
        word |= std::uint32_t{static_cast<unsigned char>(bytes[offset++])} << (8 * i);
      }
      const auto slot = word >> (32 - std::bit_width(n));
      if (slot < n) return outcomes[slot].first;
    }
  }

  std::string bytes, name;
  std::size_t offset = 0;
  std::unique_ptr<Bot> bot;
  std::vector<Example> examples;
  int difference = 0;
};

enum class Mode {
  kBare, kSearch, kPolitical, kUncached, kStrategist, kGreedy, kOneStep, kRule
};

ladder::ReplyMode Replies(Mode mode) {
  if (mode == Mode::kPolitical) return ladder::ReplyMode::kOn;
  if (mode == Mode::kUncached) return ladder::ReplyMode::kUncached;
  return ladder::ReplyMode::kOff;
}

Mode ParseMode(const std::string& mode) {
  if (mode == "bare") return Mode::kBare;
  if (mode == "search") return Mode::kSearch;
  if (mode == "political") return Mode::kPolitical;
  if (mode == "political_uncached") return Mode::kUncached;
  if (mode == "greedy") return Mode::kGreedy;
  if (mode == "one_step") return Mode::kOneStep;
  if (mode == "strategist") return Mode::kStrategist;
  throw std::invalid_argument("unknown S3 policy");
}

struct Lane {
  Lane(const DuelState& initial, std::uint64_t seed, Player seat,
       Mode candidate, Mode opponent, bool single, bool audit)
      : state(initial), seed(seed), seat(seat), candidate(candidate),
        opponent(opponent), single(single), audit(audit) {
    if ((seat != 0 && seat != 1) || state.IsTerminal() ||
        (single && state.IsChanceNode())) {
      throw std::invalid_argument("expected a live Duel decision or game");
    }
  }

  void Play(Action action) {
    if (transcript.size() >= kMaxGameLength + kMaxChanceNodesInHistory) {
      throw std::runtime_error("real game exceeded history limit");
    }
    transcript.emplace_back(state.CurrentPlayer(), action);
    state.ApplyAction(action);
  }

  void Save(const Json& row) {
    const auto start = Clock::now();
    if (!rows.empty()) rows += ',';
    rows += row.dump();
    write_ns += Elapsed(start);
    durations[state.CurrentPlayer()].push_back(Elapsed(begin));
  }

  void Advance(const float* data, int width) {
    if (search) {
      const auto n = search->Request().LegalActionList().size();
      if (!data || n > width) throw std::logic_error("missing prediction");
      if (!search->Predict({data, n}, data[width])) return;
      const auto& d = search->Result();
      const auto start = Clock::now();
      const auto row = Record(d, mode != Mode::kBare,
                              Replies(mode) != ladder::ReplyMode::kOff);
      // Only the candidate teaches. Self-play uses that mode on both seats.
      if (training && mode == candidate) {
        training->examples.emplace_back(state, d);
      }
      write_ns += Elapsed(start);
      Save(row);
      if (!d.trials.empty()) saved.at(d.root.player) = true;
      const auto a = d.action;
      search.reset();
      if (single) return;
      Play(a);
    }
    while (!state.IsTerminal()) {
      if (state.IsChanceNode()) {
        Play(training ? training->Chance(state) : ladder::RealChance(state, seed));
        continue;
      }
      const Player p = state.CurrentPlayer();
      begin = Clock::now();
      mode = p == seat ? candidate : opponent;
      if (mode == Mode::kStrategist || mode == Mode::kRule ||
          mode == Mode::kGreedy || mode == Mode::kOneStep) {
        const auto a = mode == Mode::kGreedy ? GreedyBot().Step(state) :
                       mode == Mode::kOneStep ? OneStepBot().Step(state) :
                       training ? training->bot->Step(state) : bot.Step(state);
        const std::string kind = mode == Mode::kGreedy ? "greedy" :
                                 mode == Mode::kOneStep ? "one_step" :
                                 training ? training->name : "strategist";
        Save({{"player", p}, {"action", a}, {"kind", kind}, {"legal", state.LegalActionList()}});
        if (single) return;
        Play(a);
        continue;
      }
      const auto word = single ? seed : protocol::PolicyWord(
          seed, p, p == seat ? 2026121601ULL : 2026121602ULL, durations[p].size());
      search = std::make_unique<ladder::Search>(
          state, word, mode != Mode::kBare, audit, !saved[p], metrics, Replies(mode));
      return;
    }
  }

  void Finish() {
    Json game{{"root_seed", seed}, {"candidate_seat", seat}};
    if (!single) {
      if (!state.IsTerminal()) throw std::logic_error("unfinished game");
      const auto scores = Json::parse(state.ObservationString(seat)).at("referee_players");
      const auto returns = state.Returns();
      game["returns"] = returns;
      game["transcript"] = transcript;
      game["candidate_score"] = (returns[seat] + 1.0) / 2;
      game["candidate_score_difference"] =
          scores[seat].at("score_total").get<int>() -
          scores[1 - seat].at("score_total").get<int>();
      game["winner"] = state.Terminal().winner;
      game["terminal_reason"] = Reason(state.Terminal().reason);
      if (training) {
        training->difference = scores[0].at("score_total").get<int>() -
                               scores[1].at("score_total").get<int>();
        game["opponent"] = training->name;
      }
    }
    const auto header = game.dump();
    output = header.substr(0, header.size() - 1) + ",\"rows\":[" +
             std::move(rows) + "]}\n";
  }

  DuelState state;
  std::uint64_t seed;
  Player seat;
  Mode candidate, opponent, mode = Mode::kBare;
  bool single, audit;
  ladder::Metrics metrics;
  std::unique_ptr<ladder::Search> search;
  std::unique_ptr<Training> training;
  int snapshot = -1;
  StrategistBot bot;
  std::array<bool, 2> saved{};
  std::vector<std::pair<Player, Action>> transcript;
  std::array<std::vector<std::uint64_t>, 2> durations;
  Clock::time_point begin, ready;
  std::uint64_t queued_rows = 0, queue_ns = 0;
  std::uint64_t write_ns = 0;
  std::string rows, output;
};

class SearchBatch {
 public:
  SearchBatch(py::list states, const std::vector<std::uint64_t>& seeds,
              const std::vector<Player>& seats, const std::string& candidate,
              const std::string& opponent, int jobs, bool single, bool audit)
      : SearchBatch(states, seeds, seats, candidate, opponent,
                    std::make_shared<Workers>(jobs), single, audit) {}

  SearchBatch(py::list states, const std::vector<std::uint64_t>& seeds,
              const std::vector<Player>& seats, const std::string& candidate,
              const std::string& opponent, std::shared_ptr<Workers> workers,
              bool single, bool audit)
      : workers_(std::move(workers)) {
    if (!workers_) throw std::invalid_argument("missing search workers");
    if (seeds.empty() || seeds.size() != seats.size() ||
        states.size() != seats.size()) {
      throw std::invalid_argument("inconsistent S3 lanes");
    }
    for (std::size_t i = 0; i < seeds.size(); ++i) {
      const auto& state = dynamic_cast<const DuelState&>(*states[i].cast<State*>());
      auto& lane = lanes_.emplace_back(state, seeds[i], seats[i],
          ParseMode(candidate), ParseMode(opponent), single, audit);
      active_.push_back(&lane);
    }
  }

  void Train(const std::vector<std::string>& chance,
             const std::vector<std::string>& opponents) {
    if (width_ || active_.empty() || lanes_.front().training ||
        lanes_.front().single ||
        (lanes_.front().candidate != Mode::kSearch &&
         lanes_.front().candidate != Mode::kPolitical) ||
        opponents.size() != lanes_.size() || chance.size() != lanes_.size()) {
      throw std::invalid_argument("invalid training lanes");
    }
    // A malformed token can throw during bot construction. Publish the
    // configuration only after every lane has passed validation.
    std::vector<std::unique_ptr<Training>> prepared;
    prepared.reserve(lanes_.size());
    for (std::size_t i = 0; i < lanes_.size(); ++i) {
      const auto& l = lanes_[i];
      if (l.seed % 2 != l.seat || !l.state.History().empty()) {
        throw std::invalid_argument("wrong training seat or initial state");
      }
      prepared.push_back(std::make_unique<Training>(chance[i], opponents[i]));
    }
    for (std::size_t i = 0; i < lanes_.size(); ++i) {
      auto& l = lanes_[i];
      l.training = std::move(prepared[i]);
      l.opponent = l.training->bot ? Mode::kRule :
                   opponents[i] == "self" ? l.candidate : Mode::kBare;
    }
  }

  // Only the real historical player's root is evaluated by its snapshot.
  // All leaves in a learner's search use the same frozen current network.
  std::vector<int> Historical() const {
    std::vector<int> rows;
    for (int i = 0; i < active_.size(); ++i) {
      if (active_[i]->mode == Mode::kBare) rows.push_back(i);
    }
    return rows;
  }

  // This opt-in schedule changes inference shapes only for historical games.
  // Preserve lanes_ in deal order for the transcript and the original shards.
  void ScheduleHistory(const std::vector<int>& versions, int minimum) {
    if (width_ || active_.empty() || minimum_ || minimum < 1 || minimum > 512 ||
        versions.size() != lanes_.size()) {
      throw std::invalid_argument("invalid snapshot schedule");
    }
    for (std::size_t i = 0; i < lanes_.size(); ++i) {
      const auto& l = lanes_[i];
      if (!l.training || l.training->name != "history" || versions[i] < 0) {
        throw std::invalid_argument("expected historical training games");
      }
    }
    minimum_ = minimum;
    for (std::size_t i = 0; i < lanes_.size(); ++i) {
      lanes_[i].snapshot = versions[i];
      waiting_.try_emplace(versions[i]);
    }
  }

  const std::vector<std::pair<int, int>>& Requests() const {
    if (!minimum_ || active_.empty() || !width_) {
      throw std::logic_error("no pending snapshot requests");
    }
    return requests_;
  }

  py::tuple Examples(py::ssize_t first, py::ssize_t count_games) const {
    if (!active_.empty() || !lanes_.front().training) {
      throw std::logic_error("unfinished or non-training batch");
    }
    const auto size = static_cast<py::ssize_t>(lanes_.size());
    if (first < 0 || first >= size) {
      throw std::invalid_argument("invalid training shard");
    }
    if (count_games == -1) count_games = size - first;
    if (count_games <= 0 || count_games > size - first) {
      throw std::invalid_argument("invalid training shard");
    }
    py::ssize_t count = 0, width = 0;
    for (auto j = first; j < first + count_games; ++j) {
      const auto& l = lanes_[j];
      count += l.training->examples.size();
      for (const auto& e : l.training->examples) {
        width = std::max(width, py::ssize_t(e.legal.size()));
      }
    }
    Floats obs({count, py::ssize_t(kObservationTensorSize)});
    Ids ids({count, width}), labels({count, py::ssize_t(6)});
    Floats logits({count, width}), target({count, width}), visits({count, width});
    std::fill_n(ids.mutable_data(), ids.size(), -1);
    for (Floats* matrix : {&logits, &target, &visits}) {
      std::fill_n(matrix->mutable_data(), matrix->size(), 0);
    }
    py::ssize_t i = 0;
    for (auto j = first; j < first + count_games; ++j) {
      const auto& l = lanes_[j];
      const auto returns = l.state.Returns();
      for (const auto& e : l.training->examples) {
        std::copy(e.observation.begin(), e.observation.end(), obs.mutable_data(i));
        std::copy(e.legal.begin(), e.legal.end(), ids.mutable_data(i));
        std::copy(e.logits.begin(), e.logits.end(), logits.mutable_data(i));
        std::copy(e.target.begin(), e.target.end(), target.mutable_data(i));
        std::copy(e.visits.begin(), e.visits.end(), visits.mutable_data(i));
        auto* label = labels.mutable_data(i);
        label[0] = l.seed;
        label[1] = e.seat;
        label[2] = static_cast<int>(returns[e.seat]);
        label[3] = static_cast<int>(l.state.Terminal().reason);
        label[4] = (1 - 2 * e.seat) * l.training->difference;
        label[5] = e.win;
        ++i;
      }
    }
    return py::make_tuple(obs, ids, logits, target, visits, labels);
  }

  py::object Step(py::object prediction) {
    Floats result;
    if (prediction.is_none() != (width_ == 0) || active_.empty()) {
      throw std::invalid_argument("unexpected inference response");
    }
    if (width_) {
      if (!Floats::check_(prediction)) throw std::invalid_argument("expected FP32");
      result = prediction.cast<Floats>();
      if (result.ndim() != 2 || result.shape(0) != active_.size() ||
          result.shape(1) != width_ + 1) {
        throw std::invalid_argument("wrong search prediction shape");
      }
    }
    {
      const float* data = width_ ? result.data() : nullptr;
      const auto start = Clock::now();
      py::gil_scoped_release release;
      workers_->For(active_.size(), [&](std::size_t i) {
        auto& lane = *active_[i];
        lane.Advance(data ? data + i * (width_ + 1) : nullptr, width_);
        if (lane.search) {
          lane.ready = Clock::now();
        } else {
          lane.Finish();
        }
      });
      std::erase_if(active_, [](Lane* l) { return !l->search; });
      if (minimum_) ScheduleReady();
      advance_ns_ += Elapsed(start);
    }
    if (active_.empty()) return py::none();
    const auto start = Clock::now();
    width_ = 0;
    for (auto* l : active_) {
      // Ready requests wait for all active lanes to reach this batch.
      // This residence time overlaps CPU work and is not wall time.
      ++l->queued_rows;
      l->queue_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
                         start - l->ready).count();
      width_ = std::max(width_, static_cast<int>(
          l->search->Request().LegalActionList().size()));
    }
    const py::ssize_t count = active_.size();
    Floats obs({count, py::ssize_t(kObservationTensorSize)});
    Ids order({count, py::ssize_t(generated::kMaterialCount)});
    Ids legal({count, py::ssize_t(width_)});
    float* x = obs.mutable_data();
    auto* slots = order.mutable_data();
    auto* ids = legal.mutable_data();
    {
      py::gil_scoped_release release;
      workers_->For(active_.size(), [&](std::size_t i) {
        const auto& state = active_[i]->search->Request();
        auto* row = x + i * kObservationTensorSize;
        state.ObservationTensor(state.CurrentPlayer(), {row, kObservationTensorSize});
        CardOrder(row, slots + i * generated::kMaterialCount);
        const auto& actions = state.LegalActionList();
        auto* dst = ids + i * width_;
        std::copy(actions.begin(), actions.end(), dst);
        std::fill(dst + actions.size(), dst + width_, -1);
      });
    }
    pack_ns_ += Elapsed(start);
    return py::make_tuple(obs, legal, order);
  }

  py::tuple Finish() {
    if (!active_.empty()) throw std::logic_error("unconsumed batch");
    py::list records, timing;
    for (const auto& l : lanes_) {
      records.append(py::bytes(l.output));
      const auto& m = l.metrics;
      py::dict t;
      t["decision_ns"] = l.durations[l.seat];
      t["opponent_decision_ns"] = l.durations[1 - l.seat];
      t["queued_rows"] = l.queued_rows;
      t["queue_ns"] = l.queue_ns;
      t["belief_ns"] = m.belief_ns;
      t["proof_ns"] = m.proof_ns;
      t["transition_ns"] = m.transition_ns;
      t["backup_ns"] = m.backup_ns;
      t["encode_ns"] = l.write_ns;
      t["checked_actions"] = m.checked_actions;
      t["winning_actions"] = m.winning_actions;
      t["internal_hits"] = m.internal_hits;
      t["collisions"] = m.collisions;
      if (Replies(l.candidate) != ladder::ReplyMode::kOff ||
          Replies(l.opponent) != ladder::ReplyMode::kOff) {
        t["reply_canonical_ns"] = m.reply.canonical_ns;
        t["reply_enumerate_ns"] = m.reply.enumerate_ns;
        t["reply_cache_ns"] = m.reply.cache_ns;
      }
      timing.append(t);
    }
    return py::make_tuple(records, timing, advance_ns_, pack_ns_);
  }

 private:
  void ScheduleReady() {
    // A lane owns exactly one outstanding request. Delay only real snapshot
    // roots, never a leaf in the learner's search (even on the other seat).
    std::erase_if(active_, [&](Lane* l) {
      if (l->mode != Mode::kBare) return false;
      waiting_.at(l->snapshot).push_back(l);
      return true;
    });
    requests_.clear();
    const bool flush = active_.empty();
    if (!flush) requests_.emplace_back(-1, active_.size());
    for (auto& [version, pending] : waiting_) {
      if (pending.empty() || (!flush && pending.size() < minimum_)) continue;
      requests_.emplace_back(version, pending.size());
      active_.insert(active_.end(), pending.begin(), pending.end());
      pending.clear();
    }
  }

  std::shared_ptr<Workers> workers_;
  std::size_t minimum_ = 0;
  std::map<int, std::vector<Lane*>> waiting_;
  std::vector<std::pair<int, int>> requests_;
  std::deque<Lane> lanes_;
  std::vector<Lane*> active_;
  int width_ = 0;
  std::uint64_t advance_ns_ = 0;
  std::uint64_t pack_ns_ = 0;
};

py::tuple LegacyWorlds(const State& state) {
  const auto& duel = dynamic_cast<const DuelState&>(state);
  const auto p = duel.CurrentPlayer();
  auto worlds = SampleValidatedBelief(duel, p);
  const auto digest = BeliefHash(worlds);
  py::list result;
  for (auto& w : worlds) {
    result.append(py::make_tuple(
        w.id, w.weight, std::unique_ptr<State>(std::move(w.state))));
  }
  return py::make_tuple(KnowledgeHash(duel, p), digest, result);
}

}  // namespace

void RegisterLadderSearch(py::module_& module) {
  py::class_<Workers, std::shared_ptr<Workers>>(module, "SearchWorkers")
      .def(py::init<int>());
  py::class_<SearchBatch>(module, "SearchBatch")
      .def(py::init<py::list, const std::vector<std::uint64_t>&,
                    const std::vector<Player>&, const std::string&,
                    const std::string&, int, bool, bool>())
      .def(py::init<py::list, const std::vector<std::uint64_t>&,
                    const std::vector<Player>&, const std::string&,
                    const std::string&, std::shared_ptr<Workers>, bool, bool>())
      .def("train", &SearchBatch::Train)
      .def("historical", &SearchBatch::Historical)
      .def("schedule_history", &SearchBatch::ScheduleHistory)
      .def("requests", &SearchBatch::Requests)
      .def("examples", &SearchBatch::Examples, py::arg("first") = 0,
           py::arg("count") = -1)
      .def("step", &SearchBatch::Step)
      .def("finish", &SearchBatch::Finish);
  module.def("strategist_hash", [] { return std::string(StrategistPolicyHash()); });
  module.def("reply_opponent_hashes", [] {
    return py::make_tuple(std::string(GreedyPolicyHash()), std::string(OneStepPolicyHash()));
  });
  module.def("legacy_worlds", &LegacyWorlds);
  module.def("chance_descriptor", [](const State& state) {
    const auto d = dynamic_cast<const DuelState&>(state).CurrentChanceDescriptor();
    if (!d) throw std::invalid_argument("expected chance node");
    return py::make_tuple(static_cast<int>(d->scope), d->invocation_index,
                          d->sorted_material_ids);
  });
}

}  // namespace open_spiel::seven_wonders_duel
