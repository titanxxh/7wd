#include "cpp/bots/duel_bots.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <future>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <vector>

#include <nlohmann/json.hpp>

#include "cpp/bots/duel_belief.h"
#include "cpp/bots/duel_heuristic.h"
#include "cpp/bots/duel_search.h"
#include "cpp/evaluation/protocol.h"
#include "cpp/generated/action_registry.h"
#include "cpp/generated/material_data.h"

namespace open_spiel::seven_wonders_duel {
namespace {

namespace protocol = ::duel::evaluation;
using Json = nlohmann::json;

// Separate the search mode from the leaf weights. Even a forced continuation
// or an immediate-win probe can depend on the heuristic of the calling bot.
using SearchKey = std::tuple<std::uint64_t, std::uint64_t, std::uint64_t,
                             std::uint64_t>;

bool SerialBotActions() {
  const char* serial = std::getenv("DUEL_BOT_SERIAL");
  return serial && std::string_view(serial) == "1";
}

template <typename Value>
class SharedSearchCache {
 public:
  SharedSearchCache() {
    if (!SerialBotActions()) values_.reserve(kCapacity);
  }

  template <typename Compute>
  Value Get(const SearchKey& key, Compute&& compute) {
    if (SerialBotActions()) {
      auto& entry = SerialSlot(key);
      if (entry && entry->first == key) return entry->second;
      const Value value = compute();
      entry.emplace(key, value);
      return value;
    }
    std::shared_ptr<std::promise<Value>> promise;
    std::shared_future<Value> future;
    {
      std::lock_guard lock(mutex_);
      const auto found = values_.find(key);
      if (found != values_.end()) {
        future = found->second;
      } else if (values_.size() < kCapacity) {
        promise = std::make_shared<std::promise<Value>>();
        future = promise->get_future().share();
        values_.emplace(key, future);
      }
    }
    if (!future.valid()) return compute();
    if (!promise) return future.get();
    try {
      const Value value = compute();
      promise->set_value(value);
      return value;
    } catch (...) {
      promise->set_exception(std::current_exception());
      throw;
    }
  }

 private:
  struct KeyHash {
    std::size_t operator()(const SearchKey& key) const {
      const auto [policy, weights, knowledge, depth] = key;
      return protocol::SplitMix64(
          policy ^ weights ^ protocol::SplitMix64(
                                 knowledge ^ protocol::SplitMix64(depth)));
    }
  };

  // Batch workers run the search on one thread. Most reuse is within
  // one decision. Keep recent results without allocating a future per
  // position or filling the process with entries from earlier games.
  using Slot = std::optional<std::pair<SearchKey, Value>>;
  static Slot& SerialSlot(const SearchKey& key) {
    static constexpr std::size_t kSlots = 8192;
    static thread_local std::vector<Slot> slots(kSlots);
    return slots[KeyHash{}(key) % kSlots];
  }

  static constexpr std::size_t kCapacity = 1048576;
  std::mutex mutex_;
  std::unordered_map<SearchKey, std::shared_future<Value>, KeyHash> values_;
};

SharedSearchCache<Action>& GreedyActionCache() {
  static SharedSearchCache<Action> cache;
  return cache;
}

SharedSearchCache<bool>& ImmediateWinCache() {
  static SharedSearchCache<bool> cache;
  return cache;
}

std::uint64_t GreedyRolloutPolicyId() {
  static const std::uint64_t id =
      protocol::StableBytesHash(
          "greedy-rollout:v2\nbelief-worlds=1\n"
          "opponent-threats=0\ncontinuation=canonical-node-v1");
  return id;
}

struct SearchContext {
  DuelBeliefSampler sampler;
  // Leaf evaluator, and its identity in every search cache key: 0 for the
  // default heuristic, so Greedy and OneStep keep their keys; TunedGreedy
  // and the Strategist set their own.
  const DuelEvaluator* evaluator = &DefaultDuelHeuristic();
  std::uint64_t weights_id = 0;
  bool parallel_action_evaluation = true;
  std::size_t belief_world_limit = kBeliefWorldLimit;
  bool evaluate_opponent_threats = true;
  std::uint64_t threat_suppression_depth = 0;
  std::map<SearchKey, Action> greedy_actions;
  std::map<SearchKey, bool> immediate_wins;
};

class ScopedThreatSuppression {
 public:
  explicit ScopedThreatSuppression(SearchContext& context)
      : context_(context) {
    ++context_.threat_suppression_depth;
  }

  ~ScopedThreatSuppression() {
    --context_.threat_suppression_depth;
  }

 private:
  SearchContext& context_;
};

struct GreedySelection {
  Action action;
  ActionEvaluation evaluation;
  std::uint64_t knowledge_hash;
  std::vector<WeightedWorld> worlds;
};

struct CandidateEvaluation {
  ActionEvaluation evaluation;
  bool allows_forced_win = false;
};

template <typename Function>
void RunParallelTasks(std::size_t task_count, Function function) {
  if (task_count == 0) return;
  // Batch evaluation already distributes independent games across processes.
  if (SerialBotActions()) {
    for (std::size_t index = 0; index < task_count; ++index) function(index);
    return;
  }
  std::vector<std::exception_ptr> errors(task_count);
  std::atomic<std::size_t> next{0};
  const std::size_t worker_count = std::min<std::size_t>(
      task_count, std::max(1u, std::thread::hardware_concurrency()));
  std::vector<std::thread> workers;
  workers.reserve(worker_count - 1);
  const auto run = [&] {
    while (true) {
      const std::size_t index = next.fetch_add(1);
      if (index >= task_count) return;
      try {
        function(index);
      } catch (...) {
        errors[index] = std::current_exception();
      }
    }
  };
  for (std::size_t worker = 1; worker < worker_count; ++worker) {
    workers.emplace_back(run);
  }
  run();
  for (std::thread& worker : workers) worker.join();
  for (const std::exception_ptr& error : errors) {
    if (error) std::rethrow_exception(error);
  }
}

Action SelectGreedyAction(const DuelState& state,
                          std::uint64_t remaining_depth,
                          SearchContext& context);
GreedySelection ChooseGreedyFromWorlds(
    const DuelState& state, std::uint64_t remaining_depth,
    SearchContext& context, std::vector<WeightedWorld> worlds);

void AddWeighted(EvaluationBreakdown& destination,
                 const EvaluationBreakdown& source, double weight) {
  destination.terminal += source.terminal * weight;
  destination.immediate_threat += source.immediate_threat * weight;
  destination.economy += source.economy * weight;
  destination.military += source.military * weight;
  destination.science += source.science * weight;
  destination.politics += source.politics * weight;
  destination.pantheon += source.pantheon * weight;
  destination.conspiracy += source.conspiracy * weight;
  destination.wonders += source.wonders * weight;
  destination.tempo += source.tempo * weight;
  destination.card_access += source.card_access * weight;
  destination.victory_points += source.victory_points * weight;
}

Action PlanningChanceAction(const DuelState& state,
                            std::uint64_t knowledge_hash,
                            Action root_action, std::uint64_t world_id,
                            std::uint64_t depth) {
  const std::optional<ChanceDescriptor> descriptor =
      state.CurrentChanceDescriptor();
  if (!descriptor) {
    throw std::runtime_error("planning chance node has no descriptor");
  }
  ActionsAndProbs outcomes = state.ChanceOutcomes();
  std::sort(outcomes.begin(), outcomes.end());
  std::vector<double> probabilities;
  probabilities.reserve(outcomes.size());
  for (const auto& [action, probability] : outcomes) {
    static_cast<void>(action);
    probabilities.push_back(probability);
  }
  const std::uint64_t word = protocol::PlanningChanceWord(
      knowledge_hash, root_action, world_id, depth,
      descriptor->invocation_index);
  return outcomes[protocol::SampleIndex(
                      probabilities, protocol::UnitInterval(word))]
      .first;
}

bool IsStartPlayerDecision(const DuelState& state) {
  return state.CurrentNodeKind() == NodeKind::kSelectStartPlayer;
}

bool CanStartImmediateWin(const DuelState& state, Action action) {
  if (state.Age() == 3) return true;
  const generated::CanonicalAction* canonical =
      generated::DecodeAction(action);
  if (!canonical) return true;
  if (canonical->kind ==
      generated::ActionKind::kConstructBuilding) {
    const generated::BuildingData& building =
        generated::kBuildings[canonical->arguments[0] - 1];
    return building.item.military > 0 ||
           building.item.scientific_symbol > 0 ||
           building.subtype != generated::BuildingSubtype::kNone;
  }
  if (canonical->kind == generated::ActionKind::kConstructWonder) {
    const generated::WonderData& wonder =
        generated::kWonders[canonical->arguments[1] - 1];
    const int id = wonder.item.id;
    return wonder.extra_turn || wonder.item.military > 0 ||
           id == 5 || id == 6 || id == 13 || id == 14 ||
           id == 16;
  }
  if (canonical->kind ==
          generated::ActionKind::kDiscardBuilding ||
      canonical->kind ==
          generated::ActionKind::kPrepareConspiracy) {
    return false;
  }
  return true;
}

// A Strategist control period does not stop at its own player's
// start-player choice: the greedy continuation makes that choice and play
// goes on. Every other bot's control period stops there.
bool ContinuesThroughOwnStartChoice(const SearchContext& context) {
  return dynamic_cast<const StrategistEvaluator*>(context.evaluator) !=
         nullptr;
}

void ResolveControlPeriod(DuelState& state, Player player,
                          Action root_action, std::uint64_t world_id,
                          std::uint64_t knowledge_hash,
                          std::uint64_t remaining_depth,
                          SearchContext& context) {
  ScopedThreatSuppression suppression(context);
  const bool through_start_choice = ContinuesThroughOwnStartChoice(context);
  for (std::uint64_t depth = 0; depth < remaining_depth; ++depth) {
    if (state.IsTerminal()) return;
    Action action;
    if (state.IsChanceNode()) {
      action = PlanningChanceAction(
          state, knowledge_hash, root_action, world_id, depth);
    } else {
      if (state.CurrentPlayer() != player ||
          (IsStartPlayerDecision(state) && !through_start_choice)) {
        return;
      }
      const auto& legal = state.LegalActionList();
      if (legal.empty()) {
        throw std::runtime_error(
            "planning control period has no legal action");
      }
      action = legal.size() == 1
                   ? legal.front()
                   : SelectGreedyAction(
                         state, remaining_depth - depth, context);
    }
    state.ApplyAction(action);
  }
  throw std::runtime_error("planning control period exceeded game limit");
}

struct CandidateEvaluation;

CandidateEvaluation EvaluateAction(
    Player player, Action action,
    std::span<const WeightedWorld> worlds,
    std::uint64_t knowledge_hash,
    std::uint64_t remaining_depth, bool evaluate_threats,
    SearchContext& context);

struct WinProbe {
  bool wins = true;
  bool direct = true;
};

WinProbe ProbeActionWin(
    Player player, Action action,
    std::span<const WeightedWorld> worlds,
    std::uint64_t knowledge_hash,
    std::uint64_t remaining_depth, SearchContext& context) {
  WinProbe result;
  DuelState::ChildBuffer children;
  for (const WeightedWorld& weighted : worlds) {
    auto& world = children.Play(*weighted.state, action);
    const TerminalResult direct_terminal = world.Terminal();
    result.direct =
        result.direct && world.IsTerminal() &&
        direct_terminal.reason != TerminalReason::kDraw &&
        direct_terminal.winner == player;
    ResolveControlPeriod(world, player, action, weighted.id,
                         knowledge_hash, remaining_depth, context);
    const TerminalResult terminal = world.Terminal();
    const bool wins =
        world.IsTerminal() &&
        terminal.reason != TerminalReason::kDraw &&
        terminal.winner == player;
    if (!wins) {
      result.wins = false;
      return result;
    }
  }
  return result;
}

bool HasGuaranteedImmediateWin(const DuelState& state,
                               std::uint64_t remaining_depth,
                               SearchContext& context) {
  if (remaining_depth == 0 || state.IsTerminal() ||
      state.IsChanceNode()) {
    return false;
  }
  if (state.Age() == 0) return false;
  const Player player = state.CurrentPlayer();
  if (!context.evaluator->HasImmediateWinPotential(state, player)) {
    return false;
  }
  const std::uint64_t knowledge_hash = KnowledgeHash(state, player);
  const SearchKey key{GreedyPolicyId(), context.weights_id, knowledge_hash,
                      remaining_depth};
  const auto cached = context.immediate_wins.find(key);
  if (cached != context.immediate_wins.end()) return cached->second;

  const bool result = ImmediateWinCache().Get(key, [&] {
    std::vector<Action> legal = state.LegalActions();
    std::sort(legal.begin(), legal.end());
    const std::vector<WeightedWorld> canonical_world =
        context.sampler.Sample(state, player, 1);
    std::vector<Action> candidate_wins;
    {
      ScopedThreatSuppression suppression(context);
      for (Action action : legal) {
        if (state.CurrentNodeKind() == NodeKind::kPlayerTurn &&
            !CanStartImmediateWin(state, action)) {
          continue;
        }
        const WinProbe probe = ProbeActionWin(
            player, action, canonical_world, knowledge_hash,
            remaining_depth - 1, context);
        if (probe.wins) {
          if (probe.direct) return true;
          candidate_wins.push_back(action);
        }
      }
    }
    if (candidate_wins.empty()) return false;

    const std::vector<WeightedWorld> worlds =
        context.sampler.Sample(
            state, player, context.belief_world_limit);
    {
      ScopedThreatSuppression suppression(context);
      for (Action action : candidate_wins) {
        const WinProbe probe = ProbeActionWin(
            player, action, worlds, knowledge_hash,
            remaining_depth - 1, context);
        if (probe.wins) {
          return true;
        }
      }
    }
    return false;
  });
  context.immediate_wins.emplace(key, result);
  return result;
}

CandidateEvaluation EvaluateAction(
    Player player, Action action,
    std::span<const WeightedWorld> worlds,
    std::uint64_t knowledge_hash,
    std::uint64_t remaining_depth, bool evaluate_threats,
    SearchContext& context) {
  CandidateEvaluation result;
  bool all_win = true;
  bool all_loss = true;
  bool all_opponent_win = true;
  DuelState::ChildBuffer children;
  for (const WeightedWorld& weighted : worlds) {
    auto& world = children.Play(*weighted.state, action);
    ResolveControlPeriod(world, player, action, weighted.id,
                         knowledge_hash, remaining_depth, context);
    const TerminalResult terminal = world.Terminal();
    const bool wins =
        world.IsTerminal() &&
        terminal.reason != TerminalReason::kDraw &&
        terminal.winner == player;
    const bool loses =
        world.IsTerminal() &&
        terminal.reason != TerminalReason::kDraw &&
        terminal.winner == 1 - player;
    all_win = all_win && wins;
    all_loss = all_loss && loses;
    if (evaluate_threats) {
      all_opponent_win =
          all_opponent_win && !world.IsTerminal() &&
          world.CurrentPlayer() == 1 - player &&
          HasGuaranteedImmediateWin(world, remaining_depth, context);
    }
    AddWeighted(result.evaluation.breakdown,
                context.evaluator->EvaluateState(world, player),
                weighted.weight);
  }
  if (all_win) {
    result.evaluation.rank = TacticalRank::kImmediateWin;
  } else if (all_loss) {
    result.evaluation.rank = TacticalRank::kTerminalLoss;
  }
  result.allows_forced_win = evaluate_threats && all_opponent_win;
  return result;
}

struct OneStepWorldEvaluation {
  std::unique_ptr<DuelState> state;
  EvaluationBreakdown breakdown;
  bool root_win = false;
  bool root_loss = false;
  bool final_loss = false;
  std::optional<Action> opponent_response;
};

struct OneStepEvaluation {
  ActionEvaluation evaluation;
  std::optional<Action> opponent_response;
};

OneStepWorldEvaluation ResolveOneStepRootWorld(
    Player player, Action action, const WeightedWorld& weighted,
    std::uint64_t knowledge_hash, SearchContext& context) {
  OneStepWorldEvaluation result;
  auto world = std::make_unique<DuelState>(*weighted.state, action);
  ResolveControlPeriod(*world, player, action, weighted.id,
                       knowledge_hash, kMaxGameLength - 1, context);
  const TerminalResult root_terminal = world->Terminal();
  result.root_win =
      world->IsTerminal() &&
      root_terminal.reason != TerminalReason::kDraw &&
      root_terminal.winner == player;
  result.root_loss =
      world->IsTerminal() &&
      root_terminal.reason != TerminalReason::kDraw &&
      root_terminal.winner == 1 - player;
  result.final_loss = result.root_loss;
  result.breakdown = context.evaluator->EvaluateState(*world, player);
  result.state = std::move(world);
  return result;
}

bool Better(const ActionEvaluation& candidate, Action candidate_action,
            const ActionEvaluation& current, Action current_action) {
  if (candidate.rank != current.rank) {
    return static_cast<int>(candidate.rank) >
           static_cast<int>(current.rank);
  }
  const double candidate_total = candidate.breakdown.Total();
  const double current_total = current.breakdown.Total();
  if (std::abs(candidate_total - current_total) > 1e-12) {
    return candidate_total > current_total;
  }
  return candidate_action < current_action;
}

std::size_t SelectBestGreedyCandidate(
    std::span<const Action> legal,
    std::span<CandidateEvaluation> candidates) {
  bool root_has_threat = false;
  for (const CandidateEvaluation& candidate : candidates) {
    root_has_threat =
        root_has_threat || candidate.allows_forced_win;
  }
  for (CandidateEvaluation& candidate : candidates) {
    if (candidate.evaluation.rank != TacticalRank::kSafe) continue;
    if (candidate.allows_forced_win) {
      candidate.evaluation.rank = TacticalRank::kAllowsForcedWin;
    } else if (root_has_threat) {
      candidate.evaluation.rank = TacticalRank::kBlocksForcedWin;
    }
  }
  std::size_t best = 0;
  for (std::size_t index = 1; index < legal.size(); ++index) {
    if (Better(candidates[index].evaluation, legal[index],
               candidates[best].evaluation, legal[best])) {
      best = index;
    }
  }
  return best;
}

GreedySelection ChooseGreedyFromWorlds(
    const DuelState& state, std::uint64_t remaining_depth,
    SearchContext& context, std::vector<WeightedWorld> worlds) {
  if (remaining_depth == 0 || state.IsTerminal() ||
      state.IsChanceNode()) {
    throw std::runtime_error(
        "Greedy search reached an invalid decision boundary");
  }
  const Player player = state.CurrentPlayer();
  std::vector<Action> legal = state.LegalActions();
  if (legal.empty()) {
    throw std::runtime_error("Greedy search has no legal action");
  }
  std::sort(legal.begin(), legal.end());
  const std::uint64_t knowledge_hash = KnowledgeHash(state, player);
  const bool evaluate_threats =
      state.CurrentNodeKind() == NodeKind::kPlayerTurn &&
      context.evaluate_opponent_threats &&
      context.threat_suppression_depth == 0;
  std::vector<CandidateEvaluation> candidates(legal.size());
  if (context.parallel_action_evaluation &&
      context.threat_suppression_depth == 0 && legal.size() > 1) {
    RunParallelTasks(legal.size(), [&](std::size_t index) {
      SearchContext local_context;
      local_context.evaluator = context.evaluator;
      local_context.weights_id = context.weights_id;
      local_context.parallel_action_evaluation = false;
      local_context.belief_world_limit = context.belief_world_limit;
      local_context.evaluate_opponent_threats =
          context.evaluate_opponent_threats;
      candidates[index] = EvaluateAction(
          player, legal[index], worlds, knowledge_hash,
          remaining_depth - 1, evaluate_threats, local_context);
    });
  } else {
    for (std::size_t index = 0; index < legal.size(); ++index) {
      candidates[index] = EvaluateAction(
          player, legal[index], worlds, knowledge_hash,
          remaining_depth - 1, evaluate_threats, context);
    }
  }
  const std::size_t best =
      SelectBestGreedyCandidate(legal, candidates);
  return {legal[best], candidates[best].evaluation, knowledge_hash,
          std::move(worlds)};
}

GreedySelection ChooseGreedy(const DuelState& state,
                             std::uint64_t remaining_depth,
                             SearchContext& context) {
  const std::size_t world_limit =
      state.Age() == 0 || context.threat_suppression_depth > 0
          ? 1
          : context.belief_world_limit;
  return ChooseGreedyFromWorlds(
      state, remaining_depth, context,
      context.sampler.Sample(
          state, state.CurrentPlayer(), world_limit));
}

void ResolveOneStepResponses(
    Player player, const SearchContext& base,
    std::span<const WeightedWorld> root_worlds,
    std::vector<std::optional<OneStepWorldEvaluation>>& evaluations) {
  const Player opponent = 1 - player;
  std::map<std::pair<std::size_t, std::uint64_t>,
           std::vector<std::size_t>>
      grouped_indices;
  const DuelState* previous = nullptr;
  std::uint64_t knowledge = 0;
  for (std::size_t index = 0; index < evaluations.size(); ++index) {
    const std::size_t action_index = index / root_worlds.size();
    DuelState& state = *evaluations[index]->state;
    if (state.IsTerminal()) continue;
    if (state.CurrentPlayer() != opponent) {
      if (!IsStartPlayerDecision(state)) {
        throw std::runtime_error(
            "root control period did not hand off to the opponent");
      }
      continue;
    }
    if (!previous || !DuelBeliefSampler::SameKnowledge(*previous, state, opponent)) {
      previous = &state;
      knowledge = KnowledgeHash(state, opponent);
    }
    grouped_indices[{action_index, knowledge}].push_back(index);
  }
  using ResponseGroup =
      std::pair<std::pair<std::size_t, std::uint64_t>,
                std::vector<std::size_t>>;
  std::vector<ResponseGroup> groups(
      std::make_move_iterator(grouped_indices.begin()),
      std::make_move_iterator(grouped_indices.end()));

  struct ResponseSearch {
    std::uint64_t knowledge_hash;
    DuelState* representative;
    std::vector<Action> legal;
    Action response = kInvalidAction;
  };
  std::map<std::uint64_t, std::size_t> search_indices;
  std::vector<ResponseSearch> searches;
  std::vector<std::size_t> group_search_indices;
  group_search_indices.reserve(groups.size());
  for (const ResponseGroup& group : groups) {
    const auto& [key_data, indices] = group;
    const std::uint64_t opponent_knowledge = key_data.second;
    const auto existing = search_indices.find(opponent_knowledge);
    if (existing != search_indices.end()) {
      std::vector<Action> legal =
          evaluations[indices.front()]->state->LegalActions();
      std::sort(legal.begin(), legal.end());
      if (legal != searches[existing->second].legal) {
        throw std::runtime_error(
            "equal opponent knowledge changed legal actions");
      }
      group_search_indices.push_back(existing->second);
      continue;
    }
    DuelState* representative =
        evaluations[indices.front()]->state.get();
    std::vector<Action> legal = representative->LegalActions();
    std::sort(legal.begin(), legal.end());
    if (legal.empty()) {
      throw std::runtime_error(
          "opponent response has no legal action");
    }
    const std::size_t search_index = searches.size();
    search_indices.emplace(opponent_knowledge, search_index);
    group_search_indices.push_back(search_index);
    searches.push_back({
        opponent_knowledge,
        representative,
        std::move(legal),
    });
  }

  RunParallelTasks(searches.size(), [&](std::size_t search_index) {
    ResponseSearch& search = searches[search_index];
    SearchContext context;
    context.evaluator = base.evaluator;
    context.weights_id = base.weights_id;
    context.parallel_action_evaluation = false;
    context.belief_world_limit = 1;
    context.evaluate_opponent_threats = false;
    search.response = SelectGreedyAction(
        *search.representative, kMaxGameLength, context);
  });

  std::vector<std::optional<std::pair<Action, std::uint64_t>>>
      responses(evaluations.size());
  for (std::size_t group_index = 0; group_index < groups.size();
       ++group_index) {
    const ResponseSearch& search =
        searches[group_search_indices[group_index]];
    for (std::size_t index : groups[group_index].second) {
      responses[index] =
          std::make_pair(search.response, search.knowledge_hash);
    }
  }
  RunParallelTasks(evaluations.size(), [&](std::size_t index) {
    if (!responses[index]) return;
    const auto [response, opponent_knowledge] = *responses[index];
    const std::size_t world_index = index % root_worlds.size();
    SearchContext context;
    context.evaluator = base.evaluator;
    context.weights_id = base.weights_id;
    context.parallel_action_evaluation = false;
    context.belief_world_limit = 1;
    context.evaluate_opponent_threats = false;
    OneStepWorldEvaluation& evaluation = *evaluations[index];
    evaluation.opponent_response = response;
    evaluation.state->ApplyAction(response);
    ResolveControlPeriod(
        *evaluation.state, opponent, response,
        root_worlds[world_index].id, opponent_knowledge,
        kMaxGameLength - 1, context);
    const TerminalResult terminal = evaluation.state->Terminal();
    evaluation.final_loss =
        evaluation.state->IsTerminal() &&
        terminal.reason != TerminalReason::kDraw &&
        terminal.winner == opponent;
    AddWeighted(
        evaluation.breakdown,
        context.evaluator->EvaluateState(*evaluation.state, player),
        1);
  });
}

OneStepEvaluation AggregateOneStepAction(
    std::size_t action_index,
    std::span<const WeightedWorld> worlds,
    const std::vector<std::optional<OneStepWorldEvaluation>>&
        world_evaluations,
    bool include_response) {
  OneStepEvaluation result;
  bool all_root_win = true;
  bool all_root_loss = true;
  bool all_final_loss = true;
  for (std::size_t world_index = 0; world_index < worlds.size();
       ++world_index) {
    const OneStepWorldEvaluation& world =
        *world_evaluations[action_index * worlds.size() + world_index];
    all_root_win = all_root_win && world.root_win;
    all_root_loss = all_root_loss && world.root_loss;
    all_final_loss = all_final_loss && world.final_loss;
    if (!result.opponent_response && world.opponent_response) {
      result.opponent_response = world.opponent_response;
    }
    AddWeighted(result.evaluation.breakdown, world.breakdown,
                worlds[world_index].weight);
  }
  if (all_root_win) {
    result.evaluation.rank = TacticalRank::kImmediateWin;
  } else if (all_root_loss) {
    result.evaluation.rank = TacticalRank::kTerminalLoss;
  } else if (include_response && all_final_loss) {
    result.evaluation.rank = TacticalRank::kAllowsForcedWin;
  }
  return result;
}

std::vector<OneStepEvaluation>
EvaluateOneStepActions(Player player, const SearchContext& base,
                       std::span<const Action> legal,
                       std::span<const WeightedWorld> worlds,
                       std::uint64_t knowledge_hash) {
  std::vector<std::optional<OneStepWorldEvaluation>> world_evaluations(
      legal.size() * worlds.size());
  RunParallelTasks(legal.size() * worlds.size(), [&](std::size_t index) {
    const std::size_t action_index = index / worlds.size();
    const std::size_t world_index = index % worlds.size();
    SearchContext context;
    context.evaluator = base.evaluator;
    context.weights_id = base.weights_id;
    context.parallel_action_evaluation = false;
    world_evaluations[index] =
        ResolveOneStepRootWorld(player, legal[action_index],
                                worlds[world_index], knowledge_hash, context);
  });
  ResolveOneStepResponses(player, base, worlds, world_evaluations);
  std::vector<OneStepEvaluation> evaluations(legal.size());
  for (std::size_t index = 0; index < legal.size(); ++index) {
    evaluations[index] =
        AggregateOneStepAction(index, worlds, world_evaluations, true);
  }
  return evaluations;
}

void ResolveForcedPrefix(DuelState& state, Player player,
                         Action root_action,
                         const DuelState& original,
                         std::optional<std::uint64_t>& world_id,
                         const DuelState& decision,
                         std::uint64_t remaining_depth) {
  for (std::uint64_t depth = 0; depth < remaining_depth; ++depth) {
    if (state.IsTerminal()) return;
    if (state.IsChanceNode()) {
      if (!world_id) world_id = DuelBeliefSampler::WorldId(original);
      state.ApplyAction(PlanningChanceAction(
          state, KnowledgeHash(decision, player), root_action, *world_id, depth));
      continue;
    }
    if (state.CurrentPlayer() != player ||
        IsStartPlayerDecision(state)) {
      return;
    }
    const auto& legal = state.LegalActionList();
    if (legal.empty()) {
      throw std::runtime_error(
          "planning forced prefix has no legal action");
    }
    if (legal.size() != 1) return;
    state.ApplyAction(legal.front());
  }
  throw std::runtime_error(
      "planning forced prefix exceeded game limit");
}

Action SelectContinuationAction(
    const DuelState& state, std::uint64_t remaining_depth,
    SearchContext& context) {
  if (remaining_depth == 0 || state.IsTerminal() ||
      state.IsChanceNode()) {
    throw std::runtime_error(
        "Greedy continuation reached an invalid decision boundary");
  }
  const Player player = state.CurrentPlayer();
  const auto& legal = state.LegalActionList();
  if (legal.empty()) {
    throw std::runtime_error(
        "Greedy continuation has no legal action");
  }
  auto projection = context.sampler.Project(state, player);
  struct CachedContinuation {
    DuelBeliefSampler::Projection projection;
    std::uint64_t weights;
    std::uint64_t depth;
    std::optional<std::uint64_t> chance_knowledge;
    Action action;
  };
  // The exact projection determines the synthetic world, including its ID.
  // A planning draw also consumes the source decision's knowledge hash.
  // Root Greedy and OneStep never consult this continuation-only table.
  static thread_local std::vector<std::optional<CachedContinuation>> cache(512);
  auto& slot = cache[projection.Bucket() % cache.size()];
  if (slot && slot->weights == context.weights_id &&
      slot->depth == remaining_depth && slot->projection == projection &&
      (!slot->chance_knowledge || *slot->chance_knowledge == KnowledgeHash(state, player))) {
    return slot->action;
  }
  const auto canonical = context.sampler.CanonicalWorld(state, projection);
  std::optional<std::uint64_t> world_id;
  DuelState::ChildBuffer children;
  std::size_t best = 0;
  ActionEvaluation best_value;
  for (std::size_t i = 0; i < legal.size(); ++i) {
    auto& world = children.Play(*canonical, legal[i]);
    ResolveForcedPrefix(world, player, legal[i], *canonical, world_id,
                        state, remaining_depth - 1);
    ActionEvaluation candidate;
    const auto& terminal = world.Terminal();
    if (world.IsTerminal() && terminal.reason != TerminalReason::kDraw) {
      if (terminal.winner == player) {
        candidate.rank = TacticalRank::kImmediateWin;
      } else if (terminal.winner == 1 - player) {
        candidate.rank = TacticalRank::kTerminalLoss;
      }
    }
    if (i && candidate.rank < best_value.rank) continue;
    AddWeighted(candidate.breakdown,
                context.evaluator->EvaluateState(world, player), 1.0);
    if (!i || Better(candidate, legal[i], best_value, legal[best])) {
      best = i;
      best_value = candidate;
    }
  }
  const auto knowledge = world_id ? std::optional{KnowledgeHash(state, player)}
                                  : std::nullopt;
  slot.emplace(CachedContinuation{std::move(projection), context.weights_id,
                                  remaining_depth, knowledge, legal[best]});
  return legal[best];
}

Action SelectGreedyAction(const DuelState& state,
                          std::uint64_t remaining_depth,
                          SearchContext& context) {
  if (context.threat_suppression_depth > 0) {
    return SelectContinuationAction(
        state, remaining_depth, context);
  }
  const std::uint64_t policy_id =
      context.belief_world_limit == kBeliefWorldLimit &&
              context.evaluate_opponent_threats
          ? GreedyPolicyId()
          : GreedyRolloutPolicyId();
  const SearchKey key{policy_id, context.weights_id,
                      KnowledgeHash(state, state.CurrentPlayer()), remaining_depth};
  const auto cached = context.greedy_actions.find(key);
  if (cached != context.greedy_actions.end()) {
    return cached->second;
  }
  const Action action = GreedyActionCache().Get(key, [&] {
    return ChooseGreedy(state, remaining_depth, context).action;
  });
  context.greedy_actions.emplace(key, action);
  return action;
}

std::string_view TacticalRankName(TacticalRank rank) {
  switch (rank) {
    case TacticalRank::kTerminalLoss:
      return "terminal_loss";
    case TacticalRank::kAllowsForcedWin:
      return "allows_forced_win";
    case TacticalRank::kSafe:
      return "safe";
    case TacticalRank::kBlocksForcedWin:
      return "blocks_forced_win";
    case TacticalRank::kImmediateWin:
      return "immediate_win";
  }
  throw std::runtime_error("unknown tactical rank");
}

Json BreakdownJson(const EvaluationBreakdown& value) {
  return {
      {"terminal", value.terminal},
      {"immediate_threat", value.immediate_threat},
      {"economy", value.economy},
      {"military", value.military},
      {"science", value.science},
      {"politics", value.politics},
      {"pantheon", value.pantheon},
      {"conspiracy", value.conspiracy},
      {"wonders", value.wonders},
      {"tempo", value.tempo},
      {"card_access", value.card_access},
      {"victory_points", value.victory_points},
      {"total", value.Total()},
  };
}

std::string GreedyCanonicalBytes() {
  return std::string(
             "greedy:v1\nheuristic=modular-full-rule-v1\n"
             "belief=conditioned-determinization-v3\n"
             "belief-worlds=16\nworld-id=full-synthetic-state-v3\n"
             "threat=sample-consistent-control-period-v2\n"
             "continuation=canonical-node-greedy-v1\n"
             "planning-chance=splitmix64-v1\nstate=") +
         std::string(kStateSchemaSha256) + "\naction=" +
         std::string(kGameActionRegistrySha256) + "\nmaterial=" +
         std::string(generated::kMaterialSha256) + "\nwonder=" +
         std::string(generated::kWonderContractSha256);
}

std::string OneStepCanonicalBytes() {
  return std::string(
             "one-step:v1\nvalue=root-plus-response-v1\n"
             "root-belief-worlds=16\nroot-actions=all\n"
             "response=canonical-world-greedy-rollout-v1\n"
             "response-belief-worlds=1\n"
             "response-second-order-threats=0\n"
             "response-control-period=complete\n"
             "greedy=") +
         std::string(GreedyPolicyHash()) + "\nstate=" +
         std::string(kStateSchemaSha256) + "\naction=" +
         std::string(kGameActionRegistrySha256) + "\nmaterial=" +
         std::string(generated::kMaterialSha256) + "\nwonder=" +
         std::string(generated::kWonderContractSha256);
}

constexpr std::array<IsmctsConfig, 4> kIsmctsConfigs{{
    {"ismcts:l0", 0, 8, 256, 1, 0, 0, 0, 8192},
    {"ismcts:l1", 256, 8, 256, 2, 128, 1.0 / 256.0, 1.0 / 8.0, 8192},
    {"ismcts:l2", 256, 8, 256, 2, 128, 1.0 / 256.0, 1.0 / 8.0, 7168},
    {"ismcts:l3", 256, 8, 256, 2, 128, 1.0 / 256.0, 1.0 / 8.0, 6144},
}};

constexpr std::array<std::string_view, 4> kIsmctsPolicyHashes{{
    "1ff5a4a6790eeec7c10c584493cebadf618bae3055f3a58f468a781cb87a6686",
    "03f85f84091fcbe46feaafaa28679a814cb32a14b168d409dddac8973cf6c591",
    "d8630106760b73a08c1ba13a98fa098f39cb4fce82e478ef7070ebe908cc018a",
    "ddf357aad92db15ec6ac30a20eb801f2bb396b56e9157e3b1b765446d4ecc2b2",
}};

std::string RootOverrideMarginCanonical(double value) {
  if (value == 0)
    return "0";
  if (value == 1.0 / 256.0)
    return "1/256";
  if (value == 1.0 / 128.0)
    return "1/128";
  if (value == 1.0 / 64.0)
    return "1/64";
  throw std::logic_error("invalid ISMCTS root override margin");
}

std::string UctExplorationCanonical(double value) {
  if (value == 0)
    return "0";
  if (value == 1.0 / 8.0)
    return "1/8";
  if (value == 1.0 / 4.0)
    return "1/4";
  if (value == 1.0 / 2.0)
    return "1/2";
  throw std::logic_error("invalid ISMCTS UCT exploration");
}

std::string LeafScaleCanonical(double value) {
  if (value == 8192)
    return "8192";
  if (value == 7168)
    return "7168";
  if (value == 6144)
    return "6144";
  throw std::logic_error("invalid ISMCTS leaf scale");
}

std::vector<std::pair<std::size_t, std::uint64_t>>
IsmctsRootSchedule(std::size_t retained_actions, std::uint64_t sample_rounds) {
  if (retained_actions == 0) {
    throw std::invalid_argument("ISMCTS root schedule has no action");
  }
  std::vector<std::pair<std::size_t, std::uint64_t>> schedule;
  schedule.reserve(retained_actions * sample_rounds);
  for (std::uint64_t round = 0; round < sample_rounds; ++round) {
    for (std::size_t index = 0; index < retained_actions; ++index) {
      schedule.emplace_back(index, round);
    }
  }
  return schedule;
}

std::size_t SelectIsmctsRootIndex(std::span<const double> search_means,
                                  double override_margin) {
  if (search_means.empty() || !std::isfinite(override_margin) ||
      override_margin < 0) {
    throw std::invalid_argument("ISMCTS root comparison is invalid");
  }
  for (double value : search_means) {
    if (!std::isfinite(value)) {
      throw std::invalid_argument("ISMCTS root mean is non-finite");
    }
  }
  std::size_t selected = 0;
  for (std::size_t index = 1; index < search_means.size(); ++index) {
    if (search_means[index] <= search_means.front() + override_margin + 1e-12) {
      continue;
    }
    if (selected == 0 || search_means[index] > search_means[selected] + 1e-12) {
      selected = index;
    }
  }
  return selected;
}

std::size_t IsmctsProfileIndex(IsmctsProfile profile) {
  switch (profile) {
    case IsmctsProfile::kL0:
      return 0;
    case IsmctsProfile::kL1:
      return 1;
    case IsmctsProfile::kL2:
      return 2;
    case IsmctsProfile::kL3:
      return 3;
  }
  throw std::invalid_argument("unknown ISMCTS profile");
}

enum class ProofResult {
  kProven,
  kDisproven,
  kUnresolved,
};

struct ProofWorld {
  std::unique_ptr<DuelState> state;
  std::uint64_t root_ordinal;
  bool opponent_control_started = false;
};

struct ProofContext {
  Player root_player;
  std::uint64_t transition_limit;
  std::uint64_t transitions = 0;
  std::vector<std::size_t> root_history_sizes;
  std::map<std::string, ProofResult> memo;
};

struct RootActionSearch {
  Action action;
  RootTacticalProof proof = RootTacticalProof::kUnresolved;
  std::uint64_t proof_work = 0;
  TacticalRank one_step_tactical_rank = TacticalRank::kSafe;
  double one_step_total = 0;
  double one_step_value = 0;
  bool retained = false;
  std::uint64_t search_visits = 0;
  double value_sum = 0;
};

struct SearchActionStats {
  Action action;
  std::uint64_t visits = 0;
  double value_sum = 0;
};

struct SearchNode {
  Player player;
  std::vector<Action> legal_actions;
  std::vector<SearchActionStats> actions;
  std::uint64_t visits = 0;
};

using SearchNodeKey = std::pair<Player, std::string>;
using SearchTree = std::map<SearchNodeKey, SearchNode>;

struct SearchMetrics {
  std::uint64_t expanded_nodes = 0;
  std::uint64_t binary_greedy_head_nodes = 0;
  std::uint64_t greedy_head_nodes = 0;
  std::uint64_t ternary_greedy_head_nodes = 0;
  std::uint64_t maximum_choice_depth = 0;
  std::uint64_t maximum_transition_count = 0;
  std::uint64_t chance_samples = 0;
  std::uint64_t maximum_chance_ordinal = 0;
  std::set<std::tuple<std::uint64_t, std::uint64_t, Action>> chance_outcomes;
};

struct SearchPathEntry {
  SearchNode* node;
  std::size_t action_index;
};

std::unique_ptr<DuelState> CloneDuelState(const DuelState& state) {
  std::unique_ptr<State> clone = state.Clone();
  auto* duel_state = dynamic_cast<DuelState*>(clone.release());
  if (!duel_state) {
    throw std::runtime_error("ISMCTS clone is not a duel state");
  }
  return std::unique_ptr<DuelState>(duel_state);
}

std::vector<Action> SortedLegalActions(const DuelState& state) {
  std::vector<Action> legal = state.LegalActions();
  std::sort(legal.begin(), legal.end());
  return legal;
}

std::vector<ProofWorld> CloneProofWorlds(
    const std::vector<ProofWorld>& worlds) {
  std::vector<ProofWorld> clones;
  clones.reserve(worlds.size());
  for (const ProofWorld& world : worlds) {
    clones.push_back({CloneDuelState(*world.state), world.root_ordinal,
                      world.opponent_control_started});
  }
  return clones;
}

bool ApplyCountedAction(DuelState& state, Action action,
                        std::uint64_t& transitions,
                        std::uint64_t transition_limit) {
  if (transitions >= transition_limit) return false;
  const std::vector<Action> legal = SortedLegalActions(state);
  if (!std::binary_search(legal.begin(), legal.end(), action)) {
    throw std::runtime_error("ISMCTS selected an illegal action");
  }
  state.ApplyAction(action);
  ++transitions;
  return true;
}

void AppendProofKeyInteger(std::string& key, std::uint64_t value) {
  const auto bytes =
      std::bit_cast<std::array<char, sizeof(value)>>(value);
  key.append(bytes.data(), bytes.size());
}

std::string ProofMemoKey(bool prove_win, const ProofContext& context,
                         const std::vector<ProofWorld>& worlds) {
  std::vector<std::string> records;
  records.reserve(worlds.size());
  for (const ProofWorld& world : worlds) {
    if (world.root_ordinal >= context.root_history_sizes.size()) {
      throw std::runtime_error("ISMCTS proof root ordinal is invalid");
    }
    const auto& history = world.state->FullHistory();
    const std::size_t root_history_size =
        context.root_history_sizes[world.root_ordinal];
    if (history.size() < root_history_size) {
      throw std::runtime_error("ISMCTS proof history shrank");
    }
    std::string record;
    AppendProofKeyInteger(record, world.root_ordinal);
    AppendProofKeyInteger(
        record, world.opponent_control_started ? 1 : 0);
    AppendProofKeyInteger(record, history.size() - root_history_size);
    for (std::size_t index = root_history_size; index < history.size();
         ++index) {
      AppendProofKeyInteger(
          record, static_cast<std::uint64_t>(history[index].player));
      AppendProofKeyInteger(
          record, static_cast<std::uint64_t>(history[index].action));
    }
    records.push_back(std::move(record));
  }
  std::sort(records.begin(), records.end());
  std::string key;
  AppendProofKeyInteger(key, prove_win ? 1 : 0);
  AppendProofKeyInteger(
      key, static_cast<std::uint64_t>(context.root_player));
  AppendProofKeyInteger(key,
                        static_cast<std::uint64_t>(records.size()));
  for (const std::string& record : records) {
    AppendProofKeyInteger(key,
                          static_cast<std::uint64_t>(record.size()));
    key += record;
  }
  return key;
}

ProofResult ProveFrontier(std::vector<ProofWorld> worlds, bool prove_win,
                          ProofContext& context);

struct ProofInformationGroup {
  Player player;
  std::vector<Action> legal_actions;
  std::vector<ProofWorld> worlds;
};

using ProofInformationKey = std::pair<Player, std::vector<float>>;

bool ProofGroupUsesExistentialAction(const ProofInformationGroup& group,
                                     bool prove_win,
                                     const ProofContext& context) {
  const Player opponent = 1 - context.root_player;
  return prove_win || group.player == opponent;
}

ProofResult ProveExistentialGroupAssignments(
    const std::vector<ProofInformationGroup>& groups,
    std::size_t group_index, std::vector<ProofWorld> successors,
    bool prove_win, ProofContext& context) {
  if (group_index == groups.size()) {
    return ProveFrontier(std::move(successors), prove_win, context);
  }
  const ProofInformationGroup& group = groups[group_index];
  bool saw_unresolved = false;
  for (Action action : group.legal_actions) {
    std::vector<ProofWorld> branch = CloneProofWorlds(successors);
    std::vector<ProofWorld> children = CloneProofWorlds(group.worlds);
    bool exhausted = false;
    for (ProofWorld& child : children) {
      if (!ApplyCountedAction(*child.state, action, context.transitions,
                              context.transition_limit)) {
        exhausted = true;
        break;
      }
      branch.push_back(std::move(child));
    }
    const ProofResult result =
        exhausted
            ? ProofResult::kUnresolved
            : ProveExistentialGroupAssignments(
                  groups, group_index + 1, std::move(branch), prove_win,
                  context);
    if (result == ProofResult::kProven) {
      return ProofResult::kProven;
    }
    saw_unresolved = saw_unresolved || result == ProofResult::kUnresolved;
  }
  if (saw_unresolved) return ProofResult::kUnresolved;
  return ProofResult::kDisproven;
}

ProofResult ProveFrontier(std::vector<ProofWorld> worlds, bool prove_win,
                          ProofContext& context) {
  const Player opponent = 1 - context.root_player;
  std::vector<ProofWorld> live;
  live.reserve(worlds.size());
  for (ProofWorld& world : worlds) {
    if (world.state->IsTerminal()) {
      const std::vector<double> returns = world.state->Returns();
      const bool desired = prove_win
                               ? returns[context.root_player] > 0
                               : returns[opponent] > 0;
      if (!desired) return ProofResult::kDisproven;
      continue;
    }
    if (!world.state->IsChanceNode()) {
      const Player player = world.state->CurrentPlayer();
      if (prove_win && player != context.root_player) {
        return ProofResult::kDisproven;
      }
      if (!prove_win) {
        if (player == opponent) {
          world.opponent_control_started = true;
        } else if (player != context.root_player ||
                   world.opponent_control_started) {
          return ProofResult::kDisproven;
        }
      }
    }
    live.push_back(std::move(world));
  }
  if (live.empty()) return ProofResult::kProven;

  const std::string memo_key = ProofMemoKey(prove_win, context, live);
  const auto memoized = context.memo.find(memo_key);
  if (memoized != context.memo.end()) return memoized->second;

  const bool has_chance = std::any_of(
      live.begin(), live.end(),
      [](const ProofWorld& world) { return world.state->IsChanceNode(); });
  if (has_chance) {
    std::vector<ProofWorld> expanded;
    for (ProofWorld& world : live) {
      if (!world.state->IsChanceNode()) {
        expanded.push_back(std::move(world));
        continue;
      }
      if (!world.state->CurrentChanceDescriptor()) {
        throw std::runtime_error(
            "ISMCTS proof chance node has no descriptor");
      }
      ActionsAndProbs outcomes = world.state->ChanceOutcomes();
      std::sort(outcomes.begin(), outcomes.end());
      bool found_positive = false;
      for (const auto& [action, probability] : outcomes) {
        if (!std::isfinite(probability) || probability < 0) {
          throw std::runtime_error(
              "ISMCTS proof chance probability is invalid");
        }
        if (probability == 0) continue;
        found_positive = true;
        ProofWorld child{CloneDuelState(*world.state), world.root_ordinal,
                         world.opponent_control_started};
        if (!ApplyCountedAction(*child.state, action, context.transitions,
                                context.transition_limit)) {
          return ProofResult::kUnresolved;
        }
        expanded.push_back(std::move(child));
      }
      if (!found_positive) {
        throw std::runtime_error(
            "ISMCTS proof chance node has no positive outcome");
      }
    }
    const ProofResult result =
        ProveFrontier(std::move(expanded), prove_win, context);
    if (result != ProofResult::kUnresolved) {
      context.memo.emplace(memo_key, result);
    }
    return result;
  }

  std::map<ProofInformationKey, std::vector<ProofWorld>> groups;
  for (ProofWorld& world : live) {
    const Player player = world.state->CurrentPlayer();
    groups[{player, world.state->InformationStateHashTensor(player)}].push_back(
        std::move(world));
  }
  std::vector<ProofInformationGroup> information_groups;
  information_groups.reserve(groups.size());
  for (auto& [key, group] : groups) {
    std::vector<Action> legal = SortedLegalActions(*group.front().state);
    if (legal.empty()) {
      throw std::runtime_error("ISMCTS proof reached an empty player node");
    }
    for (const ProofWorld& world : group) {
      if (world.state->CurrentPlayer() != key.first ||
          SortedLegalActions(*world.state) != legal) {
        throw std::runtime_error(
            "ISMCTS proof information group changed legal actions");
      }
    }
    information_groups.push_back(
        {key.first, std::move(legal), std::move(group)});
  }
  const bool has_universal_group = std::any_of(
      information_groups.begin(), information_groups.end(),
      [&](const ProofInformationGroup& group) {
        return !ProofGroupUsesExistentialAction(group, prove_win, context);
      });
  ProofResult result;
  if (has_universal_group) {
    std::vector<ProofWorld> successors;
    bool exhausted = false;
    for (ProofInformationGroup& group : information_groups) {
      if (ProofGroupUsesExistentialAction(group, prove_win, context)) {
        for (ProofWorld& world : group.worlds) {
          successors.push_back(std::move(world));
        }
        continue;
      }
      for (Action action : group.legal_actions) {
        std::vector<ProofWorld> children = CloneProofWorlds(group.worlds);
        for (ProofWorld& child : children) {
          if (!ApplyCountedAction(*child.state, action,
                                  context.transitions,
                                  context.transition_limit)) {
            exhausted = true;
            break;
          }
          successors.push_back(std::move(child));
        }
        if (exhausted) break;
      }
      if (exhausted) break;
    }
    result = exhausted
                 ? ProofResult::kUnresolved
                 : ProveFrontier(std::move(successors), prove_win, context);
  } else {
    result = ProveExistentialGroupAssignments(
        information_groups, 0, {}, prove_win, context);
  }
  if (result != ProofResult::kUnresolved) {
    context.memo.emplace(memo_key, result);
  }
  return result;
}

RootActionSearch ProveRootAction(
    Player player, Action action,
    std::span<const WeightedWorld> worlds,
    std::uint64_t transition_limit) {
  RootActionSearch result;
  result.action = action;
  ProofContext context{player, transition_limit};
  std::vector<ProofWorld> frontier;
  frontier.reserve(worlds.size());
  for (const WeightedWorld& weighted : worlds) {
    const std::uint64_t root_ordinal = frontier.size();
    context.root_history_sizes.push_back(
        weighted.state->FullHistory().size());
    ProofWorld world{CloneDuelState(*weighted.state), root_ordinal, false};
    if (!ApplyCountedAction(*world.state, action, context.transitions,
                            context.transition_limit)) {
      result.proof_work = context.transitions;
      return result;
    }
    frontier.push_back(std::move(world));
  }
  const ProofResult win =
      ProveFrontier(CloneProofWorlds(frontier), true, context);
  if (win == ProofResult::kProven) {
    result.proof = RootTacticalProof::kProvenImmediateWin;
  } else if (win == ProofResult::kDisproven &&
             context.transitions < context.transition_limit) {
    const ProofResult loss =
        ProveFrontier(std::move(frontier), false, context);
    if (loss == ProofResult::kProven) {
      result.proof = RootTacticalProof::kProvenImmediateLoss;
    }
  }
  result.proof_work = context.transitions;
  return result;
}

std::vector<WeightedWorld>
ValidatedBelief(const DuelState &state, Player player,
                std::size_t world_limit = kBeliefWorldLimit) {
  DuelBeliefSampler sampler;
  std::vector<WeightedWorld> worlds =
      sampler.Sample(state, player, world_limit);
  if (worlds.empty() || worlds.size() > world_limit) {
    throw std::runtime_error("ISMCTS belief has an invalid world count");
  }
  const std::string information = state.InformationStateString(player);
  const std::vector<Action> legal = SortedLegalActions(state);
  std::set<std::uint64_t> world_ids;
  long double total_weight = 0;
  std::uint64_t previous_id = 0;
  bool first = true;
  for (const WeightedWorld& world : worlds) {
    if (!world.state || !std::isfinite(world.weight) ||
        world.weight <= 0 ||
        world.state->CurrentPlayer() != player ||
        world.state->InformationStateString(player) != information ||
        SortedLegalActions(*world.state) != legal ||
        !world_ids.insert(world.id).second ||
        (!first && world.id <= previous_id)) {
      throw std::runtime_error("ISMCTS belief contract is invalid");
    }
    total_weight += world.weight;
    previous_id = world.id;
    first = false;
  }
  if (std::abs(total_weight - 1.0L) > 1e-12L) {
    throw std::runtime_error("ISMCTS belief weights do not sum to one");
  }
  return worlds;
}

struct PreparedIsmctsRoot {
  Player player;
  std::vector<Action> legal_actions;
  std::vector<WeightedWorld> worlds;
  std::vector<WeightedWorld> guidance_worlds;
  std::uint64_t knowledge_hash;
  std::uint64_t belief_hash;
  SearchNodeKey information_key;
};

PreparedIsmctsRoot PrepareIsmctsRoot(const DuelState &state) {
  const Player player = state.CurrentPlayer();
  std::vector<Action> legal = SortedLegalActions(state);
  if (legal.empty()) {
    throw std::runtime_error("IsmctsBot has no legal action");
  }
  std::vector<WeightedWorld> worlds = ValidatedBelief(state, player);
  std::vector<WeightedWorld> guidance_worlds;
  if (state.Age() == 0) {
    guidance_worlds = ValidatedBelief(state, player, 1);
  }
  const std::uint64_t knowledge_hash = KnowledgeHash(state, player);
  const std::uint64_t belief_hash = BeliefHash(worlds);
  return {
      player,
      std::move(legal),
      std::move(worlds),
      std::move(guidance_worlds),
      knowledge_hash,
      belief_hash,
      {player, state.InformationStateString(player)},
  };
}

void ApplySimulationAction(DuelState& state, Action action,
                           std::uint64_t& transition_count) {
  if (!ApplyCountedAction(state, action, transition_count,
                          kMaxGameLength)) {
    throw std::runtime_error("ISMCTS transition guard exhausted");
  }
}

void AdvanceToChoiceBoundary(
    DuelState& state, std::uint64_t schedule_id,
    std::uint64_t knowledge_hash, std::uint64_t simulation_index,
    std::uint64_t& chance_ordinal, std::uint64_t& transition_count,
    SearchMetrics& metrics) {
  while (!state.IsTerminal()) {
    if (state.IsChanceNode()) {
      const std::optional<ChanceDescriptor> descriptor =
          state.CurrentChanceDescriptor();
      if (!descriptor) {
        throw std::runtime_error(
            "ISMCTS chance node has no descriptor");
      }
      ActionsAndProbs outcomes = state.ChanceOutcomes();
      std::sort(outcomes.begin(), outcomes.end());
      std::vector<double> probabilities;
      probabilities.reserve(outcomes.size());
      for (const auto& [action, probability] : outcomes) {
        static_cast<void>(action);
        if (!std::isfinite(probability) || probability < 0) {
          throw std::runtime_error(
              "ISMCTS chance probability is invalid");
        }
        probabilities.push_back(probability);
      }
      const std::uint64_t word = protocol::IsmctsChanceWord(
          schedule_id, knowledge_hash, simulation_index,
          static_cast<std::uint64_t>(descriptor->scope),
          descriptor->invocation_index, chance_ordinal,
          descriptor->sorted_material_ids);
      const Action action =
          outcomes[protocol::SampleIndex(
                       probabilities, protocol::UnitInterval(word))]
              .first;
      metrics.chance_outcomes.emplace(
          static_cast<std::uint64_t>(descriptor->scope),
          descriptor->invocation_index, action);
      ++metrics.chance_samples;
      ApplySimulationAction(state, action, transition_count);
      ++chance_ordinal;
      metrics.maximum_chance_ordinal =
          std::max(metrics.maximum_chance_ordinal, chance_ordinal);
      continue;
    }
    const std::vector<Action> legal = SortedLegalActions(state);
    if (legal.empty()) {
      throw std::runtime_error(
          "ISMCTS reached an empty player node");
    }
    if (legal.size() > 1) return;
    ApplySimulationAction(state, legal.front(), transition_count);
  }
}

std::array<double, 2> LeafValueFromTotals(double player_zero,
                                          double player_one,
                                          double leaf_scale) {
  const double difference = player_zero - player_one;
  const double value = std::tanh(difference / leaf_scale);
  if (!std::isfinite(player_zero) || !std::isfinite(player_one) ||
      !std::isfinite(leaf_scale) || leaf_scale <= 0 ||
      !std::isfinite(difference) || !std::isfinite(value)) {
    throw std::runtime_error("ISMCTS leaf value is non-finite");
  }
  return {value, -value};
}

std::array<double, 2> SearchLeafValue(
    const DuelState& state, const DuelHeuristic& heuristic,
    double leaf_scale) {
  if (state.IsTerminal()) {
    const std::vector<double> returns = state.Returns();
    if (returns.size() != 2 || !std::isfinite(returns[0]) ||
        !std::isfinite(returns[1])) {
      throw std::runtime_error("ISMCTS terminal value is invalid");
    }
    return {returns[0], returns[1]};
  }
  if (state.IsChanceNode() || SortedLegalActions(state).size() < 2) {
    throw std::runtime_error("ISMCTS leaf is not a choice boundary");
  }
  return LeafValueFromTotals(
      heuristic.EvaluateState(state, 0).Total(),
      heuristic.EvaluateState(state, 1).Total(), leaf_scale);
}

std::size_t SelectSearchAction(SearchNode& node, double uct_exploration,
                               bool& expanded) {
  for (std::size_t index = 0; index < node.actions.size(); ++index) {
    if (node.actions[index].visits == 0) {
      expanded = true;
      return index;
    }
  }
  expanded = false;
  std::size_t best = 0;
  double best_score = 0;
  for (std::size_t index = 0; index < node.actions.size(); ++index) {
    const SearchActionStats& action = node.actions[index];
    const double mean = action.value_sum / action.visits;
    const double score =
        mean + uct_exploration *
                   std::sqrt(std::log(static_cast<double>(node.visits)) /
                             static_cast<double>(action.visits));
    if (!std::isfinite(score)) {
      throw std::runtime_error("ISMCTS UCT score is non-finite");
    }
    if (index == 0 || score > best_score ||
        (score == best_score && action.action < node.actions[best].action)) {
      best = index;
      best_score = score;
    }
  }
  return best;
}

SearchNode& FindOrCreateSearchNode(
    SearchTree& tree, const SearchNodeKey& key, Player player,
    const std::vector<Action>& legal, SearchMetrics& metrics,
    std::optional<Action> expansion_head = std::nullopt) {
  auto [node_it, inserted] = tree.try_emplace(key);
  SearchNode& node = node_it->second;
  if (inserted) {
    node.player = player;
    node.legal_actions = legal;
    if (expansion_head) {
      if (!std::binary_search(legal.begin(), legal.end(), *expansion_head)) {
        throw std::runtime_error("ISMCTS expansion head is illegal");
      }
      node.actions.push_back({*expansion_head});
    }
    for (Action action : legal) {
      if (expansion_head && action == *expansion_head) continue;
      node.actions.push_back({action});
    }
    ++metrics.expanded_nodes;
  } else if (node.player != player || node.legal_actions != legal) {
    throw std::runtime_error(
        "ISMCTS information key changed legal actions");
  }
  return node;
}

void RunIsmctsSimulation(const std::vector<WeightedWorld> &worlds,
                         const SearchNodeKey &root_key,
                         const std::vector<Action> &root_actions,
                         Action root_action, IsmctsProfile profile,
                         std::uint64_t knowledge_hash,
                         std::uint64_t sample_round, SearchTree &tree,
                         SearchMetrics &metrics,
                         std::set<std::pair<Action, Player>> &guided_roots,
                         std::set<std::pair<Action, Player>> &binary_roots,
                         std::set<std::pair<Action, Player>> &ternary_roots) {
  std::vector<double> probabilities;
  probabilities.reserve(worlds.size());
  for (const WeightedWorld& world : worlds) {
    probabilities.push_back(world.weight);
  }
  const std::size_t world_index = protocol::SampleIndex(
      probabilities, protocol::UnitInterval(protocol::IsmctsBeliefWord(
                         protocol::kIsmctsScheduleId, knowledge_hash,
                         sample_round)));
  std::unique_ptr<DuelState> state =
      CloneDuelState(*worlds[world_index].state);
  std::uint64_t choice_depth = 0;
  std::uint64_t chance_ordinal = 0;
  std::uint64_t transition_count = 0;
  std::vector<SearchPathEntry> path;
  const IsmctsConfig& config = GetIsmctsConfig(profile);
  std::array<double, 2> leaf{};
  while (true) {
    if (state->IsTerminal() || state->IsChanceNode()) {
      throw std::runtime_error(
          "ISMCTS simulation lost its choice boundary");
    }
    const Player player = state->CurrentPlayer();
    const SearchNodeKey key{
        player, state->InformationStateString(player)};
    const std::vector<Action> actual_legal = SortedLegalActions(*state);
    if (actual_legal.size() < 2) {
      throw std::runtime_error(
          "ISMCTS simulation reached a non-branching boundary");
    }
    const std::vector<Action>& legal =
        key == root_key ? root_actions : actual_legal;
    if (legal.empty() ||
        !std::includes(actual_legal.begin(), actual_legal.end(),
                       legal.begin(), legal.end())) {
      throw std::runtime_error("ISMCTS root gate is invalid");
    }
    std::optional<Action> expansion_head;
    bool binary_head = false;
    bool ternary_head = false;
    if (key != root_key && !tree.contains(key)) {
      const bool primary = guided_roots.emplace(root_action, player).second;
      binary_head = !primary && actual_legal.size() == 2 &&
                    binary_roots.emplace(root_action, player).second;
      ternary_head = !primary && actual_legal.size() == 3 &&
                     ternary_roots.emplace(root_action, player).second;
      SearchContext context;
      context.parallel_action_evaluation = true;
      context.belief_world_limit = 1;
      context.evaluate_opponent_threats = false;
      expansion_head =
          SelectGreedyAction(*state, kMaxGameLength, context);
      ++metrics.greedy_head_nodes;
      metrics.binary_greedy_head_nodes += binary_head;
      metrics.ternary_greedy_head_nodes += ternary_head;
    }
    SearchNode& node = FindOrCreateSearchNode(
        tree, key, player, legal, metrics, expansion_head);
    bool expanded = false;
    std::size_t action_index;
    if (path.empty()) {
      if (key != root_key) {
        throw std::runtime_error("ISMCTS simulation root key changed");
      }
      const auto found = std::lower_bound(
          node.actions.begin(), node.actions.end(), root_action,
          [](const SearchActionStats &candidate, Action value) {
            return candidate.action < value;
          });
      if (found == node.actions.end() || found->action != root_action) {
        throw std::runtime_error("ISMCTS allocated root action is invalid");
      }
      action_index = std::distance(node.actions.begin(), found);
    } else {
      action_index =
          SelectSearchAction(node, config.uct_exploration, expanded);
    }
    path.push_back({&node, action_index});
    ApplySimulationAction(*state, node.actions[action_index].action,
                          transition_count);
    ++choice_depth;
    AdvanceToChoiceBoundary(
        *state, protocol::kIsmctsScheduleId, knowledge_hash, sample_round,
        chance_ordinal, transition_count, metrics);
    metrics.maximum_choice_depth =
        std::max(metrics.maximum_choice_depth, choice_depth);
    metrics.maximum_transition_count =
        std::max(metrics.maximum_transition_count, transition_count);
    if (state->IsTerminal() || expanded ||
        choice_depth >= config.maximum_choice_depth) {
      leaf = SearchLeafValue(*state, DuelHeuristic{}, config.leaf_scale);
      break;
    }
  }
  for (const SearchPathEntry& entry : path) {
    SearchActionStats &action = entry.node->actions[entry.action_index];
    ++action.visits;
    action.value_sum += leaf[entry.node->player];
    ++entry.node->visits;
  }
}

std::string_view IsmctsProfileName(IsmctsProfile profile) {
  switch (profile) {
    case IsmctsProfile::kL0:
      return "L0";
    case IsmctsProfile::kL1:
      return "L1";
    case IsmctsProfile::kL2:
      return "L2";
    case IsmctsProfile::kL3:
      return "L3";
  }
  throw std::invalid_argument("unknown ISMCTS profile");
}

std::pair<Action, std::string> DecideIsmcts(PreparedIsmctsRoot input,
                                            IsmctsProfile profile) {
  const Player player = input.player;
  const IsmctsConfig& config = GetIsmctsConfig(profile);
  const std::vector<Action> &legal = input.legal_actions;
  const std::vector<WeightedWorld> &worlds = input.worlds;
  const std::span<const WeightedWorld> guidance_worlds =
      input.guidance_worlds.empty()
          ? std::span<const WeightedWorld>(worlds)
          : std::span<const WeightedWorld>(input.guidance_worlds);
  const std::uint64_t knowledge_hash = input.knowledge_hash;
  const std::uint64_t belief_hash = input.belief_hash;
  std::future<std::vector<OneStepEvaluation>> guidance;
  if (legal.size() > 1) {
    guidance = std::async(std::launch::async, [&] {
      const SearchContext default_context;
      return EvaluateOneStepActions(player, default_context, legal,
                                    guidance_worlds, knowledge_hash);
    });
  }
  std::vector<RootActionSearch> root;
  root.reserve(legal.size());
  for (Action action : legal) {
    root.push_back(ProveRootAction(
        player, action, worlds,
        config.proof_transitions_per_root_action));
  }

  const bool has_win = std::any_of(
      root.begin(), root.end(), [](const RootActionSearch& action) {
        return action.proof == RootTacticalProof::kProvenImmediateWin;
      });
  const bool has_unresolved = std::any_of(
      root.begin(), root.end(), [](const RootActionSearch& action) {
        return action.proof != RootTacticalProof::kProvenImmediateLoss;
      });
  std::vector<Action> retained;
  for (const RootActionSearch& action : root) {
    if ((has_win &&
         action.proof == RootTacticalProof::kProvenImmediateWin) ||
        (!has_win &&
         (!has_unresolved ||
          action.proof != RootTacticalProof::kProvenImmediateLoss))) {
      retained.push_back(action.action);
    }
  }
  if (retained.empty()) {
    throw std::runtime_error("ISMCTS proof gate removed every action");
  }

  TacticalRank root_tactical_rank = TacticalRank::kSafe;
  if (guidance.valid()) {
    const std::vector<OneStepEvaluation> evaluations = guidance.get();
    if (evaluations.size() != root.size()) {
      throw std::runtime_error("ISMCTS root guidance size is invalid");
    }
    for (std::size_t index = 0; index < root.size(); ++index) {
      RootActionSearch &action = root[index];
      action.one_step_tactical_rank = evaluations[index].evaluation.rank;
      action.one_step_total = evaluations[index].evaluation.breakdown.Total();
      action.one_step_value = std::tanh(action.one_step_total / 8192.0);
      if (!std::isfinite(action.one_step_value)) {
        throw std::runtime_error("ISMCTS root guidance value is non-finite");
      }
    }
    bool first_rank = true;
    for (const RootActionSearch &action : root) {
      if (!std::binary_search(retained.begin(), retained.end(),
                              action.action)) {
        continue;
      }
      if (first_rank || action.one_step_tactical_rank > root_tactical_rank) {
        root_tactical_rank = action.one_step_tactical_rank;
        first_rank = false;
      }
    }
    std::erase_if(retained, [&](Action action) {
      const auto found =
          std::lower_bound(root.begin(), root.end(), action,
                           [](const RootActionSearch &candidate, Action value) {
                             return candidate.action < value;
                           });
      return found == root.end() || found->action != action ||
             found->one_step_tactical_rank != root_tactical_rank;
    });
    if (retained.empty()) {
      throw std::runtime_error("ISMCTS root guidance removed every action");
    }
  }

  const auto find_root = [&](Action action) {
    return std::lower_bound(
        root.begin(), root.end(), action,
        [](const RootActionSearch &candidate, Action value) {
          return candidate.action < value;
        });
  };
  std::sort(retained.begin(), retained.end(), [&](Action left, Action right) {
    const auto left_root = find_root(left);
    const auto right_root = find_root(right);
    if (left_root == root.end() || left_root->action != left ||
        right_root == root.end() || right_root->action != right) {
      throw std::runtime_error("ISMCTS root guidance action is invalid");
    }
    if (left_root->one_step_tactical_rank !=
        right_root->one_step_tactical_rank) {
      return left_root->one_step_tactical_rank >
             right_root->one_step_tactical_rank;
    }
    if (std::abs(left_root->one_step_total - right_root->one_step_total) >
        1e-12) {
      return left_root->one_step_total > right_root->one_step_total;
    }
    return left < right;
  });
  if (config.root_action_limit == 0) {
    throw std::runtime_error("ISMCTS root action limit is zero");
  }
  if (retained.size() > config.root_action_limit) {
    retained.resize(config.root_action_limit);
  }
  for (Action action : retained) {
    const auto found = find_root(action);
    if (found == root.end() || found->action != action) {
      throw std::runtime_error("ISMCTS retained root action is invalid");
    }
    found->retained = true;
  }

  SearchTree tree;
  SearchMetrics metrics;
  const SearchNodeKey &root_key = input.information_key;
  std::uint64_t simulations = 0;
  std::uint64_t root_sample_rounds = 0;
  if (retained.size() > 1) {
    std::vector<Action> root_actions = retained;
    std::sort(root_actions.begin(), root_actions.end());
    SearchNode root_node;
    root_node.player = player;
    root_node.legal_actions = root_actions;
    for (Action action : root_actions) {
      root_node.actions.push_back({action});
    }
    tree.emplace(root_key, std::move(root_node));
    ++metrics.expanded_nodes;
    root_sample_rounds = config.root_sample_rounds;
    if (root_sample_rounds == 0) {
      throw std::runtime_error("ISMCTS multi-action root has no simulations");
    }
    const auto schedule =
        IsmctsRootSchedule(retained.size(), root_sample_rounds);
    std::set<std::pair<Action, Player>> guided_roots;
    std::set<std::pair<Action, Player>> binary_roots;
    std::set<std::pair<Action, Player>> ternary_roots;
    simulations = schedule.size();
    if (simulations > config.simulations) {
      throw std::runtime_error("ISMCTS root simulation budget exceeded");
    }
    for (const auto &[root_index, sample_round] : schedule) {
      RunIsmctsSimulation(worlds, root_key, root_actions, retained[root_index],
                          profile, knowledge_hash, sample_round, tree, metrics,
                          guided_roots, binary_roots, ternary_roots);
    }
    const auto root_found = tree.find(root_key);
    if (root_found == tree.end() || root_found->second.visits != simulations) {
      throw std::runtime_error("ISMCTS root visit count is invalid");
    }
    for (const SearchActionStats &stats : root_found->second.actions) {
      const auto action = std::find_if(
          root.begin(), root.end(), [&](const RootActionSearch& candidate) {
            return candidate.action == stats.action;
          });
      if (action == root.end()) {
        throw std::runtime_error("ISMCTS root statistics are invalid");
      }
      action->search_visits = stats.visits;
      action->value_sum = stats.value_sum;
    }
  }
  const std::uint64_t non_root_nodes =
      metrics.expanded_nodes == 0 ? 0 : metrics.expanded_nodes - 1;
  if (metrics.binary_greedy_head_nodes > 2 * retained.size() ||
      metrics.ternary_greedy_head_nodes > 2 * retained.size() ||
      metrics.greedy_head_nodes != non_root_nodes ||
      metrics.greedy_head_nodes > simulations) {
    throw std::runtime_error("ISMCTS Greedy head bound is invalid");
  }

  const auto search_mean_value = [](const RootActionSearch &action) {
    return action.search_visits == 0
               ? 0.0
               : action.value_sum / static_cast<double>(action.search_visits);
  };
  std::vector<double> search_means;
  search_means.reserve(retained.size());
  for (Action action : retained) {
    RootActionSearch &candidate = *find_root(action);
    const double candidate_mean = search_mean_value(candidate);
    if (!std::isfinite(candidate_mean)) {
      throw std::runtime_error("ISMCTS root mean is non-finite");
    }
    search_means.push_back(candidate_mean);
  }
  RootActionSearch *selected = &*find_root(retained[SelectIsmctsRootIndex(
      search_means, config.root_override_margin)]);

  Json root_actions = Json::array();
  for (const RootActionSearch& action : root) {
    root_actions.push_back({
        {"action", action.action},
        {"one_step_total", action.one_step_total},
        {"one_step_tactical_rank",
         TacticalRankName(action.one_step_tactical_rank)},
        {"one_step_value", action.one_step_value},
        {"proof", RootTacticalProofName(action.proof)},
        {"proof_work", action.proof_work},
        {"retained", action.retained},
        {"search_mean_value", search_mean_value(action)},
        {"search_visits", action.search_visits},
    });
  }
  const Json detail{
      {"action", selected->action},
      {"belief_hash", belief_hash},
      {"binary_greedy_head_nodes", metrics.binary_greedy_head_nodes},
      {"chance_samples", metrics.chance_samples},
      {"distinct_chance_outcomes", metrics.chance_outcomes.size()},
      {"expanded_nodes", metrics.expanded_nodes},
      {"greedy_head_nodes", metrics.greedy_head_nodes},
      {"knowledge_hash", knowledge_hash},
      {"leaf_scale", config.leaf_scale},
      {"maximum_chance_ordinal", metrics.maximum_chance_ordinal},
      {"maximum_choice_depth", metrics.maximum_choice_depth},
      {"maximum_transition_count", metrics.maximum_transition_count},
      {"policy_contract_sha256", IsmctsPolicyContractSha256(profile)},
      {"policy_id", IsmctsPolicyId(profile)},
      {"profile", IsmctsProfileName(profile)},
      {"proof_work", selected->proof_work},
      {"root_action_limit", config.root_action_limit},
      {"root_guidance_action", retained.front()},
      {"root_guidance_policy_hash", OneStepPolicyHash()},
      {"root_guidance_worlds", guidance_worlds.size()},
      {"root_override_margin", config.root_override_margin},
      {"root_actions", std::move(root_actions)},
      {"root_retained_actions", retained},
      {"root_sample_rounds", root_sample_rounds},
      {"root_tactical_rank", TacticalRankName(root_tactical_rank)},
      {"root_tactical_proof", RootTacticalProofName(selected->proof)},
      {"simulation_schedule_id", protocol::kIsmctsScheduleId},
      {"simulations", simulations},
      {"ternary_greedy_head_nodes", metrics.ternary_greedy_head_nodes},
      {"uct_exploration", config.uct_exploration},
  };
  return {selected->action, detail.dump()};
}
}

#ifdef DUEL_ISMCTS_TESTING
namespace testing {

std::vector<std::pair<std::size_t, std::uint64_t>>
IsmctsRootScheduleForTesting(std::size_t retained_actions,
                             std::uint64_t sample_rounds) {
  return IsmctsRootSchedule(retained_actions, sample_rounds);
}

std::size_t
SelectIsmctsRootIndexForTesting(const std::vector<double> &search_means,
                                double override_margin) {
  return SelectIsmctsRootIndex(search_means, override_margin);
}

std::pair<std::string, std::uint64_t> ProveIsmctsFrontierForTesting(
    const std::vector<const DuelState*>& states, Player root_player,
    bool prove_win, std::uint64_t transition_limit) {
  std::vector<ProofWorld> worlds;
  worlds.reserve(states.size());
  ProofContext context{root_player, transition_limit};
  for (const DuelState* state : states) {
    if (!state) {
      throw std::invalid_argument("ISMCTS proof test state is null");
    }
    const std::uint64_t root_ordinal = worlds.size();
    context.root_history_sizes.push_back(state->FullHistory().size());
    worlds.push_back({CloneDuelState(*state), root_ordinal, false});
  }
  const ProofResult result =
      ProveFrontier(std::move(worlds), prove_win, context);
  switch (result) {
    case ProofResult::kProven:
      return {"proven", context.transitions};
    case ProofResult::kDisproven:
      return {"disproven", context.transitions};
    case ProofResult::kUnresolved:
      return {"unresolved", context.transitions};
  }
  throw std::logic_error("unknown ISMCTS proof result");
}

std::array<std::uint64_t, 6> IsmctsCompositeCountersForTesting(
    const DuelState& input) {
  std::unique_ptr<DuelState> state = CloneDuelState(input);
  std::uint64_t choice_depth = 0;
  std::uint64_t chance_ordinal = 0;
  std::uint64_t transition_count = 0;
  SearchMetrics metrics;
  for (int choice = 0; choice < 2; ++choice) {
    if (state->IsTerminal() || state->IsChanceNode()) {
      throw std::runtime_error("ISMCTS composite fixture lost a choice");
    }
    const std::vector<Action> legal = SortedLegalActions(*state);
    if (legal.size() < 2) {
      throw std::runtime_error("ISMCTS composite fixture is not branching");
    }
    ApplySimulationAction(*state, legal.front(), transition_count);
    ++choice_depth;
    AdvanceToChoiceBoundary(
        *state, IsmctsPolicyId(IsmctsProfile::kL0), 0, 0,
        chance_ordinal, transition_count, metrics);
    metrics.maximum_choice_depth =
        std::max(metrics.maximum_choice_depth, choice_depth);
    metrics.maximum_transition_count =
        std::max(metrics.maximum_transition_count, transition_count);
  }
  if (state->IsTerminal() || state->IsChanceNode() ||
      SortedLegalActions(*state).size() < 2) {
    throw std::runtime_error(
        "ISMCTS composite fixture did not reach a choice boundary");
  }
  return {choice_depth, chance_ordinal, transition_count,
          metrics.maximum_choice_depth,
          metrics.maximum_transition_count, metrics.chance_samples};
}

std::string IsmctsPreparedRootSignatureForTesting(const DuelState &state) {
  const PreparedIsmctsRoot input = PrepareIsmctsRoot(state);
  Json worlds = Json::array();
  for (const WeightedWorld &world : input.worlds) {
    worlds.push_back({
        {"state", world.state->Serialize()},
        {"weight_bits", std::bit_cast<std::uint64_t>(world.weight)},
    });
  }
  return Json{
      {"belief_hash", input.belief_hash},
      {"information_state", input.information_key.second},
      {"knowledge_hash", input.knowledge_hash},
      {"legal_actions", input.legal_actions},
      {"player", input.player},
      {"worlds", std::move(worlds)},
  }
      .dump();
}

void RejectIsmctsNonFiniteLeafForTesting() {
  static_cast<void>(LeafValueFromTotals(std::nan(""), 0, 8192));
}

void RejectIsmctsLegalMismatchForTesting() {
  SearchTree tree;
  SearchMetrics metrics;
  const SearchNodeKey key{0, "ismcts-test-information"};
  static_cast<void>(
      FindOrCreateSearchNode(tree, key, 0, {1, 2}, metrics));
  static_cast<void>(
      FindOrCreateSearchNode(tree, key, 0, {1, 3}, metrics));
}

void ExhaustIsmctsTransitionGuardForTesting(const DuelState& input) {
  std::unique_ptr<DuelState> state = CloneDuelState(input);
  const std::vector<Action> legal = SortedLegalActions(*state);
  if (legal.empty()) {
    throw std::invalid_argument("ISMCTS guard test state has no action");
  }
  std::uint64_t transition_count = kMaxGameLength;
  ApplySimulationAction(*state, legal.front(), transition_count);
}

}
#endif

std::vector<WeightedWorld> SampleValidatedBelief(
    const DuelState& state, Player player, std::size_t world_limit) {
  return ValidatedBelief(state, player, world_limit);
}

std::vector<RootTacticalResult> ProveRootTacticalActions(
    Player player, std::span<const Action> actions,
    std::span<const WeightedWorld> worlds,
    std::uint64_t transitions_per_action) {
  if (actions.empty() || transitions_per_action == 0) {
    throw std::invalid_argument("root tactical proof budget is invalid");
  }
  std::vector<RootTacticalResult> results;
  results.reserve(actions.size());
  for (Action action : actions) {
    const RootActionSearch result =
        ProveRootAction(player, action, worlds, transitions_per_action);
    results.push_back({result.action, result.proof, result.proof_work});
  }
  return results;
}

std::string_view RootTacticalProofName(RootTacticalProof proof) {
  switch (proof) {
    case RootTacticalProof::kProvenImmediateWin:
      return "proven_immediate_win";
    case RootTacticalProof::kProvenImmediateLoss:
      return "proven_immediate_loss";
    case RootTacticalProof::kUnresolved:
      return "unresolved";
  }
  throw std::runtime_error("unknown root tactical proof");
}

const IsmctsConfig& GetIsmctsConfig(IsmctsProfile profile) {
  return kIsmctsConfigs[IsmctsProfileIndex(profile)];
}

std::string IsmctsPolicyCanonicalBytes(IsmctsProfile profile) {
  const IsmctsConfig& config = GetIsmctsConfig(profile);
  return std::string("ismcts:v23\nprofile=") + std::string(config.token) +
         "\nbelief=observation-closed-v1\nbelief-worlds=16\n"
         "world-id=full-synthetic-state-v3\n"
         "knowledge=canonical-information-state-v1\n"
         "simulation-schedule=policy-independent-v1\n"
         "simulation-schedule-id=5343484544554c31\n"
         "root-proof=bounded-information-frontier-v1\n"
         "proof-control-period=until-opponent-control-v1\n"
         "proof-transitions-per-root-action=" +
         std::to_string(config.proof_transitions_per_root_action) +
         "\nroot-guidance=one-step-all-actions-v2\n"
         "root-guidance-policy=" +
         std::string(OneStepPolicyHash()) +
         "\nroot-guidance-setup-worlds=1\n"
         "root-guidance-other-worlds=16\n"
         "root-guidance-gate=maximum-tactical-rank-v1\n"
         "root-action-order=one-step-better-v1\n"
         "root-action-limit=" +
         std::to_string(config.root_action_limit) +
         "\nroot-allocation=paired-sample-round-v1\n"
         "root-sample-rounds=" +
         std::to_string(config.root_sample_rounds) + "\nroot-override-margin=" +
         RootOverrideMarginCanonical(config.root_override_margin) +
         "\nroot-prior=none" +
         "\nsimulations=" + std::to_string(config.simulations) +
         "\nmaximum-choice-depth=" +
         std::to_string(config.maximum_choice_depth) +
         "\nuct=" + UctExplorationCanonical(config.uct_exploration) +
         "\nbranching-node=multi-action-choice-v1\n"
         "single-action-prefix=forced-transition-no-depth-v1\n"
         "chance-ordinal=per-root-simulation-v1\n"
         "transition-guard=max-game-length-v1\n"
         "node-key=player-information-state-v1\n"
         "expansion=all-new-information-set-greedy-head-v1\n"
         "greedy-head-evaluation=parallel-indexed-caller-worker-v1\n"
         "root-expansion=preallocated-top-k-v1\n"
         "root-selection=paired-search-mean-minimum-advantage-v1\n"
         "leaf=player-zero-tanh-difference-v1\nleaf_scale=" +
         LeafScaleCanonical(config.leaf_scale) +
         "\n"
         "simulation-stream=splitmix64-ismcts-belief-v3\n"
         "chance-stream=splitmix64-ismcts-chance-v3\nstate=" +
         std::string(kStateSchemaSha256) +
         "\naction=" + std::string(kGameActionRegistrySha256) +
         "\nmaterial=" + std::string(generated::kMaterialSha256) +
         "\nwonder=" + std::string(generated::kWonderContractSha256);
}

std::string_view IsmctsPolicyContractSha256(IsmctsProfile profile) {
  return kIsmctsPolicyHashes[IsmctsProfileIndex(profile)];
}

std::uint64_t IsmctsPolicyId(IsmctsProfile profile) {
  const std::string_view hash = IsmctsPolicyContractSha256(profile);
  std::uint64_t id = 0;
  const auto [end, error] =
      std::from_chars(hash.data(), hash.data() + 16, id, 16);
  if (error != std::errc() || end != hash.data() + 16) {
    throw std::logic_error("invalid ISMCTS policy hash");
  }
  return id;
}

IsmctsBot::IsmctsBot(IsmctsProfile profile) : profile_(profile) {
  static_cast<void>(GetIsmctsConfig(profile));
}

Action IsmctsBot::Step(const State& state) {
  return StepVerbose(state).first;
}

std::pair<Action, std::string> IsmctsBot::StepVerbose(
    const State& state) {
  const auto* duel_state = dynamic_cast<const DuelState*>(&state);
  if (!duel_state || state.IsTerminal() || state.IsChanceNode()) {
    throw std::invalid_argument(
        "IsmctsBot requires a duel player decision node");
  }
  try {
    return DecideIsmcts(PrepareIsmctsRoot(*duel_state), profile_);
  } catch (const std::exception &) {
    throw std::runtime_error("IsmctsBot decision failed");
  }
}

std::uint64_t GreedyPolicyId() {
  static const std::uint64_t id =
      protocol::StableBytesHash(GreedyCanonicalBytes());
  return id;
}

std::string_view GreedyPolicyHash() {
  static const std::string hash = [] {
    std::ostringstream stream;
    stream << std::hex << std::setfill('0') << std::setw(16)
           << GreedyPolicyId();
    return stream.str();
  }();
  return hash;
}

std::uint64_t OneStepPolicyId() {
  static const std::uint64_t id =
      protocol::StableBytesHash(OneStepCanonicalBytes());
  return id;
}

std::string_view OneStepPolicyHash() {
  static const std::string hash = [] {
    std::ostringstream stream;
    stream << std::hex << std::setfill('0') << std::setw(16)
           << OneStepPolicyId();
    return stream.str();
  }();
  return hash;
}

namespace {

DuelHeuristic::Multipliers ParseMultipliers(std::string_view token) {
  if (!token.starts_with(kTunedGreedyPrefix)) {
    throw std::invalid_argument("expected a tuned Greedy policy token");
  }
  token.remove_prefix(kTunedGreedyPrefix.size());
  DuelHeuristic::Multipliers weights;
  for (std::size_t i = 0; i < weights.size(); ++i) {
    const auto comma = token.find(',');
    const auto field = token.substr(0, comma);
    // Canonical positive integers in thousandths keep IDs independent of
    // locale and floating-point formatting.
    int units = 0;
    const auto [end, error] =
        std::from_chars(field.data(), field.data() + field.size(), units);
    if (error != std::errc() || end != field.data() + field.size() ||
        units < 1 || units > 8000 || field.front() == '0' ||
        (comma == std::string_view::npos) != (i + 1 == weights.size())) {
      throw std::invalid_argument("invalid tuned Greedy multipliers");
    }
    weights[i] = units / 1000.0;
    if (comma != std::string_view::npos) token.remove_prefix(comma + 1);
  }
  return weights;
}

GreedySelection SelectGreedyDecision(const State& state,
                                    const DuelHeuristic& heuristic,
                                    std::uint64_t weights_id) {
  const auto* duel_state = dynamic_cast<const DuelState*>(&state);
  if (!duel_state || state.IsTerminal() || state.IsChanceNode()) {
    throw std::invalid_argument(
        "GreedyBot requires a duel player decision node");
  }
  std::vector<Action> legal = state.LegalActions();
  if (legal.empty()) {
    throw std::runtime_error("GreedyBot has no legal action");
  }
  SearchContext context;
  context.evaluator = &heuristic;
  context.weights_id = weights_id;
  return ChooseGreedy(*duel_state, kMaxGameLength, context);
}

std::pair<Action, std::string> DescribeGreedyDecision(
    const GreedySelection& best, std::string_view policy_hash) {
  const Json detail{
      {"action", best.action},
      {"belief_hash", BeliefHash(best.worlds)},
      {"breakdown", BreakdownJson(best.evaluation.breakdown)},
      {"knowledge_hash", best.knowledge_hash},
      {"policy_hash", policy_hash},
      {"tactical_rank", TacticalRankName(best.evaluation.rank)},
  };
  return {best.action, detail.dump()};
}

struct OneStepSelection {
  std::vector<Action> legal;
  std::vector<WeightedWorld> worlds;
  std::uint64_t knowledge_hash;
  std::vector<OneStepEvaluation> evaluations;
  std::size_t best_index;
};

std::string HexId(std::uint64_t id) {
  std::ostringstream stream;
  stream << std::hex << std::setfill('0') << std::setw(16) << id;
  return stream.str();
}

// One-step search shared by OneStep and Strategist; only the leaf evaluator
// in `base` and the reported identity differ.
OneStepSelection SelectOneStepDecision(const State& state,
                                       const SearchContext& base,
                                       std::string_view bot) {
  const auto* duel_state = dynamic_cast<const DuelState*>(&state);
  if (!duel_state || state.IsTerminal() || state.IsChanceNode()) {
    throw std::invalid_argument(std::string(bot) +
                                " requires a duel player decision node");
  }
  const Player player = state.CurrentPlayer();
  std::vector<Action> legal = state.LegalActions();
  if (legal.empty()) {
    throw std::runtime_error(std::string(bot) + " has no legal action");
  }
  std::sort(legal.begin(), legal.end());
  std::vector<WeightedWorld> worlds =
      base.sampler.Sample(
          *duel_state, player,
          duel_state->Age() == 0 ? 1 : kBeliefWorldLimit);
  const std::uint64_t knowledge_hash =
      KnowledgeHash(*duel_state, player);
  std::vector<OneStepEvaluation> evaluations =
      EvaluateOneStepActions(player, base, legal, worlds, knowledge_hash);
  std::size_t best_index = 0;
  for (std::size_t index = 1; index < legal.size(); ++index) {
    if (Better(evaluations[index].evaluation, legal[index],
               evaluations[best_index].evaluation,
               legal[best_index])) {
      best_index = index;
    }
  }
  return {std::move(legal), std::move(worlds), knowledge_hash,
          std::move(evaluations), best_index};
}

std::pair<Action, std::string> DescribeOneStepDecision(
    const OneStepSelection& selection, std::string_view policy_hash,
    std::string_view response_policy, bool all_actions) {
  const auto& [legal, worlds, knowledge_hash, evaluations, best_index] =
      selection;
  const Action best_action = legal[best_index];
  const OneStepEvaluation& best = evaluations[best_index];
  Json detail{
      {"action", best_action},
      {"belief_hash", BeliefHash(worlds)},
      {"breakdown", BreakdownJson(best.evaluation.breakdown)},
      {"knowledge_hash", knowledge_hash},
      {"policy_hash", policy_hash},
      {"response_belief_worlds", 1},
      {"response_policy", response_policy},
      {"response_second_order_threats", false},
      {"tactical_rank", TacticalRankName(best.evaluation.rank)},
  };
  if (all_actions) {
    Json preferences = Json::array();
    for (std::size_t index = 0; index < legal.size(); ++index) {
      const OneStepEvaluation& evaluation = evaluations[index];
      preferences.push_back({
          {"action_id", legal[index]},
          {"breakdown", BreakdownJson(evaluation.evaluation.breakdown)},
          {"opponent_response",
           evaluation.opponent_response
               ? Json(*evaluation.opponent_response)
               : Json(nullptr)},
          {"tactical_rank",
           TacticalRankName(evaluation.evaluation.rank)},
          {"tactical_rank_ordinal",
           static_cast<int>(evaluation.evaluation.rank)},
      });
    }
    detail["action_preferences"] = std::move(preferences);
  }
  detail["opponent_response"] =
      best.opponent_response
          ? Json(*best.opponent_response)
          : Json(nullptr);
  return {best_action, detail.dump()};
}

// The Strategist's end-of-age search: with at most this many cards left in
// Age I or in Age III, every root action is searched to the end of the age
// in this many belief worlds, within this many nodes in all.
constexpr int kEndOfAgeCardsAgeOne = 6;
constexpr int kEndOfAgeCardsAgeThree = 6;
constexpr std::size_t kEndOfAgeWorlds = 8;
constexpr std::uint64_t kEndOfAgeNodeCap = 60000;

std::string StrategistCanonicalBytes() {
  // The end-of-age lines below spell out these values.
  static_assert(kEndOfAgeCardsAgeOne == 6 && kEndOfAgeCardsAgeThree == 6 &&
                kEndOfAgeWorlds == 8 && kEndOfAgeNodeCap == 60000);
  return std::string(
             "strategist:v1\n"
             "search=one-step-root-plus-response-v1\n"
             "evaluator=") +
         std::string(StrategistEvaluator::kVersion) +
         "\nroot-belief-worlds=16\nroot-actions=all\n"
         "control-period=through-own-start-choice\n"
         "response=canonical-world-greedy-rollout-v1\n"
         "response-evaluator=same\n"
         "response-belief-worlds=1\n"
         "response-second-order-threats=0\n"
         "response-control-period=complete\n"
         "continuation=canonical-node-greedy-v1\n"
         "end-of-age-search=alpha-beta-v1\n"
         "end-of-age-cards-left=age-1:6,age-3:6\n"
         "end-of-age-belief-worlds=8\n"
         "end-of-age-node-cap=60000\n"
         "end-of-age-branching=turns-and-conspiracy-triggers\n"
         "end-of-age-chance=mix64-single-sample-v1\n"
         "end-of-age-override=within-best-tactical-rank\n"
         "planning-chance=splitmix64-v1\n"
         "belief=conditioned-determinization-v3\n"
         "state=" +
         std::string(kStateSchemaSha256) + "\naction=" +
         std::string(kGameActionRegistrySha256) + "\nmaterial=" +
         std::string(generated::kMaterialSha256) + "\nwonder=" +
         std::string(generated::kWonderContractSha256);
}

constexpr std::string_view kOneStepResponsePolicy =
    "canonical_world_greedy_rollout_v1";
constexpr std::string_view kStrategistResponsePolicy =
    "strategist_canonical_world_greedy_rollout_v1";

// The Strategist's evaluator identity keeps its searches apart from every
// other bot's in all search caches.
SearchContext StrategistContext(const StrategistEvaluator& evaluator) {
  static const std::uint64_t weights_id = protocol::StableBytesHash(
      "search-evaluator\n" + std::string(StrategistEvaluator::kVersion));
  SearchContext context;
  context.evaluator = &evaluator;
  context.weights_id = weights_id;
  return context;
}

// End-of-age alpha-beta search for the Strategist. Near the end of Age I or
// Age III, every root action is searched to the end of the age (terminal,
// the next age, or the start-player choice) in kEndOfAgeWorlds belief
// worlds. Both players branch at their turns and at conspiracy triggers;
// other sub-decisions are played greedily by the actor's own evaluation;
// chance is one deterministic sample per path. Leaves are the Strategist's
// total for the root player. Over the node cap the one-step choice stands.
//
// The chance salts (here and in SearchToEndOfAge) and the settle guard are
// part of the policy: they fix which outcome each path samples and how far
// a sub-decision chain is settled. Changing any of them changes play and
// needs new end-of-age-chance or end-of-age-search tags in
// StrategistCanonicalBytes.
struct EndOfAgeSearch {
  // Sub-decision and chance steps settled before a node is searched.
  static constexpr int kSettleGuard = 400;

  const StrategistEvaluator* evaluator = nullptr;
  Player root = 0;
  int root_age = 1;
  std::uint64_t nodes = 0;
  std::uint64_t cap = 0;
  bool aborted = false;

  // The SplitMix64 finalizer.
  static std::uint64_t Mix(std::uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
  }
  static bool IsBranch(NodeKind kind) {
    return kind == NodeKind::kPlayerTurn ||
           kind == NodeKind::kTriggerPreparedConspiracy ||
           kind == NodeKind::kTriggerUnpreparedConspiracy;
  }
  double Eval(const DuelState& state, Player player) const {
    return evaluator->EvaluateState(state, player).Total();
  }
  bool Boundary(const DuelState& state) const {
    return state.IsTerminal() || state.Age() != root_age ||
           state.CurrentNodeKind() == NodeKind::kSelectStartPlayer;
  }
  // Resolves chance nodes with one outcome each, drawn from `salt`.
  void Chance(DuelState& state, std::uint64_t salt) const {
    int draw = 0;
    while (!state.IsTerminal() && state.IsChanceNode()) {
      auto outcomes = state.ChanceOutcomes();
      std::sort(outcomes.begin(), outcomes.end());
      const double sample = (Mix(salt ^ (0x51ULL * ++draw)) >> 11) *
                            (1.0 / 9007199254740992.0);
      double cumulative = 0;
      Action outcome = outcomes.back().first;
      for (const auto& [action, probability] : outcomes) {
        cumulative += probability;
        if (sample < cumulative) {
          outcome = action;
          break;
        }
      }
      state.ApplyAction(outcome);
    }
  }
  // Plays forced moves, chance and greedy sub-decisions up to a branch or
  // the boundary.
  void Settle(DuelState& state, std::uint64_t salt) const {
    for (int step = 0; step < kSettleGuard; ++step) {
      if (Boundary(state)) return;
      if (state.IsChanceNode()) {
        Chance(state, salt + step);
        continue;
      }
      const auto& legal = state.LegalActionList();
      if (legal.size() == 1) {
        state.ApplyAction(legal.front());
        continue;
      }
      if (IsBranch(state.CurrentNodeKind())) return;
      const Player actor = state.CurrentPlayer();
      Action best = legal.front();
      double best_value = -std::numeric_limits<double>::infinity();
      for (Action action : legal) {
        DuelState child(state, action);
        Chance(child, salt ^ static_cast<std::uint64_t>(action));
        const double value = Eval(child, actor);
        if (value > best_value + 1e-12) {
          best_value = value;
          best = action;
        }
      }
      state.ApplyAction(best);
    }
  }
  // The root player's alpha-beta value of `state`: the root player
  // maximizes, the opponent minimizes, children in order of the mover's own
  // evaluation.
  double Value(DuelState& state, double alpha, double beta,
               std::uint64_t salt) {
    if (++nodes > cap) aborted = true;
    Settle(state, salt);
    if (Boundary(state) || aborted) return Eval(state, root);
    const Player mover = state.CurrentPlayer();
    const bool maximize = mover == root;
    struct Child {
      Action action;
      double key;
      std::unique_ptr<DuelState> state;
    };
    std::vector<Child> children;
    for (Action action : state.LegalActionList()) {
      auto child = std::make_unique<DuelState>(state, action);
      Chance(*child,
             salt ^ (static_cast<std::uint64_t>(action) * 0x9e37ULL));
      const double key = Eval(*child, mover);
      children.push_back({action, key, std::move(child)});
    }
    std::stable_sort(children.begin(), children.end(),
                     [](const Child& left, const Child& right) {
                       return left.key > right.key;
                     });
    double best = maximize ? -std::numeric_limits<double>::infinity()
                           : std::numeric_limits<double>::infinity();
    for (Child& child : children) {
      const double value =
          Value(*child.state, alpha, beta,
                Mix(salt ^ static_cast<std::uint64_t>(child.action)));
      if (maximize ? value > best : value < best) best = value;
      if (maximize) {
        alpha = std::max(alpha, value);
      } else {
        beta = std::min(beta, value);
      }
      if (alpha >= beta || aborted) break;
    }
    return best;
  }
};

// End-of-age searches started on this thread (tests read the count), and
// this thread's node cap: kEndOfAgeNodeCap unless a test lowers it.
thread_local std::size_t end_of_age_searches = 0;
thread_local std::uint64_t end_of_age_node_cap = kEndOfAgeNodeCap;

// Each sorted legal action of an end-of-age search, with its total over the
// belief worlds.
struct EndOfAgeTotals {
  std::vector<Action> legal;
  std::vector<double> totals;
};

// The end-of-age search of `state`, or nothing outside its window or over
// the node cap.
std::optional<EndOfAgeTotals> SearchToEndOfAge(
    const State& state, const SearchContext& context,
    const StrategistEvaluator& evaluator) {
  const auto* duel_state = dynamic_cast<const DuelState*>(&state);
  if (!duel_state || state.IsTerminal() || state.IsChanceNode() ||
      duel_state->CurrentNodeKind() != NodeKind::kPlayerTurn) {
    return std::nullopt;
  }
  const int age = duel_state->Age();
  const int limit = age == 1   ? kEndOfAgeCardsAgeOne
                    : age == 3 ? kEndOfAgeCardsAgeThree
                               : 0;
  if (limit <= 0) return std::nullopt;
  std::vector<Action> legal = state.LegalActions();
  if (legal.size() < 2) return std::nullopt;
  std::sort(legal.begin(), legal.end());
  if (StrategistEvaluator::CurrentAgeCardsLeft(*duel_state) > limit) {
    return std::nullopt;
  }
  ++end_of_age_searches;
  const Player player = state.CurrentPlayer();
  std::vector<WeightedWorld> worlds =
      context.sampler.Sample(*duel_state, player, kEndOfAgeWorlds);
  EndOfAgeSearch search;
  search.evaluator = &evaluator;
  search.root = player;
  search.root_age = age;
  search.cap = end_of_age_node_cap;
  std::vector<double> totals(legal.size(), 0.0);
  for (std::size_t world = 0; world < worlds.size(); ++world) {
    for (std::size_t index = 0; index < legal.size(); ++index) {
      const auto action = static_cast<std::uint64_t>(legal[index]);
      DuelState child(*worlds[world].state, legal[index]);
      search.Chance(child, EndOfAgeSearch::Mix(1234 + world * 7919 + action));
      totals[index] +=
          worlds[world].weight *
          search.Value(child, -std::numeric_limits<double>::infinity(),
                       std::numeric_limits<double>::infinity(),
                       EndOfAgeSearch::Mix(99 + world * 31 + action));
      if (search.aborted) return std::nullopt;
    }
  }
  return EndOfAgeTotals{std::move(legal), std::move(totals)};
}

// The action of the best end-of-age total, the lowest of equals.
std::optional<Action> StrategistEndOfAgeAction(
    const State& state, const SearchContext& context,
    const StrategistEvaluator& evaluator) {
  const std::optional<EndOfAgeTotals> search =
      SearchToEndOfAge(state, context, evaluator);
  if (!search) return std::nullopt;
  std::size_t best = 0;
  for (std::size_t index = 1; index < search->legal.size(); ++index) {
    if (search->totals[index] > search->totals[best] + 1e-12) best = index;
  }
  return search->legal[best];
}

void ApplyStrategistEndOfAge(OneStepSelection& selection, const State& state,
                             const SearchContext& context,
                             const StrategistEvaluator& evaluator) {
  const std::optional<Action> action =
      StrategistEndOfAgeAction(state, context, evaluator);
  if (!action) return;
  for (std::size_t i = 0; i < selection.legal.size(); ++i) {
    if (selection.legal[i] != *action || i == selection.best_index) continue;
    // The one-step tactical tiers (immediate win, terminal loss, allowing a
    // forced win) stay in force: override only within the best rank.
    if (selection.evaluations[i].evaluation.rank !=
        selection.evaluations[selection.best_index].evaluation.rank) {
      return;
    }
    selection.best_index = i;
    return;
  }
}

// The one-step choice, which the end-of-age search may override.
OneStepSelection SelectStrategistDecision(
    const State& state, const StrategistEvaluator& evaluator) {
  const SearchContext context = StrategistContext(evaluator);
  OneStepSelection selection =
      SelectOneStepDecision(state, context, "StrategistBot");
  ApplyStrategistEndOfAge(selection, state, context, evaluator);
  return selection;
}

}  // namespace

Action GreedyBot::Step(const State& state) {
  return SelectGreedyDecision(state, DuelHeuristic{}, 0).action;
}

std::pair<Action, std::string> GreedyBot::StepVerbose(const State& state) {
  return DescribeGreedyDecision(
      SelectGreedyDecision(state, DuelHeuristic{}, 0), GreedyPolicyHash());
}

TunedGreedyBot::TunedGreedyBot(std::string_view token)
    : heuristic_(ParseMultipliers(token)),
      policy_id_(protocol::StableBytesHash(
          std::string(GreedyPolicyHash()) + "\n" + std::string(token))),
      policy_hash_(HexId(policy_id_)) {}

Action TunedGreedyBot::Step(const State& state) {
  return SelectGreedyDecision(state, heuristic_, policy_id_).action;
}

std::pair<Action, std::string> TunedGreedyBot::StepVerbose(const State& state) {
  return DescribeGreedyDecision(
      SelectGreedyDecision(state, heuristic_, policy_id_), policy_hash_);
}

Action OneStepBot::Step(const State& state) {
  const OneStepSelection selection =
      SelectOneStepDecision(state, SearchContext{}, "OneStepBot");
  return selection.legal[selection.best_index];
}

std::pair<Action, std::string> OneStepBot::StepVerbose(
    const State& state) {
  return DescribeOneStepDecision(
      SelectOneStepDecision(state, SearchContext{}, "OneStepBot"),
      OneStepPolicyHash(), kOneStepResponsePolicy, false);
}

std::pair<Action, std::string> OneStepBot::StepAllActionsVerbose(
    const State& state) {
  return DescribeOneStepDecision(
      SelectOneStepDecision(state, SearchContext{}, "OneStepBot"),
      OneStepPolicyHash(), kOneStepResponsePolicy, true);
}

std::uint64_t StrategistPolicyId() {
  static const std::uint64_t id =
      protocol::StableBytesHash(StrategistCanonicalBytes());
  return id;
}

std::string_view StrategistPolicyHash() {
  static const std::string hash = HexId(StrategistPolicyId());
  return hash;
}

Action StrategistBot::Step(const State& state) {
  const OneStepSelection selection =
      SelectStrategistDecision(state, evaluator_);
  return selection.legal[selection.best_index];
}

std::pair<Action, std::string> StrategistBot::StepVerbose(
    const State& state) {
  return DescribeOneStepDecision(SelectStrategistDecision(state, evaluator_),
                                 StrategistPolicyHash(),
                                 kStrategistResponsePolicy, false);
}

std::pair<Action, std::string> StrategistBot::StepAllActionsVerbose(
    const State& state) {
  return DescribeOneStepDecision(SelectStrategistDecision(state, evaluator_),
                                 StrategistPolicyHash(),
                                 kStrategistResponsePolicy, true);
}

std::size_t StrategistEndOfAgeSearchesForTesting() {
  return end_of_age_searches;
}

void StrategistEndOfAgeNodeCapForTesting(std::uint64_t nodes) {
  end_of_age_node_cap = nodes == 0 ? kEndOfAgeNodeCap : nodes;
}

std::optional<std::vector<std::pair<Action, double>>>
StrategistEndOfAgeTotalsForTesting(const State& state) {
  const StrategistEvaluator evaluator;
  const std::optional<EndOfAgeTotals> search =
      SearchToEndOfAge(state, StrategistContext(evaluator), evaluator);
  if (!search) return std::nullopt;
  std::vector<std::pair<Action, double>> totals;
  for (std::size_t index = 0; index < search->legal.size(); ++index) {
    totals.emplace_back(search->legal[index], search->totals[index]);
  }
  return totals;
}

}
