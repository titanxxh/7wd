#include "cpp/bots/duel_bots.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cmath>
#include <exception>
#include <future>
#include <iomanip>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <thread>
#include <unordered_map>
#include <vector>

#include <nlohmann/json.hpp>

#include "cpp/bots/duel_belief.h"
#include "cpp/bots/duel_heuristic.h"
#include "cpp/evaluation/protocol.h"
#include "cpp/generated/action_registry.h"
#include "cpp/generated/material_data.h"

namespace open_spiel::seven_wonders_duel {
namespace {

namespace protocol = ::duel::evaluation;
using Json = nlohmann::json;

template <typename Value>
class SharedSearchCache {
 public:
  SharedSearchCache() {
    values_.reserve(kCapacity);
  }

  template <typename Compute>
  Value Get(const std::tuple<std::uint64_t, std::uint64_t,
                             std::uint64_t>& key,
            Compute&& compute) {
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
    std::size_t operator()(
        const std::tuple<std::uint64_t, std::uint64_t,
                         std::uint64_t>& key) const {
      const auto [policy, knowledge, depth] = key;
      return protocol::SplitMix64(
          policy ^ protocol::SplitMix64(
                       knowledge ^ protocol::SplitMix64(depth)));
    }
  };

  static constexpr std::size_t kCapacity = 1048576;
  std::mutex mutex_;
  std::unordered_map<
      std::tuple<std::uint64_t, std::uint64_t, std::uint64_t>,
      std::shared_future<Value>, KeyHash>
      values_;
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

std::uint64_t GreedyContinuationPolicyId() {
  static const std::uint64_t id =
      protocol::StableBytesHash(
          "greedy-continuation:v2\nbelief-worlds=1\n"
          "forced-prefix=complete-v1");
  return id;
}

struct SearchContext {
  DuelBeliefSampler sampler;
  DuelHeuristic heuristic;
  bool parallel_action_evaluation = true;
  std::size_t belief_world_limit = kBeliefWorldLimit;
  bool evaluate_opponent_threats = true;
  std::uint64_t threat_suppression_depth = 0;
  std::map<std::tuple<std::uint64_t, std::uint64_t, std::uint64_t>,
           Action>
      greedy_actions;
  std::map<std::tuple<std::uint64_t, std::uint64_t, std::uint64_t>,
           bool>
      immediate_wins;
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
  std::vector<std::exception_ptr> errors(task_count);
  std::atomic<std::size_t> next{0};
  const std::size_t worker_count = std::min<std::size_t>(
      task_count, std::max(1u, std::thread::hardware_concurrency()));
  std::vector<std::thread> workers;
  workers.reserve(worker_count);
  for (std::size_t worker = 0; worker < worker_count; ++worker) {
    workers.emplace_back([&] {
      while (true) {
        const std::size_t index = next.fetch_add(1);
        if (index >= task_count) return;
        try {
          function(index);
        } catch (...) {
          errors[index] = std::current_exception();
        }
      }
    });
  }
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
  if (state.IsTerminal() || state.IsChanceNode()) return false;
  const std::vector<Action> legal = state.LegalActions();
  if (legal.empty()) return false;
  const generated::CanonicalAction* action =
      generated::DecodeAction(legal.front());
  return action &&
         action->kind == generated::ActionKind::kSelectStartPlayer;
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

void ResolveControlPeriod(DuelState& state, Player player,
                          Action root_action, std::uint64_t world_id,
                          std::uint64_t knowledge_hash,
                          std::uint64_t remaining_depth,
                          SearchContext& context) {
  ScopedThreatSuppression suppression(context);
  for (std::uint64_t depth = 0; depth < remaining_depth; ++depth) {
    if (state.IsTerminal()) return;
    Action action;
    if (state.IsChanceNode()) {
      action = PlanningChanceAction(
          state, knowledge_hash, root_action, world_id, depth);
    } else {
      if (state.CurrentPlayer() != player ||
          IsStartPlayerDecision(state)) {
        return;
      }
      const std::vector<Action> legal = state.LegalActions();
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
  for (const WeightedWorld& weighted : worlds) {
    std::unique_ptr<State> cloned = weighted.state->Clone();
    auto* world = dynamic_cast<DuelState*>(cloned.get());
    if (!world) {
      throw std::runtime_error("belief world is not a duel state");
    }
    world->ApplyAction(action);
    const TerminalResult direct_terminal = world->Terminal();
    result.direct =
        result.direct && world->IsTerminal() &&
        direct_terminal.reason != TerminalReason::kDraw &&
        direct_terminal.winner == player;
    ResolveControlPeriod(*world, player, action, weighted.id,
                         knowledge_hash, remaining_depth, context);
    const TerminalResult terminal = world->Terminal();
    const bool wins =
        world->IsTerminal() &&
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
  if (!context.heuristic.HasImmediateWinPotential(state, player)) {
    return false;
  }
  const std::uint64_t knowledge_hash = KnowledgeHash(state, player);
  const auto key = std::make_tuple(
      GreedyPolicyId(), knowledge_hash, remaining_depth);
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
  for (const WeightedWorld& weighted : worlds) {
    std::unique_ptr<State> cloned = weighted.state->Clone();
    auto* world = dynamic_cast<DuelState*>(cloned.get());
    if (!world) {
      throw std::runtime_error("belief world is not a duel state");
    }
    const std::vector<Action> legal = world->LegalActions();
    if (!std::binary_search(legal.begin(), legal.end(), action)) {
      throw std::runtime_error(
          "belief world changed the root legal actions");
    }
    world->ApplyAction(action);
    ResolveControlPeriod(*world, player, action, weighted.id,
                         knowledge_hash, remaining_depth, context);
    const TerminalResult terminal = world->Terminal();
    const bool wins =
        world->IsTerminal() &&
        terminal.reason != TerminalReason::kDraw &&
        terminal.winner == player;
    const bool loses =
        world->IsTerminal() &&
        terminal.reason != TerminalReason::kDraw &&
        terminal.winner == 1 - player;
    all_win = all_win && wins;
    all_loss = all_loss && loses;
    if (evaluate_threats) {
      all_opponent_win =
          all_opponent_win && !world->IsTerminal() &&
          world->CurrentPlayer() == 1 - player &&
          HasGuaranteedImmediateWin(*world, remaining_depth, context);
    }
    AddWeighted(result.evaluation.breakdown,
                context.heuristic.EvaluateState(*world, player),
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
  std::unique_ptr<State> cloned = weighted.state->Clone();
  auto* world = dynamic_cast<DuelState*>(cloned.get());
  if (!world) {
    throw std::runtime_error("belief world is not a duel state");
  }
  world->ApplyAction(action);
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
  result.breakdown = context.heuristic.EvaluateState(*world, player);
  result.state.reset(dynamic_cast<DuelState*>(cloned.release()));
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
    Player player,
    std::span<const WeightedWorld> root_worlds,
    std::vector<std::optional<OneStepWorldEvaluation>>& evaluations) {
  const Player opponent = 1 - player;
  std::map<std::pair<std::size_t, std::uint64_t>,
           std::vector<std::size_t>>
      grouped_indices;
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
    grouped_indices[{action_index, KnowledgeHash(state, opponent)}]
        .push_back(index);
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
        context.heuristic.EvaluateState(*evaluation.state, player),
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

void ResolveForcedPrefix(DuelState& state, Player player,
                         Action root_action,
                         std::uint64_t world_id,
                         std::uint64_t knowledge_hash,
                         std::uint64_t remaining_depth) {
  for (std::uint64_t depth = 0; depth < remaining_depth; ++depth) {
    if (state.IsTerminal()) return;
    if (state.IsChanceNode()) {
      state.ApplyAction(PlanningChanceAction(
          state, knowledge_hash, root_action, world_id, depth));
      continue;
    }
    if (state.CurrentPlayer() != player ||
        IsStartPlayerDecision(state)) {
      return;
    }
    const std::vector<Action> legal = state.LegalActions();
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
  std::vector<Action> legal = state.LegalActions();
  if (legal.empty()) {
    throw std::runtime_error(
        "Greedy continuation has no legal action");
  }
  std::sort(legal.begin(), legal.end());
  const std::uint64_t knowledge_hash = KnowledgeHash(state, player);
  const auto key = std::make_tuple(
      GreedyContinuationPolicyId(), knowledge_hash,
      remaining_depth);
  const auto cached = context.greedy_actions.find(key);
  if (cached != context.greedy_actions.end()) {
    return cached->second;
  }
  const Action action = GreedyActionCache().Get(key, [&] {
    const std::vector<WeightedWorld> worlds =
        context.sampler.Sample(state, player, 1);
    std::vector<ActionEvaluation> candidates(legal.size());
    for (std::size_t action_index = 0;
         action_index < legal.size(); ++action_index) {
      bool all_win = true;
      bool all_loss = true;
      for (const WeightedWorld& weighted : worlds) {
        std::unique_ptr<State> cloned = weighted.state->Clone();
        auto* world = dynamic_cast<DuelState*>(cloned.get());
        if (!world) {
          throw std::runtime_error(
              "continuation belief world is not a duel state");
        }
        world->ApplyAction(legal[action_index]);
        ResolveForcedPrefix(
            *world, player, legal[action_index], weighted.id,
            knowledge_hash, remaining_depth - 1);
        const TerminalResult terminal = world->Terminal();
        const bool wins =
            world->IsTerminal() &&
            terminal.reason != TerminalReason::kDraw &&
            terminal.winner == player;
        const bool loses =
            world->IsTerminal() &&
            terminal.reason != TerminalReason::kDraw &&
            terminal.winner == 1 - player;
        all_win = all_win && wins;
        all_loss = all_loss && loses;
        AddWeighted(
            candidates[action_index].breakdown,
            context.heuristic.EvaluateState(*world, player),
            weighted.weight);
      }
      if (all_win) {
        candidates[action_index].rank =
            TacticalRank::kImmediateWin;
      } else if (all_loss) {
        candidates[action_index].rank =
            TacticalRank::kTerminalLoss;
      }
    }
    std::size_t best = 0;
    for (std::size_t index = 1; index < legal.size(); ++index) {
      if (Better(candidates[index], legal[index],
                 candidates[best], legal[best])) {
        best = index;
      }
    }
    return legal[best];
  });
  context.greedy_actions.emplace(key, action);
  return action;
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
  const auto key = std::make_tuple(
      policy_id, KnowledgeHash(state, state.CurrentPlayer()),
      remaining_depth);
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
             "belief=conditioned-determinization-v2\n"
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
    {"ismcts:l0", 64, 8, 256},
    {"ismcts:l1", 128, 12, 1024},
    {"ismcts:l2", 256, 16, 4096},
    {"ismcts:l3", 512, 24, 16384},
}};

constexpr std::array<std::string_view, 4> kIsmctsPolicyHashes{{
    "3003b9906cec0a9e93641a11d833ac70e050045a75ff00128d16d1550732495f",
    "dd9c704411142d0c5d4f70ca4a38a929c900028597a31cc31e9b7f0f5e68a630",
    "dd529f6450ec755a75a6a979b46f757e05c449bd26e9e545c8ae0f54110b40ba",
    "ec432ef8444cb0e07a79253c07d91fb4ab08d649b471860f0bb2f2cee79c83d0",
}};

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

}

const IsmctsConfig& GetIsmctsConfig(IsmctsProfile profile) {
  return kIsmctsConfigs[IsmctsProfileIndex(profile)];
}

std::string IsmctsPolicyCanonicalBytes(IsmctsProfile profile) {
  const IsmctsConfig& config = GetIsmctsConfig(profile);
  return std::string("ismcts:v1\nprofile=") + std::string(config.token) +
         "\nbelief=observation-closed-v1\nbelief-worlds=16\n"
         "world-id=full-synthetic-state-v3\n"
         "knowledge=canonical-information-state-v1\n"
         "root-proof=bounded-information-frontier-v1\n"
         "proof-control-period=until-opponent-control-v1\n"
         "proof-transitions-per-root-action=" +
         std::to_string(config.proof_transitions_per_root_action) +
         "\nsimulations=" + std::to_string(config.simulations) +
         "\nmaximum-choice-depth=" +
         std::to_string(config.maximum_choice_depth) +
         "\nuct=sqrt(2)\nbranching-node=multi-action-choice-v1\n"
         "single-action-prefix=forced-transition-no-depth-v1\n"
         "chance-ordinal=per-simulation-v1\n"
         "transition-guard=max-game-length-v1\n"
         "node-key=player-information-state-v1\n"
         "expansion=lowest-unvisited-action-id-v1\n"
         "root-tie-break=visits-mean-smallest-action-id-v1\n"
         "leaf=player-zero-tanh-difference-v1\nleaf_scale=8192\n"
         "simulation-stream=splitmix64-ismcts-belief-v1\n"
         "chance-stream=splitmix64-ismcts-chance-v1\nstate=" +
         std::string(kStateSchemaSha256) + "\naction=" +
         std::string(kGameActionRegistrySha256) + "\nmaterial=" +
         std::string(generated::kMaterialSha256) + "\nwonder=" +
         std::string(generated::kWonderContractSha256);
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

Action GreedyBot::Step(const State& state) {
  return StepVerbose(state).first;
}

std::pair<Action, std::string> GreedyBot::StepVerbose(
    const State& state) {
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
  GreedySelection best =
      ChooseGreedy(*duel_state, kMaxGameLength, context);
  const Json detail{
      {"action", best.action},
      {"belief_hash", BeliefHash(best.worlds)},
      {"breakdown", BreakdownJson(best.evaluation.breakdown)},
      {"knowledge_hash", best.knowledge_hash},
      {"policy_hash", GreedyPolicyHash()},
      {"tactical_rank", TacticalRankName(best.evaluation.rank)},
  };
  return {best.action, detail.dump()};
}

Action OneStepBot::Step(const State& state) {
  return StepVerbose(state).first;
}

std::pair<Action, std::string> OneStepBot::StepVerbose(
    const State& state) {
  const auto* duel_state = dynamic_cast<const DuelState*>(&state);
  if (!duel_state || state.IsTerminal() || state.IsChanceNode()) {
    throw std::invalid_argument(
        "OneStepBot requires a duel player decision node");
  }
  const Player player = state.CurrentPlayer();
  std::vector<Action> legal = state.LegalActions();
  if (legal.empty()) {
    throw std::runtime_error("OneStepBot has no legal action");
  }
  std::sort(legal.begin(), legal.end());
  SearchContext context;
  const std::vector<WeightedWorld> worlds =
      context.sampler.Sample(
          *duel_state, player,
          duel_state->Age() == 0 ? 1 : kBeliefWorldLimit);
  const std::uint64_t knowledge_hash =
      KnowledgeHash(*duel_state, player);
  std::vector<std::optional<OneStepWorldEvaluation>> world_evaluations(
      legal.size() * worlds.size());
  RunParallelTasks(
      legal.size() * worlds.size(), [&](std::size_t index) {
      const std::size_t action_index = index / worlds.size();
      const std::size_t world_index = index % worlds.size();
      SearchContext local_context;
      local_context.parallel_action_evaluation = false;
      world_evaluations[index] =
          ResolveOneStepRootWorld(
              player, legal[action_index], worlds[world_index],
              knowledge_hash, local_context);
  });
  ResolveOneStepResponses(player, worlds, world_evaluations);
  std::vector<OneStepEvaluation> evaluations(legal.size());
  for (std::size_t index = 0; index < legal.size(); ++index) {
    evaluations[index] = AggregateOneStepAction(
        index, worlds, world_evaluations, true);
  }
  std::size_t best_index = 0;
  for (std::size_t index = 1; index < legal.size(); ++index) {
    if (Better(evaluations[index].evaluation, legal[index],
               evaluations[best_index].evaluation,
               legal[best_index])) {
      best_index = index;
    }
  }
  const Action best_action = legal[best_index];
  OneStepEvaluation best = std::move(evaluations[best_index]);
  Json detail{
      {"action", best_action},
      {"belief_hash", BeliefHash(worlds)},
      {"breakdown", BreakdownJson(best.evaluation.breakdown)},
      {"knowledge_hash", knowledge_hash},
      {"policy_hash", OneStepPolicyHash()},
      {"response_belief_worlds", 1},
      {"response_policy", "canonical_world_greedy_rollout_v1"},
      {"response_second_order_threats", false},
      {"tactical_rank", TacticalRankName(best.evaluation.rank)},
  };
  detail["opponent_response"] =
      best.opponent_response
          ? Json(*best.opponent_response)
          : Json(nullptr);
  return {best_action, detail.dump()};
}

}
