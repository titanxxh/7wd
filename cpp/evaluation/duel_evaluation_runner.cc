#include <ATen/Parallel.h>
#include <torch/script.h>

#include <sys/resource.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "cpp/evaluation/protocol.h"
#include "cpp/game/seven_wonders_duel.h"
#include "open_spiel/spiel.h"

namespace {

namespace game = open_spiel::seven_wonders_duel;
namespace protocol = ::duel::evaluation;
using Json = nlohmann::json;

struct PolicyTiming {
  std::vector<std::int64_t> information_state_ns;
  std::vector<std::int64_t> inference_ns;
  std::vector<std::int64_t> decision_ns;
};

class Policy {
 public:
  static Policy Uniform(std::uint64_t policy_id) {
    return Policy(policy_id, std::nullopt);
  }

  static Policy Scripted(std::uint64_t policy_id, const std::string& path) {
    return Policy(policy_id, path);
  }

  std::uint64_t id() const { return policy_id_; }

  open_spiel::Action Choose(const open_spiel::State& state, int seat,
                            std::uint64_t root_seed,
                            std::uint64_t decision_index,
                            PolicyTiming& timing) {
    const auto decision_started = std::chrono::steady_clock::now();
    std::vector<open_spiel::Action> legal_actions = state.LegalActions();
    std::sort(legal_actions.begin(), legal_actions.end());
    if (legal_actions.empty()) {
      throw std::runtime_error("policy decision has no legal actions");
    }

    std::vector<double> probabilities;
    if (!module_) {
      probabilities.assign(legal_actions.size(),
                           1.0 / static_cast<double>(legal_actions.size()));
      timing.information_state_ns.push_back(0);
      timing.inference_ns.push_back(0);
    } else {
      const auto information_started = std::chrono::steady_clock::now();
      std::vector<float> information = state.InformationStateTensor(seat);
      const auto information_finished = std::chrono::steady_clock::now();
      if (information.size() != game::kInformationStateTensorSize) {
        throw std::runtime_error("information state tensor size mismatch");
      }
      torch::Tensor information_tensor =
          torch::from_blob(information.data(),
                           {1, game::kInformationStateTensorSize},
                           torch::TensorOptions().dtype(torch::kFloat32))
              .clone();
      torch::Tensor legal_mask =
          torch::zeros({1, game::kNumDistinctActions},
                       torch::TensorOptions().dtype(torch::kBool));
      for (open_spiel::Action action : legal_actions) {
        legal_mask.index_put_({0, action}, true);
      }
      const auto inference_started = std::chrono::steady_clock::now();
      torch::NoGradGuard no_grad;
      auto output = module_->forward({information_tensor, legal_mask}).toTuple();
      torch::Tensor all_probabilities =
          output->elements()[0].toTensor().to(torch::kCPU).to(torch::kFloat64);
      torch::Tensor values =
          output->elements()[1].toTensor().to(torch::kCPU).to(torch::kFloat64);
      const auto inference_finished = std::chrono::steady_clock::now();
      if (all_probabilities.sizes() !=
              torch::IntArrayRef({1, game::kNumDistinctActions}) ||
          values.sizes() != torch::IntArrayRef({1})) {
        throw std::runtime_error("TorchScript policy output shape mismatch");
      }
      if (!torch::isfinite(all_probabilities).all().item<bool>() ||
          !torch::isfinite(values).all().item<bool>()) {
        throw std::runtime_error("TorchScript policy output is not finite");
      }
      std::vector<bool> legal(game::kNumDistinctActions, false);
      for (open_spiel::Action action : legal_actions) legal[action] = true;
      probabilities.reserve(legal_actions.size());
      for (int action = 0; action < game::kNumDistinctActions; ++action) {
        const double probability = all_probabilities[0][action].item<double>();
        if (!legal[action] && probability != 0.0) {
          throw std::runtime_error("TorchScript policy has illegal probability");
        }
        if (legal[action]) probabilities.push_back(probability);
      }
      timing.information_state_ns.push_back(
          std::chrono::duration_cast<std::chrono::nanoseconds>(
              information_finished - information_started)
              .count());
      timing.inference_ns.push_back(
          std::chrono::duration_cast<std::chrono::nanoseconds>(
              inference_finished - inference_started)
              .count());
    }

    const double unit = protocol::UnitInterval(
        protocol::PolicyWord(root_seed, seat, policy_id_, decision_index));
    const std::size_t index = protocol::SampleIndex(probabilities, unit);
    timing.decision_ns.push_back(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - decision_started)
            .count());
    return legal_actions[index];
  }

 private:
  Policy(std::uint64_t policy_id, const std::optional<std::string>& path)
      : policy_id_(policy_id) {
    if (path) {
      module_.emplace(torch::jit::load(*path, torch::kCPU));
      module_->eval();
    }
  }

  std::uint64_t policy_id_;
  std::optional<torch::jit::Module> module_;
};

std::map<std::string, std::string> ParseArguments(int argc, char** argv) {
  if (argc < 2 || argc % 2 == 0) {
    throw std::invalid_argument("arguments must use --name value pairs");
  }
  std::map<std::string, std::string> arguments;
  for (int index = 1; index < argc; index += 2) {
    std::string name = argv[index];
    if (!name.starts_with("--")) {
      throw std::invalid_argument("argument names must start with --");
    }
    arguments.emplace(name.substr(2), argv[index + 1]);
  }
  return arguments;
}

const std::string& Required(const std::map<std::string, std::string>& arguments,
                            const std::string& name) {
  auto found = arguments.find(name);
  if (found == arguments.end()) {
    throw std::invalid_argument("missing --" + name);
  }
  return found->second;
}

std::string TerminalReasonName(game::TerminalReason reason) {
  switch (reason) {
    case game::TerminalReason::kMilitary:
      return "military";
    case game::TerminalReason::kScientific:
      return "science";
    case game::TerminalReason::kPolitical:
      return "political";
    case game::TerminalReason::kCivilian:
      return "civilian";
    case game::TerminalReason::kDraw:
      return "draw";
    default:
      throw std::runtime_error("game ended without a terminal reason");
  }
}

Json PlayGame(const std::shared_ptr<const open_spiel::Game>& game,
              std::uint64_t root_seed, int candidate_seat, Policy& candidate,
              Policy& opponent) {
  const auto game_started = std::chrono::steady_clock::now();
  std::unique_ptr<open_spiel::State> state = game->NewInitialState();
  std::array<std::uint64_t, 2> decision_indices{{0, 0}};
  PolicyTiming candidate_timing;
  PolicyTiming opponent_timing;
  Json transcript = Json::array();
  int chance_count = 0;
  int player_decision_count = 0;

  while (!state->IsTerminal()) {
    if (transcript.size() >= static_cast<std::size_t>(game->MaxHistoryLength())) {
      throw std::runtime_error("game exceeded MaxHistoryLength");
    }
    open_spiel::Action action;
    const int player = state->CurrentPlayer();
    if (state->IsChanceNode()) {
      const auto& duel_state = dynamic_cast<const game::DuelState&>(*state);
      const auto descriptor = duel_state.CurrentChanceDescriptor();
      if (!descriptor) {
        throw std::runtime_error("chance node has no semantic descriptor");
      }
      std::vector<std::pair<open_spiel::Action, double>> outcomes =
          state->ChanceOutcomes();
      std::sort(outcomes.begin(), outcomes.end());
      if (outcomes.size() != descriptor->sorted_material_ids.size()) {
        throw std::runtime_error("chance descriptor candidate count mismatch");
      }
      std::vector<double> probabilities;
      probabilities.reserve(outcomes.size());
      for (const auto& [outcome, probability] : outcomes) {
        probabilities.push_back(probability);
      }
      const double unit = protocol::UnitInterval(protocol::ChanceWord(
          root_seed, static_cast<std::uint32_t>(descriptor->scope),
          descriptor->invocation_index, descriptor->sorted_material_ids));
      action = outcomes[protocol::SampleIndex(probabilities, unit)].first;
      ++chance_count;
    } else {
      if (player < 0 || player > 1) {
        throw std::runtime_error("unexpected current player");
      }
      Policy& policy = player == candidate_seat ? candidate : opponent;
      PolicyTiming& timing = player == candidate_seat ? candidate_timing
                                                       : opponent_timing;
      action = policy.Choose(*state, player, root_seed,
                             decision_indices[player]++, timing);
      ++player_decision_count;
      if (player_decision_count > game->MaxGameLength()) {
        throw std::runtime_error("game exceeded MaxGameLength");
      }
    }
    transcript.push_back(Json::array({player, action}));
    state->ApplyAction(action);
  }

  const auto& duel_state = dynamic_cast<const game::DuelState&>(*state);
  const game::TerminalResult terminal = duel_state.Terminal();
  const std::vector<double> returns = state->Returns();
  const double candidate_score =
      terminal.reason == game::TerminalReason::kDraw
          ? 0.5
          : (terminal.winner == candidate_seat ? 1.0 : 0.0);
  return {
      {"root_seed", root_seed},
      {"candidate_seat", candidate_seat},
      {"candidate_score", candidate_score},
      {"returns", returns},
      {"terminal_reason", TerminalReasonName(terminal.reason)},
      {"winner", terminal.winner},
      {"chance_count", chance_count},
      {"player_decision_count", player_decision_count},
      {"candidate_decision_count", candidate_timing.decision_ns.size()},
      {"transcript", std::move(transcript)},
      {"information_state_ns", candidate_timing.information_state_ns},
      {"inference_ns", candidate_timing.inference_ns},
      {"decision_ns", candidate_timing.decision_ns},
      {"game_ns",
       std::chrono::duration_cast<std::chrono::nanoseconds>(
           std::chrono::steady_clock::now() - game_started)
           .count()},
  };
}

}

int main(int argc, char** argv) {
  try {
    at::set_num_threads(1);
    const auto arguments = ParseArguments(argc, argv);
    const std::uint64_t root_start =
        std::stoull(Required(arguments, "root-start"));
    const std::uint64_t root_count =
        std::stoull(Required(arguments, "root-count"));
    if (root_start < 30000 || root_start + root_count > 30256 ||
        root_count == 0) {
      throw std::invalid_argument("runner accepts Validation roots only");
    }
    const std::uint64_t candidate_id =
        std::stoull(Required(arguments, "candidate-id"), nullptr, 0);
    const std::uint64_t opponent_id =
        std::stoull(Required(arguments, "opponent-id"), nullptr, 0);
    Policy candidate = Policy::Scripted(
        candidate_id, Required(arguments, "candidate"));
    const std::string opponent_path = Required(arguments, "opponent");
    Policy opponent =
        opponent_path == "uniform"
            ? Policy::Uniform(opponent_id)
            : Policy::Scripted(opponent_id, opponent_path);
    auto game = open_spiel::LoadGame("seven_wonders_duel");
    Json games = Json::array();
    for (std::uint64_t root_seed = root_start;
         root_seed < root_start + root_count; ++root_seed) {
      games.push_back(
          PlayGame(game, root_seed, 0, candidate, opponent));
      games.push_back(
          PlayGame(game, root_seed, 1, candidate, opponent));
    }
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) != 0) {
      throw std::runtime_error("cannot read peak RSS");
    }
    Json output = {
        {"protocol_version", 1},
        {"chance_split_id", protocol::kChanceSplitId},
        {"policy_split_id", protocol::kPolicySplitId},
        {"chance_scope_registry_sha256",
         game::kChanceScopeRegistrySha256},
        {"candidate_id", candidate.id()},
        {"opponent_id", opponent.id()},
        {"root_start", root_start},
        {"root_count", root_count},
        {"peak_rss_kb", usage.ru_maxrss},
        {"games", std::move(games)},
    };
    std::cout << output.dump() << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
