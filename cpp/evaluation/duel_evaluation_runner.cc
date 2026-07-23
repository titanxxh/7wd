#include <ATen/Parallel.h>
#include <torch/script.h>

#include <sys/resource.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <initializer_list>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "cpp/bots/duel_bots.h"
#include "cpp/evaluation/protocol.h"
#include "cpp/game/seven_wonders_duel.h"
#include "open_spiel/spiel.h"

namespace {

namespace game = open_spiel::seven_wonders_duel;
namespace protocol = ::duel::evaluation;
using Json = nlohmann::json;

struct PolicyTiming {
  std::optional<std::vector<std::int64_t>> information_state_ns;
  std::optional<std::vector<std::int64_t>> inference_ns;
  std::vector<std::int64_t> decision_ns;
};

std::string HexId(std::uint64_t value) {
  std::ostringstream stream;
  stream << std::hex << std::setfill('0') << std::setw(16) << value;
  return stream.str();
}

class Policy {
 public:
  static Policy Uniform() {
    return Policy(protocol::kUniformPolicyId, "uniform", Kind::kUniform,
                  std::nullopt, std::nullopt, std::nullopt);
  }

  static Policy Greedy() {
    return Policy(game::GreedyPolicyId(), "greedy:v1", Kind::kGreedy,
                  std::nullopt, std::nullopt, std::nullopt);
  }

  static Policy OneStep() {
    return Policy(game::OneStepPolicyId(), "one_step:v1", Kind::kOneStep,
                  std::nullopt, std::nullopt, std::nullopt);
  }

  static Policy Ismcts(game::IsmctsProfile profile) {
    Policy policy(game::IsmctsPolicyId(profile),
                  std::string(game::GetIsmctsConfig(profile).token),
                  Kind::kIsmcts, std::nullopt,
                  std::string(game::IsmctsPolicyContractSha256(profile)),
                  game::IsmctsPolicyCanonicalBytes(profile));
    policy.bot_ = std::make_unique<game::IsmctsBot>(profile);
    return policy;
  }

  static Policy FinalIsmcts() {
    constexpr game::IsmctsProfile profile = game::IsmctsProfile::kL1;
    Policy policy(game::IsmctsPolicyId(profile), "ismcts:v19",
                  Kind::kFinalIsmcts, std::nullopt,
                  std::string(game::IsmctsPolicyContractSha256(profile)),
                  game::IsmctsPolicyCanonicalBytes(profile));
    policy.bot_ = std::make_unique<game::IsmctsBot>(profile);
    return policy;
  }

  static Policy Scripted(std::uint64_t policy_id,
                         const std::string& path) {
    return Policy(policy_id, path, Kind::kScripted, path, std::nullopt,
                  std::nullopt);
  }

  std::uint64_t id() const { return policy_id_; }
  const std::string& token() const { return token_; }
  const std::string& hash() const { return policy_hash_; }
  const std::optional<std::string>& contract_hash() const {
    return policy_contract_sha256_;
  }
  const std::optional<std::string>& canonical_bytes() const {
    return policy_canonical_bytes_;
  }

  protocol::PolicyKind protocol_kind() const {
    switch (kind_) {
    case Kind::kUniform:
      return protocol::PolicyKind::kBuiltinStochastic;
    case Kind::kGreedy:
    case Kind::kOneStep:
    case Kind::kIsmcts:
    case Kind::kFinalIsmcts:
      return protocol::PolicyKind::kBuiltinDeterministic;
    case Kind::kScripted:
      return protocol::PolicyKind::kTorchscriptStochastic;
    }
    throw std::logic_error("unknown policy kind");
  }

  std::string_view kind() const {
    return protocol::PolicyRuntimeContract(protocol_kind()).name;
  }

  bool is_calibration() const { return kind_ == Kind::kIsmcts; }
  bool is_final() const { return kind_ == Kind::kFinalIsmcts; }

  PolicyTiming NewTiming() const {
    PolicyTiming timing;
    if (protocol::PolicyRuntimeContract(protocol_kind())
            .information_inference_timing) {
      timing.information_state_ns.emplace();
      timing.inference_ns.emplace();
    }
    return timing;
  }

  std::optional<std::uint64_t> NewTrace() const {
    if (protocol::PolicyRuntimeContract(protocol_kind()).verbose_trace)
      return protocol::StableTraceStart();
    return std::nullopt;
  }

  open_spiel::Action Choose(const open_spiel::State& state, int seat,
                            std::uint64_t root_seed,
                            std::uint64_t decision_index, PolicyTiming& timing,
                            std::optional<std::uint64_t>& trace) {
    const auto decision_started = std::chrono::steady_clock::now();
    std::vector<open_spiel::Action> legal_actions = state.LegalActions();
    std::sort(legal_actions.begin(), legal_actions.end());
    if (legal_actions.empty()) {
      throw std::runtime_error("policy decision has no legal actions");
    }

    const protocol::PolicyRuntime runtime =
        protocol::PolicyRuntimeContract(protocol_kind());
    if (runtime.verbose_trace) {
      if (!bot_ || !trace || timing.information_state_ns ||
          timing.inference_ns) {
        throw std::logic_error("deterministic policy state is invalid");
      }
      const auto [action, verbose] = bot_->StepVerbose(state);
      Json verbose_value;
      try {
        verbose_value = Json::parse(verbose);
      } catch (const Json::exception &) {
        throw std::runtime_error("bot verbose output is invalid JSON");
      }
      if (!verbose_value.is_object() || !verbose_value.contains("action") ||
          !verbose_value.at("action").is_number_integer() ||
          verbose_value.at("action").get<open_spiel::Action>() != action) {
        throw std::runtime_error("bot verbose action is invalid");
      }
      *trace = protocol::StableTraceAppend(
          *trace, protocol::CanonicalTraceRecord(
                      decision_index, std::move(verbose_value)));
      if (!std::binary_search(legal_actions.begin(), legal_actions.end(),
                              action)) {
        throw std::runtime_error("bot returned an illegal action");
      }
      const std::int64_t elapsed_ns =
          std::chrono::duration_cast<std::chrono::nanoseconds>(
              std::chrono::steady_clock::now() - decision_started)
              .count();
      timing.decision_ns.push_back(elapsed_ns);
      return action;
    }

    if (!runtime.probability_sampling || trace) {
      throw std::logic_error("stochastic policy state is invalid");
    }

    std::vector<double> probabilities;
    if (!module_) {
      probabilities.assign(legal_actions.size(),
                           1.0 / static_cast<double>(legal_actions.size()));
    } else {
      if (!timing.information_state_ns || !timing.inference_ns) {
        throw std::logic_error("TorchScript timing state is invalid");
      }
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
      timing.information_state_ns->push_back(
          std::chrono::duration_cast<std::chrono::nanoseconds>(
              information_finished - information_started)
              .count());
      timing.inference_ns->push_back(
          std::chrono::duration_cast<std::chrono::nanoseconds>(
              inference_finished - inference_started)
              .count());
    }

    const double unit = protocol::UnitInterval(
        protocol::PolicyWord(root_seed, seat, policy_id_, decision_index));
    const std::size_t index = protocol::SampleIndex(probabilities, unit);
    const open_spiel::Action action = legal_actions[index];
    if (!std::binary_search(legal_actions.begin(), legal_actions.end(),
                            action)) {
      throw std::runtime_error("policy returned an illegal action");
    }
    timing.decision_ns.push_back(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - decision_started)
            .count());
    return action;
  }

 private:
  enum class Kind {
    kUniform,
    kGreedy,
    kOneStep,
    kIsmcts,
    kFinalIsmcts,
    kScripted,
  };

  Policy(std::uint64_t policy_id, std::string token, Kind kind,
         const std::optional<std::string>& path,
         std::optional<std::string> contract_hash,
         std::optional<std::string> canonical_bytes)
      : policy_id_(policy_id), token_(std::move(token)),
        policy_hash_(HexId(policy_id)), kind_(kind),
        policy_contract_sha256_(std::move(contract_hash)),
        policy_canonical_bytes_(std::move(canonical_bytes)) {
    if (kind == Kind::kGreedy) {
      bot_ = std::make_unique<game::GreedyBot>();
    } else if (kind == Kind::kOneStep) {
      bot_ = std::make_unique<game::OneStepBot>();
    }
    if (path) {
      module_.emplace(torch::jit::load(*path, torch::kCPU));
      module_->eval();
    }
  }

  std::uint64_t policy_id_;
  std::string token_;
  std::string policy_hash_;
  Kind kind_;
  std::optional<std::string> policy_contract_sha256_;
  std::optional<std::string> policy_canonical_bytes_;
  std::unique_ptr<open_spiel::Bot> bot_;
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
    if (!arguments.emplace(name.substr(2), argv[index + 1]).second) {
      throw std::invalid_argument("duplicate argument " + name);
    }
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

const std::string* Optional(
    const std::map<std::string, std::string>& arguments,
    const std::string& name) {
  auto found = arguments.find(name);
  return found == arguments.end() ? nullptr : &found->second;
}

void CheckArgumentNames(const std::map<std::string, std::string>& arguments,
                        std::initializer_list<std::string_view> allowed) {
  for (const auto &[name, value] : arguments) {
    static_cast<void>(value);
    if (std::find(allowed.begin(), allowed.end(), name) == allowed.end()) {
      throw std::invalid_argument("unknown --" + name);
    }
  }
}

std::uint64_t ParseUint64(const std::string& value,
                          const std::string& name) {
  if (value.empty() || value.front() == '-') {
    throw std::invalid_argument(name + " must be an unsigned 64-bit integer");
  }
  std::size_t consumed = 0;
  std::uint64_t result;
  try {
    result = std::stoull(value, &consumed, 0);
  } catch (const std::exception&) {
    throw std::invalid_argument(name + " must be an unsigned 64-bit integer");
  }
  if (consumed != value.size()) {
    throw std::invalid_argument(name + " must be an unsigned 64-bit integer");
  }
  return result;
}

protocol::EvaluationSet ParseEvaluationSet(std::string_view value) {
  if (value == "development")
    return protocol::EvaluationSet::kDevelopment;
  if (value == "tune")
    return protocol::EvaluationSet::kTune;
  if (value == "holdout")
    return protocol::EvaluationSet::kHoldout;
  if (value == "validation")
    return protocol::EvaluationSet::kValidation;
  throw std::invalid_argument("unknown evaluation set");
}

std::string_view EvaluationSetName(protocol::EvaluationSet set) {
  switch (set) {
  case protocol::EvaluationSet::kDevelopment:
    return "development";
  case protocol::EvaluationSet::kTune:
    return "tune";
  case protocol::EvaluationSet::kHoldout:
    return "holdout";
  case protocol::EvaluationSet::kValidation:
    return "validation";
  }
  throw std::invalid_argument("unknown evaluation set");
}

Policy LoadPolicy(const std::map<std::string, std::string>& arguments,
                  const std::string& name) {
  const std::string& value = Required(arguments, name);
  const std::string* id_text = Optional(arguments, name + "-id");
  const auto check_builtin_id =
      [&](std::uint64_t expected) {
        if (id_text &&
            ParseUint64(*id_text, name + " ID") != expected) {
          throw std::invalid_argument(
              name + " ID does not match built-in policy");
        }
      };
  if (value == "uniform") {
    check_builtin_id(protocol::kUniformPolicyId);
    return Policy::Uniform();
  }
  if (value == "greedy:v1") {
    check_builtin_id(game::GreedyPolicyId());
    return Policy::Greedy();
  }
  if (value == "one_step:v1") {
    check_builtin_id(game::OneStepPolicyId());
    return Policy::OneStep();
  }
  if (value == "ismcts:v19") {
    check_builtin_id(game::IsmctsPolicyId(game::IsmctsProfile::kL1));
    return Policy::FinalIsmcts();
  }
  constexpr std::array<game::IsmctsProfile, 4> profiles{
      game::IsmctsProfile::kL0,
      game::IsmctsProfile::kL1,
      game::IsmctsProfile::kL2,
      game::IsmctsProfile::kL3,
  };
  for (game::IsmctsProfile profile : profiles) {
    if (value == game::GetIsmctsConfig(profile).token) {
      check_builtin_id(game::IsmctsPolicyId(profile));
      return Policy::Ismcts(profile);
    }
  }
  std::error_code error;
  if (!std::filesystem::is_regular_file(value, error) || error) {
    throw std::invalid_argument(
        "unknown policy token or missing TorchScript file: " + value);
  }
  if (!id_text) {
    throw std::invalid_argument(
        "missing --" + name + "-id for TorchScript policy");
  }
  return Policy::Scripted(ParseUint64(*id_text, name + " ID"), value);
}

void ValidatePolicyDomain(const Policy& policy, protocol::EvaluationSet set) {
  if (policy.is_calibration() && set == protocol::EvaluationSet::kValidation) {
    throw std::invalid_argument("ISMCTS calibration policies accept "
                                "Development/Tune/Holdout roots only");
  }
  if (policy.is_final() && set != protocol::EvaluationSet::kValidation) {
    throw std::invalid_argument(
        "ISMCTS final policy accepts Validation roots only");
  }
}

Json OptionalString(const std::optional<std::string>& value) {
  return value ? Json(*value) : Json(nullptr);
}

Json OptionalSamples(const std::optional<std::vector<std::int64_t>>& samples) {
  return samples ? Json(*samples) : Json(nullptr);
}

Json TraceHash(const std::optional<std::uint64_t> &trace) {
  return trace ? Json(HexId(*trace)) : Json(nullptr);
}

Json ProtocolMetadata() {
  return {
      {"protocol_version", 2},
      {"trace_hash_contract", "evaluation-trace:v2"},
      {"chance_split_id", protocol::kChanceSplitId},
      {"policy_split_id", protocol::kPolicySplitId},
      {"state_schema_sha256", game::kStateSchemaSha256},
      {"observation_schema_sha256", game::kObservationSchemaSha256},
      {"action_registry_sha256", game::kGameActionRegistrySha256},
      {"material_sha256", game::generated::kMaterialSha256},
      {"wonder_contract_sha256", game::generated::kWonderContractSha256},
      {"chance_scope_registry_sha256", game::kChanceScopeRegistrySha256},
  };
}

void AddPolicyMetadata(Json& output, std::string_view prefix,
                       const Policy& policy) {
  const std::string name(prefix);
  output[name + "_id"] = policy.id();
  output[name + "_token"] = policy.token();
  output[name + "_policy_hash"] = policy.hash();
  output[name + "_policy_kind"] = policy.kind();
  output[name + "_policy_contract_sha256"] =
      OptionalString(policy.contract_hash());
  output[name + "_policy_canonical_bytes"] =
      OptionalString(policy.canonical_bytes());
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
  PolicyTiming candidate_timing = candidate.NewTiming();
  PolicyTiming opponent_timing = opponent.NewTiming();
  std::optional<std::uint64_t> candidate_trace = candidate.NewTrace();
  std::optional<std::uint64_t> opponent_trace = opponent.NewTrace();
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
      std::optional<std::uint64_t>& trace =
          player == candidate_seat ? candidate_trace : opponent_trace;
      action = policy.Choose(*state, player, root_seed,
                             decision_indices[player]++, timing, trace);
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
      {"opponent_decision_count", opponent_timing.decision_ns.size()},
      {"candidate_policy_kind", candidate.kind()},
      {"opponent_policy_kind", opponent.kind()},
      {"candidate_verbose_trace_hash", TraceHash(candidate_trace)},
      {"opponent_verbose_trace_hash", TraceHash(opponent_trace)},
      {"transcript", std::move(transcript)},
      {"information_state_ns",
       OptionalSamples(candidate_timing.information_state_ns)},
      {"inference_ns", OptionalSamples(candidate_timing.inference_ns)},
      {"decision_ns", candidate_timing.decision_ns},
      {"opponent_information_state_ns",
       OptionalSamples(opponent_timing.information_state_ns)},
      {"opponent_inference_ns", OptionalSamples(opponent_timing.inference_ns)},
      {"opponent_decision_ns", opponent_timing.decision_ns},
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
    if (const std::string *describe =
            Optional(arguments, "describe-policies")) {
      CheckArgumentNames(arguments,
                         {"describe-policies", "candidate", "candidate-id",
                          "opponent", "opponent-id"});
      if (*describe != "true") {
        throw std::invalid_argument("--describe-policies must be true");
      }
      Policy candidate = LoadPolicy(arguments, "candidate");
      Policy opponent = LoadPolicy(arguments, "opponent");
      if (candidate.id() == opponent.id()) {
        throw std::invalid_argument(
            "candidate and opponent policy IDs must differ");
      }
      Json output = ProtocolMetadata();
      AddPolicyMetadata(output, "candidate", candidate);
      AddPolicyMetadata(output, "opponent", opponent);
      std::cout << output.dump() << '\n';
      return 0;
    }
    CheckArgumentNames(arguments,
                       {"candidate", "candidate-id", "opponent", "opponent-id",
                        "evaluation-set", "root-start", "root-count"});
    const protocol::EvaluationSet evaluation_set =
        ParseEvaluationSet(Required(arguments, "evaluation-set"));
    const std::uint64_t root_start =
        ParseUint64(Required(arguments, "root-start"), "root start");
    const std::uint64_t root_count =
        ParseUint64(Required(arguments, "root-count"), "root count");
    if (!protocol::IsRootRangeInDomain(evaluation_set, root_start,
                                       root_count)) {
      throw std::invalid_argument(
          "runner accepts " + std::string(EvaluationSetName(evaluation_set)) +
          " roots only");
    }
    Policy candidate = LoadPolicy(arguments, "candidate");
    Policy opponent = LoadPolicy(arguments, "opponent");
    ValidatePolicyDomain(candidate, evaluation_set);
    ValidatePolicyDomain(opponent, evaluation_set);
    if (candidate.id() == opponent.id()) {
      throw std::invalid_argument(
          "candidate and opponent policy IDs must differ");
    }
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
    Json output = ProtocolMetadata();
    AddPolicyMetadata(output, "candidate", candidate);
    AddPolicyMetadata(output, "opponent", opponent);
    output["evaluation_set"] = EvaluationSetName(evaluation_set);
    output["root_start"] = root_start;
    output["root_count"] = root_count;
    output["peak_rss_kb"] = usage.ru_maxrss;
    output["games"] = std::move(games);
    std::cout << output.dump() << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
