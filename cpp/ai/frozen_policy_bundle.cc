#include "cpp/ai/frozen_policy_bundle.h"

#include <torch/script.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "cpp/bots/duel_heuristic.h"
#include "cpp/bots/duel_search.h"
#include "cpp/evaluation/protocol.h"
#include "cpp/game/seven_wonders_duel.h"

namespace duel::ai {
namespace {

namespace game = open_spiel::seven_wonders_duel;
namespace protocol = ::duel::evaluation;
using Json = nlohmann::json;

constexpr int kBundleSchemaVersion = 2;
constexpr std::string_view kCandidateKind = "neural_search_deterministic";
constexpr std::string_view kAlgorithmId = "da_is_exit_v1";
constexpr std::string_view kModelFile = "policy.ts";
constexpr std::string_view kDenseModelArchitecture = "dense-resmlp-v1";
constexpr std::string_view kAnchoredStructuredModelArchitecture =
    "anchored-structured-residual-v1";
constexpr std::string_view kNoRuntimeModelTransform = "none-v1";
constexpr std::string_view kTorchJitFreezeRuntimeModelTransform =
    "torch-jit-freeze-v1";
constexpr std::string_view kSearchContract = "release-search-v1";
constexpr std::string_view kHeuristicLeafSearchContract =
    "release-search-neural-prior-heuristic-leaf-v1";
constexpr std::size_t kBeliefWorlds = 16;
constexpr std::uint64_t kSimulations = 256;
constexpr std::uint64_t kMaximumChoiceDepth = 8;
constexpr double kCPuct = 1.5;
constexpr std::uint64_t kProofTransitionsPerRootAction = 256;
constexpr std::size_t kSearchWorkers = 16;
constexpr double kHeuristicLeafScale = 8192.0;
constexpr std::uint64_t kSimulationsPerWorker =
    kSimulations / kSearchWorkers;
static_assert(kSimulations % kSearchWorkers == 0);

constexpr std::array<std::uint32_t, 64> kSha256Constants{
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b,
    0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01,
    0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7,
    0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc,
    0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152,
    0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
    0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
    0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819,
    0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08,
    0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f,
    0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
    0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

class Sha256 final {
 public:
  void Update(const char* data, std::size_t size) {
    for (std::size_t index = 0; index < size; ++index) {
      block_[block_size_++] = static_cast<std::uint8_t>(data[index]);
      if (block_size_ == block_.size()) {
        Transform();
        bit_count_ += 512;
        block_size_ = 0;
      }
    }
  }

  std::string Finish() {
    const std::uint64_t total_bits = bit_count_ + block_size_ * 8;
    block_[block_size_++] = 0x80;
    if (block_size_ > 56) {
      while (block_size_ < block_.size()) block_[block_size_++] = 0;
      Transform();
      block_size_ = 0;
    }
    while (block_size_ < 56) block_[block_size_++] = 0;
    for (int shift = 56; shift >= 0; shift -= 8) {
      block_[block_size_++] =
          static_cast<std::uint8_t>(total_bits >> shift);
    }
    Transform();

    std::ostringstream output;
    output << std::hex << std::setfill('0');
    for (std::uint32_t word : state_) output << std::setw(8) << word;
    return output.str();
  }

 private:
  void Transform() {
    std::array<std::uint32_t, 64> words{};
    for (std::size_t index = 0; index < 16; ++index) {
      const std::size_t offset = index * 4;
      words[index] = (static_cast<std::uint32_t>(block_[offset]) << 24) |
                     (static_cast<std::uint32_t>(block_[offset + 1]) << 16) |
                     (static_cast<std::uint32_t>(block_[offset + 2]) << 8) |
                     static_cast<std::uint32_t>(block_[offset + 3]);
    }
    for (std::size_t index = 16; index < words.size(); ++index) {
      const std::uint32_t s0 =
          std::rotr(words[index - 15], 7) ^
          std::rotr(words[index - 15], 18) ^ (words[index - 15] >> 3);
      const std::uint32_t s1 =
          std::rotr(words[index - 2], 17) ^
          std::rotr(words[index - 2], 19) ^ (words[index - 2] >> 10);
      words[index] = words[index - 16] + s0 + words[index - 7] + s1;
    }

    std::uint32_t a = state_[0];
    std::uint32_t b = state_[1];
    std::uint32_t c = state_[2];
    std::uint32_t d = state_[3];
    std::uint32_t e = state_[4];
    std::uint32_t f = state_[5];
    std::uint32_t g = state_[6];
    std::uint32_t h = state_[7];
    for (std::size_t index = 0; index < words.size(); ++index) {
      const std::uint32_t sum1 =
          std::rotr(e, 6) ^ std::rotr(e, 11) ^ std::rotr(e, 25);
      const std::uint32_t choose = (e & f) ^ (~e & g);
      const std::uint32_t temporary1 =
          h + sum1 + choose + kSha256Constants[index] + words[index];
      const std::uint32_t sum0 =
          std::rotr(a, 2) ^ std::rotr(a, 13) ^ std::rotr(a, 22);
      const std::uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
      const std::uint32_t temporary2 = sum0 + majority;
      h = g;
      g = f;
      f = e;
      e = d + temporary1;
      d = c;
      c = b;
      b = a;
      a = temporary1 + temporary2;
    }
    state_[0] += a;
    state_[1] += b;
    state_[2] += c;
    state_[3] += d;
    state_[4] += e;
    state_[5] += f;
    state_[6] += g;
    state_[7] += h;
  }

  std::array<std::uint32_t, 8> state_{
      0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
      0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  std::array<std::uint8_t, 64> block_{};
  std::size_t block_size_ = 0;
  std::uint64_t bit_count_ = 0;
};

std::string Sha256String(std::string_view value) {
  Sha256 digest;
  digest.Update(value.data(), value.size());
  return digest.Finish();
}

std::string Sha256File(const std::filesystem::path& path) {
  std::ifstream source(path, std::ios::binary);
  if (!source) throw std::runtime_error("cannot open bundle model");
  Sha256 digest;
  std::array<char, 1024 * 1024> buffer{};
  while (source) {
    source.read(buffer.data(), buffer.size());
    digest.Update(buffer.data(), static_cast<std::size_t>(source.gcount()));
  }
  if (!source.eof()) throw std::runtime_error("cannot read bundle model");
  return digest.Finish();
}

std::string ReadManifest(const std::filesystem::path& path) {
  std::ifstream source(path, std::ios::binary | std::ios::ate);
  if (!source) throw std::runtime_error("cannot open bundle manifest");
  const std::streamsize size = source.tellg();
  if (size < 1 || size > 1024 * 1024) {
    throw std::runtime_error("bundle manifest size is invalid");
  }
  source.seekg(0);
  std::string contents(static_cast<std::size_t>(size), '\0');
  if (!source.read(contents.data(), size)) {
    throw std::runtime_error("cannot read bundle manifest");
  }
  return contents;
}

void RequireExactKeys(const Json& value,
                      std::initializer_list<std::string_view> names,
                      std::string_view section) {
  if (!value.is_object() || value.size() != names.size()) {
    throw std::runtime_error(std::string(section) +
                             " fields do not match the frozen contract");
  }
  for (std::string_view name : names) {
    if (!value.contains(std::string(name))) {
      throw std::runtime_error(std::string(section) +
                               " fields do not match the frozen contract");
    }
  }
}

void RequireDigest(const Json& value, std::string_view name) {
  if (!value.is_string()) {
    throw std::runtime_error(std::string(name) +
                             " must be a lowercase SHA256 digest");
  }
  const std::string& digest = value.get_ref<const std::string&>();
  if (digest.size() != 64) {
    throw std::runtime_error(std::string(name) +
                             " must be a lowercase SHA256 digest");
  }
  for (char character : digest) {
    if (!std::isdigit(static_cast<unsigned char>(character)) &&
        (character < 'a' || character > 'f')) {
      throw std::runtime_error(std::string(name) +
                               " must be a lowercase SHA256 digest");
    }
  }
}

std::uint64_t RequireUnsigned(const Json& value, std::string_view name,
                              bool positive) {
  std::uint64_t number;
  if (value.is_number_unsigned()) {
    number = value.get<std::uint64_t>();
  } else if (value.is_number_integer() && value.get<std::int64_t>() >= 0) {
    number = static_cast<std::uint64_t>(value.get<std::int64_t>());
  } else {
    throw std::runtime_error(std::string(name) +
                             " must be a non-negative integer");
  }
  if (positive && number == 0) {
    throw std::runtime_error(std::string(name) + " must be positive");
  }
  return number;
}

void RequireEqual(const Json& value, const Json& expected,
                  std::string_view message) {
  if (value != expected) throw std::runtime_error(std::string(message));
}

Json ExpectedSearch(std::string_view contract) {
  Json result{{"id", contract},
              {"belief_worlds", kBeliefWorlds},
              {"simulations", kSimulations},
              {"maximum_choice_depth", kMaximumChoiceDepth},
              {"c_puct", kCPuct},
              {"proof_transitions_per_root_action",
               kProofTransitionsPerRootAction},
              {"root_actions", "all"},
              {"selection", "argmax_visits"},
              {"search_workers", kSearchWorkers}};
  if (contract == kSearchContract) return result;
  if (contract == kHeuristicLeafSearchContract) {
    result["leaf_evaluation"] = "player-zero-tanh-difference-v1";
    result["leaf_scale"] = static_cast<std::uint64_t>(kHeuristicLeafScale);
    result["neural_actor_value"] = "disabled-for-search-backup";
    return result;
  }
  throw std::runtime_error("search contract is not supported");
}

Json SealContract(Json value) {
  value["contract_sha256"] = Sha256String(value.dump());
  return value;
}

Json ExpectedBeliefProposal() {
  return SealContract({
      {"id", "observation-closed-proposal-v1"},
      {"boundary", "acting-player-information-state"},
      {"sampler", "observation-closed-v1"},
      {"world_limit", kBeliefWorlds},
      {"small_domain", "enumerate-all-compatible-worlds"},
      {"large_domain", "deterministic-unique-up-to-16"},
      {"weights", "uniform-over-returned-worlds"},
      {"world_id", "duel-belief-world-v3"},
      {"belief_hash", "duel-conditioned-determinization-v2"},
      {"policy_conditioned", false},
  });
}

Json ExpectedRng() {
  return SealContract({
      {"id", "neural-search-splitmix64-v1"},
      {"algorithm", "splitmix64"},
      {"search_schedule", "fixed-worker-stride-v1"},
      {"belief_lane", "policy-id-knowledge-hash-simulation-index-v1"},
      {"chance_lane",
       "policy-id-knowledge-hash-simulation-index-descriptor-ordinal-v1"},
      {"route_request_id",
       "game-seed-decision-index-worker-simulation-v1"},
      {"root_tie_break", "maximum-visits-lowest-action-v1"},
  });
}

Json ExpectedTargets() {
  return SealContract({
      {"id", "da-is-exit-targets-v1"},
      {"demonstration_policy", "masked-expert-action-only"},
      {"self_play_policy",
       "full-root-visit-distribution-divided-by-256"},
      {"value", "complete-terminal-return-actor-perspective-only"},
      {"belief", "absent-v1"},
  });
}

Json ExpectedContracts() {
  Json contracts{
      {"state_schema_sha256", game::kStateSchemaSha256},
      {"observation_schema_sha256", game::kObservationSchemaSha256},
      {"action_registry_sha256", game::kGameActionRegistrySha256},
      {"chance_scope_registry_sha256", game::kChanceScopeRegistrySha256},
      {"material_sha256", game::generated::kMaterialSha256},
      {"wonder_contract_sha256", game::generated::kWonderContractSha256},
  };
  contracts["rules_contract_sha256"] = Sha256String(contracts.dump());
  return contracts;
}

void ValidateModelOutput(torch::jit::Module& module) {
  torch::NoGradGuard no_grad;
  torch::Tensor information =
      torch::zeros({1, game::kInformationStateTensorSize},
                   torch::TensorOptions().dtype(torch::kFloat32));
  torch::Tensor legal_mask =
      torch::zeros({1, game::kNumDistinctActions},
                   torch::TensorOptions().dtype(torch::kBool));
  legal_mask.index_put_({0, 0}, true);
  torch::jit::IValue output = module.forward({information, legal_mask});
  if (!output.isTuple() || output.toTuple()->elements().size() != 2) {
    throw std::runtime_error(
        "TorchScript bundle output must be a policy/value pair");
  }
  const auto& elements = output.toTuple()->elements();
  if (!elements[0].isTensor() || !elements[1].isTensor()) {
    throw std::runtime_error("TorchScript bundle outputs must be tensors");
  }
  torch::Tensor logits = elements[0].toTensor().to(torch::kCPU);
  torch::Tensor values = elements[1].toTensor().to(torch::kCPU);
  if (logits.scalar_type() != torch::kFloat32 ||
      values.scalar_type() != torch::kFloat32) {
    throw std::runtime_error("TorchScript bundle outputs must be float32");
  }
  if (logits.sizes() !=
          torch::IntArrayRef({1, game::kNumDistinctActions}) ||
      values.sizes() != torch::IntArrayRef({1})) {
    throw std::runtime_error("TorchScript bundle output shape mismatch");
  }
  if (!torch::isfinite(logits).all().item<bool>() ||
      !torch::isfinite(values).all().item<bool>()) {
    throw std::runtime_error("TorchScript bundle output is not finite");
  }
  const float value = values[0].item<float>();
  if (value < -1.0F || value > 1.0F) {
    throw std::runtime_error("TorchScript bundle value is outside [-1, 1]");
  }
  if (logits[0][0].item<float>() <= -1.0e8F ||
      logits[0].slice(0, 1).max().item<float>() > -1.0e8F) {
    throw std::runtime_error(
        "TorchScript bundle does not mask illegal policy logits");
  }
}

std::string PrepareModelForRuntime(
    std::string_view model_architecture, torch::jit::Module& module) {
  if (model_architecture != kAnchoredStructuredModelArchitecture) {
    return std::string(kNoRuntimeModelTransform);
  }
  module = torch::jit::freeze(module);
  return std::string(kTorchJitFreezeRuntimeModelTransform);
}

std::vector<open_spiel::Action> SortedLegalActions(
    const game::DuelState& state) {
  std::vector<open_spiel::Action> legal = state.LegalActions();
  std::sort(legal.begin(), legal.end());
  return legal;
}

std::unique_ptr<game::DuelState> CloneState(const game::DuelState& state) {
  std::unique_ptr<open_spiel::State> clone = state.Clone();
  auto* duel_state = dynamic_cast<game::DuelState*>(clone.release());
  if (!duel_state) {
    throw std::runtime_error("neural search clone is not a duel state");
  }
  return std::unique_ptr<game::DuelState>(duel_state);
}

struct SearchMetrics {
  std::uint64_t expanded_nodes = 0;
  std::uint64_t inference_calls = 0;
  std::uint64_t chance_samples = 0;
  std::uint64_t heuristic_leaf_evaluations = 0;
  std::uint64_t neural_leaf_evaluations = 0;
  std::uint64_t terminal_leaf_evaluations = 0;
  std::uint64_t maximum_choice_depth = 0;
  std::uint64_t maximum_transition_count = 0;
  std::set<std::tuple<std::uint64_t, std::uint64_t, open_spiel::Action>>
      chance_outcomes;
};

std::array<double, 2> HeuristicLeafValue(
    const game::DuelState& state) {
  if (state.IsTerminal() || state.IsChanceNode() ||
      SortedLegalActions(state).size() < 2) {
    throw std::runtime_error(
        "neural heuristic leaf is not a choice boundary");
  }
  const game::DuelHeuristic heuristic;
  const double player_zero = heuristic.EvaluateState(state, 0).Total();
  const double player_one = heuristic.EvaluateState(state, 1).Total();
  const double difference = player_zero - player_one;
  const double value = std::tanh(difference / kHeuristicLeafScale);
  if (!std::isfinite(player_zero) || !std::isfinite(player_one) ||
      !std::isfinite(difference) || !std::isfinite(value) ||
      value < -1.0 || value > 1.0) {
    throw std::runtime_error("neural heuristic leaf value is invalid");
  }
  return {value, -value};
}

struct GuideOutput {
  std::vector<double> priors;
  std::array<double, 2> values;
};

struct SearchAction {
  open_spiel::Action action;
  double prior;
  std::uint64_t visits = 0;
  double value_sum = 0;
};

struct SearchNode {
  open_spiel::Player player;
  std::vector<open_spiel::Action> legal_actions;
  std::vector<SearchAction> actions;
  std::uint64_t visits = 0;
};

using SearchKey = std::pair<open_spiel::Player, std::string>;
using SearchTree = std::map<SearchKey, SearchNode>;

struct SearchPathEntry {
  SearchNode* node;
  std::size_t action_index;
};

struct WorkerResult {
  std::vector<SearchAction> root_actions;
  SearchMetrics metrics;
};

class TorchScriptInferenceRoute final : public NeuralInferenceRoute {
 public:
  explicit TorchScriptInferenceRoute(
      std::shared_ptr<torch::jit::Module> model)
      : model_(std::move(model)) {
    if (!model_) throw std::invalid_argument("TorchScript route model is null");
  }

  NeuralGuideOutput Evaluate(NeuralGuideRequest request) override {
    if (request.information_state.size() !=
            game::kInformationStateTensorSize ||
        request.legal_mask.size() != game::kNumDistinctActions) {
      throw std::runtime_error("TorchScript route request shape is invalid");
    }
    torch::Tensor information =
        torch::from_blob(request.information_state.data(),
                         {1, game::kInformationStateTensorSize},
                         torch::TensorOptions().dtype(torch::kFloat32))
            .clone();
    torch::Tensor legal_mask =
        torch::from_blob(request.legal_mask.data(),
                         {1, game::kNumDistinctActions},
                         torch::TensorOptions().dtype(torch::kUInt8))
            .to(torch::kBool)
            .clone();
    torch::NoGradGuard no_grad;
    torch::jit::IValue output = model_->forward({information, legal_mask});
    if (!output.isTuple() || output.toTuple()->elements().size() != 2) {
      throw std::runtime_error(
          "TorchScript route output must be a policy/value pair");
    }
    const auto& elements = output.toTuple()->elements();
    if (!elements[0].isTensor() || !elements[1].isTensor()) {
      throw std::runtime_error("TorchScript route outputs must be tensors");
    }
    torch::Tensor logits =
        elements[0].toTensor().to(torch::kCPU).contiguous();
    torch::Tensor values =
        elements[1].toTensor().to(torch::kCPU).contiguous();
    if (logits.scalar_type() != torch::kFloat32 ||
        values.scalar_type() != torch::kFloat32 ||
        logits.sizes() !=
            torch::IntArrayRef({1, game::kNumDistinctActions}) ||
        values.sizes() != torch::IntArrayRef({1}) ||
        !torch::isfinite(logits).all().item<bool>() ||
        !torch::isfinite(values).all().item<bool>()) {
      throw std::runtime_error("TorchScript route output is invalid");
    }
    const float* data = logits.data_ptr<float>();
    return {std::vector<float>(data, data + game::kNumDistinctActions),
            values.data_ptr<float>()[0]};
  }

 private:
  std::shared_ptr<torch::jit::Module> model_;
};

class SearchEngine final {
 public:
  SearchEngine(const NeuralPolicyContract& contract,
               std::shared_ptr<NeuralInferenceRoute> route,
               std::uint64_t game_seed, std::uint64_t decision_index,
               NeuralSearchExecution execution)
      : contract_(contract), route_(std::move(route)),
        game_seed_(game_seed), decision_index_(decision_index),
        execution_(execution) {
    if (!route_) throw std::invalid_argument("neural inference route is null");
  }

  FrozenPolicyDecision Decide(const game::DuelState& input) {
    if (input.IsTerminal() || input.IsChanceNode()) {
      throw std::invalid_argument(
          "frozen policy requires a duel player decision node");
    }
    const open_spiel::Player root_player = input.CurrentPlayer();
    const std::vector<open_spiel::Action> legal =
        SortedLegalActions(input);
    if (legal.empty()) {
      throw std::runtime_error("frozen policy has no legal action");
    }
    std::vector<game::WeightedWorld> worlds =
        game::SampleValidatedBelief(input, root_player, kBeliefWorlds);
    if (worlds.empty() || worlds.size() > kBeliefWorlds) {
      throw std::runtime_error("neural search belief count is invalid");
    }
    const std::uint64_t knowledge_hash =
        game::KnowledgeHash(input, root_player);
    const std::uint64_t belief_hash = game::BeliefHash(worlds);
    const std::vector<game::RootTacticalResult> proofs =
        game::ProveRootTacticalActions(
            root_player, legal, worlds,
            kProofTransitionsPerRootAction);
    if (proofs.size() != legal.size()) {
      throw std::runtime_error("root tactical proof size is invalid");
    }

    const bool has_win = std::any_of(
        proofs.begin(), proofs.end(), [](const auto& proof) {
          return proof.proof ==
                 game::RootTacticalProof::kProvenImmediateWin;
        });
    const bool has_non_loss = std::any_of(
        proofs.begin(), proofs.end(), [](const auto& proof) {
          return proof.proof !=
                 game::RootTacticalProof::kProvenImmediateLoss;
        });
    std::vector<open_spiel::Action> retained;
    for (const game::RootTacticalResult& proof : proofs) {
      if ((has_win &&
           proof.proof ==
               game::RootTacticalProof::kProvenImmediateWin) ||
          (!has_win &&
           (!has_non_loss ||
            proof.proof !=
                game::RootTacticalProof::kProvenImmediateLoss))) {
        retained.push_back(proof.action);
      }
    }
    if (retained.empty()) {
      throw std::runtime_error("root tactical proof removed every action");
    }

    SearchMetrics root_metrics;
    const GuideOutput root_guide = Evaluate(input, legal, root_metrics);
    const SearchNode root_node =
        BuildNode(root_player, legal, retained, root_guide);
    const SearchKey root_key{
        root_player, input.InformationStateString(root_player)};
    std::array<std::optional<WorkerResult>, kSearchWorkers> results;
    std::array<std::exception_ptr, kSearchWorkers> errors{};
    if (execution_ == NeuralSearchExecution::kParallelRelease) {
      std::vector<std::thread> workers;
      workers.reserve(kSearchWorkers);
      for (std::size_t worker = 0; worker < kSearchWorkers; ++worker) {
        workers.emplace_back([&, worker] {
          try {
            results[worker] = RunWorker(
                worlds, root_key, root_node, knowledge_hash, worker);
          } catch (...) {
            errors[worker] = std::current_exception();
          }
        });
      }
      for (std::thread& worker : workers) worker.join();
    } else {
      for (std::size_t worker = 0; worker < kSearchWorkers; ++worker) {
        try {
          results[worker] = RunWorker(
              worlds, root_key, root_node, knowledge_hash, worker);
        } catch (...) {
          errors[worker] = std::current_exception();
        }
      }
    }
    for (const std::exception_ptr& error : errors) {
      if (error) std::rethrow_exception(error);
    }

    std::vector<SearchAction> aggregate = root_node.actions;
    for (SearchAction& action : aggregate) {
      action.visits = 0;
      action.value_sum = 0;
    }
    SearchMetrics metrics = root_metrics;
    for (std::size_t worker = 0; worker < kSearchWorkers; ++worker) {
      if (!results[worker] ||
          results[worker]->root_actions.size() != aggregate.size()) {
        throw std::runtime_error("neural search worker result is invalid");
      }
      for (std::size_t index = 0; index < aggregate.size(); ++index) {
        const SearchAction& source =
            results[worker]->root_actions[index];
        if (source.action != aggregate[index].action) {
          throw std::runtime_error(
              "neural search worker root actions differ");
        }
        aggregate[index].visits += source.visits;
        aggregate[index].value_sum += source.value_sum;
      }
      MergeMetrics(metrics, results[worker]->metrics);
    }
    const std::uint64_t total_visits = std::accumulate(
        aggregate.begin(), aggregate.end(), std::uint64_t{0},
        [](std::uint64_t total, const SearchAction& action) {
          return total + action.visits;
        });
    if (total_visits != kSimulations) {
      throw std::runtime_error("neural search simulation count is invalid");
    }
    const SearchAction* selected = &aggregate.front();
    for (const SearchAction& action : aggregate) {
      if (action.visits > selected->visits ||
          (action.visits == selected->visits &&
           action.action < selected->action)) {
        selected = &action;
      }
    }

    Json root_actions = Json::array();
    std::vector<NeuralRootAction> targets;
    targets.reserve(legal.size());
    for (std::size_t index = 0; index < legal.size(); ++index) {
      const auto found = std::lower_bound(
          aggregate.begin(), aggregate.end(), legal[index],
          [](const SearchAction& action, open_spiel::Action value) {
            return action.action < value;
          });
      const bool was_retained =
          found != aggregate.end() && found->action == legal[index];
      const double search_prior = was_retained ? found->prior : 0.0;
      const double value_mean =
          !was_retained || found->visits == 0
              ? 0.0
              : found->value_sum / static_cast<double>(found->visits);
      const std::uint64_t visits = was_retained ? found->visits : 0;
      const std::string proof(
          game::RootTacticalProofName(proofs[index].proof));
      root_actions.push_back({
          {"action", legal[index]},
          {"prior", root_guide.priors[index]},
          {"proof", proof},
          {"proof_transitions", proofs[index].transitions},
          {"retained", was_retained},
          {"search_prior", search_prior},
          {"value_mean", value_mean},
          {"visits", visits},
      });
      targets.push_back({legal[index], root_guide.priors[index], proof,
                         proofs[index].transitions, was_retained,
                         search_prior, value_mean, visits});
    }
    Json trace{
        {"action", selected->action},
        {"algorithm_id", contract_.algorithm_id},
        {"belief_hash", belief_hash},
        {"belief_worlds", worlds.size()},
        {"c_puct", kCPuct},
        {"chance_samples", metrics.chance_samples},
        {"distinct_chance_outcomes", metrics.chance_outcomes.size()},
        {"expanded_nodes", metrics.expanded_nodes},
        {"inference_calls", metrics.inference_calls},
        {"knowledge_hash", knowledge_hash},
        {"maximum_choice_depth", metrics.maximum_choice_depth},
        {"maximum_transition_count", metrics.maximum_transition_count},
        {"policy_hash", contract_.policy_sha256},
        {"policy_id", std::to_string(contract_.policy_id)},
        {"proof_transitions_per_root_action",
         kProofTransitionsPerRootAction},
        {"root_actions", std::move(root_actions)},
        {"search_contract", contract_.search_contract},
        {"search_workers", kSearchWorkers},
        {"selection", "argmax_visits"},
        {"simulation_schedule", "fixed-worker-stride-v1"},
        {"simulations", kSimulations},
    };
    if (UsesHeuristicLeaf()) {
      trace["heuristic_leaf_evaluations"] =
          metrics.heuristic_leaf_evaluations;
      trace["leaf_evaluation"] = "player-zero-tanh-difference-v1";
      trace["leaf_scale"] =
          static_cast<std::uint64_t>(kHeuristicLeafScale);
      trace["neural_leaf_evaluations"] = metrics.neural_leaf_evaluations;
      trace["terminal_leaf_evaluations"] =
          metrics.terminal_leaf_evaluations;
    }
    return {selected->action, std::move(targets), trace.dump()};
  }

 private:
  bool UsesHeuristicLeaf() const noexcept {
    return contract_.search_contract == kHeuristicLeafSearchContract;
  }

  GuideOutput Evaluate(const game::DuelState& state,
                       const std::vector<open_spiel::Action>& legal,
                       SearchMetrics& metrics, int search_worker = -1,
                       std::uint64_t simulation_index = 0) {
    const open_spiel::Player player = state.CurrentPlayer();
    std::vector<float> information = state.InformationStateTensor(player);
    if (information.size() != game::kInformationStateTensorSize) {
      throw std::runtime_error(
          "neural search information state size mismatch");
    }
    std::vector<bool> is_legal(game::kNumDistinctActions, false);
    std::vector<std::uint8_t> legal_mask(game::kNumDistinctActions, 0);
    for (open_spiel::Action action : legal) {
      if (action < 0 || action >= game::kNumDistinctActions ||
          is_legal[action]) {
        throw std::runtime_error("neural search legal action is invalid");
      }
      is_legal[action] = true;
      legal_mask[action] = 1;
    }
    NeuralGuideOutput output = route_->Evaluate(
        {game_seed_, decision_index_, search_worker, simulation_index,
         std::move(information), std::move(legal_mask)});
    ++metrics.inference_calls;
    if (output.masked_policy_logits.size() != game::kNumDistinctActions ||
        !std::isfinite(output.actor_value)) {
      throw std::runtime_error("neural guide runtime output is invalid");
    }
    std::vector<double> legal_logits;
    legal_logits.reserve(legal.size());
    for (int action = 0; action < game::kNumDistinctActions; ++action) {
      const double logit = output.masked_policy_logits[action];
      if (!std::isfinite(logit)) {
        throw std::runtime_error("neural guide policy logit is not finite");
      }
      if (is_legal[action]) {
        if (logit <= -1.0e8) {
          throw std::runtime_error(
              "TorchScript bundle masks a legal policy logit");
        }
        legal_logits.push_back(logit);
      } else if (logit > -1.0e8) {
        throw std::runtime_error(
            "TorchScript bundle exposes an illegal policy logit");
      }
    }
    const double maximum =
        *std::max_element(legal_logits.begin(), legal_logits.end());
    std::vector<double> priors;
    priors.reserve(legal_logits.size());
    double total = 0;
    for (double logit : legal_logits) {
      const double prior = std::exp(logit - maximum);
      priors.push_back(prior);
      total += prior;
    }
    if (!std::isfinite(total) || total <= 0) {
      throw std::runtime_error("TorchScript bundle priors are invalid");
    }
    for (double& prior : priors) prior /= total;
    const double actor_value = output.actor_value;
    if (actor_value < -1.0 || actor_value > 1.0) {
      throw std::runtime_error(
          "TorchScript bundle value is outside [-1, 1]");
    }
    return {std::move(priors),
            player == 0
                ? std::array<double, 2>{actor_value, -actor_value}
                : std::array<double, 2>{-actor_value, actor_value}};
  }

  SearchNode BuildNode(
      open_spiel::Player player,
      const std::vector<open_spiel::Action>& legal,
      const std::vector<open_spiel::Action>& retained,
      const GuideOutput& guide) const {
    if (guide.priors.size() != legal.size() || retained.empty()) {
      throw std::runtime_error("neural search guide size is invalid");
    }
    SearchNode node{player, legal, {}, 0};
    double retained_total = 0;
    for (std::size_t index = 0; index < legal.size(); ++index) {
      if (std::binary_search(retained.begin(), retained.end(), legal[index])) {
        retained_total += guide.priors[index];
      }
    }
    if (!std::isfinite(retained_total) || retained_total <= 0) {
      throw std::runtime_error("neural search retained prior is invalid");
    }
    for (std::size_t index = 0; index < legal.size(); ++index) {
      if (std::binary_search(retained.begin(), retained.end(), legal[index])) {
        node.actions.push_back(
            {legal[index], guide.priors[index] / retained_total});
      }
    }
    return node;
  }

  std::size_t SelectAction(SearchNode& node) const {
    std::size_t selected = 0;
    double selected_score = -std::numeric_limits<double>::infinity();
    const double parent =
        std::sqrt(static_cast<double>(node.visits) + 1.0);
    for (std::size_t index = 0; index < node.actions.size(); ++index) {
      const SearchAction& action = node.actions[index];
      const double mean = action.visits == 0
                              ? 0.0
                              : action.value_sum /
                                    static_cast<double>(action.visits);
      const double score =
          mean + kCPuct * action.prior * parent /
                     (static_cast<double>(action.visits) + 1.0);
      if (!std::isfinite(score)) {
        throw std::runtime_error("neural search PUCT score is invalid");
      }
      if (index == 0 || score > selected_score ||
          (score == selected_score &&
           action.action < node.actions[selected].action)) {
        selected = index;
        selected_score = score;
      }
    }
    return selected;
  }

  void ApplyAction(game::DuelState& state, open_spiel::Action action,
                   std::uint64_t& transitions) const {
    if (transitions >= game::kMaxGameLength) {
      throw std::runtime_error("neural search transition guard exhausted");
    }
    const std::vector<open_spiel::Action> legal =
        SortedLegalActions(state);
    if (!std::binary_search(legal.begin(), legal.end(), action)) {
      throw std::runtime_error("neural search selected an illegal action");
    }
    state.ApplyAction(action);
    ++transitions;
  }

  void AdvanceToChoiceBoundary(game::DuelState& state,
                               std::uint64_t knowledge_hash,
                               std::uint64_t simulation_index,
                               std::uint64_t& chance_ordinal,
                               std::uint64_t& transitions,
                               SearchMetrics& metrics) const {
    while (!state.IsTerminal()) {
      if (state.IsChanceNode()) {
        const std::optional<game::ChanceDescriptor> descriptor =
            state.CurrentChanceDescriptor();
        if (!descriptor) {
          throw std::runtime_error(
              "neural search chance node has no descriptor");
        }
        open_spiel::ActionsAndProbs outcomes = state.ChanceOutcomes();
        std::sort(outcomes.begin(), outcomes.end());
        std::vector<double> probabilities;
        probabilities.reserve(outcomes.size());
        for (const auto& [action, probability] : outcomes) {
          static_cast<void>(action);
          probabilities.push_back(probability);
        }
        const std::uint64_t word = protocol::IsmctsChanceWord(
            contract_.policy_id, knowledge_hash, simulation_index,
            static_cast<std::uint64_t>(descriptor->scope),
            descriptor->invocation_index, chance_ordinal,
            descriptor->sorted_material_ids);
        const open_spiel::Action action =
            outcomes[protocol::SampleIndex(
                         probabilities, protocol::UnitInterval(word))]
                .first;
        metrics.chance_outcomes.emplace(
            static_cast<std::uint64_t>(descriptor->scope),
            descriptor->invocation_index, action);
        ++metrics.chance_samples;
        ApplyAction(state, action, transitions);
        ++chance_ordinal;
        continue;
      }
      const std::vector<open_spiel::Action> legal =
          SortedLegalActions(state);
      if (legal.empty()) {
        throw std::runtime_error(
            "neural search reached an empty player node");
      }
      if (legal.size() > 1) return;
      ApplyAction(state, legal.front(), transitions);
    }
  }

  WorkerResult RunWorker(
      const std::vector<game::WeightedWorld>& worlds,
      const SearchKey& root_key, const SearchNode& root_node,
      std::uint64_t knowledge_hash, std::size_t worker) {
    SearchTree tree;
    tree.emplace(root_key, root_node);
    SearchMetrics metrics;
    std::vector<double> world_weights;
    world_weights.reserve(worlds.size());
    for (const game::WeightedWorld& world : worlds) {
      world_weights.push_back(world.weight);
    }
    for (std::uint64_t local = 0; local < kSimulationsPerWorker; ++local) {
      const std::uint64_t simulation_index =
          local * kSearchWorkers + worker;
      const std::size_t world_index = protocol::SampleIndex(
          world_weights,
          protocol::UnitInterval(protocol::IsmctsBeliefWord(
              contract_.policy_id, knowledge_hash, simulation_index)));
      std::unique_ptr<game::DuelState> state =
          CloneState(*worlds[world_index].state);
      std::vector<SearchPathEntry> path;
      std::uint64_t choice_depth = 0;
      std::uint64_t chance_ordinal = 0;
      std::uint64_t transitions = 0;
      std::array<double, 2> leaf{};
      while (true) {
        if (state->IsTerminal() || state->IsChanceNode()) {
          throw std::runtime_error(
              "neural search simulation lost its choice boundary");
        }
        const open_spiel::Player player = state->CurrentPlayer();
        const SearchKey key{player, state->InformationStateString(player)};
        const std::vector<open_spiel::Action> legal =
            SortedLegalActions(*state);
        auto found = tree.find(key);
        if (found == tree.end()) {
          const GuideOutput guide = Evaluate(
              *state, legal, metrics, static_cast<int>(worker),
              simulation_index);
          SearchNode node = BuildNode(player, legal, legal, guide);
          tree.emplace(key, std::move(node));
          ++metrics.expanded_nodes;
          if (UsesHeuristicLeaf()) {
            leaf = HeuristicLeafValue(*state);
            ++metrics.heuristic_leaf_evaluations;
          } else {
            leaf = guide.values;
            ++metrics.neural_leaf_evaluations;
          }
          break;
        }
        SearchNode& node = found->second;
        if (node.player != player || node.legal_actions != legal) {
          throw std::runtime_error(
              "neural search information key changed legal actions");
        }
        const std::size_t action_index = SelectAction(node);
        path.push_back({&node, action_index});
        ApplyAction(*state, node.actions[action_index].action, transitions);
        ++choice_depth;
        AdvanceToChoiceBoundary(
            *state, knowledge_hash, simulation_index, chance_ordinal,
            transitions, metrics);
        metrics.maximum_choice_depth =
            std::max(metrics.maximum_choice_depth, choice_depth);
        metrics.maximum_transition_count =
            std::max(metrics.maximum_transition_count, transitions);
        if (state->IsTerminal()) {
          const std::vector<double> returns = state->Returns();
          if (returns.size() != 2 || !std::isfinite(returns[0]) ||
              !std::isfinite(returns[1])) {
            throw std::runtime_error(
                "neural search terminal value is invalid");
          }
          leaf = {returns[0], returns[1]};
          ++metrics.terminal_leaf_evaluations;
          break;
        }
        if (choice_depth >= kMaximumChoiceDepth) {
          if (UsesHeuristicLeaf()) {
            leaf = HeuristicLeafValue(*state);
            ++metrics.heuristic_leaf_evaluations;
          } else {
            leaf = Evaluate(
                       *state, SortedLegalActions(*state), metrics,
                       static_cast<int>(worker), simulation_index)
                       .values;
            ++metrics.neural_leaf_evaluations;
          }
          break;
        }
      }
      for (const SearchPathEntry& entry : path) {
        SearchAction& action = entry.node->actions[entry.action_index];
        ++action.visits;
        action.value_sum += leaf[entry.node->player];
        ++entry.node->visits;
      }
    }
    const auto root = tree.find(root_key);
    if (root == tree.end() ||
        root->second.visits != kSimulationsPerWorker) {
      throw std::runtime_error("neural search root visit count is invalid");
    }
    return {root->second.actions, std::move(metrics)};
  }

  static void MergeMetrics(SearchMetrics& target,
                           const SearchMetrics& source) {
    target.expanded_nodes += source.expanded_nodes;
    target.inference_calls += source.inference_calls;
    target.chance_samples += source.chance_samples;
    target.heuristic_leaf_evaluations +=
        source.heuristic_leaf_evaluations;
    target.neural_leaf_evaluations += source.neural_leaf_evaluations;
    target.terminal_leaf_evaluations += source.terminal_leaf_evaluations;
    target.maximum_choice_depth =
        std::max(target.maximum_choice_depth,
                 source.maximum_choice_depth);
    target.maximum_transition_count =
        std::max(target.maximum_transition_count,
                 source.maximum_transition_count);
    target.chance_outcomes.insert(source.chance_outcomes.begin(),
                                  source.chance_outcomes.end());
  }

  NeuralPolicyContract contract_;
  std::shared_ptr<NeuralInferenceRoute> route_;
  std::uint64_t game_seed_;
  std::uint64_t decision_index_;
  NeuralSearchExecution execution_;
};

}  // namespace

std::string CanonicalSha256(std::string_view value) {
  return Sha256String(value);
}

struct NeuralInformationSetSearchGame::Impl {
  NeuralPolicyContract contract;
  std::uint64_t game_seed;
  std::shared_ptr<NeuralInferenceRoute> route;
  NeuralSearchExecution execution;
  std::uint64_t decision_count = 0;
};

NeuralInformationSetSearchGame NeuralInformationSetSearchGame::Open(
    NeuralPolicyContract contract, std::uint64_t game_seed,
    std::shared_ptr<NeuralInferenceRoute> route,
    NeuralSearchExecution execution) {
  if (contract.policy_sha256.size() != 64 ||
      contract.algorithm_id.empty() || contract.search_contract.empty() ||
      !route) {
    throw std::invalid_argument(
        "neural information-set search contract is invalid");
  }
  if (contract.search_contract != kSearchContract &&
      contract.search_contract != kHeuristicLeafSearchContract) {
    throw std::invalid_argument(
        "neural information-set search contract is not supported");
  }
  return NeuralInformationSetSearchGame(std::make_unique<Impl>(Impl{
      std::move(contract), game_seed, std::move(route), execution, 0}));
}

NeuralInformationSetSearchGame::NeuralInformationSetSearchGame(
    std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

NeuralInformationSetSearchGame::NeuralInformationSetSearchGame(
    NeuralInformationSetSearchGame&&) noexcept = default;
NeuralInformationSetSearchGame& NeuralInformationSetSearchGame::operator=(
    NeuralInformationSetSearchGame&&) noexcept = default;
NeuralInformationSetSearchGame::~NeuralInformationSetSearchGame() = default;

const NeuralPolicyContract& NeuralInformationSetSearchGame::contract()
    const noexcept {
  return impl_->contract;
}

std::uint64_t NeuralInformationSetSearchGame::game_seed() const noexcept {
  return impl_->game_seed;
}

std::uint64_t NeuralInformationSetSearchGame::decision_count() const noexcept {
  return impl_->decision_count;
}

NeuralSearchDecision NeuralInformationSetSearchGame::Decide(
    const game::DuelState& state) {
  NeuralSearchDecision decision =
      SearchEngine(impl_->contract, impl_->route, impl_->game_seed,
                   impl_->decision_count, impl_->execution)
          .Decide(state);
  ++impl_->decision_count;
  return decision;
}

struct FrozenPolicyBundle::Impl {
  FrozenPolicyIdentity identity;
  std::string runtime_model_transform;
  int information_state_size;
  int action_count;
  std::shared_ptr<NeuralInferenceRoute> route;
  std::unique_ptr<NeuralInformationSetSearchGame> default_game;
};

FrozenPolicyBundle FrozenPolicyBundle::Open(
    const std::filesystem::path& bundle_path) {
  const std::filesystem::path manifest_path = bundle_path / "manifest.json";
  const std::filesystem::path model_path = bundle_path / kModelFile;
  const auto bundle_status = std::filesystem::symlink_status(bundle_path);
  const auto manifest_status = std::filesystem::symlink_status(manifest_path);
  const auto model_status = std::filesystem::symlink_status(model_path);
  if (!std::filesystem::is_directory(bundle_status) ||
      std::filesystem::is_symlink(bundle_status) ||
      !std::filesystem::is_regular_file(manifest_status) ||
      std::filesystem::is_symlink(manifest_status) ||
      !std::filesystem::is_regular_file(model_status) ||
      std::filesystem::is_symlink(model_status)) {
    throw std::runtime_error("bundle paths must be regular and non-symlinked");
  }

  Json manifest;
  try {
    manifest = Json::parse(ReadManifest(manifest_path));
  } catch (const Json::exception& error) {
    throw std::runtime_error(std::string("cannot parse bundle manifest: ") +
                             error.what());
  }
  RequireExactKeys(manifest,
                   {"schema_version", "candidate_kind", "algorithm_id",
                    "model", "search", "belief_proposal", "rng",
                    "targets", "contracts", "training", "bundle_sha256",
                    "policy_id"},
                   "bundle manifest");
  RequireEqual(manifest.at("schema_version"), kBundleSchemaVersion,
               "bundle schema version does not match");
  RequireEqual(manifest.at("candidate_kind"), kCandidateKind,
               "candidate kind does not match");
  RequireEqual(manifest.at("algorithm_id"), kAlgorithmId,
               "algorithm ID does not match");

  const Json& model = manifest.at("model");
  RequireExactKeys(model,
                   {"file", "sha256", "format", "architecture", "dtype",
                    "information_state_size", "action_count", "output"},
                   "model");
  RequireEqual(model.at("file"), kModelFile, "model file does not match");
  RequireDigest(model.at("sha256"), "model SHA256");
  RequireEqual(model.at("format"), "torchscript",
               "model format does not match");
  if (!model.at("architecture").is_string()) {
    throw std::runtime_error("model architecture is not supported");
  }
  const std::string model_architecture =
      model.at("architecture").get<std::string>();
  if (model_architecture != kDenseModelArchitecture &&
      model_architecture != kAnchoredStructuredModelArchitecture) {
    throw std::runtime_error("model architecture is not supported");
  }
  RequireEqual(model.at("dtype"), "float32", "model dtype does not match");
  RequireEqual(model.at("information_state_size"),
               game::kInformationStateTensorSize,
               "model information state size does not match");
  RequireEqual(model.at("action_count"), game::kNumDistinctActions,
               "model action count does not match");
  RequireEqual(model.at("output"), "masked_policy_logits_actor_value",
               "model output contract does not match");

  const Json& search = manifest.at("search");
  if (!search.is_object() || !search.contains("id") ||
      !search.at("id").is_string()) {
    throw std::runtime_error(
        "search fields do not match the frozen contract");
  }
  const std::string search_contract = search.at("id").get<std::string>();
  if (search_contract == kSearchContract) {
    RequireExactKeys(search,
                     {"id", "belief_worlds", "simulations",
                      "maximum_choice_depth", "c_puct",
                      "proof_transitions_per_root_action", "root_actions",
                      "selection", "search_workers"},
                     "search");
  } else if (search_contract == kHeuristicLeafSearchContract) {
    RequireExactKeys(search,
                     {"id", "belief_worlds", "simulations",
                      "maximum_choice_depth", "c_puct",
                      "proof_transitions_per_root_action", "root_actions",
                      "selection", "search_workers", "leaf_evaluation",
                      "leaf_scale", "neural_actor_value"},
                     "search");
  } else {
    throw std::runtime_error("search contract is not supported");
  }
  RequireEqual(search, ExpectedSearch(search_contract),
               "search contract does not match its frozen definition");

  const Json expected_belief = ExpectedBeliefProposal();
  RequireExactKeys(manifest.at("belief_proposal"),
                   {"id", "boundary", "sampler", "world_limit",
                    "small_domain", "large_domain", "weights", "world_id",
                    "belief_hash", "policy_conditioned", "contract_sha256"},
                   "belief_proposal");
  RequireEqual(manifest.at("belief_proposal"), expected_belief,
               "belief_proposal contract does not match");

  const Json expected_rng = ExpectedRng();
  RequireExactKeys(manifest.at("rng"),
                   {"id", "algorithm", "search_schedule", "belief_lane",
                    "chance_lane", "route_request_id", "root_tie_break",
                    "contract_sha256"},
                   "rng");
  RequireEqual(manifest.at("rng"), expected_rng,
               "rng contract does not match");

  const Json expected_targets = ExpectedTargets();
  RequireExactKeys(manifest.at("targets"),
                   {"id", "demonstration_policy", "self_play_policy",
                    "value", "belief", "contract_sha256"},
                   "targets");
  RequireEqual(manifest.at("targets"), expected_targets,
               "targets contract does not match");

  const Json expected_contracts = ExpectedContracts();
  RequireExactKeys(manifest.at("contracts"),
                   {"state_schema_sha256", "observation_schema_sha256",
                    "action_registry_sha256",
                    "chance_scope_registry_sha256", "material_sha256",
                    "wonder_contract_sha256", "rules_contract_sha256"},
                   "contracts");
  RequireEqual(manifest.at("contracts"), expected_contracts,
               "repository contracts do not match");

  const Json& training = manifest.at("training");
  RequireExactKeys(training,
                   {"generation", "run_seed", "checkpoint_sha256",
                    "training_mix_sha256"},
                   "training");
  const std::uint64_t generation =
      RequireUnsigned(training.at("generation"), "generation", false);
  if (generation > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
    throw std::runtime_error("generation is out of range");
  }
  const std::uint64_t run_seed =
      RequireUnsigned(training.at("run_seed"), "run seed", true);
  RequireDigest(training.at("checkpoint_sha256"), "checkpoint SHA256");
  RequireDigest(training.at("training_mix_sha256"), "training mix SHA256");

  RequireDigest(manifest.at("bundle_sha256"), "bundle SHA256");
  const std::string bundle_sha256 =
      manifest.at("bundle_sha256").get<std::string>();
  Json identity_payload = manifest;
  identity_payload.erase("bundle_sha256");
  identity_payload.erase("policy_id");
  if (Sha256String(identity_payload.dump()) != bundle_sha256) {
    throw std::runtime_error("bundle SHA256 does not match canonical manifest");
  }
  const std::uint64_t policy_id =
      std::stoull(bundle_sha256.substr(0, 16), nullptr, 16);
  if (!manifest.at("policy_id").is_string() ||
      manifest.at("policy_id").get_ref<const std::string&>() !=
          std::to_string(policy_id)) {
    throw std::runtime_error("policy ID does not match bundle SHA256");
  }
  if (Sha256File(model_path) != model.at("sha256").get<std::string>()) {
    throw std::runtime_error("bundle model SHA256 does not match");
  }

  torch::jit::Module module = torch::jit::load(model_path.string(), torch::kCPU);
  module.eval();
  ValidateModelOutput(module);
  std::string runtime_model_transform =
      PrepareModelForRuntime(model_architecture, module);
  ValidateModelOutput(module);
  FrozenPolicyIdentity identity{
      policy_id,
      bundle_sha256,
      std::string(kCandidateKind),
      std::string(kAlgorithmId),
      search_contract,
      std::filesystem::absolute(bundle_path).lexically_normal(),
      static_cast<int>(generation),
      run_seed};
  auto model_route = std::make_shared<TorchScriptInferenceRoute>(
      std::make_shared<torch::jit::Module>(std::move(module)));
  NeuralPolicyContract contract{identity.policy_id, identity.bundle_sha256,
                                identity.algorithm_id,
                                identity.search_contract};
  auto default_game = std::make_unique<NeuralInformationSetSearchGame>(
      NeuralInformationSetSearchGame::Open(
          contract, run_seed, model_route,
          NeuralSearchExecution::kParallelRelease));
  auto impl = std::make_unique<Impl>(Impl{
      std::move(identity), std::move(runtime_model_transform),
      game::kInformationStateTensorSize,
      game::kNumDistinctActions, std::move(model_route),
      std::move(default_game)});
  return FrozenPolicyBundle(std::move(impl));
}

FrozenPolicyBundle::FrozenPolicyBundle(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

FrozenPolicyBundle::FrozenPolicyBundle(FrozenPolicyBundle&&) noexcept = default;
FrozenPolicyBundle& FrozenPolicyBundle::operator=(
    FrozenPolicyBundle&&) noexcept = default;
FrozenPolicyBundle::~FrozenPolicyBundle() = default;

const FrozenPolicyIdentity& FrozenPolicyBundle::identity() const noexcept {
  return impl_->identity;
}

std::string_view FrozenPolicyBundle::runtime_model_transform() const noexcept {
  return impl_->runtime_model_transform;
}

int FrozenPolicyBundle::information_state_size() const noexcept {
  return impl_->information_state_size;
}

int FrozenPolicyBundle::action_count() const noexcept {
  return impl_->action_count;
}

NeuralInformationSetSearchGame FrozenPolicyBundle::OpenGame(
    std::uint64_t game_seed, NeuralSearchExecution execution) const {
  return NeuralInformationSetSearchGame::Open(
      {impl_->identity.policy_id, impl_->identity.bundle_sha256,
       impl_->identity.algorithm_id, impl_->identity.search_contract},
      game_seed, impl_->route, execution);
}

FrozenPolicyDecision FrozenPolicyBundle::Decide(
    const game::DuelState& state) {
  return impl_->default_game->Decide(state);
}

}  // namespace duel::ai
