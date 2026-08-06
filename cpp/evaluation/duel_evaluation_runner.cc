#include <ATen/Parallel.h>
#include <ATen/Context.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/script.h>

#include <sys/resource.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "cpp/ai/frozen_policy_bundle.h"
#include "cpp/ai/unix_neural_inference_route.h"
#include "cpp/bots/duel_bots.h"
#include "cpp/evaluation/protocol.h"
#include "cpp/game/seven_wonders_duel.h"
#include "cpp/testing/duel_fixture_builder.h"
#include "cpp/testing/duel_subgame_fixtures.h"
#include "open_spiel/spiel.h"

namespace {

namespace game = open_spiel::seven_wonders_duel;
namespace protocol = ::duel::evaluation;
namespace testing = open_spiel::seven_wonders_duel::testing;
using Json = nlohmann::json;

constexpr std::string_view kSeatRouterContractId =
    "seat-routed-neural-search-v1";
constexpr std::string_view kSeatRouterBundleSha256 =
    "e5fb8e711029520f0492be1b2d6c0843b4031f57cb1229053a1d04b27d14e761";
constexpr std::string_view kSeatZeroBundleSha256 =
    "41be5a08402cdf405d767783c6a3d121e88610ecbbfa5d937db8c601f0d0a776";
constexpr std::string_view kSeatOneBundleSha256 =
    "379e5110f1fef15de86e98b5ef74858ff290784328536360b6e23a13798972ec";
constexpr std::string_view kRapidV11ReportSha256 =
    "a7104a27ff33858a1df27404d83d842980e6ec0ab563cc09fd41d0d293a1a9e6";
constexpr std::string_view kRapidV11CandidateLockSha256 =
    "41ac46c72d8ec8653750496cce885cd016bcfb0324ea5fadff78c22493dec4e4";
constexpr std::string_view kAgeRouterContractId =
    "public-age-routed-neural-onestep-v1";
constexpr std::string_view kAgeRouterBundleSha256 =
    "f485cbf549c98fe3cce007be9936cdeaaa69c1c046e05e46268fcc16ff8b32e4";
constexpr std::string_view kAgeRouterEarlyBundleSha256 =
    "a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31";
constexpr std::string_view kAgeRouterOneStepPolicyHash =
    "770259415840d80e";
constexpr std::string_view kRapidV6ReportSha256 =
    "acd6987a73f41f34f4eb6c52284bdcbceaebd22de2f95c5450c5d0854c52c113";
constexpr std::string_view kRapidV7ReportSha256 =
    "2d1125ab39f3b4008c64a633a42eb8e8c17c0548840d6ddd9b35832bdf643db1";
constexpr std::string_view kAgeBoundaryReportSha256 =
    "069df7239f07422fab59978d215e3399e3656b1433597061b9b8d64da809532c";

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

Json ReadJsonFile(const std::filesystem::path& path,
                  std::string_view description) {
  std::ifstream source(path);
  if (!source) {
    throw std::runtime_error("cannot read " + std::string(description));
  }
  try {
    return Json::parse(source);
  } catch (const Json::exception& error) {
    throw std::runtime_error("cannot parse " + std::string(description) +
                             ": " + error.what());
  }
}

void RequireExactJsonKeys(const Json& value,
                          std::initializer_list<std::string_view> keys,
                          std::string_view description) {
  if (!value.is_object() || value.size() != keys.size()) {
    throw std::runtime_error(std::string(description) +
                             " fields do not match");
  }
  for (std::string_view key : keys) {
    if (!value.contains(key)) {
      throw std::runtime_error(std::string(description) +
                               " fields do not match");
    }
  }
}

std::string RequireDigest(const Json& value, std::string_view description) {
  if (!value.is_string()) {
    throw std::runtime_error(std::string(description) + " is not a SHA256");
  }
  const std::string digest = value.get<std::string>();
  if (digest.size() != 64 ||
      !std::all_of(digest.begin(), digest.end(), [](unsigned char character) {
        return std::isdigit(character) ||
               (character >= 'a' && character <= 'f');
      })) {
    throw std::runtime_error(std::string(description) + " is not a SHA256");
  }
  return digest;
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

  static Policy Scripted(std::uint64_t policy_id,
                         const std::string& path,
                         std::optional<std::string> policy_hash) {
    return Policy(policy_id, path, Kind::kScripted, path, std::nullopt,
                  std::nullopt, std::move(policy_hash));
  }

  static Policy ScriptedLogits(std::uint64_t policy_id,
                               const std::string& path,
                               std::optional<std::string> policy_hash) {
    return Policy(policy_id, path, Kind::kScriptedLogits, path, std::nullopt,
                  std::nullopt, std::move(policy_hash));
  }

  static Policy Frozen(const std::string& path) {
    const std::filesystem::path root(path);
    const Json header = ReadJsonFile(root / "manifest.json", "policy manifest");
    if (header.is_object() &&
        header.value("contract_id", "") == kSeatRouterContractId) {
      return SeatRoutedFrozen(root, header);
    }
    if (header.is_object() &&
        header.value("contract_id", "") == kAgeRouterContractId) {
      return AgeRoutedFrozen(root, header);
    }
    duel::ai::FrozenPolicyBundle bundle =
        duel::ai::FrozenPolicyBundle::Open(path);
    const duel::ai::FrozenPolicyIdentity identity = bundle.identity();
    Policy policy(identity.policy_id, identity.bundle_path.string(),
                  Kind::kFrozen, std::nullopt, identity.bundle_sha256,
                  std::nullopt, identity.bundle_sha256);
    policy.bundle_.emplace(std::move(bundle));
    return policy;
  }

  static Policy SeatRoutedFrozen(const std::filesystem::path& root,
                                 const Json& manifest) {
    const auto root_status = std::filesystem::symlink_status(root);
    const auto manifest_status =
        std::filesystem::symlink_status(root / "manifest.json");
    if (!std::filesystem::is_directory(root_status) ||
        std::filesystem::is_symlink(root_status) ||
        !std::filesystem::is_regular_file(manifest_status) ||
        std::filesystem::is_symlink(manifest_status)) {
      throw std::runtime_error(
          "seat router paths must be regular and non-symlinked");
    }
    RequireExactJsonKeys(
        manifest,
        {"contract_id", "schema_version", "candidate_kind", "routing",
         "children", "source", "bundle_sha256", "policy_id"},
        "seat router manifest");
    if (manifest.at("contract_id") != kSeatRouterContractId ||
        manifest.at("schema_version") != 1 ||
        manifest.at("candidate_kind") !=
            "neural_search_deterministic" ||
        manifest.at("routing") != "absolute-acting-seat-v1") {
      throw std::runtime_error("seat router contract differs");
    }
    const Json& children = manifest.at("children");
    RequireExactJsonKeys(children, {"0", "1"}, "seat router children");
    constexpr std::array<std::string_view, 2> directories{"seat-0",
                                                          "seat-1"};
    std::array<std::string, 2> child_hashes;
    std::array<std::unique_ptr<duel::ai::FrozenPolicyBundle>, 2> bundles;
    for (std::size_t seat = 0; seat < bundles.size(); ++seat) {
      const std::string key = std::to_string(seat);
      const Json& child = children.at(key);
      RequireExactJsonKeys(child, {"directory", "bundle_sha256"},
                           "seat router child");
      if (!child.at("directory").is_string() ||
          child.at("directory").get<std::string>() != directories[seat]) {
        throw std::runtime_error("seat router child directory differs");
      }
      child_hashes[seat] =
          RequireDigest(child.at("bundle_sha256"), "child bundle SHA256");
      duel::ai::FrozenPolicyBundle bundle = duel::ai::FrozenPolicyBundle::Open(
          root / std::string(directories[seat]));
      if (bundle.identity().bundle_sha256 != child_hashes[seat]) {
        throw std::runtime_error("seat router child bundle differs");
      }
      bundles[seat] =
          std::make_unique<duel::ai::FrozenPolicyBundle>(std::move(bundle));
    }
    if (child_hashes[0] == child_hashes[1]) {
      throw std::runtime_error("seat router children must differ");
    }
    if (child_hashes[0] != kSeatZeroBundleSha256 ||
        child_hashes[1] != kSeatOneBundleSha256) {
      throw std::runtime_error("seat router frozen child identity differs");
    }
    const Json& source = manifest.at("source");
    RequireExactJsonKeys(
        source,
        {"rapid_v11_report_sha256", "rapid_v11_candidate_lock_sha256"},
        "seat router source");
    const std::string report_hash =
        RequireDigest(source.at("rapid_v11_report_sha256"),
                      "Rapid v11 report SHA256");
    const std::string lock_hash = RequireDigest(
        source.at("rapid_v11_candidate_lock_sha256"),
        "Rapid v11 candidate lock SHA256");
    if (report_hash != kRapidV11ReportSha256 ||
        lock_hash != kRapidV11CandidateLockSha256) {
      throw std::runtime_error("seat router frozen source identity differs");
    }
    const std::string policy_hash =
        RequireDigest(manifest.at("bundle_sha256"), "router bundle SHA256");
    Json identity_payload = manifest;
    identity_payload.erase("bundle_sha256");
    identity_payload.erase("policy_id");
    if (duel::ai::CanonicalSha256(identity_payload.dump()) != policy_hash ||
        policy_hash != kSeatRouterBundleSha256) {
      throw std::runtime_error("seat router bundle SHA256 differs");
    }
    if (!manifest.at("policy_id").is_string()) {
      throw std::runtime_error("seat router policy ID is invalid");
    }
    const std::string policy_id_text =
        manifest.at("policy_id").get<std::string>();
    std::size_t consumed = 0;
    std::uint64_t policy_id = 0;
    try {
      policy_id = std::stoull(policy_id_text, &consumed, 10);
    } catch (const std::exception&) {
      throw std::runtime_error("seat router policy ID is invalid");
    }
    if (consumed != policy_id_text.size() ||
        policy_id != std::stoull(policy_hash.substr(0, 16), nullptr, 16)) {
      throw std::runtime_error("seat router policy ID differs");
    }
    Policy policy(
        policy_id, std::filesystem::absolute(root).lexically_normal().string(),
        Kind::kSeatRoutedFrozen, std::nullopt, policy_hash, std::nullopt,
        policy_hash);
    policy.seat_bundles_ = std::move(bundles);
    return policy;
  }

  static Policy AgeRoutedFrozen(const std::filesystem::path& root,
                                const Json& manifest) {
    const auto root_status = std::filesystem::symlink_status(root);
    const auto manifest_status =
        std::filesystem::symlink_status(root / "manifest.json");
    if (!std::filesystem::is_directory(root_status) ||
        std::filesystem::is_symlink(root_status) ||
        !std::filesystem::is_regular_file(manifest_status) ||
        std::filesystem::is_symlink(manifest_status)) {
      throw std::runtime_error(
          "age router paths must be regular and non-symlinked");
    }
    RequireExactJsonKeys(
        manifest,
        {"contract_id", "schema_version", "candidate_kind", "routing",
         "children", "source", "bundle_sha256", "policy_id"},
        "age router manifest");
    if (manifest.at("contract_id") != kAgeRouterContractId ||
        manifest.at("schema_version") != 1 ||
        manifest.at("candidate_kind") !=
            "neural_search_deterministic") {
      throw std::runtime_error("age router contract differs");
    }
    const Json& routing = manifest.at("routing");
    RequireExactJsonKeys(
        routing, {"id", "early_age_max", "late_age", "public_source"},
        "age router routing");
    if (routing.at("id") != "public-duel-age-v1" ||
        routing.at("early_age_max") != 2 ||
        routing.at("late_age") != 3 ||
        routing.at("public_source") != "DuelState::Age()") {
      throw std::runtime_error("age router routing differs");
    }
    const Json& children = manifest.at("children");
    RequireExactJsonKeys(children, {"early", "late"},
                         "age router children");
    const Json& early = children.at("early");
    RequireExactJsonKeys(early, {"directory", "bundle_sha256"},
                         "age router early child");
    if (!early.at("directory").is_string() ||
        early.at("directory") != "early-neural") {
      throw std::runtime_error("age router early child directory differs");
    }
    const std::string early_hash =
        RequireDigest(early.at("bundle_sha256"), "early bundle SHA256");
    if (early_hash != kAgeRouterEarlyBundleSha256) {
      throw std::runtime_error("age router early child identity differs");
    }
    duel::ai::FrozenPolicyBundle early_bundle =
        duel::ai::FrozenPolicyBundle::Open(root / "early-neural");
    if (early_bundle.identity().bundle_sha256 != early_hash) {
      throw std::runtime_error("age router copied early child differs");
    }
    const Json& late = children.at("late");
    RequireExactJsonKeys(late, {"policy", "policy_hash"},
                         "age router late child");
    if (late.at("policy") != "one_step:v1" ||
        late.at("policy_hash") != kAgeRouterOneStepPolicyHash ||
        game::OneStepPolicyHash() != kAgeRouterOneStepPolicyHash) {
      throw std::runtime_error("age router late child differs");
    }
    const Json& source = manifest.at("source");
    RequireExactJsonKeys(
        source,
        {"rapid_v6_report_sha256", "rapid_v7_report_sha256",
         "age_boundary_report_sha256"},
        "age router source");
    if (RequireDigest(source.at("rapid_v6_report_sha256"),
                      "Rapid v6 report SHA256") != kRapidV6ReportSha256 ||
        RequireDigest(source.at("rapid_v7_report_sha256"),
                      "Rapid v7 report SHA256") != kRapidV7ReportSha256 ||
        RequireDigest(source.at("age_boundary_report_sha256"),
                      "age boundary report SHA256") !=
            kAgeBoundaryReportSha256) {
      throw std::runtime_error("age router frozen source identity differs");
    }
    const std::string policy_hash =
        RequireDigest(manifest.at("bundle_sha256"),
                      "age router bundle SHA256");
    Json identity_payload = manifest;
    identity_payload.erase("bundle_sha256");
    identity_payload.erase("policy_id");
    if (duel::ai::CanonicalSha256(identity_payload.dump()) != policy_hash ||
        policy_hash != kAgeRouterBundleSha256) {
      throw std::runtime_error("age router bundle SHA256 differs");
    }
    if (!manifest.at("policy_id").is_string()) {
      throw std::runtime_error("age router policy ID is invalid");
    }
    const std::string policy_id_text =
        manifest.at("policy_id").get<std::string>();
    std::size_t consumed = 0;
    std::uint64_t policy_id = 0;
    try {
      policy_id = std::stoull(policy_id_text, &consumed, 10);
    } catch (const std::exception&) {
      throw std::runtime_error("age router policy ID is invalid");
    }
    if (consumed != policy_id_text.size() ||
        policy_id != std::stoull(policy_hash.substr(0, 16), nullptr, 16)) {
      throw std::runtime_error("age router policy ID differs");
    }
    Policy policy(
        policy_id, std::filesystem::absolute(root).lexically_normal().string(),
        Kind::kAgeRoutedFrozen, std::nullopt, policy_hash, std::nullopt,
        policy_hash);
    policy.bundle_.emplace(std::move(early_bundle));
    policy.bot_ = std::make_unique<game::OneStepBot>();
    return policy;
  }

  duel::ai::FrozenPolicyDecision FrozenDecisionForContract(
      const game::DuelState& state, int seat, std::uint64_t root_seed) {
    if (kind_ != Kind::kFrozen && kind_ != Kind::kSeatRoutedFrozen &&
        kind_ != Kind::kAgeRoutedFrozen) {
      throw std::logic_error("policy is not a frozen search policy");
    }
    if (kind_ == Kind::kAgeRoutedFrozen) {
      return AgeRoutedDecision(state, seat, root_seed);
    }
    return SearchGame(seat, root_seed).Decide(state);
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
      return protocol::PolicyKind::kBuiltinDeterministic;
    case Kind::kScripted:
      return protocol::PolicyKind::kTorchscriptStochastic;
    case Kind::kScriptedLogits:
      return protocol::PolicyKind::kTorchscriptLogitsStochastic;
    case Kind::kFrozen:
    case Kind::kSeatRoutedFrozen:
    case Kind::kAgeRoutedFrozen:
      return protocol::PolicyKind::kNeuralSearchDeterministic;
    }
    throw std::logic_error("unknown policy kind");
  }

  std::string_view kind() const {
    return protocol::PolicyRuntimeContract(protocol_kind()).name;
  }

  bool is_calibration() const { return kind_ == Kind::kIsmcts; }

  void BeginGame(std::uint64_t root_seed) {
    if (kind_ != Kind::kFrozen && kind_ != Kind::kSeatRoutedFrozen &&
        kind_ != Kind::kAgeRoutedFrozen) {
      return;
    }
    search_game_.reset();
    routed_seat_.reset();
    last_public_age_.reset();
    search_game_seed_ = root_seed;
    if (kind_ == Kind::kFrozen || kind_ == Kind::kAgeRoutedFrozen) {
      if (!bundle_) throw std::logic_error("frozen policy bundle is absent");
      search_game_.emplace(bundle_->OpenGame(
          root_seed, duel::ai::NeuralSearchExecution::kParallelRelease));
    } else if (!seat_bundles_[0] || !seat_bundles_[1]) {
      throw std::logic_error("seat router child bundle is absent");
    }
  }

  void EndGame() {
    search_game_.reset();
    search_game_seed_.reset();
    routed_seat_.reset();
    last_public_age_.reset();
  }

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
    if (kind_ == Kind::kFrozen || kind_ == Kind::kSeatRoutedFrozen ||
        kind_ == Kind::kAgeRoutedFrozen) {
      const auto* duel_state = dynamic_cast<const game::DuelState*>(&state);
      if (!duel_state || timing.information_state_ns || timing.inference_ns ||
          !trace) {
        throw std::logic_error("frozen policy state is invalid");
      }
      const duel::ai::FrozenPolicyDecision decision =
          FrozenDecisionForContract(*duel_state, seat, root_seed);
      Json verbose;
      try {
        verbose = Json::parse(decision.trace);
      } catch (const Json::exception&) {
        throw std::runtime_error("frozen policy trace is invalid JSON");
      }
      if (!verbose.is_object() || !verbose.contains("action") ||
          !verbose.at("action").is_number_integer() ||
          verbose.at("action").get<open_spiel::Action>() !=
              decision.action) {
        throw std::runtime_error("frozen policy trace action is invalid");
      }
      if (!std::binary_search(legal_actions.begin(), legal_actions.end(),
                              decision.action)) {
        throw std::runtime_error("frozen policy returned an illegal action");
      }
      *trace = protocol::StableTraceAppend(
          *trace, protocol::CanonicalTraceRecord(
                      decision_index, std::move(verbose)));
      timing.decision_ns.push_back(
          std::chrono::duration_cast<std::chrono::nanoseconds>(
              std::chrono::steady_clock::now() - decision_started)
              .count());
      return decision.action;
    }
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
      if (kind_ == Kind::kScriptedLogits) {
        std::vector<double> logits;
        logits.reserve(game::kNumDistinctActions);
        for (int action = 0; action < game::kNumDistinctActions; ++action) {
          logits.push_back(all_probabilities[0][action].item<double>());
        }
        probabilities =
            protocol::MaskedLogitsToProbabilities(logits, legal);
      } else {
        probabilities.reserve(legal_actions.size());
        for (int action = 0; action < game::kNumDistinctActions; ++action) {
          const double probability =
              all_probabilities[0][action].item<double>();
          if (!legal[action] && probability != 0.0) {
            throw std::runtime_error(
                "TorchScript policy has illegal probability");
          }
          if (legal[action]) probabilities.push_back(probability);
        }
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
    kScripted,
    kScriptedLogits,
    kFrozen,
    kSeatRoutedFrozen,
    kAgeRoutedFrozen,
  };

  duel::ai::FrozenPolicyDecision AgeRoutedDecision(
      const game::DuelState& state, int seat, std::uint64_t root_seed) {
    if (state.IsTerminal() || state.IsChanceNode() ||
        seat != state.CurrentPlayer() || seat < 0 || seat > 1) {
      throw std::logic_error(
          "age router requires the acting player decision seat");
    }
    const int public_age = state.Age();
    if (public_age < 0 || public_age > 3 ||
        (last_public_age_ && public_age < *last_public_age_)) {
      throw std::logic_error("age router public age is invalid");
    }
    last_public_age_ = public_age;

    duel::ai::FrozenPolicyDecision child;
    std::string_view route;
    if (public_age <= 2) {
      child = SearchGame(seat, root_seed).Decide(state);
      route = "early-neural";
    } else {
      if (!bot_) throw std::logic_error("age router OneStep child is absent");
      auto [action, trace] = bot_->StepVerbose(state);
      child = {action, {}, std::move(trace)};
      route = "late-one-step";
    }
    Json child_trace;
    try {
      child_trace = Json::parse(child.trace);
    } catch (const Json::exception&) {
      throw std::runtime_error("age router child trace is invalid JSON");
    }
    if (!child_trace.is_object() ||
        child_trace.value("action", open_spiel::kInvalidAction) !=
            child.action) {
      throw std::runtime_error("age router child trace action differs");
    }
    const std::string expected_child_hash =
        public_age <= 2 ? std::string(kAgeRouterEarlyBundleSha256)
                        : std::string(kAgeRouterOneStepPolicyHash);
    if (child_trace.value("policy_hash", "") != expected_child_hash) {
      throw std::runtime_error("age router child trace identity differs");
    }
    Json outer_trace{
        {"action", child.action},
        {"child_trace", std::move(child_trace)},
        {"public_age", public_age},
        {"route", route},
        {"router_contract", kAgeRouterContractId},
        {"router_policy_hash", kAgeRouterBundleSha256},
    };
    return {child.action, std::move(child.root_actions), outer_trace.dump()};
  }

  duel::ai::NeuralInformationSetSearchGame& SearchGame(
      int seat, std::uint64_t root_seed) {
    if (kind_ == Kind::kFrozen || kind_ == Kind::kAgeRoutedFrozen) {
      if (!bundle_) throw std::logic_error("frozen policy bundle is absent");
      if (!search_game_ || search_game_seed_ != root_seed) {
        BeginGame(root_seed);
      }
      return *search_game_;
    }
    if (kind_ != Kind::kSeatRoutedFrozen || seat < 0 || seat > 1) {
      throw std::logic_error("seat router requires absolute seat 0 or 1");
    }
    if (!seat_bundles_[seat]) {
      throw std::logic_error("seat router child bundle is absent");
    }
    if (!search_game_ || search_game_seed_ != root_seed ||
        routed_seat_ != seat) {
      search_game_.emplace(seat_bundles_[seat]->OpenGame(
          root_seed, duel::ai::NeuralSearchExecution::kParallelRelease));
      search_game_seed_ = root_seed;
      routed_seat_ = seat;
    }
    return *search_game_;
  }

  Policy(std::uint64_t policy_id, std::string token, Kind kind,
         const std::optional<std::string>& path,
         std::optional<std::string> contract_hash,
         std::optional<std::string> canonical_bytes,
         std::optional<std::string> policy_hash = std::nullopt)
      : policy_id_(policy_id), token_(std::move(token)),
        policy_hash_(policy_hash.value_or(HexId(policy_id))), kind_(kind),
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
  std::optional<duel::ai::FrozenPolicyBundle> bundle_;
  std::array<std::unique_ptr<duel::ai::FrozenPolicyBundle>, 2> seat_bundles_;
  std::optional<duel::ai::NeuralInformationSetSearchGame> search_game_;
  std::optional<std::uint64_t> search_game_seed_;
  std::optional<int> routed_seat_;
  std::optional<int> last_public_age_;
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
  if (value == "rapid-trend")
    return protocol::EvaluationSet::kRapidTrend;
  if (value == "rapid-confirmation")
    return protocol::EvaluationSet::kRapidConfirmation;
  if (value == "learner-ablation-v1-screen")
    return protocol::EvaluationSet::kLearnerAblationV1Screen;
  if (value == "learner-ablation-v1-confirmation")
    return protocol::EvaluationSet::kLearnerAblationV1Confirmation;
  if (value == "learner-ablation-v2-screen")
    return protocol::EvaluationSet::kLearnerAblationV2Screen;
  if (value == "learner-ablation-v2-confirmation")
    return protocol::EvaluationSet::kLearnerAblationV2Confirmation;
  if (value == "learner-replication-v1")
    return protocol::EvaluationSet::kLearnerReplicationV1;
  if (value == "learner-recovery-v1-screen")
    return protocol::EvaluationSet::kLearnerRecoveryV1Screen;
  if (value == "learner-recovery-v1-confirmation")
    return protocol::EvaluationSet::kLearnerRecoveryV1Confirmation;
  if (value == "learner-recovery-v2-screen")
    return protocol::EvaluationSet::kLearnerRecoveryV2Screen;
  if (value == "learner-recovery-v2-confirmation")
    return protocol::EvaluationSet::kLearnerRecoveryV2Confirmation;
  if (value == "learner-multigeneration-v1-confirmation")
    return protocol::EvaluationSet::kLearnerMultigenerationV1Confirmation;
  if (value == "learner-multigeneration-v2-confirmation")
    return protocol::EvaluationSet::kLearnerMultigenerationV2Confirmation;
  if (value == "learner-multigeneration-replication-v1")
    return protocol::EvaluationSet::kLearnerMultigenerationReplicationV1;
  if (value == "learner-success-conditioning-v1-screen")
    return protocol::EvaluationSet::kLearnerSuccessConditioningV1Screen;
  if (value == "learner-success-conditioning-v1-confirmation")
    return protocol::EvaluationSet::kLearnerSuccessConditioningV1Confirmation;
  if (value == "learner-one-step-dagger-v1-screen")
    return protocol::EvaluationSet::kLearnerOneStepDaggerV1Screen;
  if (value == "learner-one-step-dagger-v1-confirmation")
    return protocol::EvaluationSet::kLearnerOneStepDaggerV1Confirmation;
  if (value == "learner-one-step-crossfit-v1-screen")
    return protocol::EvaluationSet::kLearnerOneStepCrossfitV1Screen;
  if (value == "learner-one-step-crossfit-v1-confirmation")
    return protocol::EvaluationSet::kLearnerOneStepCrossfitV1Confirmation;
  if (value == "learner-one-step-halfstep-v1-screen")
    return protocol::EvaluationSet::kLearnerOneStepHalfstepV1Screen;
  if (value == "learner-one-step-halfstep-v1-confirmation")
    return protocol::EvaluationSet::kLearnerOneStepHalfstepV1Confirmation;
  if (value == "learner-seat-router-v1-screen")
    return protocol::EvaluationSet::kLearnerSeatRouterV1Screen;
  if (value == "learner-seat-router-v1-confirmation")
    return protocol::EvaluationSet::kLearnerSeatRouterV1Confirmation;
  if (value == "learner-residual-composition-v1-screen")
    return protocol::EvaluationSet::kLearnerResidualCompositionV1Screen;
  if (value == "learner-residual-composition-v1-confirmation")
    return protocol::EvaluationSet::kLearnerResidualCompositionV1Confirmation;
  if (value == "learner-neural-prior-heuristic-leaf-v1-screen")
    return protocol::EvaluationSet::kLearnerNeuralPriorHeuristicLeafV1Screen;
  if (value == "learner-neural-prior-heuristic-leaf-v1-confirmation")
    return protocol::EvaluationSet::kLearnerNeuralPriorHeuristicLeafV1Confirmation;
  if (value == "learner-one-step-preference-v1-screen")
    return protocol::EvaluationSet::kLearnerOneStepPreferenceV1Screen;
  if (value == "learner-one-step-preference-v1-confirmation")
    return protocol::EvaluationSet::kLearnerOneStepPreferenceV1Confirmation;
  if (value == "learner-one-step-preference-v1-replication")
    return protocol::EvaluationSet::kLearnerOneStepPreferenceV1Replication;
  if (value == "learner-public-age-router-v1-screen")
    return protocol::EvaluationSet::kLearnerPublicAgeRouterV1Screen;
  if (value == "learner-public-age-router-v1-confirmation")
    return protocol::EvaluationSet::kLearnerPublicAgeRouterV1Confirmation;
  if (value == "learner-public-age-router-v1-replication")
    return protocol::EvaluationSet::kLearnerPublicAgeRouterV1Replication;
  if (value == "learner-anchored-structured-v1-screen")
    return protocol::EvaluationSet::kLearnerAnchoredStructuredV1Screen;
  if (value == "learner-anchored-structured-v1-confirmation")
    return protocol::EvaluationSet::kLearnerAnchoredStructuredV1Confirmation;
  if (value == "learner-anchored-structured-v1-replication")
    return protocol::EvaluationSet::kLearnerAnchoredStructuredV1Replication;
  if (value == "learner-anchored-frozen-v1-screen")
    return protocol::EvaluationSet::kLearnerAnchoredFrozenV1Screen;
  if (value == "learner-anchored-frozen-v1-confirmation")
    return protocol::EvaluationSet::kLearnerAnchoredFrozenV1Confirmation;
  if (value == "learner-anchored-frozen-v1-replication")
    return protocol::EvaluationSet::kLearnerAnchoredFrozenV1Replication;
  if (value == "learner-anchored-runtime-frozen-v1-screen")
    return protocol::EvaluationSet::kLearnerAnchoredRuntimeFrozenV1Screen;
  if (value == "learner-anchored-runtime-frozen-v1-confirmation")
    return protocol::EvaluationSet::kLearnerAnchoredRuntimeFrozenV1Confirmation;
  if (value == "learner-anchored-runtime-frozen-v1-replication")
    return protocol::EvaluationSet::kLearnerAnchoredRuntimeFrozenV1Replication;
  if (value == "learner-population-crossplay-v1-development")
    return protocol::EvaluationSet::kLearnerPopulationCrossplayV1Development;
  if (value == "learner-population-crossplay-v1-confirmation")
    return protocol::EvaluationSet::kLearnerPopulationCrossplayV1Confirmation;
  if (value == "learner-regularized-pg-v1-calibration")
    return protocol::EvaluationSet::kLearnerRegularizedPgV1Calibration;
  if (value == "learner-regularized-pg-v1-development")
    return protocol::EvaluationSet::kLearnerRegularizedPgV1Development;
  if (value == "selection")
    return protocol::EvaluationSet::kSelection;
  if (value == "neural-validation")
    return protocol::EvaluationSet::kNeuralValidation;
  if (value == "test-v1")
    return protocol::EvaluationSet::kTestV1;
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
  case protocol::EvaluationSet::kRapidTrend:
    return "rapid-trend";
  case protocol::EvaluationSet::kRapidConfirmation:
    return "rapid-confirmation";
  case protocol::EvaluationSet::kLearnerAblationV1Screen:
    return "learner-ablation-v1-screen";
  case protocol::EvaluationSet::kLearnerAblationV1Confirmation:
    return "learner-ablation-v1-confirmation";
  case protocol::EvaluationSet::kLearnerAblationV2Screen:
    return "learner-ablation-v2-screen";
  case protocol::EvaluationSet::kLearnerAblationV2Confirmation:
    return "learner-ablation-v2-confirmation";
  case protocol::EvaluationSet::kLearnerReplicationV1:
    return "learner-replication-v1";
  case protocol::EvaluationSet::kLearnerRecoveryV1Screen:
    return "learner-recovery-v1-screen";
  case protocol::EvaluationSet::kLearnerRecoveryV1Confirmation:
    return "learner-recovery-v1-confirmation";
  case protocol::EvaluationSet::kLearnerRecoveryV2Screen:
    return "learner-recovery-v2-screen";
  case protocol::EvaluationSet::kLearnerRecoveryV2Confirmation:
    return "learner-recovery-v2-confirmation";
  case protocol::EvaluationSet::kLearnerMultigenerationV1Confirmation:
    return "learner-multigeneration-v1-confirmation";
  case protocol::EvaluationSet::kLearnerMultigenerationV2Confirmation:
    return "learner-multigeneration-v2-confirmation";
  case protocol::EvaluationSet::kLearnerMultigenerationReplicationV1:
    return "learner-multigeneration-replication-v1";
  case protocol::EvaluationSet::kLearnerSuccessConditioningV1Screen:
    return "learner-success-conditioning-v1-screen";
  case protocol::EvaluationSet::kLearnerSuccessConditioningV1Confirmation:
    return "learner-success-conditioning-v1-confirmation";
  case protocol::EvaluationSet::kLearnerOneStepDaggerV1Screen:
    return "learner-one-step-dagger-v1-screen";
  case protocol::EvaluationSet::kLearnerOneStepDaggerV1Confirmation:
    return "learner-one-step-dagger-v1-confirmation";
  case protocol::EvaluationSet::kLearnerOneStepCrossfitV1Screen:
    return "learner-one-step-crossfit-v1-screen";
  case protocol::EvaluationSet::kLearnerOneStepCrossfitV1Confirmation:
    return "learner-one-step-crossfit-v1-confirmation";
  case protocol::EvaluationSet::kLearnerOneStepHalfstepV1Screen:
    return "learner-one-step-halfstep-v1-screen";
  case protocol::EvaluationSet::kLearnerOneStepHalfstepV1Confirmation:
    return "learner-one-step-halfstep-v1-confirmation";
  case protocol::EvaluationSet::kLearnerSeatRouterV1Screen:
    return "learner-seat-router-v1-screen";
  case protocol::EvaluationSet::kLearnerSeatRouterV1Confirmation:
    return "learner-seat-router-v1-confirmation";
  case protocol::EvaluationSet::kLearnerResidualCompositionV1Screen:
    return "learner-residual-composition-v1-screen";
  case protocol::EvaluationSet::kLearnerResidualCompositionV1Confirmation:
    return "learner-residual-composition-v1-confirmation";
  case protocol::EvaluationSet::kLearnerNeuralPriorHeuristicLeafV1Screen:
    return "learner-neural-prior-heuristic-leaf-v1-screen";
  case protocol::EvaluationSet::kLearnerNeuralPriorHeuristicLeafV1Confirmation:
    return "learner-neural-prior-heuristic-leaf-v1-confirmation";
  case protocol::EvaluationSet::kLearnerOneStepPreferenceV1Screen:
    return "learner-one-step-preference-v1-screen";
  case protocol::EvaluationSet::kLearnerOneStepPreferenceV1Confirmation:
    return "learner-one-step-preference-v1-confirmation";
  case protocol::EvaluationSet::kLearnerOneStepPreferenceV1Replication:
    return "learner-one-step-preference-v1-replication";
  case protocol::EvaluationSet::kLearnerPublicAgeRouterV1Screen:
    return "learner-public-age-router-v1-screen";
  case protocol::EvaluationSet::kLearnerPublicAgeRouterV1Confirmation:
    return "learner-public-age-router-v1-confirmation";
  case protocol::EvaluationSet::kLearnerPublicAgeRouterV1Replication:
    return "learner-public-age-router-v1-replication";
  case protocol::EvaluationSet::kLearnerAnchoredStructuredV1Screen:
    return "learner-anchored-structured-v1-screen";
  case protocol::EvaluationSet::kLearnerAnchoredStructuredV1Confirmation:
    return "learner-anchored-structured-v1-confirmation";
  case protocol::EvaluationSet::kLearnerAnchoredStructuredV1Replication:
    return "learner-anchored-structured-v1-replication";
  case protocol::EvaluationSet::kLearnerAnchoredFrozenV1Screen:
    return "learner-anchored-frozen-v1-screen";
  case protocol::EvaluationSet::kLearnerAnchoredFrozenV1Confirmation:
    return "learner-anchored-frozen-v1-confirmation";
  case protocol::EvaluationSet::kLearnerAnchoredFrozenV1Replication:
    return "learner-anchored-frozen-v1-replication";
  case protocol::EvaluationSet::kLearnerAnchoredRuntimeFrozenV1Screen:
    return "learner-anchored-runtime-frozen-v1-screen";
  case protocol::EvaluationSet::kLearnerAnchoredRuntimeFrozenV1Confirmation:
    return "learner-anchored-runtime-frozen-v1-confirmation";
  case protocol::EvaluationSet::kLearnerAnchoredRuntimeFrozenV1Replication:
    return "learner-anchored-runtime-frozen-v1-replication";
  case protocol::EvaluationSet::kLearnerPopulationCrossplayV1Development:
    return "learner-population-crossplay-v1-development";
  case protocol::EvaluationSet::kLearnerPopulationCrossplayV1Confirmation:
    return "learner-population-crossplay-v1-confirmation";
  case protocol::EvaluationSet::kLearnerRegularizedPgV1Calibration:
    return "learner-regularized-pg-v1-calibration";
  case protocol::EvaluationSet::kLearnerRegularizedPgV1Development:
    return "learner-regularized-pg-v1-development";
  case protocol::EvaluationSet::kSelection:
    return "selection";
  case protocol::EvaluationSet::kNeuralValidation:
    return "neural-validation";
  case protocol::EvaluationSet::kTestV1:
    return "test-v1";
  }
  throw std::invalid_argument("unknown evaluation set");
}

Policy LoadPolicy(const std::map<std::string, std::string>& arguments,
                  const std::string& name) {
  const std::string* value_text = Optional(arguments, name);
  const std::string* logits_text = Optional(arguments, name + "-logits");
  const std::string* bundle_text = Optional(arguments, name + "-bundle");
  const int policy_inputs = static_cast<int>(value_text != nullptr) +
                            static_cast<int>(logits_text != nullptr) +
                            static_cast<int>(bundle_text != nullptr);
  if (policy_inputs != 1) {
    throw std::invalid_argument(
        "exactly one of --" + name + ", --" + name + "-logits, or --" +
        name + "-bundle is required");
  }
  const std::string* id_text = Optional(arguments, name + "-id");
  const std::string* hash_text = Optional(arguments, name + "-hash");
  if (bundle_text) {
    Policy policy = Policy::Frozen(*bundle_text);
    if (id_text && ParseUint64(*id_text, name + " ID") != policy.id()) {
      throw std::invalid_argument(
          name + " ID does not match frozen policy bundle");
    }
    if (hash_text && *hash_text != policy.hash()) {
      throw std::invalid_argument(
          name + " hash does not match frozen policy bundle");
    }
    return policy;
  }
  const std::string& value = logits_text ? *logits_text : *value_text;
  const auto check_builtin_id =
      [&](std::uint64_t expected) {
        if (id_text &&
            ParseUint64(*id_text, name + " ID") != expected) {
          throw std::invalid_argument(
              name + " ID does not match built-in policy");
        }
      };
  if (!logits_text) {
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
  const std::uint64_t policy_id = ParseUint64(*id_text, name + " ID");
  const std::optional<std::string> policy_hash =
      hash_text ? std::optional<std::string>(*hash_text) : std::nullopt;
  return logits_text ? Policy::ScriptedLogits(policy_id, value, policy_hash)
                     : Policy::Scripted(policy_id, value, policy_hash);
}

void ValidatePolicyDomain(const Policy& policy, protocol::EvaluationSet set) {
  const bool calibration_set =
      set == protocol::EvaluationSet::kDevelopment ||
      set == protocol::EvaluationSet::kTune ||
      set == protocol::EvaluationSet::kHoldout;
  if (policy.is_calibration() && !calibration_set) {
    throw std::invalid_argument("ISMCTS calibration policies accept "
                                "Development/Tune/Holdout roots only");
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

constexpr int kRapidV34BatchSize = 256;
constexpr std::string_view kRapidV34RolloutInputContract =
    "rapid-v34-terminal-rollout-input-v1";
constexpr std::string_view kRapidV34RolloutOutputContract =
    "rapid-v34-terminal-rollout-output-v1";

struct RapidV34Trajectory {
  std::unique_ptr<open_spiel::State> state;
  std::size_t root_index;
  std::size_t action_index;
  std::size_t quantile_index;
  open_spiel::Player root_actor;
  std::uint32_t generation;
  std::uint32_t pair_index;
  std::uint32_t chance_ordinal = 0;
  std::size_t transitions = 1;
};

void CheckRapidV34History(const RapidV34Trajectory& trajectory,
                         int maximum_history) {
  if (trajectory.transitions > static_cast<std::size_t>(maximum_history) ||
      trajectory.state->History().size() >
          static_cast<std::size_t>(maximum_history)) {
    throw std::runtime_error("Rapid v34 rollout exceeded history bound");
  }
}

void AdvanceRapidV34Chance(RapidV34Trajectory& trajectory,
                           int maximum_history,
                           std::uint64_t& chance_actions) {
  while (trajectory.state->IsChanceNode()) {
    auto* duel_state = dynamic_cast<game::DuelState*>(trajectory.state.get());
    if (!duel_state) {
      throw std::runtime_error("Rapid v34 chance state is not DuelState");
    }
    const std::optional<game::ChanceDescriptor> descriptor =
        duel_state->CurrentChanceDescriptor();
    if (!descriptor || descriptor->sorted_material_ids.empty()) {
      throw std::runtime_error("Rapid v34 chance descriptor is absent");
    }
    open_spiel::ActionsAndProbs outcomes = trajectory.state->ChanceOutcomes();
    std::sort(outcomes.begin(), outcomes.end());
    std::vector<double> probabilities;
    probabilities.reserve(outcomes.size());
    for (const auto& [action, probability] : outcomes) {
      static_cast<void>(action);
      probabilities.push_back(probability);
    }
    const std::uint64_t word = protocol::RapidV34TerminalChanceWord(
        trajectory.generation, trajectory.pair_index,
        static_cast<std::uint32_t>(trajectory.quantile_index),
        trajectory.chance_ordinal,
        static_cast<std::uint32_t>(descriptor->scope),
        descriptor->invocation_index, descriptor->sorted_material_ids);
    const open_spiel::Action action =
        outcomes[protocol::SampleIndex(probabilities,
                                       protocol::UnitInterval(word))]
            .first;
    trajectory.state->ApplyAction(action);
    ++trajectory.chance_ordinal;
    ++trajectory.transitions;
    ++chance_actions;
    CheckRapidV34History(trajectory, maximum_history);
  }
}

Json RunRapidV34TerminalRollout(
    const std::map<std::string, std::string>& arguments) {
  const auto started = std::chrono::steady_clock::now();
  const std::filesystem::path input_path = Required(arguments, "input");
  const std::filesystem::path bundle_path = Required(arguments, "policy-bundle");
  const Json input = ReadJsonFile(input_path, "Rapid v34 rollout input");
  RequireExactJsonKeys(input,
                       {"batch_size", "contract_id", "roots", "run_seed",
                        "schema_version"},
                       "Rapid v34 rollout input");
  if (input.at("contract_id") != kRapidV34RolloutInputContract ||
      input.at("schema_version") != 1 ||
      input.at("run_seed") != protocol::kRapidV34TerminalChanceRunSeed ||
      input.at("batch_size") != kRapidV34BatchSize ||
      !input.at("roots").is_array() || input.at("roots").empty()) {
    throw std::runtime_error("Rapid v34 rollout input contract differs");
  }
  const auto game_instance = open_spiel::LoadGame("seven_wonders_duel");
  const int maximum_history = game_instance->MaxGameLength();
  Json terminal_returns = Json::array();
  Json terminal_reasons = Json::array();
  std::vector<std::unique_ptr<RapidV34Trajectory>> active;
  std::size_t expected_trajectories = 0;
  const Json& roots = input.at("roots");
  for (std::size_t root_index = 0; root_index < roots.size(); ++root_index) {
    const Json& root = roots.at(root_index);
    RequireExactJsonKeys(
        root,
        {"actions", "generation", "pair_index", "root_actor",
         "root_index", "worlds"},
        "Rapid v34 rollout root");
    const std::uint32_t generation = root.at("generation");
    const std::uint32_t pair_index = root.at("pair_index");
    const open_spiel::Player root_actor = root.at("root_actor");
    const std::vector<open_spiel::Action> actions = root.at("actions");
    const std::vector<std::string> worlds = root.at("worlds");
    if (root.at("root_index") != root_index || generation < 1 ||
        generation > 4 || root_actor < 0 || root_actor > 1 ||
        actions.size() < 2 || !std::is_sorted(actions.begin(), actions.end()) ||
        std::adjacent_find(actions.begin(), actions.end()) != actions.end() ||
        worlds.size() != 4) {
      throw std::runtime_error("Rapid v34 rollout root identity differs");
    }
    Json root_returns = Json::array();
    Json root_reasons = Json::array();
    for (std::size_t action_index = 0; action_index < actions.size();
         ++action_index) {
      root_returns.push_back(Json::array({nullptr, nullptr, nullptr, nullptr}));
      root_reasons.push_back(Json::array({nullptr, nullptr, nullptr, nullptr}));
    }
    terminal_returns.push_back(std::move(root_returns));
    terminal_reasons.push_back(std::move(root_reasons));
    for (std::size_t quantile_index = 0; quantile_index < worlds.size();
         ++quantile_index) {
      std::unique_ptr<open_spiel::State> world =
          game_instance->DeserializeState(worlds[quantile_index]);
      if (!world || world->IsTerminal() || world->IsChanceNode() ||
          world->CurrentPlayer() != root_actor ||
          world->LegalActions() != actions) {
        throw std::runtime_error("Rapid v34 rollout world boundary differs");
      }
      for (std::size_t action_index = 0; action_index < actions.size();
           ++action_index) {
        std::unique_ptr<open_spiel::State> child = world->Clone();
        child->ApplyAction(actions[action_index]);
        active.push_back(std::make_unique<RapidV34Trajectory>(
            RapidV34Trajectory{std::move(child), root_index, action_index,
                               quantile_index, root_actor, generation,
                               pair_index}));
        ++expected_trajectories;
      }
    }
  }

  at::globalContext().setAllowTF32CuBLAS(false);
  at::globalContext().setAllowTF32CuDNN(false);
  at::globalContext().setDeterministicAlgorithms(true, false);
  const torch::Device device(torch::kCUDA, 0);
  torch::jit::Module model =
      torch::jit::load(bundle_path / "policy.ts", device);
  model.eval();
  c10::cuda::CUDACachingAllocator::resetPeakStats(0);
  std::uint64_t inference_batches = 0;
  std::uint64_t inference_rows = 0;
  std::uint64_t policy_decisions = 0;
  std::uint64_t chance_actions = 0;
  std::size_t completed = 0;
  std::size_t maximum_observed_history = 0;
  bool illegal_mask_exact = true;
  bool policy_parity_exact = false;
  while (!active.empty()) {
    std::vector<std::unique_ptr<RapidV34Trajectory>> next;
    next.reserve(active.size());
    for (std::size_t offset = 0; offset < active.size();
         offset += kRapidV34BatchSize) {
      const std::size_t stop =
          std::min(active.size(), offset + kRapidV34BatchSize);
      std::vector<std::size_t> player_indices;
      player_indices.reserve(stop - offset);
      for (std::size_t index = offset; index < stop; ++index) {
        RapidV34Trajectory& trajectory = *active[index];
        AdvanceRapidV34Chance(trajectory, maximum_history, chance_actions);
        maximum_observed_history = std::max(
            maximum_observed_history, trajectory.state->History().size());
        if (trajectory.state->IsTerminal()) {
          const auto* terminal_state =
              dynamic_cast<const game::DuelState*>(trajectory.state.get());
          if (!terminal_state) {
            throw std::runtime_error("Rapid v34 terminal is not DuelState");
          }
          const std::vector<double> returns = trajectory.state->Returns();
          if (returns.size() != 2 || returns[0] != -returns[1] ||
              (returns[trajectory.root_actor] != -1.0 &&
               returns[trajectory.root_actor] != 0.0 &&
               returns[trajectory.root_actor] != 1.0)) {
            throw std::runtime_error("Rapid v34 terminal return differs");
          }
          Json& return_slot = terminal_returns.at(trajectory.root_index)
                                  .at(trajectory.action_index)
                                  .at(trajectory.quantile_index);
          Json& reason_slot = terminal_reasons.at(trajectory.root_index)
                                  .at(trajectory.action_index)
                                  .at(trajectory.quantile_index);
          if (!return_slot.is_null() || !reason_slot.is_null()) {
            throw std::runtime_error("Rapid v34 terminal identity duplicated");
          }
          return_slot = static_cast<int>(returns[trajectory.root_actor]);
          reason_slot = TerminalReasonName(terminal_state->Terminal().reason);
          ++completed;
        } else {
          if (trajectory.state->IsChanceNode()) {
            throw std::runtime_error("Rapid v34 chance did not advance");
          }
          player_indices.push_back(index);
        }
      }
      if (player_indices.empty()) continue;
      torch::Tensor information = torch::empty(
          {kRapidV34BatchSize, game::kInformationStateTensorSize},
          torch::TensorOptions().dtype(torch::kFloat32));
      torch::Tensor legal_mask = torch::zeros(
          {kRapidV34BatchSize, game::kNumDistinctActions},
          torch::TensorOptions().dtype(torch::kBool));
      float* information_data = information.data_ptr<float>();
      bool* legal_data = legal_mask.data_ptr<bool>();
      std::vector<std::vector<open_spiel::Action>> legal_actions;
      legal_actions.reserve(player_indices.size());
      for (std::size_t row = 0; row < player_indices.size(); ++row) {
        RapidV34Trajectory& trajectory = *active[player_indices[row]];
        auto* duel_state =
            dynamic_cast<game::DuelState*>(trajectory.state.get());
        if (!duel_state) {
          throw std::runtime_error("Rapid v34 player state is not DuelState");
        }
        const open_spiel::Player actor = trajectory.state->CurrentPlayer();
        std::vector<open_spiel::Action> legal =
            trajectory.state->LegalActions();
        if (actor < 0 || actor > 1 || legal.empty() ||
            !std::is_sorted(legal.begin(), legal.end()) ||
            legal.front() < 0 ||
            legal.back() >= game::kNumDistinctActions) {
          throw std::runtime_error("Rapid v34 policy boundary differs");
        }
        duel_state->InformationStateTensor(
            actor,
            absl::MakeSpan(
                information_data + row * game::kInformationStateTensorSize,
                game::kInformationStateTensorSize));
        for (open_spiel::Action action : legal) {
          legal_data[row * game::kNumDistinctActions + action] = true;
        }
        legal_actions.push_back(std::move(legal));
      }
      for (std::size_t row = player_indices.size();
           row < kRapidV34BatchSize; ++row) {
        std::memcpy(
            information_data + row * game::kInformationStateTensorSize,
            information_data,
            game::kInformationStateTensorSize * sizeof(float));
        std::memcpy(legal_data + row * game::kNumDistinctActions, legal_data,
                    game::kNumDistinctActions * sizeof(bool));
      }
      const torch::Tensor device_information = information.to(device);
      const torch::Tensor device_legal = legal_mask.to(device);
      torch::NoGradGuard no_grad;
      const torch::jit::IValue output =
          model.forward({device_information, device_legal});
      if (!output.isTuple() || output.toTuple()->elements().size() != 2 ||
          !output.toTuple()->elements()[0].isTensor()) {
        throw std::runtime_error("Rapid v34 policy output differs");
      }
      const torch::Tensor logits = output.toTuple()->elements()[0].toTensor();
      if (inference_batches == 0) {
        const torch::jit::IValue repeated =
            model.forward({device_information, device_legal});
        if (!repeated.isTuple() || repeated.toTuple()->elements().size() != 2 ||
            !repeated.toTuple()->elements()[0].isTensor()) {
          throw std::runtime_error("Rapid v34 policy parity output differs");
        }
        policy_parity_exact = torch::equal(
            logits, repeated.toTuple()->elements()[0].toTensor());
        if (!policy_parity_exact) {
          throw std::runtime_error("Rapid v34 policy parity differs");
        }
      }
      if (logits.scalar_type() != torch::kFloat32 ||
          logits.sizes() !=
              torch::IntArrayRef(
                  {kRapidV34BatchSize, game::kNumDistinctActions}) ||
          !torch::isfinite(logits.masked_select(device_legal)).all().item<bool>()) {
        throw std::runtime_error("Rapid v34 policy legal logits differ");
      }
      const bool batch_mask_exact =
          torch::all(logits.masked_select(~device_legal) == -1000000000.0)
              .item<bool>();
      illegal_mask_exact = illegal_mask_exact && batch_mask_exact;
      if (!batch_mask_exact) {
        throw std::runtime_error("Rapid v34 policy illegal mask differs");
      }
      const torch::Tensor choices =
          torch::argmax(logits, 1).to(torch::kCPU).contiguous();
      const std::int64_t* choice_data = choices.data_ptr<std::int64_t>();
      ++inference_batches;
      inference_rows += player_indices.size();
      for (std::size_t row = 0; row < player_indices.size(); ++row) {
        const std::size_t index = player_indices[row];
        RapidV34Trajectory& trajectory = *active[index];
        const open_spiel::Action action = choice_data[row];
        if (!std::binary_search(legal_actions[row].begin(),
                                legal_actions[row].end(), action)) {
          throw std::runtime_error("Rapid v34 policy argmax is illegal");
        }
        trajectory.state->ApplyAction(action);
        ++trajectory.transitions;
        ++policy_decisions;
        CheckRapidV34History(trajectory, maximum_history);
        next.push_back(std::move(active[index]));
      }
    }
    active = std::move(next);
  }
  if (completed != expected_trajectories) {
    throw std::runtime_error("Rapid v34 rollout result count differs");
  }
  const auto allocator_stats =
      c10::cuda::CUDACachingAllocator::getDeviceStats(0);
  const std::int64_t peak_cuda_bytes =
      allocator_stats
          .allocated_bytes[static_cast<std::size_t>(
              c10::CachingAllocator::StatType::AGGREGATE)]
          .peak;
  rusage usage{};
  if (getrusage(RUSAGE_SELF, &usage) != 0) {
    throw std::runtime_error("cannot read Rapid v34 peak RSS");
  }
  const double elapsed = std::chrono::duration<double>(
                             std::chrono::steady_clock::now() - started)
                             .count();
  return {{"contract_id", kRapidV34RolloutOutputContract},
          {"schema_version", 1},
          {"terminal_returns", std::move(terminal_returns)},
          {"terminal_reasons", std::move(terminal_reasons)},
          {"metrics",
           {{"trajectories", expected_trajectories},
            {"inference_batches", inference_batches},
            {"inference_rows", inference_rows},
            {"policy_decisions", policy_decisions},
            {"chance_actions", chance_actions},
            {"maximum_history", maximum_observed_history},
            {"illegal_mask_exact", illegal_mask_exact},
            {"policy_parity_exact", policy_parity_exact},
            {"fixed_batch_size", kRapidV34BatchSize},
            {"actor_value_read", false},
            {"elapsed_seconds", elapsed},
            {"peak_cuda_bytes", peak_cuda_bytes},
            {"peak_rss_kib", usage.ru_maxrss}}}};
}

constexpr int kRapidV36WorkerThreads = 20;
constexpr int kRapidV36OneStepDecisionLimit = 4;
constexpr std::string_view kRapidV36RolloutInputContract =
    "rapid-v36-onestep-prefix-terminal-rollout-input-v1";
constexpr std::string_view kRapidV36RolloutOutputContract =
    "rapid-v36-onestep-prefix-terminal-rollout-output-v1";
constexpr int kRapidV37OneStepDecisionLimit = 2;
constexpr std::string_view kRapidV37RolloutInputContract =
    "rapid-v37-two-onestep-prefix-terminal-rollout-input-v1";
constexpr std::string_view kRapidV37RolloutOutputContract =
    "rapid-v37-two-onestep-prefix-terminal-rollout-output-v1";
constexpr int kRapidV39WorldSupport = 16;
constexpr std::string_view kRapidV39RolloutInputContract =
    "rapid-v39-late-full-onestep-terminal-rollout-input-v1";
constexpr std::string_view kRapidV39RolloutOutputContract =
    "rapid-v39-late-full-onestep-terminal-rollout-output-v1";

struct RapidV36World {
  std::string serialization;
  std::vector<open_spiel::Action> legal_actions;
  std::size_t root_index;
  std::size_t quantile_index;
  open_spiel::Player root_actor;
  std::uint32_t generation;
  std::uint32_t pair_index;
};

struct RapidV36Job {
  std::size_t world_index;
  std::size_t action_index;
  open_spiel::Action action;
};

struct RapidV36Result {
  int terminal_return = 0;
  std::string terminal_reason;
  std::uint64_t teacher_trace_hash = protocol::StableTraceStart();
  std::uint64_t onestep_decisions = 0;
  std::uint64_t parent_policy_decisions = 0;
  std::uint64_t chance_actions = 0;
  std::size_t maximum_history = 0;
  std::uint32_t chance_ordinal = 0;
  std::size_t transitions = 1;
  std::unique_ptr<open_spiel::State> state;
  bool completed = false;
};

void CompleteRapidV36Result(RapidV36Result& result,
                            open_spiel::Player root_actor) {
  const auto* terminal_state =
      result.state
          ? dynamic_cast<const game::DuelState*>(result.state.get())
          : nullptr;
  const std::vector<double> returns =
      result.state ? result.state->Returns() : std::vector<double>{};
  if (!terminal_state || !result.state->IsTerminal() ||
      returns.size() != 2 || returns[0] != -returns[1] ||
      (returns[root_actor] != -1.0 && returns[root_actor] != 0.0 &&
       returns[root_actor] != 1.0)) {
    throw std::runtime_error("Rapid v36 terminal return differs");
  }
  result.terminal_return = static_cast<int>(returns[root_actor]);
  result.terminal_reason =
      TerminalReasonName(terminal_state->Terminal().reason);
  result.maximum_history =
      std::max(result.maximum_history, result.state->History().size());
  result.state.reset();
  result.completed = true;
}

void CheckRapidV36History(const open_spiel::State& state,
                          std::size_t transitions, int maximum_game_length,
                          int maximum_history_length) {
  if (transitions > static_cast<std::size_t>(maximum_game_length) ||
      state.History().size() >
          static_cast<std::size_t>(maximum_history_length)) {
    throw std::runtime_error("Rapid v36 rollout exceeded history bound");
  }
}

void AdvanceRapidV36Chance(open_spiel::State& state,
                           const RapidV36World& world,
                           std::uint32_t& chance_ordinal,
                           std::size_t& transitions,
                           int maximum_game_length,
                           int maximum_history_length,
                           std::uint64_t& chance_actions) {
  while (state.IsChanceNode()) {
    auto* duel_state = dynamic_cast<game::DuelState*>(&state);
    if (!duel_state) {
      throw std::runtime_error("Rapid v36 chance state is not DuelState");
    }
    const std::optional<game::ChanceDescriptor> descriptor =
        duel_state->CurrentChanceDescriptor();
    if (!descriptor || descriptor->sorted_material_ids.empty()) {
      throw std::runtime_error("Rapid v36 chance descriptor is absent");
    }
    open_spiel::ActionsAndProbs outcomes = state.ChanceOutcomes();
    std::sort(outcomes.begin(), outcomes.end());
    if (outcomes.size() != descriptor->sorted_material_ids.size()) {
      throw std::runtime_error("Rapid v36 chance candidates differ");
    }
    std::vector<double> probabilities;
    probabilities.reserve(outcomes.size());
    for (const auto& [action, probability] : outcomes) {
      static_cast<void>(action);
      probabilities.push_back(probability);
    }
    const std::uint64_t word = protocol::RapidV34TerminalChanceWord(
        world.generation, world.pair_index,
        static_cast<std::uint32_t>(world.quantile_index), chance_ordinal,
        static_cast<std::uint32_t>(descriptor->scope),
        descriptor->invocation_index, descriptor->sorted_material_ids);
    const open_spiel::Action action =
        outcomes[protocol::SampleIndex(probabilities,
                                       protocol::UnitInterval(word))]
            .first;
    state.ApplyAction(action);
    ++chance_ordinal;
    ++transitions;
    ++chance_actions;
    CheckRapidV36History(state, transitions, maximum_game_length,
                         maximum_history_length);
  }
}

Json RunRapidOneStepPrefixTerminalRollout(
    const std::map<std::string, std::string>& arguments,
    std::string_view expected_input_contract,
    std::string_view output_contract, int onestep_decision_limit) {
  const auto started = std::chrono::steady_clock::now();
  const std::filesystem::path input_path = Required(arguments, "input");
  const std::filesystem::path bundle_path = Required(arguments, "policy-bundle");
  const Json input =
      ReadJsonFile(input_path, "Rapid OneStep prefix rollout input");
  RequireExactJsonKeys(input,
                       {"contract_id", "onestep_decision_limit", "roots",
                        "run_seed", "schema_version", "worker_threads"},
                       "Rapid OneStep prefix rollout input");
  if (input.at("contract_id") != expected_input_contract ||
      input.at("schema_version") != 1 ||
      input.at("run_seed") != protocol::kRapidV34TerminalChanceRunSeed ||
      input.at("worker_threads") != kRapidV36WorkerThreads ||
      input.at("onestep_decision_limit") != onestep_decision_limit ||
      !input.at("roots").is_array() || input.at("roots").empty()) {
    throw std::runtime_error(
        "Rapid OneStep prefix rollout input contract differs");
  }
  if (std::thread::hardware_concurrency() < kRapidV36WorkerThreads) {
    throw std::runtime_error("Rapid v36 requires 20 worker CPUs");
  }
  if (game::OneStepPolicyHash() != kAgeRouterOneStepPolicyHash) {
    throw std::runtime_error("Rapid v36 OneStep policy hash differs");
  }

  const auto game_instance = open_spiel::LoadGame("seven_wonders_duel");
  const int maximum_game_length = game_instance->MaxGameLength();
  const int maximum_history_length = game_instance->MaxHistoryLength();
  std::vector<RapidV36World> worlds;
  std::vector<RapidV36Job> jobs;
  std::vector<std::size_t> root_action_counts;
  const Json& roots = input.at("roots");
  root_action_counts.reserve(roots.size());
  for (std::size_t root_index = 0; root_index < roots.size(); ++root_index) {
    const Json& root = roots.at(root_index);
    RequireExactJsonKeys(
        root,
        {"actions", "generation", "pair_index", "root_actor",
         "root_index", "worlds"},
        "Rapid v36 rollout root");
    const std::uint32_t generation = root.at("generation");
    const std::uint32_t pair_index = root.at("pair_index");
    const open_spiel::Player root_actor = root.at("root_actor");
    const std::vector<open_spiel::Action> actions = root.at("actions");
    const std::vector<std::string> serialized_worlds = root.at("worlds");
    if (root.at("root_index") != root_index || generation < 1 ||
        generation > 4 || root_actor < 0 || root_actor > 1 ||
        actions.size() < 2 || !std::is_sorted(actions.begin(), actions.end()) ||
        std::adjacent_find(actions.begin(), actions.end()) != actions.end() ||
        serialized_worlds.size() != 4) {
      throw std::runtime_error("Rapid v36 rollout root identity differs");
    }
    root_action_counts.push_back(actions.size());
    for (std::size_t quantile_index = 0;
         quantile_index < serialized_worlds.size(); ++quantile_index) {
      const std::size_t world_index = worlds.size();
      worlds.push_back(RapidV36World{serialized_worlds[quantile_index], actions,
                                     root_index, quantile_index, root_actor,
                                     generation, pair_index});
      for (std::size_t action_index = 0; action_index < actions.size();
           ++action_index) {
        jobs.push_back(
            RapidV36Job{world_index, action_index, actions[action_index]});
      }
    }
  }
  if (jobs.empty()) {
    throw std::runtime_error("Rapid v36 rollout contains no trajectories");
  }

  std::vector<RapidV36Result> results(jobs.size());
  std::vector<std::exception_ptr> worker_errors(kRapidV36WorkerThreads);
  std::vector<std::thread> workers;
  workers.reserve(kRapidV36WorkerThreads);
  for (int worker_index = 0; worker_index < kRapidV36WorkerThreads;
       ++worker_index) {
    workers.emplace_back([&, worker_index] {
      try {
        game::OneStepBot teacher;
        for (std::size_t job_index = static_cast<std::size_t>(worker_index);
             job_index < jobs.size();
             job_index += kRapidV36WorkerThreads) {
          const RapidV36Job& job = jobs[job_index];
          const RapidV36World& world = worlds[job.world_index];
          std::unique_ptr<open_spiel::State> state =
              game_instance->DeserializeState(world.serialization);
          const std::vector<open_spiel::Action> root_legal =
              state ? state->LegalActions()
                    : std::vector<open_spiel::Action>{};
          if (!state || state->IsTerminal() || state->IsChanceNode() ||
              state->CurrentPlayer() != world.root_actor ||
              root_legal != world.legal_actions ||
              !std::binary_search(root_legal.begin(), root_legal.end(),
                                  job.action)) {
            throw std::runtime_error(
                "Rapid v36 rollout world boundary differs");
          }
          state->ApplyAction(job.action);
          RapidV36Result result;
          result.state = std::move(state);
          CheckRapidV36History(*result.state, result.transitions,
                               maximum_game_length,
                               maximum_history_length);
          while (!result.state->IsTerminal() &&
                 result.onestep_decisions <
                     static_cast<std::uint64_t>(onestep_decision_limit)) {
            AdvanceRapidV36Chance(*result.state, world,
                                  result.chance_ordinal, result.transitions,
                                  maximum_game_length, maximum_history_length,
                                  result.chance_actions);
            result.maximum_history =
                std::max(result.maximum_history,
                         result.state->History().size());
            if (result.state->IsTerminal()) break;
            if (result.state->IsChanceNode() ||
                result.state->CurrentPlayer() < 0 ||
                result.state->CurrentPlayer() > 1) {
              throw std::runtime_error(
                  "Rapid v36 player boundary differs");
            }
            std::vector<open_spiel::Action> legal =
                result.state->LegalActions();
            std::sort(legal.begin(), legal.end());
            if (legal.empty()) {
              throw std::runtime_error("Rapid v36 player has no legal action");
            }
            const auto [action, verbose_text] =
                teacher.StepVerbose(*result.state);
            const Json verbose = Json::parse(verbose_text);
            if (!verbose.is_object() ||
                verbose.value("action", open_spiel::kInvalidAction) != action ||
                verbose.value("policy_hash", "") !=
                    game::OneStepPolicyHash() ||
                !std::binary_search(legal.begin(), legal.end(), action)) {
              throw std::runtime_error(
                  "Rapid v36 OneStep decision differs");
            }
            result.teacher_trace_hash = protocol::StableTraceAppend(
                result.teacher_trace_hash, verbose_text);
            result.state->ApplyAction(action);
            ++result.transitions;
            ++result.onestep_decisions;
            CheckRapidV36History(*result.state, result.transitions,
                                 maximum_game_length,
                                 maximum_history_length);
          }
          if (result.state->IsTerminal()) {
            CompleteRapidV36Result(result, world.root_actor);
          }
          results[job_index] = std::move(result);
        }
      } catch (...) {
        worker_errors[worker_index] = std::current_exception();
      }
    });
  }
  for (std::thread& worker : workers) worker.join();
  for (const std::exception_ptr& error : worker_errors) {
    if (error) std::rethrow_exception(error);
  }

  at::globalContext().setAllowTF32CuBLAS(false);
  at::globalContext().setAllowTF32CuDNN(false);
  at::globalContext().setDeterministicAlgorithms(true, false);
  const torch::Device device(torch::kCUDA, 0);
  torch::jit::Module model =
      torch::jit::load(bundle_path / "policy.ts", device);
  model.eval();
  c10::cuda::CUDACachingAllocator::resetPeakStats(0);
  std::vector<std::size_t> active;
  active.reserve(results.size());
  for (std::size_t index = 0; index < results.size(); ++index) {
    if (!results[index].completed) active.push_back(index);
  }
  if (active.empty()) {
    throw std::runtime_error("Rapid v36 parent continuation is absent");
  }
  std::uint64_t inference_batches = 0;
  std::uint64_t inference_rows = 0;
  bool illegal_mask_exact = true;
  bool parent_policy_parity_exact = false;
  while (!active.empty()) {
    std::vector<std::size_t> next;
    next.reserve(active.size());
    for (std::size_t offset = 0; offset < active.size();
         offset += kRapidV34BatchSize) {
      const std::size_t stop =
          std::min(active.size(), offset + kRapidV34BatchSize);
      std::vector<std::size_t> player_indices;
      player_indices.reserve(stop - offset);
      for (std::size_t position = offset; position < stop; ++position) {
        const std::size_t result_index = active[position];
        RapidV36Result& result = results[result_index];
        const RapidV36World& world =
            worlds[jobs[result_index].world_index];
        AdvanceRapidV36Chance(*result.state, world, result.chance_ordinal,
                              result.transitions, maximum_game_length,
                              maximum_history_length, result.chance_actions);
        result.maximum_history =
            std::max(result.maximum_history, result.state->History().size());
        if (result.state->IsTerminal()) {
          CompleteRapidV36Result(result, world.root_actor);
        } else {
          if (result.state->IsChanceNode()) {
            throw std::runtime_error(
                "Rapid v36 parent chance did not advance");
          }
          player_indices.push_back(result_index);
        }
      }
      if (player_indices.empty()) continue;
      torch::Tensor information = torch::empty(
          {kRapidV34BatchSize, game::kInformationStateTensorSize},
          torch::TensorOptions().dtype(torch::kFloat32));
      torch::Tensor legal_mask = torch::zeros(
          {kRapidV34BatchSize, game::kNumDistinctActions},
          torch::TensorOptions().dtype(torch::kBool));
      float* information_data = information.data_ptr<float>();
      bool* legal_data = legal_mask.data_ptr<bool>();
      std::vector<std::vector<open_spiel::Action>> legal_actions;
      legal_actions.reserve(player_indices.size());
      for (std::size_t row = 0; row < player_indices.size(); ++row) {
        RapidV36Result& result = results[player_indices[row]];
        auto* duel_state =
            dynamic_cast<game::DuelState*>(result.state.get());
        if (!duel_state) {
          throw std::runtime_error(
              "Rapid v36 parent state is not DuelState");
        }
        const open_spiel::Player actor = result.state->CurrentPlayer();
        std::vector<open_spiel::Action> legal =
            result.state->LegalActions();
        if (actor < 0 || actor > 1 || legal.empty() ||
            !std::is_sorted(legal.begin(), legal.end()) || legal.front() < 0 ||
            legal.back() >= game::kNumDistinctActions) {
          throw std::runtime_error(
              "Rapid v36 parent policy boundary differs");
        }
        duel_state->InformationStateTensor(
            actor,
            absl::MakeSpan(
                information_data + row * game::kInformationStateTensorSize,
                game::kInformationStateTensorSize));
        for (open_spiel::Action action : legal) {
          legal_data[row * game::kNumDistinctActions + action] = true;
        }
        legal_actions.push_back(std::move(legal));
      }
      for (std::size_t row = player_indices.size();
           row < kRapidV34BatchSize; ++row) {
        std::memcpy(
            information_data + row * game::kInformationStateTensorSize,
            information_data,
            game::kInformationStateTensorSize * sizeof(float));
        std::memcpy(legal_data + row * game::kNumDistinctActions, legal_data,
                    game::kNumDistinctActions * sizeof(bool));
      }
      const torch::Tensor device_information = information.to(device);
      const torch::Tensor device_legal = legal_mask.to(device);
      torch::NoGradGuard no_grad;
      const torch::jit::IValue output =
          model.forward({device_information, device_legal});
      if (!output.isTuple() || output.toTuple()->elements().size() != 2 ||
          !output.toTuple()->elements()[0].isTensor()) {
        throw std::runtime_error("Rapid v36 parent output differs");
      }
      const torch::Tensor logits = output.toTuple()->elements()[0].toTensor();
      if (inference_batches == 0) {
        const torch::jit::IValue repeated =
            model.forward({device_information, device_legal});
        if (!repeated.isTuple() ||
            repeated.toTuple()->elements().size() != 2 ||
            !repeated.toTuple()->elements()[0].isTensor()) {
          throw std::runtime_error(
              "Rapid v36 parent parity output differs");
        }
        parent_policy_parity_exact = torch::equal(
            logits, repeated.toTuple()->elements()[0].toTensor());
        if (!parent_policy_parity_exact) {
          throw std::runtime_error("Rapid v36 parent parity differs");
        }
      }
      if (logits.scalar_type() != torch::kFloat32 ||
          logits.sizes() !=
              torch::IntArrayRef(
                  {kRapidV34BatchSize, game::kNumDistinctActions}) ||
          !torch::isfinite(logits.masked_select(device_legal))
               .all()
               .item<bool>()) {
        throw std::runtime_error("Rapid v36 parent legal logits differ");
      }
      const bool batch_mask_exact =
          torch::all(logits.masked_select(~device_legal) == -1000000000.0)
              .item<bool>();
      illegal_mask_exact = illegal_mask_exact && batch_mask_exact;
      if (!batch_mask_exact) {
        throw std::runtime_error("Rapid v36 parent illegal mask differs");
      }
      const torch::Tensor choices =
          torch::argmax(logits, 1).to(torch::kCPU).contiguous();
      const std::int64_t* choice_data = choices.data_ptr<std::int64_t>();
      ++inference_batches;
      inference_rows += player_indices.size();
      for (std::size_t row = 0; row < player_indices.size(); ++row) {
        const std::size_t result_index = player_indices[row];
        RapidV36Result& result = results[result_index];
        const open_spiel::Action action = choice_data[row];
        if (!std::binary_search(legal_actions[row].begin(),
                                legal_actions[row].end(), action)) {
          throw std::runtime_error("Rapid v36 parent argmax is illegal");
        }
        result.state->ApplyAction(action);
        ++result.transitions;
        ++result.parent_policy_decisions;
        CheckRapidV36History(*result.state, result.transitions,
                             maximum_game_length, maximum_history_length);
        next.push_back(result_index);
      }
    }
    active = std::move(next);
  }
  if (!parent_policy_parity_exact) {
    throw std::runtime_error("Rapid v36 parent parity was not exercised");
  }
  const auto allocator_stats =
      c10::cuda::CUDACachingAllocator::getDeviceStats(0);
  const std::int64_t peak_cuda_bytes =
      allocator_stats
          .allocated_bytes[static_cast<std::size_t>(
              c10::CachingAllocator::StatType::AGGREGATE)]
          .peak;

  Json terminal_returns = Json::array();
  Json terminal_reasons = Json::array();
  for (std::size_t root_index = 0; root_index < roots.size(); ++root_index) {
    Json root_returns = Json::array();
    Json root_reasons = Json::array();
    for (std::size_t action_index = 0;
         action_index < root_action_counts[root_index]; ++action_index) {
      root_returns.push_back(Json::array({nullptr, nullptr, nullptr, nullptr}));
      root_reasons.push_back(Json::array({nullptr, nullptr, nullptr, nullptr}));
    }
    terminal_returns.push_back(std::move(root_returns));
    terminal_reasons.push_back(std::move(root_reasons));
  }
  std::uint64_t onestep_decisions = 0;
  std::uint64_t parent_policy_decisions = 0;
  std::uint64_t chance_actions = 0;
  std::size_t maximum_observed_history = 0;
  std::uint64_t aggregate_trace_hash = protocol::StableTraceStart();
  for (std::size_t job_index = 0; job_index < jobs.size(); ++job_index) {
    const RapidV36Job& job = jobs[job_index];
    const RapidV36World& world = worlds[job.world_index];
    const RapidV36Result& result = results[job_index];
    if (!result.completed || result.terminal_reason.empty()) {
      throw std::runtime_error("Rapid v36 rollout result is absent");
    }
    Json& return_slot = terminal_returns.at(world.root_index)
                            .at(job.action_index)
                            .at(world.quantile_index);
    Json& reason_slot = terminal_reasons.at(world.root_index)
                            .at(job.action_index)
                            .at(world.quantile_index);
    if (!return_slot.is_null() || !reason_slot.is_null()) {
      throw std::runtime_error("Rapid v36 rollout result is duplicated");
    }
    return_slot = result.terminal_return;
    reason_slot = result.terminal_reason;
    onestep_decisions += result.onestep_decisions;
    parent_policy_decisions += result.parent_policy_decisions;
    chance_actions += result.chance_actions;
    maximum_observed_history =
        std::max(maximum_observed_history, result.maximum_history);
    aggregate_trace_hash = protocol::StableTraceAppend(
        aggregate_trace_hash, HexId(result.teacher_trace_hash));
  }

  rusage usage{};
  if (getrusage(RUSAGE_SELF, &usage) != 0) {
    throw std::runtime_error("cannot read Rapid v36 peak RSS");
  }
  const double elapsed = std::chrono::duration<double>(
                             std::chrono::steady_clock::now() - started)
                             .count();
  return {{"contract_id", output_contract},
          {"schema_version", 1},
          {"terminal_returns", std::move(terminal_returns)},
          {"terminal_reasons", std::move(terminal_reasons)},
          {"metrics",
           {{"trajectories", jobs.size()},
            {"worker_threads", kRapidV36WorkerThreads},
            {"onestep_decision_limit", onestep_decision_limit},
            {"onestep_decisions", onestep_decisions},
            {"parent_policy_decisions", parent_policy_decisions},
            {"parent_inference_batches", inference_batches},
            {"parent_inference_rows", inference_rows},
            {"parent_fixed_batch_size", kRapidV34BatchSize},
            {"parent_illegal_mask_exact", illegal_mask_exact},
            {"parent_policy_parity_exact", parent_policy_parity_exact},
            {"chance_actions", chance_actions},
            {"maximum_history", maximum_observed_history},
            {"teacher_policy_id", game::OneStepPolicyId()},
            {"teacher_policy_hash", std::string(game::OneStepPolicyHash())},
            {"teacher_trace_hash", HexId(aggregate_trace_hash)},
            {"actor_value_read", false},
            {"cuda_used", true},
            {"elapsed_seconds", elapsed},
            {"peak_cuda_bytes", peak_cuda_bytes},
            {"peak_rss_kib", usage.ru_maxrss}}}};
}

void AdvanceRapidV39Chance(open_spiel::State& state,
                           const RapidV36World& world,
                           std::uint32_t& chance_ordinal,
                           std::size_t& transitions,
                           int maximum_game_length,
                           int maximum_history_length,
                           std::uint64_t& chance_actions) {
  while (state.IsChanceNode()) {
    auto* duel_state = dynamic_cast<game::DuelState*>(&state);
    if (!duel_state) {
      throw std::runtime_error("Rapid v39 chance state is not DuelState");
    }
    const std::optional<game::ChanceDescriptor> descriptor =
        duel_state->CurrentChanceDescriptor();
    if (!descriptor || descriptor->sorted_material_ids.empty()) {
      throw std::runtime_error("Rapid v39 chance descriptor is absent");
    }
    open_spiel::ActionsAndProbs outcomes = state.ChanceOutcomes();
    std::sort(outcomes.begin(), outcomes.end());
    if (outcomes.size() != descriptor->sorted_material_ids.size()) {
      throw std::runtime_error("Rapid v39 chance candidates differ");
    }
    std::vector<double> probabilities;
    probabilities.reserve(outcomes.size());
    for (const auto& [action, probability] : outcomes) {
      static_cast<void>(action);
      probabilities.push_back(probability);
    }
    const std::uint64_t word =
        protocol::RapidV39LateFullOneStepChanceWord(
            world.generation, world.pair_index,
            static_cast<std::uint32_t>(world.quantile_index), chance_ordinal,
            static_cast<std::uint32_t>(descriptor->scope),
            descriptor->invocation_index, descriptor->sorted_material_ids);
    const open_spiel::Action action =
        outcomes[protocol::SampleIndex(probabilities,
                                       protocol::UnitInterval(word))]
            .first;
    state.ApplyAction(action);
    ++chance_ordinal;
    ++transitions;
    ++chance_actions;
    if (transitions > static_cast<std::size_t>(maximum_game_length) ||
        state.History().size() >
            static_cast<std::size_t>(maximum_history_length)) {
      throw std::runtime_error("Rapid v39 rollout exceeded history bound");
    }
  }
}

void CompleteRapidV39Result(RapidV36Result& result,
                            open_spiel::Player root_actor) {
  const auto* terminal_state =
      result.state
          ? dynamic_cast<const game::DuelState*>(result.state.get())
          : nullptr;
  const std::vector<double> returns =
      result.state ? result.state->Returns() : std::vector<double>{};
  if (!terminal_state || !result.state->IsTerminal() || returns.size() != 2 ||
      returns[0] != -returns[1] ||
      (returns[root_actor] != -1.0 && returns[root_actor] != 0.0 &&
       returns[root_actor] != 1.0)) {
    throw std::runtime_error("Rapid v39 terminal return differs");
  }
  result.terminal_return = static_cast<int>(returns[root_actor]);
  result.terminal_reason =
      TerminalReasonName(terminal_state->Terminal().reason);
  result.maximum_history =
      std::max(result.maximum_history, result.state->History().size());
  result.state.reset();
  result.completed = true;
}

Json RunRapidV39LateFullOneStepTerminalRollout(
    const std::map<std::string, std::string>& arguments) {
  const auto started = std::chrono::steady_clock::now();
  const std::filesystem::path input_path = Required(arguments, "input");
  const Json input = ReadJsonFile(input_path, "Rapid v39 rollout input");
  RequireExactJsonKeys(input,
                       {"contract_id", "roots", "run_seed",
                        "schema_version", "worker_threads",
                        "world_support"},
                       "Rapid v39 rollout input");
  if (input.at("contract_id") != kRapidV39RolloutInputContract ||
      input.at("schema_version") != 1 ||
      input.at("run_seed") !=
          protocol::kRapidV39LateFullOneStepChanceRunSeed ||
      input.at("worker_threads") != kRapidV36WorkerThreads ||
      input.at("world_support") != kRapidV39WorldSupport ||
      !input.at("roots").is_array() || input.at("roots").empty()) {
    throw std::runtime_error("Rapid v39 rollout input contract differs");
  }
  if (std::thread::hardware_concurrency() < kRapidV36WorkerThreads) {
    throw std::runtime_error("Rapid v39 requires 20 worker CPUs");
  }
  if (game::OneStepPolicyHash() != kAgeRouterOneStepPolicyHash) {
    throw std::runtime_error("Rapid v39 OneStep policy hash differs");
  }

  const auto game_instance = open_spiel::LoadGame("seven_wonders_duel");
  const int maximum_game_length = game_instance->MaxGameLength();
  const int maximum_history_length = game_instance->MaxHistoryLength();
  std::vector<RapidV36World> worlds;
  std::vector<RapidV36Job> jobs;
  std::vector<std::size_t> root_action_counts;
  const Json& roots = input.at("roots");
  root_action_counts.reserve(roots.size());
  for (std::size_t root_index = 0; root_index < roots.size(); ++root_index) {
    const Json& root = roots.at(root_index);
    RequireExactJsonKeys(
        root,
        {"actions", "generation", "pair_index", "partition",
         "root_actor", "root_index", "worlds"},
        "Rapid v39 rollout root");
    const std::uint32_t generation = root.at("generation");
    const std::uint32_t pair_index = root.at("pair_index");
    const open_spiel::Player root_actor = root.at("root_actor");
    const std::string partition = root.at("partition");
    const std::vector<open_spiel::Action> actions = root.at("actions");
    const std::vector<std::string> serialized_worlds = root.at("worlds");
    if (root.at("root_index") != root_index || generation < 1 ||
        generation > 4 || root_actor < 0 || root_actor > 1 ||
        (partition != "update" && partition != "control" &&
         partition != "audit") ||
        actions.size() < 2 || !std::is_sorted(actions.begin(), actions.end()) ||
        std::adjacent_find(actions.begin(), actions.end()) != actions.end() ||
        serialized_worlds.size() != kRapidV39WorldSupport ||
        std::unordered_set<std::string>(serialized_worlds.begin(),
                                        serialized_worlds.end())
                .size() != serialized_worlds.size()) {
      throw std::runtime_error("Rapid v39 rollout root identity differs");
    }
    root_action_counts.push_back(actions.size());
    for (std::size_t world_index = 0;
         world_index < serialized_worlds.size(); ++world_index) {
      const std::size_t global_world_index = worlds.size();
      worlds.push_back(RapidV36World{serialized_worlds[world_index], actions,
                                     root_index, world_index, root_actor,
                                     generation, pair_index});
      for (std::size_t action_index = 0; action_index < actions.size();
           ++action_index) {
        jobs.push_back(RapidV36Job{global_world_index, action_index,
                                   actions[action_index]});
      }
    }
  }
  if (jobs.empty()) {
    throw std::runtime_error("Rapid v39 rollout contains no trajectories");
  }

  std::vector<open_spiel::Action> root_teacher_actions(
      worlds.size(), open_spiel::kInvalidAction);
  std::vector<std::uint64_t> root_teacher_traces(
      worlds.size(), protocol::StableTraceStart());
  std::vector<std::exception_ptr> worker_errors(kRapidV36WorkerThreads);
  std::vector<std::thread> workers;
  workers.reserve(kRapidV36WorkerThreads);
  for (int worker_index = 0; worker_index < kRapidV36WorkerThreads;
       ++worker_index) {
    workers.emplace_back([&, worker_index] {
      try {
        game::OneStepBot teacher;
        for (std::size_t world_index = static_cast<std::size_t>(worker_index);
             world_index < worlds.size();
             world_index += kRapidV36WorkerThreads) {
          const RapidV36World& world = worlds[world_index];
          std::unique_ptr<open_spiel::State> state =
              game_instance->DeserializeState(world.serialization);
          if (!state || state->IsTerminal() || state->IsChanceNode() ||
              state->CurrentPlayer() != world.root_actor ||
              state->LegalActions() != world.legal_actions) {
            throw std::runtime_error("Rapid v39 root boundary differs");
          }
          const auto [action, verbose_text] = teacher.StepVerbose(*state);
          const Json verbose = Json::parse(verbose_text);
          if (!verbose.is_object() ||
              verbose.value("action", open_spiel::kInvalidAction) != action ||
              verbose.value("policy_hash", "") != game::OneStepPolicyHash() ||
              !std::binary_search(world.legal_actions.begin(),
                                  world.legal_actions.end(), action)) {
            throw std::runtime_error("Rapid v39 root OneStep differs");
          }
          root_teacher_actions[world_index] = action;
          root_teacher_traces[world_index] = protocol::StableTraceAppend(
              protocol::StableTraceStart(), verbose_text);
        }
      } catch (...) {
        worker_errors[worker_index] = std::current_exception();
      }
    });
  }
  for (std::thread& worker : workers) worker.join();
  for (const std::exception_ptr& error : worker_errors) {
    if (error) std::rethrow_exception(error);
  }

  Json root_onestep_actions = Json::array();
  Json root_onestep_trace_hashes = Json::array();
  std::uint64_t aggregate_root_trace = protocol::StableTraceStart();
  for (std::size_t root_index = 0; root_index < roots.size(); ++root_index) {
    const std::size_t first = root_index * kRapidV39WorldSupport;
    const open_spiel::Action action = root_teacher_actions[first];
    const std::uint64_t trace = root_teacher_traces[first];
    for (std::size_t offset = 1; offset < kRapidV39WorldSupport; ++offset) {
      if (root_teacher_actions[first + offset] != action ||
          root_teacher_traces[first + offset] != trace) {
        throw std::runtime_error(
            "Rapid v39 root OneStep is not information-set invariant");
      }
    }
    root_onestep_actions.push_back(action);
    root_onestep_trace_hashes.push_back(HexId(trace));
    aggregate_root_trace =
        protocol::StableTraceAppend(aggregate_root_trace, HexId(trace));
  }

  std::vector<RapidV36Result> results(jobs.size());
  worker_errors.assign(kRapidV36WorkerThreads, nullptr);
  workers.clear();
  for (int worker_index = 0; worker_index < kRapidV36WorkerThreads;
       ++worker_index) {
    workers.emplace_back([&, worker_index] {
      try {
        game::OneStepBot teacher;
        for (std::size_t job_index = static_cast<std::size_t>(worker_index);
             job_index < jobs.size();
             job_index += kRapidV36WorkerThreads) {
          const RapidV36Job& job = jobs[job_index];
          const RapidV36World& world = worlds[job.world_index];
          std::unique_ptr<open_spiel::State> state =
              game_instance->DeserializeState(world.serialization);
          const std::vector<open_spiel::Action> root_legal =
              state ? state->LegalActions()
                    : std::vector<open_spiel::Action>{};
          if (!state || state->IsTerminal() || state->IsChanceNode() ||
              state->CurrentPlayer() != world.root_actor ||
              root_legal != world.legal_actions ||
              !std::binary_search(root_legal.begin(), root_legal.end(),
                                  job.action)) {
            throw std::runtime_error("Rapid v39 rollout boundary differs");
          }
          state->ApplyAction(job.action);
          RapidV36Result result;
          result.state = std::move(state);
          while (!result.state->IsTerminal()) {
            AdvanceRapidV39Chance(*result.state, world,
                                  result.chance_ordinal, result.transitions,
                                  maximum_game_length, maximum_history_length,
                                  result.chance_actions);
            result.maximum_history =
                std::max(result.maximum_history,
                         result.state->History().size());
            if (result.state->IsTerminal()) break;
            if (result.state->IsChanceNode() ||
                result.state->CurrentPlayer() < 0 ||
                result.state->CurrentPlayer() > 1) {
              throw std::runtime_error("Rapid v39 player boundary differs");
            }
            std::vector<open_spiel::Action> legal =
                result.state->LegalActions();
            std::sort(legal.begin(), legal.end());
            if (legal.empty()) {
              throw std::runtime_error("Rapid v39 player has no legal action");
            }
            const auto [action, verbose_text] =
                teacher.StepVerbose(*result.state);
            const Json verbose = Json::parse(verbose_text);
            if (!verbose.is_object() ||
                verbose.value("action", open_spiel::kInvalidAction) != action ||
                verbose.value("policy_hash", "") !=
                    game::OneStepPolicyHash() ||
                !std::binary_search(legal.begin(), legal.end(), action)) {
              throw std::runtime_error("Rapid v39 OneStep decision differs");
            }
            result.teacher_trace_hash = protocol::StableTraceAppend(
                result.teacher_trace_hash, verbose_text);
            result.state->ApplyAction(action);
            ++result.transitions;
            ++result.onestep_decisions;
            if (result.transitions >
                    static_cast<std::size_t>(maximum_game_length) ||
                result.state->History().size() >
                    static_cast<std::size_t>(maximum_history_length)) {
              throw std::runtime_error(
                  "Rapid v39 rollout exceeded history bound");
            }
          }
          CompleteRapidV39Result(result, world.root_actor);
          results[job_index] = std::move(result);
        }
      } catch (...) {
        worker_errors[worker_index] = std::current_exception();
      }
    });
  }
  for (std::thread& worker : workers) worker.join();
  for (const std::exception_ptr& error : worker_errors) {
    if (error) std::rethrow_exception(error);
  }

  Json terminal_returns = Json::array();
  Json terminal_reasons = Json::array();
  for (std::size_t root_index = 0; root_index < roots.size(); ++root_index) {
    Json root_returns = Json::array();
    Json root_reasons = Json::array();
    for (std::size_t action_index = 0;
         action_index < root_action_counts[root_index]; ++action_index) {
      Json action_returns = Json::array();
      Json action_reasons = Json::array();
      for (int world_index = 0; world_index < kRapidV39WorldSupport;
           ++world_index) {
        action_returns.push_back(nullptr);
        action_reasons.push_back(nullptr);
      }
      root_returns.push_back(std::move(action_returns));
      root_reasons.push_back(std::move(action_reasons));
    }
    terminal_returns.push_back(std::move(root_returns));
    terminal_reasons.push_back(std::move(root_reasons));
  }

  std::uint64_t continuation_onestep_decisions = 0;
  std::uint64_t chance_actions = 0;
  std::size_t maximum_observed_history = 0;
  std::uint64_t aggregate_trace_hash = protocol::StableTraceStart();
  for (std::size_t job_index = 0; job_index < jobs.size(); ++job_index) {
    const RapidV36Job& job = jobs[job_index];
    const RapidV36World& world = worlds[job.world_index];
    const RapidV36Result& result = results[job_index];
    if (!result.completed || result.terminal_reason.empty()) {
      throw std::runtime_error("Rapid v39 rollout result is absent");
    }
    Json& return_slot = terminal_returns.at(world.root_index)
                            .at(job.action_index)
                            .at(world.quantile_index);
    Json& reason_slot = terminal_reasons.at(world.root_index)
                            .at(job.action_index)
                            .at(world.quantile_index);
    if (!return_slot.is_null() || !reason_slot.is_null()) {
      throw std::runtime_error("Rapid v39 rollout result is duplicated");
    }
    return_slot = result.terminal_return;
    reason_slot = result.terminal_reason;
    continuation_onestep_decisions += result.onestep_decisions;
    chance_actions += result.chance_actions;
    maximum_observed_history =
        std::max(maximum_observed_history, result.maximum_history);
    aggregate_trace_hash = protocol::StableTraceAppend(
        aggregate_trace_hash, HexId(result.teacher_trace_hash));
  }

  rusage usage{};
  if (getrusage(RUSAGE_SELF, &usage) != 0) {
    throw std::runtime_error("cannot read Rapid v39 peak RSS");
  }
  const double elapsed = std::chrono::duration<double>(
                             std::chrono::steady_clock::now() - started)
                             .count();
  return {
      {"contract_id", kRapidV39RolloutOutputContract},
      {"schema_version", 1},
      {"root_onestep_actions", std::move(root_onestep_actions)},
      {"root_onestep_trace_hashes", std::move(root_onestep_trace_hashes)},
      {"terminal_returns", std::move(terminal_returns)},
      {"terminal_reasons", std::move(terminal_reasons)},
      {"metrics",
       {{"trajectories", jobs.size()},
        {"worker_threads", kRapidV36WorkerThreads},
        {"world_support", kRapidV39WorldSupport},
        {"root_onestep_decisions", worlds.size()},
        {"continuation_onestep_decisions", continuation_onestep_decisions},
        {"chance_actions", chance_actions},
        {"maximum_history", maximum_observed_history},
        {"teacher_policy_id", game::OneStepPolicyId()},
        {"teacher_policy_hash", std::string(game::OneStepPolicyHash())},
        {"root_teacher_trace_hash", HexId(aggregate_root_trace)},
        {"teacher_trace_hash", HexId(aggregate_trace_hash)},
        {"actor_value_read", false},
        {"cuda_used", false},
        {"elapsed_seconds", elapsed},
        {"peak_rss_kib", usage.ru_maxrss}}}};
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
  candidate.BeginGame(root_seed);
  opponent.BeginGame(root_seed);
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
  Json result{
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
  candidate.EndGame();
  opponent.EndGame();
  return result;
}

class WorkerError final : public std::runtime_error {
 public:
  WorkerError(std::string code, std::string message)
      : std::runtime_error(std::move(message)), code(std::move(code)) {}

  std::string code;
};

std::uint64_t ReadUnsigned(const Json& request, const char* field) {
  if (!request.contains(field) || !request.at(field).is_number_unsigned()) {
    throw WorkerError(
        "invalid_request",
        std::string(field) + " must be an unsigned integer");
  }
  return request.at(field).get<std::uint64_t>();
}

game::MaterialKind MaterialKindForDeck(std::string_view deck) {
  if (deck == "wonder") return game::MaterialKind::kWonder;
  if (deck == "building") return game::MaterialKind::kBuilding;
  if (deck == "progress_token") return game::MaterialKind::kProgress;
  if (deck == "divinity") return game::MaterialKind::kDivinity;
  if (deck == "conspiracy") return game::MaterialKind::kConspiracy;
  if (deck == "decree") return game::MaterialKind::kDecree;
  if (deck == "mythology_token") return game::MaterialKind::kMythology;
  if (deck == "offering_token") return game::MaterialKind::kOffering;
  throw WorkerError("replay_mismatch", "unknown chance deck");
}

std::vector<game::MaterialIndex> MaterialIndexes(
    const Json& ids, game::MaterialKind kind) {
  if (!ids.is_array()) {
    throw WorkerError("replay_mismatch",
                      "chance materials must be an array");
  }
  std::vector<game::MaterialIndex> result;
  result.reserve(ids.size());
  for (const Json& id : ids) {
    if (!id.is_number_integer()) {
      throw WorkerError("replay_mismatch",
                        "chance material ID must be an integer");
    }
    const std::int64_t value = id.get<std::int64_t>();
    if (value < 1 || value > 32767) {
      throw WorkerError("replay_mismatch",
                        "chance material ID is out of range");
    }
    const auto index = game::ToMaterialIndex(
        {kind, static_cast<std::int16_t>(value)});
    if (!index) {
      throw WorkerError("replay_mismatch",
                        "chance material ID is out of range");
    }
    result.push_back(*index);
  }
  return result;
}

void ConsumeChance(open_spiel::State& state, const Json& event) {
  auto* duel = dynamic_cast<game::DuelState*>(&state);
  const auto descriptor = duel ? duel->CurrentChanceDescriptor()
                               : std::nullopt;
  if (!descriptor || !event.is_object() ||
      event.value("operation", "") != "shuffle") {
    throw WorkerError("replay_mismatch",
                      "chance event does not match a shuffle node");
  }
  const std::uint64_t scope = ReadUnsigned(event, "semantic_scope_id");
  const std::uint64_t invocation = ReadUnsigned(event, "invocation_index");
  if (scope >= game::kChanceScopeCount ||
      scope != static_cast<std::size_t>(descriptor->scope) ||
      invocation != descriptor->invocation_index) {
    throw WorkerError("replay_mismatch",
                      "chance scope or invocation does not match");
  }
  const auto& definition = game::ChanceScopeRegistry()[scope];
  const Json& event_scope = event.at("scope");
  if (!event_scope.is_object() ||
      event_scope.value("deck", "") != definition.deck ||
      event_scope.value("location", "") != definition.location ||
      event_scope.value("reason", "") != definition.reason) {
    throw WorkerError("replay_mismatch",
                      "chance scope definition does not match");
  }
  const game::MaterialKind kind = MaterialKindForDeck(definition.deck);
  std::vector<game::MaterialIndex> candidates =
      MaterialIndexes(event.at("candidates"), kind);
  std::sort(candidates.begin(), candidates.end());
  if (candidates != descriptor->sorted_material_ids) {
    throw WorkerError("replay_mismatch", "chance candidates do not match");
  }
  std::vector<game::MaterialIndex> outcome =
      MaterialIndexes(event.at("outcome"), kind);
  std::vector<game::MaterialIndex> sorted_outcome = outcome;
  std::sort(sorted_outcome.begin(), sorted_outcome.end());
  if (sorted_outcome != candidates) {
    throw WorkerError("replay_mismatch",
                      "chance outcome is not a candidate permutation");
  }
  for (std::size_t index = 0; index + 1 < outcome.size(); ++index) {
    const auto current = duel->CurrentChanceDescriptor();
    if (!current) {
      throw WorkerError("replay_mismatch", "chance ended before its outcome");
    }
    const auto found = std::find(current->sorted_material_ids.begin(),
                                 current->sorted_material_ids.end(),
                                 outcome[index]);
    if (found == current->sorted_material_ids.end()) {
      throw WorkerError("replay_mismatch",
                        "chance outcome is no longer available");
    }
    state.ApplyAction(found - current->sorted_material_ids.begin());
  }
}

std::unique_ptr<open_spiel::State> Rebuild(
    const Json& request,
    const std::shared_ptr<const open_spiel::Game>& game_instance,
    int ai_seat, std::uint64_t& ai_decision_count) {
  if (!request.is_object() || request.contains("snapshot") ||
      request.value("game_action_registry_version", -1) !=
          game::kGameActionRegistryVersion ||
      request.value("game_action_registry_sha256", "") !=
          game::kGameActionRegistrySha256 ||
      request.value("chance_scope_registry_version", -1) !=
          game::kChanceScopeRegistryVersion ||
      request.value("chance_scope_registry_sha256", "") !=
          game::kChanceScopeRegistrySha256 ||
      !request.contains("chance_tape") ||
      !request.at("chance_tape").is_array() ||
      !request.contains("history") || !request.at("history").is_array()) {
    throw WorkerError("invalid_request",
                      "request contract or registry does not match");
  }
  std::unique_ptr<open_spiel::State> state =
      game_instance->NewInitialState();
  ai_decision_count = 0;
  const Json& tape = request.at("chance_tape");
  std::size_t chance_cursor = 0;
  const auto consume_pending_chance = [&] {
    while (state->IsChanceNode()) {
      if (chance_cursor >= tape.size()) {
        throw WorkerError("replay_mismatch",
                          "chance tape ended before a player node");
      }
      ConsumeChance(*state, tape.at(chance_cursor++));
    }
  };
  for (const Json& item : request.at("history")) {
    consume_pending_chance();
    if (!item.is_string() || state->IsTerminal()) {
      throw WorkerError("replay_mismatch",
                        "canonical history exceeds the game state");
    }
    const std::string canonical = item.get<std::string>();
    const int actor = state->CurrentPlayer();
    if (actor == ai_seat) ++ai_decision_count;
    const std::vector<open_spiel::Action> legal = state->LegalActions();
    const auto found =
        std::find_if(legal.begin(), legal.end(), [&](open_spiel::Action action) {
          return state->ActionToString(actor, action) == canonical;
        });
    if (found == legal.end()) {
      throw WorkerError("replay_mismatch",
                        "canonical history contains an illegal action");
    }
    state->ApplyAction(*found);
  }
  consume_pending_chance();
  if (chance_cursor != tape.size()) {
    throw WorkerError("replay_mismatch",
                      "chance tape contains unused events");
  }
  return state;
}

Json WorkerFailure(const Json& request_id, const std::string& code,
                   const std::string& message) {
  return {{"ok", false},
          {"request_id", request_id},
          {"error", {{"code", code}, {"message", message}}}};
}

struct WorkerDecision {
  open_spiel::Action action;
  Json action_ids;
  Json canonical_actions;
  std::size_t legal_action_count;
};

WorkerDecision ChooseWorkerDecision(open_spiel::State& state, Policy& policy,
                                    int seat, std::uint64_t root_seed,
                                    std::uint64_t decision_index) {
  PolicyTiming timing = policy.NewTiming();
  std::optional<std::uint64_t> trace = policy.NewTrace();
  Json action_ids = Json::array();
  Json canonical_actions = Json::array();
  const std::size_t legal_action_count = state.LegalActions().size();
  open_spiel::Action action;
  try {
    action = policy.Choose(state, seat, root_seed, decision_index, timing,
                           trace);
    action_ids.push_back(action);
    canonical_actions.push_back(state.ActionToString(seat, action));
    state.ApplyAction(action);
    if (!state.IsTerminal() && state.CurrentPlayer() == seat) {
      const std::vector<open_spiel::Action> legal = state.LegalActions();
      const bool payment_node = !legal.empty() &&
          std::all_of(legal.begin(), legal.end(), [](open_spiel::Action item) {
            return game::DecodePaymentAction(item).has_value();
          });
      if (payment_node) {
        const open_spiel::Action payment = policy.Choose(
            state, seat, root_seed, decision_index + 1, timing, trace);
        action_ids.push_back(payment);
        canonical_actions.push_back(state.ActionToString(seat, payment));
      }
    }
  } catch (const std::exception& error) {
    throw WorkerError("policy_failed", error.what());
  }
  return {action, std::move(action_ids), std::move(canonical_actions),
          legal_action_count};
}

Json Decide(const Json& request, Policy& policy,
            const std::shared_ptr<const open_spiel::Game>& game_instance) {
  if (!request.contains("request_id") ||
      !request.at("request_id").is_string() ||
      request.at("request_id").get_ref<const std::string&>().empty()) {
    throw WorkerError("invalid_request",
                      "request_id must be a non-empty string");
  }
  const std::uint64_t root_seed = ReadUnsigned(request, "root_seed");
  if (root_seed < 1 || root_seed > 2147483646) {
    throw WorkerError("invalid_request", "root_seed is out of range");
  }
  const std::uint64_t seat = ReadUnsigned(request, "ai_seat");
  if (seat > 1) {
    throw WorkerError("invalid_request", "ai_seat is out of range");
  }
  if (request.contains("validate_only") &&
      !request.at("validate_only").is_boolean()) {
    throw WorkerError("invalid_request", "validate_only must be a boolean");
  }
  if (request.contains("include_legal_actions") &&
      !request.at("include_legal_actions").is_boolean()) {
    throw WorkerError("invalid_request",
                      "include_legal_actions must be a boolean");
  }
  std::uint64_t ai_decision_count = 0;
  std::unique_ptr<open_spiel::State> state =
      Rebuild(request, game_instance, static_cast<int>(seat),
              ai_decision_count);
  const std::uint64_t decision_index = ReadUnsigned(request, "decision_index");
  if (decision_index != ai_decision_count) {
    throw WorkerError("replay_mismatch",
                      "AI decision index does not match replay history");
  }
  if (request.value("validate_only", false)) {
    return {
        {"ok", true},
        {"request_id", request.at("request_id")},
        {"validation",
         {{"terminal", state->IsTerminal()},
          {"actor", state->IsTerminal() ? Json(nullptr)
                                          : Json(state->CurrentPlayer())},
          {"ai_decision_count", ai_decision_count},
          {"history_size", request.at("history").size()},
          {"chance_cursor", request.at("chance_tape").size()}}},
        {"policy_id", std::to_string(policy.id())},
        {"policy_hash", policy.hash()},
        {"policy_token", policy.token()},
    };
  }
  if (state->IsTerminal() ||
      state->CurrentPlayer() != static_cast<int>(seat)) {
    throw WorkerError("not_ai_turn",
                      "rebuilt state is not an AI player node");
  }
  Json legal_actions = Json::array();
  if (request.value("include_legal_actions", false)) {
    for (open_spiel::Action action : state->LegalActions()) {
      legal_actions.push_back(state->ActionToString(seat, action));
    }
  }
  WorkerDecision decision = ChooseWorkerDecision(
      *state, policy, static_cast<int>(seat), root_seed, decision_index);
  Json response = {
      {"ok", true},
      {"request_id", request.at("request_id")},
      {"action_id", decision.action},
      {"canonical_action", decision.canonical_actions.at(0)},
      {"action_ids", std::move(decision.action_ids)},
      {"canonical_actions", std::move(decision.canonical_actions)},
      {"legal_action_count", decision.legal_action_count},
      {"chance_cursor", request.at("chance_tape").size()},
      {"history_size", request.at("history").size()},
      {"policy_id", std::to_string(policy.id())},
      {"policy_hash", policy.hash()},
      {"policy_token", policy.token()},
  };
  if (request.value("include_legal_actions", false)) {
    response["legal_actions"] = std::move(legal_actions);
  }
  return response;
}

int RunServe(const std::map<std::string, std::string>& arguments) {
  std::optional<Policy> policy;
  try {
    policy.emplace(LoadPolicy(arguments, "policy"));
  } catch (const std::exception& error) {
    std::cout << WorkerFailure(nullptr, "policy_unavailable", error.what()).dump()
              << '\n';
    return 1;
  }
  const auto game_instance = open_spiel::LoadGame("seven_wonders_duel");
  std::cout << Json({{"ok", true},
                     {"type", "ready"},
                     {"policy_id", std::to_string(policy->id())},
                     {"policy_hash", policy->hash()},
                     {"policy_token", policy->token()}})
                   .dump()
            << '\n';
  std::cout.flush();
  for (std::string line; std::getline(std::cin, line);) {
    Json request_id = nullptr;
    try {
      const Json request = Json::parse(line);
      if (request.is_object() && request.contains("request_id")) {
        request_id = request.at("request_id");
      }
      std::cout << Decide(request, *policy, game_instance).dump() << '\n';
    } catch (const WorkerError& error) {
      std::cout << WorkerFailure(request_id, error.code, error.what()).dump()
                << '\n';
    } catch (const Json::exception& error) {
      std::cout << WorkerFailure(request_id, "invalid_request", error.what())
                       .dump()
                << '\n';
    } catch (const std::exception& error) {
      std::cout << WorkerFailure(request_id, "internal_error", error.what())
                       .dump()
                << '\n';
    }
    std::cout.flush();
  }
  return 0;
}

Json CheckInformationBoundary(
    const std::map<std::string, std::string>& arguments) {
  Policy policy = LoadPolicy(arguments, "policy");
  const auto game_instance = open_spiel::LoadGame("seven_wonders_duel");
  const std::vector<testing::DuelSubgameFixture> fixtures{
      testing::BuildAgeThreeHiddenBuildingFixture(game_instance),
      testing::BuildPrivateConspiracyFixture(game_instance),
      testing::BuildPantheonPrivateSelectionFixture(game_instance),
      testing::BuildAgoraSenateEndgameFixture(game_instance),
  };
  Json pairs = Json::array();
  for (const testing::DuelSubgameFixture& fixture : fixtures) {
    for (const testing::DuelCounterfactualPair& pair :
         fixture.counterfactuals) {
      std::unique_ptr<game::DuelState> left =
          testing::ReplayFixtureWorld(game_instance, pair.provenance[0]);
      std::unique_ptr<game::DuelState> right =
          testing::ReplayFixtureWorld(game_instance, pair.provenance[1]);
      if (left->CurrentPlayer() != pair.viewer ||
          right->CurrentPlayer() != pair.viewer ||
          left->InformationStateString(pair.viewer) !=
              right->InformationStateString(pair.viewer) ||
          left->InformationStateTensor(pair.viewer) !=
              right->InformationStateTensor(pair.viewer) ||
          left->LegalActions() != right->LegalActions()) {
        throw std::runtime_error(
            fixture.name + " counterfactual policy input differs");
      }
      PolicyTiming left_timing = policy.NewTiming();
      PolicyTiming right_timing = policy.NewTiming();
      std::optional<std::uint64_t> left_trace = policy.NewTrace();
      std::optional<std::uint64_t> right_trace = policy.NewTrace();
      const open_spiel::Action left_action =
          policy.Choose(*left, pair.viewer, 7, 0, left_timing, left_trace);
      const open_spiel::Action right_action =
          policy.Choose(*right, pair.viewer, 7, 0, right_timing, right_trace);
      if (left_action != right_action) {
        throw std::runtime_error(
            fixture.name + " counterfactual policy action differs");
      }
      pairs.push_back({
          {"fixture", fixture.name},
          {"hidden_axis", pair.hidden_axis},
          {"viewer", pair.viewer},
          {"left_action", left_action},
          {"right_action", right_action},
      });
    }
  }
  return {
      {"ok", true},
      {"policy_id", std::to_string(policy.id())},
      {"policy_hash", policy.hash()},
      {"policy_token", policy.token()},
      {"pairs", std::move(pairs)},
  };
}

Json CheckAtomicPayment(
    const std::map<std::string, std::string>& arguments) {
  Policy policy = LoadPolicy(arguments, "policy");
  const auto game_instance = open_spiel::LoadGame("seven_wonders_duel");
  game::GlobalTracks tracks;
  tracks.age = 2;
  tracks.game_start_player = 0;
  tracks.age_start_player = 0;
  const game::MaterialFlags face_up =
      static_cast<game::MaterialFlags>(game::MaterialFlag::kFaceUp);
  const game::MaterialFlags constructed = face_up |
      static_cast<game::MaterialFlags>(game::MaterialFlag::kConstructed);
  testing::DuelFixtureBuilder builder(game_instance);
  builder.SetCurrent({game::NodeKind::kPlayerTurn, 0})
      .SetTracks(tracks)
      .SetTerminal({game::TerminalReason::kNone, open_spiel::kInvalidPlayer})
      .SetCoins(0, 10)
      .SetCoins(1, 10)
      .SetSenate(0, {1, 0, 0, 0, 0, 0}, 11)
      .SetSenate(1, {0, 0, 0, 0, 0, 0}, 12)
      .SetPlacement({game::MaterialKind::kBuilding, 39},
                    {game::Zone::kDraftPool, 2505, -1,
                     game::kKnownToBoth, face_up})
      .SetPlacement({game::MaterialKind::kBuilding, 3},
                    {game::Zone::kPlayerArea, 3, 1,
                     game::kKnownToBoth, constructed})
      .SetPlacement({game::MaterialKind::kProgress, 3},
                    {game::Zone::kPlayerArea, 3, 1,
                     game::kKnownToBoth, face_up})
      .SetPlacement({game::MaterialKind::kDecree, 5},
                    {game::Zone::kBoard, 11, -1,
                     game::kKnownToBoth, face_up});
  std::unique_ptr<game::DuelState> state = builder.Build();
  WorkerDecision decision = ChooseWorkerDecision(*state, policy, 0, 7, 0);
  if (decision.canonical_actions.size() != 2) {
    throw std::runtime_error("fixture policy did not choose atomic payment: " +
                             decision.canonical_actions.dump());
  }
  return {
      {"ok", true},
      {"policy_id", std::to_string(policy.id())},
      {"policy_hash", policy.hash()},
      {"action_ids", std::move(decision.action_ids)},
      {"canonical_actions", std::move(decision.canonical_actions)},
  };
}

Json CheckFrozenPolicyBundle(
    const std::map<std::string, std::string>& arguments) {
  duel::ai::FrozenPolicyBundle bundle =
      duel::ai::FrozenPolicyBundle::Open(Required(arguments, "policy-bundle"));
  const duel::ai::FrozenPolicyIdentity& identity = bundle.identity();
  return {
      {"ok", true},
      {"candidate_kind", identity.candidate_kind},
      {"algorithm_id", identity.algorithm_id},
      {"policy_id", std::to_string(identity.policy_id)},
      {"policy_hash", identity.bundle_sha256},
      {"policy_contract_sha256", identity.bundle_sha256},
      {"policy_token", identity.bundle_path.string()},
      {"search_contract", identity.search_contract},
      {"generation", identity.generation},
      {"run_seed", identity.run_seed},
      {"information_state_size", bundle.information_state_size()},
      {"action_count", bundle.action_count()},
  };
}

Json CheckFrozenPolicyRuntime(
    const std::map<std::string, std::string>& arguments) {
  duel::ai::FrozenPolicyBundle bundle =
      duel::ai::FrozenPolicyBundle::Open(Required(arguments, "policy-bundle"));
  const duel::ai::FrozenPolicyIdentity& identity = bundle.identity();
  return {
      {"ok", true},
      {"policy_id", std::to_string(identity.policy_id)},
      {"policy_hash", identity.bundle_sha256},
      {"runtime_model_transform", bundle.runtime_model_transform()},
  };
}

Json CheckFrozenPolicySearch(
    const std::map<std::string, std::string>& arguments) {
  duel::ai::FrozenPolicyBundle bundle =
      duel::ai::FrozenPolicyBundle::Open(Required(arguments, "policy-bundle"));
  const auto game_instance = open_spiel::LoadGame("seven_wonders_duel");
  const testing::DuelSubgameFixture fixture =
      testing::BuildAgeThreeHiddenBuildingFixture(game_instance);
  if (fixture.counterfactuals.empty()) {
    throw std::runtime_error("bundle search fixture has no counterfactual");
  }
  std::unique_ptr<game::DuelState> state = testing::ReplayFixtureWorld(
      game_instance, fixture.counterfactuals.front().provenance[0]);
  std::vector<open_spiel::Action> legal = state->LegalActions();
  std::sort(legal.begin(), legal.end());
  const duel::ai::FrozenPolicyDecision first = bundle.Decide(*state);
  const duel::ai::FrozenPolicyDecision second = bundle.Decide(*state);
  if (first.action != second.action || first.trace != second.trace) {
    throw std::runtime_error("bundle search decision is not deterministic");
  }
  return {
      {"ok", true},
      {"action", first.action},
      {"legal_actions", std::move(legal)},
      {"trace", Json::parse(first.trace)},
  };
}

Json CheckSeatRouterContract(
    const std::map<std::string, std::string>& arguments) {
  const std::filesystem::path root = std::filesystem::absolute(
      Required(arguments, "policy-bundle")).lexically_normal();
  Policy router = Policy::Frozen(root.string());
  if (router.hash() != kSeatRouterBundleSha256 ||
      router.kind() != "neural_search_deterministic") {
    throw std::runtime_error("seat router policy identity differs");
  }
  std::array<Policy, 2> children{
      Policy::Frozen((root / "seat-0").string()),
      Policy::Frozen((root / "seat-1").string()),
  };
  constexpr std::array<std::string_view, 2> expected_child_hashes{
      kSeatZeroBundleSha256, kSeatOneBundleSha256};
  for (std::size_t seat = 0; seat < children.size(); ++seat) {
    if (children[seat].hash() != expected_child_hashes[seat]) {
      throw std::runtime_error("seat router direct child identity differs");
    }
  }

  const auto game_instance = open_spiel::LoadGame("seven_wonders_duel");
  const testing::DuelSubgameFixture fixture =
      testing::BuildAgeThreeHiddenBuildingFixture(game_instance);
  if (fixture.counterfactuals.empty()) {
    throw std::runtime_error("seat router fixture has no counterfactual");
  }
  std::unique_ptr<game::DuelState> state = testing::ReplayFixtureWorld(
      game_instance, fixture.counterfactuals.front().provenance[0]);
  constexpr std::uint64_t kContractRootSeed = 20260805;
  Json cycles = Json::array();
  std::array<std::optional<std::string>, 2> first_trace_hash;
  std::array<std::optional<std::string>, 2> first_target_hash;
  std::array<std::optional<open_spiel::Action>, 2> first_action;
  for (int cycle = 0; cycle < 2; ++cycle) {
    Json seats = Json::array();
    for (int seat = 0; seat < 2; ++seat) {
      router.BeginGame(kContractRootSeed);
      children[seat].BeginGame(kContractRootSeed);
      const duel::ai::FrozenPolicyDecision routed =
          router.FrozenDecisionForContract(*state, seat, kContractRootSeed);
      const duel::ai::FrozenPolicyDecision direct =
          children[seat].FrozenDecisionForContract(
              *state, seat, kContractRootSeed);
      router.EndGame();
      children[seat].EndGame();
      if (routed.action != direct.action || routed.trace != direct.trace) {
        throw std::runtime_error("seat router route differs from direct child");
      }
      const Json trace = Json::parse(routed.trace);
      if (!trace.is_object() ||
          trace.value("policy_hash", "") != expected_child_hashes[seat] ||
          !trace.contains("root_actions") ||
          !trace.at("root_actions").is_array()) {
        throw std::runtime_error("seat router verbose trace identity differs");
      }
      const std::string trace_hash =
          duel::ai::CanonicalSha256(routed.trace);
      const std::string target_hash =
          duel::ai::CanonicalSha256(trace.at("root_actions").dump());
      if (cycle == 0) {
        first_action[seat] = routed.action;
        first_trace_hash[seat] = trace_hash;
        first_target_hash[seat] = target_hash;
      } else if (first_action[seat] != routed.action ||
                 first_trace_hash[seat] != trace_hash ||
                 first_target_hash[seat] != target_hash) {
        throw std::runtime_error(
            "seat router begin/end reset is not deterministic");
      }
      seats.push_back({
          {"seat", seat},
          {"action", routed.action},
          {"child_policy_hash", expected_child_hashes[seat]},
          {"targets_sha256", target_hash},
          {"verbose_trace_sha256", trace_hash},
          {"verbose_trace", std::move(trace)},
          {"direct_child_exact", true},
      });
    }
    cycles.push_back({{"cycle", cycle}, {"seats", std::move(seats)}});
  }

  Json rejected_seats = Json::array();
  for (int seat : {-1, 2}) {
    bool rejected = false;
    router.BeginGame(kContractRootSeed);
    try {
      static_cast<void>(
          router.FrozenDecisionForContract(*state, seat, kContractRootSeed));
    } catch (const std::logic_error&) {
      rejected = true;
    }
    router.EndGame();
    if (!rejected) {
      throw std::runtime_error("seat router accepted an invalid seat");
    }
    rejected_seats.push_back(seat);
  }
  return {
      {"ok", true},
      {"contract_id", kSeatRouterContractId},
      {"router_policy_id", std::to_string(router.id())},
      {"router_policy_hash", router.hash()},
      {"fixture", fixture.name},
      {"fixture_current_player", state->CurrentPlayer()},
      {"root_seed", kContractRootSeed},
      {"decision_index", 0},
      {"cycles", std::move(cycles)},
      {"invalid_seats_rejected", std::move(rejected_seats)},
      {"begin_end_reset_exact", true},
  };
}

using AgeRouterFixtures =
    std::array<std::array<std::unique_ptr<game::DuelState>, 2>, 4>;

AgeRouterFixtures BuildAgeRouterFixtures(
    const std::shared_ptr<const open_spiel::Game>& game_instance) {
  AgeRouterFixtures fixtures;
  std::unique_ptr<open_spiel::State> state = game_instance->NewInitialState();
  while (!state->IsTerminal()) {
    if (state->History().size() >=
        static_cast<std::size_t>(game_instance->MaxHistoryLength())) {
      throw std::runtime_error("age router fixture exceeded MaxHistoryLength");
    }
    open_spiel::Action action = open_spiel::kInvalidAction;
    if (state->IsChanceNode()) {
      open_spiel::ActionsAndProbs outcomes = state->ChanceOutcomes();
      std::sort(outcomes.begin(), outcomes.end());
      if (outcomes.empty()) {
        throw std::runtime_error("age router fixture chance node is empty");
      }
      action = outcomes.front().first;
    } else {
      const auto& duel_state =
          dynamic_cast<const game::DuelState&>(*state);
      const int public_age = duel_state.Age();
      const int actor = state->CurrentPlayer();
      if (public_age >= 0 && public_age <= 3 && actor >= 0 && actor <= 1 &&
          (public_age == 0 ||
           duel_state.CurrentNodeKind() == game::NodeKind::kPlayerTurn) &&
          !fixtures[public_age][actor]) {
        std::unique_ptr<open_spiel::State> clone = state->Clone();
        auto* typed = dynamic_cast<game::DuelState*>(clone.release());
        if (!typed) {
          throw std::runtime_error("age router fixture clone is not DuelState");
        }
        fixtures[public_age][actor].reset(typed);
      }
      bool complete = true;
      for (int age : {0, 1, 2, 3}) {
        for (int seat = 0; seat < 2; ++seat) {
          complete = complete && static_cast<bool>(fixtures[age][seat]);
        }
      }
      if (complete) return fixtures;

      std::vector<open_spiel::Action> legal = state->LegalActions();
      std::sort(legal.begin(), legal.end());
      if (legal.empty()) {
        throw std::runtime_error("age router fixture player node is empty");
      }
      action = legal.front();
      for (open_spiel::Action candidate : legal) {
        const game::generated::CanonicalAction* canonical =
            game::generated::DecodeAction(candidate);
        if (canonical && canonical->kind ==
                             game::generated::ActionKind::kDiscardBuilding) {
          action = candidate;
          break;
        }
      }
    }
    state->ApplyAction(action);
  }
  throw std::runtime_error(
      "age router deterministic trace did not reach every fixture");
}

Json CheckAgeRouterContract(
    const std::map<std::string, std::string>& arguments) {
  const std::filesystem::path root = std::filesystem::absolute(
      Required(arguments, "policy-bundle")).lexically_normal();
  Policy router = Policy::Frozen(root.string());
  Policy early = Policy::Frozen((root / "early-neural").string());
  game::OneStepBot late;
  if (router.hash() != kAgeRouterBundleSha256 ||
      router.kind() != "neural_search_deterministic" ||
      early.hash() != kAgeRouterEarlyBundleSha256 ||
      game::OneStepPolicyHash() != kAgeRouterOneStepPolicyHash) {
    throw std::runtime_error("age router policy identity differs");
  }

  const auto game_instance = open_spiel::LoadGame("seven_wonders_duel");
  AgeRouterFixtures fixtures = BuildAgeRouterFixtures(game_instance);
  constexpr std::uint64_t kContractRootSeed = 20260805;
  Json cycles = Json::array();
  std::optional<std::string> first_cycle_hash;
  for (int cycle = 0; cycle < 2; ++cycle) {
    Json actors = Json::array();
    for (int actor = 0; actor < 2; ++actor) {
      router.BeginGame(kContractRootSeed);
      early.BeginGame(kContractRootSeed);
      Json steps = Json::array();
      for (int public_age : {0, 1, 2}) {
        const game::DuelState& state = *fixtures[public_age][actor];
        const duel::ai::FrozenPolicyDecision routed =
            router.FrozenDecisionForContract(
                state, actor, kContractRootSeed);
        const duel::ai::FrozenPolicyDecision direct =
            early.FrozenDecisionForContract(
                state, actor, kContractRootSeed);
        const Json outer = Json::parse(routed.trace);
        if (routed.action != direct.action ||
            outer.value("action", open_spiel::kInvalidAction) !=
                direct.action ||
            outer.value("public_age", -1) != public_age ||
            outer.value("route", "") != "early-neural" ||
            outer.value("router_contract", "") != kAgeRouterContractId ||
            outer.value("router_policy_hash", "") !=
                kAgeRouterBundleSha256 ||
            !outer.contains("child_trace") ||
            outer.at("child_trace").dump() != direct.trace) {
          throw std::runtime_error(
              "age router early route differs from direct child");
        }
        steps.push_back({
            {"public_age", public_age},
            {"route", "early-neural"},
            {"action", routed.action},
            {"child_trace_sha256",
             duel::ai::CanonicalSha256(direct.trace)},
            {"outer_trace_sha256",
             duel::ai::CanonicalSha256(routed.trace)},
            {"direct_child_exact", true},
        });
      }
      const game::DuelState& late_state = *fixtures[3][actor];
      const duel::ai::FrozenPolicyDecision routed =
          router.FrozenDecisionForContract(
              late_state, actor, kContractRootSeed);
      const auto [direct_action, direct_trace] =
          late.StepVerbose(late_state);
      const Json outer = Json::parse(routed.trace);
      if (routed.action != direct_action ||
          outer.value("action", open_spiel::kInvalidAction) !=
              direct_action ||
          outer.value("public_age", -1) != 3 ||
          outer.value("route", "") != "late-one-step" ||
          outer.value("router_contract", "") != kAgeRouterContractId ||
          outer.value("router_policy_hash", "") !=
              kAgeRouterBundleSha256 ||
          !outer.contains("child_trace") ||
          outer.at("child_trace").dump() != direct_trace) {
        throw std::runtime_error(
            "age router late route differs from direct child");
      }
      steps.push_back({
          {"public_age", 3},
          {"route", "late-one-step"},
          {"action", routed.action},
          {"child_trace_sha256",
           duel::ai::CanonicalSha256(direct_trace)},
          {"outer_trace_sha256",
           duel::ai::CanonicalSha256(routed.trace)},
          {"direct_child_exact", true},
      });

      bool regression_rejected = false;
      try {
        static_cast<void>(router.FrozenDecisionForContract(
            *fixtures[2][actor], actor, kContractRootSeed));
      } catch (const std::logic_error&) {
        regression_rejected = true;
      }
      router.EndGame();
      early.EndGame();
      if (!regression_rejected) {
        throw std::runtime_error("age router accepted a public age regression");
      }
      actors.push_back({
          {"actor", actor},
          {"steps", std::move(steps)},
          {"public_age_regression_rejected", true},
      });
    }
    const std::string cycle_hash =
        duel::ai::CanonicalSha256(actors.dump());
    if (cycle == 0) {
      first_cycle_hash = cycle_hash;
    } else if (first_cycle_hash != cycle_hash) {
      throw std::runtime_error(
          "age router begin/end reset is not deterministic");
    }
    cycles.push_back({
        {"cycle", cycle},
        {"actors", std::move(actors)},
        {"cycle_sha256", cycle_hash},
    });
  }

  Json invalid_seats = Json::array();
  for (int seat : {-1, 2}) {
    bool rejected = false;
    router.BeginGame(kContractRootSeed);
    try {
      static_cast<void>(router.FrozenDecisionForContract(
          *fixtures[3][0], seat, kContractRootSeed));
    } catch (const std::logic_error&) {
      rejected = true;
    }
    router.EndGame();
    if (!rejected) {
      throw std::runtime_error("age router accepted an invalid seat");
    }
    invalid_seats.push_back(seat);
  }
  return {
      {"ok", true},
      {"contract_id", kAgeRouterContractId},
      {"router_policy_id", std::to_string(router.id())},
      {"router_policy_hash", router.hash()},
      {"early_policy_hash", early.hash()},
      {"late_policy_hash", std::string(game::OneStepPolicyHash())},
      {"root_seed", kContractRootSeed},
      {"cycles", std::move(cycles)},
      {"invalid_seats_rejected", std::move(invalid_seats)},
      {"begin_end_reset_exact", true},
  };
}

Json CheckFrozenPolicyRouteParity(
    const std::map<std::string, std::string>& arguments) {
  duel::ai::FrozenPolicyBundle bundle =
      duel::ai::FrozenPolicyBundle::Open(Required(arguments, "policy-bundle"));
  const auto game_instance = open_spiel::LoadGame("seven_wonders_duel");
  const testing::DuelSubgameFixture fixture =
      testing::BuildAgeThreeHiddenBuildingFixture(game_instance);
  std::unique_ptr<game::DuelState> state = testing::ReplayFixtureWorld(
      game_instance, fixture.counterfactuals.front().provenance[0]);
  duel::ai::NeuralInformationSetSearchGame parallel = bundle.OpenGame(
      20260803, duel::ai::NeuralSearchExecution::kParallelRelease);
  duel::ai::NeuralInformationSetSearchGame sequential = bundle.OpenGame(
      20260803, duel::ai::NeuralSearchExecution::kSequentialTraining);
  const duel::ai::NeuralSearchDecision parallel_decision =
      parallel.Decide(*state);
  const duel::ai::NeuralSearchDecision sequential_decision =
      sequential.Decide(*state);
  if (parallel_decision.action != sequential_decision.action ||
      parallel_decision.trace != sequential_decision.trace ||
      parallel_decision.root_actions.size() != state->LegalActions().size() ||
      sequential_decision.root_actions.size() != state->LegalActions().size()) {
    throw std::runtime_error(
        "parallel release and sequential training search differ");
  }
  const std::uint64_t visits = std::accumulate(
      sequential_decision.root_actions.begin(),
      sequential_decision.root_actions.end(), std::uint64_t{0},
      [](std::uint64_t total, const duel::ai::NeuralRootAction& action) {
        return total + action.visits;
      });
  return {
      {"ok", true},
      {"action", parallel_decision.action},
      {"game_seed", sequential.game_seed()},
      {"parallel_decisions", parallel.decision_count()},
      {"sequential_decisions", sequential.decision_count()},
      {"root_actions", sequential_decision.root_actions.size()},
      {"visits", visits},
      {"trace", Json::parse(sequential_decision.trace)},
  };
}

Json CheckGpuGuideRoute(
    const std::map<std::string, std::string>& arguments) {
  duel::ai::FrozenPolicyBundle bundle =
      duel::ai::FrozenPolicyBundle::Open(Required(arguments, "policy-bundle"));
  const duel::ai::FrozenPolicyIdentity identity = bundle.identity();
  std::shared_ptr<duel::ai::NeuralInferenceRoute> route =
      duel::ai::OpenUnixNeuralInferenceRoute(
          Required(arguments, "inference-socket"));
  duel::ai::NeuralInformationSetSearchGame search =
      duel::ai::NeuralInformationSetSearchGame::Open(
          {identity.policy_id, identity.bundle_sha256,
           identity.algorithm_id, identity.search_contract},
          20260803, std::move(route),
          duel::ai::NeuralSearchExecution::kSequentialTraining);
  const auto game_instance = open_spiel::LoadGame("seven_wonders_duel");
  const testing::DuelSubgameFixture fixture =
      testing::BuildAgeThreeHiddenBuildingFixture(game_instance);
  std::unique_ptr<game::DuelState> state = testing::ReplayFixtureWorld(
      game_instance, fixture.counterfactuals.front().provenance[0]);
  const duel::ai::NeuralSearchDecision decision = search.Decide(*state);
  const std::uint64_t visits = std::accumulate(
      decision.root_actions.begin(), decision.root_actions.end(),
      std::uint64_t{0},
      [](std::uint64_t total, const duel::ai::NeuralRootAction& action) {
        return total + action.visits;
      });
  return {
      {"ok", true},
      {"action", decision.action},
      {"decisions", search.decision_count()},
      {"root_actions", decision.root_actions.size()},
      {"visits", visits},
      {"trace", Json::parse(decision.trace)},
  };
}

open_spiel::Action SampleSelfPlayAction(
    const duel::ai::NeuralSearchDecision& decision,
    std::uint64_t root_seed, int logical_seat, std::uint64_t policy_id,
    std::uint64_t branching_index, double temperature) {
  if (temperature != 1.0 && temperature != 0.25) {
    throw std::invalid_argument("self-play temperature is invalid");
  }
  std::vector<double> probabilities;
  probabilities.reserve(decision.root_actions.size());
  std::uint64_t visits = 0;
  for (const duel::ai::NeuralRootAction& action : decision.root_actions) {
    visits += action.visits;
    probabilities.push_back(
        temperature == 1.0
            ? static_cast<double>(action.visits)
            : std::pow(static_cast<double>(action.visits), 4.0));
  }
  if (visits != 256) {
    throw std::runtime_error("self-play search does not contain 256 visits");
  }
  const double unit = protocol::UnitInterval(protocol::SelfPlayPolicyWord(
      root_seed, logical_seat, policy_id, branching_index));
  return decision.root_actions[
             protocol::SampleIndex(probabilities, unit)]
      .action;
}

Json RunSelfPlayActor(
    const std::map<std::string, std::string>& arguments) {
  const std::uint64_t root_seed =
      ParseUint64(Required(arguments, "root-seed"), "root seed");
  const std::uint64_t seat_swap =
      ParseUint64(Required(arguments, "seat-swap"), "seat swap");
  if (root_seed == 0 || seat_swap > 1) {
    throw std::invalid_argument("self-play root seed or seat swap is invalid");
  }
  const std::filesystem::path output =
      std::filesystem::absolute(Required(arguments, "output"))
          .lexically_normal();
  const std::filesystem::path partial = output.string() + ".partial";
  if (std::filesystem::exists(output) || std::filesystem::exists(partial)) {
    throw std::invalid_argument("self-play output already exists");
  }
  duel::ai::FrozenPolicyBundle bundle =
      duel::ai::FrozenPolicyBundle::Open(Required(arguments, "policy-bundle"));
  const duel::ai::FrozenPolicyIdentity identity = bundle.identity();
  std::shared_ptr<duel::ai::NeuralInferenceRoute> route =
      duel::ai::OpenUnixNeuralInferenceRoute(
          Required(arguments, "inference-socket"));
  duel::ai::NeuralInformationSetSearchGame search =
      duel::ai::NeuralInformationSetSearchGame::Open(
          {identity.policy_id, identity.bundle_sha256,
           identity.algorithm_id, identity.search_contract},
          root_seed, std::move(route),
          duel::ai::NeuralSearchExecution::kSequentialTraining);
  const auto game_instance = open_spiel::LoadGame("seven_wonders_duel");
  std::unique_ptr<open_spiel::State> state = game_instance->NewInitialState();
  std::filesystem::create_directories(output.parent_path());
  std::ofstream target(partial, std::ios::binary | std::ios::out);
  if (!target) throw std::runtime_error("cannot create self-play partial output");
  std::filesystem::permissions(
      partial, std::filesystem::perms::owner_read |
                   std::filesystem::perms::owner_write,
      std::filesystem::perm_options::replace);
  target << Json({{"kind", "header"},
                  {"contract_id", "neural-search-self-play-game-v1"},
                  {"root_seed", root_seed},
                  {"seat_swap", seat_swap},
                  {"policy_hash", identity.bundle_sha256},
                  {"policy_id", std::to_string(identity.policy_id)},
                  {"generation", identity.generation},
                  {"search_contract", "rapid-search-v1"}})
                .dump()
         << '\n';
  int chance_count = 0;
  std::uint64_t player_decisions = 0;
  std::uint64_t branching_choices = 0;
  std::uint64_t transcript_hash = protocol::StableTraceStart();
  while (!state->IsTerminal()) {
    if (state->History().size() >=
        static_cast<std::size_t>(game_instance->MaxHistoryLength())) {
      throw std::runtime_error("self-play game exceeded MaxHistoryLength");
    }
    open_spiel::Action action;
    const int actor = state->CurrentPlayer();
    if (state->IsChanceNode()) {
      const auto& duel_state = dynamic_cast<const game::DuelState&>(*state);
      const auto descriptor = duel_state.CurrentChanceDescriptor();
      if (!descriptor) {
        throw std::runtime_error("self-play chance node has no descriptor");
      }
      open_spiel::ActionsAndProbs outcomes = state->ChanceOutcomes();
      std::sort(outcomes.begin(), outcomes.end());
      std::vector<double> probabilities;
      probabilities.reserve(outcomes.size());
      for (const auto& [candidate, probability] : outcomes) {
        static_cast<void>(candidate);
        probabilities.push_back(probability);
      }
      action = outcomes[protocol::SampleIndex(
          probabilities,
          protocol::UnitInterval(protocol::ChanceWord(
              root_seed, static_cast<std::uint32_t>(descriptor->scope),
              descriptor->invocation_index,
              descriptor->sorted_material_ids)))]
                   .first;
      ++chance_count;
    } else {
      const auto& duel_state = dynamic_cast<const game::DuelState&>(*state);
      std::vector<open_spiel::Action> legal = state->LegalActions();
      std::sort(legal.begin(), legal.end());
      const bool branching = legal.size() > 1;
      const double temperature = branching_choices < 24 ? 1.0 : 0.25;
      const duel::ai::NeuralSearchDecision decision =
          search.Decide(duel_state);
      if (decision.root_actions.size() != legal.size()) {
        throw std::runtime_error("self-play search omitted a legal root action");
      }
      action = SampleSelfPlayAction(
          decision, root_seed, actor ^ static_cast<int>(seat_swap),
          identity.policy_id, branching_choices, temperature);
      std::vector<float> raw_information =
          state->InformationStateTensor(actor);
      std::vector<std::int16_t> information;
      information.reserve(raw_information.size());
      for (float value : raw_information) {
        if (!std::isfinite(value) || value < -32768 || value > 32767 ||
            value != std::trunc(value)) {
          throw std::runtime_error(
              "self-play information state is not exact int16");
        }
        information.push_back(static_cast<std::int16_t>(value));
      }
      Json root_actions = Json::array();
      for (const duel::ai::NeuralRootAction& root_action :
           decision.root_actions) {
        root_actions.push_back(
            {{"action", root_action.action},
             {"visits", root_action.visits},
             {"tactical_proof", root_action.tactical_proof},
             {"proof_transitions", root_action.proof_transitions},
             {"retained", root_action.retained}});
      }
      target << Json({{"kind", "decision"},
                      {"decision_index", player_decisions},
                      {"actor", actor},
                      {"branching_index", branching_choices},
                      {"temperature", temperature},
                      {"information_state", std::move(information)},
                      {"legal_action_ids", legal},
                      {"root_actions", std::move(root_actions)},
                      {"chosen_action_id", action},
                      {"search_trace", Json::parse(decision.trace)}})
                    .dump()
             << '\n';
      ++player_decisions;
      if (branching) ++branching_choices;
      if (player_decisions >
          static_cast<std::uint64_t>(game_instance->MaxGameLength())) {
        throw std::runtime_error("self-play game exceeded MaxGameLength");
      }
    }
    transcript_hash = protocol::StableTraceAppend(
        transcript_hash, Json::array({actor, action}).dump());
    state->ApplyAction(action);
  }
  const auto& terminal_state = dynamic_cast<const game::DuelState&>(*state);
  const game::TerminalResult terminal = terminal_state.Terminal();
  const std::vector<double> returns = state->Returns();
  target << Json({{"kind", "terminal"},
                  {"root_seed", root_seed},
                  {"seat_swap", seat_swap},
                  {"returns", returns},
                  {"terminal_reason", TerminalReasonName(terminal.reason)},
                  {"winner", terminal.winner},
                  {"chance_count", chance_count},
                  {"player_decisions", player_decisions},
                  {"branching_choices", branching_choices},
                  {"search_decisions", search.decision_count()},
                  {"transcript_hash", HexId(transcript_hash)}})
                .dump()
         << '\n';
  target.close();
  if (!target) throw std::runtime_error("cannot finish self-play output");
  std::filesystem::rename(partial, output);
  rusage usage{};
  if (getrusage(RUSAGE_SELF, &usage) != 0) {
    throw std::runtime_error("cannot read self-play actor peak RSS");
  }
  return {{"ok", true},
          {"output", output.string()},
          {"root_seed", root_seed},
          {"seat_swap", seat_swap},
          {"policy_hash", identity.bundle_sha256},
          {"generation", identity.generation},
          {"player_decisions", player_decisions},
          {"branching_choices", branching_choices},
          {"terminal_reason", TerminalReasonName(terminal.reason)},
          {"peak_rss_kb", usage.ru_maxrss}};
}

Json RunOneStepRelabel(
    const std::map<std::string, std::string>& arguments,
    bool include_preferences) {
  const std::filesystem::path input =
      std::filesystem::absolute(Required(arguments, "input"))
          .lexically_normal();
  const std::filesystem::path output =
      std::filesystem::absolute(Required(arguments, "output"))
          .lexically_normal();
  const std::filesystem::path partial = output.string() + ".partial";
  std::error_code file_error;
  if (!std::filesystem::is_regular_file(input, file_error) || file_error ||
      std::filesystem::is_symlink(input)) {
    throw std::invalid_argument("OneStep relabel input is missing or symlinked");
  }
  if (std::filesystem::exists(output) || std::filesystem::exists(partial)) {
    throw std::invalid_argument("OneStep relabel output already exists");
  }
  std::ifstream source(input, std::ios::binary | std::ios::in);
  if (!source) throw std::runtime_error("cannot open OneStep relabel input");
  std::string line;
  if (!std::getline(source, line) || line.empty()) {
    throw std::runtime_error("OneStep relabel input has no header");
  }
  const Json header = Json::parse(line);
  if (!header.is_object() || header.value("kind", "") != "header" ||
      header.value("contract_id", "") !=
          "neural-search-self-play-game-v1" ||
      header.value("search_contract", "") != "rapid-search-v1" ||
      !header.contains("root_seed") ||
      !header.at("root_seed").is_number_unsigned() ||
      !header.contains("seat_swap") ||
      !header.at("seat_swap").is_number_unsigned() ||
      !header.contains("policy_hash") ||
      !header.at("policy_hash").is_string()) {
    throw std::runtime_error("OneStep relabel source header differs");
  }
  const std::uint64_t root_seed = header.at("root_seed").get<std::uint64_t>();
  const std::uint64_t seat_swap = header.at("seat_swap").get<std::uint64_t>();
  if (root_seed == 0 || seat_swap > 1) {
    throw std::runtime_error("OneStep relabel source identity is invalid");
  }
  const std::string source_policy_hash =
      header.at("policy_hash").get<std::string>();
  const auto game_instance = open_spiel::LoadGame("seven_wonders_duel");
  std::unique_ptr<open_spiel::State> state = game_instance->NewInitialState();
  game::OneStepBot teacher;
  std::filesystem::create_directories(output.parent_path());
  std::ofstream target(partial, std::ios::binary | std::ios::out);
  if (!target) throw std::runtime_error("cannot create OneStep relabel partial");
  std::filesystem::permissions(
      partial, std::filesystem::perms::owner_read |
                   std::filesystem::perms::owner_write,
      std::filesystem::perm_options::replace);
  target << Json({{"kind", "header"},
                  {"contract_id",
                   include_preferences
                       ? "one-step-preference-sidecar-v1"
                       : "one-step-relabel-sidecar-v1"},
                  {"source_contract_id", header.at("contract_id")},
                  {"root_seed", root_seed},
                  {"seat_swap", seat_swap},
                  {"source_policy_hash", source_policy_hash},
                  {"teacher_policy", "one_step:v1"},
                  {"teacher_policy_hash",
                   std::string(game::OneStepPolicyHash())}})
                .dump()
         << '\n';

  std::uint64_t player_decisions = 0;
  std::uint64_t branching_choices = 0;
  std::uint64_t chance_count = 0;
  std::uint64_t transcript_hash = protocol::StableTraceStart();
  std::uint64_t teacher_trace_hash = protocol::StableTraceStart();
  const auto consume_chance = [&] {
    while (state->IsChanceNode()) {
      if (state->History().size() >=
          static_cast<std::size_t>(game_instance->MaxHistoryLength())) {
        throw std::runtime_error(
            "OneStep relabel source exceeded MaxHistoryLength");
      }
      const int actor = state->CurrentPlayer();
      const auto& duel_state = dynamic_cast<const game::DuelState&>(*state);
      const auto descriptor = duel_state.CurrentChanceDescriptor();
      if (!descriptor) {
        throw std::runtime_error(
            "OneStep relabel chance node has no descriptor");
      }
      open_spiel::ActionsAndProbs outcomes = state->ChanceOutcomes();
      std::sort(outcomes.begin(), outcomes.end());
      if (outcomes.size() != descriptor->sorted_material_ids.size()) {
        throw std::runtime_error(
            "OneStep relabel chance descriptor size differs");
      }
      std::vector<double> probabilities;
      probabilities.reserve(outcomes.size());
      for (const auto& [candidate, probability] : outcomes) {
        static_cast<void>(candidate);
        probabilities.push_back(probability);
      }
      const open_spiel::Action action =
          outcomes[protocol::SampleIndex(
              probabilities,
              protocol::UnitInterval(protocol::ChanceWord(
                  root_seed,
                  static_cast<std::uint32_t>(descriptor->scope),
                  descriptor->invocation_index,
                  descriptor->sorted_material_ids)))]
              .first;
      transcript_hash = protocol::StableTraceAppend(
          transcript_hash, Json::array({actor, action}).dump());
      state->ApplyAction(action);
      ++chance_count;
    }
  };

  std::optional<Json> source_terminal;
  while (std::getline(source, line)) {
    if (line.empty()) {
      throw std::runtime_error("OneStep relabel source contains an empty row");
    }
    if (source_terminal) {
      throw std::runtime_error(
          "OneStep relabel source contains data after terminal");
    }
    const Json row = Json::parse(line);
    if (row.value("kind", "") == "terminal") {
      consume_chance();
      if (!state->IsTerminal()) {
        throw std::runtime_error(
            "OneStep relabel source ended before the game terminal");
      }
      source_terminal = row;
      continue;
    }
    consume_chance();
    if (state->IsTerminal() || state->IsChanceNode() ||
        row.value("kind", "") != "decision") {
      throw std::runtime_error(
          "OneStep relabel source decision boundary differs");
    }
    if (state->History().size() >=
        static_cast<std::size_t>(game_instance->MaxHistoryLength())) {
      throw std::runtime_error(
          "OneStep relabel source exceeded MaxHistoryLength");
    }
    const int actor = state->CurrentPlayer();
    std::vector<open_spiel::Action> legal = state->LegalActions();
    std::sort(legal.begin(), legal.end());
    const bool branching = legal.size() > 1;
    const double expected_temperature = branching_choices < 24 ? 1.0 : 0.25;
    if (row.value("decision_index", UINT64_MAX) != player_decisions ||
        row.value("actor", -2) != actor ||
        row.value("branching_index", UINT64_MAX) != branching_choices ||
        row.value("temperature", -1.0) != expected_temperature ||
        row.value("legal_action_ids", std::vector<open_spiel::Action>{}) !=
            legal ||
        !row.contains("chosen_action_id") ||
        !row.at("chosen_action_id").is_number_integer()) {
      throw std::runtime_error(
          "OneStep relabel source decision identity differs");
    }
    const open_spiel::Action source_action =
        row.at("chosen_action_id").get<open_spiel::Action>();
    if (!std::binary_search(legal.begin(), legal.end(), source_action)) {
      throw std::runtime_error(
          "OneStep relabel source chose an illegal action");
    }
    const Json& root_actions = row.at("root_actions");
    std::uint64_t visits = 0;
    if (!root_actions.is_array() || root_actions.size() != legal.size()) {
      throw std::runtime_error(
          "OneStep relabel source root actions differ");
    }
    for (std::size_t index = 0; index < legal.size(); ++index) {
      const Json& root = root_actions.at(index);
      if (root.value("action", open_spiel::kInvalidAction) != legal[index] ||
          !root.contains("visits") ||
          !root.at("visits").is_number_unsigned()) {
        throw std::runtime_error(
            "OneStep relabel source root action identity differs");
      }
      visits += root.at("visits").get<std::uint64_t>();
    }
    if (visits != 256) {
      throw std::runtime_error(
          "OneStep relabel source root visits differ");
    }
    std::vector<float> raw_information =
        state->InformationStateTensor(actor);
    std::vector<std::int16_t> information;
    information.reserve(raw_information.size());
    for (float value : raw_information) {
      if (!std::isfinite(value) || value < -32768 || value > 32767 ||
          value != std::trunc(value)) {
        throw std::runtime_error(
            "OneStep relabel information is not exact int16");
      }
      information.push_back(static_cast<std::int16_t>(value));
    }
    if (!row.contains("information_state") ||
        row.at("information_state") != information) {
      throw std::runtime_error(
          "OneStep relabel information state differs");
    }
    const auto [teacher_action, teacher_verbose_text] =
        include_preferences
            ? teacher.StepAllActionsVerbose(*state)
            : teacher.StepVerbose(*state);
    if (!std::binary_search(legal.begin(), legal.end(), teacher_action)) {
      throw std::runtime_error("OneStep teacher returned an illegal action");
    }
    Json teacher_verbose = Json::parse(teacher_verbose_text);
    if (!teacher_verbose.is_object() ||
        teacher_verbose.value("action", open_spiel::kInvalidAction) !=
            teacher_action ||
        teacher_verbose.value("policy_hash", "") !=
            game::OneStepPolicyHash()) {
      throw std::runtime_error("OneStep teacher verbose identity differs");
    }
    Json action_preferences;
    if (include_preferences) {
      if (!teacher_verbose.contains("action_preferences") ||
          !teacher_verbose.at("action_preferences").is_array() ||
          teacher_verbose.at("action_preferences").size() != legal.size()) {
        throw std::runtime_error(
            "OneStep teacher preferences do not cover legal actions");
      }
      action_preferences =
          std::move(teacher_verbose.at("action_preferences"));
      teacher_verbose.erase("action_preferences");
      std::size_t best_index = 0;
      for (std::size_t index = 0; index < legal.size(); ++index) {
        const Json& preference = action_preferences.at(index);
        if (!preference.is_object() ||
            preference.value("action_id", open_spiel::kInvalidAction) !=
                legal[index] ||
            !preference.contains("tactical_rank_ordinal") ||
            !preference.at("tactical_rank_ordinal").is_number_integer() ||
            !preference.contains("breakdown") ||
            !preference.at("breakdown").is_object() ||
            !preference.at("breakdown").contains("total") ||
            !preference.at("breakdown").at("total").is_number()) {
          throw std::runtime_error(
              "OneStep teacher preference identity differs");
        }
        const int ordinal =
            preference.at("tactical_rank_ordinal").get<int>();
        const double total =
            preference.at("breakdown").at("total").get<double>();
        if (ordinal < 0 || ordinal > 4 || !std::isfinite(total)) {
          throw std::runtime_error(
              "OneStep teacher preference score is invalid");
        }
        for (const auto& [key, value] :
             preference.at("breakdown").items()) {
          static_cast<void>(key);
          if (!value.is_number() ||
              !std::isfinite(value.get<double>())) {
            throw std::runtime_error(
                "OneStep teacher preference breakdown is non-finite");
          }
        }
        if (index == 0) continue;
        const Json& current = action_preferences.at(best_index);
        const int current_ordinal =
            current.at("tactical_rank_ordinal").get<int>();
        const double current_total =
            current.at("breakdown").at("total").get<double>();
        if (ordinal > current_ordinal ||
            (ordinal == current_ordinal &&
             (total > current_total + 1e-12 ||
              (std::abs(total - current_total) <= 1e-12 &&
               legal[index] < legal[best_index])))) {
          best_index = index;
        }
      }
      if (legal[best_index] != teacher_action ||
          action_preferences.at(best_index).at("breakdown") !=
              teacher_verbose.at("breakdown") ||
          action_preferences.at(best_index).at("tactical_rank") !=
              teacher_verbose.at("tactical_rank") ||
          action_preferences.at(best_index).at("opponent_response") !=
              teacher_verbose.at("opponent_response")) {
        throw std::runtime_error(
            "OneStep teacher preference argmax differs");
      }
    }
    const Json teacher_trace =
        include_preferences
            ? Json({{"action_preferences", action_preferences},
                    {"teacher_verbose", teacher_verbose}})
            : teacher_verbose;
    teacher_trace_hash = protocol::StableTraceAppend(
        teacher_trace_hash,
        protocol::CanonicalTraceRecord(player_decisions, teacher_trace));
    Json label{{"kind", "label"},
               {"decision_index", player_decisions},
               {"actor", actor},
               {"source_action_id", source_action},
               {"teacher_action_id", teacher_action},
               {"teacher_verbose", std::move(teacher_verbose)}};
    if (include_preferences) {
      label["action_preferences"] = std::move(action_preferences);
    }
    target << label.dump() << '\n';
    transcript_hash = protocol::StableTraceAppend(
        transcript_hash, Json::array({actor, source_action}).dump());
    state->ApplyAction(source_action);
    ++player_decisions;
    if (branching) ++branching_choices;
    if (player_decisions >
        static_cast<std::uint64_t>(game_instance->MaxGameLength())) {
      throw std::runtime_error(
          "OneStep relabel source exceeded MaxGameLength");
    }
  }
  if (!source_terminal || !state->IsTerminal()) {
    throw std::runtime_error("OneStep relabel source has no terminal");
  }
  const auto& terminal_state = dynamic_cast<const game::DuelState&>(*state);
  const game::TerminalResult terminal = terminal_state.Terminal();
  const std::vector<double> returns = state->Returns();
  if (source_terminal->value("root_seed", std::uint64_t{0}) != root_seed ||
      source_terminal->value("seat_swap", std::uint64_t{2}) != seat_swap ||
      source_terminal->value("returns", std::vector<double>{}) != returns ||
      source_terminal->value("terminal_reason", "") !=
          TerminalReasonName(terminal.reason) ||
      source_terminal->value("winner", -2) != terminal.winner ||
      source_terminal->value("chance_count", UINT64_MAX) != chance_count ||
      source_terminal->value("player_decisions", UINT64_MAX) !=
          player_decisions ||
      source_terminal->value("search_decisions", UINT64_MAX) !=
          player_decisions ||
      source_terminal->value("branching_choices", UINT64_MAX) !=
          branching_choices ||
      source_terminal->value("transcript_hash", "") !=
          HexId(transcript_hash)) {
    throw std::runtime_error("OneStep relabel source terminal differs");
  }
  target << Json({{"kind", "terminal"},
                  {"root_seed", root_seed},
                  {"seat_swap", seat_swap},
                  {"labels", player_decisions},
                  {"source_transcript_hash", HexId(transcript_hash)},
                  {"teacher_trace_hash", HexId(teacher_trace_hash)},
                  {"source_verified", true}})
                .dump()
         << '\n';
  target.close();
  if (!target) throw std::runtime_error("cannot finish OneStep relabel output");
  std::filesystem::rename(partial, output);
  rusage usage{};
  if (getrusage(RUSAGE_SELF, &usage) != 0) {
    throw std::runtime_error("cannot read OneStep relabel peak RSS");
  }
  return {{"ok", true},
          {"output", output.string()},
          {"root_seed", root_seed},
          {"seat_swap", seat_swap},
          {"source_policy_hash", source_policy_hash},
          {"teacher_policy_hash", std::string(game::OneStepPolicyHash())},
          {"labels", player_decisions},
          {"source_transcript_hash", HexId(transcript_hash)},
          {"teacher_trace_hash", HexId(teacher_trace_hash)},
          {"peak_rss_kb", usage.ru_maxrss}};
}

}

int main(int argc, char** argv) {
  try {
    at::set_num_threads(1);
    at::set_num_interop_threads(1);
    const auto arguments = ParseArguments(argc, argv);
    const std::string* mode = Optional(arguments, "mode");
    if (mode && *mode == "bundle-contract") {
      CheckArgumentNames(arguments, {"mode", "policy-bundle"});
      std::cout << CheckFrozenPolicyBundle(arguments).dump() << '\n';
      return 0;
    }
    if (mode && *mode == "bundle-runtime-contract") {
      CheckArgumentNames(arguments, {"mode", "policy-bundle"});
      std::cout << CheckFrozenPolicyRuntime(arguments).dump() << '\n';
      return 0;
    }
    if (mode && *mode == "bundle-search-contract") {
      CheckArgumentNames(arguments, {"mode", "policy-bundle"});
      std::cout << CheckFrozenPolicySearch(arguments).dump() << '\n';
      return 0;
    }
    if (mode && *mode == "seat-router-contract") {
      CheckArgumentNames(arguments, {"mode", "policy-bundle"});
      std::cout << CheckSeatRouterContract(arguments).dump() << '\n';
      return 0;
    }
    if (mode && *mode == "age-router-contract") {
      CheckArgumentNames(arguments, {"mode", "policy-bundle"});
      std::cout << CheckAgeRouterContract(arguments).dump() << '\n';
      return 0;
    }
    if (mode && *mode == "bundle-route-parity") {
      CheckArgumentNames(arguments, {"mode", "policy-bundle"});
      std::cout << CheckFrozenPolicyRouteParity(arguments).dump() << '\n';
      return 0;
    }
    if (mode && *mode == "rapid-v34-terminal-rollout") {
      CheckArgumentNames(arguments,
                         {"mode", "input", "policy-bundle"});
      std::cout << RunRapidV34TerminalRollout(arguments).dump() << '\n';
      return 0;
    }
    if (mode && *mode == "rapid-v36-onestep-prefix-terminal-rollout") {
      CheckArgumentNames(arguments, {"mode", "input", "policy-bundle"});
      std::cout
          << RunRapidOneStepPrefixTerminalRollout(
                 arguments, kRapidV36RolloutInputContract,
                 kRapidV36RolloutOutputContract,
                 kRapidV36OneStepDecisionLimit)
                 .dump()
          << '\n';
      return 0;
    }
    if (mode && *mode == "rapid-v37-two-onestep-prefix-terminal-rollout") {
      CheckArgumentNames(arguments, {"mode", "input", "policy-bundle"});
      std::cout
          << RunRapidOneStepPrefixTerminalRollout(
                 arguments, kRapidV37RolloutInputContract,
                 kRapidV37RolloutOutputContract,
                 kRapidV37OneStepDecisionLimit)
                 .dump()
                << '\n';
      return 0;
    }
    if (mode &&
        *mode == "rapid-v39-late-full-onestep-terminal-rollout") {
      CheckArgumentNames(arguments, {"mode", "input"});
      std::cout << RunRapidV39LateFullOneStepTerminalRollout(arguments).dump()
                << '\n';
      return 0;
    }
    if (mode && *mode == "bundle-gpu-guide") {
      CheckArgumentNames(
          arguments, {"mode", "policy-bundle", "inference-socket"});
      std::cout << CheckGpuGuideRoute(arguments).dump() << '\n';
      return 0;
    }
    if (mode && *mode == "self-play-actor") {
      CheckArgumentNames(
          arguments,
          {"mode", "policy-bundle", "inference-socket", "root-seed",
           "seat-swap", "output"});
      std::cout << RunSelfPlayActor(arguments).dump() << '\n';
      return 0;
    }
    if (mode && *mode == "one-step-relabel") {
      CheckArgumentNames(arguments, {"mode", "input", "output"});
      std::cout << RunOneStepRelabel(arguments, false).dump() << '\n';
      return 0;
    }
    if (mode && *mode == "one-step-preference-relabel") {
      CheckArgumentNames(arguments, {"mode", "input", "output"});
      std::cout << RunOneStepRelabel(arguments, true).dump() << '\n';
      return 0;
    }
    if (mode && *mode == "serve") {
      CheckArgumentNames(
          arguments,
          {"mode", "policy", "policy-bundle", "policy-id",
           "policy-hash"});
      return RunServe(arguments);
    }
    if (mode && *mode == "information-boundary") {
      CheckArgumentNames(
          arguments,
          {"mode", "policy", "policy-bundle", "policy-id",
           "policy-hash"});
      std::cout << CheckInformationBoundary(arguments).dump() << '\n';
      return 0;
    }
    if (mode && *mode == "atomic-payment") {
      CheckArgumentNames(
          arguments,
          {"mode", "policy", "policy-bundle", "policy-id",
           "policy-hash"});
      std::cout << CheckAtomicPayment(arguments).dump() << '\n';
      return 0;
    }
    if (mode && *mode != "batch") {
      throw std::invalid_argument("unknown runner mode");
    }
    if (const std::string *describe =
            Optional(arguments, "describe-policies")) {
      CheckArgumentNames(arguments,
                         {"describe-policies", "candidate",
                          "candidate-logits", "candidate-bundle",
                          "candidate-id", "candidate-hash", "opponent",
                          "opponent-logits", "opponent-bundle", "opponent-id",
                          "opponent-hash"});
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
                       {"mode", "candidate", "candidate-logits",
                        "candidate-bundle", "candidate-id", "candidate-hash",
                        "opponent", "opponent-logits", "opponent-bundle",
                        "opponent-id", "opponent-hash",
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
