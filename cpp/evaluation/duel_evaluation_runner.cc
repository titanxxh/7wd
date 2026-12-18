#include <ATen/Parallel.h>
#include <torch/script.h>
#include <c10/core/InferenceMode.h>

#include <sys/resource.h>

#include <algorithm>
#include <array>
#include <atomic>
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

  static Policy TunedGreedy(const std::string& token) {
    auto bot = std::make_unique<game::TunedGreedyBot>(token);
    Policy policy(bot->PolicyId(), token, Kind::kTunedGreedy,
                  std::nullopt, std::nullopt, std::nullopt);
    policy.bot_ = std::move(bot);
    return policy;
  }

  static Policy OneStep() {
    return Policy(game::OneStepPolicyId(), "one_step:v1", Kind::kOneStep,
                  std::nullopt, std::nullopt, std::nullopt);
  }

  static Policy Strategist() {
    return Policy(game::StrategistPolicyId(),
                  std::string(game::kStrategistToken), Kind::kStrategist,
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
    case Kind::kTunedGreedy:
    case Kind::kOneStep:
    case Kind::kStrategist:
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

  bool EnableLadderCpuLogits() {
    if (kind_ == Kind::kScriptedLogits && module_) {
      ladder_logits_ = module_->find_method("ladder_cpu_logits");
    }
    return ladder_logits_.has_value();
  }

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
    // Scripted ladder policies are shared read-only across evaluation workers.
    if (kind_ == Kind::kScriptedLogits) return;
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
      // Only our read-only ladder logits method may borrow this full
      // information buffer, which is alive until inference completes.
      std::optional<c10::InferenceMode> inference;
      if (ladder_logits_) inference.emplace();
      torch::Tensor information_tensor =
          torch::from_blob(information.data(),
                           {1, game::kInformationStateTensorSize},
                           torch::TensorOptions().dtype(torch::kFloat32));
      if (!ladder_logits_) information_tensor = information_tensor.clone();
      torch::Tensor legal_mask =
          torch::zeros({1, game::kNumDistinctActions},
                       torch::TensorOptions().dtype(torch::kBool));
      auto* mask = legal_mask.data_ptr<bool>();
      for (open_spiel::Action action : legal_actions) {
        mask[action] = true;
      }
      const auto inference_started = std::chrono::steady_clock::now();
      torch::NoGradGuard no_grad;
      auto output = (ladder_logits_
                         ? (*ladder_logits_)({information_tensor, legal_mask})
                         : module_->forward({information_tensor, legal_mask}))
                        .toTuple();
      const torch::Tensor policy_output =
          output->elements()[0].toTensor().to(torch::kCPU).to(torch::kFloat64);
      torch::Tensor values =
          output->elements()[1].toTensor().to(torch::kCPU).to(torch::kFloat64);
      const auto inference_finished = std::chrono::steady_clock::now();
      if (policy_output.sizes() !=
              torch::IntArrayRef({1, game::kNumDistinctActions}) ||
          values.sizes() != torch::IntArrayRef({1})) {
        throw std::runtime_error("TorchScript policy output shape mismatch");
      }
      if (!torch::isfinite(policy_output).all().item<bool>() ||
          !torch::isfinite(values).all().item<bool>()) {
        throw std::runtime_error("TorchScript policy output is not finite");
      }
      std::vector<bool> legal(game::kNumDistinctActions, false);
      for (open_spiel::Action action : legal_actions) legal[action] = true;
      if (kind_ == Kind::kScriptedLogits) {
        const torch::Tensor contiguous_output = policy_output.contiguous();
        const double* action_values = contiguous_output.data_ptr<double>();
        const std::vector<double> logits(
            action_values, action_values + game::kNumDistinctActions);
        probabilities =
            protocol::MaskedLogitsToProbabilities(logits, legal);
      } else {
        probabilities.reserve(legal_actions.size());
        for (int action = 0; action < game::kNumDistinctActions; ++action) {
          const double probability =
              policy_output[0][action].item<double>();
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
    kTunedGreedy,
    kOneStep,
    kStrategist,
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
    } else if (kind == Kind::kStrategist) {
      bot_ = std::make_unique<game::StrategistBot>();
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
  std::optional<torch::jit::Method> ladder_logits_;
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
  if (value == "ladder-development")
    return protocol::EvaluationSet::kLadderDevelopment;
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
  case protocol::EvaluationSet::kLadderDevelopment:
    return "ladder-development";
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
    if (value.starts_with(game::kTunedGreedyPrefix)) {
      Policy policy = Policy::TunedGreedy(value);
      check_builtin_id(policy.id());
      return policy;
    }
    if (value == "one_step:v1") {
      check_builtin_id(game::OneStepPolicyId());
      return Policy::OneStep();
    }
    if (value == game::kStrategistToken) {
      check_builtin_id(game::StrategistPolicyId());
      return Policy::Strategist();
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
  const Json scores =
      Json::parse(state->ObservationString(candidate_seat)).at("referee_players");
  const int score_difference =
      scores.at(candidate_seat).at("score_total").get<int>() -
      scores.at(1 - candidate_seat).at("score_total").get<int>();
  const double candidate_score =
      terminal.reason == game::TerminalReason::kDraw
          ? 0.5
          : (terminal.winner == candidate_seat ? 1.0 : 0.0);
  Json result{
      {"root_seed", root_seed},
      {"candidate_seat", candidate_seat},
      {"candidate_score", candidate_score},
      {"candidate_score_difference", score_difference},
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

// Each worker owns its per-game state. Keep complete swapped-seat pairs
// together and publish in root order regardless of search time.
Json PlayPairs(const std::shared_ptr<const open_spiel::Game>& game,
               const std::map<std::string, std::string>& arguments,
               std::uint64_t root_start, std::size_t roots, std::size_t jobs,
               Policy& candidate, Policy& opponent) {
  std::vector<Json> games(2 * roots);
  std::atomic<std::size_t> next{0};
  // Only our exported, stateless ladder method may share its read-only
  // tensors. Bots, older actors and policies with per-game state keep their
  // own copy. The sampling streams and timers belong to PlayGame.
  const bool compact = arguments.contains("ladder-compact-cpu");
  const bool shared_left = compact && candidate.EnableLadderCpuLogits();
  const bool shared_right = compact && opponent.EnableLadderCpuLogits();
  const auto play = [&](Policy& left, Policy& right) {
    for (;;) {
      const std::size_t index = next.fetch_add(1, std::memory_order_relaxed);
      if (index >= roots) return;
      games[2 * index] = PlayGame(game, root_start + index, 0, left, right);
      games[2 * index + 1] = PlayGame(game, root_start + index, 1, left, right);
    }
  };

  std::vector<std::exception_ptr> errors(jobs);
  const auto worker = [&](std::size_t index) {
    try {
      if (index == 0) return play(candidate, opponent);
      std::optional<Policy> own_left, own_right;
      if (!shared_left) own_left.emplace(LoadPolicy(arguments, "candidate"));
      if (!shared_right) own_right.emplace(LoadPolicy(arguments, "opponent"));
      Policy& left = shared_left ? candidate : *own_left;
      Policy& right = shared_right ? opponent : *own_right;
      if (left.id() != candidate.id() || right.id() != opponent.id() ||
          left.hash() != candidate.hash() || right.hash() != opponent.hash()) {
        throw std::runtime_error("ladder worker loaded different policies");
      }
      play(left, right);
    } catch (...) {
      errors[index] = std::current_exception();
      next.store(roots, std::memory_order_relaxed);
    }
  };
  {
    std::vector<std::jthread> threads;
    for (std::size_t i = 1; i < jobs; ++i) threads.emplace_back(worker, i);
    worker(0);
  }
  for (const auto& error : errors) {
    if (error) std::rethrow_exception(error);
  }
  return Json(std::move(games));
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
    // Logits actors are served with the ladder's masked-logits sampling and
    // its exported CPU method, so one input selects the same legal action.
    if (arguments.contains("policy-logits") &&
        !policy->EnableLadderCpuLogits()) {
      throw std::runtime_error(
          "TorchScript logits policy lacks ladder_cpu_logits");
    }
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

// Check-only: plays ladder games exactly as PlayGame does, records every
// chance outcome as the local serve chance tape, and at each policy decision
// asks a separate serve instance (Rebuild + Decide) for its action. The two
// must agree on every decision. When serve answers a construction with its
// Decree payment in one response (as the local table commits it), the payment
// is compared with the ladder's own choice at the payment node that follows.
// Only Development roots are accepted, so this check cannot open held-out or
// sealed evaluation roots.
Json CheckServeParity(const std::map<std::string, std::string>& arguments) {
  const std::uint64_t root_start =
      ParseUint64(Required(arguments, "root-start"), "root start");
  const std::uint64_t root_count =
      ParseUint64(Required(arguments, "root-count"), "root count");
  if (root_count > 64 ||
      !protocol::IsRootRangeInDomain(protocol::EvaluationSet::kDevelopment,
                                     root_start, root_count)) {
    throw std::invalid_argument(
        "serve parity accepts at most 64 Development roots");
  }
  Policy ladder = LoadPolicy(arguments, "policy");
  Policy served = LoadPolicy(arguments, "policy");
  Policy opponent = LoadPolicy(arguments, "opponent");
  ValidatePolicyDomain(ladder, protocol::EvaluationSet::kDevelopment);
  ValidatePolicyDomain(opponent, protocol::EvaluationSet::kDevelopment);
  if (arguments.contains("policy-logits")) {
    if (!ladder.EnableLadderCpuLogits() || !served.EnableLadderCpuLogits()) {
      throw std::runtime_error("TorchScript logits policy lacks ladder_cpu_logits");
    }
  }
  const auto game_instance = open_spiel::LoadGame("seven_wonders_duel");
  std::size_t compared = 0;
  std::size_t payment_decisions = 0;
  Json games = Json::array();
  for (std::uint64_t root_seed = root_start;
       root_seed < root_start + root_count; ++root_seed) {
    for (int candidate_seat = 0; candidate_seat < 2; ++candidate_seat) {
      std::unique_ptr<open_spiel::State> state =
          game_instance->NewInitialState();
      std::array<std::uint64_t, 2> decision_indices{{0, 0}};
      PolicyTiming ladder_timing = ladder.NewTiming();
      PolicyTiming opponent_timing = opponent.NewTiming();
      std::optional<std::uint64_t> ladder_trace = ladder.NewTrace();
      std::optional<std::uint64_t> opponent_trace = opponent.NewTrace();
      ladder.BeginGame(root_seed);
      opponent.BeginGame(root_seed);
      Json transcript = Json::array();
      Json history = Json::array();
      Json tape = Json::array();
      Json open_event = nullptr;
      std::vector<game::MaterialIndex> remaining;
      std::size_t game_compared = 0;
      std::size_t game_payments = 0;
      // The payment serve returned with its construction, still to be
      // compared with the ladder at the next candidate decision.
      std::optional<open_spiel::Action> served_payment;
      const auto require_no_pending_payment = [&served_payment]() {
        if (served_payment) {
          throw std::runtime_error(
              "serve batched a payment that is not the candidate's next decision");
        }
      };
      const auto material_id = [](game::MaterialIndex index) {
        const auto ref = game::ToMaterialRef(index);
        if (!ref) throw std::runtime_error("chance material is out of range");
        return static_cast<int>(ref->id);
      };
      while (!state->IsTerminal()) {
        const int player = state->CurrentPlayer();
        open_spiel::Action action;
        if (state->IsChanceNode()) {
          require_no_pending_payment();
          const auto& duel_state =
              dynamic_cast<const game::DuelState&>(*state);
          const auto descriptor = duel_state.CurrentChanceDescriptor();
          if (!descriptor) {
            throw std::runtime_error("chance node has no semantic descriptor");
          }
          std::vector<std::pair<open_spiel::Action, double>> outcomes =
              state->ChanceOutcomes();
          std::sort(outcomes.begin(), outcomes.end());
          std::vector<double> probabilities;
          for (const auto& [outcome, probability] : outcomes) {
            probabilities.push_back(probability);
          }
          const double unit = protocol::UnitInterval(protocol::ChanceWord(
              root_seed, static_cast<std::uint32_t>(descriptor->scope),
              descriptor->invocation_index, descriptor->sorted_material_ids));
          action = outcomes[protocol::SampleIndex(probabilities, unit)].first;
          if (action < 0 || static_cast<std::size_t>(action) >=
                                descriptor->sorted_material_ids.size()) {
            throw std::runtime_error("chance action is not a material index");
          }
          if (open_event.is_null()) {
            const std::size_t scope =
                static_cast<std::size_t>(descriptor->scope);
            const auto& definition = game::ChanceScopeRegistry()[scope];
            const game::MaterialKind kind =
                game::ToMaterialRef(descriptor->sorted_material_ids.front())->kind;
            Json candidates = Json::array();
            for (game::MaterialIndex index : descriptor->sorted_material_ids) {
              if (game::ToMaterialRef(index)->kind != kind) {
                throw std::runtime_error("chance candidates mix material kinds");
              }
              candidates.push_back(material_id(index));
            }
            open_event = {
                {"operation", "shuffle"},
                {"semantic_scope_id", scope},
                {"invocation_index", descriptor->invocation_index},
                {"scope",
                 {{"deck", definition.deck},
                  {"location", definition.location},
                  {"reason", definition.reason}}},
                {"candidates", std::move(candidates)},
                {"outcome", Json::array()},
            };
            remaining = descriptor->sorted_material_ids;
          } else if (open_event.at("semantic_scope_id") !=
                         static_cast<std::size_t>(descriptor->scope) ||
                     open_event.at("invocation_index") !=
                         descriptor->invocation_index ||
                     remaining != descriptor->sorted_material_ids) {
            throw std::runtime_error("chance shuffle ended early");
          }
          const game::MaterialIndex picked =
              descriptor->sorted_material_ids[action];
          open_event["outcome"].push_back(material_id(picked));
          remaining.erase(
              std::find(remaining.begin(), remaining.end(), picked));
          if (remaining.size() == 1) {
            open_event["outcome"].push_back(material_id(remaining.front()));
            tape.push_back(std::move(open_event));
            open_event = nullptr;
            remaining.clear();
          }
        } else {
          if (!open_event.is_null()) {
            throw std::runtime_error("player node inside a chance shuffle");
          }
          if (player == candidate_seat && served_payment) {
            action = ladder.Choose(*state, player, root_seed,
                                   decision_indices[player]++, ladder_timing,
                                   ladder_trace);
            if (action != *served_payment) {
              return {
                  {"ok", false},
                  {"root_seed", root_seed},
                  {"candidate_seat", candidate_seat},
                  {"history_size", history.size()},
                  {"ladder_payment_action", action},
                  {"served_payment_action", *served_payment},
              };
            }
            served_payment.reset();
            ++payment_decisions;
            ++game_payments;
            ++compared;
            ++game_compared;
          } else if (player == candidate_seat) {
            const Json request = {
                {"request_id", "parity"},
                {"game_action_registry_version",
                 game::kGameActionRegistryVersion},
                {"game_action_registry_sha256",
                 game::kGameActionRegistrySha256},
                {"chance_scope_registry_version",
                 game::kChanceScopeRegistryVersion},
                {"chance_scope_registry_sha256",
                 game::kChanceScopeRegistrySha256},
                {"root_seed", root_seed},
                {"ai_seat", static_cast<std::uint64_t>(candidate_seat)},
                {"decision_index", decision_indices[player]},
                {"chance_tape", tape},
                {"history", history},
            };
            const Json response = Decide(request, served, game_instance);
            action = ladder.Choose(*state, player, root_seed,
                                   decision_indices[player]++, ladder_timing,
                                   ladder_trace);
            if (response.at("action_id") != action) {
              return {
                  {"ok", false},
                  {"root_seed", root_seed},
                  {"candidate_seat", candidate_seat},
                  {"history_size", history.size()},
                  {"ladder_action", action},
                  {"served", response},
              };
            }
            const Json& action_ids = response.at("action_ids");
            if (action_ids.size() == 2) {
              served_payment = action_ids.at(1).get<open_spiel::Action>();
            } else if (action_ids.size() != 1) {
              throw std::runtime_error("serve returned an unexpected action count");
            }
            ++compared;
            ++game_compared;
          } else {
            require_no_pending_payment();
            action = opponent.Choose(*state, player, root_seed,
                                     decision_indices[player]++,
                                     opponent_timing, opponent_trace);
          }
          history.push_back(state->ActionToString(player, action));
        }
        transcript.push_back(Json::array({player, action}));
        state->ApplyAction(action);
      }
      require_no_pending_payment();
      ladder.EndGame();
      opponent.EndGame();
      games.push_back({
          {"root_seed", root_seed},
          {"candidate_seat", candidate_seat},
          {"compared_decisions", game_compared},
          {"atomic_payment_decisions", game_payments},
          {"returns", state->Returns()},
          {"transcript", std::move(transcript)},
      });
    }
  }
  return {
      {"ok", true},
      {"policy_id", std::to_string(ladder.id())},
      {"policy_hash", ladder.hash()},
      {"policy_kind", ladder.kind()},
      {"opponent_token", opponent.token()},
      {"compared_decisions", compared},
      {"atomic_payment_decisions", payment_decisions},
      {"games", std::move(games)},
  };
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
  if (arguments.contains("policy-logits") && !policy.EnableLadderCpuLogits()) {
    throw std::runtime_error("TorchScript logits policy lacks ladder_cpu_logits");
  }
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
  // ChooseWorkerDecision advances the state it is given, so the ladder below
  // starts from an untouched copy of the same position.
  std::unique_ptr<open_spiel::State> ladder_state = state->Clone();
  WorkerDecision decision = ChooseWorkerDecision(*state, policy, 0, 7, 0);
  if (decision.canonical_actions.size() != 2) {
    throw std::runtime_error("fixture policy did not choose atomic payment: " +
                             decision.canonical_actions.dump());
  }
  // A separate ladder instance samples the same two decisions the way a
  // ladder game does: the construction at decision 0, then the payment at the
  // payment node that follows, at decision 1.
  Policy ladder = LoadPolicy(arguments, "policy");
  if (arguments.contains("policy-logits") && !ladder.EnableLadderCpuLogits()) {
    throw std::runtime_error("TorchScript logits policy lacks ladder_cpu_logits");
  }
  PolicyTiming ladder_timing = ladder.NewTiming();
  std::optional<std::uint64_t> ladder_trace = ladder.NewTrace();
  ladder.BeginGame(7);
  const open_spiel::Action construction =
      ladder.Choose(*ladder_state, 0, 7, 0, ladder_timing, ladder_trace);
  ladder_state->ApplyAction(construction);
  if (ladder_state->IsChanceNode() || ladder_state->CurrentPlayer() != 0) {
    throw std::runtime_error("ladder construction is not followed by a payment choice");
  }
  const open_spiel::Action payment =
      ladder.Choose(*ladder_state, 0, 7, 1, ladder_timing, ladder_trace);
  ladder.EndGame();
  const Json ladder_action_ids = Json::array({construction, payment});
  const bool ladder_agrees = decision.action_ids == ladder_action_ids;
  return {
      {"ok", ladder_agrees},
      {"policy_id", std::to_string(policy.id())},
      {"policy_hash", policy.hash()},
      {"action_ids", std::move(decision.action_ids)},
      {"canonical_actions", std::move(decision.canonical_actions)},
      {"ladder_action_ids", ladder_action_ids},
      {"ladder_agrees", ladder_agrees},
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
    if (mode && *mode == "bundle-gpu-guide") {
      CheckArgumentNames(
          arguments, {"mode", "policy-bundle", "inference-socket"});
      std::cout << CheckGpuGuideRoute(arguments).dump() << '\n';
      return 0;
    }
    if (mode && *mode == "serve") {
      CheckArgumentNames(
          arguments,
          {"mode", "policy", "policy-logits", "policy-bundle", "policy-id",
           "policy-hash"});
      return RunServe(arguments);
    }
    if (mode && *mode == "serve-parity") {
      CheckArgumentNames(
          arguments,
          {"mode", "policy", "policy-logits", "policy-id", "policy-hash",
           "opponent", "opponent-id", "root-start", "root-count"});
      std::cout << CheckServeParity(arguments).dump() << '\n';
      return 0;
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
          {"mode", "policy", "policy-logits", "policy-bundle", "policy-id",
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
                        "evaluation-set", "root-start", "root-count",
                        "ladder-jobs", "ladder-compact-cpu"});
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
    std::size_t jobs = 1;
    if (const auto* requested = Optional(arguments, "ladder-jobs")) {
      jobs = ParseUint64(*requested, "ladder jobs");
      if (evaluation_set != protocol::EvaluationSet::kLadderDevelopment ||
          jobs == 0 || jobs > root_count) {
        throw std::invalid_argument("invalid ladder worker count or domain");
      }
    }
    if (const auto* compact = Optional(arguments, "ladder-compact-cpu")) {
      if (*compact != "true" ||
          evaluation_set != protocol::EvaluationSet::kLadderDevelopment) {
        throw std::invalid_argument("compact CPU policy requires ladder Development");
      }
    }
    Json games = PlayPairs(game, arguments, root_start, root_count, jobs,
                           candidate, opponent);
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
