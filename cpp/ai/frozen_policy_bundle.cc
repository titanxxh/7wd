#include "cpp/ai/frozen_policy_bundle.h"

#include <torch/script.h>

#include <array>
#include <bit>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include <nlohmann/json.hpp>

#include "cpp/game/seven_wonders_duel.h"

namespace duel::ai {
namespace {

namespace game = open_spiel::seven_wonders_duel;
using Json = nlohmann::json;

constexpr int kBundleSchemaVersion = 1;
constexpr std::string_view kCandidateKind = "neural_search_deterministic";
constexpr std::string_view kAlgorithmId = "da_is_exit_v1";
constexpr std::string_view kModelFile = "policy.ts";
constexpr std::string_view kModelArchitecture = "dense-resmlp-v1";
constexpr std::string_view kSearchContract = "release-search-v1";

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

Json ExpectedSearch() {
  return {{"id", kSearchContract},
          {"belief_worlds", 16},
          {"simulations", 256},
          {"maximum_choice_depth", 8},
          {"c_puct", 1.5},
          {"proof_transitions_per_root_action", 256},
          {"root_actions", "all"},
          {"selection", "argmax_visits"},
          {"search_workers", 16}};
}

Json ExpectedContracts() {
  return {
      {"state_schema_sha256", game::kStateSchemaSha256},
      {"observation_schema_sha256", game::kObservationSchemaSha256},
      {"action_registry_sha256", game::kGameActionRegistrySha256},
      {"chance_scope_registry_sha256", game::kChanceScopeRegistrySha256},
      {"material_sha256", game::generated::kMaterialSha256},
      {"wonder_contract_sha256", game::generated::kWonderContractSha256},
  };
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

}  // namespace

struct FrozenPolicyBundle::Impl {
  FrozenPolicyIdentity identity;
  int information_state_size;
  int action_count;
  torch::jit::Module model;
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
                    "model", "search", "contracts", "training",
                    "bundle_sha256", "policy_id"},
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
  RequireEqual(model.at("architecture"), kModelArchitecture,
               "model architecture does not match");
  RequireEqual(model.at("dtype"), "float32", "model dtype does not match");
  RequireEqual(model.at("information_state_size"),
               game::kInformationStateTensorSize,
               "model information state size does not match");
  RequireEqual(model.at("action_count"), game::kNumDistinctActions,
               "model action count does not match");
  RequireEqual(model.at("output"), "masked_policy_logits_actor_value",
               "model output contract does not match");

  const Json expected_search = ExpectedSearch();
  RequireExactKeys(manifest.at("search"),
                   {"id", "belief_worlds", "simulations",
                    "maximum_choice_depth", "c_puct",
                    "proof_transitions_per_root_action", "root_actions",
                    "selection", "search_workers"},
                   "search");
  RequireEqual(manifest.at("search"), expected_search,
               "search contract does not match release-search-v1");

  const Json expected_contracts = ExpectedContracts();
  RequireExactKeys(manifest.at("contracts"),
                   {"state_schema_sha256", "observation_schema_sha256",
                    "action_registry_sha256",
                    "chance_scope_registry_sha256", "material_sha256",
                    "wonder_contract_sha256"},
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
  auto impl = std::make_unique<Impl>(Impl{
      FrozenPolicyIdentity{policy_id,
                           bundle_sha256,
                           std::string(kCandidateKind),
                           std::string(kAlgorithmId),
                           std::string(kSearchContract),
                           std::filesystem::absolute(bundle_path)
                               .lexically_normal(),
                           static_cast<int>(generation),
                           run_seed},
      game::kInformationStateTensorSize,
      game::kNumDistinctActions,
      std::move(module)});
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

int FrozenPolicyBundle::information_state_size() const noexcept {
  return impl_->information_state_size;
}

int FrozenPolicyBundle::action_count() const noexcept {
  return impl_->action_count;
}

}  // namespace duel::ai
