#include <sys/resource.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

#include "cpp/ai/sampled_belief_subgame.h"
#include "cpp/evaluation/protocol.h"
#include "open_spiel/algorithms/external_sampling_mccfr.h"
#include "open_spiel/policy.h"
#include "open_spiel/spiel.h"

namespace {

namespace algorithms = open_spiel::algorithms;
namespace protocol = duel::evaluation;
using Json = nlohmann::json;

constexpr std::string_view kInputContract =
    "rapid-v38-late-sampled-belief-mccfr-input-v1";
constexpr std::string_view kOutputContract =
    "rapid-v38-late-sampled-belief-mccfr-output-v1";
constexpr std::array<int, 3> kSeeds{11, 23, 37};
constexpr std::array<int, 2> kCheckpoints{25000, 50000};
constexpr std::size_t kWorlds = 16;

Json ReadJson(const std::filesystem::path& path) {
  std::ifstream input(path);
  if (!input) throw std::runtime_error("cannot open v38 input");
  Json value;
  input >> value;
  if (!input.good() && !input.eof()) {
    throw std::runtime_error("cannot parse v38 input");
  }
  return value;
}

std::map<std::string, std::string> ParseArguments(int argc, char** argv) {
  std::map<std::string, std::string> result;
  for (int index = 1; index < argc; index += 2) {
    if (index + 1 >= argc || std::string_view(argv[index]).substr(0, 2) !=
                                 "--") {
      throw std::invalid_argument("v38 arguments require --name value pairs");
    }
    const std::string name = std::string(argv[index]).substr(2);
    if (!result.emplace(name, argv[index + 1]).second) {
      throw std::invalid_argument("v38 argument is duplicated");
    }
  }
  if (result.size() != 1 || !result.contains("input")) {
    throw std::invalid_argument("v38 runner accepts only --input");
  }
  return result;
}

std::vector<double> RootPolicy(
    const algorithms::ExternalSamplingMCCFRSolver& solver,
    const std::shared_ptr<const duel::ai::SampledBeliefSubgame>& game) {
  std::unique_ptr<open_spiel::State> state = game->NewInitialState();
  state->ApplyAction(0);
  const open_spiel::ActionsAndProbs policy =
      solver.AveragePolicy()->GetStatePolicy(*state);
  std::map<open_spiel::Action, double> mapped;
  for (const auto& [action, probability] : policy) {
    if (!mapped.emplace(action, probability).second ||
        !std::isfinite(probability) || probability < 0) {
      throw std::runtime_error("v38 root policy is invalid");
    }
  }
  std::vector<double> result;
  result.reserve(game->RootLegalActions().size());
  for (open_spiel::Action action : game->RootLegalActions()) {
    const auto found = mapped.find(action);
    if (found == mapped.end()) {
      throw std::runtime_error("v38 root policy action is absent");
    }
    result.push_back(found->second);
  }
  const double sum = std::accumulate(result.begin(), result.end(), 0.0);
  if (mapped.size() != result.size() || std::abs(sum - 1) > 1e-12) {
    throw std::runtime_error("v38 root policy does not sum to one");
  }
  return result;
}

Json RunSeed(
    int seed,
    const std::shared_ptr<const duel::ai::SampledBeliefSubgame>& game) {
  algorithms::ExternalSamplingMCCFRSolver solver(*game, seed);
  Json policies = Json::array();
  int completed = 0;
  for (int checkpoint : kCheckpoints) {
    for (; completed < checkpoint; ++completed) solver.RunIteration();
    policies.push_back({{"iteration", checkpoint},
                        {"probabilities", RootPolicy(solver, game)}});
  }
  return {{"seed", seed}, {"checkpoints", std::move(policies)}};
}

Json Run(const Json& input) {
  const auto started = std::chrono::steady_clock::now();
  if (!input.is_object() || input.size() != 9 ||
      input.value("contract_id", "") != kInputContract ||
      input.value("schema_version", 0) != 1 ||
      input.value("world_support", 0) != kWorlds ||
      input.value("solver_seeds", std::vector<int>{}) !=
          std::vector<int>(kSeeds.begin(), kSeeds.end()) ||
      input.value("checkpoints", std::vector<int>{}) !=
          std::vector<int>(kCheckpoints.begin(), kCheckpoints.end()) ||
      !input.contains("conditional_root") ||
      !input.contains("root_actor") || !input.contains("legal_actions") ||
      !input.contains("worlds")) {
    throw std::runtime_error("v38 input contract differs");
  }
  const std::vector<open_spiel::Action> legal_actions =
      input.at("legal_actions");
  const std::vector<std::string> serializations = input.at("worlds");
  if (legal_actions.size() < 2 || serializations.size() != kWorlds ||
      std::set<std::string>(serializations.begin(), serializations.end()).size()
          != kWorlds ||
      !std::is_sorted(legal_actions.begin(), legal_actions.end()) ||
      std::adjacent_find(legal_actions.begin(), legal_actions.end()) !=
          legal_actions.end()) {
    throw std::runtime_error("v38 root lattice differs");
  }
  std::vector<duel::ai::SampledBeliefWorld> worlds;
  worlds.reserve(kWorlds);
  for (std::size_t index = 0; index < serializations.size(); ++index) {
    worlds.push_back({"world-" + std::to_string(index),
                      serializations[index], 1.0 / kWorlds});
  }
  const auto underlying = open_spiel::LoadGame("seven_wonders_duel");
  const auto game = std::make_shared<duel::ai::SampledBeliefSubgame>(
      underlying, std::move(worlds), input.at("conditional_root"));
  if (game->RootActor() != input.at("root_actor").get<int>() ||
      game->RootLegalActions() != legal_actions ||
      game->CachedNodeCount() != 0) {
    throw std::runtime_error("v38 sampled-belief boundary differs");
  }

  std::vector<std::future<Json>> futures;
  futures.reserve(kSeeds.size());
  for (int seed : kSeeds) {
    futures.push_back(std::async(
        std::launch::async, [seed, game] { return RunSeed(seed, game); }));
  }
  Json runs = Json::array();
  for (std::future<Json>& future : futures) runs.push_back(future.get());
  const double elapsed = std::chrono::duration<double>(
                             std::chrono::steady_clock::now() - started)
                             .count();
  const struct rusage usage = [] {
    struct rusage value {};
    if (getrusage(RUSAGE_SELF, &value) != 0) {
      throw std::runtime_error("v38 getrusage failed");
    }
    return value;
  }();
  return {
      {"contract_id", kOutputContract},
      {"schema_version", 1},
      {"root_actor", game->RootActor()},
      {"legal_actions", game->RootLegalActions()},
      {"world_support", game->Worlds().size()},
      {"conditional_root", game->ConditionalRoot()},
      {"cached_node_count", game->CachedNodeCount()},
      {"root_information_hash",
       protocol::StableBytesHash(game->RootInformationState())},
      {"runs", std::move(runs)},
      {"metrics",
       {{"elapsed_seconds", elapsed},
        {"peak_rss_kib", usage.ru_maxrss},
        {"seed_workers", kSeeds.size()},
        {"solver_seeds", kSeeds},
        {"checkpoints", kCheckpoints},
        {"average_type", "simple"},
        {"algorithm", "external-sampling-mccfr"}}},
  };
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const auto arguments = ParseArguments(argc, argv);
    std::cout << Run(ReadJson(arguments.at("input"))).dump() << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
