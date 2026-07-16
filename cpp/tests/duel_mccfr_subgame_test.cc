#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <memory>
#include <source_location>
#include <string>
#include <string_view>
#include <vector>

#include "cpp/generated/material_data.h"
#include "cpp/testing/duel_subgame_fixtures.h"
#include "open_spiel/algorithms/cfr.h"
#include "open_spiel/algorithms/expected_returns.h"
#include "open_spiel/algorithms/external_sampling_mccfr.h"
#include "open_spiel/algorithms/tabular_exploitability.h"
#include "open_spiel/policy.h"
#include "open_spiel/spiel.h"

namespace algorithms = open_spiel::algorithms;
namespace generated = open_spiel::seven_wonders_duel::generated;
namespace testing = open_spiel::seven_wonders_duel::testing;

constexpr std::array<int, 5> kSolverSeeds{11, 23, 37, 53, 71};
constexpr int kReplaySeed = 11;
static_assert(kSolverSeeds[0] == kReplaySeed);

void Check(bool condition,
           std::source_location location = std::source_location::current()) {
  if (!condition) {
    std::fprintf(stderr, "check failed at line %u\n", location.line());
    std::abort();
  }
}

std::uint64_t StableHash(std::string_view value) {
  std::uint64_t hash = 1469598103934665603ULL;
  for (const unsigned char byte : value) {
    hash ^= byte;
    hash *= 1099511628211ULL;
  }
  return hash;
}

std::string FormatMccfrSeedSummary() {
  std::string result =
      R"({"kind":"duel_mccfr_seed_audit","solver_seeds":[)";
  for (std::size_t index = 0; index < kSolverSeeds.size(); ++index) {
    if (index != 0) result += ',';
    result += std::to_string(kSolverSeeds[index]);
  }
  result += R"(],"replay_seeds":[)" + std::to_string(kReplaySeed) + "]}";
  return result;
}

void MccfrSeedSummaryReportsOnlyActuallyReplayedSeed() {
  const std::string first = FormatMccfrSeedSummary();
  const std::string second = FormatMccfrSeedSummary();
  Check(first == second);
  Check(first ==
        R"({"kind":"duel_mccfr_seed_audit","solver_seeds":[11,23,37,53,71],"replay_seeds":[11]})");
}

struct SolverResult {
  double value;
  double exploitability;
  double nash_conv;
  std::string policy;
  struct Checkpoint {
    int iteration;
    double value;
    double exploitability;
    double nash_conv;
  };
  std::vector<Checkpoint> checkpoints;
};

struct FixtureResult {
  testing::DuelSubgameFixture fixture;
  double uniform_exploitability = 0;
  double uniform_nash_conv = 0;
  SolverResult cfr;
  std::vector<SolverResult> mccfr;
  double median_exploitability = 0;
};

SolverResult Evaluate(const open_spiel::Game& game,
                      const std::shared_ptr<open_spiel::Policy>& policy) {
  const auto* cfr_policy =
      dynamic_cast<const algorithms::CFRAveragePolicy*>(policy.get());
  Check(cfr_policy != nullptr);
  const auto returns = algorithms::ExpectedReturns(
      *game.NewInitialState(), *policy, -1, false);
  Check(returns.size() == 2);
  return {returns[0], algorithms::Exploitability(game, *policy),
          algorithms::NashConv(game, *policy, true),
          cfr_policy->AsTabular().ToStringSorted(), {}};
}

SolverResult SolveCfr(const open_spiel::Game& game) {
  algorithms::CFRSolver solver(game);
  for (int iteration = 0; iteration < 200000; ++iteration) {
    solver.EvaluateAndUpdatePolicy();
  }
  return Evaluate(game, solver.AveragePolicy());
}

SolverResult SolveMccfr(const open_spiel::Game& game, int seed) {
  algorithms::ExternalSamplingMCCFRSolver solver(game, seed);
  std::vector<SolverResult::Checkpoint> checkpoints;
  for (int iteration = 1; iteration <= 500000; ++iteration) {
    solver.RunIteration();
    if (iteration % 100000 == 0) {
      SolverResult result = Evaluate(game, solver.AveragePolicy());
      checkpoints.push_back({iteration, result.value, result.exploitability,
                             result.nash_conv});
      if (iteration == 500000) {
        result.checkpoints = std::move(checkpoints);
        return result;
      }
    }
  }
  std::abort();
}

void WriteArtifacts(const testing::DuelSubgameFixture& fixture,
                    const std::array<int, 5>& seeds,
                    const std::vector<SolverResult>& results,
                    const SolverResult& replay) {
  const std::filesystem::path directory =
      std::filesystem::path("artifacts/mccfr") / fixture.name;
  std::filesystem::create_directories(directory);
  std::ofstream metrics(directory / "checkpoints.tsv", std::ios::trunc);
  metrics << "wonder_contract_sha256\t" << generated::kWonderContractSha256
          << '\n';
  metrics << "seed\titeration\tvalue\texploitability\tnash_conv\n";
  metrics << std::setprecision(17);
  for (std::size_t index = 0; index < seeds.size(); ++index) {
    for (const SolverResult::Checkpoint& checkpoint :
         results[index].checkpoints) {
      metrics << seeds[index] << '\t' << checkpoint.iteration << '\t'
              << checkpoint.value << '\t' << checkpoint.exploitability
              << '\t' << checkpoint.nash_conv << '\n';
    }
    std::ofstream policy(directory /
                             ("seed-" + std::to_string(seeds[index]) +
                              ".policy"),
                         std::ios::trunc);
    policy << results[index].policy;
    Check(policy.good());
  }
  std::ofstream replay_policy(
      directory /
          ("seed-" + std::to_string(kReplaySeed) + "-replay.policy"),
      std::ios::trunc);
  replay_policy << replay.policy;
  Check(metrics.good());
  Check(replay_policy.good());
}

FixtureResult SolveFixture(const testing::DuelSubgameFixture& fixture) {
  open_spiel::UniformPolicy uniform_policy;
  const double uniform_exploitability =
      algorithms::Exploitability(*fixture.game, uniform_policy);
  const double uniform_nash_conv =
      algorithms::NashConv(*fixture.game, uniform_policy, true);
  auto cfr_run = std::async(
      std::launch::async,
      [game = fixture.game] { return SolveCfr(*game); });

  std::vector<std::future<SolverResult>> solver_runs;
  solver_runs.reserve(kSolverSeeds.size());
  for (const int seed : kSolverSeeds) {
    solver_runs.push_back(std::async(
        std::launch::async,
        [game = fixture.game, seed] { return SolveMccfr(*game, seed); }));
  }
  auto replay_run = std::async(
      std::launch::async, [game = fixture.game] {
        return SolveMccfr(*game, kReplaySeed);
      });

  std::vector<double> exploitabilities;
  std::vector<SolverResult> results;
  results.reserve(kSolverSeeds.size());
  for (std::future<SolverResult>& run : solver_runs) {
    results.push_back(run.get());
  }
  const SolverResult cfr = cfr_run.get();
  const SolverResult replay = replay_run.get();
  WriteArtifacts(fixture, kSolverSeeds, results, replay);
  Check(results[0].policy == replay.policy);
  for (std::size_t index = 0; index < kSolverSeeds.size(); ++index) {
    const SolverResult& result = results[index];
    Check(result.checkpoints.size() == 5);
    for (std::size_t checkpoint = 0; checkpoint < 5; ++checkpoint) {
      Check(result.checkpoints[checkpoint].iteration ==
            static_cast<int>((checkpoint + 1) * 100000));
      Check(std::abs(result.checkpoints[checkpoint].nash_conv -
                     2 * result.checkpoints[checkpoint].exploitability) <=
            1e-12);
    }
    Check(result.checkpoints.back().value == result.value);
    Check(result.checkpoints.back().exploitability == result.exploitability);
    Check(result.checkpoints.back().nash_conv == result.nash_conv);
    Check(std::abs(result.nash_conv - 2 * result.exploitability) <= 1e-12);
    Check(std::abs(result.value - cfr.value) <= 0.02);
    exploitabilities.push_back(result.exploitability);
  }
  std::sort(exploitabilities.begin(), exploitabilities.end());
  const double median_exploitability = exploitabilities[2];
  Check(fixture.node_count <= 1000000);
  if (uniform_exploitability <= 0 || median_exploitability > 0.05 ||
      median_exploitability > uniform_exploitability * 0.2) {
    std::fprintf(
        stderr,
        "failed convergence fixture=%s nodes=%zu uniform=%.12f "
        "median=%.12f ratio=%.12f cfr_value=%.12f cfr_exploitability=%.12f\n",
        fixture.name.c_str(), fixture.node_count, uniform_exploitability,
        median_exploitability,
        uniform_exploitability > 0
            ? median_exploitability / uniform_exploitability
            : 0,
        cfr.value, cfr.exploitability);
    for (std::size_t index = 0; index < kSolverSeeds.size(); ++index) {
      std::fprintf(stderr,
                   "fixture=%s seed=%d value=%.12f exploitability=%.12f\n",
                   fixture.name.c_str(), kSolverSeeds[index],
                   results[index].value,
                   results[index].exploitability);
    }
  }
  Check(uniform_exploitability > 0);
  Check(median_exploitability <= 0.05);
  Check(median_exploitability <= uniform_exploitability * 0.2);
  return {fixture, uniform_exploitability, uniform_nash_conv, cfr,
          std::move(results), median_exploitability};
}

void PrintResult(const FixtureResult& result) {
  std::printf(
      "fixture=%s worlds=%zu nodes=%zu uniform_exploitability=%.12f "
      "uniform_nash_conv=%.12f cfr_value=%.12f "
      "cfr_exploitability=%.12f\n",
      result.fixture.name.c_str(), result.fixture.game->Worlds().size(),
      result.fixture.node_count, result.uniform_exploitability,
      result.uniform_nash_conv, result.cfr.value,
      result.cfr.exploitability);
  for (std::size_t index = 0; index < kSolverSeeds.size(); ++index) {
    const SolverResult& solver = result.mccfr[index];
    std::printf(
        "fixture=%s seed=%d value=%.12f exploitability=%.12f "
        "nash_conv=%.12f policy_hash=%016llx\n",
        result.fixture.name.c_str(), kSolverSeeds[index], solver.value,
        solver.exploitability, solver.nash_conv,
        static_cast<unsigned long long>(StableHash(solver.policy)));
  }
  std::printf("fixture=%s median_exploitability=%.12f reduction=%.12f\n",
              result.fixture.name.c_str(), result.median_exploitability,
              1 - result.median_exploitability /
                      result.uniform_exploitability);
}

int main() {
  MccfrSeedSummaryReportsOnlyActuallyReplayedSeed();
  std::printf("%s\n", FormatMccfrSeedSummary().c_str());
  Check(generated::kWonderContractSha256 ==
        "f3f9226a2972e36c1b6f71d7441b3b2830615ed19a6800a2d1c76b22baa7e024");
  std::printf("wonder_contract_sha256=%s\n",
              std::string(generated::kWonderContractSha256).c_str());
  const auto underlying = open_spiel::LoadGame("seven_wonders_duel");
  const std::vector<testing::DuelSubgameFixture> fixtures{
      testing::BuildAgeThreeHiddenBuildingFixture(underlying),
      testing::BuildPrivateConspiracyFixture(underlying),
      testing::BuildPantheonPrivateSelectionFixture(underlying),
      testing::BuildAgoraSenateEndgameFixture(underlying)};
  std::vector<std::future<FixtureResult>> runs;
  runs.reserve(fixtures.size());
  for (const testing::DuelSubgameFixture& fixture : fixtures) {
    runs.push_back(std::async(std::launch::async,
                              [fixture] { return SolveFixture(fixture); }));
  }
  for (auto& run : runs) PrintResult(run.get());
}
