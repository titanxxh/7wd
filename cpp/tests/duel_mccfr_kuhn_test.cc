#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <source_location>
#include <string>
#include <string_view>
#include <vector>

#include "open_spiel/algorithms/cfr.h"
#include "open_spiel/algorithms/expected_returns.h"
#include "open_spiel/algorithms/external_sampling_mccfr.h"
#include "open_spiel/algorithms/tabular_exploitability.h"
#include "open_spiel/spiel.h"

namespace algorithms = open_spiel::algorithms;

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

struct SolverResult {
  double value;
  double exploitability;
  double nash_conv;
  std::string policy;
};

SolverResult Solve(const open_spiel::Game& game, int seed) {
  algorithms::ExternalSamplingMCCFRSolver solver(game, seed);
  for (int iteration = 0; iteration < 200000; ++iteration) {
    solver.RunIteration();
  }
  const auto average_policy = solver.AveragePolicy();
  const auto* cfr_policy =
      dynamic_cast<const algorithms::CFRAveragePolicy*>(average_policy.get());
  Check(cfr_policy != nullptr);
  const auto returns = algorithms::ExpectedReturns(
      *game.NewInitialState(), *average_policy, -1);
  Check(returns.size() == 2);
  return {
      returns[0],
      algorithms::Exploitability(game, *average_policy),
      algorithms::NashConv(game, *average_policy),
      cfr_policy->AsTabular().ToStringSorted(),
  };
}

int main() {
  constexpr std::array<int, 5> kSeeds{11, 23, 37, 53, 71};
  const auto game = open_spiel::LoadGame("kuhn_poker");
  Check(game->NumPlayers() == 2);
  Check(game->UtilitySum().has_value());
  Check(*game->UtilitySum() == 0);

  double value_sum = 0;
  std::vector<double> exploitabilities;
  for (const int seed : kSeeds) {
    const SolverResult result = Solve(*game, seed);
    const SolverResult replay = Solve(*game, seed);
    Check(result.policy == replay.policy);
    Check(std::abs(result.nash_conv - 2 * result.exploitability) <= 1e-12);
    value_sum += result.value;
    exploitabilities.push_back(result.exploitability);
    std::printf(
        "seed=%d value=%.12f exploitability=%.12f nash_conv=%.12f "
        "policy_hash=%016llx\n",
        seed, result.value, result.exploitability, result.nash_conv,
        static_cast<unsigned long long>(StableHash(result.policy)));
  }

  std::sort(exploitabilities.begin(), exploitabilities.end());
  const double mean_value = value_sum / kSeeds.size();
  const double median_exploitability = exploitabilities[2];
  std::printf("mean_value=%.12f median_exploitability=%.12f\n", mean_value,
              median_exploitability);
  Check(std::abs(mean_value + 1.0 / 18.0) <= 0.01);
  Check(median_exploitability <= 0.02);
}
