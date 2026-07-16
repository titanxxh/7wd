#include <algorithm>
#include <barrier>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string_view>
#include <thread>
#include <vector>

#include "cpp/game/seven_wonders_duel.h"
#include "open_spiel/spiel.h"

namespace duel = open_spiel::seven_wonders_duel;
using Clock = std::chrono::steady_clock;

struct Sample {
  std::unique_ptr<open_spiel::State> state;
  open_spiel::Action action;
};

struct SingleResult {
  double operations_per_second;
  double p95_microseconds;
  std::uint64_t checksum;
};

struct MultiResult {
  double operations_per_second;
  std::uint64_t checksum;
};

std::uint64_t Next(std::uint64_t& value) {
  value += 0x9e3779b97f4a7c15ULL;
  std::uint64_t result = value;
  result = (result ^ (result >> 30)) * 0xbf58476d1ce4e5b9ULL;
  result = (result ^ (result >> 27)) * 0x94d049bb133111ebULL;
  return result ^ (result >> 31);
}

std::vector<Sample> BuildSamples(const open_spiel::Game& game) {
  std::uint64_t chance_seed = 100000;
  std::uint64_t action_seed = 1100000;
  auto state = game.NewInitialState();
  std::vector<Sample> samples;
  while (!state->IsTerminal()) {
    open_spiel::Action action;
    if (state->IsChanceNode()) {
      const auto outcomes = state->ChanceOutcomes();
      action = outcomes[Next(chance_seed) % outcomes.size()].first;
    } else {
      const auto actions = state->LegalActions();
      action = actions[Next(action_seed) % actions.size()];
      samples.push_back({state->Clone(), action});
    }
    state->ApplyAction(action);
  }
  if (samples.empty()) std::abort();
  return samples;
}

std::uint64_t Apply(const Sample& sample) {
  auto child = sample.state->Clone();
  child->ApplyAction(sample.action);
  return static_cast<std::uint64_t>(child->MoveNumber());
}

SingleResult RunSingle(const std::vector<Sample>& samples,
                       std::chrono::seconds duration) {
  std::vector<std::int64_t> latencies;
  latencies.reserve(samples.size() * 20000);
  std::uint64_t checksum = 0;
  std::size_t index = 0;
  const auto begin = Clock::now();
  const auto deadline = begin + duration;
  do {
    const auto operation_begin = Clock::now();
    checksum += Apply(samples[index]);
    latencies.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(
                            Clock::now() - operation_begin)
                            .count());
    index = (index + 1) % samples.size();
  } while (Clock::now() < deadline);
  const double elapsed =
      std::chrono::duration<double>(Clock::now() - begin).count();
  const std::size_t p95_index = (latencies.size() * 95 + 99) / 100 - 1;
  std::nth_element(latencies.begin(), latencies.begin() + p95_index,
                   latencies.end());
  return {latencies.size() / elapsed, latencies[p95_index] / 1000.0,
          checksum};
}

MultiResult RunMulti(const std::vector<Sample>& samples,
                     std::chrono::seconds duration, int workers) {
  std::vector<std::uint64_t> counts(workers);
  std::vector<std::uint64_t> checksums(workers);
  Clock::time_point begin;
  Clock::time_point deadline;
  std::barrier start(workers + 1, [&] {
    begin = Clock::now();
    deadline = begin + duration;
  });
  std::vector<std::thread> threads;
  threads.reserve(workers);
  for (int worker = 0; worker < workers; ++worker) {
    threads.emplace_back([&, worker] {
      std::size_t index = static_cast<std::size_t>(worker) % samples.size();
      start.arrive_and_wait();
      do {
        checksums[worker] += Apply(samples[index]);
        ++counts[worker];
        index = (index + 1) % samples.size();
      } while (Clock::now() < deadline);
    });
  }
  start.arrive_and_wait();
  for (auto& thread : threads) thread.join();
  std::uint64_t operations = 0;
  std::uint64_t checksum = 0;
  for (int worker = 0; worker < workers; ++worker) {
    operations += counts[worker];
    checksum += checksums[worker];
  }
  return {operations / std::chrono::duration<double>(duration).count(),
          checksum};
}

double Median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  return values[values.size() / 2];
}

int main(int argc, char** argv) {
  const bool smoke = argc == 2 && std::string_view(argv[1]) == "--smoke";
  if (argc != 1 && !smoke) return EXIT_FAILURE;
  const int rounds = smoke ? 1 : 5;
  const int workers = 32;
  const std::chrono::seconds duration(smoke ? 1 : 30);
  const auto game = open_spiel::LoadGame("seven_wonders_duel");
  const auto samples = BuildSamples(*game);
  std::vector<double> single_rates;
  std::vector<double> p95_values;
  std::vector<double> multi_rates;
  std::uint64_t checksum = 0;
  for (int round = 1; round <= rounds; ++round) {
    const auto single = RunSingle(samples, duration);
    const auto multi = RunMulti(samples, duration, workers);
    single_rates.push_back(single.operations_per_second);
    p95_values.push_back(single.p95_microseconds);
    multi_rates.push_back(multi.operations_per_second);
    checksum += single.checksum + multi.checksum;
    std::printf(
        "round=%d seconds=%lld samples=%zu workers=%d single_ops_s=%.2f "
        "p95_us=%.3f aggregate_ops_s=%.2f\n",
        round, static_cast<long long>(duration.count()), samples.size(),
        workers, single.operations_per_second, single.p95_microseconds,
        multi.operations_per_second);
  }
  const double median_single = Median(single_rates);
  const double median_p95 = Median(p95_values);
  const double median_multi = Median(multi_rates);
  std::printf(
      "median_single_ops_s=%.2f median_p95_us=%.3f "
      "median_aggregate_ops_s=%.2f checksum=%llu\n",
      median_single, median_p95, median_multi,
      static_cast<unsigned long long>(checksum));
  if (!smoke &&
      (median_single < 100000 || median_p95 > 10 || median_multi < 1000000)) {
    return EXIT_FAILURE;
  }
}
