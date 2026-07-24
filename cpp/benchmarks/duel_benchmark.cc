#include <sys/resource.h>

#include <algorithm>
#include <array>
#include <barrier>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

#include "cpp/bots/duel_bots.h"
#include "cpp/evaluation/protocol.h"
#include "cpp/game/seven_wonders_duel.h"
#include "cpp/testing/duel_fixture_builder.h"
#include "open_spiel/spiel.h"

namespace swd = open_spiel::seven_wonders_duel;
namespace generated = open_spiel::seven_wonders_duel::generated;
using Clock = std::chrono::steady_clock;

enum class SampleCategory : std::uint8_t {
  kBaseline,
  kComplexPayment,
  kW06,
  kW13,
  kW16,
  kSenateInfluence,
  kImmediateVictory,
  kCount,
};

struct Sample {
  std::unique_ptr<open_spiel::State> state;
  open_spiel::Action action;
  SampleCategory category;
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

using CategoryCounts =
    std::array<std::size_t, static_cast<std::size_t>(SampleCategory::kCount)>;

std::uint64_t Next(std::uint64_t& value) {
  value += 0x9e3779b97f4a7c15ULL;
  std::uint64_t result = value;
  result = (result ^ (result >> 30)) * 0xbf58476d1ce4e5b9ULL;
  result = (result ^ (result >> 27)) * 0x94d049bb133111ebULL;
  return result ^ (result >> 31);
}

swd::MaterialIndex Material(swd::MaterialKind kind, std::int16_t id) {
  const auto material = swd::ToMaterialIndex({kind, id});
  if (!material) std::abort();
  return *material;
}

std::optional<open_spiel::Action> FindAction(
    const std::vector<open_spiel::Action>& actions,
    generated::ActionKind kind, int argument_index = -1,
    std::int16_t argument = 0) {
  for (open_spiel::Action action : actions) {
    const generated::CanonicalAction* canonical =
        generated::DecodeAction(action);
    if (canonical != nullptr && canonical->kind == kind &&
        (argument_index < 0 ||
         canonical->arguments[argument_index] == argument)) {
      return action;
    }
  }
  return std::nullopt;
}

open_spiel::Action ChanceAction(const swd::ChanceDescriptor& descriptor,
                                swd::MaterialIndex material) {
  const auto position =
      std::find(descriptor.sorted_material_ids.begin(),
                descriptor.sorted_material_ids.end(), material);
  if (position == descriptor.sorted_material_ids.end()) std::abort();
  return static_cast<open_spiel::Action>(
      position - descriptor.sorted_material_ids.begin());
}

Sample BuildComplexPaymentSample(const open_spiel::Game& game) {
  const swd::MaterialIndex w06 =
      Material(swd::MaterialKind::kWonder, 6);
  const swd::MaterialIndex w14 =
      Material(swd::MaterialKind::kWonder, 14);
  const swd::MaterialIndex building03 =
      Material(swd::MaterialKind::kBuilding, 3);
  const swd::MaterialIndex building39 =
      Material(swd::MaterialKind::kBuilding, 39);
  const swd::MaterialIndex progress03 =
      Material(swd::MaterialKind::kProgress, 3);
  const swd::MaterialIndex decree05 =
      Material(swd::MaterialKind::kDecree, 5);
  std::array<std::size_t, swd::kChanceScopeCount> chance_steps{};
  std::uint64_t chance_seed = 100000;
  auto state = game.NewInitialState();
  for (int step = 0; step < 700 && !state->IsTerminal(); ++step) {
    open_spiel::Action action;
    if (state->IsChanceNode()) {
      const auto& duel_state = static_cast<const swd::DuelState&>(*state);
      const auto descriptor = duel_state.CurrentChanceDescriptor();
      if (!descriptor) std::abort();
      const std::size_t scope = static_cast<std::size_t>(descriptor->scope);
      const std::size_t chance_step = chance_steps[scope]++;
      const auto outcomes = state->ChanceOutcomes();
      action = outcomes[Next(chance_seed) % outcomes.size()].first;
      std::optional<swd::MaterialIndex> forced;
      switch (descriptor->scope) {
        case swd::ChanceScope::kSetupWonderInitialPool:
          if (chance_step == 0) forced = w14;
          if (chance_step == 1) forced = w06;
          break;
        case swd::ChanceScope::kSetupAge1Base:
          if (chance_step == 3) forced = building03;
          break;
        case swd::ChanceScope::kSetupAge2Base:
          if (chance_step == 3) forced = building39;
          break;
        case swd::ChanceScope::kSetupProgressInitialPool:
          if (chance_step == 5) forced = progress03;
          break;
        case swd::ChanceScope::kSetupDecreeInitialPool:
        case swd::ChanceScope::kSetupDecreeBoard:
          if (chance_step == 0) forced = decree05;
          break;
        case swd::ChanceScope::kGreatLibraryBox:
          if (chance_step == 0) forced = progress03;
          break;
        default:
          break;
      }
      if (forced &&
          std::find(descriptor->sorted_material_ids.begin(),
                    descriptor->sorted_material_ids.end(), *forced) !=
              descriptor->sorted_material_ids.end()) {
        action = ChanceAction(*descriptor, *forced);
      }
    } else {
      const auto actions = state->LegalActions();
      const open_spiel::Player player = state->CurrentPlayer();
      std::optional<open_spiel::Action> selected;
      if (player == 1) {
        selected = FindAction(actions, generated::ActionKind::kSelectWonder,
                              0, 14);
      } else if (player == 0) {
        selected = FindAction(actions, generated::ActionKind::kSelectWonder,
                              0, 6);
      }
      if (!selected) {
        for (open_spiel::Action candidate : actions) {
          const generated::CanonicalAction* canonical =
              generated::DecodeAction(candidate);
          if (canonical != nullptr &&
              canonical->kind == generated::ActionKind::kSelectWonder &&
              canonical->arguments[0] != 6 &&
              canonical->arguments[0] != 14) {
            selected = candidate;
            break;
          }
        }
      }
      if (!selected) {
        selected = FindAction(actions, generated::ActionKind::kPlaceInfluence,
                              0, 6);
      }
      if (!selected && player == 0) {
        selected = FindAction(actions,
                              generated::ActionKind::kConstructBuilding, 0,
                              3);
      }
      if (!selected && player == 0) {
        for (open_spiel::Action candidate : actions) {
          const generated::CanonicalAction* canonical =
              generated::DecodeAction(candidate);
          if (canonical != nullptr &&
              canonical->kind == generated::ActionKind::kConstructWonder &&
              canonical->arguments[1] == 6 &&
              canonical->arguments[0] != 3 &&
              canonical->arguments[0] != 39) {
            selected = candidate;
            break;
          }
        }
      }
      if (!selected && player == 0) {
        selected = FindAction(
            actions, generated::ActionKind::kChooseProgressTokenFromBox, 0,
            3);
      }
      if (!selected && player == 1) {
        const auto construct39 = FindAction(
            actions, generated::ActionKind::kConstructBuilding, 0, 39);
        if (construct39) {
          auto payment_state = state->Clone();
          payment_state->ApplyAction(*construct39);
          const auto payment_actions = payment_state->LegalActions();
          const auto payment = std::find_if(
              payment_actions.begin(), payment_actions.end(),
              [](open_spiel::Action candidate) {
                return swd::DecodePaymentAction(candidate).has_value();
              });
          if (payment != payment_actions.end() &&
              std::count_if(payment_actions.begin(), payment_actions.end(),
                            [](open_spiel::Action candidate) {
                              return swd::DecodePaymentAction(candidate)
                                  .has_value();
                            }) >= 2) {
            return {std::move(payment_state), *payment,
                    SampleCategory::kComplexPayment};
          }
        }
      }
      if (!selected) {
        for (open_spiel::Action candidate : actions) {
          const generated::CanonicalAction* canonical =
              generated::DecodeAction(candidate);
          if (canonical != nullptr &&
              canonical->kind == generated::ActionKind::kDiscardBuilding &&
              canonical->arguments[0] != 3 &&
              canonical->arguments[0] != 39) {
            selected = candidate;
            break;
          }
        }
      }
      action = selected.value_or(actions.front());
    }
    state->ApplyAction(action);
  }
  std::abort();
}

Sample BuildImmediateVictorySample(const open_spiel::Game& game) {
  std::uint64_t chance_seed = 100003;
  std::uint64_t action_seed = 1100003;
  auto state = game.NewInitialState();
  while (!state->IsTerminal()) {
    open_spiel::Action action;
    if (state->IsChanceNode()) {
      const auto outcomes = state->ChanceOutcomes();
      action = outcomes[Next(chance_seed) % outcomes.size()].first;
    } else {
      const auto actions = state->LegalActions();
      action = actions[Next(action_seed) % actions.size()];
      const generated::CanonicalAction* canonical =
          generated::DecodeAction(action);
      if (canonical != nullptr &&
          canonical->kind == generated::ActionKind::kConstructBuilding &&
          canonical->arguments[0] == 33) {
        auto child = state->Clone();
        child->ApplyAction(action);
        if (child->IsTerminal()) {
          return {state->Clone(), action, SampleCategory::kImmediateVictory};
        }
      }
    }
    state->ApplyAction(action);
  }
  std::abort();
}

void AppendRepresentativeSample(std::vector<Sample>& samples,
                                std::size_t baseline_count,
                                generated::ActionKind kind,
                                SampleCategory category) {
  for (std::size_t index = 0; index < baseline_count; ++index) {
    const generated::CanonicalAction* canonical =
        generated::DecodeAction(samples[index].action);
    if (canonical != nullptr && canonical->kind == kind) {
      samples.push_back(
          {samples[index].state->Clone(), samples[index].action, category});
      return;
    }
  }
  std::abort();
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
      samples.push_back({state->Clone(), action, SampleCategory::kBaseline});
    }
    state->ApplyAction(action);
  }
  if (samples.empty()) std::abort();
  const std::size_t baseline_count = samples.size();
  AppendRepresentativeSample(
      samples, baseline_count,
      generated::ActionKind::kChooseProgressTokenFromBox,
      SampleCategory::kW06);
  AppendRepresentativeSample(samples, baseline_count,
                             generated::ActionKind::kChooseConspiracy,
                             SampleCategory::kW13);
  AppendRepresentativeSample(samples, baseline_count,
                             generated::ActionKind::kChooseDivinityDeck,
                             SampleCategory::kW16);
  AppendRepresentativeSample(samples, baseline_count,
                             generated::ActionKind::kPlaceInfluence,
                             SampleCategory::kSenateInfluence);
  samples.push_back(BuildComplexPaymentSample(game));
  samples.push_back(BuildImmediateVictorySample(game));
  return samples;
}

bool SampleMatchesCategory(const Sample& sample) {
  const generated::CanonicalAction* canonical =
      generated::DecodeAction(sample.action);
  switch (sample.category) {
    case SampleCategory::kBaseline:
      return true;
    case SampleCategory::kComplexPayment: {
      const auto actions = sample.state->LegalActions();
      return swd::DecodePaymentAction(sample.action).has_value() &&
             std::count_if(actions.begin(), actions.end(),
                           [](open_spiel::Action action) {
                             return swd::DecodePaymentAction(action)
                                 .has_value();
                           }) >= 2;
    }
    case SampleCategory::kW06:
      return canonical != nullptr &&
             canonical->kind ==
                 generated::ActionKind::kChooseProgressTokenFromBox;
    case SampleCategory::kW13:
      return canonical != nullptr &&
             canonical->kind == generated::ActionKind::kChooseConspiracy;
    case SampleCategory::kW16:
      return canonical != nullptr &&
             canonical->kind == generated::ActionKind::kChooseDivinityDeck;
    case SampleCategory::kSenateInfluence:
      return canonical != nullptr &&
             (canonical->kind == generated::ActionKind::kPlaceInfluence ||
              canonical->kind == generated::ActionKind::kMoveInfluence);
    case SampleCategory::kImmediateVictory: {
      if (canonical == nullptr ||
          canonical->kind != generated::ActionKind::kConstructBuilding ||
          canonical->arguments[0] < 1 || canonical->arguments[0] > 91 ||
          generated::kBuildings[canonical->arguments[0] - 1].item.military ==
              0) {
        return false;
      }
      const auto actions = sample.state->LegalActions();
      const std::size_t available_buildings =
          std::count_if(actions.begin(), actions.end(),
                        [](open_spiel::Action action) {
                          const generated::CanonicalAction* decoded =
                              generated::DecodeAction(action);
                          return decoded != nullptr &&
                                 decoded->kind == generated::ActionKind::
                                                      kDiscardBuilding;
                        });
      auto child = sample.state->Clone();
      child->ApplyAction(sample.action);
      const auto& duel_child = static_cast<const swd::DuelState&>(*child);
      return available_buildings > 1 && child->IsTerminal() &&
             swd::testing::DuelFixtureBuilder::Data(duel_child)
                     .terminal.reason == swd::TerminalReason::kMilitary;
    }
    case SampleCategory::kCount:
      return false;
  }
  return false;
}

CategoryCounts CountCategories(const std::vector<Sample>& samples) {
  CategoryCounts counts{};
  for (const Sample& sample : samples) {
    ++counts[static_cast<std::size_t>(sample.category)];
  }
  return counts;
}

bool CheckSampleInventory(const std::vector<Sample>& samples,
                          bool print_inventory = true) {
  const CategoryCounts counts = CountCategories(samples);
  bool valid = true;
  for (const Sample& sample : samples) {
    const auto actions = sample.state->LegalActions();
    valid &= std::find(actions.begin(), actions.end(), sample.action) !=
             actions.end();
    valid &= SampleMatchesCategory(sample);
  }
  if (print_inventory) {
    std::printf(
        "sample_categories baseline=%zu complex_payment=%zu w06=%zu w13=%zu "
        "w16=%zu senate_influence=%zu immediate_victory=%zu total=%zu\n",
        counts[0], counts[1], counts[2], counts[3], counts[4], counts[5],
        counts[6], samples.size());
  }
  for (std::size_t category = 1; category < counts.size(); ++category) {
    valid &= counts[category] == 1;
  }
  valid &= counts[0] == 119 && samples.size() == 125;
  return valid;
}

std::optional<swd::IsmctsProfile> ParseProfile(std::string_view value) {
  if (value == "l0") return swd::IsmctsProfile::kL0;
  if (value == "l1") return swd::IsmctsProfile::kL1;
  if (value == "l2") return swd::IsmctsProfile::kL2;
  if (value == "l3") return swd::IsmctsProfile::kL3;
  return std::nullopt;
}

std::string_view ProfileName(swd::IsmctsProfile profile) {
  switch (profile) {
    case swd::IsmctsProfile::kL0:
      return "l0";
    case swd::IsmctsProfile::kL1:
      return "l1";
    case swd::IsmctsProfile::kL2:
      return "l2";
    case swd::IsmctsProfile::kL3:
      return "l3";
  }
  std::abort();
}

bool IsFiniteJson(const nlohmann::json& value) {
  if (value.is_number_float()) return std::isfinite(value.get<double>());
  if (value.is_array()) {
    return std::all_of(value.begin(), value.end(), IsFiniteJson);
  }
  if (value.is_object()) {
    return std::all_of(value.begin(), value.end(), IsFiniteJson);
  }
  return true;
}

double PercentileMilliseconds(std::vector<std::int64_t> values,
                              std::size_t numerator) {
  std::sort(values.begin(), values.end());
  const std::size_t index = (values.size() * numerator + 99) / 100 - 1;
  return values[index] / 1000000.0;
}

nlohmann::json CategoryJson(const CategoryCounts& counts) {
  return {
      {"baseline", counts[0]},
      {"complex_payment", counts[1]},
      {"w06", counts[2]},
      {"w13", counts[3]},
      {"w16", counts[4]},
      {"senate_influence", counts[5]},
      {"immediate_victory", counts[6]},
  };
}

int RunIsmctsProfile(const std::vector<Sample>& samples,
                     swd::IsmctsProfile profile) {
  std::vector<std::int64_t> latencies;
  latencies.reserve(samples.size());
  std::uint64_t checksum = ::duel::evaluation::StableBytesHash("");
  std::size_t illegal_action_count = 0;
  std::size_t non_finite_count = 0;
  for (const Sample& sample : samples) {
    swd::IsmctsBot bot(profile);
    const auto begin = Clock::now();
    const auto result = bot.StepVerbose(*sample.state);
    latencies.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(
                            Clock::now() - begin)
                            .count());
    const auto actions = sample.state->LegalActions();
    illegal_action_count +=
        std::find(actions.begin(), actions.end(), result.first) == actions.end();
    const nlohmann::json verbose = nlohmann::json::parse(result.second);
    non_finite_count += !IsFiniteJson(verbose);
    checksum = ::duel::evaluation::StableBytesHashUpdate(
        checksum, std::to_string(result.first));
    checksum = ::duel::evaluation::StableBytesHashUpdate(checksum, "\n");
    checksum =
        ::duel::evaluation::StableBytesHashUpdate(checksum, result.second);
    checksum = ::duel::evaluation::StableBytesHashUpdate(checksum, "\n");
  }
  rusage usage{};
  if (getrusage(RUSAGE_SELF, &usage) != 0 || usage.ru_maxrss <= 0) {
    return EXIT_FAILURE;
  }
  char checksum_text[17];
  std::snprintf(checksum_text, sizeof(checksum_text), "%016llx",
                static_cast<unsigned long long>(checksum));
  const auto maximum = *std::max_element(latencies.begin(), latencies.end());
  const nlohmann::json output{
      {"benchmark_contract", "ismcts-single-decision-benchmark:v1"},
      {"profile", ProfileName(profile)},
      {"policy_contract_sha256", swd::IsmctsPolicyContractSha256(profile)},
      {"policy_id", swd::IsmctsPolicyId(profile)},
      {"category_counts", CategoryJson(CountCategories(samples))},
      {"decision_count", samples.size()},
      {"p50_ms", PercentileMilliseconds(latencies, 50)},
      {"p95_ms", PercentileMilliseconds(latencies, 95)},
      {"max_ms", maximum / 1000000.0},
      {"peak_rss_bytes", static_cast<std::uint64_t>(usage.ru_maxrss) * 1024},
      {"illegal_action_count", illegal_action_count},
      {"non_finite_count", non_finite_count},
      {"checksum", checksum_text},
  };
  std::printf("%s\n", output.dump().c_str());
  return illegal_action_count == 0 && non_finite_count == 0 ? EXIT_SUCCESS
                                                            : EXIT_FAILURE;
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
  const bool check_samples =
      argc == 2 && std::string_view(argv[1]) == "--check-samples";
  const bool profile_mode =
      argc == 3 && std::string_view(argv[1]) == "--ismcts-profile";
  const std::optional<swd::IsmctsProfile> profile =
      profile_mode ? ParseProfile(argv[2]) : std::nullopt;
  if ((argc != 1 && !smoke && !check_samples && !profile_mode) ||
      (profile_mode && !profile)) {
    return EXIT_FAILURE;
  }
  const int rounds = smoke ? 1 : 5;
  const int workers = 32;
  const std::chrono::seconds duration(smoke ? 1 : 30);
  const auto game = open_spiel::LoadGame("seven_wonders_duel");
  const auto samples = BuildSamples(*game);
  if (!CheckSampleInventory(samples, !profile_mode)) return EXIT_FAILURE;
  if (profile) return RunIsmctsProfile(samples, *profile);
  if (check_samples) return EXIT_SUCCESS;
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
