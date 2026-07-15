#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <source_location>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "cpp/game/seven_wonders_duel.h"
#include "cpp/testing/duel_fixture_builder.h"
#include "open_spiel/spiel.h"
#include "open_spiel/spiel_utils.h"

namespace duel = open_spiel::seven_wonders_duel;
namespace testing = open_spiel::seven_wonders_duel::testing;
using Json = nlohmann::json;

void Check(bool condition,
           std::source_location location = std::source_location::current()) {
  if (!condition) {
    std::fprintf(stderr, "check failed at line %u\n", location.line());
    std::abort();
  }
}

duel::ChanceScope Scope(std::uint32_t id) {
  return static_cast<duel::ChanceScope>(id);
}

duel::MaterialIndex Material(duel::MaterialKind kind, int id) {
  const auto material =
      duel::ToMaterialIndex({kind, static_cast<std::int16_t>(id)});
  Check(material.has_value());
  return *material;
}

std::vector<duel::MaterialIndex> Materials(duel::MaterialKind kind, int first,
                                           int count) {
  std::vector<duel::MaterialIndex> materials;
  for (int id = first; id < first + count; ++id) {
    materials.push_back(Material(kind, id));
  }
  return materials;
}

duel::DuelState& AsDuel(open_spiel::State& state) {
  auto* duel_state = dynamic_cast<duel::DuelState*>(&state);
  Check(duel_state != nullptr);
  return *duel_state;
}

const duel::DuelState& AsDuel(const open_spiel::State& state) {
  const auto* duel_state = dynamic_cast<const duel::DuelState*>(&state);
  Check(duel_state != nullptr);
  return *duel_state;
}

const duel::MaterialPlacement& Placement(const duel::DuelState& state,
                                         duel::MaterialKind kind, int id) {
  return testing::DuelFixtureBuilder::Data(state).materials[Material(kind, id)];
}

std::uint64_t Next(std::uint64_t& value) {
  value += 0x9e3779b97f4a7c15ULL;
  std::uint64_t result = value;
  result = (result ^ (result >> 30)) * 0xbf58476d1ce4e5b9ULL;
  result = (result ^ (result >> 27)) * 0x94d049bb133111ebULL;
  return result ^ (result >> 31);
}

struct DriveResult {
  int nodes = 0;
  double probability = 1;
};

DriveResult DriveChance(duel::DuelState& state, std::uint64_t& seed) {
  DriveResult result;
  while (state.CurrentPlayer() == open_spiel::kChancePlayerId) {
    const auto descriptor = state.CurrentChanceDescriptor();
    Check(descriptor.has_value());
    const auto outcomes = state.ChanceOutcomes();
    Check(!outcomes.empty());
    Check(outcomes.size() == descriptor->sorted_material_ids.size());
    Check(outcomes.size() <= 25);
    double sum = 0;
    for (std::size_t slot = 0; slot < outcomes.size(); ++slot) {
      Check(outcomes[slot].first == static_cast<open_spiel::Action>(slot));
      Check(outcomes[slot].second > 0);
      sum += outcomes[slot].second;
    }
    Check(std::abs(sum - 1) <= 1e-12);
    const std::size_t slot = Next(seed) % outcomes.size();
    result.probability *= outcomes[slot].second;
    state.ApplyAction(outcomes[slot].first);
    ++result.nodes;
  }
  return result;
}

DriveResult DriveFirstSlots(duel::DuelState& state) {
  DriveResult result;
  while (state.CurrentPlayer() == open_spiel::kChancePlayerId) {
    const auto outcomes = state.ChanceOutcomes();
    Check(!outcomes.empty());
    double sum = 0;
    for (std::size_t slot = 0; slot < outcomes.size(); ++slot) {
      Check(outcomes[slot].first == static_cast<open_spiel::Action>(slot));
      Check(outcomes[slot].second > 0);
      sum += outcomes[slot].second;
    }
    Check(std::abs(sum - 1) <= 1e-12);
    result.probability *= outcomes.front().second;
    state.ApplyAction(outcomes.front().first);
    ++result.nodes;
  }
  return result;
}

std::vector<duel::ChanceTapeEntry>
TapeFrom(const std::vector<duel::ChanceInvocation>& invocations) {
  std::vector<duel::ChanceTapeEntry> tape;
  tape.reserve(invocations.size());
  for (const auto& invocation : invocations) {
    tape.push_back({invocation.scope, invocation.invocation_index,
                    invocation.initial_candidates, invocation.outcome});
  }
  return tape;
}

void RegistryAndInitialDescriptorAreFrozen() {
  using Key = std::tuple<std::string_view, std::string_view, std::string_view>;
  const std::array<Key, 31> expected{{
      {"wonder", "deck", "setup_initial_pool"},
      {"wonder", "selection", "setup_selected_pool"},
      {"wonder", "selection1", "setup_draft_round_1"},
      {"wonder", "selection2", "setup_draft_round_2"},
      {"building", "senators", "setup_senator_deck"},
      {"building", "age1", "setup_age_base"},
      {"building", "age1", "setup_add_senators"},
      {"building", "age2", "setup_age_base"},
      {"building", "age2", "setup_add_senators"},
      {"building", "age3", "setup_age_base"},
      {"building", "grandtemples", "setup_grand_temples"},
      {"building", "age3", "setup_add_grand_temples"},
      {"building", "age3", "setup_add_senators"},
      {"progress_token", "deck", "setup_initial_pool"},
      {"progress_token", "board", "setup_board"},
      {"divinity", "mythology1", "setup_mythology_deck"},
      {"divinity", "mythology2", "setup_mythology_deck"},
      {"divinity", "mythology3", "setup_mythology_deck"},
      {"divinity", "mythology4", "setup_mythology_deck"},
      {"divinity", "mythology5", "setup_mythology_deck"},
      {"mythology_token", "deck", "setup_initial_pool"},
      {"mythology_token", "board", "setup_board"},
      {"offering_token", "board", "setup_board"},
      {"decree", "deck", "setup_initial_pool"},
      {"decree", "board", "setup_board"},
      {"conspiracy", "deck", "setup_initial_pool"},
      {"progress_token", "box", "great_library"},
      {"progress_token", "selection", "great_library"},
      {"progress_token", "box", "enki"},
      {"progress_token", "selection", "obscurantism"},
      {"progress_token", "selection", "espionage"},
  }};

  static_assert(duel::kChanceScopeCount == 31);
  static_assert(duel::kSetupChanceScopeCount == 26);
  static_assert(duel::kChanceScopeRegistryVersion == 1);
  Check(duel::kChanceScopeRegistrySha256 ==
        "ce6e5b115bac55781672c828b8bea4f800a7907068d3253827f4ab7749ed89b0");
  const auto& registry = duel::ChanceScopeRegistry();
  Check(registry.size() == expected.size());
  std::string canonical = "version=1\n";
  std::set<Key> unique;
  for (std::size_t index = 0; index < registry.size(); ++index) {
    const auto& entry = registry[index];
    Check(static_cast<std::uint32_t>(entry.scope) == index);
    const Key key{entry.deck, entry.location, entry.reason};
    Check(key == expected[index]);
    Check(!entry.deck.empty() && !entry.location.empty() &&
          !entry.reason.empty());
    Check(unique.insert(key).second);
    Check(entry.reason != "gate" && entry.reason != "curia" &&
          entry.reason != "conspire");
    canonical += std::to_string(index) + "|" + std::string(entry.deck) + "|" +
                 std::string(entry.location) + "|" + std::string(entry.reason) +
                 "\n";
  }
  Check(duel::ChanceScopeRegistryCanonicalBytes() == canonical);

  auto game = open_spiel::LoadGame("seven_wonders_duel");
  Check(game->MaxChanceOutcomes() == 25);
  Check(game->MaxChanceNodesInHistory() == 512);
  auto state = game->NewInitialState();
  Check(state->CurrentPlayer() == open_spiel::kChancePlayerId);
  const auto descriptor = AsDuel(*state).CurrentChanceDescriptor();
  Check(descriptor.has_value());
  Check(descriptor->scope == Scope(0));
  Check(descriptor->invocation_index == 0);
  Check(descriptor->sorted_material_ids ==
        Materials(duel::MaterialKind::kWonder, 1, 16));
  const auto outcomes = state->ChanceOutcomes();
  Check(outcomes.size() == 16);
  Check(state->LegalActions() ==
        std::vector<open_spiel::Action>(
            {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}));
  for (std::size_t slot = 0; slot < outcomes.size(); ++slot) {
    Check(outcomes[slot].first == static_cast<open_spiel::Action>(slot));
    Check(outcomes[slot].second == 1.0 / 16);
    Check(descriptor->sorted_material_ids[slot] ==
          Material(duel::MaterialKind::kWonder, static_cast<int>(slot) + 1));
  }

  const auto progress = Materials(duel::MaterialKind::kProgress, 1, 3);
  auto library_scope = testing::DuelFixtureBuilder::NewIsolatedShuffle(
      game, Scope(26), progress, false);
  auto enki_scope = testing::DuelFixtureBuilder::NewIsolatedShuffle(
      game, Scope(28), progress, false);
  const std::string library_action =
      library_scope->ActionToString(open_spiel::kChancePlayerId, 0);
  const std::string enki_action =
      enki_scope->ActionToString(open_spiel::kChancePlayerId, 0);
  Check(library_action == "chance:26:0:" + std::to_string(progress[0]));
  Check(enki_action == "chance:28:0:" + std::to_string(progress[0]));
  Check(library_action != enki_action);
}

void EnumerateShuffle(
    const duel::DuelState& state, double probability,
    std::map<std::vector<duel::MaterialIndex>, double>& permutations) {
  if (state.CurrentPlayer() != open_spiel::kChancePlayerId) {
    const auto ledger = state.ChanceInvocationsSince(0);
    Check(ledger.size() == 1);
    Check(ledger[0].complete);
    Check(state.MoveNumber() == 2);
    Check(state.FullHistory().size() == 2);
    Check(std::all_of(state.FullHistory().begin(), state.FullHistory().end(),
                      [](const auto& entry) {
                        return entry.player == open_spiel::kChancePlayerId &&
                               entry.action >= 0 && entry.action < 3;
                      }));
    permutations[ledger[0].outcome] += probability;
    return;
  }
  const auto descriptor = state.CurrentChanceDescriptor();
  Check(descriptor.has_value());
  const auto outcomes = state.ChanceOutcomes();
  Check(outcomes.size() == descriptor->sorted_material_ids.size());
  for (const auto& [action, action_probability] : outcomes) {
    auto child_base = state.Clone();
    auto& child = AsDuel(*child_base);
    child.ApplyAction(action);
    EnumerateShuffle(child, probability * action_probability, permutations);
  }
}

void ShuffleNodesAndDeterministicInvocationsAreExact() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  const auto candidates = Materials(duel::MaterialKind::kProgress, 1, 3);
  auto state = testing::DuelFixtureBuilder::NewIsolatedShuffle(
      game, Scope(28), candidates, true);
  Check(state->ChanceInvocationsSince(0).empty());
  auto partially_sampled_base = state->Clone();
  auto& partially_sampled = AsDuel(*partially_sampled_base);
  partially_sampled.ApplyAction(0);
  Check(partially_sampled.ChanceInvocationsSince(0).empty());
  partially_sampled.ApplyAction(0);
  const auto completed_invocations =
      partially_sampled.ChanceInvocationsSince(0);
  Check(completed_invocations.size() == 1);
  Check(completed_invocations[0].complete);
  std::map<std::vector<duel::MaterialIndex>, double> permutations;
  EnumerateShuffle(*state, 1, permutations);
  Check(permutations.size() == 6);
  for (const auto& [permutation, probability] : permutations) {
    Check(permutation.size() == 3);
    Check(std::abs(probability - 1.0 / 6) <= 1e-12);
  }

  auto empty = testing::DuelFixtureBuilder::NewIsolatedShuffle(game, Scope(28),
                                                               {}, true);
  Check(empty->CurrentPlayer() != open_spiel::kChancePlayerId);
  Check(empty->MoveNumber() == 0);
  Check(empty->InvocationCount(Scope(28)) == 1);
  const auto empty_ledger = empty->ChanceInvocationsSince(0);
  Check(empty_ledger.size() == 1);
  Check(empty_ledger[0].initial_candidates.empty());
  Check(empty_ledger[0].outcome.empty());
  Check(!empty_ledger[0].is_random && empty_ledger[0].complete);

  auto singleton = testing::DuelFixtureBuilder::NewIsolatedShuffle(
      game, Scope(28), {candidates[0]}, true);
  Check(singleton->CurrentPlayer() != open_spiel::kChancePlayerId);
  Check(singleton->MoveNumber() == 0);
  Check(singleton->InvocationCount(Scope(28)) == 1);
  const auto singleton_ledger = singleton->ChanceInvocationsSince(0);
  Check(singleton_ledger.size() == 1);
  Check(singleton_ledger[0].outcome ==
        std::vector<duel::MaterialIndex>({candidates[0]}));
  Check(!singleton_ledger[0].is_random && singleton_ledger[0].complete);
}

std::unique_ptr<duel::DuelState>
CompletedSetup(const std::shared_ptr<const open_spiel::Game>& game,
               std::uint64_t seed, bool ledger) {
  std::unique_ptr<duel::DuelState> state =
      ledger
          ? testing::DuelFixtureBuilder::NewInitialStateWithChanceLedger(game)
          : std::unique_ptr<duel::DuelState>(dynamic_cast<duel::DuelState*>(
                game->NewInitialState().release()));
  Check(state != nullptr);
  const DriveResult result = DriveChance(*state, seed);
  Check(result.nodes == 274);
  Check(result.probability > 0);
  Check(state->MoveNumber() == 274);
  Check(state->CurrentPlayer() == 0);
  Check(testing::DuelFixtureBuilder::Data(*state).current.kind ==
        duel::NodeKind::kSelectWonder);
  Check(!state->CurrentChanceDescriptor().has_value());
  return state;
}

void SetupTapeCountsDeterminismAndProjectionBoundaryAreExact() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  std::uint64_t seed = 0x123456789abcdef0ULL;
  auto recorded = CompletedSetup(game, seed, true);
  const std::array<std::size_t, 26> sizes{{
      16, 8, 4, 4, 13, 23, 25, 23, 25, 20, 5,  20, 23,
      15, 5, 3, 3, 3,  3,  3,  10, 5,  3,  16, 6,  16,
  }};
  const auto ledger = recorded->ChanceInvocationsSince(0);
  Check(recorded->ChanceLedgerEnabled());
  Check(ledger.size() == sizes.size());
  for (std::size_t index = 0; index < sizes.size(); ++index) {
    Check(ledger[index].scope == Scope(index));
    Check(ledger[index].invocation_index == 0);
    Check(ledger[index].initial_candidates.size() == sizes[index]);
    Check(ledger[index].outcome.size() == sizes[index]);
    Check(ledger[index].is_random == (sizes[index] > 1));
    Check(ledger[index].complete);
    Check(recorded->InvocationCount(Scope(index)) == 1);
  }
  for (std::uint32_t scope = 26; scope < 31; ++scope) {
    Check(recorded->InvocationCount(Scope(scope)) == 0);
  }
  Check(std::count_if(recorded->FullHistory().begin(),
                      recorded->FullHistory().end(), [](const auto& entry) {
                        return entry.player == open_spiel::kChancePlayerId;
                      }) == 274);

  const auto tape = TapeFrom(ledger);
  auto fresh = game->NewInitialState();
  auto replayed = AsDuel(*fresh).ReplayChanceTape(tape);
  auto fresh_again = game->NewInitialState();
  auto replayed_again = AsDuel(*fresh_again).ReplayChanceTape(tape);
  Check(!replayed->ChanceLedgerEnabled());
  Check(replayed->Serialize() == recorded->Serialize());
  Check(replayed_again->Serialize() == replayed->Serialize());
  for (open_spiel::Player player = 0; player < 2; ++player) {
    Check(replayed->ObservationString(player) ==
          recorded->ObservationString(player));
    Check(replayed->ObservationTensor(player) ==
          recorded->ObservationTensor(player));
    Check(replayed->InformationStateString(player) ==
          recorded->InformationStateString(player));
    Check(replayed->InformationStateTensor(player) ==
          recorded->InformationStateTensor(player));
  }

  std::uint64_t other_seed = 0xfedcba9876543210ULL;
  auto different = CompletedSetup(game, other_seed, false);
  Check(different->Serialize() != replayed->Serialize());
  using Distribution =
      std::array<std::array<int, static_cast<std::size_t>(duel::Zone::kCount)>,
                 static_cast<std::size_t>(duel::MaterialKind::kCount)>;
  Distribution recorded_distribution{};
  Distribution different_distribution{};
  for (duel::MaterialIndex index = 0; index < duel::generated::kMaterialCount;
       ++index) {
    const std::size_t kind =
        static_cast<std::size_t>(duel::ToMaterialRef(index)->kind);
    ++recorded_distribution[kind][static_cast<std::size_t>(
        testing::DuelFixtureBuilder::Data(*recorded).materials[index].zone)];
    ++different_distribution[kind][static_cast<std::size_t>(
        testing::DuelFixtureBuilder::Data(*different).materials[index].zone)];
  }
  Check(recorded_distribution == different_distribution);

  const auto hidden = Materials(duel::MaterialKind::kProgress, 1, 3);
  auto left = testing::DuelFixtureBuilder::NewIsolatedShuffle(game, Scope(28),
                                                              hidden, true);
  auto right_base = left->Clone();
  auto& right = AsDuel(*right_base);
  left->ApplyAction(0);
  right.ApplyAction(1);
  Check(left->Serialize() != right.Serialize());
  for (open_spiel::Player player = 0; player < 2; ++player) {
    Check(left->ObservationString(player) == right.ObservationString(player));
    Check(left->ObservationTensor(player) == right.ObservationTensor(player));
    Check(left->InformationStateString(player) ==
          right.InformationStateString(player));
    Check(left->InformationStateTensor(player) ==
          right.InformationStateTensor(player));
  }
}

struct ExpectedSpielError {};

void ThrowSpielError(const std::string&) { throw ExpectedSpielError{}; }
void AbortSpielError(const std::string&) { std::abort(); }

void ExpectSpielError(const std::function<void()>& operation) {
  try {
    operation();
  } catch (const ExpectedSpielError&) {
    return;
  }
  Check(false);
}

void PendingSerializationAndTapeRejectionAreAtomic() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto source =
      testing::DuelFixtureBuilder::NewInitialStateWithChanceLedger(game);
  DriveFirstSlots(*source);
  const auto valid_tape = TapeFrom(source->ChanceInvocationsSince(0));
  Check(valid_tape.size() == 26);

  open_spiel::SetErrorHandler(ThrowSpielError);
  const auto reject = [&](std::vector<duel::ChanceTapeEntry> tape) {
    auto fresh = game->NewInitialState();
    const std::string serialized = fresh->Serialize();
    const auto history = fresh->FullHistory();
    const int move_number = fresh->MoveNumber();
    const std::array<std::string, 2> observations{fresh->ObservationString(0),
                                                  fresh->ObservationString(1)};
    ExpectSpielError([&] { AsDuel(*fresh).ReplayChanceTape(tape); });
    Check(fresh->Serialize() == serialized);
    Check(fresh->FullHistory() == history);
    Check(fresh->MoveNumber() == move_number);
    Check(fresh->ObservationString(0) == observations[0]);
    Check(fresh->ObservationString(1) == observations[1]);
  };

  auto short_tape = valid_tape;
  short_tape.pop_back();
  reject(short_tape);
  auto long_tape = valid_tape;
  long_tape.push_back(valid_tape.back());
  reject(long_tape);
  auto wrong_scope = valid_tape;
  wrong_scope[0].scope = Scope(1);
  reject(wrong_scope);
  auto wrong_index = valid_tape;
  wrong_index[0].invocation_index = 1;
  reject(wrong_index);
  auto mismatched_candidates = valid_tape;
  mismatched_candidates[0].initial_candidates.pop_back();
  reject(mismatched_candidates);
  auto missing_outcome = valid_tape;
  missing_outcome[0].outcome.pop_back();
  reject(missing_outcome);
  auto extra_outcome = valid_tape;
  extra_outcome[0].outcome.push_back(extra_outcome[0].outcome.back());
  reject(extra_outcome);
  auto duplicate_outcome = valid_tape;
  duplicate_outcome[0].outcome[0] = duplicate_outcome[0].outcome[1];
  reject(duplicate_outcome);

  auto isolated = testing::DuelFixtureBuilder::NewIsolatedShuffle(
      game, Scope(28), Materials(duel::MaterialKind::kProgress, 1, 3), true);
  const std::string before_invalid_action = isolated->Serialize();
  ExpectSpielError([&] { isolated->ApplyAction(3); });
  Check(isolated->Serialize() == before_invalid_action);
  Check(isolated->MoveNumber() == 0);

  isolated->ApplyAction(0);
  const std::string pending = isolated->Serialize();
  auto restored = game->DeserializeState(pending);
  Check(restored->Serialize() == pending);
  Check(restored->ChanceOutcomes() == isolated->ChanceOutcomes());
  Check(AsDuel(*restored).CurrentChanceDescriptor() ==
        isolated->CurrentChanceDescriptor());
  Json malformed = Json::parse(pending);
  Check(malformed["data"].contains("pending_shuffle"));
  malformed["data"].erase("pending_shuffle");
  ExpectSpielError([&] { game->DeserializeState(malformed.dump()); });

  Json excess_counter = Json::parse(pending);
  excess_counter["data"]["chance_invocation_counters"][28] = 2;
  ExpectSpielError([&] { game->DeserializeState(excess_counter.dump()); });

  Json wrong_material_kind = Json::parse(pending);
  Json& wrong_pending = wrong_material_kind["data"]["pending_shuffle"];
  const int replaced = wrong_pending["remaining"][0].get<int>();
  const int same_kind_replacement = Material(duel::MaterialKind::kProgress, 4);
  wrong_pending["remaining"][0] = same_kind_replacement;
  std::sort(wrong_pending["remaining"].begin(),
            wrong_pending["remaining"].end());
  for (Json& candidate : wrong_pending["initial_candidates"]) {
    if (candidate == replaced) {
      candidate = same_kind_replacement;
      break;
    }
  }
  std::sort(wrong_pending["initial_candidates"].begin(),
            wrong_pending["initial_candidates"].end());
  ExpectSpielError([&] { game->DeserializeState(wrong_material_kind.dump()); });

  Json wrong_runtime_zone = Json::parse(pending);
  const int pending_material =
      wrong_runtime_zone["data"]["pending_shuffle"]["initial_candidates"][0]
          .get<int>();
  wrong_runtime_zone["data"]["materials"][pending_material][0] =
      static_cast<int>(duel::Zone::kBoard);
  ExpectSpielError([&] { game->DeserializeState(wrong_runtime_zone.dump()); });

  Json invalid_continuation = Json::parse(pending);
  invalid_continuation["data"]["pending_shuffle"]["continuation_terminal"] =
      Json::array({0, -1});
  ExpectSpielError(
      [&] { game->DeserializeState(invalid_continuation.dump()); });

  Json missing_runtime_owner = Json::parse(pending);
  missing_runtime_owner["data"]["pending_shuffle"]["owner"] = -1;
  ExpectSpielError(
      [&] { game->DeserializeState(missing_runtime_owner.dump()); });

  Json chance_continuation = Json::parse(pending);
  chance_continuation["data"]["pending_shuffle"]["continuation"] = Json::array(
      {static_cast<int>(duel::NodeKind::kChance), open_spiel::kChancePlayerId});
  chance_continuation["data"]["pending_shuffle"]["continuation_terminal"] =
      Json::array({0, -1});
  ExpectSpielError([&] { game->DeserializeState(chance_continuation.dump()); });

  auto initial = game->NewInitialState();
  Json skipped_setup_scope = Json::parse(initial->Serialize());
  skipped_setup_scope["data"]["chance_invocation_counters"][1] = 1;
  ExpectSpielError([&] { game->DeserializeState(skipped_setup_scope.dump()); });
  Json setup_with_owner = Json::parse(initial->Serialize());
  setup_with_owner["data"]["pending_shuffle"]["owner"] = 0;
  ExpectSpielError([&] { game->DeserializeState(setup_with_owner.dump()); });

  auto setup_subset = game->NewInitialState();
  while (AsDuel(*setup_subset).CurrentChanceDescriptor()->scope == Scope(0)) {
    setup_subset->ApplyAction(0);
  }
  Json wrong_setup_subset = Json::parse(setup_subset->Serialize());
  Json& setup_pending = wrong_setup_subset["data"]["pending_shuffle"];
  const int selected_wonder = setup_pending["remaining"][0].get<int>();
  const int unselected_wonder = Material(duel::MaterialKind::kWonder, 9);
  setup_pending["remaining"][0] = unselected_wonder;
  setup_pending["initial_candidates"][0] = unselected_wonder;
  std::sort(setup_pending["remaining"].begin(),
            setup_pending["remaining"].end());
  std::sort(setup_pending["initial_candidates"].begin(),
            setup_pending["initial_candidates"].end());
  Check(selected_wonder != unselected_wonder);
  ExpectSpielError([&] { game->DeserializeState(wrong_setup_subset.dump()); });
  Check(isolated->Serialize() == pending);
  open_spiel::SetErrorHandler(AbortSpielError);
}

void GreatLibraryScopesRequireExactWonderContinuation() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  const auto progress = Materials(duel::MaterialKind::kProgress, 1, 4);
  testing::DuelFixtureBuilder builder(game);
  auto state = builder.BuildWithChanceLedger();
  testing::DuelFixtureBuilder::StartGreatLibraryShuffle(
      *state, 0, progress);
  const duel::NodeFrame expected{
      duel::NodeKind::kChooseProgressTokenFromBox, 0,
      duel::MaterialNodeSource(Material(duel::MaterialKind::kWonder, 6))};
  Check(testing::DuelFixtureBuilder::Data(*state)
            .pending_shuffle->continuation == expected);
  std::vector<Json> scopes{Json::parse(state->Serialize())};
  while (state->CurrentChanceDescriptor()->scope == Scope(26)) {
    state->ApplyAction(0);
  }
  Check(state->CurrentChanceDescriptor()->scope == Scope(27));
  Check(testing::DuelFixtureBuilder::Data(*state)
            .pending_shuffle->continuation == expected);
  scopes.push_back(Json::parse(state->Serialize()));

  for (const Json& valid : scopes) {
    Check(game->DeserializeState(valid.dump()) != nullptr);
  }
  open_spiel::SetErrorHandler(ThrowSpielError);
  for (const Json& scope : scopes) {
    Json missing_source = scope;
    missing_source["data"]["pending_shuffle"]["continuation"][2] =
        duel::kNoNodeSource;
    ExpectSpielError(
        [&] { game->DeserializeState(missing_source.dump()); });

    Json conspiracy_source = scope;
    const duel::MaterialIndex conspiracy =
        Material(duel::MaterialKind::kConspiracy, 10);
    conspiracy_source["data"]["materials"][conspiracy] = Json::array(
        {static_cast<int>(duel::Zone::kPlayerArea), 10, 0,
         duel::kKnownToBoth,
         static_cast<int>(duel::MaterialFlag::kFaceUp) |
             static_cast<int>(duel::MaterialFlag::kTriggered)});
    conspiracy_source["data"]["pending_shuffle"]["continuation"][2] =
        duel::MaterialNodeSource(conspiracy);
    ExpectSpielError(
        [&] { game->DeserializeState(conspiracy_source.dump()); });

    Json terminal = scope;
    terminal["data"]["pending_shuffle"]["continuation"] = Json::array(
        {static_cast<int>(duel::NodeKind::kTerminal),
         open_spiel::kTerminalPlayerId, duel::kNoNodeSource});
    terminal["data"]["pending_shuffle"]["continuation_terminal"] =
        Json::array({static_cast<int>(duel::TerminalReason::kDraw),
                     open_spiel::kInvalidPlayer});
    terminal["data"]["pending_turn"] = nullptr;
    ExpectSpielError([&] { game->DeserializeState(terminal.dump()); });
  }
  open_spiel::SetErrorHandler(AbortSpielError);
}

bool HasFlag(const duel::MaterialPlacement& placement,
             duel::MaterialFlag flag) {
  return (placement.flags & static_cast<duel::MaterialFlags>(flag)) != 0;
}

open_spiel::Action SelectWonder(int id) {
  const auto action = duel::generated::ParseAction(
      "select_wonder(wonderId=" + std::to_string(id) + ")");
  Check(action.has_value());
  return *action;
}

void DeterministicSetupLayoutAndVisibilityAreExact() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto state =
      testing::DuelFixtureBuilder::NewInitialStateWithChanceLedger(game);
  Check(DriveFirstSlots(*state).nodes == 274);
  const auto& data = testing::DuelFixtureBuilder::Data(*state);
  Check(data.players[0].coins == 7 && data.players[1].coins == 7);

  for (int id = 1; id <= 4; ++id) {
    const auto& placement = Placement(*state, duel::MaterialKind::kWonder, id);
    Check(placement.zone == duel::Zone::kSelection);
    Check(placement.position == 5 - id);
    Check(placement.known_to == duel::kKnownToBoth);
    Check(HasFlag(placement, duel::MaterialFlag::kFaceUp));
  }
  for (int id = 5; id <= 8; ++id) {
    const auto& placement = Placement(*state, duel::MaterialKind::kWonder, id);
    Check(placement.zone == duel::Zone::kSelection);
    Check(placement.position == 13 - id);
    Check(placement.known_to == duel::kKnownToNone);
  }
  for (int id = 9; id <= 16; ++id) {
    Check(Placement(*state, duel::MaterialKind::kWonder, id).zone ==
          duel::Zone::kBox);
  }
  Check(state->CurrentPlayer() == 0);
  Check(state->LegalActions() ==
        std::vector<open_spiel::Action>({SelectWonder(1), SelectWonder(2),
                                         SelectWonder(3), SelectWonder(4)}));

  const std::array<std::vector<int>, 3> row_sizes{{
      {3, 4, 5, 6, 7},
      {7, 6, 5, 4, 3},
      {2, 3, 4, 5, 4, 3, 2},
  }};
  std::array<int, 4> age_counts{};
  std::array<std::map<int, int>, 4> row_counts;
  int boxed_buildings = 0;
  for (int id = 1; id <= 91; ++id) {
    const auto& placement =
        Placement(*state, duel::MaterialKind::kBuilding, id);
    if (placement.zone == duel::Zone::kBox) {
      ++boxed_buildings;
      continue;
    }
    Check(placement.zone == duel::Zone::kDraftPool);
    const auto position = duel::DecodeDraftPosition(placement.position);
    Check(position.has_value());
    Check(position->age >= 1 && position->age <= 3);
    ++age_counts[position->age];
    ++row_counts[position->age][position->row];
    const bool public_card = position->age == 1 && position->row % 2 == 1;
    Check(placement.known_to ==
          (public_card ? duel::kKnownToBoth : duel::kKnownToNone));
    Check(HasFlag(placement, duel::MaterialFlag::kFaceUp) == public_card);
  }
  Check(age_counts == std::array<int, 4>({0, 25, 25, 23}));
  Check(boxed_buildings == 18);
  for (int age = 1; age <= 3; ++age) {
    Check(row_counts[age].size() == row_sizes[age - 1].size());
    for (std::size_t row = 0; row < row_sizes[age - 1].size(); ++row) {
      Check(row_counts[age][static_cast<int>(row) + 1] ==
            row_sizes[age - 1][row]);
    }
  }

  for (int id = 1; id <= 5; ++id) {
    const auto& placement =
        Placement(*state, duel::MaterialKind::kProgress, id);
    Check(placement.zone == duel::Zone::kBoard);
    Check(placement.position == 5 - id);
    Check(placement.known_to == duel::kKnownToBoth);
    Check(HasFlag(placement, duel::MaterialFlag::kFaceUp));
  }
  for (int id = 6; id <= 15; ++id) {
    Check(Placement(*state, duel::MaterialKind::kProgress, id).zone ==
          duel::Zone::kBox);
  }

  for (int id = 1; id <= 15; ++id) {
    const auto& placement =
        Placement(*state, duel::MaterialKind::kDivinity, id);
    Check(placement.zone == duel::Zone::kDeck);
    Check(placement.known_to == duel::kKnownToNone);
    Check(placement.position ==
          ((id - 1) / 3 + 1) * 10 + 4 - ((id - 1) % 3 + 1));
  }
  const auto& gate = Placement(*state, duel::MaterialKind::kDivinity, 16);
  Check(gate.zone == duel::Zone::kDeck && gate.position == 61);
  Check(gate.known_to == duel::kKnownToNone);

  const std::array<int, 5> mythology_positions{{17, 14, 12, 6, 4}};
  for (int id = 1; id <= 5; ++id) {
    const auto& placement =
        Placement(*state, duel::MaterialKind::kMythology, id);
    Check(placement.zone == duel::Zone::kBoard);
    Check(placement.position == mythology_positions[id - 1]);
    Check(placement.known_to == duel::kKnownToBoth);
  }
  for (int id = 6; id <= 10; ++id) {
    Check(Placement(*state, duel::MaterialKind::kMythology, id).zone ==
          duel::Zone::kBox);
  }

  const std::array<int, 3> offering_positions{{12, 9, 7}};
  for (int id = 1; id <= 3; ++id) {
    const auto& placement =
        Placement(*state, duel::MaterialKind::kOffering, id);
    Check(placement.zone == duel::Zone::kBoard);
    Check(placement.position == offering_positions[id - 1]);
    Check(placement.known_to == duel::kKnownToNone);
  }

  const std::array<int, 6> decree_positions{{61, 51, 41, 31, 21, 11}};
  for (int id = 1; id <= 6; ++id) {
    const auto& placement = Placement(*state, duel::MaterialKind::kDecree, id);
    Check(placement.zone == duel::Zone::kBoard);
    Check(placement.position == decree_positions[id - 1]);
    const bool public_decree = placement.position == 51 ||
                               placement.position == 31 ||
                               placement.position == 11;
    Check(placement.known_to ==
          (public_decree ? duel::kKnownToBoth : duel::kKnownToNone));
    Check(HasFlag(placement, duel::MaterialFlag::kFaceUp) == public_decree);
  }
  for (int id = 7; id <= 16; ++id) {
    Check(Placement(*state, duel::MaterialKind::kDecree, id).zone ==
          duel::Zone::kBox);
  }

  std::set<int> conspiracy_positions;
  for (int id = 1; id <= 16; ++id) {
    const auto& placement =
        Placement(*state, duel::MaterialKind::kConspiracy, id);
    Check(placement.zone == duel::Zone::kDeck);
    Check(placement.known_to == duel::kKnownToNone);
    conspiracy_positions.insert(placement.position);
  }
  Check(conspiracy_positions ==
        std::set<int>({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}));
}

void RuntimeScopesAreDistinctPrivateAndGuarded() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  const auto progress = Materials(duel::MaterialKind::kProgress, 1, 10);

  testing::DuelFixtureBuilder library_builder(game);
  auto library = library_builder.BuildWithChanceLedger();
  testing::DuelFixtureBuilder::StartGreatLibraryShuffle(
      *library, 0, {progress[0], progress[1], progress[2], progress[3]});
  int library_box_nodes = 0;
  while (library->CurrentChanceDescriptor()->scope == Scope(26)) {
    library->ApplyAction(0);
    ++library_box_nodes;
  }
  Check(library_box_nodes == 3);
  Check(library->CurrentChanceDescriptor()->scope == Scope(27));
  for (int id = 1; id <= 3; ++id) {
    const auto& placement =
        Placement(*library, duel::MaterialKind::kProgress, id);
    Check(placement.zone == duel::Zone::kSelection);
    Check(placement.known_to == duel::KnownToPlayer(0));
  }
  Check(Placement(*library, duel::MaterialKind::kProgress, 4).zone ==
        duel::Zone::kBox);
  Check(DriveFirstSlots(*library).nodes == 2);
  auto ledger = library->ChanceInvocationsSince(0);
  Check(ledger.size() == 2);
  Check(ledger[0].scope == Scope(26) &&
        ledger[0].initial_candidates.size() == 4);
  Check(ledger[1].scope == Scope(27) &&
        ledger[1].initial_candidates.size() == 3);
  for (int id = 1; id <= 3; ++id) {
    const auto& placement =
        Placement(*library, duel::MaterialKind::kProgress, id);
    Check(placement.zone == duel::Zone::kSelection);
    Check(placement.known_to == duel::KnownToPlayer(0));
  }
  Check(Placement(*library, duel::MaterialKind::kProgress, 4).zone ==
        duel::Zone::kBox);

  testing::DuelFixtureBuilder small_library_builder(game);
  auto small_library = small_library_builder.BuildWithChanceLedger();
  testing::DuelFixtureBuilder::StartGreatLibraryShuffle(
      *small_library, 1, {progress[0], progress[1]});
  Check(DriveFirstSlots(*small_library).nodes == 2);
  const auto small_ledger = small_library->ChanceInvocationsSince(0);
  Check(small_ledger.size() == 2);
  Check(small_ledger[0].initial_candidates.size() == 2);
  Check(small_ledger[1].initial_candidates.size() == 2);
  for (int id = 1; id <= 2; ++id) {
    Check(
        Placement(*small_library, duel::MaterialKind::kProgress, id).known_to ==
        duel::KnownToPlayer(1));
  }

  testing::DuelFixtureBuilder enki_builder(game);
  auto enki = enki_builder.BuildWithChanceLedger();
  const std::vector<duel::MaterialIndex> enki_candidates{
      progress[4], progress[5], progress[6]};
  testing::DuelFixtureBuilder::StartEnkiShuffle(*enki, 0, enki_candidates);
  Check(DriveFirstSlots(*enki).nodes == 2);
  Check(enki->InvocationCount(Scope(28)) == 1);
  Check(enki->ChanceInvocationsSince(0).size() == 1);
  testing::DuelFixtureBuilder::StartEnkiShuffle(*enki, 0, enki_candidates);
  Check(enki->CurrentPlayer() != open_spiel::kChancePlayerId);
  Check(enki->InvocationCount(Scope(28)) == 1);
  Check(enki->ChanceInvocationsSince(0).size() == 1);
  testing::DuelFixtureBuilder::ResetEnkiProgressTokens(*enki, enki_candidates);
  testing::DuelFixtureBuilder::StartEnkiShuffle(*enki, 0, enki_candidates);
  Check(DriveFirstSlots(*enki).nodes == 2);
  const auto enki_ledger = enki->ChanceInvocationsSince(0);
  Check(enki->InvocationCount(Scope(28)) == 2);
  Check(enki_ledger.size() == 2);
  Check(enki_ledger[0].scope == Scope(28) &&
        enki_ledger[0].invocation_index == 0);
  Check(enki_ledger[1].scope == Scope(28) &&
        enki_ledger[1].invocation_index == 1);

  testing::DuelFixtureBuilder obscurantism_builder(game);
  auto obscurantism = obscurantism_builder.BuildWithChanceLedger();
  testing::DuelFixtureBuilder::StartObscurantismShuffle(
      *obscurantism, 0, {progress[7], progress[8], progress[9]});
  for (int id = 8; id <= 10; ++id) {
    const auto& placement =
        Placement(*obscurantism, duel::MaterialKind::kProgress, id);
    Check(placement.zone == duel::Zone::kSelection);
    Check(placement.known_to == duel::KnownToPlayer(0));
  }
  Check(DriveFirstSlots(*obscurantism).nodes == 2);
  const auto obscurantism_ledger = obscurantism->ChanceInvocationsSince(0);
  Check(obscurantism_ledger.size() == 1);
  Check(obscurantism_ledger[0].scope == Scope(29));
  for (int id = 8; id <= 10; ++id) {
    Check(
        Placement(*obscurantism, duel::MaterialKind::kProgress, id).known_to ==
        duel::KnownToPlayer(0));
  }

  testing::DuelFixtureBuilder espionage_builder(game);
  auto espionage = espionage_builder.BuildWithChanceLedger();
  testing::DuelFixtureBuilder::StartEspionageShuffle(
      *espionage, 1, {progress[7], progress[8], progress[9]});
  for (int id = 8; id <= 10; ++id) {
    const auto& placement =
        Placement(*espionage, duel::MaterialKind::kProgress, id);
    Check(placement.zone == duel::Zone::kSelection);
    Check(placement.known_to == duel::KnownToPlayer(1));
  }
  Check(DriveFirstSlots(*espionage).nodes == 2);
  const auto espionage_ledger = espionage->ChanceInvocationsSince(0);
  Check(espionage_ledger.size() == 1);
  Check(espionage_ledger[0].scope == Scope(30));
  for (int id = 8; id <= 10; ++id) {
    Check(Placement(*espionage, duel::MaterialKind::kProgress, id).known_to ==
          duel::KnownToPlayer(1));
  }
}

void FixedSeedSetupStressIsDeterministicAndBounded() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  std::string first_serialized;
  for (std::uint64_t root_seed = 100000; root_seed < 200000; ++root_seed) {
    auto base = game->NewInitialState();
    auto& state = AsDuel(*base);
    std::uint64_t seed = root_seed;
    const DriveResult result = DriveChance(state, seed);
    Check(result.nodes == 274);
    Check(result.probability > 0);
    Check(state.MoveNumber() == 274);
    Check(state.FullHistory().size() <=
          static_cast<std::size_t>(game->MaxHistoryLength()));
    Check(state.CurrentPlayer() == 0);
    if (root_seed == 100000)
      first_serialized = state.Serialize();
  }
  auto repeated_base = game->NewInitialState();
  auto& repeated = AsDuel(*repeated_base);
  std::uint64_t repeated_seed = 100000;
  Check(DriveChance(repeated, repeated_seed).nodes == 274);
  Check(repeated.Serialize() == first_serialized);
}

int main() {
  RegistryAndInitialDescriptorAreFrozen();
  ShuffleNodesAndDeterministicInvocationsAreExact();
  SetupTapeCountsDeterminismAndProjectionBoundaryAreExact();
  PendingSerializationAndTapeRejectionAreAtomic();
  GreatLibraryScopesRequireExactWonderContinuation();
  DeterministicSetupLayoutAndVisibilityAreExact();
  RuntimeScopesAreDistinctPrivateAndGuarded();
  FixedSeedSetupStressIsDeterministicAndBounded();
}
