#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <set>
#include <source_location>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "cpp/bots/duel_belief.h"
#include "cpp/bots/duel_bots.h"
#include "cpp/bots/duel_heuristic.h"
#include "cpp/testing/duel_fixture_builder.h"
#include "cpp/testing/duel_subgame_fixtures.h"
#include "open_spiel/spiel.h"

namespace duel = open_spiel::seven_wonders_duel;
namespace generated = open_spiel::seven_wonders_duel::generated;
namespace testing = open_spiel::seven_wonders_duel::testing;

#ifdef DUEL_ISMCTS_TESTING
namespace open_spiel::seven_wonders_duel::testing {

std::pair<std::string, std::uint64_t> ProveIsmctsFrontierForTesting(
    const std::vector<const DuelState*>& states, Player root_player,
    bool prove_win, std::uint64_t transition_limit);
std::array<std::uint64_t, 6> IsmctsCompositeCountersForTesting(
    const DuelState& state);
std::string IsmctsPreparedRootSignatureForTesting(const DuelState &state);
void RejectIsmctsNonFiniteLeafForTesting();
void RejectIsmctsLegalMismatchForTesting();
void ExhaustIsmctsTransitionGuardForTesting(const DuelState& state);
std::vector<std::pair<std::size_t, std::uint64_t>>
IsmctsRootScheduleForTesting(std::size_t retained_actions,
                             std::uint64_t sample_rounds);
std::size_t
SelectIsmctsRootIndexForTesting(const std::vector<double> &search_means,
                                double override_margin);
}
#endif

namespace {

void Check(
    bool condition,
    std::source_location location = std::source_location::current()) {
  if (!condition) {
    throw
    std::runtime_error( "check failed at line " +
                             std::to_string( location.line()));
  }
}

template <typename Function>
void CheckThrows(Function function) {
  try {
    function();
  } catch (const std::exception&) {
    return;
  }
  Check(false);
}

template <typename Function>
void CheckThrowsMessage(Function function, std::string_view expected) {
  try {
    function();
  } catch (const std::exception &error) {
    Check(error.what() == expected);
    return;
  }
  Check(false);
}

// Every opening-fight cache hit checked against a fresh search, on any
// thread, while this lives.
class ScopedFightCacheVerification {
 public:
  ScopedFightCacheVerification() {
    duel::StrategistVerifyFightCacheForTesting(true);
  }
  ~ScopedFightCacheVerification() {
    duel::StrategistVerifyFightCacheForTesting(false);
  }
  ScopedFightCacheVerification(const ScopedFightCacheVerification&) = delete;
  ScopedFightCacheVerification& operator=(
      const ScopedFightCacheVerification&) = delete;
};

duel::MaterialPlacement Owned(int position, open_spiel::Player player,
                              bool constructed = false) {
  duel::MaterialFlags flags =
      static_cast<duel::MaterialFlags>(duel::MaterialFlag::kFaceUp);
  if (constructed) {
    flags |= static_cast<duel::MaterialFlags>(
        duel::MaterialFlag::kConstructed);
  }
  return {duel::Zone::kPlayerArea, static_cast<std::int16_t>(position),
          static_cast<std::int8_t>(player), duel::kKnownToBoth, flags};
}

duel::MaterialPlacement Draft(int age, int row, int column) {
  return {
      duel::Zone::kDraftPool,
      static_cast<std::int16_t>(age * 1000 + row * 100 + column),
      -1,
      duel::kKnownToBoth,
      static_cast<duel::MaterialFlags>(duel::MaterialFlag::kFaceUp),
  };
}

open_spiel::Action Action(
    generated::ActionKind kind,
    std::initializer_list<std::int16_t> arguments) {
  generated::CanonicalAction canonical{
      kind,
      {{generated::kUnusedArgument, generated::kUnusedArgument,
        generated::kUnusedArgument, generated::kUnusedArgument}},
      static_cast<std::uint8_t>(arguments.size())};
  std::copy(arguments.begin(), arguments.end(),
            canonical.arguments.begin());
  const std::optional<open_spiel::Action> action =
      generated::EncodeAction(canonical);
  Check(action.has_value());
  return *action;
}

testing::DuelFixtureBuilder TurnBuilder(
    const std::shared_ptr<const open_spiel::Game>& game,
    open_spiel::Player actor, int age, int conflict = 0) {
  duel::GlobalTracks tracks;
  tracks.age = age;
  tracks.game_start_player = 0;
  tracks.age_start_player = actor;
  tracks.conflict_position = conflict;
  testing::DuelFixtureBuilder builder(game);
  builder.SetCurrent({duel::NodeKind::kPlayerTurn, actor})
      .SetTracks(tracks)
      .SetTerminal(
          {duel::TerminalReason::kNone, open_spiel::kInvalidPlayer})
      .SetCoins(0, 100)
      .SetCoins(1, 100);
  return builder;
}

std::unique_ptr<duel::DuelState> HiddenExtraTurnScienceThreat(
    const std::shared_ptr<const open_spiel::Game>& game,
    bool partial) {
  testing::DuelFixtureBuilder builder(game);
  for (duel::MaterialIndex material = 0;
       material < generated::kMaterialCount; ++material) {
    builder.SetPlacement(
        *duel::ToMaterialRef(material),
        {duel::Zone::kBox, 0, -1, duel::kKnownToBoth, 0});
  }
  duel::GlobalTracks tracks;
  tracks.age = 3;
  tracks.game_start_player = 0;
  tracks.age_start_player = 0;
  tracks.military_tokens.fill(duel::MilitaryTokenState::kDiscarded);
  builder.SetCurrent({duel::NodeKind::kPlayerTurn, 0})
      .SetTracks(tracks)
      .SetTerminal(
          {duel::TerminalReason::kNone, open_spiel::kInvalidPlayer})
      .SetCoins(0, 100)
      .SetCoins(1, 100)
      .SetPlacement({duel::MaterialKind::kBuilding, 1},
                    Draft(3, 7, 6))
      .SetPlacement({duel::MaterialKind::kBuilding, 61},
                    Draft(3, 7, 8))
      .SetPlacement({duel::MaterialKind::kBuilding, 2},
                    Draft(3, 6, 9))
      .SetPlacement(
          {duel::MaterialKind::kBuilding, 53},
          {duel::Zone::kDraftPool, 3605, -1, duel::kKnownToNone, 0})
      .SetPlacement({duel::MaterialKind::kWonder, 10},
                    Owned(1, 1, false));
  if (partial) {
    builder.SetPlacement(
        {duel::MaterialKind::kBuilding, 47},
        {duel::Zone::kBox, 0, -1, duel::kKnownToNone, 0});
  }
  int position = 1;
  for (int id : {13, 14, 15, 16, 52}) {
    builder.SetPlacement(
        {duel::MaterialKind::kBuilding,
         static_cast<std::int16_t>(id)},
        Owned(position++, 1, true));
  }
  return builder.Build();
}

void CheckFinite(const duel::EvaluationBreakdown& value) {
  Check(std::isfinite(value.terminal));
  Check(std::isfinite(value.immediate_threat));
  Check(std::isfinite(value.economy));
  Check(std::isfinite(value.military));
  Check(std::isfinite(value.science));
  Check(std::isfinite(value.politics));
  Check(std::isfinite(value.pantheon));
  Check(std::isfinite(value.conspiracy));
  Check(std::isfinite(value.wonders));
  Check(std::isfinite(value.tempo));
  Check(std::isfinite(value.card_access));
  Check(std::isfinite(value.victory_points));
  Check(std::isfinite(value.Total()));
}

void CheckOpposite(const duel::EvaluationBreakdown& first,
                   const duel::EvaluationBreakdown& second) {
  Check(first.terminal == -second.terminal);
  Check(first.immediate_threat == -second.immediate_threat);
  Check(first.economy == -second.economy);
  Check(first.military == -second.military);
  Check(first.science == -second.science);
  Check(first.politics == -second.politics);
  Check(first.pantheon == -second.pantheon);
  Check(first.conspiracy == -second.conspiracy);
  Check(first.wonders == -second.wonders);
  Check(first.tempo == -second.tempo);
  Check(first.card_access == -second.card_access);
  Check(first.victory_points == -second.victory_points);
}

std::unique_ptr<duel::DuelState> FirstPlayerTurn(
    const std::shared_ptr<const open_spiel::Game>& game) {
  std::unique_ptr<open_spiel::State> state = game->NewInitialState();
  while (testing::DuelFixtureBuilder::Data(
             dynamic_cast<const duel::DuelState&>(*state))
             .current.kind != duel::NodeKind::kPlayerTurn) {
    const std::vector<open_spiel::Action> legal = state->LegalActions();
    Check(!legal.empty());
    state->ApplyAction(legal.front());
  }
  return std::unique_ptr<duel::DuelState>(
      dynamic_cast<duel::DuelState*>(state.release()));
}

std::uint64_t Next(std::uint64_t& value) {
  value += 0x9e3779b97f4a7c15ULL;
  std::uint64_t result = value;
  result = (result ^ (result >> 30)) * 0xbf58476d1ce4e5b9ULL;
  result = (result ^ (result >> 27)) * 0x94d049bb133111ebULL;
  return result ^ (result >> 31);
}

struct DecisionLocator {
  std::uint64_t root;
  int decision;
};

constexpr std::array<DecisionLocator, generated::kActionFamilyCount>
    kActionFamilyLocators{{
        {100000, 0},  {100000, 45}, {100000, 9},  {100000, 9},
        {100000, 21}, {100002, 111}, {100002, 25}, {100000, 22},
        {100000, 43}, {100000, 12}, {100000, 47}, {100000, 77},
        {100000, 59}, {100001, 108}, {100001, 51}, {100001, 43},
        {100000, 68}, {100000, 69}, {100000, 83}, {100000, 41},
        {100000, 42}, {100000, 65}, {100000, 65}, {100000, 6},
        {100000, 7},  {100000, 9},  {100000, 11}, {100000, 2},
        {100000, 71}, {100000, 2},  {100000, 70}, {100079, 34},
        {100010, 71}, {100004, 45}, {100007, 46}, {100007, 47},
        {100018, 33}, {100007, 104}, {100083, 89}, {100002, 49},
        {100000, 79},
    }};

constexpr std::array<DecisionLocator, 16> kWonderLocators{{
    {100000, 38}, {100002, 20}, {100001, 10}, {100001, 9},
    {100000, 37}, {100000, 21}, {100002, 9},  {100001, 10},
    {100002, 22}, {100000, 37}, {100000, 38}, {100001, 9},
    {100000, 37}, {100000, 35}, {100006, 11}, {100000, 40},
}};

struct NamedLocator {
  std::string_view name;
  DecisionLocator locator;
};

constexpr std::array<NamedLocator, 5> kPrivateActionLocators{{
    {"prepare_conspiracy", {100000, 9}},
    {"private_progress_choice", {100000, 22}},
    {"age_one_divinity_choice", {100000, 12}},
    {"private_progress_lock", {100018, 33}},
    {"choose_conspiracy", {100000, 6}},
}};

constexpr std::array<generated::ActionKind, 5> kPrivateActionKinds{{
    generated::ActionKind::kPrepareConspiracy,
    generated::ActionKind::kChooseProgressTokenFromBox,
    generated::ActionKind::kChooseAndPlaceDivinity,
    generated::ActionKind::kLockProgressToken,
    generated::ActionKind::kChooseConspiracy,
}};

constexpr std::array<NamedLocator, 10> kCrossWonderLocators{{
    {"W-SEVENTH", {100000, 38}},
    {"W-THEOLOGY", {100000, 37}},
    {"W-AGE-END", {100000, 21}},
    {"W-DECREE-14", {100000, 2}},
    {"W-IMMEDIATE-VICTORY", {100000, 68}},
    {"W-REMOVAL", {100000, 77}},
    {"W-SACRIFICE", {100001, 9}},
    {"W-DRAFT", {100000, 0}},
    {"W-PAYMENT-ENTRY", {100002, 49}},
    {"W-TRANSFER", {100000, 79}},
}};

constexpr std::array<std::pair<generated::Resource, DecisionLocator>, 4>
    kReachablePaymentLocators{{
        {generated::Resource::kCoin, {116000, 70}},
        {generated::Resource::kClay, {118129, 92}},
        {generated::Resource::kGlass, {116000, 70}},
        {generated::Resource::kPapyrus, {140478, 73}},
    }};

std::unique_ptr<duel::DuelState> ReplayDecision(
    const open_spiel::Game& game, DecisionLocator locator) {
  std::uint64_t chance_seed = locator.root;
  std::uint64_t action_seed = locator.root + 1000000;
  std::unique_ptr<open_spiel::State> state = game.NewInitialState();
  int decision = 0;
  while (!state->IsTerminal()) {
    open_spiel::Action action;
    if (state->IsChanceNode()) {
      const open_spiel::ActionsAndProbs outcomes =
          state->ChanceOutcomes();
      action = outcomes[Next(chance_seed) % outcomes.size()].first;
    } else {
      if (decision == locator.decision) {
        return std::unique_ptr<duel::DuelState>(
            dynamic_cast<duel::DuelState*>(state.release()));
      }
      const std::vector<open_spiel::Action> legal =
          state->LegalActions();
      action = legal[Next(action_seed) % legal.size()];
      ++decision;
    }
    state->ApplyAction(action);
  }
  Check(false);
  return nullptr;
}

void CheckHiddenDraftSwaps(const open_spiel::Game& game) {
  // Deal legally, selecting the first available card except for one adjacent
  // exchange. In ages I/II swap a building and a senator, in III a senator
  // and a grand temple. Both players choose wonders before seeing either card.
  for (auto scope : {duel::ChanceScope::kSetupAge1Senators,
                     duel::ChanceScope::kSetupAge2Senators,
                     duel::ChanceScope::kSetupAge3Senators}) {
    auto left = game.NewInitialState();
    auto right = game.NewInitialState();
    bool swapped = false;
    while (left->IsChanceNode()) {
      const auto deal =
          dynamic_cast<const duel::DuelState&>(*left).CurrentChanceDescriptor();
      Check(deal.has_value());
      bool swap = false;
      if (!swapped && deal->scope == scope && deal->sorted_material_ids.size() >= 2) {
        const auto group = [&](std::size_t index) {
          const auto ref = duel::ToMaterialRef(deal->sorted_material_ids[index]);
          Check(ref && ref->kind == duel::MaterialKind::kBuilding);
          return generated::kBuildings[ref->id - 1].age;
        };
        // Group 5 is the senator deck and group 6 is the grand temples.
        swap = scope == duel::ChanceScope::kSetupAge3Senators
                   ? group(0) == 5 && group(1) == 6
                   : group(0) != 5 && group(1) == 5;
        swapped = swap;
      }
      left->ApplyAction(0);
      right->ApplyAction(swap ? 1 : 0);
    }
    Check(swapped);
    for (int viewer : {0, 1}) {
      Check(left->CurrentPlayer() == viewer && right->CurrentPlayer() == viewer);
      Check(left->Serialize() != right->Serialize());
      Check(left->InformationStateString(viewer) ==
            right->InformationStateString(viewer));
      Check(left->LegalActions() == right->LegalActions());
      const auto check_bot = [&](auto bot) {
        const auto decision = bot.StepVerbose(*left);
        Check(decision == bot.StepVerbose(*right));
        Check(bot.Step(*left) == decision.first);
        Check(bot.Step(*right) == decision.first);
      };
      check_bot(duel::GreedyBot());
      check_bot(duel::TunedGreedyBot(
          "greedy-tuned:v1:67,8000,6873,4,370,408,2022,2060,233,1,8000"));
      check_bot(duel::OneStepBot());
      check_bot(duel::StrategistBot());
      const auto action = left->LegalActions().front();
      left->ApplyAction(action);
      right->ApplyAction(action);
    }
  }
}

double ValueAfterOpponentGreedyResponse(
    const duel::DuelState& state, open_spiel::Action root_action,
    duel::GreedyBot& greedy, const duel::DuelHeuristic& heuristic) {
  const open_spiel::Player player = state.CurrentPlayer();
  const open_spiel::Player opponent = 1 - player;
  std::unique_ptr<open_spiel::State> child =
      state.Child(root_action);
  for (int depth = 0; depth < state.GetGame()->MaxGameLength();
       ++depth) {
    if (child->IsTerminal() ||
        (!child->IsChanceNode() &&
         child->CurrentPlayer() != opponent)) {
      const auto* resolved =
          dynamic_cast<const duel::DuelState*>(child.get());
      Check(resolved != nullptr);
      return heuristic.EvaluateState(*resolved, player).Total();
    }
    const open_spiel::Action action =
        child->IsChanceNode()
            ? child->ChanceOutcomes().front().first
            : greedy.Step(*child);
    child->ApplyAction(action);
  }
  Check(false);
  return 0;
}

using BeliefSignature = std::vector<std::pair<std::string, std::uint64_t>>;

struct PreparedRootSignature {
  open_spiel::Player player;
  std::string information_state;
  std::vector<open_spiel::Action> legal_actions;
  BeliefSignature belief;
  std::uint64_t knowledge_hash;
  std::uint64_t belief_hash;

  friend bool operator==(const PreparedRootSignature &,
                         const PreparedRootSignature &) = default;
};

struct PreparedRootEvidence {
  PreparedRootSignature signature;
  std::vector<duel::WeightedWorld> worlds;
};

PreparedRootEvidence CanonicalPreparedRootEvidence(const duel::DuelState &state,
                                                   open_spiel::Player viewer) {
  Check(state.CurrentPlayer() == viewer);
  const duel::DuelBeliefSampler sampler;
  std::vector<duel::WeightedWorld> worlds = sampler.Sample(state, viewer);
  std::vector<open_spiel::Action> legal = state.LegalActions();
  std::sort(legal.begin(), legal.end());
  std::string information = state.InformationStateString(viewer);
  BeliefSignature signature;
  signature.reserve(worlds.size());
  long double total_weight = 0;
  for (const duel::WeightedWorld &world : worlds) {
    Check(world.state != nullptr);
    Check(std::isfinite(world.weight));
    Check(world.weight > 0);
    Check(world.state->CurrentPlayer() == viewer);
    Check(world.state->InformationStateString(viewer) == information);
    std::vector<open_spiel::Action> world_legal = world.state->LegalActions();
    std::sort(world_legal.begin(), world_legal.end());
    Check(world_legal == legal);
    total_weight += world.weight;
    signature.emplace_back(world.state->Serialize(),
                           std::bit_cast<std::uint64_t>(world.weight));
  }
  Check(std::abs(total_weight - 1.0L) <= 1e-12L);
  std::sort(signature.begin(), signature.end());
  Check(std::adjacent_find(signature.begin(), signature.end(),
                           [](const auto &left, const auto &right) {
                             return left.first == right.first;
                           }) == signature.end());
  return {
      {
          viewer,
          std::move(information),
          std::move(legal),
          std::move(signature),
          duel::KnowledgeHash(state, viewer),
          duel::BeliefHash(worlds),
      },
      std::move(worlds),
  };
}

PreparedRootSignature
CanonicalPreparedRootSignature(const duel::DuelState &state,
                               open_spiel::Player viewer) {
  PreparedRootEvidence evidence = CanonicalPreparedRootEvidence(state, viewer);
  return std::move(evidence.signature);
}

void CheckResamplingContract(const duel::DuelState &state,
                             open_spiel::Player viewer,
                             const PreparedRootEvidence &evidence) {
  int rng_calls = 0;
  const std::unique_ptr<open_spiel::State> sampled =
      state.ResampleFromInfostate(viewer, [&] {
        ++rng_calls;
        return 0.625;
      });
  Check(rng_calls == 1);
  Check(sampled->CurrentPlayer() == viewer);
  Check(sampled->LegalActions() == state.LegalActions());
  Check(sampled->InformationStateString(viewer) ==
        state.InformationStateString(viewer));
  Check(sampled->InformationStateTensor(viewer) ==
        state.InformationStateTensor(viewer));
  const std::string serialization = sampled->Serialize();
  Check(std::any_of(
      evidence.worlds.begin(), evidence.worlds.end(),
      [&](const duel::WeightedWorld &world) {
        return world.state->Serialize() == serialization;
      }));
  const std::unique_ptr<open_spiel::State> restored =
      state.GetGame()->DeserializeState(serialization);
  Check(restored != nullptr);
  Check(restored->Serialize() == serialization);
}

BeliefSignature CanonicalBeliefSignature(const duel::DuelState &state,
                                         open_spiel::Player viewer) {
  PreparedRootSignature signature =
      CanonicalPreparedRootSignature(state, viewer);
  return std::move(signature.belief);
}

std::vector<std::filesystem::path>
CorpusFiles(const std::filesystem::path &corpus) {
  Check(std::filesystem::is_directory(corpus));
  std::vector<std::filesystem::path> files;
  for (const std::filesystem::directory_entry &entry :
       std::filesystem::directory_iterator(corpus)) {
    if (entry.is_regular_file() && entry.path().extension() == ".json") {
      files.push_back(entry.path());
    }
  }
  std::sort(files.begin(), files.end());
  Check(!files.empty());
  return files;
}

nlohmann::json ReadCorpusEntry(const std::filesystem::path &path) {
  std::ifstream input(path);
  Check(input.good());
  nlohmann::json entry;
  input >> entry;
  Check(entry.is_object());
  Check(entry.size() == 6);
  Check(entry.contains("schema_version"));
  Check(entry.contains("seed"));
  Check(entry.contains("policy_seed"));
  Check(entry.contains("policy_seat"));
  Check(entry.contains("chance_scope_registry_sha256"));
  Check(entry.contains("cpp_history"));
  const int seed = entry.at("seed").get<int>();
  const int seat = entry.at("policy_seat").get<int>();
  Check(seed > 0);
  Check(seat == 0 || seat == 1);
  Check(entry.at("schema_version") == 1);
  Check(entry.at("policy_seed") == seed + 100000);
  Check(entry.at("chance_scope_registry_sha256") ==
        duel::kChanceScopeRegistrySha256);
  Check(path.filename() == "seed-" + std::to_string(seed) + "-seat-" +
                               std::to_string(seat) + ".json");
  Check(entry.at("cpp_history").is_array());
  return entry;
}

void CheckProjection(const duel::DuelState &state, open_spiel::Player viewer) {
  Check(nlohmann::json::parse(state.ObservationString(viewer)).is_object());
  Check(
      nlohmann::json::parse(state.InformationStateString(viewer)).is_object());
  const std::vector<float> observation = state.ObservationTensor(viewer);
  const std::vector<float> information = state.InformationStateTensor(viewer);
  Check(observation.size() == duel::kObservationTensorSize);
  Check(information.size() == duel::kInformationStateTensorSize);
  Check(std::all_of(observation.begin(), observation.end(),
                    [](float value) { return std::isfinite(value); }));
  Check(std::all_of(information.begin(), information.end(),
                    [](float value) { return std::isfinite(value); }));
}

void Increment(nlohmann::json &counts, const std::string &key,
               std::size_t amount = 1) {
  counts[key] = counts.value(key, std::size_t{0}) + amount;
}

bool SameProjection(const duel::DuelState &left, const duel::DuelState &right,
                    open_spiel::Player viewer) {
  return left.ObservationString(viewer) == right.ObservationString(viewer) &&
         left.ObservationTensor(viewer) == right.ObservationTensor(viewer) &&
         left.InformationStateString(viewer) ==
             right.InformationStateString(viewer) &&
         left.InformationStateTensor(viewer) ==
             right.InformationStateTensor(viewer);
}

std::unique_ptr<duel::DuelState>
TakeDuel(std::unique_ptr<open_spiel::State> state) {
  auto *duel_state = dynamic_cast<duel::DuelState *>(state.release());
  Check(duel_state != nullptr);
  return std::unique_ptr<duel::DuelState>(duel_state);
}

void CheckNodeSource(const duel::DuelStateData &data,
                     const duel::NodeFrame &node) {
  if (node.source == duel::kNoNodeSource)
    return;
  if (const std::optional<std::size_t> token =
          duel::DecodeMilitaryTokenNodeSource(node.source)) {
    Check(data.tracks.military_tokens[*token] ==
          duel::MilitaryTokenState::kApplied);
    return;
  }
  const std::optional<duel::MaterialIndex> material =
      duel::DecodeMaterialNodeSource(node.source);
  Check(material.has_value());
  const duel::MaterialPlacement &placement = data.materials[*material];
  Check(placement.known_to == duel::kKnownToBoth);
  Check((placement.flags &
         static_cast<duel::MaterialFlags>(duel::MaterialFlag::kFaceUp)) != 0);
}

void AuditVisibleRoot(const duel::DuelState &state, int seed, int seat,
                      std::size_t step, nlohmann::json &summary) {
  static_cast<void>(seed);
  static_cast<void>(seat);
  static_cast<void>(step);
  const nlohmann::json serialized = nlohmann::json::parse(state.Serialize());
  const nlohmann::json &data_json = serialized.at("data");
  const std::set<std::string> expected_fields{
      "chance_invocation_counters",
      "current",
      "materials",
      "may_trigger_prepared_conspiracy",
      "pending",
      "pending_opponent_building_type",
      "pending_shuffle",
      "pending_turn",
      "players",
      "referee_players",
      "senate_influence",
      "senate_reserve",
      "terminal",
      "tracks",
      "visible_history",
  };
  std::set<std::string> actual_fields;
  for (const auto &[key, value] : data_json.items()) {
    static_cast<void>(value);
    actual_fields.insert(key);
  }
  Check(actual_fields == expected_fields);
  Check(data_json.at("pending_shuffle").is_null());
  for (const std::string &field : expected_fields) {
    Increment(summary["field_families"], field);
  }

  const duel::DuelStateData &data = testing::DuelFixtureBuilder::Data(state);
  for (duel::MaterialIndex material = 0; material < generated::kMaterialCount;
       ++material) {
    const std::optional<duel::MaterialRef> ref = duel::ToMaterialRef(material);
    Check(ref.has_value());
    Increment(summary["field_families"],
              "materials/scanned_kind/" +
                  std::to_string(static_cast<int>(ref->kind)));
    if (ref->kind == duel::MaterialKind::kBuilding) {
      Increment(summary["field_families"],
                "materials/scanned_building_subtype/" +
                    std::to_string(static_cast<int>(
                        generated::kBuildings[ref->id - 1].subtype)));
    }
    const duel::MaterialPlacement &placement = data.materials[material];
    if (placement.known_to != duel::kKnownToBoth) {
      Increment(summary["field_families"],
                "materials/hidden_zone/" +
                    std::to_string(static_cast<int>(placement.zone)));
    }
  }
  CheckNodeSource(data, data.current);
  for (const duel::NodeFrame &node : data.pending) {
    CheckNodeSource(data, node);
  }
  for (open_spiel::Player viewer = 0; viewer < 2; ++viewer) {
    CheckProjection(state, viewer);
    Increment(summary["viewers"], std::to_string(viewer));
    for (const duel::VisibleEvent &event : data.visible_history[viewer]) {
      if (event.kind == duel::VisibleEventKind::kPrivateActionOccurred &&
          event.actor != viewer) {
        Check(event.action == open_spiel::kInvalidAction);
        Check(event.material == duel::kNoMaterialIndex);
        Check((event.flags & ~duel::kPublicMaterialFlags) == 0);
      }
      if (event.kind == duel::VisibleEventKind::kMaterialDiscovered) {
        Check(event.material < data.materials.size());
        Check(event.action == open_spiel::kInvalidAction);
        Check((event.flags & ~duel::kPublicMaterialFlags) == 0);
      }
    }
  }
  Increment(summary["node_kinds"],
            std::to_string(static_cast<int>(data.current.kind)));
  summary["decision_roots"] = summary["decision_roots"].get<std::size_t>() + 1;
}

void AuditPrivateActionFamilies(
    const std::shared_ptr<const open_spiel::Game> &game,
    nlohmann::json &summary) {
  for (std::size_t index = 0; index < kPrivateActionLocators.size(); ++index) {
    const NamedLocator &named = kPrivateActionLocators[index];
    const generated::ActionKind expected = kPrivateActionKinds[index];
    const std::unique_ptr<duel::DuelState> root =
        ReplayDecision(*game, named.locator);
    const duel::DuelStateData &root_data =
        testing::DuelFixtureBuilder::Data(*root);
    std::vector<open_spiel::Action> candidates;
    for (open_spiel::Action action : root->LegalActions()) {
      const generated::CanonicalAction *canonical =
          generated::DecodeAction(action);
      if (canonical != nullptr && canonical->kind == expected) {
        if (expected == generated::ActionKind::kLockProgressToken) {
          const duel::MaterialIndex progress = *duel::ToMaterialIndex(
              {duel::MaterialKind::kProgress, canonical->arguments[0]});
          if (root_data.materials[progress].known_to == duel::kKnownToBoth) {
            continue;
          }
        }
        candidates.push_back(action);
      }
    }
    Check(candidates.size() >= 2);
    open_spiel::Action alternative = candidates[1];
    const generated::CanonicalAction *first =
        generated::DecodeAction(candidates[0]);
    Check(first != nullptr);
    if (expected == generated::ActionKind::kChooseAndPlaceDivinity) {
      const auto same_space = std::find_if(
          candidates.begin() + 1, candidates.end(),
          [&](open_spiel::Action action) {
            const generated::CanonicalAction *candidate =
                generated::DecodeAction(action);
            return candidate != nullptr &&
                   candidate->arguments[1] == first->arguments[1] &&
                   candidate->arguments[0] != first->arguments[0];
          });
      Check(same_space != candidates.end());
      alternative = *same_space;
    } else if (expected == generated::ActionKind::kPrepareConspiracy) {
      const std::int16_t conspiracy = first->arguments[1] == 1 ? 2 : 1;
      alternative = Action(generated::ActionKind::kPrepareConspiracy,
                           {first->arguments[0], conspiracy});
    }
    const open_spiel::Player holder = root->CurrentPlayer();
    const open_spiel::Player non_holder = 1 - holder;
    const std::unique_ptr<duel::DuelState> left =
        TakeDuel(root->Child(candidates[0]));
    nlohmann::json altered = nlohmann::json::parse(left->Serialize());
    nlohmann::json &history = altered["data"]["visible_history"][holder];
    bool replaced = false;
    for (auto event = history.rbegin(); event != history.rend(); ++event) {
      if ((*event).at(0) ==
              static_cast<int>(duel::VisibleEventKind::kObservedAction) &&
          (*event).at(1) == holder && (*event).at(2) == candidates[0]) {
        (*event)[2] = alternative;
        replaced = true;
        break;
      }
    }
    Check(replaced);
    const std::unique_ptr<duel::DuelState> right =
        TakeDuel(game->DeserializeState(altered.dump()));
    Check(SameProjection(*left, *right, non_holder));
    Check(!SameProjection(*left, *right, holder));
    const duel::DuelStateData &left_data =
        testing::DuelFixtureBuilder::Data(*left);
    const duel::DuelStateData &right_data =
        testing::DuelFixtureBuilder::Data(*right);
    Check(left_data.visible_history[non_holder] ==
          right_data.visible_history[non_holder]);
    Check(left_data.visible_history[holder] !=
          right_data.visible_history[holder]);
    Increment(summary["private_action_families"], std::string(named.name));
  }
}

std::string DisclosureForAxis(std::string_view axis) {
  if (axis == "unrevealed_building")
    return "structure_reveal";
  if (axis == "unrevealed_decree")
    return "decree_reveal";
  if (axis == "opponent_private_conspiracy") {
    return "conspiracy_trigger";
  }
  if (axis == "opponent_private_divinity_candidates") {
    return "divinity_age_two_reveal";
  }
  if (axis == "future_divinity_deck_order") {
    return "divinity_age_two_reveal";
  }
  throw std::runtime_error("unknown disclosure axis");
}

void AuditFixtureVisibility(
    const std::shared_ptr<const open_spiel::Game> &game,
    const std::vector<testing::DuelSubgameFixture> &fixtures,
    nlohmann::json &summary) {
  for (const testing::DuelSubgameFixture &fixture : fixtures) {
    for (const testing::DuelCounterfactualPair &pair :
         fixture.counterfactuals) {
      std::unique_ptr<duel::DuelState> left =
          testing::ReplayFixtureWorld(game, pair.provenance[0]);
      std::unique_ptr<duel::DuelState> right =
          testing::ReplayFixtureWorld(game, pair.provenance[1]);
      Check(left->Serialize() != right->Serialize());
      Check(SameProjection(*left, *right, pair.viewer));
      Check(left->LegalActions() == right->LegalActions());
      const nlohmann::json left_referee =
          nlohmann::json::parse(left->Serialize())["data"]["referee_players"];
      const nlohmann::json right_referee =
          nlohmann::json::parse(right->Serialize())["data"]["referee_players"];
      Check(left_referee == right_referee);
      for (const std::array<open_spiel::Action, 2> &actions :
           pair.reveal_actions) {
        const std::vector<open_spiel::Action> left_legal = left->LegalActions();
        const std::vector<open_spiel::Action> right_legal =
            right->LegalActions();
        Check(std::binary_search(left_legal.begin(), left_legal.end(),
                                 actions[0]));
        Check(std::binary_search(right_legal.begin(), right_legal.end(),
                                 actions[1]));
        left->ApplyAction(actions[0]);
        right->ApplyAction(actions[1]);
      }
      Check(left->InformationStateString(pair.viewer) !=
            right->InformationStateString(pair.viewer));
      Increment(summary["disclosure_transitions"],
                DisclosureForAxis(pair.hidden_axis));
    }
  }
}

void AuditDirectedCoverage(const std::shared_ptr<const open_spiel::Game> &game,
                           nlohmann::json &summary) {
  std::set<std::pair<std::uint64_t, int>> roots;
  for (std::size_t index = 0; index < kActionFamilyLocators.size(); ++index) {
    const DecisionLocator locator = kActionFamilyLocators[index];
    const std::unique_ptr<duel::DuelState> state =
        ReplayDecision(*game, locator);
    const generated::ActionFamily &family = generated::kActionFamilies[index];
    const std::vector<open_spiel::Action> legal = state->LegalActions();
    Check(
        std::any_of(legal.begin(), legal.end(), [&](open_spiel::Action action) {
          const generated::CanonicalAction *canonical =
              generated::DecodeAction(action);
          return canonical != nullptr && canonical->kind == family.kind;
        }));
    Increment(summary["action_families"], std::string(family.name));
    roots.emplace(locator.root, locator.decision);
  }
  for (std::size_t index = 0; index < kWonderLocators.size(); ++index) {
    const DecisionLocator locator = kWonderLocators[index];
    const std::unique_ptr<duel::DuelState> state =
        ReplayDecision(*game, locator);
    const std::int16_t wonder_id = static_cast<std::int16_t>(index + 1);
    const std::vector<open_spiel::Action> legal = state->LegalActions();
    Check(
        std::any_of(legal.begin(), legal.end(), [&](open_spiel::Action action) {
          const generated::CanonicalAction *canonical =
              generated::DecodeAction(action);
          return canonical != nullptr &&
                 canonical->kind == generated::ActionKind::kConstructWonder &&
                 canonical->arguments[1] == wonder_id;
        }));
    const std::string contract = "W" + std::string(wonder_id < 10 ? "0" : "") +
                                 std::to_string(wonder_id);
    Increment(summary["wonders"], contract);
    roots.emplace(locator.root, locator.decision);
  }
  for (const NamedLocator &named : kCrossWonderLocators) {
    Increment(summary["cross_wonder_contracts"], std::string(named.name));
    roots.emplace(named.locator.root, named.locator.decision);
  }
  for (const auto &[root, decision] : roots) {
    const std::unique_ptr<duel::DuelState> state =
        ReplayDecision(*game, {root, decision});
    AuditVisibleRoot(*state, static_cast<int>(root), -1,
                     static_cast<std::size_t>(decision), summary);
  }
  Check(summary["action_families"].size() == generated::kActionFamilyCount);
  Check(summary["wonders"].size() == generated::kWonders.size());
  Check(summary["cross_wonder_contracts"].size() ==
        kCrossWonderLocators.size());
}

void AuditPrivateProgressDisclosure(
    const std::shared_ptr<const open_spiel::Game> &game,
    nlohmann::json &summary) {
  const std::unique_ptr<duel::DuelState> root =
      ReplayDecision(*game, {100000, 22});
  const std::vector<open_spiel::Action> legal = root->LegalActions();
  const auto selected =
      std::find_if(legal.begin(), legal.end(), [](open_spiel::Action action) {
        const generated::CanonicalAction *canonical =
            generated::DecodeAction(action);
        return canonical != nullptr &&
               canonical->kind ==
                   generated::ActionKind::kChooseProgressTokenFromBox;
      });
  Check(selected != legal.end());
  const generated::CanonicalAction *canonical =
      generated::DecodeAction(*selected);
  Check(canonical != nullptr);
  const duel::MaterialIndex material = *duel::ToMaterialIndex(
      {duel::MaterialKind::kProgress, canonical->arguments[0]});
  const std::unique_ptr<duel::DuelState> child =
      TakeDuel(root->Child(*selected));
  const duel::MaterialPlacement &placement =
      testing::DuelFixtureBuilder::Data(*child).materials[material];
  Check(placement.known_to == duel::kKnownToBoth);
  for (open_spiel::Player viewer = 0; viewer < 2; ++viewer) {
    Check(root->ObservationString(viewer) != child->ObservationString(viewer));
    Check(root->InformationStateString(viewer) !=
          child->InformationStateString(viewer));
  }
  Increment(summary["disclosure_transitions"], "private_progress_acquisition");
}

void AuditPublicProgressLock(
    const std::shared_ptr<const open_spiel::Game> &game,
    nlohmann::json &summary) {
  duel::GlobalTracks tracks;
  tracks.age = 1;
  tracks.game_start_player = 0;
  tracks.age_start_player = 0;
  testing::DuelFixtureBuilder builder(game);
  builder.SetCurrent({duel::NodeKind::kTriggerPreparedConspiracy, 0})
      .SetPending({{duel::NodeKind::kPlayerTurn, 0}})
      .SetTracks(tracks)
      .SetTerminal({duel::TerminalReason::kNone, open_spiel::kInvalidPlayer})
      .SetCoins(0, 20)
      .SetCoins(1, 20)
      .SetSenate(0, {1, 0, 0, 0, 0, 0}, 11)
      .SetSenate(1, {0, 0, 0, 0, 0, 0}, 12)
      .SetPlacement(
          {duel::MaterialKind::kConspiracy, 5},
          {duel::Zone::kPlayerArea, 5, 0, duel::KnownToPlayer(0),
           static_cast<duel::MaterialFlags>(duel::MaterialFlag::kPrepared)})
      .SetPlacement(
          {duel::MaterialKind::kBuilding, 91},
          {duel::Zone::kConspiracyFoundation, 5, 0, duel::kKnownToBoth,
           static_cast<duel::MaterialFlags>(duel::MaterialFlag::kFaceUp)})
      .SetPlacement({duel::MaterialKind::kBuilding, 74}, Draft(1, 1, 9));
  for (std::int16_t id = 1; id <= 15; ++id) {
    builder.SetPlacement({duel::MaterialKind::kProgress, id},
                         {duel::Zone::kDeck, 0, -1, duel::kKnownToNone, 0});
  }
  builder.SetPlacement(
      {duel::MaterialKind::kProgress, 7},
      {duel::Zone::kBoard, 7, -1, duel::kKnownToBoth,
       static_cast<duel::MaterialFlags>(duel::MaterialFlag::kFaceUp)});
  std::unique_ptr<duel::DuelState> root = builder.Build();
  root->ApplyAction(Action(generated::ActionKind::kTriggerConspiracy, {5}));
  Check(root->CurrentNodeKind() == duel::NodeKind::kLockProgressToken);
  const std::unique_ptr<duel::DuelState> child = TakeDuel(
      root->Child(Action(generated::ActionKind::kLockProgressToken, {7})));
  const duel::MaterialPlacement &locked =
      testing::DuelFixtureBuilder::Data(*child)
          .materials[*duel::ToMaterialIndex(
              {duel::MaterialKind::kProgress, 7})];
  Check(locked.known_to == duel::kKnownToBoth);
  Check((locked.flags &
         static_cast<duel::MaterialFlags>(duel::MaterialFlag::kLocked)) != 0);
  for (open_spiel::Player viewer = 0; viewer < 2; ++viewer) {
    Check(root->ObservationString(viewer) != child->ObservationString(viewer));
    Check(root->InformationStateString(viewer) !=
          child->InformationStateString(viewer));
  }
  Increment(summary["disclosure_transitions"], "public_progress_lock");
}

void CheckPositiveCounts(const nlohmann::json &counts) {
  Check(counts.is_object());
  Check(!counts.empty());
  for (const auto &[name, count] : counts.items()) {
    static_cast<void>(name);
    Check(count.get<std::size_t>() > 0);
  }
}

void CheckObservationCoverage(const nlohmann::json &summary) {
  Check(summary.at("_prepared_root_pairs") ==
        summary.at("counterfactual_pairs"));
  CheckPositiveCounts(summary.at("viewers"));
  CheckPositiveCounts(summary.at("seats"));
  CheckPositiveCounts(summary.at("node_kinds"));
  CheckPositiveCounts(summary.at("private_action_families"));
  CheckPositiveCounts(summary.at("disclosure_transitions"));
  CheckPositiveCounts(summary.at("field_families"));
  CheckPositiveCounts(summary.at("wonders"));
  CheckPositiveCounts(summary.at("cross_wonder_contracts"));
  CheckPositiveCounts(summary.at("action_families"));
  for (std::string_view mutation :
       {"unknown_placement", "private_knowledge", "private_lock",
        "private_history", "future_chance", "combined"}) {
    Check(summary["field_families"].contains("mutation/" +
                                             std::string(mutation)));
  }
  for (std::string_view axis :
       {"future_divinity_deck_order", "opponent_private_conspiracy",
        "opponent_private_divinity_candidates", "unrevealed_building",
        "unrevealed_decree"}) {
    Check(
        summary["field_families"].contains("hidden_axis/" + std::string(axis)));
  }
  for (int kind = 0; kind < static_cast<int>(duel::MaterialKind::kCount);
       ++kind) {
    Check(summary["field_families"].contains("materials/scanned_kind/" +
                                             std::to_string(kind)));
  }
  for (int subtype = 0;
       subtype <= static_cast<int>(generated::BuildingSubtype::kConspirator);
       ++subtype) {
    Check(summary["field_families"].contains(
        "materials/scanned_building_subtype/" + std::to_string(subtype)));
  }
}

void AuditBeliefRoot(const duel::DuelState &state, nlohmann::json &summary) {
  const open_spiel::Player viewer = state.CurrentPlayer();
  const std::vector<open_spiel::Action> legal = state.LegalActions();
  const std::string information = state.InformationStateString(viewer);
  const std::vector<float> information_tensor =
      state.InformationStateTensor(viewer);
  PreparedRootEvidence baseline_evidence =
      CanonicalPreparedRootEvidence(state, viewer);
  CheckResamplingContract(state, viewer, baseline_evidence);
  const PreparedRootSignature &baseline = baseline_evidence.signature;
  const std::vector<duel::WeightedWorld> &worlds = baseline_evidence.worlds;
  const nlohmann::json baseline_data =
      nlohmann::json::parse(state.Serialize()).at("data");
  for (const duel::WeightedWorld &world : worlds) {
    Check(world.state->CurrentPlayer() == viewer);
    Check(world.state->LegalActions() == legal);
    Check(SameProjection(state, *world.state, viewer));
    Check(world.state->InformationStateString(viewer) == information);
    Check(world.state->InformationStateTensor(viewer) == information_tensor);
    const nlohmann::json world_data =
        nlohmann::json::parse(world.state->Serialize()).at("data");
    Check(world_data.at("referee_players") ==
          baseline_data.at("referee_players"));
    std::set<std::string> mutations;
    const nlohmann::json &baseline_materials = baseline_data.at("materials");
    const nlohmann::json &world_materials = world_data.at("materials");
    for (duel::MaterialIndex material = 0; material < generated::kMaterialCount;
         ++material) {
      const nlohmann::json &baseline_placement =
          baseline_materials.at(material);
      const nlohmann::json &world_placement = world_materials.at(material);
      if (baseline_placement == world_placement)
        continue;
      const std::optional<duel::MaterialRef> ref =
          duel::ToMaterialRef(material);
      Check(ref.has_value());
      Increment(summary["field_families"],
                "materials/kind/" +
                    std::to_string(static_cast<int>(ref->kind)));
      Increment(summary["field_families"],
                "materials/zone/" +
                    std::to_string(baseline_placement.at(0).get<int>()));
      Increment(summary["field_families"],
                "materials/zone/" +
                    std::to_string(world_placement.at(0).get<int>()));
      if (ref->kind == duel::MaterialKind::kBuilding) {
        Increment(summary["field_families"],
                  "materials/building_subtype/" +
                      std::to_string(static_cast<int>(
                          generated::kBuildings[ref->id - 1].subtype)));
      }
      if (baseline_placement.at(0) != world_placement.at(0) ||
          baseline_placement.at(1) != world_placement.at(1) ||
          baseline_placement.at(2) != world_placement.at(2)) {
        mutations.insert("unknown_placement");
      }
      if (baseline_placement.at(3) != world_placement.at(3)) {
        mutations.insert("private_knowledge");
      }
      const int flags_delta = baseline_placement.at(4).get<int>() ^
                              world_placement.at(4).get<int>();
      if ((flags_delta & static_cast<int>(duel::MaterialFlag::kLocked)) != 0) {
        mutations.insert("private_lock");
      }
    }
    if (baseline_data.at("visible_history").at(1 - viewer) !=
        world_data.at("visible_history").at(1 - viewer)) {
      mutations.insert("private_history");
    }
    bool future_counter_changed = false;
    for (std::size_t scope = duel::kSetupChanceScopeCount;
         scope < duel::kChanceScopeCount; ++scope) {
      future_counter_changed =
          future_counter_changed ||
          baseline_data.at("chance_invocation_counters").at(scope) !=
              world_data.at("chance_invocation_counters").at(scope);
    }
    if (future_counter_changed)
      mutations.insert("future_chance");
    if (mutations.size() > 1)
      mutations.insert("combined");
    for (const std::string &mutation : mutations) {
      const std::string key = "mutation/" + mutation;
      Increment(summary["field_families"], key);
    }
    Check(CanonicalPreparedRootSignature(*world.state, viewer) == baseline);
    summary["_prepared_root_pairs"] =
        summary["_prepared_root_pairs"].get<std::size_t>() + 1;
  }
  Check(CanonicalPreparedRootSignature(state, viewer) == baseline);
  summary["counterfactual_pairs"] =
      summary["counterfactual_pairs"].get<std::size_t>() + worlds.size();
}

void RecordMaterialCoverage(const duel::DuelState &left,
                            const duel::DuelState &right,
                            nlohmann::json &summary) {
  const auto &left_materials =
      testing::DuelFixtureBuilder::Data(left).materials;
  const auto &right_materials =
      testing::DuelFixtureBuilder::Data(right).materials;
  for (duel::MaterialIndex material = 0; material < generated::kMaterialCount;
       ++material) {
    if (left_materials[material] == right_materials[material])
      continue;
    const std::optional<duel::MaterialRef> ref = duel::ToMaterialRef(material);
    Check(ref.has_value());
    Increment(summary["field_families"],
              "materials/kind/" + std::to_string(static_cast<int>(ref->kind)));
    Increment(summary["field_families"],
              "materials/zone/" + std::to_string(static_cast<int>(
                                      left_materials[material].zone)));
    Increment(summary["field_families"],
              "materials/zone/" + std::to_string(static_cast<int>(
                                      right_materials[material].zone)));
    if (ref->kind == duel::MaterialKind::kBuilding) {
      Increment(summary["field_families"],
                "materials/building_subtype/" +
                    std::to_string(static_cast<int>(
                        generated::kBuildings[ref->id - 1].subtype)));
    }
  }
}

void AuditFixtureBeliefs(
    const std::shared_ptr<const open_spiel::Game> &game,
    const std::vector<testing::DuelSubgameFixture> &fixtures,
    nlohmann::json &summary) {
  for (const testing::DuelSubgameFixture &fixture : fixtures) {
    for (const testing::DuelCounterfactualPair &pair :
         fixture.counterfactuals) {
      const std::unique_ptr<duel::DuelState> left =
          testing::ReplayFixtureWorld(game, pair.provenance[0]);
      const std::unique_ptr<duel::DuelState> right =
          testing::ReplayFixtureWorld(game, pair.provenance[1]);
      Check(left->InformationStateString(pair.viewer) ==
            right->InformationStateString(pair.viewer));
      Check(left->LegalActions() == right->LegalActions());
      Check(CanonicalPreparedRootSignature(*left, pair.viewer) ==
            CanonicalPreparedRootSignature(*right, pair.viewer));
      RecordMaterialCoverage(*left, *right, summary);
      Increment(summary["field_families"], "hidden_axis/" + pair.hidden_axis);
      summary["_prepared_root_pairs"] =
          summary["_prepared_root_pairs"].get<std::size_t>() + 1;
      summary["counterfactual_pairs"] =
          summary["counterfactual_pairs"].get<std::size_t>() + 1;
    }
  }
}

void AuditDirectedBeliefs(const std::shared_ptr<const open_spiel::Game> &game,
                          nlohmann::json &summary) {
  std::set<std::pair<std::uint64_t, int>> roots;
  for (const DecisionLocator locator : kActionFamilyLocators) {
    roots.emplace(locator.root, locator.decision);
  }
  for (const DecisionLocator locator : kWonderLocators) {
    roots.emplace(locator.root, locator.decision);
  }
  for (const NamedLocator &named : kCrossWonderLocators) {
    roots.emplace(named.locator.root, named.locator.decision);
  }
  for (const auto &[root, decision] : roots) {
    const std::unique_ptr<duel::DuelState> state =
        ReplayDecision(*game, {root, decision});
    AuditBeliefRoot(*state, summary);
  }
}

void AuditFutureChanceCounter(
    const std::shared_ptr<const open_spiel::Game> &game,
    nlohmann::json &summary) {
  const std::unique_ptr<duel::DuelState> left =
      ReplayDecision(*game, {100000, 70});
  nlohmann::json altered = nlohmann::json::parse(left->Serialize());
  nlohmann::json &counters = altered["data"]["chance_invocation_counters"];
  counters[duel::kSetupChanceScopeCount] =
      counters.at(duel::kSetupChanceScopeCount).get<std::uint32_t>() + 1;
  const std::unique_ptr<duel::DuelState> right =
      TakeDuel(game->DeserializeState(altered.dump()));
  const open_spiel::Player viewer = left->CurrentPlayer();
  Check(SameProjection(*left, *right, viewer));
  Check(left->LegalActions() == right->LegalActions());
  Check(CanonicalPreparedRootSignature(*left, viewer) ==
        CanonicalPreparedRootSignature(*right, viewer));
  RecordMaterialCoverage(*left, *right, summary);
  Increment(summary["field_families"], "mutation/future_chance");
  summary["_prepared_root_pairs"] =
      summary["_prepared_root_pairs"].get<std::size_t>() + 1;
  summary["counterfactual_pairs"] =
      summary["counterfactual_pairs"].get<std::size_t>() + 1;
}

void AuditPrivateLockBelief(const std::shared_ptr<const open_spiel::Game> &game,
                            nlohmann::json &summary) {
  const std::unique_ptr<duel::DuelState> root =
      ReplayDecision(*game, {100018, 33});
  const duel::DuelStateData &data = testing::DuelFixtureBuilder::Data(*root);
  std::vector<open_spiel::Action> private_actions;
  for (open_spiel::Action action : root->LegalActions()) {
    const generated::CanonicalAction *canonical =
        generated::DecodeAction(action);
    if (canonical == nullptr ||
        canonical->kind != generated::ActionKind::kLockProgressToken) {
      continue;
    }
    const duel::MaterialIndex progress = *duel::ToMaterialIndex(
        {duel::MaterialKind::kProgress, canonical->arguments[0]});
    if (data.materials[progress].known_to != duel::kKnownToBoth) {
      private_actions.push_back(action);
    }
  }
  Check(private_actions.size() >= 2);
  std::unique_ptr<duel::DuelState> left =
      TakeDuel(root->Child(private_actions[0]));
  std::unique_ptr<duel::DuelState> right =
      TakeDuel(root->Child(private_actions[1]));
  const open_spiel::Player viewer = 1 - root->CurrentPlayer();
  Check(SameProjection(*left, *right, viewer));
  for (int step = 0; step < 8 && left->CurrentPlayer() != viewer; ++step) {
    Check(left->CurrentPlayer() == right->CurrentPlayer());
    const std::vector<open_spiel::Action> left_legal = left->LegalActions();
    const std::vector<open_spiel::Action> right_legal = right->LegalActions();
    const auto common = std::find_if(
        left_legal.begin(), left_legal.end(), [&](open_spiel::Action action) {
          return std::binary_search(right_legal.begin(), right_legal.end(),
                                    action);
        });
    Check(common != left_legal.end());
    left->ApplyAction(*common);
    right->ApplyAction(*common);
    Check(SameProjection(*left, *right, viewer));
  }
  Check(left->CurrentPlayer() == viewer);
  Check(right->CurrentPlayer() == viewer);
  Check(left->LegalActions() == right->LegalActions());
  Check(CanonicalPreparedRootSignature(*left, viewer) ==
        CanonicalPreparedRootSignature(*right, viewer));
  Increment(summary["field_families"], "mutation/private_lock");
  summary["_prepared_root_pairs"] =
      summary["_prepared_root_pairs"].get<std::size_t>() + 1;
  summary["counterfactual_pairs"] =
      summary["counterfactual_pairs"].get<std::size_t>() + 1;
}

template <typename Function>
void ForEachCorpusDecision(const std::shared_ptr<const open_spiel::Game> &game,
                           const std::vector<std::filesystem::path> &files,
                           Function function) {
  std::set<std::pair<int, int>> identities;
  for (const std::filesystem::path &path : files) {
    const nlohmann::json entry = ReadCorpusEntry(path);
    const int seed = entry.at("seed").get<int>();
    const int seat = entry.at("policy_seat").get<int>();
    Check(identities.emplace(seed, seat).second);
    std::unique_ptr<open_spiel::State> state = game->NewInitialState();
    std::size_t step = 0;
    for (const nlohmann::json &encoded : entry.at("cpp_history")) {
      try {
        Check(encoded.is_number_integer());
        const open_spiel::Action action = encoded.get<open_spiel::Action>();
        Check(!state->IsTerminal());
        const std::vector<open_spiel::Action> legal = state->LegalActions();
        Check(std::find(legal.begin(), legal.end(), action) != legal.end());
        if (!state->IsChanceNode()) {
          const auto *duel_state =
              dynamic_cast<const duel::DuelState *>(state.get());
          Check(duel_state != nullptr);
          function(*duel_state, seed, seat, step);
        }
        state->ApplyAction(action);
      } catch (const std::exception &error) {
        throw std::runtime_error(
            "seed=" + std::to_string(seed) + " seat=" + std::to_string(seat) +
            " step=" + std::to_string(step) + " " + error.what());
      }
      ++step;
    }
    Check(state->IsTerminal());
  }
}

void MergeCounts(nlohmann::json &destination, const nlohmann::json &source) {
  for (const auto &[key, count] : source.items()) {
    Increment(destination, key, count.get<std::size_t>());
  }
}

void AuditCorpusBeliefs(const std::shared_ptr<const open_spiel::Game> &game,
                        const std::vector<std::filesystem::path> &files,
                        nlohmann::json &summary) {
  std::vector<nlohmann::json> partial(files.size());
  std::vector<std::exception_ptr> errors(files.size());
  std::atomic<std::size_t> next{0};
  const std::size_t worker_count = std::min<std::size_t>(24, files.size());
  std::vector<std::jthread> workers;
  workers.reserve(worker_count);
  for (std::size_t worker = 0; worker < worker_count; ++worker) {
    workers.emplace_back([&] {
      while (true) {
        const std::size_t index = next.fetch_add(1);
        if (index >= files.size())
          return;
        try {
          nlohmann::json local{
              {"_prepared_root_pairs", 0},
              {"counterfactual_pairs", 0},
              {"field_families", nlohmann::json::object()},
          };
          const std::vector<std::filesystem::path> file{files[index]};
          ForEachCorpusDecision(
              game, file,
              [&](const duel::DuelState &state, int, int, std::size_t) {
                AuditBeliefRoot(state, local);
              });
          partial[index] = std::move(local);
        } catch (...) {
          errors[index] = std::current_exception();
        }
      }
    });
  }
  for (std::jthread &worker : workers) {
    worker.join();
  }
  for (std::size_t index = 0; index < files.size(); ++index) {
    if (errors[index])
      std::rethrow_exception(errors[index]);
    summary["_prepared_root_pairs"] =
        summary["_prepared_root_pairs"].get<std::size_t>() +
        partial[index].at("_prepared_root_pairs").get<std::size_t>();
    summary["counterfactual_pairs"] =
        summary["counterfactual_pairs"].get<std::size_t>() +
        partial[index].at("counterfactual_pairs").get<std::size_t>();
    MergeCounts(summary["field_families"], partial[index].at("field_families"));
  }
}

nlohmann::json
AuditObservationCorpus(const std::shared_ptr<const open_spiel::Game> &game,
                       const std::filesystem::path &corpus) {
  const std::vector<std::filesystem::path> files = CorpusFiles(corpus);
  nlohmann::json summary{
      {"contract", "observation-closed-v1"},
      {"_prepared_root_pairs", 0},
      {"rules_visibility", nullptr},
      {"corpus_games", files.size()},
      {"decision_roots", 0},
      {"counterfactual_pairs", 0},
      {"viewers", {{"0", 0}, {"1", 0}}},
      {"seats", {{"0", 0}, {"1", 0}}},
      {"node_kinds", nlohmann::json::object()},
      {"private_action_families", nlohmann::json::object()},
      {"disclosure_transitions", nlohmann::json::object()},
      {"field_families", nlohmann::json::object()},
      {"wonders", nlohmann::json::object()},
      {"cross_wonder_contracts", nlohmann::json::object()},
      {"action_families", nlohmann::json::object()},
      {"counterexample", nullptr},
  };
  const std::vector<testing::DuelSubgameFixture> fixtures{
      testing::BuildAgeThreeHiddenBuildingFixture(game),
      testing::BuildPrivateConspiracyFixture(game),
      testing::BuildPantheonPrivateSelectionFixture(game),
      testing::BuildAgoraSenateEndgameFixture(game),
  };
  for (const std::filesystem::path &path : files) {
    const nlohmann::json entry = ReadCorpusEntry(path);
    Increment(summary["seats"],
              std::to_string(entry.at("policy_seat").get<int>()));
  }
  ForEachCorpusDecision(
      game, files,
      [&](const duel::DuelState &state, int seed, int seat, std::size_t step) {
        AuditVisibleRoot(state, seed, seat, step, summary);
      });
  AuditDirectedCoverage(game, summary);
  AuditPrivateActionFamilies(game, summary);
  AuditFixtureVisibility(game, fixtures, summary);
  AuditPrivateProgressDisclosure(game, summary);
  AuditPublicProgressLock(game, summary);
  Check(summary["private_action_families"].size() ==
        kPrivateActionLocators.size());
  Check(summary["disclosure_transitions"].size() == 6);
  summary["rules_visibility"] = "rules-visible-v1";
  AuditCorpusBeliefs(game, files, summary);
  AuditDirectedBeliefs(game, summary);
  AuditFixtureBeliefs(game, fixtures, summary);
  AuditFutureChanceCounter(game, summary);
  AuditPrivateLockBelief(game, summary);
  CheckObservationCoverage(summary);
  summary.erase("_prepared_root_pairs");
  return summary;
}

constexpr std::array<duel::IsmctsProfile, 4> kIsmctsProfiles{{
    duel::IsmctsProfile::kL0,
    duel::IsmctsProfile::kL1,
    duel::IsmctsProfile::kL2,
    duel::IsmctsProfile::kL3,
}};

std::string_view IsmctsProfileLabel(duel::IsmctsProfile profile) {
  switch (profile) {
  case duel::IsmctsProfile::kL0:
    return "L0";
  case duel::IsmctsProfile::kL1:
    return "L1";
  case duel::IsmctsProfile::kL2:
    return "L2";
  case duel::IsmctsProfile::kL3:
    return "L3";
  }
  throw std::invalid_argument("unknown ISMCTS test profile");
}

std::set<std::string> JsonKeys(const nlohmann::json &value) {
  Check(value.is_object());
  std::set<std::string> keys;
  for (const auto &[key, item] : value.items()) {
    static_cast<void>(item);
    keys.insert(key);
  }
  return keys;
}

void CheckFiniteJson(const nlohmann::json &value) {
  Check(!value.is_null());
  if (value.is_number_float()) {
    Check(std::isfinite(value.get<double>()));
    return;
  }
  if (value.is_array()) {
    for (const nlohmann::json &item : value)
      CheckFiniteJson(item);
    return;
  }
  if (value.is_object()) {
    for (const auto &[key, item] : value.items()) {
      static_cast<void>(key);
      CheckFiniteJson(item);
    }
  }
}

void CheckSearchStrings(const nlohmann::json &value,
                        const std::set<std::string> &allowed) {
  if (value.is_string()) {
    Check(allowed.contains(value.get<std::string>()));
    return;
  }
  if (value.is_array()) {
    for (const nlohmann::json &item : value) {
      CheckSearchStrings(item, allowed);
    }
    return;
  }
  if (value.is_object()) {
    for (const auto &[key, item] : value.items()) {
      static_cast<void>(key);
      CheckSearchStrings(item, allowed);
    }
  }
}

nlohmann::json CheckSearchResult(const duel::DuelState &state,
                                 duel::IsmctsProfile profile, bool repeat) {
  duel::IsmctsBot bot(profile);
  const auto first = bot.StepVerbose(state);
  if (repeat)
    Check(bot.StepVerbose(state) == first);
  const std::vector<open_spiel::Action> legal = state.LegalActions();
  Check(std::binary_search(legal.begin(), legal.end(), first.first));
  const nlohmann::json detail = nlohmann::json::parse(first.second);
  Check(detail.dump() == first.second);
  CheckFiniteJson(detail);
  CheckSearchStrings(detail,
                     {
                         std::string(IsmctsProfileLabel(profile)),
                         std::string(duel::IsmctsPolicyContractSha256(profile)),
                         "proven_immediate_loss",
                         "proven_immediate_win",
                         "unresolved",
                         "terminal_loss",
                         "allows_forced_win",
                         "safe",
                         "blocks_forced_win",
                         "immediate_win",
                         std::string(duel::OneStepPolicyHash()),
                     });
  Check(JsonKeys(detail) == std::set<std::string>{
                                "action",
                                "belief_hash",
                                "binary_greedy_head_nodes",
                                "chance_samples",
                                "distinct_chance_outcomes",
                                "expanded_nodes",
                                "greedy_head_nodes",
                                "knowledge_hash",
                                "leaf_scale",
                                "maximum_chance_ordinal",
                                "maximum_choice_depth",
                                "maximum_transition_count",
                                "policy_contract_sha256",
                                "policy_id",
                                "profile",
                                "proof_work",
                                "simulation_schedule_id",
                                "root_action_limit",
                                "root_guidance_action",
                                "root_guidance_policy_hash",
                                "root_guidance_worlds",
                                "root_override_margin",
                                "root_actions",
                                "root_retained_actions",
                                "root_sample_rounds",
                                "root_tactical_rank",
                                "root_tactical_proof",
                                "simulations",
                                "ternary_greedy_head_nodes",
                                "uct_exploration",
                            });
  Check(detail.at("action") == first.first);
  Check(detail.at("profile") == IsmctsProfileLabel(profile));
  Check(detail.at("policy_contract_sha256") ==
        duel::IsmctsPolicyContractSha256(profile));
  Check(detail.at("policy_id") == duel::IsmctsPolicyId(profile));
  Check(detail.at("simulation_schedule_id") ==
        0x5343484544554C31ULL);
  Check(detail.at("action").is_number_integer());
  Check(detail.at("root_guidance_action").is_number_integer());
  Check(detail.at("root_action_limit") ==
        duel::GetIsmctsConfig(profile).root_action_limit);
  Check(detail.at("root_retained_actions").front() ==
        detail.at("root_guidance_action"));
  Check(detail.at("root_override_margin") ==
        duel::GetIsmctsConfig(profile).root_override_margin);
  Check(detail.at("uct_exploration") ==
        duel::GetIsmctsConfig(profile).uct_exploration);
  Check(detail.at("leaf_scale") ==
        duel::GetIsmctsConfig(profile).leaf_scale);
  for (const char *key : {
           "belief_hash",
           "binary_greedy_head_nodes",
           "chance_samples",
           "distinct_chance_outcomes",
           "expanded_nodes",
           "greedy_head_nodes",
           "knowledge_hash",
           "maximum_chance_ordinal",
           "maximum_choice_depth",
           "maximum_transition_count",
           "policy_id",
           "proof_work",
           "root_action_limit",
           "root_guidance_worlds",
           "root_sample_rounds",
           "simulation_schedule_id",
           "simulations",
           "ternary_greedy_head_nodes",
       }) {
    Check(detail.at(key).is_number_unsigned());
  }
  Check(detail.at("root_actions").is_array());
  Check(detail.at("root_retained_actions").is_array());
  Check(detail.at("root_actions").size() == legal.size());
  Check(detail.at("binary_greedy_head_nodes") <=
        2 * detail.at("root_retained_actions").size());
  Check(detail.at("ternary_greedy_head_nodes") <=
        2 * detail.at("root_retained_actions").size());
  Check(detail.at("greedy_head_nodes") ==
        (detail.at("expanded_nodes").get<std::uint64_t>() == 0
             ? 0
             : detail.at("expanded_nodes").get<std::uint64_t>() - 1));
  Check(detail.at("greedy_head_nodes") <= detail.at("simulations"));
  Check(detail.at("root_tactical_proof").is_string());
  const std::string root_proof =
      detail.at("root_tactical_proof").get<std::string>();
  Check(root_proof == "proven_immediate_win" ||
        root_proof == "proven_immediate_loss" || root_proof == "unresolved");
  for (const nlohmann::json &retained : detail.at("root_retained_actions")) {
    Check(retained.is_number_integer());
    Check(std::binary_search(legal.begin(), legal.end(),
                             retained.get<open_spiel::Action>()));
  }
  nlohmann::json proof = nlohmann::json::array();
  for (std::size_t index = 0; index < legal.size(); ++index) {
    const nlohmann::json &action = detail.at("root_actions").at(index);
    Check(JsonKeys(action) ==
          std::set<std::string>{"action", "one_step_total",
                                "one_step_tactical_rank", "one_step_value",
                                "proof", "proof_work", "retained",
                                "search_mean_value", "search_visits"});
    Check(action.at("action").is_number_integer());
    Check(action.at("search_mean_value").is_number_float());
    Check(action.at("proof_work").is_number_unsigned());
    Check(action.at("retained").is_boolean());
    Check(action.at("search_visits").is_number_unsigned());
    Check(action.at("action") == legal[index]);
    Check(std::abs(action.at("one_step_value").get<double>() -
                   std::tanh(action.at("one_step_total").get<double>() /
                             8192.0)) < 1e-12);
    const std::string status = action.at("proof").get<std::string>();
    Check(status == "proven_immediate_win" ||
          status == "proven_immediate_loss" || status == "unresolved");
    if (action.at("action") == first.first)
      Check(status == root_proof);
    proof.push_back({legal[index], status});
  }
  return {
      {"action", first.first},
      {"proof", std::move(proof)},
      {"verbose", first.second},
  };
}

void CheckSearchCounterfactuals(
    const std::shared_ptr<const open_spiel::Game> &game,
    const std::vector<testing::DuelSubgameFixture> &fixtures,
    nlohmann::json &profiles, std::size_t &public_distinctions) {
  for (const testing::DuelSubgameFixture &fixture : fixtures) {
    for (const testing::DuelCounterfactualPair &pair :
         fixture.counterfactuals) {
      const std::unique_ptr<duel::DuelState> left =
          testing::ReplayFixtureWorld(game, pair.provenance[0]);
      const std::unique_ptr<duel::DuelState> right =
          testing::ReplayFixtureWorld(game, pair.provenance[1]);
      Check(left->CurrentPlayer() == pair.viewer);
      Check(right->CurrentPlayer() == pair.viewer);
      Check(left->InformationStateString(pair.viewer) ==
            right->InformationStateString(pair.viewer));
      Check(left->LegalActions() == right->LegalActions());
      Check(CanonicalBeliefSignature(*left, pair.viewer) ==
            CanonicalBeliefSignature(*right, pair.viewer));
      Check(testing::IsmctsPreparedRootSignatureForTesting(*left) ==
            testing::IsmctsPreparedRootSignatureForTesting(*right));
      for (duel::IsmctsProfile profile : kIsmctsProfiles) {
        const std::string key(IsmctsProfileLabel(profile));
        Check(CheckSearchResult(*left, profile, false) ==
              CheckSearchResult(*right, profile, false));
        Increment(profiles[key]["executed_counterfactual_pairs"],
                  pair.hidden_axis);
        Increment(profiles[key]["seats"], std::to_string(pair.viewer));
        Increment(profiles[key]["viewers"], std::to_string(pair.viewer));
      }
      std::unique_ptr<duel::DuelState> revealed_left =
          testing::ReplayFixtureWorld(game, pair.provenance[0]);
      std::unique_ptr<duel::DuelState> revealed_right =
          testing::ReplayFixtureWorld(game, pair.provenance[1]);
      for (const std::array<open_spiel::Action, 2> &actions :
           pair.reveal_actions) {
        revealed_left->ApplyAction(actions[0]);
        revealed_right->ApplyAction(actions[1]);
      }
      Check(revealed_left->InformationStateString(pair.viewer) !=
            revealed_right->InformationStateString(pair.viewer));
      ++public_distinctions;
    }
  }
}

void CheckSearchSweep(const std::shared_ptr<const open_spiel::Game> &game,
                      nlohmann::json &profiles) {
  using SweepKey = std::tuple<std::uint64_t, int, std::size_t>;
  std::map<SweepKey, nlohmann::json> cache;
  const auto result = [&](DecisionLocator locator,
                          std::size_t profile_index) -> const nlohmann::json & {
    const SweepKey key{locator.root, locator.decision, profile_index};
    const auto found = cache.find(key);
    if (found != cache.end())
      return found->second;
    const std::unique_ptr<duel::DuelState> state =
        ReplayDecision(*game, locator);
    const duel::IsmctsProfile profile = kIsmctsProfiles[profile_index];
    const std::string profile_key(IsmctsProfileLabel(profile));
    nlohmann::json checked = CheckSearchResult(*state, profile, true);
    Increment(profiles[profile_key]["seats"],
              std::to_string(state->CurrentPlayer()));
    Increment(profiles[profile_key]["viewers"],
              std::to_string(state->CurrentPlayer()));
    profiles[profile_key]["unique_decisions"] =
        profiles[profile_key]["unique_decisions"].get<std::size_t>() + 1;
    return cache.emplace(key, std::move(checked)).first->second;
  };

  for (std::size_t index = 0; index < kActionFamilyLocators.size(); ++index) {
    const DecisionLocator locator = kActionFamilyLocators[index];
    const std::unique_ptr<duel::DuelState> state =
        ReplayDecision(*game, locator);
    const generated::ActionFamily &family = generated::kActionFamilies[index];
    const std::vector<open_spiel::Action> legal = state->LegalActions();
    Check(
        std::any_of(legal.begin(), legal.end(), [&](open_spiel::Action action) {
          const generated::CanonicalAction *canonical =
              generated::DecodeAction(action);
          return canonical != nullptr && canonical->kind == family.kind;
        }));
    for (std::size_t profile = 0; profile < kIsmctsProfiles.size(); ++profile) {
      static_cast<void>(result(locator, profile));
      Increment(profiles[std::string(IsmctsProfileLabel(
                    kIsmctsProfiles[profile]))]["action_families"],
                std::string(family.name));
    }
  }

  for (std::size_t index = 0; index < kWonderLocators.size(); ++index) {
    const DecisionLocator locator = kWonderLocators[index];
    const std::int16_t wonder_id = static_cast<std::int16_t>(index + 1);
    const std::unique_ptr<duel::DuelState> state =
        ReplayDecision(*game, locator);
    const std::vector<open_spiel::Action> legal = state->LegalActions();
    Check(
        std::any_of(legal.begin(), legal.end(), [&](open_spiel::Action action) {
          const generated::CanonicalAction *canonical =
              generated::DecodeAction(action);
          return canonical != nullptr &&
                 canonical->kind == generated::ActionKind::kConstructWonder &&
                 canonical->arguments[1] == wonder_id;
        }));
    const std::string wonder = "W" + std::string(wonder_id < 10 ? "0" : "") +
                               std::to_string(wonder_id);
    for (std::size_t profile = 0; profile < kIsmctsProfiles.size(); ++profile) {
      static_cast<void>(result(locator, profile));
      Increment(profiles[std::string(
                    IsmctsProfileLabel(kIsmctsProfiles[profile]))]["wonders"],
                wonder);
    }
  }

  for (const auto &[resource, locator] : kReachablePaymentLocators) {
    const std::unique_ptr<duel::DuelState> state =
        ReplayDecision(*game, locator);
    const open_spiel::Action payment = duel::PaymentAction(resource);
    const std::vector<open_spiel::Action> legal = state->LegalActions();
    Check(std::binary_search(legal.begin(), legal.end(), payment));
    for (std::size_t profile = 0; profile < kIsmctsProfiles.size(); ++profile) {
      static_cast<void>(result(locator, profile));
      Increment(profiles[std::string(
                    IsmctsProfileLabel(kIsmctsProfiles[profile]))]["payments"],
                std::to_string(static_cast<int>(resource)));
    }
  }

  for (duel::IsmctsProfile profile : kIsmctsProfiles) {
    nlohmann::json &profile_summary =
        profiles[std::string(IsmctsProfileLabel(profile))];
    Check(profile_summary.at("action_families").size() ==
          generated::kActionFamilyCount);
    Check(profile_summary.at("wonders").size() == generated::kWonders.size());
    Check(profile_summary.at("payments").size() ==
          kReachablePaymentLocators.size());
    CheckPositiveCounts(profile_summary.at("action_families"));
    CheckPositiveCounts(profile_summary.at("wonders"));
    CheckPositiveCounts(profile_summary.at("payments"));
    CheckPositiveCounts(profile_summary.at("seats"));
    CheckPositiveCounts(profile_summary.at("executed_counterfactual_pairs"));
    CheckPositiveCounts(profile_summary.at("viewers"));
  }
}

nlohmann::json
AuditSearchClosure(const std::shared_ptr<const open_spiel::Game> &game,
                   const std::filesystem::path &corpus) {
  nlohmann::json observation = AuditObservationCorpus(game, corpus);
  Check(observation.at("contract") == "observation-closed-v1");
  Check(observation.at("rules_visibility") == "rules-visible-v1");
  const std::size_t structurally_closed_pairs =
      observation.at("counterfactual_pairs").get<std::size_t>();
  Check(structurally_closed_pairs > 0);
  nlohmann::json profiles = nlohmann::json::object();
  for (duel::IsmctsProfile profile : kIsmctsProfiles) {
    const std::string key(IsmctsProfileLabel(profile));
    profiles[key] = {
        {"action_families", nlohmann::json::object()},
        {"executed_counterfactual_pairs", nlohmann::json::object()},
        {"payments", nlohmann::json::object()},
        {"policy_contract_sha256", duel::IsmctsPolicyContractSha256(profile)},
        {"policy_id", duel::IsmctsPolicyId(profile)},
        {"prepared_input_contract",
         "information-key+legal-actions+belief-signature-v1"},
        {"seats", {{"0", 0}, {"1", 0}}},
        {"structurally_closed_pairs", structurally_closed_pairs},
        {"unique_decisions", 0},
        {"viewers", {{"0", 0}, {"1", 0}}},
        {"wonders", nlohmann::json::object()},
    };
  }
  const std::vector<testing::DuelSubgameFixture> fixtures{
      testing::BuildAgeThreeHiddenBuildingFixture(game),
      testing::BuildPrivateConspiracyFixture(game),
      testing::BuildPantheonPrivateSelectionFixture(game),
      testing::BuildAgoraSenateEndgameFixture(game),
  };
  std::size_t public_distinctions = 0;
  CheckSearchCounterfactuals(game, fixtures, profiles, public_distinctions);
  CheckSearchSweep(game, profiles);
  return {
      {"contract", "ismcts-search-closure-v1"},
      {"counterexample", nullptr},
      {"observation", std::move(observation)},
      {"profiles", std::move(profiles)},
      {"public_distinctions", public_distinctions},
  };
}

nlohmann::json RootActionDetail(const nlohmann::json &detail,
                                open_spiel::Action action) {
  for (const nlohmann::json &candidate : detail.at("root_actions")) {
    if (candidate.at("action") == action) return candidate;
  }
  Check(false);
  return {};
}

void CheckIsmctsDeterminism(
    const std::shared_ptr<const open_spiel::Game> &game) {
  const std::unique_ptr<duel::DuelState> state =
      ReplayDecision(*game, {100000, 79});
  duel::IsmctsBot bot(duel::IsmctsProfile::kL1);
  const auto first = bot.StepVerbose(*state);
  const auto second = bot.StepVerbose(*state);
  Check(first == second);
  Check(bot.Step(*state) == first.first);
  const std::vector<open_spiel::Action> legal = state->LegalActions();
  Check(std::binary_search(legal.begin(), legal.end(), first.first));
  const nlohmann::json detail = nlohmann::json::parse(first.second);
  Check(detail.at("action") == first.first);
  Check(detail.at("profile") == "L1");
  Check(detail.at("policy_contract_sha256") ==
        duel::IsmctsPolicyContractSha256(duel::IsmctsProfile::kL1));
  Check(detail.at("policy_id") ==
        duel::IsmctsPolicyId(duel::IsmctsProfile::kL1));
  Check(detail.at("uct_exploration") == 1.0 / 8.0);
}

void CheckIsmctsOneStepAnchor(
    const std::shared_ptr<const open_spiel::Game> &game) {
  duel::IsmctsBot bot(duel::IsmctsProfile::kL0);
  duel::OneStepBot one_step;
  for (const DecisionLocator locator :
       {DecisionLocator{100000, 0}, DecisionLocator{100000, 79}}) {
    const std::unique_ptr<duel::DuelState> state =
        ReplayDecision(*game, locator);
    const auto result = bot.StepVerbose(*state);
    const nlohmann::json detail = nlohmann::json::parse(result.second);
    Check(result.first == one_step.Step(*state));
    Check(detail.at("root_guidance_action") == result.first);
    Check(detail.at("root_retained_actions") ==
          nlohmann::json::array({result.first}));
    Check(detail.at("simulations") == 0);
    Check(detail.at("root_guidance_worlds") >= 1);
    Check(detail.at("root_guidance_worlds") <= 16);
    if (state->Age() == 0)
      Check(detail.at("root_guidance_worlds") == 1);
  }
}

void CheckIsmctsChoiceDepth(
    const std::shared_ptr<const open_spiel::Game> &game) {
  duel::IsmctsBot bot(duel::IsmctsProfile::kL1);
  const std::unique_ptr<duel::DuelState> small =
      ReplayDecision(*game, {100000, 0});
  const auto result = bot.StepVerbose(*small);
  const nlohmann::json detail = nlohmann::json::parse(result.second);
  Check(detail.at("binary_greedy_head_nodes").get<std::uint64_t>() > 0);
  Check(detail.at("ternary_greedy_head_nodes").get<std::uint64_t>() > 0);
  Check(detail.at("greedy_head_nodes") >
        2 * detail.at("root_retained_actions").size());
  Check(detail.at("greedy_head_nodes") >=
        detail.at("binary_greedy_head_nodes").get<std::uint64_t>() +
            detail.at("ternary_greedy_head_nodes").get<std::uint64_t>());
  Check(detail.at("greedy_head_nodes") ==
        detail.at("expanded_nodes").get<std::uint64_t>() - 1);
  Check(detail.at("simulations") == 256);
  std::uint64_t search_visits = 0;
  std::uint64_t minimum_visits = 256;
  std::uint64_t maximum_visits = 0;
  std::size_t retained = 0;
  for (const nlohmann::json &action : detail.at("root_actions")) {
    const std::uint64_t visits =
        action.at("search_visits").get<std::uint64_t>();
    search_visits += visits;
    if (action.at("retained").get<bool>()) {
      ++retained;
      minimum_visits = std::min(minimum_visits, visits);
      maximum_visits = std::max(maximum_visits, visits);
    } else {
      Check(visits == 0);
    }
  }
  Check(search_visits == 256);
  Check(retained == 2);
  Check(minimum_visits == 128);
  Check(maximum_visits == 128);
  Check(detail.at("root_sample_rounds") == 128);
  Check(detail.at("root_retained_actions").size() == retained);

  const std::unique_ptr<duel::DuelState> single =
      ReplayDecision(*game, {100000, 70});
  const std::vector<open_spiel::Action> single_legal =
      single->LegalActions();
  Check(single_legal.size() == 1);
  const auto single_result = bot.StepVerbose(*single);
  const nlohmann::json single_detail =
      nlohmann::json::parse(single_result.second);
  Check(single_result.first == single_legal.front());
  Check(single_detail.at("simulations") == 0);
  Check(single_detail.at("expanded_nodes") == 0);
  Check(single_detail.at("maximum_choice_depth") == 0);
  Check(single_detail.at("maximum_transition_count") == 0);
  Check(single_detail.at("root_retained_actions").size() == 1);

  duel::GlobalTracks tracks;
  tracks.age = 2;
  tracks.game_start_player = 0;
  tracks.age_start_player = 0;
  testing::DuelFixtureBuilder composite_builder(game);
  composite_builder
      .SetCurrent(
          {duel::NodeKind::kChooseDivinityDeck, 0,
           duel::MaterialNodeSource(*duel::ToMaterialIndex(
               {duel::MaterialKind::kWonder, 16}))})
      .SetPendingTurn({0, false})
      .SetTracks(tracks)
      .SetTerminal(
          {duel::TerminalReason::kNone, open_spiel::kInvalidPlayer})
      .SetCoins(0, 100)
      .SetCoins(1, 100)
      .SetPlacement({duel::MaterialKind::kWonder, 16},
                    Owned(1, 0, true))
      .SetPlacement(
          {duel::MaterialKind::kDivinity, 1},
          {duel::Zone::kDeck, 11, -1, duel::kKnownToNone, 0})
      .SetPlacement(
          {duel::MaterialKind::kDivinity, 4},
          {duel::Zone::kDeck, 21, -1, duel::kKnownToNone, 0})
      .SetPlacement({duel::MaterialKind::kBuilding, 1}, Draft(2, 5, 5))
      .SetPlacement({duel::MaterialKind::kBuilding, 3}, Draft(2, 5, 7));
  for (std::int16_t id = 1; id <= 15; ++id) {
    composite_builder.SetPlacement(
        {duel::MaterialKind::kProgress, id},
        {duel::Zone::kDeck, 0, -1, duel::kKnownToNone, 0});
  }
  for (std::int16_t id : {1, 2}) {
    composite_builder.SetPlacement(
        {duel::MaterialKind::kProgress, id},
        {duel::Zone::kBox, 0, -1, duel::kKnownToNone, 0});
  }
  const std::unique_ptr<duel::DuelState> composite =
      composite_builder.Build();
  Check(composite->LegalActions().size() == 2);
  Check(testing::IsmctsCompositeCountersForTesting(*composite) ==
        std::array<std::uint64_t, 6>{2, 1, 4, 2, 4, 1});
}

void CheckIsmctsObservationClosedGreedyExpansion(
    const std::shared_ptr<const open_spiel::Game> &game) {
  const std::unique_ptr<duel::DuelState> state =
      ReplayDecision(*game, {100000, 0});
  std::unique_ptr<duel::DuelState> child = TakeDuel(state->Child(13));
  const std::vector<open_spiel::Action> legal = child->LegalActions();
  Check(legal == std::vector<open_spiel::Action>{
                     3817, 3818, 3819, 3820, 3821, 3822, 3833});
  duel::GreedyBot greedy;
  const open_spiel::Action greedy_head = greedy.Step(*child);
  Check(greedy_head == 3819);
  Check(greedy_head != legal.front());
  duel::IsmctsBot bot(duel::IsmctsProfile::kL1);
  const auto result = bot.StepVerbose(*state);
  Check(result.first == 13);
  const nlohmann::json detail = nlohmann::json::parse(result.second);
  Check(detail.at("policy_contract_sha256") ==
        duel::IsmctsPolicyContractSha256(duel::IsmctsProfile::kL1));
  const double first =
      RootActionDetail(detail, 0).at("search_mean_value").get<double>();
  const double selected =
      RootActionDetail(detail, 13).at("search_mean_value").get<double>();
  Check(std::isfinite(first));
  Check(std::isfinite(selected));
  Check(selected > first +
                       duel::GetIsmctsConfig(duel::IsmctsProfile::kL1)
                           .root_override_margin +
                       1e-12);
}

void CheckIsmctsChanceCoverage(
    const std::shared_ptr<const open_spiel::Game> &game) {
  const std::unique_ptr<duel::DuelState> state =
      ReplayDecision(*game, {100000, 43});
  duel::IsmctsBot bot(duel::IsmctsProfile::kL3);
  const nlohmann::json detail =
      nlohmann::json::parse(bot.StepVerbose(*state).second);
  Check(detail.at("chance_samples").get<std::uint64_t>() > 0);
  Check(detail.at("distinct_chance_outcomes").get<std::uint64_t>() > 0);
  Check(detail.at("maximum_chance_ordinal").get<std::uint64_t>() > 0);
  Check(detail.at("maximum_choice_depth").get<std::uint64_t>() > 0);
  Check(detail.at("maximum_choice_depth").get<std::uint64_t>() <= 8);
  Check(detail.at("maximum_transition_count").get<std::uint64_t>() > 0);
  Check(detail.at("root_retained_actions").size() == 2);
  Check(detail.at("root_sample_rounds") == 128);
  Check(detail.at("simulations") == 256);
}

void CheckIsmctsPairedRootComparison() {
  const auto l1 = testing::IsmctsRootScheduleForTesting(2, 128);
  Check(l1.size() == 256);
  for (std::size_t index = 0; index < l1.size(); ++index) {
    Check(l1[index] ==
          std::pair<std::size_t, std::uint64_t>{index % 2, index / 2});
  }
  const auto l2 = testing::IsmctsRootScheduleForTesting(2, 128);
  const auto l3 = testing::IsmctsRootScheduleForTesting(2, 128);
  Check(l1 == l2);
  Check(l2 == l3);
  Check(testing::SelectIsmctsRootIndexForTesting({0.1, 0.09}, 0) == 0);
  Check(testing::SelectIsmctsRootIndexForTesting(
            {0.1, 0.1 + 1.0 / 256.0}, 1.0 / 256.0) ==
        0);
  Check(testing::SelectIsmctsRootIndexForTesting(
            {0.1, 0.1 + 1.0 / 256.0 + 2e-12}, 1.0 / 256.0) == 1);
  Check(testing::SelectIsmctsRootIndexForTesting(
            {0.1, 0.1 + 1.0 / 128.0}, 1.0 / 128.0) == 0);
  Check(testing::SelectIsmctsRootIndexForTesting(
            {0.1, 0.1 + 1.0 / 64.0 + 2e-12}, 1.0 / 64.0) == 1);
  Check(testing::SelectIsmctsRootIndexForTesting({0.1, 0.2, 0.2}, 1.0 / 64.0) ==
        1);
}

void CheckImmediateWin(duel::DuelState &state,
                       duel::TerminalReason reason) {
  duel::IsmctsBot bot(duel::IsmctsProfile::kL0);
  const auto result = bot.StepVerbose(state);
  const nlohmann::json detail = nlohmann::json::parse(result.second);
  Check(RootActionDetail(detail, result.first).at("proof") ==
        "proven_immediate_win");
  const std::unique_ptr<open_spiel::State> child = state.Child(result.first);
  const auto *duel_child = dynamic_cast<const duel::DuelState *>(child.get());
  Check(duel_child != nullptr);
  Check(duel_child->Terminal() ==
        duel::TerminalResult{reason, state.CurrentPlayer()});
}

void CheckBlockingAction(duel::DuelState &state,
                         std::int16_t material_id) {
  duel::IsmctsBot bot(duel::IsmctsProfile::kL0);
  const auto result = bot.StepVerbose(state);
  const nlohmann::json detail = nlohmann::json::parse(result.second);
  const generated::CanonicalAction *selected =
      generated::DecodeAction(result.first);
  Check(selected != nullptr);
  Check(selected->arguments[0] == material_id);
  Check(RootActionDetail(detail, result.first).at("proof") !=
        "proven_immediate_loss");
  Check(std::any_of(
      detail.at("root_actions").begin(), detail.at("root_actions").end(),
      [](const nlohmann::json &candidate) {
        return candidate.at("proof") == "proven_immediate_loss";
      }));
}

void CheckIsmctsTacticalProofs(
    const std::shared_ptr<const open_spiel::Game> &game) {
  duel::IsmctsBot bot(duel::IsmctsProfile::kL0);
  for (open_spiel::Player actor = 0; actor < 2; ++actor) {
    const open_spiel::Player opponent = 1 - actor;
    auto military_builder =
        TurnBuilder(game, actor, 1, actor == 0 ? 8 : -8);
    military_builder
        .SetPlacement({duel::MaterialKind::kBuilding, 12}, Draft(1, 5, 1))
        .SetPlacement({duel::MaterialKind::kBuilding, 1}, Draft(1, 5, 3))
        .SetPlacement({duel::MaterialKind::kBuilding, 24}, Draft(2, 5, 5))
        .SetPlacement({duel::MaterialKind::kBuilding, 25}, Draft(2, 5, 7));
    std::unique_ptr<duel::DuelState> military = military_builder.Build();
    CheckImmediateWin(*military, duel::TerminalReason::kMilitary);

    auto science_builder = TurnBuilder(game, actor, 3);
    int position = 1;
    for (int id : {13, 14, 15, 16, 52}) {
      science_builder.SetPlacement(
          {duel::MaterialKind::kBuilding, static_cast<std::int16_t>(id)},
          Owned(position++, actor, true));
    }
    science_builder.SetPlacement({duel::MaterialKind::kBuilding, 53},
                                 Draft(3, 7, 6));
    std::unique_ptr<duel::DuelState> science = science_builder.Build();
    CheckImmediateWin(*science, duel::TerminalReason::kScientific);

    auto political_builder = TurnBuilder(game, actor, 1);
    political_builder
        .SetPlacement({duel::MaterialKind::kBuilding, 1}, Draft(1, 5, 1))
        .SetSenate(actor, {1, 1, 1, 1, 1, 1}, 6)
        .SetSenate(opponent, {0, 0, 0, 0, 0, 0}, 12);
    std::unique_ptr<duel::DuelState> political = political_builder.Build();
    CheckImmediateWin(*political, duel::TerminalReason::kPolitical);

    auto civilian_builder = TurnBuilder(game, actor, 3);
    civilian_builder
        .SetCoins(0, 0)
        .SetCoins(1, 0)
        .SetPlacement({duel::MaterialKind::kBuilding, 47}, Draft(3, 7, 6))
        .SetPlacement({duel::MaterialKind::kWonder, 2},
                      Owned(1, actor, true));
    std::unique_ptr<duel::DuelState> civilian = civilian_builder.Build();
    CheckImmediateWin(*civilian, duel::TerminalReason::kCivilian);

    auto military_block_builder =
        TurnBuilder(game, actor, 1, actor == 0 ? -8 : 8);
    military_block_builder
        .SetPlacement({duel::MaterialKind::kBuilding, 12}, Draft(1, 5, 1))
        .SetPlacement({duel::MaterialKind::kBuilding, 1}, Draft(1, 5, 3))
        .SetPlacement({duel::MaterialKind::kBuilding, 24}, Draft(2, 5, 5))
        .SetPlacement({duel::MaterialKind::kBuilding, 25}, Draft(2, 5, 7));
    std::unique_ptr<duel::DuelState> military_block =
        military_block_builder.Build();
    CheckBlockingAction(*military_block, 12);

    auto science_block_builder = TurnBuilder(game, actor, 3);
    position = 1;
    for (int id : {13, 14, 15, 16, 52}) {
      science_block_builder.SetPlacement(
          {duel::MaterialKind::kBuilding, static_cast<std::int16_t>(id)},
          Owned(position++, opponent, true));
    }
    science_block_builder
        .SetPlacement({duel::MaterialKind::kBuilding, 53}, Draft(3, 7, 6))
        .SetPlacement({duel::MaterialKind::kBuilding, 1}, Draft(3, 7, 8))
        .SetPlacement({duel::MaterialKind::kWonder, 1},
                      Owned(1, actor, true));
    std::unique_ptr<duel::DuelState> science_block =
        science_block_builder.Build();
    CheckBlockingAction(*science_block, 53);

    auto political_block_builder = TurnBuilder(game, actor, 2);
    political_block_builder
        .SetPlacement({duel::MaterialKind::kBuilding, 79}, Draft(2, 5, 5))
        .SetPlacement({duel::MaterialKind::kBuilding, 1}, Draft(2, 5, 7))
        .SetPlacement({duel::MaterialKind::kBuilding, 47}, Draft(3, 7, 6))
        .SetPlacement({duel::MaterialKind::kBuilding, 48}, Draft(3, 7, 8))
        .SetSenate(actor, {0, 0, 0, 0, 0, 0}, 12)
        .SetSenate(opponent, {1, 1, 1, 1, 1, 0}, 7);
    std::unique_ptr<duel::DuelState> political_block =
        political_block_builder.Build();
    CheckBlockingAction(*political_block, 79);

    auto nested_science_builder = TurnBuilder(game, actor, 2);
    position = 1;
    for (int id : {13, 14, 15, 16, 52}) {
      nested_science_builder.SetPlacement(
          {duel::MaterialKind::kBuilding, static_cast<std::int16_t>(id)},
          Owned(position++, actor, true));
    }
    nested_science_builder
        .SetPlacement({duel::MaterialKind::kBuilding, 37}, Draft(2, 5, 5))
        .SetPlacement({duel::MaterialKind::kBuilding, 24}, Draft(2, 5, 7))
        .SetPlacement({duel::MaterialKind::kBuilding, 26}, Draft(2, 4, 6))
        .SetPlacement(
            {duel::MaterialKind::kProgress, 1},
            {duel::Zone::kBoard, 1, -1, duel::kKnownToBoth,
             static_cast<duel::MaterialFlags>(duel::MaterialFlag::kFaceUp)})
        .SetPlacement(
            {duel::MaterialKind::kProgress, 4},
            {duel::Zone::kBoard, 2, -1, duel::kKnownToBoth,
             static_cast<duel::MaterialFlags>(duel::MaterialFlag::kFaceUp)});
    std::unique_ptr<duel::DuelState> nested_science =
        nested_science_builder.Build();
    const auto nested_result = bot.StepVerbose(*nested_science);
    Check(nested_result.first ==
          Action(generated::ActionKind::kConstructBuilding, {37}));
    const nlohmann::json nested_detail =
        nlohmann::json::parse(nested_result.second);
    Check(RootActionDetail(nested_detail, nested_result.first).at("proof") ==
          "proven_immediate_win");
    std::unique_ptr<duel::DuelState> nested_child =
        TakeDuel(nested_science->Child(nested_result.first));
    const open_spiel::Action law =
        Action(generated::ActionKind::kChooseProgressToken, {4});
    const std::vector<open_spiel::Action> nested_legal =
        nested_child->LegalActions();
    Check(std::binary_search(nested_legal.begin(), nested_legal.end(), law));
    nested_child->ApplyAction(law);
    Check(nested_child->Terminal() ==
          duel::TerminalResult{duel::TerminalReason::kScientific, actor});
  }
  const std::unique_ptr<duel::DuelState> guaranteed =
      HiddenExtraTurnScienceThreat(game, false);
  const duel::DuelBeliefSampler sampler;
  Check(sampler.Sample(*guaranteed, 0).size() == 1);
  const nlohmann::json guaranteed_detail =
      nlohmann::json::parse(bot.StepVerbose(*guaranteed).second);
  for (const nlohmann::json &action : guaranteed_detail.at("root_actions")) {
    Check(action.at("proof") == "proven_immediate_loss");
  }
  const std::unique_ptr<duel::DuelState> partial =
      HiddenExtraTurnScienceThreat(game, true);
  Check(sampler.Sample(*partial, 0).size() == 2);
  const nlohmann::json partial_detail =
      nlohmann::json::parse(bot.StepVerbose(*partial).second);
  for (const nlohmann::json &action : partial_detail.at("root_actions")) {
    Check(action.at("proof") == "unresolved");
  }
}

std::unique_ptr<duel::DuelState> PrivateDivinityHandoffWorld(
    const std::shared_ptr<const open_spiel::Game> &game,
    std::int16_t divinity_id, bool threat_on_left) {
  duel::GlobalTracks tracks;
  tracks.age = 2;
  tracks.game_start_player = 0;
  tracks.age_start_player = 0;
  tracks.conflict_position = -8;
  testing::DuelFixtureBuilder builder(game);
  builder
      .SetCurrent(
          {duel::NodeKind::kChooseAndPlaceDivinity, 0,
           duel::MaterialNodeSource(*duel::ToMaterialIndex(
               {duel::MaterialKind::kMythology, 1}))})
      .SetPendingTurn({0, false})
      .SetTracks(tracks)
      .SetTerminal(
          {duel::TerminalReason::kNone, open_spiel::kInvalidPlayer})
      .SetCoins(0, 100)
      .SetCoins(1, 100)
      .SetPlacement(
          {duel::MaterialKind::kDivinity, divinity_id},
          {duel::Zone::kSelection, 1701, -1, duel::KnownToPlayer(0), 0})
      .SetPlacement(
          {duel::MaterialKind::kMythology, 1}, Owned(1, 0, false))
      .SetPlacement({duel::MaterialKind::kWonder, 10},
                    Owned(1, 1, false))
      .SetPlacement({duel::MaterialKind::kBuilding, 1}, Draft(2, 5, 5))
      .SetPlacement({duel::MaterialKind::kBuilding, 3}, Draft(2, 5, 7))
      .SetPlacement(
          {duel::MaterialKind::kBuilding, 12},
          {duel::Zone::kDraftPool,
           static_cast<std::int16_t>(threat_on_left ? 2404 : 2408), -1,
           duel::kKnownToNone, 0})
      .SetPlacement(
          {duel::MaterialKind::kBuilding, 24},
          {duel::Zone::kDraftPool,
           static_cast<std::int16_t>(threat_on_left ? 2408 : 2404), -1,
           duel::kKnownToNone, 0});
  return builder.Build();
}

void CheckIsmctsSharedFirstChild(
    const std::shared_ptr<const open_spiel::Game> &game) {
  duel::GlobalTracks tracks;
  tracks.age = 2;
  tracks.game_start_player = 0;
  tracks.age_start_player = 0;
  testing::DuelFixtureBuilder builder(game);
  builder
      .SetCurrent(
          {duel::NodeKind::kChooseAndPlaceDivinity, 0,
           duel::MaterialNodeSource(*duel::ToMaterialIndex(
               {duel::MaterialKind::kMythology, 1}))})
      .SetPendingTurn({0, false})
      .SetTracks(tracks)
      .SetTerminal(
          {duel::TerminalReason::kNone, open_spiel::kInvalidPlayer})
      .SetCoins(0, 100)
      .SetCoins(1, 100)
      .SetPlacement(
          {duel::MaterialKind::kDivinity, 1},
          {duel::Zone::kSelection, 1701, -1, duel::KnownToPlayer(0), 0})
      .SetPlacement(
          {duel::MaterialKind::kDivinity, 2},
          {duel::Zone::kSelection, 1702, -1, duel::KnownToPlayer(0), 0})
      .SetPlacement(
          {duel::MaterialKind::kMythology, 1}, Owned(1, 0, false))
      .SetPlacement({duel::MaterialKind::kBuilding, 1}, Draft(2, 5, 5))
      .SetPlacement({duel::MaterialKind::kBuilding, 3}, Draft(2, 5, 7))
      .SetPlacement(
          {duel::MaterialKind::kBuilding, 47},
          {duel::Zone::kDraftPool, 3706, -1, duel::kKnownToNone, 0});
  for (std::int16_t space = 1; space <= 5; ++space) {
    builder.SetPlacement(
        {duel::MaterialKind::kDivinity,
         static_cast<std::int16_t>(space + 2)},
        {duel::Zone::kPantheon, space, -1, duel::kKnownToBoth,
         static_cast<duel::MaterialFlags>(duel::MaterialFlag::kFaceUp)});
  }
  const std::unique_ptr<duel::DuelState> state = builder.Build();
  const std::vector<open_spiel::Action> legal = state->LegalActions();
  Check(legal.size() == 2);
  const std::unique_ptr<duel::DuelState> first =
      TakeDuel(state->Child(legal[0]));
  const std::unique_ptr<duel::DuelState> second =
      TakeDuel(state->Child(legal[1]));
  Check(first->CurrentPlayer() == 1);
  Check(second->CurrentPlayer() == 1);
  Check(first->InformationStateString(1) ==
        second->InformationStateString(1));
  Check(first->LegalActions() == second->LegalActions());
  duel::IsmctsBot bot(duel::IsmctsProfile::kL1);
  const auto result = bot.StepVerbose(*state);
  Check(bot.StepVerbose(*state) == result);
  const nlohmann::json detail = nlohmann::json::parse(result.second);
  Check(detail.at("root_retained_actions") == legal);
  Check(detail.at("greedy_head_nodes") > 3);
  Check(detail.at("greedy_head_nodes") ==
        detail.at("expanded_nodes").get<std::uint64_t>() - 1);
}

void CheckIsmctsProofInformationSetConvergence(
    const std::shared_ptr<const open_spiel::Game> &game) {
  const std::unique_ptr<duel::DuelState> left =
      PrivateDivinityHandoffWorld(game, 1, true);
  const std::unique_ptr<duel::DuelState> right =
      PrivateDivinityHandoffWorld(game, 2, false);
  Check(left->InformationStateString(0) !=
        right->InformationStateString(0));
  std::unique_ptr<duel::DuelState> left_child = TakeDuel(left->Child(
      Action(generated::ActionKind::kChooseAndPlaceDivinity, {1, 3})));
  std::unique_ptr<duel::DuelState> right_child = TakeDuel(right->Child(
      Action(generated::ActionKind::kChooseAndPlaceDivinity, {2, 3})));
  Check(left_child->CurrentPlayer() == 1);
  Check(right_child->CurrentPlayer() == 1);
  Check(left_child->InformationStateString(1) ==
        right_child->InformationStateString(1));
  Check(left_child->LegalActions() == right_child->LegalActions());
  const auto proof = testing::ProveIsmctsFrontierForTesting(
      {left.get(), right.get()}, 0, false, 4096);
  Check(proof.first != "proven");
  const auto mixed_proof = testing::ProveIsmctsFrontierForTesting(
      {left.get(), right_child.get()}, 0, false, 4096);
  Check(mixed_proof.first != "proven");
}

double FixedGreedyReturn(const duel::DuelState &state,
                         open_spiel::Action root_action) {
  const open_spiel::Player player = state.CurrentPlayer();
  std::unique_ptr<open_spiel::State> child = state.Child(root_action);
  duel::GreedyBot greedy;
  for (int transition = 0; transition < duel::kMaxGameLength;
       ++transition) {
    if (child->IsTerminal()) return child->Returns()[player];
    open_spiel::Action action;
    if (child->IsChanceNode()) {
      open_spiel::ActionsAndProbs outcomes = child->ChanceOutcomes();
      std::sort(outcomes.begin(), outcomes.end());
      action = outcomes.front().first;
    } else {
      action = greedy.Step(*child);
    }
    child->ApplyAction(action);
  }
  throw std::runtime_error("fixed Greedy continuation exceeded game limit");
}

void CheckIsmctsTrap(
    const std::shared_ptr<const open_spiel::Game> &game) {
  // With mixed draft slots the two continuations at (100000, 55) both
  // lose. Here building instead of triggering the conspiracy still wins.
  const std::unique_ptr<duel::DuelState> state =
      ReplayDecision(*game, {100002, 35});
  duel::OneStepBot one_step;
  const open_spiel::Action one_step_action = one_step.Step(*state);
  Check(one_step_action ==
        Action(generated::ActionKind::kTriggerConspiracy, {13}));
  const std::array<std::pair<duel::IsmctsProfile, std::uint64_t>, 3> profiles{{
      {duel::IsmctsProfile::kL1, 128},
      {duel::IsmctsProfile::kL2, 128},
      {duel::IsmctsProfile::kL3, 128},
  }};
  std::array<std::vector<double>, 3> search_means;
  for (std::size_t profile_index = 0; profile_index < profiles.size();
       ++profile_index) {
    const auto [profile, visits] = profiles[profile_index];
    duel::IsmctsBot bot(profile);
    const auto result = bot.StepVerbose(*state);
    const open_spiel::Action ismcts_action = result.first;
    Check(ismcts_action ==
          Action(generated::ActionKind::kConstructBuilding, {12}));
    const nlohmann::json detail = nlohmann::json::parse(result.second);
    Check(detail.at("root_guidance_action") == one_step_action);
    Check(detail.at("root_retained_actions").size() == 2);
    for (const nlohmann::json &action : detail.at("root_actions")) {
      if (action.at("retained").get<bool>()) {
        Check(action.at("search_visits") == visits);
        search_means[profile_index].push_back(
            action.at("search_mean_value").get<double>());
      }
    }
    Check(RootActionDetail(detail, ismcts_action)
              .at("search_mean_value")
              .get<double>() > RootActionDetail(detail, one_step_action)
                                       .at("search_mean_value")
                                       .get<double>() +
                                   duel::GetIsmctsConfig(profile)
                                       .root_override_margin +
                                   1e-12);
    Check(FixedGreedyReturn(*state, ismcts_action) == 1);
    Check(FixedGreedyReturn(*state, one_step_action) == -1);
  }
  Check(search_means[0] != search_means[1]);
  Check(search_means[1] != search_means[2]);
}

void CheckIsmctsFailures(
    const std::shared_ptr<const open_spiel::Game> &game) {
  duel::IsmctsBot bot(duel::IsmctsProfile::kL0);
  CheckThrowsMessage(
      [&] { duel::IsmctsBot invalid(static_cast<duel::IsmctsProfile>(4)); },
      "unknown ISMCTS profile");
  const std::unique_ptr<duel::DuelState> terminal =
      testing::DuelFixtureBuilder(game)
          .SetTerminal({duel::TerminalReason::kCivilian, 0})
          .Build();
  CheckThrowsMessage([&] { bot.Step(*terminal); },
                     "IsmctsBot requires a duel player decision node");
  const duel::MaterialIndex progress_one =
      *duel::ToMaterialIndex({duel::MaterialKind::kProgress, 1});
  const duel::MaterialIndex progress_two =
      *duel::ToMaterialIndex({duel::MaterialKind::kProgress, 2});
  const std::unique_ptr<duel::DuelState> chance =
      testing::DuelFixtureBuilder::NewIsolatedShuffle(
          game, duel::ChanceScope::kGreatLibraryBox,
          {progress_one, progress_two});
  CheckThrowsMessage([&] { bot.Step(*chance); },
                     "IsmctsBot requires a duel player decision node");
  std::unique_ptr<duel::DuelState> empty =
      TurnBuilder(game, 0, 1)
          .SetPlacement({duel::MaterialKind::kBuilding, 1},
                        Draft(1, 5, 1))
          .Build();
  duel::DuelStateData &empty_data =
      const_cast<duel::DuelStateData &>(
          testing::DuelFixtureBuilder::Data(*empty));
  empty_data.current = {duel::NodeKind::kChooseProgressToken, 0};
  Check(empty->LegalActions().empty());
  CheckThrowsMessage([&] { bot.Step(*empty); }, "IsmctsBot decision failed");
  CheckThrowsMessage(testing::RejectIsmctsNonFiniteLeafForTesting,
                     "ISMCTS leaf value is non-finite");
  CheckThrowsMessage(testing::RejectIsmctsLegalMismatchForTesting,
                     "ISMCTS information key changed legal actions");
  const std::unique_ptr<duel::DuelState> branching =
      ReplayDecision(*game, {100000, 0});
  CheckThrowsMessage(
      [&] { testing::ExhaustIsmctsTransitionGuardForTesting(*branching); },
      "ISMCTS transition guard exhausted");
}

} // namespace

// The methodology evaluator is a difference of per-player values, so both
// viewpoints must be exact negations on every node of four seeded games
// (Ages 0-III and terminal states are required) and on the Age III fixtures.
void CheckStrategistEvaluator(
    const std::shared_ptr<const open_spiel::Game>& game) {
  const duel::StrategistEvaluator evaluator;
  int evaluated = 0;
  int terminals = 0;
  std::set<int> ages;
  for (std::uint64_t root : {7001ULL, 7002ULL, 7003ULL, 7004ULL}) {
    std::uint64_t chance_seed = root;
    std::uint64_t action_seed = root + 1000000;
    std::unique_ptr<open_spiel::State> state = game->NewInitialState();
    while (true) {
      const auto& duel_state =
          dynamic_cast<const duel::DuelState&>(*state);
      if (!state->IsChanceNode()) {
        const duel::EvaluationBreakdown first =
            evaluator.EvaluateState(duel_state, 0);
        const duel::EvaluationBreakdown second =
            evaluator.EvaluateState(duel_state, 1);
        CheckFinite(first);
        CheckOpposite(first, second);
        ++evaluated;
        ages.insert(duel_state.Age());
      }
      if (state->IsTerminal()) {
        ++terminals;
        break;
      }
      open_spiel::Action action;
      if (state->IsChanceNode()) {
        const open_spiel::ActionsAndProbs outcomes =
            state->ChanceOutcomes();
        action = outcomes[Next(chance_seed) % outcomes.size()].first;
      } else {
        const std::vector<open_spiel::Action> legal =
            state->LegalActions();
        action = legal[Next(action_seed) % legal.size()];
      }
      state->ApplyAction(action);
    }
  }
  Check(terminals == 4);
  Check(evaluated > 100);
  Check(ages.contains(0) && ages.contains(1) && ages.contains(2) &&
        ages.contains(3));
  CheckThrows([&] {
    static_cast<void>(evaluator.EvaluateState(*FirstPlayerTurn(game), 2));
  });

  // Methodology direction checks on small fixtures. Every player turn needs
  // an available card.
  const auto with_card = [](testing::DuelFixtureBuilder builder, int age) {
    const std::array<duel::MaterialPlacement, 3> slot{
        Draft(1, 5, 1), Draft(2, 5, 5), Draft(3, 7, 6)};
    builder.SetPlacement({duel::MaterialKind::kBuilding, 1}, slot[age - 1]);
    return builder.Build();
  };
  auto senate_builder = TurnBuilder(game, 0, 2);
  senate_builder.SetSenate(0, {2, 0, 1, 0, 0, 0}, 9)
      .SetSenate(1, {0, 0, 0, 0, 0, 0}, 12);
  const std::unique_ptr<duel::DuelState> senate =
      with_card(senate_builder, 2);
  Check(evaluator.EvaluateState(*senate, 0).politics > 0);
  // Age I: trailing militarily wins the right to choose the Age II starter.
  Check(evaluator.EvaluateState(*with_card(TurnBuilder(game, 0, 1, -2), 1), 0)
            .military == 6.0);
  Check(evaluator.EvaluateState(*with_card(TurnBuilder(game, 0, 1, 2), 1), 0)
            .military == -6.0);
  // Level: whoever takes the last card chooses, and play-again flips decide
  // who that is. One card left: the mover takes it.
  Check(evaluator.EvaluateState(*with_card(TurnBuilder(game, 0, 1), 1), 0)
            .military == 4.5);
  const auto race_builder = [&](int cards, std::initializer_list<int> own,
                                std::initializer_list<int> theirs) {
    auto builder = TurnBuilder(game, 0, 1);
    for (int index = 0; index < cards; ++index) {
      builder.SetPlacement(
          {duel::MaterialKind::kBuilding,
           static_cast<std::int16_t>(1 + 2 * index)},
          Draft(1, 5, 1 + 2 * index));
    }
    int position = 1;
    for (int id : own) {
      builder.SetPlacement(
          {duel::MaterialKind::kWonder, static_cast<std::int16_t>(id)},
          Owned(position++, 0));
    }
    position = 5;
    for (int id : theirs) {
      builder.SetPlacement(
          {duel::MaterialKind::kWonder, static_cast<std::int16_t>(id)},
          Owned(position++, 1));
    }
    return builder;
  };
  const auto race_military = [&](const testing::DuelFixtureBuilder& builder) {
    const std::unique_ptr<duel::DuelState> state = builder.Build();
    CheckOpposite(evaluator.EvaluateState(*state, 0),
                  evaluator.EvaluateState(*state, 1));
    return evaluator.EvaluateState(*state, 0).military;
  };
  const auto last_cards = [&](int cards, std::initializer_list<int> own,
                              std::initializer_list<int> theirs) {
    return race_military(race_builder(cards, own, theirs));
  };
  // A prepared conspiracy sits on its foundation building.
  const auto prepare = [](testing::DuelFixtureBuilder& builder, int id,
                          open_spiel::Player owner) {
    builder
        .SetPlacement(
            {duel::MaterialKind::kConspiracy, static_cast<std::int16_t>(id)},
            {duel::Zone::kPlayerArea, 1, static_cast<std::int8_t>(owner),
             duel::KnownToPlayer(owner),
             static_cast<duel::MaterialFlags>(duel::MaterialFlag::kPrepared)})
        .SetPlacement(
            {duel::MaterialKind::kBuilding,
             static_cast<std::int16_t>(owner == 0 ? 91 : 90)},
            {duel::Zone::kConspiracyFoundation, 1,
             static_cast<std::int8_t>(owner), duel::kKnownToBoth,
             static_cast<duel::MaterialFlags>(duel::MaterialFlag::kFaceUp)});
  };
  // Two cards: the opponent takes the last unless the mover plays again.
  Check(last_cards(2, {}, {}) == -4.5);
  Check(last_cards(2, {4}, {8}) == 4.5);
  // Three cards: the opponent's play-again takes the last two.
  Check(last_cards(3, {}, {}) == 4.5);
  Check(last_cards(3, {4}, {8}) == -4.5);
  Check(last_cards(3, {4, 10}, {8}) == 4.5);
  // The full Agora Age I structure: 25 cards, the mover taking the odd ones
  // and so the last; 24 leave the last to the opponent.
  const auto agora_age_one = [&](int cards) {
    auto builder = TurnBuilder(game, 0, 1);
    constexpr std::array<std::array<int, 7>, 5> kColumns{{
        {5, 7, 9}, {4, 6, 8, 10}, {3, 5, 7, 9, 11},
        {2, 4, 6, 8, 10, 12}, {1, 3, 5, 7, 9, 11, 13}}};
    int placed = 0;
    for (int row = 1; row <= 5 && placed < cards; ++row) {
      for (int slot = 0; slot < row + 2 && placed < cards; ++slot) {
        ++placed;
        builder.SetPlacement(
            {duel::MaterialKind::kBuilding,
             static_cast<std::int16_t>(placed)},
            Draft(1, row, kColumns[row - 1][slot]));
      }
    }
    Check(placed == cards);
    return race_military(builder);
  };
  Check(agora_age_one(25) == 4.5);
  Check(agora_age_one(24) == -4.5);
  // Removing conspiracies change the count before a later main action (the
  // fixture's mover can no longer trigger on this turn). Four cards: the
  // opponent takes the last, unless the mover's Turn of Events (11) discards
  // one; a mover's play-again wins, unless the opponent's Turn of Events
  // answers it.
  Check(last_cards(4, {}, {}) == -4.5);
  {
    auto builder = race_builder(4, {}, {});
    prepare(builder, 11, 0);
    Check(race_military(builder) == 4.5);
  }
  Check(last_cards(4, {4}, {}) == 4.5);
  {
    auto builder = race_builder(4, {4}, {});
    prepare(builder, 11, 1);
    Check(race_military(builder) == -4.5);
  }
  // Built fixtures whose mover can still trigger a prepared conspiracy.
  const auto triggering = [&](const testing::DuelFixtureBuilder& builder) {
    std::unique_ptr<duel::DuelState> state = builder.Build();
    const_cast<duel::DuelStateData&>(testing::DuelFixtureBuilder::Data(*state))
        .may_trigger_prepared_conspiracy = true;
    return state;
  };
  const auto military = [&](const duel::DuelState& state) {
    CheckOpposite(evaluator.EvaluateState(state, 0),
                  evaluator.EvaluateState(state, 1));
    return evaluator.EvaluateState(state, 0).military;
  };
  // Two cards: Turn of Events triggered now discards one, and the mover
  // takes the last.
  {
    auto builder = race_builder(2, {}, {});
    prepare(builder, 11, 0);
    Check(race_military(builder) == -4.5);
    Check(military(*triggering(builder)) == 4.5);
  }
  // An owned Turn of Events is prepared by taking a card, then discards.
  {
    auto builder = race_builder(4, {}, {});
    builder.SetPlacement(
        {duel::MaterialKind::kConspiracy, 11},
        {duel::Zone::kPlayerArea, 1, 0, duel::KnownToPlayer(0), 0});
    Check(race_military(builder) == 4.5);
  }
  // Property Fraud (7) builds a face-up, non-senator row-1 card. It counts
  // only when triggered at once (the target may be gone later) and only for
  // a target without shields: building 2 is brown, building 9 red.
  for (int target : {2, 9}) {
    auto builder = race_builder(3, {}, {});
    builder.SetPlacement(
        {duel::MaterialKind::kBuilding, static_cast<std::int16_t>(target)},
        Draft(1, 1, 5));
    Check(race_military(builder) == -4.5);
    prepare(builder, 7, 0);
    Check(race_military(builder) == -4.5);
    Check(military(*triggering(builder)) == (target == 2 ? 4.5 : -4.5));
    if (target == 2) {
      // Once triggered, the construction still to come removes the card.
      std::unique_ptr<duel::DuelState> state = triggering(builder);
      state->ApplyAction(
          Action(generated::ActionKind::kTriggerConspiracy, {7}));
      Check(state->CurrentNodeKind() ==
            duel::NodeKind::kConstructLastRowBuilding);
      Check(military(*state) == 4.5);
    }
  }
  // The race holds at the nodes inside a turn: Turn of Events at three
  // cards must discard twice to leave the mover the last card.
  {
    auto builder = race_builder(3, {}, {});
    prepare(builder, 11, 0);
    std::unique_ptr<duel::DuelState> state = triggering(builder);
    Check(military(*state) == 4.5);
    state->ApplyAction(
        Action(generated::ActionKind::kTriggerConspiracy, {11}));
    Check(state->CurrentNodeKind() ==
          duel::NodeKind::kDiscardAvailableCardRequired);
    Check(military(*state) == 4.5);
    state->ApplyAction(
        Action(generated::ActionKind::kDiscardAvailableCard, {1}));
    Check(state->CurrentNodeKind() ==
          duel::NodeKind::kDiscardAvailableCardOptional);
    Check(military(*state) == 4.5);
    {
      // A card the discard reveals may carry a Pantheon token whose choice
      // comes first (the engine then stacks the reveal frame above the
      // optional discard); the discard still waits behind it.
      auto& data = const_cast<duel::DuelStateData&>(
          testing::DuelFixtureBuilder::Data(*state));
      const duel::NodeFrame optional = data.current;
      data.pending.push_back(optional);
      data.pending.push_back(
          {duel::NodeKind::kRevealDraftAfterConspiracyDiscard, 0,
           optional.source});
      data.current = {duel::NodeKind::kChooseAndPlaceDivinity, 0,
                      duel::MaterialNodeSource(*duel::ToMaterialIndex(
                          {duel::MaterialKind::kMythology, 1}))};
      Check(military(*state) == 4.5);
      data.pending.pop_back();
      data.pending.pop_back();
      data.current = optional;
    }
    state->ApplyAction(
        Action(generated::ActionKind::kSkipDiscardAvailableCard, {}));
    Check(military(*state) == -4.5);
  }
  // At a trigger-window node (fixtures only: the engine opens the window at
  // the turn node) the window is still open: two cards, and Turn of Events
  // discards one.
  {
    auto builder = race_builder(2, {}, {});
    prepare(builder, 11, 0);
    builder.SetCurrent({duel::NodeKind::kTriggerPreparedConspiracy, 0})
        .SetPending({{duel::NodeKind::kPlayerTurn, 0}});
    Check(race_military(builder) == 4.5);
  }
  // A construction waiting for its payment plan has taken its card: of
  // three, the mover still takes the last. Decree 5 lets the mover ignore
  // the coins or the clay of the yellow card 39; the opponent's clay
  // (building 3) makes both plans cost 3, and its Economy makes the mover
  // choose. Age I cards have one cost symbol, so the fixture borrows an
  // Age II card.
  {
    auto builder = TurnBuilder(game, 0, 1);
    builder.SetPlacement({duel::MaterialKind::kBuilding, 39}, Draft(1, 5, 1))
        .SetPlacement({duel::MaterialKind::kBuilding, 5}, Draft(1, 5, 3))
        .SetPlacement({duel::MaterialKind::kBuilding, 7}, Draft(1, 5, 5))
        .SetPlacement({duel::MaterialKind::kBuilding, 3}, Owned(3, 1, true))
        .SetSenate(0, {1, 0, 0, 0, 0, 0}, 11)
        .SetSenate(1, {0, 0, 0, 0, 0, 0}, 12)
        .SetPlacement(
            {duel::MaterialKind::kDecree, 5},
            {duel::Zone::kBoard, 11, -1, duel::kKnownToBoth,
             static_cast<duel::MaterialFlags>(duel::MaterialFlag::kFaceUp)})
        .SetPlacement({duel::MaterialKind::kProgress, 3}, Owned(3, 1));
    std::unique_ptr<duel::DuelState> state = builder.Build();
    Check(military(*state) == 4.5);
    state->ApplyAction(
        Action(generated::ActionKind::kConstructBuilding, {39}));
    Check(state->CurrentNodeKind() == duel::NodeKind::kChoosePaymentPlan);
    Check(military(*state) == 4.5);
  }
  // Curia Julia (13) triggers an unprepared conspiracy at once: built with
  // one of three cards, it leaves two for the extra turn, and an unprepared
  // Turn of Events discards one of them right away.
  {
    auto builder = race_builder(3, {13}, {});
    builder.SetCoins(0, 20).SetPlacement(
        {duel::MaterialKind::kConspiracy, 11},
        {duel::Zone::kPlayerArea, 1, 0, duel::KnownToPlayer(0), 0});
    std::unique_ptr<duel::DuelState> state = builder.Build();
    state->ApplyAction(
        Action(generated::ActionKind::kConstructWonder, {1, 13}));
    Check(state->CurrentNodeKind() ==
          duel::NodeKind::kTriggerUnpreparedConspiracy);
    Check(military(*state) == 4.5);
    state->ApplyAction(
        Action(generated::ActionKind::kSkipTriggerUnpreparedConspiracy, {}));
    Check(military(*state) == -4.5);
  }
  // The choice itself is asked once Age II has begun; it keeps its value.
  {
    duel::GlobalTracks tracks;
    tracks.age = 2;
    tracks.game_start_player = 0;
    tracks.age_start_player = open_spiel::kInvalidPlayer;
    testing::DuelFixtureBuilder builder(game);
    builder.SetCurrent({duel::NodeKind::kSelectStartPlayer, 1})
        .SetTracks(tracks)
        .SetTerminal(
            {duel::TerminalReason::kNone, open_spiel::kInvalidPlayer})
        .SetPlacement({duel::MaterialKind::kBuilding, 1}, Draft(2, 5, 5));
    const std::unique_ptr<duel::DuelState> choosing = builder.Build();
    Check(evaluator.EvaluateState(*choosing, 1).military == 6.0);
    Check(evaluator.EvaluateState(*choosing, 0).military == -6.0);
  }
  // One shield from a military victory with turns left is a sudden-death
  // threat; nine shields away with two turns left is not.
  const auto age_three = [&](int conflict) {
    auto builder = TurnBuilder(game, 1, 3, conflict);
    builder
        .SetPlacement({duel::MaterialKind::kBuilding, 1}, Draft(3, 7, 6))
        .SetPlacement({duel::MaterialKind::kBuilding, 3}, Draft(3, 7, 8))
        .SetPlacement({duel::MaterialKind::kBuilding, 5}, Draft(3, 6, 7))
        .SetPlacement({duel::MaterialKind::kBuilding, 7}, Draft(3, 6, 9));
    return builder.Build();
  };
  for (int conflict : {8, 0}) {
    const std::unique_ptr<duel::DuelState> late = age_three(conflict);
    CheckOpposite(evaluator.EvaluateState(*late, 0),
                  evaluator.EvaluateState(*late, 1));
  }
  Check(evaluator.EvaluateState(*age_three(8), 0).immediate_threat > 0);
  Check(evaluator.EvaluateState(*age_three(0), 0).immediate_threat == 0);

  // Science outs: the opponent holds symbols 3-7; a second card with the
  // missing symbol 1 raises the threat.
  const auto five_symbols = [&](int second_card) {
    auto builder = TurnBuilder(game, 0, 3);
    int position = 1;
    for (int id : {13, 14, 15, 16, 52}) {
      builder.SetPlacement({duel::MaterialKind::kBuilding,
                            static_cast<std::int16_t>(id)},
                           Owned(position++, 1, true));
    }
    builder
        .SetPlacement({duel::MaterialKind::kBuilding, 53}, Draft(3, 7, 6))
        .SetPlacement({duel::MaterialKind::kBuilding,
                       static_cast<std::int16_t>(second_card)},
                      Draft(3, 7, 8));
    return builder.Build();
  };
  const double one_out =
      evaluator.EvaluateState(*five_symbols(1), 0).immediate_threat;
  const double two_outs =
      evaluator.EvaluateState(*five_symbols(55), 0).immediate_threat;
  for (int second_card : {1, 55}) {
    const std::unique_ptr<duel::DuelState> late = five_symbols(second_card);
    CheckOpposite(evaluator.EvaluateState(*late, 0),
                  evaluator.EvaluateState(*late, 1));
  }
  Check(one_out < 0);
  Check(two_outs < one_out);

  // Two safe cards over one face-down card are a single safe move, so the
  // opponent opens next (Node Kayles, not parity): (5,5) and (5,7) cover
  // hidden (4,6); (5,9) would uncover hidden (4,10).
  const duel::MaterialPlacement hidden_six{duel::Zone::kDraftPool, 1406, -1,
                                           duel::kKnownToNone, 0};
  const duel::MaterialPlacement hidden_ten{duel::Zone::kDraftPool, 1410, -1,
                                           duel::kKnownToNone, 0};
  auto opening_builder = TurnBuilder(game, 0, 1);
  opening_builder
      .SetPlacement({duel::MaterialKind::kBuilding, 1}, Draft(1, 5, 5))
      .SetPlacement({duel::MaterialKind::kBuilding, 3}, Draft(1, 5, 7))
      .SetPlacement({duel::MaterialKind::kBuilding, 5}, Draft(1, 5, 9))
      .SetPlacement({duel::MaterialKind::kBuilding, 7}, hidden_six)
      .SetPlacement({duel::MaterialKind::kBuilding, 9}, hidden_ten);
  const std::unique_ptr<duel::DuelState> opening = opening_builder.Build();
  // Mover bonus 1 plus 1.5 for leaving the opening to the opponent.
  Check(evaluator.EvaluateState(*opening, 0).tempo == 2.5);
  // Without the unsafe card (5,9) and the hidden (4,10) it covered, the two
  // safe cards still decide it.
  {
    auto builder = opening_builder;
    builder
        .SetPlacement({duel::MaterialKind::kBuilding, 5},
                      {duel::Zone::kBox, 0, -1, duel::kKnownToNone, 0})
        .SetPlacement({duel::MaterialKind::kBuilding, 9},
                      {duel::Zone::kBox, 0, -1, duel::kKnownToNone, 0});
    const std::unique_ptr<duel::DuelState> state = builder.Build();
    CheckOpposite(evaluator.EvaluateState(*state, 0),
                  evaluator.EvaluateState(*state, 1));
    Check(evaluator.EvaluateState(*state, 0).tempo == 2.5);
  }
  // Taking a revealed card can free a face-up card below it, which is one
  // more safe card. (4,6) is the only safe card now; (5,9) would uncover the
  // hidden (4,8). Once (4,6) is gone the opponent takes (3,5), whose hidden
  // (2,6) stays under (3,7), and the mover must open: an opening burden of
  // 1.5 against the mover bonus 1.
  {
    auto builder = TurnBuilder(game, 0, 1);
    builder.SetPlacement({duel::MaterialKind::kBuilding, 1}, Draft(1, 5, 9))
        .SetPlacement({duel::MaterialKind::kBuilding, 3},
                      {duel::Zone::kDraftPool, 1408, -1, duel::kKnownToNone,
                       0})
        .SetPlacement({duel::MaterialKind::kBuilding, 5}, Draft(1, 4, 6))
        .SetPlacement({duel::MaterialKind::kBuilding, 7}, Draft(1, 3, 5))
        .SetPlacement({duel::MaterialKind::kBuilding, 9}, Draft(1, 3, 7))
        .SetPlacement({duel::MaterialKind::kBuilding, 11},
                      {duel::Zone::kDraftPool, 1206, -1, duel::kKnownToNone,
                       0});
    const std::unique_ptr<duel::DuelState> state = builder.Build();
    CheckOpposite(evaluator.EvaluateState(*state, 0),
                  evaluator.EvaluateState(*state, 1));
    Check(evaluator.EvaluateState(*state, 0).tempo == -0.5);
  }

  // Reveal-order flips. Wonders 4, 8, 10 and 11 play again; wonder 1 does not.
  const auto place_wonders = [](testing::DuelFixtureBuilder& builder,
                                open_spiel::Player player,
                                std::initializer_list<int> ids,
                                bool constructed = false) {
    int position = player == 0 ? 1 : 5;
    for (int id : ids) {
      builder.SetPlacement(
          {duel::MaterialKind::kWonder, static_cast<std::int16_t>(id)},
          Owned(position++, player, constructed));
      if (constructed) {
        // A constructed wonder sits on a foundation card (60 + its id).
        builder.SetPlacement(
            {duel::MaterialKind::kBuilding, static_cast<std::int16_t>(60 + id)},
            {duel::Zone::kWonderFoundation, static_cast<std::int16_t>(id),
             static_cast<std::int8_t>(player), duel::kKnownToBoth,
             static_cast<duel::MaterialFlags>(duel::MaterialFlag::kFaceUp)});
      }
    }
  };
  // A play-again wonder built with an unsafe card reveals before its extra
  // turn, so its builder takes the revealed card. In the opening fixture one
  // play-again takes the opening from a player without one. With one each,
  // the mover's safe card makes the opponent spend wonder 8 on (5,9) and
  // (4,10), the mover then spends wonder 4 on (5,7) and (4,6), nothing is
  // left face-down and nobody opens (mover bonus 1). A second play-again
  // only counts as held (3 per flip value in Age I).
  const auto flip_opening = [&](std::initializer_list<int> own,
                                std::initializer_list<int> theirs) {
    auto builder = opening_builder;
    place_wonders(builder, 0, own);
    place_wonders(builder, 1, theirs);
    return builder.Build();
  };
  Check(evaluator.EvaluateState(*flip_opening({}, {8}), 0).tempo == -3.5);
  Check(evaluator.EvaluateState(*flip_opening({4}, {8}), 0).tempo == 1.0);
  const duel::EvaluationBreakdown outflipped =
      evaluator.EvaluateState(*flip_opening({4}, {8, 10}), 0);
  CheckOpposite(outflipped,
                evaluator.EvaluateState(*flip_opening({4}, {8, 10}), 1));
  Check(std::abs(outflipped.tempo + 0.8) < 1e-9);
  Check(std::abs(
            evaluator.EvaluateState(*flip_opening({4, 10}, {8}), 0).tempo -
            2.8) < 1e-9);

  // Holding flips: the last one is worth the most and each further one
  // less (the structure holds one safe card, so no opening is at stake).
  const auto holding = [&](std::initializer_list<int> own,
                           std::initializer_list<int> theirs) {
    auto builder = TurnBuilder(game, 0, 2);
    place_wonders(builder, 0, own);
    place_wonders(builder, 1, theirs);
    return evaluator.EvaluateState(*with_card(builder, 2), 0).tempo;
  };
  const double none = holding({}, {});
  const double first = holding({4}, {}) - none;
  const double second = holding({4, 8}, {}) - holding({4}, {});
  const double third = holding({4, 8, 10}, {}) - holding({4, 8}, {});
  Check(first > second && second > third && third > 0);
  Check(holding({4}, {8}) == none);
  // Wonders without play-again are not flips; Theology makes them flips.
  Check(holding({1}, {}) == none);
  {
    auto builder = TurnBuilder(game, 0, 2);
    place_wonders(builder, 0, {1});
    builder.SetPlacement({duel::MaterialKind::kProgress, 9},
                         Owned(1, 0, false));
    Check(evaluator.EvaluateState(*with_card(builder, 2), 0).tempo ==
          holding({4}, {}));
  }

  // Divinity activations are flips too; Anubis can also unbuild one's own
  // play-again wonder and Ra can take the opponent's. The opponent has no
  // coins for the Pantheon.
  const auto pantheon = [&](int divinity) {
    auto builder = TurnBuilder(game, 0, 2);
    builder.SetCoins(1, 0).SetPlacement(
        {duel::MaterialKind::kDivinity, static_cast<std::int16_t>(divinity)},
        {duel::Zone::kPantheon, 1, -1, duel::kKnownToBoth,
         static_cast<duel::MaterialFlags>(duel::MaterialFlag::kFaceUp)});
    place_wonders(builder, 0, {4}, true);
    place_wonders(builder, 1, {11});
    const std::unique_ptr<duel::DuelState> state = with_card(builder, 2);
    CheckOpposite(evaluator.EvaluateState(*state, 0),
                  evaluator.EvaluateState(*state, 1));
    return evaluator.EvaluateState(*state, 0).tempo;
  };
  const double enki = pantheon(1);
  {
    auto builder = TurnBuilder(game, 0, 2);
    builder.SetCoins(1, 0);
    place_wonders(builder, 0, {4}, true);
    place_wonders(builder, 1, {11});
    const double empty_pantheon =
        evaluator.EvaluateState(*with_card(builder, 2), 0).tempo;
    Check(enki > empty_pantheon);
  }
  Check(pantheon(10) > enki);  // Anubis
  Check(pantheon(12) > enki);  // Ra

  // Decree 16: each conspirator taken by its controller plays again.
  const auto conspirator_decree = [&](int chamber) {
    auto builder = TurnBuilder(game, 0, 2);
    builder.SetSenate(0, {1, 0, 0, 0, 0, 0}, 11)
        .SetSenate(1, {0, 1, 0, 0, 0, 0}, 11)
        .SetPlacement({duel::MaterialKind::kBuilding, 81}, Draft(2, 5, 7))
        .SetPlacement({duel::MaterialKind::kBuilding, 82}, Draft(2, 5, 9))
        .SetPlacement(
            {duel::MaterialKind::kDecree, 16},
            {duel::Zone::kBoard, static_cast<std::int16_t>(chamber * 10 + 1),
             -1, duel::kKnownToBoth,
             static_cast<duel::MaterialFlags>(duel::MaterialFlag::kFaceUp)});
    const std::unique_ptr<duel::DuelState> state = with_card(builder, 2);
    CheckOpposite(evaluator.EvaluateState(*state, 0),
                  evaluator.EvaluateState(*state, 1));
    return evaluator.EvaluateState(*state, 0).tempo;
  };
  Check(conspirator_decree(1) > none);
  Check(conspirator_decree(2) < none);

  // An offering token pays for one activation only. Player 0 (the game
  // start player) sees printed costs 3 and 4 at spaces 6 and 5 and has no
  // coins, so one token of 4 buys a single pass.
  const auto offering_passes = [&](std::initializer_list<int> spaces) {
    auto builder = TurnBuilder(game, 0, 2);
    builder.SetCoins(0, 0).SetCoins(1, 0).SetPlacement(
        {duel::MaterialKind::kOffering, 3}, Owned(1, 0));
    int divinity = 1;
    for (int space : spaces) {
      builder.SetPlacement(
          {duel::MaterialKind::kDivinity,
           static_cast<std::int16_t>(divinity++)},
          {duel::Zone::kPantheon, static_cast<std::int16_t>(space), -1,
           duel::kKnownToBoth,
           static_cast<duel::MaterialFlags>(duel::MaterialFlag::kFaceUp)});
    }
    return evaluator.EvaluateState(*with_card(builder, 2), 0).tempo;
  };
  Check(offering_passes({6}) > none);
  Check(offering_passes({6, 5}) == offering_passes({6}));

  // Isis builds a wonder from the discard pile; when it can only build a
  // play-again wonder, the pass and the extra turn cancel out.
  const auto isis = [&](std::initializer_list<int> unbuilt) {
    auto builder = TurnBuilder(game, 0, 2);
    builder.SetCoins(1, 0)
        .SetPlacement({duel::MaterialKind::kBuilding, 30},
                      {duel::Zone::kDiscard, 30, -1, duel::kKnownToBoth,
                       static_cast<duel::MaterialFlags>(
                           duel::MaterialFlag::kFaceUp)})
        .SetPlacement(
            {duel::MaterialKind::kDivinity, 11},
            {duel::Zone::kPantheon, 1, -1, duel::kKnownToBoth,
             static_cast<duel::MaterialFlags>(duel::MaterialFlag::kFaceUp)});
    place_wonders(builder, 0, unbuilt);
    return evaluator.EvaluateState(*with_card(builder, 2), 0).tempo;
  };
  Check(isis({4}) == holding({4}, {}));
  Check(isis({1}) > holding({1}, {}));

  // Ra's stolen play-again wonder shares the slots left under the 7-wonder
  // limit: with five wonders built and two of the player's own play-again
  // wonders unbuilt, Ra is worth no more flips than any other pass.
  const auto crowded = [&](int divinity) {
    auto builder = TurnBuilder(game, 0, 2);
    builder.SetCoins(1, 0).SetPlacement(
        {duel::MaterialKind::kDivinity, static_cast<std::int16_t>(divinity)},
        {duel::Zone::kPantheon, 1, -1, duel::kKnownToBoth,
         static_cast<duel::MaterialFlags>(duel::MaterialFlag::kFaceUp)});
    builder
        .SetPlacement({duel::MaterialKind::kWonder, 1}, Owned(1, 0, true))
        .SetPlacement({duel::MaterialKind::kWonder, 2}, Owned(2, 0, true))
        .SetPlacement({duel::MaterialKind::kWonder, 4}, Owned(3, 0))
        .SetPlacement({duel::MaterialKind::kWonder, 8}, Owned(4, 0))
        .SetPlacement({duel::MaterialKind::kWonder, 3}, Owned(5, 1, true))
        .SetPlacement({duel::MaterialKind::kWonder, 5}, Owned(6, 1, true))
        .SetPlacement({duel::MaterialKind::kWonder, 6}, Owned(7, 1, true))
        .SetPlacement({duel::MaterialKind::kWonder, 10}, Owned(8, 1));
    return evaluator.EvaluateState(*with_card(builder, 2), 0).tempo;
  };
  Check(crowded(12) == crowded(1));

  // A prepared Turn of Events discards cards before the main action, so it
  // is a flip. Property Fraud builds a face-up row-1 card, so it counts only
  // while there is one.
  const auto prepared_conspiracy = [&](int id, bool prepared) {
    auto builder = TurnBuilder(game, 0, 2);
    if (prepared) {
      prepare(builder, id, 0);
    } else {
      builder.SetPlacement(
          {duel::MaterialKind::kConspiracy, static_cast<std::int16_t>(id)},
          {duel::Zone::kPlayerArea, 1, 0, duel::KnownToPlayer(0), 0});
    }
    const std::unique_ptr<duel::DuelState> state = with_card(builder, 2);
    CheckOpposite(evaluator.EvaluateState(*state, 0),
                  evaluator.EvaluateState(*state, 1));
    return evaluator.EvaluateState(*state, 0).tempo;
  };
  Check(prepared_conspiracy(11, true) > prepared_conspiracy(11, false));
  Check(prepared_conspiracy(7, true) == prepared_conspiracy(7, false));
  {
    const auto last_row_fraud = [&](bool prepared) {
      auto builder = TurnBuilder(game, 0, 2);
      builder.SetPlacement({duel::MaterialKind::kBuilding, 2}, Draft(2, 1, 7));
      if (prepared) {
        prepare(builder, 7, 0);
      } else {
        builder.SetPlacement({duel::MaterialKind::kConspiracy, 7},
                             {duel::Zone::kPlayerArea, 1, 0,
                              duel::KnownToPlayer(0), 0});
      }
      return evaluator.EvaluateState(*with_card(builder, 2), 0).tempo;
    };
    Check(last_row_fraud(true) > last_row_fraud(false));
    Check(last_row_fraud(false) > prepared_conspiracy(7, false));
  }

  // Offering tokens can be combined on one activation: tokens of 2 and 3
  // bring a printed 8 down to the 3 coins the player has.
  const auto combined = [&](bool divinity) {
    auto builder = TurnBuilder(game, 0, 2);
    builder.SetCoins(0, 3).SetCoins(1, 0)
        .SetPlacement({duel::MaterialKind::kOffering, 1}, Owned(1, 0))
        .SetPlacement({duel::MaterialKind::kOffering, 2}, Owned(2, 0));
    if (divinity) {
      builder.SetPlacement(
          {duel::MaterialKind::kDivinity, 1},
          {duel::Zone::kPantheon, 1, -1, duel::kKnownToBoth,
           static_cast<duel::MaterialFlags>(duel::MaterialFlag::kFaceUp)});
    }
    return evaluator.EvaluateState(*with_card(builder, 2), 0).tempo;
  };
  Check(combined(true) > combined(false));
  // Each token goes where it covers the price: 3 to the printed 3 and 4 to
  // the printed 4 buys two passes with no coins.
  const auto two_tokens = [&](std::initializer_list<int> spaces) {
    auto builder = TurnBuilder(game, 0, 2);
    builder.SetCoins(0, 0).SetCoins(1, 0)
        .SetPlacement({duel::MaterialKind::kOffering, 2}, Owned(1, 0))
        .SetPlacement({duel::MaterialKind::kOffering, 3}, Owned(2, 0));
    int divinity = 1;
    for (int space : spaces) {
      builder.SetPlacement(
          {duel::MaterialKind::kDivinity,
           static_cast<std::int16_t>(divinity++)},
          {duel::Zone::kPantheon, static_cast<std::int16_t>(space), -1,
           duel::kKnownToBoth,
           static_cast<duel::MaterialFlags>(duel::MaterialFlag::kFaceUp)});
    }
    return evaluator.EvaluateState(*with_card(builder, 2), 0).tempo;
  };
  Check(two_tokens({6, 5}) > two_tokens({6}));
  // Ra counts as a way to take a play-again wonder whenever all the tokens
  // together pay for it: tokens of 2 and 3 cover its printed 5, although the
  // best count of passes spends the 3 on Enki's printed 3.
  const auto ra_or_zeus = [&](int divinity) {
    auto builder = TurnBuilder(game, 0, 2);
    builder.SetCoins(0, 0).SetCoins(1, 0)
        .SetPlacement({duel::MaterialKind::kOffering, 1}, Owned(1, 0))
        .SetPlacement({duel::MaterialKind::kOffering, 2}, Owned(2, 0))
        .SetPlacement(
            {duel::MaterialKind::kDivinity, 1},
            {duel::Zone::kPantheon, 6, -1, duel::kKnownToBoth,
             static_cast<duel::MaterialFlags>(duel::MaterialFlag::kFaceUp)})
        .SetPlacement(
            {duel::MaterialKind::kDivinity,
             static_cast<std::int16_t>(divinity)},
            {duel::Zone::kPantheon, 4, -1, duel::kKnownToBoth,
             static_cast<duel::MaterialFlags>(duel::MaterialFlag::kFaceUp)});
    place_wonders(builder, 1, {8});
    const std::unique_ptr<duel::DuelState> state = with_card(builder, 2);
    CheckOpposite(evaluator.EvaluateState(*state, 0),
                  evaluator.EvaluateState(*state, 1));
    return evaluator.EvaluateState(*state, 0).tempo;
  };
  Check(ra_or_zeus(12) > ra_or_zeus(9));

  // Age II opening: (5,5) and (5,7) both uncover hidden row-4 cards, so
  // the mover is hooked. A pass both players can pay for goes to the hooked
  // mover, who moves first; two such passes cancel out.
  const auto opening_two = [&] {
    auto builder = TurnBuilder(game, 0, 2);
    builder.SetPlacement({duel::MaterialKind::kBuilding, 1}, Draft(2, 5, 5))
        .SetPlacement({duel::MaterialKind::kBuilding, 3}, Draft(2, 5, 7));
    std::int16_t hidden = 5;
    for (int column : {4, 6, 8}) {
      builder.SetPlacement(
          {duel::MaterialKind::kBuilding, hidden},
          {duel::Zone::kDraftPool, static_cast<std::int16_t>(2400 + column),
           -1, duel::kKnownToNone, 0});
      hidden += 2;
    }
    return builder;
  };
  const auto in_pantheon = [](testing::DuelFixtureBuilder& builder,
                              int divinity, int space) {
    builder.SetPlacement(
        {duel::MaterialKind::kDivinity, static_cast<std::int16_t>(divinity)},
        {duel::Zone::kPantheon, static_cast<std::int16_t>(space), -1,
         duel::kKnownToBoth,
         static_cast<duel::MaterialFlags>(duel::MaterialFlag::kFaceUp)});
  };
  const auto opening_tempo = [&](const duel::DuelState& state) {
    CheckOpposite(evaluator.EvaluateState(state, 0),
                  evaluator.EvaluateState(state, 1));
    return evaluator.EvaluateState(state, 0).tempo;
  };
  const auto age_two_opening = [&](int passes) {
    auto builder = TurnBuilder(game, 0, 2);
    builder.SetPlacement({duel::MaterialKind::kBuilding, 1}, Draft(2, 5, 5))
        .SetPlacement({duel::MaterialKind::kBuilding, 3}, Draft(2, 5, 7));
    std::int16_t hidden = 5;
    for (int column : {4, 6, 8}) {
      builder.SetPlacement(
          {duel::MaterialKind::kBuilding, hidden},
          {duel::Zone::kDraftPool, static_cast<std::int16_t>(2400 + column),
           -1, duel::kKnownToNone, 0});
      hidden += 2;
    }
    for (int space = 1; space <= passes; ++space) {
      builder.SetPlacement(
          {duel::MaterialKind::kDivinity, static_cast<std::int16_t>(space)},
          {duel::Zone::kPantheon, static_cast<std::int16_t>(space), -1,
           duel::kKnownToBoth,
           static_cast<duel::MaterialFlags>(duel::MaterialFlag::kFaceUp)});
    }
    const std::unique_ptr<duel::DuelState> state = builder.Build();
    CheckOpposite(evaluator.EvaluateState(*state, 0),
                  evaluator.EvaluateState(*state, 1));
    return evaluator.EvaluateState(*state, 0).tempo;
  };
  // Mover bonus 1 and an opening burden of 2 in Age II.
  Check(age_two_opening(0) == -1.0);
  Check(age_two_opening(1) == 3.0);
  Check(age_two_opening(2) == -1.0);
  // Passes only one player can pay for are not shared: with 4 coins each,
  // the mover (game start player) affords Enki at space 6 and the opponent
  // Ishtar at space 1, so one pass answers the other.
  {
    auto builder = opening_two();
    builder.SetCoins(0, 4).SetCoins(1, 4);
    in_pantheon(builder, 1, 6);
    in_pantheon(builder, 2, 1);
    Check(opening_tempo(*builder.Build()) == -1.0);
  }
  // The fight is played out with each player's coins. The mover pays 6, 5
  // and 4 at spaces 3-5 but has 6 coins, so it gets one divinity besides
  // its Turn of Events; the opponent, with 18 coins, takes the other two
  // and stays level. Holding values differ, so only the sign is pinned:
  // the opening burden of 2 decides it. Divinities 1-3 bring no coins.
  {
    auto builder = opening_two();
    builder.SetCoins(0, 6).SetCoins(1, 18);
    for (int space : {3, 4, 5}) in_pantheon(builder, space - 2, space);
    prepare(builder, 11, 0);
    Check(opening_tempo(*triggering(builder)) < 0);
  }
  // The other way round: the opponent's 6 coins pay for one of four
  // divinities (none bringing coins), so the mover takes three and outlasts
  // a Turn of Events.
  {
    auto builder = opening_two();
    builder.SetCoins(1, 6);
    for (int space : {1, 2, 3, 4}) {
      in_pantheon(builder, space == 4 ? 5 : space, space);
    }
    prepare(builder, 11, 1);
    Check(opening_tempo(*builder.Build()) > 3.0);
  }
  // Age II with two safe cards and nothing to reveal yet: (5,7) and (5,9)
  // cover the face-up (4,8), which alone covers the hidden (3,7). The mover
  // takes one and the opponent the other, so the mover is hooked.
  const auto two_safe = [&] {
    auto builder = TurnBuilder(game, 0, 2);
    builder.SetPlacement({duel::MaterialKind::kBuilding, 1}, Draft(2, 5, 7))
        .SetPlacement({duel::MaterialKind::kBuilding, 3}, Draft(2, 5, 9))
        .SetPlacement({duel::MaterialKind::kBuilding, 5}, Draft(2, 4, 8))
        .SetPlacement({duel::MaterialKind::kBuilding, 7},
                      {duel::Zone::kDraftPool, 2307, -1, duel::kKnownToNone,
                       0});
    return builder;
  };
  // A Turn of Events the mover can trigger now discards a safe card and
  // hands the opening back (mover bonus 1, burden 2, one flip held 4). Once
  // the trigger window has passed the mover waits with a safe card; on its
  // next turn the discard of (4,8) reveals the last face-down card (3,7)
  // before its main action, so nobody has to open (burden 0).
  {
    auto builder = two_safe();
    prepare(builder, 11, 0);
    Check(opening_tempo(*triggering(builder)) == 7.0);
    Check(opening_tempo(*builder.Build()) == 5.0);
  }
  // The opponent cannot tell that prepared Turn of Events from a Coup (6)
  // or a Blackmail (2). Through the cache, the Coup and Blackmail worlds
  // share one fight from either player's reading (the exact key holds only
  // what the fight reads, and neither conspiracy enters it), and the Turn
  // of Events world, which opens differently, files its own.
  {
    const auto world = [&](int id) {
      auto builder = two_safe();
      prepare(builder, id, 0);
      return triggering(builder);
    };
    const std::unique_ptr<duel::DuelState> events = world(11);
    const std::unique_ptr<duel::DuelState> coup = world(6);
    const std::unique_ptr<duel::DuelState> blackmail = world(2);
    Check(duel::KnowledgeHash(*events, 1) == duel::KnowledgeHash(*coup, 1));
    Check(duel::KnowledgeHash(*coup, 1) ==
          duel::KnowledgeHash(*blackmail, 1));
    Check(duel::KnowledgeHash(*coup, 0) !=
          duel::KnowledgeHash(*blackmail, 0));
    const auto tempo = [&](const duel::DuelState& state,
                           open_spiel::Player viewer) {
      return evaluator.EvaluateState(state, viewer).tempo;
    };
    const double events_tempo = tempo(*events, 1);
    const double coup_tempo = tempo(*coup, 1);
    const double blackmail_tempo = tempo(*blackmail, 1);
    const double blackmail_mover = tempo(*blackmail, 0);
    Check(events_tempo != coup_tempo);
    std::thread worker([&] {
      duel::StrategistSkipQuickFightForTesting(true);
      Check(tempo(*coup, 1) == coup_tempo);
      Check(duel::StrategistFightCacheSizeForTesting() == 1);
      Check(tempo(*blackmail, 1) == blackmail_tempo);
      Check(duel::StrategistFightCacheSizeForTesting() == 1);
      Check(tempo(*blackmail, 0) == blackmail_mover);
      Check(duel::StrategistFightCacheSizeForTesting() == 1);
      Check(tempo(*events, 1) == events_tempo);
      Check(duel::StrategistFightCacheSizeForTesting() == 2);
    });
    worker.join();
  }
  // A cache entry is used as found: a wrong opener (the mover instead of
  // the opponent) turns the burden of 2 around, unless verification is on,
  // which checks the hit against a fresh search and throws.
  {
    auto builder = two_safe();
    prepare(builder, 11, 0);
    const std::unique_ptr<duel::DuelState> events = triggering(builder);
    const auto tempo = [&] {
      return evaluator.EvaluateState(*events, 0).tempo;
    };
    std::thread([&] {
      duel::StrategistSkipQuickFightForTesting(true);
      Check(tempo() == 7.0);
      Check(duel::StrategistFightCacheSizeForTesting() == 1);
      duel::StrategistCorruptFightCacheForTesting();
      Check(tempo() == 3.0);
      {
        const ScopedFightCacheVerification verification;
        CheckThrowsMessage(
            [&] { static_cast<void>(tempo()); },
            "opening fight cache entry differs from a fresh search");
      }
      Check(duel::StrategistFightCacheSizeForTesting() == 1);
    }).join();
  }
  // The exact key also holds what wonder prices read beyond the fight's own
  // members: who built each brown and grey card and each yellow card with a
  // resource choice or a fixed price, who owns Architecture (progress 2) and
  // who controls decrees 8, 10 and 11. A world that differs from the base
  // only in one of them files its own fight, while a world that differs
  // only in a face-down card's identity finds the base world's.
  {
    using Change = std::function<void(testing::DuelFixtureBuilder&)>;
    const auto built = [](int id, open_spiel::Player player) -> Change {
      return [id, player](testing::DuelFixtureBuilder& builder) {
        builder.SetPlacement(
            {duel::MaterialKind::kBuilding, static_cast<std::int16_t>(id)},
            Owned(1, player, true));
      };
    };
    const auto decree = [](int id) -> Change {
      return [id](testing::DuelFixtureBuilder& builder) {
        builder.SetSenate(0, {0, 1, 0, 0, 0, 0}, 11)
            .SetPlacement(
                {duel::MaterialKind::kDecree, static_cast<std::int16_t>(id)},
                {duel::Zone::kBoard, 21, -1, duel::kKnownToBoth,
                 static_cast<duel::MaterialFlags>(
                     duel::MaterialFlag::kFaceUp)});
      };
    };
    const std::vector<Change> priced{
        built(2, 1),   // brown (stone)
        built(8, 0),   // grey (papyrus)
        built(40, 1),  // yellow with a resource choice
        built(18, 0),  // yellow with a fixed price
        [](testing::DuelFixtureBuilder& builder) {
          builder.SetPlacement({duel::MaterialKind::kProgress, 2},
                               Owned(1, 1));
        },
        decree(8),
        decree(10),
        decree(11),
    };
    const auto world = [&](const Change& change) {
      auto builder = two_safe();
      if (change) change(builder);
      return builder.Build();
    };
    std::thread([&] {
      duel::StrategistSkipQuickFightForTesting(true);
      const ScopedFightCacheVerification verification;
      static_cast<void>(evaluator.EvaluateState(*world(nullptr), 0));
      Check(duel::StrategistFightCacheSizeForTesting() == 1);
      for (const Change& change : priced) {
        const std::size_t before = duel::StrategistFightCacheSizeForTesting();
        static_cast<void>(evaluator.EvaluateState(*world(change), 0));
        Check(duel::StrategistFightCacheSizeForTesting() == before + 1);
      }
      static_cast<void>(evaluator.EvaluateState(
          *world([](testing::DuelFixtureBuilder& builder) {
            builder.SetPlacement({duel::MaterialKind::kBuilding, 7}, {})
                .SetPlacement({duel::MaterialKind::kBuilding, 9},
                              {duel::Zone::kDraftPool, 2307, -1,
                               duel::kKnownToNone, 0});
          }),
          0));
      Check(duel::StrategistFightCacheSizeForTesting() == 1 + priced.size());
    }).join();
  }
  // Each discard reveals what it uncovers at once: without a safe card the
  // mover discards (5,5), takes the revealed (4,4) and leaves the opponent
  // to open.
  {
    auto builder = opening_two();
    prepare(builder, 11, 0);
    Check(opening_tempo(*triggering(builder)) == 7.0);
  }
  // With six wonders built, the hooked mover takes the last slot with a
  // play-again wonder, which removes the opponent's wonder 8. Its card
  // reveals a face-down one before the extra turn, the mover takes that new
  // safe card, and the opponent must open; with a divinity it can pay for,
  // the opponent passes instead and the mover opens.
  const auto last_slot = [&](bool divinity) {
    auto builder = opening_two();
    place_wonders(builder, 0, {1, 2, 3}, true);
    place_wonders(builder, 1, {5, 6, 9}, true);
    builder
        .SetPlacement({duel::MaterialKind::kWonder, 4}, Owned(4, 0))
        .SetPlacement({duel::MaterialKind::kWonder, 8}, Owned(8, 1));
    if (divinity) in_pantheon(builder, 1, 1);
    return opening_tempo(*builder.Build());
  };
  Check(last_slot(false) == 3.0);
  Check(last_slot(true) == -1.0);
  // Without a safe card, a wonder that does not play again would open and
  // hand over, so the hooked mover cannot build its wonder 1 as the seventh
  // to remove the opponent's play-again wonder 8.
  const auto no_safe_card = [&](bool wonder) {
    auto builder = opening_two();
    builder.SetCoins(0, 11).SetCoins(1, 8);
    place_wonders(builder, 0, {2, 6, 3}, true);
    place_wonders(builder, 1, {9, 12, 14}, true);
    if (wonder) {
      builder.SetPlacement({duel::MaterialKind::kWonder, 1}, Owned(4, 0));
    }
    builder.SetPlacement({duel::MaterialKind::kWonder, 8}, Owned(8, 1));
    return opening_tempo(*builder.Build());
  };
  Check(no_safe_card(true) == no_safe_card(false));
  Check(no_safe_card(true) < 0);
  // Isis builds wonder 4 from the discard pile for the mover's 3 coins and
  // keeps the turn; only wonder 4's 12 coins pay for wonder 8, whose card
  // (5,5) reveals (4,4) before the extra turn, and the mover takes it,
  // leaving the opponent to open. The Sphinx (10) at the same price brings
  // no coins, and the mover opens.
  const auto isis_coins = [&](int wonder) {
    auto builder = opening_two();
    builder.SetCoins(0, 3).SetCoins(1, 8)
        .SetPlacement({duel::MaterialKind::kBuilding, 30},
                      {duel::Zone::kDiscard, 30, -1, duel::kKnownToBoth,
                       static_cast<duel::MaterialFlags>(
                           duel::MaterialFlag::kFaceUp)});
    in_pantheon(builder, 11, 6);
    place_wonders(builder, 0, {wonder, 8});
    place_wonders(builder, 1, {1});
    return opening_tempo(*builder.Build());
  };
  Check(std::abs(isis_coins(4) - isis_coins(10) - 4.0) < 1e-9);
  const duel::MaterialPlacement discarded{
      duel::Zone::kDiscard, 30, -1, duel::kKnownToBoth,
      static_cast<duel::MaterialFlags>(duel::MaterialFlag::kFaceUp)};
  // Means pay their coins inside the fight. The hooked mover has 3 coins:
  // divinity 6 at space 6 pays it 12 and Astarte (4) 7 Astarte coins, so
  // after the opponent answers with Enki (1) at space 1 it still pays 4 for
  // Ishtar (2) at space 5. A divinity without coins leaves it short.
  // Holding values are equal (one pass each).
  const auto paid = [&](int divinity) {
    auto builder = opening_two();
    builder.SetCoins(0, 3).SetCoins(1, 3);
    in_pantheon(builder, divinity, 6);
    in_pantheon(builder, 1, 1);
    in_pantheon(builder, 2, 5);
    return opening_tempo(*builder.Build());
  };
  Check(paid(6) == 3.0);
  Check(paid(4) == 3.0);
  Check(paid(3) == -1.0);
  // Age II with a safe card: (5,9) covers nothing, so the mover takes it
  // and the opponent is hooked; (5,5) uncovers the hidden (4,4).
  const auto one_safe = [&] {
    auto builder = TurnBuilder(game, 0, 2);
    builder.SetPlacement({duel::MaterialKind::kBuilding, 1}, Draft(2, 5, 5))
        .SetPlacement({duel::MaterialKind::kBuilding, 3}, Draft(2, 5, 9));
    std::int16_t hidden = 5;
    for (int column : {4, 6}) {
      builder.SetPlacement(
          {duel::MaterialKind::kBuilding, hidden},
          {duel::Zone::kDraftPool, static_cast<std::int16_t>(2400 + column),
           -1, duel::kKnownToNone, 0});
      hidden += 2;
    }
    return builder;
  };
  // The player not hooked moves too. The opponent would pass with Isis,
  // building its wonder 1 from the discard pile. With 3 coins the mover
  // takes Isis first, building its play-again wonder 4 and keeping the
  // turn; with 2 it cannot. The holding values do not change.
  const auto isis_first = [&](int coins) {
    auto builder = one_safe();
    builder.SetCoins(0, coins)
        .SetCoins(1, 8)
        .SetPlacement({duel::MaterialKind::kBuilding, 30}, discarded);
    in_pantheon(builder, 11, 6);
    place_wonders(builder, 0, {4});
    place_wonders(builder, 1, {1});
    return opening_tempo(*builder.Build());
  };
  Check(std::abs(isis_first(3) - isis_first(2) - 4.0) < 1e-9);
  Check(isis_first(3) > 0);
  // Zeus (9) discards a structure card: discarding the safe card spends a
  // safe turn and keeps Zeus from the hooked opponent. A plain pass at the
  // same price cannot do that.
  const auto zeus_first = [&](int divinity) {
    auto builder = one_safe();
    builder.SetCoins(0, 3).SetCoins(1, 8);
    in_pantheon(builder, divinity, 6);
    return opening_tempo(*builder.Build());
  };
  Check(std::abs(zeus_first(9) - zeus_first(1) - 4.0) < 1e-9);
  Check(zeus_first(9) > 0);
  // The discard pile moves inside the fight. Hades (8) builds the only
  // discarded card, so the opponent's Isis passes instead of having to
  // build its play-again wonder 8; Zeus fills the empty pile, so Isis must
  // build it. Enki (1) at the same price leaves the pile alone.
  const auto pile = [&](int divinity, bool discard) {
    auto builder = opening_two();
    builder.SetCoins(0, 3).SetCoins(1, 3);
    if (discard) {
      builder.SetPlacement({duel::MaterialKind::kBuilding, 30}, discarded);
    }
    in_pantheon(builder, divinity, 6);
    in_pantheon(builder, 11, 1);
    place_wonders(builder, 1, {8});
    return opening_tempo(*builder.Build());
  };
  Check(std::abs(pile(1, true) - pile(8, true) - 4.0) < 1e-9);
  Check(std::abs(pile(9, false) - pile(1, false) - 4.0) < 1e-9);
  // Trade for a wonder goes to an opponent owning Economy (3): the mover's
  // 8 coins of trade for wonder 4 pay for the opponent's wonder 8. Without
  // Economy the mover builds wonder 4 with a safe card and the opponent
  // opens; with it the mover waits and reveals the last face-down card with
  // wonder 4 itself, so nobody opens.
  const auto economy = [&](bool owned) {
    auto builder = two_safe();
    builder.SetCoins(0, 8).SetCoins(1, 0);
    place_wonders(builder, 0, {4});
    place_wonders(builder, 1, {8});
    if (owned) {
      builder.SetPlacement({duel::MaterialKind::kProgress, 3}, Owned(1, 1));
    }
    return opening_tempo(*builder.Build());
  };
  Check(std::abs(economy(false) - economy(true) - 2.0) < 1e-9);
  // Prices follow the resource-choice wonders built in the fight. Without a
  // safe card the mover builds Piraeus (7, 8 coins) with (5,5) and takes the
  // revealed (4,4); after the opponent's Gate (16) the Sphinx (10) costs 6
  // instead of 8, so with 14 coins the mover reveals the last face-down
  // cards with it and nobody opens, and with 13 the mover opens.
  const auto choice = [&](int coins) {
    auto builder = opening_two();
    builder.SetCoins(0, coins).SetCoins(1, 6);
    place_wonders(builder, 0, {7, 10});
    in_pantheon(builder, 16, 1);
    return opening_tempo(*builder.Build());
  };
  Check(std::abs(choice(14) - choice(13) - 2.0) < 1e-9);
  // Under Poliorcetics (14) Mars's two shields cost the opponent 2 of its 4
  // coins, too few for its answer with Enki at 3.
  const auto poliorcetics = [&](bool owned) {
    auto builder = opening_two();
    builder.SetCoins(0, 3).SetCoins(1, 4);
    in_pantheon(builder, 13, 6);
    in_pantheon(builder, 1, 1);
    if (owned) {
      builder.SetPlacement({duel::MaterialKind::kProgress, 14}, Owned(1, 0));
    }
    return opening_tempo(*builder.Build());
  };
  Check(std::abs(poliorcetics(true) - poliorcetics(false) - 4.0) < 1e-9);
  // Turn of Events adds its discard to the empty discard pile, so Isis must
  // then build the opponent's play-again wonder 8 and keeps its turn
  // instead of passing, and the opponent opens. Enki at the same price
  // passes, so the mover keeps Turn of Events for its last turn, where the
  // discard of (4,8) reveals the last face-down card for it: nobody opens.
  const auto discard_then = [&](int divinity) {
    auto builder = two_safe();
    builder.SetCoins(0, 0).SetCoins(1, 3);
    in_pantheon(builder, divinity, 1);
    place_wonders(builder, 1, {8});
    prepare(builder, 11, 0);
    return opening_tempo(*triggering(builder));
  };
  Check(std::abs(discard_then(11) - discard_then(1) - 2.0) < 1e-9);
  // Ra (12) takes the opponent's play-again wonder 8, the opponent's only
  // answer; a plain pass leaves it.
  const auto ra = [&](int divinity) {
    auto builder = opening_two();
    builder.SetCoins(0, 3).SetCoins(1, 8);
    in_pantheon(builder, divinity, 6);
    place_wonders(builder, 1, {8});
    return opening_tempo(*builder.Build());
  };
  Check(ra(12) > 0);
  Check(ra(1) < 0);
  // With seven wonders built, Anubis (10), paid with an offering token,
  // unbuilds the mover's play-again wonder 4; after the opponent's answer
  // with the Gate (16) the mover builds it again.
  const auto anubis = [&](int divinity) {
    auto builder = opening_two();
    builder.SetCoins(0, 8).SetCoins(1, 6).SetPlacement(
        {duel::MaterialKind::kOffering, 2}, Owned(1, 0));
    place_wonders(builder, 0, {1, 2, 3, 4}, true);
    place_wonders(builder, 1, {5, 6, 9}, true);
    in_pantheon(builder, divinity, 6);
    in_pantheon(builder, 16, 1);
    return opening_tempo(*builder.Build());
  };
  // A plain pass would leave 1.4 from the holding values alone.
  Check(anubis(10) > 3.0);
  Check(anubis(1) < 0);
  // Once the mover takes the last safe card, the hooked opponent cannot
  // build a wonder that does not play again without opening, so its
  // Colossus (2 coins with its clay and glass) never drains the mover under
  // Poliorcetics: the opponent's Enki is answered by the mover's Ishtar.
  const auto no_card_left = [&](bool poliorcetics) {
    auto builder = one_safe();
    builder.SetCoins(0, 3).SetCoins(1, 5)
        .SetPlacement({duel::MaterialKind::kBuilding, 26}, Owned(1, 1, true))
        .SetPlacement({duel::MaterialKind::kBuilding, 27}, Owned(2, 1, true));
    place_wonders(builder, 1, {2});
    in_pantheon(builder, 1, 1);
    in_pantheon(builder, 2, 6);
    if (poliorcetics) {
      builder.SetPlacement({duel::MaterialKind::kProgress, 14}, Owned(1, 1));
    }
    return opening_tempo(*builder.Build());
  };
  Check(no_card_left(true) == no_card_left(false));
  Check(no_card_left(true) > 0);
  // A wonder's own shields drain under Poliorcetics too: the mover's
  // Colossus, built with the safe card, leaves the opponent 2 coins, too few
  // for Enki.
  const auto colossus = [&](bool poliorcetics) {
    auto builder = one_safe();
    builder.SetCoins(0, 8).SetCoins(1, 4);
    place_wonders(builder, 0, {2});
    in_pantheon(builder, 1, 1);
    if (poliorcetics) {
      builder.SetPlacement({duel::MaterialKind::kProgress, 14}, Owned(1, 0));
    }
    return opening_tempo(*builder.Build());
  };
  Check(std::abs(colossus(true) - colossus(false) - 4.0) < 1e-9);
  // Baal (5) takes the opponent's wood 2 (building 24), so the mover's
  // wonder 8 drops from 12 coins to 4: after the opponent's Enki the mover
  // builds it with (5,5), takes the revealed (4,4) and the opponent opens.
  // Ishtar (2) at the same price moves nothing.
  const auto baal = [&](int divinity) {
    auto builder = opening_two();
    builder.SetCoins(0, 7).SetCoins(1, 3).SetPlacement(
        {duel::MaterialKind::kBuilding, 24}, Owned(1, 1, true));
    place_wonders(builder, 0, {8});
    in_pantheon(builder, divinity, 6);
    in_pantheon(builder, 1, 1);
    return opening_tempo(*builder.Build());
  };
  Check(std::abs(baal(5) - baal(2) - 4.0) < 1e-9);
  // Baal can take any of them: with the opponent's stone, wood, clay, wood 2
  // and glass, only the glass (building 27, its fifth brown or grey card)
  // brings the Sphinx (10) from 12 coins down to the 8 left after Baal. The
  // opponent answers with the Gate (16), which the mover cannot pay for.
  const auto baal_glass = [&](int divinity) {
    auto builder = opening_two();
    builder.SetCoins(0, 11).SetCoins(1, 6);
    int position = 1;
    for (int id : {2, 4, 6, 24, 27}) {
      builder.SetPlacement(
          {duel::MaterialKind::kBuilding, static_cast<std::int16_t>(id)},
          Owned(position++, 1, true));
    }
    place_wonders(builder, 0, {10});
    in_pantheon(builder, divinity, 6);
    in_pantheon(builder, 16, 1);
    return opening_tempo(*builder.Build());
  };
  Check(std::abs(baal_glass(5) - baal_glass(2) - 4.0) < 1e-9);
  // Under decree 16 a conspirator keeps the turn, and each one taken costs
  // one coin more, as senators do. The mover's first conspirator is free and
  // reveals (4,4), which covers the hidden (3,3); only with a coin for the
  // second does the mover reveal (4,6) and (4,8), the latter over the
  // hidden (3,9), take the safe (4,6) and leave the opponent to open.
  const auto conspirators = [&](int coins, bool free_senators = false) {
    auto builder = TurnBuilder(game, 0, 2);
    if (free_senators) {
      builder.SetPlacement({duel::MaterialKind::kProgress, 11}, Owned(1, 0));
    }
    builder.SetCoins(0, coins).SetCoins(1, 3)
        .SetSenate(0, {1, 0, 0, 0, 0, 0}, 11)
        .SetSenate(1, {0, 1, 0, 0, 0, 0}, 11)
        .SetPlacement({duel::MaterialKind::kBuilding, 81}, Draft(2, 5, 5))
        .SetPlacement({duel::MaterialKind::kBuilding, 82}, Draft(2, 5, 7))
        .SetPlacement(
            {duel::MaterialKind::kDecree, 16},
            {duel::Zone::kBoard, 11, -1, duel::kKnownToBoth,
             static_cast<duel::MaterialFlags>(duel::MaterialFlag::kFaceUp)});
    std::int16_t hidden = 5;
    for (int position : {2404, 2406, 2408, 2303, 2309}) {
      builder.SetPlacement(
          {duel::MaterialKind::kBuilding, hidden},
          {duel::Zone::kDraftPool, static_cast<std::int16_t>(position), -1,
           duel::kKnownToNone, 0});
      hidden += 2;
    }
    return opening_tempo(*builder.Build());
  };
  Check(std::abs(conspirators(1) - conspirators(0) - 4.0) < 1e-9);
  // Progress 11 makes senators, conspirators included, free.
  Check(conspirators(0, true) == conspirators(1));
  // Property Fraud builds a covered face-up row-1 card, one safe card less
  // later on. Age I: (1,5), (1,7) and (1,9) are face up under the revealed
  // (2,6) and the hidden (2,8) and (2,10); (2,6) is the only safe card, and
  // (1,5) becomes one once it is gone, so the mover is hooked. Building
  // (1,5) first leaves the opponent to open; once the trigger window has
  // passed, waiting a turn is too late. Burden 1.5 either way.
  const auto fraud_fight = [&](bool now) {
    auto builder = TurnBuilder(game, 0, 1);
    builder.SetPlacement({duel::MaterialKind::kBuilding, 1}, Draft(1, 1, 5))
        .SetPlacement({duel::MaterialKind::kBuilding, 2}, Draft(1, 1, 7))
        .SetPlacement({duel::MaterialKind::kBuilding, 4}, Draft(1, 1, 9))
        .SetPlacement({duel::MaterialKind::kBuilding, 6}, Draft(1, 2, 6))
        .SetPlacement({duel::MaterialKind::kBuilding, 8},
                      {duel::Zone::kDraftPool, 1208, -1, duel::kKnownToNone,
                       0})
        .SetPlacement({duel::MaterialKind::kBuilding, 10},
                      {duel::Zone::kDraftPool, 1210, -1, duel::kKnownToNone,
                       0})
        .SetPlacement({duel::MaterialKind::kBuilding, 12}, Draft(1, 3, 9));
    prepare(builder, 7, 0);
    return opening_tempo(now ? *triggering(builder) : *builder.Build());
  };
  Check(std::abs(fraud_fight(true) - fraud_fight(false) - 3.0) < 1e-9);

  // Unprepared conspiracies in the fight.
  const auto unprepared = [](testing::DuelFixtureBuilder& builder, int id,
                             open_spiel::Player owner) {
    builder.SetPlacement(
        {duel::MaterialKind::kConspiracy, static_cast<std::int16_t>(id)},
        {duel::Zone::kPlayerArea, 1, static_cast<std::int8_t>(owner),
         duel::KnownToPlayer(owner), 0});
  };
  // The hooked mover prepares its Turn of Events with a safe card; on its
  // next turn the discard of (4,8) reveals the last face-down card before
  // its main action, so nobody opens. Mover bonus 1 and the unprepared
  // Turn of Events held at 0.6 (Age II weight 4).
  {
    auto builder = two_safe();
    unprepared(builder, 11, 0);
    Check(std::abs(opening_tempo(*builder.Build()) -
                   (1.0 + 10.0 * (1.0 - std::pow(0.6, 0.6)))) < 1e-9);
  }
  // Curia Julia (13) triggers the unprepared Turn of Events as it is built,
  // before its extra turn. In opening_two with (4,4) and (4,8) over the
  // hidden (3,3) and (3,9), Curia with (5,5) reveals (4,4) and the discard
  // of (5,7) reveals (4,6) and (4,8); the mover takes the safe (4,6) and
  // the opponent must open. Wonder 8 leaves the mover without a safe card
  // after its extra turn, so the mover opens.
  const auto curia = [&](int wonder) {
    auto builder = opening_two();
    builder
        .SetPlacement({duel::MaterialKind::kBuilding, 11},
                      {duel::Zone::kDraftPool, 2303, -1, duel::kKnownToNone,
                       0})
        .SetPlacement({duel::MaterialKind::kBuilding, 13},
                      {duel::Zone::kDraftPool, 2309, -1, duel::kKnownToNone,
                       0});
    place_wonders(builder, 0, {wonder});
    unprepared(builder, 11, 0);
    return opening_tempo(*builder.Build());
  };
  Check(std::abs(curia(13) - curia(8) - 4.0) < 1e-9);
  // Isis (11) builds Curia Julia from the discard pile, which triggers the
  // unprepared Turn of Events in the same way; wonder 8 built by Isis only
  // keeps the turn, and the mover opens.
  const auto isis_curia = [&](int wonder) {
    auto builder = opening_two();
    builder.SetCoins(0, 3).SetCoins(1, 0)
        .SetPlacement({duel::MaterialKind::kBuilding, 11},
                      {duel::Zone::kDraftPool, 2303, -1, duel::kKnownToNone,
                       0})
        .SetPlacement({duel::MaterialKind::kBuilding, 13},
                      {duel::Zone::kDraftPool, 2309, -1, duel::kKnownToNone,
                       0})
        .SetPlacement({duel::MaterialKind::kBuilding, 30}, discarded);
    in_pantheon(builder, 11, 6);
    place_wonders(builder, 0, {wonder});
    unprepared(builder, 11, 0);
    return opening_tempo(*builder.Build());
  };
  Check(std::abs(isis_curia(13) - isis_curia(8) - 4.0) < 1e-9);
  // Property Fraud prepared with a safe card while waiting. Age I as in
  // fraud_fight, with the safe (2,4), also over (1,5), and (4,12) besides:
  // four safe cards, (1,5) among them once (2,4) and (2,6) are gone, so the
  // mover is hooked. It prepares Property Fraud with the line's (2,4), the
  // opponent takes (2,6), and on the mover's next turn Property Fraud
  // builds (1,5) before its main action takes (4,12), so the opponent opens
  // (burden 1.5, mover bonus 1, the unprepared Property Fraud held at 0.6
  // with Age I weight 3).
  {
    auto builder = TurnBuilder(game, 0, 1);
    builder.SetPlacement({duel::MaterialKind::kBuilding, 1}, Draft(1, 1, 5))
        .SetPlacement({duel::MaterialKind::kBuilding, 2}, Draft(1, 1, 7))
        .SetPlacement({duel::MaterialKind::kBuilding, 4}, Draft(1, 1, 9))
        .SetPlacement({duel::MaterialKind::kBuilding, 6}, Draft(1, 2, 6))
        .SetPlacement({duel::MaterialKind::kBuilding, 8},
                      {duel::Zone::kDraftPool, 1208, -1, duel::kKnownToNone,
                       0})
        .SetPlacement({duel::MaterialKind::kBuilding, 10},
                      {duel::Zone::kDraftPool, 1210, -1, duel::kKnownToNone,
                       0})
        .SetPlacement({duel::MaterialKind::kBuilding, 12}, Draft(1, 3, 9))
        .SetPlacement({duel::MaterialKind::kBuilding, 14}, Draft(1, 2, 4))
        .SetPlacement({duel::MaterialKind::kBuilding, 16}, Draft(1, 4, 12));
    unprepared(builder, 7, 0);
    Check(std::abs(opening_tempo(*builder.Build()) -
                   (2.5 + 7.5 * (1.0 - std::pow(0.6, 0.6)))) < 1e-9);
  }
  // Offering tokens lie on face-down Age II cards, at slot 12 on (2,12),
  // and go to whoever uncovers them.
  const auto offering_on_board = [](testing::DuelFixtureBuilder& builder) {
    builder.SetPlacement(
        {duel::MaterialKind::kOffering, 3},
        {duel::Zone::kBoard, 12, -1, duel::kKnownToBoth,
         static_cast<duel::MaterialFlags>(duel::MaterialFlag::kFaceUp)});
  };
  // The Sphinx (10, 8 coins) built with (3,11) reveals (2,12) and its
  // 4-offering before the extra turn; the mover takes (2,12), and after the
  // opponent's Gate (16) the token pays the 4 Ishtar costs it at space 5, so
  // the opponent opens. Without the token the mover has no coins left.
  const auto uncovered_token = [&](bool token) {
    auto builder = opening_two();
    builder.SetCoins(0, 8).SetCoins(1, 6)
        .SetPlacement({duel::MaterialKind::kBuilding, 11}, Draft(2, 3, 11))
        .SetPlacement({duel::MaterialKind::kBuilding, 13},
                      {duel::Zone::kDraftPool, 2212, -1, duel::kKnownToNone,
                       0});
    if (token) offering_on_board(builder);
    place_wonders(builder, 0, {10});
    in_pantheon(builder, 16, 1);
    in_pantheon(builder, 2, 5);
    return opening_tempo(*builder.Build());
  };
  Check(std::abs(uncovered_token(true) - uncovered_token(false) - 4.0) <
        1e-9);
  // Zeus (9) may discard any card that reveals nothing, the face-down ones
  // included, and an offering on a discarded card goes to its player. The
  // hidden (2,2) and (2,12) lie under (3,3) and (3,11) alone, and either
  // discard leaves one safe card; only (2,12) carries the 4-offering, which
  // brings Ishtar at space 4 from 5 down to the 1 coin left after Zeus.
  const auto zeus_token = [&](bool token) {
    auto builder = TurnBuilder(game, 0, 2);
    builder.SetCoins(0, 4).SetCoins(1, 0)
        .SetPlacement({duel::MaterialKind::kBuilding, 1}, Draft(2, 3, 3))
        .SetPlacement({duel::MaterialKind::kBuilding, 3}, Draft(2, 3, 11))
        .SetPlacement({duel::MaterialKind::kBuilding, 5},
                      {duel::Zone::kDraftPool, 2202, -1, duel::kKnownToNone,
                       0})
        .SetPlacement({duel::MaterialKind::kBuilding, 7},
                      {duel::Zone::kDraftPool, 2212, -1, duel::kKnownToNone,
                       0});
    if (token) offering_on_board(builder);
    in_pantheon(builder, 9, 6);
    in_pantheon(builder, 2, 4);
    return opening_tempo(*builder.Build());
  };
  Check(std::abs(zeus_token(true) - zeus_token(false) - 4.0) < 1e-9);
  // The seventh wonder removes the last unbuilt one for good: after the
  // mover's Piraeus (7) and the opponent's Anubis (10), the freed slot does
  // not bring back the opponent's wonder 8, and after the mover's Enki the
  // opponent opens, as with a plain pass (Ishtar) instead of Anubis.
  const auto seventh = [&](int divinity) {
    auto builder = opening_two();
    builder.SetCoins(0, 7).SetCoins(1, 7)
        .SetPlacement({duel::MaterialKind::kBuilding, 24}, Owned(1, 0, true))
        .SetPlacement({duel::MaterialKind::kBuilding, 4}, Owned(2, 1, true))
        .SetPlacement({duel::MaterialKind::kBuilding, 27}, Owned(3, 1, true))
        .SetPlacement({duel::MaterialKind::kBuilding, 28}, Owned(4, 1, true));
    place_wonders(builder, 0, {1, 2, 3}, true);
    place_wonders(builder, 1, {5, 6, 9}, true);
    builder.SetPlacement({duel::MaterialKind::kWonder, 7}, Owned(4, 0))
        .SetPlacement({duel::MaterialKind::kWonder, 8}, Owned(8, 1));
    in_pantheon(builder, divinity, 1);
    in_pantheon(builder, 1, 6);
    return opening_tempo(*builder.Build());
  };
  Check(seventh(10) == seventh(2));
  Check(seventh(10) > 0);

  // Astarte coins pay for cards like treasury coins.
  const auto astarte = [&](int astarte_coins) {
    auto builder = TurnBuilder(game, 0, 1);
    builder.SetCoins(0, 0)
        .SetAstarteCoins(0, astarte_coins)
        .SetPlacement({duel::MaterialKind::kDivinity, 4}, Owned(1, 0, false))
        .SetPlacement({duel::MaterialKind::kBuilding, 2}, Draft(1, 5, 1));
    return builder.Build();
  };
  Check(evaluator.EvaluateState(*astarte(7), 0).card_access >
        evaluator.EvaluateState(*astarte(0), 0).card_access);
}

void CheckNear(
    double value, double expected,
    std::source_location location = std::source_location::current()) {
  Check(std::abs(value - expected) < 1e-9, location);
}

// A Strategist fixture's player turn needs an available card: building 1,
// free for both players, in the structure of `age`.
std::unique_ptr<duel::DuelState> WithFreeCard(
    testing::DuelFixtureBuilder builder, int age) {
  const std::array<duel::MaterialPlacement, 3> slot{
      Draft(1, 5, 1), Draft(2, 5, 5), Draft(3, 7, 6)};
  builder.SetPlacement({duel::MaterialKind::kBuilding, 1}, slot[age - 1]);
  return builder.Build();
}

// The evaluation of a fixture from player 0, checked against player 1's.
duel::EvaluationBreakdown EvaluateBothSides(
    const duel::StrategistEvaluator& evaluator,
    const duel::DuelState& state) {
  const duel::EvaluationBreakdown value = evaluator.EvaluateState(state, 0);
  CheckOpposite(value, evaluator.EvaluateState(state, 1));
  return value;
}

// Coins only need to be enough: a coin is worth 0.55, 0.5 and 0.2 in Ages
// I, II and III up to 7 coins, 0.3, 0.3 and 0.1 for the next 8 and 0.08
// beyond 15 (v8 had tiers of 10 and 10). Nobody produces anything and the
// one card is free, so the economy term is the mover's coin value against
// an opponent without coins.
void CheckStrategistCoinTiers(
    const std::shared_ptr<const open_spiel::Game>& game) {
  const duel::StrategistEvaluator evaluator;
  const auto economy = [&](int age, int coins) {
    auto builder = TurnBuilder(game, 0, age);
    builder.SetCoins(0, coins).SetCoins(1, 0);
    return EvaluateBothSides(evaluator, *WithFreeCard(builder, age)).economy;
  };
  constexpr std::array<int, 4> kCoins{7, 8, 15, 16};
  constexpr std::array<std::array<double, 4>, 3> kValue{{
      {3.85, 4.15, 6.25, 6.33},
      {3.5, 3.8, 5.9, 5.98},
      {1.4, 1.5, 2.2, 2.28},
  }};
  for (int age = 1; age <= 3; ++age) {
    for (std::size_t index = 0; index < kCoins.size(); ++index) {
      CheckNear(economy(age, kCoins[index]), kValue[age - 1][index]);
    }
  }
}

// Resource coverage by unit of production: 3.0/1.8/0.6 for the first,
// second and third unit of a raw material and 3.5/1.0 for a manufactured
// good in Age I, 2.0/1.2/0.5 and 2.5/0.6 in Age II, 0.4/0.2/0.1 and
// 0.5/0.1 in Age III (v8: 2.5/1.2/0.4, 3.0/0.8, 1.5/0.8/0.3, 2.0/0.5).
// Resource denial: each resource the opponent neither produces nor buys at
// a fixed price is worth 0.8, 0.6 and 0.2 by age for one printed unit and
// half as much again for a second; an opponent's single unit leaves 0.3 of
// that, two leave nothing (v8 had no denial). Each yellow card owned adds
// 2.4, 1.6 and 0.6 by age for the coin it adds to every later discard (v11
// had none). Nobody has coins and the one card is free, so the economy term
// is production, denial and that discard value alone.
void CheckStrategistResources(
    const std::shared_ptr<const open_spiel::Game>& game) {
  const duel::StrategistEvaluator evaluator;
  const auto economy = [&](int age, std::initializer_list<int> own,
                           std::initializer_list<int> theirs) {
    auto builder = TurnBuilder(game, 0, age);
    builder.SetCoins(0, 0).SetCoins(1, 0);
    for (const auto& [player, ids] :
         {std::pair{0, own}, std::pair{1, theirs}}) {
      int position = 1;
      for (int id : ids) {
        builder.SetPlacement(
            {duel::MaterialKind::kBuilding, static_cast<std::int16_t>(id)},
            Owned(position++, player, true));
      }
    }
    return EvaluateBothSides(evaluator, *WithFreeCard(builder, age)).economy;
  };
  // Clay (buildings 3 and 6 one unit each, 26 two), against nothing.
  CheckNear(economy(1, {3}, {}), 3.0 + 0.8);
  CheckNear(economy(2, {3}, {}), 2.0 + 0.6);
  CheckNear(economy(3, {3}, {}), 0.4 + 0.2);
  CheckNear(economy(1, {3, 6}, {}), 3.0 + 1.8 + 1.5 * 0.8);
  CheckNear(economy(1, {3, 26}, {}), 3.0 + 1.8 + 0.6 + 1.5 * 0.8);
  // Papyrus (8) and glass (7 and 27).
  CheckNear(economy(1, {8}, {}), 3.5 + 0.8);
  CheckNear(economy(2, {7, 27}, {}), 2.5 + 0.6 + 1.5 * 0.6);
  CheckNear(economy(3, {7}, {}), 0.5 + 0.2);
  // A resource choice (yellow 40: clay, wood or stone) covers half a unit
  // of each and denies nothing: only printed production raises the
  // opponent's price.
  CheckNear(economy(1, {40}, {}), 3 * 0.5 * 3.0 + 2.4);
  CheckNear(economy(2, {40}, {}), 3 * 0.5 * 2.0 + 1.6);
  CheckNear(economy(3, {40}, {}), 3 * 0.5 * 0.4 + 0.6);
  // Two clay against the opponent's one: the opponent's unit leaves 0.3 of
  // the need, and the mover's two leave the opponent nothing to deny.
  CheckNear(economy(2, {26}, {3}), 2.0 + 1.2 + 0.6 * 0.3 * 1.5 - 2.0);
  // An opponent buying clay at a fixed price (yellow 19, worth 1.0 to it
  // without clay production) is not denied.
  CheckNear(economy(1, {3}, {19}), 3.0 - 1.0 - 2.4);
  // Half a unit from the opponent's choice still leaves the whole need.
  CheckNear(economy(1, {3}, {40}), 3.0 + 0.8 - 3 * 0.5 * 3.0 - 2.4);
}

// A wonder's buildability fades by 0.1 per coin still missing, down to 0.3
// (v8: 1, 0.6 within 4 coins, else 0.3). The mover's Pyramids (1) are worth
// 0.6 per victory point, 5.4, and cost 8 coins of trade (three stone and a
// papyrus at 2 each).
void CheckStrategistWonderBuildability(
    const std::shared_ptr<const open_spiel::Game>& game) {
  const duel::StrategistEvaluator evaluator;
  const auto wonders = [&](int coins) {
    auto builder = TurnBuilder(game, 0, 1);
    builder.SetCoins(0, coins).SetCoins(1, 0).SetPlacement(
        {duel::MaterialKind::kWonder, 1}, Owned(1, 0));
    return EvaluateBothSides(evaluator, *WithFreeCard(builder, 1)).wonders;
  };
  CheckNear(wonders(8), 5.4);
  CheckNear(wonders(7), 5.4 * 0.9);
  CheckNear(wonders(3), 5.4 * 0.5);
  CheckNear(wonders(2), 5.4 * 0.4);
  CheckNear(wonders(1), 5.4 * 0.3);
  CheckNear(wonders(0), 5.4 * 0.3);
}

// Senate. A controlled chamber is worth 1 in every age (v8: 2.5, 2.0 and
// 1.0) besides 0.35 per cube of margin. A decree held by a lead of a single
// cube counts half in Ages I and II (v8: always whole). A politician card
// is worth 0.9 per Senate action (v8: 1.4).
void CheckStrategistSenate(
    const std::shared_ptr<const open_spiel::Game>& game) {
  const duel::StrategistEvaluator evaluator;
  const auto politics = [&](int age, std::uint8_t own, std::uint8_t theirs,
                            bool decree) {
    auto builder = TurnBuilder(game, 0, age);
    builder.SetSenate(0, {own, 0, 0, 0, 0, 0}, 12 - own)
        .SetSenate(1, {theirs, 0, 0, 0, 0, 0}, 12 - theirs);
    if (decree) {
      // Decree 13 (3.5, 2.5 and 1.5 by age) in chamber 1.
      builder.SetPlacement(
          {duel::MaterialKind::kDecree, 13},
          {duel::Zone::kBoard, 11, -1, duel::kKnownToBoth,
           static_cast<duel::MaterialFlags>(duel::MaterialFlag::kFaceUp)});
    }
    return EvaluateBothSides(evaluator, *WithFreeCard(builder, age)).politics;
  };
  for (int age = 1; age <= 3; ++age) {
    CheckNear(politics(age, 1, 0, false), 0.35 + 1.0 + 0.35);
  }
  CheckNear(politics(1, 1, 0, true), 1.7 + 0.5 * 3.5);
  CheckNear(politics(2, 1, 0, true), 1.7 + 0.5 * 2.5);
  CheckNear(politics(3, 1, 0, true), 1.7 + 1.5);
  CheckNear(politics(1, 2, 0, true), 0.7 + 1.0 + 0.7 + 3.5);
  CheckNear(politics(2, 2, 1, true), 1.7 + 0.5 * 2.5);

  // The mover's only card, a free politician (74), is its card access, at
  // 0.35: one Senate action without blue cards, two with two (21 and 22).
  const auto card_access = [&](int blue) {
    auto builder = TurnBuilder(game, 0, 2);
    builder.SetPlacement({duel::MaterialKind::kBuilding, 74}, Draft(2, 5, 5));
    for (int index = 0; index < blue; ++index) {
      builder.SetPlacement({duel::MaterialKind::kBuilding,
                            static_cast<std::int16_t>(21 + index)},
                           Owned(index + 1, 0, true));
    }
    return EvaluateBothSides(evaluator, *builder.Build()).card_access;
  };
  CheckNear(card_access(0), 0.35 * 0.9);
  CheckNear(card_access(2), 0.35 * 0.9 * 2);

  // Decree 12 (counts as two more blue cards: two Senate actions without
  // blue) in chamber 1: held by a single cube in Ages I and II, only half
  // its extra action counts (v11: all of it).
  const auto decree12 = [&](int age, std::uint8_t own) {
    auto builder = TurnBuilder(game, 0, age);
    builder.SetSenate(0, {own, 0, 0, 0, 0, 0}, 12 - own)
        .SetSenate(1, {0, 0, 0, 0, 0, 0}, 12)
        .SetPlacement(
            {duel::MaterialKind::kDecree, 12},
            {duel::Zone::kBoard, 11, -1, duel::kKnownToBoth,
             static_cast<duel::MaterialFlags>(duel::MaterialFlag::kFaceUp)})
        .SetPlacement({duel::MaterialKind::kBuilding, 74},
                      age == 2 ? Draft(2, 5, 5) : Draft(3, 7, 6));
    return EvaluateBothSides(evaluator, *builder.Build()).card_access;
  };
  CheckNear(decree12(2, 1), 0.35 * 0.9 * 1.5);
  CheckNear(decree12(2, 2), 0.35 * 0.9 * 2);
  CheckNear(decree12(3, 1), 0.35 * 0.9 * 2);
}

// Every conspiracy owned is worth 2.5 for good, triggered or not (v8:
// nothing once triggered); an untriggered one adds its potential, at 0.6
// until prepared. A conspirator card is worth 3.5 (v8: 2.5). Without a
// target yet, Expropriation, Swindle, Foreclosure and Sabotage keep 0.8,
// 0.6 and 0.3 of their potential by age (v11: a flat 0.5 or 0.3).
void CheckStrategistConspiracies(
    const std::shared_ptr<const open_spiel::Game>& game) {
  const duel::StrategistEvaluator evaluator;
  const auto conspiracy = [&](const testing::DuelFixtureBuilder& builder) {
    return EvaluateBothSides(evaluator, *WithFreeCard(builder, 2)).conspiracy;
  };
  const auto triggered = [](int position, open_spiel::Player owner) {
    return duel::MaterialPlacement{
        duel::Zone::kPlayerArea, static_cast<std::int16_t>(position),
        static_cast<std::int8_t>(owner), duel::kKnownToBoth,
        static_cast<duel::MaterialFlags>(
            static_cast<duel::MaterialFlags>(duel::MaterialFlag::kFaceUp) |
            static_cast<duel::MaterialFlags>(duel::MaterialFlag::kTriggered))};
  };
  {
    // Obscurantism (5) and Swindle (4), triggered.
    auto builder = TurnBuilder(game, 0, 2);
    builder.SetPlacement({duel::MaterialKind::kConspiracy, 5}, triggered(1, 0));
    CheckNear(conspiracy(builder), 2.5);
    builder.SetPlacement({duel::MaterialKind::kConspiracy, 4}, triggered(2, 0));
    CheckNear(conspiracy(builder), 5.0);
    builder.SetPlacement({duel::MaterialKind::kConspiracy, 4}, triggered(1, 1));
    CheckNear(conspiracy(builder), 0.0);
  }
  {
    // Obscurantism's potential is 1.5.
    auto builder = TurnBuilder(game, 0, 2);
    builder.SetPlacement(
        {duel::MaterialKind::kConspiracy, 5},
        {duel::Zone::kPlayerArea, 1, 0, duel::KnownToPlayer(0), 0});
    CheckNear(conspiracy(builder), 2.5 + 0.6 * 1.5);
    builder
        .SetPlacement(
            {duel::MaterialKind::kConspiracy, 5},
            {duel::Zone::kPlayerArea, 1, 0, duel::KnownToPlayer(0),
             static_cast<duel::MaterialFlags>(duel::MaterialFlag::kPrepared)})
        .SetPlacement(
            {duel::MaterialKind::kBuilding, 91},
            {duel::Zone::kConspiracyFoundation, 1, 0, duel::kKnownToBoth,
             static_cast<duel::MaterialFlags>(duel::MaterialFlag::kFaceUp)});
    CheckNear(conspiracy(builder), 2.5 + 1.5);
  }

  {
    // Expropriation (3, potential 2.5) against no blue card and Sabotage
    // (16, potential 2.0) against no built wonder, unprepared.
    constexpr std::array<double, 3> kShare{0.8, 0.6, 0.3};
    for (int age = 1; age <= 3; ++age) {
      for (const auto& [id, potential] :
           {std::pair{3, 2.5}, std::pair{16, 2.0}}) {
        auto builder = TurnBuilder(game, 0, age);
        builder.SetPlacement(
            {duel::MaterialKind::kConspiracy, static_cast<std::int16_t>(id)},
            {duel::Zone::kPlayerArea, 1, 0, duel::KnownToPlayer(0), 0});
        CheckNear(EvaluateBothSides(evaluator, *WithFreeCard(builder, age))
                      .conspiracy,
                  2.5 + 0.6 * potential * kShare[age - 1]);
      }
    }
  }

  // The mover's only card, a free conspirator (81), is its card access.
  auto builder = TurnBuilder(game, 0, 2);
  builder.SetPlacement({duel::MaterialKind::kBuilding, 81}, Draft(2, 5, 5));
  CheckNear(EvaluateBothSides(evaluator, *builder.Build()).card_access,
            0.35 * 3.5);
}

// Curia Julia (13) triggers an owned unprepared conspiracy: its effect is
// 2 plus the best such conspiracy's 0.4 x potential + 1, or plus 1 with none
// owned (v11: a flat 5). Extortion (1, potential 6) raises it by 2.4; once
// prepared, it no longer counts.
void CheckStrategistCuriaJulia(
    const std::shared_ptr<const open_spiel::Game>& game) {
  const duel::StrategistEvaluator evaluator;
  const auto wonders = [&](std::optional<duel::MaterialFlags> extortion) {
    auto builder = TurnBuilder(game, 0, 2);
    builder.SetPlacement({duel::MaterialKind::kWonder, 13}, Owned(1, 0));
    if (extortion) {
      builder.SetPlacement(
          {duel::MaterialKind::kConspiracy, 1},
          {duel::Zone::kPlayerArea, 1, 0, duel::KnownToPlayer(0), *extortion});
    }
    return EvaluateBothSides(evaluator, *WithFreeCard(builder, 2)).wonders;
  };
  const double none = wonders(std::nullopt);
  CheckNear(wonders(0) - none, 2.4);
  CheckNear(
      wonders(static_cast<duel::MaterialFlags>(duel::MaterialFlag::kPrepared)),
      none);
  CheckNear(none, 3.0 + 0.6 * generated::kWonders[12].item.victory_points);
}

// Ra (12) takes the opponent's best unbuilt wonder: it is worth that
// wonder's effect and 0.6 per victory point, plus 1.5 for a play-again
// (v11: a flat 5), or 0.5 with nothing to take. The opponent cannot afford
// the Pantheon, so the term is the mover's Ra alone, net of a quarter of its
// cost.
void CheckStrategistRa(const std::shared_ptr<const open_spiel::Game>& game) {
  const duel::StrategistEvaluator evaluator;
  const auto pantheon = [&](std::optional<int> wonder) {
    auto builder = TurnBuilder(game, 0, 2);
    builder.SetCoins(1, 0).SetPlacement(
        {duel::MaterialKind::kDivinity, 12},
        {duel::Zone::kPantheon, 1, -1, duel::kKnownToBoth,
         static_cast<duel::MaterialFlags>(duel::MaterialFlag::kFaceUp)});
    if (wonder) {
      builder.SetPlacement(
          {duel::MaterialKind::kWonder, static_cast<std::int16_t>(*wonder)},
          Owned(1, 1));
    }
    return EvaluateBothSides(evaluator, *WithFreeCard(builder, 2)).pantheon;
  };
  const auto points = [](int wonder) {
    return 0.6 * generated::kWonders[wonder - 1].item.victory_points;
  };
  // Ra's cost leaves nothing of 0.5: without a wonder to take, no value.
  CheckNear(pantheon(std::nullopt), 0.0);
  const double pyramids = pantheon(1);
  Check(pyramids > 0);
  CheckNear(pantheon(4) - pyramids, 6.0 + points(4) + 1.5 - points(1));
  CheckNear(pantheon(10) - pyramids, points(10) + 1.5 - points(1));
}

// Military defence (v10). The military threat follows the attacker's push
// sources: denying its red card lowers it, its unbuilt shield wonder and
// the Gate with Mars on top of its deck raise it, Minerva on its path
// lowers it (v9 gave every player a flat pace per age). An opponent's
// military threat discounts one's own routes. Neptune spends the token on
// the mover's own side, the one the opponent would win, and keeps its own
// target.
void CheckStrategistMilitaryDefence(
    const std::shared_ptr<const open_spiel::Game>& game) {
  const duel::StrategistEvaluator evaluator;
  const auto routes = [&](const testing::DuelFixtureBuilder& builder) {
    const std::unique_ptr<duel::DuelState> state = builder.Build();
    CheckOpposite(evaluator.EvaluateState(*state, 0),
                  evaluator.EvaluateState(*state, 1));
    return duel::StrategistEvaluator::RoutesForTesting(*state);
  };
  // Age III with two cards left; `attacker` is two spaces from a military
  // victory and the other player moves. The second card is Arsenal or a
  // brown card.
  for (open_spiel::Player attacker : {0, 1}) {
    const open_spiel::Player defender = 1 - attacker;
    const auto threatened = [&](bool arsenal) {
      auto builder = TurnBuilder(game, defender, 3, attacker == 0 ? 7 : -7);
      builder.SetPlacement({duel::MaterialKind::kBuilding, 1}, Draft(3, 7, 6))
          .SetPlacement({duel::MaterialKind::kBuilding,
                         static_cast<std::int16_t>(arsenal ? 48 : 2)},
                        Draft(3, 7, 8));
      return builder;
    };
    const double denied = routes(threatened(false)).military_threat[attacker];
    const double open = routes(threatened(true)).military_threat[attacker];
    Check(denied == 0.0);
    Check(open > 0.5);
    auto colossus = threatened(false);
    colossus.SetPlacement({duel::MaterialKind::kWonder, 2},
                          Owned(attacker == 0 ? 1 : 5, attacker));
    Check(routes(colossus).military_threat[attacker] > 0.3);
    // Minerva on the attacker's path costs it a turn; behind the pawn she
    // does not.
    for (int square : {8, 3}) {
      auto minerva = threatened(true);
      duel::GlobalTracks tracks;
      tracks.age = 3;
      tracks.game_start_player = 0;
      tracks.age_start_player = defender;
      tracks.conflict_position = attacker == 0 ? 7 : -7;
      tracks.minerva_position = static_cast<std::int8_t>(
          attacker == 0 ? square : -square);
      minerva.SetTracks(tracks);
      const double blocked = routes(minerva).military_threat[attacker];
      Check(square == 8 ? blocked < open : blocked == open);
    }
  }

  // The defender's science route (one symbol short, one out) counts less
  // while the attacker can win by military first.
  const auto race = [&](bool arsenal) {
    auto builder = TurnBuilder(game, 0, 3, -7);
    int position = 1;
    for (int id : {13, 14, 15, 16, 52}) {
      builder.SetPlacement(
          {duel::MaterialKind::kBuilding, static_cast<std::int16_t>(id)},
          Owned(position++, 0, true));
    }
    builder.SetPlacement({duel::MaterialKind::kBuilding, 53}, Draft(3, 7, 6))
        .SetPlacement({duel::MaterialKind::kBuilding,
                       static_cast<std::int16_t>(arsenal ? 48 : 2)},
                      Draft(3, 7, 8));
    const std::unique_ptr<duel::DuelState> state = builder.Build();
    const duel::StrategistRoutes inputs =
        duel::StrategistEvaluator::RoutesForTesting(*state);
    const double own =
        inputs.sudden_death_weight[0] * inputs.route_threat[0];
    const double other =
        inputs.sudden_death_weight[1] * inputs.route_threat[1];
    const double raced = own * (1.0 - inputs.military_threat[1]) -
                         other * (1.0 - inputs.military_threat[0]);
    const double threat = evaluator.EvaluateState(*state, 0).immediate_threat;
    CheckOpposite(evaluator.EvaluateState(*state, 0),
                  evaluator.EvaluateState(*state, 1));
    Check(inputs.route_threat[0] > 0.1);
    Check(std::abs(threat - raced) < 1e-9);
    return std::abs(threat - (own - other));
  };
  Check(race(false) < 1e-9);  // no military threat: nothing to discount
  Check(race(true) > 1.0);

  // Age II, the Gate in the Pantheon: Mars on top of its deck is a push
  // source for both players, under Minerva it is not.
  {
    const auto gate = [&](bool mars_on_top) {
      auto builder = TurnBuilder(game, 0, 2, 6);
      builder.SetPlacement({duel::MaterialKind::kBuilding, 1}, Draft(2, 5, 5))
          .SetPlacement({duel::MaterialKind::kBuilding, 48}, Draft(3, 7, 6))
          .SetPlacement(
              {duel::MaterialKind::kDivinity, 16},
              {duel::Zone::kPantheon, 1, -1, duel::kKnownToBoth,
               static_cast<duel::MaterialFlags>(
                   duel::MaterialFlag::kFaceUp)})
          .SetPlacement({duel::MaterialKind::kDivinity, 13},
                        {duel::Zone::kDeck,
                         static_cast<std::int16_t>(mars_on_top ? 52 : 51),
                         -1, duel::kKnownToNone, 0})
          .SetPlacement({duel::MaterialKind::kDivinity, 14},
                        {duel::Zone::kDeck,
                         static_cast<std::int16_t>(mars_on_top ? 51 : 52),
                         -1, duel::kKnownToNone, 0});
      return routes(builder).military_threat[0];
    };
    Check(gate(true) > gate(false));
  }

  // Neptune in Age II. Arsenal and Pretorium wait in Age III for both
  // players, so the inner tokens are within reach; the outer ones are not.
  // Either player starts the game, the pawn is level or one space towards
  // the non-starting player.
  for (open_spiel::Player start : {0, 1}) {
    for (int lead : {0, 1}) {
      for (open_spiel::Player actor : {0, 1}) {
        duel::GlobalTracks tracks;
        tracks.age = 2;
        tracks.game_start_player = start;
        tracks.age_start_player = actor;
        tracks.conflict_position = static_cast<std::int8_t>(lead);
        auto builder = TurnBuilder(game, actor, 2);
        builder.SetTracks(tracks)
            .SetSenate(0, {0, 1, 0, 0, 0, 0}, 11)
            .SetSenate(1, {0, 0, 0, 0, 1, 0}, 11)
            .SetPlacement({duel::MaterialKind::kBuilding, 1}, Draft(2, 5, 5))
            .SetPlacement({duel::MaterialKind::kBuilding, 48},
                          Draft(3, 7, 6))
            .SetPlacement({duel::MaterialKind::kBuilding, 51},
                          Draft(3, 7, 8))
            .SetPlacement(
                {duel::MaterialKind::kDivinity, 15},
                {duel::Zone::kPantheon, 1, -1, duel::kKnownToBoth,
                 static_cast<duel::MaterialFlags>(
                     duel::MaterialFlag::kFaceUp)});
        std::unique_ptr<duel::DuelState> state = builder.Build();
        state->ApplyAction(
            Action(generated::ActionKind::kActivateDivinity, {15}));
        duel::StrategistBot strategist;
        for (int step = 0; step < 2; ++step) {
          Check(state->CurrentPlayer() == actor);
          state->ApplyAction(strategist.Step(*state));
        }
        // Token index 1 (inner) lies on the start player's side: the other
        // player wins it. Index 2 lies on the other player's side.
        const auto& tokens =
            testing::DuelFixtureBuilder::Data(*state).tracks.military_tokens;
        const int own = actor == start ? 1 : 2;
        Check(tokens[own] != duel::MilitaryTokenState::kAvailable);
        Check(tokens[3 - own] == duel::MilitaryTokenState::kAvailable);
      }
    }
  }
}

void CheckStrategistBot(const duel::DuelState& turn,
                        const open_spiel::State& chance,
                        const duel::DuelState& terminal) {
  duel::StrategistBot strategist;
  Check(duel::kStrategistToken == "strategist:v1");
  Check(duel::StrategistPolicyHash() == "9c3304c33e33df49");
  Check(duel::StrategistPolicyId() != duel::GreedyPolicyId());
  Check(duel::StrategistPolicyId() != duel::OneStepPolicyId());
  CheckThrows([&] { static_cast<void>(strategist.Step(chance)); });
  CheckThrows([&] { static_cast<void>(strategist.Step(terminal)); });
  CheckThrows([&] {
    static_cast<void>(strategist.StepAllActionsVerbose(chance));
  });

  const std::string saved = turn.Serialize();
  const std::vector<open_spiel::Action> legal = turn.LegalActions();
  const auto verbose = strategist.StepVerbose(turn);
  Check(std::binary_search(legal.begin(), legal.end(), verbose.first));
  Check(strategist.Step(turn) == verbose.first);
  Check(strategist.StepVerbose(turn) == verbose);
  Check(duel::StrategistBot().StepVerbose(turn) == verbose);
  const nlohmann::json detail = nlohmann::json::parse(verbose.second);
  Check(detail.at("policy_hash") == duel::StrategistPolicyHash());
  Check(detail.at("response_policy") ==
        "strategist_canonical_world_greedy_rollout_v1");
  CheckFiniteJson(detail.at("breakdown"));
  const auto all = strategist.StepAllActionsVerbose(turn);
  Check(all.first == verbose.first);
  nlohmann::json all_detail = nlohmann::json::parse(all.second);
  Check(all_detail.at("action_preferences").size() == legal.size());
  all_detail.erase("action_preferences");
  Check(all_detail == detail);
  Check(turn.Serialize() == saved);
}

std::vector<nlohmann::json> PredictedResponses(const std::string& verbose) {
  // Keep the parsed document alive for the whole loop.
  const nlohmann::json detail = nlohmann::json::parse(verbose);
  std::vector<nlohmann::json> responses;
  for (const nlohmann::json& preference : detail.at("action_preferences")) {
    responses.push_back(preference.at("opponent_response"));
  }
  Check(!responses.empty());
  return responses;
}

// Every opening fight sent through the thread's cache gives what a fresh
// search gives, over the belief worlds of each decision of eight seeded
// games: belief worlds share fights. With verification on, every cache hit
// is checked against a fresh search, in evaluations and in whole Strategist
// decisions.
void CheckStrategistFightCache(
    const std::shared_ptr<const open_spiel::Game>& game) {
  std::vector<std::unique_ptr<duel::DuelState>> states;
  for (std::uint64_t root = 7101; root <= 7108; ++root) {
    std::uint64_t chance_seed = root;
    std::uint64_t action_seed = root + 1000000;
    std::unique_ptr<open_spiel::State> state = game->NewInitialState();
    while (!state->IsTerminal()) {
      open_spiel::Action action;
      if (state->IsChanceNode()) {
        const open_spiel::ActionsAndProbs outcomes =
            state->ChanceOutcomes();
        action = outcomes[Next(chance_seed) % outcomes.size()].first;
      } else {
        states.emplace_back(
            dynamic_cast<duel::DuelState*>(state->Clone().release()));
        const std::vector<open_spiel::Action> legal =
            state->LegalActions();
        action = legal[Next(action_seed) % legal.size()];
      }
      state->ApplyAction(action);
    }
  }
  Check(states.size() > 200);
  // The search samples worlds for the player to move and reads them from
  // both sides.
  struct World {
    std::unique_ptr<duel::DuelState> state;
    open_spiel::Player viewer;
  };
  std::vector<World> worlds;
  const duel::DuelBeliefSampler sampler;
  for (const auto& state : states) {
    for (duel::WeightedWorld& world :
         sampler.Sample(*state, state->CurrentPlayer(), 4)) {
      for (open_spiel::Player viewer = 0; viewer < 2; ++viewer) {
        worlds.push_back(
            {std::unique_ptr<duel::DuelState>(dynamic_cast<duel::DuelState*>(
                 world.state->Clone().release())),
             viewer});
      }
    }
  }
  Check(worlds.size() > 4 * states.size());
  const duel::StrategistEvaluator evaluator;
  const auto values = [&](const World& world) {
    const duel::EvaluationBreakdown value =
        evaluator.EvaluateState(*world.state, world.viewer);
    return std::array<double, 2>{value.tempo, value.Total()};
  };
  std::vector<std::array<double, 2>> fresh(worlds.size());
  for (std::size_t index = 0; index < worlds.size(); ++index) {
    std::thread worker([&] {
      Check(duel::StrategistFightCacheSizeForTesting() == 0);
      fresh[index] = values(worlds[index]);
    });
    worker.join();
  }
  std::vector<std::array<double, 2>> warm(worlds.size());
  std::size_t filed = 0;
  std::thread worker([&] {
    duel::StrategistSkipQuickFightForTesting(true);
    {
      // Every cache hit of the second pass is also checked against a fresh
      // search, which throws on a difference.
      const ScopedFightCacheVerification verification;
      for (std::size_t index = worlds.size(); index-- > 0;) {
        static_cast<void>(values(worlds[index]));
      }
      for (std::size_t index = 0; index < worlds.size(); ++index) {
        warm[index] = values(worlds[index]);
      }
    }
    filed = duel::StrategistFightCacheSizeForTesting();
  });
  worker.join();
  Check(filed > 0);
  Check(warm == fresh);

  // Whole Strategist decisions with every cache hit verified, on whichever
  // threads the search runs: the result matches the same decision searched
  // on a new thread without verification.
  Check(states.size() > 4);
  for (std::size_t index = 0; index < states.size();
       index += states.size() / 4) {
    std::pair<open_spiel::Action, std::string> verified;
    {
      const ScopedFightCacheVerification verification;
      verified = duel::StrategistBot().StepAllActionsVerbose(*states[index]);
    }
    std::pair<open_spiel::Action, std::string> reference;
    std::thread([&] {
      reference = duel::StrategistBot().StepAllActionsVerbose(*states[index]);
    }).join();
    Check(verified == reference);
  }
}

// The one-step choice of an all-actions verbose decision: the best tactical
// rank, then the highest total, then the lowest action, as the one-step
// search orders them.
open_spiel::Action OneStepChoice(const nlohmann::json& detail) {
  const nlohmann::json& preferences = detail.at("action_preferences");
  std::size_t best = 0;
  for (std::size_t index = 1; index < preferences.size(); ++index) {
    const nlohmann::json& preference = preferences.at(index);
    const nlohmann::json& current = preferences.at(best);
    const int ordinal = preference.at("tactical_rank_ordinal").get<int>();
    const int current_ordinal =
        current.at("tactical_rank_ordinal").get<int>();
    const double total = preference.at("breakdown").at("total").get<double>();
    const double current_total =
        current.at("breakdown").at("total").get<double>();
    if (ordinal > current_ordinal ||
        (ordinal == current_ordinal &&
         (total > current_total + 1e-12 ||
          (std::abs(total - current_total) <= 1e-12 &&
           preference.at("action_id").get<open_spiel::Action>() <
               current.at("action_id").get<open_spiel::Action>())))) {
      best = index;
    }
  }
  return preferences.at(best).at("action_id").get<open_spiel::Action>();
}

// The tactical rank ordinal of `action` in an all-actions verbose decision.
int RankOrdinal(const nlohmann::json& detail, open_spiel::Action action) {
  for (const nlohmann::json& preference : detail.at("action_preferences")) {
    if (preference.at("action_id").get<open_spiel::Action>() == action) {
      return preference.at("tactical_rank_ordinal").get<int>();
    }
  }
  Check(false);
  return -1;
}

// The Strategist's control period goes on through its own player's
// start-player choice. A mover that does not lead on the military track
// and discards the last Age I card chooses the Age II start player: the
// Strategist's continuation makes that choice and play goes on into Age II,
// so the predicted opponent response is an Age II action (v8 stopped at the
// choice and predicted none). OneStep's control period still stops there.
// A mover that leads leaves the choice to the opponent, where its control
// period still stops: the predicted response is that choice. Seeded random
// games give each case for each seat.
void CheckStrategistThroughStartChoice(
    const std::shared_ptr<const open_spiel::Game>& game) {
  // The predicted response to discarding the last card.
  const auto discard_response = [](const std::string& verbose) {
    const nlohmann::json detail = nlohmann::json::parse(verbose);
    nlohmann::json response;
    int discards = 0;
    for (const nlohmann::json& preference : detail.at("action_preferences")) {
      const generated::CanonicalAction* canonical = generated::DecodeAction(
          preference.at("action_id").get<open_spiel::Action>());
      Check(canonical != nullptr);
      if (canonical->kind != generated::ActionKind::kDiscardBuilding) {
        continue;
      }
      ++discards;
      response = preference.at("opponent_response");
    }
    Check(discards == 1);
    return response;
  };
  std::array<bool, 2> checked{};
  std::array<bool, 2> opponent_chooses{};
  for (std::uint64_t root = 7301; root <= 7340; ++root) {
    if (checked[0] && checked[1] && opponent_chooses[0] &&
        opponent_chooses[1]) {
      break;
    }
    std::uint64_t chance_seed = root;
    std::uint64_t action_seed = root + 1000000;
    std::unique_ptr<open_spiel::State> state = game->NewInitialState();
    while (!state->IsTerminal()) {
      if (state->IsChanceNode()) {
        const open_spiel::ActionsAndProbs outcomes =
            state->ChanceOutcomes();
        state->ApplyAction(
            outcomes[Next(chance_seed) % outcomes.size()].first);
        continue;
      }
      const auto& duel_state = dynamic_cast<const duel::DuelState&>(*state);
      const duel::DuelStateData& data =
          testing::DuelFixtureBuilder::Data(duel_state);
      const open_spiel::Player mover = state->CurrentPlayer();
      const int lead = mover == data.tracks.game_start_player
                           ? data.tracks.conflict_position
                           : -data.tracks.conflict_position;
      if (duel_state.CurrentNodeKind() == duel::NodeKind::kPlayerTurn &&
          duel_state.Age() == 1 &&
          duel::StrategistEvaluator::CurrentAgeCardsLeft(duel_state) == 1 &&
          lead <= 0 && !checked[mover]) {
        const nlohmann::json strategist = discard_response(
            duel::StrategistBot().StepAllActionsVerbose(duel_state).second);
        Check(strategist.is_number_integer());
        const generated::CanonicalAction* reply =
            generated::DecodeAction(strategist.get<open_spiel::Action>());
        Check(reply != nullptr);
        Check(reply->kind != generated::ActionKind::kSelectStartPlayer);
        Check(discard_response(
                  duel::OneStepBot().StepAllActionsVerbose(duel_state).second)
                  .is_null());
        checked[mover] = true;
        break;
      }
      if (duel_state.CurrentNodeKind() == duel::NodeKind::kPlayerTurn &&
          duel_state.Age() == 1 &&
          duel::StrategistEvaluator::CurrentAgeCardsLeft(duel_state) == 1 &&
          lead > 0 && !opponent_chooses[mover]) {
        const nlohmann::json strategist = discard_response(
            duel::StrategistBot().StepAllActionsVerbose(duel_state).second);
        Check(strategist.is_number_integer());
        const generated::CanonicalAction* reply =
            generated::DecodeAction(strategist.get<open_spiel::Action>());
        Check(reply != nullptr);
        Check(reply->kind == generated::ActionKind::kSelectStartPlayer);
        opponent_chooses[mover] = true;
        break;
      }
      const std::vector<open_spiel::Action> legal = state->LegalActions();
      state->ApplyAction(legal[Next(action_seed) % legal.size()]);
    }
  }
  Check(checked[0] && checked[1]);
  Check(opponent_chooses[0] && opponent_chooses[1]);
}

// With at most six cards left in Age I or Age III, the Strategist searches
// every root action to the end of the age (alpha-beta over eight belief
// worlds); with seven or more left, or in Age II, it does not (v8 never
// did). The decision is the action of the best search total if that lies
// in the one-step choice's tactical rank, else the one-step choice, which
// also stands when the search reaches its node cap. The Strategist decides
// every player turn with at most seven cards left in each age of three
// seeded random games, chosen so that the search changes some decisions of
// each seat in Ages I and III, and two single decisions of other seeded
// games: one where the search reaches the node cap, one where the best
// total lies outside the one-step choice's rank. The changed decisions and
// the two special ones are pinned.
void CheckStrategistEndOfAgeSearch(
    const std::shared_ptr<const open_spiel::Game>& game) {
  // A decision: root, decision node counted from the game's start, and the
  // action played.
  struct Pin {
    std::uint64_t root;
    int decision;
    open_spiel::Action action;
    bool operator==(const Pin&) const = default;
  };
  std::vector<Pin> changed_decisions;
  std::vector<Pin> capped;
  std::vector<Pin> outside_rank;
  // Decisions searched and decisions changed, by age and seat.
  std::array<std::array<int, 2>, 4> searched{};
  std::array<std::array<int, 2>, 4> changed{};
  std::array<int, 4> unsearched{};
  // Whole games (decision 0), or a single decision of a game.
  struct Seeded {
    std::uint64_t root;
    int decision;
  };
  for (const auto [root, only] : {Seeded{7401, 0}, Seeded{7402, 0},
                                  Seeded{7403, 37}, Seeded{7404, 120},
                                  Seeded{7406, 0}}) {
    std::uint64_t chance_seed = root;
    std::uint64_t action_seed = root + 1000000;
    std::unique_ptr<open_spiel::State> state = game->NewInitialState();
    for (int decision = 0; !state->IsTerminal() &&
                           (only == 0 || decision < only);) {
      if (state->IsChanceNode()) {
        const open_spiel::ActionsAndProbs outcomes =
            state->ChanceOutcomes();
        state->ApplyAction(
            outcomes[Next(chance_seed) % outcomes.size()].first);
        continue;
      }
      ++decision;
      const auto& duel_state = dynamic_cast<const duel::DuelState&>(*state);
      const std::vector<open_spiel::Action> legal = state->LegalActions();
      const int age = duel_state.Age();
      const int left =
          duel::StrategistEvaluator::CurrentAgeCardsLeft(duel_state);
      if (duel_state.CurrentNodeKind() == duel::NodeKind::kPlayerTurn &&
          legal.size() >= 2 && age >= 1 && left <= 7 &&
          (only == 0 || decision == only)) {
        const open_spiel::Player mover = state->CurrentPlayer();
        const std::size_t before =
            duel::StrategistEndOfAgeSearchesForTesting();
        const auto verbose =
            duel::StrategistBot().StepAllActionsVerbose(duel_state);
        const std::size_t searches =
            duel::StrategistEndOfAgeSearchesForTesting() - before;
        const bool expected = age != 2 && left <= 6;
        Check(searches == (expected ? 1 : 0));
        const nlohmann::json detail = nlohmann::json::parse(verbose.second);
        const open_spiel::Action choice = OneStepChoice(detail);
        const auto totals =
            duel::StrategistEndOfAgeTotalsForTesting(duel_state);
        if (searches == 0) {
          ++unsearched[age];
          Check(verbose.first == choice);
          Check(!totals);
        } else if (!totals) {
          ++searched[age][mover];
          capped.push_back({root, decision, verbose.first});
          Check(verbose.first == choice);
        } else {
          ++searched[age][mover];
          Check(totals->size() == legal.size());
          std::size_t best = 0;
          for (std::size_t index = 0; index < totals->size(); ++index) {
            Check((*totals)[index].first == legal[index]);
            if ((*totals)[index].second > (*totals)[best].second + 1e-12) {
              best = index;
            }
          }
          const bool same_rank = RankOrdinal(detail, legal[best]) ==
                                 RankOrdinal(detail, choice);
          Check(verbose.first == (same_rank ? legal[best] : choice));
          if (!same_rank) {
            outside_rank.push_back({root, decision, verbose.first});
          }
          if (verbose.first != choice) {
            ++changed[age][mover];
            changed_decisions.push_back({root, decision, verbose.first});
            // A node cap of one stops the search: the one-step choice.
            duel::StrategistEndOfAgeNodeCapForTesting(1);
            Check(!duel::StrategistEndOfAgeTotalsForTesting(duel_state));
            Check(duel::StrategistBot().Step(duel_state) == choice);
            duel::StrategistEndOfAgeNodeCapForTesting(0);
            Check(duel::StrategistBot().Step(duel_state) == verbose.first);
          }
        }
      }
      state->ApplyAction(legal[Next(action_seed) % legal.size()]);
    }
  }
  for (int age : {1, 3}) {
    Check(unsearched[age] > 0);
    for (open_spiel::Player mover = 0; mover < 2; ++mover) {
      Check(searched[age][mover] > 0);
      Check(changed[age][mover] > 0);
    }
  }
  Check(unsearched[2] > 0);
  Check(searched[2] == (std::array<int, 2>{}));
  Check(changed_decisions == (std::vector<Pin>{{7401, 37, 118},
                                               {7401, 107, 106},
                                               {7402, 38, 123},
                                               {7402, 39, 123},
                                               {7402, 41, 123},
                                               {7402, 43, 102},
                                               {7402, 44, 131},
                                               {7402, 116, 168},
                                               {7402, 117, 82}}));
  Check(capped == (std::vector<Pin>{{7403, 37, 94}}));
  Check(outside_rank == (std::vector<Pin>{{7404, 120, 158}}));
}

// The end-of-age value of `state` for `root`: the root player maximizes
// and the opponent minimizes the Strategist's total for the root player at
// the end of `age` (the start-player choice after Age I, the game's end
// after Age III). The fixtures it reads have neither chance nor
// sub-decisions.
double EndOfAgeMinimax(const duel::StrategistEvaluator& evaluator,
                       const duel::DuelState& state, open_spiel::Player root,
                       int age) {
  if (state.IsTerminal() || state.Age() != age ||
      state.CurrentNodeKind() == duel::NodeKind::kSelectStartPlayer) {
    return evaluator.EvaluateState(state, root).Total();
  }
  Check(state.CurrentNodeKind() == duel::NodeKind::kPlayerTurn);
  const bool maximize = state.CurrentPlayer() == root;
  double best = maximize ? -std::numeric_limits<double>::infinity()
                         : std::numeric_limits<double>::infinity();
  for (const open_spiel::Action action : state.LegalActions()) {
    const std::unique_ptr<open_spiel::State> child = state.Child(action);
    const double value = EndOfAgeMinimax(
        evaluator, dynamic_cast<const duel::DuelState&>(*child), root, age);
    best = maximize ? std::max(best, value) : std::min(best, value);
  }
  return best;
}

// The end-of-age search's totals are the minimax values of the root
// actions, in fixtures whose every belief world is the same: three face-up
// cards left, all available, in Age I (the search stops at the Age II
// start-player choice) and in Age III (the last card ends the game). The
// Strategist then plays the best total within the one-step choice's
// tactical rank. Chance inside the search follows the policy's salts. The
// search starts with six cards of the age left in Age I or Age III, face up
// or down, and not with seven, nor in Age II.
void CheckStrategistEndOfAgeTotals(
    const std::shared_ptr<const open_spiel::Game>& game) {
  const duel::StrategistEvaluator evaluator;
  const auto check_totals = [&](const duel::DuelState& state) {
    const std::optional<std::vector<std::pair<open_spiel::Action, double>>>
        totals = duel::StrategistEndOfAgeTotalsForTesting(state);
    Check(totals.has_value());
    const std::vector<open_spiel::Action> legal = state.LegalActions();
    Check(totals->size() == legal.size());
    std::set<double> distinct;
    std::size_t best = 0;
    for (std::size_t index = 0; index < legal.size(); ++index) {
      const auto [action, total] = (*totals)[index];
      Check(action == legal[index]);
      const std::unique_ptr<open_spiel::State> child = state.Child(action);
      const double value = EndOfAgeMinimax(
          evaluator, dynamic_cast<const duel::DuelState&>(*child),
          state.CurrentPlayer(), state.Age());
      // Equal worlds of equal weight sum to the value, up to rounding.
      Check(std::abs(total - value) <= 1e-9 * std::max(1.0, std::abs(value)));
      distinct.insert(value);
      if (total > (*totals)[best].second + 1e-12) best = index;
    }
    // The values tell the root actions apart.
    Check(distinct.size() > 2);
    const auto verbose = duel::StrategistBot().StepAllActionsVerbose(state);
    const nlohmann::json detail = nlohmann::json::parse(verbose.second);
    const open_spiel::Action choice = OneStepChoice(detail);
    Check(verbose.first == (RankOrdinal(detail, legal[best]) ==
                                    RankOrdinal(detail, choice)
                                ? legal[best]
                                : choice));
  };
  {
    auto builder = TurnBuilder(game, 0, 1);
    // Free cards: a shield, 4 coins and 3 victory points. Whoever trails on
    // the military track chooses the Age II start player.
    for (const auto& [id, column] : {std::pair{12, 1}, {17, 3}, {21, 5}}) {
      builder.SetPlacement(
          {duel::MaterialKind::kBuilding, static_cast<std::int16_t>(id)},
          Draft(1, 5, column));
    }
    check_totals(*builder.Build());
  }
  {
    auto builder = TurnBuilder(game, 0, 3);
    // Blue cards of 7, 6 and 5 victory points.
    for (const auto& [id, column] : {std::pair{61, 5}, {62, 7}, {66, 9}}) {
      builder.SetPlacement(
          {duel::MaterialKind::kBuilding, static_cast<std::int16_t>(id)},
          Draft(3, 6, column));
    }
    check_totals(*builder.Build());
  }

  // Chance inside the search: the mover's Great Library (wonder 6) draws
  // progress tokens from the box, one sample per path from the policy's
  // salts, at the root and deeper in the tree. With yellow cards of 3
  // victory points left, building the wonder can beat building a card, so
  // its draws reach the totals, which are pinned: they change with the root
  // salts and with the deeper ones.
  {
    auto builder = TurnBuilder(game, 0, 3);
    for (const auto& [id, column] : {std::pair{56, 5}, {57, 7}, {58, 9}}) {
      builder.SetPlacement(
          {duel::MaterialKind::kBuilding, static_cast<std::int16_t>(id)},
          Draft(3, 6, column));
    }
    builder.SetPlacement({duel::MaterialKind::kWonder, 6}, Owned(1, 0));
    // Five progress tokens on the board leave ten in the box.
    for (std::int16_t id = 1; id <= 5; ++id) {
      builder.SetPlacement(
          {duel::MaterialKind::kProgress, id},
          {duel::Zone::kBoard, id, -1, duel::kKnownToBoth,
           static_cast<duel::MaterialFlags>(duel::MaterialFlag::kFaceUp)});
    }
    const auto totals =
        duel::StrategistEndOfAgeTotalsForTesting(*builder.Build());
    const std::vector<std::pair<open_spiel::Action, double>> pinned{
        {73, 5.98},        {74, 100008.26},   {75, 5.98},
        {164, 100005.08},  {165, 100007.02},  {166, 5.9},
        {1085, 100002.32}, {1101, 100002.66}, {1117, 100006.2}};
    Check(totals.has_value() && totals->size() == pinned.size());
    for (std::size_t index = 0; index < pinned.size(); ++index) {
      Check((*totals)[index].first == pinned[index].first);
      CheckNear((*totals)[index].second, pinned[index].second);
    }
  }
  // Cards of the age left in its structure: some face up and two or three
  // face down, each row of a real layout. Returns the end-of-age searches
  // started there.
  const auto window = [&](int age, int hidden) {
    using Slots = std::vector<std::pair<int, int>>;
    const std::array<Slots, 3> face_up{{{{5, 1}, {5, 3}, {5, 5}, {5, 7}},
                                        {{5, 5}, {5, 7}, {5, 9}},
                                        {{7, 6}, {7, 8}, {5, 4}, {5, 10}}}};
    const std::array<Slots, 3> face_down{{{{4, 2}, {4, 4}, {4, 6}},
                                          {{4, 4}, {4, 6}, {4, 8}},
                                          {{6, 5}, {6, 7}, {6, 9}}}};
    auto builder = TurnBuilder(game, 0, age);
    std::int16_t id = age == 1 ? 1 : age == 2 ? 24 : 47;
    for (const auto& [row, column] : face_up[age - 1]) {
      builder.SetPlacement({duel::MaterialKind::kBuilding, id++},
                           Draft(age, row, column));
    }
    for (int index = 0; index < hidden; ++index) {
      const auto [row, column] = face_down[age - 1][index];
      builder.SetPlacement(
          {duel::MaterialKind::kBuilding, id++},
          {duel::Zone::kDraftPool,
           static_cast<std::int16_t>(age * 1000 + row * 100 + column), -1,
           duel::kKnownToNone, 0});
    }
    const std::unique_ptr<duel::DuelState> state = builder.Build();
    Check(duel::StrategistEvaluator::CurrentAgeCardsLeft(*state) ==
          static_cast<int>(face_up[age - 1].size()) + hidden);
    const std::size_t before = duel::StrategistEndOfAgeSearchesForTesting();
    static_cast<void>(duel::StrategistEndOfAgeTotalsForTesting(*state));
    return duel::StrategistEndOfAgeSearchesForTesting() - before;
  };
  // The node cap of one stops each search at once.
  duel::StrategistEndOfAgeNodeCapForTesting(1);
  for (const int age : {1, 3}) {
    Check(window(age, 3) == 0);  // seven cards
    Check(window(age, 2) == 1);  // six cards
  }
  Check(window(2, 3) == 0);  // six cards in Age II
  duel::StrategistEndOfAgeNodeCapForTesting(0);
}

// The exact opening-fight cache as decisions use it, quick fights filed
// too, with every cache hit checked against a fresh search. Belief worlds
// of each decision of eight seeded games are read from both sides: on a
// fresh thread a world's fight files one entry that the other side's
// reading finds (v8 filed a fight under each reader's knowledge and never
// filed quick ones), and a thread warm with every world's fights, quick
// fights run or skipped, gives the fresh values.
void CheckStrategistFightCacheVerified(
    const std::shared_ptr<const open_spiel::Game>& game) {
  std::vector<std::unique_ptr<duel::DuelState>> worlds;
  const duel::DuelBeliefSampler sampler;
  for (std::uint64_t root = 7201; root <= 7208; ++root) {
    std::uint64_t chance_seed = root;
    std::uint64_t action_seed = root + 1000000;
    std::unique_ptr<open_spiel::State> state = game->NewInitialState();
    while (!state->IsTerminal()) {
      open_spiel::Action action;
      if (state->IsChanceNode()) {
        const open_spiel::ActionsAndProbs outcomes =
            state->ChanceOutcomes();
        action = outcomes[Next(chance_seed) % outcomes.size()].first;
      } else {
        for (duel::WeightedWorld& world :
             sampler.Sample(dynamic_cast<const duel::DuelState&>(*state),
                            state->CurrentPlayer(), 3)) {
          worlds.push_back(std::move(world.state));
        }
        const std::vector<open_spiel::Action> legal =
            state->LegalActions();
        action = legal[Next(action_seed) % legal.size()];
      }
      state->ApplyAction(action);
    }
  }
  Check(worlds.size() > 400);
  const duel::StrategistEvaluator evaluator;
  const auto total = [&](const duel::DuelState& world,
                         open_spiel::Player viewer) {
    return evaluator.EvaluateState(world, viewer).Total();
  };
  const ScopedFightCacheVerification verification;
  std::vector<std::array<double, 2>> fresh(worlds.size());
  std::size_t fights = 0;
  for (std::size_t index = 0; index < worlds.size(); ++index) {
    std::thread([&] {
      fresh[index][0] = total(*worlds[index], 0);
      const std::size_t filed = duel::StrategistFightCacheSizeForTesting();
      Check(filed <= 1);
      fresh[index][1] = total(*worlds[index], 1);
      Check(duel::StrategistFightCacheSizeForTesting() == filed);
      Check(total(*worlds[index], 0) == fresh[index][0]);
      fights += filed;
    }).join();
  }
  Check(fights > worlds.size() / 4);
  for (const bool skip_quick : {false, true}) {
    std::thread([&] {
      duel::StrategistSkipQuickFightForTesting(skip_quick);
      std::size_t filed = 0;
      for (int pass = 0; pass < 2; ++pass) {
        for (std::size_t index = 0; index < worlds.size(); ++index) {
          for (open_spiel::Player viewer = 0; viewer < 2; ++viewer) {
            Check(total(*worlds[index], viewer) == fresh[index][viewer]);
          }
        }
        if (pass == 0) filed = duel::StrategistFightCacheSizeForTesting();
      }
      // The second pass found every fight; worlds share fights.
      Check(duel::StrategistFightCacheSizeForTesting() == filed);
      Check(filed > 0 && filed < fights);
    }).join();
  }
}

// Strategist and OneStep share the process-level search caches, which keep
// the first value written for a key. If their key spaces collided, the bot
// that searches a fresh state second would copy the first bot's predicted
// opponent responses, so each order is checked on a state nobody searched.
void CheckStrategistCacheIsolation(
    const std::shared_ptr<const open_spiel::Game>& game) {
  const auto fresh = [&](open_spiel::Player actor, std::array<int, 5> ids) {
    auto builder = TurnBuilder(game, actor, 1);
    for (int index = 0; index < 5; ++index) {
      builder.SetPlacement({duel::MaterialKind::kBuilding,
                            static_cast<std::int16_t>(ids[index])},
                           Draft(1, 5, 1 + 2 * index));
    }
    return builder.Build();
  };
  duel::OneStepBot one_step;
  duel::StrategistBot strategist;

  const std::unique_ptr<duel::DuelState> first =
      fresh(0, {12, 13, 17, 21, 2});
  const auto one_step_first = one_step.StepAllActionsVerbose(*first);
  const auto strategist_second = strategist.StepAllActionsVerbose(*first);
  Check(PredictedResponses(strategist_second.second) !=
        PredictedResponses(one_step_first.second));
  Check(one_step.StepAllActionsVerbose(*first) == one_step_first);

  const std::unique_ptr<duel::DuelState> second =
      fresh(1, {9, 14, 18, 22, 4});
  const auto strategist_first = strategist.StepAllActionsVerbose(*second);
  const auto one_step_second = one_step.StepAllActionsVerbose(*second);
  Check(PredictedResponses(one_step_second.second) !=
        PredictedResponses(strategist_first.second));
  Check(strategist.StepAllActionsVerbose(*second) == strategist_first);

  // Serial bots keep every search cache on the calling thread: OneStep
  // searches a fresh state there first, and the Strategist must still match
  // its own search of the same state on a new thread, whose thread-local
  // caches start empty.
  // The fixture worlds reach Greedy continuations inside control periods.
  const auto serial_states = [&] {
    std::vector<std::unique_ptr<duel::DuelState>> states;
    states.push_back(fresh(0, {10, 15, 19, 23, 3}));
    for (const testing::DuelSubgameFixture& fixture :
         {testing::BuildAgeThreeHiddenBuildingFixture(game),
          testing::BuildPrivateConspiracyFixture(game),
          testing::BuildPantheonPrivateSelectionFixture(game),
          testing::BuildAgoraSenateEndgameFixture(game)}) {
      states.push_back(testing::ReplayFixtureWorld(
          game, fixture.counterfactuals.front().provenance[0]));
    }
    return states;
  };
  const std::vector<std::unique_ptr<duel::DuelState>> serial =
      serial_states();
  const std::vector<std::unique_ptr<duel::DuelState>> clean =
      serial_states();
  for (std::size_t index = 0; index < serial.size(); ++index) {
    Check(setenv("DUEL_BOT_SERIAL", "1", 1) == 0);
    static_cast<void>(one_step.StepAllActionsVerbose(*serial[index]));
    const auto strategist_serial =
        strategist.StepAllActionsVerbose(*serial[index]);
    const open_spiel::Action strategist_step =
        strategist.Step(*serial[index]);
    Check(unsetenv("DUEL_BOT_SERIAL") == 0);
    Check(strategist_step == strategist_serial.first);
    std::pair<open_spiel::Action, std::string> reference;
    std::thread([&] {
      duel::StrategistBot fresh_bot;
      reference = fresh_bot.StepAllActionsVerbose(*clean[index]);
    }).join();
    Check(reference == strategist_serial);
  }
}

int main(int argc, char **argv) {
  const std::shared_ptr<const open_spiel::Game> game =
      open_spiel::LoadGame("seven_wonders_duel");
  if (argc == 3 && std::string(argv[1]) == "--observation-corpus") {
    try {
      const nlohmann::json result = AuditObservationCorpus(game, argv[2]);
      Check(result.at("contract") == "observation-closed-v1");
      Check(result.at("rules_visibility") == "rules-visible-v1");
      Check(result.at("corpus_games").get<std::size_t>() > 0);
      Check(result.at("decision_roots").get<std::size_t>() > 0);
      std::cout << result.dump() << "\n";
      return 0;
    } catch (const std::exception &error) {
      const nlohmann::json failure{
          {"contract", "observation-closed-v1"},
          {"rules_visibility", nullptr},
          {"corpus_games", 0},
          {"decision_roots", 0},
          {"counterfactual_pairs", 0},
          {"viewers", nlohmann::json::object()},
          {"seats", nlohmann::json::object()},
          {"node_kinds", nlohmann::json::object()},
          {"private_action_families", nlohmann::json::object()},
          {"disclosure_transitions", nlohmann::json::object()},
          {"field_families", nlohmann::json::object()},
          {"wonders", nlohmann::json::object()},
          {"cross_wonder_contracts", nlohmann::json::object()},
          {"action_families", nlohmann::json::object()},
          {"counterexample",
           {{"seed", nullptr},
            {"seat", nullptr},
            {"step", nullptr},
            {"viewer", nullptr},
            {"family", "observation_audit"},
            {"information_key", nullptr},
            {"first_unequal", error.what()}}},
      };
      std::cout << failure.dump() << "\n";
      return 1;
    }
  }
  if (argc == 3 && std::string(argv[1]) == "--search-closure") {
    try {
      const nlohmann::json result = AuditSearchClosure(game, argv[2]);
      Check(result.at("contract") == "ismcts-search-closure-v1");
      Check(result.at("public_distinctions").get<std::size_t>() > 0);
      std::cout << result.dump() << "\n";
      return 0;
    } catch (const std::exception &) {
      const nlohmann::json failure{
          {"contract", "ismcts-search-closure-v1"},
          {"counterexample",
           {{"family", "search_closure"},
            {"first_unequal", "search closure failed"}}},
          {"observation", nullptr},
          {"profiles", nlohmann::json::object()},
          {"public_distinctions", 0},
      };
      std::cout << failure.dump() << "\n";
      return 1;
    }
  }
  Check(argc == 1);
  CheckIsmctsDeterminism(game);
  CheckIsmctsOneStepAnchor(game);
  CheckIsmctsChoiceDepth(game);
  CheckIsmctsObservationClosedGreedyExpansion(game);
  CheckIsmctsChanceCoverage(game);
  CheckIsmctsPairedRootComparison();
  CheckIsmctsTacticalProofs(game);
  CheckIsmctsSharedFirstChild(game);
  CheckIsmctsProofInformationSetConvergence(game);
  CheckIsmctsTrap(game);
  CheckIsmctsFailures(game);
  const duel::DuelHeuristic heuristic;

  const std::unique_ptr<duel::DuelState> win =
      testing::DuelFixtureBuilder(game)
          .SetTerminal({duel::TerminalReason::kCivilian, 0})
          .Build();
  const duel::EvaluationBreakdown win0 = heuristic.EvaluateState(*win, 0);
  const duel::EvaluationBreakdown win1 = heuristic.EvaluateState(*win, 1);
  Check(win0.terminal > 0);
  Check(win1.terminal < 0);
  CheckFinite(win0);
  CheckOpposite(win0, win1);
  const std::unique_ptr<duel::DuelState> draw =
      testing::DuelFixtureBuilder(game)
          .SetTerminal(
              {duel::TerminalReason::kDraw,
               open_spiel::kInvalidPlayer})
          .Build();
  const duel::EvaluationBreakdown draw0 =
      heuristic.EvaluateState(*draw, 0);
  const duel::EvaluationBreakdown draw1 =
      heuristic.EvaluateState(*draw, 1);
  Check(draw0.terminal == 0);
  Check(draw1.terminal == 0);
  CheckOpposite(draw0, draw1);

  const std::unique_ptr<duel::DuelState> economy =
      testing::DuelFixtureBuilder(game)
          .SetCoins(0, 20)
          .SetCoins(1, 2)
          .Build();
  const duel::EvaluationBreakdown economy0 =
      heuristic.EvaluateState(*economy, 0);
  const duel::EvaluationBreakdown economy1 =
      heuristic.EvaluateState(*economy, 1);
  Check(economy0.economy > 0);
  CheckOpposite(economy0, economy1);
  duel::DuelHeuristic::Multipliers weights;
  weights.fill(1);
  weights[1] = 2.5;
  const duel::DuelHeuristic tuned_heuristic(weights);
  const auto scaled = tuned_heuristic.EvaluateState(*economy, 0);
  Check(scaled.economy == economy0.economy * 2.5);
  Check(scaled.victory_points == economy0.victory_points);
  CheckOpposite(scaled, tuned_heuristic.EvaluateState(*economy, 1));
  Check(tuned_heuristic.EvaluateState(*win, 0).terminal == win0.terminal);
  const std::unique_ptr<duel::DuelState> no_fixed_price =
      testing::DuelFixtureBuilder(game).Build();
  const std::unique_ptr<duel::DuelState> fixed_price =
      testing::DuelFixtureBuilder(game)
          .SetPlacement({duel::MaterialKind::kBuilding, 18},
                        Owned(1, 0, true))
          .Build();
  Check(heuristic.EvaluateState(*fixed_price, 0).economy >
        heuristic.EvaluateState(*no_fixed_price, 0).economy);

  duel::GlobalTracks tracks;
  tracks.game_start_player = 0;
  tracks.age_start_player = 0;
  tracks.conflict_position = 6;
  const std::unique_ptr<duel::DuelState> military =
      testing::DuelFixtureBuilder(game).SetTracks(tracks).Build();
  const duel::EvaluationBreakdown military0 =
      heuristic.EvaluateState(*military, 0);
  const duel::EvaluationBreakdown military1 =
      heuristic.EvaluateState(*military, 1);
  Check(military0.military > 0);
  CheckOpposite(military0, military1);
  duel::GlobalTracks protected_tracks;
  protected_tracks.game_start_player = 0;
  protected_tracks.age_start_player = 0;
  protected_tracks.minerva_position = -1;
  const std::unique_ptr<duel::DuelState> protected_military =
      testing::DuelFixtureBuilder(game)
          .SetTracks(protected_tracks)
          .Build();
  const std::unique_ptr<duel::DuelState> open_military =
      testing::DuelFixtureBuilder(game).Build();
  Check(heuristic.EvaluateState(*protected_military, 0).military >
        heuristic.EvaluateState(*open_military, 0).military);

  testing::DuelFixtureBuilder science_builder(game);
  int science_position = 1;
  int science_count = 0;
  for (const generated::BuildingData& building :
       generated::kBuildings) {
    if (building.item.scientific_symbol <= 0) continue;
    science_builder.SetPlacement(
        {duel::MaterialKind::kBuilding, building.item.id},
        Owned(science_position++, 0, true));
    if (++science_count == 2) break;
  }
  const std::unique_ptr<duel::DuelState> science =
      science_builder.Build();
  Check(heuristic.EvaluateState(*science, 0).science > 0);
  const std::unique_ptr<duel::DuelState> single_symbol =
      testing::DuelFixtureBuilder(game)
          .SetPlacement({duel::MaterialKind::kBuilding, 13},
                        Owned(1, 0, true))
          .Build();
  const std::unique_ptr<duel::DuelState> symbol_pair =
      testing::DuelFixtureBuilder(game)
          .SetPlacement({duel::MaterialKind::kBuilding, 13},
                        Owned(1, 0, true))
          .SetPlacement({duel::MaterialKind::kBuilding, 37},
                        Owned(2, 0, true))
          .Build();
  Check(heuristic.EvaluateState(*symbol_pair, 0).science >
        heuristic.EvaluateState(*single_symbol, 0).science);

  const std::unique_ptr<duel::DuelState> politics =
      testing::DuelFixtureBuilder(game)
          .SetSenate(0, {3, 3, 3, 3, 0, 0}, 0)
          .SetSenate(1, {0, 0, 0, 0, 0, 0}, 12)
          .Build();
  Check(heuristic.EvaluateState(*politics, 0).politics > 0);

  const std::unique_ptr<duel::DuelState> pantheon =
      testing::DuelFixtureBuilder(game)
          .SetPlacement({duel::MaterialKind::kDivinity, 1},
                        Owned(1, 0))
          .Build();
  Check(heuristic.EvaluateState(*pantheon, 0).pantheon > 0);
  const duel::MaterialPlacement pantheon_slot{
      duel::Zone::kPantheon, 1, -1, duel::kKnownToBoth,
      static_cast<duel::MaterialFlags>(duel::MaterialFlag::kFaceUp)};
  const std::unique_ptr<duel::DuelState> unaffordable_divinity =
      testing::DuelFixtureBuilder(game)
          .SetCoins(0, 0)
          .SetPlacement({duel::MaterialKind::kDivinity, 1},
                        pantheon_slot)
          .Build();
  const std::unique_ptr<duel::DuelState> affordable_divinity =
      testing::DuelFixtureBuilder(game)
          .SetCoins(0, 20)
          .SetPlacement({duel::MaterialKind::kDivinity, 1},
                        pantheon_slot)
          .Build();
  Check(heuristic.EvaluateState(*affordable_divinity, 0).pantheon >
        heuristic.EvaluateState(*unaffordable_divinity, 0).pantheon);

  const std::unique_ptr<duel::DuelState> conspiracy =
      testing::DuelFixtureBuilder(game)
          .SetPlacement(
              {duel::MaterialKind::kConspiracy, 1},
              {duel::Zone::kPlayerArea, 1, 0,
               duel::KnownToPlayer(0), 0})
          .Build();
  Check(heuristic.EvaluateState(*conspiracy, 0).conspiracy > 0);

  const std::unique_ptr<duel::DuelState> wonder =
      testing::DuelFixtureBuilder(game)
          .SetPlacement({duel::MaterialKind::kWonder, 1},
                        Owned(1, 0, true))
          .Build();
  Check(heuristic.EvaluateState(*wonder, 0).wonders > 0);
  const std::unique_ptr<duel::DuelState> nine_point_wonder =
      testing::DuelFixtureBuilder(game)
          .SetPlacement({duel::MaterialKind::kWonder, 1},
                        Owned(1, 0, true))
          .Build();
  const std::unique_ptr<duel::DuelState> no_point_wonder =
      testing::DuelFixtureBuilder(game)
          .SetPlacement({duel::MaterialKind::kWonder, 15},
                        Owned(1, 0, true))
          .Build();
  Check(heuristic.EvaluateState(*nine_point_wonder, 0).wonders >
        heuristic.EvaluateState(*no_point_wonder, 0).wonders);

  const std::unique_ptr<duel::DuelState> turn =
      FirstPlayerTurn(game);
  const open_spiel::Player actor = turn->CurrentPlayer();
  const duel::EvaluationBreakdown actor_value =
      heuristic.EvaluateState(*turn, actor);
  const duel::EvaluationBreakdown opponent_value =
      heuristic.EvaluateState(*turn, 1 - actor);
  Check(actor_value.tempo > 0);
  Check(actor_value.card_access > 0);
  CheckFinite(actor_value);
  CheckOpposite(actor_value, opponent_value);
  auto weak_access_builder = TurnBuilder(game, 0, 3);
  weak_access_builder.SetPlacement(
      {duel::MaterialKind::kBuilding, 1}, Draft(3, 7, 6));
  auto strong_access_builder = TurnBuilder(game, 0, 3);
  strong_access_builder.SetPlacement(
      {duel::MaterialKind::kBuilding, 61}, Draft(3, 7, 6));
  const std::unique_ptr<duel::DuelState> weak_access =
      weak_access_builder.Build();
  const std::unique_ptr<duel::DuelState> strong_access =
      strong_access_builder.Build();
  Check(heuristic.EvaluateState(*strong_access, 0).card_access >
        heuristic.EvaluateState(*weak_access, 0).card_access);

  auto far_potential_builder = TurnBuilder(game, 0, 1);
  far_potential_builder.SetPlacement(
      {duel::MaterialKind::kBuilding, 1}, Draft(1, 5, 1));
  const std::unique_ptr<duel::DuelState> far_potential =
      far_potential_builder.Build();
  Check(!heuristic.HasImmediateWinPotential(*far_potential, 0));
  auto military_potential_builder = TurnBuilder(game, 0, 1, 8);
  military_potential_builder.SetPlacement(
      {duel::MaterialKind::kBuilding, 1}, Draft(1, 5, 1));
  const std::unique_ptr<duel::DuelState> military_potential =
      military_potential_builder.Build();
  Check(heuristic.HasImmediateWinPotential(
      *military_potential, 0));
  auto wonder_potential_builder = TurnBuilder(game, 0, 1);
  wonder_potential_builder
      .SetPlacement({duel::MaterialKind::kBuilding, 1},
                    Draft(1, 5, 1))
      .SetPlacement({duel::MaterialKind::kWonder, 13},
                    Owned(1, 0, false));
  const std::unique_ptr<duel::DuelState> wonder_potential =
      wonder_potential_builder.Build();
  Check(heuristic.HasImmediateWinPotential(
      *wonder_potential, 0));

  duel::GreedyBot greedy;
  duel::OneStepBot one_step;
  CheckHiddenDraftSwaps(*game);
  const std::unique_ptr<open_spiel::State> chance =
      game->NewInitialState();
  Check(chance->IsChanceNode());
  CheckThrows([&] { static_cast<void>(greedy.Step(*chance)); });
  CheckThrows([&] { static_cast<void>(one_step.Step(*chance)); });
  CheckThrows(
      [&] { static_cast<void>(one_step.StepAllActionsVerbose(*chance)); });
  CheckThrows([&] { static_cast<void>(greedy.Step(*draw)); });
  CheckThrows([&] { static_cast<void>(one_step.Step(*draw)); });
  CheckThrows(
      [&] { static_cast<void>(one_step.StepAllActionsVerbose(*draw)); });
  const std::vector<open_spiel::Action> turn_actions =
      turn->LegalActions();
  const open_spiel::Action greedy_action = greedy.Step(*turn);
  Check(std::find(turn_actions.begin(), turn_actions.end(),
                  greedy_action) != turn_actions.end());
  Check(greedy.Step(*turn) == greedy_action);
  const auto greedy_verbose = greedy.StepVerbose(*turn);
  Check(greedy_verbose.first == greedy_action);
  Check(greedy.StepVerbose(*turn) == greedy_verbose);
  Check(duel::GreedyPolicyId() != 0);
  Check(duel::GreedyPolicyHash() == "619757e46452cca2");
  Check(duel::OneStepPolicyHash() == "09f3d0c6b4abdb83");
  duel::TunedGreedyBot unit(
      "greedy-tuned:v1:1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000");
  duel::TunedGreedyBot scaled_bot(
      "greedy-tuned:v1:12,2500,800,400,1000,1000,1000,1000,500,1000,8000");
  Check(unit.PolicyId() != duel::GreedyPolicyId());
  Check(unit.PolicyId() != scaled_bot.PolicyId());
  CheckThrows([&] { static_cast<void>(unit.Step(*chance)); });
  CheckThrows([&] { static_cast<void>(scaled_bot.Step(*draw)); });
  const auto saved_state = turn->Serialize();
  const auto unit_verbose = unit.StepVerbose(*turn);
  Check(unit_verbose.first == greedy_action);
  auto unit_detail = nlohmann::json::parse(unit_verbose.second);
  const auto fixed_detail = nlohmann::json::parse(greedy_verbose.second);
  Check(unit_detail["policy_hash"] != fixed_detail["policy_hash"]);
  unit_detail["policy_hash"] = fixed_detail["policy_hash"];
  Check(unit_detail == fixed_detail);
  const auto scaled_verbose = scaled_bot.StepVerbose(*turn);
  Check(scaled_bot.Step(*turn) == scaled_verbose.first);
  Check(greedy.StepVerbose(*turn) == greedy_verbose);
  Check(scaled_bot.StepVerbose(*turn) == scaled_verbose);
  Check(turn->Serialize() == saved_state);

  const auto second_seat_builder = [&] {
    auto builder = TurnBuilder(game, 1, 1);
    builder.SetPlacement({duel::MaterialKind::kBuilding, 1}, Draft(1, 5, 1))
        .SetPlacement({duel::MaterialKind::kBuilding, 3}, Draft(1, 5, 3));
    return builder;
  };
  const auto second_seat = second_seat_builder().Build();
  Check(second_seat->CurrentPlayer() == 1);
  Check(greedy.Step(*second_seat) == greedy.StepVerbose(*second_seat).first);
  Check(scaled_bot.Step(*second_seat) ==
        scaled_bot.StepVerbose(*second_seat).first);
  Check(one_step.Step(*second_seat) == one_step.StepVerbose(*second_seat).first);
  // A third card for the Strategist: its control periods go on through
  // their own start-player choice, and this fixture has no Age II structure
  // to enter, so the root action and the response must not end the age.
  const auto strategist_seat =
      second_seat_builder()
          .SetPlacement({duel::MaterialKind::kBuilding, 5}, Draft(1, 5, 5))
          .Build();
  Check(strategist_seat->CurrentPlayer() == 1);
  duel::StrategistBot seat_strategist;
  Check(seat_strategist.Step(*strategist_seat) ==
        seat_strategist.StepVerbose(*strategist_seat).first);

  auto one_step_builder = TurnBuilder(game, 0, 1);
  one_step_builder
      .SetPlacement({duel::MaterialKind::kBuilding, 1},
                    Draft(1, 5, 1))
      .SetPlacement({duel::MaterialKind::kBuilding, 3},
                    Draft(1, 5, 3))
      .SetPlacement({duel::MaterialKind::kBuilding, 5},
                    Draft(1, 5, 5))
      .SetPlacement({duel::MaterialKind::kBuilding, 7},
                    Draft(1, 5, 7));
  const std::unique_ptr<duel::DuelState> one_step_turn =
      one_step_builder.Build();
  const std::vector<open_spiel::Action> one_step_actions =
      one_step_turn->LegalActions();
  const open_spiel::Action one_step_action =
      one_step.Step(*one_step_turn);
  Check(std::find(one_step_actions.begin(), one_step_actions.end(),
                  one_step_action) != one_step_actions.end());
  Check(one_step.Step(*one_step_turn) == one_step_action);
  const auto one_step_verbose = one_step.StepVerbose(*one_step_turn);
  Check(one_step_verbose.first == one_step_action);
  Check(one_step.StepVerbose(*one_step_turn) == one_step_verbose);
  const nlohmann::json one_step_detail =
      nlohmann::json::parse(one_step_verbose.second);
  const auto one_step_all_verbose =
      one_step.StepAllActionsVerbose(*one_step_turn);
  Check(one_step_all_verbose.first == one_step_action);
  Check(one_step.StepAllActionsVerbose(*one_step_turn) ==
        one_step_all_verbose);
  nlohmann::json one_step_all_detail =
      nlohmann::json::parse(one_step_all_verbose.second);
  const nlohmann::json one_step_preferences =
      one_step_all_detail.at("action_preferences");
  Check(one_step_preferences.is_array());
  Check(one_step_preferences.size() == one_step_actions.size());
  one_step_all_detail.erase("action_preferences");
  Check(one_step_all_detail == one_step_detail);
  std::size_t preference_best = 0;
  for (std::size_t index = 0; index < one_step_preferences.size(); ++index) {
    const nlohmann::json& preference = one_step_preferences.at(index);
    Check(JsonKeys(preference) ==
          std::set<std::string>{"action_id", "breakdown",
                                "opponent_response", "tactical_rank",
                                "tactical_rank_ordinal"});
    Check(preference.at("action_id") == one_step_actions[index]);
    Check(preference.at("tactical_rank_ordinal").is_number_integer());
    const int ordinal =
        preference.at("tactical_rank_ordinal").get<int>();
    Check(ordinal >= 0 && ordinal <= 4);
    CheckFiniteJson(preference.at("breakdown"));
    if (index == 0) continue;
    const nlohmann::json& current =
        one_step_preferences.at(preference_best);
    const int current_ordinal =
        current.at("tactical_rank_ordinal").get<int>();
    const double total =
        preference.at("breakdown").at("total").get<double>();
    const double current_total =
        current.at("breakdown").at("total").get<double>();
    if (ordinal > current_ordinal ||
        (ordinal == current_ordinal &&
         (total > current_total + 1e-12 ||
          (std::abs(total - current_total) <= 1e-12 &&
           preference.at("action_id").get<open_spiel::Action>() <
               current.at("action_id").get<open_spiel::Action>())))) {
      preference_best = index;
    }
  }
  Check(one_step_preferences.at(preference_best).at("action_id") ==
        one_step_action);
  Check(one_step_preferences.at(preference_best).at("breakdown") ==
        one_step_detail.at("breakdown"));
  Check(one_step_preferences.at(preference_best).at("tactical_rank") ==
        one_step_detail.at("tactical_rank"));
  Check(one_step_preferences.at(preference_best).at("opponent_response") ==
        one_step_detail.at("opponent_response"));
  std::unique_ptr<open_spiel::State> response_state =
      one_step_turn->Child(one_step_action);
  Check(!response_state->IsTerminal());
  Check(!response_state->IsChanceNode());
  Check(response_state->CurrentPlayer() == 1);
  const open_spiel::Action predicted_response =
      one_step_detail["opponent_response"].get<open_spiel::Action>();
  const std::vector<open_spiel::Action> response_actions =
      response_state->LegalActions();
  Check(std::binary_search(response_actions.begin(),
                           response_actions.end(), predicted_response));
  Check(one_step_detail["response_policy"] ==
        "canonical_world_greedy_rollout_v1");
  Check(one_step_detail["response_belief_worlds"] == 1);
  Check(!one_step_detail["response_second_order_threats"]
             .get<bool>());
  const duel::EvaluationBreakdown root_value =
      heuristic.EvaluateState(
          dynamic_cast<const duel::DuelState&>(*response_state), 0);
  response_state->ApplyAction(predicted_response);
  Check(!response_state->IsChanceNode());
  Check(response_state->CurrentPlayer() == 0);
  const duel::EvaluationBreakdown response_value =
      heuristic.EvaluateState(
          dynamic_cast<const duel::DuelState&>(*response_state), 0);
  Check(std::abs(
            one_step_detail["breakdown"]["total"].get<double>() -
            root_value.Total() - response_value.Total()) <
        1e-9);
  Check(duel::OneStepPolicyId() != 0);
  Check(!duel::OneStepPolicyHash().empty());
  Check(duel::OneStepPolicyId() != duel::GreedyPolicyId());
  CheckStrategistEvaluator(game);
  CheckStrategistBot(*one_step_turn, *chance, *win);
  CheckStrategistCacheIsolation(game);
  CheckStrategistFightCache(game);
  CheckStrategistCoinTiers(game);
  CheckStrategistResources(game);
  CheckStrategistWonderBuildability(game);
  CheckStrategistSenate(game);
  CheckStrategistConspiracies(game);
  CheckStrategistCuriaJulia(game);
  CheckStrategistRa(game);
  CheckStrategistMilitaryDefence(game);
  CheckStrategistThroughStartChoice(game);
  CheckStrategistEndOfAgeSearch(game);
  CheckStrategistEndOfAgeTotals(game);
  CheckStrategistFightCacheVerified(game);

  const std::unique_ptr<duel::DuelState> guaranteed_threat =
      HiddenExtraTurnScienceThreat(game, false);
  const duel::DuelBeliefSampler sampler;
  const std::vector<duel::WeightedWorld> guaranteed_worlds =
      sampler.Sample(*guaranteed_threat, 0);
  Check(guaranteed_worlds.size() == 1);
  const auto guaranteed_threat_verbose =
      greedy.StepVerbose(*guaranteed_threat);
  const generated::CanonicalAction* guaranteed_threat_action =
      generated::DecodeAction(guaranteed_threat_verbose.first);
  Check(guaranteed_threat_action != nullptr);
  Check(guaranteed_threat_action->arguments[0] == 61);
  Check(nlohmann::json::parse(guaranteed_threat_verbose.second)
            ["tactical_rank"] == "allows_forced_win");

  const std::unique_ptr<duel::DuelState> partial_threat =
      HiddenExtraTurnScienceThreat(game, true);
  const std::vector<duel::WeightedWorld> partial_worlds =
      sampler.Sample(*partial_threat, 0);
  Check(partial_worlds.size() == 2);
  const auto partial_threat_verbose =
      greedy.StepVerbose(*partial_threat);
  const generated::CanonicalAction* partial_threat_action =
      generated::DecodeAction(partial_threat_verbose.first);
  Check(partial_threat_action != nullptr);
  Check(partial_threat_action->arguments[0] == 61);
  Check(nlohmann::json::parse(partial_threat_verbose.second)
            ["tactical_rank"] == "safe");
  std::vector<duel::WeightedWorld> partial_canonical =
      sampler.Sample(*partial_threat, 0, 1);
  partial_canonical.front().state->ApplyAction(
      partial_threat_verbose.first);
  Check(partial_canonical.front().state->CurrentPlayer() == 1);
  std::vector<duel::WeightedWorld> opponent_canonical =
      sampler.Sample(*partial_canonical.front().state, 1, 1);
  const open_spiel::Action build_sphinx =
      Action(generated::ActionKind::kConstructWonder, {1, 10});
  const std::vector<open_spiel::Action> opponent_actions =
      opponent_canonical.front().state->LegalActions();
  Check(std::find(opponent_actions.begin(), opponent_actions.end(),
                  build_sphinx) != opponent_actions.end());
  opponent_canonical.front().state->ApplyAction(build_sphinx);
  Check(opponent_canonical.front().state->CurrentPlayer() == 1);
  const open_spiel::Action scientific_win =
      Action(generated::ActionKind::kConstructBuilding, {53});
  const std::vector<open_spiel::Action> extra_turn_actions =
      opponent_canonical.front().state->LegalActions();
  Check(std::find(extra_turn_actions.begin(), extra_turn_actions.end(),
                  scientific_win) != extra_turn_actions.end());
  opponent_canonical.front().state->ApplyAction(scientific_win);
  Check(opponent_canonical.front().state->Terminal() ==
        duel::TerminalResult{duel::TerminalReason::kScientific, 1});
  auto military_win_builder = TurnBuilder(game, 0, 1, 8);
  military_win_builder
      .SetPlacement({duel::MaterialKind::kBuilding, 12},
                    Draft(1, 5, 1))
      .SetPlacement({duel::MaterialKind::kBuilding, 1},
                    Draft(1, 5, 3))
      .SetPlacement({duel::MaterialKind::kBuilding, 24},
                    Draft(2, 5, 5))
      .SetPlacement({duel::MaterialKind::kBuilding, 25},
                    Draft(2, 5, 7));
  const std::unique_ptr<duel::DuelState> military_win =
      military_win_builder.Build();
  Check(greedy.Step(*military_win) ==
        Action(generated::ActionKind::kConstructBuilding, {12}));
  const auto one_step_military_win =
      one_step.StepVerbose(*military_win);
  Check(one_step_military_win.first ==
        Action(generated::ActionKind::kConstructBuilding, {12}));
  Check(nlohmann::json::parse(one_step_military_win.second)
            ["opponent_response"]
                .is_null());
  auto military_win_one_builder = TurnBuilder(game, 1, 1, -8);
  military_win_one_builder
      .SetPlacement({duel::MaterialKind::kBuilding, 12},
                    Draft(1, 5, 1))
      .SetPlacement({duel::MaterialKind::kBuilding, 1},
                    Draft(1, 5, 3))
      .SetPlacement({duel::MaterialKind::kBuilding, 24},
                    Draft(2, 5, 5))
      .SetPlacement({duel::MaterialKind::kBuilding, 25},
                    Draft(2, 5, 7));
  const std::unique_ptr<duel::DuelState> military_win_one =
      military_win_one_builder.Build();
  Check(greedy.Step(*military_win_one) ==
        Action(generated::ActionKind::kConstructBuilding, {12}));
  Check(one_step.Step(*military_win_one) ==
        Action(generated::ActionKind::kConstructBuilding, {12}));

  auto military_block_builder = TurnBuilder(game, 0, 1, -8);
  military_block_builder
      .SetPlacement({duel::MaterialKind::kBuilding, 12},
                    Draft(1, 5, 1))
      .SetPlacement({duel::MaterialKind::kBuilding, 1},
                    Draft(1, 5, 3))
      .SetPlacement({duel::MaterialKind::kBuilding, 24},
                    Draft(2, 5, 5))
      .SetPlacement({duel::MaterialKind::kBuilding, 25},
                    Draft(2, 5, 7));
  const std::unique_ptr<duel::DuelState> military_block =
      military_block_builder.Build();
  const auto military_block_verbose =
      greedy.StepVerbose(*military_block);
  Check(military_block_verbose.first ==
        Action(generated::ActionKind::kConstructBuilding, {12}));
  Check(nlohmann::json::parse(military_block_verbose.second)
            ["tactical_rank"] == "blocks_forced_win");
  auto military_block_one_builder = TurnBuilder(game, 1, 1, 8);
  military_block_one_builder
      .SetPlacement({duel::MaterialKind::kBuilding, 12},
                    Draft(1, 5, 1))
      .SetPlacement({duel::MaterialKind::kBuilding, 1},
                    Draft(1, 5, 3))
      .SetPlacement({duel::MaterialKind::kBuilding, 24},
                    Draft(2, 5, 5))
      .SetPlacement({duel::MaterialKind::kBuilding, 25},
                    Draft(2, 5, 7));
  const std::unique_ptr<duel::DuelState> military_block_one =
      military_block_one_builder.Build();
  const auto military_block_one_verbose =
      greedy.StepVerbose(*military_block_one);
  Check(military_block_one_verbose.first ==
        Action(generated::ActionKind::kConstructBuilding, {12}));
  Check(nlohmann::json::parse(military_block_one_verbose.second)
            ["tactical_rank"] == "blocks_forced_win");

  auto military_allows_builder = TurnBuilder(game, 0, 1, -8);
  duel::GlobalTracks military_allows_tracks;
  military_allows_tracks.age = 1;
  military_allows_tracks.game_start_player = 0;
  military_allows_tracks.age_start_player = 0;
  military_allows_tracks.conflict_position = -8;
  military_allows_tracks.military_tokens.fill(
      duel::MilitaryTokenState::kDiscarded);
  military_allows_builder
      .SetTracks(military_allows_tracks)
      .SetPlacement({duel::MaterialKind::kBuilding, 1},
                    Draft(1, 5, 1))
      .SetPlacement({duel::MaterialKind::kBuilding, 12},
                    Draft(1, 4, 2))
      .SetPlacement({duel::MaterialKind::kBuilding, 24},
                    Draft(2, 5, 5))
      .SetPlacement({duel::MaterialKind::kBuilding, 25},
                    Draft(2, 5, 7));
  const std::unique_ptr<duel::DuelState> military_allows =
      military_allows_builder.Build();
  const auto military_allows_verbose =
      greedy.StepVerbose(*military_allows);
  Check(nlohmann::json::parse(military_allows_verbose.second)
            ["tactical_rank"] == "allows_forced_win");

  auto science_win_builder = TurnBuilder(game, 0, 3);
  int owned_position = 1;
  for (int id : {13, 14, 15, 16, 52}) {
    science_win_builder.SetPlacement(
        {duel::MaterialKind::kBuilding,
         static_cast<std::int16_t>(id)},
        Owned(owned_position++, 0, true));
  }
  science_win_builder.SetPlacement(
      {duel::MaterialKind::kBuilding, 53}, Draft(3, 7, 6));
  const std::unique_ptr<duel::DuelState> science_win =
      science_win_builder.Build();
  Check(greedy.Step(*science_win) ==
        Action(generated::ActionKind::kConstructBuilding, {53}));
  auto science_win_one_builder = TurnBuilder(game, 1, 3);
  owned_position = 1;
  for (int id : {13, 14, 15, 16, 52}) {
    science_win_one_builder.SetPlacement(
        {duel::MaterialKind::kBuilding,
         static_cast<std::int16_t>(id)},
        Owned(owned_position++, 1, true));
  }
  science_win_one_builder.SetPlacement(
      {duel::MaterialKind::kBuilding, 53}, Draft(3, 7, 6));
  const std::unique_ptr<duel::DuelState> science_win_one =
      science_win_one_builder.Build();
  Check(greedy.Step(*science_win_one) ==
        Action(generated::ActionKind::kConstructBuilding, {53}));
  Check(one_step.Step(*science_win_one) ==
        Action(generated::ActionKind::kConstructBuilding, {53}));

  auto nested_science_builder = TurnBuilder(game, 0, 2);
  owned_position = 1;
  for (int id : {13, 14, 15, 16, 52}) {
    nested_science_builder.SetPlacement(
        {duel::MaterialKind::kBuilding,
         static_cast<std::int16_t>(id)},
        Owned(owned_position++, 0, true));
  }
  nested_science_builder
      .SetPlacement({duel::MaterialKind::kBuilding, 37},
                    Draft(2, 5, 5))
      .SetPlacement({duel::MaterialKind::kBuilding, 24},
                    Draft(2, 5, 7))
      .SetPlacement(
          {duel::MaterialKind::kProgress, 1},
          {duel::Zone::kBoard, 1, -1, duel::kKnownToBoth,
           static_cast<duel::MaterialFlags>(
               duel::MaterialFlag::kFaceUp)})
      .SetPlacement(
          {duel::MaterialKind::kProgress, 4},
          {duel::Zone::kBoard, 2, -1, duel::kKnownToBoth,
           static_cast<duel::MaterialFlags>(
               duel::MaterialFlag::kFaceUp)});
  const std::unique_ptr<duel::DuelState> nested_science =
      nested_science_builder.Build();
  const auto nested_science_verbose =
      greedy.StepVerbose(*nested_science);
  Check(nested_science_verbose.first ==
        Action(generated::ActionKind::kConstructBuilding, {37}));
  Check(nlohmann::json::parse(nested_science_verbose.second)
            ["tactical_rank"] == "immediate_win");

  auto science_block_builder = TurnBuilder(game, 0, 3);
  owned_position = 1;
  for (int id : {13, 14, 15, 16, 52}) {
    science_block_builder.SetPlacement(
        {duel::MaterialKind::kBuilding,
         static_cast<std::int16_t>(id)},
        Owned(owned_position++, 1, true));
  }
  science_block_builder
      .SetPlacement({duel::MaterialKind::kBuilding, 53},
                    Draft(3, 7, 6))
      .SetPlacement({duel::MaterialKind::kBuilding, 1},
                    Draft(3, 7, 8))
      .SetPlacement({duel::MaterialKind::kWonder, 1},
                    Owned(1, 0, true));
  const std::unique_ptr<duel::DuelState> science_block =
      science_block_builder.Build();
  const auto science_block_verbose =
      greedy.StepVerbose(*science_block);
  const generated::CanonicalAction* science_block_action =
      generated::DecodeAction(science_block_verbose.first);
  Check(science_block_action != nullptr);
  Check(science_block_action->arguments[0] == 53);
  Check(nlohmann::json::parse(science_block_verbose.second)
            ["tactical_rank"] == "blocks_forced_win");
  auto science_block_one_builder = TurnBuilder(game, 1, 3);
  owned_position = 1;
  for (int id : {13, 14, 15, 16, 52}) {
    science_block_one_builder.SetPlacement(
        {duel::MaterialKind::kBuilding,
         static_cast<std::int16_t>(id)},
        Owned(owned_position++, 0, true));
  }
  science_block_one_builder
      .SetPlacement({duel::MaterialKind::kBuilding, 53},
                    Draft(3, 7, 6))
      .SetPlacement({duel::MaterialKind::kBuilding, 1},
                    Draft(3, 7, 8))
      .SetPlacement({duel::MaterialKind::kWonder, 1},
                    Owned(1, 1, true));
  const std::unique_ptr<duel::DuelState> science_block_one =
      science_block_one_builder.Build();
  const auto science_block_one_verbose =
      greedy.StepVerbose(*science_block_one);
  const generated::CanonicalAction* science_block_one_action =
      generated::DecodeAction(science_block_one_verbose.first);
  Check(science_block_one_action != nullptr);
  Check(science_block_one_action->arguments[0] == 53);
  Check(nlohmann::json::parse(science_block_one_verbose.second)
            ["tactical_rank"] == "blocks_forced_win");

  auto political_win_builder = TurnBuilder(game, 0, 1);
  political_win_builder
      .SetPlacement({duel::MaterialKind::kBuilding, 1},
                    Draft(1, 5, 1))
      .SetSenate(0, {1, 1, 1, 1, 1, 1}, 6)
      .SetSenate(1, {0, 0, 0, 0, 0, 0}, 12);
  const std::unique_ptr<duel::DuelState> political_win =
      political_win_builder.Build();
  const std::unique_ptr<open_spiel::State> political_child =
      political_win->Child(greedy.Step(*political_win));
  const auto* political_duel =
      dynamic_cast<const duel::DuelState*>(political_child.get());
  Check(political_duel != nullptr);
  Check(political_duel->Terminal() ==
        duel::TerminalResult{duel::TerminalReason::kPolitical, 0});
  auto political_win_one_builder = TurnBuilder(game, 1, 1);
  political_win_one_builder
      .SetPlacement({duel::MaterialKind::kBuilding, 1},
                    Draft(1, 5, 1))
      .SetSenate(0, {0, 0, 0, 0, 0, 0}, 12)
      .SetSenate(1, {1, 1, 1, 1, 1, 1}, 6);
  const std::unique_ptr<duel::DuelState> political_win_one =
      political_win_one_builder.Build();
  const std::unique_ptr<open_spiel::State> political_one_child =
      political_win_one->Child(greedy.Step(*political_win_one));
  const auto* political_one_duel =
      dynamic_cast<const duel::DuelState*>(
          political_one_child.get());
  Check(political_one_duel != nullptr);
  Check(political_one_duel->Terminal() ==
        duel::TerminalResult{duel::TerminalReason::kPolitical, 1});

  auto political_block_builder = TurnBuilder(game, 0, 2);
  political_block_builder
      .SetPlacement({duel::MaterialKind::kBuilding, 79},
                    Draft(2, 5, 5))
      .SetPlacement({duel::MaterialKind::kBuilding, 1},
                    Draft(2, 5, 7))
      .SetPlacement({duel::MaterialKind::kBuilding, 47},
                    Draft(3, 7, 6))
      .SetPlacement({duel::MaterialKind::kBuilding, 48},
                    Draft(3, 7, 8))
      .SetSenate(0, {0, 0, 0, 0, 0, 0}, 12)
      .SetSenate(1, {1, 1, 1, 1, 1, 0}, 7);
  const std::unique_ptr<duel::DuelState> political_block =
      political_block_builder.Build();
  const auto political_block_verbose =
      greedy.StepVerbose(*political_block);
  const generated::CanonicalAction* political_block_action =
      generated::DecodeAction(political_block_verbose.first);
  Check(political_block_action != nullptr);
  Check(political_block_action->arguments[0] == 79);
  Check(nlohmann::json::parse(political_block_verbose.second)
            ["tactical_rank"] == "blocks_forced_win");
  auto political_block_one_builder = TurnBuilder(game, 1, 2);
  political_block_one_builder
      .SetPlacement({duel::MaterialKind::kBuilding, 79},
                    Draft(2, 5, 5))
      .SetPlacement({duel::MaterialKind::kBuilding, 1},
                    Draft(2, 5, 7))
      .SetPlacement({duel::MaterialKind::kBuilding, 47},
                    Draft(3, 7, 6))
      .SetPlacement({duel::MaterialKind::kBuilding, 48},
                    Draft(3, 7, 8))
      .SetSenate(0, {1, 1, 1, 1, 1, 0}, 7)
      .SetSenate(1, {0, 0, 0, 0, 0, 0}, 12);
  const std::unique_ptr<duel::DuelState> political_block_one =
      political_block_one_builder.Build();
  const auto political_block_one_verbose =
      greedy.StepVerbose(*political_block_one);
  const generated::CanonicalAction* political_block_one_action =
      generated::DecodeAction(political_block_one_verbose.first);
  Check(political_block_one_action != nullptr);
  Check(political_block_one_action->arguments[0] == 79);
  Check(nlohmann::json::parse(political_block_one_verbose.second)
            ["tactical_rank"] == "blocks_forced_win");

  auto civilian_win_builder = TurnBuilder(game, 0, 3);
  civilian_win_builder
      .SetCoins(0, 0)
      .SetCoins(1, 0)
      .SetPlacement({duel::MaterialKind::kBuilding, 47},
                    Draft(3, 7, 6))
      .SetPlacement({duel::MaterialKind::kWonder, 2},
                    Owned(1, 0, true));
  const std::unique_ptr<duel::DuelState> civilian_win =
      civilian_win_builder.Build();
  const std::unique_ptr<open_spiel::State> civilian_child =
      civilian_win->Child(greedy.Step(*civilian_win));
  const auto* civilian_duel =
      dynamic_cast<const duel::DuelState*>(civilian_child.get());
  Check(civilian_duel != nullptr);
  Check(civilian_duel->Terminal() ==
        duel::TerminalResult{duel::TerminalReason::kCivilian, 0});
  auto civilian_win_one_builder = TurnBuilder(game, 1, 3);
  civilian_win_one_builder
      .SetCoins(0, 0)
      .SetCoins(1, 0)
      .SetPlacement({duel::MaterialKind::kBuilding, 47},
                    Draft(3, 7, 6))
      .SetPlacement({duel::MaterialKind::kWonder, 2},
                    Owned(1, 1, true));
  const std::unique_ptr<duel::DuelState> civilian_win_one =
      civilian_win_one_builder.Build();
  const std::unique_ptr<open_spiel::State> civilian_one_child =
      civilian_win_one->Child(greedy.Step(*civilian_win_one));
  const auto* civilian_one_duel =
      dynamic_cast<const duel::DuelState*>(
          civilian_one_child.get());
  Check(civilian_one_duel != nullptr);
  Check(civilian_one_duel->Terminal() ==
        duel::TerminalResult{duel::TerminalReason::kCivilian, 1});

  auto trap_builder = TurnBuilder(game, 0, 3);
  duel::GlobalTracks trap_tracks;
  trap_tracks.age = 3;
  trap_tracks.game_start_player = 0;
  trap_tracks.age_start_player = 0;
  trap_tracks.military_tokens.fill(
      duel::MilitaryTokenState::kDiscarded);
  trap_builder
      .SetTracks(trap_tracks)
      .SetPlacement({duel::MaterialKind::kBuilding, 48},
                    Draft(3, 7, 6))
      .SetPlacement({duel::MaterialKind::kBuilding, 61},
                    Draft(3, 7, 8));
  const std::unique_ptr<duel::DuelState> trap =
      trap_builder.Build();
  Check(greedy.Step(*trap) ==
        Action(generated::ActionKind::kConstructBuilding, {61}));
  const auto trap_verbose = one_step.StepVerbose(*trap);
  Check(trap_verbose.first ==
        Action(generated::ActionKind::kConstructBuilding, {61}));

  const std::unique_ptr<duel::DuelState> response_trap =
      ReplayDecision(*game, {100000, 79});
  const open_spiel::Action greedy_trap_action =
      Action(generated::ActionKind::kTakeUnconstructedWonder, {1});
  const open_spiel::Action one_step_trap_action =
      Action(generated::ActionKind::kTakeUnconstructedWonder, {11});
  Check(greedy.Step(*response_trap) == greedy_trap_action);
  Check(one_step.Step(*response_trap) == one_step_trap_action);
  Check(ValueAfterOpponentGreedyResponse(
            *response_trap, one_step_trap_action, greedy, heuristic) >
        ValueAfterOpponentGreedyResponse(
            *response_trap, greedy_trap_action, greedy, heuristic));

  auto extra_turn_chain_builder = TurnBuilder(game, 0, 3, -6);
  duel::GlobalTracks extra_turn_tracks;
  extra_turn_tracks.age = 3;
  extra_turn_tracks.game_start_player = 0;
  extra_turn_tracks.age_start_player = 0;
  extra_turn_tracks.conflict_position = -6;
  extra_turn_tracks.military_tokens.fill(
      duel::MilitaryTokenState::kDiscarded);
  extra_turn_chain_builder
      .SetTracks(extra_turn_tracks)
      .SetPlacement({duel::MaterialKind::kBuilding, 61},
                    Draft(3, 7, 6))
      .SetPlacement({duel::MaterialKind::kBuilding, 62},
                    Draft(3, 7, 8))
      .SetPlacement({duel::MaterialKind::kBuilding, 48},
                    Draft(3, 6, 7))
      .SetPlacement({duel::MaterialKind::kWonder, 4},
                    Owned(1, 1, false));
  const std::unique_ptr<duel::DuelState> extra_turn_chain =
      extra_turn_chain_builder.Build();
  const auto extra_turn_verbose =
      one_step.StepVerbose(*extra_turn_chain);
  const nlohmann::json extra_turn_detail =
      nlohmann::json::parse(extra_turn_verbose.second);
  Check(extra_turn_detail["breakdown"]["terminal"].get<double>() ==
        -100000);

  auto payment_builder = TurnBuilder(game, 0, 3);
  payment_builder
      .SetCoins(0, 10)
      .SetCoins(1, 10)
      .SetPlacement({duel::MaterialKind::kBuilding, 39},
                    Draft(3, 7, 6))
      .SetPlacement({duel::MaterialKind::kBuilding, 1},
                    Draft(3, 7, 8))
      .SetSenate(0, {1, 0, 0, 0, 0, 0}, 11)
      .SetSenate(1, {0, 0, 0, 0, 0, 0}, 12)
      .SetPlacement(
          {duel::MaterialKind::kDecree, 5},
          {duel::Zone::kBoard, 11, -1, duel::kKnownToBoth,
           static_cast<duel::MaterialFlags>(
               duel::MaterialFlag::kFaceUp)})
      .SetPlacement({duel::MaterialKind::kBuilding, 3},
                    Owned(3, 1, true))
      .SetPlacement({duel::MaterialKind::kProgress, 3},
                    Owned(3, 1, false));
  std::unique_ptr<duel::DuelState> payment =
      payment_builder.Build();
  payment->ApplyAction(
      Action(generated::ActionKind::kConstructBuilding, {39}));
  Check(testing::DuelFixtureBuilder::Data(*payment).current.kind ==
        duel::NodeKind::kChoosePaymentPlan);
  Check(payment->LegalActions().size() == 2);
  const auto payment_verbose = one_step.StepVerbose(*payment);
  const nlohmann::json payment_detail =
      nlohmann::json::parse(payment_verbose.second);
  Check(payment_detail["breakdown"]["terminal"].get<double>() ==
        -100000);

  auto age_boundary_builder = TurnBuilder(game, 0, 1);
  age_boundary_builder.SetPlacement(
      {duel::MaterialKind::kBuilding, 1}, Draft(1, 5, 1));
  const std::unique_ptr<duel::DuelState> age_boundary =
      age_boundary_builder.Build();
  const std::vector<open_spiel::Action> age_boundary_legal =
      age_boundary->LegalActions();
  const open_spiel::Action age_boundary_action =
      one_step.Step(*age_boundary);
  Check(std::find(age_boundary_legal.begin(), age_boundary_legal.end(),
                  age_boundary_action) != age_boundary_legal.end());

  const std::vector<testing::DuelSubgameFixture>
      hidden_fixtures{
          testing::BuildAgeThreeHiddenBuildingFixture(game),
          testing::BuildPrivateConspiracyFixture(game),
          testing::BuildPantheonPrivateSelectionFixture(game),
          testing::BuildAgoraSenateEndgameFixture(game),
      };
  for (const testing::DuelSubgameFixture& fixture :
       hidden_fixtures) {
    for (const testing::DuelCounterfactualPair& pair :
         fixture.counterfactuals) {
      const std::unique_ptr<duel::DuelState> hidden_left =
          testing::ReplayFixtureWorld(game, pair.provenance[0]);
      const std::unique_ptr<duel::DuelState> hidden_right =
          testing::ReplayFixtureWorld(game, pair.provenance[1]);
      Check(greedy.StepVerbose(*hidden_left) ==
            greedy.StepVerbose(*hidden_right));
      Check(scaled_bot.StepVerbose(*hidden_left) ==
            scaled_bot.StepVerbose(*hidden_right));
      Check(one_step.StepVerbose(*hidden_left) ==
            one_step.StepVerbose(*hidden_right));
      Check(one_step.StepAllActionsVerbose(*hidden_left) ==
            one_step.StepAllActionsVerbose(*hidden_right));
      duel::StrategistBot hidden_strategist;
      Check(hidden_strategist.StepAllActionsVerbose(*hidden_left) ==
            hidden_strategist.StepAllActionsVerbose(*hidden_right));
    }
  }

  std::set<std::pair<std::uint64_t, int>> policy_sweep;
  for (std::size_t index = 0;
       index < kActionFamilyLocators.size(); ++index) {
    const DecisionLocator locator = kActionFamilyLocators[index];
    const std::unique_ptr<duel::DuelState> state =
        ReplayDecision(*game, locator);
    const generated::ActionKind expected =
        generated::kActionFamilies[index].kind;
    const std::vector<open_spiel::Action> legal =
        state->LegalActions();
    Check(std::any_of(
        legal.begin(), legal.end(),
        [expected](open_spiel::Action action) {
          const generated::CanonicalAction* canonical =
              generated::DecodeAction(action);
          return canonical != nullptr && canonical->kind == expected;
        }));
    policy_sweep.emplace(locator.root, locator.decision);
  }

  for (std::size_t index = 0; index < kWonderLocators.size(); ++index) {
    const DecisionLocator locator = kWonderLocators[index];
    const std::unique_ptr<duel::DuelState> state =
        ReplayDecision(*game, locator);
    const std::int16_t wonder_id =
        static_cast<std::int16_t>(index + 1);
    const std::vector<open_spiel::Action> legal =
        state->LegalActions();
    Check(std::any_of(
        legal.begin(), legal.end(),
        [wonder_id](open_spiel::Action action) {
          const generated::CanonicalAction* canonical =
              generated::DecodeAction(action);
          return canonical != nullptr &&
                 canonical->kind ==
                     generated::ActionKind::kConstructWonder &&
                 canonical->arguments[1] == wonder_id;
        }));
    policy_sweep.emplace(locator.root, locator.decision);
  }

  std::array<bool, 6> structurally_reachable_payments{};
  structurally_reachable_payments[
      static_cast<std::size_t>(generated::Resource::kCoin)] = true;
  for (const generated::BuildingData& building :
       generated::kBuildings) {
    if ((building.type != generated::BuildingType::kYellow &&
         building.type != generated::BuildingType::kRed &&
         building.type != generated::BuildingType::kGreen) ||
        building.item.cost[generated::Resource::kCoin] == 0) {
      continue;
    }
    for (std::size_t resource =
             static_cast<std::size_t>(generated::Resource::kClay);
         resource <
         static_cast<std::size_t>(generated::Resource::kCount);
         ++resource) {
      if (building.item.cost[
              static_cast<generated::Resource>(resource)] > 0) {
        structurally_reachable_payments[resource] = true;
      }
    }
  }
  Check((structurally_reachable_payments ==
         std::array<bool, 6>{true, true, false, false, true, true}));
  for (const auto& [resource, locator] :
       kReachablePaymentLocators) {
    const std::unique_ptr<duel::DuelState> state =
        ReplayDecision(*game, locator);
    const open_spiel::Action payment = duel::PaymentAction(resource);
    const std::vector<open_spiel::Action> legal =
        state->LegalActions();
    Check(std::binary_search(legal.begin(), legal.end(), payment));
    policy_sweep.emplace(locator.root, locator.decision);
  }

  bool tuned_choice_changed = false;
  for (const auto& [root, decision] : policy_sweep) {
    const std::unique_ptr<duel::DuelState> state =
        ReplayDecision(*game, {root, decision});
    CheckFinite(heuristic.EvaluateState(
        *state, state->CurrentPlayer()));
    const std::vector<open_spiel::Action> legal =
        state->LegalActions();
    const open_spiel::Action greedy_action = greedy.Step(*state);
    const auto tuned_action = scaled_bot.Step(*state);
    Check(std::binary_search(legal.begin(), legal.end(), tuned_action));
    tuned_choice_changed |= tuned_action != greedy_action;
    Check(unit.Step(*state) == greedy_action);
    Check(greedy.Step(*state) == greedy_action);
    const open_spiel::Action one_step_action =
        one_step.Step(*state);
    Check(std::binary_search(legal.begin(), legal.end(),
                             greedy_action));
    Check(std::binary_search(legal.begin(), legal.end(),
                             one_step_action));
  }
  Check(tuned_choice_changed);
}
