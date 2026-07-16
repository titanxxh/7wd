#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <optional>
#include <source_location>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include "cpp/game/duel_rules.h"
#include "cpp/game/seven_wonders_duel.h"
#include "cpp/testing/duel_fixture_builder.h"
#include "open_spiel/spiel.h"
#include "open_spiel/tests/basic_tests.h"

namespace duel = open_spiel::seven_wonders_duel;
namespace duel_testing = open_spiel::seven_wonders_duel::testing;
namespace generated = open_spiel::seven_wonders_duel::generated;
namespace rules = open_spiel::seven_wonders_duel::rules;

constexpr std::uint64_t kRootSeedStart = 100000;
constexpr std::uint64_t kRootSeedEnd = 199999;
constexpr std::size_t kTrajectoryCount =
    static_cast<std::size_t>(kRootSeedEnd - kRootSeedStart + 1);
static_assert(kTrajectoryCount == 100000);

void Check(bool condition,
           std::source_location location = std::source_location::current()) {
  if (!condition) {
    std::fprintf(stderr, "check failed at line %u\n", location.line());
    std::abort();
  }
}

duel::DuelState& AsDuel(open_spiel::State& state) {
  auto* duel_state = dynamic_cast<duel::DuelState*>(&state);
  Check(duel_state != nullptr);
  return *duel_state;
}

std::uint64_t Next(std::uint64_t& value) {
  value += 0x9e3779b97f4a7c15ULL;
  std::uint64_t result = value;
  result = (result ^ (result >> 30)) * 0xbf58476d1ce4e5b9ULL;
  result = (result ^ (result >> 27)) * 0x94d049bb133111ebULL;
  return result ^ (result >> 31);
}

std::uint64_t Mix(std::uint64_t hash, std::uint64_t value) {
  hash ^= value + 0x9e3779b97f4a7c15ULL + (hash << 6) + (hash >> 2);
  return hash;
}

std::uint64_t HashText(std::string_view value, std::uint64_t seed) {
  std::uint64_t hash = seed;
  for (const unsigned char byte : value) {
    hash ^= byte;
    hash *= 1099511628211ULL;
  }
  return hash;
}

std::uint64_t HashActions(const std::vector<open_spiel::Action>& actions) {
  std::uint64_t hash = 1469598103934665603ULL;
  for (const open_spiel::Action action : actions) {
    hash = Mix(hash, static_cast<std::uint64_t>(action));
  }
  return Mix(hash, actions.size());
}

std::uint64_t HashTensor(const std::vector<float>& tensor) {
  std::uint64_t hash = 1099511628211ULL;
  for (const float value : tensor) {
    hash = Mix(hash, std::bit_cast<std::uint32_t>(value));
  }
  return hash;
}

struct AuditKey {
  std::uint64_t first = 1469598103934665603ULL;
  std::uint64_t second = 1099511628211ULL;
};

void AddKey(AuditKey& key, std::uint64_t value) {
  key.first = Mix(key.first, value);
  key.second = Mix(key.second, value ^ 0xd6e8feb86659fd93ULL);
}

void AddNode(AuditKey& key, const duel::NodeFrame& node) {
  AddKey(key, static_cast<std::uint64_t>(node.kind));
  AddKey(key, static_cast<std::uint64_t>(node.actor));
  AddKey(key, node.source);
}

void AddVisibleEvent(AuditKey& key, const duel::VisibleEvent& event) {
  AddKey(key, static_cast<std::uint64_t>(event.kind));
  AddKey(key, static_cast<std::uint64_t>(event.actor));
  AddKey(key, static_cast<std::uint64_t>(event.action));
  AddKey(key, static_cast<std::uint64_t>(event.material));
  if (event.kind == duel::VisibleEventKind::kMaterialDiscovered ||
      (event.kind == duel::VisibleEventKind::kPrivateActionOccurred &&
       event.zone != duel::Zone::kBox)) {
    AddKey(key, static_cast<std::uint64_t>(event.zone));
    AddKey(key, static_cast<std::uint64_t>(event.position));
    AddKey(key, static_cast<std::uint64_t>(event.owner));
    AddKey(key, event.flags);
  }
}

AuditKey ObservationKey(const duel::DuelStateData& data,
                        open_spiel::Player player) {
  AuditKey key;
  AddKey(key, player);
  AddNode(key, data.current);
  AddKey(key, data.players[0].coins);
  AddKey(key, data.players[1].coins);
  AddKey(key, data.players[0].astarte_coins);
  AddKey(key, data.players[1].astarte_coins);
  AddKey(key, data.tracks.age);
  AddKey(key, data.tracks.game_start_player);
  AddKey(key, data.tracks.age_start_player);
  AddKey(key, data.tracks.conflict_position);
  AddKey(key, data.tracks.minerva_position.has_value());
  AddKey(key, data.tracks.minerva_position.value_or(0));
  for (const duel::MilitaryTokenState token : data.tracks.military_tokens) {
    AddKey(key, static_cast<std::uint64_t>(token));
  }
  AddKey(key, static_cast<std::uint64_t>(data.terminal.reason));
  AddKey(key, data.terminal.winner);
  for (open_spiel::Player owner = 0; owner < 2; ++owner) {
    for (const std::uint8_t influence : data.senate_influence[owner]) {
      AddKey(key, influence);
    }
    AddKey(key, data.senate_reserve[owner]);
  }
  AddKey(key, data.pending.size());
  for (const duel::NodeFrame& node : data.pending) AddNode(key, node);
  AddKey(key, data.pending_turn.has_value());
  if (data.pending_turn.has_value()) {
    AddKey(key, data.pending_turn->actor);
    AddKey(key, data.pending_turn->extra_turn);
  }
  AddKey(key, static_cast<std::uint64_t>(
                  data.pending_opponent_building_type));
  AddKey(key, data.may_trigger_prepared_conspiracy);

  std::uint64_t placement_sum_first = 0;
  std::uint64_t placement_square_first = 0;
  std::uint64_t placement_sum_second = 0;
  std::uint64_t placement_square_second = 0;
  const std::uint8_t player_bit = duel::KnownToPlayer(player);
  for (std::size_t index = 0; index < data.materials.size(); ++index) {
    const duel::MaterialPlacement& placement = data.materials[index];
    duel::MaterialFlags visible_flags =
        placement.flags & duel::kPublicMaterialFlags;
    if ((placement.known_to & player_bit) != 0) {
      visible_flags |= placement.flags & ~duel::kPublicMaterialFlags;
    }
    AuditKey placement_key;
    AddKey(placement_key,
           (placement.known_to & player_bit) != 0 ? index + 1 : 0);
    AddKey(placement_key, static_cast<std::uint64_t>(placement.zone));
    AddKey(placement_key, static_cast<std::uint64_t>(placement.position));
    AddKey(placement_key, static_cast<std::uint64_t>(placement.owner));
    AddKey(placement_key, visible_flags);
    placement_sum_first += placement_key.first;
    placement_square_first += placement_key.first * placement_key.first;
    placement_sum_second += placement_key.second;
    placement_square_second += placement_key.second * placement_key.second;
  }
  AddKey(key, placement_sum_first);
  AddKey(key, placement_square_first);
  AddKey(key, placement_sum_second);
  AddKey(key, placement_square_second);
  return key;
}

struct InformationAuditRecord {
  std::uint64_t key_first;
  std::uint64_t key_second;
  std::uint64_t signature;
  std::uint64_t locator;
};

struct InformationAuditSummary {
  std::size_t information_record_count;
  std::size_t information_set_count;
  std::size_t non_singleton_group_count;
  std::size_t max_group_size;
  std::size_t string_sample_count;
  std::size_t tensor_sample_count;
};

InformationAuditSummary SummarizeInformationAudit(
    const std::vector<InformationAuditRecord>& records);

std::string FormatInformationAuditSummary(
    const InformationAuditSummary& summary, std::uint64_t root_seed_start,
    std::uint64_t root_seed_end, std::size_t trajectory_count);

void InformationAuditSummaryReportsRequiredFields() {
  const std::vector<InformationAuditRecord> records{
      {64, 1, 7, 0}, {64, 1, 7, 1}, {65, 2, 9, 2}};
  const InformationAuditSummary summary = SummarizeInformationAudit(records);
  Check(summary.information_record_count == 3);
  Check(summary.information_set_count == 2);
  Check(summary.non_singleton_group_count == 1);
  Check(summary.max_group_size == 2);
  Check(summary.string_sample_count == 2);
  Check(summary.tensor_sample_count == 2);
  const std::string first =
      FormatInformationAuditSummary(summary, 100000, 199999, 100000);
  const std::string second =
      FormatInformationAuditSummary(summary, 100000, 199999, 100000);
  Check(first == second);
  Check(first ==
        R"json({"kind":"duel_trajectory_information_audit","root_seed_start":100000,"root_seed_end":199999,"trajectory_count":100000,"chance_seed_rule":"root_seed","action_seed_rule":"root_seed+1000000","information_record_count":3,"information_set_count":2,"information_set_group_rule":"AuditKey(key_first,key_second)","non_singleton_group_count":1,"max_group_size":2,"string_sample_count":2,"tensor_sample_count":2,"string_sample_rule":"(key_first&63)==0","tensor_sample_rule":"(key_first&63)==0","non_singleton_groups_may_be_zero":true,"proof_scope":"stress_only","replaces_pairwise_or_exhaustive_proof":false})json");
}

InformationAuditSummary SummarizeInformationAudit(
    const std::vector<InformationAuditRecord>& records) {
  InformationAuditSummary summary{records.size(), 0, 0, 0, 0, 0};
  std::size_t index = 0;
  while (index < records.size()) {
    std::size_t next = index + 1;
    while (next < records.size() &&
           records[next].key_first == records[index].key_first &&
           records[next].key_second == records[index].key_second) {
      ++next;
    }
    const std::size_t group_size = next - index;
    ++summary.information_set_count;
    if (group_size > 1) ++summary.non_singleton_group_count;
    summary.max_group_size = std::max(summary.max_group_size, group_size);
    index = next;
  }
  for (const InformationAuditRecord& record : records) {
    if ((record.key_first & 63U) == 0) {
      ++summary.string_sample_count;
      ++summary.tensor_sample_count;
    }
  }
  return summary;
}

std::string FormatInformationAuditSummary(
    const InformationAuditSummary& summary, std::uint64_t root_seed_start,
    std::uint64_t root_seed_end, std::size_t trajectory_count) {
  std::string result =
      R"({"kind":"duel_trajectory_information_audit","root_seed_start":)";
  result += std::to_string(root_seed_start);
  result += R"(,"root_seed_end":)" + std::to_string(root_seed_end);
  result += R"(,"trajectory_count":)" + std::to_string(trajectory_count);
  result += R"(,"chance_seed_rule":"root_seed")";
  result += R"(,"action_seed_rule":"root_seed+1000000")";
  result += R"(,"information_record_count":)" +
            std::to_string(summary.information_record_count);
  result += R"(,"information_set_count":)" +
            std::to_string(summary.information_set_count);
  result +=
      R"json(,"information_set_group_rule":"AuditKey(key_first,key_second)")json";
  result += R"(,"non_singleton_group_count":)" +
            std::to_string(summary.non_singleton_group_count);
  result += R"(,"max_group_size":)" +
            std::to_string(summary.max_group_size);
  result += R"(,"string_sample_count":)" +
            std::to_string(summary.string_sample_count);
  result += R"(,"tensor_sample_count":)" +
            std::to_string(summary.tensor_sample_count);
  result +=
      R"(,"string_sample_rule":"(key_first&63)==0","tensor_sample_rule":"(key_first&63)==0","non_singleton_groups_may_be_zero":true,"proof_scope":"stress_only","replaces_pairwise_or_exhaustive_proof":false})";
  return result;
}

std::uint64_t Locator(std::uint64_t root_seed, int decision,
                      open_spiel::Player player) {
  return (root_seed << 24) |
         (static_cast<std::uint64_t>(decision) << 8) |
         static_cast<std::uint64_t>(player);
}

std::uint64_t AuditTensor(const duel::DuelState& state,
                          open_spiel::Player player) {
  const auto& data = duel_testing::DuelFixtureBuilder::Data(state);
  std::vector<float> observation(duel::kObservationTensorSize);
  std::vector<float> information(duel::kInformationStateTensorSize);
  state.ObservationTensor(player, &observation);
  state.InformationStateTensor(player, &information);
  Check(std::equal(observation.begin(), observation.end(),
                   information.begin()));

  std::size_t offset = duel::kObservationHeaderWidth;
  for (std::size_t index = 0; index < generated::kMaterialCount; ++index) {
    const int encoded_material = static_cast<int>(information[offset + 1]);
    if (encoded_material > 0) {
      Check(encoded_material <= generated::kMaterialCount);
      Check((data.materials[encoded_material - 1].known_to &
             duel::KnownToPlayer(player)) != 0);
    }
    offset += duel::kPlacementTensorWidth;
  }
  Check(offset == duel::kObservationTensorSize);

  const std::size_t used =
      duel::kObservationTensorSize +
      data.visible_history[player].size() * duel::kVisibleEventTensorWidth;
  Check(used <= information.size());
  Check(std::all_of(information.begin() + used, information.end(),
                    [](float value) { return value == 0; }));
  return HashTensor(information);
}

void RecordInformationState(const duel::DuelState& state,
                            std::uint64_t root_seed, int decision,
                            const std::vector<open_spiel::Action>& actions,
                            const AuditKey& visible_history,
                            std::vector<InformationAuditRecord>& records) {
  const open_spiel::Player player = state.CurrentPlayer();
  AuditKey key = ObservationKey(
      duel_testing::DuelFixtureBuilder::Data(state), player);
  AddKey(key, visible_history.first);
  AddKey(key, visible_history.second);
  std::uint64_t tensor_hash = 0;
  if ((key.first & 63U) == 0) {
    const std::string information = state.InformationStateString(player);
    tensor_hash = Mix(AuditTensor(state, player),
                     HashText(information, 1469598103934665603ULL));
    tensor_hash = Mix(
        tensor_hash, HashText(information, 1099511628211ULL));
    static_cast<void>(AuditTensor(state, 1 - player));
  }
  const std::uint64_t signature = Mix(HashActions(actions), tensor_hash);
  records.push_back({key.first, key.second, signature,
                     Locator(root_seed, decision, player)});
}

enum Mechanism : std::uint16_t {
  kConspiracyObtained = 1U << 0,
  kConspiracyPrepared = 1U << 1,
  kConspiracyTriggered = 1U << 2,
  kMythologyAcquired = 1U << 3,
  kDivinityPlaced = 1U << 4,
  kDivinityActivated = 1U << 5,
  kOfferingAcquired = 1U << 6,
  kOfferingUsed = 1U << 7,
  kPantheonWonder = 1U << 8,
  kSenatorBuilt = 1U << 9,
  kInfluencePlaced = 1U << 10,
  kSenateControlChanged = 1U << 11,
  kDecreeControlled = 1U << 12,
  kAgoraWonder = 1U << 13,
};

constexpr std::uint16_t kAllMechanisms = (1U << 14) - 1;

std::optional<open_spiel::Player> ChamberController(
    const duel::DuelStateData& data, std::size_t chamber) {
  if (data.senate_influence[0][chamber] ==
      data.senate_influence[1][chamber]) {
    return std::nullopt;
  }
  return data.senate_influence[0][chamber] >
                 data.senate_influence[1][chamber]
             ? std::optional<open_spiel::Player>{0}
             : std::optional<open_spiel::Player>{1};
}

void RecordOwnedTokens(const duel::DuelStateData& data,
                       std::uint16_t& mechanisms) {
  for (duel::MaterialIndex material = 0;
       material < generated::kMaterialCount; ++material) {
    const auto ref = duel::ToMaterialRef(material);
    const auto& placement = data.materials[material];
    if (!ref || placement.zone != duel::Zone::kPlayerArea ||
        placement.owner < 0) {
      continue;
    }
    if (ref->kind == duel::MaterialKind::kMythology) {
      mechanisms |= kMythologyAcquired;
    } else if (ref->kind == duel::MaterialKind::kOffering) {
      mechanisms |= kOfferingAcquired;
    }
  }
}

void RecordAction(open_spiel::Action action, std::uint16_t& mechanisms,
                  std::uint16_t& prepared_conspiracies) {
  const auto* canonical = generated::DecodeAction(action);
  if (canonical == nullptr) return;
  switch (canonical->kind) {
    case generated::ActionKind::kChooseConspiracy:
      mechanisms |= kConspiracyObtained;
      break;
    case generated::ActionKind::kPrepareConspiracy:
      mechanisms |= kConspiracyPrepared;
      prepared_conspiracies |= 1U << (canonical->arguments[1] - 1);
      break;
    case generated::ActionKind::kTriggerConspiracy:
      if ((prepared_conspiracies &
           (1U << (canonical->arguments[0] - 1))) != 0) {
        mechanisms |= kConspiracyTriggered;
      }
      break;
    case generated::ActionKind::kChooseAndPlaceDivinity:
      mechanisms |= kDivinityPlaced;
      break;
    case generated::ActionKind::kActivateDivinity:
      mechanisms |= kDivinityActivated;
      if (canonical->argument_count > 1) mechanisms |= kOfferingUsed;
      break;
    case generated::ActionKind::kConstructWonder:
      if (canonical->arguments[1] >= 13 && canonical->arguments[1] <= 14) {
        mechanisms |= kAgoraWonder;
      } else if (canonical->arguments[1] >= 15 &&
                 canonical->arguments[1] <= 16) {
        mechanisms |= kPantheonWonder;
      }
      break;
    case generated::ActionKind::kConstructBuilding:
      if (generated::kBuildings[canonical->arguments[0] - 1].type ==
          generated::BuildingType::kSenator) {
        mechanisms |= kSenatorBuilt;
      }
      break;
    case generated::ActionKind::kPlaceInfluence:
      mechanisms |= kInfluencePlaced;
      break;
    default:
      break;
  }
}

struct TrajectoryResult {
  duel::TerminalReason reason;
  int player_decisions;
  int history_length;
  std::uint16_t mechanisms;
};

TrajectoryResult Play(const open_spiel::Game& game, std::uint64_t root_seed,
                      std::string* serialized = nullptr,
                      bool record_mechanisms = false,
                      std::vector<InformationAuditRecord>* audit = nullptr) {
  std::uint64_t chance_seed = root_seed;
  std::uint64_t action_seed = root_seed + 1000000;
  auto state = game.NewInitialState();
  int player_decisions = 0;
  std::uint16_t mechanisms = 0;
  std::uint16_t prepared_conspiracies = 0;
  std::array<std::size_t, 2> visible_sizes{};
  std::array<AuditKey, 2> visible_history_keys{};
  while (!state->IsTerminal()) {
    open_spiel::Action action;
    open_spiel::Player actor = open_spiel::kInvalidPlayer;
    std::optional<duel::ChanceDescriptor> chance_descriptor;
    std::optional<duel::MaterialIndex> selected_material;
    std::optional<std::array<std::vector<duel::VisibleEvent>, 2>>
        visible_prefix;
    if (audit != nullptr && (state->FullHistory().size() & 31U) == 0) {
      visible_prefix =
          duel_testing::DuelFixtureBuilder::Data(AsDuel(*state))
              .visible_history;
    }
    if (state->IsChanceNode()) {
      auto& duel_state = AsDuel(*state);
      const auto descriptor = duel_state.CurrentChanceDescriptor();
      const auto outcomes = state->ChanceOutcomes();
      Check(descriptor.has_value());
      Check(!outcomes.empty());
      Check(outcomes.size() == descriptor->sorted_material_ids.size());
      double total_probability = 0;
      for (std::size_t index = 0; index < outcomes.size(); ++index) {
        Check(outcomes[index].first ==
              static_cast<open_spiel::Action>(index));
        Check(outcomes[index].second > 0);
        total_probability += outcomes[index].second;
      }
      Check(std::abs(total_probability - 1) <= 1e-12);
      action = outcomes[Next(chance_seed) % outcomes.size()].first;
      chance_descriptor = descriptor;
      selected_material = descriptor->sorted_material_ids[action];
    } else {
      const auto actions = state->LegalActions();
      Check(!actions.empty());
      Check(std::is_sorted(actions.begin(), actions.end()));
      Check(std::adjacent_find(actions.begin(), actions.end()) == actions.end());
      for (open_spiel::Action legal : actions) {
        Check(legal >= 0);
        Check(legal < game.NumDistinctActions());
      }
      actor = state->CurrentPlayer();
      if (audit != nullptr) {
        RecordInformationState(AsDuel(*state), root_seed, player_decisions,
                               actions, visible_history_keys[actor], *audit);
      }
      action = actions[Next(action_seed) % actions.size()];
      if (record_mechanisms) {
        RecordAction(action, mechanisms, prepared_conspiracies);
      }
      ++player_decisions;
      Check(player_decisions <= game.MaxGameLength());
    }
    std::array<std::optional<open_spiel::Player>, 6> old_controllers{};
    if (record_mechanisms) {
      const auto& old_data =
          duel_testing::DuelFixtureBuilder::Data(AsDuel(*state));
      for (std::size_t chamber = 0; chamber < old_controllers.size();
           ++chamber) {
        old_controllers[chamber] = ChamberController(old_data, chamber);
      }
    }
    state->ApplyAction(action);
    if (audit != nullptr) {
      const auto& data =
          duel_testing::DuelFixtureBuilder::Data(AsDuel(*state));
      for (open_spiel::Player player = 0; player < 2; ++player) {
        Check(data.visible_history[player].size() >= visible_sizes[player]);
        if (visible_prefix.has_value()) {
          Check(data.visible_history[player].size() >=
                (*visible_prefix)[player].size());
          Check(std::equal((*visible_prefix)[player].begin(),
                           (*visible_prefix)[player].end(),
                           data.visible_history[player].begin()));
        }
        for (std::size_t index = visible_sizes[player];
             index < data.visible_history[player].size(); ++index) {
          AddVisibleEvent(visible_history_keys[player],
                          data.visible_history[player][index]);
        }
      }
      if (actor != open_spiel::kInvalidPlayer) {
        const auto& actor_history = data.visible_history[actor];
        Check(std::any_of(
            actor_history.begin() + visible_sizes[actor], actor_history.end(),
            [actor, action](const duel::VisibleEvent& event) {
              return event.kind == duel::VisibleEventKind::kObservedAction &&
                     event.actor == actor && event.action == action;
            }));
      }
      visible_sizes = {data.visible_history[0].size(),
                       data.visible_history[1].size()};
      if (selected_material.has_value() && state->IsChanceNode()) {
        const auto next_descriptor =
            AsDuel(*state).CurrentChanceDescriptor();
        Check(next_descriptor.has_value());
        if (next_descriptor->scope == chance_descriptor->scope &&
            next_descriptor->invocation_index ==
                chance_descriptor->invocation_index) {
          Check(std::find(next_descriptor->sorted_material_ids.begin(),
                          next_descriptor->sorted_material_ids.end(),
                          *selected_material) ==
                next_descriptor->sorted_material_ids.end());
        }
      }
    }
    if (record_mechanisms) {
      const auto& new_data =
          duel_testing::DuelFixtureBuilder::Data(AsDuel(*state));
      RecordOwnedTokens(new_data, mechanisms);
      for (std::size_t chamber = 0; chamber < old_controllers.size();
           ++chamber) {
        if (old_controllers[chamber] != ChamberController(new_data, chamber)) {
          mechanisms |= kSenateControlChanged;
        }
      }
      for (std::int16_t decree = 1;
           decree <= static_cast<std::int16_t>(generated::kDecrees.size());
           ++decree) {
        if (rules::DecreeController(new_data, decree).has_value()) {
          mechanisms |= kDecreeControlled;
        }
      }
    }
    Check(state->FullHistory().size() <=
          static_cast<std::size_t>(game.MaxHistoryLength()));
  }
  Check(state->CurrentPlayer() == open_spiel::kTerminalPlayerId);
  const auto returns = state->Returns();
  Check(returns.size() == 2);
  Check(returns[0] + returns[1] == 0);
  Check(returns[0] >= game.MinUtility());
  Check(returns[0] <= game.MaxUtility());
  const auto& data = duel_testing::DuelFixtureBuilder::Data(AsDuel(*state));
  Check(data.terminal.reason > duel::TerminalReason::kNone);
  Check(data.terminal.reason < duel::TerminalReason::kCount);
  if (serialized != nullptr) *serialized = state->Serialize();
  return {data.terminal.reason, player_decisions,
          static_cast<int>(state->FullHistory().size()), mechanisms};
}

std::unique_ptr<open_spiel::State> ReplayDecision(
    const open_spiel::Game& game, std::uint64_t root_seed,
    int target_decision) {
  std::uint64_t chance_seed = root_seed;
  std::uint64_t action_seed = root_seed + 1000000;
  auto state = game.NewInitialState();
  int decision = 0;
  while (!state->IsTerminal()) {
    open_spiel::Action action;
    if (state->IsChanceNode()) {
      const auto outcomes = state->ChanceOutcomes();
      action = outcomes[Next(chance_seed) % outcomes.size()].first;
    } else {
      if (decision == target_decision) return state;
      const auto actions = state->LegalActions();
      action = actions[Next(action_seed) % actions.size()];
      ++decision;
    }
    state->ApplyAction(action);
  }
  Check(false);
  return nullptr;
}

void PrintHistory(const open_spiel::State& state) {
  for (const auto& entry : state.FullHistory()) {
    std::fprintf(stderr, "(%d,%lld)", entry.player,
                 static_cast<long long>(entry.action));
  }
  std::fprintf(stderr, "\n");
}

[[noreturn]] void ReportInformationConflict(
    const open_spiel::Game& game, const InformationAuditRecord& left_record,
    const InformationAuditRecord& right_record) {
  const std::uint64_t left_seed = left_record.locator >> 24;
  const std::uint64_t right_seed = right_record.locator >> 24;
  const int left_decision = (left_record.locator >> 8) & 0xffffU;
  const int right_decision = (right_record.locator >> 8) & 0xffffU;
  const open_spiel::Player player = left_record.locator & 0xffU;
  auto left = ReplayDecision(game, left_seed, left_decision);
  auto right = ReplayDecision(game, right_seed, right_decision);
  const std::string left_serialized = left->Serialize();
  const std::string right_serialized = right->Serialize();
  std::fprintf(
      stderr,
      "information conflict player=%d left_seed=%llu left_decision=%d "
      "right_seed=%llu right_decision=%d left_state_hash=%016llx "
      "right_state_hash=%016llx\n",
      player, static_cast<unsigned long long>(left_seed), left_decision,
      static_cast<unsigned long long>(right_seed), right_decision,
      static_cast<unsigned long long>(HashText(
          left_serialized, 1469598103934665603ULL)),
      static_cast<unsigned long long>(HashText(
          right_serialized, 1469598103934665603ULL)));
  PrintHistory(*left);
  PrintHistory(*right);

  const auto& left_history =
      duel_testing::DuelFixtureBuilder::Data(AsDuel(*left))
          .visible_history[player];
  const auto& right_history =
      duel_testing::DuelFixtureBuilder::Data(AsDuel(*right))
          .visible_history[player];
  std::size_t visible_difference = 0;
  while (visible_difference < left_history.size() &&
         visible_difference < right_history.size() &&
         left_history[visible_difference] == right_history[visible_difference]) {
    ++visible_difference;
  }
  std::fprintf(stderr, "first_visible_difference=%zu\n", visible_difference);
  std::fprintf(stderr, "left_information=%s\n",
               left->InformationStateString(player).c_str());
  std::fprintf(stderr, "right_information=%s\n",
               right->InformationStateString(player).c_str());

  const auto left_tensor = left->InformationStateTensor(player);
  const auto right_tensor = right->InformationStateTensor(player);
  std::size_t tensor_difference = 0;
  while (tensor_difference < left_tensor.size() &&
         left_tensor[tensor_difference] == right_tensor[tensor_difference]) {
    ++tensor_difference;
  }
  std::fprintf(stderr, "first_tensor_difference=%zu\n", tensor_difference);
  std::fprintf(stderr, "left_actions=");
  for (const open_spiel::Action action : left->LegalActions()) {
    std::fprintf(stderr, "%lld,", static_cast<long long>(action));
  }
  std::fprintf(stderr, "\nright_actions=");
  for (const open_spiel::Action action : right->LegalActions()) {
    std::fprintf(stderr, "%lld,", static_cast<long long>(action));
  }
  std::fprintf(stderr, "\n");
  std::abort();
}

void ValidateInformationAudit(
    const open_spiel::Game& game,
    std::vector<InformationAuditRecord>& records) {
  std::sort(records.begin(), records.end(),
            [](const InformationAuditRecord& left,
               const InformationAuditRecord& right) {
              return std::tie(left.key_first, left.key_second,
                              left.signature) <
                     std::tie(right.key_first, right.key_second,
                              right.signature);
            });
  for (std::size_t index = 0; index < records.size(); ++index) {
    if (index == 0) continue;
    const bool same_key =
        records[index - 1].key_first == records[index].key_first &&
        records[index - 1].key_second == records[index].key_second;
    if (same_key &&
        records[index - 1].signature != records[index].signature) {
      ReportInformationConflict(game, records[index - 1], records[index]);
    }
  }
  const InformationAuditSummary summary = SummarizeInformationAudit(records);
  const std::string report = FormatInformationAuditSummary(
      summary, kRootSeedStart, kRootSeedEnd, kTrajectoryCount);
  Check(report == FormatInformationAuditSummary(
                      summary, kRootSeedStart, kRootSeedEnd,
                      kTrajectoryCount));
  std::printf("%s\n", report.c_str());
}

void OpenSpielCommonChecksPass() {
  open_spiel::testing::LoadGameTest("seven_wonders_duel");
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  open_spiel::testing::ChanceOutcomesTest(*game);
  open_spiel::testing::RandomSimTest(*game, 4, true, false, true);
}

void OneFixedSeedGameExercisesAllExtensions() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  const auto result = Play(*game, kRootSeedStart, nullptr, true);
  std::printf("coverage_seed=%llu mask=%u missing=%u\n",
              static_cast<unsigned long long>(kRootSeedStart),
              result.mechanisms, kAllMechanisms & ~result.mechanisms);
  Check(result.mechanisms == kAllMechanisms);
}

void FixedSeedFullGameStressIsDeterministicAndBounded() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  std::array<int, static_cast<std::size_t>(duel::TerminalReason::kCount)>
      terminal_counts{};
  std::vector<InformationAuditRecord> information_audit;
  information_audit.reserve(10000000);
  std::string first_serialized;
  int maximum_decisions = 0;
  int maximum_history = 0;
  for (std::uint64_t root_seed = kRootSeedStart; root_seed <= kRootSeedEnd;
       ++root_seed) {
    const TrajectoryResult result = Play(
        *game, root_seed,
        root_seed == kRootSeedStart ? &first_serialized : nullptr, false,
        &information_audit);
    ++terminal_counts[static_cast<std::size_t>(result.reason)];
    maximum_decisions = std::max(maximum_decisions, result.player_decisions);
    maximum_history = std::max(maximum_history, result.history_length);
  }
  ValidateInformationAudit(*game, information_audit);
  std::string replay_serialized;
  Play(*game, kRootSeedStart, &replay_serialized);
  Check(replay_serialized == first_serialized);
  int completed = 0;
  for (int count : terminal_counts) completed += count;
  Check(completed == static_cast<int>(kTrajectoryCount));
  std::printf(
      "trajectories=100000 military=%d scientific=%d political=%d "
      "civilian=%d draw=%d max_decisions=%d max_history=%d\n",
      terminal_counts[static_cast<std::size_t>(duel::TerminalReason::kMilitary)],
      terminal_counts[static_cast<std::size_t>(
          duel::TerminalReason::kScientific)],
      terminal_counts[static_cast<std::size_t>(
          duel::TerminalReason::kPolitical)],
      terminal_counts[static_cast<std::size_t>(duel::TerminalReason::kCivilian)],
      terminal_counts[static_cast<std::size_t>(duel::TerminalReason::kDraw)],
      maximum_decisions, maximum_history);
}

int main() {
  InformationAuditSummaryReportsRequiredFields();
  OpenSpielCommonChecksPass();
  OneFixedSeedGameExercisesAllExtensions();
  FixedSeedFullGameStressIsDeterministicAndBounded();
}
