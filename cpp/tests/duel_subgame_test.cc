#include "cpp/testing/duel_subgame.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <source_location>
#include <string>
#include <vector>

#include "cpp/game/seven_wonders_duel.h"
#include "cpp/generated/action_registry.h"
#include "cpp/testing/duel_fixture_builder.h"
#include "cpp/testing/duel_subgame_fixtures.h"
#include "open_spiel/policy.h"
#include "open_spiel/spiel.h"

namespace duel = open_spiel::seven_wonders_duel;
namespace generated = open_spiel::seven_wonders_duel::generated;
namespace testing = open_spiel::seven_wonders_duel::testing;

void Check(bool condition,
           std::source_location location = std::source_location::current()) {
  if (!condition) {
    std::fprintf(stderr, "check failed at line %u\n", location.line());
    std::abort();
  }
}

bool HasActionKind(const open_spiel::State& state, generated::ActionKind kind) {
  const auto actions = state.LegalActions();
  return std::any_of(actions.begin(), actions.end(), [kind](auto action) {
    const auto* canonical = generated::DecodeAction(action);
    return canonical != nullptr && canonical->kind == kind;
  });
}

std::string ConditionValue(
    const std::vector<std::pair<std::string, std::string>>& conditions,
    const std::string& key) {
  const auto match = std::find_if(
      conditions.begin(), conditions.end(),
      [&](const auto& condition) { return condition.first == key; });
  Check(match != conditions.end());
  return match->second;
}

std::vector<std::string> CanonicalMeanings(const open_spiel::State& state) {
  std::vector<std::string> meanings;
  for (open_spiel::Action action : state.LegalActions()) {
    const auto* canonical = generated::DecodeAction(action);
    meanings.push_back(canonical == nullptr
                           ? state.ActionToString(state.CurrentPlayer(), action)
                           : std::string(generated::ActionToString(action)));
  }
  return meanings;
}

std::vector<duel::MaterialIndex> ChangedMaterials(
    const duel::DuelState& left, const duel::DuelState& right) {
  std::vector<duel::MaterialIndex> changed;
  const auto& left_materials = testing::DuelFixtureBuilder::Data(left).materials;
  const auto& right_materials =
      testing::DuelFixtureBuilder::Data(right).materials;
  Check(left_materials.size() == right_materials.size());
  for (duel::MaterialIndex material = 0; material < left_materials.size();
       ++material) {
    if (left_materials[material] != right_materials[material]) {
      changed.push_back(material);
    }
  }
  return changed;
}

void AddSetDifference(const std::vector<duel::MaterialIndex>& left,
                      const std::vector<duel::MaterialIndex>& right,
                      std::vector<duel::MaterialIndex>* changed) {
  for (duel::MaterialIndex material : left) {
    if (std::find(right.begin(), right.end(), material) == right.end()) {
      changed->push_back(material);
    }
  }
}

std::vector<duel::MaterialIndex> ChangedChanceMaterials(
    const std::array<testing::DuelSubgameWorldProvenance, 2>& provenance) {
  const auto& left = provenance[0].chance_prefix;
  const auto& right = provenance[1].chance_prefix;
  Check(left.size() == right.size());
  std::vector<duel::MaterialIndex> changed;
  std::size_t changed_entries = 0;
  for (std::size_t index = 0; index < left.size(); ++index) {
    Check(left[index].scope == right[index].scope);
    Check(left[index].invocation_index == right[index].invocation_index);
    if (left[index] == right[index]) continue;
    ++changed_entries;
    AddSetDifference(left[index].initial_candidates,
                     right[index].initial_candidates, &changed);
    AddSetDifference(right[index].initial_candidates,
                     left[index].initial_candidates, &changed);
    Check(left[index].outcome.size() == right[index].outcome.size());
    for (std::size_t outcome = 0; outcome < left[index].outcome.size();
         ++outcome) {
      if (left[index].outcome[outcome] != right[index].outcome[outcome]) {
        changed.push_back(left[index].outcome[outcome]);
        changed.push_back(right[index].outcome[outcome]);
      }
    }
  }
  Check(changed_entries > 0);
  std::sort(changed.begin(), changed.end());
  changed.erase(std::unique(changed.begin(), changed.end()), changed.end());
  return changed;
}

bool HasPoliticalWinAndContinuation(const open_spiel::State& state) {
  bool wins = false;
  bool continues = false;
  for (open_spiel::Action action : state.LegalActions()) {
    const auto child = state.Child(action);
    const auto* duel_child = dynamic_cast<const duel::DuelState*>(child.get());
    Check(duel_child != nullptr);
    if (testing::DuelFixtureBuilder::Data(*duel_child).terminal.reason ==
        duel::TerminalReason::kPolitical) {
      wins = true;
    } else {
      continues = true;
    }
  }
  return wins && continues;
}

int PlayerZeroReturnMask(const open_spiel::State& state) {
  if (state.IsTerminal()) {
    const double value = state.Returns()[0];
    return value < 0 ? 1 : value > 0 ? 4 : 2;
  }
  int mask = 0;
  for (open_spiel::Action action : state.LegalActions()) {
    mask |= PlayerZeroReturnMask(*state.Child(action));
  }
  return mask;
}

void CheckCounterfactualPair(
    const std::shared_ptr<const open_spiel::Game>& game,
    const testing::DuelCounterfactualPair& pair) {
  Check(!pair.hidden_axis.empty());
  Check(pair.viewer == 0 || pair.viewer == 1);
  Check(!pair.reveal_actions.empty());
  Check(!pair.reveal_witness.empty());
  auto left = testing::ReplayFixtureWorld(game, pair.provenance[0]);
  auto right = testing::ReplayFixtureWorld(game, pair.provenance[1]);
  Check(left->Serialize() == pair.serialized_states[0]);
  Check(right->Serialize() == pair.serialized_states[1]);
  Check(left->Serialize() != right->Serialize());
  Check(left->CurrentPlayer() == pair.viewer);
  Check(right->CurrentPlayer() == pair.viewer);
  Check(left->ObservationString(pair.viewer) ==
        right->ObservationString(pair.viewer));
  Check(left->InformationStateString(pair.viewer) ==
        right->InformationStateString(pair.viewer));
  Check(left->ObservationTensor(pair.viewer) ==
        right->ObservationTensor(pair.viewer));
  Check(left->InformationStateTensor(pair.viewer) ==
        right->InformationStateTensor(pair.viewer));
  Check(left->LegalActions() == right->LegalActions());
  Check(CanonicalMeanings(*left) == CanonicalMeanings(*right));
  Check(pair.provenance[0].public_action_prefix ==
        pair.provenance[1].public_action_prefix);
  Check(pair.provenance[0].public_state_hash ==
        pair.provenance[1].public_state_hash);
  open_spiel::UniformPolicy policy;
  Check(policy.GetStatePolicy(*left, pair.viewer) ==
        policy.GetStatePolicy(*right, pair.viewer));
  const std::vector<duel::MaterialIndex> material_difference =
      ChangedMaterials(*left, *right);
  Check(material_difference.size() == 2);
  for (duel::MaterialIndex material : material_difference) {
    const auto ref = duel::ToMaterialRef(material);
    Check(ref.has_value());
    Check(ref->kind == pair.hidden_material_kind);
  }
  Check(ChangedChanceMaterials(pair.provenance) == material_difference);
  Check(ConditionValue(pair.provenance[0].conditioning_variables,
                       "setup_seed") ==
        ConditionValue(pair.provenance[1].conditioning_variables,
                       "setup_seed"));
  for (const auto& provenance : pair.provenance) {
    Check(!provenance.replay_prefix.empty());
    Check(!provenance.chance_prefix.empty());
    Check(provenance.unnormalized_chance_reach_weight > 0);
    Check(std::abs(std::log(provenance.unnormalized_chance_reach_weight) -
                   provenance.log_chance_reach_probability) <= 1e-12);
    Check(std::any_of(provenance.conditioning_variables.begin(),
                      provenance.conditioning_variables.end(),
                      [&](const auto& condition) {
                        return condition.first == "counterfactual_axis" &&
                               condition.second == pair.hidden_axis;
                      }));
  }
  Check(pair.provenance[0].chance_prefix != pair.provenance[1].chance_prefix);
  const open_spiel::Player other = 1 - pair.viewer;
  if (pair.hidden_axis == "opponent_private_divinity_candidates") {
    Check(left->InformationStateString(other) !=
          right->InformationStateString(other));
  } else if (pair.hidden_axis == "future_divinity_deck_order") {
    Check(left->InformationStateString(other) ==
          right->InformationStateString(other));
  }
  for (std::size_t index = 0; index < pair.reveal_actions.size(); ++index) {
    const auto actions = pair.reveal_actions[index];
    const auto left_legal = left->LegalActions();
    const auto right_legal = right->LegalActions();
    Check(std::binary_search(left_legal.begin(), left_legal.end(), actions[0]));
    Check(
        std::binary_search(right_legal.begin(), right_legal.end(), actions[1]));
    left->ApplyAction(actions[0]);
    right->ApplyAction(actions[1]);
    if (index + 1 < pair.reveal_actions.size()) {
      Check(left->InformationStateString(pair.viewer) ==
            right->InformationStateString(pair.viewer));
    }
  }
  Check(left->InformationStateString(pair.viewer) !=
        right->InformationStateString(pair.viewer));
}

void CheckContractPrefix(const std::shared_ptr<const open_spiel::Game>& game,
                         const testing::DuelContractPrefixEvidence& evidence) {
  Check(!evidence.contract.empty());
  const auto replay = testing::ReplayFixtureWorld(game, evidence.provenance);
  Check(replay->Serialize() == evidence.serialized_state);
  const auto& data = testing::DuelFixtureBuilder::Data(*replay);
  Check(data.current.kind == evidence.boundary);
  Check(testing::PublicStateHash(*replay) ==
        evidence.provenance.public_state_hash);
  Check(evidence.provenance.unnormalized_chance_reach_weight > 0);
  Check(std::any_of(evidence.provenance.conditioning_variables.begin(),
                    evidence.provenance.conditioning_variables.end(),
                    [&](const auto& condition) {
                      return condition.first == "wonder_contract" &&
                             condition.second == evidence.contract;
                    }));
  if (evidence.contract == "W06") {
    Check(evidence.boundary == duel::NodeKind::kChooseProgressTokenFromBox);
    const auto candidates = std::count_if(
        data.materials.begin(), data.materials.end(),
        [&](const auto& placement) {
          return placement.zone == duel::Zone::kSelection &&
                 placement.known_to == duel::KnownToPlayer(data.current.actor);
        });
    Check(candidates == 3);
  } else if (evidence.contract == "W13") {
    Check(evidence.boundary == duel::NodeKind::kChooseConspiracy);
    Check(replay->LegalActions().size() == 2);
  } else if (evidence.contract == "W16") {
    Check(evidence.boundary == duel::NodeKind::kChooseDivinityDeck);
    const auto source = duel::DecodeMaterialNodeSource(data.current.source);
    Check(source.has_value());
    Check(duel::ToMaterialRef(*source) ==
          duel::MaterialRef{duel::MaterialKind::kWonder, 16});
  } else {
    Check(false);
  }
}

int main() {
  const auto duel_game = open_spiel::LoadGame("seven_wonders_duel");
  const testing::DuelSubgameFixture age_three =
      testing::BuildAgeThreeHiddenBuildingFixture(duel_game);
  const auto subgame = age_three.game;

  auto root = subgame->NewInitialState();
  Check(root->IsChanceNode());
  Check(root->FullHistory().empty());
  Check(root->ChanceOutcomes() ==
        open_spiel::ActionsAndProbs(
            {{0, 0.25}, {1, 0.25}, {2, 0.25}, {3, 0.25}}));
  Check(root->ObservationString(0) != root->ObservationString(1));
  const auto root_observation = root->ObservationTensor(0);
  Check(std::all_of(root_observation.begin(), root_observation.end(),
                    [](float value) { return value == 0; }));

  auto left = root->Child(0);
  auto right = root->Child(1);
  Check(left->FullHistory().size() == 1);
  Check(right->FullHistory().size() == 1);
  Check(left->LegalActions() == right->LegalActions());
  for (open_spiel::Player player = 0; player < 2; ++player) {
    Check(left->ObservationString(player) == right->ObservationString(player));
    Check(left->InformationStateString(player) ==
          right->InformationStateString(player));
    Check(left->ObservationTensor(player) == right->ObservationTensor(player));
    Check(left->InformationStateTensor(player) ==
          right->InformationStateTensor(player));
  }

  const std::string serialized = left->Serialize();
  const auto restored = subgame->DeserializeState(serialized);
  Check(restored->ToString() == left->ToString());
  Check(restored->FullHistory() == left->FullHistory());
  Check(restored->LegalActions() == left->LegalActions());
  const auto clone = left->Clone();
  Check(clone->ToString() == left->ToString());
  Check(clone->FullHistory() == left->FullHistory());

  const open_spiel::Action action = left->LegalActions().front();
  left->ApplyAction(action);
  Check(left->FullHistory().size() == 2);
  Check(subgame->NumDistinctActions() == duel_game->NumDistinctActions());
  Check(subgame->MaxChanceOutcomes() >= 2);

  auto late_root = age_three.game->NewInitialState();
  auto late_world_zero = late_root->Child(0);
  auto late_world_one = late_root->Child(1);
  Check(
      late_world_zero->InformationStateString(
          late_world_zero->CurrentPlayer()) ==
      late_world_one->InformationStateString(late_world_one->CurrentPlayer()));
  Check(late_world_zero->LegalActions() == late_world_one->LegalActions());
  Check(age_three.draft_count == 5);

  const std::vector<testing::DuelSubgameFixture> fixtures{
      age_three, testing::BuildPrivateConspiracyFixture(duel_game),
      testing::BuildPantheonPrivateSelectionFixture(duel_game),
      testing::BuildAgoraSenateEndgameFixture(duel_game)};
  std::vector<const testing::DuelCounterfactualPair*> counterfactuals;
  for (const auto& fixture : fixtures) {
    for (const auto& pair : fixture.counterfactuals) {
      counterfactuals.push_back(&pair);
    }
  }
  const std::array<std::string, 5> expected_axes{
      "unrevealed_building", "unrevealed_decree", "opponent_private_conspiracy",
      "opponent_private_divinity_candidates", "future_divinity_deck_order"};
  Check(counterfactuals.size() == expected_axes.size());
  for (const std::string& axis : expected_axes) {
    const auto pair = std::find_if(
        counterfactuals.begin(), counterfactuals.end(),
        [&](const auto* candidate) { return candidate->hidden_axis == axis; });
    Check(pair != counterfactuals.end());
    Check(std::count_if(counterfactuals.begin(), counterfactuals.end(),
                        [&](const auto* candidate) {
                          return candidate->hidden_axis == axis;
                        }) == 1);
    CheckCounterfactualPair(duel_game, **pair);
    std::printf("counterfactual=%s witness=%s\n", axis.c_str(),
                (*pair)->reveal_witness.c_str());
  }
  std::vector<const testing::DuelContractPrefixEvidence*> contract_prefixes;
  for (const auto& fixture : fixtures) {
    for (const auto& evidence : fixture.contract_prefixes) {
      contract_prefixes.push_back(&evidence);
    }
  }
  const std::array<std::string, 3> expected_contracts{"W06", "W13", "W16"};
  Check(contract_prefixes.size() == expected_contracts.size());
  for (const std::string& contract : expected_contracts) {
    const auto evidence = std::find_if(
        contract_prefixes.begin(), contract_prefixes.end(),
        [&](const auto* candidate) { return candidate->contract == contract; });
    Check(evidence != contract_prefixes.end());
    CheckContractPrefix(duel_game, **evidence);
    std::printf("contract_prefix=%s history=%zu\n", contract.c_str(),
                (*evidence)->provenance.replay_prefix.size());
  }
  for (const testing::DuelSubgameFixture& fixture : fixtures) {
    Check(fixture.game != nullptr);
    Check(fixture.conditional_root.starts_with("conditional-root-v1;"));
    Check(fixture.provenance.size() == fixture.game->Worlds().size());
    Check(fixture.game->CachedNodeCount() == fixture.node_count);
    const std::size_t expected_worlds =
        fixture.name == "age_three_hidden_building"    ? 4
        : fixture.name == "pantheon_private_selection" ? 2
                                                       : 11;
    Check(fixture.game->Worlds().size() == expected_worlds);
    Check(fixture.game->ConditionalRoot() == fixture.conditional_root);
    Check(ConditionValue(fixture.root_conditioning_variables,
                         "enumerated_worlds") ==
          std::to_string(expected_worlds));
    Check(ConditionValue(fixture.root_conditioning_variables,
                         "public_state_hash") ==
          fixture.provenance.front().public_state_hash);
    Check(!ConditionValue(fixture.root_conditioning_variables,
                          "hidden_axis")
               .empty());
    Check(!ConditionValue(fixture.root_conditioning_variables,
                          "enumeration_rule")
               .empty());
    Check(ConditionValue(fixture.root_conditioning_variables,
                         "fixed_outside_axis") == "true");
    const testing::DuelInformationSetAudit audit =
        fixture.game->AuditInformationSets();
    Check(audit.conditional_root == fixture.conditional_root);
    Check(audit.player_decision_nodes > 0);
    Check(audit.information_sets > 0);
    Check(audit.non_singleton_information_sets > 0);
    Check(audit.max_group_size >= 2);
    Check(!audit.reveal_witness.empty());
    double weight_sum = 0;
    for (const testing::DuelSubgameWorldProvenance& provenance :
         fixture.provenance) {
      Check(!provenance.replay_prefix.empty());
      Check(!provenance.public_action_prefix.empty());
      Check(!provenance.chance_prefix.empty());
      Check(provenance.public_state_hash.starts_with("public-v1:"));
      Check(!provenance.conditioning_variables.empty());
      Check(std::isfinite(provenance.log_chance_reach_probability));
      Check(provenance.unnormalized_chance_reach_weight > 0);
      Check(std::abs(std::log(provenance.unnormalized_chance_reach_weight) -
                     provenance.log_chance_reach_probability) <= 1e-12);
      weight_sum += provenance.unnormalized_chance_reach_weight;
    }
    Check(weight_sum > 0);
    double probability_sum = 0;
    for (std::size_t index = 0; index < fixture.game->Worlds().size();
         ++index) {
      const testing::DuelSubgameWorld& world = fixture.game->Worlds()[index];
      const testing::DuelSubgameWorldProvenance& provenance =
          fixture.provenance[index];
      const auto replay = testing::ReplayFixtureWorld(duel_game, provenance);
      Check(replay->FullHistory() == provenance.replay_prefix);
      Check(replay->Serialize() == world.serialized_state);
      Check(testing::PublicStateHash(*replay) == provenance.public_state_hash);
      Check(std::abs(world.probability -
                     provenance.unnormalized_chance_reach_weight /
                         weight_sum) <= 1e-12);
      probability_sum += world.probability;
      if (index > 0) {
        Check(provenance.public_action_prefix ==
              fixture.provenance.front().public_action_prefix);
        Check(provenance.public_state_hash ==
              fixture.provenance.front().public_state_hash);
      }
    }
    Check(std::abs(probability_sum - 1.0) <= 1e-12);
    Check(fixture.node_count > fixture.game->Worlds().size());
    Check(fixture.node_count <= 1000000);
    const auto& first = fixture.game->WorldState(0);
    Check(first->CurrentPlayer() >= 0);
    const int return_mask = PlayerZeroReturnMask(*first);
    Check((return_mask & 5) == 5);
    for (std::size_t index = 1; index < fixture.game->Worlds().size();
         ++index) {
      const auto& world = fixture.game->WorldState(index);
      Check(world->CurrentPlayer() == first->CurrentPlayer());
      Check(world->Serialize() != first->Serialize());
      const auto& first_data = testing::DuelFixtureBuilder::Data(
          dynamic_cast<const duel::DuelState&>(*first));
      const auto& world_data = testing::DuelFixtureBuilder::Data(
          dynamic_cast<const duel::DuelState&>(*world));
      Check(world_data.materials != first_data.materials);
      Check(world->LegalActions() == first->LegalActions());
      for (open_spiel::Player player = 0; player < 2; ++player) {
        if (fixture.name == "pantheon_private_selection" &&
            player != first->CurrentPlayer()) {
          Check(world->ObservationString(player) !=
                first->ObservationString(player));
          Check(world->InformationStateString(player) !=
                first->InformationStateString(player));
          Check(world->ObservationTensor(player) !=
                first->ObservationTensor(player));
          Check(world->InformationStateTensor(player) !=
                first->InformationStateTensor(player));
          continue;
        }
        Check(world->ObservationString(player) ==
              first->ObservationString(player));
        Check(world->InformationStateString(player) ==
              first->InformationStateString(player));
        Check(world->ObservationTensor(player) ==
              first->ObservationTensor(player));
        Check(world->InformationStateTensor(player) ==
              first->InformationStateTensor(player));
      }
    }
    if (fixture.name == "private_conspiracy") {
      Check(HasActionKind(*first, generated::ActionKind::kTriggerConspiracy));
    } else if (fixture.name == "pantheon_private_selection") {
      const auto& data = testing::DuelFixtureBuilder::Data(
          dynamic_cast<const duel::DuelState&>(*first));
      Check(data.current.kind == duel::NodeKind::kChooseDivinityDeck);
      const auto source = duel::DecodeMaterialNodeSource(data.current.source);
      Check(source.has_value());
      Check(duel::ToMaterialRef(*source) ==
            duel::MaterialRef{duel::MaterialKind::kWonder, 16});
      Check(HasActionKind(*first, generated::ActionKind::kChooseDivinityDeck));
    } else if (fixture.name == "agora_senate_endgame") {
      const auto& data = testing::DuelFixtureBuilder::Data(
          dynamic_cast<const duel::DuelState&>(*first));
      Check(data.tracks.age == 3);
      Check(HasActionKind(*first, generated::ActionKind::kPlaceInfluence) ||
            HasActionKind(*first, generated::ActionKind::kMoveInfluence));
      Check(HasPoliticalWinAndContinuation(*first));
    }
    std::printf("fixture=%s draft_count=%d worlds=%zu nodes=%zu\n",
                fixture.name.c_str(), fixture.draft_count,
                fixture.game->Worlds().size(), fixture.node_count);
    std::printf(
        "information_audit=%s decision_nodes=%zu information_sets=%zu "
        "non_singletons=%zu max_group=%zu reveal=%s\n",
        fixture.name.c_str(), audit.player_decision_nodes,
        audit.information_sets, audit.non_singleton_information_sets,
        audit.max_group_size, audit.reveal_witness.c_str());
  }
}
