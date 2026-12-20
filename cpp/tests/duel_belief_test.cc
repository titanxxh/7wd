#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>

#include <nlohmann/json.hpp>

#include "cpp/bots/duel_belief.h"
#include "cpp/evaluation/protocol.h"
#include "cpp/testing/duel_fixture_builder.h"
#include "cpp/testing/duel_subgame_fixtures.h"
#include "open_spiel/spiel.h"

namespace game = open_spiel::seven_wonders_duel;
namespace protocol = ::duel::evaluation;
namespace testing = open_spiel::seven_wonders_duel::testing;

namespace {

void Check(bool condition) {
  if (!condition) {
    std::cerr << "check failed\n";
    std::exit(1);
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

void CheckNoOwnPrivateActionSkeleton(const game::DuelState& state,
                                     open_spiel::Player player) {
  const nlohmann::json information =
      nlohmann::json::parse(state.InformationStateString(player));
  for (const nlohmann::json& event : information.at("history")) {
    Check(event.at(0).get<int>() !=
              static_cast<int>(
                  game::VisibleEventKind::kPrivateActionOccurred) ||
          event.at(1).get<open_spiel::Player>() != player);
  }
}

void CheckCounterfactualBelief(
    const std::shared_ptr<const open_spiel::Game>& game,
    const testing::DuelCounterfactualPair& pair) {
  const std::unique_ptr<game::DuelState> left =
      testing::ReplayFixtureWorld(game, pair.provenance[0]);
  const std::unique_ptr<game::DuelState> right =
      testing::ReplayFixtureWorld(game, pair.provenance[1]);

  Check(left->Serialize() != right->Serialize());
  Check(left->InformationStateString(pair.viewer) ==
        right->InformationStateString(pair.viewer));
  const std::vector<float> information =
      left->InformationStateTensor(pair.viewer);
  Check(information == right->InformationStateTensor(pair.viewer));
  const std::vector<float> compact =
      left->InformationStateHashTensor(pair.viewer);
  Check(compact == right->InformationStateHashTensor(pair.viewer));
  Check(compact.size() <= information.size());
  Check(std::equal(compact.begin(), compact.end(), information.begin()));
  Check(std::all_of(information.begin() + compact.size(), information.end(),
                    [](float value) { return value == 0.0f; }));
  Check(game::KnowledgeHash(*left, pair.viewer) ==
        game::KnowledgeHash(*right, pair.viewer));

  const game::DuelBeliefSampler sampler;
  const std::vector<game::WeightedWorld> left_worlds =
      sampler.Sample(*left, pair.viewer);
  const std::vector<game::WeightedWorld> repeated_worlds =
      sampler.Sample(*left, pair.viewer);
  const std::vector<game::WeightedWorld> right_worlds =
      sampler.Sample(*right, pair.viewer);
  const std::vector<game::WeightedWorld> canonical_world =
      sampler.Sample(*left, pair.viewer, 1);

  Check(left_worlds.size() == game::kBeliefWorldLimit);
  Check(canonical_world.size() == 1);
  const auto projection = sampler.Project(*left, pair.viewer);
  Check(projection == sampler.Project(*right, pair.viewer));
  Check(game::DuelBeliefSampler::SameKnowledge(*left, *right, pair.viewer));
  for (int viewer : {0, 1}) {
    if (left->InformationStateString(viewer) != right->InformationStateString(viewer)) {
      Check(!game::DuelBeliefSampler::SameKnowledge(*left, *right, viewer));
    }
  }
  const std::string original = left->Serialize();
  game::DuelState::ChildBuffer children;
  for (open_spiel::Action action : left->LegalActions()) {
    const auto& branch = children.Play(*left, action);
    const auto child = left->Child(action);
    Check(branch.Serialize() == child->Serialize());
    Check(branch.FullHistory() == child->FullHistory());
    Check(branch.MoveNumber() == child->MoveNumber());
    Check(branch.LegalActions() == child->LegalActions());
    // Siblings share a history prefix and can diverge at their last event.
    for (int viewer : {0, 1}) {
      Check(game::KnowledgeHash(branch, viewer) ==
            protocol::StableBytesHash(child->InformationStateString(viewer)));
      Check(!game::DuelBeliefSampler::SameKnowledge(*left, branch, viewer));
    }
  }
  open_spiel::SetErrorHandler(
      [](const std::string& message) { throw std::runtime_error(message); });
  CheckThrows([&] {
    children.Play(*left, open_spiel::kInvalidAction);
  });
  open_spiel::SetErrorHandler([](const std::string&) { std::abort(); });
  Check(left->Serialize() == original);
  const auto next = right->LegalActions().front();
  Check(children.Play(*right, next).Serialize() == right->Child(next)->Serialize());
  const auto canonical = sampler.CanonicalWorld(*left, projection);
  Check(canonical->Serialize() == canonical_world.front().state->Serialize());
  Check(canonical->Serialize() ==
        sampler.CanonicalWorld(*right, sampler.Project(*right, pair.viewer))->Serialize());
  Check(game::DuelBeliefSampler::WorldId(*canonical) ==
        canonical_world.front().id);
  Check(std::any_of(
      left_worlds.begin(), left_worlds.end(),
      [&](const game::WeightedWorld& world) {
        return world.id == canonical_world.front().id;
      }));
  Check(left_worlds.size() == repeated_worlds.size());
  Check(left_worlds.size() == right_worlds.size());
  std::set<std::uint64_t> world_ids;
  std::set<std::string> serialized_worlds;
  long double weight_sum = 0;
  for (std::size_t index = 0; index < left_worlds.size(); ++index) {
    const game::WeightedWorld& world = left_worlds[index];
    Check(world.state != nullptr);
    Check(std::isfinite(world.weight));
    Check(world.weight > 0);
    Check(world.id == repeated_worlds[index].id);
    Check(world.id == right_worlds[index].id);
    Check(world.weight == repeated_worlds[index].weight);
    Check(world.weight == right_worlds[index].weight);
    const std::string serialized = world.state->Serialize();
    Check(world.id == protocol::StableBytesHash(
                          "duel-belief-world-v3\n" + serialized));
    const std::unique_ptr<open_spiel::State> restored =
        game->DeserializeState(serialized);
    Check(restored != nullptr);
    Check(restored->Serialize() == serialized);
    Check(serialized == repeated_worlds[index].state->Serialize());
    Check(serialized == right_worlds[index].state->Serialize());
    Check(world.state->InformationStateString(pair.viewer) ==
          left->InformationStateString(pair.viewer));
    Check(world.state->InformationStateTensor(pair.viewer) ==
          left->InformationStateTensor(pair.viewer));
    Check(world.state->LegalActions() == left->LegalActions());
    CheckNoOwnPrivateActionSkeleton(*world.state, pair.viewer);
    CheckNoOwnPrivateActionSkeleton(*world.state, 1 - pair.viewer);
    Check(world_ids.insert(world.id).second);
    Check(serialized_worlds.insert(serialized).second);
    weight_sum += world.weight;
  }
  Check(std::abs(weight_sum - 1.0L) <= 1e-12L);
  Check(game::BeliefHash(left_worlds) ==
        game::BeliefHash(repeated_worlds));
  Check(game::BeliefHash(left_worlds) ==
        game::BeliefHash(right_worlds));

  int left_rng_calls = 0;
  int right_rng_calls = 0;
  const std::string left_sample =
      left->ResampleFromInfostate(pair.viewer, [&] {
            ++left_rng_calls;
            return 0.625;
          })
          ->Serialize();
  const std::string right_sample =
      right->ResampleFromInfostate(pair.viewer, [&] {
             ++right_rng_calls;
             return 0.625;
           })
          ->Serialize();
  Check(left_rng_calls == 1);
  Check(right_rng_calls == 1);
  Check(left_sample == right_sample);
}

void CheckHiddenOpponentKnowledgeIsCanonical(
    const std::shared_ptr<const open_spiel::Game>& game,
    const testing::DuelCounterfactualPair& pair) {
  const std::unique_ptr<game::DuelState> state =
      testing::ReplayFixtureWorld(game, pair.provenance[0]);
  std::unique_ptr<open_spiel::State> cloned_base = state->Clone();
  auto* cloned =
      dynamic_cast<game::DuelState*>(cloned_base.get());
  Check(cloned != nullptr);
  const auto& data = testing::DuelFixtureBuilder::Data(*state);
  std::optional<game::MaterialIndex> hidden;
  for (game::MaterialIndex material = 0;
       material < data.materials.size(); ++material) {
    const game::MaterialPlacement& placement = data.materials[material];
    if (placement.zone == game::Zone::kDeck &&
        placement.known_to == game::kKnownToNone) {
      hidden = material;
      break;
    }
  }
  Check(hidden.has_value());
  game::MaterialPlacement altered = data.materials[*hidden];
  altered.known_to = game::KnownToPlayer(1 - pair.viewer);
  testing::DuelFixtureBuilder::SetPlacement(
      *cloned, *game::ToMaterialRef(*hidden), altered);
  Check(state->InformationStateString(pair.viewer) ==
        cloned->InformationStateString(pair.viewer));
  const game::DuelBeliefSampler sampler;
  const std::vector<game::WeightedWorld> baseline =
      sampler.Sample(*state, pair.viewer);
  const std::vector<game::WeightedWorld> counterfactual =
      sampler.Sample(*cloned, pair.viewer);
  Check(game::BeliefHash(baseline) ==
        game::BeliefHash(counterfactual));
}

testing::DuelFixtureBuilder FixedMaterials(
    const std::shared_ptr<const open_spiel::Game>& game,
    open_spiel::Player viewer) {
  testing::DuelFixtureBuilder builder(game);
  game::GlobalTracks tracks;
  tracks.age = 1;
  tracks.game_start_player = 0;
  tracks.age_start_player = 0;
  for (game::MaterialIndex material = 0;
       material < game::generated::kMaterialCount; ++material) {
    builder.SetPlacement(
        *game::ToMaterialRef(material),
        {game::Zone::kBox, 0, -1, game::kKnownToBoth, 0});
  }
  builder.SetCurrent({game::NodeKind::kPlayerTurn, viewer})
      .SetTracks(tracks)
      .SetTerminal(
          {game::TerminalReason::kNone, open_spiel::kInvalidPlayer})
      .SetCoins(0, 20)
      .SetCoins(1, 20)
      .SetPlacement(
          {game::MaterialKind::kBuilding, 1},
          {game::Zone::kDraftPool, 1501, -1, game::kKnownToBoth,
           static_cast<game::MaterialFlags>(
               game::MaterialFlag::kFaceUp)});
  return builder;
}

std::unique_ptr<game::DuelState> BuildCardinalityFixture(
    const std::shared_ptr<const open_spiel::Game>& game,
    std::initializer_list<std::vector<game::MaterialRef>> groups) {
  auto builder = FixedMaterials(game, 0);
  std::int16_t position = 1;
  for (const std::vector<game::MaterialRef>& group : groups) {
    for (game::MaterialRef material : group) {
      builder.SetPlacement(
          material,
          {game::Zone::kDeck, position++, -1,
           game::kKnownToNone, 0});
    }
    position += 100;
  }
  return builder.Build();
}

void CheckCardinality(const game::DuelState& state,
                      std::size_t expected_worlds) {
  const game::DuelBeliefSampler sampler;
  const std::vector<game::WeightedWorld> worlds =
      sampler.Sample(state, state.CurrentPlayer());
  Check(worlds.size() == expected_worlds);
  std::set<std::uint64_t> ids;
  long double total_weight = 0;
  for (const game::WeightedWorld& world : worlds) {
    Check(ids.insert(world.id).second);
    Check(world.state->InformationStateString(state.CurrentPlayer()) ==
          state.InformationStateString(state.CurrentPlayer()));
    total_weight += world.weight;
  }
  Check(std::abs(total_weight - 1.0L) <= 1e-12L);
}

// Fix every other material, the public turn and the visible history. These
// are complete sets for the specified unseen slots only, not all histories.
void CheckMixedDraft(const std::shared_ptr<const open_spiel::Game>& rules,
                     open_spiel::Player viewer) {
  const auto make = [&](std::initializer_list<std::int16_t> positions) {
    auto builder = FixedMaterials(rules, viewer);
    // Two age II buildings, two senators and one grand temple.
    constexpr std::array<std::int16_t, 5> ids{25, 26, 78, 75, 87};
    std::size_t i = 0;
    for (auto position : positions) {
      const auto zone = position ? game::Zone::kDraftPool : game::Zone::kBox;
      builder.SetPlacement({game::MaterialKind::kBuilding, ids.at(i++)},
                           {zone, position, -1, game::kKnownToNone, 0});
    }
    return builder.Build();
  };
  // Three age II slots give 3! assignments. The two ordinary buildings
  // must not contribute another factor of 2! for their identical ages.
  CheckCardinality(*make({2208, 2204, 2410}), 6);
  // Now box one ordinary card and distribute the senators across II and III.
  const auto left = make({2208, 0, 2410, 3205, 3207});
  const auto right = make({2410, 0, 2208, 3207, 3205});
  const auto before = left->Serialize();
  Check(before != right->Serialize());
  for (int p : {0, 1}) {
    Check(left->InformationStateString(p) == right->InformationStateString(p));
    Check(left->InformationStateTensor(p) == right->InformationStateTensor(p));
  }
  const game::DuelBeliefSampler sampler;
  Check(sampler.Project(*left, viewer) == sampler.Project(*right, viewer));
  // Box choice x senator assignment x the two independent slot permutations.
  std::set<std::array<std::int16_t, 5>> expected;
  for (bool box_first : {false, true}) {
    for (bool senate_first : {false, true}) {
      for (std::int16_t building : {2208, 2410}) {
        for (std::int16_t temple : {3205, 3207}) {
          std::array<std::int16_t, 5> positions{
              building, 0,
              static_cast<std::int16_t>(2208 + 2410 - building),
              static_cast<std::int16_t>(3205 + 3207 - temple), temple};
          if (box_first) std::swap(positions[0], positions[1]);
          if (senate_first) std::swap(positions[2], positions[3]);
          expected.insert(positions);
        }
      }
    }
  }
  Check(expected.size() == 16);
  const auto canonical = sampler.Sample(*left, viewer, 1).front().id;
  for (std::size_t limit : {1, 2, 8, 16}) {
    const auto a = sampler.Sample(*left, viewer, limit);
    const auto b = sampler.Sample(*right, viewer, limit);
    Check(a.size() == limit && b.size() == limit);
    Check(game::BeliefHash(a) == game::BeliefHash(b));
    auto remaining = expected;
    bool seen_canonical = false;
    for (std::size_t i = 0; i < limit; ++i) {
      Check(a[i].state->Serialize() == b[i].state->Serialize());
      Check(a[i].id == b[i].id && a[i].weight == 1.0 / limit);
      seen_canonical |= a[i].id == canonical;
      Check(a[i].state->InformationStateString(viewer) ==
            left->InformationStateString(viewer));
      Check(a[i].state->LegalActions() == left->LegalActions());
      const auto& data = testing::DuelFixtureBuilder::Data(*a[i].state);
      const auto pos = [&](std::int16_t id) {
        return data.materials[*game::ToMaterialIndex(
            {game::MaterialKind::kBuilding, id})].position;
      };
      Check(remaining.erase({pos(25), pos(26), pos(78), pos(75), pos(87)}) == 1);
    }
    Check(seen_canonical);
    Check(remaining.size() == expected.size() - limit);
  }
  Check(left->Serialize() == before);
}

void CheckResamplingBoundaries(const game::DuelState& state) {
  const open_spiel::Player player = state.CurrentPlayer();
  const game::DuelBeliefSampler sampler;
  const std::vector<game::WeightedWorld> worlds =
      sampler.Sample(state, player);
  Check(worlds.size() >= 2);

  int calls = 0;
  const auto sample = [&](double unit) {
    return state.ResampleFromInfostate(player, [&] {
      ++calls;
      return unit;
    });
  };
  Check(sample(0.0)->Serialize() == worlds.front().state->Serialize());
  Check(sample(std::nextafter(1.0, 0.0))->Serialize() ==
        worlds.back().state->Serialize());
  const double first_boundary = worlds.front().weight;
  Check(sample(first_boundary)->Serialize() ==
        worlds[1].state->Serialize());
  Check(calls == 3);

  CheckThrows([&] {
    static_cast<void>(state.ResampleFromInfostate(
        player, [] { return -0.001; }));
  });
  CheckThrows([&] {
    static_cast<void>(state.ResampleFromInfostate(
        player, [] { return 1.0; }));
  });
  CheckThrows([&] {
    static_cast<void>(state.ResampleFromInfostate(
        player, [] { return std::numeric_limits<double>::quiet_NaN(); }));
  });
  CheckThrows([&] {
    static_cast<void>(state.ResampleFromInfostate(
        player, [] { return std::numeric_limits<double>::infinity(); }));
  });
  CheckThrows([&] {
    static_cast<void>(state.ResampleFromInfostate(
        1 - player, [] { return 0.5; }));
  });
  CheckThrows([&] {
    static_cast<void>(state.ResampleFromInfostate(player, {}));
  });
}

void CheckDistinctInformationChangesBelief(
    const game::DuelState& state) {
  std::unique_ptr<open_spiel::State> changed_base = state.Clone();
  auto* changed =
      dynamic_cast<game::DuelState*>(changed_base.get());
  Check(changed != nullptr);
  const open_spiel::Player player = state.CurrentPlayer();
  const auto& data = testing::DuelFixtureBuilder::Data(state);
  testing::DuelFixtureBuilder::SetCoins(
      *changed, player, data.players[player].coins + 1);
  Check(state.InformationStateString(player) !=
        changed->InformationStateString(player));
  Check(game::KnowledgeHash(state, player) !=
        game::KnowledgeHash(*changed, player));
  const game::DuelBeliefSampler sampler;
  const std::vector<game::WeightedWorld> baseline =
      sampler.Sample(state, player);
  const std::vector<game::WeightedWorld> altered =
      sampler.Sample(*changed, player);
  Check(game::BeliefHash(baseline) != game::BeliefHash(altered));
}

open_spiel::Action ChooseChance(const game::DuelState& state,
                                std::uint64_t root_seed) {
  const std::optional<game::ChanceDescriptor> descriptor =
      state.CurrentChanceDescriptor();
  Check(descriptor.has_value());
  open_spiel::ActionsAndProbs outcomes = state.ChanceOutcomes();
  std::sort(outcomes.begin(), outcomes.end());
  std::vector<double> probabilities;
  for (const auto& [action, probability] : outcomes) {
    static_cast<void>(action);
    probabilities.push_back(probability);
  }
  const double unit = protocol::UnitInterval(
      protocol::ChanceWord(
          root_seed, static_cast<std::uint32_t>(descriptor->scope),
          descriptor->invocation_index, descriptor->sorted_material_ids));
  return outcomes[protocol::SampleIndex(probabilities, unit)].first;
}

void CheckCompleteGameBeliefs(
    const std::shared_ptr<const open_spiel::Game>& game,
    std::uint64_t root_seed) {
  std::unique_ptr<open_spiel::State> state = game->NewInitialState();
  const game::DuelBeliefSampler sampler;
  std::array<std::uint64_t, 2> decisions{};
  while (!state->IsTerminal()) {
    const auto& duel_state =
        dynamic_cast<const game::DuelState&>(*state);
    open_spiel::Action action;
    if (state->IsChanceNode()) {
      action = ChooseChance(duel_state, root_seed);
    } else {
      const open_spiel::Player player = state->CurrentPlayer();
      const std::vector<game::WeightedWorld> worlds =
          sampler.Sample(duel_state, player);
      Check(!worlds.empty());
      Check(worlds.size() <= game::kBeliefWorldLimit);
      const std::vector<open_spiel::Action> legal = state->LegalActions();
      int rng_calls = 0;
      const std::unique_ptr<open_spiel::State> sampled =
          duel_state.ResampleFromInfostate(player, [&] {
            ++rng_calls;
            return 0.625;
          });
      Check(rng_calls == 1);
      Check(sampled->CurrentPlayer() == player);
      Check(sampled->LegalActions() == legal);
      Check(sampled->InformationStateString(player) ==
            state->InformationStateString(player));
      Check(sampled->InformationStateTensor(player) ==
            state->InformationStateTensor(player));
      const std::string sampled_serialization = sampled->Serialize();
      Check(std::any_of(
          worlds.begin(), worlds.end(), [&](const game::WeightedWorld& world) {
            return world.state->Serialize() == sampled_serialization;
          }));
      const std::unique_ptr<open_spiel::State> restored =
          game->DeserializeState(sampled_serialization);
      Check(restored->Serialize() == sampled_serialization);
      const std::uint64_t word = protocol::PolicyWord(
          root_seed, player, 0x554E49464F524D01ULL,
          decisions[player]++);
      action = legal[word % legal.size()];
    }
    state->ApplyAction(action);
  }
  CheckThrows([&] {
    static_cast<void>(state->ResampleFromInfostate(
        0, [] { return 0.5; }));
  });
}

}

int main() {
  const std::shared_ptr<const open_spiel::Game> game =
      open_spiel::LoadGame("seven_wonders_duel");
  for (int viewer : {0, 1}) CheckMixedDraft(game, viewer);
  const std::unique_ptr<open_spiel::State> initial =
      game->NewInitialState();
  const auto& duel_initial =
      dynamic_cast<const game::DuelState&>(*initial);

  game::DuelState::ChildBuffer opening;
  for (const auto& [action, probability] : duel_initial.ChanceOutcomes()) {
    const auto& branch = opening.Play(duel_initial, action);
    auto reference = duel_initial.Child(action);
    Check(branch.Serialize() == reference->Serialize());
    Check(branch.FullHistory() == reference->FullHistory());
    Check(branch.MoveNumber() == reference->MoveNumber());
  }
  Check(game::KnowledgeHash(duel_initial, 0) ==
        game::KnowledgeHash(duel_initial, 0));
  CheckThrows([&] {
    game::DuelBeliefSampler().Project(duel_initial, 0);
  });
  Check(game::DuelBeliefSampler::WorldId(duel_initial) ==
        protocol::StableBytesHash("duel-belief-world-v3\n" + duel_initial.Serialize()));
  Check(game::KnowledgeHash(duel_initial, 0) ==
        protocol::StableBytesHash(
            duel_initial.InformationStateString(0)));
  Check(game::KnowledgeHash(duel_initial, 0) !=
        game::KnowledgeHash(duel_initial, 1));
  CheckThrows([&] {
    static_cast<void>(duel_initial.ResampleFromInfostate(
        0, [] { return 0.5; }));
  });

  const std::vector<testing::DuelSubgameFixture> fixtures{
      testing::BuildAgeThreeHiddenBuildingFixture(game),
      testing::BuildPrivateConspiracyFixture(game),
      testing::BuildPantheonPrivateSelectionFixture(game),
      testing::BuildAgoraSenateEndgameFixture(game),
  };
  std::set<std::string> hidden_axes;
  for (const testing::DuelSubgameFixture& fixture : fixtures) {
    Check(fixture.conditional_root.starts_with(
        "conditional-root-v1;"));
    const auto fixed_outside_axis = std::find(
        fixture.root_conditioning_variables.begin(),
        fixture.root_conditioning_variables.end(),
        std::pair<std::string, std::string>{
            "fixed_outside_axis", "true"});
    Check(fixed_outside_axis !=
          fixture.root_conditioning_variables.end());
    Check(!fixture.counterfactuals.empty());
    for (const testing::DuelCounterfactualPair& pair :
         fixture.counterfactuals) {
      Check(hidden_axes.insert(pair.hidden_axis).second);
      CheckCounterfactualBelief(game, pair);
    }
  }
  Check(hidden_axes ==
        std::set<std::string>{
            "future_divinity_deck_order",
            "opponent_private_conspiracy",
            "opponent_private_divinity_candidates",
            "unrevealed_building",
            "unrevealed_decree"});
  CheckHiddenOpponentKnowledgeIsCanonical(
      game, fixtures.front().counterfactuals.front());
  const std::unique_ptr<game::DuelState> two_worlds =
      BuildCardinalityFixture(
          game, {{{game::MaterialKind::kBuilding, 2},
                  {game::MaterialKind::kBuilding, 3}}});
  CheckCardinality(*two_worlds, 2);
  CheckResamplingBoundaries(*two_worlds);
  CheckDistinctInformationChangesBelief(*two_worlds);
  const std::unique_ptr<game::DuelState> sixteen_worlds =
      BuildCardinalityFixture(
          game,
          {{{game::MaterialKind::kBuilding, 2},
            {game::MaterialKind::kBuilding, 3}},
           {{game::MaterialKind::kBuilding, 24},
            {game::MaterialKind::kBuilding, 25}},
           {{game::MaterialKind::kBuilding, 47},
            {game::MaterialKind::kBuilding, 48}},
           {{game::MaterialKind::kWonder, 1},
            {game::MaterialKind::kWonder, 2}}});
  CheckCardinality(*sixteen_worlds, 16);
  CheckResamplingBoundaries(*sixteen_worlds);
  const std::unique_ptr<game::DuelState> sampled_worlds =
      BuildCardinalityFixture(
          game,
          {{{game::MaterialKind::kBuilding, 2},
            {game::MaterialKind::kBuilding, 3},
            {game::MaterialKind::kBuilding, 4}},
           {{game::MaterialKind::kBuilding, 24},
            {game::MaterialKind::kBuilding, 25}},
           {{game::MaterialKind::kWonder, 1},
            {game::MaterialKind::kWonder, 2}}});
  CheckCardinality(*sampled_worlds, game::kBeliefWorldLimit);
  for (std::uint64_t root_seed = 30000; root_seed <= 30015;
       ++root_seed) {
    CheckCompleteGameBeliefs(game, root_seed);
  }
  // This seed is independently frozen by duel_trajectory_test as exercising
  // every base, Pantheon, and Agora mechanism in one complete game.
  CheckCompleteGameBeliefs(game, 100000);
}
