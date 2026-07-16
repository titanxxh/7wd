#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <source_location>
#include <string>
#include <vector>

#include "cpp/game/seven_wonders_duel.h"
#include "cpp/generated/action_registry.h"
#include "cpp/testing/duel_fixture_builder.h"
#include "cpp/testing/duel_subgame.h"
#include "cpp/testing/duel_subgame_fixtures.h"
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

bool HasActionKind(const open_spiel::State& state,
                   generated::ActionKind kind) {
  const auto actions = state.LegalActions();
  return std::any_of(actions.begin(), actions.end(), [kind](auto action) {
    const auto* canonical = generated::DecodeAction(action);
    return canonical != nullptr && canonical->kind == kind;
  });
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

int main() {
  const auto duel_game = open_spiel::LoadGame("seven_wonders_duel");
  const testing::DuelSubgameFixture age_three =
      testing::BuildAgeThreeHiddenBuildingFixture(duel_game);
  const auto subgame = age_three.game;

  auto root = subgame->NewInitialState();
  Check(root->IsChanceNode());
  Check(root->FullHistory().empty());
  Check(root->ChanceOutcomes() == open_spiel::ActionsAndProbs(
                                      {{0, 0.25}, {1, 0.25},
                                       {2, 0.25}, {3, 0.25}}));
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
  Check(late_world_zero->InformationStateString(
            late_world_zero->CurrentPlayer()) ==
        late_world_one->InformationStateString(
            late_world_one->CurrentPlayer()));
  Check(late_world_zero->LegalActions() == late_world_one->LegalActions());
  Check(age_three.draft_count == 5);

  const std::vector<testing::DuelSubgameFixture> fixtures{
      age_three,
      testing::BuildPrivateConspiracyFixture(duel_game),
      testing::BuildPantheonPrivateSelectionFixture(duel_game),
      testing::BuildAgoraSenateEndgameFixture(duel_game)};
  for (const testing::DuelSubgameFixture& fixture : fixtures) {
    Check(fixture.game != nullptr);
    Check(fixture.game->CachedNodeCount() == fixture.node_count);
    const std::size_t expected_worlds =
        fixture.name == "age_three_hidden_building" ? 4 : 11;
    Check(fixture.game->Worlds().size() == expected_worlds);
    for (const testing::DuelSubgameWorld& world : fixture.game->Worlds()) {
      Check(world.probability == 1.0 / expected_worlds);
    }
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
      Check(HasActionKind(*first,
                          generated::ActionKind::kTriggerConspiracy));
    } else if (fixture.name == "pantheon_private_selection") {
      const auto& data = testing::DuelFixtureBuilder::Data(
          dynamic_cast<const duel::DuelState&>(*first));
      Check(data.current.kind == duel::NodeKind::kChooseDivinityFromDeck);
      const auto source = duel::DecodeMaterialNodeSource(data.current.source);
      Check(source.has_value());
      Check(duel::ToMaterialRef(*source) ==
            duel::MaterialRef{duel::MaterialKind::kWonder, 16});
      Check(HasActionKind(
          *first, generated::ActionKind::kChooseDivinityFromDeck));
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
  }
}
