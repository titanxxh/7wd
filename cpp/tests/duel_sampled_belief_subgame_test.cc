#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <source_location>
#include <string>
#include <vector>

#include "cpp/ai/sampled_belief_subgame.h"
#include "cpp/testing/duel_subgame_fixtures.h"
#include "open_spiel/algorithms/external_sampling_mccfr.h"
#include "open_spiel/spiel.h"

namespace algorithms = open_spiel::algorithms;
namespace testing = open_spiel::seven_wonders_duel::testing;

void Check(
    bool condition,
    std::source_location location = std::source_location::current()) {
  if (!condition) {
    std::fprintf(stderr, "check failed at line %u\n", location.line());
    std::abort();
  }
}

int main() {
  const auto underlying = open_spiel::LoadGame("seven_wonders_duel");
  const testing::DuelSubgameFixture fixture =
      testing::BuildAgoraSenateEndgameFixture(underlying);
  std::vector<duel::ai::SampledBeliefWorld> worlds;
  for (std::size_t index = 0; index < fixture.game->Worlds().size(); ++index) {
    const auto& source = fixture.game->Worlds()[index];
    worlds.push_back({source.label, source.serialized_state,
                      1.0 / fixture.game->Worlds().size()});
  }
  const auto game = std::make_shared<duel::ai::SampledBeliefSubgame>(
      underlying, std::move(worlds), "sampled-belief-test-v1");
  Check(game->CachedNodeCount() == 0);
  Check(game->Worlds().size() == fixture.game->Worlds().size());
  Check(game->RootActor() == game->NewWorldState(0)->CurrentPlayer());
  Check(!game->RootLegalActions().empty());
  for (std::size_t index = 0; index < game->Worlds().size(); ++index) {
    std::unique_ptr<open_spiel::State> world = game->NewWorldState(index);
    Check(world->CurrentPlayer() == game->RootActor());
    Check(world->LegalActions() == game->RootLegalActions());
    Check(world->InformationStateString(game->RootActor()) ==
          game->RootInformationState());
    Check(world->InformationStateTensor(game->RootActor()) ==
          game->NewWorldState(0)->InformationStateTensor(game->RootActor()));
  }

  std::unique_ptr<open_spiel::State> root = game->NewInitialState();
  Check(root->IsChanceNode());
  Check(root->LegalActions().size() == game->Worlds().size());
  double probability_sum = 0;
  for (const auto& [action, probability] : root->ChanceOutcomes()) {
    Check(action >= 0);
    Check(probability > 0);
    probability_sum += probability;
  }
  Check(std::abs(probability_sum - 1) <= 1e-12);
  root->ApplyAction(0);
  Check(root->CurrentPlayer() == game->RootActor());
  Check(root->LegalActions() == game->RootLegalActions());
  Check(root->InformationStateString(game->RootActor()) ==
        game->RootInformationState());
  std::unique_ptr<open_spiel::State> clone = root->Clone();
  clone->ApplyAction(clone->LegalActions().front());
  Check(root->LegalActions() == game->RootLegalActions());
  Check(game->CachedNodeCount() == 0);

  algorithms::ExternalSamplingMCCFRSolver solver(*game, 11);
  for (int iteration = 0; iteration < 100; ++iteration) {
    solver.RunIteration();
  }
  const auto policy = solver.AveragePolicy()->GetStatePolicy(*root);
  Check(policy.size() == game->RootLegalActions().size());
  probability_sum = 0;
  for (const auto& [action, probability] : policy) {
    Check(action >= 0);
    Check(std::isfinite(probability));
    Check(probability >= 0);
    probability_sum += probability;
  }
  Check(std::abs(probability_sum - 1) <= 1e-12);
  Check(game->CachedNodeCount() == 0);
}
