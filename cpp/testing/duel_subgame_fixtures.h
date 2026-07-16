#ifndef SEVEN_WONDERS_DUEL_CPP_TESTING_DUEL_SUBGAME_FIXTURES_H_
#define SEVEN_WONDERS_DUEL_CPP_TESTING_DUEL_SUBGAME_FIXTURES_H_

#include <cstddef>
#include <memory>
#include <string>

#include "cpp/testing/duel_subgame.h"
#include "open_spiel/spiel.h"

namespace open_spiel::seven_wonders_duel::testing {

struct DuelSubgameFixture {
  std::string name;
  std::shared_ptr<DuelSubgame> game;
  std::size_t node_count = 0;
  int draft_count = 0;
};

DuelSubgameFixture BuildAgeThreeHiddenBuildingFixture(
    const std::shared_ptr<const Game>& underlying);
DuelSubgameFixture BuildPrivateConspiracyFixture(
    const std::shared_ptr<const Game>& underlying);
DuelSubgameFixture BuildPantheonPrivateSelectionFixture(
    const std::shared_ptr<const Game>& underlying);
DuelSubgameFixture BuildAgoraSenateEndgameFixture(
    const std::shared_ptr<const Game>& underlying);

std::size_t CountSubgameNodes(const State& state, std::size_t limit);

}

#endif
