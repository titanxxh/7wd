#ifndef SEVEN_WONDERS_DUEL_CPP_TESTING_DUEL_SUBGAME_FIXTURES_H_
#define SEVEN_WONDERS_DUEL_CPP_TESTING_DUEL_SUBGAME_FIXTURES_H_

#include <array>
#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "cpp/game/seven_wonders_duel.h"
#include "cpp/testing/duel_subgame.h"
#include "open_spiel/spiel.h"

namespace open_spiel::seven_wonders_duel::testing {

struct DuelSubgameWorldProvenance {
  std::vector<State::PlayerAction> replay_prefix;
  std::vector<State::PlayerAction> public_action_prefix;
  std::vector<ChanceTapeEntry> chance_prefix;
  std::string public_state_hash;
  std::vector<std::pair<std::string, std::string>> conditioning_variables;
  double log_chance_reach_probability = 0;
  double unnormalized_chance_reach_weight = 0;
};

struct DuelCounterfactualPair {
  std::string hidden_axis;
  MaterialKind hidden_material_kind = MaterialKind::kWonder;
  Player viewer = kInvalidPlayer;
  std::array<std::string, 2> serialized_states;
  std::array<DuelSubgameWorldProvenance, 2> provenance;
  std::vector<std::array<Action, 2>> reveal_actions;
  std::string reveal_witness;
};

struct DuelContractPrefixEvidence {
  std::string contract;
  NodeKind boundary = NodeKind::kTerminal;
  std::string serialized_state;
  DuelSubgameWorldProvenance provenance;
};

struct DuelSubgameFixture {
  std::string name;
  std::shared_ptr<DuelSubgame> game;
  std::size_t node_count = 0;
  int draft_count = 0;
  std::string conditional_root;
  std::vector<std::pair<std::string, std::string>> root_conditioning_variables;
  std::vector<DuelSubgameWorldProvenance> provenance;
  std::vector<DuelCounterfactualPair> counterfactuals;
  std::vector<DuelContractPrefixEvidence> contract_prefixes;
};

DuelSubgameFixture BuildAgeThreeHiddenBuildingFixture(
    const std::shared_ptr<const Game>& underlying,
    GameParameters params = {});
DuelSubgameFixture BuildPrivateConspiracyFixture(
    const std::shared_ptr<const Game>& underlying,
    GameParameters params = {});
DuelSubgameFixture BuildPantheonPrivateSelectionFixture(
    const std::shared_ptr<const Game>& underlying,
    GameParameters params = {});
DuelSubgameFixture BuildAgoraSenateEndgameFixture(
    const std::shared_ptr<const Game>& underlying,
    GameParameters params = {});

std::unique_ptr<DuelState> ReplayFixtureWorld(
    const std::shared_ptr<const Game>& underlying,
    const DuelSubgameWorldProvenance& provenance);
std::string PublicStateHash(const DuelState& state);
std::size_t CountSubgameNodes(const State& state, std::size_t limit);

}

#endif
