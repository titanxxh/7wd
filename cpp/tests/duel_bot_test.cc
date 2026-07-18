#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <initializer_list>
#include <iostream>
#include <memory>
#include <numeric>
#include <optional>
#include <set>
#include <source_location>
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

namespace {

void Check(
    bool condition,
    std::source_location location = std::source_location::current()) {
  if (!condition) {
    std::cerr << "check failed at line " << location.line() << "\n";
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
        {100000, 59}, {100001, 82}, {100001, 48}, {100001, 43},
        {100000, 68}, {100000, 69}, {100000, 83}, {100000, 41},
        {100000, 42}, {100000, 65}, {100000, 65}, {100000, 6},
        {100000, 7},  {100000, 9},  {100000, 11}, {100000, 2},
        {100000, 71}, {100000, 2},  {100000, 70}, {100079, 34},
        {100010, 71}, {100004, 45}, {100007, 46}, {100007, 47},
        {100018, 33}, {100007, 104}, {100057, 60}, {100002, 49},
        {100000, 79},
    }};

constexpr std::array<DecisionLocator, 16> kWonderLocators{{
    {100000, 38}, {100002, 20}, {100001, 10}, {100001, 9},
    {100000, 37}, {100000, 21}, {100002, 9},  {100001, 10},
    {100002, 22}, {100000, 37}, {100000, 38}, {100001, 9},
    {100000, 37}, {100000, 35}, {100006, 11}, {100000, 40},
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

}

int main() {
  const std::shared_ptr<const open_spiel::Game> game =
      open_spiel::LoadGame("seven_wonders_duel");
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
  const std::unique_ptr<open_spiel::State> chance =
      game->NewInitialState();
  Check(chance->IsChanceNode());
  CheckThrows([&] { static_cast<void>(greedy.Step(*chance)); });
  CheckThrows([&] { static_cast<void>(one_step.Step(*chance)); });
  CheckThrows([&] { static_cast<void>(greedy.Step(*draw)); });
  CheckThrows([&] { static_cast<void>(one_step.Step(*draw)); });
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
  Check(!duel::GreedyPolicyHash().empty());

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
      Check(one_step.StepVerbose(*hidden_left) ==
            one_step.StepVerbose(*hidden_right));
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

  for (const auto& [root, decision] : policy_sweep) {
    const std::unique_ptr<duel::DuelState> state =
        ReplayDecision(*game, {root, decision});
    CheckFinite(heuristic.EvaluateState(
        *state, state->CurrentPlayer()));
    const std::vector<open_spiel::Action> legal =
        state->LegalActions();
    const open_spiel::Action greedy_action = greedy.Step(*state);
    const open_spiel::Action one_step_action =
        one_step.Step(*state);
    Check(std::binary_search(legal.begin(), legal.end(),
                             greedy_action));
    Check(std::binary_search(legal.begin(), legal.end(),
                             one_step_action));
  }
}
