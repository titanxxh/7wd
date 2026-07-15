#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <memory>
#include <source_location>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include "cpp/game/duel_rules.h"
#include "cpp/testing/duel_fixture_builder.h"
#include "open_spiel/spiel.h"

namespace duel = open_spiel::seven_wonders_duel;
namespace generated = open_spiel::seven_wonders_duel::generated;
namespace rules = open_spiel::seven_wonders_duel::rules;
namespace testing = open_spiel::seven_wonders_duel::testing;

void Check(bool condition,
           std::source_location location = std::source_location::current()) {
  if (!condition) {
    std::fprintf(stderr, "check failed at line %u\n", location.line());
    std::abort();
  }
}

duel::MaterialFlags Flags(std::initializer_list<duel::MaterialFlag> flags) {
  duel::MaterialFlags result = 0;
  for (duel::MaterialFlag flag : flags) {
    result |= static_cast<duel::MaterialFlags>(flag);
  }
  return result;
}

duel::MaterialIndex Material(duel::MaterialKind kind, int id) {
  const auto material =
      duel::ToMaterialIndex({kind, static_cast<std::int16_t>(id)});
  Check(material.has_value());
  return *material;
}

open_spiel::Action Action(generated::ActionKind kind,
                          std::initializer_list<std::int16_t> arguments = {}) {
  generated::CanonicalAction canonical{
      kind,
      {{generated::kUnusedArgument, generated::kUnusedArgument,
        generated::kUnusedArgument, generated::kUnusedArgument}},
      static_cast<std::uint8_t>(arguments.size())};
  std::copy(arguments.begin(), arguments.end(), canonical.arguments.begin());
  const auto action = generated::EncodeAction(canonical);
  Check(action.has_value());
  return *action;
}

duel::MaterialPlacement Owned(int position, open_spiel::Player player,
                              bool constructed = false) {
  return {duel::Zone::kPlayerArea, static_cast<std::int16_t>(position),
          static_cast<std::int8_t>(player), duel::kKnownToBoth,
          constructed ? Flags({duel::MaterialFlag::kFaceUp,
                               duel::MaterialFlag::kConstructed})
                      : Flags({duel::MaterialFlag::kFaceUp})};
}

duel::MaterialPlacement PrivateOwned(int position,
                                     open_spiel::Player player) {
  return {duel::Zone::kPlayerArea, static_cast<std::int16_t>(position),
          static_cast<std::int8_t>(player), duel::KnownToPlayer(player), 0};
}

duel::MaterialPlacement Draft(int age, int column) {
  const std::array<int, 3> rows{{5, 5, 7}};
  const std::array<std::array<int, 2>, 3> columns{{
      {{1, 3}}, {{5, 7}}, {{6, 8}}}};
  const int slot = column == 1 ? 0 : 1;
  return {duel::Zone::kDraftPool,
          static_cast<std::int16_t>(age * 1000 + rows[age - 1] * 100 +
                                    columns[age - 1][slot]),
          -1,
          duel::kKnownToBoth, Flags({duel::MaterialFlag::kFaceUp})};
}

duel::GlobalTracks Tracks(int age = 3, int conflict = 0) {
  duel::GlobalTracks tracks;
  tracks.age = age;
  tracks.game_start_player = 0;
  tracks.age_start_player = 0;
  tracks.conflict_position = static_cast<std::int8_t>(conflict);
  return tracks;
}

testing::DuelFixtureBuilder TurnBuilder(
    const std::shared_ptr<const open_spiel::Game>& game, int building_id,
    int age = 3) {
  const int other = building_id == 1 ? 3 : 1;
  testing::DuelFixtureBuilder builder(game);
  builder.SetCurrent({duel::NodeKind::kPlayerTurn, 0})
      .SetTracks(Tracks(age))
      .SetTerminal({duel::TerminalReason::kNone,
                    open_spiel::kInvalidPlayer})
      .SetCoins(0, 100)
      .SetCoins(1, 100)
      .SetPlacement({duel::MaterialKind::kBuilding,
                     static_cast<std::int16_t>(building_id)},
                    Draft(age, 1))
      .SetPlacement({duel::MaterialKind::kBuilding,
                     static_cast<std::int16_t>(other)},
                    Draft(age, 3));
  return builder;
}

testing::DuelFixtureBuilder ProgressChoiceBuilder(
    const std::shared_ptr<const open_spiel::Game>& game, int progress_id) {
  testing::DuelFixtureBuilder builder(game);
  builder.SetCurrent(
             {duel::NodeKind::kChooseProgressToken, 0,
              duel::MaterialNodeSource(
                  Material(duel::MaterialKind::kBuilding, 13))})
      .SetPendingTurn({0, false})
      .SetTracks(Tracks(1))
      .SetTerminal({duel::TerminalReason::kNone,
                    open_spiel::kInvalidPlayer})
      .SetCoins(0, 0)
      .SetCoins(1, 0)
      .SetPlacement({duel::MaterialKind::kBuilding, 1}, Draft(1, 1))
      .SetPlacement({duel::MaterialKind::kBuilding, 13}, Owned(13, 0, true))
      .SetPlacement({duel::MaterialKind::kProgress,
                     static_cast<std::int16_t>(progress_id)},
                    {duel::Zone::kBoard,
                     static_cast<std::int16_t>(progress_id), -1,
                     duel::kKnownToBoth,
                     Flags({duel::MaterialFlag::kFaceUp})});
  return builder;
}

void PlaceBuilt(testing::DuelFixtureBuilder& builder, duel::MaterialKind kind,
                int id, open_spiel::Player player) {
  builder.SetPlacement({kind, static_cast<std::int16_t>(id)},
                       Owned(id, player, true));
}

void PlaceToken(testing::DuelFixtureBuilder& builder, duel::MaterialKind kind,
                int id, open_spiel::Player player) {
  builder.SetPlacement({kind, static_cast<std::int16_t>(id)},
                       Owned(id, player));
}

void PlaceControlledDecree(testing::DuelFixtureBuilder& builder,
                           open_spiel::Player player, int id) {
  builder.SetSenate(player, {1, 0, 0, 0, 0, 0}, 11)
      .SetSenate(1 - player, {0, 0, 0, 0, 0, 0}, 12)
      .SetPlacement({duel::MaterialKind::kDecree,
                     static_cast<std::int16_t>(id)},
                    {duel::Zone::kBoard, 11, -1, duel::kKnownToBoth,
                     Flags({duel::MaterialFlag::kFaceUp})});
}

int ConstructionReward(testing::DuelFixtureBuilder builder, int building_id) {
  auto state = builder.Build();
  const auto& before = testing::DuelFixtureBuilder::Data(*state);
  const int coins = before.players[0].coins;
  const auto payment =
      rules::MinimumPayment(before, 0,
                            Material(duel::MaterialKind::kBuilding,
                                     building_id));
  state->ApplyAction(
      Action(generated::ActionKind::kConstructBuilding,
             {static_cast<std::int16_t>(building_id)}));
  return testing::DuelFixtureBuilder::Data(*state).players[0].coins -
         (coins - payment.coin_cost);
}

int Score(testing::DuelFixtureBuilder builder,
          open_spiel::Player player = 0) {
  const auto state = builder.Build();
  return rules::CivilianScore(testing::DuelFixtureBuilder::Data(*state),
                              player);
}

void DynamicBuildingCoinsUseTheConstructionSnapshot() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  {
    auto builder = TurnBuilder(game, 56);
    PlaceBuilt(builder, duel::MaterialKind::kWonder, 1, 0);
    PlaceBuilt(builder, duel::MaterialKind::kWonder, 2, 0);
    Check(ConstructionReward(builder, 56) == 4);
  }
  {
    auto builder = TurnBuilder(game, 57);
    PlaceBuilt(builder, duel::MaterialKind::kBuilding, 7, 0);
    PlaceBuilt(builder, duel::MaterialKind::kBuilding, 8, 0);
    Check(ConstructionReward(builder, 57) == 6);
  }
  {
    auto builder = TurnBuilder(game, 58);
    PlaceBuilt(builder, duel::MaterialKind::kBuilding, 2, 0);
    PlaceBuilt(builder, duel::MaterialKind::kBuilding, 3, 0);
    Check(ConstructionReward(builder, 58) == 4);
  }
  {
    auto builder = TurnBuilder(game, 59);
    PlaceBuilt(builder, duel::MaterialKind::kBuilding, 17, 0);
    PlaceBuilt(builder, duel::MaterialKind::kBuilding, 18, 0);
    Check(ConstructionReward(builder, 59) == 3);
  }
  {
    auto builder = TurnBuilder(game, 60);
    PlaceBuilt(builder, duel::MaterialKind::kBuilding, 9, 0);
    PlaceBuilt(builder, duel::MaterialKind::kBuilding, 10, 0);
    Check(ConstructionReward(builder, 60) == 2);
  }
}

void GuildCoinsUseTheLargerSingleCityCount() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  {
    auto builder = TurnBuilder(game, 67);
    for (int id : {17, 18}) {
      PlaceBuilt(builder, duel::MaterialKind::kBuilding, id, 0);
    }
    for (int id : {19, 20, 38}) {
      PlaceBuilt(builder, duel::MaterialKind::kBuilding, id, 1);
    }
    Check(ConstructionReward(builder, 67) == 3);
  }
  {
    auto builder = TurnBuilder(game, 68);
    for (int id : {2, 3, 7}) {
      PlaceBuilt(builder, duel::MaterialKind::kBuilding, id, 0);
    }
    for (int id : {4, 5, 6, 8}) {
      PlaceBuilt(builder, duel::MaterialKind::kBuilding, id, 1);
    }
    Check(ConstructionReward(builder, 68) == 4);
  }
  const std::array<std::pair<int, std::vector<int>>, 3> cases{{
      {70, {21, 22, 23}}, {71, {13, 14, 15}}, {73, {9, 10, 11}}}};
  for (const auto& [guild, buildings] : cases) {
    auto builder = TurnBuilder(game, guild);
    for (int id : buildings) {
      PlaceBuilt(builder, duel::MaterialKind::kBuilding, id, 1);
    }
    Check(ConstructionReward(builder, guild) == 3);
  }
}

void DynamicEndGameEffectsAreScoredExactlyOnce() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  {
    testing::DuelFixtureBuilder builder(game);
    builder.SetCoins(0, 0).SetCoins(1, 0);
    for (int id : {2, 3, 6}) {
      PlaceToken(builder, duel::MaterialKind::kProgress, id, 0);
    }
    Check(Score(builder) == 9);
  }
  {
    testing::DuelFixtureBuilder builder(game);
    builder.SetCoins(0, 0).SetCoins(1, 0);
    PlaceToken(builder, duel::MaterialKind::kProgress, 13, 0);
    for (int id : {1, 2}) {
      PlaceToken(builder, duel::MaterialKind::kMythology, id, 0);
    }
    for (int id : {1, 2}) {
      PlaceToken(builder, duel::MaterialKind::kOffering, id, 0);
    }
    Check(Score(builder) == 8);
  }
  {
    testing::DuelFixtureBuilder builder(game);
    builder.SetCoins(0, 0).SetCoins(1, 0);
    PlaceToken(builder, duel::MaterialKind::kProgress, 13, 0);
    PlaceToken(builder, duel::MaterialKind::kMythology, 1, 0);
    PlaceToken(builder, duel::MaterialKind::kOffering, 1, 0);
    builder.SetPlacement(
        {duel::MaterialKind::kOffering, 2},
        {duel::Zone::kBox, 0, -1, duel::kKnownToNone, 0});
    Check(Score(builder) == 4);
  }
  {
    testing::DuelFixtureBuilder baseline(game);
    baseline.SetCoins(0, 0).SetCoins(1, 0);
    for (int id : {17, 18}) {
      PlaceBuilt(baseline, duel::MaterialKind::kBuilding, id, 0);
    }
    for (int id : {19, 20, 38}) {
      PlaceBuilt(baseline, duel::MaterialKind::kBuilding, id, 1);
    }
    const int before = Score(baseline);
    PlaceBuilt(baseline, duel::MaterialKind::kBuilding, 67, 0);
    Check(Score(baseline) - before == 3);
  }
  const std::array<std::tuple<int, std::vector<int>, int>, 4> guild_scores{{
      {68, {2, 3, 7, 8}, 4},
      {70, {21, 22, 23}, 3},
      {71, {13, 14, 15}, 3},
      {73, {9, 10, 11}, 3},
  }};
  for (const auto& [guild, buildings, expected] : guild_scores) {
    testing::DuelFixtureBuilder baseline(game);
    baseline.SetCoins(0, 0).SetCoins(1, 0);
    for (int id : buildings) {
      PlaceBuilt(baseline, duel::MaterialKind::kBuilding, id, 1);
    }
    const int before = Score(baseline);
    PlaceBuilt(baseline, duel::MaterialKind::kBuilding, guild, 0);
    Check(Score(baseline) - before == expected);
  }
  {
    testing::DuelFixtureBuilder baseline(game);
    baseline.SetCoins(0, 0).SetCoins(1, 0);
    PlaceBuilt(baseline, duel::MaterialKind::kWonder, 1, 0);
    for (int id : {2, 3, 4}) {
      PlaceBuilt(baseline, duel::MaterialKind::kWonder, id, 1);
    }
    const int before = Score(baseline);
    PlaceBuilt(baseline, duel::MaterialKind::kBuilding, 69, 0);
    Check(Score(baseline) - before == 6);
  }
  {
    testing::DuelFixtureBuilder baseline(game);
    baseline.SetCoins(0, 8).SetCoins(1, 14);
    const int before = Score(baseline);
    PlaceBuilt(baseline, duel::MaterialKind::kBuilding, 72, 0);
    Check(Score(baseline) - before == 4);
  }
  const std::array<std::pair<std::vector<int>, int>, 7> temples{{
      {{87}, 5},
      {{88}, 5},
      {{89}, 5},
      {{90}, 5},
      {{91}, 5},
      {{87, 88}, 12},
      {{89, 90, 91}, 21},
  }};
  for (const auto& [ids, expected] : temples) {
    testing::DuelFixtureBuilder builder(game);
    builder.SetCoins(0, 0).SetCoins(1, 0);
    for (int id : ids) {
      PlaceBuilt(builder, duel::MaterialKind::kBuilding, id, 0);
    }
    Check(Score(builder) == expected);
  }
}

void ImmediateProgressScalarsAreAppliedExactlyOnce() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  {
    auto state = ProgressChoiceBuilder(game, 1).Build();
    const int before =
        rules::CivilianScore(testing::DuelFixtureBuilder::Data(*state), 0);
    state->ApplyAction(
        Action(generated::ActionKind::kChooseProgressToken, {1}));
    const auto& data = testing::DuelFixtureBuilder::Data(*state);
    Check(data.players[0].coins == 6);
    Check(rules::CivilianScore(data, 0) - before == 6);
  }
  {
    auto state = ProgressChoiceBuilder(game, 4).Build();
    const int before = rules::DistinctScientificSymbols(
        testing::DuelFixtureBuilder::Data(*state), 0);
    state->ApplyAction(
        Action(generated::ActionKind::kChooseProgressToken, {4}));
    Check(rules::DistinctScientificSymbols(
              testing::DuelFixtureBuilder::Data(*state), 0) ==
          before + 1);
  }
  {
    auto state = ProgressChoiceBuilder(game, 7).Build();
    const int before =
        rules::CivilianScore(testing::DuelFixtureBuilder::Data(*state), 0);
    state->ApplyAction(
        Action(generated::ActionKind::kChooseProgressToken, {7}));
    Check(rules::CivilianScore(testing::DuelFixtureBuilder::Data(*state), 0) -
              before ==
          7);
  }
  {
    auto state = ProgressChoiceBuilder(game, 10).Build();
    const int before =
        rules::CivilianScore(testing::DuelFixtureBuilder::Data(*state), 0);
    state->ApplyAction(
        Action(generated::ActionKind::kChooseProgressToken, {10}));
    const auto& data = testing::DuelFixtureBuilder::Data(*state);
    Check(data.players[0].coins == 6);
    Check(rules::CivilianScore(data, 0) - before == 2);
  }
}

void StrategyAndPoliorceticsApplyPerFutureRedShield() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  {
    auto builder = ProgressChoiceBuilder(game, 8);
    PlaceBuilt(builder, duel::MaterialKind::kBuilding, 9, 0);
    auto state = builder.Build();
    state->ApplyAction(
        Action(generated::ActionKind::kChooseProgressToken, {8}));
    Check(testing::DuelFixtureBuilder::Data(*state)
              .tracks.conflict_position == 0);
  }
  {
    auto builder = TurnBuilder(game, 9, 1);
    builder.SetTracks(Tracks(1)).SetCoins(1, 5);
    PlaceToken(builder, duel::MaterialKind::kProgress, 8, 0);
    PlaceToken(builder, duel::MaterialKind::kProgress, 14, 0);
    auto state = builder.Build();
    state->ApplyAction(
        Action(generated::ActionKind::kConstructBuilding, {9}));
    const auto& data = testing::DuelFixtureBuilder::Data(*state);
    Check(data.tracks.conflict_position == 2);
    Check(data.players[1].coins == 3);
  }
  {
    auto builder = TurnBuilder(game, 9, 1);
    duel::GlobalTracks tracks = Tracks(1);
    tracks.minerva_position = 1;
    builder.SetTracks(tracks).SetCoins(1, 5);
    PlaceToken(builder, duel::MaterialKind::kProgress, 14, 0);
    auto state = builder.Build();
    state->ApplyAction(
        Action(generated::ActionKind::kConstructBuilding, {9}));
    const auto& data = testing::DuelFixtureBuilder::Data(*state);
    Check(data.tracks.conflict_position == 0);
    Check(!data.tracks.minerva_position.has_value());
    Check(data.players[1].coins == 5);
  }
  {
    auto builder = TurnBuilder(game, 1, 1);
    builder.SetCoins(1, 1);
    PlaceToken(builder, duel::MaterialKind::kProgress, 8, 0);
    PlaceToken(builder, duel::MaterialKind::kProgress, 14, 0);
    builder.SetPlacement({duel::MaterialKind::kWonder, 2}, Owned(2, 0));
    auto state = builder.Build();
    state->ApplyAction(
        Action(generated::ActionKind::kConstructWonder, {1, 2}));
    const auto& data = testing::DuelFixtureBuilder::Data(*state);
    Check(data.tracks.conflict_position == 2);
    Check(data.players[1].coins == 0);
  }
}

void TheologyAndUrbanismAffectOnlyFutureMatchingConstruction() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  {
    auto builder = TurnBuilder(game, 1, 1);
    PlaceToken(builder, duel::MaterialKind::kProgress, 9, 0);
    builder.SetPlacement({duel::MaterialKind::kWonder, 1}, Owned(1, 0));
    auto state = builder.Build();
    state->ApplyAction(
        Action(generated::ActionKind::kConstructWonder, {1, 1}));
    Check(testing::DuelFixtureBuilder::Data(*state).current ==
          duel::NodeFrame{duel::NodeKind::kPlayerTurn, 0});
  }
  {
    auto builder = TurnBuilder(game, 1, 1);
    PlaceToken(builder, duel::MaterialKind::kProgress, 9, 0);
    builder.SetPlacement({duel::MaterialKind::kWonder, 4}, Owned(4, 0))
        .SetPlacement({duel::MaterialKind::kBuilding, 4},
                      {duel::Zone::kDraftPool, 1402, -1,
                       duel::kKnownToNone, 0});
    auto state = builder.Build();
    state->ApplyAction(
        Action(generated::ActionKind::kConstructWonder, {1, 4}));
    Check(testing::DuelFixtureBuilder::Data(*state).current ==
          duel::NodeFrame{duel::NodeKind::kPlayerTurn, 0});
    state->ApplyAction(
        Action(generated::ActionKind::kDiscardBuilding, {3}));
    Check(testing::DuelFixtureBuilder::Data(*state).current ==
          duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
  }
  {
    auto builder = TurnBuilder(game, 1, 1);
    PlaceToken(builder, duel::MaterialKind::kProgress, 9, 0);
    builder.SetPlacement({duel::MaterialKind::kWonder, 1}, Owned(1, 0))
        .SetPlacement({duel::MaterialKind::kBuilding, 3},
                      {duel::Zone::kBox, 0, -1, duel::kKnownToNone, 0})
        .SetPlacement({duel::MaterialKind::kBuilding, 24},
                      {duel::Zone::kDraftPool, 2505, -1,
                       duel::kKnownToNone, 0});
    auto state = builder.Build();
    state->ApplyAction(
        Action(generated::ActionKind::kConstructWonder, {1, 1}));
    const auto& data = testing::DuelFixtureBuilder::Data(*state);
    Check(data.tracks.age == 2);
    Check(data.current.kind == duel::NodeKind::kSelectStartPlayer);
  }
  {
    auto builder = TurnBuilder(game, 29, 2);
    PlaceToken(builder, duel::MaterialKind::kProgress, 10, 0);
    PlaceBuilt(builder, duel::MaterialKind::kBuilding, 9, 0);
    Check(ConstructionReward(builder, 29) == 4);
  }
  {
    auto builder = TurnBuilder(game, 29, 2);
    PlaceToken(builder, duel::MaterialKind::kProgress, 10, 0);
    PlaceBuilt(builder, duel::MaterialKind::kBuilding, 9, 1);
    PlaceControlledDecree(builder, 0, 15);
    Check(ConstructionReward(builder, 29) == 4);
  }
  {
    auto builder = TurnBuilder(game, 87, 3);
    PlaceToken(builder, duel::MaterialKind::kProgress, 10, 0);
    PlaceToken(builder, duel::MaterialKind::kMythology, 1, 0);
    Check(ConstructionReward(builder, 87) == 4);
  }
  {
    auto builder = TurnBuilder(game, 29, 2);
    PlaceToken(builder, duel::MaterialKind::kProgress, 10, 0);
    PlaceToken(builder, duel::MaterialKind::kProgress, 15, 0);
    Check(ConstructionReward(builder, 29) == 0);
  }
}

void OrganizedCrimeHandlesEveryDeckBoundaryWithoutLeakingCards() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  const auto conspire = [&](const std::vector<int>& ids) {
    testing::DuelFixtureBuilder builder(game);
    builder.SetCurrent(
               {duel::NodeKind::kChooseConspiratorAction, 0,
                duel::MaterialNodeSource(
                    Material(duel::MaterialKind::kBuilding, 81))})
        .SetPendingTurn({0, false})
        .SetTracks(Tracks(2))
        .SetTerminal({duel::TerminalReason::kNone,
                      open_spiel::kInvalidPlayer})
        .SetCoins(0, 20)
        .SetCoins(1, 20)
        .SetPlacement({duel::MaterialKind::kBuilding, 1}, Draft(2, 1))
        .SetPlacement({duel::MaterialKind::kBuilding, 81},
                      Owned(81, 0, true))
        .SetPlacement({duel::MaterialKind::kProgress, 12}, Owned(12, 0));
    for (std::size_t index = 0; index < ids.size(); ++index) {
      builder.SetPlacement(
          {duel::MaterialKind::kConspiracy,
           static_cast<std::int16_t>(ids[index])},
          {duel::Zone::kDeck,
           static_cast<std::int16_t>(ids.size() - index), -1,
           duel::kKnownToNone, 0});
    }
    auto state = builder.Build();
    const open_spiel::Action action =
        Action(generated::ActionKind::kConspire);
    const auto legal = state->LegalActions();
    if (ids.empty()) {
      Check(!std::binary_search(legal.begin(), legal.end(), action));
      return state;
    }
    Check(std::binary_search(legal.begin(), legal.end(), action));
    state->ApplyAction(action);
    const auto& data = testing::DuelFixtureBuilder::Data(*state);
    Check(data.current.kind != duel::NodeKind::kChooseConspiracy);
    Check(data.current.kind !=
          duel::NodeKind::kChooseConspireRemnantPosition);
    for (std::size_t index = 0; index < ids.size(); ++index) {
      Check(data.materials[Material(duel::MaterialKind::kConspiracy,
                                    ids[index])] ==
            PrivateOwned(static_cast<int>(index + 1), 0));
    }
    const std::string serialized = state->Serialize();
    Check(game->DeserializeState(serialized)->Serialize() == serialized);
    return state;
  };

  conspire({});
  conspire({1});
  auto left = conspire({1, 2});
  auto right = conspire({3, 4});
  Check(left->ObservationString(1) == right->ObservationString(1));
  Check(left->InformationStateString(1) == right->InformationStateString(1));
  Check(left->InformationStateTensor(1) == right->InformationStateTensor(1));
  Check(left->InformationStateString(0) != right->InformationStateString(0));
}

void InternalPaymentActionsHaveAStableGlobalRegistry() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto state = game->NewInitialState();
  const std::array<std::string_view, 6> names{{
      "coin", "clay", "wood", "stone", "glass", "papyrus"}};
  for (std::size_t index = 0; index < names.size(); ++index) {
    const auto resource = static_cast<generated::Resource>(index);
    const open_spiel::Action action = duel::PaymentAction(resource);
    Check(action == generated::kNumDistinctActions +
                        static_cast<open_spiel::Action>(index));
    Check(duel::DecodePaymentAction(action) == resource);
    Check(state->ActionToString(0, action) ==
          "choose_payment_symbol(" + std::string(names[index]) + ")");
  }
  Check(!duel::DecodePaymentAction(generated::kNumDistinctActions - 1));
  Check(!duel::DecodePaymentAction(duel::kNumDistinctActions));
}

void EconomyReceivesOnlyActualBankTradeCoins() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  {
    auto builder = TurnBuilder(game, 51, 3);
    builder.SetCoins(0, 10).SetCoins(1, 10);
    PlaceToken(builder, duel::MaterialKind::kProgress, 3, 1);
    auto state = builder.Build();
    state->ApplyAction(
        Action(generated::ActionKind::kConstructBuilding, {51}));
    const auto& data = testing::DuelFixtureBuilder::Data(*state);
    Check(data.players[0].coins == 2);
    Check(data.players[1].coins == 10);
  }
  {
    auto builder = TurnBuilder(game, 29, 2);
    builder.SetCoins(0, 10).SetCoins(1, 10);
    PlaceBuilt(builder, duel::MaterialKind::kBuilding, 9, 0);
    PlaceToken(builder, duel::MaterialKind::kProgress, 3, 1);
    auto state = builder.Build();
    state->ApplyAction(
        Action(generated::ActionKind::kConstructBuilding, {29}));
    const auto& data = testing::DuelFixtureBuilder::Data(*state);
    Check(data.players[0].coins == 10);
    Check(data.players[1].coins == 10);
  }
  {
    auto builder = TurnBuilder(game, 29, 2);
    builder.SetCoins(0, 10).SetCoins(1, 10);
    PlaceToken(builder, duel::MaterialKind::kProgress, 3, 1);
    PlaceToken(builder, duel::MaterialKind::kProgress, 15, 0);
    auto state = builder.Build();
    state->ApplyAction(
        Action(generated::ActionKind::kConstructBuilding, {29}));
    const auto& data = testing::DuelFixtureBuilder::Data(*state);
    Check(data.players[0].coins == 9);
    Check(data.players[1].coins == 10);
  }
}

void EconomyPreservesPlayerDistinguishableDecreePaymentChoices() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  Check(game->NumDistinctActions() == generated::kNumDistinctActions + 6);
  auto builder = TurnBuilder(game, 39, 2);
  builder.SetCoins(0, 10)
      .SetCoins(1, 10)
      .SetSenate(0, {1, 0, 0, 0, 0, 0}, 11)
      .SetSenate(1, {0, 0, 0, 0, 0, 0}, 12)
      .SetPlacement({duel::MaterialKind::kDecree, 5},
                    {duel::Zone::kBoard, 11, -1, duel::kKnownToBoth,
                     Flags({duel::MaterialFlag::kFaceUp})});
  PlaceBuilt(builder, duel::MaterialKind::kBuilding, 3, 1);
  PlaceToken(builder, duel::MaterialKind::kProgress, 3, 1);
  auto state = builder.Build();
  state->ApplyAction(
      Action(generated::ActionKind::kConstructBuilding, {39}));
  const open_spiel::Action ignore_coin = generated::kNumDistinctActions;
  const open_spiel::Action ignore_clay = generated::kNumDistinctActions + 1;
  Check(testing::DuelFixtureBuilder::Data(*state).current ==
        duel::NodeFrame{
            duel::NodeKind::kChoosePaymentPlan, 0,
            duel::MaterialNodeSource(
                Material(duel::MaterialKind::kBuilding, 39))});
  Check(state->LegalActions() ==
        std::vector<open_spiel::Action>({ignore_coin, ignore_clay}));
  Check(state->ActionToString(0, ignore_coin) ==
        "choose_payment_symbol(coin)");
  Check(state->ActionToString(0, ignore_clay) ==
        "choose_payment_symbol(clay)");
  const std::string serialized = state->Serialize();
  auto paid_trade = state->Clone();
  paid_trade->ApplyAction(ignore_coin);
  const auto& paid_trade_data = testing::DuelFixtureBuilder::Data(
      dynamic_cast<const duel::DuelState&>(*paid_trade));
  Check(paid_trade_data.players[0].coins == 7);
  Check(paid_trade_data.players[1].coins == 13);
  Check(paid_trade->FullHistory().back() ==
        open_spiel::State::PlayerAction{0, ignore_coin});
  const std::string paid_trade_serialized = paid_trade->Serialize();
  Check(game->DeserializeState(paid_trade_serialized)->Serialize() ==
        paid_trade_serialized);
  auto avoided_trade = game->DeserializeState(serialized);
  avoided_trade->ApplyAction(ignore_clay);
  const auto& avoided_trade_data = testing::DuelFixtureBuilder::Data(
      dynamic_cast<const duel::DuelState&>(*avoided_trade));
  Check(avoided_trade_data.players[0].coins == 7);
  Check(avoided_trade_data.players[1].coins == 10);
  Check(avoided_trade->FullHistory().back() ==
        open_spiel::State::PlayerAction{0, ignore_clay});
  for (open_spiel::Player viewer = 0; viewer < 2; ++viewer) {
    Check(paid_trade_data.visible_history[viewer].back().action == ignore_coin);
    Check(avoided_trade_data.visible_history[viewer].back().action ==
          ignore_clay);
    const auto paid_tensor = paid_trade->InformationStateTensor(viewer);
    const auto avoided_tensor = avoided_trade->InformationStateTensor(viewer);
    const std::size_t event =
        paid_trade_data.visible_history[viewer].size() - 1;
    const std::size_t offset =
        duel::kObservationTensorSize +
        event * static_cast<std::size_t>(duel::kVisibleEventTensorWidth);
    Check(paid_tensor[offset + 3] == generated::kActionFamilyCount + 1);
    Check(paid_tensor[offset + 4] == 1);
    Check(paid_tensor[offset + 5] ==
          static_cast<int>(generated::Resource::kCoin));
    Check(avoided_tensor[offset + 3] == generated::kActionFamilyCount + 1);
    Check(avoided_tensor[offset + 4] == 1);
    Check(avoided_tensor[offset + 5] ==
          static_cast<int>(generated::Resource::kClay));
    Check(paid_trade->InformationStateString(viewer) !=
          avoided_trade->InformationStateString(viewer));
  }
  const std::string avoided_trade_serialized = avoided_trade->Serialize();
  Check(game->DeserializeState(avoided_trade_serialized)->Serialize() ==
        avoided_trade_serialized);

  auto without_economy = TurnBuilder(game, 39, 2);
  without_economy.SetCoins(0, 10).SetCoins(1, 10);
  PlaceControlledDecree(without_economy, 0, 5);
  PlaceBuilt(without_economy, duel::MaterialKind::kBuilding, 3, 1);
  auto automatic = without_economy.Build();
  automatic->ApplyAction(
      Action(generated::ActionKind::kConstructBuilding, {39}));
  const auto& automatic_data = testing::DuelFixtureBuilder::Data(*automatic);
  Check(automatic_data.current.kind != duel::NodeKind::kChoosePaymentPlan);
  Check(automatic_data.players[0].coins == 7);
  Check(automatic_data.players[1].coins == 10);
}

void EveryBuildingAndProgressTokenHasAnExecutableDirectFixture() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  for (int id = 1; id <= static_cast<int>(generated::kBuildings.size());
       ++id) {
    const int material_age = generated::kBuildings[id - 1].age;
    const int age = material_age >= 1 && material_age <= 3 ? material_age : 3;
    auto state = TurnBuilder(game, id, age).Build();
    const auto action =
        Action(generated::ActionKind::kConstructBuilding,
               {static_cast<std::int16_t>(id)});
    const auto legal = state->LegalActions();
    Check(std::binary_search(legal.begin(), legal.end(), action));
    const auto& before = testing::DuelFixtureBuilder::Data(*state);
    const rules::PaymentPlan payment = rules::MinimumPayment(
        before, 0, Material(duel::MaterialKind::kBuilding, id));
    const generated::BuildingData& building = generated::kBuildings[id - 1];
    state->ApplyAction(action);
    const auto& data = testing::DuelFixtureBuilder::Data(*state);
    const auto& placement =
        data.materials[Material(duel::MaterialKind::kBuilding, id)];
    Check(placement.zone == duel::Zone::kPlayerArea);
    Check(placement.owner == 0);
    Check((placement.flags & static_cast<duel::MaterialFlags>(
                                 duel::MaterialFlag::kConstructed)) != 0);
    int dynamic_coins =
        building.coins_per_wonder * rules::BuiltWonderCount(data);
    if (building.coins_per_building_type != generated::BuildingType::kNone) {
      dynamic_coins +=
          building.coins_per_building_amount *
          rules::BuiltBuildingCount(data, 0,
                                    building.coins_per_building_type);
    }
    Check(data.players[0].coins ==
          100 - payment.coin_cost + building.item.coins + dynamic_coins);
    Check(data.tracks.conflict_position == building.item.military);
    Check(rules::DistinctScientificSymbols(data, 0) ==
          (building.item.scientific_symbol > 0 ? 1 : 0));
    if (building.age != 4) {
      const int military_points =
          building.item.military >= 3
              ? 5
              : building.item.military > 0 ? 2 : 0;
      const int grand_temple_points = building.age == 6 ? 5 : 0;
      Check(rules::CivilianScore(data, 0) ==
            data.players[0].coins / 3 + building.item.victory_points +
                military_points + grand_temple_points);
    }
  }
  for (int id = 1;
       id <= static_cast<int>(generated::kProgressTokens.size()); ++id) {
    testing::DuelFixtureBuilder builder(game);
    builder.SetCurrent(
               {duel::NodeKind::kChooseProgressToken, 0,
                duel::MaterialNodeSource(
                    Material(duel::MaterialKind::kBuilding, 13))})
        .SetPendingTurn({0, false})
        .SetTracks(Tracks(1))
        .SetTerminal({duel::TerminalReason::kNone,
                      open_spiel::kInvalidPlayer})
        .SetCoins(0, 20)
        .SetCoins(1, 20)
        .SetPlacement({duel::MaterialKind::kBuilding, 1}, Draft(1, 1))
        .SetPlacement({duel::MaterialKind::kBuilding, 13}, Owned(13, 0, true))
        .SetPlacement({duel::MaterialKind::kProgress,
                       static_cast<std::int16_t>(id)},
                      {duel::Zone::kBoard, static_cast<std::int16_t>(id), -1,
                       duel::kKnownToBoth,
                       Flags({duel::MaterialFlag::kFaceUp})});
    auto state = builder.Build();
    const auto action =
        Action(generated::ActionKind::kChooseProgressToken,
               {static_cast<std::int16_t>(id)});
    Check(state->LegalActions() == std::vector<open_spiel::Action>{action});
    const generated::ItemData& progress =
        generated::kProgressTokens[id - 1];
    state->ApplyAction(action);
    const auto& data = testing::DuelFixtureBuilder::Data(*state);
    const auto& placement =
        data.materials[Material(duel::MaterialKind::kProgress, id)];
    Check(placement.zone == duel::Zone::kPlayerArea);
    Check(placement.owner == 0);
    Check(data.players[0].coins == 20 + progress.coins);
    Check(rules::DistinctScientificSymbols(data, 0) ==
          1 + (progress.scientific_symbol > 0 ? 1 : 0));
    const int dynamic_points = id == 6 ? 3 : 0;
    Check(rules::CivilianScore(data, 0) ==
          data.players[0].coins / 3 + progress.victory_points +
              dynamic_points);
  }
}

int main() {
  DynamicBuildingCoinsUseTheConstructionSnapshot();
  GuildCoinsUseTheLargerSingleCityCount();
  DynamicEndGameEffectsAreScoredExactlyOnce();
  ImmediateProgressScalarsAreAppliedExactlyOnce();
  StrategyAndPoliorceticsApplyPerFutureRedShield();
  TheologyAndUrbanismAffectOnlyFutureMatchingConstruction();
  OrganizedCrimeHandlesEveryDeckBoundaryWithoutLeakingCards();
  InternalPaymentActionsHaveAStableGlobalRegistry();
  EconomyReceivesOnlyActualBankTradeCoins();
  EconomyPreservesPlayerDistinguishableDecreePaymentChoices();
  EveryBuildingAndProgressTokenHasAnExecutableDirectFixture();
  return 0;
}
