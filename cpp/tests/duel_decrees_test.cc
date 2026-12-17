#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <memory>
#include <source_location>

#include "cpp/game/duel_rules.h"
#include "cpp/testing/duel_fixture_builder.h"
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

duel::MaterialFlags Flags(std::initializer_list<duel::MaterialFlag> flags) {
  duel::MaterialFlags value = 0;
  for (duel::MaterialFlag flag : flags) {
    value |= static_cast<duel::MaterialFlags>(flag);
  }
  return value;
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

duel::MaterialIndex Material(duel::MaterialKind kind, int id) {
  const auto material =
      duel::ToMaterialIndex({kind, static_cast<std::int16_t>(id)});
  Check(material.has_value());
  return *material;
}

duel::NodeSource Source(duel::MaterialKind kind, int id) {
  return duel::MaterialNodeSource(Material(kind, id));
}

duel::GlobalTracks Tracks(int age, int conflict = 0) {
  duel::GlobalTracks tracks;
  tracks.age = static_cast<std::int8_t>(age);
  tracks.game_start_player = 0;
  tracks.age_start_player = 0;
  tracks.conflict_position = static_cast<std::int8_t>(conflict);
  return tracks;
}

testing::DuelFixtureBuilder
TurnBuilder(const std::shared_ptr<const open_spiel::Game> &game, int age,
            int target_building) {
  testing::DuelFixtureBuilder builder(game);
  const int target_column = age == 3 ? 6 : 5;
  const int reserve_column = age == 3 ? 8 : 7;
  builder.SetCurrent({duel::NodeKind::kPlayerTurn, 0})
      .SetTracks(Tracks(age))
      .SetTerminal({duel::TerminalReason::kNone, open_spiel::kInvalidPlayer})
      .SetCoins(0, 100)
      .SetCoins(1, 10)
      .SetPlacement(
          {duel::MaterialKind::kBuilding,
           static_cast<std::int16_t>(target_building)},
          {duel::Zone::kDraftPool,
           static_cast<std::int16_t>(age * 1000 + 100 + target_column), -1,
           duel::kKnownToBoth, Flags({duel::MaterialFlag::kFaceUp})})
      .SetPlacement(
          {duel::MaterialKind::kBuilding, 1},
          {duel::Zone::kDraftPool,
           static_cast<std::int16_t>(age * 1000 + 100 + reserve_column), -1,
           duel::kKnownToBoth, Flags({duel::MaterialFlag::kFaceUp})});
  return builder;
}

void PlaceControlledDecree(testing::DuelFixtureBuilder &builder, int id,
                           open_spiel::Player controller, bool face_up = true) {
  builder.SetSenate(controller, {1, 0, 0, 0, 0, 0}, 11)
      .SetSenate(1 - controller, {0, 0, 0, 0, 0, 0}, 12)
      .SetPlacement(
          {duel::MaterialKind::kDecree, static_cast<std::int16_t>(id)},
          {duel::Zone::kBoard, 11, -1,
           face_up ? duel::kKnownToBoth : duel::kKnownToNone,
           face_up ? Flags({duel::MaterialFlag::kFaceUp})
                   : duel::MaterialFlags{0}});
}

void PlaceWonder(testing::DuelFixtureBuilder &builder, int id) {
  builder.SetPlacement(
      {duel::MaterialKind::kWonder, static_cast<std::int16_t>(id)},
      {duel::Zone::kPlayerArea, static_cast<std::int16_t>(id), 0,
       duel::kKnownToBoth, Flags({duel::MaterialFlag::kFaceUp})});
}

void DecreesOneThroughFourRewardTheControllerBeforeTerminalChecks() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  struct Case {
    int decree;
    int building;
    int age;
    int conflict;
  };
  for (const Case test :
       std::array<Case, 4>{Case{1, 42, 2, 0}, Case{2, 52, 3, 0},
                           Case{3, 38, 2, 0}, Case{4, 51, 3, 8}}) {
    for (open_spiel::Player controller : {0, 1}) {
      auto rewarded_builder = TurnBuilder(game, test.age, test.building);
      rewarded_builder.SetTracks(Tracks(test.age, test.conflict));
      PlaceControlledDecree(rewarded_builder, test.decree, controller);
      auto rewarded = rewarded_builder.BuildWithChanceLedger();

      auto hidden_builder = TurnBuilder(game, test.age, test.building);
      hidden_builder.SetTracks(Tracks(test.age, test.conflict));
      PlaceControlledDecree(hidden_builder, test.decree, controller, false);
      auto hidden = hidden_builder.BuildWithChanceLedger();

      const auto construct = Action(generated::ActionKind::kConstructBuilding,
                                    {static_cast<std::int16_t>(test.building)});
      rewarded->ApplyAction(construct);
      hidden->ApplyAction(construct);
      const auto &rewarded_data = testing::DuelFixtureBuilder::Data(*rewarded);
      const auto &hidden_data = testing::DuelFixtureBuilder::Data(*hidden);
      Check(rewarded_data.players[controller].coins ==
            hidden_data.players[controller].coins + test.age);
      Check(rewarded_data.players[1 - controller].coins ==
            hidden_data.players[1 - controller].coins);
      if (test.decree == 4) {
        Check(rewarded_data.terminal ==
              duel::TerminalResult{duel::TerminalReason::kMilitary, 0});
      }
    }
  }
}

void DecreeRewardsRequireFaceUpControlAndTheMatchingColor() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  struct Case {
    int decree;
    int matching_building;
    int other_building;
    int age;
  };
  for (const Case test :
       std::array<Case, 4>{Case{1, 42, 38, 2}, Case{2, 52, 51, 3},
                           Case{3, 38, 42, 2}, Case{4, 51, 52, 3}}) {
    {
      auto builder = TurnBuilder(game, test.age, test.matching_building);
      PlaceControlledDecree(builder, test.decree, 1, false);
      auto state = builder.BuildWithChanceLedger();
      state->ApplyAction(
          Action(generated::ActionKind::kConstructBuilding,
                 {static_cast<std::int16_t>(test.matching_building)}));
      Check(testing::DuelFixtureBuilder::Data(*state).players[1].coins == 10);
    }
    {
      auto builder = TurnBuilder(game, test.age, test.matching_building);
      builder.SetSenate(0, {1, 0, 0, 0, 0, 0}, 11)
          .SetSenate(1, {1, 0, 0, 0, 0, 0}, 11)
          .SetPlacement({duel::MaterialKind::kDecree,
                         static_cast<std::int16_t>(test.decree)},
                        {duel::Zone::kBoard, 11, -1, duel::kKnownToBoth,
                         Flags({duel::MaterialFlag::kFaceUp})});
      auto state = builder.BuildWithChanceLedger();
      state->ApplyAction(
          Action(generated::ActionKind::kConstructBuilding,
                 {static_cast<std::int16_t>(test.matching_building)}));
      Check(testing::DuelFixtureBuilder::Data(*state).players[1].coins == 10);
    }
    {
      auto builder = TurnBuilder(game, test.age, test.other_building);
      PlaceControlledDecree(builder, test.decree, 1);
      auto state = builder.BuildWithChanceLedger();
      state->ApplyAction(
          Action(generated::ActionKind::kConstructBuilding,
                 {static_cast<std::int16_t>(test.other_building)}));
      Check(testing::DuelFixtureBuilder::Data(*state).players[1].coins == 10);
    }
  }
}

void DecreeThirteenOnlyRewardsTheNormalDiscardAction() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  {
    auto builder = TurnBuilder(game, 1, 2);
    builder.SetCoins(0, 10).SetPlacement(
        {duel::MaterialKind::kBuilding, 17},
        {duel::Zone::kPlayerArea, 17, 0, duel::kKnownToBoth,
         Flags(
             {duel::MaterialFlag::kFaceUp, duel::MaterialFlag::kConstructed})});
    PlaceControlledDecree(builder, 13, 0);
    auto state = builder.BuildWithChanceLedger();
    state->ApplyAction(Action(generated::ActionKind::kDiscardBuilding, {2}));
    Check(testing::DuelFixtureBuilder::Data(*state).players[0].coins == 15);
  }
  {
    auto builder = TurnBuilder(game, 1, 2);
    builder.SetCoins(0, 10).SetPlacement(
        {duel::MaterialKind::kBuilding, 17},
        {duel::Zone::kPlayerArea, 17, 0, duel::kKnownToBoth,
         Flags(
             {duel::MaterialFlag::kFaceUp, duel::MaterialFlag::kConstructed})});
    PlaceControlledDecree(builder, 13, 1);
    auto state = builder.BuildWithChanceLedger();
    state->ApplyAction(Action(generated::ActionKind::kDiscardBuilding, {2}));
    const auto &data = testing::DuelFixtureBuilder::Data(*state);
    Check(data.players[0].coins == 13);
    Check(data.players[1].coins == 10);
  }
  {
    auto builder = TurnBuilder(game, 1, 2);
    builder.SetCoins(0, 10).SetPlacement(
        {duel::MaterialKind::kConspiracy, 1},
        {duel::Zone::kPlayerArea, 2, 0, duel::KnownToPlayer(0), 0});
    PlaceControlledDecree(builder, 13, 0);
    auto state = builder.BuildWithChanceLedger();
    state->ApplyAction(
        Action(generated::ActionKind::kPrepareConspiracy, {2, 1}));
    Check(testing::DuelFixtureBuilder::Data(*state).players[0].coins == 10);
  }
}

void DecreeFourteenRewardsEveryAgeAndEitherController() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  struct Case {
    int age;
    int building;
  };
  for (const Case test :
       std::array<Case, 3>{Case{1, 2}, Case{2, 42}, Case{3, 52}}) {
    for (open_spiel::Player controller : {0, 1}) {
      const auto build = [&](bool face_up) {
        auto builder = TurnBuilder(game, test.age, test.building);
        PlaceWonder(builder, 1);
        PlaceControlledDecree(builder, 14, controller, face_up);
        auto state = builder.BuildWithChanceLedger();
        state->ApplyAction(
            Action(generated::ActionKind::kConstructWonder,
                   {static_cast<std::int16_t>(test.building), 1}));
        return state;
      };
      auto rewarded = build(true);
      auto hidden = build(false);
      const auto &rewarded_data = testing::DuelFixtureBuilder::Data(*rewarded);
      const auto &hidden_data = testing::DuelFixtureBuilder::Data(*hidden);
      Check(rewarded_data.players[controller].coins ==
            hidden_data.players[controller].coins + test.age);
      Check(rewarded_data.players[1 - controller].coins ==
            hidden_data.players[1 - controller].coins);
    }
  }
}

void DecreeFourteenRewardsFreeAndTerminalWonderConstruction() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  {
    auto builder = TurnBuilder(game, 3, 52);
    builder
        .SetCurrent({duel::NodeKind::kConstructWonderWithDiscardedBuilding, 0,
                     Source(duel::MaterialKind::kDivinity, 11)})
        .SetPendingTurn({0, false})
        .SetPlacement({duel::MaterialKind::kBuilding, 52},
                      {duel::Zone::kDiscard, 52, -1, duel::kKnownToBoth,
                       Flags({duel::MaterialFlag::kFaceUp})})
        .SetPlacement({duel::MaterialKind::kDivinity, 11},
                      {duel::Zone::kPlayerArea, 11, 0, duel::kKnownToBoth,
                       Flags({duel::MaterialFlag::kFaceUp})});
    PlaceWonder(builder, 1);
    PlaceControlledDecree(builder, 14, 1);
    auto state = builder.BuildWithChanceLedger();
    state->ApplyAction(
        Action(generated::ActionKind::kConstructWonder, {52, 1}));
    const auto &data = testing::DuelFixtureBuilder::Data(*state);
    Check(data.players[0].coins == 100);
    Check(data.players[1].coins == 13);
  }
  {
    auto builder = TurnBuilder(game, 3, 52);
    builder.SetTracks(Tracks(3, 8));
    PlaceWonder(builder, 2);
    PlaceControlledDecree(builder, 14, 1);
    auto state = builder.BuildWithChanceLedger();
    state->ApplyAction(
        Action(generated::ActionKind::kConstructWonder, {52, 2}));
    const auto &data = testing::DuelFixtureBuilder::Data(*state);
    Check(data.players[1].coins == 13);
    Check(data.terminal ==
          duel::TerminalResult{duel::TerminalReason::kMilitary, 0});
  }
}

void ConstructionRewardsFollowPoliorceticsBeforeSenateChoices() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  for (int decree : {4, 14}) {
    for (int conflict : {0, 2}) {
      auto builder = TurnBuilder(game, 2, 31);
      builder.SetTracks(Tracks(2, conflict))
          .SetCoins(1, 1)
          .SetPlacement({duel::MaterialKind::kProgress, 14},
                        {duel::Zone::kPlayerArea, 14, 0, duel::kKnownToBoth,
                         Flags({duel::MaterialFlag::kFaceUp})});
      PlaceControlledDecree(builder, decree, 1);
      PlaceWonder(builder, 2);
      auto state = builder.BuildWithChanceLedger();
      state->ApplyAction(
          decree == 4 ? Action(generated::ActionKind::kConstructBuilding, {31})
                      : Action(generated::ActionKind::kConstructWonder, {31, 2}));
      const auto &data = testing::DuelFixtureBuilder::Data(*state);
      // The opponent can lose only one coin before collecting two.
      Check(data.players[1].coins == 2);
      if (conflict == 2) {
        Check(data.current.kind == duel::NodeKind::kPlaceInfluenceForced);
        state->ApplyAction(Action(generated::ActionKind::kPlaceInfluence, {2}));
        Check(testing::DuelFixtureBuilder::Data(*state).players[1].coins == 1);
      }
    }
  }
}

void DecreeFourteenResolvesBeforeInfluenceWithoutRetroactiveReward() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  for (bool face_up : {true, false}) {
    auto builder = TurnBuilder(game, 2, 42);
    PlaceWonder(builder, 14);
    PlaceControlledDecree(builder, 14, 1, face_up);
    auto state = builder.BuildWithChanceLedger();
    state->ApplyAction(
        Action(generated::ActionKind::kConstructWonder, {42, 14}));
    const auto &choosing = testing::DuelFixtureBuilder::Data(*state);
    Check(choosing.players[1].coins == (face_up ? 12 : 10));
    Check(choosing.current ==
          duel::NodeFrame{duel::NodeKind::kPlaceInfluence, 0,
                          Source(duel::MaterialKind::kWonder, 14)});
    state->ApplyAction(Action(generated::ActionKind::kPlaceInfluence, {1}));
    const auto &resolved = testing::DuelFixtureBuilder::Data(*state);
    Check(resolved.players[1].coins == (face_up ? 12 : 10));
    if (!face_up) {
      const auto &decree =
          resolved.materials[Material(duel::MaterialKind::kDecree, 14)];
      Check(decree.known_to == duel::kKnownToBoth);
      Check((decree.flags & Flags({duel::MaterialFlag::kFaceUp})) != 0);
    }
  }
}

void MovingInfluenceIntoAChamberRevealsItsFaceDownDecree() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  testing::DuelFixtureBuilder builder(game);
  builder.SetCurrent({duel::NodeKind::kMoveInfluence, 0,
                      Source(duel::MaterialKind::kConspiracy, 1)})
      .SetPendingTurn({0, false})
      .SetTracks(Tracks(1))
      .SetTerminal({duel::TerminalReason::kNone, open_spiel::kInvalidPlayer})
      .SetCoins(0, 10)
      .SetCoins(1, 10)
      .SetSenate(0, {1, 0, 0, 0, 0, 0}, 11)
      .SetSenate(1, {0, 0, 0, 0, 0, 0}, 12)
      .SetPlacement({duel::MaterialKind::kConspiracy, 1},
                    {duel::Zone::kPlayerArea, 1, 0, duel::kKnownToBoth,
                     Flags({duel::MaterialFlag::kFaceUp,
                            duel::MaterialFlag::kTriggered})})
      .SetPlacement({duel::MaterialKind::kDecree, 1},
                    {duel::Zone::kBoard, 21, -1, duel::kKnownToNone,
                     duel::MaterialFlags{0}});
  auto state = builder.Build();
  state->ApplyAction(Action(generated::ActionKind::kMoveInfluence, {1, 2}));
  const auto &data = testing::DuelFixtureBuilder::Data(*state);
  const auto &decree =
      data.materials[Material(duel::MaterialKind::kDecree, 1)];
  Check(decree.known_to == duel::kKnownToBoth);
  Check((decree.flags & Flags({duel::MaterialFlag::kFaceUp})) != 0);
  Check(duel::rules::DecreeController(data, 1) ==
        std::optional<open_spiel::Player>{0});
}

int main() {
  MovingInfluenceIntoAChamberRevealsItsFaceDownDecree();
  DecreesOneThroughFourRewardTheControllerBeforeTerminalChecks();
  DecreeRewardsRequireFaceUpControlAndTheMatchingColor();
  DecreeThirteenOnlyRewardsTheNormalDiscardAction();
  DecreeFourteenRewardsEveryAgeAndEitherController();
  DecreeFourteenRewardsFreeAndTerminalWonderConstruction();
  ConstructionRewardsFollowPoliorceticsBeforeSenateChoices();
  DecreeFourteenResolvesBeforeInfluenceWithoutRetroactiveReward();
  return 0;
}
