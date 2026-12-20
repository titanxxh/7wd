#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <memory>
#include <source_location>
#include <string>
#include <vector>

#include "cpp/testing/duel_fixture_builder.h"
#include "open_spiel/spiel.h"

namespace duel = open_spiel::seven_wonders_duel;
namespace generated = open_spiel::seven_wonders_duel::generated;
namespace testing = open_spiel::seven_wonders_duel::testing;
using Json = nlohmann::json;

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

bool HasFlag(const duel::MaterialPlacement& placement,
             duel::MaterialFlag flag) {
  return (placement.flags & static_cast<duel::MaterialFlags>(flag)) != 0;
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

const duel::MaterialPlacement& Placement(const duel::DuelState& state,
                                         duel::MaterialKind kind, int id) {
  return testing::DuelFixtureBuilder::Data(state).materials[Material(kind, id)];
}

duel::DuelState& AsDuel(open_spiel::State& state) {
  auto* duel_state = dynamic_cast<duel::DuelState*>(&state);
  Check(duel_state != nullptr);
  return *duel_state;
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

std::vector<open_spiel::Action> Sorted(
    std::initializer_list<open_spiel::Action> actions) {
  std::vector<open_spiel::Action> result(actions);
  std::sort(result.begin(), result.end());
  return result;
}

struct ExpectedSpielError {};

void ThrowSpielError(const std::string&) { throw ExpectedSpielError{}; }
void AbortSpielError(const std::string& error) {
  std::fprintf(stderr, "%s\n", error.c_str());
  std::abort();
}

void CheckRejectedAtomically(duel::DuelState& state,
                             open_spiel::Action action) {
  const std::string serialized = state.Serialize();
  const auto history = state.FullHistory();
  const auto legal = state.LegalActions();
  const int move_number = state.MoveNumber();
  const auto ledger = state.ChanceInvocationsSince(0);
  const std::array<std::string, 2> observations{state.ObservationString(0),
                                                state.ObservationString(1)};
  const std::array<std::string, 2> information_states{
      state.InformationStateString(0), state.InformationStateString(1)};
  const std::array<std::vector<float>, 2> observation_tensors{
      state.ObservationTensor(0), state.ObservationTensor(1)};
  const std::array<std::vector<float>, 2> information_state_tensors{
      state.InformationStateTensor(0), state.InformationStateTensor(1)};
  open_spiel::SetErrorHandler(ThrowSpielError);
  bool rejected = false;
  try {
    state.ApplyAction(action);
  } catch (const ExpectedSpielError&) {
    rejected = true;
  }
  open_spiel::SetErrorHandler(AbortSpielError);
  Check(rejected);
  Check(state.Serialize() == serialized);
  Check(state.FullHistory() == history);
  Check(state.LegalActions() == legal);
  Check(state.MoveNumber() == move_number);
  Check(state.ChanceInvocationsSince(0) == ledger);
  for (open_spiel::Player player = 0; player < 2; ++player) {
    Check(state.ObservationString(player) == observations[player]);
    Check(state.InformationStateString(player) == information_states[player]);
    Check(state.ObservationTensor(player) == observation_tensors[player]);
    Check(state.InformationStateTensor(player) ==
          information_state_tensors[player]);
  }
}

void CheckLegalActionsExecutable(const duel::DuelState& state) {
  const auto actions = state.LegalActions();
  Check(!actions.empty());
  Check(std::is_sorted(actions.begin(), actions.end()));
  Check(std::adjacent_find(actions.begin(), actions.end()) == actions.end());
  for (open_spiel::Action action : actions) {
    auto clone = state.Clone();
    clone->ApplyAction(action);
  }
}

duel::MaterialPlacement Draft(int column) {
  return {duel::Zone::kDraftPool,
          static_cast<std::int16_t>(1500 + column), -1, duel::kKnownToBoth,
          Flags({duel::MaterialFlag::kFaceUp})};
}

duel::GlobalTracks Tracks() {
  duel::GlobalTracks tracks;
  tracks.age = 1;
  tracks.game_start_player = 0;
  tracks.age_start_player = 0;
  return tracks;
}

testing::DuelFixtureBuilder ContinuationBuilder(
    const std::shared_ptr<const open_spiel::Game>& game, duel::NodeKind kind,
    open_spiel::Player actor, duel::NodeSource source) {
  testing::DuelFixtureBuilder builder(game);
  builder.SetCurrent({kind, actor, source})
      .SetPendingTurn({actor, false})
      .SetTracks(Tracks())
      .SetTerminal({duel::TerminalReason::kNone, open_spiel::kInvalidPlayer})
      .SetCoins(0, 100)
      .SetCoins(1, 100)
      .SetPlacement({duel::MaterialKind::kBuilding, 1}, Draft(1))
      .SetPlacement({duel::MaterialKind::kBuilding, 3}, Draft(3));
  if (source == Source(duel::MaterialKind::kWonder, 14)) {
    builder.SetPlacement(
        {duel::MaterialKind::kWonder, 14},
        {duel::Zone::kPlayerArea, 14, static_cast<std::int8_t>(actor),
         duel::kKnownToBoth,
         Flags({duel::MaterialFlag::kFaceUp,
                duel::MaterialFlag::kConstructed})});
  } else if (source == Source(duel::MaterialKind::kBuilding, 79)) {
    builder.SetPlacement(
        {duel::MaterialKind::kBuilding, 79},
        {duel::Zone::kPlayerArea, 79, static_cast<std::int8_t>(actor),
         duel::kKnownToBoth,
         Flags({duel::MaterialFlag::kFaceUp,
                duel::MaterialFlag::kConstructed})});
  } else if (source == Source(duel::MaterialKind::kConspiracy, 15)) {
    builder.SetPlacement(
        {duel::MaterialKind::kConspiracy, 15},
        {duel::Zone::kPlayerArea, 15, static_cast<std::int8_t>(actor),
         duel::kKnownToBoth,
         Flags({duel::MaterialFlag::kFaceUp,
                duel::MaterialFlag::kTriggered})});
  }
  return builder;
}

testing::DuelFixtureBuilder TurnBuilder(
    const std::shared_ptr<const open_spiel::Game>& game,
    open_spiel::Player actor) {
  testing::DuelFixtureBuilder builder(game);
  builder.SetCurrent({duel::NodeKind::kPlayerTurn, actor})
      .SetTracks(Tracks())
      .SetTerminal({duel::TerminalReason::kNone, open_spiel::kInvalidPlayer})
      .SetCoins(0, 100)
      .SetCoins(1, 100)
      .SetPlacement({duel::MaterialKind::kBuilding, 1}, Draft(1))
      .SetPlacement({duel::MaterialKind::kBuilding, 3}, Draft(3));
  return builder;
}

void PlaceDecree(testing::DuelFixtureBuilder& builder, int id, int chamber,
                 int slot, bool face_up) {
  builder.SetPlacement(
      {duel::MaterialKind::kDecree, static_cast<std::int16_t>(id)},
      {duel::Zone::kBoard,
       static_cast<std::int16_t>(chamber * 10 + slot), -1,
       face_up ? duel::kKnownToBoth : duel::kKnownToNone,
       face_up ? Flags({duel::MaterialFlag::kFaceUp})
               : duel::MaterialFlags{0}});
}

void PlaceConstructedBuilding(testing::DuelFixtureBuilder& builder, int id,
                              open_spiel::Player player) {
  builder.SetPlacement(
      {duel::MaterialKind::kBuilding, static_cast<std::int16_t>(id)},
      {duel::Zone::kPlayerArea, static_cast<std::int16_t>(id),
       static_cast<std::int8_t>(player), duel::kKnownToBoth,
       Flags({duel::MaterialFlag::kFaceUp,
              duel::MaterialFlag::kConstructed})});
}

void PlaceAndMoveInfluenceRevealEveryDecreeInChamber() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  {
    auto builder =
        ContinuationBuilder(game, duel::NodeKind::kPlaceInfluence, 0,
                            Source(duel::MaterialKind::kWonder, 14));
    builder.SetSenate(0, {0, 0, 0, 0, 0, 0}, 12)
        .SetSenate(1, {0, 0, 1, 0, 0, 0}, 11);
    PlaceDecree(builder, 1, 3, 1, false);
    PlaceDecree(builder, 2, 3, 2, false);
    auto state = builder.Build();
    state->ApplyAction(Action(generated::ActionKind::kPlaceInfluence, {3}));
    for (int id : {1, 2}) {
      Check(Placement(*state, duel::MaterialKind::kDecree, id).known_to ==
            duel::kKnownToBoth);
      Check(HasFlag(Placement(*state, duel::MaterialKind::kDecree, id),
                    duel::MaterialFlag::kFaceUp));
    }
  }
  {
    auto builder = ContinuationBuilder(
        game, duel::NodeKind::kMoveInfluence, 0,
        Source(duel::MaterialKind::kWonder, 14));
    builder.SetSenate(0, {0, 1, 0, 0, 0, 0}, 11);
    PlaceDecree(builder, 1, 1, 1, false);
    auto state = builder.Build();
    state->ApplyAction(Action(generated::ActionKind::kMoveInfluence, {2, 1}));
    Check(Placement(*state, duel::MaterialKind::kDecree, 1).known_to ==
          duel::kKnownToBoth);
    Check(HasFlag(Placement(*state, duel::MaterialKind::kDecree, 1),
                  duel::MaterialFlag::kFaceUp));
  }
  {
    auto builder =
        ContinuationBuilder(game, duel::NodeKind::kRemoveInfluence, 0,
                            duel::MilitaryTokenNodeSource(3));
    duel::GlobalTracks tracks = Tracks();
    tracks.conflict_position = 6;
    tracks.military_tokens[3] = duel::MilitaryTokenState::kApplied;
    builder.SetTracks(tracks)
        .SetPending(
            {{duel::NodeKind::kCheckImmediateTerminal, 0,
              Source(duel::MaterialKind::kDecree, 9)},
             {duel::NodeKind::kEndMilitaryBatch, 0,
              Source(duel::MaterialKind::kDecree, 9)},
             {duel::NodeKind::kMoveInfluence, 0,
              duel::MilitaryTokenNodeSource(3)}})
        .SetSenate(1, {2, 0, 0, 0, 0, 0}, 10);
    PlaceDecree(builder, 9, 6, 1, true);
    PlaceDecree(builder, 1, 1, 1, false);
    auto state = builder.Build();
    state->ApplyAction(Action(generated::ActionKind::kRemoveInfluence, {1}));
    Check(Placement(*state, duel::MaterialKind::kDecree, 1).known_to ==
          duel::kKnownToNone);
    Check(!HasFlag(Placement(*state, duel::MaterialKind::kDecree, 1),
                   duel::MaterialFlag::kFaceUp));
  }
}

void NormalPlaceCanSkipButForcedPlaceCannot() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  std::vector<open_spiel::Action> places;
  for (std::int16_t chamber = 1; chamber <= 6; ++chamber) {
    places.push_back(
        Action(generated::ActionKind::kPlaceInfluence, {chamber}));
  }
  std::sort(places.begin(), places.end());

  auto normal_builder =
      ContinuationBuilder(game, duel::NodeKind::kPlaceInfluence, 0,
                          Source(duel::MaterialKind::kWonder, 14));
  auto normal = normal_builder.Build();
  auto optional = places;
  optional.push_back(Action(generated::ActionKind::kSkipMoveInfluence));
  std::sort(optional.begin(), optional.end());
  Check(normal->LegalActions() == optional);

  auto forced_builder =
      ContinuationBuilder(game, duel::NodeKind::kPlaceInfluenceForced, 0,
                          duel::MilitaryTokenNodeSource(2));
  duel::GlobalTracks forced_tracks = Tracks();
  forced_tracks.conflict_position = 3;
  forced_tracks.military_tokens[2] = duel::MilitaryTokenState::kApplied;
  forced_builder
      .SetTracks(forced_tracks)
      .SetPending(
          {{duel::NodeKind::kCheckImmediateTerminal, 0,
            Source(duel::MaterialKind::kDecree, 9)},
           {duel::NodeKind::kEndMilitaryBatch, 0,
            Source(duel::MaterialKind::kDecree, 9)}});
  PlaceDecree(forced_builder, 9, 6, 1, true);
  auto forced = forced_builder.Build();
  Check(forced->LegalActions() == places);
  CheckLegalActionsExecutable(*forced);
}

void PoliticianRepeatsActionsWithinItsSection() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = TurnBuilder(game, 0);
  builder.SetPlacement({duel::MaterialKind::kBuilding, 79}, Draft(1))
      .SetPlacement({duel::MaterialKind::kBuilding, 1}, {})
      .SetSenate(0, {1, 0, 0, 0, 0, 0}, 11);
  for (int id : {21, 22, 42, 43}) {
    PlaceConstructedBuilding(builder, id, 0);
  }
  PlaceConstructedBuilding(builder, 80, 0);
  auto state = builder.Build();
  state->ApplyAction(Action(generated::ActionKind::kConstructBuilding, {79}));

  const duel::NodeFrame right{
      duel::NodeKind::kSenateActionsRight, 0,
      Source(duel::MaterialKind::kBuilding, 79)};
  const auto& started = testing::DuelFixtureBuilder::Data(*state);
  Check(started.current == right);
  Check(started.pending == std::vector<duel::NodeFrame>({right, right}));
  Json duplicated = Json::parse(state->Serialize());
  duplicated["data"]["pending"].push_back(
      duplicated["data"]["pending"].back());
  open_spiel::SetErrorHandler(ThrowSpielError);
  bool rejected = false;
  try {
    game->DeserializeState(duplicated.dump());
  } catch (const ExpectedSpielError&) {
    rejected = true;
  }
  open_spiel::SetErrorHandler(AbortSpielError);
  Check(rejected);
  Json foreign_source = Json::parse(state->Serialize());
  foreign_source["data"]["pending"].push_back(Json::array(
      {static_cast<int>(duel::NodeKind::kSenateActionsRight), 0,
       Source(duel::MaterialKind::kBuilding, 80)}));
  open_spiel::SetErrorHandler(ThrowSpielError);
  rejected = false;
  try {
    game->DeserializeState(foreign_source.dump());
  } catch (const ExpectedSpielError&) {
    rejected = true;
  }
  open_spiel::SetErrorHandler(AbortSpielError);
  Check(rejected);
  Check(state->LegalActions() ==
        Sorted({Action(generated::ActionKind::kPlaceInfluence, {5}),
                Action(generated::ActionKind::kPlaceInfluence, {6}),
                Action(generated::ActionKind::kMoveInfluence, {1, 2}),
                Action(generated::ActionKind::kSkipMoveInfluence)}));
  CheckLegalActionsExecutable(*state);

  auto skipped_base = state->Clone();
  auto& skipped = AsDuel(*skipped_base);
  skipped.ApplyAction(
      Action(generated::ActionKind::kSkipMoveInfluence));
  Check(testing::DuelFixtureBuilder::Data(skipped).current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});

  state->ApplyAction(Action(generated::ActionKind::kPlaceInfluence, {5}));
  Check(testing::DuelFixtureBuilder::Data(*state).current == right);
  state->ApplyAction(Action(generated::ActionKind::kMoveInfluence, {1, 2}));
  Check(testing::DuelFixtureBuilder::Data(*state).current == right);
  state->ApplyAction(Action(generated::ActionKind::kSkipMoveInfluence));

  const auto& resolved = testing::DuelFixtureBuilder::Data(*state);
  Check(resolved.senate_influence[0] ==
        std::array<std::uint8_t, 6>{0, 1, 0, 0, 1, 0});
  Check(resolved.senate_reserve[0] == 10);
  Check(resolved.current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
}

void DecreeTwelveFreezesThePoliticianActionCount() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = TurnBuilder(game, 0);
  builder.SetPlacement({duel::MaterialKind::kBuilding, 74}, Draft(1))
      .SetPlacement({duel::MaterialKind::kBuilding, 1}, {})
      .SetSenate(0, {1, 0, 0, 0, 0, 0}, 11);
  PlaceDecree(builder, 12, 1, 1, true);
  auto state = builder.Build();
  state->ApplyAction(
      Action(generated::ActionKind::kConstructBuilding, {74}));

  const duel::NodeFrame left{
      duel::NodeKind::kSenateActionsLeft, 0,
      Source(duel::MaterialKind::kBuilding, 74)};
  Check(testing::DuelFixtureBuilder::Data(*state).current == left);
  Check(testing::DuelFixtureBuilder::Data(*state).pending ==
        std::vector<duel::NodeFrame>({left}));
  CheckLegalActionsExecutable(*state);
  state->ApplyAction(
      Action(generated::ActionKind::kMoveInfluence, {1, 2}));
  Check(testing::DuelFixtureBuilder::Data(*state).current == left);
  Check(testing::DuelFixtureBuilder::Data(*state).pending.empty());
  state->ApplyAction(
      Action(generated::ActionKind::kSkipMoveInfluence));
  Check(testing::DuelFixtureBuilder::Data(*state).current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
}

void PoliticianCenterSectionUsesItsTwoChambers() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = TurnBuilder(game, 0);
  builder.SetPlacement({duel::MaterialKind::kBuilding, 76}, Draft(1))
      .SetPlacement({duel::MaterialKind::kBuilding, 1}, {});
  auto state = builder.Build();
  state->ApplyAction(
      Action(generated::ActionKind::kConstructBuilding, {76}));
  Check(testing::DuelFixtureBuilder::Data(*state).current ==
        duel::NodeFrame{duel::NodeKind::kSenateActionsCenter, 0,
                        Source(duel::MaterialKind::kBuilding, 76)});
  Check(state->LegalActions() ==
        Sorted({Action(generated::ActionKind::kPlaceInfluence, {3}),
                Action(generated::ActionKind::kPlaceInfluence, {4}),
                Action(generated::ActionKind::kSkipMoveInfluence)}));
  CheckLegalActionsExecutable(*state);
  state->ApplyAction(
      Action(generated::ActionKind::kSkipMoveInfluence));
  Check(testing::DuelFixtureBuilder::Data(*state).current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
}

void PreparedConspiracyCanTriggerAtTurnStart() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = TurnBuilder(game, 0);
  builder.SetPlacement(
      {duel::MaterialKind::kConspiracy, 6},
      {duel::Zone::kPlayerArea, 1, 1, duel::KnownToPlayer(1),
       Flags({duel::MaterialFlag::kPrepared})});
  auto state = builder.Build();
  state->ApplyAction(Action(generated::ActionKind::kDiscardBuilding, {1}));

  const auto& choosing = testing::DuelFixtureBuilder::Data(*state);
  Check(choosing.current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
  Check(choosing.pending.empty());
  Check(choosing.may_trigger_prepared_conspiracy);
  Check(state->LegalActions() ==
        Sorted({Action(generated::ActionKind::kTriggerConspiracy, {6}),
                Action(generated::ActionKind::kConstructBuilding, {3}),
                Action(generated::ActionKind::kDiscardBuilding, {3})}));
  CheckLegalActionsExecutable(*state);

  auto skipped = state->Clone();
  AsDuel(*skipped).ApplyAction(
      Action(generated::ActionKind::kDiscardBuilding, {3}));
  Check(!testing::DuelFixtureBuilder::Data(AsDuel(*skipped))
             .may_trigger_prepared_conspiracy);
  Check(!HasFlag(Placement(AsDuel(*skipped), duel::MaterialKind::kConspiracy, 6),
                 duel::MaterialFlag::kTriggered));

  state->ApplyAction(Action(generated::ActionKind::kTriggerConspiracy, {6}));
  const auto& resolved = testing::DuelFixtureBuilder::Data(*state);
  const auto& conspiracy =
      Placement(*state, duel::MaterialKind::kConspiracy, 6);
  Check(resolved.tracks.conflict_position == -2);
  Check(resolved.current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
  Check(!resolved.may_trigger_prepared_conspiracy);
  Check(state->LegalActions() ==
        Sorted({Action(generated::ActionKind::kConstructBuilding, {3}),
                Action(generated::ActionKind::kDiscardBuilding, {3})}));
  Check(conspiracy.known_to == duel::kKnownToBoth);
  Check(HasFlag(conspiracy, duel::MaterialFlag::kPrepared));
  Check(HasFlag(conspiracy, duel::MaterialFlag::kTriggered));
  Check(HasFlag(conspiracy, duel::MaterialFlag::kFaceUp));
}

void PrepareConspiracyUsesAnAvailableBuildingAndEndsTheTurn() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = TurnBuilder(game, 0);
  builder.SetCoins(0, 0)
      .SetPlacement({duel::MaterialKind::kBuilding, 9}, Draft(1))
      .SetPlacement({duel::MaterialKind::kBuilding, 1}, {})
      .SetPlacement(
          {duel::MaterialKind::kConspiracy, 1},
          {duel::Zone::kPlayerArea, 2, 0, duel::KnownToPlayer(0), 0})
      .SetPlacement(
          {duel::MaterialKind::kConspiracy, 2},
          {duel::Zone::kPlayerArea, 1, 1, duel::KnownToPlayer(1), 0})
      .SetPlacement(
          {duel::MaterialKind::kConspiracy, 3},
          {duel::Zone::kPlayerArea, 3, 0, duel::KnownToPlayer(0),
           Flags({duel::MaterialFlag::kPrepared})});
  auto state = builder.BuildWithChanceLedger();
  const auto prepare = Action(generated::ActionKind::kPrepareConspiracy,
                              {9, 1});
  const auto legal = state->LegalActions();
  Check(std::binary_search(legal.begin(), legal.end(), prepare));
  Check(!std::binary_search(
      legal.begin(), legal.end(),
      Action(generated::ActionKind::kConstructBuilding, {9})));
  for (open_spiel::Action rejected :
       {Action(generated::ActionKind::kPrepareConspiracy, {1, 1}),
        Action(generated::ActionKind::kPrepareConspiracy, {9, 2}),
        Action(generated::ActionKind::kPrepareConspiracy, {9, 3})}) {
    Check(!std::binary_search(legal.begin(), legal.end(), rejected));
    CheckRejectedAtomically(*state, rejected);
  }
  state->ApplyAction(prepare);

  const auto& foundation =
      Placement(*state, duel::MaterialKind::kBuilding, 9);
  const auto& conspiracy =
      Placement(*state, duel::MaterialKind::kConspiracy, 1);
  Check(foundation ==
        duel::MaterialPlacement{duel::Zone::kConspiracyFoundation, 2, 0,
                                duel::kKnownToBoth,
                                Flags({duel::MaterialFlag::kFaceUp})});
  Check(conspiracy.zone == duel::Zone::kPlayerArea);
  Check(conspiracy.known_to == duel::KnownToPlayer(0));
  Check(HasFlag(conspiracy, duel::MaterialFlag::kPrepared));
  Check(!HasFlag(conspiracy, duel::MaterialFlag::kTriggered));
  Check(testing::DuelFixtureBuilder::Data(*state).players[0].coins == 0);
  Check(testing::DuelFixtureBuilder::Data(*state).tracks.conflict_position ==
        0);
  Check(testing::DuelFixtureBuilder::Data(*state).current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
  const auto& histories =
      testing::DuelFixtureBuilder::Data(*state).visible_history;
  Check(histories[0].back() ==
        duel::VisibleEvent{duel::VisibleEventKind::kObservedAction, 0,
                           prepare, duel::kNoMaterialIndex});
  Check(histories[1].back() ==
        duel::VisibleEvent{duel::VisibleEventKind::kPrivateActionOccurred, 0,
                           open_spiel::kInvalidAction,
                           duel::kNoMaterialIndex,
                           duel::Zone::kConspiracyFoundation, 2});
}

void PreparedConspiracyIdentityStaysPrivate() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  const auto build = [&](int conspiracy_id) {
    auto builder = TurnBuilder(game, 0);
    builder.SetCoins(0, 0)
        .SetPlacement({duel::MaterialKind::kBuilding, 9}, Draft(1))
        .SetPlacement({duel::MaterialKind::kBuilding, 1}, {})
        .SetPlacement(
            {duel::MaterialKind::kConspiracy,
             static_cast<std::int16_t>(conspiracy_id)},
            {duel::Zone::kPlayerArea, 2, 0, duel::KnownToPlayer(0), 0});
    auto state = builder.Build();
    state->ApplyAction(Action(generated::ActionKind::kPrepareConspiracy,
                              {9, static_cast<std::int16_t>(conspiracy_id)}));
    return state;
  };
  auto first = build(1);
  auto second = build(2);
  Check(first->ObservationString(1) == second->ObservationString(1));
  Check(first->ObservationTensor(1) == second->ObservationTensor(1));
  Check(first->InformationStateString(1) ==
        second->InformationStateString(1));
  Check(first->InformationStateTensor(1) ==
        second->InformationStateTensor(1));
  Check(first->ObservationString(0) != second->ObservationString(0));
  Check(first->ObservationTensor(0) != second->ObservationTensor(0));
  Check(first->InformationStateString(0) != second->InformationStateString(0));
  Check(first->InformationStateTensor(0) !=
        second->InformationStateTensor(0));
}

void ConspiratorCanPlaceOrConspire() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  const auto build = [&](std::array<std::int16_t, 3> deck) {
    auto builder = TurnBuilder(game, 0);
    builder.SetPlacement({duel::MaterialKind::kBuilding, 81}, Draft(1))
        .SetPlacement({duel::MaterialKind::kBuilding, 1}, {});
    for (std::size_t index = 0; index < deck.size(); ++index) {
      builder.SetPlacement(
          {duel::MaterialKind::kConspiracy, deck[index]},
          {duel::Zone::kDeck,
           static_cast<std::int16_t>(deck.size() - index), -1,
           duel::kKnownToNone, 0});
    }
    auto state = builder.BuildWithChanceLedger();
    state->ApplyAction(
        Action(generated::ActionKind::kConstructBuilding, {81}));
    return state;
  };
  auto state = build({1, 2, 3});
  Check(testing::DuelFixtureBuilder::Data(*state).current ==
        duel::NodeFrame{duel::NodeKind::kChooseConspiratorAction, 0,
                        Source(duel::MaterialKind::kBuilding, 81)});
  Check(state->LegalActions() ==
        Sorted({Action(
                    generated::ActionKind::kChooseConspiratorPlaceInfluence),
                Action(generated::ActionKind::kConspire)}));
  CheckLegalActionsExecutable(*state);

  auto placed = state->Clone();
  AsDuel(*placed).ApplyAction(Action(
      generated::ActionKind::kChooseConspiratorPlaceInfluence));
  Check(testing::DuelFixtureBuilder::Data(AsDuel(*placed)).current ==
        duel::NodeFrame{duel::NodeKind::kPlaceInfluence, 0,
                        Source(duel::MaterialKind::kBuilding, 81)});
  AsDuel(*placed).ApplyAction(
      Action(generated::ActionKind::kSkipMoveInfluence));
  Check(testing::DuelFixtureBuilder::Data(AsDuel(*placed)).current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});

  auto alternate = build({2, 3, 1});
  alternate->ApplyAction(Action(generated::ActionKind::kConspire));
  state->ApplyAction(Action(generated::ActionKind::kConspire));
  Check(testing::DuelFixtureBuilder::Data(*state).current ==
        duel::NodeFrame{duel::NodeKind::kChooseConspiracy, 0,
                        Source(duel::MaterialKind::kBuilding, 81)});
  Check(state->LegalActions() ==
        Sorted({Action(generated::ActionKind::kChooseConspiracy, {1}),
                Action(generated::ActionKind::kChooseConspiracy, {2})}));
  Check(Placement(*state, duel::MaterialKind::kConspiracy, 3).zone ==
        duel::Zone::kDeck);
  CheckRejectedAtomically(
      *state, Action(generated::ActionKind::kChooseConspiracy, {3}));
  Check(state->ObservationString(0) != alternate->ObservationString(0));
  Check(state->ObservationTensor(0) != alternate->ObservationTensor(0));
  Check(state->InformationStateString(0) !=
        alternate->InformationStateString(0));
  Check(state->InformationStateTensor(0) !=
        alternate->InformationStateTensor(0));
  Check(state->ObservationString(1) == alternate->ObservationString(1));
  Check(state->ObservationTensor(1) == alternate->ObservationTensor(1));
  Check(state->InformationStateString(1) ==
        alternate->InformationStateString(1));
  Check(state->InformationStateTensor(1) ==
        alternate->InformationStateTensor(1));
  for (int id : {1, 2}) {
    const duel::MaterialIndex material =
        Material(duel::MaterialKind::kConspiracy, id);
    const auto count = [&](open_spiel::Player viewer) {
      const auto& events =
          testing::DuelFixtureBuilder::Data(*state).visible_history[viewer];
      return std::count_if(events.begin(), events.end(), [&](const auto& event) {
        return event.kind == duel::VisibleEventKind::kMaterialDiscovered &&
               event.material == material;
      });
    };
    Check(count(0) == 1);
    Check(count(1) == 0);
  }
  const auto choose =
      Action(generated::ActionKind::kChooseConspiracy, {1});
  state->ApplyAction(choose);
  Check(testing::DuelFixtureBuilder::Data(*state).current ==
        duel::NodeFrame{duel::NodeKind::kChooseConspireRemnantPosition, 0,
                        Source(duel::MaterialKind::kBuilding, 81)});
  const auto& selected_history =
      testing::DuelFixtureBuilder::Data(*state).visible_history;
  Check(selected_history[0].back() ==
        duel::VisibleEvent{duel::VisibleEventKind::kObservedAction, 0, choose,
                           duel::kNoMaterialIndex});
  Check(selected_history[1].back() ==
        duel::VisibleEvent{duel::VisibleEventKind::kPrivateActionOccurred, 0,
                           open_spiel::kInvalidAction,
                           duel::kNoMaterialIndex});
  CheckRejectedAtomically(
      *state, Action(generated::ActionKind::kChooseConspiracy, {1}));
  auto top_base = state->Clone();
  auto& top = AsDuel(*top_base);
  state->ApplyAction(Action(
      generated::ActionKind::kChooseConspireRemnantPosition, {0}));
  top.ApplyAction(Action(
      generated::ActionKind::kChooseConspireRemnantPosition, {1}));
  Check(testing::DuelFixtureBuilder::Data(*state).current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
  Check(testing::DuelFixtureBuilder::Data(top).current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
  const auto& kept =
      Placement(*state, duel::MaterialKind::kConspiracy, 1);
  Check(kept.zone == duel::Zone::kPlayerArea);
  Check(kept.owner == 0);
  Check(kept.known_to == duel::KnownToPlayer(0));
  Check(Placement(*state, duel::MaterialKind::kConspiracy, 2).position == 1);
  Check(Placement(top, duel::MaterialKind::kConspiracy, 2).position == 2);

  auto single_builder = TurnBuilder(game, 0);
  single_builder
      .SetPlacement({duel::MaterialKind::kBuilding, 81}, Draft(1))
      .SetPlacement({duel::MaterialKind::kBuilding, 1}, {})
      .SetPlacement(
          {duel::MaterialKind::kConspiracy, 4},
          {duel::Zone::kDeck, 1, -1, duel::kKnownToNone, 0});
  auto single = single_builder.BuildWithChanceLedger();
  single->ApplyAction(
      Action(generated::ActionKind::kConstructBuilding, {81}));
  single->ApplyAction(Action(generated::ActionKind::kConspire));
  Check(single->LegalActions() ==
        std::vector<open_spiel::Action>{
            Action(generated::ActionKind::kChooseConspiracy, {4})});
  single->ApplyAction(
      Action(generated::ActionKind::kChooseConspiracy, {4}));
  Check(testing::DuelFixtureBuilder::Data(*single).current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});

  auto empty_builder = TurnBuilder(game, 0);
  empty_builder.SetPlacement({duel::MaterialKind::kBuilding, 81}, Draft(1))
      .SetPlacement({duel::MaterialKind::kBuilding, 1}, {});
  auto empty = empty_builder.BuildWithChanceLedger();
  empty->ApplyAction(
      Action(generated::ActionKind::kConstructBuilding, {81}));
  Check(empty->LegalActions() ==
        std::vector<open_spiel::Action>{Action(
            generated::ActionKind::kChooseConspiratorPlaceInfluence)});
  CheckRejectedAtomically(*empty,
                          Action(generated::ActionKind::kConspire));
  empty->ApplyAction(Action(
      generated::ActionKind::kChooseConspiratorPlaceInfluence));
  empty->ApplyAction(Action(generated::ActionKind::kSkipMoveInfluence));
  Check(testing::DuelFixtureBuilder::Data(*empty).current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
}

void ConspiratorWithoutReserveResumesThePendingTurn() {
  using A = generated::ActionKind;
  using M = duel::MaterialKind;
  const auto game = open_spiel::LoadGame("seven_wonders_duel");
  for (int actor : {0, 1}) {
    for (bool extra_turn : {false, true}) {
      auto builder = TurnBuilder(game, actor);
      builder.SetPlacement({M::kBuilding, 81}, Draft(1))
          .SetPlacement({M::kBuilding, 1}, {})
          .SetPlacement({M::kConspiracy, 4},
                        {duel::Zone::kDeck, 1, -1, duel::kKnownToNone, 0})
          .SetSenate(actor, {3, 3, 3, 3, 0, 0}, 0);
      if (extra_turn) PlaceDecree(builder, 16, 1, 1, true);
      auto state = builder.BuildWithChanceLedger();
      state->ApplyAction(Action(A::kConstructBuilding, {81}));
      const auto choose = Action(A::kChooseConspiratorPlaceInfluence);
      Check(state->LegalActions() == Sorted({choose, Action(A::kConspire)}));
      CheckRejectedAtomically(*state, Action(A::kPlaceInfluence, {1}));
      const auto before = testing::DuelFixtureBuilder::Data(*state);
      Check(before.pending_turn == duel::PendingTurn{actor, extra_turn});
      state->ApplyAction(choose);

      const auto& after = testing::DuelFixtureBuilder::Data(*state);
      const int next = extra_turn ? actor : 1 - actor;
      Check(after.current == duel::NodeFrame{duel::NodeKind::kPlayerTurn, next});
      Check(!after.pending_turn && after.pending.empty());
      Check(after.senate_influence == before.senate_influence);
      Check(after.senate_reserve == before.senate_reserve);
      for (int viewer : {0, 1}) {
        const auto& events = after.visible_history[viewer];
        Check(events.size() == before.visible_history[viewer].size() + 1);
        Check(events.back().actor == actor && events.back().action == choose);
        const auto view = Json::parse(state->ObservationString(viewer));
        Check(view.at("current").at(1) == next);
        Check(view.at("pending_turn").is_null());
      }
      CheckRejectedAtomically(*state, Action(A::kSkipMoveInfluence));
      CheckRejectedAtomically(*state, Action(A::kPlaceInfluence, {1}));
      CheckLegalActionsExecutable(*state);
    }
  }
}

void ConspiracyRemnantKnowledgeSurvivesTheDraw() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = TurnBuilder(game, 0);
  builder.SetCurrent({duel::NodeKind::kChooseConspiratorAction, 0,
                      Source(duel::MaterialKind::kBuilding, 81)})
      .SetPendingTurn({0, false})
      .SetPlacement(
          {duel::MaterialKind::kBuilding, 81},
          {duel::Zone::kPlayerArea, 81, 0, duel::kKnownToBoth,
           Flags({duel::MaterialFlag::kFaceUp,
                  duel::MaterialFlag::kConstructed})})
      .SetPlacement({duel::MaterialKind::kConspiracy, 13},
                    {duel::Zone::kDeck, 2, -1,
                     duel::KnownToPlayer(1), 0})
      .SetPlacement({duel::MaterialKind::kConspiracy, 3},
                    {duel::Zone::kDeck, 1, -1,
                     duel::kKnownToNone, 0});
  auto state = builder.Build();

  state->ApplyAction(Action(generated::ActionKind::kConspire));

  Check(Placement(*state, duel::MaterialKind::kConspiracy, 13).known_to ==
        duel::kKnownToBoth);
  Check(Placement(*state, duel::MaterialKind::kConspiracy, 3).known_to ==
        duel::KnownToPlayer(0));
}

void DeterministicConspiracyDrawPreservesPriorKnowledge() {
  using M = duel::MaterialKind;
  using A = generated::ActionKind;
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  for (bool take_both : {false, true}) {
    auto builder = TurnBuilder(game, 0);
    builder.SetPlacement({M::kBuilding, 81}, Draft(5))
        .SetPlacement({M::kConspiracy, 6},
                      {duel::Zone::kDeck, 1, -1, duel::KnownToPlayer(1), 0});
    if (take_both) {
      // Organized Crime transfers both cards in order, with no private pick.
      builder.SetPlacement({M::kProgress, 12},
                           {duel::Zone::kPlayerArea, 12, 0, duel::kKnownToBoth,
                            Flags({duel::MaterialFlag::kFaceUp})})
          .SetPlacement({M::kConspiracy, 3},
                        {duel::Zone::kDeck, 2, -1, duel::kKnownToNone, 0});
    }
    auto state = builder.BuildWithChanceLedger();
    state->ApplyAction(Action(A::kConstructBuilding, {81}));
    state->ApplyAction(Action(A::kConspire));
    if (!take_both) state->ApplyAction(Action(A::kChooseConspiracy, {6}));
    const auto& known = Placement(*state, M::kConspiracy, 6);
    Check(known.zone == duel::Zone::kPlayerArea && known.owner == 0);
    Check(known.position == (take_both ? 2 : 1));
    Check(known.known_to == duel::kKnownToBoth);
    if (take_both) {
      Check(Placement(*state, M::kConspiracy, 3).known_to ==
            duel::KnownToPlayer(0));
    }
  }
}

void PrivateConspiracyChoiceBreaksTrackingUntilRevealed() {
  using A = generated::ActionKind;
  using M = duel::MaterialKind;
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  // Condition on the same opening, A's past look and the same return end.
  // B has exactly two legal choices. Compare both, including the boundary
  // before B decides where to put the remnant.
  for (int viewer : {0, 1}) {
    const int actor = 1 - viewer;
    auto builder = TurnBuilder(game, viewer);
    builder.SetPlacement({M::kBuilding, 81}, Draft(5))
        .SetPlacement({M::kBuilding, 82}, Draft(7))
        .SetPlacement({M::kBuilding, 5}, Draft(9))
        .SetPlacement({M::kBuilding, 9}, Draft(11));
    std::int16_t pos = 4;
    for (std::int16_t id : {1, 6, 13, 9}) {
      builder.SetPlacement({M::kConspiracy, id},
                           {duel::Zone::kDeck, pos--, -1, duel::kKnownToNone, 0});
    }
    auto start = builder.BuildWithChanceLedger();
    start->ApplyAction(Action(A::kConstructBuilding, {81}));
    start->ApplyAction(Action(A::kConspire));
    start->ApplyAction(Action(A::kChooseConspiracy, {1}));
    start->ApplyAction(Action(A::kChooseConspireRemnantPosition, {1}));
    Check(Placement(*start, M::kConspiracy, 6).known_to ==
          duel::KnownToPlayer(viewer));
    start->ApplyAction(Action(A::kConstructBuilding, {82}));
    start->ApplyAction(Action(A::kConspire));
    Check(start->CurrentPlayer() == actor);
    Check(start->LegalActions() == Sorted({Action(A::kChooseConspiracy, {6}),
                                           Action(A::kChooseConspiracy, {13})}));
    Check(Placement(*start, M::kConspiracy, 6).known_to == duel::kKnownToBoth);
    CheckRejectedAtomically(*start, Action(A::kChooseConspiracy, {9}));
    for (std::int16_t top : {0, 1}) {
      auto left_base = start->Clone();
      auto right_base = start->Clone();
      auto& left = AsDuel(*left_base);
      auto& right = AsDuel(*right_base);
      auto indistinguishable = [&] {
        Check(left.ObservationTensor(viewer) == right.ObservationTensor(viewer));
        Check(left.ObservationString(viewer) == right.ObservationString(viewer));
        Check(left.InformationStateTensor(viewer) ==
              right.InformationStateTensor(viewer));
        Check(left.InformationStateString(viewer) ==
              right.InformationStateString(viewer));
        Check(left.InformationStateHashTensor(viewer) ==
              right.InformationStateHashTensor(viewer));
        Check(left.ObservationTensor(actor) != right.ObservationTensor(actor));
        Check(left.InformationStateString(actor) !=
              right.InformationStateString(actor));
        if (left.CurrentPlayer() == viewer) {
          Check(left.LegalActions() == right.LegalActions());
        }
        for (int id : {6, 13}) {
          Check(Placement(left, M::kConspiracy, id).known_to ==
                duel::KnownToPlayer(actor));
          Check(Placement(right, M::kConspiracy, id).known_to ==
                duel::KnownToPlayer(actor));
        }
      };
      left.ApplyAction(Action(A::kChooseConspiracy, {6}));
      right.ApplyAction(Action(A::kChooseConspiracy, {13}));
      indistinguishable();
      for (auto* branch : {&left, &right}) {
        branch->ApplyAction(Action(A::kChooseConspireRemnantPosition, {top}));
        const auto& history =
            testing::DuelFixtureBuilder::Data(*branch).visible_history[viewer];
        Check(std::any_of(history.begin(), history.end(), [](const auto& e) {
          return e.kind == duel::VisibleEventKind::kMaterialDiscovered &&
                 e.material == Material(M::kConspiracy, 6);
        }));
        Check(history.back().action ==
              Action(A::kChooseConspireRemnantPosition, {top}));
      }
      indistinguishable();
      Check(Placement(left, M::kConspiracy, 13).position == (top ? 2 : 1));
      Check(Placement(right, M::kConspiracy, 6).position == (top ? 2 : 1));
      left.ApplyAction(Action(A::kDiscardBuilding, {1}));
      right.ApplyAction(Action(A::kDiscardBuilding, {1}));
      left.ApplyAction(Action(A::kPrepareConspiracy, {3, 6}));
      right.ApplyAction(Action(A::kPrepareConspiracy, {3, 13}));
      indistinguishable();
      left.ApplyAction(Action(A::kDiscardBuilding, {5}));
      right.ApplyAction(Action(A::kDiscardBuilding, {5}));
      left.ApplyAction(Action(A::kTriggerConspiracy, {6}));
      right.ApplyAction(Action(A::kTriggerConspiracy, {13}));
      Check(Placement(left, M::kConspiracy, 6).known_to == duel::kKnownToBoth);
      Check(Placement(right, M::kConspiracy, 13).known_to == duel::kKnownToBoth);
      Check(left.ObservationTensor(viewer) != right.ObservationTensor(viewer));
    }
  }
}

void DecreeSixteenLocksTheConspiratorExtraTurn() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = TurnBuilder(game, 0);
  builder.SetPlacement({duel::MaterialKind::kBuilding, 81}, Draft(1))
      .SetPlacement({duel::MaterialKind::kBuilding, 1}, {})
      .SetSenate(0, {1, 0, 0, 0, 0, 0}, 11);
  PlaceDecree(builder, 16, 1, 1, true);
  auto state = builder.Build();
  state->ApplyAction(
      Action(generated::ActionKind::kConstructBuilding, {81}));
  Check(testing::DuelFixtureBuilder::Data(*state).pending_turn ==
        duel::PendingTurn{0, true});
  state->ApplyAction(Action(
      generated::ActionKind::kChooseConspiratorPlaceInfluence));
  state->ApplyAction(
      Action(generated::ActionKind::kSkipMoveInfluence));
  Check(testing::DuelFixtureBuilder::Data(*state).current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 0});

  auto conspire_builder = TurnBuilder(game, 0);
  conspire_builder
      .SetPlacement({duel::MaterialKind::kBuilding, 81}, Draft(1))
      .SetPlacement({duel::MaterialKind::kBuilding, 1}, {})
      .SetPlacement(
          {duel::MaterialKind::kConspiracy, 4},
          {duel::Zone::kDeck, 1, -1, duel::kKnownToNone, 0})
      .SetSenate(0, {1, 0, 0, 0, 0, 0}, 11);
  PlaceDecree(conspire_builder, 16, 1, 1, true);
  auto conspire = conspire_builder.BuildWithChanceLedger();
  conspire->ApplyAction(
      Action(generated::ActionKind::kConstructBuilding, {81}));
  conspire->ApplyAction(Action(generated::ActionKind::kConspire));
  conspire->ApplyAction(
      Action(generated::ActionKind::kChooseConspiracy, {4}));
  Check(testing::DuelFixtureBuilder::Data(*conspire).current ==
        duel::NodeFrame{duel::NodeKind::kPlayerTurn, 0});

  auto age_end_builder = TurnBuilder(game, 0);
  age_end_builder
      .SetPlacement({duel::MaterialKind::kBuilding, 81}, Draft(1))
      .SetPlacement({duel::MaterialKind::kBuilding, 1}, {})
      .SetPlacement({duel::MaterialKind::kBuilding, 3}, {})
      .SetPlacement(
          {duel::MaterialKind::kConspiracy, 4},
          {duel::Zone::kDeck, 1, -1, duel::kKnownToNone, 0})
      .SetSenate(0, {1, 0, 0, 0, 0, 0}, 11);
  PlaceDecree(age_end_builder, 16, 1, 1, true);
  auto age_end = age_end_builder.BuildWithChanceLedger();
  age_end->ApplyAction(
      Action(generated::ActionKind::kConstructBuilding, {81}));
  age_end->ApplyAction(Action(generated::ActionKind::kConspire));
  age_end->ApplyAction(
      Action(generated::ActionKind::kChooseConspiracy, {4}));
  const auto& age_end_data = testing::DuelFixtureBuilder::Data(*age_end);
  Check(age_end_data.tracks.age == 2);
  Check(!age_end_data.pending_turn.has_value());
  Check(age_end_data.current.kind == duel::NodeKind::kSelectStartPlayer);
}

void DecreeNineMovesOnGainLossAndSteal() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  {
    auto builder =
        ContinuationBuilder(game, duel::NodeKind::kPlaceInfluence, 0,
                            Source(duel::MaterialKind::kWonder, 14));
    builder.SetCoins(1, 1).SetPlacement(
        {duel::MaterialKind::kProgress, 14},
        {duel::Zone::kPlayerArea, 14, 0, duel::kKnownToBoth,
         Flags({duel::MaterialFlag::kFaceUp})});
    PlaceDecree(builder, 9, 1, 1, true);
    auto state = builder.Build();
    state->ApplyAction(Action(generated::ActionKind::kPlaceInfluence, {1}));
    Check(testing::DuelFixtureBuilder::Data(*state).tracks.conflict_position ==
          1);
    Check(testing::DuelFixtureBuilder::Data(*state).players[1].coins == 0);
  }
  {
    auto builder =
        ContinuationBuilder(game, duel::NodeKind::kPlaceInfluence, 1,
                            Source(duel::MaterialKind::kWonder, 14));
    builder.SetSenate(0, {1, 0, 0, 0, 0, 0}, 11);
    PlaceDecree(builder, 9, 1, 1, true);
    auto state = builder.Build();
    state->ApplyAction(Action(generated::ActionKind::kPlaceInfluence, {1}));
    Check(testing::DuelFixtureBuilder::Data(*state).tracks.conflict_position ==
          -1);
  }
  {
    auto builder = ContinuationBuilder(
        game, duel::NodeKind::kMoveDecree, 0,
        Source(duel::MaterialKind::kConspiracy, 15));
    builder.SetPending(
        {{duel::NodeKind::kMoveInfluence, 0,
          Source(duel::MaterialKind::kConspiracy, 15)}})
        .SetSenate(0, {1, 0, 0, 0, 0, 0}, 11)
        .SetSenate(1, {0, 1, 0, 0, 0, 0}, 11);
    PlaceDecree(builder, 9, 1, 1, true);
    PlaceDecree(builder, 1, 2, 1, true);
    auto state = builder.Build();
    state->ApplyAction(Action(generated::ActionKind::kMoveDecree, {1, 2}));
    const auto& stolen = testing::DuelFixtureBuilder::Data(*state);
    Check(stolen.tracks.conflict_position == -2);
    Check(Placement(*state, duel::MaterialKind::kDecree, 9).position == 22);
    Check(stolen.current ==
          duel::NodeFrame{duel::NodeKind::kMoveInfluence, 0,
                          Source(duel::MaterialKind::kConspiracy, 15)});
  }
}

void DecreeNineUsesTheUnifiedInfluenceMutationPath() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  {
    auto builder =
        ContinuationBuilder(game, duel::NodeKind::kMoveInfluence, 0,
                            Source(duel::MaterialKind::kWonder, 14));
    builder.SetSenate(0, {1, 0, 0, 0, 0, 0}, 11);
    PlaceDecree(builder, 9, 1, 1, true);
    auto state = builder.Build();
    state->ApplyAction(
        Action(generated::ActionKind::kMoveInfluence, {1, 2}));
    Check(testing::DuelFixtureBuilder::Data(*state).tracks.conflict_position ==
          -1);
  }
  {
    auto builder =
        ContinuationBuilder(game, duel::NodeKind::kRemoveInfluence, 1,
                            duel::MilitaryTokenNodeSource(0));
    duel::GlobalTracks tracks = Tracks();
    tracks.conflict_position = -6;
    tracks.military_tokens[0] = duel::MilitaryTokenState::kApplied;
    builder.SetTracks(tracks)
        .SetPending(
            {{duel::NodeKind::kCheckImmediateTerminal, 1,
              Source(duel::MaterialKind::kDecree, 9)},
             {duel::NodeKind::kEndMilitaryBatch, 1,
              Source(duel::MaterialKind::kDecree, 9)},
             {duel::NodeKind::kMoveInfluence, 1,
              duel::MilitaryTokenNodeSource(0)}})
        .SetSenate(0, {1, 0, 0, 0, 0, 0}, 11);
    PlaceDecree(builder, 9, 1, 1, true);
    auto state = builder.Build();
    state->ApplyAction(
        Action(generated::ActionKind::kRemoveInfluence, {1}));
    Check(testing::DuelFixtureBuilder::Data(*state).tracks.conflict_position ==
          -7);
  }
}

void DecreeNineActivatesOnRevealAndIgnoresUnchangedControl() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  {
    auto builder =
        ContinuationBuilder(game, duel::NodeKind::kPlaceInfluence, 0,
                            Source(duel::MaterialKind::kWonder, 14));
    builder.SetSenate(0, {1, 0, 0, 0, 0, 0}, 11);
    PlaceDecree(builder, 9, 1, 1, false);
    auto state = builder.Build();
    state->ApplyAction(
        Action(generated::ActionKind::kPlaceInfluence, {1}));
    const auto& data = testing::DuelFixtureBuilder::Data(*state);
    Check(data.tracks.conflict_position == 1);
    Check(Placement(*state, duel::MaterialKind::kDecree, 9).known_to ==
          duel::kKnownToBoth);
    Check(HasFlag(Placement(*state, duel::MaterialKind::kDecree, 9),
                  duel::MaterialFlag::kFaceUp));
  }
  {
    auto builder =
        ContinuationBuilder(game, duel::NodeKind::kPlaceInfluence, 0,
                            Source(duel::MaterialKind::kWonder, 14));
    builder.SetSenate(1, {1, 0, 0, 0, 0, 0}, 11);
    PlaceDecree(builder, 9, 1, 1, false);
    auto state = builder.Build();
    state->ApplyAction(
        Action(generated::ActionKind::kPlaceInfluence, {1}));
    const auto& data = testing::DuelFixtureBuilder::Data(*state);
    Check(data.tracks.conflict_position == 0);
    Check(Placement(*state, duel::MaterialKind::kDecree, 9).known_to ==
          duel::kKnownToBoth);
    Check(HasFlag(Placement(*state, duel::MaterialKind::kDecree, 9),
                  duel::MaterialFlag::kFaceUp));
  }
  {
    auto builder = ContinuationBuilder(
        game, duel::NodeKind::kMoveDecree, 0,
        Source(duel::MaterialKind::kConspiracy, 15));
    builder.SetPending(
        {{duel::NodeKind::kMoveInfluence, 0,
          Source(duel::MaterialKind::kConspiracy, 15)}})
        .SetSenate(0, {1, 1, 0, 0, 0, 0}, 10);
    PlaceDecree(builder, 9, 1, 1, true);
    PlaceDecree(builder, 1, 2, 1, true);
    auto state = builder.Build();
    state->ApplyAction(
        Action(generated::ActionKind::kMoveDecree, {1, 2}));
    const auto& data = testing::DuelFixtureBuilder::Data(*state);
    Check(data.tracks.conflict_position == 0);
    Check(data.current ==
          duel::NodeFrame{duel::NodeKind::kMoveInfluence, 0,
                          Source(duel::MaterialKind::kConspiracy, 15)});
    Check(Placement(*state, duel::MaterialKind::kDecree, 9).position == 22);
  }
}

void MinervaStopsTheWholeTwoSpaceDecreeMovement() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  for (const auto& [minerva, expected] :
       std::array<std::array<int, 2>, 2>{{{{-1, 0}}, {{-2, -1}}}}) {
    auto builder = ContinuationBuilder(
        game, duel::NodeKind::kMoveDecree, 0,
        Source(duel::MaterialKind::kConspiracy, 15));
    duel::GlobalTracks tracks = Tracks();
    tracks.minerva_position = minerva;
    builder.SetTracks(tracks)
        .SetPending(
            {{duel::NodeKind::kMoveInfluence, 0,
              Source(duel::MaterialKind::kConspiracy, 15)}})
        .SetSenate(0, {1, 0, 0, 0, 0, 0}, 11)
        .SetSenate(1, {0, 1, 0, 0, 0, 0}, 11);
    PlaceDecree(builder, 9, 1, 1, true);
    PlaceDecree(builder, 1, 2, 1, true);
    auto state = builder.Build();
    state->ApplyAction(
        Action(generated::ActionKind::kMoveDecree, {1, 2}));
    const auto& data = testing::DuelFixtureBuilder::Data(*state);
    Check(data.tracks.conflict_position == expected);
    Check(!data.tracks.minerva_position.has_value());
    Check(data.current ==
          duel::NodeFrame{duel::NodeKind::kMoveInfluence, 0,
                          Source(duel::MaterialKind::kConspiracy, 15)});
  }
}

void DecreeNineResolvesMilitaryTokensAndImmediateVictoryInOrder() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  {
    auto builder =
        ContinuationBuilder(game, duel::NodeKind::kPlaceInfluence, 1,
                            Source(duel::MaterialKind::kWonder, 14));
    duel::GlobalTracks tracks = Tracks();
    tracks.conflict_position = -5;
    builder.SetTracks(tracks)
        .SetSenate(0, {0, 1, 0, 0, 0, 0}, 11);
    PlaceDecree(builder, 9, 1, 1, true);
    auto state = builder.Build();
    state->ApplyAction(
        Action(generated::ActionKind::kPlaceInfluence, {1}));
    const auto& removing = testing::DuelFixtureBuilder::Data(*state);
    Check(removing.tracks.conflict_position == -6);
    Check(removing.tracks.military_tokens[0] ==
          duel::MilitaryTokenState::kApplied);
    Check(removing.current ==
          duel::NodeFrame{duel::NodeKind::kRemoveInfluence, 1,
                          duel::MilitaryTokenNodeSource(0)});
    Check(removing.pending ==
          std::vector<duel::NodeFrame>(
              {{duel::NodeKind::kCheckImmediateTerminal, 1,
                Source(duel::MaterialKind::kDecree, 9)},
               {duel::NodeKind::kEndMilitaryBatch, 1,
                Source(duel::MaterialKind::kDecree, 9)},
               {duel::NodeKind::kMoveInfluence, 1,
                duel::MilitaryTokenNodeSource(0)}}));
    state->ApplyAction(
        Action(generated::ActionKind::kRemoveInfluence, {2}));
    Check(testing::DuelFixtureBuilder::Data(*state).current ==
          duel::NodeFrame{duel::NodeKind::kMoveInfluence, 1,
                          duel::MilitaryTokenNodeSource(0)});
    state->ApplyAction(
        Action(generated::ActionKind::kSkipMoveInfluence));
    Check(testing::DuelFixtureBuilder::Data(*state).current ==
          duel::NodeFrame{duel::NodeKind::kPlayerTurn, 0});
  }
  {
    auto builder =
        ContinuationBuilder(game, duel::NodeKind::kPlaceInfluence, 1,
                            Source(duel::MaterialKind::kWonder, 14));
    duel::GlobalTracks tracks = Tracks();
    tracks.conflict_position = -2;
    builder.SetTracks(tracks);
    PlaceDecree(builder, 9, 1, 1, true);
    auto state = builder.Build();
    state->ApplyAction(
        Action(generated::ActionKind::kPlaceInfluence, {1}));
    const auto& paused = testing::DuelFixtureBuilder::Data(*state);
    Check(paused.tracks.conflict_position == -3);
    Check(paused.tracks.military_tokens[1] ==
          duel::MilitaryTokenState::kApplied);
    Check(paused.current ==
          duel::NodeFrame{duel::NodeKind::kPlaceInfluenceForced, 1,
                          duel::MilitaryTokenNodeSource(1)});
    Check(paused.pending ==
          std::vector<duel::NodeFrame>(
              {{duel::NodeKind::kCheckImmediateTerminal, 1,
                Source(duel::MaterialKind::kDecree, 9)},
               {duel::NodeKind::kEndMilitaryBatch, 1,
                Source(duel::MaterialKind::kDecree, 9)}}));
    const auto forced_actions = state->LegalActions();
    Check(std::find(forced_actions.begin(), forced_actions.end(),
                    Action(generated::ActionKind::kSkipMoveInfluence)) ==
          forced_actions.end());
    state->ApplyAction(
        Action(generated::ActionKind::kPlaceInfluence, {2}));
    Check(testing::DuelFixtureBuilder::Data(*state).current ==
          duel::NodeFrame{duel::NodeKind::kPlayerTurn, 0});
  }
  {
    auto builder =
        ContinuationBuilder(game, duel::NodeKind::kPlaceInfluence, 0,
                            Source(duel::MaterialKind::kWonder, 14));
    duel::GlobalTracks tracks = Tracks();
    tracks.conflict_position = 5;
    builder.SetTracks(tracks)
        .SetSenate(1, {0, 1, 0, 0, 0, 0}, 11);
    PlaceDecree(builder, 9, 2, 1, true);
    auto state = builder.Build();
    state->ApplyAction(
        Action(generated::ActionKind::kPlaceInfluence, {2}));
    const auto& removing = testing::DuelFixtureBuilder::Data(*state);
    Check(removing.tracks.conflict_position == 6);
    Check(removing.tracks.military_tokens[3] ==
          duel::MilitaryTokenState::kApplied);
    Check(removing.current ==
          duel::NodeFrame{duel::NodeKind::kRemoveInfluence, 0,
                          duel::MilitaryTokenNodeSource(3)});
    Check(removing.pending ==
          std::vector<duel::NodeFrame>(
              {{duel::NodeKind::kCheckImmediateTerminal, 0,
                Source(duel::MaterialKind::kDecree, 9)},
               {duel::NodeKind::kEndMilitaryBatch, 0,
                Source(duel::MaterialKind::kDecree, 9)},
               {duel::NodeKind::kMoveInfluence, 0,
                duel::MilitaryTokenNodeSource(3)}}));
    state->ApplyAction(
        Action(generated::ActionKind::kRemoveInfluence, {2}));
    const auto& moving = testing::DuelFixtureBuilder::Data(*state);
    Check(moving.tracks.conflict_position == 7);
    Check(moving.current ==
          duel::NodeFrame{duel::NodeKind::kMoveInfluence, 0,
                          duel::MilitaryTokenNodeSource(3)});
    state->ApplyAction(
        Action(generated::ActionKind::kSkipMoveInfluence));
    Check(testing::DuelFixtureBuilder::Data(*state).current ==
          duel::NodeFrame{duel::NodeKind::kPlayerTurn, 1});
  }
  {
    auto builder =
        ContinuationBuilder(game, duel::NodeKind::kPlaceInfluence, 0,
                            Source(duel::MaterialKind::kWonder, 14));
    duel::GlobalTracks tracks = Tracks();
    tracks.conflict_position = 2;
    builder.SetTracks(tracks)
        .SetSenate(0, {0, 1, 1, 1, 1, 1}, 7);
    PlaceDecree(builder, 9, 1, 1, true);
    auto state = builder.Build();
    state->ApplyAction(
        Action(generated::ActionKind::kPlaceInfluence, {1}));
    const auto& forced = testing::DuelFixtureBuilder::Data(*state);
    Check(forced.tracks.conflict_position == 3);
    Check(forced.tracks.military_tokens[2] ==
          duel::MilitaryTokenState::kApplied);
    Check(forced.current ==
          duel::NodeFrame{duel::NodeKind::kPlaceInfluenceForced, 0,
                          duel::MilitaryTokenNodeSource(2)});
    state->ApplyAction(
        Action(generated::ActionKind::kPlaceInfluence, {1}));
    const auto& terminal = testing::DuelFixtureBuilder::Data(*state);
    Check(terminal.terminal == duel::TerminalResult{
                                   duel::TerminalReason::kPolitical, 0});
    Check(terminal.pending.empty());
  }
  {
    auto builder =
        ContinuationBuilder(game, duel::NodeKind::kPlaceInfluence, 0,
                            Source(duel::MaterialKind::kWonder, 14));
    duel::GlobalTracks tracks = Tracks();
    tracks.conflict_position = 8;
    tracks.military_tokens.fill(duel::MilitaryTokenState::kDiscarded);
    builder.SetTracks(tracks)
        .SetSenate(0, {0, 1, 1, 1, 1, 1}, 7);
    PlaceDecree(builder, 9, 1, 1, true);
    auto state = builder.Build();
    state->ApplyAction(
        Action(generated::ActionKind::kPlaceInfluence, {1}));
    const auto& terminal = testing::DuelFixtureBuilder::Data(*state);
    Check(terminal.tracks.conflict_position == 9);
    Check(terminal.terminal ==
          duel::TerminalResult{duel::TerminalReason::kMilitary, 0});
    Check(terminal.pending.empty());
  }
  {
    auto builder = ContinuationBuilder(
        game, duel::NodeKind::kMoveDecree, 0,
        Source(duel::MaterialKind::kConspiracy, 15));
    duel::GlobalTracks tracks = Tracks();
    tracks.conflict_position = -8;
    tracks.military_tokens.fill(duel::MilitaryTokenState::kDiscarded);
    builder.SetTracks(tracks)
        .SetPending(
            {{duel::NodeKind::kMoveInfluence, 0,
              Source(duel::MaterialKind::kConspiracy, 15)}})
        .SetSenate(0, {1, 0, 0, 0, 0, 0}, 11)
        .SetSenate(1, {0, 1, 0, 0, 0, 0}, 11);
    PlaceDecree(builder, 9, 1, 1, true);
    PlaceDecree(builder, 1, 2, 1, true);
    auto state = builder.Build();
    state->ApplyAction(
        Action(generated::ActionKind::kMoveDecree, {1, 2}));
    const auto& terminal = testing::DuelFixtureBuilder::Data(*state);
    Check(terminal.tracks.conflict_position == -9);
    Check(terminal.terminal ==
          duel::TerminalResult{duel::TerminalReason::kMilitary, 1});
    Check(terminal.pending.empty());
  }
  {
    auto builder =
        ContinuationBuilder(game, duel::NodeKind::kPlaceInfluence, 0,
                            Source(duel::MaterialKind::kWonder, 14));
    builder.SetSenate(0, {0, 1, 1, 1, 1, 1}, 7);
    for (int id : {13, 14, 15, 16, 52, 53}) {
      PlaceConstructedBuilding(builder, id, 0);
    }
    PlaceDecree(builder, 9, 1, 1, true);
    auto state = builder.Build();
    state->ApplyAction(
        Action(generated::ActionKind::kPlaceInfluence, {1}));
    const auto& terminal = testing::DuelFixtureBuilder::Data(*state);
    Check(terminal.terminal ==
          duel::TerminalResult{duel::TerminalReason::kScientific, 0});
    Check(terminal.pending.empty());
  }
}

void CheckDecreeNineVisibility(const duel::DuelState& state, bool revealed) {
  const auto& moved = Placement(state, duel::MaterialKind::kDecree, 9);
  Check(moved.position == 22);
  Check(moved.known_to == (revealed ? duel::kKnownToBoth : duel::kKnownToNone));
  Check(HasFlag(moved, duel::MaterialFlag::kFaceUp) == revealed);
  const auto& data = testing::DuelFixtureBuilder::Data(state);
  for (const auto& history : data.visible_history) {
    Check(std::count_if(history.begin(), history.end(), [](const auto& event) {
      return event.kind == duel::VisibleEventKind::kMaterialDiscovered &&
             event.material == Material(duel::MaterialKind::kDecree, 9) &&
             event.position == 22;
    }) == (revealed ? 1 : 0));
  }
}

void MovingAFaceDownDecreeIntoControlRevealsIt() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = ContinuationBuilder(
      game, duel::NodeKind::kMoveDecree, 0,
      Source(duel::MaterialKind::kConspiracy, 15));
  builder.SetPending(
      {{duel::NodeKind::kMoveInfluence, 0,
        Source(duel::MaterialKind::kConspiracy, 15)}})
      .SetSenate(0, {0, 0, 1, 0, 0, 0}, 11)
      .SetSenate(1, {0, 1, 0, 0, 0, 0}, 11);
  PlaceDecree(builder, 9, 1, 1, false);
  PlaceDecree(builder, 1, 2, 1, true);
  auto state = builder.BuildWithChanceLedger();
  CheckRejectedAtomically(
      *state, Action(generated::ActionKind::kMoveDecree, {1, 3}));
  state->ApplyAction(Action(generated::ActionKind::kMoveDecree, {1, 2}));
  CheckDecreeNineVisibility(*state, true);
  Check(testing::DuelFixtureBuilder::Data(*state).tracks.conflict_position == -1);
  state->ApplyAction(Action(generated::ActionKind::kMoveInfluence, {3, 2}));
  CheckDecreeNineVisibility(*state, true);
  Check(testing::DuelFixtureBuilder::Data(*state).tracks.conflict_position == 0);
}

void MovingAFaceDownDecreeWaitsForControl() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  for (bool tied : {false, true}) {
    auto builder = ContinuationBuilder(
        game, duel::NodeKind::kMoveDecree, 0,
        Source(duel::MaterialKind::kConspiracy, 15));
    builder.SetPending({{duel::NodeKind::kMoveInfluence, 0,
                         Source(duel::MaterialKind::kConspiracy, 15)}});
    if (tied) {
      builder.SetSenate(0, {0, 1, 1, 0, 0, 0}, 10)
          .SetSenate(1, {0, 1, 0, 0, 0, 0}, 11);
    } else {
      builder.SetSenate(0, {0, 0, 1, 0, 0, 0}, 11);
    }
    PlaceDecree(builder, 1, 2, 1, tied);
    auto other_builder = builder;
    PlaceDecree(other_builder, 4, 1, 1, false);
    auto other = other_builder.BuildWithChanceLedger();
    PlaceDecree(builder, 9, 1, 1, false);
    auto state = builder.BuildWithChanceLedger();
    state->ApplyAction(Action(generated::ActionKind::kMoveDecree, {1, 2}));
    other->ApplyAction(Action(generated::ActionKind::kMoveDecree, {1, 2}));
    CheckDecreeNineVisibility(*state, false);
    Check(testing::DuelFixtureBuilder::Data(*state).tracks.conflict_position == 0);
    for (int seat : {0, 1}) {
      Check(state->ObservationString(seat) == other->ObservationString(seat));
      Check(state->InformationStateString(seat) ==
            other->InformationStateString(seat));
      Check(state->InformationStateTensor(seat) ==
            other->InformationStateTensor(seat));
    }
    CheckRejectedAtomically(
        *state, Action(generated::ActionKind::kMoveInfluence, {1, 2}));
    if (tied) {
      auto leaving = state->Clone();
      leaving->ApplyAction(Action(generated::ActionKind::kMoveInfluence, {2, 3}));
      CheckDecreeNineVisibility(AsDuel(*leaving), true);
      const auto& data = testing::DuelFixtureBuilder::Data(AsDuel(*leaving));
      Check(data.tracks.conflict_position == -1);
    }
    state->ApplyAction(Action(generated::ActionKind::kMoveInfluence, {3, 2}));
    other->ApplyAction(Action(generated::ActionKind::kMoveInfluence, {3, 2}));
    for (int seat : {0, 1}) {
      Check(state->InformationStateTensor(seat) !=
            other->InformationStateTensor(seat));
    }
    CheckDecreeNineVisibility(*state, true);
    Check(Placement(*state, duel::MaterialKind::kDecree, 1).known_to ==
          duel::kKnownToBoth);
    Check(testing::DuelFixtureBuilder::Data(*state).tracks.conflict_position == 1);
  }
}

void RemovingInfluenceCanRevealADecreeInATiedChamber() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto builder = ContinuationBuilder(game, duel::NodeKind::kRemoveInfluence,
                                     1, duel::MilitaryTokenNodeSource(0));
  duel::GlobalTracks tracks = Tracks();
  tracks.conflict_position = -6;
  tracks.military_tokens[0] = duel::MilitaryTokenState::kApplied;
  builder.SetTracks(tracks)
      .SetPending({{duel::NodeKind::kCheckImmediateTerminal, 1,
                    Source(duel::MaterialKind::kBuilding, 12)},
                   {duel::NodeKind::kEndMilitaryBatch, 1,
                    Source(duel::MaterialKind::kBuilding, 12)},
                   {duel::NodeKind::kMoveInfluence, 1,
                    duel::MilitaryTokenNodeSource(0)}})
      .SetSenate(0, {0, 1, 0, 0, 0, 0}, 11)
      .SetSenate(1, {0, 1, 0, 0, 0, 0}, 11);
  PlaceConstructedBuilding(builder, 12, 1);
  PlaceDecree(builder, 1, 2, 1, true);
  PlaceDecree(builder, 9, 2, 2, false);
  auto state = builder.BuildWithChanceLedger();
  CheckRejectedAtomically(
      *state, Action(generated::ActionKind::kRemoveInfluence, {1}));
  state->ApplyAction(Action(generated::ActionKind::kRemoveInfluence, {2}));
  CheckDecreeNineVisibility(*state, true);
  Check(testing::DuelFixtureBuilder::Data(*state).tracks.conflict_position ==
        -7);
}

int main() {
  MovingAFaceDownDecreeIntoControlRevealsIt();
  MovingAFaceDownDecreeWaitsForControl();
  RemovingInfluenceCanRevealADecreeInATiedChamber();
  PlaceAndMoveInfluenceRevealEveryDecreeInChamber();
  NormalPlaceCanSkipButForcedPlaceCannot();
  PoliticianRepeatsActionsWithinItsSection();
  DecreeTwelveFreezesThePoliticianActionCount();
  PoliticianCenterSectionUsesItsTwoChambers();
  PreparedConspiracyCanTriggerAtTurnStart();
  PrepareConspiracyUsesAnAvailableBuildingAndEndsTheTurn();
  PreparedConspiracyIdentityStaysPrivate();
  ConspiratorCanPlaceOrConspire();
  ConspiratorWithoutReserveResumesThePendingTurn();
  ConspiracyRemnantKnowledgeSurvivesTheDraw();
  DeterministicConspiracyDrawPreservesPriorKnowledge();
  PrivateConspiracyChoiceBreaksTrackingUntilRevealed();
  DecreeSixteenLocksTheConspiratorExtraTurn();
  DecreeNineMovesOnGainLossAndSteal();
  DecreeNineUsesTheUnifiedInfluenceMutationPath();
  DecreeNineActivatesOnRevealAndIgnoresUnchangedControl();
  MinervaStopsTheWholeTwoSpaceDecreeMovement();
  DecreeNineResolvesMilitaryTokensAndImmediateVictoryInOrder();
}
