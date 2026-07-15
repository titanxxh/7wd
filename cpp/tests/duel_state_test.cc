#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <source_location>
#include <string>
#include <utility>
#include <vector>

#include "cpp/game/seven_wonders_duel.h"
#include "cpp/testing/duel_fixture_builder.h"
#include "open_spiel/observer.h"
#include "open_spiel/spiel.h"
#include "open_spiel/spiel_utils.h"

namespace duel = open_spiel::seven_wonders_duel;
namespace testing = open_spiel::seven_wonders_duel::testing;
using Json = nlohmann::json;

void Check(bool condition,
           std::source_location location = std::source_location::current()) {
  if (!condition) {
    std::fprintf(stderr, "check failed at line %u\n", location.line());
    std::abort();
  }
}

void CheckPlayerViewsEqual(const duel::DuelState& left,
                           const duel::DuelState& right,
                           open_spiel::Player player) {
  Check(left.ObservationString(player) == right.ObservationString(player));
  Check(left.ObservationTensor(player) == right.ObservationTensor(player));
  Check(left.InformationStateString(player) ==
        right.InformationStateString(player));
  Check(left.InformationStateTensor(player) ==
        right.InformationStateTensor(player));
}

void CheckPlayerViewsDifferent(const duel::DuelState& left,
                               const duel::DuelState& right,
                               open_spiel::Player player) {
  Check(left.ObservationString(player) != right.ObservationString(player));
  Check(left.ObservationTensor(player) != right.ObservationTensor(player));
  Check(left.InformationStateString(player) !=
        right.InformationStateString(player));
  Check(left.InformationStateTensor(player) !=
        right.InformationStateTensor(player));
}

void MaterialRefsUseGeneratedCategoryOffsets() {
  static_assert(duel::kMaxGameLength == 512);
  static_assert(duel::kMaxChanceNodesInHistory == 512);
  static_assert(duel::kMaxVisibleEvents == 1207);
  using duel::MaterialKind;
  const std::vector<std::pair<duel::MaterialRef, duel::MaterialIndex>> cases{
      {{MaterialKind::kWonder, 1}, 0},
      {{MaterialKind::kBuilding, 1}, 16},
      {{MaterialKind::kProgress, 1}, 107},
      {{MaterialKind::kDivinity, 1}, 122},
      {{MaterialKind::kConspiracy, 1}, 138},
      {{MaterialKind::kDecree, 1}, 154},
      {{MaterialKind::kMythology, 1}, 170},
      {{MaterialKind::kOffering, 1}, 180},
  };
  for (const auto& [material, expected] : cases) {
    const auto index = duel::ToMaterialIndex(material);
    Check(index.has_value());
    Check(*index == expected);
    Check(duel::ToMaterialRef(*index) == material);
  }
  Check(!duel::ToMaterialIndex({MaterialKind::kWonder, 0}));
  Check(!duel::ToMaterialIndex({MaterialKind::kOffering, 4}));
  Check(!duel::ToMaterialRef(duel::kNoMaterialIndex));
  Check(duel::KnownToPlayer(-1) == duel::kKnownToNone);
  Check(duel::KnownToPlayer(2) == duel::kKnownToNone);
}

void OpenSpielMetadataAndTensorSchemasAreExact() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  Check(game->MaxGameLength() == 512);
  Check(game->MaxChanceNodesInHistory() == 512);
  Check(game->MaxHistoryLength() == 1024);
  Check(game->MaxChanceOutcomes() == duel::kMaxChanceOutcomes);
  Check(game->ObservationTensorShape() ==
        std::vector<int>({duel::kObservationTensorSize}));
  Check(game->InformationStateTensorShape() ==
        std::vector<int>({duel::kInformationStateTensorSize}));
  Check(duel::kObservationSchemaSha256.size() == 64);
  Check(duel::kObservationSchemaSha256 == duel::kStateSchemaSha256);
  auto state = game->NewInitialState();
  Check(Json::parse(state->ObservationString(0))["schema_hash"] ==
        duel::kObservationSchemaSha256);
  Check(Json::parse(state->InformationStateString(0))["schema_hash"] ==
        duel::kObservationSchemaSha256);
}

void CloneAndSerializationPreserveIndependentValueState() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  testing::DuelFixtureBuilder builder(game);
  builder.SetCoins(0, 17).SetCoins(1, 9).SetOpenSpielHistory({{0, 0}});
  auto state = builder.Build();
  auto clone_base = state->Clone();
  auto* clone = dynamic_cast<duel::DuelState*>(clone_base.get());
  Check(clone != nullptr);
  testing::DuelFixtureBuilder::SetCoins(*clone, 0, 3);
  Check(testing::DuelFixtureBuilder::Data(*state).players[0].coins == 17);
  Check(testing::DuelFixtureBuilder::Data(*clone).players[0].coins == 3);

  const std::string serialized = state->Serialize();
  auto restored_base = game->DeserializeState(serialized);
  auto* restored = dynamic_cast<duel::DuelState*>(restored_base.get());
  Check(restored != nullptr);
  Check(restored->Serialize() == serialized);
  Check(restored->FullHistory() == state->FullHistory());
  Check(restored->MoveNumber() == state->MoveNumber());
  Check(restored->ObservationString(0) == state->ObservationString(0));
  Check(restored->InformationStateString(1) ==
        state->InformationStateString(1));
}

void HiddenMaterialIdentityDoesNotLeakThroughProjectionSlots() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  duel::MaterialPlacement first{
      duel::Zone::kDeck, 4, -1, duel::kKnownToNone, 0};
  duel::MaterialPlacement second{
      duel::Zone::kDeck, 5, -1, duel::kKnownToNone, 0};

  testing::DuelFixtureBuilder left_builder(game);
  left_builder
      .SetPlacement({duel::MaterialKind::kBuilding, 1}, first)
      .SetPlacement({duel::MaterialKind::kBuilding, 2}, second);
  testing::DuelFixtureBuilder right_builder(game);
  right_builder
      .SetPlacement({duel::MaterialKind::kBuilding, 1}, second)
      .SetPlacement({duel::MaterialKind::kBuilding, 2}, first);
  auto left = left_builder.Build();
  auto right = right_builder.Build();

  for (open_spiel::Player player = 0; player < 2; ++player) {
    Check(left->ObservationString(player) == right->ObservationString(player));
    Check(left->ObservationTensor(player) == right->ObservationTensor(player));
    Check(left->InformationStateString(player) ==
          right->InformationStateString(player));
    Check(left->InformationStateTensor(player) ==
          right->InformationStateTensor(player));
  }

  first.known_to = duel::KnownToPlayer(0);
  testing::DuelFixtureBuilder revealed_builder(game);
  revealed_builder
      .SetPlacement({duel::MaterialKind::kBuilding, 1}, first)
      .SetPlacement({duel::MaterialKind::kBuilding, 2}, second);
  auto revealed = revealed_builder.Build();
  Check(left->ObservationString(0) != revealed->ObservationString(0));
  Check(left->ObservationString(1) == revealed->ObservationString(1));
  first.known_to = duel::kKnownToBoth;
  testing::DuelFixtureBuilder public_builder(game);
  public_builder
      .SetPlacement({duel::MaterialKind::kBuilding, 1}, first)
      .SetPlacement({duel::MaterialKind::kBuilding, 2}, second);
  auto public_state = public_builder.Build();
  Check(revealed->ObservationString(0) == public_state->ObservationString(0));
  Check(revealed->ObservationTensor(0) == public_state->ObservationTensor(0));
  Check(revealed->ObservationString(1) != public_state->ObservationString(1));
}

duel::MaterialFlags Flags(
    std::initializer_list<duel::MaterialFlag> flags) {
  duel::MaterialFlags value = 0;
  for (duel::MaterialFlag flag : flags) {
    value |= static_cast<duel::MaterialFlags>(flag);
  }
  return value;
}

void HiddenDecreesPantheonCandidatesAndLockedFlagsStayPrivate() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  testing::DuelFixtureBuilder left_builder(game);
  left_builder
      .SetPlacement(
          {duel::MaterialKind::kDecree, 1},
          {duel::Zone::kSenate, 1, -1, duel::kKnownToNone, 0})
      .SetPlacement(
          {duel::MaterialKind::kDecree, 2},
          {duel::Zone::kSenate, 2, -1, duel::kKnownToNone, 0})
      .SetPlacement(
          {duel::MaterialKind::kDivinity, 1},
          {duel::Zone::kSelection, 3, 0, duel::KnownToPlayer(0), 0})
      .SetPlacement(
          {duel::MaterialKind::kDivinity, 2},
          {duel::Zone::kSelection, 4, 0, duel::KnownToPlayer(0), 0});
  testing::DuelFixtureBuilder right_builder(game);
  right_builder
      .SetPlacement(
          {duel::MaterialKind::kDecree, 1},
          {duel::Zone::kSenate, 2, -1, duel::kKnownToNone, 0})
      .SetPlacement(
          {duel::MaterialKind::kDecree, 2},
          {duel::Zone::kSenate, 1, -1, duel::kKnownToNone, 0})
      .SetPlacement(
          {duel::MaterialKind::kDivinity, 1},
          {duel::Zone::kSelection, 4, 0, duel::KnownToPlayer(0), 0})
      .SetPlacement(
          {duel::MaterialKind::kDivinity, 2},
          {duel::Zone::kSelection, 3, 0, duel::KnownToPlayer(0), 0});
  auto left = left_builder.Build();
  auto right = right_builder.Build();
  CheckPlayerViewsDifferent(*left, *right, 0);
  CheckPlayerViewsEqual(*left, *right, 1);

  for (int id = 1; id <= 2; ++id) {
    testing::DuelFixtureBuilder::SetPlacement(
        *left,
        {duel::MaterialKind::kDecree, static_cast<std::int16_t>(id)},
        {duel::Zone::kSenate, static_cast<std::int16_t>(id), -1,
         duel::kKnownToBoth, 0});
    testing::DuelFixtureBuilder::SetPlacement(
        *right,
        {duel::MaterialKind::kDecree, static_cast<std::int16_t>(id)},
        {duel::Zone::kSenate, static_cast<std::int16_t>(3 - id), -1,
         duel::kKnownToBoth, 0});
  }
  CheckPlayerViewsDifferent(*left, *right, 1);

  testing::DuelFixtureBuilder unlocked_builder(game);
  unlocked_builder.SetPlacement(
      {duel::MaterialKind::kProgress, 1},
      {duel::Zone::kPlayerArea, 1, 0, duel::KnownToPlayer(0), 0});
  testing::DuelFixtureBuilder locked_builder(game);
  locked_builder.SetPlacement(
      {duel::MaterialKind::kProgress, 1},
      {duel::Zone::kPlayerArea, 1, 0, duel::KnownToPlayer(0),
       Flags({duel::MaterialFlag::kLocked})});
  auto unlocked = unlocked_builder.Build();
  auto locked = locked_builder.Build();
  CheckPlayerViewsDifferent(*unlocked, *locked, 0);
  CheckPlayerViewsEqual(*unlocked, *locked, 1);
}

void CanonicalSerializationRoundTripsEveryRefereeField() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  duel::GlobalTracks tracks;
  tracks.age = 3;
  tracks.game_start_player = 1;
  tracks.age_start_player = 0;
  tracks.conflict_position = -7;
  tracks.minerva_position = 4;
  tracks.military_tokens = {
      duel::MilitaryTokenState::kAvailable,
      duel::MilitaryTokenState::kDiscarded,
      duel::MilitaryTokenState::kApplied,
      duel::MilitaryTokenState::kAvailable,
  };
  const auto progress = *duel::ToMaterialIndex(
      {duel::MaterialKind::kProgress, 3});
  testing::DuelFixtureBuilder builder(game);
  builder
      .SetCurrent({duel::NodeKind::kPlaceInfluence, 1})
      .SetCoins(0, 23)
      .SetCoins(1, 5)
      .SetPlacement(
          {duel::MaterialKind::kWonder, 6},
          {duel::Zone::kPlayerArea, 2, 0, duel::kKnownToBoth,
           Flags({duel::MaterialFlag::kFaceUp,
                  duel::MaterialFlag::kConstructed})})
      .SetPlacement(
          {duel::MaterialKind::kConspiracy, 13},
          {duel::Zone::kSelection, 1, 1, duel::KnownToPlayer(1),
           Flags({duel::MaterialFlag::kPrepared})})
      .SetPending({{duel::NodeKind::kSelectWonder, 1}})
      .SetSenate(0, {2, 1, 3, 0, 2, 1}, 3)
      .SetSenate(1, {0, 4, 1, 2, 0, 3}, 2)
      .SetTracks(tracks)
      .SetTerminal(
          {duel::TerminalReason::kNone, open_spiel::kInvalidPlayer})
      .AppendVisibleEvent(
          0, {duel::VisibleEventKind::kObservedAction, 0, 0,
              duel::kNoMaterialIndex})
      .AppendVisibleEvent(
          0, {duel::VisibleEventKind::kMaterialDiscovered,
              open_spiel::kChancePlayerId, open_spiel::kInvalidAction,
              progress})
      .AppendVisibleEvent(
          1, {duel::VisibleEventKind::kPrivateActionOccurred, 0,
              open_spiel::kInvalidAction, duel::kNoMaterialIndex})
      .SetOpenSpielHistory({{0, 0}, {1, 1}});
  auto state = builder.Build();
  const std::string serialized = state->Serialize();
  const Json canonical = Json::parse(serialized);
  Check(canonical.size() == 8);
  Check(canonical.contains("action_registry_hash"));
  Check(canonical.contains("chance_scope_registry_hash"));
  Check(canonical.contains("data"));
  Check(canonical.contains("format"));
  Check(canonical.contains("material_schema_hash"));
  Check(canonical.contains("move_number"));
  Check(canonical.contains("open_spiel_history"));
  Check(canonical.contains("state_schema_hash"));
  auto restored_base = game->DeserializeState(serialized);
  auto* restored = dynamic_cast<duel::DuelState*>(restored_base.get());
  Check(restored != nullptr);
  Check(testing::DuelFixtureBuilder::Data(*state) ==
        testing::DuelFixtureBuilder::Data(*restored));
  Check(restored->FullHistory() == state->FullHistory());
  Check(restored->MoveNumber() == 2);
  Check(restored->Serialize() == serialized);
  for (open_spiel::Player player = 0; player < 2; ++player) {
    Check(restored->ObservationString(player) ==
          state->ObservationString(player));
    Check(restored->ObservationTensor(player) ==
          state->ObservationTensor(player));
    Check(restored->InformationStateString(player) ==
          state->InformationStateString(player));
    Check(restored->InformationStateTensor(player) ==
          state->InformationStateTensor(player));
    Check(restored->LegalActions(player) == state->LegalActions(player));
  }

  testing::DuelFixtureBuilder reordered(game);
  reordered
      .SetTerminal(
          {duel::TerminalReason::kNone, open_spiel::kInvalidPlayer})
      .SetCurrent({duel::NodeKind::kPlaceInfluence, 1})
      .SetTracks(tracks)
      .SetSenate(1, {0, 4, 1, 2, 0, 3}, 2)
      .SetSenate(0, {2, 1, 3, 0, 2, 1}, 3)
      .SetPending({{duel::NodeKind::kSelectWonder, 1}})
      .SetPlacement(
          {duel::MaterialKind::kConspiracy, 13},
          {duel::Zone::kSelection, 1, 1, duel::KnownToPlayer(1),
           Flags({duel::MaterialFlag::kPrepared})})
      .SetPlacement(
          {duel::MaterialKind::kWonder, 6},
          {duel::Zone::kPlayerArea, 2, 0, duel::kKnownToBoth,
           Flags({duel::MaterialFlag::kFaceUp,
                  duel::MaterialFlag::kConstructed})})
      .SetCoins(1, 5)
      .SetCoins(0, 23)
      .AppendVisibleEvent(
          0, {duel::VisibleEventKind::kObservedAction, 0, 0,
              duel::kNoMaterialIndex})
      .AppendVisibleEvent(
          0, {duel::VisibleEventKind::kMaterialDiscovered,
              open_spiel::kChancePlayerId, open_spiel::kInvalidAction,
              progress})
      .AppendVisibleEvent(
          1, {duel::VisibleEventKind::kPrivateActionOccurred, 0,
              open_spiel::kInvalidAction, duel::kNoMaterialIndex})
      .SetOpenSpielHistory({{0, 0}, {1, 1}});
  Check(reordered.Build()->Serialize() == serialized);
}

void CloneDeepCopiesVectorsAndMaterialPlacements() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  testing::DuelFixtureBuilder builder(game);
  builder.AppendVisibleEvent(
      0, {duel::VisibleEventKind::kPrivateActionOccurred, 1,
          open_spiel::kInvalidAction, duel::kNoMaterialIndex});
  auto state = builder.Build();
  auto clone_base = state->Clone();
  auto* clone = dynamic_cast<duel::DuelState*>(clone_base.get());
  Check(clone != nullptr);
  testing::DuelFixtureBuilder::SetPlacement(
      *clone, {duel::MaterialKind::kDecree, 1},
      {duel::Zone::kSenate, 4, -1, duel::kKnownToBoth, 0});
  testing::DuelFixtureBuilder::AppendVisibleEvent(
      *clone, 0,
      {duel::VisibleEventKind::kMaterialDiscovered,
       open_spiel::kChancePlayerId, open_spiel::kInvalidAction,
       *duel::ToMaterialIndex({duel::MaterialKind::kDecree, 1})});
  Check(testing::DuelFixtureBuilder::Data(*state).visible_history[0].size() ==
        1);
  Check(testing::DuelFixtureBuilder::Data(*clone).visible_history[0].size() ==
        2);
  Check(testing::DuelFixtureBuilder::Data(*state)
            .materials[*duel::ToMaterialIndex(
                {duel::MaterialKind::kDecree, 1})]
            .zone == duel::Zone::kBox);
}

void HiddenAndWonderSpecificKnowledgeRespectsPlayerBoundary() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  testing::DuelFixtureBuilder private_builder(game);
  private_builder
      .SetPlacement(
          {duel::MaterialKind::kProgress, 1},
          {duel::Zone::kSelection, 1, 0, duel::KnownToPlayer(0), 0})
      .SetPlacement(
          {duel::MaterialKind::kProgress, 2},
          {duel::Zone::kSelection, 2, 0, duel::KnownToPlayer(0), 0})
      .SetPlacement(
          {duel::MaterialKind::kProgress, 3},
          {duel::Zone::kSelection, 3, 0, duel::KnownToPlayer(0), 0})
      .SetPlacement(
          {duel::MaterialKind::kConspiracy, 1},
          {duel::Zone::kSelection, 4, 0, duel::KnownToPlayer(0), 0})
      .SetPlacement(
          {duel::MaterialKind::kConspiracy, 2},
          {duel::Zone::kSelection, 5, 0, duel::KnownToPlayer(0), 0})
      .AppendVisibleEvent(
          1, {duel::VisibleEventKind::kPrivateActionOccurred, 0,
              open_spiel::kInvalidAction, duel::kNoMaterialIndex});
  auto private_state = private_builder.Build();

  testing::DuelFixtureBuilder alternate_builder(game);
  alternate_builder
      .SetPlacement(
          {duel::MaterialKind::kProgress, 4},
          {duel::Zone::kSelection, 1, 0, duel::KnownToPlayer(0), 0})
      .SetPlacement(
          {duel::MaterialKind::kProgress, 5},
          {duel::Zone::kSelection, 2, 0, duel::KnownToPlayer(0), 0})
      .SetPlacement(
          {duel::MaterialKind::kProgress, 6},
          {duel::Zone::kSelection, 3, 0, duel::KnownToPlayer(0), 0})
      .SetPlacement(
          {duel::MaterialKind::kConspiracy, 3},
          {duel::Zone::kSelection, 4, 0, duel::KnownToPlayer(0), 0})
      .SetPlacement(
          {duel::MaterialKind::kConspiracy, 4},
          {duel::Zone::kSelection, 5, 0, duel::KnownToPlayer(0), 0})
      .AppendVisibleEvent(
          1, {duel::VisibleEventKind::kPrivateActionOccurred, 0,
              open_spiel::kInvalidAction, duel::kNoMaterialIndex});
  auto alternate_state = alternate_builder.Build();

  Check(private_state->ObservationString(0) !=
        alternate_state->ObservationString(0));
  Check(private_state->ObservationString(1) ==
        alternate_state->ObservationString(1));
  Check(private_state->InformationStateString(1) ==
        alternate_state->InformationStateString(1));
  testing::DuelFixtureBuilder::SetPlacement(
      *private_state, {duel::MaterialKind::kProgress, 1},
      {duel::Zone::kPlayerArea, 1, 0, duel::kKnownToBoth, 0});
  testing::DuelFixtureBuilder::SetPlacement(
      *alternate_state, {duel::MaterialKind::kProgress, 4},
      {duel::Zone::kPlayerArea, 1, 0, duel::kKnownToBoth, 0});
  Check(private_state->ObservationString(1) !=
        alternate_state->ObservationString(1));
  Check(private_state->ObservationTensor(1) !=
        alternate_state->ObservationTensor(1));

  testing::DuelFixtureBuilder theater_left(game);
  theater_left
      .SetPlacement(
          {duel::MaterialKind::kDivinity, 1},
          {duel::Zone::kSelection, 1, -1, duel::kKnownToBoth,
           Flags({duel::MaterialFlag::kFaceUp})})
      .SetPlacement(
          {duel::MaterialKind::kProgress, 7},
          {duel::Zone::kSelection, 2, -1, duel::kKnownToBoth,
           Flags({duel::MaterialFlag::kFaceUp})});
  testing::DuelFixtureBuilder theater_right(game);
  theater_right
      .SetPlacement(
          {duel::MaterialKind::kDivinity, 2},
          {duel::Zone::kSelection, 1, -1, duel::kKnownToBoth,
           Flags({duel::MaterialFlag::kFaceUp})})
      .SetPlacement(
          {duel::MaterialKind::kProgress, 8},
          {duel::Zone::kSelection, 2, -1, duel::kKnownToBoth,
           Flags({duel::MaterialFlag::kFaceUp})});
  auto public_left = theater_left.Build();
  auto public_right = theater_right.Build();
  for (open_spiel::Player player = 0; player < 2; ++player) {
    Check(public_left->ObservationString(player) !=
          public_right->ObservationString(player));
  }
}

void VisibleHistoryProvidesPerfectRecallAndRedaction() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  testing::DuelFixtureBuilder first_builder(game);
  first_builder.AppendVisibleEvent(
      0, {duel::VisibleEventKind::kObservedAction, 0, 0,
          duel::kNoMaterialIndex});
  testing::DuelFixtureBuilder second_builder(game);
  second_builder.AppendVisibleEvent(
      0, {duel::VisibleEventKind::kObservedAction, 0, 1,
          duel::kNoMaterialIndex});
  auto first = first_builder.Build();
  auto second = second_builder.Build();
  Check(first->ObservationString(0) == second->ObservationString(0));
  Check(first->ObservationTensor(0) == second->ObservationTensor(0));
  Check(first->InformationStateString(0) != second->InformationStateString(0));
  Check(first->InformationStateTensor(0) != second->InformationStateTensor(0));

  const duel::VisibleEvent common{
      duel::VisibleEventKind::kPrivateActionOccurred, 1,
      open_spiel::kInvalidAction, duel::kNoMaterialIndex};
  testing::DuelFixtureBuilder::AppendVisibleEvent(*first, 0, common);
  testing::DuelFixtureBuilder::AppendVisibleEvent(*second, 0, common);
  Check(first->InformationStateString(0) != second->InformationStateString(0));

  testing::DuelFixtureBuilder marker_builder(game);
  marker_builder.AppendVisibleEvent(0, common);
  auto marker = marker_builder.Build();
  auto no_marker = testing::DuelFixtureBuilder(game).Build();
  Check(marker->ObservationString(0) == no_marker->ObservationString(0));
  Check(marker->InformationStateString(0) !=
        no_marker->InformationStateString(0));
  const Json marker_info = Json::parse(marker->InformationStateString(0));
  Check(marker_info["history"][0][2].is_null());
  Check(marker_info["history"][0][3] == 0);
  const auto marker_tensor = marker->InformationStateTensor(0);
  const std::size_t marker_offset = duel::kObservationTensorSize;
  for (std::size_t field = 3; field < duel::kVisibleEventTensorWidth;
       ++field) {
    Check(marker_tensor[marker_offset + field] == 0);
  }

  auto public_state = testing::DuelFixtureBuilder(game).Build();
  Check(public_state->InformationStateString(0) !=
        public_state->InformationStateString(1));
  Check(public_state->InformationStateTensor(0) !=
        public_state->InformationStateTensor(1));
}

void BaseHistoryIsNeverInformationAndWonderEventsCanBePublic() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  testing::DuelFixtureBuilder first_history(game);
  first_history.SetOpenSpielHistory({{0, 0}});
  testing::DuelFixtureBuilder second_history(game);
  second_history.SetOpenSpielHistory({{1, 1}});
  auto first = first_history.Build();
  auto second = second_history.Build();
  for (open_spiel::Player player = 0; player < 2; ++player) {
    Check(first->InformationStateString(player) ==
          second->InformationStateString(player));
    Check(first->InformationStateTensor(player) ==
          second->InformationStateTensor(player));
  }

  const auto top_action = duel::generated::ParseAction(
      "choose_conspire_remnant_position(top=0)");
  Check(top_action.has_value());
  testing::DuelFixtureBuilder curia_left(game);
  curia_left
      .SetPlacement(
          {duel::MaterialKind::kConspiracy, 5},
          {duel::Zone::kSelection, 1, 0, duel::KnownToPlayer(0), 0})
      .AppendVisibleEvent(
          0, {duel::VisibleEventKind::kObservedAction, 0, *top_action,
              duel::kNoMaterialIndex})
      .AppendVisibleEvent(
          1, {duel::VisibleEventKind::kObservedAction, 0, *top_action,
              duel::kNoMaterialIndex});
  testing::DuelFixtureBuilder curia_right(game);
  curia_right
      .SetPlacement(
          {duel::MaterialKind::kConspiracy, 6},
          {duel::Zone::kSelection, 1, 0, duel::KnownToPlayer(0), 0})
      .AppendVisibleEvent(
          0, {duel::VisibleEventKind::kObservedAction, 0, *top_action,
              duel::kNoMaterialIndex})
      .AppendVisibleEvent(
          1, {duel::VisibleEventKind::kObservedAction, 0, *top_action,
              duel::kNoMaterialIndex});
  auto left = curia_left.Build();
  auto right = curia_right.Build();
  Check(left->InformationStateString(0) != right->InformationStateString(0));
  const std::string left_opponent = left->InformationStateString(1);
  const std::string right_opponent = right->InformationStateString(1);
  Check(left_opponent == right_opponent);
  const Json curia_info = Json::parse(left->InformationStateString(1));
  Check(curia_info["history"][0][2][0] == static_cast<int>(
            duel::generated::ActionKind::kChooseConspireRemnantPosition));
  const auto bottom_action = duel::generated::ParseAction(
      "choose_conspire_remnant_position(top=1)");
  Check(bottom_action.has_value());
  testing::DuelFixtureBuilder curia_bottom(game);
  curia_bottom
      .SetPlacement(
          {duel::MaterialKind::kConspiracy, 5},
          {duel::Zone::kSelection, 1, 0, duel::KnownToPlayer(0), 0})
      .AppendVisibleEvent(
          0, {duel::VisibleEventKind::kObservedAction, 0, *bottom_action,
              duel::kNoMaterialIndex})
      .AppendVisibleEvent(
          1, {duel::VisibleEventKind::kObservedAction, 0, *bottom_action,
              duel::kNoMaterialIndex});
  auto bottom = curia_bottom.Build();
  for (open_spiel::Player player = 0; player < 2; ++player) {
    Check(left->InformationStateString(player) !=
          bottom->InformationStateString(player));
    Check(left->InformationStateTensor(player) !=
          bottom->InformationStateTensor(player));
  }

  testing::DuelFixtureBuilder theater(game);
  const std::array<duel::MaterialRef, 3> public_materials{{
      {duel::MaterialKind::kDivinity, 4},
      {duel::MaterialKind::kDivinity, 5},
      {duel::MaterialKind::kProgress, 9},
  }};
  for (std::size_t position = 0; position < public_materials.size(); ++position) {
    const auto material = *duel::ToMaterialIndex(public_materials[position]);
    theater.SetPlacement(
        public_materials[position],
        {duel::Zone::kSelection, static_cast<std::int16_t>(position), -1,
         duel::kKnownToBoth, Flags({duel::MaterialFlag::kFaceUp})});
    for (open_spiel::Player player = 0; player < 2; ++player) {
      theater.AppendVisibleEvent(
          player, {duel::VisibleEventKind::kMaterialDiscovered,
                   open_spiel::kChancePlayerId, open_spiel::kInvalidAction,
                   material});
    }
  }
  auto public_theater = theater.Build();
  for (open_spiel::Player player = 0; player < 2; ++player) {
    const Json info =
        Json::parse(public_theater->InformationStateString(player));
    Check(info["history"].size() == public_materials.size());
    Check(public_theater->ObservationString(player).find("\"materials\"") !=
          std::string::npos);
  }
  testing::DuelFixtureBuilder reversed_theater(game);
  for (std::size_t position = 0; position < public_materials.size(); ++position) {
    reversed_theater.SetPlacement(
        public_materials[position],
        {duel::Zone::kSelection, static_cast<std::int16_t>(position), -1,
         duel::kKnownToBoth, Flags({duel::MaterialFlag::kFaceUp})});
  }
  for (auto material = public_materials.rbegin();
       material != public_materials.rend(); ++material) {
    const auto index = *duel::ToMaterialIndex(*material);
    for (open_spiel::Player player = 0; player < 2; ++player) {
      reversed_theater.AppendVisibleEvent(
          player, {duel::VisibleEventKind::kMaterialDiscovered,
                   open_spiel::kChancePlayerId, open_spiel::kInvalidAction,
                   index});
    }
  }
  auto reversed_public_theater = reversed_theater.Build();
  for (open_spiel::Player player = 0; player < 2; ++player) {
    Check(public_theater->ObservationString(player) ==
          reversed_public_theater->ObservationString(player));
    Check(public_theater->InformationStateString(player) !=
          reversed_public_theater->InformationStateString(player));
    Check(public_theater->InformationStateTensor(player) !=
          reversed_public_theater->InformationStateTensor(player));
  }
}

void TensorsAreFixedWidthAndZeroPadded() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  testing::DuelFixtureBuilder builder(game);
  builder.AppendVisibleEvent(
      0, {duel::VisibleEventKind::kObservedAction, 0, 0,
          duel::kNoMaterialIndex});
  auto state = builder.Build();
  const auto observation = state->ObservationTensor(0);
  const auto information = state->InformationStateTensor(0);
  Check(observation.size() == duel::kObservationTensorSize);
  Check(information.size() == duel::kInformationStateTensorSize);
  Check(std::equal(observation.begin(), observation.end(),
                   information.begin()));
  const std::size_t padding_start =
      duel::kObservationTensorSize + duel::kVisibleEventTensorWidth;
  for (std::size_t index = padding_start; index < information.size(); ++index) {
    Check(information[index] == 0);
  }

  const auto action = duel::generated::ParseAction(
      "activate_divinity(divinityId=1,offeringTokenIds=[1,2,3])");
  Check(action.has_value());
  testing::DuelFixtureBuilder arguments_builder(game);
  arguments_builder.AppendVisibleEvent(
      0, {duel::VisibleEventKind::kObservedAction, 0, *action,
          duel::kNoMaterialIndex});
  const auto argument_tensor =
      arguments_builder.Build()->InformationStateTensor(0);
  const std::size_t event_offset = duel::kObservationTensorSize;
  Check(argument_tensor[event_offset] == 1);
  Check(argument_tensor[event_offset + 1] ==
        static_cast<int>(duel::VisibleEventKind::kObservedAction) + 1);
  Check(argument_tensor[event_offset + 2] == 4);
  Check(argument_tensor[event_offset + 3] ==
        static_cast<int>(duel::generated::ActionKind::kActivateDivinity) + 1);
  Check(argument_tensor[event_offset + 4] == 4);
  Check(argument_tensor[event_offset + 5] == 1);
  Check(argument_tensor[event_offset + 6] == 1);
  Check(argument_tensor[event_offset + 7] == 2);
  Check(argument_tensor[event_offset + 8] == 3);
  Check(argument_tensor[event_offset + 9] == 0);

  testing::DuelFixtureBuilder boundary_builder(game);
  for (std::size_t event = 0; event < duel::kMaxVisibleEvents; ++event) {
    boundary_builder.AppendVisibleEvent(
        0, {duel::VisibleEventKind::kPrivateActionOccurred, 1,
            open_spiel::kInvalidAction, duel::kNoMaterialIndex});
  }
  auto boundary = boundary_builder.Build();
  const auto boundary_tensor = boundary->InformationStateTensor(0);
  Check(boundary_tensor.size() == duel::kInformationStateTensorSize);
  const std::size_t last_event =
      duel::kObservationTensorSize +
      (duel::kMaxVisibleEvents - 1) * duel::kVisibleEventTensorWidth;
  Check(boundary_tensor[last_event] == 1);
  Check(Json::parse(boundary->InformationStateString(0))["history"].size() ==
        duel::kMaxVisibleEvents);
}

std::vector<float> ObserverTensor(
    const open_spiel::Game& game, const open_spiel::State& state,
    open_spiel::Player player, open_spiel::IIGObservationType type) {
  auto observer = game.MakeObserver(
      type, open_spiel::GameParametersFromString("single_tensor"));
  open_spiel::Observation observation(game, std::move(observer));
  observation.SetFrom(state, player);
  const auto tensors = observation.tensors();
  Check(tensors.size() == 1);
  return {tensors[0].data().begin(), tensors[0].data().end()};
}

void TerminalProjectionAndSingleTensorObserverAreValid() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  auto state = testing::DuelFixtureBuilder(game).Build();
  Check(state->IsTerminal());
  Check(state->LegalActions().empty());
  Check(state->Returns() == std::vector<double>({0, 0}));
  for (open_spiel::Player player = 0; player < 2; ++player) {
    Check(!state->ObservationString(player).empty());
    Check(!state->InformationStateString(player).empty());
    Check(ObserverTensor(*game, *state, player, open_spiel::kDefaultObsType) ==
          state->ObservationTensor(player));
    Check(ObserverTensor(*game, *state, player,
                         open_spiel::kInfoStateObsType) ==
          state->InformationStateTensor(player));
  }
  testing::DuelFixtureBuilder winner_builder(game);
  winner_builder.SetTerminal({duel::TerminalReason::kMilitary, 1});
  Check(winner_builder.Build()->Returns() == std::vector<double>({-1, 1}));
}

struct ExpectedSpielError {};

void ThrowSpielError(const std::string&) { throw ExpectedSpielError{}; }
void AbortSpielError(const std::string&) { std::abort(); }

void ExpectSpielError(const std::function<void()>& operation) {
  try {
    operation();
  } catch (const ExpectedSpielError&) {
    return;
  }
  Check(false);
}

void DeserializeRejectsMalformedOrMismatchedState() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  const auto valid_state = testing::DuelFixtureBuilder(game).Build();
  const Json valid = Json::parse(valid_state->Serialize());
  open_spiel::SetErrorHandler(ThrowSpielError);

  const auto reject = [&](const std::function<void(Json&)>& mutate) {
    Json invalid = valid;
    mutate(invalid);
    ExpectSpielError([&] { game->DeserializeState(invalid.dump()); });
  };
  ExpectSpielError([&] { game->DeserializeState("not-json"); });
  reject([](Json& json) { json["extra"] = 1; });
  reject([](Json& json) { json["data"]["extra"] = 1; });
  reject([](Json& json) { json.erase("format"); });
  reject([](Json& json) { json["format"] = duel::kStateFormatVersion + 1; });
  reject([](Json& json) { json["format"] = "1"; });
  reject([](Json& json) {
    json["data"]["players"][0][0] =
        std::numeric_limits<std::uint64_t>::max();
  });
  reject([](Json& json) { json["data"]["players"][0][0] = -1; });
  reject([](Json& json) {
    const auto building =
        duel::ToMaterialIndex({duel::MaterialKind::kBuilding, 1});
    Check(building.has_value());
    json["data"]["players"][0][0] = std::numeric_limits<std::int32_t>::max();
    json["data"]["materials"][*building] = Json::array(
        {static_cast<int>(duel::Zone::kDraftPool), 1501, -1, duel::kKnownToBoth,
         static_cast<int>(duel::MaterialFlag::kFaceUp)});
    json["data"]["current"] =
        Json::array({static_cast<int>(duel::NodeKind::kPlayerTurn), 0});
    json["data"]["tracks"][0] = 1;
    json["data"]["terminal"] =
        Json::array({static_cast<int>(duel::TerminalReason::kNone),
                     open_spiel::kInvalidPlayer});
  });
  reject([](Json& json) { json["state_schema_hash"] = "bad"; });
  reject([](Json& json) { json["action_registry_hash"] = "bad"; });
  reject([](Json& json) { json["chance_scope_registry_hash"] = "bad"; });
  reject([](Json& json) { json["material_schema_hash"] = "bad"; });
  reject([](Json& json) {
    auto& materials = json["data"]["materials"];
    materials.erase(materials.end() - 1);
  });
  reject([](Json& json) {
    json["data"]["materials"][0][0] =
        static_cast<int>(duel::Zone::kCount);
  });
  reject([](Json& json) { json["data"]["materials"][0][1] = 40000; });
  reject([](Json& json) { json["data"]["materials"][0][2] = 2; });
  reject([](Json& json) { json["data"]["materials"][0][3] = 4; });
  reject([](Json& json) {
    json["data"]["materials"][0][4] = duel::kAllMaterialFlags + 1;
  });
  reject([](Json& json) { json["data"]["senate_reserve"][0] = 11; });
  reject([](Json& json) {
    json["data"]["current"][0] = static_cast<int>(duel::NodeKind::kCount);
  });
  reject([](Json& json) { json["data"]["current"][1] = 0; });
  reject([](Json& json) {
    json["data"]["current"] = Json::array(
        {static_cast<int>(duel::NodeKind::kAwaitingSetup),
         open_spiel::kTerminalPlayerId});
  });
  reject([](Json& json) {
    json["data"]["current"] = Json::array(
        {static_cast<int>(duel::NodeKind::kAwaitingSetup), 0});
    json["data"]["terminal"] = Json::array(
        {static_cast<int>(duel::TerminalReason::kNone),
         open_spiel::kInvalidPlayer});
  });
  reject([](Json& json) {
    json["data"]["current"] = Json::array(
        {static_cast<int>(duel::NodeKind::kSelectWonder), 0});
    json["data"]["terminal"] = Json::array(
        {static_cast<int>(duel::TerminalReason::kNone),
         open_spiel::kInvalidPlayer});
  });
  reject([](Json& json) {
    json["data"]["current"] = Json::array(
        {static_cast<int>(duel::NodeKind::kChooseProgressToken), 0});
    json["data"]["pending_turn"] = Json::array({0, 0});
    json["data"]["terminal"] = Json::array(
        {static_cast<int>(duel::TerminalReason::kNone),
         open_spiel::kInvalidPlayer});
  });
  reject([](Json& json) {
    json["data"]["current"] = Json::array(
        {static_cast<int>(duel::NodeKind::kPlayerTurn), 0});
    json["data"]["tracks"][0] = 1;
    json["data"]["terminal"] = Json::array(
        {static_cast<int>(duel::TerminalReason::kNone),
         open_spiel::kInvalidPlayer});
  });
  reject([](Json& json) {
    const auto token =
        duel::ToMaterialIndex({duel::MaterialKind::kProgress, 1});
    Check(token.has_value());
    json["data"]["current"] = Json::array(
        {static_cast<int>(duel::NodeKind::kChooseProgressToken), 0});
    json["data"]["pending_turn"] = Json::array({1, 0});
    json["data"]["materials"][*token] = Json::array(
        {static_cast<int>(duel::Zone::kBoard), 0, -1,
         duel::kKnownToBoth,
         static_cast<int>(duel::MaterialFlag::kFaceUp)});
    json["data"]["terminal"] = Json::array(
        {static_cast<int>(duel::TerminalReason::kNone),
         open_spiel::kInvalidPlayer});
  });
  reject([](Json& json) { json["data"]["pending_turn"] = 0; });
  reject([](Json& json) {
    json["data"]["pending_turn"] = Json::array({0});
  });
  reject([](Json& json) {
    json["data"]["pending_turn"] = Json::array({2, 0});
  });
  reject([](Json& json) {
    json["data"]["pending_turn"] = Json::array({0, 2});
  });
  reject([](Json& json) {
    json["data"]["pending_turn"] = Json::array({0, 0});
  });
  reject([](Json& json) {
    json["data"]["current"] = Json::array(
        {static_cast<int>(duel::NodeKind::kRemoveInfluence), 0});
    json["data"]["pending_turn"] = Json::array({0, 0});
    json["data"]["senate_influence"][1][0] = 1;
    json["data"]["senate_reserve"][1] = 11;
    json["data"]["terminal"] =
        Json::array({static_cast<int>(duel::TerminalReason::kNone),
                     open_spiel::kInvalidPlayer});
  });
  const auto set_pending_military = [](Json& json, duel::NodeKind current,
                                       int remaining_steps,
                                       int conflict_position) {
    json["data"]["current"] =
        Json::array({static_cast<int>(current), 0});
    json["data"]["pending_turn"] = Json::array({0, 0});
    json["data"]["pending_military"] =
        Json::array({0, remaining_steps, 1});
    json["data"]["tracks"][1] = 0;
    json["data"]["tracks"][3] = conflict_position;
    json["data"]["terminal"] =
        Json::array({static_cast<int>(duel::TerminalReason::kNone),
                     open_spiel::kInvalidPlayer});
  };
  reject([&](Json& json) {
    set_pending_military(json, duel::NodeKind::kPlaceInfluence, 0, 0);
    json["data"]["tracks"][5][0] =
        static_cast<int>(duel::MilitaryTokenState::kApplied);
  });
  reject([&](Json& json) {
    set_pending_military(json, duel::NodeKind::kRemoveInfluence, 0, 0);
    json["data"]["tracks"][5][1] =
        static_cast<int>(duel::MilitaryTokenState::kApplied);
    json["data"]["senate_influence"][1][0] = 1;
    json["data"]["senate_reserve"][1] = 11;
  });
  reject([&](Json& json) {
    set_pending_military(json, duel::NodeKind::kPlaceInfluence, 1, 3);
    json["data"]["tracks"][5][1] =
        static_cast<int>(duel::MilitaryTokenState::kApplied);
  });
  reject([](Json& json) {
    json["data"].erase("pending_opponent_building_type");
  });
  reject([](Json& json) {
    json["data"]["pending_opponent_building_type"] = -1;
  });
  reject([](Json& json) {
    json["data"]["pending_opponent_building_type"] =
        static_cast<int>(duel::generated::BuildingType::kSenator) + 1;
  });
  reject([](Json& json) {
    json["data"]["pending_opponent_building_type"] =
        static_cast<int>(duel::generated::BuildingType::kBrown);
  });
  reject([](Json& json) {
    json["data"]["pending"] = Json::array();
    for (std::size_t index = 0; index <= duel::kMaxPendingNodes; ++index) {
      json["data"]["pending"].push_back(Json::array(
          {static_cast<int>(duel::NodeKind::kPlayerTurn), 0}));
    }
  });
  reject([](Json& json) {
    const auto first =
        duel::ToMaterialIndex({duel::MaterialKind::kDivinity, 7});
    const auto second =
        duel::ToMaterialIndex({duel::MaterialKind::kDivinity, 8});
    Check(first.has_value());
    Check(second.has_value());
    json["data"]["materials"][*first] = Json::array(
        {static_cast<int>(duel::Zone::kDeck), 32, -1, duel::kKnownToNone, 0});
    json["data"]["materials"][*second] = Json::array(
        {static_cast<int>(duel::Zone::kDeck), 32, -1, duel::kKnownToNone, 0});
  });
  reject([](Json& json) {
    const auto first =
        duel::ToMaterialIndex({duel::MaterialKind::kDivinity, 7});
    const auto second =
        duel::ToMaterialIndex({duel::MaterialKind::kDivinity, 8});
    Check(first.has_value());
    Check(second.has_value());
    json["data"]["materials"][*first] = Json::array(
        {static_cast<int>(duel::Zone::kDeck), 32, -1, duel::kKnownToNone, 0});
    json["data"]["materials"][*second] = Json::array(
        {static_cast<int>(duel::Zone::kDeck), 33, -1, duel::kKnownToNone, 0});
  });
  reject([](Json& json) { json["data"]["tracks"][0] = 4; });
  reject([](Json& json) {
    json["data"]["tracks"][5][0] =
        static_cast<int>(duel::MilitaryTokenState::kCount);
  });
  reject([](Json& json) {
    json["data"]["terminal"][0] =
        static_cast<int>(duel::TerminalReason::kCount);
  });
  reject([](Json& json) {
    json["data"]["terminal"] = Json::array(
        {static_cast<int>(duel::TerminalReason::kNone),
         open_spiel::kInvalidPlayer});
  });
  reject([](Json& json) {
    json["data"]["terminal"] = Json::array(
        {static_cast<int>(duel::TerminalReason::kDraw), 0});
  });
  reject([](Json& json) {
    json["data"]["terminal"] = Json::array(
        {static_cast<int>(duel::TerminalReason::kMilitary),
         open_spiel::kInvalidPlayer});
  });
  reject([](Json& json) {
    json["data"]["senate_influence"][0].erase(
        json["data"]["senate_influence"][0].end() - 1);
  });
  reject([](Json& json) {
    json["open_spiel_history"] = Json::array({Json::array({-5, 0})});
    json["move_number"] = 1;
  });
  reject([](Json& json) {
    json["open_spiel_history"] = Json::array(
        {Json::array({0, duel::generated::kNumDistinctActions})});
    json["move_number"] = 1;
  });
  reject([](Json& json) { json["move_number"] = 1; });
  reject([](Json& json) {
    json["data"]["visible_history"][0] = Json::array(
        {Json::array(
            {static_cast<int>(duel::VisibleEventKind::kPrivateActionOccurred),
             1, 0, duel::kNoMaterialIndex, nullptr})});
  });
  reject([](Json& json) {
    json["data"]["visible_history"][0] = Json::array(
        {Json::array({static_cast<int>(duel::VisibleEventKind::kCount), 1,
                      open_spiel::kInvalidAction,
                      duel::kNoMaterialIndex, nullptr})});
  });
  reject([](Json& json) {
    json["data"]["visible_history"][0] = Json::array({Json::array(
        {static_cast<int>(duel::VisibleEventKind::kObservedAction), 0,
         open_spiel::kInvalidAction, duel::kNoMaterialIndex, nullptr})});
  });
  reject([](Json& json) {
    json["data"]["visible_history"][0] = Json::array({Json::array(
        {static_cast<int>(duel::VisibleEventKind::kObservedAction), 0, 0,
         0, nullptr})});
  });
  reject([](Json& json) {
    json["data"]["visible_history"][0] = Json::array({Json::array(
        {static_cast<int>(duel::VisibleEventKind::kPrivateActionOccurred),
         open_spiel::kChancePlayerId, open_spiel::kInvalidAction,
         duel::kNoMaterialIndex, nullptr})});
  });
  reject([](Json& json) {
    json["data"]["visible_history"][0] = Json::array({Json::array(
        {static_cast<int>(duel::VisibleEventKind::kMaterialDiscovered),
         open_spiel::kChancePlayerId, open_spiel::kInvalidAction,
         duel::kNoMaterialIndex,
         Json::array({static_cast<int>(duel::Zone::kBox), 0, -1, 0})})});
  });
  reject([](Json& json) {
    json["data"]["visible_history"][0] = Json::array({Json::array(
        {static_cast<int>(duel::VisibleEventKind::kMaterialDiscovered),
         open_spiel::kChancePlayerId, 0, 0,
         Json::array({static_cast<int>(duel::Zone::kBox), 0, -1, 0})})});
  });
  reject([](Json& json) {
    json["data"]["visible_history"][0] = Json::array({Json::array(
        {static_cast<int>(duel::VisibleEventKind::kMaterialDiscovered),
         open_spiel::kChancePlayerId, open_spiel::kInvalidAction, 0,
         nullptr})});
  });
  reject([](Json& json) {
    json["data"]["visible_history"][0] = Json::array({Json::array(
        {static_cast<int>(duel::VisibleEventKind::kObservedAction), 0, 0,
         duel::kNoMaterialIndex,
         Json::array({static_cast<int>(duel::Zone::kBox), 0, -1, 0})})});
  });

  testing::DuelFixtureBuilder overflow(game);
  for (std::size_t event = 0; event <= duel::kMaxVisibleEvents; ++event) {
    overflow.AppendVisibleEvent(
        0, {duel::VisibleEventKind::kPrivateActionOccurred, 1,
            open_spiel::kInvalidAction, duel::kNoMaterialIndex});
  }
  ExpectSpielError([&] { overflow.Build(); });
  testing::DuelFixtureBuilder invalid_chance(game);
  invalid_chance.SetOpenSpielHistory({{open_spiel::kChancePlayerId, 25}});
  ExpectSpielError([&] { invalid_chance.Build(); });
  testing::DuelFixtureBuilder premature_chance(game);
  premature_chance.SetOpenSpielHistory({{open_spiel::kChancePlayerId, 0}});
  ExpectSpielError([&] { premature_chance.Build(); });
  open_spiel::SetErrorHandler(AbortSpielError);
}

int main() {
  MaterialRefsUseGeneratedCategoryOffsets();
  OpenSpielMetadataAndTensorSchemasAreExact();
  CloneAndSerializationPreserveIndependentValueState();
  HiddenMaterialIdentityDoesNotLeakThroughProjectionSlots();
  HiddenDecreesPantheonCandidatesAndLockedFlagsStayPrivate();
  CanonicalSerializationRoundTripsEveryRefereeField();
  CloneDeepCopiesVectorsAndMaterialPlacements();
  HiddenAndWonderSpecificKnowledgeRespectsPlayerBoundary();
  VisibleHistoryProvidesPerfectRecallAndRedaction();
  BaseHistoryIsNeverInformationAndWonderEventsCanBePublic();
  TensorsAreFixedWidthAndZeroPadded();
  TerminalProjectionAndSingleTensorObserverAreValid();
  DeserializeRejectsMalformedOrMismatchedState();
}
