#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <initializer_list>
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

open_spiel::Action Action(
    generated::ActionKind kind,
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
  static_assert(duel::kStateFormatVersion == 11);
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

void NodeSourcesUseOneClosedNumericDomain() {
  const auto first_material = *duel::ToMaterialIndex(
      {duel::MaterialKind::kWonder, 1});
  const auto last_material = *duel::ToMaterialIndex(
      {duel::MaterialKind::kOffering, 3});
  Check(duel::MaterialNodeSource(first_material) == 1);
  Check(duel::MaterialNodeSource(last_material) ==
        duel::generated::kMaterialCount);
  Check(duel::DecodeMaterialNodeSource(
            duel::MaterialNodeSource(first_material)) == first_material);
  Check(duel::DecodeMaterialNodeSource(
            duel::MaterialNodeSource(last_material)) == last_material);
  Check(!duel::DecodeMaterialNodeSource(duel::kNoNodeSource));
  Check(!duel::DecodeMaterialNodeSource(
      duel::MilitaryTokenNodeSource(0)));

  Check(duel::MilitaryTokenNodeSource(0) ==
        duel::generated::kMaterialCount + 1);
  Check(duel::MilitaryTokenNodeSource(3) == duel::kMaxNodeSource);
  Check(duel::DecodeMilitaryTokenNodeSource(
            duel::MilitaryTokenNodeSource(0)) == 0);
  Check(duel::DecodeMilitaryTokenNodeSource(
            duel::MilitaryTokenNodeSource(3)) == 3);
  Check(!duel::DecodeMilitaryTokenNodeSource(duel::kNoNodeSource));
  Check(!duel::DecodeMilitaryTokenNodeSource(
      duel::MaterialNodeSource(last_material)));
  Check(duel::NodeFrame{}.source == duel::kNoNodeSource);
}

void OpenSpielMetadataAndTensorSchemasAreExact() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  Check(game->MaxGameLength() == 512);
  Check(game->MaxChanceNodesInHistory() == 512);
  Check(game->MaxHistoryLength() == 1024);
  Check(game->MaxChanceOutcomes() == duel::kMaxChanceOutcomes);
  Check(game->NumDistinctActions() == 4512);
  Check(duel::kInternalPaymentActionRegistrySha256 ==
        "abc0294c4de231dedd15db961024afe17f710ecd05cac285167a1f99eb4e5232");
  Check(duel::kGameActionRegistrySha256 ==
        "9bc81570c4362c352d2e6a39c7174bdbfc3b0b2d5213cdcaec062fcc388751f3");
  Check(duel::kObservationHeaderWidth == 138);
  Check(duel::kObservationTensorSize == 1236);
  Check(duel::kInformationStateTensorSize == 18134);
  Check(duel::kStateSchemaSha256 ==
        "9682e9b504750786d15fa744f4b53d0914034bc915485941c7264d01d9fc67ef");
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

void RefereeProjectionIncludesResourcesScienceAndScoreCategories() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  testing::DuelFixtureBuilder builder(game);
  builder
      .SetCoins(0, 11)
      .SetPlacement(
          {duel::MaterialKind::kBuilding, 1},
          {duel::Zone::kPlayerArea, 1, 0, duel::kKnownToBoth,
           Flags({duel::MaterialFlag::kFaceUp,
                  duel::MaterialFlag::kConstructed})})
      .SetPlacement(
          {duel::MaterialKind::kBuilding, 13},
          {duel::Zone::kPlayerArea, 13, 0, duel::kKnownToBoth,
           Flags({duel::MaterialFlag::kFaceUp,
                  duel::MaterialFlag::kConstructed})})
      .SetPlacement(
          {duel::MaterialKind::kBuilding, 21},
          {duel::Zone::kPlayerArea, 21, 0, duel::kKnownToBoth,
           Flags({duel::MaterialFlag::kFaceUp,
                  duel::MaterialFlag::kConstructed})})
      .SetPlacement(
          {duel::MaterialKind::kWonder, 1},
          {duel::Zone::kPlayerArea, 1, 0, duel::kKnownToBoth,
           Flags({duel::MaterialFlag::kFaceUp,
                  duel::MaterialFlag::kConstructed})})
      .SetPlacement(
          {duel::MaterialKind::kProgress, 1},
          {duel::Zone::kPlayerArea, 1, 0, duel::kKnownToBoth,
           Flags({duel::MaterialFlag::kFaceUp})});
  auto state = builder.Build();
  const Json serialized = Json::parse(state->Serialize());
  const Json expected = {
      {"produced_resources", Json::array({0, 1, 0, 0, 0})},
      {"science_symbols", 1},
      {"score_categories",
       Json::array({3, 0, 0, 0, 0, 9, 4, 3, 0, 0})},
      {"score_total", 19},
  };
  Check(serialized["data"]["referee_players"][0] == expected);
  Check(Json::parse(state->ObservationString(0))["referee_players"][0] ==
        expected);
  Check(Json::parse(state->ObservationString(1))["referee_players"][0] ==
        expected);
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
  const auto wonder14 = *duel::ToMaterialIndex(
      {duel::MaterialKind::kWonder, 14});
  const duel::NodeSource wonder14_source =
      duel::MaterialNodeSource(wonder14);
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
      .SetCurrent({duel::NodeKind::kPlaceInfluence, 1, wonder14_source})
      .SetCoins(0, 23)
      .SetCoins(1, 5)
      .SetPlacement(
          {duel::MaterialKind::kWonder, 14},
          {duel::Zone::kPlayerArea, 14, 1, duel::kKnownToBoth,
           Flags({duel::MaterialFlag::kFaceUp})})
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
  Check(canonical["action_registry_hash"] ==
        duel::kGameActionRegistrySha256);
  Check(canonical.contains("chance_scope_registry_hash"));
  Check(canonical.contains("data"));
  Check(canonical.contains("format"));
  Check(canonical.contains("material_schema_hash"));
  Check(canonical.contains("move_number"));
  Check(canonical.contains("open_spiel_history"));
  Check(canonical.contains("state_schema_hash"));
  Check(canonical["format"] == duel::kStateFormatVersion);
  Check(canonical["data"]["current"].size() == 3);
  Check(canonical["data"]["current"][2] == wonder14_source);
  Check(canonical["data"]["pending"][0].size() == 3);
  Check(canonical["data"]["pending"][0][2] == duel::kNoNodeSource);
  Check(!canonical["data"].contains("pending_military"));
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
      .SetCurrent(
          {duel::NodeKind::kPlaceInfluence, 1, wonder14_source})
      .SetTracks(tracks)
      .SetSenate(1, {0, 4, 1, 2, 0, 3}, 2)
      .SetSenate(0, {2, 1, 3, 0, 2, 1}, 3)
      .SetPending({{duel::NodeKind::kSelectWonder, 1}})
      .SetPlacement(
          {duel::MaterialKind::kWonder, 14},
          {duel::Zone::kPlayerArea, 14, 1, duel::kKnownToBoth,
           Flags({duel::MaterialFlag::kFaceUp})})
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
  Check(state->Terminal() ==
        duel::TerminalResult{duel::TerminalReason::kDraw,
                             open_spiel::kInvalidPlayer});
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
  auto winner = winner_builder.Build();
  Check(winner->Returns() == std::vector<double>({-1, 1}));
  Check(winner->Terminal() ==
        duel::TerminalResult{duel::TerminalReason::kMilitary, 1});
}

struct ExpectedSpielError {};

void ThrowSpielError(const std::string&) { throw ExpectedSpielError{}; }
void AbortSpielError(const std::string&) { std::abort(); }

void ExpectSpielError(
    const std::function<void()>& operation,
    std::source_location location = std::source_location::current()) {
  try {
    operation();
  } catch (const ExpectedSpielError&) {
    return;
  }
  Check(false, location);
}

void MilitaryPendingFramesHaveStrictStateBoundaries() {
  static_assert(duel::kMaxPendingNodes == 32);
  static_assert(duel::kMaxPendingNodes >= 10);
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  const auto material = [](duel::MaterialKind kind, std::int16_t id) {
    const auto index = duel::ToMaterialIndex({kind, id});
    Check(index.has_value());
    return *index;
  };
  const auto material_source = [&](duel::MaterialKind kind,
                                   std::int16_t id) {
    return duel::MaterialNodeSource(material(kind, id));
  };
  const duel::NodeSource conspiracy7 =
      material_source(duel::MaterialKind::kConspiracy, 7);
  const duel::NodeSource building48 =
      material_source(duel::MaterialKind::kBuilding, 48);
  const duel::NodeSource decree9 =
      material_source(duel::MaterialKind::kDecree, 9);
  const duel::NodeSource token3 = duel::MilitaryTokenNodeSource(3);
  duel::GlobalTracks tracks;
  tracks.age = 3;
  tracks.game_start_player = 0;
  tracks.age_start_player = 0;
  tracks.conflict_position = 5;
  tracks.military_tokens[2] = duel::MilitaryTokenState::kApplied;
  testing::DuelFixtureBuilder builder(game);
  builder
      .SetCurrent({duel::NodeKind::kTriggerPreparedConspiracy, 0})
      .SetPending({{duel::NodeKind::kPlayerTurn, 0}})
      .SetPlacement(
          {duel::MaterialKind::kConspiracy, 7},
          {duel::Zone::kPlayerArea, 7, 0, duel::KnownToPlayer(0),
           Flags({duel::MaterialFlag::kPrepared})})
      .SetPlacement(
          {duel::MaterialKind::kBuilding, 91},
          {duel::Zone::kConspiracyFoundation, 7, 0, duel::kKnownToBoth,
           Flags({duel::MaterialFlag::kFaceUp})})
      .SetPlacement(
          {duel::MaterialKind::kBuilding, 48},
          {duel::Zone::kDraftPool, 3106, -1, duel::kKnownToBoth,
           Flags({duel::MaterialFlag::kFaceUp})})
      .SetPlacement(
          {duel::MaterialKind::kBuilding, 74},
          {duel::Zone::kDraftPool, 3108, -1, duel::kKnownToBoth,
           Flags({duel::MaterialFlag::kFaceUp})})
      .SetPlacement(
          {duel::MaterialKind::kDecree, 9},
          {duel::Zone::kBoard, 11, -1, duel::kKnownToBoth,
           Flags({duel::MaterialFlag::kFaceUp})})
      .SetCoins(0, 20)
      .SetCoins(1, 20)
      .SetSenate(0, {1, 1, 0, 0, 0, 0}, 10)
      .SetSenate(1, {2, 0, 0, 0, 0, 0}, 10)
      .SetTracks(tracks)
      .SetTerminal({duel::TerminalReason::kNone, open_spiel::kInvalidPlayer});
  auto state = builder.Build();
  state->ApplyAction(
      Action(generated::ActionKind::kTriggerConspiracy, {7}));
  Check(testing::DuelFixtureBuilder::Data(*state).current ==
        duel::NodeFrame{duel::NodeKind::kConstructLastRowBuilding, 0,
                        conspiracy7});
  state->ApplyAction(
      Action(generated::ActionKind::kConstructBuilding, {48}));
  const std::vector<duel::NodeFrame> deepest_pending{
      {duel::NodeKind::kPlayerTurn, 0},
      {duel::NodeKind::kRevealDraftAfterConspiracyDiscard, 0, conspiracy7},
      {duel::NodeKind::kCheckImmediateTerminal, 0, building48},
      {duel::NodeKind::kEndMilitaryBatch, 0, building48},
      {duel::NodeKind::kResolveMilitaryStep, 0, building48},
      {duel::NodeKind::kResolveMilitaryStep, 0, building48},
      {duel::NodeKind::kMoveInfluence, 0, token3}};
  Check(testing::DuelFixtureBuilder::Data(*state).current ==
        duel::NodeFrame{duel::NodeKind::kRemoveInfluence, 0, token3});
  Check(testing::DuelFixtureBuilder::Data(*state).pending == deepest_pending);
  Check(testing::DuelFixtureBuilder::Data(*state).tracks.conflict_position ==
        6);
  const Json serialized = Json::parse(state->Serialize());
  Check(serialized["data"]["current"] ==
        Json::array({static_cast<int>(duel::NodeKind::kRemoveInfluence), 0,
                     token3}));
  Check(Json::parse(state->ObservationString(0))["current"] ==
        serialized["data"]["current"]);
  Check(state->ObservationTensor(0)[5] == token3);
  Check(testing::DuelFixtureBuilder::Data(*state).pending.size() == 7);

  auto clone_base = state->Clone();
  auto* clone = dynamic_cast<duel::DuelState*>(clone_base.get());
  Check(clone != nullptr);
  auto restored_base = game->DeserializeState(state->Serialize());
  auto* restored = dynamic_cast<duel::DuelState*>(restored_base.get());
  Check(restored != nullptr);
  Check(clone->Serialize() == state->Serialize());
  Check(restored->Serialize() == state->Serialize());
  for (open_spiel::Player player = 0; player < 2; ++player) {
    CheckPlayerViewsEqual(*state, *clone, player);
    CheckPlayerViewsEqual(*state, *restored, player);
  }

  const Json valid = Json::parse(state->Serialize());
  Json paused_on_token = valid;
  Json& paused_pending = paused_on_token["data"]["pending"];
  paused_pending.erase(paused_pending.begin() + 4);
  paused_pending.erase(paused_pending.begin() + 4);
  Check(game->DeserializeState(paused_on_token.dump()) != nullptr);

  auto nested_base = state->Clone();
  auto* nested = dynamic_cast<duel::DuelState*>(nested_base.get());
  Check(nested != nullptr);
  nested->ApplyAction(
      Action(generated::ActionKind::kRemoveInfluence, {1}));
  const auto& nested_data = testing::DuelFixtureBuilder::Data(*nested);
  Check(nested_data.tracks.conflict_position == 7);
  Check(nested_data.current ==
        duel::NodeFrame{duel::NodeKind::kMoveInfluence, 0, token3});
  Check(nested_data.pending.size() == 6);
  Check(game->DeserializeState(nested->Serialize())->Serialize() ==
        nested->Serialize());

  open_spiel::SetErrorHandler(ThrowSpielError);
  const auto reject = [&](const std::function<void(Json&)>& mutate,
                          std::source_location location =
                              std::source_location::current()) {
    Json invalid = valid;
    mutate(invalid);
    ExpectSpielError([&] { game->DeserializeState(invalid.dump()); },
                     location);
  };
  reject([](Json& json) {
    json["data"]["current"][2] = duel::kMaxNodeSource + 1;
  });
  reject([](Json& json) {
    json["data"]["current"][2] = duel::MilitaryTokenNodeSource(0);
  });
  reject([](Json& json) {
    json["data"]["tracks"][5][0] =
        static_cast<int>(duel::MilitaryTokenState::kApplied);
    json["data"]["current"][2] = duel::MilitaryTokenNodeSource(0);
    json["data"]["pending"].back()[2] =
        duel::MilitaryTokenNodeSource(0);
  });
  reject([decree9](Json& json) {
    Json& pending = json["data"]["pending"];
    pending.erase(pending.begin() + 5);
    json["data"]["current"][1] = 1;
    for (std::size_t index = 2; index < pending.size(); ++index) {
      pending[index][1] = 1;
    }
    for (std::size_t index = 2; index <= 4; ++index) {
      pending[index][2] = decree9;
    }
  });
  reject([building48](Json& json) {
    const auto material = duel::DecodeMaterialNodeSource(building48);
    Check(material.has_value());
    json["data"]["materials"][*material][3] = duel::KnownToPlayer(0);
  });
  reject([](Json& json) {
    json["data"]["pending"].insert(
        json["data"]["pending"].begin(),
        Json::array({static_cast<int>(duel::NodeKind::kSenateActionsRight), 0}));
  });
  for (duel::NodeKind kind :
       {duel::NodeKind::kResolveMilitaryStep,
        duel::NodeKind::kEndMilitaryBatch,
        duel::NodeKind::kCheckImmediateTerminal,
        duel::NodeKind::kRevealDraftAfterConspiracyDiscard}) {
    reject([kind](Json& json) {
      json["data"]["current"][0] = static_cast<int>(kind);
    });
  }
  reject([](Json& json) {
    json["data"]["pending"].erase(json["data"]["pending"].begin() + 2);
  });
  reject([](Json& json) {
    json["data"]["pending"].erase(json["data"]["pending"].begin() + 3);
  });
  reject([](Json& json) { json["data"]["pending"].back()[1] = 1; });
  reject([decree9](Json& json) {
    json["data"]["pending"][2][2] = decree9;
  });
  reject([](Json& json) {
    Json check = json["data"]["pending"][2];
    json["data"]["pending"][2] = json["data"]["pending"][3];
    json["data"]["pending"][3] = std::move(check);
  });
  reject([decree9](Json& json) {
    json["data"]["pending"][4][2] = decree9;
  });
  reject([](Json& json) {
    Json& pending = json["data"]["pending"];
    pending.insert(pending.begin() + 6, pending[5]);
  });
  reject([](Json& json) {
    Json& pending = json["data"]["pending"];
    pending.push_back(pending.back());
  });
  reject([](Json& json) {
    Json& pending = json["data"]["pending"];
    Json check = pending[2];
    Json end = pending[3];
    Json step_one = pending[4];
    Json step_two = pending[5];
    pending.insert(pending.begin() + 6, std::move(check));
    pending.insert(pending.begin() + 7, std::move(end));
    pending.insert(pending.begin() + 8, std::move(step_one));
    pending.insert(pending.begin() + 9, std::move(step_two));
  });
  Json invalid_empty_batch = paused_on_token;
  invalid_empty_batch["data"]["pending"].erase(
      invalid_empty_batch["data"]["pending"].end() - 1);
  invalid_empty_batch["data"]["current"] = Json::array(
      {static_cast<int>(duel::NodeKind::kMoveInfluence), 0, conspiracy7});
  ExpectSpielError([&] {
    game->DeserializeState(invalid_empty_batch.dump());
  });
  for (duel::NodeKind kind :
       {duel::NodeKind::kPlaceInfluenceForced,
        duel::NodeKind::kMoveInfluence, duel::NodeKind::kRemoveInfluence}) {
    reject([kind](Json& json) {
      json["data"]["current"] =
          Json::array({static_cast<int>(kind), 0, duel::kNoNodeSource});
    });
  }
  reject([](Json& json) {
    json["data"]["tracks"][5][3] =
        static_cast<int>(duel::MilitaryTokenState::kAvailable);
  });
  reject([](Json& json) {
    json["data"]["current"][0] =
        static_cast<int>(duel::NodeKind::kPlaceInfluenceForced);
  });
  Json too_deep = valid;
  Json& too_deep_pending = too_deep["data"]["pending"];
  while (too_deep_pending.size() <= duel::kMaxPendingNodes) {
    too_deep_pending.push_back(too_deep_pending.front());
  }
  ExpectSpielError([&] { game->DeserializeState(too_deep.dump()); });
  open_spiel::SetErrorHandler(AbortSpielError);
}

void CoercionCannotPreloadProgressRewardsBeforeSwap() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  const auto material = [](duel::MaterialKind kind, std::int16_t id) {
    const auto index = duel::ToMaterialIndex({kind, id});
    Check(index.has_value());
    return *index;
  };
  const duel::NodeSource source = duel::MaterialNodeSource(
      material(duel::MaterialKind::kConspiracy, 14));
  const duel::MaterialFlags constructed =
      static_cast<duel::MaterialFlags>(duel::MaterialFlag::kFaceUp) |
      static_cast<duel::MaterialFlags>(duel::MaterialFlag::kConstructed);
  const duel::MaterialFlags triggered =
      static_cast<duel::MaterialFlags>(duel::MaterialFlag::kFaceUp) |
      static_cast<duel::MaterialFlags>(duel::MaterialFlag::kTriggered);
  testing::DuelFixtureBuilder builder(game);
  builder
      .SetCurrent({duel::NodeKind::kSwapBuilding, 0, source})
      .SetPending({{duel::NodeKind::kMoveInfluence, 0, source}})
      .SetPendingTurn({0, false})
      .SetPlacement({duel::MaterialKind::kConspiracy, 14},
                    {duel::Zone::kPlayerArea, 14, 0, duel::kKnownToBoth,
                     triggered})
      .SetPlacement({duel::MaterialKind::kBuilding, 21},
                    {duel::Zone::kPlayerArea, 21, 0, duel::kKnownToBoth,
                     constructed})
      .SetPlacement({duel::MaterialKind::kBuilding, 42},
                    {duel::Zone::kPlayerArea, 42, 1, duel::kKnownToBoth,
                     constructed})
      .SetPlacement({duel::MaterialKind::kProgress, 1},
                    {duel::Zone::kBoard, 1, -1, duel::kKnownToBoth,
                     static_cast<duel::MaterialFlags>(
                         duel::MaterialFlag::kFaceUp)})
      .SetTerminal(
          {duel::TerminalReason::kNone, open_spiel::kInvalidPlayer});
  const Json valid = Json::parse(builder.Build()->Serialize());
  Check(game->DeserializeState(valid.dump()) != nullptr);
  Json invalid = valid;
  invalid["data"]["pending"].push_back(Json::array(
      {static_cast<int>(duel::NodeKind::kChooseProgressToken), 0, source}));
  open_spiel::SetErrorHandler(ThrowSpielError);
  ExpectSpielError([&] { game->DeserializeState(invalid.dump()); });
  open_spiel::SetErrorHandler(AbortSpielError);
}

void StaleConspiraciesDoNotOverrideCurrentNodeSources() {
  auto game = open_spiel::LoadGame("seven_wonders_duel");
  const auto material = [](duel::MaterialKind kind, std::int16_t id) {
    const auto index = duel::ToMaterialIndex({kind, id});
    Check(index.has_value());
    return *index;
  };
  const auto source = [&](duel::MaterialKind kind, std::int16_t id) {
    return duel::MaterialNodeSource(material(kind, id));
  };
  const duel::MaterialFlags public_effect =
      Flags({duel::MaterialFlag::kFaceUp});
  const duel::MaterialFlags triggered =
      Flags({duel::MaterialFlag::kFaceUp,
             duel::MaterialFlag::kTriggered});

  testing::DuelFixtureBuilder ra_builder(game);
  ra_builder
      .SetCurrent({duel::NodeKind::kTakeUnconstructedWonder, 0,
                   source(duel::MaterialKind::kDivinity, 12)})
      .SetPendingTurn({0, false})
      .SetPlacement(
          {duel::MaterialKind::kDivinity, 12},
          {duel::Zone::kPlayerArea, 12, 0, duel::kKnownToBoth,
           public_effect})
      .SetPlacement(
          {duel::MaterialKind::kConspiracy, 1},
          {duel::Zone::kPlayerArea, 1, 0, duel::kKnownToBoth, triggered})
      .SetPlacement(
          {duel::MaterialKind::kWonder, 1},
          {duel::Zone::kPlayerArea, 1, 1, duel::kKnownToBoth,
           public_effect})
      .SetTerminal(
          {duel::TerminalReason::kNone, open_spiel::kInvalidPlayer});
  const Json ra = Json::parse(ra_builder.Build()->Serialize());
  Check(game->DeserializeState(ra.dump()) != nullptr);

  testing::DuelFixtureBuilder baal_builder(game);
  baal_builder
      .SetCurrent({duel::NodeKind::kTakeBuilding, 0,
                   source(duel::MaterialKind::kDivinity, 5)})
      .SetPendingTurn({0, false})
      .SetPlacement(
          {duel::MaterialKind::kDivinity, 5},
          {duel::Zone::kPlayerArea, 5, 0, duel::kKnownToBoth,
           public_effect})
      .SetPlacement(
          {duel::MaterialKind::kConspiracy, 13},
          {duel::Zone::kPlayerArea, 13, 0, duel::kKnownToBoth, triggered})
      .SetPlacement(
          {duel::MaterialKind::kBuilding, 1},
          {duel::Zone::kPlayerArea, 1, 1, duel::kKnownToBoth,
           Flags({duel::MaterialFlag::kFaceUp,
                  duel::MaterialFlag::kConstructed})})
      .SetTerminal(
          {duel::TerminalReason::kNone, open_spiel::kInvalidPlayer});
  const Json baal = Json::parse(baal_builder.Build()->Serialize());
  Check(game->DeserializeState(baal.dump()) != nullptr);

  open_spiel::SetErrorHandler(ThrowSpielError);
  Json invalid_ra = ra;
  invalid_ra["data"]["current"][2] =
      source(duel::MaterialKind::kConspiracy, 1);
  ExpectSpielError([&] { game->DeserializeState(invalid_ra.dump()); });
  Json invalid_baal = baal;
  invalid_baal["data"]["current"][2] =
      source(duel::MaterialKind::kDivinity, 12);
  ExpectSpielError([&] { game->DeserializeState(invalid_baal.dump()); });
  open_spiel::SetErrorHandler(AbortSpielError);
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
  reject([](Json& json) {
    json["data"]["current"][2] = duel::kMaxNodeSource + 1;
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
    json["data"]["terminal"] =
        Json::array({static_cast<int>(duel::TerminalReason::kNone),
                     open_spiel::kInvalidPlayer});
  });
  reject([](Json& json) { json["data"]["pending_military"] = nullptr; });
  reject([](Json& json) {
    json["data"]["pending"] = Json::array({Json::array(
        {static_cast<int>(duel::NodeKind::kResolveMilitaryStep), 2})});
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
        {Json::array({0, duel::kNumDistinctActions})});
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
  NodeSourcesUseOneClosedNumericDomain();
  OpenSpielMetadataAndTensorSchemasAreExact();
  RefereeProjectionIncludesResourcesScienceAndScoreCategories();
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
  MilitaryPendingFramesHaveStrictStateBoundaries();
  CoercionCannotPreloadProgressRewardsBeforeSwap();
  StaleConspiraciesDoNotOverrideCurrentNodeSources();
  DeserializeRejectsMalformedOrMismatchedState();
}
