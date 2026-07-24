#ifndef SEVEN_WONDERS_DUEL_CPP_TESTING_DUEL_FIXTURE_BUILDER_H_
#define SEVEN_WONDERS_DUEL_CPP_TESTING_DUEL_FIXTURE_BUILDER_H_

#include <algorithm>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "cpp/game/seven_wonders_duel.h"

namespace open_spiel::seven_wonders_duel::testing {

class DuelFixtureBuilder {
 public:
  explicit DuelFixtureBuilder(std::shared_ptr<const Game> game)
      : game_(std::move(game)) {}

  DuelFixtureBuilder& SetPlacement(MaterialRef material,
                                   MaterialPlacement placement) {
    const auto index = ToMaterialIndex(material);
    SPIEL_CHECK_TRUE(index.has_value());
    data_.materials[*index] = placement;
    return *this;
  }

  DuelFixtureBuilder& SetCoins(Player player, std::int32_t coins) {
    SPIEL_CHECK_GE(player, 0);
    SPIEL_CHECK_LT(player, 2);
    data_.players[player].coins = coins;
    return *this;
  }

  DuelFixtureBuilder& SetAstarteCoins(Player player,
                                      std::int32_t astarte_coins) {
    SPIEL_CHECK_GE(player, 0);
    SPIEL_CHECK_LT(player, 2);
    data_.players[player].astarte_coins = astarte_coins;
    return *this;
  }

  DuelFixtureBuilder& SetCurrent(NodeFrame current) {
    data_.current = current;
    return *this;
  }

  DuelFixtureBuilder& SetPending(std::vector<NodeFrame> pending) {
    data_.pending = std::move(pending);
    return *this;
  }

  DuelFixtureBuilder& SetPendingTurn(PendingTurn pending_turn) {
    data_.pending_turn = pending_turn;
    return *this;
  }

  DuelFixtureBuilder& SetSenate(
      Player player, std::array<std::uint8_t, 6> influence,
      std::uint8_t reserve) {
    SPIEL_CHECK_GE(player, 0);
    SPIEL_CHECK_LT(player, 2);
    data_.senate_influence[player] = influence;
    data_.senate_reserve[player] = reserve;
    return *this;
  }

  DuelFixtureBuilder& SetTracks(GlobalTracks tracks) {
    data_.tracks = std::move(tracks);
    return *this;
  }

  DuelFixtureBuilder& SetTerminal(TerminalResult terminal) {
    data_.terminal = terminal;
    return *this;
  }

  DuelFixtureBuilder& AppendVisibleEvent(Player player, VisibleEvent event) {
    SPIEL_CHECK_GE(player, 0);
    SPIEL_CHECK_LT(player, 2);
    data_.visible_history[player].push_back(event);
    return *this;
  }

  DuelFixtureBuilder& SetOpenSpielHistory(
      std::vector<State::PlayerAction> history) {
    history_ = std::move(history);
    return *this;
  }

  std::unique_ptr<DuelState> Build() const {
    return std::unique_ptr<DuelState>(
        new DuelState(game_, data_, history_, history_.size()));
  }

  std::unique_ptr<DuelState> BuildWithChanceLedger() const {
    return std::unique_ptr<DuelState>(new DuelState(
        game_, data_, history_, history_.size(), true));
  }

  static std::unique_ptr<DuelState> NewIsolatedShuffle(
      std::shared_ptr<const Game> game, ChanceScope scope,
      std::vector<MaterialIndex> candidates, bool ledger = true) {
    DuelStateData data;
    auto state = std::unique_ptr<DuelState>(
        new DuelState(std::move(game), data, {}, 0, ledger));
    if (static_cast<std::size_t>(scope) >= kSetupChanceScopeCount) {
      PrepareProgressBoxFixture(*state, candidates);
    }
    if (scope == ChanceScope::kGreatLibraryBox) {
      PrepareGreatLibraryContinuation(*state, 0);
    }
    state->StartShuffle(scope, std::move(candidates), state->data_.current,
                        state->data_.terminal, 0);
    state->InvalidateLegalActions();
    DuelState::ValidateData(state->data_);
    return state;
  }

  static std::unique_ptr<DuelState> NewInitialStateWithChanceLedger(
      std::shared_ptr<const Game> game) {
    return std::unique_ptr<DuelState>(
        new DuelState(std::move(game), true));
  }

  static void StartGreatLibraryShuffle(
      DuelState& state, Player player,
      std::vector<MaterialIndex> candidates) {
    PrepareProgressBoxFixture(state, candidates);
    CheckRuntimeCandidates(state, player, candidates);
    PrepareGreatLibraryContinuation(state, player);
    state.StartShuffle(ChanceScope::kGreatLibraryBox, std::move(candidates),
                       state.data_.current, state.data_.terminal, player);
    state.InvalidateLegalActions();
    DuelState::ValidateData(state.data_);
  }

  static void StartEnkiShuffle(DuelState& state, Player player,
                               std::vector<MaterialIndex> candidates) {
    for (MaterialIndex material : ProgressMaterials()) {
      const MaterialPlacement& placement = state.data_.materials[material];
      if (placement.zone == Zone::kSelection && placement.position > 2800 &&
          placement.position <= 2810) {
        return;
      }
    }
    PrepareProgressBoxFixture(state, candidates);
    CheckRuntimeCandidates(state, player, candidates);
    state.StartShuffle(ChanceScope::kEnkiBox, std::move(candidates),
                       state.data_.current, state.data_.terminal, player);
    state.InvalidateLegalActions();
    DuelState::ValidateData(state.data_);
  }

  static void ResetEnkiProgressTokens(
      DuelState& state, std::vector<MaterialIndex> candidates) {
    for (MaterialIndex material : ProgressMaterials()) {
      MaterialPlacement& placement = state.data_.materials[material];
      if (placement.zone == Zone::kSelection && placement.position > 2800 &&
          placement.position <= 2810) {
        placement = {Zone::kBox, 0, -1, kKnownToNone, 0};
      }
    }
    for (MaterialIndex material : candidates) {
      SPIEL_CHECK_TRUE(IsProgress(material));
      state.data_.materials[material] = {
          Zone::kBox, 0, -1, kKnownToNone, 0};
    }
    state.InvalidateLegalActions();
    DuelState::ValidateData(state.data_);
  }

  static void StartObscurantismShuffle(
      DuelState& state, Player player,
      std::vector<MaterialIndex> candidates) {
    PrepareProgressBoxFixture(state, candidates);
    CheckRuntimeCandidates(state, player, candidates);
    PrepareConspiracyContinuation(state, player, 5,
                                  NodeKind::kLockProgressToken);
    state.StartShuffle(ChanceScope::kObscurantismSelection,
                       std::move(candidates), state.data_.current,
                       state.data_.terminal, player);
    state.InvalidateLegalActions();
    DuelState::ValidateData(state.data_);
  }

  static void StartEspionageShuffle(
      DuelState& state, Player player,
      std::vector<MaterialIndex> candidates) {
    PrepareProgressBoxFixture(state, candidates);
    CheckRuntimeCandidates(state, player, candidates);
    PrepareConspiracyContinuation(
        state, player, 10, NodeKind::kChooseProgressTokenFromBox);
    state.StartShuffle(ChanceScope::kEspionageSelection,
                       std::move(candidates), state.data_.current,
                       state.data_.terminal, player);
    state.InvalidateLegalActions();
    DuelState::ValidateData(state.data_);
  }

  static void SetCoins(DuelState& state, Player player, std::int32_t coins) {
    SPIEL_CHECK_GE(player, 0);
    SPIEL_CHECK_LT(player, 2);
    DuelStateData next = state.data_;
    next.players[player].coins = coins;
    DuelState::ValidateData(next);
    state.data_ = std::move(next);
    state.InvalidateLegalActions();
  }

  static void SetChanceInvocationCount(DuelState& state, ChanceScope scope,
                                       std::uint32_t count) {
    state.data_.chance_invocation_counters[static_cast<std::size_t>(scope)] =
        count;
    state.InvalidateLegalActions();
    DuelState::ValidateData(state.data_);
  }

  static void SetPlacement(DuelState& state, MaterialRef material,
                           MaterialPlacement placement) {
    const auto index = ToMaterialIndex(material);
    SPIEL_CHECK_TRUE(index.has_value());
    DuelStateData next = state.data_;
    next.materials[*index] = placement;
    DuelState::ValidateData(next);
    state.data_ = std::move(next);
    state.InvalidateLegalActions();
  }

  static void AppendVisibleEvent(DuelState& state, Player player,
                                 VisibleEvent event) {
    SPIEL_CHECK_GE(player, 0);
    SPIEL_CHECK_LT(player, 2);
    DuelStateData next = state.data_;
    next.visible_history[player].push_back(event);
    DuelState::ValidateData(next);
    state.data_ = std::move(next);
    state.InvalidateLegalActions();
  }

  static const DuelStateData& Data(const DuelState& state) {
    return state.data_;
  }

 private:
  static std::vector<MaterialIndex> ProgressMaterials() {
    std::vector<MaterialIndex> materials;
    for (std::int16_t id = 1; id <= 15; ++id) {
      const auto material = ToMaterialIndex({MaterialKind::kProgress, id});
      SPIEL_CHECK_TRUE(material.has_value());
      materials.push_back(*material);
    }
    return materials;
  }

  static bool IsProgress(MaterialIndex material) {
    const auto ref = ToMaterialRef(material);
    return ref.has_value() && ref->kind == MaterialKind::kProgress;
  }

  static void PrepareGreatLibraryContinuation(DuelState& state,
                                              Player player) {
    const auto wonder = ToMaterialIndex({MaterialKind::kWonder, 6});
    SPIEL_CHECK_TRUE(wonder.has_value());
    state.data_.materials[*wonder] = {
        Zone::kPlayerArea, 6, static_cast<std::int8_t>(player), kKnownToBoth,
        static_cast<MaterialFlags>(MaterialFlag::kFaceUp) |
            static_cast<MaterialFlags>(MaterialFlag::kConstructed)};
    state.data_.pending.clear();
    state.data_.pending_turn = PendingTurn{player, false};
    state.data_.current = {NodeKind::kChooseProgressTokenFromBox, player,
                           MaterialNodeSource(*wonder)};
    state.data_.terminal = {TerminalReason::kNone, kInvalidPlayer};
  }

  static void PrepareConspiracyContinuation(DuelState& state, Player player,
                                             std::int16_t id,
                                             NodeKind kind) {
    const auto conspiracy =
        ToMaterialIndex({MaterialKind::kConspiracy, id});
    SPIEL_CHECK_TRUE(conspiracy.has_value());
    state.data_.materials[*conspiracy] = {
        Zone::kPlayerArea, id, static_cast<std::int8_t>(player), kKnownToBoth,
        static_cast<MaterialFlags>(MaterialFlag::kFaceUp) |
            static_cast<MaterialFlags>(MaterialFlag::kTriggered)};
    state.data_.pending.clear();
    state.data_.pending_turn = PendingTurn{player, false};
    state.data_.current = {kind, player, MaterialNodeSource(*conspiracy)};
    state.data_.terminal = {TerminalReason::kNone, kInvalidPlayer};
  }

  static void PrepareProgressBoxFixture(
      DuelState& state, const std::vector<MaterialIndex>& candidates) {
    for (MaterialIndex material : ProgressMaterials()) {
      MaterialPlacement& placement = state.data_.materials[material];
      if (std::find(candidates.begin(), candidates.end(), material) !=
          candidates.end()) {
        placement = {Zone::kBox, 0, -1, kKnownToNone, 0};
      } else if (placement.zone == Zone::kBox) {
        placement = {Zone::kBoard, 0, -1, kKnownToBoth,
                     static_cast<MaterialFlags>(MaterialFlag::kFaceUp)};
      }
    }
  }

  static void CheckRuntimeCandidates(
      const DuelState& state, Player player,
      const std::vector<MaterialIndex>& candidates) {
    SPIEL_CHECK_GE(player, 0);
    SPIEL_CHECK_LT(player, 2);
    SPIEL_CHECK_LE(candidates.size(), 10);
    std::vector<MaterialIndex> sorted = candidates;
    std::sort(sorted.begin(), sorted.end());
    SPIEL_CHECK_TRUE(std::adjacent_find(sorted.begin(), sorted.end()) ==
                     sorted.end());
    for (MaterialIndex material : candidates) {
      SPIEL_CHECK_TRUE(IsProgress(material));
      SPIEL_CHECK_TRUE(state.data_.materials[material].zone == Zone::kBox);
    }
  }

  std::shared_ptr<const Game> game_;
  DuelStateData data_;
  std::vector<State::PlayerAction> history_;
};

}

#endif
