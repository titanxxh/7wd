#ifndef SEVEN_WONDERS_DUEL_CPP_TESTING_DUEL_FIXTURE_BUILDER_H_
#define SEVEN_WONDERS_DUEL_CPP_TESTING_DUEL_FIXTURE_BUILDER_H_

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

  DuelFixtureBuilder& SetCoins(Player player, std::int16_t coins) {
    SPIEL_CHECK_GE(player, 0);
    SPIEL_CHECK_LT(player, 2);
    data_.players[player].coins = coins;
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

  static void SetCoins(DuelState& state, Player player, std::int16_t coins) {
    SPIEL_CHECK_GE(player, 0);
    SPIEL_CHECK_LT(player, 2);
    DuelStateData next = state.data_;
    next.players[player].coins = coins;
    DuelState::ValidateData(next);
    state.data_ = std::move(next);
  }

  static void SetPlacement(DuelState& state, MaterialRef material,
                           MaterialPlacement placement) {
    const auto index = ToMaterialIndex(material);
    SPIEL_CHECK_TRUE(index.has_value());
    DuelStateData next = state.data_;
    next.materials[*index] = placement;
    DuelState::ValidateData(next);
    state.data_ = std::move(next);
  }

  static void AppendVisibleEvent(DuelState& state, Player player,
                                 VisibleEvent event) {
    SPIEL_CHECK_GE(player, 0);
    SPIEL_CHECK_LT(player, 2);
    DuelStateData next = state.data_;
    next.visible_history[player].push_back(event);
    DuelState::ValidateData(next);
    state.data_ = std::move(next);
  }

  static const DuelStateData& Data(const DuelState& state) {
    return state.data_;
  }

 private:
  std::shared_ptr<const Game> game_;
  DuelStateData data_;
  std::vector<State::PlayerAction> history_;
};

}

#endif
