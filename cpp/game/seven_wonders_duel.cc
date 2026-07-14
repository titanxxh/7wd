#include <memory>

#include "cpp/generated/action_registry.h"
#include "open_spiel/spiel.h"
#include "open_spiel/spiel_utils.h"

namespace open_spiel::seven_wonders_duel {
namespace {

const GameType kGameType{
    "seven_wonders_duel",
    "7 Wonders Duel",
    GameType::Dynamics::kSequential,
    GameType::ChanceMode::kExplicitStochastic,
    GameType::Information::kImperfectInformation,
    GameType::Utility::kZeroSum,
    GameType::RewardModel::kTerminal,
    2,
    2,
    true,
    true,
    true,
    true,
    {}};

class SevenWondersDuelGame final : public Game {
 public:
  explicit SevenWondersDuelGame(const GameParameters& params)
      : Game(kGameType, params) {}

  int NumDistinctActions() const override {
    return generated::kNumDistinctActions;
  }
  std::unique_ptr<State> NewInitialState() const override {
    SpielFatalError("7 Wonders Duel rules are not implemented yet");
  }
  int NumPlayers() const override { return 2; }
  double MinUtility() const override { return -1; }
  double MaxUtility() const override { return 1; }
  absl::optional<double> UtilitySum() const override { return 0; }
  int MaxGameLength() const override { return 0; }
};

std::shared_ptr<const Game> Factory(const GameParameters& params) {
  return std::make_shared<const SevenWondersDuelGame>(params);
}

REGISTER_SPIEL_GAME(kGameType, Factory);

}
}
