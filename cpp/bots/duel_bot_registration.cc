#include "cpp/bots/duel_bots.h"

#include <memory>
#include <stdexcept>

#include "cpp/game/seven_wonders_duel.h"

namespace open_spiel::seven_wonders_duel {
namespace {

template <typename Strategy>
class DuelBotFactory final : public BotFactory {
 public:
  bool CanPlayGame(const Game& game, Player player) const override {
    return dynamic_cast<const DuelGame*>(&game) != nullptr &&
           (player == 0 || player == 1);
  }

  std::unique_ptr<Bot> Create(std::shared_ptr<const Game> game, Player player,
                              const GameParameters& params) const override {
    // The three-argument LoadBot overload adds the parsed bot name.
    if (!game || !CanPlayGame(*game, player) ||
        params.size() != params.count("name")) {
      throw std::invalid_argument(
          "Duel bots require a Duel game, seat 0 or 1, and no parameters");
    }
    return std::make_unique<Strategy>();
  }
};

REGISTER_SPIEL_BOT("duel_greedy", DuelBotFactory<GreedyBot>);
REGISTER_SPIEL_BOT("duel_one_step", DuelBotFactory<OneStepBot>);

}  // namespace
}  // namespace open_spiel::seven_wonders_duel
