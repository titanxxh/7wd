#include "cpp/bots/duel_bots.h"

#include <memory>
#include <stdexcept>
#include <type_traits>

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
    if (!game || !CanPlayGame(*game, player)) {
      throw std::invalid_argument("Duel bots require a Duel game and seat 0 or 1");
    }
    // The three-argument LoadBot overload adds the parsed bot name.
    const auto arguments = params.size() - params.count("name");
    if constexpr (std::is_same_v<Strategy, TunedGreedyBot>) {
      const auto it = params.find("token");
      if (arguments != 1 || it == params.end() || !it->second.has_string_value()) {
        throw std::invalid_argument("tuned Greedy requires one policy token");
      }
      return std::make_unique<Strategy>(it->second.string_value());
    } else {
      if (arguments != 0) {
        throw std::invalid_argument("fixed Duel bots take no parameters");
      }
      return std::make_unique<Strategy>();
    }
  }
};

REGISTER_SPIEL_BOT("duel_greedy", DuelBotFactory<GreedyBot>);
REGISTER_SPIEL_BOT("duel_one_step", DuelBotFactory<OneStepBot>);
REGISTER_SPIEL_BOT("duel_tuned_greedy", DuelBotFactory<TunedGreedyBot>);
REGISTER_SPIEL_BOT("duel_strategist", DuelBotFactory<StrategistBot>);

}  // namespace
}  // namespace open_spiel::seven_wonders_duel
