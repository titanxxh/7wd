#include <array>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <source_location>
#include <stdexcept>
#include <string>
#include <string_view>

#include "cpp/testing/duel_subgame.h"
#include "open_spiel/spiel.h"
#include "open_spiel/spiel_utils.h"

namespace testing = open_spiel::seven_wonders_duel::testing;

void Check(bool condition,
           std::source_location location = std::source_location::current()) {
  if (!condition) {
    std::fprintf(stderr, "check failed at line %u\n", location.line());
    std::abort();
  }
}

void ThrowSpielError(const std::string& message) {
  throw std::runtime_error(message);
}

void CheckRejected(std::string_view fixture, std::string_view message) {
  try {
    if (fixture.empty()) {
      static_cast<void>(
          open_spiel::LoadGame("seven_wonders_duel_subgame"));
    } else {
      static_cast<void>(open_spiel::LoadGame(
          "seven_wonders_duel_subgame",
          {{"fixture", open_spiel::GameParameter(std::string(fixture))}}));
    }
  } catch (const std::runtime_error& error) {
    Check(std::string_view(error.what()).find(message) !=
          std::string_view::npos);
    return;
  }
  Check(false);
}

int main() {
  struct Fixture {
    std::string_view name;
    std::size_t worlds;
    std::size_t nodes;
  };
  constexpr std::array<Fixture, 4> fixtures{{
      {"age_three_hidden_building", 4, 2509},
      {"private_conspiracy", 11, 14719},
      {"pantheon_private_selection", 2, 2675},
      {"agora_senate_endgame", 11, 683},
  }};

  for (const Fixture& fixture : fixtures) {
    const auto game = open_spiel::LoadGame(
        "seven_wonders_duel_subgame",
        {{"fixture", open_spiel::GameParameter(std::string(fixture.name))}});
    Check(game->GetType().short_name == "seven_wonders_duel_subgame");
    Check(!game->GetType().default_loadable);
    Check(!game->GetType().is_concrete);
    Check(game->GetParameters().at("fixture").string_value() == fixture.name);
    const auto subgame =
        std::dynamic_pointer_cast<const testing::DuelSubgame>(game);
    Check(subgame != nullptr);
    Check(subgame->Worlds().size() == fixture.worlds);
    Check(subgame->CachedNodeCount() == fixture.nodes);
    Check(subgame->ConditionalRoot().starts_with("conditional-root-v1;"));
    Check(game->NewInitialState()->ChanceOutcomes().size() == fixture.worlds);
  }

  open_spiel::SetErrorHandler(ThrowSpielError);
  CheckRejected("", "fixture");
  CheckRejected("unknown", "Unknown Duel subgame fixture");
}
