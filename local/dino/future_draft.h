#pragma once

#include <algorithm>
#include <random>
#include <vector>

#include "swd_state.h"

namespace board_ai::sevenwondersduel {

// The table only shows card backs in the current layout. DinoBoard groups
// hidden slots by back type, so even its masked state would otherwise give
// away the positions of future senators and temples. Normalize the slots
// before masking and sample a fresh layout in each simulated world.
inline void local_future_draft(core::DuelStateData& data, std::mt19937_64* rng) {
  for (int age = data.tracks.age + 1; age <= 3; ++age) {
    std::vector<std::int16_t*> slots;
    std::vector<std::int16_t> positions;
    for (auto& card : data.materials) {
      if (card.zone != core::Zone::kDraftPool || card.known_to != core::kKnownToNone ||
          core::DecodeDraftPosition(card.position).value().age != age) continue;
      slots.push_back(&card.position);
      positions.push_back(card.position);
    }
    std::sort(positions.begin(), positions.end());
    if (rng) std::shuffle(positions.begin(), positions.end(), *rng);
    for (std::size_t i = 0; i < slots.size(); ++i) *slots[i] = positions[i];
  }
}

}  // namespace board_ai::sevenwondersduel
