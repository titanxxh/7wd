#pragma once

#include <pybind11/pybind11.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>

#include "cpp/game/seven_wonders_duel.h"

namespace open_spiel::seven_wonders_duel {

void RegisterLadderSearch(pybind11::module_& module);
void RegisterViewerRules(pybind11::module_& module);

// Assign the unknown cards to the first unused slots in projection order.
// Read identities only from the acting player's already-redacted tensor.
inline void CardOrder(const float* observation, std::int64_t* order) {
  constexpr std::size_t count = generated::kMaterialCount;
  std::array<MaterialIndex, count> hidden;
  std::size_t n = 0;
  std::fill_n(order, count, -1);
  for (std::size_t row = 0; row < count; ++row) {
    const int id = static_cast<int>(
        observation[kObservationHeaderWidth + row * kPlacementTensorWidth + 1]);
    if (id == 0) {
      hidden[n++] = row;
    } else {
      if (id < 1 || static_cast<std::size_t>(id) > count || order[id - 1] != -1) {
        throw std::logic_error("invalid visible material");
      }
      order[id - 1] = row;
    }
  }
  std::size_t rank = 0;
  for (std::size_t i = 0; i < count; ++i) {
    if (order[i] < 0) order[i] = hidden[rank++];
  }
}

}  // namespace open_spiel::seven_wonders_duel
