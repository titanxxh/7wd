#pragma once
// This is the entire encoder boundary. No game, state, hidden-world or RNG
// handle.
#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace arch {
using Info = std::span<const float, 18134>;
using Legal = std::span<const std::int32_t>;
using I = std::int16_t;
using MaterialRow = std::array<float, 24>;
using MaterialTable = std::array<MaterialRow, 184>;
using Row = std::array<float, 48>;
struct Candidate {
  I legal_id, kind, arg1_ref = -1, arg2_ref = -1, arg1_ctx = 0, arg2_ctx = 0,
                    param_code = 0;
  std::array<float, 24> action_feats{};
};
struct View {
  std::array<float, 156> global_cont{};
  std::array<I, 8> global_cat{};
  std::array<Row, 64> entity_feats{};
  std::array<bool, 64> entity_valid{};
  std::array<I, 64> material_ids{};
  std::array<std::array<I, 2>, 64> decree_ids{};
  std::array<std::array<std::int8_t, 64>, 64> edge_type{};
  std::vector<Candidate> actions;
};
const MaterialTable& StaticMaterials();
View EncodeStructuredView(Info information, Legal legal_ids);
}  // namespace arch
