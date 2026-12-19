// Read-only rule calculations for offline diagnostic probes. This interface
// cannot receive a referee state, an event history, a label or a model.
#include "cpp/ai/duel_ladder.h"

#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "cpp/game/duel_rules.h"

namespace open_spiel::seven_wonders_duel {
namespace {
namespace py = pybind11;
using Prefix = py::array_t<float, py::array::c_style | py::array::forcecast>;

int Integer(float x, int low, int high) {
  if (!(x >= low && x <= high) || std::trunc(x) != x) {
    throw std::invalid_argument("invalid projected rule input");
  }
  return static_cast<int>(x);
}

bool Has(const MaterialPlacement& m, MaterialFlag flag) {
  return (m.flags & static_cast<MaterialFlags>(flag)) != 0;
}

// Unknown components stay in the default box. Only visible buildings,
// wonders, tokens and decrees may participate in a quote or current score.
// Unidentified draft blockers are handled geometrically in the Python probe.
DuelStateData Visible(const Prefix& prefix) {
  if (prefix.ndim() != 1 || prefix.size() != kObservationTensorSize) {
    throw std::invalid_argument("expected one observation prefix");
  }
  const float* x = prefix.data();
  if (x[0] != 1 || x[1] != kStateFormatVersion || x[12] != 1) {
    throw std::invalid_argument("expected a nonterminal Duel observation");
  }
  DuelStateData d;
  // A default TerminalResult is a draw, which would prematurely add the
  // coins, guilds and other end-of-game bonuses to the current points.
  d.terminal = {TerminalReason::kNone, kInvalidPlayer};
  const auto viewer = Integer(x[2], 1, 2) - 1;
  d.tracks.age = Integer(x[6], 0, 3);
  d.tracks.game_start_player = Integer(x[7], 3, 5) - 4;
  d.tracks.conflict_position = Integer(x[9], -9, 9);
  for (int p = 0; p < 2; ++p) {
    d.players[p].coins = Integer(x[14 + p], 0, 32767);
    d.players[p].astarte_coins = Integer(x[16 + p], 0, 32767);
    for (int i = 0; i < 6; ++i) {
      d.senate_influence[p][i] = Integer(x[22 + 6 * p + i], 0, 12);
    }
    d.senate_reserve[p] = Integer(x[34 + p], 0, 12);
  }
  for (int i = 0; i < 4; ++i) {
    d.tracks.military_tokens[i] = static_cast<MilitaryTokenState>(
        Integer(x[18 + i], 1, 3) - 1);
  }
  for (int i = kObservationHeaderWidth; i < kObservationTensorSize;
       i += kPlacementTensorWidth) {
    const int code = Integer(x[i + 1], 0, generated::kMaterialCount);
    if (!code) continue;
    auto& m = d.materials[code - 1];
    if (m.known_to != kKnownToNone) {
      throw std::invalid_argument("duplicate visible material");
    }
    m.zone = static_cast<Zone>(
        Integer(x[i + 2], 1, static_cast<int>(Zone::kCount)) - 1);
    m.position = Integer(x[i + 3], -32768, 32767);
    m.owner = Integer(x[i + 4], 1, 3) - 2;
    m.flags = Integer(x[i + 5], 0, kAllMaterialFlags);
    m.known_to = Has(m, MaterialFlag::kFaceUp) ? kKnownToBoth
                                             : KnownToPlayer(viewer);
    if (m.zone == Zone::kPantheon &&
        (m.position < 1 || m.position > 6 || d.tracks.game_start_player < 0)) {
      throw std::invalid_argument("invalid pantheon slot");
    }
    if (ToMaterialRef(code - 1)->kind == MaterialKind::kDecree &&
        m.zone == Zone::kBoard &&
        (m.position / 10 < 1 || m.position / 10 > 6)) {
      throw std::invalid_argument("invalid chamber");
    }
  }
  return d;
}

py::dict Side(const DuelStateData& d, Player p) {
  const rules::PaymentTable prices(d, p);
  const auto score = rules::ScoreCategories(d, p);
  py::dict out;
  out["score"] = std::accumulate(score.begin(), score.end(), 0);
  out["blue_points"] = rules::BlueVictoryPoints(d, p);
  out["symbols"] = rules::DistinctScientificSymbols(d, p);
  out["blue"] = rules::BuiltBuildingCount(d, p, generated::BuildingType::kBlue) +
                (rules::ControlsDecree(d, p, 12) ? 2 : 0);
  out["fixed"] = rules::ProducedResources(d, p);
  auto surcharge = rules::ProducedResources(d, 1 - p);
  std::array<int, 2> choices{};
  std::vector<MaterialIndex> offerings;
  std::vector<MaterialIndex> gods;
  py::dict buildings;
  for (MaterialIndex i = 0; i < d.materials.size(); ++i) {
    const auto& m = d.materials[i];
    const auto ref = *ToMaterialRef(i);
    const auto id = ref.id;
    if (m.zone == Zone::kDraftPool && ref.kind == MaterialKind::kBuilding &&
        Has(m, MaterialFlag::kFaceUp)) {
      const auto quote = prices.Quote(i);
      buildings[py::int_(id)] = py::make_tuple(quote.coin_cost, quote.chain_free);
    }
    if (m.zone == Zone::kPantheon && ref.kind == MaterialKind::kDivinity) {
      gods.push_back(i);
    }
    if (m.zone != Zone::kPlayerArea || m.owner != p) continue;
    if (ref.kind == MaterialKind::kOffering) offerings.push_back(i);
    if (!Has(m, MaterialFlag::kConstructed)) continue;
    unsigned mask = 0;
    if (ref.kind == MaterialKind::kBuilding) {
      const auto& building = generated::kBuildings[id - 1];
      mask = building.item.resource_choice_mask;
      // A fixed-price market removes the rival production surcharge. The
      // decree discount applies with or without that production equally.
      for (std::size_t r = 0; r < surcharge.size(); ++r) {
        if (building.fixed_price_resources.values[r + 1]) surcharge[r] = 0;
      }
    } else if (ref.kind == MaterialKind::kWonder) {
      mask = generated::kWonders[id - 1].item.resource_choice_mask;
    }
    if (mask) {
      choices[0] += (mask & 0x0eU) != 0;
      choices[1] += (mask & 0x30U) != 0;
    }
  }
  py::dict costs;
  for (MaterialIndex i : gods) {
    costs[py::int_(d.materials[i].position)] =
        rules::PantheonActivationCost(d, p, i, offerings);
  }
  out["choices"] = choices;
  out["surcharge"] = std::accumulate(surcharge.begin(), surcharge.end(), 0);
  out["buildings"] = buildings;
  out["pantheon"] = costs;
  return out;
}

}  // namespace

void RegisterViewerRules(py::module_& module) {
  module.def("viewer_rules", [](const Prefix& x) {
    const auto d = Visible(x);
    return py::make_tuple(Side(d, 0), Side(d, 1));
  });
}

}  // namespace open_spiel::seven_wonders_duel
