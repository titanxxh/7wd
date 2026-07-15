#include "cpp/game/duel_rules.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <functional>
#include <limits>
#include <set>
#include <utility>
#include <vector>

#include "open_spiel/spiel_utils.h"

namespace open_spiel::seven_wonders_duel::rules {
namespace {

using generated::BuildingData;
using generated::BuildingType;
using generated::ItemData;
using generated::Resource;

constexpr std::size_t ResourceIndex(Resource resource) {
  return static_cast<std::size_t>(resource);
}

void CheckPlayer(Player player) {
  SPIEL_CHECK_GE(player, 0);
  SPIEL_CHECK_LT(player, 2);
}

bool IsConstructedBy(const DuelStateData& data, MaterialIndex material,
                     Player player) {
  const MaterialPlacement& placement = data.materials[material];
  return placement.zone == Zone::kPlayerArea && placement.owner == player &&
         (placement.flags &
          static_cast<MaterialFlags>(MaterialFlag::kConstructed)) != 0;
}

bool IsOwnedBy(const DuelStateData& data, MaterialIndex material,
               Player player) {
  const MaterialPlacement& placement = data.materials[material];
  return placement.zone == Zone::kPlayerArea && placement.owner == player;
}

MaterialIndex Material(MaterialKind kind, std::int16_t id) {
  const auto material = ToMaterialIndex({kind, id});
  SPIEL_CHECK_TRUE(material.has_value());
  return *material;
}

bool HasBuiltBuilding(const DuelStateData& data, Player player,
                      std::int16_t id) {
  return IsConstructedBy(data, Material(MaterialKind::kBuilding, id), player);
}

const ItemData& Item(MaterialRef material) {
  if (material.kind == MaterialKind::kBuilding) {
    return generated::kBuildings[material.id - 1].item;
  }
  SPIEL_CHECK_TRUE(material.kind == MaterialKind::kWonder);
  return generated::kWonders[material.id - 1].item;
}

std::vector<MaterialIndex> ChoiceSources(const DuelStateData& data,
                                         Player player) {
  std::vector<MaterialIndex> sources;
  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kWonders.size()); ++id) {
    const MaterialIndex material = Material(MaterialKind::kWonder, id);
    if (IsConstructedBy(data, material, player) &&
        generated::kWonders[id - 1].item.resource_choice_mask != 0) {
      sources.push_back(material);
    }
  }
  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kBuildings.size()); ++id) {
    const MaterialIndex material = Material(MaterialKind::kBuilding, id);
    const BuildingData& building = generated::kBuildings[id - 1];
    if (building.type == BuildingType::kYellow &&
        IsConstructedBy(data, material, player) &&
        building.item.resource_choice_mask != 0) {
      sources.push_back(material);
    }
  }
  std::sort(sources.begin(), sources.end());
  return sources;
}

std::uint16_t ChoiceMask(MaterialIndex material) {
  const auto ref = ToMaterialRef(material);
  SPIEL_CHECK_TRUE(ref.has_value());
  return Item(*ref).resource_choice_mask;
}

bool IsDraftBlocker(const DuelStateData& data, int age, int row, int column) {
  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kBuildings.size()); ++id) {
    const MaterialIndex material = Material(MaterialKind::kBuilding, id);
    const MaterialPlacement& placement = data.materials[material];
    if (placement.zone != Zone::kDraftPool)
      continue;
    const auto position = DecodeDraftPosition(placement.position);
    if (position && position->age == age && position->row == row &&
        position->column == column) {
      return true;
    }
  }
  return false;
}

int MilitaryVictoryPoints(const DuelStateData& data, Player player) {
  const int conflict = data.tracks.conflict_position;
  if (conflict == 0)
    return 0;
  const Player beneficiary = conflict > 0 ? data.tracks.game_start_player
                                          : 1 - data.tracks.game_start_player;
  if (player != beneficiary)
    return 0;
  const int distance = std::abs(conflict);
  return distance >= 6 ? 10 : distance >= 3 ? 5 : 2;
}

int StaticVictoryPoints(const DuelStateData& data, Player player) {
  int score = 0;
  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kWonders.size()); ++id) {
    const MaterialIndex material = Material(MaterialKind::kWonder, id);
    if (IsConstructedBy(data, material, player)) {
      score += generated::kWonders[id - 1].item.victory_points;
    }
  }
  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kBuildings.size()); ++id) {
    const MaterialIndex material = Material(MaterialKind::kBuilding, id);
    if (IsConstructedBy(data, material, player)) {
      score += generated::kBuildings[id - 1].item.victory_points;
    }
  }
  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kProgressTokens.size());
       ++id) {
    const MaterialIndex material = Material(MaterialKind::kProgress, id);
    if (IsOwnedBy(data, material, player)) {
      score += generated::kProgressTokens[id - 1].victory_points;
    }
  }
  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kDivinities.size()); ++id) {
    const MaterialIndex material = Material(MaterialKind::kDivinity, id);
    if (IsOwnedBy(data, material, player)) {
      score += generated::kDivinities[id - 1].item.victory_points;
    }
  }
  return score;
}

} // namespace

std::optional<Player> DecreeController(const DuelStateData& data,
                                       std::int16_t id) {
  SPIEL_CHECK_GE(id, 1);
  SPIEL_CHECK_LE(id, static_cast<std::int16_t>(generated::kDecrees.size()));
  const MaterialPlacement& placement =
      data.materials[Material(MaterialKind::kDecree, id)];
  if (placement.zone != Zone::kBoard ||
      placement.known_to != kKnownToBoth ||
      (placement.flags &
       static_cast<MaterialFlags>(MaterialFlag::kFaceUp)) == 0) {
    return std::nullopt;
  }
  const int chamber = placement.position / 10;
  SPIEL_CHECK_GE(chamber, 1);
  SPIEL_CHECK_LE(chamber, 6);
  const std::size_t index = static_cast<std::size_t>(chamber - 1);
  if (data.senate_influence[0][index] ==
      data.senate_influence[1][index]) {
    return std::nullopt;
  }
  return data.senate_influence[0][index] >
                 data.senate_influence[1][index]
             ? std::optional<Player>{0}
             : std::optional<Player>{1};
}

bool ControlsDecree(const DuelStateData& data, Player player,
                    std::int16_t id) {
  CheckPlayer(player);
  return DecreeController(data, id) == player;
}

PaymentPlan MinimumPayment(const DuelStateData& data, Player player,
                           MaterialIndex target) {
  CheckPlayer(player);
  const auto target_ref = ToMaterialRef(target);
  SPIEL_CHECK_TRUE(target_ref.has_value());
  SPIEL_CHECK_TRUE(target_ref->kind == MaterialKind::kBuilding ||
                   target_ref->kind == MaterialKind::kWonder);

  if (target_ref->kind == MaterialKind::kBuilding) {
    const BuildingData& building = generated::kBuildings[target_ref->id - 1];
    if (building.type == BuildingType::kSenator) {
      int senators = 0;
      for (std::int16_t id = 1;
           id <= static_cast<std::int16_t>(generated::kBuildings.size());
           ++id) {
        if (generated::kBuildings[id - 1].type == BuildingType::kSenator &&
            HasBuiltBuilding(data, player, id)) {
          ++senators;
        }
      }
      return PaymentPlan{senators, false, {}};
    }
    const bool opponent_chain = ControlsDecree(data, player, 15);
    if (building.linked_building > 0 &&
        (HasBuiltBuilding(data, player, building.linked_building) ||
         (opponent_chain &&
          HasBuiltBuilding(data, 1 - player, building.linked_building)))) {
      return PaymentPlan{0, true, {}};
    }
    if (building.linked_building < 0) {
      const int mythology_type = -building.linked_building;
      for (std::int16_t id = 1;
           id <= static_cast<std::int16_t>(generated::kMythologyTokens.size());
           ++id) {
        if (generated::kMythologyTokens[id - 1].type == mythology_type &&
            (IsOwnedBy(data, Material(MaterialKind::kMythology, id), player) ||
             (opponent_chain &&
              IsOwnedBy(data, Material(MaterialKind::kMythology, id),
                        1 - player)))) {
          return PaymentPlan{0, true, {}};
        }
      }
    }
  }

  const ItemData& item = Item(*target_ref);
  std::array<int, ResourceIndex(Resource::kCount)> remaining{};
  std::array<int, ResourceIndex(Resource::kCount)> opponent_production{};
  std::array<int, ResourceIndex(Resource::kCount)> fixed_price{};
  fixed_price.fill(std::numeric_limits<int>::max());

  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kBuildings.size()); ++id) {
    const BuildingData& building = generated::kBuildings[id - 1];
    if (building.type != BuildingType::kBrown &&
        building.type != BuildingType::kGrey &&
        building.type != BuildingType::kYellow) {
      continue;
    }
    const MaterialIndex material = Material(MaterialKind::kBuilding, id);
    for (std::size_t resource = ResourceIndex(Resource::kClay);
         resource < ResourceIndex(Resource::kCount); ++resource) {
      const Resource value = static_cast<Resource>(resource);
      if (IsConstructedBy(data, material, player)) {
        if (building.type == BuildingType::kBrown ||
            building.type == BuildingType::kGrey) {
          remaining[resource] -= building.resources[value];
        }
        if (building.fixed_price_resources[value] > 0) {
          fixed_price[resource] = std::min<int>(
              fixed_price[resource], building.fixed_price_resources[value]);
        }
      } else if (IsConstructedBy(data, material, 1 - player) &&
                 (building.type == BuildingType::kBrown ||
                  building.type == BuildingType::kGrey)) {
        opponent_production[resource] += building.resources[value];
      }
    }
  }

  const std::vector<MaterialIndex> sources = ChoiceSources(data, player);
  std::vector<Resource> current(sources.size(), Resource::kCount);
  std::vector<Resource> best = current;
  int best_cost = std::numeric_limits<int>::max();
  int printed_coin_cost = item.cost[Resource::kCoin];
  const bool raw_discount = ControlsDecree(data, player, 10);
  const bool manufactured_discount = ControlsDecree(data, player, 11);

  std::function<void(std::size_t)> search = [&](std::size_t source) {
    if (source == sources.size()) {
      int cost = printed_coin_cost;
      for (std::size_t resource = ResourceIndex(Resource::kClay);
           resource < ResourceIndex(Resource::kCount); ++resource) {
        int unit_price =
            fixed_price[resource] == std::numeric_limits<int>::max()
                ? 2 + opponent_production[resource]
                : fixed_price[resource];
        if ((raw_discount && resource <= ResourceIndex(Resource::kStone)) ||
            (manufactured_discount &&
             resource >= ResourceIndex(Resource::kGlass))) {
          unit_price = std::max(1, unit_price - 1);
        }
        cost += remaining[resource] * unit_price;
      }
      if (cost < best_cost) {
        best_cost = cost;
        best = current;
      }
      return;
    }

    const std::uint16_t mask = ChoiceMask(sources[source]);
    for (std::size_t resource = ResourceIndex(Resource::kClay);
         resource < ResourceIndex(Resource::kCount); ++resource) {
      if (remaining[resource] == 0 || (mask & (1U << resource)) == 0) {
        continue;
      }
      current[source] = static_cast<Resource>(resource);
      --remaining[resource];
      search(source + 1);
      ++remaining[resource];
    }
    current[source] = Resource::kCount;
    search(source + 1);
  };

  std::vector<Resource> ignored_symbols{Resource::kCount};
  bool ignore_symbol = false;
  if (target_ref->kind == MaterialKind::kBuilding) {
    const BuildingType type =
        generated::kBuildings[target_ref->id - 1].type;
    ignore_symbol =
        (type == BuildingType::kYellow && ControlsDecree(data, player, 5)) ||
        (type == BuildingType::kRed && ControlsDecree(data, player, 6)) ||
        (type == BuildingType::kGreen && ControlsDecree(data, player, 7));
  } else {
    ignore_symbol = ControlsDecree(data, player, 8);
  }
  if (ignore_symbol) {
    ignored_symbols.clear();
    const std::size_t first =
        target_ref->kind == MaterialKind::kWonder
            ? ResourceIndex(Resource::kClay)
            : ResourceIndex(Resource::kCoin);
    for (std::size_t resource = first;
         resource < ResourceIndex(Resource::kCount); ++resource) {
      if (item.cost.values[resource] > 0) {
        ignored_symbols.push_back(static_cast<Resource>(resource));
      }
    }
    if (ignored_symbols.empty()) ignored_symbols.push_back(Resource::kCount);
  }

  const auto production = remaining;
  for (Resource ignored : ignored_symbols) {
    printed_coin_cost = ignored == Resource::kCoin
                            ? 0
                            : item.cost[Resource::kCoin];
    for (std::size_t resource = ResourceIndex(Resource::kClay);
         resource < ResourceIndex(Resource::kCount); ++resource) {
      const int ignored_unit =
          ignored == static_cast<Resource>(resource) ? 1 : 0;
      remaining[resource] = std::max(
          0, static_cast<int>(item.cost.values[resource]) - ignored_unit +
                 production[resource]);
    }
    std::fill(current.begin(), current.end(), Resource::kCount);
    search(0);
  }
  return PaymentPlan{best_cost, false, std::move(best)};
}

int PantheonActivationCost(const DuelStateData& data, Player player,
                           int printed_cost, bool gate, int offering_discount) {
  CheckPlayer(player);
  SPIEL_CHECK_GE(printed_cost, 0);
  SPIEL_CHECK_GE(offering_discount, 0);
  std::int64_t cost = gate ? 2LL * printed_cost : printed_cost;
  if (IsConstructedBy(data, Material(MaterialKind::kWonder, 15), player)) {
    cost -= 2;
  }
  cost = std::max<std::int64_t>(0, cost - offering_discount);
  SPIEL_CHECK_LE(cost, std::numeric_limits<int>::max());
  return static_cast<int>(cost);
}

int PantheonActivationCost(const DuelStateData& data, Player player,
                           MaterialIndex divinity,
                           std::span<const MaterialIndex> offerings) {
  CheckPlayer(player);
  const auto divinity_ref = ToMaterialRef(divinity);
  SPIEL_CHECK_TRUE(divinity_ref.has_value());
  SPIEL_CHECK_TRUE(divinity_ref->kind == MaterialKind::kDivinity);
  const MaterialPlacement& placement = data.materials[divinity];
  SPIEL_CHECK_TRUE(placement.zone == Zone::kPantheon);
  SPIEL_CHECK_GE(placement.position, 1);
  SPIEL_CHECK_LE(placement.position, 6);
  SPIEL_CHECK_TRUE(data.tracks.game_start_player == 0 ||
                   data.tracks.game_start_player == 1);
  const int printed_cost = player == data.tracks.game_start_player
                               ? 9 - placement.position
                               : placement.position + 2;
  int offering_discount = 0;
  MaterialIndex previous = kNoMaterialIndex;
  for (MaterialIndex offering : offerings) {
    const auto offering_ref = ToMaterialRef(offering);
    SPIEL_CHECK_TRUE(offering_ref.has_value());
    SPIEL_CHECK_TRUE(offering_ref->kind == MaterialKind::kOffering);
    SPIEL_CHECK_TRUE(previous == kNoMaterialIndex || previous < offering);
    previous = offering;
    const MaterialPlacement& offering_placement = data.materials[offering];
    SPIEL_CHECK_TRUE(offering_placement.zone == Zone::kPlayerArea);
    SPIEL_CHECK_EQ(offering_placement.owner, player);
    offering_discount +=
        generated::kOfferingTokens[offering_ref->id - 1].discount;
  }
  return PantheonActivationCost(data, player, printed_cost,
                                divinity_ref->id == 16,
                                offering_discount);
}

std::vector<MaterialIndex> AvailableDraftBuildings(const DuelStateData& data,
                                                   int age) {
  std::vector<MaterialIndex> available;
  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kBuildings.size()); ++id) {
    const MaterialIndex material = Material(MaterialKind::kBuilding, id);
    const MaterialPlacement& placement = data.materials[material];
    if (placement.zone != Zone::kDraftPool)
      continue;
    const auto position = DecodeDraftPosition(placement.position);
    if (!position || position->age != age)
      continue;
    const int blocker_row = position->row + 1;
    if (!IsDraftBlocker(data, age, blocker_row, position->column - 1) &&
        !IsDraftBlocker(data, age, blocker_row, position->column + 1)) {
      available.push_back(material);
    }
  }
  std::sort(available.begin(), available.end());
  return available;
}

bool HasDraftBuildings(const DuelStateData& data, int age) {
  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kBuildings.size()); ++id) {
    const MaterialIndex material = Material(MaterialKind::kBuilding, id);
    const MaterialPlacement& placement = data.materials[material];
    if (placement.zone != Zone::kDraftPool)
      continue;
    const auto position = DecodeDraftPosition(placement.position);
    if (position && position->age == age)
      return true;
  }
  return false;
}

int BuiltBuildingCount(const DuelStateData& data, Player player,
                       BuildingType type) {
  CheckPlayer(player);
  int count = 0;
  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kBuildings.size()); ++id) {
    if (generated::kBuildings[id - 1].type == type &&
        HasBuiltBuilding(data, player, id)) {
      ++count;
    }
  }
  return count;
}

int BuiltWonderCount(const DuelStateData& data) {
  int count = 0;
  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kWonders.size()); ++id) {
    const MaterialIndex material = Material(MaterialKind::kWonder, id);
    for (Player player = 0; player < 2; ++player) {
      if (IsConstructedBy(data, material, player))
        ++count;
    }
  }
  return count;
}

int DistinctScientificSymbols(const DuelStateData& data, Player player) {
  CheckPlayer(player);
  std::set<std::int16_t> symbols;
  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kBuildings.size()); ++id) {
    const MaterialIndex material = Material(MaterialKind::kBuilding, id);
    const std::int16_t symbol =
        generated::kBuildings[id - 1].item.scientific_symbol;
    if (symbol > 0 && IsConstructedBy(data, material, player)) {
      symbols.insert(symbol);
    }
  }
  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kProgressTokens.size());
       ++id) {
    const MaterialIndex material = Material(MaterialKind::kProgress, id);
    const std::int16_t symbol =
        generated::kProgressTokens[id - 1].scientific_symbol;
    if (symbol > 0 && IsOwnedBy(data, material, player)) {
      symbols.insert(symbol);
    }
  }
  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kDivinities.size()); ++id) {
    const MaterialIndex material = Material(MaterialKind::kDivinity, id);
    const std::int16_t symbol =
        generated::kDivinities[id - 1].item.scientific_symbol;
    if (symbol > 0 && IsOwnedBy(data, material, player)) {
      symbols.insert(symbol);
    }
  }
  if (IsOwnedBy(data, Material(MaterialKind::kDivinity, 3), player)) {
    for (std::int16_t id = 1;
         id <= static_cast<std::int16_t>(generated::kBuildings.size()); ++id) {
      const MaterialPlacement& placement =
          data.materials[Material(MaterialKind::kBuilding, id)];
      const std::int16_t symbol =
          generated::kBuildings[id - 1].item.scientific_symbol;
      if (symbol > 0 && placement.zone == Zone::kPlayerArea &&
          placement.owner == 1 - player &&
          (placement.flags &
           static_cast<MaterialFlags>(MaterialFlag::kConstructed)) != 0 &&
          (placement.flags &
           static_cast<MaterialFlags>(MaterialFlag::kSnakeMarked)) != 0) {
        symbols.insert(symbol);
      }
    }
  }
  return static_cast<int>(symbols.size());
}

bool ControlsAllSenateChambers(const DuelStateData& data, Player player) {
  CheckPlayer(player);
  for (std::size_t chamber = 0; chamber < 6; ++chamber) {
    if (data.senate_influence[player][chamber] <=
        data.senate_influence[1 - player][chamber]) {
      return false;
    }
  }
  return true;
}

int CivilianScore(const DuelStateData& data, Player player) {
  CheckPlayer(player);
  constexpr std::array<int, 6> chamber_points{{1, 2, 3, 3, 2, 1}};
  int score = StaticVictoryPoints(data, player) +
              data.players[player].coins / 3 +
              data.players[player].astarte_coins +
              MilitaryVictoryPoints(data, player);
  for (std::size_t chamber = 0; chamber < chamber_points.size(); ++chamber) {
    if (data.senate_influence[player][chamber] >
        data.senate_influence[1 - player][chamber]) {
      score += chamber_points[chamber];
    }
  }
  return score;
}

int BlueVictoryPoints(const DuelStateData& data, Player player) {
  CheckPlayer(player);
  int score = 0;
  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kBuildings.size()); ++id) {
    const MaterialIndex material = Material(MaterialKind::kBuilding, id);
    if (generated::kBuildings[id - 1].type == BuildingType::kBlue &&
        IsConstructedBy(data, material, player)) {
      score += generated::kBuildings[id - 1].item.victory_points;
    }
  }
  return score;
}

} // namespace open_spiel::seven_wonders_duel::rules
