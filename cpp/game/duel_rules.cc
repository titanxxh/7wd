#include "cpp/game/duel_rules.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <limits>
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
  return ChamberController(data, placement.position / 10);
}

std::optional<Player> ChamberController(const DuelStateData& data, int chamber) {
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

// Pricing inputs. Every input a price reads, here or in
// PaymentTable::Search, must also be added to AppendPriceInputs in
// cpp/bots/duel_strategist.cc: the Strategist's opening-fight cache keys
// wonder prices by those inputs, and fights that differ only in a missing
// one would share a cache entry.
PaymentTable::PaymentTable(const DuelStateData& data, Player player)
    : data_(data), player_(player) {
  CheckPlayer(player);
  std::array<int, ResourceIndex(Resource::kCount)> opponent_production{};
  std::array<int, ResourceIndex(Resource::kCount)> fixed_price{};
  fixed_price.fill(std::numeric_limits<int>::max());

  // Choice allocation is observable. Collect masks in material order
  // (wonders, then yellow buildings) while computing the price table.
  static_assert(kMaterialOffsets[static_cast<std::size_t>(MaterialKind::kWonder)] <
                kMaterialOffsets[static_cast<std::size_t>(MaterialKind::kBuilding)]);
  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kWonders.size()); ++id) {
    const auto mask = generated::kWonders[id - 1].item.resource_choice_mask;
    if (mask && IsConstructedBy(data, Material(MaterialKind::kWonder, id), player)) {
      masks_[source_count_++] = mask;
    }
  }
  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kBuildings.size()); ++id) {
    const BuildingData& building = generated::kBuildings[id - 1];
    const bool produces = building.type == BuildingType::kBrown ||
                          building.type == BuildingType::kGrey;
    if (!produces && building.type != BuildingType::kYellow) continue;
    const MaterialIndex material = Material(MaterialKind::kBuilding, id);
    const bool own = IsConstructedBy(data, material, player);
    if (!own && (!produces || !IsConstructedBy(data, material, 1 - player))) continue;
    if (own && building.type == BuildingType::kYellow &&
        building.item.resource_choice_mask != 0) {
      masks_[source_count_++] = building.item.resource_choice_mask;
    }
    for (std::size_t resource = ResourceIndex(Resource::kClay);
         resource < kResources; ++resource) {
      const Resource value = static_cast<Resource>(resource);
      if (produces) {
        auto& production = own ? production_ : opponent_production;
        production[resource] += building.resources[value];
      }
      if (own && building.fixed_price_resources[value] > 0) {
        fixed_price[resource] = std::min<int>(
            fixed_price[resource], building.fixed_price_resources[value]);
      }
    }
  }

  const bool raw_discount = ControlsDecree(data, player, 10);
  const bool manufactured_discount = ControlsDecree(data, player, 11);
  for (std::size_t resource = ResourceIndex(Resource::kClay);
       resource < kResources; ++resource) {
    int price = fixed_price[resource] == std::numeric_limits<int>::max()
                    ? 2 + opponent_production[resource]
                    : fixed_price[resource];
    if ((raw_discount && resource <= ResourceIndex(Resource::kStone)) ||
        (manufactured_discount && resource >= ResourceIndex(Resource::kGlass))) {
      price = std::max(1, price - 1);
    }
    prices_[resource] = price;
  }
}

// A new pricing input read here must also be added to AppendPriceInputs in
// cpp/bots/duel_strategist.cc (see the constructor above).
PaymentQuote PaymentTable::Search(MaterialIndex target,
                                  std::vector<PaymentPlan>* plans) const {
  const auto& data = data_;
  const Player player = player_;
  const auto fixed = [&](int cost, bool chain) {
    if (plans) *plans = {{cost, 0, chain, {}}};
    return PaymentQuote{cost, chain};
  };
  const auto target_ref = ToMaterialRef(target);
  SPIEL_CHECK_TRUE(target_ref.has_value());
  SPIEL_CHECK_TRUE(target_ref->kind == MaterialKind::kBuilding ||
                   target_ref->kind == MaterialKind::kWonder);

  if (target_ref->kind == MaterialKind::kBuilding) {
    const BuildingData& building = generated::kBuildings[target_ref->id - 1];
    if (building.type == BuildingType::kSenator) {
      if (IsOwnedBy(data, Material(MaterialKind::kProgress, 11), player)) {
        return fixed(0, false);
      }
      int senators = 0;
      for (std::int16_t id = 1;
           id <= static_cast<std::int16_t>(generated::kBuildings.size());
           ++id) {
        if (generated::kBuildings[id - 1].type == BuildingType::kSenator &&
            HasBuiltBuilding(data, player, id)) {
          ++senators;
        }
      }
      return fixed(senators, false);
    }
    const bool opponent_chain = ControlsDecree(data, player, 15);
    if (building.linked_building > 0 &&
        (HasBuiltBuilding(data, player, building.linked_building) ||
         (opponent_chain &&
          HasBuiltBuilding(data, 1 - player, building.linked_building)))) {
      return fixed(0, true);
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
          return fixed(0, true);
        }
      }
    }
  }

  const ItemData& item = Item(*target_ref);
  std::array<int, kResources> remaining{};
  std::vector<Resource> current;
  if (plans) current.resize(source_count_, Resource::kCount);
  int minimum_cost = std::numeric_limits<int>::max();
  int printed_coin_cost = 0;
  Resource ignored_cost = Resource::kCount;
  const auto search = [&](const auto& self, std::size_t source) -> void {
    if (minimum_cost == 0) return;  // No cheaper plan or other trade cost.
    if (source == source_count_) {
      int trade_cost = 0;
      for (std::size_t resource = ResourceIndex(Resource::kClay);
           resource < kResources; ++resource) {
        trade_cost += remaining[resource] * prices_[resource];
      }
      const int cost = printed_coin_cost + trade_cost;
      if (cost > minimum_cost) return;
      if (cost < minimum_cost) {
        minimum_cost = cost;
        if (plans) plans->clear();
      }
      // Keep the first plan of each trade cost, in the original DFS order.
      if (plans && std::none_of(plans->begin(), plans->end(),
                                [&](const PaymentPlan& plan) {
                                  return plan.trade_cost == trade_cost;
                                })) {
        plans->push_back({cost, trade_cost, false, current, ignored_cost});
      }
      return;
    }
    const auto mask = masks_[source];
    for (std::size_t resource = ResourceIndex(Resource::kClay);
         resource < kResources; ++resource) {
      if (remaining[resource] == 0 || (mask & (1U << resource)) == 0) continue;
      if (plans) current[source] = static_cast<Resource>(resource);
      --remaining[resource];
      self(self, source + 1);
      ++remaining[resource];
    }
    if (plans) current[source] = Resource::kCount;
    self(self, source + 1);
  };

  const bool resource_discount =
      (target_ref->kind == MaterialKind::kWonder &&
       IsOwnedBy(data, Material(MaterialKind::kProgress, 2), player)) ||
      (target_ref->kind == MaterialKind::kBuilding &&
       generated::kBuildings[target_ref->id - 1].type == BuildingType::kBlue &&
       IsOwnedBy(data, Material(MaterialKind::kProgress, 5), player));

  const auto search_discounts = [&](const auto& self, std::size_t resource,
                                    int discounts_left) -> void {
    if (discounts_left == 0 || resource == kResources) {
      search(search, 0);
      return;
    }
    const int maximum = std::min(discounts_left, remaining[resource]);
    for (int discount = 0; discount <= maximum; ++discount) {
      remaining[resource] -= discount;
      self(self, resource + 1, discounts_left - discount);
      remaining[resource] += discount;
    }
  };

  std::array<Resource, kResources> ignored_symbols;
  std::size_t count = 0;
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
    const std::size_t first =
        target_ref->kind == MaterialKind::kWonder
            ? ResourceIndex(Resource::kClay)
            : ResourceIndex(Resource::kCoin);
    for (std::size_t resource = first;
         resource < ResourceIndex(Resource::kCount); ++resource) {
      if (item.cost.values[resource] > 0) {
        ignored_symbols[count++] = static_cast<Resource>(resource);
      }
    }
  }

  if (!count) ignored_symbols[count++] = Resource::kCount;
  for (std::size_t i = 0; i < count; ++i) {
    const Resource ignored = ignored_symbols[i];
    ignored_cost = ignored;
    printed_coin_cost = ignored == Resource::kCoin
                            ? 0
                            : item.cost[Resource::kCoin];
    for (std::size_t resource = ResourceIndex(Resource::kClay);
         resource < ResourceIndex(Resource::kCount); ++resource) {
      const int ignored_unit =
          ignored == static_cast<Resource>(resource) ? 1 : 0;
      remaining[resource] = std::max(
          0, static_cast<int>(item.cost.values[resource]) - ignored_unit -
                 production_[resource]);
    }
    search_discounts(search_discounts, ResourceIndex(Resource::kClay),
                     resource_discount ? 2 : 0);
  }

  SPIEL_CHECK_NE(minimum_cost, std::numeric_limits<int>::max());
  if (target_ref->kind == MaterialKind::kBuilding) {
    const BuildingData& building = generated::kBuildings[target_ref->id - 1];
    if (building.linked_building != 0 && minimum_cost > 1 &&
        IsOwnedBy(data, Material(MaterialKind::kProgress, 15), player)) {
      return fixed(1, false);
    }
  }

  return {minimum_cost, false};
}

std::vector<PaymentPlan> PaymentTable::Plans(MaterialIndex target) const {
  std::vector<PaymentPlan> plans;
  Search(target, &plans);
  SPIEL_CHECK_FALSE(plans.empty());
  return plans;
}

std::vector<PaymentPlan> MinimumPaymentPlans(const DuelStateData& data,
                                             Player player,
                                             MaterialIndex target) {
  return PaymentTable(data, player).Plans(target);
}

PaymentPlan MinimumPayment(const DuelStateData& data, Player player,
                           MaterialIndex target) {
  std::vector<PaymentPlan> plans = MinimumPaymentPlans(data, player, target);
  return std::move(plans.front());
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
  // All three draft layouts are fixed. Predecode the wire positions once
  // from the same geometry used by the game and the validators.
  struct Cell {
    std::int8_t age = 0;
    std::int8_t row = 0;
    std::uint16_t bit = 0;
  };
  static constexpr auto cells = [] {
    std::array<Cell, 4000> result{};
    for (std::size_t i = 1000; i < result.size(); ++i) {
      if (const auto cell = DecodeDraftPosition(i)) {
        result[i] = {cell->age, cell->row,
                     static_cast<std::uint16_t>(1U << cell->column)};
      }
    }
    return result;
  }();
  struct Candidate {
    MaterialIndex material;
    std::uint16_t position;
  };
  std::array<std::uint16_t, 9> occupied{};
  std::array<Candidate, generated::kBuildings.size()> candidates;
  std::size_t count = 0;
  constexpr auto first = kMaterialOffsets[static_cast<std::size_t>(MaterialKind::kBuilding)];
  for (MaterialIndex i = first; i < first + generated::kBuildings.size(); ++i) {
    const auto& placement = data.materials[i];
    if (placement.zone != Zone::kDraftPool) continue;
    const auto pos = static_cast<std::uint16_t>(placement.position);
    if (pos >= cells.size()) continue;
    const Cell cell = cells[pos];
    if (!cell.bit || cell.age != age) continue;
    occupied[cell.row] |= cell.bit;
    candidates[count++] = {i, pos};
  }
  // The registry assigns consecutive indices in the iteration order.
  std::vector<MaterialIndex> available;
  available.reserve(count);
  for (std::size_t i = 0; i < count; ++i) {
    const auto [material, position] = candidates[i];
    const Cell cell = cells[position];
    const auto blockers = (cell.bit >> 1) | (cell.bit << 1);
    if (!(occupied[cell.row + 1] & blockers)) available.push_back(material);
  }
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
  std::uint32_t symbols = 0;
  const auto include = [&](std::int16_t symbol) {
    SPIEL_CHECK_LT(symbol, 32);
    symbols |= std::uint32_t{1} << symbol;
  };
  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kBuildings.size()); ++id) {
    const MaterialIndex material = Material(MaterialKind::kBuilding, id);
    const std::int16_t symbol =
        generated::kBuildings[id - 1].item.scientific_symbol;
    if (symbol > 0 && IsConstructedBy(data, material, player)) {
      include(symbol);
    }
  }
  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kProgressTokens.size());
       ++id) {
    const MaterialIndex material = Material(MaterialKind::kProgress, id);
    const std::int16_t symbol =
        generated::kProgressTokens[id - 1].scientific_symbol;
    if (symbol > 0 && IsOwnedBy(data, material, player)) {
      include(symbol);
    }
  }
  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kDivinities.size()); ++id) {
    const MaterialIndex material = Material(MaterialKind::kDivinity, id);
    const std::int16_t symbol =
        generated::kDivinities[id - 1].item.scientific_symbol;
    if (symbol > 0 && IsOwnedBy(data, material, player)) {
      include(symbol);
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
        include(symbol);
      }
    }
  }
  return std::popcount(symbols);
}

std::array<int, 5> ProducedResources(const DuelStateData& data,
                                     Player player) {
  CheckPlayer(player);
  constexpr std::array<Resource, 5> resources{{
      Resource::kClay,
      Resource::kWood,
      Resource::kStone,
      Resource::kGlass,
      Resource::kPapyrus,
  }};
  std::array<int, 5> result{};
  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kBuildings.size()); ++id) {
    const MaterialIndex material = Material(MaterialKind::kBuilding, id);
    if (!IsConstructedBy(data, material, player)) {
      continue;
    }
    const BuildingData& building = generated::kBuildings[id - 1];
    for (std::size_t index = 0; index < resources.size(); ++index) {
      result[index] += building.resources[resources[index]];
    }
  }
  return result;
}

std::array<int, 10> ScoreCategories(const DuelStateData& data,
                                    Player player) {
  CheckPlayer(player);
  std::array<int, 10> scores{};
  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kBuildings.size()); ++id) {
    const MaterialIndex material = Material(MaterialKind::kBuilding, id);
    if (!IsConstructedBy(data, material, player)) {
      continue;
    }
    const BuildingData& building = generated::kBuildings[id - 1];
    std::optional<std::size_t> category;
    switch (building.type) {
      case BuildingType::kBlue:
        category = 0;
        break;
      case BuildingType::kGreen:
        category = 1;
        break;
      case BuildingType::kYellow:
        category = 2;
        break;
      case BuildingType::kPurple:
        category = 3;
        break;
      default:
        break;
    }
    if (category) {
      scores[*category] += building.item.victory_points;
    }
  }
  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kDivinities.size()); ++id) {
    if (IsOwnedBy(data, Material(MaterialKind::kDivinity, id), player)) {
      scores[4] += generated::kDivinities[id - 1].item.victory_points;
    }
  }
  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kWonders.size()); ++id) {
    if (IsConstructedBy(data, Material(MaterialKind::kWonder, id), player)) {
      scores[5] += generated::kWonders[id - 1].item.victory_points;
    }
  }
  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kProgressTokens.size());
       ++id) {
    if (IsOwnedBy(data, Material(MaterialKind::kProgress, id), player)) {
      scores[6] += generated::kProgressTokens[id - 1].victory_points;
    }
  }
  if (data.terminal.reason != TerminalReason::kCivilian &&
      data.terminal.reason != TerminalReason::kDraw) {
    return scores;
  }

  constexpr std::size_t building_type_count =
      static_cast<std::size_t>(BuildingType::kSenator) + 1;
  std::array<int, 2> wonder_counts{};
  std::array<std::array<int, building_type_count>, 2> building_counts{};
  int grand_temple_count = 0;
  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kWonders.size()); ++id) {
    for (Player city = 0; city < 2; ++city) {
      if (IsConstructedBy(data, Material(MaterialKind::kWonder, id), city)) {
        ++wonder_counts[city];
      }
    }
  }
  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kBuildings.size()); ++id) {
    const BuildingData& building = generated::kBuildings[id - 1];
    const MaterialIndex material = Material(MaterialKind::kBuilding, id);
    for (Player city = 0; city < 2; ++city) {
      if (IsConstructedBy(data, material, city)) {
        ++building_counts[city][static_cast<std::size_t>(building.type)];
        if (city == player && building.age == 6) {
          ++grand_temple_count;
        }
      }
    }
    if (!IsConstructedBy(data, material, player)) {
      continue;
    }
    if (building.guild_reward_wonders) {
      scores[3] += 2 * std::max(wonder_counts[0], wonder_counts[1]);
    }
    if (building.guild_reward_coin_triplets) {
      scores[3] +=
          std::max(data.players[0].coins / 3, data.players[1].coins / 3);
    }
    if (building.guild_reward_building_types_mask != 0) {
      std::array<int, 2> matching_counts{};
      for (std::size_t type = 0; type < building_type_count; ++type) {
        if ((building.guild_reward_building_types_mask & (1U << type)) != 0) {
          matching_counts[0] += building_counts[0][type];
          matching_counts[1] += building_counts[1][type];
        }
      }
      scores[3] += std::max(matching_counts[0], matching_counts[1]);
    }
  }
  scores[3] += grand_temple_count >= 3   ? 21
               : grand_temple_count == 2 ? 12
               : grand_temple_count == 1 ? 5
                                         : 0;
  scores[4] += data.players[player].astarte_coins;
  if (IsOwnedBy(data, Material(MaterialKind::kProgress, 6), player)) {
    int progress_count = 0;
    for (std::int16_t id = 1;
         id <= static_cast<std::int16_t>(generated::kProgressTokens.size());
         ++id) {
      if (IsOwnedBy(data, Material(MaterialKind::kProgress, id), player)) {
        ++progress_count;
      }
    }
    scores[6] += 3 * progress_count;
  }
  if (IsOwnedBy(data, Material(MaterialKind::kProgress, 13), player)) {
    int token_count = 0;
    for (std::int16_t id = 1;
         id <= static_cast<std::int16_t>(generated::kMythologyTokens.size());
         ++id) {
      if (IsOwnedBy(data, Material(MaterialKind::kMythology, id), player)) {
        ++token_count;
      }
    }
    for (std::int16_t id = 1;
         id <= static_cast<std::int16_t>(generated::kOfferingTokens.size());
         ++id) {
      if (IsOwnedBy(data, Material(MaterialKind::kOffering, id), player)) {
        ++token_count;
      }
    }
    scores[6] += 2 * token_count;
  }
  scores[7] = data.players[player].coins / 3;
  scores[8] = MilitaryVictoryPoints(data, player);
  constexpr std::array<int, 6> chamber_points{{1, 2, 3, 3, 2, 1}};
  for (std::size_t chamber = 0; chamber < chamber_points.size(); ++chamber) {
    if (data.senate_influence[player][chamber] >
        data.senate_influence[1 - player][chamber]) {
      scores[9] += chamber_points[chamber];
    }
  }
  return scores;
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
  constexpr std::size_t building_type_count =
      static_cast<std::size_t>(BuildingType::kSenator) + 1;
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

  if (IsOwnedBy(data, Material(MaterialKind::kProgress, 6), player)) {
    int progress_count = 0;
    for (std::int16_t id = 1;
         id <= static_cast<std::int16_t>(generated::kProgressTokens.size());
         ++id) {
      if (IsOwnedBy(data, Material(MaterialKind::kProgress, id), player)) {
        ++progress_count;
      }
    }
    score += 3 * progress_count;
  }

  if (IsOwnedBy(data, Material(MaterialKind::kProgress, 13), player)) {
    int token_count = 0;
    for (std::int16_t id = 1;
         id <= static_cast<std::int16_t>(generated::kMythologyTokens.size());
         ++id) {
      if (IsOwnedBy(data, Material(MaterialKind::kMythology, id), player)) {
        ++token_count;
      }
    }
    for (std::int16_t id = 1;
         id <= static_cast<std::int16_t>(generated::kOfferingTokens.size());
         ++id) {
      if (IsOwnedBy(data, Material(MaterialKind::kOffering, id), player)) {
        ++token_count;
      }
    }
    score += 2 * token_count;
  }

  std::array<int, 2> wonder_counts{};
  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kWonders.size()); ++id) {
    const MaterialIndex material = Material(MaterialKind::kWonder, id);
    for (Player city = 0; city < 2; ++city) {
      if (IsConstructedBy(data, material, city)) {
        ++wonder_counts[city];
      }
    }
  }

  std::array<std::array<int, building_type_count>, 2> building_counts{};
  int grand_temple_count = 0;
  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kBuildings.size()); ++id) {
    const MaterialIndex material = Material(MaterialKind::kBuilding, id);
    const BuildingData& building = generated::kBuildings[id - 1];
    for (Player city = 0; city < 2; ++city) {
      if (IsConstructedBy(data, material, city)) {
        ++building_counts[city][static_cast<std::size_t>(building.type)];
        if (city == player && building.age == 6) {
          ++grand_temple_count;
        }
      }
    }
  }

  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kBuildings.size()); ++id) {
    const MaterialIndex material = Material(MaterialKind::kBuilding, id);
    if (!IsConstructedBy(data, material, player)) {
      continue;
    }
    const BuildingData& building = generated::kBuildings[id - 1];
    if (building.guild_reward_wonders) {
      score += 2 * std::max(wonder_counts[0], wonder_counts[1]);
    }
    if (building.guild_reward_coin_triplets) {
      score += std::max(data.players[0].coins / 3, data.players[1].coins / 3);
    }
    if (building.guild_reward_building_types_mask != 0) {
      std::array<int, 2> matching_counts{};
      for (std::size_t type = 0; type < building_type_count; ++type) {
        if ((building.guild_reward_building_types_mask & (1U << type)) != 0) {
          matching_counts[0] += building_counts[0][type];
          matching_counts[1] += building_counts[1][type];
        }
      }
      score += std::max(matching_counts[0], matching_counts[1]);
    }
  }

  score += grand_temple_count >= 3   ? 21
           : grand_temple_count == 2 ? 12
           : grand_temple_count == 1 ? 5
                                     : 0;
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
