#include "cpp/bots/duel_heuristic.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

#include "cpp/game/duel_rules.h"

namespace open_spiel::seven_wonders_duel {
namespace {

double ClampUnit(double value) {
  return std::clamp(value, -1.0, 1.0);
}

bool HasFlag(const MaterialPlacement& placement, MaterialFlag flag) {
  return (placement.flags & static_cast<MaterialFlags>(flag)) != 0;
}

bool OwnedBy(const DuelStateData& data, MaterialIndex material,
             Player player) {
  const MaterialPlacement& placement = data.materials[material];
  return placement.zone == Zone::kPlayerArea &&
         placement.owner == player;
}

bool ConstructedBy(const DuelStateData& data, MaterialIndex material,
                   Player player) {
  return OwnedBy(data, material, player) &&
         HasFlag(data.materials[material], MaterialFlag::kConstructed);
}

MaterialIndex Material(MaterialKind kind, std::int16_t id) {
  const std::optional<MaterialIndex> material =
      ToMaterialIndex({kind, id});
  if (!material) {
    throw std::runtime_error("duel heuristic material is invalid");
  }
  return *material;
}

int CountOwned(const DuelStateData& data, MaterialKind kind,
               Player player) {
  int count = 0;
  const std::size_t category = static_cast<std::size_t>(kind);
  const std::size_t begin = kMaterialOffsets[category];
  const std::size_t end =
      begin + generated::kMaterialCategoryCounts[category];
  for (std::size_t material = begin; material < end; ++material) {
    if (OwnedBy(data, material, player)) ++count;
  }
  return count;
}

int CountProgress(const DuelStateData& data, Player player) {
  return CountOwned(data, MaterialKind::kProgress, player);
}

int CountControlledChambers(const DuelStateData& data, Player player) {
  int count = 0;
  for (std::size_t chamber = 0; chamber < 6; ++chamber) {
    if (data.senate_influence[player][chamber] >
        data.senate_influence[1 - player][chamber]) {
      ++count;
    }
  }
  return count;
}

int CountControlledDecrees(const DuelStateData& data, Player player) {
  int count = 0;
  for (std::int16_t id = 1; id <= 16; ++id) {
    if (rules::ControlsDecree(data, player, id)) ++count;
  }
  return count;
}

bool IsUnconstructedWonder(const DuelStateData& data, std::int16_t id,
                           Player player) {
  const MaterialPlacement& placement =
      data.materials[Material(MaterialKind::kWonder, id)];
  return placement.zone == Zone::kPlayerArea &&
         placement.owner == player &&
         !HasFlag(placement, MaterialFlag::kConstructed);
}

bool DecreeInPlay(const DuelStateData& data, std::int16_t id) {
  return data.materials[Material(MaterialKind::kDecree, id)].zone ==
         Zone::kBoard;
}

int ChoiceResourceCount(std::uint16_t mask) {
  int count = 0;
  for (std::size_t resource =
           static_cast<std::size_t>(generated::Resource::kClay);
       resource <
       static_cast<std::size_t>(generated::Resource::kCount);
       ++resource) {
    if ((mask & (1U << resource)) != 0) ++count;
  }
  return count;
}

double BuildingCardValue(const DuelStateData& data, Player player,
                         MaterialIndex material,
                         const rules::PaymentQuote& payment) {
  const std::optional<MaterialRef> ref = ToMaterialRef(material);
  if (!ref || ref->kind != MaterialKind::kBuilding) return 0;
  const generated::BuildingData& building =
      generated::kBuildings[ref->id - 1];
  double value = 1.8 * building.item.victory_points +
                 3.5 * building.item.military +
                 0.3 * building.item.coins +
                 (building.item.scientific_symbol > 0 ? 5.0 : 0.0);
  for (std::size_t resource =
           static_cast<std::size_t>(generated::Resource::kClay);
       resource <
       static_cast<std::size_t>(generated::Resource::kCount);
       ++resource) {
    value += 2.0 * building.resources.values[resource];
    if (building.fixed_price_resources.values[resource] > 0) {
      value += 1.5;
    }
  }
  value +=
      0.8 * ChoiceResourceCount(building.item.resource_choice_mask);
  if (building.subtype == generated::BuildingSubtype::kPolitician) {
    value += 4;
  }
  if (building.subtype == generated::BuildingSubtype::kConspirator) {
    value += 3;
  }
  if (payment.chain_free) value += 2;
  value -= 0.35 * payment.coin_cost;
  if (payment.coin_cost > data.players[player].coins) value -= 6;
  return value;
}

struct PaymentOutlook {
  double card_access = 0;
  double affordability = 0;
  double average = 0;
};

PaymentOutlook BuildPaymentOutlook(
    const DuelStateData& data, Player player,
    const std::vector<MaterialIndex>& available) {
  PaymentOutlook result;
  if (available.empty()) return result;
  const rules::PaymentTable prices(data, player);
  double best = 0;
  double total_value = 0;
  int affordable = 0;
  double total = 0;
  for (MaterialIndex material : available) {
    const auto plan = prices.Quote(material);
    total += plan.coin_cost;
    if (plan.coin_cost <= data.players[player].coins) ++affordable;
    if (data.current.actor == player) {
      const double value = BuildingCardValue(data, player, material, plan);
      best = std::max(best, value);
      total_value += value;
    }
  }
  result.affordability = static_cast<double>(affordable) / available.size();
  result.average = total / available.size();
  result.card_access =
      best + 0.25 * total_value / available.size() +
      0.4 * std::min<std::size_t>(available.size(), 5);
  return result;
}

struct CityResources {
  std::array<int, 5> production;
  std::array<int, 5> fixed_prices;
};

// The production and fixed-price terms are shared by every unbuilt wonder.
double EconomyStrength(const DuelStateData& data, Player player,
                       const PaymentOutlook& payments, CityResources& city) {
  static const auto links = [] {
    std::array<int, generated::kBuildings.size() + 1> result{};
    for (const auto& building : generated::kBuildings) {
      if (building.linked_building > 0) ++result.at(building.linked_building);
    }
    return result;
  }();
  city.production = rules::ProducedResources(data, player);
  city.fixed_prices.fill(100);
  const auto& resources = city.production;
  double value =
      0.7 * std::log1p(std::max(0, data.players[player].coins)) +
      2.0 * std::accumulate(resources.begin(), resources.end(), 0);
  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kBuildings.size());
       ++id) {
    const generated::BuildingData& building =
        generated::kBuildings[id - 1];
    if (!ConstructedBy(
            data, Material(MaterialKind::kBuilding, id), player)) {
      continue;
    }
    for (std::size_t resource =
             static_cast<std::size_t>(generated::Resource::kClay);
         resource <
         static_cast<std::size_t>(generated::Resource::kCount);
         ++resource) {
      const int fixed_price =
          building.fixed_price_resources.values[resource];
      if (fixed_price > 0) {
        auto& price = city.fixed_prices[resource - 1];
        price = std::min(price, fixed_price);
        value += 1.5 * std::max(1, 3 - fixed_price);
      }
    }
    value +=
        0.6 * ChoiceResourceCount(building.item.resource_choice_mask);
    // Preserve the evaluation order, including repeated floating-point adds.
    for (int n = 0; n < links[id]; ++n) value += 0.35;
  }
  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kWonders.size());
       ++id) {
    if (ConstructedBy(data, Material(MaterialKind::kWonder, id),
                      player)) {
      value +=
          0.8 * ChoiceResourceCount(
                    generated::kWonders[id - 1].item.resource_choice_mask);
    }
  }
  value += 8.0 * payments.affordability;
  value -= 0.25 * payments.average;
  return value;
}

std::array<int, 8> ScientificSymbolCounts(
    const DuelStateData& data, Player player) {
  std::array<int, 8> counts{};
  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kBuildings.size());
       ++id) {
    const generated::BuildingData& building =
        generated::kBuildings[id - 1];
    const MaterialPlacement& placement =
        data.materials[Material(MaterialKind::kBuilding, id)];
    const bool own_symbol =
        ConstructedBy(data, Material(MaterialKind::kBuilding, id),
                      player);
    const bool snake_symbol =
        OwnedBy(data, Material(MaterialKind::kDivinity, 3), player) &&
        placement.owner == 1 - player &&
        HasFlag(placement, MaterialFlag::kConstructed) &&
        HasFlag(placement, MaterialFlag::kSnakeMarked);
    if ((own_symbol || snake_symbol) &&
        building.item.scientific_symbol > 0) {
      ++counts[building.item.scientific_symbol];
    }
  }
  for (std::int16_t id = 1;
       id <=
       static_cast<std::int16_t>(generated::kProgressTokens.size());
       ++id) {
    const generated::ItemData& token =
        generated::kProgressTokens[id - 1];
    if (OwnedBy(data, Material(MaterialKind::kProgress, id), player) &&
        token.scientific_symbol > 0) {
      ++counts[token.scientific_symbol];
    }
  }
  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kDivinities.size());
       ++id) {
    const generated::ItemData& divinity =
        generated::kDivinities[id - 1].item;
    if (OwnedBy(data, Material(MaterialKind::kDivinity, id), player) &&
        divinity.scientific_symbol > 0) {
      ++counts[divinity.scientific_symbol];
    }
  }
  return counts;
}

double ScienceStrength(const DuelStateData& data, Player player, int distinct) {
  const std::array<int, 8> counts =
      ScientificSymbolCounts(data, player);
  int pairs = 0;
  for (int count : counts) pairs += count / 2;
  double progress_value = 0;
  for (std::int16_t id = 1;
       id <=
       static_cast<std::int16_t>(generated::kProgressTokens.size());
       ++id) {
    if (!OwnedBy(data, Material(MaterialKind::kProgress, id), player)) {
      continue;
    }
    progress_value +=
        1.0 + 0.2 * generated::kProgressTokens[id - 1].victory_points;
  }
  return 4.0 * distinct +
         1.5 * pairs + progress_value;
}

double PoliticsStrength(const DuelStateData& data, Player player) {
  double value = 0;
  for (std::size_t chamber = 0; chamber < 6; ++chamber) {
    const int own = data.senate_influence[player][chamber];
    const int opponent =
        data.senate_influence[1 - player][chamber];
    if (own > opponent) value += 3;
    value += 0.25 * (own - opponent);
    if (own == opponent && own > 0) value += 0.25;
  }
  value +=
      1.5 * CountControlledDecrees(data, player) +
      0.1 * data.senate_reserve[player];
  return value;
}

int OfferingDiscount(const DuelStateData& data, Player player) {
  int discount = 0;
  for (std::int16_t id = 1;
       id <=
       static_cast<std::int16_t>(generated::kOfferingTokens.size());
       ++id) {
    if (OwnedBy(data, Material(MaterialKind::kOffering, id), player)) {
      discount += generated::kOfferingTokens[id - 1].discount;
    }
  }
  return discount;
}

double DivinityValue(const generated::DivinityData& divinity) {
  return 2.0 + 4.0 * divinity.item.military +
         1.5 * divinity.item.victory_points +
         0.3 * divinity.item.coins +
         (divinity.item.scientific_symbol > 0 ? 8.0 : 0.0);
}

int DivinityActivationCost(const DuelStateData& data, Player player,
                           std::int16_t id,
                           const MaterialPlacement& placement) {
  int printed_cost = placement.position + 2;
  if (data.tracks.game_start_player == player) {
    printed_cost = 9 - placement.position;
  }
  return rules::PantheonActivationCost(
      data, player, printed_cost, id == 16,
      OfferingDiscount(data, player));
}

double PantheonStrength(const DuelStateData& data, Player player) {
  double value = 0.6 * OfferingDiscount(data, player);
  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kDivinities.size());
       ++id) {
    const MaterialIndex material =
        Material(MaterialKind::kDivinity, id);
    const MaterialPlacement& placement = data.materials[material];
    const double divinity_value =
        DivinityValue(generated::kDivinities[id - 1]);
    if (OwnedBy(data, material, player)) {
      value += divinity_value;
      continue;
    }
    if (placement.zone != Zone::kPantheon ||
        !HasFlag(placement, MaterialFlag::kFaceUp)) {
      continue;
    }
    const int cost =
        DivinityActivationCost(data, player, id, placement);
    if (cost <= data.players[player].coins) {
      value += 0.35 * divinity_value +
               0.15 * (data.players[player].coins - cost);
    }
  }
  return value;
}

double ConspiracyValue(const DuelStateData& data, Player player) {
  double value = 0;
  for (std::int16_t id = 1; id <= 16; ++id) {
    const std::optional<MaterialIndex> material =
        ToMaterialIndex({MaterialKind::kConspiracy, id});
    if (!material) continue;
    const MaterialPlacement& placement = data.materials[*material];
    if (placement.owner != player) continue;
    if (HasFlag(placement, MaterialFlag::kTriggered)) continue;
    if (placement.zone == Zone::kPlayerArea) value += 1.5;
    if (placement.zone == Zone::kConspiracyFoundation) value += 2.5;
    if (HasFlag(placement, MaterialFlag::kPrepared)) value += 2;
  }
  return value;
}

double WonderPotential(const generated::WonderData& wonder) {
  double value = 1.5 * wonder.item.victory_points +
                 0.3 * wonder.item.coins +
                 4.0 * wonder.item.military +
                 0.4 * wonder.opponent_coin_loss +
                 (wonder.extra_turn ? 2.5 : 0.0) +
                 0.8 * ChoiceResourceCount(
                           wonder.item.resource_choice_mask);
  if (wonder.discard_opponent_building !=
      generated::BuildingType::kNone) {
    value += 2.5;
  }
  if (wonder.progress_token_from_box) value += 3.5;
  switch (wonder.item.id) {
    case 5:
      value += 3;
      break;
    case 13:
      value += 3;
      break;
    case 14:
      value += 3;
      break;
    case 15:
      value += 2;
      break;
    case 16:
      value += 4;
      break;
    default:
      break;
  }
  return value;
}

int EstimatedWonderCost(const CityResources& city,
                        const CityResources& opponent,
                        const generated::WonderData& wonder) {
  int cost = wonder.item.cost[generated::Resource::kCoin];
  for (std::size_t resource = 0; resource < 5; ++resource) {
    const int shortage = std::max(
        0, static_cast<int>(wonder.item.cost.values[resource + 1]) -
               city.production[resource]);
    const int price =
        std::min(city.fixed_prices[resource],
                 2 + opponent.production[resource]);
    cost += shortage * price;
  }
  return cost;
}

double WonderValue(const DuelStateData& data, Player player,
                   const std::array<CityResources, 2>& cities) {
  double value = 0;
  for (std::int16_t id = 1; id <= 16; ++id) {
    const MaterialIndex material = Material(MaterialKind::kWonder, id);
    const MaterialPlacement& placement = data.materials[material];
    if (placement.owner != player ||
        placement.zone != Zone::kPlayerArea) {
      continue;
    }
    const generated::WonderData& wonder =
        generated::kWonders[id - 1];
    if (HasFlag(placement, MaterialFlag::kConstructed)) {
      value += 1.5 * wonder.item.victory_points +
               0.8 * ChoiceResourceCount(
                         wonder.item.resource_choice_mask);
      if (id == 15) value += 2;
    } else {
      const int cost = EstimatedWonderCost(cities[player], cities[1 - player], wonder);
      const double affordability =
          cost <= data.players[player].coins ? 1.0 : 0.35;
      value += affordability * WonderPotential(wonder);
    }
  }
  return value;
}

double ThreatProgress(int progress, int victory) {
  if (progress >= victory) return 1.25;
  if (progress == victory - 1) return 1;
  if (progress == victory - 2) return 0.4;
  return 0.08 * static_cast<double>(progress) / victory;
}

int OrientedConflict(const DuelStateData& data) {
  if (data.tracks.game_start_player == 0) {
    return data.tracks.conflict_position;
  }
  if (data.tracks.game_start_player == 1) {
    return -data.tracks.conflict_position;
  }
  return 0;
}

double MinervaValueForPlayerZero(const DuelStateData& data) {
  if (!data.tracks.minerva_position ||
      (data.tracks.game_start_player != 0 &&
       data.tracks.game_start_player != 1)) {
    return 0;
  }
  const int token = *data.tracks.minerva_position;
  const int conflict = data.tracks.conflict_position;
  if (token == conflict) return 0;
  const bool protects_player_zero =
      data.tracks.game_start_player == 0 ? token < conflict
                                         : token > conflict;
  const double proximity =
      1.0 / std::max(1, std::abs(token - conflict));
  return (protects_player_zero ? 1.0 : -1.0) *
         (4.0 + 4.0 * proximity);
}

EvaluationBreakdown PlayerZeroValue(
    const DuelStateData& data, const std::vector<MaterialIndex>& available) {
  EvaluationBreakdown value;
  if (data.terminal.reason != TerminalReason::kNone &&
      data.terminal.reason != TerminalReason::kDraw) {
    value.terminal = data.terminal.winner == 0 ? 100000 : -100000;
  }

  const int conflict = OrientedConflict(data);
  const int science0 = rules::DistinctScientificSymbols(data, 0);
  const int science1 = rules::DistinctScientificSymbols(data, 1);
  const int chambers0 = CountControlledChambers(data, 0);
  const int chambers1 = CountControlledChambers(data, 1);
  value.immediate_threat =
      8000 *
      ClampUnit(
          ThreatProgress(std::max(0, conflict), 9) -
          ThreatProgress(std::max(0, -conflict), 9) +
          ThreatProgress(science0, 6) -
          ThreatProgress(science1, 6) +
          ThreatProgress(chambers0, 6) -
          ThreatProgress(chambers1, 6));

  const PaymentOutlook payments0 =
      BuildPaymentOutlook(data, 0, available);
  const PaymentOutlook payments1 =
      BuildPaymentOutlook(data, 1, available);
  std::array<CityResources, 2> cities;
  const double economy0 = EconomyStrength(data, 0, payments0, cities[0]);
  const double economy1 = EconomyStrength(data, 1, payments1, cities[1]);
  value.economy = 40 * ClampUnit((economy0 - economy1) / 20.0);

  const double military_position =
      static_cast<double>(conflict) / 9.0;
  value.military =
      75 * std::copysign(
               std::pow(std::abs(military_position), 1.7),
               military_position) +
      MinervaValueForPlayerZero(data);
  value.science =
      90 * ClampUnit(
               (ScienceStrength(data, 0, science0) -
                ScienceStrength(data, 1, science1)) /
               30.0);
  value.politics =
      90 * ClampUnit(
               (PoliticsStrength(data, 0) -
                PoliticsStrength(data, 1)) /
               24.0);

  value.pantheon =
      45 * ClampUnit(
               (PantheonStrength(data, 0) -
                PantheonStrength(data, 1)) /
               20.0);
  value.conspiracy =
      45 * ClampUnit(
               (ConspiracyValue(data, 0) -
                ConspiracyValue(data, 1)) /
               10.0);
  value.wonders =
      55 * ClampUnit(
               (WonderValue(data, 0, cities) -
                WonderValue(data, 1, cities)) /
               20.0);

  if (data.current.actor == 0) {
    value.tempo = 12;
  } else if (data.current.actor == 1) {
    value.tempo = -12;
  }
  if (data.current.actor == 0) {
    value.card_access = 2.5 * payments0.card_access;
  } else if (data.current.actor == 1) {
    value.card_access = -2.5 * payments1.card_access;
  }
  value.victory_points =
      30 * ClampUnit(
               static_cast<double>(rules::CivilianScore(data, 0) -
                                   rules::CivilianScore(data, 1)) /
               50.0);
  return value;
}

// Different hidden decks often lead to exactly the same leaf evaluation.
// The evaluator reads the draft through the ordered available set only.
// Keep every owned placement and public track. Unowned face-down board
// cards are inert here: only controlled decrees and face-up gods contribute.
// HasImmediateWinPotential runs separately and still sees the complete world.
struct ScorePosition {
  Player actor;
  decltype(DuelStateData::players) players;
  decltype(DuelStateData::senate_influence) influence;
  decltype(DuelStateData::senate_reserve) reserve;
  GlobalTracks tracks;
  TerminalResult terminal;
  std::array<std::uint64_t, generated::kMaterialCount> materials;

  bool operator==(const ScorePosition&) const = default;
};

EvaluationBreakdown ScoreLeaf(const DuelStateData& data) {
  const auto available = rules::AvailableDraftBuildings(data, data.tracks.age);
  ScorePosition key{data.current.actor, data.players, data.senate_influence,
                    data.senate_reserve, data.tracks, data.terminal, {}};
  for (std::size_t i = 0; i < data.materials.size(); ++i) {
    const auto& p = data.materials[i];
    if (p.owner < 0) {
      if (p.zone != Zone::kBoard && p.zone != Zone::kPantheon) continue;
      if (!HasFlag(p, MaterialFlag::kFaceUp)) continue;
    }
    key.materials[i] = 1 | (static_cast<std::uint64_t>(p.zone) << 1) |
                       (static_cast<std::uint64_t>(p.owner + 1) << 8) |
                       (static_cast<std::uint64_t>(p.position + 32768) << 16) |
                       (static_cast<std::uint64_t>(p.flags) << 32) |
                       (static_cast<std::uint64_t>(p.known_to) << 48);
  }
  static_assert(static_cast<int>(Zone::kCount) <= 64);
  for (auto material : available) key.materials[material] |= 1ULL << 7;

  std::uint64_t hash = data.players[0].coins + 37ULL * data.players[1].coins;
  // Use independent chains for the slot hint. Equality still checks the
  // entire key, including positions with identical flags.
  std::uint64_t odd = 0;
  for (std::size_t i = 0; i + 1 < key.materials.size(); i += 2) {
    hash = (hash ^ key.materials[i]) * 0x100000001B3ULL;
    odd = (odd ^ key.materials[i + 1]) * 0x100000001B3ULL;
  }
  hash ^= std::rotl(odd, 27) ^ key.materials.back();
  for (const auto& row : key.influence) {
    for (auto n : row) hash = (hash ^ n) * 0x100000001B3ULL;
  }
  struct Entry {
    ScorePosition key;
    EvaluationBreakdown value;
  };
  static thread_local std::vector<std::optional<Entry>> cache(256);
  hash ^= hash >> 32;
  hash ^= hash >> 16;
  hash ^= hash >> 8;
  auto& slot = cache[hash % cache.size()];
  if (slot && slot->key == key) {
#if !defined(NDEBUG) || defined(DUEL_ENABLE_INVARIANT_CHECKS)
    using Bytes = std::array<std::uint64_t, 12>;
    if (std::bit_cast<Bytes>(slot->value) !=
        std::bit_cast<Bytes>(PlayerZeroValue(data, available))) {
      throw std::logic_error("inconsistent cached leaf evaluation");
    }
#endif
    return slot->value;
  }
  const auto value = PlayerZeroValue(data, available);
  slot.emplace(Entry{key, value});
  return value;
}

EvaluationBreakdown Negate(EvaluationBreakdown value) {
  value.terminal = -value.terminal;
  value.immediate_threat = -value.immediate_threat;
  value.economy = -value.economy;
  value.military = -value.military;
  value.science = -value.science;
  value.politics = -value.politics;
  value.pantheon = -value.pantheon;
  value.conspiracy = -value.conspiracy;
  value.wonders = -value.wonders;
  value.tempo = -value.tempo;
  value.card_access = -value.card_access;
  value.victory_points = -value.victory_points;
  return value;
}

}

double EvaluationBreakdown::Total() const {
  const std::array<double, 12> values{{
      terminal, immediate_threat, economy, military, science, politics,
      pantheon, conspiracy, wonders, tempo, card_access, victory_points,
  }};
  double total = 0;
  for (double value : values) {
    if (!std::isfinite(value)) {
      throw std::runtime_error("duel heuristic produced a non-finite value");
    }
    total += value;
  }
  return total;
}

EvaluationBreakdown DuelHeuristic::EvaluateState(
    const DuelState& state, Player player) const {
  if (player != 0 && player != 1) {
    throw std::invalid_argument("duel heuristic player must be zero or one");
  }
  EvaluationBreakdown value = ScoreLeaf(state.data_);
  if (weights_) {
    const auto& w = *weights_;
    value.immediate_threat *= w[0];
    value.economy *= w[1];
    value.military *= w[2];
    value.science *= w[3];
    value.politics *= w[4];
    value.pantheon *= w[5];
    value.conspiracy *= w[6];
    value.wonders *= w[7];
    value.tempo *= w[8];
    value.card_access *= w[9];
    value.victory_points *= w[10];
  }
  return player == 0 ? value : Negate(value);
}

const DuelHeuristic& DefaultDuelHeuristic() {
  static const DuelHeuristic heuristic;
  return heuristic;
}

bool DuelHeuristic::HasImmediateWinPotential(
    const DuelState& state, Player player) const {
  if (player != 0 && player != 1) {
    throw std::invalid_argument("duel heuristic player must be zero or one");
  }
  const DuelStateData& data = state.data_;
  if (data.tracks.age == 0) return false;
  if (data.tracks.age == 3 ||
      data.current.kind != NodeKind::kPlayerTurn ||
      data.current.actor != player ||
      data.tracks.game_start_player == kInvalidPlayer) {
    return true;
  }
  if (OwnedBy(data, Material(MaterialKind::kProgress, 9), player) ||
      rules::ControlsDecree(data, player, 16) ||
      IsUnconstructedWonder(data, 13, player) ||
      IsUnconstructedWonder(data, 16, player)) {
    return true;
  }

  const int conflict =
      player == data.tracks.game_start_player
          ? data.tracks.conflict_position
          : -data.tracks.conflict_position;
  const int military_gain = DecreeInPlay(data, 9) ? 8 : 4;
  const bool military = conflict + military_gain >= 9;
  const bool science =
      rules::DistinctScientificSymbols(data, player) + 3 >= 6;
  const bool politics =
      CountControlledChambers(data, player) + 3 >= 6;
  return military || science || politics;
}

}
