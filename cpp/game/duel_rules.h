#ifndef SEVEN_WONDERS_DUEL_CPP_GAME_DUEL_RULES_H_
#define SEVEN_WONDERS_DUEL_CPP_GAME_DUEL_RULES_H_

#include <array>
#include <optional>
#include <span>
#include <vector>

#include "cpp/game/seven_wonders_duel.h"

namespace open_spiel::seven_wonders_duel::rules {

struct PaymentPlan {
  int coin_cost = 0;
  int trade_cost = 0;
  bool chain_free = false;
  std::vector<generated::Resource> choice_resources;
  generated::Resource ignored_cost = generated::Resource::kCount;
  friend bool operator==(const PaymentPlan&, const PaymentPlan&) = default;
};

struct PaymentQuote {
  int coin_cost;
  bool chain_free;
  friend bool operator==(const PaymentQuote&, const PaymentQuote&) = default;
};

// Reuse one production/price scan across all cards at a decision boundary.
// The referenced state must remain unchanged while quoting.
class PaymentTable {
 public:
  PaymentTable(const DuelStateData& data, Player player);
  PaymentQuote Quote(MaterialIndex target) const {
    return Search(target, nullptr);
  }
  std::vector<PaymentPlan> Plans(MaterialIndex target) const;

 private:
  PaymentQuote Search(MaterialIndex target,
                      std::vector<PaymentPlan>* plans) const;

  static constexpr auto kResources =
      static_cast<std::size_t>(generated::Resource::kCount);
  const DuelStateData& data_;
  Player player_;
  std::array<int, kResources> production_{};
  std::array<int, kResources> prices_{};
  std::array<std::uint16_t,
             generated::kWonders.size() + generated::kBuildings.size()> masks_{};
  std::size_t source_count_ = 0;
};

std::vector<PaymentPlan> MinimumPaymentPlans(const DuelStateData& data,
                                             Player player,
                                             MaterialIndex target);
PaymentPlan MinimumPayment(const DuelStateData& data, Player player,
                           MaterialIndex target);
std::optional<Player> ChamberController(const DuelStateData& data, int chamber);
std::optional<Player> DecreeController(const DuelStateData& data,
                                       std::int16_t id);
bool ControlsDecree(const DuelStateData& data, Player player,
                    std::int16_t id);
int PantheonActivationCost(const DuelStateData& data, Player player,
                           int printed_cost, bool gate, int offering_discount);
int PantheonActivationCost(const DuelStateData& data, Player player,
                           MaterialIndex divinity,
                           std::span<const MaterialIndex> offerings);
std::vector<MaterialIndex> AvailableDraftBuildings(const DuelStateData& data,
                                                   int age);
bool HasDraftBuildings(const DuelStateData& data, int age);
int BuiltBuildingCount(const DuelStateData& data, Player player,
                       generated::BuildingType type);
int BuiltWonderCount(const DuelStateData& data);
int DistinctScientificSymbols(const DuelStateData& data, Player player);
std::array<int, 5> ProducedResources(const DuelStateData& data,
                                     Player player);
std::array<int, 10> ScoreCategories(const DuelStateData& data,
                                    Player player);
bool ControlsAllSenateChambers(const DuelStateData& data, Player player);
int CivilianScore(const DuelStateData& data, Player player);
int BlueVictoryPoints(const DuelStateData& data, Player player);

} // namespace open_spiel::seven_wonders_duel::rules

#endif
