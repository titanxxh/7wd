#include <array>
#include <cstdlib>
#include <cstdio>
#include <source_location>
#include <set>
#include <string>

#include "cpp/generated/action_registry.h"
#include "cpp/generated/material_data.h"

namespace generated = open_spiel::seven_wonders_duel::generated;

void Check(bool condition,
           std::source_location location = std::source_location::current()) {
  if (!condition) {
    std::fprintf(stderr, "check failed at line %u\n", location.line());
    std::abort();
  }
}

int main() {
  static_assert(generated::kActionFamilyCount == 41);
  static_assert(generated::kNumDistinctActions == 4506);
  static_assert(generated::kMaterialCount == 183);

  Check(generated::kMaterialSha256.size() == 64);
  Check(generated::kActionSha256 ==
        "2694baad8e30578ec9bdeb834893d0ea9782eeb771f4f32a2e4ca25bc6e75398");

  const auto check_item_ids = [](const auto& items) {
    int expected = 1;
    for (const auto& item : items) Check(item.id == expected++);
  };
  const auto check_nested_item_ids = [](const auto& items) {
    int expected = 1;
    for (const auto& item : items) Check(item.item.id == expected++);
  };
  check_nested_item_ids(generated::kWonders);
  check_nested_item_ids(generated::kBuildings);
  check_item_ids(generated::kProgressTokens);
  check_nested_item_ids(generated::kDivinities);
  check_item_ids(generated::kConspiracies);
  check_item_ids(generated::kDecrees);
  check_nested_item_ids(generated::kMythologyTokens);
  check_nested_item_ids(generated::kOfferingTokens);

  std::size_t material_count = 0;
  for (const auto count : generated::kMaterialCategoryCounts) {
    material_count += count;
  }
  Check(material_count == generated::kMaterialCount);
  for (const auto hash : generated::kMaterialCategorySha256) {
    Check(hash.size() == 64);
  }
  for (const auto& input : generated::kMaterialInputFiles) {
    Check(!input.path.empty());
    Check(input.sha256.size() == 64);
  }

  const auto& pyramids = generated::kWonders[0];
  Check(pyramids.item.cost[generated::Resource::kPapyrus] == 1);
  Check(pyramids.item.cost[generated::Resource::kStone] == 3);
  Check(pyramids.item.victory_points == 9);
  const auto& great_lighthouse = generated::kWonders[2];
  Check(great_lighthouse.item.resource_choice_mask ==
        ((1U << static_cast<unsigned>(generated::Resource::kWood)) |
         (1U << static_cast<unsigned>(generated::Resource::kStone)) |
         (1U << static_cast<unsigned>(generated::Resource::kClay))));
  Check(generated::kWonders[3].extra_turn);
  Check(generated::kWonders[5].progress_token_from_box);
  Check(generated::kWonders[8].discard_opponent_building ==
        generated::BuildingType::kBrown);
  Check(generated::kWonders[10].opponent_coin_loss == 3);

  const auto& lumber_yard = generated::kBuildings[0];
  Check(lumber_yard.age == 1);
  Check(lumber_yard.type == generated::BuildingType::kBrown);
  Check(lumber_yard.resources[generated::Resource::kWood] == 1);
  Check(generated::kBuildings[17]
            .fixed_price_resources[generated::Resource::kStone] == 1);
  Check(generated::kBuildings[28].linked_building == 9);
  Check(generated::kBuildings[56].coins_per_building_type ==
        generated::BuildingType::kGrey);
  Check(generated::kBuildings[56].coins_per_building_amount == 3);
  Check(generated::kBuildings[55].coins_per_wonder == 2);
  Check(generated::kBuildings[68].guild_reward_wonders);
  Check(generated::kBuildings[71].guild_reward_coin_triplets);
  Check(generated::kBuildings[67].guild_reward_building_types_mask ==
        ((1U << static_cast<unsigned>(generated::BuildingType::kBrown)) |
         (1U << static_cast<unsigned>(generated::BuildingType::kGrey))));
  Check(generated::kBuildings[73].subtype ==
        generated::BuildingSubtype::kPolitician);
  Check(generated::kBuildings[73].senate_section == 1);
  Check(generated::kBuildings[12].item.scientific_symbol == 6);
  Check(generated::kBuildings[8].item.military == 1);
  Check(generated::kBuildings[16].item.coins == 4);

  Check(generated::kDivinities[0].type == 1);
  Check(generated::kMythologyTokens[5].item.id == 6);
  Check(generated::kMythologyTokens[5].type == 3);
  Check(generated::kOfferingTokens[0].discount == 2);

  std::set<generated::CanonicalAction> actions;
  std::set<std::string> strings;
  int family_action_count = 0;
  for (const auto& family : generated::kActionFamilies) {
    Check(!family.controller.empty());
    Check(!family.name.empty());
    Check(family.minimum_argument_count <= family.maximum_argument_count);
    family_action_count += family.count;
  }
  Check(family_action_count == generated::kNumDistinctActions);
  for (generated::ActionId id = 0; id < generated::kNumDistinctActions; ++id) {
    const auto* action = generated::DecodeAction(id);
    Check(action != nullptr);
    Check(action->argument_count <= action->arguments.size());
    for (std::size_t i = action->argument_count; i < action->arguments.size(); ++i) {
      Check(action->arguments[i] == generated::kUnusedArgument);
    }
    Check(actions.emplace(*action).second);
    Check(generated::EncodeAction(*action) == id);

    const auto text = generated::ActionToString(id);
    Check(!text.empty());
    Check(strings.emplace(text).second);
    Check(generated::ParseAction(text) == id);
  }
  Check(generated::DecodeAction(-1) == nullptr);
  Check(generated::DecodeAction(generated::kNumDistinctActions) == nullptr);
  Check(!generated::ParseAction("unknown()"));
  Check(!generated::ParseAction(
      "activate_divinity(divinityId=1,offeringTokenIds=[2,1])"));
  Check(!generated::ParseAction(
      "activate_divinity(divinityId=1,offeringTokenIds=[1,1])"));
  const std::array<std::string_view, 8> offering_actions{
      "activate_divinity(divinityId=1,offeringTokenIds=[])",
      "activate_divinity(divinityId=1,offeringTokenIds=[1])",
      "activate_divinity(divinityId=1,offeringTokenIds=[1,2])",
      "activate_divinity(divinityId=1,offeringTokenIds=[1,2,3])",
      "activate_divinity(divinityId=1,offeringTokenIds=[1,3])",
      "activate_divinity(divinityId=1,offeringTokenIds=[2])",
      "activate_divinity(divinityId=1,offeringTokenIds=[2,3])",
      "activate_divinity(divinityId=1,offeringTokenIds=[3])",
  };
  generated::ActionId previous_offering_id = -1;
  for (const auto text : offering_actions) {
    const auto id = generated::ParseAction(text);
    Check(id && *id > previous_offering_id);
    previous_offering_id = *id;
  }

  generated::CanonicalAction valid{
      generated::ActionKind::kActivateDivinity,
      {1, 1, 2, generated::kUnusedArgument},
      3};
  Check(generated::EncodeAction(valid).has_value());

  auto duplicate_offering = valid;
  duplicate_offering.arguments = {1, 1, 1, generated::kUnusedArgument};
  Check(!generated::EncodeAction(duplicate_offering));

  auto unordered_offering = valid;
  unordered_offering.arguments = {1, 2, 1, generated::kUnusedArgument};
  Check(!generated::EncodeAction(unordered_offering));

  auto wrong_count = valid;
  wrong_count.argument_count = 2;
  Check(!generated::EncodeAction(wrong_count));

  wrong_count = valid;
  wrong_count.argument_count = 4;
  Check(!generated::EncodeAction(wrong_count));

  auto used_tail = valid;
  used_tail.arguments[3] = 3;
  Check(!generated::EncodeAction(used_tail));

  generated::CanonicalAction theater_default{
      generated::ActionKind::kChooseDivinityFromDeck,
      {1, generated::kUnusedArgument, generated::kUnusedArgument,
       generated::kUnusedArgument},
      1};
  generated::CanonicalAction theater_explicit{
      generated::ActionKind::kChooseDivinityFromDeck,
      {1, 2, generated::kUnusedArgument, generated::kUnusedArgument},
      2};
  const auto default_id = generated::EncodeAction(theater_default);
  const auto explicit_id = generated::EncodeAction(theater_explicit);
  Check(default_id && explicit_id && default_id != explicit_id);
  Check(generated::EncodeAction(theater_default) == default_id);
}
