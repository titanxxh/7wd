#include "cpp/bots/duel_strategist.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "cpp/game/duel_rules.h"

namespace open_spiel::seven_wonders_duel {
namespace {

using generated::BuildingSubtype;
using generated::BuildingType;
using generated::Resource;

// ---------------------------------------------------------------------------
// Tables. Values are victory-point equivalents; age columns are I, II, III.
// ---------------------------------------------------------------------------

// Route-threat probability by the number of own turns still needed.
constexpr std::array<double, 7> kTurnThreat{{1.0, 0.55, 0.28, 0.13, 0.06,
                                             0.025, 0.01}};
// Military push sources (v10). kTurnThreat already prices the contest for
// the cards, so a source counts by how sure its shields are: a red card
// that can be taken now fully (for either player: the mover's chance to
// take or deny it is not modelled), a covered card of the current age
// less, a card of a later age less again and less for every further age;
// a chain makes a card surer, an unaffordable one less sure. Sources only
// one player can use (Mars, the Gate when Mars tops its deck, Hades, the
// Mausoleum, an unprepared Coup) need a purchase or a setup turn first.
constexpr double kRedAccessible = 1.0;
constexpr double kRedCovered = 0.85;
constexpr double kRedLaterAge = 0.7;
constexpr double kRedAgeDecay = 0.85;
constexpr double kRedChain = 0.15;
constexpr double kRedUnaffordable = 0.7;
constexpr double kExclusiveSource = 0.6;
// Unbuilt shield wonders count at this share of their expected shields.
constexpr double kWonderSource = 0.9;
// Shields per turn once every source is used up.
constexpr double kPushTail = 0.5;
// Minerva on the way cancels the push batch that reaches her square: one
// turn more.
constexpr double kMinervaTurns = 1.0;
// TurnThreat's table in logs, for SmoothTurnThreat.
const std::array<double, 7> kLogTurnThreat = [] {
  std::array<double, 7> logs{};
  for (std::size_t index = 0; index < logs.size(); ++index) {
    logs[index] = std::log(kTurnThreat[index]);
  }
  return logs;
}();
// Agora military tokens: Senate effect of the inner and outer token, and
// the weight that keeps the tokens a tie-break (Neptune's discard and
// apply choices), not a route.
constexpr double kInnerToken = 2.0;
constexpr double kOuterToken = 3.5;
constexpr double kTokenWeight = 0.1;
// Share of a route lost to the opponent's military threat: the pawn moves
// every turn, the other routes take longer.
constexpr double kMilitaryRace = 1.0;
// Science: chance that one source of a missing symbol is denied, and the
// extra discount for every further symbol still needed.
constexpr double kScienceMissOdds = 0.45;
constexpr std::array<double, 7> kScienceDecay{{1.0, 1.0, 0.55, 0.25, 0.1,
                                               0.04, 0.015}};
// Value of a certain sudden-death win, before the score margin it overturns.
constexpr double kSuddenDeathValue = 45;

// Decree value for its controller by age (video 2.1, Frankenstain's list
// with the author's adjustments). Decree 12 also feeds Senate power.
constexpr std::array<std::array<double, 3>, 16> kDecreeValue{{
    {1.5, 3.0, 3.5},  // 1 coins per blue built
    {0.8, 1.2, 1.0},  // 2 coins per green built
    {1.2, 2.2, 2.5},  // 3 coins per yellow built
    {1.0, 2.0, 2.5},  // 4 coins per red built
    {3.5, 3.5, 1.5},  // 5 yellow ignores one symbol
    {1.5, 2.0, 2.5},  // 6 red ignores one symbol
    {2.0, 1.5, 0.5},  // 7 green ignores one symbol
    {2.5, 2.5, 1.5},  // 8 wonders cost one resource less
    {0.5, 3.0, 3.5},  // 9 military decree
    {2.5, 2.0, 1.0},  // 10 raw-material discount
    {2.5, 2.0, 1.0},  // 11 manufactured-good discount
    {2.5, 2.0, 0.3},  // 12 +2 blue for Senate actions (plus Senate power)
    {3.5, 2.5, 1.5},  // 13 +2 coins when discarding
    {1.5, 2.5, 2.0},  // 14 coins per wonder built
    {0.3, 2.0, 3.5},  // 15 use the opponent's chains
    {1.5, 2.5, 3.0},  // 16 extra turn after a conspirator
}};

// Lasting value of an owned progress token (instant parts are already in
// the state). Video 2.3: Strategy and Theology are S tier; Urbanism beats
// Economy as income; Corruption powers the political route.
constexpr std::array<std::array<double, 3>, 15> kProgressValue{{
    {0, 0, 0},        // 1 Agriculture (coins and VP already counted)
    {0, 0, 0},        // 2 Architecture (per unbuilt wonder, below)
    {3.0, 2.5, 1.5},  // 3 Economy
    {0, 0, 0},        // 4 Law (scientific symbol)
    {2.0, 1.5, 0.5},  // 5 Masonry
    {0, 0, 0},        // 6 Mathematics (civilian score)
    {0, 0, 0},        // 7 Philosophy (civilian score)
    {4.5, 4.0, 2.5},  // 8 Strategy
    {0, 0, 0},        // 9 Theology (every wonder becomes a flip, below)
    {2.5, 2.0, 0.8},  // 10 Urbanism
    {3.0, 2.5, 1.0},  // 11 Corruption
    {2.0, 1.5, 0.5},  // 12 Organized Crime
    {0, 0, 0},        // 13 Mysticism (civilian score)
    {1.5, 1.5, 1.5},  // 14 Poliorcetics
    {1.5, 1.5, 1.0},  // 15 Engineering
}};

// Effect value of an unbuilt wonder, excluding VP and the extra turn, which
// are valued separately (video 2.4).
constexpr std::array<double, 16> kWonderEffect{{
    0.0,  // 1 Pyramids: 9 VP and nothing else
    0.0,  // 2 Colossus: 2 shields, valued as a push source only
    2.5,  // 3 Great Lighthouse: raw-material choice
    6.0,  // 4 Temple of Artemis: 12 coins
    4.5,  // 5 Mausoleum: build from discard
    3.5,  // 6 Great Library: progress token from the box
    3.5,  // 7 Piraeus: manufactured-good choice
    3.5,  // 8 Hanging Gardens: 6 coins
    1.5,  // 9 Statue of Zeus: shield (push source), destroy a brown card
    0.0,  // 10 Sphinx: VP and extra turn only
    3.5,  // 11 Appian Way: +3/-3 coins
    2.0,  // 12 Circus Maximus: shield (push source), destroy a grey card
    5.0,  // 13 Curia Julia: for Ra; its owner uses CuriaJuliaEffect
    4.5,  // 14 Knossos: place and move influence
    2.5,  // 15 Sanctuary: Pantheon discount
    6.0,  // 16 Divine Theater: free divinity
}};

// Ages I and II: decree 12 held by a single cube grants half its extra
// Senate actions (one opposing cube ties the chamber).
constexpr double kDecreeHoldOneCube = 0.5;

// Value per owned yellow card of the coin it adds to every later discard,
// scaled by age in YellowDiscardValue.
constexpr double kYellowDiscardScale = 2.0;

// Lasting value of every conspiracy owned, triggered or not.
constexpr double kConspiracyHeld = 2.5;

// Owned, untriggered conspiracy potential before context (video 2.3).
constexpr std::array<double, 16> kConspiracyValue{{
    6.0,  // 1 Extortion
    1.0,  // 2 Blackmail (plus stolen coins)
    2.5,  // 3 Expropriation
    2.5,  // 4 Swindle
    1.5,  // 5 Obscurantism
    3.0,  // 6 Coup (shields also enter the military threat)
    3.5,  // 7 Property Fraud
    4.5,  // 8 Treason
    5.0,  // 9 Political Maneuver
    5.0,  // 10 Espionage
    4.0,  // 11 Turn of Events
    1.5,  // 12 Embezzlement (plus coin swing)
    3.0,  // 13 Foreclosure
    3.5,  // 14 Coercion
    3.0,  // 15 Insider Influence
    2.0,  // 16 Sabotage
}};

constexpr double AgeValue(const std::array<double, 3>& values, int age) {
  return values[std::clamp(age, 1, 3) - 1];
}

// ---------------------------------------------------------------------------
// Material helpers.
// ---------------------------------------------------------------------------

bool HasFlag(const MaterialPlacement& placement, MaterialFlag flag) {
  return (placement.flags & static_cast<MaterialFlags>(flag)) != 0;
}

MaterialIndex Material(MaterialKind kind, int id) {
  const std::optional<MaterialIndex> material =
      ToMaterialIndex({kind, static_cast<std::int16_t>(id)});
  if (!material) {
    throw std::runtime_error("strategist material is invalid");
  }
  return *material;
}

bool OwnedBy(const DuelStateData& data, MaterialIndex material,
             Player player) {
  const MaterialPlacement& placement = data.materials[material];
  return placement.zone == Zone::kPlayerArea && placement.owner == player;
}

bool ConstructedBy(const DuelStateData& data, MaterialIndex material,
                   Player player) {
  return OwnedBy(data, material, player) &&
         HasFlag(data.materials[material], MaterialFlag::kConstructed);
}

bool FaceUp(const MaterialPlacement& placement) {
  return placement.known_to == kKnownToBoth &&
         HasFlag(placement, MaterialFlag::kFaceUp);
}

int ResourceSlot(Resource resource) {
  return static_cast<int>(resource) - static_cast<int>(Resource::kClay);
}

// ---------------------------------------------------------------------------
// Per-state facts shared by all terms.
// ---------------------------------------------------------------------------

constexpr int kNoMinerva = 100;

struct Facts {
  int age = 1;
  bool player_turn = false;
  Player actor = kInvalidPlayer;
  Player start = 0;
  std::array<int, 2> coins{};
  // Treasury plus Astarte coins: what the engine lets a player pay with.
  std::array<int, 2> spendable{};
  std::array<int, 2> civilian{};
  std::array<int, 2> distinct{};
  std::array<std::array<int, 8>, 2> symbols{};
  // Symbols on constructed buildings only (what Nisaba can copy).
  std::array<std::array<int, 8>, 2> building_symbols{};
  std::array<std::array<double, 5>, 2> production{};
  // Printed production only (rules::ProducedResources).
  std::array<std::array<int, 5>, 2> printed{};
  std::array<std::array<bool, 5>, 2> fixed_price{};
  std::array<int, 2> blue{};
  std::array<int, 2> senate_actions{};
  // Senate actions without decree 12, and the share of decree 12's extra
  // actions that counts (half while one opposing cube would tie its chamber).
  std::array<int, 2> senate_actions_bare{};
  std::array<double, 2> senate_hold{1.0, 1.0};
  std::array<int, 2> senators{};
  std::array<int, 2> oriented_conflict{};
  std::array<bool, 2> strategy{};
  std::array<bool, 2> prepared_coup{};
  // Coup owned but not prepared yet.
  std::array<bool, 2> unprepared_coup{};
  // Military push sources: expected shields of one own turn each, largest
  // first (FillPushSources).
  std::array<std::vector<double>, 2> push_sources;
  // Minerva's square as each player pushes (oriented like
  // oriented_conflict), or kNoMinerva.
  std::array<int, 2> minerva_square{kNoMinerva, kNoMinerva};
  std::array<bool, 2> prepared_maneuver{};
  // A prepared, untriggered Turn of Events: before the main action it may
  // discard one or two face-up available cards.
  std::array<bool, 2> turn_of_events{};
  // Turn of Events owned but not prepared yet: preparing it takes a card
  // like any turn, and it can be triggered from the next turn on.
  std::array<bool, 2> unprepared_turn_of_events{};
  // A prepared, untriggered Property Fraud: before the main action it builds
  // a face-up, non-senator card of the structure's row 1. Row 1 covers no
  // card, but its cards are safe cards now or once uncovered, so building
  // one can change who opens.
  std::array<bool, 2> property_fraud{};
  // Property Fraud owned but not prepared: Curia Julia can trigger it.
  std::array<bool, 2> unprepared_property_fraud{};
  // Such a card is there.
  bool last_row_target = false;
  // Such a card without shields is there (a shield would break a level
  // military track).
  bool fraud_target = false;
  std::array<int, 2> offering_discount{};
  // Discount of each owned offering token; a token pays for one activation.
  std::array<std::vector<int>, 2> offerings;
  std::array<std::vector<int>, 2> unbuilt_wonders;
  std::array<std::vector<int>, 2> built_wonder_ids;
  std::array<int, 2> built_wonders{};
  int total_built_wonders = 0;
  std::array<bool, 8> symbol_in_pool{};
  // Sources of each symbol still to be had: draft-pool cards of this and
  // later ages, discarded cards (for a Mausoleum owner), and half a source
  // for Law on the board or Ishtar still in the Pantheon or deck.
  std::array<int, 8> pool_outs{};
  std::array<int, 8> discard_outs{};
  std::array<double, 8> bonus_outs{};
  std::array<bool, 2> mausoleum{};
  bool nisaba_available = false;
  bool law_on_board = false;
  bool ishtar_available = false;
  int politicians_in_pool = 0;
  int conspirators_in_pool = 0;
  int discarded_buildings = 0;
  int current_age_cards = 0;
  // Face-down cards still in the current-age structure.
  int hidden_cards = 0;
  int future_cards = 0;
  std::vector<MaterialIndex> available;
  std::vector<MaterialIndex> available_face_up;
  // Current-age structure, indexed [row][column].
  std::array<std::array<MaterialIndex, 15>, 9> grid{};
};

void FillPushSources(const DuelStateData& data, Facts& facts);

// `push_sources`: also fill the military push sources (FillPushSources),
// which only the evaluation reads.
Facts CollectFacts(const DuelStateData& data, bool push_sources = true) {
  Facts facts;
  facts.age = std::max<int>(1, data.tracks.age);
  facts.player_turn = data.current.kind == NodeKind::kPlayerTurn &&
                      (data.current.actor == 0 || data.current.actor == 1);
  facts.actor = facts.player_turn ? data.current.actor : kInvalidPlayer;
  facts.start = data.tracks.game_start_player == 1 ? 1 : 0;
  for (auto& row : facts.grid) row.fill(kNoMaterialIndex);

  for (Player player = 0; player < 2; ++player) {
    facts.coins[player] = data.players[player].coins;
    facts.spendable[player] =
        data.players[player].coins + data.players[player].astarte_coins;
    facts.civilian[player] = rules::CivilianScore(data, player);
    facts.distinct[player] = rules::DistinctScientificSymbols(data, player);
    const std::array<int, 5> produced =
        rules::ProducedResources(data, player);
    for (int r = 0; r < 5; ++r) facts.production[player][r] = produced[r];
    facts.printed[player] = produced;
    facts.blue[player] =
        rules::BuiltBuildingCount(data, player, BuildingType::kBlue);
    const int senate_blue =
        facts.blue[player] + (rules::ControlsDecree(data, player, 12) ? 2 : 0);
    facts.senate_actions[player] =
        senate_blue >= 4 ? 3 : senate_blue >= 2 ? 2 : 1;
    facts.senate_actions_bare[player] =
        facts.blue[player] >= 4 ? 3 : facts.blue[player] >= 2 ? 2 : 1;
    facts.senate_hold[player] = 1.0;
    if (facts.age <= 2 && rules::ControlsDecree(data, player, 12)) {
      const int chamber =
          data.materials[Material(MaterialKind::kDecree, 12)].position / 10;
      const int lead = data.senate_influence[player][chamber - 1] -
                       data.senate_influence[1 - player][chamber - 1];
      if (lead == 1) facts.senate_hold[player] = kDecreeHoldOneCube;
    }
    facts.oriented_conflict[player] =
        player == facts.start ? data.tracks.conflict_position
                              : -data.tracks.conflict_position;
    facts.strategy[player] =
        OwnedBy(data, Material(MaterialKind::kProgress, 8), player);
  }

  // Buildings: owned symbols, production, draft pool and structure.
  for (int id = 1; id <= static_cast<int>(generated::kBuildings.size());
       ++id) {
    const generated::BuildingData& building = generated::kBuildings[id - 1];
    const MaterialIndex material = Material(MaterialKind::kBuilding, id);
    const MaterialPlacement& placement = data.materials[material];
    if (placement.zone == Zone::kPlayerArea &&
        (placement.owner == 0 || placement.owner == 1) &&
        HasFlag(placement, MaterialFlag::kConstructed)) {
      const Player owner = placement.owner;
      if (building.item.scientific_symbol > 0) {
        ++facts.symbols[owner][building.item.scientific_symbol];
        ++facts.building_symbols[owner][building.item.scientific_symbol];
      }
      if (building.type == BuildingType::kSenator) ++facts.senators[owner];
      for (Resource resource :
           {Resource::kClay, Resource::kWood, Resource::kStone,
            Resource::kGlass, Resource::kPapyrus}) {
        const int slot = ResourceSlot(resource);
        if (building.fixed_price_resources[resource] > 0) {
          facts.fixed_price[owner][slot] = true;
        }
        if ((building.item.resource_choice_mask &
             (1U << static_cast<unsigned>(resource))) != 0) {
          facts.production[owner][slot] += 0.5;
        }
      }
    }
    if (placement.zone == Zone::kDiscard) {
      ++facts.discarded_buildings;
      if (building.item.scientific_symbol > 0) {
        ++facts.discard_outs[building.item.scientific_symbol];
      }
    }
    if (placement.zone != Zone::kDraftPool) continue;
    const std::optional<DraftPosition> position =
        DecodeDraftPosition(placement.position);
    if (!position) continue;
    if (position->age < facts.age && data.tracks.age > 0) continue;
    if (building.item.scientific_symbol > 0) {
      facts.symbol_in_pool[building.item.scientific_symbol] = true;
      ++facts.pool_outs[building.item.scientific_symbol];
    }
    if (building.subtype == BuildingSubtype::kPolitician) {
      ++facts.politicians_in_pool;
    }
    if (building.subtype == BuildingSubtype::kConspirator) {
      ++facts.conspirators_in_pool;
    }
    if (position->age == data.tracks.age) {
      ++facts.current_age_cards;
      if (!FaceUp(placement)) ++facts.hidden_cards;
      if (position->row == 1 && FaceUp(placement) &&
          building.type != BuildingType::kSenator) {
        facts.last_row_target = true;
        if (building.item.military == 0) facts.fraud_target = true;
      }
      facts.grid[position->row][position->column] = material;
    } else {
      ++facts.future_cards;
    }
  }
  if (data.tracks.age >= 1) {
    facts.available =
        rules::AvailableDraftBuildings(data, data.tracks.age);
    for (MaterialIndex material : facts.available) {
      if (FaceUp(data.materials[material])) {
        facts.available_face_up.push_back(material);
      }
    }
  }

  // Wonders: built, unbuilt and their choice production.
  for (int id = 1; id <= static_cast<int>(generated::kWonders.size()); ++id) {
    const MaterialPlacement& placement =
        data.materials[Material(MaterialKind::kWonder, id)];
    if (placement.zone != Zone::kPlayerArea ||
        (placement.owner != 0 && placement.owner != 1)) {
      continue;
    }
    const Player owner = placement.owner;
    if (HasFlag(placement, MaterialFlag::kConstructed)) {
      ++facts.built_wonders[owner];
      facts.built_wonder_ids[owner].push_back(id);
      const std::uint16_t mask =
          generated::kWonders[id - 1].item.resource_choice_mask;
      for (Resource resource :
           {Resource::kClay, Resource::kWood, Resource::kStone,
            Resource::kGlass, Resource::kPapyrus}) {
        if ((mask & (1U << static_cast<unsigned>(resource))) != 0) {
          facts.production[owner][ResourceSlot(resource)] += 0.5;
        }
      }
    } else {
      facts.unbuilt_wonders[owner].push_back(id);
      if (id == 5) facts.mausoleum[owner] = true;
    }
  }
  facts.total_built_wonders = rules::BuiltWonderCount(data);

  // Progress tokens: owned symbols, Law still on the board.
  for (int id = 1; id <= static_cast<int>(generated::kProgressTokens.size());
       ++id) {
    const generated::ItemData& token = generated::kProgressTokens[id - 1];
    const MaterialPlacement& placement =
        data.materials[Material(MaterialKind::kProgress, id)];
    if (token.scientific_symbol <= 0) continue;
    if (placement.zone == Zone::kPlayerArea &&
        (placement.owner == 0 || placement.owner == 1)) {
      ++facts.symbols[placement.owner][token.scientific_symbol];
    } else if (placement.zone == Zone::kBoard) {
      facts.law_on_board = true;
      facts.symbol_in_pool[token.scientific_symbol] = true;
      facts.bonus_outs[token.scientific_symbol] += 0.5;
    }
  }
  // Divinities with a symbol (Ishtar) still obtainable.
  for (int id = 1; id <= static_cast<int>(generated::kDivinities.size());
       ++id) {
    const generated::ItemData& item = generated::kDivinities[id - 1].item;
    const MaterialPlacement& placement =
        data.materials[Material(MaterialKind::kDivinity, id)];
    if (item.scientific_symbol <= 0) continue;
    if (placement.zone == Zone::kPlayerArea &&
        (placement.owner == 0 || placement.owner == 1)) {
      ++facts.symbols[placement.owner][item.scientific_symbol];
    } else if (placement.zone == Zone::kPantheon ||
               placement.zone == Zone::kDeck) {
      facts.ishtar_available = true;
      facts.symbol_in_pool[item.scientific_symbol] = true;
      facts.bonus_outs[item.scientific_symbol] += 0.5;
    }
  }
  // Nisaba (divinity 3) copies the symbol of a snake-marked opponent card.
  const MaterialPlacement& nisaba =
      data.materials[Material(MaterialKind::kDivinity, 3)];
  if (nisaba.zone == Zone::kPantheon || nisaba.zone == Zone::kDeck) {
    facts.nisaba_available = true;
  } else if (nisaba.zone == Zone::kPlayerArea &&
             (nisaba.owner == 0 || nisaba.owner == 1)) {
    const Player owner = nisaba.owner;
    for (int id = 1; id <= static_cast<int>(generated::kBuildings.size());
         ++id) {
      const MaterialPlacement& placement =
          data.materials[Material(MaterialKind::kBuilding, id)];
      const int symbol = generated::kBuildings[id - 1].item.scientific_symbol;
      if (symbol > 0 && placement.zone == Zone::kPlayerArea &&
          placement.owner == 1 - owner &&
          HasFlag(placement, MaterialFlag::kConstructed) &&
          HasFlag(placement, MaterialFlag::kSnakeMarked)) {
        ++facts.symbols[owner][symbol];
      }
    }
  }

  for (int id = 1; id <= static_cast<int>(generated::kOfferingTokens.size());
       ++id) {
    const MaterialPlacement& placement =
        data.materials[Material(MaterialKind::kOffering, id)];
    if (placement.zone == Zone::kPlayerArea &&
        (placement.owner == 0 || placement.owner == 1)) {
      facts.offering_discount[placement.owner] +=
          generated::kOfferingTokens[id - 1].discount;
      facts.offerings[placement.owner].push_back(
          generated::kOfferingTokens[id - 1].discount);
    }
  }

  for (int id = 1; id <= 16; ++id) {
    const MaterialPlacement& placement =
        data.materials[Material(MaterialKind::kConspiracy, id)];
    if (placement.zone != Zone::kPlayerArea ||
        (placement.owner != 0 && placement.owner != 1) ||
        HasFlag(placement, MaterialFlag::kTriggered)) {
      continue;
    }
    if (!HasFlag(placement, MaterialFlag::kPrepared)) {
      if (id == 11) facts.unprepared_turn_of_events[placement.owner] = true;
      if (id == 7) facts.unprepared_property_fraud[placement.owner] = true;
      if (id == 6) facts.unprepared_coup[placement.owner] = true;
      continue;
    }
    if (id == 6) facts.prepared_coup[placement.owner] = true;
    if (id == 9) facts.prepared_maneuver[placement.owner] = true;
    if (id == 11) facts.turn_of_events[placement.owner] = true;
    if (id == 7) facts.property_fraud[placement.owner] = true;
  }
  if (push_sources) FillPushSources(data, facts);
  return facts;
}

// Turns a player still gets, ignoring extra turns.
double RemainingTurns(const Facts& facts) {
  return (facts.current_age_cards + facts.future_cards) / 2.0;
}

double TurnThreat(int turns, double remaining_turns) {
  if (turns <= 0) return 1.0;
  if (turns > remaining_turns + 0.5) return 0.0;
  return kTurnThreat[std::min<std::size_t>(turns, kTurnThreat.size() - 1)];
}

// ---------------------------------------------------------------------------
// Victory-route pressure (blog: "how do I win in this game").
// ---------------------------------------------------------------------------

// TurnThreat for a fractional turn count: log-linear between the table's
// entries, 0.4 a turn beyond them, and a half-turn ramp down to the end of
// the game. Whole counts read the table as TurnThreat does.
double SmoothTurnThreat(double turns, double remaining_turns) {
  if (turns <= 0) return 1.0;
  const double cut =
      std::clamp(2.0 * (remaining_turns + 1.0 - turns), 0.0, 1.0);
  if (cut == 0.0) return 0.0;
  turns = std::max(1.0, turns);
  if (turns >= 6) return cut * kTurnThreat[6] * std::pow(0.4, turns - 6);
  const int whole = static_cast<int>(turns);
  const double part = turns - whole;
  const double low = kLogTurnThreat[whole];
  const double high = kLogTurnThreat[whole + 1];
  const double mixed = (1 - part) * low + part * high;
  return cut * std::exp(mixed);
}

// Own turns `player` needs to push the pawn `steps` spaces: a prepared Coup
// moves it without a turn, then every turn takes the largest source left
// (the last one partly); past the sources the pawn moves kPushTail a turn.
double PushTurns(const Facts& facts, Player player, int steps) {
  const double need = steps - (facts.prepared_coup[player] ? 2 : 0);
  if (need <= 0) return 0;
  const std::vector<double>& sources = facts.push_sources[player];
  double total = 0;
  std::size_t used = 0;
  for (; used < sources.size() && sources[used] > 0; ++used) {
    if (total + sources[used] >= need) {
      return used + (need - total) / sources[used];
    }
    total += sources[used];
  }
  return used + (need - total) / kPushTail;
}

// Chance that `player` pushes the pawn `steps` spaces towards the opponent
// before the game ends (video 2.2: a military lead is a clock).
double PushThreat(const Facts& facts, Player player, int steps) {
  if (steps <= 0) return 1.0;
  double turns = PushTurns(facts, player, steps);
  const int from = facts.oriented_conflict[player];
  const int minerva = facts.minerva_square[player];
  if (minerva > from && minerva <= from + steps) turns += kMinervaTurns;
  return SmoothTurnThreat(std::max(1.0, turns), RemainingTurns(facts));
}

double MilitaryThreat(const Facts& facts, Player player) {
  return PushThreat(facts, player, 9 - facts.oriented_conflict[player]);
}

// Agora military tokens still on the track. Pushing the pawn into a
// token's zone gives the pusher its Senate effect (inner zone, 3-5 spaces:
// place a cube; outer zone, 6-8: remove an opponent cube and move one of
// one's own), so a token is worth its effect times the chance that its
// attacker gets there. The tokens on one's own side are the opponent's to
// win, which is what Neptune's discard and apply choices weigh.
double MilitaryTokenValue(const DuelStateData& data, const Facts& facts,
                          Player player) {
  double value = 0;
  for (int token = 0; token < 4; ++token) {
    if (data.tracks.military_tokens[token] != MilitaryTokenState::kAvailable) {
      continue;
    }
    const Player attacker = token >= 2 ? facts.start : 1 - facts.start;
    if (attacker != player) continue;
    const bool inner = token == 1 || token == 2;
    const int steps = (inner ? 3 : 6) - facts.oriented_conflict[player];
    value += (inner ? kInnerToken : kOuterToken) *
             PushThreat(facts, player, steps);
  }
  return value;
}

// Count the outs (video 2.3: science needs 4-5 symbols by the end of Age II
// and is the comeback route): every remaining source of a missing symbol.
double ScienceOuts(const Facts& facts, Player player, int symbol) {
  double outs = facts.pool_outs[symbol] + facts.bonus_outs[symbol];
  if (facts.mausoleum[player] && facts.total_built_wonders < 7) {
    outs += facts.discard_outs[symbol];
  }
  if (facts.nisaba_available && facts.building_symbols[1 - player][symbol] > 0) {
    outs += 0.5;
  }
  return outs;
}

double ScienceThreat(const Facts& facts, Player player) {
  const int need = 6 - facts.distinct[player];
  if (need <= 0) return 1.0;
  if (need > RemainingTurns(facts) + 0.5) return 0.0;
  std::vector<double> chances;
  double total_outs = 0;
  for (int symbol = 1; symbol < 8; ++symbol) {
    if (facts.symbols[player][symbol] > 0) continue;
    const double outs = ScienceOuts(facts, player, symbol);
    if (outs <= 0) continue;
    chances.push_back(1.0 - std::pow(kScienceMissOdds, outs));
    total_outs += outs;
  }
  if (static_cast<int>(chances.size()) < need) return 0.0;
  if (need == 1) return 1.0 - std::pow(kScienceMissOdds, total_outs);
  std::sort(chances.begin(), chances.end(), std::greater<>());
  double threat = kScienceDecay[std::min<std::size_t>(
      need, kScienceDecay.size() - 1)];
  for (int index = 0; index < need; ++index) threat *= chances[index];
  return threat;
}

struct PoliticalNeed {
  int cubes = 0;
  int sections = 0;
};

PoliticalNeed PoliticalDistance(const DuelStateData& data, Player player) {
  PoliticalNeed need;
  std::array<bool, 3> open{};
  for (int chamber = 0; chamber < 6; ++chamber) {
    const int own = data.senate_influence[player][chamber];
    const int other = data.senate_influence[1 - player][chamber];
    if (own > other) continue;
    need.cubes += other - own + 1;
    open[chamber / 2] = true;
  }
  for (bool section : open) need.sections += section ? 1 : 0;
  return need;
}

// The Senate actions a player can count on: decree 12's extra actions
// weighted by how firmly its chamber is held.
double SenateActions(const Facts& facts, Player player) {
  const double hold = facts.senate_hold[player];
  return hold * facts.senate_actions[player] +
         (1.0 - hold) * facts.senate_actions_bare[player];
}

double PoliticalThreatWith(const DuelStateData& data, const Facts& facts,
                           Player player, int actions) {
  PoliticalNeed need = PoliticalDistance(data, player);
  if (need.cubes == 0) return 1.0;
  if (facts.prepared_maneuver[player]) need.cubes = std::max(1, need.cubes - 2);
  int turns = std::max((need.cubes + actions - 1) / actions, need.sections);
  if (data.senate_reserve[player] < need.cubes) ++turns;
  if (facts.politicians_in_pool == 0) turns += 2;
  return TurnThreat(turns, RemainingTurns(facts));
}

// A decree 12 held by one cube may be lost before it is used: the threat
// mixes the paces with and without its extra actions.
double PoliticalThreat(const DuelStateData& data, const Facts& facts,
                       Player player) {
  const double hold = facts.senate_hold[player];
  const double held = PoliticalThreatWith(data, facts, player,
                                          facts.senate_actions[player]);
  if (hold == 1.0) return held;
  return hold * held +
         (1.0 - hold) * PoliticalThreatWith(data, facts, player,
                                            facts.senate_actions_bare[player]);
}

// Blog: when ahead, defend against the sudden deaths; when behind, they are
// the way back. A route is worth the base value plus the score margin it
// would overturn.
double SuddenDeathWeight(const Facts& facts, Player player) {
  const int deficit = facts.civilian[1 - player] - facts.civilian[player];
  return kSuddenDeathValue +
         AgeValue({0.5, 0.75, 1.0}, facts.age) * std::max(0, deficit);
}

double RouteThreat(const DuelStateData& data, const Facts& facts,
                   Player player, double military) {
  const double science = ScienceThreat(facts, player);
  const double politics = PoliticalThreat(data, facts, player);
  return 1.0 - (1.0 - military) * (1.0 - science) * (1.0 - politics);
}

// ---------------------------------------------------------------------------
// Economy (blog: keep money for Age II, never break resource supply).
// ---------------------------------------------------------------------------

// Coins only need to be enough: the first tier covers a typical purchase,
// the second a wonder or a divinity on top, and a hoard beyond both is worth
// little more than its victory points.
constexpr int kCoinFirstTier = 7;
constexpr int kCoinSecondTier = 8;

double CoinValue(int coins, int age) {
  const double first = age == 1 ? 0.55 : age == 2 ? 0.5 : 0.2;
  const double second = age == 3 ? 0.1 : 0.3;
  const int head = std::min(coins, kCoinFirstTier);
  const int middle = std::clamp(coins - kCoinFirstTier, 0, kCoinSecondTier);
  const int tail = std::max(0, coins - kCoinFirstTier - kCoinSecondTier);
  return first * head + second * middle + 0.08 * tail;
}

// Resource coverage by unit of production (first, second and third unit of
// a resource), early resources weighted up: enough production makes later
// cards and wonders cheap.
double CoverageValue(double units, bool raw, int age) {
  static constexpr std::array<std::array<double, 3>, 3> kRaw{{
      {3.0, 2.0, 0.4}, {1.8, 1.2, 0.2}, {0.6, 0.5, 0.1}}};
  static constexpr std::array<std::array<double, 3>, 3> kManufactured{{
      {3.5, 2.5, 0.5}, {1.0, 0.6, 0.1}, {0.0, 0.0, 0.0}}};
  const auto& table = raw ? kRaw : kManufactured;
  double value = 0;
  double left = units;
  for (const auto& tier : table) {
    const double part = std::clamp(left, 0.0, 1.0);
    value += part * AgeValue(tier, age);
    left -= part;
    if (left <= 0) break;
  }
  return value;
}

double ProductionValue(const Facts& facts, Player player) {
  double value = 0;
  for (int slot = 0; slot < 5; ++slot) {
    const bool raw = slot < 3;
    value += CoverageValue(facts.production[player][slot], raw, facts.age);
    if (facts.fixed_price[player][slot] &&
        facts.production[player][slot] < 1) {
      value += AgeValue({1.0, 0.8, 0.3}, facts.age);
    }
  }
  return value;
}

double ChainValue(const DuelStateData& data, Player player) {
  double value = 0;
  for (int id = 1; id <= static_cast<int>(generated::kBuildings.size());
       ++id) {
    if (!ConstructedBy(data, Material(MaterialKind::kBuilding, id), player)) {
      continue;
    }
    for (int target = 1;
         target <= static_cast<int>(generated::kBuildings.size()); ++target) {
      if (generated::kBuildings[target - 1].linked_building != id) continue;
      if (data.materials[Material(MaterialKind::kBuilding, target)].zone ==
          Zone::kDraftPool) {
        value += 0.5;
      }
    }
  }
  return value;
}

double AffordabilityValue(const DuelStateData& data, const Facts& facts,
                          Player player) {
  if (facts.available_face_up.empty()) return 0;
  int affordable = 0;
  for (MaterialIndex material : facts.available_face_up) {
    if (rules::MinimumPayment(data, player, material).coin_cost <=
        facts.spendable[player]) {
      ++affordable;
    }
  }
  return 2.5 * affordable / facts.available_face_up.size();
}

// Resource denial: printed production raises the opponent's trading price
// of a resource it neither produces nor buys at a fixed price (one unit
// counts fully, a second one half; the opponent's single unit leaves 0.3 of
// the need).
double DenialValue(const Facts& facts, Player player) {
  const Player other = 1 - player;
  const double weight = AgeValue({0.8, 0.6, 0.2}, facts.age);
  double denial = 0;
  for (int slot = 0; slot < 5; ++slot) {
    if (facts.fixed_price[other][slot]) continue;
    const double need = facts.production[other][slot] < 1   ? 1.0
                        : facts.production[other][slot] < 2 ? 0.3
                                                             : 0.0;
    const int own = facts.printed[player][slot];
    const double units = (own >= 1 ? 1.0 : 0.0) + (own >= 2 ? 0.5 : 0.0);
    denial += weight * need * units;
  }
  return denial;
}

int CountOwnedType(const DuelStateData& data, Player player,
                   BuildingType type);

// Each yellow card raises every later discard by one coin (video 2.1:
// discarding is the Age I coin source), most of all early in the game.
double YellowDiscardValue(const Facts& facts) {
  return kYellowDiscardScale * AgeValue({1.2, 0.8, 0.3}, facts.age);
}

double EconomyValue(const DuelStateData& data, const Facts& facts,
                    Player player) {
  return YellowDiscardValue(facts) *
             CountOwnedType(data, player, BuildingType::kYellow) +
         CoinValue(facts.coins[player], facts.age) +
         ProductionValue(facts, player) + ChainValue(data, player) +
         AffordabilityValue(data, facts, player) + DenialValue(facts, player);
}

// ---------------------------------------------------------------------------
// Wonders and the extra-turn reserve (video 2.4, blog: control the reveals).
// ---------------------------------------------------------------------------

int EstimatedWonderCost(const DuelStateData& data, const Facts& facts,
                        Player player, const generated::WonderData& wonder) {
  std::array<int, 5> fixed_prices;
  fixed_prices.fill(100);
  for (int slot = 0; slot < 5; ++slot) {
    if (facts.fixed_price[player][slot]) fixed_prices[slot] = 1;
  }
  const std::array<int, 5> opponent =
      rules::ProducedResources(data, 1 - player);
  int cost = wonder.item.cost[Resource::kCoin];
  for (int slot = 0; slot < 5; ++slot) {
    const int need = wonder.item.cost.values[slot + 1];
    const int shortage = std::max(
        0, need - static_cast<int>(std::floor(facts.production[player][slot])));
    cost += shortage * std::min(fixed_prices[slot], 2 + opponent[slot]);
  }
  return cost;
}

double Buildability(const DuelStateData& data, const Facts& facts,
                    Player player, int wonder_id) {
  const int cost = EstimatedWonderCost(data, facts, player,
                                       generated::kWonders[wonder_id - 1]);
  if (cost <= facts.spendable[player]) return 1.0;
  if (cost <= facts.spendable[player] + 4) return 0.6;
  return 0.3;
}

double WonderLimitFactor(const Facts& facts) {
  if (facts.total_built_wonders >= 7) return 0.0;
  if (facts.total_built_wonders == 6) return 0.5;
  return 1.0;
}

bool HasExtraTurn(const DuelStateData& data, Player player, int wonder_id) {
  return generated::kWonders[wonder_id - 1].extra_turn ||
         OwnedBy(data, Material(MaterialKind::kProgress, 9), player);
}

// Curia Julia triggers an owned unprepared conspiracy: worth the best one
// owned (unprepared counts 0.6 of it; the trigger makes it whole and saves
// the preparing turn). With none owned, one may still be drawn.
double CuriaJuliaEffect(const DuelStateData& data, Player player) {
  double best = 1.0;
  for (int id = 1; id <= 16; ++id) {
    const MaterialPlacement& placement =
        data.materials[Material(MaterialKind::kConspiracy, id)];
    if (placement.zone != Zone::kPlayerArea || placement.owner != player ||
        HasFlag(placement, MaterialFlag::kTriggered) ||
        HasFlag(placement, MaterialFlag::kPrepared)) {
      continue;
    }
    best = std::max(best, 0.4 * kConspiracyValue[id - 1] + 1.0);
  }
  return 2.0 + best;
}

double WonderValue(const DuelStateData& data, const Facts& facts,
                   Player player) {
  const double limit = WonderLimitFactor(facts);
  const bool architecture =
      OwnedBy(data, Material(MaterialKind::kProgress, 2), player);
  double value = 0;
  for (int id : facts.unbuilt_wonders[player]) {
    const double printed =
        id == 13 ? CuriaJuliaEffect(data, player) : kWonderEffect[id - 1];
    double effect =
        printed + 0.6 * generated::kWonders[id - 1].item.victory_points;
    if (id == 15 && facts.age >= 3) effect = 0.5;  // Sanctuary after Age II
    if (architecture) effect += 1.2;
    // Buildability fades by 0.1 per coin still missing, down to 0.3.
    const int gap = EstimatedWonderCost(data, facts, player,
                                        generated::kWonders[id - 1]) -
                    facts.spendable[player];
    const double build = gap <= 0 ? 1.0 : std::max(0.3, 1.0 - 0.1 * gap);
    value += effect * build * limit;
  }
  return value;
}

// ---------------------------------------------------------------------------
// Card opening (blog: "why is it your turn to reveal?").
// ---------------------------------------------------------------------------

int OfferingDiscount(const Facts& facts, Player player) {
  return facts.offering_discount[player];
}

int DivinityCost(const DuelStateData& data, Player player, int id,
                 const MaterialPlacement& placement, int offering_discount) {
  int printed = placement.position + 2;
  if (data.tracks.game_start_player == player) printed = 9 - placement.position;
  return rules::PantheonActivationCost(data, player, printed, id == 16,
                                       offering_discount);
}

// Both players' military push sources (Facts::push_sources): the red cards
// still to come (both players can take them, which is why denying one
// counts), unbuilt shield wonders, and sources only one player can use.
void FillPushSources(const DuelStateData& data, Facts& facts) {
  struct Red {
    double shields;
    int age;
    bool current;
    bool accessible;
    int link;
    MaterialIndex material;
  };
  std::vector<Red> reds;
  reds.reserve(16);
  int discard_best = 0;
  for (int id = 1; id <= static_cast<int>(generated::kBuildings.size());
       ++id) {
    const generated::BuildingData& building = generated::kBuildings[id - 1];
    if (building.type != BuildingType::kRed || building.item.military <= 0) {
      continue;
    }
    const MaterialIndex material = Material(MaterialKind::kBuilding, id);
    const MaterialPlacement& placement = data.materials[material];
    if (placement.zone == Zone::kDiscard) {
      discard_best = std::max<int>(discard_best, building.item.military);
      continue;
    }
    if (placement.zone != Zone::kDraftPool) continue;
    const std::optional<DraftPosition> position =
        DecodeDraftPosition(placement.position);
    if (!position) continue;
    if (data.tracks.age > 0 && position->age < facts.age) continue;
    const bool current = position->age == data.tracks.age;
    const bool accessible =
        current && FaceUp(placement) &&
        std::find(facts.available.begin(), facts.available.end(),
                  material) != facts.available.end();
    reds.push_back({static_cast<double>(building.item.military),
                    position->age, current, accessible,
                    building.linked_building, material});
  }
  const MaterialPlacement& mars =
      data.materials[Material(MaterialKind::kDivinity, 13)];
  const MaterialPlacement& gate =
      data.materials[Material(MaterialKind::kDivinity, 16)];
  const MaterialPlacement& hades =
      data.materials[Material(MaterialKind::kDivinity, 8)];
  bool mars_on_top = mars.zone == Zone::kDeck;
  for (int id : {14, 15}) {
    const MaterialPlacement& other =
        data.materials[Material(MaterialKind::kDivinity, id)];
    if (other.zone == Zone::kDeck && other.position > mars.position) {
      mars_on_top = false;
    }
  }
  const double limit = WonderLimitFactor(facts);
  for (Player attacker = 0; attacker < 2; ++attacker) {
    const double strategy = facts.strategy[attacker] ? 1.0 : 0.0;
    const int discount = OfferingDiscount(facts, attacker);
    const int spendable = facts.spendable[attacker];
    std::vector<double> sources;
    sources.reserve(reds.size() + 8);
    for (const Red& red : reds) {
      const double shields = red.shields + strategy;
      double share =
          red.accessible ? kRedAccessible
          : red.current  ? kRedCovered
                         : kRedLaterAge *
                              std::pow(kRedAgeDecay,
                                       std::max(0, red.age -
                                                       data.tracks.age - 1));
      const bool chain =
          red.link > 0 &&
          OwnedBy(data, Material(MaterialKind::kBuilding, red.link),
                  attacker);
      if (chain) share = std::min(1.0, share + kRedChain);
      double afford = 1.0;
      if (red.accessible && !chain &&
          rules::MinimumPayment(data, attacker, red.material).coin_cost >
              spendable) {
        afford = kRedUnaffordable;
      }
      sources.push_back(share * afford * shields);
    }
    for (int id : facts.unbuilt_wonders[attacker]) {
      const int shields = generated::kWonders[id - 1].item.military;
      if (shields <= 0) continue;
      const double held =
          shields * Buildability(data, facts, attacker, id) * limit;
      sources.push_back(kWonderSource * held);
    }
    if (data.tracks.age >= 2) {
      if (mars.zone == Zone::kPantheon &&
          DivinityCost(data, attacker, 13, mars, discount) <= spendable) {
        sources.push_back(2 * kExclusiveSource);
      } else if (mars_on_top && gate.zone == Zone::kPantheon &&
                 DivinityCost(data, attacker, 16, gate, discount) <=
                     spendable) {
        // The Gate takes the top card of a mythology deck and activates it
        // for free.
        sources.push_back(2 * kExclusiveSource);
      }
      if (discard_best > 0 && hades.zone == Zone::kPantheon &&
          DivinityCost(data, attacker, 8, hades, discount) <= spendable) {
        sources.push_back((discard_best + strategy) * kExclusiveSource);
      }
    }
    if (discard_best > 0 && facts.mausoleum[attacker]) {
      sources.push_back((discard_best + strategy) * kExclusiveSource *
                        Buildability(data, facts, attacker, 5) * limit);
    }
    if (facts.unprepared_coup[attacker]) {
      sources.push_back(2 * kExclusiveSource);
    }
    std::sort(sources.begin(), sources.end(), std::greater<>());
    facts.push_sources[attacker] = std::move(sources);
    if (data.tracks.minerva_position) {
      facts.minerva_square[attacker] = attacker == facts.start
                                           ? *data.tracks.minerva_position
                                           : -*data.tracks.minerva_position;
    }
  }
}

// ---------------------------------------------------------------------------
// Reveal-order flips (blog: effects that change the opening order are the
// most precious resource; play-again is one means among several). Each flip
// hands the obligation to open the structure back to the opponent:
//   - a play-again wonder (every wonder with Theology), up to the 7 limit;
//   - a divinity activation, a turn without taking a card (Age II on);
//   - Anubis unbuilding one's own play-again wonder to build it again;
//   - Ra taking a play-again wonder from the opponent;
//   - a conspirator taken under decree 16;
//   - a prepared Turn of Events discarding cards before the main action.
// ---------------------------------------------------------------------------

// Flips a player holds.
struct Flips {
  // Every flip still to come, weighted by how surely it can be used.
  double reach = 0;
  // Replays the player can pay for now from one budget at the engine's exact
  // prices: play-again wonders up to the slots left under the 7-wonder limit
  // and the cheapest conspirator under decree 16. Each takes a card and
  // keeps the turn.
  int replays = 0;
};

bool IsConspirator(MaterialIndex material) {
  const std::optional<MaterialRef> ref = ToMaterialRef(material);
  return ref && ref->kind == MaterialKind::kBuilding &&
         generated::kBuildings[ref->id - 1].subtype ==
             BuildingSubtype::kConspirator;
}

// Isis builds one of the actor's wonders from the discard pile. When every
// unbuilt wonder plays again, the pass and the extra turn cancel out.
bool IsisCancelsOut(const DuelStateData& data, const Facts& facts,
                    Player player) {
  if (facts.discarded_buildings == 0 ||
      facts.unbuilt_wonders[player].empty()) {
    return false;
  }
  for (int id : facts.unbuilt_wonders[player]) {
    if (!HasExtraTurn(data, player, id)) return false;
  }
  return true;
}

// Face-up Pantheon divinities, Age II on.
std::vector<int> FaceUpDivinities(const DuelStateData& data) {
  std::vector<int> ids;
  if (data.tracks.age < 2) return ids;
  for (int id = 1; id <= static_cast<int>(generated::kDivinities.size());
       ++id) {
    const MaterialPlacement& placement =
        data.materials[Material(MaterialKind::kDivinity, id)];
    if (placement.zone == Zone::kPantheon && FaceUp(placement)) {
      ids.push_back(id);
    }
  }
  return ids;
}

// Face-up divinities whose activation passes the turn for the player.
std::vector<int> PassDivinities(const DuelStateData& data, const Facts& facts,
                                Player player) {
  std::vector<int> ids;
  for (int id : FaceUpDivinities(data)) {
    if (id == 11 && IsisCancelsOut(data, facts, player)) continue;
    ids.push_back(id);
  }
  return ids;
}

int PassCost(const DuelStateData& data, Player player, int id, int discount) {
  return DivinityCost(data, player, id,
                      data.materials[Material(MaterialKind::kDivinity, id)],
                      discount);
}

struct FlipCost {
  int coins = 0;
  bool wonder = false;
};

// Most flips `budget` pays for, at most `wonder_slots` of them wonders.
// Cheapest first is optimal for a count.
int CheapestFirst(std::vector<FlipCost> costs, int budget, int wonder_slots) {
  std::sort(costs.begin(), costs.end(),
            [](const FlipCost& left, const FlipCost& right) {
              return left.coins != right.coins ? left.coins < right.coins
                                               : left.wonder < right.wonder;
            });
  int count = 0;
  int wonders = 0;
  for (const FlipCost& cost : costs) {
    if (cost.coins > budget) break;
    if (cost.wonder && wonders >= wonder_slots) continue;
    budget -= cost.coins;
    ++count;
    if (cost.wonder) ++wonders;
  }
  return count;
}

// Most Pantheon passes `budget` pays for. Offering tokens may be combined on
// one activation and each pays once: try every assignment of the tokens to
// the passes (or to none).
int CountPasses(const DuelStateData& data, Player player,
                const std::vector<int>& divinities,
                const std::vector<int>& tokens, int budget) {
  const int targets = static_cast<int>(divinities.size()) + 1;
  int assignments = 1;
  for (std::size_t token = 0; token < tokens.size(); ++token) {
    assignments *= targets;
  }
  std::vector<int> discounts(divinities.size());
  std::vector<FlipCost> passes(divinities.size());
  int best = 0;
  for (int code = 0; code < assignments; ++code) {
    std::fill(discounts.begin(), discounts.end(), 0);
    int digits = code;
    for (int token : tokens) {
      const int target = digits % targets;
      digits /= targets;
      if (target < targets - 1) discounts[target] += token;
    }
    for (std::size_t index = 0; index < divinities.size(); ++index) {
      passes[index] = {
          PassCost(data, player, divinities[index], discounts[index]), false};
    }
    best = std::max(best, CheapestFirst(passes, budget, 0));
  }
  return best;
}

// Coin costs of the player's unbuilt play-again wonders, cheapest first.
std::vector<int> ReplayWonderCosts(const DuelStateData& data,
                                   const Facts& facts, Player player) {
  std::vector<int> costs;
  for (int id : facts.unbuilt_wonders[player]) {
    if (!HasExtraTurn(data, player, id)) continue;
    costs.push_back(
        rules::MinimumPayment(data, player, Material(MaterialKind::kWonder, id))
            .coin_cost);
  }
  std::sort(costs.begin(), costs.end());
  return costs;
}

// The cheapest face-up conspirator a decree-16 controller can take to play
// again, or -1.
int ConspiratorReplayCost(const DuelStateData& data, const Facts& facts,
                          Player player) {
  if (!rules::ControlsDecree(data, player, 16)) return -1;
  int cheapest = -1;
  for (MaterialIndex card : facts.available_face_up) {
    if (!IsConspirator(card)) continue;
    const int cost = rules::MinimumPayment(data, player, card).coin_cost;
    if (cheapest < 0 || cost < cheapest) cheapest = cost;
  }
  return cheapest;
}

Flips CountFlips(const DuelStateData& data, const Facts& facts,
                 Player player) {
  Flips flips;
  const Player other = 1 - player;
  const int slots = std::max(0, 7 - facts.total_built_wonders);
  const int budget = facts.spendable[player];
  const std::vector<int> divinities = PassDivinities(data, facts, player);
  // Ra and Anubis count when all the tokens together pay for them.
  int all_tokens = 0;
  for (int token : facts.offerings[player]) all_tokens += token;
  bool anubis = false;
  bool ra = false;
  for (int id : divinities) {
    if (PassCost(data, player, id, all_tokens) > budget) continue;
    anubis = anubis || id == 10;
    ra = ra || id == 12;
  }

  std::vector<FlipCost> replays;
  for (int cost : ReplayWonderCosts(data, facts, player)) {
    replays.push_back({cost, true});
  }
  const int conspirator = ConspiratorReplayCost(data, facts, player);
  if (conspirator >= 0) replays.push_back({conspirator, false});
  flips.replays = CheapestFirst(replays, budget, slots);

  // Reach. Play-again wonders, including one Ra would take, share the slots
  // left under the 7-wonder limit.
  double wonders = 0;
  for (int id : facts.unbuilt_wonders[player]) {
    if (HasExtraTurn(data, player, id)) {
      wonders += Buildability(data, facts, player, id);
    }
  }
  if (ra) {
    double best = 0;
    for (int id : facts.unbuilt_wonders[other]) {
      if (HasExtraTurn(data, player, id)) {
        best = std::max(best, Buildability(data, facts, player, id));
      }
    }
    wonders += best;
  }
  const double events = facts.turn_of_events[player]             ? 1.0
                        : facts.unprepared_turn_of_events[player] ? 0.6
                                                                  : 0.0;
  // Property Fraud takes a row-1 card, a safe card now or later.
  double fraud = 0;
  if (facts.last_row_target) {
    fraud = facts.property_fraud[player]              ? 1.0
            : facts.unprepared_property_fraud[player] ? 0.6
                                                      : 0.0;
  }
  flips.reach = std::min(wonders, static_cast<double>(slots)) *
                    WonderLimitFactor(facts) +
                CountPasses(data, player, divinities,
                            facts.offerings[player], budget) +
                events + fraud;
  if (anubis) {
    // Unbuilding frees its own slot, so the rebuilt wonder is not capped.
    double best = 0;
    for (int id : facts.built_wonder_ids[player]) {
      if (HasExtraTurn(data, player, id)) {
        best = std::max(best, Buildability(data, facts, player, id));
      }
    }
    flips.reach += best;
  }
  if (rules::ControlsDecree(data, player, 16)) {
    // Both players take conspirators; only the controller plays again.
    flips.reach += std::min(1.5, 0.5 * facts.conspirators_in_pool);
  }
  return flips;
}

// Exact opening-fight cache keys: the bytes of everything a fight reads.
// Out-of-range values throw instead of aliasing.
void AppendKeyByte(std::string& out, int value) {
  if (value < 0 || value > 255) {
    throw std::logic_error("opening fight key byte is out of range");
  }
  out.push_back(static_cast<char>(static_cast<std::uint8_t>(value)));
}

template <typename T>
void AppendKeyBytes(std::string& out, T value) {
  static_assert(std::is_trivially_copyable_v<T>);
  char bytes[sizeof(T)];
  std::memcpy(bytes, &value, sizeof(T));
  out.append(bytes, sizeof(T));
}

// What a wonder's price reads beyond the fight's own members
// (rules::MinimumPayment through PaymentTable): who built each brown and
// grey card, each yellow card with a resource choice or a fixed price, and
// each resource-choice wonder; who owns progress 2 (Architecture); who
// controls decrees 8, 10 and 11. Keep it in step with the rules' pricing
// code (rules::PaymentTable in cpp/game/duel_rules.cc, its constructor and
// Search): every new pricing input there must be appended here too, or
// fights that differ only in that input would share a cache entry.
void AppendPriceInputs(const DuelStateData& data, std::string& out) {
  const auto builder = [&data](MaterialIndex material) {
    if (ConstructedBy(data, material, 0)) return 0;
    if (ConstructedBy(data, material, 1)) return 1;
    return 2;
  };
  for (int id = 1; id <= static_cast<int>(generated::kBuildings.size());
       ++id) {
    const generated::BuildingData& building = generated::kBuildings[id - 1];
    bool fixed = false;
    for (std::int16_t amount : building.fixed_price_resources.values) {
      fixed = fixed || amount > 0;
    }
    const bool priced =
        building.type == BuildingType::kBrown ||
        building.type == BuildingType::kGrey ||
        (building.type == BuildingType::kYellow &&
         (building.item.resource_choice_mask != 0 || fixed));
    if (priced) {
      AppendKeyByte(out, builder(Material(MaterialKind::kBuilding, id)));
    }
  }
  for (int id = 1; id <= static_cast<int>(generated::kWonders.size()); ++id) {
    if (generated::kWonders[id - 1].item.resource_choice_mask != 0) {
      AppendKeyByte(out, builder(Material(MaterialKind::kWonder, id)));
    }
  }
  const MaterialIndex architecture = Material(MaterialKind::kProgress, 2);
  AppendKeyByte(out, OwnedBy(data, architecture, 0)   ? 0
                     : OwnedBy(data, architecture, 1) ? 1
                                                      : 2);
  for (int decree : {8, 10, 11}) {
    const std::optional<Player> controller =
        rules::DecreeController(data, decree);
    AppendKeyByte(out, controller ? *controller : 2);
  }
}

// Who runs out of safe cards first. A safe card is an available face-up card
// whose removal leaves no face-down card uncovered. Removing it may free
// face-up cards below (a revealed row), which become safe cards in turn, and
// two safe cards over one face-down card are a single safe move, so the game
// is searched over the current-age structure with a memo; after 16384
// positions the rest count their safe cards as independent, in a fixed
// order. A line's length counts the safe cards taken when the winner hurries
// and the loser holds out; it is odd when the player to move takes the last
// one. Positions carry their own face-up cards, since cards revealed with the
// turn kept stay in the structure.
class SafeCardGame {
 public:
  struct Line {
    int length = 0;
    // The safe card the player to move takes on that line, or -1.
    int take = -1;
  };

  SafeCardGame(const DuelStateData& data, const Facts& facts) {
    std::array<std::array<int, 15>, 9>& index = index_;
    for (auto& row : index) row.fill(-1);
    for (int row = 0; row < 9; ++row) {
      for (int column = 0; column < 15; ++column) {
        const MaterialIndex card = facts.grid[row][column];
        if (card == kNoMaterialIndex || cards_ == kMaxCards) continue;
        const std::uint32_t bit = 1u << cards_;
        if (FaceUp(data.materials[card])) {
          face_up_ |= bit;
          const std::optional<MaterialRef> ref = ToMaterialRef(card);
          if (row == 1 && ref &&
              generated::kBuildings[ref->id - 1].type !=
                  BuildingType::kSenator) {
            last_row_ |= bit;
          }
        }
        materials_[cards_] = card;
        index[row][column] = cards_;
        ++cards_;
      }
    }
    // A card stays covered while a card on the next row overlaps it.
    for (int row = 0; row + 1 < 9; ++row) {
      for (int column = 0; column < 15; ++column) {
        if (index[row][column] < 0) continue;
        for (int step : {-1, 1}) {
          const int over = column + step;
          if (over < 0 || over > 14 || index[row + 1][over] < 0) continue;
          covers_[index[row][column]] |= 1u << index[row + 1][over];
          covered_[index[row + 1][over]] |= 1u << index[row][column];
        }
      }
    }
    start_ = cards_ == 32 ? ~0u : (1u << cards_) - 1;
  }

  std::uint32_t Start() const { return start_; }
  // Face-up at the start; cards revealed later are not known.
  std::uint32_t InitialFaceUp() const { return face_up_; }
  // Face-up, non-senator row-1 cards: what Property Fraud builds.
  std::uint32_t LastRow() const { return last_row_; }
  int Cards() const { return cards_; }
  MaterialIndex CardAt(int card) const { return materials_[card]; }
  // The card at a structure position, or -1.
  int IndexAt(int row, int column) const {
    if (row < 0 || row >= 9 || column < 0 || column >= 15) return -1;
    return index_[row][column];
  }

  bool Available(std::uint32_t present, int card) const {
    return ((present >> card) & 1) != 0 && (covers_[card] & present) == 0;
  }

  // The face-down cards removing the card leaves without cover; they are
  // revealed before the next choice.
  std::uint32_t Reveals(std::uint32_t present, std::uint32_t face_up,
                        int card) const {
    const std::uint32_t after = present & ~(1u << card);
    std::uint32_t revealed = 0;
    for (std::uint32_t below = covered_[card] & after & ~face_up; below != 0;
         below &= below - 1) {
      const int index = std::countr_zero(below);
      if ((covers_[index] & after) == 0) revealed |= 1u << index;
    }
    return revealed;
  }

  bool Safe(std::uint32_t present, std::uint32_t face_up, int card) const {
    return Available(present, card) && ((face_up >> card) & 1) != 0 &&
           Reveals(present, face_up, card) == 0;
  }

  Line Solve(std::uint32_t present, std::uint32_t face_up) {
    const std::uint64_t key =
        (static_cast<std::uint64_t>(face_up & present) << 32) | present;
    if (const auto found = memo_.find(key); found != memo_.end()) {
      return found->second;
    }
    Line line;
    if (memo_.size() >= kBudget) {
      for (int card = 0; card < cards_; ++card) {
        if (!Safe(present, face_up, card)) continue;
        if (line.take < 0) line.take = card;
        ++line.length;
      }
      return line;
    }
    Line win{0, -1};
    Line hold{0, -1};
    for (int card = 0; card < cards_; ++card) {
      if (!Safe(present, face_up, card)) continue;
      const int length = Solve(present & ~(1u << card), face_up).length;
      if (length % 2 == 0) {
        if (win.take < 0 || length < win.length) win = {length, card};
      } else if (hold.take < 0 || length > hold.length) {
        hold = {length, card};
      }
    }
    if (win.take >= 0) {
      line = {win.length + 1, win.take};
    } else if (hold.take >= 0) {
      line = {hold.length + 1, hold.take};
    }
    memo_.emplace(key, line);
    return line;
  }

  // What a fight reads from the structure: the indexed occupancy (cards_,
  // covers_ and the card numbering follow from it), the face-up cards and
  // the last row. Card identities and memo_ are left out.
  void AppendKey(std::string& out) const {
    std::array<std::uint64_t, 3> occupied{};
    for (int row = 0; row < 9; ++row) {
      for (int column = 0; column < 15; ++column) {
        if (index_[row][column] < 0) continue;
        const int bit = row * 15 + column;
        occupied[bit / 64] |= std::uint64_t{1} << (bit % 64);
      }
    }
    for (std::uint64_t word : occupied) AppendKeyBytes(out, word);
    AppendKeyBytes(out, face_up_);
    AppendKeyBytes(out, last_row_);
  }

 private:
  static constexpr int kMaxCards = 32;
  static constexpr std::size_t kBudget = 1 << 14;

  int cards_ = 0;
  std::uint32_t face_up_ = 0;
  std::uint32_t last_row_ = 0;
  std::array<MaterialIndex, kMaxCards> materials_{};
  // covers_[c]: cards keeping c covered; covered_[c]: cards c covers.
  std::array<std::uint32_t, kMaxCards> covers_{};
  std::array<std::uint32_t, kMaxCards> covered_{};
  std::array<std::array<int, 15>, 9> index_{};
  std::uint32_t start_ = 0;
  std::unordered_map<std::uint64_t, Line> memo_;
};

// The Age II structure position (row, column) of an offering token's slot.
// The engine counts slots row by row from row 1 of the Agora layout, where
// Age II row r holds 8 - r cards from column r, two columns apart.
std::optional<std::pair<int, int>> AgeTwoSlotPosition(int slot) {
  for (int row = 1; row <= 5 && slot >= 0; ++row) {
    const int size = 8 - row;
    if (slot < size) return std::pair<int, int>{row, row + 2 * slot};
    slot -= size;
  }
  return std::nullopt;
}

// The fight over who opens. To open is to take or lose a card that reveals a
// face-down one and hand the turn over, so the opponent picks first. Whoever
// runs out of safe cards first would open (is hooked); either player may
// change that on its turn with means it can pay for, and the other may
// answer. It is searched over both players' coins (treasury and Astarte
// coins apart: coin losses only hit the treasury), the structure's cards and
// the means at hand, until someone opens or no face-down card is left
// (nobody opens):
//   - each turn, the line's safe card, if there is one: the player not
//     hooked hands the hook over with it, the hooked one waits. The card is
//     taken, or used to prepare an unprepared Turn of Events or Property
//     Fraud, which can trigger from the next turn;
//   - at the start of a turn, one prepared conspiracy. Turn of Events
//     discards one or two available cards, each revealing what it uncovers
//     before the next choice, so an unsafe discard reveals with the turn
//     kept. Property Fraud builds a face-up row-1 card, a safe card now or
//     later;
//   - any unbuilt wonder at the engine's price. A play-again wonder takes
//     the line's safe card or a card that reveals (shown before the extra
//     turn) and keeps the turn; any other wonder takes the line's safe card,
//     since with an unsafe one it would open. Prices follow the
//     resource-choice wonders (Great Lighthouse, Piraeus) the payer has built
//     so far and the card Baal has moved; trade goes to an opponent owning
//     Economy. Wonders pay their coins and take the opponent's, decree 14
//     pays its controller, the Mausoleum builds a card from the discard pile
//     and the seventh wonder removes every unbuilt wonder. Curia Julia, also
//     when Isis builds it, may trigger an unprepared Turn of Events or
//     Property Fraud before its extra turn;
//   - under decree 16, an available conspirator face up from the start,
//     taken like a play-again wonder's card; each one built costs one coin
//     more, as senators do;
//   - any face-up divinity, paid with any subset of the offering tokens and
//     the Sanctuary discount: the turn passes without a card. Astarte and
//     divinity 6 pay their coins. Isis builds one of the player's wonders
//     from the discard pile for free, and a play-again one keeps the turn.
//     Ra takes one of the opponent's unbuilt wonders. Anubis unbuilds any
//     wonder: the slot comes free, the owner may build it again and its card
//     joins the discard pile. Baal takes one of the opponent's brown or grey
//     cards. Hades builds a card from the discard pile. Zeus discards any
//     structure card that reveals nothing (one that does would open).
// Shields cost the opponent a coin each under Poliorcetics. In Age II an
// offering token goes to the player who uncovers its face-down card, or
// discards it face down (Zeus), and lowers that player's divinity prices.
// Left out: the military track itself (its coin tokens, Minerva's block);
// what the line's card, or the cards Hades, the Mausoleum and Property Fraud
// build, bring (production, shields, coins); discarding the line's card for
// coins (it widens the search several times over); what revealed cards
// are; production destroyed by the Statue of Zeus or Circus Maximus; the
// Senate, which stays as it is: influence placed or moved in the fight
// (Turn of Events, Knossos (14), conspirators, senators) changes no
// decree's controller, so decree 14's coins, decree 16's conspirators and
// the decrees behind wonder and conspirator prices keep their start
// values; and safe cards other than the line's for moves that take one.
class OpeningFight {
 public:
  static constexpr int kNobody = -1;

  // Searched positions before the rest counts as no escape; the order is
  // fixed, so the result stays deterministic.
  static constexpr int kNodeBudget = 1 << 14;

  OpeningFight(const DuelStateData& data, const Facts& facts,
               SafeCardGame& game, int budget = kNodeBudget)
      : data_(data),
        game_(game),
        budget_(budget),
        actor_(facts.actor),
        window_(data.may_trigger_prepared_conspiracy),
        decree_coins_(data.tracks.age) {
    if (const std::optional<Player> controller =
            rules::DecreeController(data, 14)) {
      decree_ = *controller;
    }
    const std::vector<int> face_up = FaceUpDivinities(data);
    const auto pantheon = [&face_up](int id) {
      return std::find(face_up.begin(), face_up.end(), id) != face_up.end();
    };
    ra_ = pantheon(12);
    anubis_ = pantheon(10);
    for (Player owner = 0; owner < 2; ++owner) {
      for (const bool built : {false, true}) {
        const std::vector<int>& ids = built ? facts.built_wonder_ids[owner]
                                            : facts.unbuilt_wonders[owner];
        for (int id : ids) {
          if (wonders_.size() == kMaxWonders) break;
          const generated::WonderData& item = generated::kWonders[id - 1];
          Wonder wonder;
          wonder.id = id;
          wonder.gain = item.item.coins;
          wonder.loss = item.opponent_coin_loss;
          wonder.military = item.item.military;
          for (Player payer = 0; payer < 2; ++payer) {
            wonder.extra[payer] = HasExtraTurn(data, payer, id);
          }
          const int bit = 1 << wonders_.size();
          if (owner == 1) start_.owner |= bit;
          if (built) start_.built |= bit;
          if (id == 15) sanctuary_ = bit;
          wonders_.push_back(wonder);
          owners_.push_back(owner);
        }
      }
    }
    for (Player payer = 0; payer < 2; ++payer) {
      // Resource-choice wonders whose being built by the payer can change.
      for (std::size_t index = 0; index < wonders_.size(); ++index) {
        const int bit = 1 << index;
        if (generated::kWonders[wonders_[index].id - 1]
                    .item.resource_choice_mask != 0 &&
            Reachable(payer, index) && choices_[payer].size() < kMaxChoices) {
          choices_[payer].push_back(bit);
        }
      }
      economy_[payer] =
          OwnedBy(data, Material(MaterialKind::kProgress, 3), payer);
      poliorcetics_[payer] =
          OwnedBy(data, Material(MaterialKind::kProgress, 14), payer);
      if (!pantheon(5)) continue;
      // Baal takes one of the opponent's brown or grey cards.
      for (int id = 1; id <= static_cast<int>(generated::kBuildings.size());
           ++id) {
        const BuildingType type = generated::kBuildings[id - 1].type;
        const MaterialIndex card = Material(MaterialKind::kBuilding, id);
        if ((type == BuildingType::kBrown || type == BuildingType::kGrey) &&
            ConstructedBy(data, card, 1 - payer) &&
            baal_.size() < kMaxBaalMoves) {
          baal_.push_back({payer, card});
        }
      }
    }
    for (int id : face_up) {
      if (divinities_.size() == kMaxDivinities) break;
      divinities_.push_back({id, {}});
      if (id == 8 || id == 11) pile_matters_ = true;
    }
    // The offering tokens: owned, on a face-down card of the Age II
    // structure, or gone.
    for (int token = 0; token < static_cast<int>(kMaxTokens); ++token) {
      const MaterialPlacement& placement =
          data.materials[Material(MaterialKind::kOffering, token + 1)];
      token_discount_[token] = generated::kOfferingTokens[token].discount;
      if (placement.zone == Zone::kPlayerArea &&
          (placement.owner == 0 || placement.owner == 1)) {
        start_.tokens[placement.owner] |= 1 << token;
      } else if (placement.zone == Zone::kBoard && data.tracks.age == 2) {
        if (const auto position = AgeTwoSlotPosition(placement.position)) {
          const int card = game.IndexAt(position->first, position->second);
          if (card >= 0 && ((game.InitialFaceUp() >> card) & 1) == 0) {
            token_card_[token] = card;
          }
        }
      }
    }
    for (Player player = 0; player < 2; ++player) {
      for (Divinity& divinity : divinities_) {
        const MaterialPlacement& placement =
            data.materials[Material(MaterialKind::kDivinity, divinity.id)];
        const int printed = data.tracks.game_start_player == player
                                ? 9 - placement.position
                                : placement.position + 2;
        const int base = divinity.id == 16 ? 2 * printed : printed;
        for (int subset = 0; subset < (1 << kMaxTokens); ++subset) {
          int discount = 0;
          for (std::size_t token = 0; token < kMaxTokens; ++token) {
            if ((subset >> token) & 1) discount += token_discount_[token];
          }
          divinity.base[player][subset] = base - discount;
        }
      }

      start_.treasury[player] = std::min(data.players[player].coins, kMaxCoins);
      start_.astarte[player] =
          std::min(data.players[player].astarte_coins, kMaxAstarte);
      start_.events[player] = facts.turn_of_events[player];
      start_.fraud[player] = facts.property_fraud[player];
      start_.unprepared_events[player] =
          facts.unprepared_turn_of_events[player];
      start_.unprepared_fraud[player] =
          facts.unprepared_property_fraud[player];
      if (!rules::ControlsDecree(data, player, 16)) continue;
      // Senators cost one coin per senator built, unless progress 11 makes
      // them free.
      free_senators_[player] =
          OwnedBy(data, Material(MaterialKind::kProgress, 11), player);
      for (int card = 0; card < game.Cards(); ++card) {
        if (((game.InitialFaceUp() >> card) & 1) == 0 ||
            !IsConspirator(game.CardAt(card))) {
          continue;
        }
        const rules::PaymentPlan plan =
            rules::MinimumPayment(data, player, game.CardAt(card));
        conspirators_[player].push_back(
            {card, {plan.coin_cost, plan.trade_cost}});
      }
    }
    start_.present = game.Start();
    start_.face_up = game.InitialFaceUp();
    start_.discards =
        pile_matters_ ? std::min(facts.discarded_buildings, kMaxDiscards) : 0;
    start_.divinities = (1 << divinities_.size()) - 1;
    memo_.reserve(256);
  }

  // Who opens next with the actor to move, or kNobody.
  int Opener() { return Search(start_, actor_, window_, true); }

  // Whether the search ran out of nodes, its result then partly guessed.
  // Within the budget the search is the same at any larger one.
  bool Exhausted() const { return nodes_ > budget_; }

  // Exact cache key: every member the search reads, fixed at construction
  // (search state such as nodes_, memo_, prices_ and the structure's memo
  // is left out, and so is the budget: only results a full search would
  // return are filed), plus the price inputs the search reads from data_.
  // Lists keep their order, which the search follows.
  void AppendKey(std::string& out) const {
    game_.AppendKey(out);
    AppendKeyByte(out, actor_);
    AppendKeyByte(out, window_ ? 1 : 0);
    AppendKeyByte(out, decree_ ? 1 + *decree_ : 0);
    if (decree_) AppendKeyByte(out, decree_coins_);
    int flags = 0;
    for (const bool flag :
         {ra_, anubis_, pile_matters_, economy_[0], economy_[1],
          poliorcetics_[0], poliorcetics_[1], free_senators_[0],
          free_senators_[1]}) {
      flags = (flags << 1) | (flag ? 1 : 0);
    }
    AppendKeyBytes(out, static_cast<std::uint16_t>(flags));
    AppendKeyByte(out, sanctuary_);
    AppendKeyByte(out, static_cast<int>(wonders_.size()));
    for (std::size_t index = 0; index < wonders_.size(); ++index) {
      const Wonder& wonder = wonders_[index];
      AppendKeyByte(out, wonder.id);
      AppendKeyByte(out, (wonder.extra[0] ? 1 : 0) | (wonder.extra[1] ? 2 : 0));
      AppendKeyByte(out, owners_[index]);
    }
    for (Player payer = 0; payer < 2; ++payer) {
      AppendKeyByte(out, static_cast<int>(choices_[payer].size()));
      for (int bit : choices_[payer]) AppendKeyByte(out, bit);
    }
    AppendKeyByte(out, static_cast<int>(baal_.size()));
    for (const BaalMove& move : baal_) {
      AppendKeyByte(out, move.taker);
      AppendKeyBytes(out, move.card);
    }
    // base[p][s] is base[p][0] less the fixed token discounts of s.
    AppendKeyByte(out, static_cast<int>(divinities_.size()));
    for (const Divinity& divinity : divinities_) {
      AppendKeyByte(out, divinity.id);
      for (Player player = 0; player < 2; ++player) {
        AppendKeyBytes(out,
                       static_cast<std::int32_t>(divinity.base[player][0]));
      }
    }
    for (int card : token_card_) AppendKeyByte(out, card + 1);
    for (Player player = 0; player < 2; ++player) {
      AppendKeyByte(out, static_cast<int>(conspirators_[player].size()));
      for (const Conspirator& conspirator : conspirators_[player]) {
        AppendKeyByte(out, conspirator.card);
        AppendKeyBytes(out, static_cast<std::int32_t>(conspirator.price.coins));
        AppendKeyBytes(out, static_cast<std::int32_t>(conspirator.price.trade));
      }
    }
    for (Player player = 0; player < 2; ++player) {
      AppendKeyByte(out, start_.treasury[player]);
      AppendKeyByte(out, start_.astarte[player]);
      AppendKeyByte(out, start_.tokens[player]);
      AppendKeyByte(out, (start_.events[player] ? 1 : 0) |
                             (start_.fraud[player] ? 2 : 0) |
                             (start_.unprepared_events[player] ? 4 : 0) |
                             (start_.unprepared_fraud[player] ? 8 : 0));
      AppendKeyByte(out, start_.conspired[player]);
    }
    AppendKeyByte(out, start_.discards);
    AppendKeyByte(out, start_.divinities);
    AppendKeyByte(out, start_.owner);
    AppendKeyByte(out, start_.built);
    AppendKeyByte(out, start_.removed);
    AppendKeyByte(out, start_.baal);
    AppendKeyBytes(out, start_.present);
    AppendKeyBytes(out, start_.face_up);
    AppendPriceInputs(data_, out);
  }

 private:
  static constexpr std::size_t kMaxDivinities = 6;
  static constexpr std::size_t kMaxTokens = 3;
  static constexpr std::size_t kMaxWonders = 8;
  static constexpr std::size_t kMaxChoices = 2;
  // Baal moves fit in five key bits.
  static constexpr std::size_t kMaxBaalMoves = 31;
  static constexpr int kMaxCoins = 255;
  static constexpr int kMaxAstarte = 15;
  static constexpr int kMaxConspired = 3;
  // Three cards can leave the pile on one line (Hades, the Mausoleum, Isis),
  // so four tell exactly whether one is left.
  static constexpr int kMaxDiscards = 4;
  static constexpr int kPriceless = 1000;

  struct Price {
    int coins = kPriceless;
    // The part of it paid for trade, which goes to an opponent with Economy.
    int trade = 0;
  };

  struct Wonder {
    int id = 0;
    std::array<bool, 2> extra{};
    int gain = 0;
    int loss = 0;
    int military = 0;
  };

  struct Divinity {
    int id = 0;
    // Price before the Sanctuary discount, per player and token subset.
    std::array<std::array<int, 1 << kMaxTokens>, 2> base{};
  };

  struct Conspirator {
    int card = 0;
    Price price;
  };

  struct BaalMove {
    Player taker = 0;
    MaterialIndex card = kNoMaterialIndex;
  };

  struct State {
    std::array<int, 2> treasury{};
    std::array<int, 2> astarte{};
    // Offering tokens owned, one bit per kOfferingTokens entry.
    std::array<int, 2> tokens{};
    // Prepared conspiracies not triggered yet.
    std::array<bool, 2> events{};
    std::array<bool, 2> fraud{};
    // Conspiracies not prepared yet.
    std::array<bool, 2> unprepared_events{};
    std::array<bool, 2> unprepared_fraud{};
    // Conspirators built in the fight.
    std::array<int, 2> conspired{};
    int discards = 0;
    // Face-up divinities still in the Pantheon, one bit per divinities_.
    int divinities = 0;
    // One bit per wonders_ entry: owned by player 1, built, removed.
    int owner = 0;
    int built = 0;
    int removed = 0;
    // The card Baal has moved: 0 for none, else 1 + its index in baal_.
    int baal = 0;
    // Structure cards still there and face-up ones, one bit per
    // SafeCardGame card.
    std::uint32_t present = 0;
    std::uint32_t face_up = 0;
  };

  struct Key {
    std::uint64_t low = 0;
    std::uint64_t high = 0;
    std::uint64_t cards = 0;
    bool operator==(const Key&) const = default;
  };

  struct KeyHash {
    std::size_t operator()(const Key& key) const {
      std::uint64_t hash = key.low;
      hash = hash * 0x9E3779B97F4A7C15ULL ^ key.high;
      hash = hash * 0x9E3779B97F4A7C15ULL ^ key.cards;
      return std::hash<std::uint64_t>{}(hash);
    }
  };

  static Key MakeKey(const State& state, Player mover, bool window) {
    std::uint64_t low = 0;
    const auto put = [&low](int value, int bits) {
      low = (low << bits) | static_cast<std::uint64_t>(value);
    };
    for (Player player = 0; player < 2; ++player) {
      put(state.treasury[player], 8);
      put(state.astarte[player], 4);
      put(state.tokens[player], 3);
      put(state.events[player] ? 1 : 0, 1);
      put(state.fraud[player] ? 1 : 0, 1);
      put(state.unprepared_events[player] ? 1 : 0, 1);
      put(state.unprepared_fraud[player] ? 1 : 0, 1);
      put(state.conspired[player], 2);
    }
    put(state.discards, 3);
    put(state.divinities, 6);
    put(state.baal, 5);
    put(mover, 1);
    put(window ? 1 : 0, 1);
    const std::uint64_t high = (static_cast<std::uint64_t>(state.owner) << 16) |
                               (static_cast<std::uint64_t>(state.built) << 8) |
                               static_cast<std::uint64_t>(state.removed);
    const std::uint64_t cards =
        (static_cast<std::uint64_t>(state.face_up & state.present) << 32) |
        state.present;
    return {low, high, cards};
  }

  static int Slots(const State& state) {
    return 7 - std::popcount(static_cast<unsigned>(state.built));
  }

  static Player OwnerOf(const State& state, int bit) {
    return (state.owner & bit) != 0 ? 1 : 0;
  }

  static bool Unbuilt(const State& state, int bit, Player player) {
    return OwnerOf(state, bit) == player && (state.built & bit) == 0 &&
           (state.removed & bit) == 0;
  }

  // The taker removes a structure card; what it uncovers is revealed. An
  // offering token on an uncovered card, or on the card itself while face
  // down, goes to the taker.
  State Take(const State& state, int card, Player taker) const {
    State next = state;
    const std::uint32_t revealed =
        game_.Reveals(state.present, state.face_up, card);
    std::uint32_t reached = revealed;
    if (((state.face_up >> card) & 1) == 0) reached |= 1u << card;
    for (int token = 0; token < static_cast<int>(kMaxTokens); ++token) {
      if (token_card_[token] >= 0 && ((reached >> token_card_[token]) & 1)) {
        next.tokens[taker] |= 1 << token;
      }
    }
    next.face_up |= revealed;
    next.present &= ~(1u << card);
    return next;
  }

  // Cards a move keeping the turn may take: the line's safe card and every
  // available face-up card that reveals.
  std::vector<int> KeptCards(const State& state, int take) const {
    std::vector<int> cards;
    if (take >= 0) cards.push_back(take);
    for (int card = 0; card < game_.Cards(); ++card) {
      if (game_.Available(state.present, card) &&
          ((state.face_up >> card) & 1) != 0 &&
          game_.Reveals(state.present, state.face_up, card) != 0) {
        cards.push_back(card);
      }
    }
    return cards;
  }

  // Whether the payer may come to build the wonder: only Ra hands a wonder
  // over and only Anubis unbuilds one.
  bool Reachable(Player payer, std::size_t index) const {
    const bool built = (start_.built & (1 << index)) != 0;
    return (owners_[index] == payer || ra_) && (!built || anubis_);
  }

  // Which of the payer's resource-choice wonders it has built.
  int Variant(const State& state, Player payer) const {
    int variant = 0;
    for (std::size_t choice = 0; choice < choices_[payer].size(); ++choice) {
      const int bit = choices_[payer][choice];
      if ((state.built & bit) != 0 && OwnerOf(state, bit) == payer) {
        variant |= 1 << choice;
      }
    }
    return variant;
  }

  // The payer's wonder prices for a variant and Baal's move, computed on
  // first use.
  const Price& WonderPrice(const State& state, Player payer,
                           std::size_t index) {
    const int variant = Variant(state, payer);
    const int slot = (state.baal << 3) | (variant << 1) | payer;
    auto found = prices_.find(slot);
    if (found == prices_.end()) {
      found = prices_.emplace(slot, Prices(payer, variant, state.baal)).first;
    }
    return found->second[index];
  }

  std::array<Price, kMaxWonders> Prices(Player payer, int variant,
                                        int baal) const {
    // Payment reads placements, the Senate and the tracks only.
    std::optional<DuelStateData> scratch;
    if (variant != Variant(start_, payer) || baal != 0) {
      scratch.emplace();
      scratch->materials = data_.materials;
      scratch->players = data_.players;
      scratch->senate_influence = data_.senate_influence;
      scratch->senate_reserve = data_.senate_reserve;
      scratch->tracks = data_.tracks;
      const auto constructed =
          static_cast<MaterialFlags>(MaterialFlag::kConstructed);
      for (std::size_t choice = 0; choice < choices_[payer].size(); ++choice) {
        const int index = std::countr_zero(
            static_cast<unsigned>(choices_[payer][choice]));
        MaterialPlacement& placement = scratch->materials[Material(
            MaterialKind::kWonder, wonders_[index].id)];
        if ((variant >> choice) & 1) {
          placement.zone = Zone::kPlayerArea;
          placement.owner = static_cast<std::int8_t>(payer);
          placement.flags |= constructed;
        } else if (placement.owner == payer) {
          placement.flags &= static_cast<MaterialFlags>(~constructed);
        }
      }
      if (baal != 0) {
        const BaalMove& move = baal_[baal - 1];
        scratch->materials[move.card].owner =
            static_cast<std::int8_t>(move.taker);
      }
    }
    const DuelStateData& priced = scratch ? *scratch : data_;
    std::array<Price, kMaxWonders> prices{};
    for (std::size_t index = 0; index < wonders_.size(); ++index) {
      if (!Reachable(payer, index)) continue;
      const rules::PaymentPlan plan = rules::MinimumPayment(
          priced, payer, Material(MaterialKind::kWonder, wonders_[index].id));
      prices[index] = {std::min(plan.coin_cost, kPriceless), plan.trade_cost};
    }
    return prices;
  }

  // A card joins the discard pile, counted only while the pile matters.
  void Discard(State& state) const {
    if (pile_matters_) {
      state.discards = std::min(state.discards + 1, kMaxDiscards);
    }
  }

  // Spends the treasury first, then Astarte coins, as the engine does.
  static bool Pay(State& state, Player player, int coins) {
    if (coins > state.treasury[player] + state.astarte[player]) return false;
    const int treasury = std::min(state.treasury[player], coins);
    state.treasury[player] -= treasury;
    state.astarte[player] -= coins - treasury;
    return true;
  }

  static void Gain(State& state, Player player, int coins) {
    state.treasury[player] = std::min(state.treasury[player] + coins, kMaxCoins);
  }

  static void Lose(State& state, Player player, int coins) {
    state.treasury[player] = std::max(0, state.treasury[player] - coins);
  }

  // A purchase: the price, and its trade to an opponent owning Economy.
  bool Buy(State& state, Player buyer, const Price& price) const {
    if (!Pay(state, buyer, price.coins)) return false;
    if (economy_[1 - buyer]) Gain(state, 1 - buyer, price.trade);
    return true;
  }

  // Shields move the conflict pawn; under Poliorcetics each step costs the
  // opponent a coin.
  void Shields(State& state, Player player, int military) const {
    if (poliorcetics_[player]) Lose(state, 1 - player, military);
  }

  void Build(State& state, Player builder, std::size_t index) const {
    const int bit = 1 << index;
    const Wonder& wonder = wonders_[index];
    state.built |= bit;
    Gain(state, builder, wonder.gain);
    Lose(state, 1 - builder, wonder.loss);
    Shields(state, builder, wonder.military);
    if (decree_) Gain(state, *decree_, decree_coins_);
    // The Mausoleum builds a discarded card.
    if (wonder.id == 5 && state.discards > 0) --state.discards;
    if (Slots(state) == 0) {
      state.removed |= ((1 << wonders_.size()) - 1) & ~state.built;
    }
  }

  int DivinityPrice(const State& state, Player player,
                    const Divinity& divinity, int subset) const {
    const bool sanctuary = sanctuary_ != 0 && (state.built & sanctuary_) != 0 &&
                           OwnerOf(state, sanctuary_) == player;
    return std::max(0, divinity.base[player][subset] - (sanctuary ? 2 : 0));
  }

  // Who opens, or kNobody: the mover is to move, and `window` tells whether
  // it may still trigger a prepared conspiracy this turn.
  int Search(const State& state, Player mover, bool window, bool root) {
    if ((state.present & ~state.face_up) == 0) return kNobody;
    const Player other = 1 - mover;
    const Key key = MakeKey(state, mover, window);
    if (!root) {
      if (const auto found = memo_.find(key); found != memo_.end()) {
        return found->second;
      }
    }
    const SafeCardGame::Line line = game_.Solve(state.present, state.face_up);
    // An even line leaves the mover without a safe card first.
    if (++nodes_ > budget_) return line.length % 2 == 0 ? mover : other;
    // Best for the mover: the other opens, then nobody, then itself.
    const auto rank = [other](int opener) {
      return opener == other ? 2 : opener == kNobody ? 1 : 0;
    };
    int opener = mover;
    bool done = false;
    // `keep` keeps the turn: an extra turn, or the same turn's main action
    // after a conspiracy (`same_turn`).
    const auto consider = [&](const State& next, bool keep, bool same_turn) {
      if (done) return;
      const int result = Search(next, keep ? mover : other,
                                !(keep && same_turn), false);
      if (rank(result) > rank(opener)) {
        opener = result;
        done = result == other;
      }
    };

    // Turn of Events discards one card, then maybe a second, each revealing
    // what it uncovers at once; `then` goes on with the turn.
    const auto discard = [&](const State& base, const auto& then) {
      const int take = game_.Solve(base.present, base.face_up).take;
      for (int first : KeptCards(base, take)) {
        if (done) return;
        State one = Take(base, first, mover);
        Discard(one);
        then(one);
        const int next = game_.Solve(one.present, one.face_up).take;
        for (int second : KeptCards(one, next)) {
          if (done) return;
          State two = Take(one, second, mover);
          Discard(two);
          then(two);
        }
      }
    };
    // Property Fraud builds a face-up row-1 card, which covers nothing.
    const auto fraud = [&](const State& base, const auto& then) {
      for (std::uint32_t targets = game_.LastRow() & base.present;
           !done && targets != 0; targets &= targets - 1) {
        then(Take(base, std::countr_zero(targets), mover));
      }
    };
    // Curia Julia may trigger an unprepared conspiracy before its extra
    // turn.
    const auto curia = [&](const State& built) {
      const auto extra = [&](const State& next) {
        consider(next, true, false);
      };
      if (built.unprepared_events[mover]) {
        State base = built;
        base.unprepared_events[mover] = false;
        discard(base, extra);
      }
      if (built.unprepared_fraud[mover]) {
        State base = built;
        base.unprepared_fraud[mover] = false;
        fraud(base, extra);
      }
    };
    const auto same_turn = [&](const State& next) {
      consider(next, true, true);
    };

    if (line.take >= 0) {
      const State taken = Take(state, line.take, mover);
      consider(taken, false, false);
      // Or it prepares a conspiracy, which may trigger from the next turn.
      if (state.unprepared_events[mover]) {
        State prepared = taken;
        prepared.unprepared_events[mover] = false;
        prepared.events[mover] = true;
        consider(prepared, false, false);
      }
      if (state.unprepared_fraud[mover]) {
        State prepared = taken;
        prepared.unprepared_fraud[mover] = false;
        prepared.fraud[mover] = true;
        consider(prepared, false, false);
      }
    }
    if (window && state.events[mover]) {
      State base = state;
      base.events[mover] = false;
      discard(base, same_turn);
    }
    if (window && state.fraud[mover]) {
      State base = state;
      base.fraud[mover] = false;
      fraud(base, same_turn);
    }
    for (const Conspirator& conspirator : conspirators_[mover]) {
      if (done) break;
      if (!game_.Available(state.present, conspirator.card) ||
          state.conspired[mover] == kMaxConspired) {
        continue;
      }
      State next = Take(state, conspirator.card, mover);
      Price price = conspirator.price;
      if (!free_senators_[mover]) price.coins += state.conspired[mover];
      if (!Buy(next, mover, price)) continue;
      ++next.conspired[mover];
      consider(next, true, false);
    }
    const std::vector<int> kept = KeptCards(state, line.take);
    for (std::size_t index = 0; !done && index < wonders_.size(); ++index) {
      if (Slots(state) == 0 || !Unbuilt(state, 1 << index, mover)) continue;
      const bool extra = wonders_[index].extra[mover];
      // Any other wonder needs the safe card: with another it would open.
      if (!extra && line.take < 0) continue;
      State built = state;
      if (!Buy(built, mover, WonderPrice(state, mover, index))) continue;
      Build(built, mover, index);
      if (!extra) {
        consider(Take(built, line.take, mover), false, false);
        continue;
      }
      for (int card : kept) {
        const State taken = Take(built, card, mover);
        consider(taken, true, false);
        if (wonders_[index].id == 13) curia(taken);
      }
    }
    for (std::size_t index = 0; !done && index < divinities_.size(); ++index) {
      if (((state.divinities >> index) & 1) == 0) continue;
      const Divinity& divinity = divinities_[index];
      const int owned = state.tokens[mover];
      for (int subset = owned;; subset = (subset - 1) & owned) {
        const int price = DivinityPrice(state, mover, divinity, subset);
        // A token that lowers nothing is kept.
        bool wasted = false;
        for (int token = 0; token < static_cast<int>(kMaxTokens); ++token) {
          const int bit = 1 << token;
          wasted = wasted ||
                   ((subset & bit) != 0 &&
                    DivinityPrice(state, mover, divinity, subset & ~bit) ==
                        price);
        }
        State next = state;
        if (!wasted && Pay(next, mover, price)) {
          next.tokens[mover] &= ~subset;
          next.divinities &= ~(1 << index);
          Activate(next, mover, divinity.id, consider, curia);
        }
        if (done || subset == 0) break;
      }
    }
    if (!root) memo_.emplace(key, opener);
    return opener;
  }

  template <typename Consider, typename Curia>
  void Activate(State& next, Player mover, int id, const Consider& consider,
                const Curia& curia) {
    const generated::ItemData& item = generated::kDivinities[id - 1].item;
    Gain(next, mover, item.coins);
    Shields(next, mover, item.military);
    if (id == 4) {
      next.astarte[mover] = std::min(next.astarte[mover] + 7, kMaxAstarte);
    }
    // Hades builds a discarded card.
    if (id == 8 && next.discards > 0) --next.discards;
    if (id == 9) {
      // Zeus discards a structure card; one that reveals a face-down card
      // would open it for the opponent.
      Discard(next);
      for (int card = 0; card < game_.Cards(); ++card) {
        if (((next.present >> card) & 1) != 0 &&
            game_.Reveals(next.present, next.face_up, card) == 0) {
          consider(Take(next, card, mover), false, false);
        }
      }
      return;
    }
    bool chose = false;
    if (id == 5) {
      for (std::size_t move = 0; move < baal_.size(); ++move) {
        if (baal_[move].taker != mover) continue;
        State taken = next;
        taken.baal = static_cast<int>(move) + 1;
        consider(taken, false, false);
        chose = true;
      }
    }
    for (std::size_t index = 0; index < wonders_.size(); ++index) {
      const int bit = 1 << index;
      if (id == 10 && (next.built & bit) != 0) {
        State unbuilt = next;
        unbuilt.built &= ~bit;
        Discard(unbuilt);
        consider(unbuilt, false, false);
        chose = true;
      } else if (id == 11 && next.discards > 0 && Slots(next) > 0 &&
                 Unbuilt(next, bit, mover)) {
        State built = next;
        --built.discards;
        Build(built, mover, index);
        consider(built, wonders_[index].extra[mover], false);
        if (wonders_[index].id == 13 && wonders_[index].extra[mover]) {
          curia(built);
        }
        chose = true;
      } else if (id == 12 && Unbuilt(next, bit, 1 - mover)) {
        State taken = next;
        taken.owner = mover == 1 ? taken.owner | bit : taken.owner & ~bit;
        consider(taken, false, false);
        chose = true;
      }
    }
    // The choice is mandatory when there is one.
    if (!chose) consider(next, false, false);
  }

  const DuelStateData& data_;
  SafeCardGame& game_;
  int budget_;
  Player actor_;
  bool window_;
  int decree_coins_;
  std::optional<Player> decree_;
  bool ra_ = false;
  bool anubis_ = false;
  std::vector<Wonder> wonders_;
  std::vector<Player> owners_;
  // Per payer, the bits of resource-choice wonders whose state can change.
  std::array<std::vector<int>, 2> choices_;
  std::vector<BaalMove> baal_;
  std::unordered_map<int, std::array<Price, kMaxWonders>> prices_;
  int sanctuary_ = 0;
  std::vector<Divinity> divinities_;
  std::array<int, kMaxTokens> token_discount_{};
  // The structure card each offering token lies on, or -1.
  std::array<int, kMaxTokens> token_card_{-1, -1, -1};
  // Whether the discard pile can change a result: only Hades and Isis read
  // it.
  bool pile_matters_ = false;
  std::array<std::vector<Conspirator>, 2> conspirators_;
  std::array<bool, 2> free_senators_{};
  std::array<bool, 2> economy_{};
  std::array<bool, 2> poliorcetics_{};
  State start_;
  int nodes_ = 0;
  std::unordered_map<Key, int, KeyHash> memo_;
};

// Value of holding `count` flips: the first is worth 1 and each further one
// kFlipDecay times the previous, so the last flip a player holds is the most
// precious and extra ones add less and less.
constexpr double kFlipDecay = 0.6;

double FlipHoldingValue(double count) {
  return (1.0 - std::pow(kFlipDecay, count)) / (1.0 - kFlipDecay);
}

// Flips matter while cards remain to be revealed; afterwards a play-again
// is only a double move.
double RevealStakes(const Facts& facts) {
  return facts.hidden_cards > 0 || facts.future_cards > 0 ? 1.0 : 0.5;
}

// The last-card race (video 2.3: play-again at the end of Age I grabs the
// Age II start). A turn takes one card and a replay takes one and keeps the
// turn. A prepared Turn of Events discards one or two cards before a main
// action; an owned one is prepared by taking a card on a turn without
// replay, and can be triggered from the holder's next turn on. The race
// covers a full structure: Agora's Age I holds 25 cards.
constexpr int kTurnOfEvents = 1;
constexpr int kUnpreparedEvents = 2;
constexpr int kRaceCards = 25;
constexpr int kRaceFlips = 4;

int PrepareEvents(int events) {
  return (events & kUnpreparedEvents) != 0
             ? (events & ~kUnpreparedEvents) | kTurnOfEvents
             : events;
}

// Whether the player to move takes the last of `cards` (at least one), at
// the main action or (`at_start`) before the trigger window of a turn.
bool RaceWins(int cards, int own, int other, int own_events, int other_events,
              bool at_start) {
  using Table = std::array<
      std::array<std::array<std::array<std::array<bool, 4>, 4>, kRaceFlips + 1>,
                 kRaceFlips + 1>,
      kRaceCards + 1>;
  // [0]: at the main action; [1]: at the start of a turn.
  static const std::array<Table, 2> tables = [] {
    std::array<Table, 2> result{};
    Table& main = result[0];
    Table& start = result[1];
    for (int n = 1; n <= kRaceCards; ++n) {
      for (int a = 0; a <= kRaceFlips; ++a) {
        for (int b = 0; b <= kRaceFlips; ++b) {
          for (int ea = 0; ea < 4; ++ea) {
            for (int eb = 0; eb < 4; ++eb) {
              main[n][a][b][ea][eb] =
                  n == 1 || !start[n - 1][b][a][eb][PrepareEvents(ea)] ||
                  (a > 0 && start[n - 1][a - 1][b][ea][eb]);
            }
          }
        }
      }
      for (int a = 0; a <= kRaceFlips; ++a) {
        for (int b = 0; b <= kRaceFlips; ++b) {
          for (int ea = 0; ea < 4; ++ea) {
            for (int eb = 0; eb < 4; ++eb) {
              bool wins = main[n][a][b][ea][eb];
              if ((ea & kTurnOfEvents) != 0) {
                for (int discarded = 1; discarded <= 2; ++discarded) {
                  const int left = n - discarded;
                  wins = wins ||
                         (left == 0 ||
                          (left > 0 &&
                           main[left][a][b][ea & ~kTurnOfEvents][eb]));
                }
              }
              start[n][a][b][ea][eb] = wins;
            }
          }
        }
      }
    }
    return result;
  }();
  return tables[at_start ? 1 : 0][std::clamp(cards, 1, kRaceCards)]
               [std::clamp(own, 0, kRaceFlips)]
               [std::clamp(other, 0, kRaceFlips)][own_events & 3]
               [other_events & 3];
}

// Cards a triggered conspiracy of `player` still removes from the structure
// on its turn: Turn of Events discards (the first one required while the
// trigger itself resolves) and Property Fraud's construction.
struct Removal {
  int required = 0;
  int optional = 0;
};

Removal PendingRemoval(const DuelStateData& data, Player player) {
  const NodeSource events =
      MaterialNodeSource(Material(MaterialKind::kConspiracy, 11));
  const NodeSource fraud =
      MaterialNodeSource(Material(MaterialKind::kConspiracy, 7));
  Removal removal;
  const NodeFrame& current = data.current;
  if (current.actor == player && current.source == events) {
    if (current.kind == NodeKind::kDiscardAvailableCardRequired) {
      ++removal.required;
    } else if (current.kind == NodeKind::kDiscardAvailableCardOptional) {
      ++removal.optional;
    }
  }
  if (current.actor == player && current.source == fraud &&
      current.kind == NodeKind::kConstructLastRowBuilding) {
    ++removal.required;
  }
  int discards = 0;
  for (const NodeFrame& frame : data.pending) {
    if (frame.actor == player && frame.source == events &&
        frame.kind == NodeKind::kDiscardAvailableCardOptional) {
      ++discards;
    }
  }
  // Both discards still to come: the first one is required.
  if (discards == 2) {
    ++removal.required;
    --discards;
  }
  removal.optional += discards;
  return removal;
}

// Who takes the last card of the current age, when the node tells whose turn
// it is. Property Fraud counts only when it can be triggered at once: its
// shield-free row-1 target may be gone by a later turn.
std::optional<Player> LastCardTaker(const DuelStateData& data,
                                    const Facts& facts,
                                    const std::array<Flips, 2>& flips) {
  const int cards = facts.current_age_cards;
  // `spent`: whose unprepared Turn of Events was just triggered.
  const auto events = [&](Player player, std::optional<Player> spent) {
    if (spent == player) return 0;
    return (facts.turn_of_events[player] ? kTurnOfEvents : 0) |
           (facts.unprepared_turn_of_events[player] ? kUnpreparedEvents : 0);
  };
  // `removed` cards leave the structure on the mover's turn before its main
  // action (`at_start`: before its trigger window); emptying it ends the age
  // on that turn.
  const auto wins = [&](Player mover, int removed, bool at_start,
                        std::optional<Player> spent) {
    const int left = cards - removed;
    if (left < 0) return false;
    if (left == 0) return true;
    return RaceWins(left, flips[mover].replays, flips[1 - mover].replays,
                    events(mover, spent), events(1 - mover, spent), at_start);
  };
  const auto fraud = [&](Player mover, int removed) {
    return facts.property_fraud[mover] && facts.fraud_target &&
           wins(mover, removed + 1, false, std::nullopt);
  };
  const auto taker = [](Player mover, bool mover_wins) {
    return mover_wins ? mover : 1 - mover;
  };
  if (facts.player_turn) {
    const Player mover = facts.actor;
    const bool trigger = data.may_trigger_prepared_conspiracy;
    return taker(mover, wins(mover, 0, trigger, std::nullopt) ||
                            (trigger && fraud(mover, 0)));
  }
  if (data.pending_turn.has_value()) {
    // The main action is done. The actor's removals still pending may end
    // the age on its turn; otherwise the next turn starts.
    const Player actor = data.pending_turn->actor;
    if (actor != 0 && actor != 1) return std::nullopt;
    const Player next = data.pending_turn->extra_turn ? actor : 1 - actor;
    bool valid = false;
    bool actor_takes = false;
    const auto option = [&](int removed, std::optional<Player> spent) {
      if (removed > cards) return;
      valid = true;
      actor_takes =
          actor_takes || removed == cards ||
          taker(next, wins(next, removed, true, spent) ||
                          fraud(next, removed)) == actor;
    };
    const Removal removal = PendingRemoval(data, actor);
    for (int removed = removal.required;
         removed <= removal.required + removal.optional; ++removed) {
      option(removed, std::nullopt);
    }
    if (data.current.kind == NodeKind::kTriggerUnpreparedConspiracy &&
        data.current.actor == actor) {
      // Curia Julia triggers an unprepared conspiracy at once.
      if (facts.unprepared_turn_of_events[actor]) {
        option(1, actor);
        option(2, actor);
      }
      if (facts.unprepared_property_fraud[actor] && facts.fraud_target) {
        option(1, std::nullopt);
      }
    }
    if (!valid) return std::nullopt;
    return actor_takes ? actor : 1 - actor;
  }
  if (!data.pending.empty() &&
      data.pending.front().kind == NodeKind::kPlayerTurn) {
    // A conspiracy triggered at the start of the turn is resolving and the
    // main action follows, or the trigger window itself is still open.
    const Player mover = data.pending.front().actor;
    if (mover != 0 && mover != 1) return std::nullopt;
    const bool window =
        data.current.kind == NodeKind::kTriggerPreparedConspiracy;
    const Removal removal = PendingRemoval(data, mover);
    bool mover_wins = false;
    for (int removed = removal.required;
         removed <= removal.required + removal.optional; ++removed) {
      mover_wins = mover_wins ||
                   wins(mover, removed, window, std::nullopt) ||
                   (window && fraud(mover, removed));
    }
    return taker(mover, mover_wins);
  }
  if (data.current.kind == NodeKind::kChoosePaymentPlan) {
    // A construction waits for its payment plan: its card leaves the
    // structure and the turn ends, unless it is a conspirator taken under
    // decree 16.
    const Player actor = data.current.actor;
    if (actor != 0 && actor != 1) return std::nullopt;
    if (cards <= 1) return actor;
    const std::optional<MaterialIndex> card =
        DecodeMaterialNodeSource(data.current.source);
    const Player next = card && IsConspirator(*card) &&
                                rules::ControlsDecree(data, actor, 16)
                            ? actor
                            : 1 - actor;
    return taker(next, wins(next, 1, true, std::nullopt) || fraud(next, 1));
  }
  return std::nullopt;
}

// The quick fight's budget: a fight within it is the full one, step by
// step, so its result is filed as the full result.
constexpr int kQuickFightBudget = 1 << 10;
constexpr std::size_t kFightCacheLimit = 1 << 16;

// Openers by exact fight key (OpeningFight::AppendKey), kept for the
// thread's later searches. A key holds everything a fight reads, so belief
// worlds that differ only in face-down cards, and both players' readings of
// one world, share entries, and a result is the same cached or not.
using FightCache = std::unordered_map<std::string, int>;
thread_local FightCache fight_cache;
// Tests send every fight through the cache.
thread_local bool skip_quick_fight = false;
// Tests check every cache hit, on any thread, against a fresh search.
std::atomic<bool> verify_fight_cache{false};

void FileFight(std::string key, int opener) {
  if (fight_cache.size() >= kFightCacheLimit) fight_cache.clear();
  fight_cache.emplace(std::move(key), opener);
}

// The uncached computation: the quick fight, else a fresh full one.
int ReferenceOpener(const DuelStateData& data, const Facts& facts) {
  SafeCardGame quick_game(data, facts);
  OpeningFight quick(data, facts, quick_game, kQuickFightBudget);
  const int opener = quick.Opener();
  if (!quick.Exhausted()) return opener;
  SafeCardGame game(data, facts);
  OpeningFight fight(data, facts, game);
  return fight.Opener();
}

// Who opens the structure next (OpeningFight::kNobody when nobody has to),
// or nothing outside a player's turn with a face-down card left. Results
// are filed by exact key: only values a full search returns (a quick
// search within its budget is the full one, step by step).
std::optional<int> Opener(const DuelStateData& data, const Facts& facts) {
  if (!facts.player_turn || facts.available_face_up.empty() ||
      facts.hidden_cards == 0) {
    return std::nullopt;
  }
  // The key reads the constructed fight only, never its search state.
  SafeCardGame quick_game(data, facts);
  OpeningFight quick(data, facts, quick_game, kQuickFightBudget);
  std::string key;
  quick.AppendKey(key);
  if (const auto found = fight_cache.find(key); found != fight_cache.end()) {
    if (verify_fight_cache.load(std::memory_order_relaxed) &&
        ReferenceOpener(data, facts) != found->second) {
      throw std::logic_error(
          "opening fight cache entry differs from a fresh search");
    }
    return found->second;
  }
  if (!skip_quick_fight) {
    const int opener = quick.Opener();
    if (!quick.Exhausted()) {
      FileFight(std::move(key), opener);
      return opener;
    }
  }
  SafeCardGame game(data, facts);
  OpeningFight fight(data, facts, game);
  const int opener = fight.Opener();
  FileFight(std::move(key), opener);
  return opener;
}

// Returns +1 if `player` is not the one forced to open the structure next,
// -1 if they are, 0 if nobody is (no face-down card is left, or all of them
// get revealed with the turn kept). Whoever runs out of safe cards first must
// open, unless the opening fight hands the obligation back.
double OpeningBurden(const DuelStateData& data, const Facts& facts,
                     Player player) {
  const std::optional<int> opener = Opener(data, facts);
  if (!opener || *opener == OpeningFight::kNobody) return 0;
  return *opener == player ? -1.0 : 1.0;
}

// ---------------------------------------------------------------------------
// Senate (blog: politics is the easiest route; blue cards multiply it).
// ---------------------------------------------------------------------------

double PoliticsValue(const DuelStateData& data, const Facts& facts,
                     Player player) {
  double value = 0;
  // A controlled chamber is worth one point in every age: its decree and
  // its end-game points are counted on their own.
  constexpr double kChamberControl = 1.0;
  for (int chamber = 1; chamber <= 6; ++chamber) {
    const int own = data.senate_influence[player][chamber - 1];
    const int other = data.senate_influence[1 - player][chamber - 1];
    value += 0.35 * std::clamp(own - other, -3, 3);
    if (own > other) value += kChamberControl;
  }
  for (int id = 1; id <= 16; ++id) {
    if (rules::ControlsDecree(data, player, id)) {
      // In Ages I and II a decree held by a single cube counts half: one
      // opposing cube ties its chamber.
      double hold = 1.0;
      if (facts.age <= 2) {
        const int chamber =
            data.materials[Material(MaterialKind::kDecree, id)].position / 10;
        const int lead = data.senate_influence[player][chamber - 1] -
                         data.senate_influence[1 - player][chamber - 1];
        if (lead == 1) hold = 0.5;
      }
      value += hold * AgeValue(kDecreeValue[id - 1], facts.age);
    }
  }
  // Senate power: future politicians place 1/2/3 cubes for 0-1/2-3/4+ blue.
  value += 0.6 * (SenateActions(facts, player) - 1) *
           std::min(facts.politicians_in_pool, 6);
  return value;
}

// ---------------------------------------------------------------------------
// Pantheon (video 2.2) and conspiracies (video 2.3).
// ---------------------------------------------------------------------------

int CountOwnedType(const DuelStateData& data, Player player,
                   BuildingType type) {
  return rules::BuiltBuildingCount(data, player, type);
}

double DivinityValue(const DuelStateData& data, const Facts& facts,
                     Player player, int id) {
  const Player other = 1 - player;
  switch (id) {
    case 1: return 3.5;   // Enki
    case 2: return 2.5;   // Ishtar (symbol also enters science)
    case 3: return 1.5;   // Nisaba
    case 4: return 3.0;   // Astarte
    case 5:               // Baal
      return std::min(5.5, 1.0 + 1.5 * (CountOwnedType(data, other,
                                                       BuildingType::kBrown) +
                                        CountOwnedType(data, other,
                                                       BuildingType::kGrey)));
    case 6: return 4.5;   // Tanit
    case 7: return 3.0;   // Aphrodite
    case 8: return 4.0;   // Hades
    case 9: return 3.5;   // Zeus
    case 10: return 4.5;  // Anubis
    case 11:              // Isis
      return facts.unbuilt_wonders[player].empty() ? 1.0 : 3.5;
    case 12: {            // Ra
      if (facts.unbuilt_wonders[other].empty()) return 0.5;
      // The best wonder Ra can take from the opponent (its effect and
      // points), plus 1.5 for a stolen play-again.
      double best = 0;
      for (int wonder : facts.unbuilt_wonders[other]) {
        const generated::WonderData& taken = generated::kWonders[wonder - 1];
        double value =
            kWonderEffect[wonder - 1] + 0.6 * taken.item.victory_points;
        if (taken.extra_turn) value += 1.5;
        best = std::max(best, value);
      }
      return best;
    }
    case 13: return 4.0;  // Mars
    case 14: return 2.0;  // Minerva
    case 15: {            // Neptune
      for (MilitaryTokenState token : data.tracks.military_tokens) {
        if (token == MilitaryTokenState::kAvailable) return 7.5;
      }
      return 1.0;
    }
    case 16: return 2.5;  // Gate
    default: return 0;
  }
}

double PantheonValue(const DuelStateData& data, const Facts& facts,
                     Player player) {
  double value =
      AgeValue({0.5, 0.5, 0.2}, facts.age) * OfferingDiscount(facts, player);
  if (data.tracks.age >= 3) return value;
  double best = 0;
  double second = 0;
  for (int id = 1; id <= static_cast<int>(generated::kDivinities.size());
       ++id) {
    const MaterialPlacement& placement =
        data.materials[Material(MaterialKind::kDivinity, id)];
    if (placement.zone != Zone::kPantheon) continue;
    const int cost = DivinityCost(data, player, id, placement,
                                  OfferingDiscount(facts, player));
    if (data.tracks.age >= 2 && cost > facts.spendable[player]) continue;
    const double net = DivinityValue(data, facts, player, id) - 0.25 * cost;
    if (net > best) {
      second = best;
      best = net;
    } else if (net > second) {
      second = net;
    }
  }
  const double weight = facts.age == 1 ? 0.6 : 1.0;
  const double first_pick = facts.actor == player ? 1.0 : 0.7;
  return value + weight * first_pick * (best + 0.3 * second);
}

// A conspiracy whose target the opponent does not have yet keeps a share of
// its value by age: targets still appear in later ages.
double NoTarget(double potential, const Facts& facts) {
  return potential * AgeValue({0.8, 0.6, 0.3}, facts.age);
}

double ConspiracyValue(const DuelStateData& data, const Facts& facts,
                       Player player) {
  const Player other = 1 - player;
  double value = 0;
  for (int id = 1; id <= 16; ++id) {
    const MaterialPlacement& placement =
        data.materials[Material(MaterialKind::kConspiracy, id)];
    if (placement.zone != Zone::kPlayerArea || placement.owner != player) {
      continue;
    }
    // Drawn conspiracies pay off beyond their own trigger, so each one owned
    // counts, triggered or not.
    value += kConspiracyHeld;
    if (HasFlag(placement, MaterialFlag::kTriggered)) continue;
    double potential = kConspiracyValue[id - 1];
    switch (id) {
      case 1:
        if (facts.unbuilt_wonders[other].empty()) potential = 1.5;
        break;
      case 2:
        potential += 0.3 * ((facts.coins[other] + 1) / 2);
        break;
      case 3:
        if (facts.blue[other] == 0) potential = NoTarget(potential, facts);
        break;
      case 4:
        if (CountOwnedType(data, other, BuildingType::kYellow) == 0) {
          potential = NoTarget(potential, facts);
        }
        break;
      case 12: {
        int own = 0;
        int theirs = 0;
        for (int chamber = 0; chamber < 6; ++chamber) {
          own += data.senate_influence[player][chamber];
          theirs += data.senate_influence[other][chamber];
        }
        potential += 0.3 * own + 0.3 * std::min(theirs, facts.coins[other]);
        break;
      }
      case 13:
        if (CountOwnedType(data, other, BuildingType::kBrown) +
                CountOwnedType(data, other, BuildingType::kGrey) ==
            0) {
          potential = NoTarget(potential, facts);
        }
        break;
      case 16:
        if (facts.built_wonders[other] == 0) {
          potential = NoTarget(potential, facts);
        }
        break;
      default:
        break;
    }
    value += potential *
             (HasFlag(placement, MaterialFlag::kPrepared) ? 1.0 : 0.6);
  }
  return value;
}

// ---------------------------------------------------------------------------
// Progress tokens with lasting effects and science structure.
// ---------------------------------------------------------------------------

double ScienceValue(const DuelStateData& data, const Facts& facts,
                    Player player) {
  double value = 0;
  for (int id = 1; id <= static_cast<int>(generated::kProgressTokens.size());
       ++id) {
    if (OwnedBy(data, Material(MaterialKind::kProgress, id), player)) {
      value += AgeValue(kProgressValue[id - 1], facts.age);
    }
  }
  // A single symbol with its twin still in play can become a progress token.
  for (int symbol = 1; symbol < 8; ++symbol) {
    if (facts.symbols[player][symbol] == 1 && facts.symbol_in_pool[symbol]) {
      value += 0.6;
    }
  }
  return value;
}

// ---------------------------------------------------------------------------
// The next card the player to move can take.
// ---------------------------------------------------------------------------

double CardValue(const DuelStateData& data, const Facts& facts, Player player,
                 MaterialIndex material) {
  const std::optional<MaterialRef> ref = ToMaterialRef(material);
  if (!ref || ref->kind != MaterialKind::kBuilding) return 0;
  const generated::BuildingData& building =
      generated::kBuildings[ref->id - 1];
  const rules::PaymentPlan payment =
      rules::MinimumPayment(data, player, material);
  if (payment.coin_cost > facts.spendable[player]) return -1;
  double value = building.item.victory_points + building.item.coins / 3.0;
  if (building.type == BuildingType::kYellow) {
    value += YellowDiscardValue(facts);
  }
  const int shields =
      building.item.military +
      (facts.strategy[player] && building.type == BuildingType::kRed ? 1 : 0);
  value += 1.4 * shields;
  const int symbol = building.item.scientific_symbol;
  if (symbol > 0) {
    value += facts.symbols[player][symbol] == 0
                 ? (facts.distinct[player] >= 4 ? 6.0 : 2.5)
                 : (facts.symbols[player][symbol] == 1 ? 3.0 : 0.5);
  }
  for (Resource resource : {Resource::kClay, Resource::kWood,
                            Resource::kStone, Resource::kGlass,
                            Resource::kPapyrus}) {
    const int slot = ResourceSlot(resource);
    const int amount = building.resources[resource];
    if (amount <= 0) continue;
    const double before = facts.production[player][slot];
    value += CoverageValue(before + amount, slot < 3, facts.age) -
             CoverageValue(before, slot < 3, facts.age);
  }
  if (building.subtype == BuildingSubtype::kPolitician) {
    value += 0.9 * SenateActions(facts, player);
  } else if (building.subtype == BuildingSubtype::kConspirator) {
    value += 3.5;
  }
  if (building.type == BuildingType::kBlue) {
    const int blue = facts.blue[player];
    if (blue == 1 || blue == 3) value += 0.6 * facts.politicians_in_pool / 2.0;
  }
  if (payment.chain_free) value += 1.0;
  value -= payment.coin_cost / 3.0;
  return value;
}

double CardAccessValue(const DuelStateData& data, const Facts& facts,
                       Player player) {
  if (facts.actor != player) return 0;
  double best = 0;
  double second = 0;
  for (MaterialIndex material : facts.available_face_up) {
    const double value = CardValue(data, facts, player, material);
    if (value > best) {
      second = best;
      best = value;
    } else if (value > second) {
      second = value;
    }
  }
  return best + 0.2 * second;
}

// ---------------------------------------------------------------------------
// Assembly.
// ---------------------------------------------------------------------------

EvaluationBreakdown Evaluate(const DuelStateData& data, Player player) {
  EvaluationBreakdown value;
  const Player other = 1 - player;
  if (data.terminal.reason != TerminalReason::kNone &&
      data.terminal.reason != TerminalReason::kDraw) {
    value.terminal = data.terminal.winner == player ? 100000 : -100000;
  }
  const Facts facts = CollectFacts(data);
  const int age = facts.age;

  value.victory_points = AgeValue({0.5, 0.75, 1.0}, age) *
                         (facts.civilian[player] - facts.civilian[other]);

  // Separate statements keep both products rounded alike (no FMA
  // contraction), so the two viewpoints stay exact negations. A route
  // counts less while the opponent can win by military first.
  const double own_military = MilitaryThreat(facts, player);
  const double other_military = MilitaryThreat(facts, other);
  double own_route = SuddenDeathWeight(facts, player) *
                     RouteThreat(data, facts, player, own_military);
  double other_route = SuddenDeathWeight(facts, other) *
                       RouteThreat(data, facts, other, other_military);
  const double own_keep = 1.0 - kMilitaryRace * other_military;
  const double other_keep = 1.0 - kMilitaryRace * own_military;
  own_route = own_route * own_keep;
  other_route = other_route * other_keep;
  value.immediate_threat = own_route - other_route;

  value.economy =
      EconomyValue(data, facts, player) - EconomyValue(data, facts, other);

  const std::array<Flips, 2> flips{CountFlips(data, facts, 0),
                                   CountFlips(data, facts, 1)};

  // Age I (video 2.1: one of the two Age I goals is the Age II start):
  // whoever trails militarily chooses the Age II start player and so gets
  // first pick in the Pantheon; level, whoever takes the last card. The
  // value carries over to the choice itself, which the engine asks for
  // once Age II has begun.
  constexpr double kAgeTwoChoice = 6.0;
  if (data.tracks.age == 1) {
    const int conflict = facts.oriented_conflict[player];
    double choice = 0;
    if (conflict < 0) {
      choice = 1;
    } else if (conflict > 0) {
      choice = -1;
    } else if (const std::optional<Player> last =
                   LastCardTaker(data, facts, flips)) {
      choice = *last == player ? 0.75 : -0.75;
    }
    value.military += kAgeTwoChoice * choice;
  } else if (data.tracks.age == 2 &&
             data.current.kind == NodeKind::kSelectStartPlayer) {
    value.military +=
        data.current.actor == player ? kAgeTwoChoice : -kAgeTwoChoice;
  }
  const double own_tokens = MilitaryTokenValue(data, facts, player);
  const double other_tokens = MilitaryTokenValue(data, facts, other);
  value.military += kTokenWeight * (own_tokens - other_tokens);

  value.science =
      ScienceValue(data, facts, player) - ScienceValue(data, facts, other);
  value.politics =
      PoliticsValue(data, facts, player) - PoliticsValue(data, facts, other);
  value.pantheon =
      PantheonValue(data, facts, player) - PantheonValue(data, facts, other);
  value.conspiracy = ConspiracyValue(data, facts, player) -
                     ConspiracyValue(data, facts, other);
  value.wonders =
      WonderValue(data, facts, player) - WonderValue(data, facts, other);

  const double holding =
      AgeValue({3.0, 4.0, 5.5}, age) * RevealStakes(facts);
  value.tempo = holding * (FlipHoldingValue(flips[player].reach) -
                           FlipHoldingValue(flips[other].reach)) +
                AgeValue({1.5, 2.0, 3.0}, age) *
                    OpeningBurden(data, facts, player);
  if (facts.player_turn) {
    value.tempo += facts.actor == player ? 1.0 : -1.0;
  }

  value.card_access = 0.35 * (CardAccessValue(data, facts, player) -
                              CardAccessValue(data, facts, other));
  return value;
}

}  // namespace

EvaluationBreakdown StrategistEvaluator::EvaluateState(
    const DuelState& state, Player player) const {
  if (player != 0 && player != 1) {
    throw std::invalid_argument("strategist player must be zero or one");
  }
  return Evaluate(Data(state), player);
}

bool StrategistEvaluator::HasImmediateWinPotential(const DuelState& state,
                                                   Player player) const {
  return DefaultDuelHeuristic().HasImmediateWinPotential(state, player);
}

int StrategistEvaluator::CurrentAgeCardsLeft(const DuelState& state) {
  return CollectFacts(Data(state), /*push_sources=*/false).current_age_cards;
}

StrategistRoutes StrategistEvaluator::RoutesForTesting(
    const DuelState& state) {
  const DuelStateData& data = Data(state);
  const Facts facts = CollectFacts(data);
  StrategistRoutes routes;
  for (Player player = 0; player < 2; ++player) {
    routes.military_threat[player] = MilitaryThreat(facts, player);
    routes.route_threat[player] =
        RouteThreat(data, facts, player, routes.military_threat[player]);
    routes.sudden_death_weight[player] = SuddenDeathWeight(facts, player);
  }
  return routes;
}

std::size_t StrategistFightCacheSizeForTesting() { return fight_cache.size(); }

void StrategistSkipQuickFightForTesting(bool skip) { skip_quick_fight = skip; }

void StrategistVerifyFightCacheForTesting(bool verify) {
  verify_fight_cache.store(verify, std::memory_order_relaxed);
}

void StrategistCorruptFightCacheForTesting() {
  for (auto& [key, opener] : fight_cache) opener = opener == 0 ? 1 : 0;
}

}  // namespace open_spiel::seven_wonders_duel
