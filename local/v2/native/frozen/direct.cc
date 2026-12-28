// Rules, quotations, feature ordering and all static tables follow the sealed 0a source.
#include "direct.h"
#include <cstring>

#include <algorithm>
#include <array>
#include <bit>
#include <bitset>
#include <cmath>
#include <numeric>
#include <stdexcept>

#include "cpp/game/duel_rules.h"

namespace arch::direct {
namespace {
using namespace open_spiel::seven_wonders_duel;
namespace g = generated;
using B = g::BuildingType;
using K = g::ActionKind;
using M = MaterialKind;
using F = MaterialFlag;
using Node = NodeKind;
using Z = Zone;
using Vec = std::array<float, 24>;
static_assert(kInformationStateTensorSize == 18134 &&
              kObservationTensorSize == 1236 &&
              kObservationHeaderWidth == 138 && kPlacementTensorWidth == 6 &&
              kVisibleEventTensorWidth == 14 && kStateFormatVersion == 11);
static_assert(kGameActionRegistryVersion == 1 && kNumDistinctActions == 4512 &&
              g::kActionFamilyCount == 41 && g::kNumDistinctActions == 4506 &&
              static_cast<int>(Node::kCount) == 49 && g::kMaterialCount == 183);

enum Context : I {
  Null,
  Discard,
  OwnCity,
  RivalCity,
  Box,
  Select,
  Deck,
  Draft,
  Board,
  Temple,
  OwnHand,
  OwnPrepared,
  OwnWonder,
  RivalWonder
};
enum SlotType : int {
  Pyramid,
  Hall,
  TempleSlot,
  Wonder,
  Progress,
  Scheme,
  Anonymous,
  Hub
};
constexpr int W = kMaterialOffsets[int(M::kWonder)];
constexpr int Bld = kMaterialOffsets[int(M::kBuilding)];
constexpr int Pro = kMaterialOffsets[int(M::kProgress)];
constexpr int God = kMaterialOffsets[int(M::kDivinity)];
constexpr int Con = kMaterialOffsets[int(M::kConspiracy)];
constexpr int Dec = kMaterialOffsets[int(M::kDecree)];
constexpr int Myth = kMaterialOffsets[int(M::kMythology)];
constexpr int Off = kMaterialOffsets[int(M::kOffering)];
inline void Require(bool ok, const char* msg) {
  if (!ok) [[unlikely]]
    throw std::invalid_argument(msg);
}
inline int Int(float v, int lo, int hi) {
  Require(v >= lo && v <= hi && static_cast<int>(v) == v,
          "bad projected integer");
  return static_cast<int>(v);
}
inline bool Flag(int flags, F f) { return (flags & int(f)) != 0; }
inline bool Face(const MaterialPlacement& m) {
  return Flag(m.flags, F::kFaceUp);
}
inline bool Built(const MaterialPlacement& m) {
  return Flag(m.flags, F::kConstructed);
}
inline bool City(const MaterialPlacement& m) {
  return m.zone == Z::kPlayerArea;
}
inline bool Has(int x, std::initializer_list<int> values) {
  return std::find(values.begin(), values.end(), x) != values.end();
}
inline bool Political(int id) { return Has(id, {1, 2, 3, 4, 9, 11, 14, 15}); }
inline const g::BuildingData& Card(int i) { return g::kBuildings[i - Bld]; }
inline const g::ItemData& Item(int i) {
  if (i < Bld) return g::kWonders[i].item;
  if (i < Pro) return Card(i).item;
  if (i < God) return g::kProgressTokens[i - Pro];
  if (i < Con) return g::kDivinities[i - God].item;
  if (i < Dec) return g::kConspiracies[i - Con];
  if (i < Myth) return g::kDecrees[i - Dec];
  if (i < Off) return g::kMythologyTokens[i - Myth].item;
  return g::kOfferingTokens[i - Off].item;
}
// Static 24 columns, multiplexed by entity family. No outcome or policy
// ranking.
MaterialTable Materials() {
  MaterialTable result{};
  for (int i = 0; i < 183; ++i) {
    auto& f = result[i + 1];
    const auto& item = Item(i);
    int id = item.id;
    f[8] = item.victory_points / 10.f;
    f[9] = item.military / 3.f;
    f[10] = item.coins / 10.f;
    if (item.scientific_symbol) f[14 + item.scientific_symbol] = 1;
    if (i >= Bld && i < Pro) {
      const auto& b = Card(i);
      f[int(b.type) - 1] = 1;
      f[12] = b.subtype == g::BuildingSubtype::kPolitician;
      f[13] = b.subtype == g::BuildingSubtype::kConspirator;
      f[14] = b.type == B::kPurple || b.linked_building < 0;
      f[22] = b.linked_building != 0;
      f[23] = b.type == B::kSenator ? b.senate_section / 3.f
                                    : (item.resource_choice_mask != 0);
    } else {
      int type = int(ToMaterialRef(i)->kind);
      f[type] = 1;
      f[14] = 1;
      if (i < Bld) {
        const auto& w = g::kWonders[i];
        f[11] = w.extra_turn;
        f[15] = Has(id, {13, 14});
        f[16] = w.discard_opponent_building != B::kNone || w.opponent_coin_loss;
        f[17] = item.coins || item.resource_choice_mask || id == 15;
        f[18] = id == 5;
        f[19] = item.military > 0;
        f[20] = w.progress_token_from_box;
        f[21] = id == 16;
        f[22] = (item.resource_choice_mask & 14) != 0;
        f[23] = (item.resource_choice_mask & 48) != 0;
      } else if (i < God) {
        f[22] = Has(id, {11, 12});
        f[23] = Has(id, {8, 14});
      } else if (i < Con) {
        // The seven science bits stay unambiguous for Ishtar.
        if (!item.scientific_symbol) {
          f[16] = Has(id, {5, 9, 10, 12, 15});
          f[17] = Has(id, {4, 5, 6});
          f[18] = Has(id, {8, 11});
          f[19] = Has(id, {13, 14, 15});
          f[20] = Has(id, {1, 3});
        }
        f[22] = g::kDivinities[i - God].type / 6.f;
        f[23] = Has(id, {10, 11, 12});
      } else if (i < Dec) {
        f[15] = Political(id);
        f[16] = Has(id, {1, 2, 3, 4, 12, 13, 14, 16});
        f[17] = Has(id, {2, 12, 13});
        f[18] = Has(id, {7, 8, 11});
        f[19] = id == 6;
        f[20] = Has(id, {5, 10});
        f[21] = Has(id, {1, 16});
      } else if (i < Myth) {
        f[15] = Has(id, {12, 16});
        f[17] = id <= 8 || Has(id, {10, 11, 13, 14, 15});
        f[19] = id == 9;
        f[11] = id == 16;
      } else if (i < Off)
        f[22] = g::kMythologyTokens[i - Myth].type / 5.f;
      else
        f[23] = g::kOfferingTokens[i - Off].discount / 4.f;
    }
  }
  return result;
}

struct Geometry {
  struct Cell {
    int r = 0, c = 0;
    unsigned blockers = 0;
  };
  std::array<std::array<Cell, 25>, 4> cells{};
  std::array<unsigned char, 4000> index{};  // slot + 1
  std::array<int, 4> lengths{};
  constexpr Geometry() {
    for (int p = 1000; p < 4000; ++p) {
      if (auto pos = DecodeDraftPosition(p)) {
        auto a = pos->age;
        int i = lengths[a]++;
        index[p] = i + 1;
        cells[a][i] = {pos->row, pos->column, 0};
      }
    }
    for (int p = 1000; p < 3900; ++p)
      if (index[p]) {
        for (int q : {p + 99, p + 101})
          if (index[q])
            cells[p / 1000][index[p] - 1].blockers |= 1u << (index[q] - 1);
      }
  }
};
constexpr Geometry geom{};
constexpr std::array<int, 6> kChamberPoints{1, 2, 3, 3, 2, 1};
static_assert(geom.lengths == std::array<int, 4>{0, 25, 25, 23});
inline int Pop(unsigned& bits) {
  int slot = std::countr_zero(bits);
  bits &= bits - 1;
  return slot;
}
struct Side {
  int money = 0, progress = 0, unbuilt = 0, wonders = 0, extra = 0, ready = 0,
      hand = 0;
  int affordable = 0, free = 0, active = 0, missing = 0, halls = 0, deficit = 0,
      senate = 0;
  int count = 0, pairs = 0, points = 0, blue = 0, discard = 0, offers = 0,
      surcharge = 0, raw = 0, goods = 0;
  unsigned fixed = 0, types = 0;
  std::array<int, 5> resources{};
  std::array<int, 8> symbols{};
  std::array<int, 9> colors{};
  std::array<MaterialIndex, 3> offerings{};
  void Choice(unsigned mask) {
    types |= mask;
    raw += bool(mask & 14);
    goods += bool(mask & 48);
  }
};

// Temporary rule inputs reconstructed solely from the projection. No unknown
// material is ever assigned a guessed ID, even for a geometric blocker.
struct Projected {
  DuelStateData prices;
  int me, them, age, dir;
  Node node;
  Side player[2];
  unsigned occupied = 0;
  std::array<unsigned, 25> blocks{}, releases{};
  std::array<int, 25> draft{};  // visible material code (one-based)
  std::array<int, 6> gods{};    // -1 absent, 0 anonymous
  std::array<int, 6> families{};
  std::array<int, 183> active{};
  std::array<std::array<rules::PaymentQuote, 183>, 2> quotes{};
  std::array<Vec, 25> removal{};
  std::array<bool, 6> unknown_decree{};
  int built = 0, hidden = 0, mask_offer = 0;
  int depth = 0;
  std::array<NodeFrame, kMaxPendingNodes> pending{};
  struct Path {
    int pos;
    bool interrupted = false, mine = false, over = false, uncertain = false,
         blocked = false, consumed = false;
    int lost[2]{};
    int reserve[2];
    std::array<MilitaryTokenState, 4> markers;
    explicit Path(const Projected& s)
        : pos(s.prices.tracks.conflict_position),
          reserve{s.prices.senate_reserve[0], s.prices.senate_reserve[1]},
          markers(s.prices.tracks.military_tokens) {}
  };
  int Sign(int p) const { return p == me ? dir : -dir; }
  bool HasToken(int p, int id) const {
    const auto& t = prices.materials[Pro + id - 1];
    return City(t) && t.owner == p;
  }
  bool Decree(int p, int id) const {
    return rules::ControlsDecree(prices, p, id);
  }
  // Small / large token on our home side, then on the other side.
  int Token(int rel) const {
    constexpr int pos[] = {1, 0, 2, 3};
    return dir > 0 ? pos[rel] : 3 - pos[rel];
  }
  void Read(const DuelStateData& x, View& v);
  void History(const DuelStateData& x, View& v);
  void Summarize();
  void Places(View& v);
  void Graph(View& v);
  void Globals(const DuelStateData& x, View& v) const;
  Candidate Action(int id) const;
  void Features(Candidate& c, const g::CanonicalAction& a) const;
  void Advance(Path& path, int p, int n, bool political = false) const;
  void Movement(Vec& f, int p, int n) const;
  void Finish(Vec& f, const g::CanonicalAction& a, int source, int cost,
              int gain, int payment) const;
  Path Senate(Vec& f, K k, int a, int b) const;
  void Acquire(Vec& f, int i, int outgoing = -1, bool swap = false) const;
  int Income(int i) const;
  int Cost(int p, int i, int mask) const;
};

void Projected::Read(const DuelStateData& x, View& v) {
  me=x.current.actor;
  Require((me==0||me==1) && x.terminal.reason==TerminalReason::kNone, "expected live actor");
  them=1-me;
  node=x.current.kind;
  age=x.tracks.age;
  dir=me==x.tracks.game_start_player?1:-1;
  auto& d=prices;
  d.terminal={TerminalReason::kNone,open_spiel::kInvalidPlayer};
  d.current.source=x.current.source;
  d.tracks=x.tracks;
  d.players=x.players;
  d.senate_influence=x.senate_influence;
  d.senate_reserve=x.senate_reserve;
  for (int p=0;p<2;++p)
    player[p].money=d.players[p].coins+d.players[p].astarte_coins;
  depth=x.pending.size();
  Require(depth<=kMaxPendingNodes,"stack depth");
  std::copy(x.pending.begin(),x.pending.end(),pending.begin());
  auto& cat=v.global_cat;
  cat[0]=int(node);
  for(int i=0;i<std::min(4,depth);i++)cat[1+i]=int(pending[i].kind)+1;
  cat[5]=age;
  cat[6]=int(x.pending_opponent_building_type);
  cat[7]=x.pending_turn?1+(x.pending_turn->actor!=me)*2+x.pending_turn->extra_turn:0;
  active.fill(-1);
  gods.fill(-1);
  bool offered12=false;
  // As in ProjectedPlacement::Pack. Writes are indexed or commutative.
  // The two anonymous rows at 12 only set a bit if both are present.
  const auto bit=KnownToPlayer(me);
  for (int j=0; j<g::kMaterialCount; ++j) {
    const auto& m0=x.materials[j];
    const int code=(m0.known_to & bit)?j+1:0;
    const int i=code-1;
    const Z z=m0.zone;
    const int pos=m0.position;
    const int owner=m0.owner;
    const int flags=code?m0.flags:m0.flags & kPublicMaterialFlags;
    bool face = Flag(flags, F::kFaceUp);
    if (z == Z::kDraftPool) {
      Require(pos >= 1000 && pos < 4000 && geom.index[pos] &&
                  (!code || (i >= Bld && i < Pro)),
              "invalid draft placement");
      if (pos / 1000 != age) continue;
      int s = geom.index[pos] - 1;
      Require(!(occupied >> s & 1u), "duplicate draft position");
      occupied |= 1u << s;
      if (!face) {
        ++hidden;
        continue;
      }  // No price, identity, type or semantic edge.
      Require(code, "missing public building");
      draft[s] = code;
    }
    if (z == Z::kPantheon) {
      Require(pos >= 1 && pos <= 6 && gods[pos - 1] == -1 &&
                  d.tracks.game_start_player >= 0 &&
                  (!code || (i >= God && i < Con)),
              "bad temple slot");
      gods[pos - 1] = code;
    }
    if (z == Z::kPlayerArea) {
      Require(owner >= 0, "unowned city card");
      if (!code || (i >= Con && i < Dec)) {
        if (!Flag(flags, F::kTriggered)) {
          Require(owner != me || code, "missing own conspiracy");
          if (Flag(flags, F::kPrepared))
            ++player[owner].ready;
          else
            ++player[owner].hand;
        }
        if (owner == them)
          continue;  // Even an inferred identity cannot order anonymous slots.
      }
    }
    if (z == Z::kBoard && pos >= 11 && pos <= 62 &&
        (pos % 10 == 1 || pos % 10 == 2) && !code) {
      // The public setup puts exactly one face-down offering at 12
      // until Age II. Only an additional anonymous row there can be
      // a moved decree. Count indistinguishable rows, never assign IDs.
      if (pos == 12 && age < 2 && !offered12)
        offered12 = true;
      else
        unknown_decree[pos / 10 - 1] = true;
    }
    if (!code) continue;
    if (i >= Dec && i < Myth && z == Z::kBoard) {
      Require(pos >= 11 && pos <= 62 && (pos % 10 == 1 || pos % 10 == 2),
              "bad decree position");
      if (!face) {
        unknown_decree[pos / 10 - 1] = true;
        continue;
      }
      auto& dest = v.decree_ids[24 + pos / 10][pos % 10 - 1];
      Require(dest == 0, "duplicate decree");
      dest = i - Dec + 1;
    }
    auto& m = d.materials[i];
    m.zone = z;
    m.position = pos;
    m.owner = owner;
    m.flags = flags;
    m.known_to = face ? kKnownToBoth : KnownToPlayer(me);
  }
}

// Only the eight event fields read by History, computed on demand.
struct Event {
  const VisibleEvent& e;
  int operator[](int field) const {
    switch(field){
    case 1:return int(e.kind)+1;
    case 2:return e.actor+4;
    case 3:case 5:{
      if(e.action==open_spiel::kInvalidAction)return 0;
      if(const auto* a=g::DecodeAction(e.action)){
        if(field==3)return int(a->kind)+1;
        return a->argument_count?a->arguments[0]:0;
      }
      if(field==3)return int(g::kActionFamilyCount)+1;
      return int(DecodePaymentAction(e.action).value());
    }
    case 9:return e.material==kNoMaterialIndex?0:e.material+1;
    case 10:case 11:case 12:
      if(e.kind!=VisibleEventKind::kMaterialDiscovered &&
        (e.kind!=VisibleEventKind::kPrivateActionOccurred||e.zone==Zone::kBox))return 0;
      if(field==10)return int(e.zone)+1;
      return field==11?int(e.position):int(e.owner)+2;
    default:throw std::logic_error("unused event column");
    }
  }
};
void Projected::History(const DuelStateData& x, View& v) {
  auto* h = v.global_cont.data() + 126;
  // Reproduce viewer.history in insertion order, with set semantics.
  unsigned seen = 0, passed = 0;
  std::bitset<91> box, treason;
  std::array<int, 10> queue{};
  int read = 0, write = 0, length = 0;
  const auto& tape=x.visible_history[me];
  for (; length < int(tape.size()); ++length) {
    const Event e{tape[length]};
    if (e[1] == 3) {
      if (e[2] == 3 && e[10] == 3 && e[9] >= 108 && e[9] <= 122 &&
          Has(Int(e[11], -32768, 32767) / 100, {26, 29, 30}))
        seen |= 1u << (Int(e[9], 108, 122) - 108);
      if (e[2] == 3 && e[10] == 1 && e[9] >= 17 && e[9] <= 107)
        box.set(Int(e[9], 17, 107) - 17);
      if (e[10] == 7 && e[9] >= 171 && e[9] <= 180 && e[12] == them + 2) {
        Require(write < 10, "too many mythology tokens");
        queue[write++] = 1 + (Int(e[9], 171, 180) - 171) / 2;
      }
    } else if (e[1] == 1 && e[2] == me + 4) {
      if ((e[3] == 8 || e[3] == 37) && seen) {
        passed |= seen & ~(1u << (Int(e[5], 1, 15) - 1));
        seen = 0;
      }
      if (e[3] == 33 && box.any()) {
        box.reset(Int(e[5], 1, 91) - 1);
        treason |= box;
        box.reset();
      }
    } else if (e[2] == them + 4) {
      if (e[1] == 2 && e[10] == 10 && read < write)
        families[Int(e[11], 1, 6) - 1] = queue[read++];
      if (e[1] == 1 && e[3] == 25) {
        int top = Int(e[5], 0, 1);
        h[18 - top]++;
        h[19] = top ? 1 : -1;
      }
    }
  }
  while (passed) {
    int id = 1 + Pop(passed);
    ++h[id == 4 ? 0 : Has(id, {8, 14}) ? 1 : Has(id, {11, 12}) ? 2 : 3];
  }
  if (treason.any())
    for (int i = 0; i < 91; ++i)
      if (treason[i]) {
        h[4] += g::kBuildings[i].type == B::kGreen;
        h[5] += g::kBuildings[i].type == B::kSenator;
      }
  for (int i = 0; i < 6; ++i) {
    h[11 + i] = families[i];
    if (families[i]) ++h[5 + families[i]];
  }
  // Private preparation and private locking both use a foundation marker.
  // A prepared building is visible and its position is public; only count
  // when this tape event can be distinguished from locking a token.
  float* t = h + 20;
  for (int n = std::max(0, length - 8); n < length; ++n) {
    const Event e{tape[n]};
    if (e[2] != them + 4) continue;
    if (e[1] == 2 && e[10] == 9) {
      bool lock = false;
      for (int j = n - 1; j >= 0; --j) {
        const Event prev{tape[j]};
        if (prev[1] != 1) continue;
        lock = prev[2] == them + 4 && prev[3] == 27 && prev[5] == 5;
        break;
      }
      t[5] += lock ? 0 : .25f;
    }
    if (e[1] != 1) continue;
    int k = Int(e[3], 1, 42) - 1;
    bool acquire = k == int(K::kConstructBuilding) ||
                   k == int(K::kChooseDiscardedBuilding) ||
                   k == int(K::kConstructBuildingFromBox) ||
                   k == int(K::kSwapBuilding) || k == int(K::kTakeBuilding);
    if (acquire) {
      auto& b = g::kBuildings[Int(e[5], 1, 91) - 1];
      t[0] += .25f;
      t[3] += .25f * (b.type == B::kSenator);
      t[8] += .25f * (b.type == B::kGreen);
      t[9] += .25f * (b.type == B::kRed);
    }
    t[1] += .25f * (k == int(K::kDiscardBuilding) ||
                    k == int(K::kDiscardAvailableCard) ||
                    k == int(K::kDiscardAgeCard));
    t[2] += .25f * (k == int(K::kConstructWonder));
    t[4] +=
        .25f * (k == int(K::kPlaceInfluence) || k == int(K::kMoveInfluence));
    t[5] += .25f * (k == int(K::kPrepareConspiracy));
    t[6] += .25f * (k == int(K::kTriggerConspiracy));
    t[7] += .25f * (k == int(K::kActivateDivinity) ||
                    k == int(K::kChooseDivinityFromTopCards) ||
                    k == int(K::kChooseDivinityFromDeck));
  }
}

void Projected::Summarize() {
  auto& d = prices;
  for (int j = 0; j < 6; ++j) {
    auto p = rules::ChamberController(d, j + 1);
    if (p) {
      ++player[*p].halls;
      player[*p].senate += kChamberPoints[j];
    }
    for (int q : {0, 1})
      player[q].deficit += std::max(
          0, 1 + d.senate_influence[1 - q][j] - d.senate_influence[q][j]);
  }
  for (int i = 0; i < 183; ++i) {
    auto& m = d.materials[i];
    if (!City(m)) continue;
    int p = m.owner;
    auto& s = player[p];
    if (i < Bld) {
      if (Built(m)) {
        ++s.wonders;
        ++built;
        s.Choice(Item(i).resource_choice_mask);
      } else {
        ++s.unbuilt;
        s.extra += g::kWonders[i].extra_turn;
      }
    } else if (i < Pro && Built(m)) {
      auto& b = Card(i);
      ++s.colors[int(b.type)];
      s.Choice(b.item.resource_choice_mask);
      for (int r = 1; r <= 5; ++r)
        if (b.fixed_price_resources.values[r]) s.fixed |= 1u << r;
    } else if (i >= Pro && i < God)
      ++s.progress;
    else if (i >= Off) {
      s.offerings[s.offers++] = i;
      if (p == me) mask_offer |= 1 << (i - Off);
    }
    if ((i >= Bld && i < Pro && Built(m)) || (i >= Pro && i < Con)) {
      int sym = Item(i).scientific_symbol;
      if (sym) {
        ++s.symbols[sym];
        if (i < Pro && Flag(m.flags, F::kSnakeMarked) &&
            City(d.materials[God + 2]) && d.materials[God + 2].owner == 1 - p)
          ++player[1 - p].symbols[sym];
      }
    }
  }
  for (int p : {0, 1}) {
    auto& s = player[p];
    s.discard = 2 + s.colors[int(B::kYellow)] + 2 * Decree(p, 13);
    for (int n : s.symbols) {
      s.count += n > 0;
      s.pairs += n >= 2;
    }
    Require(s.count == rules::DistinctScientificSymbols(d, p),
            "symbol mismatch");
    auto score = rules::ScoreCategories(d, p);
    s.points = std::accumulate(score.begin(), score.end(), 0);
    s.blue = rules::BlueVictoryPoints(d, p);
    s.resources = rules::ProducedResources(d, p);
    for (int j = 0; j < 5; ++j)
      if (s.resources[j]) s.types |= 2u << j;
    for (int r = 0; r < 5; ++r)
      if (!(player[1 - p].fixed & (2u << r)))
        player[1 - p].surcharge += s.resources[r];
    const rules::PaymentTable price(d, p);
    for (unsigned bits = occupied; bits;) {
      int slot = Pop(bits), i = draft[slot] - 1;
      blocks[slot] = geom.cells[age][slot].blockers & occupied;
      if (i < 0) continue;
      auto q = quotes[p][i] = price.Quote(i);
      if (!blocks[slot]) {
        s.free += q.chain_free;
        s.affordable += q.coin_cost <= s.money;
      }
      int symbol = Card(i).item.scientific_symbol;
      s.missing += symbol && !s.symbols[symbol];
    }
    for (int i = 0; i < Bld; ++i) {
      const auto& m = d.materials[i];
      if ((City(m) && !Built(m)) || (m.zone == Z::kSelection && Face(m)))
        quotes[p][i] = price.Quote(i);
    }
    for (int code : gods)
      if (code > 0) {
        int i = code - 1;
        // Only known gods reach this branch. Hidden identities have code zero.
        auto cost = rules::PantheonActivationCost(
            d, p, i, {s.offerings.data(), std::size_t(s.offers)});
        quotes[p][i] = {cost, false};
        s.active += Face(d.materials[i]) && age >= 2 && cost <= s.money;
      }
  }
}

void Projected::Globals(const DuelStateData& x, View& v) const {
  const auto& d = prices;
  const auto &a = player[me], &b = player[them];
  auto& g = v.global_cont;
  const int remaining = std::popcount(occupied);
  g[0] = d.tracks.game_start_player == me;
  g[1] = d.tracks.age_start_player == me;
  g[2] = remaining / 25.f;
  g[3] = remaining % 2;
  g[4] = hidden / 25.f;
  g[5] = depth / 8.f;
  g[6] = x.may_trigger_prepared_conspiracy;
  g[7] = x.pending_turn && x.pending_turn->extra_turn;
  g[8] = a.extra + a.active + a.ready;
  g[9] = b.extra + b.active + b.ready;
  g[10] = built / 7.f;
  g[11] = std::max(0, 7 - built) / 7.f;
  for (int p : {me, them}) {
    auto& s = player[p];
    auto* e = g.data() + (p == me ? 12 : 38);
    e[0] = std::log1p(float(d.players[p].coins)) / 4;
    e[1] = std::log1p(float(d.players[p].astarte_coins)) / 3;
    e[2] = std::log1p(float(s.money)) / 4;
    for (int i = 0; i < 5; ++i) e[3 + i] = s.resources[i] / 4.f;
    e[8] = s.raw / 3.f;
    e[9] = s.goods / 3.f;
    e[10] = s.surcharge / 10.f;
    e[11] = s.discard / 10.f;
    for (int i = 1; i <= 8; ++i) e[11 + i] = s.colors[i] / 8.f;
    e[20] = (s.colors[int(B::kBlue)] + 2 * Decree(p, 12)) / 10.f;
    e[21] = s.unbuilt / 4.f;
    e[22] = s.affordable / 10.f;
    e[23] = s.free / 6.f;
    e[24] = s.active / 6.f;
    e[25] = s.offers / 3.f;
    for (int i = 1; i <= 7; ++i)
      g[(p == me ? 77 : 84) + i] = s.symbols[i] / 2.f;
  }
  g[64] = a.halls / 6.f;
  g[65] = b.halls / 6.f;
  g[66] = (6 - a.halls - b.halls) / 6.f;
  g[67] = a.deficit / 12.f;
  g[68] = b.deficit / 12.f;
  g[69] = d.senate_reserve[me] / 12.f;
  g[70] = d.senate_reserve[them] / 12.f;
  g[71] = a.halls >= 4;
  g[72] = a.halls >= 5;
  g[73] = b.halls >= 4;
  g[74] = b.halls >= 5;
  g[75] = a.ready / 4.f;
  g[76] = b.hand / 4.f;
  g[77] = b.ready / 4.f;
  g[92] = a.count / 6.f;
  g[93] = b.count / 6.f;
  g[94] = a.pairs / 4.f;
  g[95] = b.pairs / 4.f;
  g[96] = a.count >= 4;
  g[97] = a.count >= 5;
  g[98] = b.count >= 4;
  g[99] = b.count >= 5;
  g[100] = a.missing / 4.f;
  g[101] = b.missing / 4.f;
  int advance = dir * d.tracks.conflict_position;
  g[102] = advance / 9.f;
  g[103] = (9 - advance) / 9.f;
  for (int r = 0; r < 4; ++r) {
    auto state = d.tracks.military_tokens[Token(r)];
    g[104 + r] = state == MilitaryTokenState::kAvailable;
    g[108 + r] = state == MilitaryTokenState::kApplied;
  }
  g[112] = x.tracks.minerva_position.has_value();
  g[113] = dir * d.tracks.minerva_position.value_or(0) / 9.f;
  g[114] = a.points / 80.f;
  g[115] = b.points / 80.f;
  g[116] = (a.points - b.points) / 40.f;
  g[117] = a.blue / 40.f;
  g[118] = b.blue / 40.f;
  g[119] = (a.blue - b.blue) / 20.f;
  g[120] = a.progress / 6.f;
  g[121] = b.progress / 6.f;
  g[122] = a.senate / 15.f;
  g[123] = b.senate / 15.f;
  g[124] = std::max(0, a.ready + a.hand - 8);
  g[125] = std::max(0, b.ready + b.hand - 4);
}

void Projected::Places(View& v) {
  const auto& d = prices;
  auto init = [&](int s, SlotType type, int owner, bool face, bool use,
                  int i = -1) -> Row& {
    Require(s >= 0 && s < 64 && !v.entity_valid[s], "slot collision");
    v.entity_valid[s] = true;
    auto& f = v.entity_feats[s];
    f[0] = static_cast<float>(type) / 7.f;
    f[1] = face;
    f[2] = owner == me;
    f[3] = owner == them;
    f[4] = owner < 0;
    f[7] = use;
    if (i >= 0) {
      Require(i < 183 && d.materials[i].known_to && active[i] < 0,
              "ambiguous material");
      active[i] = s;
      v.material_ids[s] = i + 1;
      const auto& row = StaticMaterials()[i + 1];
      std::copy(row.begin(), row.end(), f.begin() + 24);
      const auto& m = d.materials[i];
      f[5] = Built(m) || Flag(m.flags, F::kPrepared);
      f[6] = Flag(m.flags, F::kLocked);
    }
    return f;
  };
  auto economic = [&](Row& f, int i) {
    for (int p : {me, them}) {
      auto q = quotes[p][i];
      auto* e = f.data() + (p == me ? 16 : 20);
      e[0] = q.coin_cost / 15.f;
      e[1] = q.coin_cost <= player[p].money;
      e[2] = q.chain_free;
      e[3] = (player[p].money - q.coin_cost) / 15.f;
    }
  };
  for (unsigned bits = occupied; bits;) {
    int s = Pop(bits), i = draft[s] - 1;
    auto& f = init(s, Pyramid, -1, i >= 0, !blocks[s], i);
    auto& cell = geom.cells[age][s];
    f[6] = blocks[s] != 0;
    f[8] = cell.r / 7.f;
    f[9] = cell.c / 14.f;
    f[11] = std::popcount(blocks[s]) / 2.f;
    // Minimum removals before s becomes available, counting shared descendants
    // once.
    unsigned needed = blocks[s];
    for (unsigned b = needed; b;) {
      int u = Pop(b);
      unsigned extra = blocks[u] & ~needed;
      b |= extra;
      needed |= extra;
    }
    f[12] = std::popcount(needed) / 7.f;
    if (i >= 0) economic(f, i);
  }
  for (int j = 0; j < 6; ++j) {
    int a = d.senate_influence[me][j], b = d.senate_influence[them][j];
    auto& f = init(25 + j, Hall, a > b ? me : (a < b ? them : -1), true, true);
    f[8] = a / 6.f;
    f[9] = b / 6.f;
    f[10] = (a - b) / 6.f;
    f[11] = a > b;
    f[12] = b > a;
    f[13] = a == b;
    f[14] = std::max(0, b - a + 1) / 6.f;
    f[15] = std::max(0, a - b + 1) / 6.f;
    // Chambers have no price. Public geometry must survive a pointer gather
    // even when cubes, relation rows and both visible decree IDs coincide.
    f[16 + j] = 1.f;
    f[22] = kChamberPoints[j] / 3.f;
    for (int code : v.decree_ids[25 + j])
      if (code) {
        const auto& feat = StaticMaterials()[Dec + code];
        for (int n = 0; n < 24; ++n) f[n + 24] = std::max(f[n + 24], feat[n]);
      }
    int code = gods[j];
    if (code < 0 && node != Node::kChooseAndPlaceDivinity) continue;
    int i = code - 1;
    bool face = i >= 0 && Face(d.materials[i]);
    auto& t =
        init(31 + j, TempleSlot, -1, face, code < 0 || (face && age >= 2), i);
    t[8] = (j + 1) / 6.f;
    t[9] = (dir > 0 ? 8 - j : j + 3) / 8.f;
    t[10] = (dir > 0 ? j + 3 : 8 - j) / 8.f;
    if (code < 0) continue;
    // 0 = no visible history, 1..5 = known family. Empty and unknown slots
    // have no quote or identity, including the gate and offering flags.
    t[11] = families[j] / 5.f;
    if (i >= 0) {
      t[12] = face && player[me].offers > 0 &&
              Cost(me, i, 0) > quotes[me][i].coin_cost;
      t[13] = i == Con - 1;
      economic(t, i);
    }
  }
  int choices = 0;
  for (int i = 0; i < Bld; ++i)
    if (d.materials[i].zone == Z::kSelection && Face(d.materials[i])) {
      Require(!age && choices < 4, "selection overflow");
      auto& f = init(37 + choices++, Wonder, -1, true, true, i);
      economic(f, i);
    }
  int total = 0;
  for (int p : {me, them}) {
    int ordinal = 0;
    for (int i = 0; i < Bld; ++i) {
      const auto& m = d.materials[i];
      if (!City(m) || m.owner != p) continue;
      Require(total + choices < 8, "wonder overflow");
      int s = 0;
      if (!age) {
        s = total < 4 ? 41 + total : 37 + choices + (total - 4);
      } else if (ordinal < 4) {
        s = (p == me ? 37 : 41) + ordinal;
      } else {
        s = (p == me ? 41 : 37) + player[1 - p].wonders +
            player[1 - p].unbuilt + (ordinal - 4);
      }
      ++total;
      ++ordinal;
      auto& f = init(s, Wonder, p, true, age && !Built(m), i);
      if (!Built(m)) economic(f, i);
    }
  }
  int on_board = 0;
  for (int i = Pro; i < God; ++i) {
    const auto& m = d.materials[i];
    if (m.zone == Z::kBoard && Face(m)) {
      Require(on_board < 5, "progress overflow");
      init(45 + on_board++, Progress, -1, true, !Flag(m.flags, F::kLocked), i);
    }
  }
  int own = 0;
  for (int i = Con; i < Dec && own < 8; ++i) {
    const auto& m = d.materials[i];
    if (City(m) && m.owner == me && !Flag(m.flags, F::kTriggered))
      init(50 + own++, Scheme, me, Face(m), true, i);
  }
  int rival = std::min(4, player[them].ready + player[them].hand);
  for (int j = 0; j < rival; ++j) {
    auto& f = init(58 + j, Anonymous, them, false, true);
    f[5] = j < player[them].ready;
  }
  init(62, Hub, me, true, true);
  init(63, Hub, them, true, true);
}

void Projected::Graph(View& v) {
  auto& e = v.edge_type;
  auto both = [&](int a, int b, int label) { e[a][b] = e[b][a] = label; };
  for (unsigned bits = occupied; bits;) {
    int s = Pop(bits);
    int i = draft[s] - 1;
    if (i >= 0 && Card(i).type == B::kSenator)
      for (int j = 25; j <= 30; ++j) both(s, j, 7);
    if (s + 1 < geom.lengths[age] && (occupied & (1u << (s + 1))) &&
        geom.cells[age][s].r == geom.cells[age][s + 1].r)
      both(s, s + 1, 5);
    if (std::has_single_bit(blocks[s])) {
      int src = std::countr_zero(blocks[s]);
      releases[src] |= 1u << s;
    }
    for (unsigned b = blocks[s]; b;) {
      int u = Pop(b);
      bool sole = std::has_single_bit(blocks[s]);
      e[u][s] = sole ? 3 : 1;
      e[s][u] = sole ? 4 : 2;
      v.entity_feats[u][10] += .5f;
    }
  }
  for (unsigned bits = occupied; bits;) {
    int s = Pop(bits), i = draft[s] - 1;
    if (i >= 0 && Card(i).linked_building != 0)
      v.entity_feats[s][14] =
          quotes[me][i].chain_free || quotes[them][i].chain_free;
    if (i >= 0 && Card(i).linked_building > 0) {
      int parent = active[Bld + Card(i).linked_building - 1];
      if (parent >= 0 && parent < 25) {
        v.entity_feats[s][14] = 1;
        v.entity_feats[parent][15] = 1;
        if (e[parent][s] == 0 || e[parent][s] == 5) e[parent][s] = 6;
      }
    }
    auto& t = removal[s];
    for (unsigned b = releases[s]; b;) {
      int target = Pop(b), k = draft[target] - 1;
      t[5] += .5f;
      if (k < 0) {
        t[6] += .5f;
        continue;
      }
      const auto& card = Card(k);
      auto& opp = player[them];
      if (card.item.scientific_symbol &&
          !opp.symbols[card.item.scientific_symbol])
        t[7] += .5f;
      if (card.type == B::kSenator && quotes[them][k].coin_cost <= opp.money)
        t[8] += .5f;
      if (card.type == B::kRed) {
        Vec move{};
        Movement(move, them, card.item.military + HasToken(them, 8));
        if (card.item.military >= 2 ||
            dir * prices.tracks.conflict_position + std::lround(move[13] * 3) <=
                -9)
          t[9] += .5f;
      }
      if (card.type == B::kBlue && card.item.victory_points >= 5) t[10] += .5f;
    }
    // On a dark source keep only geometric properties.
    if (i >= 0) {
      v.entity_feats[s][13] = t[5];
      int sym = Card(i).item.scientific_symbol;
      t[22] = sym && !player[them].symbols[sym];
      t[23] = quotes[them][i].chain_free;
    }
  }
  for (int j = 25; j < 62; ++j)
    if (v.entity_valid[j]) {
      const auto& f = v.entity_feats[j];
      int code = v.material_ids[j];
      if (f[2]) both(j, 62, 10);
      if (f[3]) both(j, 63, 11);
      if (j >= 50 && j <= 57 && Political(code - Con))
        for (int s = 25; s <= 30; ++s) both(j, s, 8);
      if (j >= 31 && j <= 36 && code) {
        both(j, 62, 9);
        both(j, 63, 9);
        for (int w = 37; w <= 44; ++w)
          if (v.entity_valid[w]) {
            const auto& target = v.entity_feats[w];
            int god = code - God;
            if ((god == 10 && target[5]) ||
                (god == 11 && target[2] && !target[5]) ||
                (god == 12 && target[3] && !target[5]))
              both(j, w, 9);
          }
      }
    }
}

Candidate Projected::Action(int id) const {
  Candidate c{};
  c.legal_id = id;
  if (id >= g::kNumDistinctActions) {
    c.kind = 41;
    c.param_code = 40 + id - g::kNumDistinctActions;
    c.action_feats[1] = player[me].money / 15.f;
    if (node == Node::kChoosePaymentPlan) {
      int i = prices.current.source - 1;
      Require(i >= Bld && i < Pro && active[i] >= 0, "invalid payment source");
      g::CanonicalAction build{K::kConstructBuilding, {{I(i - Bld + 1)}}, 1};
      Features(c, build);
    }
    return c;
  }
  const auto& action = g::kActionRegistry[id];
  auto k = action.kind;
  c.kind = int(k);
  int a = action.arguments[0], b = action.arguments[1];
  auto reference = [&](int side, int i, Context fallback, bool force = false) {
    Require(i >= 0 && i < 183 && prices.materials[i].known_to,
            "material is not in this viewer's projection");
    bool external = force || active[i] == -1;
    (side ? c.arg2_ref : c.arg1_ref) = external ? 64 + i : active[i];
    (side ? c.arg2_ctx : c.arg1_ctx) = external ? fallback : Null;
  };
  auto generic = [&](int i) {
    const auto& m = prices.materials[i];
    switch (m.zone) {
      case Z::kBox:
        return Box;
      case Z::kDiscard:
        return Discard;
      case Z::kPlayerArea:
        return m.owner == me ? OwnCity : RivalCity;
      case Z::kDeck:
        return Deck;
      case Z::kDraftPool:
        return Draft;
      case Z::kBoard:
        return Board;
      case Z::kPantheon:
        return Temple;
      default:
        return Select;
    }
  };
  auto scheme = [&](int side, int id) {
    int i = Con + id - 1;
    const auto& m = prices.materials[i];
    reference(side, i,
              City(m) ? (Flag(m.flags, F::kPrepared) ? OwnPrepared : OwnHand)
                      : Select);
  };
  int first = Bld + a - 1;
  switch (k) {
    case K::kConstructWonder: {
      bool revival = node == Node::kConstructWonderWithDiscardedBuilding;
      reference(0, first, revival ? Discard : generic(first), revival);
      reference(1, b - 1, OwnWonder);
      break;
    }
    case K::kPrepareConspiracy:
      reference(0, first, generic(first));
      scheme(1, b);
      break;
    case K::kSwapBuilding:
      reference(0, first, RivalCity, true);
      reference(1, Bld + b - 1, OwnCity, true);
      break;
    case K::kChooseAndPlaceDivinity:
      reference(0, God + a - 1, Select, true);
      c.arg2_ref = 30 + b;
      break;
    case K::kChooseDivinityFromDeck:
      reference(0, God + a - 1, Select, true);
      if (action.argument_count > 1) reference(1, God + b - 1, Select, true);
      break;
    case K::kMoveDecree:
    case K::kMoveInfluence:
      c.arg1_ref = 24 + a;
      c.arg2_ref = 24 + b;
      break;
    case K::kConstructBuilding:
    case K::kDiscardBuilding:
    case K::kDiscardAvailableCard:
      reference(0, first, generic(first));
      break;
    case K::kChooseOpponentBuilding:
    case K::kPlaceSnakeToken:
    case K::kTakeBuilding:
      reference(0, first, RivalCity, true);
      break;
    case K::kChooseDiscardedBuilding:
      reference(0, first, Discard, true);
      break;
    case K::kConstructBuildingFromBox:
      reference(0, first, Box, true);
      break;
    case K::kActivateDivinity:
      reference(0, God + a - 1, generic(God + a - 1));
      for (int n = 1; n < action.argument_count; ++n)
        c.param_code |= 1 << (action.arguments[n] - 1);
      Require((c.param_code & mask_offer) == c.param_code, "unowned offering");
      break;
    case K::kSelectWonder:
    case K::kDeconstructWonder:
    case K::kDestroyConstructedWonder:
    case K::kTakeUnconstructedWonder:
      reference(
          0, a - 1,
          City(prices.materials[a - 1])
              ? (prices.materials[a - 1].owner == me ? OwnWonder : RivalWonder)
              : generic(a - 1));
      break;
    case K::kChooseProgressToken:
    case K::kLockProgressToken:
      reference(0, Pro + a - 1, generic(Pro + a - 1));
      break;
    case K::kChooseProgressTokenFromBox:
    case K::kChooseEnkiProgressToken:
      reference(0, Pro + a - 1, Select, true);
      break;
    case K::kChooseConspiracy:
    case K::kTriggerConspiracy:
      scheme(0, a);
      break;
    case K::kChooseDivinityFromTopCards:
      reference(0, God + a - 1, Select, true);
      break;
    case K::kPlaceInfluence:
    case K::kRemoveInfluence:
      c.arg1_ref = 24 + a;
      break;
    case K::kDiscardAgeCard:
      c.arg1_ref = a;
      break;
    case K::kPlaceMinervaToken:
      c.param_code = 17 + dir * a;
      break;
    case K::kDiscardMilitaryToken:
    case K::kApplyMilitaryToken:
      for (int j = 0; j < 4; ++j)
        if (Token(j) == a - 1) c.param_code = 27 + j;
      break;
    case K::kChooseDivinityDeck:
      c.param_code = 30 + a;
      break;
    case K::kSelectStartPlayer:
      c.param_code = 36 + (a == me);
      break;
    case K::kChooseConspireRemnantPosition:
      c.param_code = 38 + a;
      break;
    case K::kConspire:
    case K::kChooseConspiratorPlaceInfluence:
    case K::kSkipMoveInfluence:
    case K::kSkipTriggerUnpreparedConspiracy:
    case K::kSkipDiscardAvailableCard:
      break;
  }
  Features(c, action);
  return c;
}

void Projected::Advance(Path& path, int p, int n, bool political) const {
  int step = Sign(p);
  for (; n > 0; --n) {
    if (!path.consumed && prices.tracks.minerva_position == path.pos + step) {
      path.blocked = path.consumed = true;
      return;
    }
    int pos = path.pos += step;
    if (HasToken(p, 14)) ++path.lost[1 - p];
    if (std::abs(pos) == 9) {
      path.over = true;
      path.mine = p == me;
      return;
    }
    int idx = pos <= -6 ? 0 : pos <= -3 ? 1 : pos >= 6 ? 3 : pos >= 3 ? 2 : -1;
    if (idx < 0 || path.markers[idx] != MilitaryTokenState::kAvailable)
      continue;
    path.markers[idx] = MilitaryTokenState::kApplied;
    path.interrupted = (idx == 1 || idx == 2)
                           ? path.reserve[p] > 0
                           : (path.reserve[p] < 12 || path.reserve[1 - p] < 12);
    if (path.interrupted) return;
    if (political) {
      path.over = path.mine = true;
      return;
    }
  }
}

void Projected::Movement(Vec& f, int p, int n) const {
  if (n <= 0) return;
  Path path(*this);
  Advance(path, p, n);
  f[13] = dir * (path.pos - prices.tracks.conflict_position) / 3.f;
  if (path.over) f[17] = path.mine;
}

Projected::Path Projected::Senate(Vec& f, K k, int a, int b) const {
  Path path(*this);
  int old9 = 0, new9 = 0;
  auto& nine = prices.materials[Dec + 8];
  int hall = nine.zone == Z::kBoard ? nine.position / 10 : 0;
  int moved =
      (k == K::kMoveDecree && hall == a && nine.position % 10 == 1) ? b : hall;
  bool uncertain = false;
  for (int j = 1; j <= 6; ++j) {
    int x = prices.senate_influence[me][j - 1] -
            prices.senate_influence[them][j - 1];
    int y = x;
    if (k == K::kMoveInfluence)
      y += (j == b) - (j == a);
    else if (k == K::kPlaceInfluence || k == K::kRemoveInfluence)
      y += j == a;
    f[11] += ((y > 0) - (x > 0)) * .5f;
    f[12] += ((y < 0) - (x < 0)) * .5f;
    if (j == hall) old9 = (x > 0) - (x < 0);
    if (j == moved) new9 = (y > 0) - (y < 0);
    if (!hall && unknown_decree[j - 1] &&
        ((x == 0 && y != 0) || (k == K::kMoveDecree && j == a &&
                                rules::ChamberController(prices, b))))
      uncertain = true;
  }
  if (uncertain) {
    path.uncertain = true;
    return path;
  }
  if (k == K::kPlaceInfluence) --path.reserve[me];
  if (k == K::kRemoveInfluence) ++path.reserve[them];
  int delta = new9 - old9;
  bool political = player[me].halls + 2 * f[11] == 6;
  if (delta) Advance(path, delta > 0 ? me : them, std::abs(delta), political);
  path.blocked = false;
  if (!path.interrupted && !path.over && political)
    path.mine = path.over = true;
  // Only process forced steps on the visible stack, stopping at the next
  // decision. A new marker prompt interrupts before later shields resolve.
  for (int j = depth - 1; j >= 0 && !path.interrupted && !path.over; --j) {
    auto [kind, actor, source] = pending[j];
    if (kind == Node::kResolveMilitaryStep) {
      Require(actor == me || actor == them, "unknown military actor");
      if (!path.blocked) Advance(path, actor, 1);
    } else if (kind == Node::kEndMilitaryBatch)
      path.blocked = false;
    else if (kind == Node::kCheckImmediateTerminal)
      continue;
    else if (kind == Node::kMoveInfluence && actor >= 0 && actor <= 1 &&
             path.reserve[actor] == 12)
      continue;
    else if (k == K::kSkipMoveInfluence && kind == node && actor == me &&
             source == prices.current.source)
      continue;
    else if (kind == Node::kPlayerTurn && !occupied)
      continue;
    else
      path.interrupted = true;
  }
  f[13] = dir * (path.pos - prices.tracks.conflict_position) / 3.f;
  f[17] = path.mine;
  return path;
}

int Projected::Cost(int p, int i, int mask) const {
  std::array<MaterialIndex, 3> used{};
  int n = 0;
  for (int j = 0; j < 3; ++j)
    if (mask & (1 << j)) used[n++] = Off + j;
  return rules::PantheonActivationCost(prices, p, i,
                                       {used.data(), std::size_t(n)});
}

int Projected::Income(int i) const {
  const auto& b = Card(i);
  int coins = b.item.coins + b.coins_per_wonder * player[me].wonders;
  int type = int(b.coins_per_building_type);
  if (type)
    coins += b.coins_per_building_amount *
             (player[me].colors[type] + (type == int(b.type)));
  if (b.guild_reward_building_types_mask) {
    int own = 0, rival = 0;
    for (int t = 1; t <= 8; ++t)
      if ((1u << t) & b.guild_reward_building_types_mask) {
        own += player[me].colors[t] + (int(b.type) == t);
        rival += player[them].colors[t];
      }
    coins += std::max(own, rival);
  }
  int decree = 0;
  switch (b.type) {
    case B::kBlue:
      decree = 1;
      break;
    case B::kGreen:
      decree = 2;
      break;
    case B::kYellow:
      decree = 3;
      break;
    case B::kRed:
      decree = 4;
      break;
    default:
      break;
  }
  return coins + (decree && Decree(me, decree) ? age : 0);
}

void Projected::Acquire(Vec& f, int i, int outgoing, bool swap) const {
  const auto& s = player[me];
  const int sign = Item(i).scientific_symbol;
  if (sign) {
    int count = s.symbols[sign];
    if (swap) {
      // The exchange clears both snake marks. In particular an incoming
      // snake-marked building can already contribute the very same symbol.
      auto ours = s.symbols, other = player[them].symbols;
      auto snake = [&](int b, int p) {
        const auto& nisaba = prices.materials[God + 2];
        return City(nisaba) && nisaba.owner == p &&
               Flag(prices.materials[b].flags, F::kSnakeMarked);
      };
      int out = Item(outgoing).scientific_symbol;
      if (snake(i, me)) --ours[sign];
      if (snake(outgoing, them)) --other[out];
      if (out) {
        --ours[out];
        ++other[out];
      }
      --other[sign];
      ++ours[sign];
      f[14] = !count;
      f[15] = count < 2 && ours[sign] >= 2;
      auto distinct = [](const auto& a) {
        return std::count_if(a.begin() + 1, a.end(),
                             [](int n) { return n > 0; });
      };
      f[17] = distinct(ours) >= 6 && distinct(other) < 6;
    } else {
      f[14] = !count;
      f[15] = count == 1;
      f[17] = !count && s.count >= 5;
    }
  }
  if (i < Bld || i >= Pro) return;
  const auto& b = Card(i);
  f[19] = (b.item.resource_choice_mask & ~s.types) != 0;
  for (int j = 1; j <= 5; ++j)
    if (b.resources.values[j] > 0) {
      int removed = outgoing < 0 ? 0 : Card(outgoing).resources.values[j];
      if (!(s.types & (1u << j)) && b.resources.values[j] > removed) f[19] = 1;
      if (!(player[them].fixed & (1u << j)) && b.resources.values[j] > removed)
        f[20] = 1;
    }
}

// A final score is knowable only if the last Age III card is gone and
// nothing can prompt, draw or reveal a relevant hidden item. Use the same
// public scoring functions and the actual tie break as ApplyCivilianTerminal.
void Projected::Finish(Vec& f, const g::CanonicalAction& a, int source,
                       int cost, int gain, int payment) const {
  auto d = prices;
  auto& mine = d.players[me];
  auto& rival = d.players[them];
  if (cost > player[me].money) return;
  int treasury = std::min<int>(cost, mine.coins);
  mine.astarte_coins -= cost - treasury;
  mine.coins += gain - treasury;
  int arg = a.arguments[0], b = Bld + arg - 1;
  int trade = 0, bonus = 0;
  Path path(*this);
  auto payment_effect = [&](int target) {
    if (!HasToken(them, 3)) return true;
    auto options = rules::MinimumPaymentPlans(prices, me, target);
    for (const auto& plan : options) {
      if (payment >= 0 && int(plan.ignored_cost) != payment) continue;
      trade = plan.trade_cost;
      return true;
    }
    return false;
  };
  auto acquire = [&](int i, bool built) {
    auto& m = d.materials[i];
    m.zone = Z::kPlayerArea;
    m.owner = me;
    m.flags = int(F::kFaceUp) | (built ? int(F::kConstructed) : 0);
  };
  switch (a.kind) {
    case K::kDiscardBuilding:
    case K::kPrepareConspiracy:
    case K::kDiscardAgeCard:
    case K::kDiscardAvailableCard:
      // On the last slot of Age III there is no attached token or
      // covered card left to reveal. Zeus does not grant discard income.
      if (depth || source < 0) return;
      break;
    case K::kConspire:
      // Progress 12 takes both cards without a further choice. Neither
      // identity is required to prove the end score.
      if (depth || occupied || !HasToken(me, 12)) return;
      break;
    case K::kChooseConspiratorPlaceInfluence:
      if (depth || occupied || prices.senate_reserve[me]) return;
      break;
    case K::kTakeUnconstructedWonder:
    case K::kPlaceMinervaToken:
    case K::kSkipTriggerUnpreparedConspiracy:
      if (depth || occupied) return;
      break;
    case K::kDiscardMilitaryToken:
      if (depth || occupied ||
          std::count(path.markers.begin(), path.markers.end(),
                     MilitaryTokenState::kAvailable) != 1)
        return;
      break;
    case K::kApplyMilitaryToken:
      if (depth || occupied ||
          ((arg == 2 || arg == 3)
               ? path.reserve[me] > 0
               : (path.reserve[0] < 12 || path.reserve[1] < 12)))
        return;
      break;
    case K::kDeconstructWonder:
      if (depth || occupied) return;
      d.materials[arg - 1].flags &= ~int(F::kConstructed);
      break;
    case K::kTakeBuilding:
      if (depth || occupied) return;
      d.materials[b].owner = me;
      break;
    case K::kPlaceSnakeToken:
      if (depth || occupied || f[15]) return;
      break;
    case K::kChooseDivinityFromTopCards:
    case K::kChooseDivinityFromDeck: {
      // A final Divine Theater choice can end the game. A card leading to
      // another prompt, such as Minerva, is not an immediate win.
      if (depth || occupied || f[15]) return;
      const auto& rival_side = player[them];
      if (arg == 1 || arg == 14 || arg == 16 ||
          (arg == 3 && rival_side.colors[int(B::kGreen)]) ||
          (arg == 5 && (rival_side.colors[int(B::kBrown)] ||
                        rival_side.colors[int(B::kGrey)])) ||
          (arg == 10 && built) || (arg == 12 && rival_side.unbuilt) ||
          (arg == 15 && std::count(path.markers.begin(), path.markers.end(),
                                   MilitaryTokenState::kAvailable)))
        return;
      if (arg == 8 || (arg == 11 && player[me].unbuilt))
        for (int i = Bld; i < Pro; ++i)
          if (d.materials[i].zone == Z::kDiscard) return;
      int god = God + arg - 1;
      acquire(god, false);
      if (arg == 4) {
        mine.coins -= 7;
        mine.astarte_coins += 7;
      }
      Advance(path, me, Item(god).military);
      break;
    }
    case K::kChooseConspireRemnantPosition:
      // Top vs bottom does not score. Check that no deferred decision
      // remains after the final Curia choice.
      if (depth || occupied) return;
      break;
    case K::kChooseConspiracy: {
      if (depth || occupied) return;
      int n = 0;
      for (int i = Con; i < Dec; ++i) {
        const auto& token = prices.materials[i];
        n += token.zone == Z::kSelection && token.position >= 1301 &&
             token.position <= 1302;
      }
      if (n != 1) return;
      break;
    }
    case K::kConstructBuilding:
    case K::kChooseDiscardedBuilding:
    case K::kConstructBuildingFromBox: {
      auto& card = Card(b);
      if (depth || card.type == B::kSenator) return;
      if (a.kind == K::kConstructBuilding &&
          node != Node::kConstructLastRowBuilding && !payment_effect(b))
        return;
      if (f[15])
        for (int i = Pro; i < God; ++i)
          if (d.materials[i].zone == Z::kBoard &&
              !Flag(d.materials[i].flags, F::kLocked))
            return;
      acquire(b, true);
      int decree = card.type == B::kBlue     ? 1
                   : card.type == B::kGreen  ? 2
                   : card.type == B::kYellow ? 3
                   : card.type == B::kRed    ? 4
                                             : 0;
      if (decree && Decree(them, decree)) bonus = age;
      Advance(path, me,
              card.item.military + (card.type == B::kRed && HasToken(me, 8)));
      break;
    }
    case K::kConstructWonder: {
      int id = a.arguments[1];
      auto& w = g::kWonders[id - 1];
      if (depth || w.progress_token_from_box || id == 14 || id == 16 ||
          (id == 13 && player[me].hand))
        return;
      if (id == 5)
        for (int i = Bld; i < Pro; ++i)
          if (d.materials[i].zone == Z::kDiscard) return;
      if (w.discard_opponent_building != B::kNone &&
          player[them].colors[int(w.discard_opponent_building)])
        return;
      if (node != Node::kConstructWonderWithDiscardedBuilding &&
          !payment_effect(id - 1))
        return;
      acquire(id - 1, true);
      if (Decree(them, 14)) bonus = age;
      rival.coins = std::max<int>(0, rival.coins - w.opponent_coin_loss);
      Advance(path, me, w.item.military);
      break;
    }
    case K::kChooseProgressToken:
    case K::kChooseProgressTokenFromBox:
    case K::kChooseEnkiProgressToken:
      if (depth || f[15]) return;
      acquire(Pro + arg - 1, false);
      Advance(path, me, Item(Pro + arg - 1).military);
      break;
    case K::kChooseOpponentBuilding:
    case K::kPlaceInfluence:
    case K::kRemoveInfluence:
    case K::kMoveInfluence:
    case K::kSkipMoveInfluence:
      if (a.kind == K::kChooseOpponentBuilding)
        d.materials[b].zone = Z::kDiscard;
      if (a.kind == K::kPlaceInfluence) ++d.senate_influence[me][arg - 1];
      if (a.kind == K::kRemoveInfluence) --d.senate_influence[them][arg - 1];
      if (a.kind == K::kMoveInfluence) {
        --d.senate_influence[me][arg - 1];
        ++d.senate_influence[me][a.arguments[1] - 1];
      }
      {
        Vec effects{};
        path = Senate(effects, a.kind, arg, a.arguments[1]);
      }
      if (path.uncertain) return;
      break;
    default:
      return;
  }
  if (path.over || path.interrupted) return;
  d.tracks.conflict_position = path.pos;
  rival.coins = std::max<int>(0, rival.coins + trade - path.lost[them]) + bonus;
  if (rules::ControlsAllSenateChambers(d, them)) return;
  int diff = rules::CivilianScore(d, me) - rules::CivilianScore(d, them);
  f[17] = diff > 0 || (!diff && rules::BlueVictoryPoints(d, me) >
                                    rules::BlueVictoryPoints(d, them));
}

void Projected::Features(Candidate& c, const g::CanonicalAction& a) const {
  auto& f = c.action_feats;
  int arg = a.arguments[0], arg2 = a.arguments[1];
  int cost = 0, gain = 0;
  auto k = a.kind;
  int source = -1;
  f[18] = Has(int(k), {int(K::kConspire), int(K::kChooseConspiracy),
                       int(K::kChooseConspireRemnantPosition),
                       int(K::kPrepareConspiracy), int(K::kTriggerConspiracy),
                       int(K::kSkipTriggerUnpreparedConspiracy)});
  int b = Bld + arg - 1;
  switch (k) {
    case K::kDiscardBuilding:
      gain = player[me].discard;
      [[fallthrough]];
    case K::kPrepareConspiracy:
    case K::kDiscardAvailableCard:
      source = active[b];
      break;
    case K::kDiscardAgeCard:
      source = arg;
      break;  // Zeus names a slot even for an unseen card.
    case K::kConstructBuilding:
    case K::kChooseDiscardedBuilding:
    case K::kConstructBuildingFromBox: {
      bool buy =
          k == K::kConstructBuilding && node != Node::kConstructLastRowBuilding;
      if (buy) {
        auto q = quotes[me][b];
        cost = q.coin_cost;
        f[2] = q.chain_free;
        if (node == Node::kPlayerTurn && HasToken(them, 3) && !q.chain_free &&
            rules::MinimumPaymentPlans(prices, me, b).size() > 1) {
          // The public quote is certain, but the building has not resolved.
          f[0] = cost / 15.f;
          f[1] = (player[me].money - cost) / 15.f;
          f[3] = cost > prices.players[me].coins;
          return;
        }
        if (q.chain_free && HasToken(me, 10)) gain += 4;
      }
      if (k == K::kConstructBuilding) source = active[b];
      gain += Income(b);
      Acquire(f, b);
      const auto& item = Card(b);
      f[16] =
          item.subtype == g::BuildingSubtype::kConspirator && Decree(me, 16);
      Movement(f, me,
               item.item.military + (item.type == B::kRed && HasToken(me, 8)));
      break;
    }
    case K::kConstructWonder: {
      int i = arg2 - 1;
      if (node != Node::kConstructWonderWithDiscardedBuilding) {
        source = active[b];
        cost = quotes[me][i].coin_cost;
      }
      gain = Item(i).coins + (Decree(me, 14) ? age : 0);
      f[16] = g::kWonders[i].extra_turn || HasToken(me, 9);
      f[19] = (Item(i).resource_choice_mask & ~player[me].types) != 0;
      f[21] = built == 6;
      Movement(f, me, Item(i).military);
      break;
    }
    case K::kTriggerConspiracy: {
      const auto& item = g::kConspiracies[arg - 1];
      gain = item.coins;
      if (arg == 2) gain += (prices.players[them].coins + 1) / 2;
      if (arg == 12)
        gain += std::accumulate(prices.senate_influence[me].begin(),
                                prices.senate_influence[me].end(), 0);
      Movement(f, me, item.military);
      break;
    }
    case K::kChooseDivinityFromTopCards:
    case K::kChooseDivinityFromDeck:
    case K::kActivateDivinity: {
      int i = God + arg - 1;
      if (k == K::kActivateDivinity &&
          prices.materials[i].zone == Z::kPantheon) {
        cost = Cost(me, i, c.param_code);
        f[4] = c.param_code && cost < Cost(me, i, 0);
      }
      Acquire(f, i);
      gain = Item(i).coins + 7 * (arg == 4);  // Astarte's spendable reserve
      Movement(f, me, Item(i).military);
      break;
    }
    case K::kChooseProgressToken:
    case K::kChooseEnkiProgressToken:
    case K::kChooseProgressTokenFromBox: {
      int i = Pro + arg - 1;
      Acquire(f, i);
      gain = Item(i).coins;
      Movement(f, me, Item(i).military);
      break;
    }
    case K::kPlaceSnakeToken:
    case K::kTakeBuilding:
      Acquire(f, b);
      break;
    case K::kSwapBuilding:
      Acquire(f, b, Bld + arg2 - 1, true);
      break;
    case K::kPlaceInfluence:
    case K::kMoveInfluence:
    case K::kRemoveInfluence:
    case K::kMoveDecree:
    case K::kSkipMoveInfluence:
    case K::kChooseOpponentBuilding: {
      if (k == K::kChooseOpponentBuilding && Card(b).type == B::kYellow) {
        // Destroying a market can restore the surcharge on our production.
        for (int r = 1; r <= 5; ++r) {
          if (!Card(b).fixed_price_resources.values[r] ||
              !player[me].resources[r - 1])
            continue;
          bool another = false;
          for (int i = Bld; i < Pro; ++i) {
            const auto& m = prices.materials[i];
            if (i != b && City(m) && Built(m) && m.owner == them &&
                Card(i).fixed_price_resources.values[r])
              another = true;
          }
          if (!another) f[20] = 1;
        }
      }
      auto path = Senate(f, k, arg, arg2);
      gain -= std::min<int>(prices.players[me].coins, path.lost[me]);
      break;
    }
    default:
      break;  // No direct board change of the specified kinds.
  }
  f[0] = (cost - gain) / 15.f;
  f[1] = (player[me].money - cost + gain) / 15.f;
  f[3] = cost > prices.players[me].coins;
  if (age == 3 && !f[17] &&
      (occupied == 0 ||
       (source >= 0 && source < 25 && occupied == (1u << source))))
    Finish(f, a, source, cost, gain, c.legal_id - 4506);
  if (source >= 0 && source < 25) {
    auto& r = removal[source];
    std::copy_n(r.begin() + 5, 6, f.begin() + 5);
    f[22] = r[22];
    f[23] = r[23];
  }
}
}  // namespace

const MaterialTable& FrozenTables() {
  static const MaterialTable table = Materials();
  return table;
}

View Projection::Encode(const DuelState& s) {
  const auto& x=Data(s);
  const auto& ids=s.LegalActionList();
  Require(!ids.empty() && ids.size() <= 4512, "empty or oversize legal set");
  View out;
  Projected state;
  state.Read(x, out);
  state.History(x, out);
  state.Summarize();
  state.Globals(x, out);
  state.Places(out);
  state.Graph(out);
  out.actions.reserve(ids.size());
  std::bitset<4512> seen;
  for (int id : ids) {
    Require(id >= 0 && id < 4512 && !seen[id], "bad or duplicate legal id");
    seen.set(id);
    auto c = state.Action(id);
    for (int ref : {c.arg1_ref, c.arg2_ref})
      Require(ref >= -1 && ref < 247 &&
                  (ref < 0 || ref >= 64 || out.entity_valid[ref]),
              "inactive target");
    out.actions.push_back(c);
  }
  return out;
}
template<class T> void match(const T& a,const T& b,const char* name) {
  static_assert(std::is_trivially_copyable_v<T>);
  if(std::memcmp(&a,&b,sizeof(T))) throw std::logic_error(std::string("direct mismatch: ")+name);
}
void Compare(const View& a,const View& b) {
#define FIELD(name) match(a.name,b.name,#name)
  FIELD(global_cont);FIELD(global_cat);FIELD(entity_feats);FIELD(entity_valid);
  FIELD(material_ids);FIELD(decree_ids);FIELD(edge_type);
#undef FIELD
  Require(a.actions.size()==b.actions.size(),"action count");
  for (size_t i=0;i<a.actions.size();++i){
#define FIELD(name) match(a.actions[i].name,b.actions[i].name,#name)
    FIELD(legal_id);FIELD(kind);FIELD(arg1_ref);FIELD(arg2_ref);
    FIELD(arg1_ctx);FIELD(arg2_ctx);FIELD(param_code);FIELD(action_feats);
#undef FIELD
  }
}
}  // namespace arch::direct
