#include "cpp/bots/duel_belief.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <functional>
#include <map>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

#include "cpp/evaluation/protocol.h"
#include "cpp/game/duel_rules.h"
#include "cpp/generated/action_registry.h"
#include "cpp/generated/material_data.h"

namespace open_spiel::seven_wonders_duel {
namespace {

struct GroupKey {
  MaterialKind kind;
  int subtype;

  friend bool operator<(const GroupKey& left, const GroupKey& right) {
    return std::tie(left.kind, left.subtype) <
           std::tie(right.kind, right.subtype);
  }
};

GroupKey MaterialGroup(MaterialIndex material) {
  const std::optional<MaterialRef> ref = ToMaterialRef(material);
  if (!ref) throw std::runtime_error("belief material is not registered");
  int subtype = 0;
  if (ref->kind == MaterialKind::kBuilding) {
    subtype = generated::kBuildings[ref->id - 1].age;
  } else if (ref->kind == MaterialKind::kDivinity) {
    subtype = generated::kDivinities[ref->id - 1].type;
  } else if (ref->kind == MaterialKind::kMythology) {
    subtype = generated::kMythologyTokens[ref->id - 1].type;
  }
  return {ref->kind, subtype};
}

bool PlacementLess(const MaterialPlacement& left,
                   const MaterialPlacement& right) {
  return std::tie(left.zone, left.owner, left.position, left.known_to,
                  left.flags) <
         std::tie(right.zone, right.owner, right.position, right.known_to,
                  right.flags);
}

void ShufflePlacements(std::span<MaterialPlacement> placements,
                       std::uint64_t word) {
  for (std::size_t size = placements.size(); size > 1; --size) {
    word = ::duel::evaluation::SplitMix64(word ^ size);
    std::swap(placements[size - 1], placements[word % size]);
  }
}

std::size_t CappedProduct(std::size_t left, std::size_t right,
                          std::size_t cap) {
  if (left >= cap || right >= cap || left > cap / right) return cap;
  return std::min(left * right, cap);
}

std::size_t CappedChoose(std::size_t count, std::size_t chosen,
                         std::size_t cap) {
  chosen = std::min(chosen, count - chosen);
  std::size_t result = 1;
  for (std::size_t index = 1; index <= chosen; ++index) {
    result = result * (count - chosen + index) / index;
    if (result >= cap) return cap;
  }
  return result;
}

std::size_t UniquePlacementPermutations(
    std::span<const MaterialPlacement> placements, std::size_t cap) {
  std::size_t result = 1;
  std::size_t placed = 0;
  for (std::size_t begin = 0; begin < placements.size();) {
    std::size_t end = begin + 1;
    while (end < placements.size() &&
           placements[end] == placements[begin]) {
      ++end;
    }
    const std::size_t run = end - begin;
    result = CappedProduct(
        result, CappedChoose(placed + run, run, cap), cap);
    placed += run;
    begin = end;
  }
  return result;
}

std::optional<Action> EncodeAction(
    generated::ActionKind kind,
    std::initializer_list<std::int16_t> arguments) {
  generated::CanonicalAction action{
      kind,
      {{generated::kUnusedArgument, generated::kUnusedArgument,
        generated::kUnusedArgument, generated::kUnusedArgument}},
      static_cast<std::uint8_t>(arguments.size())};
  std::copy(arguments.begin(), arguments.end(),
            action.arguments.begin());
  return generated::EncodeAction(action);
}

bool IsPrivateAction(const DuelStateData& data, Action action) {
  const generated::CanonicalAction* canonical =
      generated::DecodeAction(action);
  if (!canonical) return false;
  switch (canonical->kind) {
    case generated::ActionKind::kChooseProgressTokenFromBox:
    case generated::ActionKind::kChooseAndPlaceDivinity:
    case generated::ActionKind::kChooseConspiracy:
    case generated::ActionKind::kPrepareConspiracy:
      return true;
    case generated::ActionKind::kLockProgressToken: {
      const std::optional<MaterialIndex> material = ToMaterialIndex(
          {MaterialKind::kProgress, canonical->arguments[0]});
      return material &&
             data.materials[*material].known_to != kKnownToBoth;
    }
    default:
      return false;
  }
}

VisibleEvent PrivateActionSkeleton(const DuelStateData& data,
                                   const VisibleEvent& event) {
  const generated::CanonicalAction* canonical =
      generated::DecodeAction(event.action);
  if (!canonical) {
    throw std::runtime_error("belief private action is not registered");
  }
  Zone zone = Zone::kBox;
  std::int16_t position = 0;
  if (canonical->kind ==
      generated::ActionKind::kChooseAndPlaceDivinity) {
    zone = Zone::kPantheon;
    position = canonical->arguments[1];
  } else if (canonical->kind ==
             generated::ActionKind::kPrepareConspiracy) {
    const std::optional<MaterialIndex> building = ToMaterialIndex(
        {MaterialKind::kBuilding, canonical->arguments[0]});
    if (!building) {
      throw std::runtime_error(
          "belief private construction is not registered");
    }
    zone = Zone::kConspiracyFoundation;
    position = data.materials[*building].position;
  } else if (canonical->kind ==
             generated::ActionKind::kLockProgressToken) {
    const std::optional<MaterialIndex> progress = ToMaterialIndex(
        {MaterialKind::kProgress, canonical->arguments[0]});
    if (!progress) {
      throw std::runtime_error(
          "belief private progress token is not registered");
    }
    zone = Zone::kConspiracyFoundation;
    position = data.materials[*progress].position;
  }
  return {VisibleEventKind::kPrivateActionOccurred, event.actor,
          kInvalidAction, kNoMaterialIndex, zone, position};
}

std::vector<Action> PrivateActionCandidates(
    const DuelStateData& data, const VisibleEvent& event) {
  const Player actor = event.actor;
  const std::uint8_t actor_bit = KnownToPlayer(actor);
  std::vector<Action> candidates;
  const auto add = [&](std::optional<Action> action) {
    if (action) candidates.push_back(*action);
  };
  if (event.zone == Zone::kPantheon) {
    for (std::int16_t id = 1;
         id <= static_cast<std::int16_t>(generated::kDivinities.size());
         ++id) {
      const MaterialIndex material =
          *ToMaterialIndex({MaterialKind::kDivinity, id});
      const MaterialPlacement& placement = data.materials[material];
      if ((placement.known_to & actor_bit) != 0) {
        add(EncodeAction(
            generated::ActionKind::kChooseAndPlaceDivinity,
            {id, event.position}));
      }
    }
  } else if (event.zone == Zone::kConspiracyFoundation) {
    for (std::int16_t building_id = 1;
         building_id <=
         static_cast<std::int16_t>(generated::kBuildings.size());
         ++building_id) {
      const MaterialPlacement& building =
          data.materials[*ToMaterialIndex(
              {MaterialKind::kBuilding, building_id})];
      if (building.zone != Zone::kConspiracyFoundation ||
          building.position != event.position ||
          building.owner != actor) {
        continue;
      }
      for (std::int16_t conspiracy_id = 1;
           conspiracy_id <=
           static_cast<std::int16_t>(generated::kConspiracies.size());
           ++conspiracy_id) {
        const MaterialPlacement& conspiracy =
            data.materials[*ToMaterialIndex(
                {MaterialKind::kConspiracy, conspiracy_id})];
        if (conspiracy.owner == actor &&
            conspiracy.position == event.position &&
            (conspiracy.known_to & actor_bit) != 0) {
          add(EncodeAction(
              generated::ActionKind::kPrepareConspiracy,
              {building_id, conspiracy_id}));
        }
      }
    }
    for (std::int16_t id = 1;
         id <= static_cast<std::int16_t>(
                   generated::kProgressTokens.size());
         ++id) {
      const MaterialPlacement& progress =
          data.materials[*ToMaterialIndex(
              {MaterialKind::kProgress, id})];
      if (progress.zone == Zone::kConspiracyFoundation &&
          progress.position == event.position &&
          progress.owner == actor &&
          (progress.known_to & actor_bit) != 0) {
        add(EncodeAction(generated::ActionKind::kLockProgressToken,
                         {id}));
      }
    }
  } else {
    for (std::int16_t id = 1;
         id <= static_cast<std::int16_t>(
                   generated::kProgressTokens.size());
         ++id) {
      const MaterialPlacement& progress =
          data.materials[*ToMaterialIndex(
              {MaterialKind::kProgress, id})];
      if ((progress.known_to & actor_bit) != 0 ||
          (progress.zone == Zone::kPlayerArea &&
           progress.owner == actor)) {
        add(EncodeAction(
            generated::ActionKind::kChooseProgressTokenFromBox,
            {id}));
      }
    }
    for (std::int16_t id = 1;
         id <= static_cast<std::int16_t>(
                   generated::kConspiracies.size());
         ++id) {
      const MaterialPlacement& conspiracy =
          data.materials[*ToMaterialIndex(
              {MaterialKind::kConspiracy, id})];
      if ((conspiracy.known_to & actor_bit) != 0 ||
          (conspiracy.zone == Zone::kPlayerArea &&
           conspiracy.owner == actor)) {
        add(EncodeAction(generated::ActionKind::kChooseConspiracy,
                         {id}));
      }
    }
  }
  std::sort(candidates.begin(), candidates.end());
  candidates.erase(std::unique(candidates.begin(), candidates.end()),
                   candidates.end());
  return candidates;
}

std::vector<VisibleEvent> OpponentHistory(
    const DuelStateData& data, Player viewer) {
  const Player opponent = 1 - viewer;
  std::set<Action> used_private_actions;
  std::vector<VisibleEvent> history;
  history.reserve(data.visible_history[viewer].size());
  for (const VisibleEvent& event : data.visible_history[viewer]) {
    if (event.kind == VisibleEventKind::kObservedAction &&
        event.actor == viewer && IsPrivateAction(data, event.action)) {
      history.push_back(PrivateActionSkeleton(data, event));
      continue;
    }
    if (event.kind == VisibleEventKind::kPrivateActionOccurred &&
        event.actor == opponent) {
      const std::vector<Action> candidates =
          PrivateActionCandidates(data, event);
      const auto selected = std::find_if(
          candidates.begin(), candidates.end(), [&](Action action) {
            return !used_private_actions.contains(action);
          });
      if (selected == candidates.end()) {
        throw std::runtime_error(
            "belief could not reconstruct opponent private action");
      }
      used_private_actions.insert(*selected);
      history.push_back(
          {VisibleEventKind::kObservedAction, opponent, *selected,
           kNoMaterialIndex});
      continue;
    }
    if (event.kind == VisibleEventKind::kMaterialDiscovered &&
        (data.materials[event.material].known_to &
         KnownToPlayer(opponent)) == 0) {
      continue;
    }
    history.push_back(event);
  }
  return history;
}

std::uint8_t CanonicalUnknownKnowledge(
    const DuelStateData& data, Player viewer,
    const MaterialPlacement& placement) {
  if ((placement.zone == Zone::kPlayerArea ||
       placement.zone == Zone::kWonderFoundation ||
       placement.zone == Zone::kConspiracyFoundation) &&
      (placement.owner == 0 || placement.owner == 1)) {
    return KnownToPlayer(placement.owner);
  }
  if (placement.zone == Zone::kPantheon) {
    const auto event = std::find_if(
        data.visible_history[viewer].begin(),
        data.visible_history[viewer].end(),
        [&](const VisibleEvent& candidate) {
          return candidate.kind ==
                     VisibleEventKind::kPrivateActionOccurred &&
                 candidate.zone == Zone::kPantheon &&
                 candidate.position == placement.position;
        });
    if (event != data.visible_history[viewer].end()) {
      return KnownToPlayer(event->actor);
    }
  }
  return kKnownToNone;
}

// Group order is part of the belief RNG contract. Only the unknown members
// change from one position to the next.
const std::vector<std::vector<MaterialIndex>>& MaterialGroups() {
  static const auto groups = [] {
    std::map<GroupKey, std::vector<MaterialIndex>> ordered;
    for (MaterialIndex i = 0; i < generated::kMaterialCount; ++i) {
      ordered[MaterialGroup(i)].push_back(i);
    }
    std::vector<std::vector<MaterialIndex>> result;
    for (auto& [key, members] : ordered) result.push_back(std::move(members));
    return result;
  }();
  return groups;
}

void PrepareCounters(DuelStateData& data) {
  data.chance_invocation_counters.fill(0);
  std::fill_n(data.chance_invocation_counters.begin(), kSetupChanceScopeCount, 1);
}

// First assign unseen cards to eligible destinations (including the box
// and the number of senators in each age). Then deal all unseen draft
// cards in each age together. A slot must not reveal which kind occupied it.
class HiddenDeal {
 public:
  using Permutation = std::span<MaterialPlacement>;

  HiddenDeal(DuelStateData& data, Player viewer,
             std::vector<Permutation>* permutations = nullptr) {
    data.visible_history[1 - viewer].clear();
    PrepareCounters(data);
    const auto prepare = [&](Permutation entries) {
      std::sort(entries.begin(), entries.end(), PlacementLess);
      if (permutations && !entries.empty()) permutations->push_back(entries);
    };
    std::array<std::size_t, 3> counts{};
    const auto bit = KnownToPlayer(viewer);
    for (const auto& group : MaterialGroups()) {
      const std::size_t begin = size_;
      for (MaterialIndex index : group) {
        auto placement = data.materials[index];
        if (placement.known_to & bit) continue;
        placement.known_to = CanonicalUnknownKnowledge(data, viewer, placement);
        if (placement.zone == Zone::kDraftPool) {
          const auto slot = DecodeDraftPosition(placement.position);
          if (!slot) throw std::runtime_error("invalid hidden draft position");
          const auto age = slot->age - 1;
          slots_[age].at(counts[age]++) = placement;
          // Equal age markers are indistinguishable when counting worlds.
          // Only resolved placements are ever written to the game state.
          placement = {Zone::kDraftPool, slot->age};
        }
        materials_[size_] = index;
        destinations_[size_++] = placement;
      }
      prepare(Permutation(destinations_).subspan(begin, size_ - begin));
    }
    for (std::size_t i = 0; i < slots_.size(); ++i) {
      prepare(Permutation(slots_[i]).first(counts[i]));
    }
  }

  void Assign(DuelStateData& data) const {
    std::array<std::size_t, 3> next{};
    for (std::size_t i = 0; i < size_; ++i) {
      auto destination = destinations_[i];
      if (destination.zone == Zone::kDraftPool) {
        const auto age = destination.position - 1;
        destination = slots_[age][next[age]++];
      }
      data.materials[materials_[i]] = destination;
    }
  }

 private:
  std::size_t size_ = 0;
  std::array<MaterialIndex, generated::kMaterialCount> materials_{};
  std::array<MaterialPlacement, generated::kMaterialCount> destinations_;
  std::array<std::array<MaterialPlacement, kMaxChanceOutcomes>, 3> slots_;
};

void CheckDecision(const DuelState& state, Player viewer) {
  if (state.IsTerminal() || state.IsChanceNode() ||
      state.CurrentPlayer() != viewer) {
    throw std::invalid_argument(
        "belief sampling requires the acting player's decision node");
  }
}

}

std::uint64_t KnowledgeHash(const DuelState& state, Player viewer) {
  if (viewer != 0 && viewer != 1) {
    throw std::invalid_argument("knowledge viewer must be zero or one");
  }
  if (!state.knowledge_hash_cache_valid_.test(viewer)) {
    state.knowledge_hash_cache_[viewer] =
        state.InformationStateCanonicalHash(viewer);
    state.knowledge_hash_cache_valid_.set(viewer);
  }
  return state.knowledge_hash_cache_[viewer];
}

bool DuelBeliefSampler::SameKnowledge(const DuelState& left,
                                      const DuelState& right, Player viewer) {
  const DuelState* world = &right;
  return SameKnowledge(left, {&world, 1}, viewer);
}

bool DuelBeliefSampler::SameKnowledge(const DuelState& root,
                                      std::span<const DuelState* const> worlds,
                                      Player viewer) {
  // The canonical string additionally carries the exact coin counts and
  // referee totals. Compute the root side once, but verify every world.
  for (const auto* world : worlds) {
    if (!world || root.data_.players != world->data_.players ||
        !root.MatchesInformation(*world, viewer)) {
      return false;
    }
  }
  for (Player p = 0; p < 2; ++p) {
    const auto scores = rules::ScoreCategories(root.data_, p);
    const auto resources = rules::ProducedResources(root.data_, p);
    const int symbols = rules::DistinctScientificSymbols(root.data_, p);
    for (const auto* world : worlds) {
      const auto& data = world->data_;
      if (scores != rules::ScoreCategories(data, p) ||
          resources != rules::ProducedResources(data, p) ||
          symbols != rules::DistinctScientificSymbols(data, p)) {
        return false;
      }
    }
  }
#if !defined(NDEBUG) || defined(DUEL_ENABLE_INVARIANT_CHECKS)
  for (const auto* world : worlds) {
    SPIEL_CHECK_EQ(root.InformationStateString(viewer),
                   world->InformationStateString(viewer));
  }
#endif
  return true;
}

std::uint64_t DuelBeliefSampler::WorldId(const DuelState& state) {
  return state.SerializedHash("duel-belief-world-v3\n");
}

std::size_t DuelBeliefSampler::Projection::Bucket() const {
  // Only a slot hint. All fields, including both players' public resources,
  // pending effects and the viewer's complete history, are compared on hits.
  std::uint64_t hash = data_.visible_history[data_.current.actor].size();
  for (const auto& p : data_.materials) {
    hash = (hash ^ (static_cast<std::uint64_t>(p.zone) |
                    (static_cast<std::uint64_t>(p.owner + 1) << 8) |
                    (static_cast<std::uint64_t>(p.position + 32768) << 16) |
                    (static_cast<std::uint64_t>(p.flags) << 32))) *
           0x100000001B3ULL;
  }
  for (const auto& row : data_.senate_influence) {
    for (auto n : row) hash = (hash ^ n) * 0x100000001B3ULL;
  }
  return ::duel::evaluation::SplitMix64(
      hash ^ static_cast<std::uint64_t>(data_.current.kind));
}

DuelBeliefSampler::Projection DuelBeliefSampler::Project(
    const DuelState& state, Player viewer) const {
  CheckDecision(state, viewer);
  Projection projection(state.data_);
  auto& data = projection.data_;
  // The sorted deal is also the first exact or sampled assignment.
  HiddenDeal(data, viewer).Assign(data);
  return projection;
}

std::unique_ptr<DuelState> DuelBeliefSampler::CanonicalWorld(
    const DuelState& state, Projection projection) const {
  const Player viewer = projection.data_.current.actor;
  CheckDecision(state, viewer);
  auto& data = projection.data_;
  data.visible_history[1 - viewer] = OpponentHistory(data, viewer);
  auto world = std::unique_ptr<DuelState>(
      new DuelState(state.GetGame(), std::move(data), {}, 0));
  if (world->CurrentPlayer() != viewer ||
      world->LegalActionList() != state.LegalActionList() ||
      !world->MatchesInformation(state, viewer)) {
    throw std::runtime_error(
        "canonical belief changed the acting player's information set");
  }
  if (state.knowledge_hash_cache_valid_.test(viewer)) {
    world->knowledge_hash_cache_[viewer] = state.knowledge_hash_cache_[viewer];
    world->knowledge_hash_cache_valid_.set(viewer);
  }
  return world;
}

std::vector<WeightedWorld> DuelBeliefSampler::Sample(
    const DuelState& state, Player viewer,
    std::size_t world_limit) const {
  CheckDecision(state, viewer);
  if (world_limit == 0 || world_limit > kBeliefWorldLimit) {
    throw std::invalid_argument("belief world limit is out of range");
  }

  if (world_limit == 1) {
    auto world = CanonicalWorld(state, Project(state, viewer));
    const auto id = WorldId(*world);
    std::vector<WeightedWorld> result;
    result.push_back({std::move(world), 1.0, id});
    return result;
  }
  const auto& legal_actions = state.LegalActionList();
  const auto knowledge_hash = KnowledgeHash(state, viewer);
  DuelStateData canonical = state.data_;
  std::vector<HiddenDeal::Permutation> permutations;
  permutations.reserve(MaterialGroups().size() + 3);
  HiddenDeal deal(canonical, viewer, &permutations);
  const std::size_t count_cap = world_limit + 1;
  std::size_t compatible_world_count = 1;
  for (auto entries : permutations) {
    compatible_world_count = CappedProduct(
        compatible_world_count, UniquePlacementPermutations(entries, count_cap),
        count_cap);
  }

  std::vector<WeightedWorld> worlds;
  worlds.reserve(world_limit);
  std::set<std::uint64_t> world_ids;
  const auto append_world = [&] {
    DuelStateData data = canonical;
    deal.Assign(data);
    data.visible_history[1 - viewer] =
        OpponentHistory(data, viewer);
    auto world = std::unique_ptr<DuelState>(
        new DuelState(state.GetGame(), std::move(data), {}, 0));
    if (world->CurrentPlayer() != viewer ||
        world->LegalActionList() != legal_actions ||
        !world->MatchesInformation(state, viewer)) {
      throw std::runtime_error(
          "belief world changed the acting player's information set");
    }
    world->knowledge_hash_cache_[viewer] = knowledge_hash;
    world->knowledge_hash_cache_valid_.set(viewer);
    const std::uint64_t world_id = WorldId(*world);
    if (world_ids.insert(world_id).second) {
      worlds.push_back({std::move(world), 0, world_id});
    }
  };

  if (compatible_world_count <= world_limit) {
    const auto enumerate = [&](auto& self, std::size_t index) -> void {
      if (index == permutations.size()) {
        append_world();
        return;
      }
      auto entries = permutations[index];
      do {
        self(self, index + 1);
      } while (std::next_permutation(entries.begin(), entries.end(),
                                     PlacementLess));
    };
    enumerate(enumerate, 0);
  } else {
    // Each draw starts from the same sorted deal. The spans continue to
    // refer to the fixed arrays in deal when their contents are restored.
    const auto sorted = deal;
    for (std::uint64_t attempt = 0;
         attempt < 4096 && worlds.size() < world_limit; ++attempt) {
      if (attempt != 0) {
        deal = sorted;
        for (std::size_t i = 0; i < permutations.size(); ++i) {
          const auto word = ::duel::evaluation::BeliefWord(
              knowledge_hash, attempt * permutations.size() + i);
          ShufflePlacements(permutations[i], word);
        }
      }
      append_world();
    }
  }
  const std::size_t expected_worlds =
      std::min(compatible_world_count, world_limit);
  if (worlds.size() != expected_worlds) {
    throw std::runtime_error(
        "belief sampling did not produce the complete requested world set");
  }
  std::sort(worlds.begin(), worlds.end(),
            [](const WeightedWorld& left, const WeightedWorld& right) {
              return left.id < right.id;
            });
  const double weight = 1.0 / static_cast<double>(worlds.size());
  for (WeightedWorld& world : worlds) world.weight = weight;
  return worlds;
}

std::unique_ptr<State> DuelState::ResampleFromInfostate(
    int player_id, std::function<double()> rng) const {
  if (player_id != CurrentPlayer()) {
    throw std::invalid_argument(
        "belief resampling requires the acting player");
  }
  if (!rng) {
    throw std::invalid_argument("belief resampling requires an RNG");
  }
  std::vector<WeightedWorld> worlds =
      DuelBeliefSampler().Sample(*this, player_id, kBeliefWorldLimit);
  const double unit = rng();
  if (!std::isfinite(unit) || unit < 0.0 || unit >= 1.0) {
    throw std::invalid_argument(
        "belief resampling RNG must return a value in [0, 1)");
  }
  double cumulative = 0.0;
  for (std::size_t index = 0; index < worlds.size(); ++index) {
    cumulative += worlds[index].weight;
    if (unit < cumulative || index + 1 == worlds.size()) {
      return std::move(worlds[index].state);
    }
  }
  throw std::logic_error("belief resampling did not select a world");
}

std::uint64_t BeliefHash(std::span<const WeightedWorld> worlds) {
  if (worlds.empty()) {
    throw std::invalid_argument("cannot hash an empty belief");
  }
  std::uint64_t hash =
      ::duel::evaluation::StableBytesHash(
          "duel-conditioned-determinization-v3");
  for (const WeightedWorld& world : worlds) {
    if (!world.state || world.weight <= 0) {
      throw std::invalid_argument("cannot hash an invalid belief world");
    }
    hash = ::duel::evaluation::SplitMix64(hash ^ world.id);
    hash = ::duel::evaluation::SplitMix64(
        hash ^ std::bit_cast<std::uint64_t>(world.weight));
  }
  return hash;
}

}
