#include "cpp/bots/duel_belief.h"

#include <algorithm>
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

struct UnknownGroup {
  std::vector<MaterialIndex> materials;
  std::vector<MaterialPlacement> placements;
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

void ShufflePlacements(std::vector<MaterialPlacement>& placements,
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
    const std::vector<MaterialPlacement>& placements, std::size_t cap) {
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

std::uint64_t WorldId(const DuelState& state) {
  std::string bytes = "duel-belief-world-v3\n";
  bytes += state.Serialize();
  return ::duel::evaluation::StableBytesHash(bytes);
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

std::vector<WeightedWorld> DuelBeliefSampler::Sample(
    const DuelState& state, Player viewer,
    std::size_t world_limit) const {
  if (state.IsTerminal() || state.IsChanceNode() ||
      state.CurrentPlayer() != viewer) {
    throw std::invalid_argument(
        "belief sampling requires the acting player's decision node");
  }
  if (world_limit == 0 || world_limit > kBeliefWorldLimit) {
    throw std::invalid_argument("belief world limit is out of range");
  }

  const std::vector<float> information_tensor =
      state.InformationStateHashTensor(viewer);
  const std::vector<Action> legal_actions = state.LegalActions();
  std::uint64_t knowledge_hash;
  if (state.knowledge_hash_cache_valid_.test(viewer)) {
    knowledge_hash = state.knowledge_hash_cache_[viewer];
  } else {
    knowledge_hash = state.InformationStateCanonicalHash(viewer);
    state.knowledge_hash_cache_[viewer] = knowledge_hash;
    state.knowledge_hash_cache_valid_.set(viewer);
  }
  DuelStateData canonical = state.data_;
  canonical.chance_invocation_counters.fill(0);
  for (std::size_t scope = 0; scope < kSetupChanceScopeCount; ++scope) {
    canonical.chance_invocation_counters[scope] = 1;
  }

  std::map<GroupKey, UnknownGroup> groups;
  const std::uint8_t viewer_bit = KnownToPlayer(viewer);
  for (MaterialIndex material = 0;
       material < canonical.materials.size(); ++material) {
    MaterialPlacement& placement = canonical.materials[material];
    if ((placement.known_to & viewer_bit) != 0) continue;
    placement.known_to =
        CanonicalUnknownKnowledge(canonical, viewer, placement);
    UnknownGroup& group = groups[MaterialGroup(material)];
    group.materials.push_back(material);
    group.placements.push_back(placement);
  }
  for (auto& [key, group] : groups) {
    static_cast<void>(key);
    std::sort(group.materials.begin(), group.materials.end());
    std::sort(group.placements.begin(), group.placements.end(),
              PlacementLess);
  }
  const std::size_t count_cap = world_limit + 1;
  std::size_t compatible_world_count = 1;
  for (const auto& [key, group] : groups) {
    static_cast<void>(key);
    compatible_world_count = CappedProduct(
        compatible_world_count,
        UniquePlacementPermutations(group.placements, count_cap),
        count_cap);
  }

  std::vector<WeightedWorld> worlds;
  std::set<std::uint64_t> world_ids;
  const auto append_world = [&](DuelStateData data) {
    data.visible_history[1 - viewer] =
        OpponentHistory(data, viewer);
    auto world = std::unique_ptr<DuelState>(
        new DuelState(state.GetGame(), std::move(data), {}, 0));
    if (world->CurrentPlayer() != viewer ||
        world->LegalActions() != legal_actions ||
        world->InformationStateHashTensor(viewer) != information_tensor) {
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
    std::vector<const UnknownGroup*> ordered_groups;
    for (const auto& [key, group] : groups) {
      static_cast<void>(key);
      ordered_groups.push_back(&group);
    }
    DuelStateData data = canonical;
    const std::function<void(std::size_t)> enumerate =
        [&](std::size_t group_index) {
          if (group_index == ordered_groups.size()) {
            append_world(data);
            return;
          }
          const UnknownGroup& group = *ordered_groups[group_index];
          std::vector<MaterialPlacement> placements = group.placements;
          do {
            for (std::size_t index = 0;
                 index < group.materials.size(); ++index) {
              data.materials[group.materials[index]] = placements[index];
            }
            enumerate(group_index + 1);
          } while (std::next_permutation(
              placements.begin(), placements.end(), PlacementLess));
        };
    enumerate(0);
  } else {
    for (std::uint64_t attempt = 0;
         attempt < 4096 && worlds.size() < world_limit; ++attempt) {
      DuelStateData data = canonical;
      std::uint64_t group_index = 0;
      for (const auto& [key, group] : groups) {
        static_cast<void>(key);
        std::vector<MaterialPlacement> placements = group.placements;
        if (attempt != 0) {
          ShufflePlacements(
              placements,
              ::duel::evaluation::BeliefWord(
                  knowledge_hash,
                  attempt * groups.size() + group_index));
        }
        for (std::size_t index = 0;
             index < group.materials.size(); ++index) {
          data.materials[group.materials[index]] = placements[index];
        }
        ++group_index;
      }
      append_world(std::move(data));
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
          "duel-conditioned-determinization-v2");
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
