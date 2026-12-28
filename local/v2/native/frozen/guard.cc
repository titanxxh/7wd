#include "direct.h"
#include "cpp/game/duel_rules.h"
#include "cpp/evaluation/protocol.h"
namespace arch::direct {
// Equality is still decided by ladder::SameNode. Only use public information
// for the bucket, including two events that must match for any two aliases.
std::uint64_t Projection::Bucket(const DuelState& s) {
  const auto& d=Data(s);
  const auto p=s.CurrentPlayer();
  const auto& hist=d.visible_history[p];
  auto h=std::uint64_t(hist.size())*131+int(d.current.kind)*2+p;
  auto add=[&](std::uint64_t a){h=h*1099511628211ULL ^ a;};
  add(d.players[p].coins);add(d.players[1-p].coins);add(d.current.source);
  add(d.tracks.conflict_position);add(d.pending.size());
  for (int i=0;i<2&&i<hist.size();++i){
    const auto& e=hist[hist.size()-i-1];
    add(e.action);add(e.material);add(e.position);
  }
  return ::duel::evaluation::SplitMix64(h);
}
static const bool limited=[] {
  for (const auto& b:generated::kBuildings)
    if(b.item.military+(b.type==generated::BuildingType::kRed)>4)return false;
  for (const auto& b:generated::kDivinities) if(b.item.military>4)return false;
  for (const auto& b:generated::kWonders) if(b.item.military>4)return false;
  return true;
}();
// Restrict the short circuit to a regular turn with no pending effects.
// A move can take one item. A follow-up Senate, snake, progress, theft,
// extra build or military-token placement requires another player action.
// Keep margins of one additional symbol and one chamber, conservatively.
bool Projection::Possible(const DuelState& s) {
  const auto& d=Data(s);
  if (!limited) throw std::logic_error("military guard capacity");
  if(d.tracks.age==0)return false;
  if(d.current.kind!=NodeKind::kPlayerTurn||!d.pending.empty())return true;
  const int p=d.current.actor;
  int pos=d.tracks.conflict_position*(p==d.tracks.game_start_player?1:-1);
  if(pos>=5)return true;
  int halls=0;
  for(int i=0;i<6;++i)halls+=d.senate_influence[p][i]>d.senate_influence[1-p][i];
  if(halls>=5)return true;
  // Upper bound includes duplicates and opponent snake-marked buildings.
  const auto visible=KnownToPlayer(p);
  const auto owns=[&](MaterialIndex i){
    const auto& m=d.materials[i];
    return m.zone==Zone::kPlayerArea&&(m.known_to&visible)!=0&&
        (m.owner==p||(m.flags&static_cast<MaterialFlags>(MaterialFlag::kSnakeMarked)));
  };
  static const auto sources=[]{
    std::array<bool,generated::kMaterialCount> flags{};
    for(int i=0;i<generated::kBuildings.size();i++)
      flags[kMaterialOffsets[int(MaterialKind::kBuilding)]+i]=generated::kBuildings[i].item.scientific_symbol>0;
    for(int i=0;i<generated::kProgressTokens.size();i++)
      flags[kMaterialOffsets[int(MaterialKind::kProgress)]+i]=generated::kProgressTokens[i].scientific_symbol>0;
    for(int i=0;i<generated::kDivinities.size();i++)
      flags[kMaterialOffsets[int(MaterialKind::kDivinity)]+i]=generated::kDivinities[i].item.scientific_symbol>0;
    std::array<int,generated::kMaterialCount+1> ids{};
    for(int i=0;i<flags.size();i++)if(flags[i])ids[++ids[0]]=i;
    return ids;
  }();
  int symbols=0;
  for(int i=1;i<=sources[0];++i) if(owns(sources[i])&&++symbols>=4)return true;
  return false;
}
} // namespace arch::direct
