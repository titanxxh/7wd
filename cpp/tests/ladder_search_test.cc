#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "cpp/ai/ladder_search.h"
#include "cpp/testing/duel_fixture_builder.h"
#include "cpp/testing/duel_subgame_fixtures.h"

namespace d = open_spiel::seven_wonders_duel;
namespace l = d::ladder;
namespace test = d::testing;
using open_spiel::Action;
using open_spiel::Player;
using Game = std::shared_ptr<const open_spiel::Game>;

namespace {

void Expect(bool check, const char* message) {
  if (!check) throw std::runtime_error(message);
}

template <typename F>
void Reject(F&& run) {
  try {
    run();
  } catch (const std::exception&) {
    return;
  }
  throw std::runtime_error("bad search input accepted");
}

void CheckMath() {
  for (int k : {2, 3, 4, 9}) {
    std::vector<Action> legal(k);
    std::iota(legal.begin(), legal.end(), 1);
    l::Node node(0, legal);
    node.Predict(std::vector<float>(k, 0), 0);
    l::Halving plan;
    plan.Start(node, 17);
    std::fill(plan.perturbed.begin(), plan.perturbed.end(), 0);
    for (int i = 0; i < 16; ++i) {
      const int index = plan.Next(node);
      node.Backup(index, i % 2, 0);
    }
    auto counts = node.visits;
    std::sort(counts.begin(), counts.end(), std::greater<>());
    Expect(counts[0] == (k == 2 ? 8 : k == 3 ? 7 : 6) &&
               counts[1] == counts[0] &&
               std::accumulate(counts.begin(), counts.end(), 0) == 16,
           "halving quota");
    Expect(plan.Winner(node) == std::min(plan.order[0], plan.order[1]), "tie");
    for (const auto p : node.Improved()) {
      Expect(std::abs(p - 1.0 / k) < 1e-12, "unvisited prior lost");
    }
  }
  l::Node root(0, {2, 8});
  root.Predict(std::array{float(std::log(.98)), float(std::log(.02))}, 0);
  for (int i = 0; i < 8; ++i) {
    root.Backup(0, 0, 0);
    root.Backup(1, 1, 1);
  }
  Expect(std::abs(root.Improved()[1] - 0.000061783014) < 1e-10, "target");
  l::Node node(1, {1, 2, 5});
  node.Predict(std::array{0.f, 0.f, 0.f}, .75);
  Expect(node.Select() == 0, "prior tie");
  node.Backup(0, 1, .25);
  node.Backup(1, 0, .5);
  Expect(node.sums == l::Scores({.25, -.5, 0}), "extra turn perspective");
  const auto pi = node.Improved();
  Expect(std::abs(std::log(pi[2] / pi[0]) - 5.1 * (1.0 / 6 - .25)) < 1e-12,
         "completed value");
  Reject([&] { l::Node(1, {1, 1}); });
  Reject([&] { l::Node(1, {1}).Predict(std::array{NAN}, 0); });
}

constexpr auto face = static_cast<d::MaterialFlags>(d::MaterialFlag::kFaceUp);
constexpr d::MaterialFlags owned =
    face | static_cast<d::MaterialFlags>(d::MaterialFlag::kConstructed);

d::MaterialPlacement Draft(std::int16_t position);

test::DuelFixtureBuilder Turn(const Game& game, Player p, int age,
                              int conflict = 0) {
  test::DuelFixtureBuilder builder(game);
  d::GlobalTracks tracks;
  tracks.age = age;
  tracks.age_start_player = p;
  tracks.game_start_player = 0;
  tracks.conflict_position = conflict;
  for (d::MaterialIndex i = 0; i < d::generated::kMaterialCount; ++i) {
    builder.SetPlacement(*d::ToMaterialRef(i),
                         {d::Zone::kBox, 0, -1, d::kKnownToBoth, 0});
  }
  builder.SetTracks(tracks)
      .SetCoins(0, 100)
      .SetCoins(1, 100)
      .SetTerminal({d::TerminalReason::kNone, open_spiel::kInvalidPlayer})
      .SetCurrent({d::NodeKind::kPlayerTurn, p});
  // Deep search can exhaust a small first-age tableau. Give every
  // subsequent age visible cards as required by the turn invariant.
  if (age == 1) {
    builder.SetPlacement({d::MaterialKind::kBuilding, 24}, Draft(2505))
        .SetPlacement({d::MaterialKind::kBuilding, 25}, Draft(2507))
        .SetPlacement({d::MaterialKind::kBuilding, 47}, Draft(3706))
        .SetPlacement({d::MaterialKind::kBuilding, 48}, Draft(3708));
  }
  return builder;
}

d::MaterialPlacement Draft(std::int16_t position) {
  return {d::Zone::kDraftPool, position, -1, d::kKnownToBoth, face};
}

l::Decision Run(const d::DuelState& s, Action low = open_spiel::kInvalidAction,
                l::ReplyMode reply = l::ReplyMode::kOff,
                Action prefer_root = open_spiel::kInvalidAction) {
  const auto before = s.Serialize();
  l::Metrics metrics;
  l::Search search(s, 73, true, true, true, metrics, reply);
  for (;;) {
    const auto& request = search.Request();
    std::vector<float> logits;
    for (Action a : request.LegalActionList()) {
      logits.push_back(a == low ? -80 : (&request == &s && a == prefer_root ? 12 : 0));
    }
    if (search.Predict(logits, .25)) break;
  }
  Expect(s.Serialize() == before, "mutated real state");
  return search.Result();
}

void CheckWin(const d::DuelState& state, d::TerminalReason reason) {
  l::Metrics metrics;
  const auto wins = l::ImmediateWins(state, metrics);
  Expect(wins.size() == 1, "expected one public win");
  const auto result = Run(state, wins.front());
  const d::DuelState child(state, result.action);
  Expect(result.trials.empty() && result.wins == wins &&
             result.action == wins.front() && child.Terminal().reason == reason,
         "lost low prior win");
}

void CheckTactics(const Game& game, Player p) {
  auto military = Turn(game, p, 1, p == 0 ? 8 : -8);
  military.SetPlacement({d::MaterialKind::kBuilding, 12}, Draft(1501))
      .SetPlacement({d::MaterialKind::kBuilding, 1}, Draft(1503));
  CheckWin(*military.Build(), d::TerminalReason::kMilitary);
  auto science = Turn(game, p, 3);
  int position = 1;
  for (std::int16_t id : {13, 14, 15, 16, 52}) {
    science.SetPlacement({d::MaterialKind::kBuilding, id},
        {d::Zone::kPlayerArea, static_cast<std::int16_t>(position++),
         static_cast<std::int8_t>(p), d::kKnownToBoth, owned});
  }
  science.SetPlacement({d::MaterialKind::kBuilding, 53}, Draft(3706));
  CheckWin(*science.Build(), d::TerminalReason::kScientific);

  auto senate = Turn(game, p, 1);
  const auto wonder = *d::ToMaterialIndex({d::MaterialKind::kWonder, 14});
  senate.SetCurrent({d::NodeKind::kPlaceInfluence, p, d::MaterialNodeSource(wonder)})
      .SetPendingTurn({p, false})
      .SetPlacement({d::MaterialKind::kWonder, 14},
          {d::Zone::kPlayerArea, 14, static_cast<std::int8_t>(p),
           d::kKnownToBoth, owned})
      .SetPlacement({d::MaterialKind::kBuilding, 1}, Draft(1501))
      .SetPlacement({d::MaterialKind::kBuilding, 3}, Draft(1503))
      .SetSenate(p, {1, 1, 1, 1, 1, 0}, 7);
  CheckWin(*senate.Build(), d::TerminalReason::kPolitical);
  senate.SetPlacement({d::MaterialKind::kDecree, 9},
                      {d::Zone::kBoard, 61, -1, d::kKnownToNone, 0})
      .SetPlacement({d::MaterialKind::kDecree, 1},
                    {d::Zone::kBox, 0, -1, d::kKnownToNone, 0});
  l::Metrics metrics;
  Expect(l::ImmediateWins(*senate.Build(), metrics).empty(), "unknown decree");
}

void Compare(const d::DuelState& a, const d::DuelState& b) {
  const auto p = a.CurrentPlayer();
  Expect(b.CurrentPlayer() == p && a.Serialize() != b.Serialize() &&
             a.InformationStateString(p) == b.InformationStateString(p) &&
             a.LegalActionList() == b.LegalActionList(),
         "counterfactual boundary");
  const auto x = Run(a);
  const auto y = Run(b);
  Expect(x.action == y.action && x.belief == y.belief && x.wins == y.wins &&
             x.root.visits == y.root.visits && x.root.sums == y.root.sums &&
             x.trials == y.trials && x.target == y.target,
         "policy depends on a hidden assignment");
}

// Fix both public tracks, all other placements and visible history. Exactly
// two materials from one exchangeable group occupy two different slots.
// Only the two permutations below are possible under this conditioning.
void Conditioned(const Game& game, Player p, d::MaterialKind kind) {
  auto builder = Turn(game, p, 1);
  builder.SetPlacement({d::MaterialKind::kBuilding, 4}, Draft(1501))
      .SetPlacement({d::MaterialKind::kBuilding, 5}, Draft(1503))
      .SetPlacement({d::MaterialKind::kBuilding, 6}, Draft(1505))
      .SetPlacement({d::MaterialKind::kBuilding, 7}, Draft(1507))
      .SetPlacement({d::MaterialKind::kBuilding, 8}, Draft(1509))
      .SetPlacement({d::MaterialKind::kBuilding, 9}, Draft(1511));
  const auto other = static_cast<std::int8_t>(1 - p);
  d::MaterialPlacement first{d::Zone::kDeck, 1, -1, d::kKnownToNone, 0};
  if (kind == d::MaterialKind::kDivinity) {
    first = {d::Zone::kPantheon, 1, -1, d::KnownToPlayer(other), 0};
    builder.AppendVisibleEvent(p, {d::VisibleEventKind::kPrivateActionOccurred,
        other, open_spiel::kInvalidAction, d::kNoMaterialIndex, d::Zone::kPantheon, 1});
  }
  if (kind == d::MaterialKind::kConspiracy) {
    first = {d::Zone::kPlayerArea, 1, other, d::KnownToPlayer(other), 0};
  }
  const std::int16_t slot = kind == d::MaterialKind::kDivinity ? 11 : 2;
  const d::MaterialPlacement second{d::Zone::kDeck, slot, -1, d::kKnownToNone, 0};
  auto left = builder.SetPlacement({kind, 1}, first)
                  .SetPlacement({kind, 2}, second).Build();
  auto right = builder.SetPlacement({kind, 1}, second)
                   .SetPlacement({kind, 2}, first).Build();
  Compare(*left, *right);
  auto worlds = d::DuelBeliefSampler().Sample(*left, p);
  Expect(worlds.size() == 2 && worlds[0].weight == .5 &&
             worlds[1].weight == .5, "incomplete two-world boundary");
  l::CheckWorlds(*left, worlds, true);
  const auto material = *d::ToMaterialIndex({kind, 1});
  Expect(test::DuelFixtureBuilder::Data(*worlds[0].state).materials[material] !=
             test::DuelFixtureBuilder::Data(*worlds[1].state).materials[material],
         "duplicated permutation");
  const auto bad = [&] { l::CheckWorlds(*left, worlds, false); };
  worlds[0].weight = .25;
  Reject(bad);
  worlds[0].weight = .5;
  std::swap(worlds[0], worlds[1]);
  Reject(bad);
  std::swap(worlds[0], worlds[1]);
  auto changed = builder.SetCoins(p, 99).Build();
  Expect(l::SameNode(*left, *right) && !l::SameNode(*left, *changed),
         "hash bucket must retain exact coin differences");
  // The batched check must compare even the last world to the root, with
  // identical legal columns and the expensive JSON audit disabled.
  Expect(changed->LegalActionList() == left->LegalActionList(),
         "coin mutation must preserve legal actions");
  std::swap(worlds[1].state, changed);
  Reject(bad);
  std::swap(worlds[1].state, changed);
  l::CheckWorlds(*left, worlds, false);
  worlds[0].state = std::move(changed);
  Reject(bad);
  worlds[0].state = builder.SetCoins(p, 100)
      .SetPlacement({d::MaterialKind::kBuilding, 4},
                    {d::Zone::kBox, 0, -1, d::kKnownToBoth, 0}).Build();
  Expect(worlds[0].state->LegalActionList() != left->LegalActionList(),
         "missing legal mutation");
  Reject(bad);
}

void CheckReply(const Game& game, Player p) {
  auto builder = Turn(game, p, 3);
  for (std::int16_t id : {13, 14, 15, 16, 52}) {
    builder.SetPlacement({d::MaterialKind::kBuilding, id},
        {d::Zone::kPlayerArea, id, static_cast<std::int8_t>(1 - p),
         d::kKnownToBoth, owned});
  }
  auto state = builder.SetPlacement({d::MaterialKind::kBuilding, 53}, Draft(3706))
                   .SetPlacement({d::MaterialKind::kBuilding, 47}, Draft(3708))
                   .Build();
  const auto result = Run(*state);
  const auto with_replies = Run(*state, -1, l::ReplyMode::kOn);
  Expect(result.target == with_replies.target && result.action == with_replies.action,
         "changed immediate-win priority");
  int replies = 0;
  for (const auto& t : with_replies.trials) {
    if (d::generated::DecodeAction(t.actions.front())->arguments[0] == 47) {
      Expect(t.stop == l::Stop::kProof && t.reply.status == l::ReplyStatus::kImmediate &&
                 t.depth == 2 && t.from == 1 - p &&
                 t.result == 1, "missed immediate counterattack");
      ++replies;
    }
  }
  Expect(replies > 0, "no reply tested");
}

using Cubes = std::array<std::uint8_t, 6>;

test::DuelFixtureBuilder Senate(const Game& game, Player p, int card, Cubes hall,
                                int blue = 0, int law = 6, int military = 0) {
  auto b = Turn(game, p, 1, p ? -military : military);
  b.SetSenate(p, hall, 12 - std::accumulate(hall.begin(), hall.end(), 0))
      .SetPlacement({d::MaterialKind::kBuilding, static_cast<std::int16_t>(card)}, Draft(1501))
      .SetPlacement({d::MaterialKind::kBuilding, 1}, Draft(1503));
  for (std::int16_t i = 1; i <= 6; ++i) {
    auto id = static_cast<std::int16_t>(i == 6 ? law : i);
    b.SetPlacement({d::MaterialKind::kDecree, id},
                   {d::Zone::kBoard, static_cast<std::int16_t>(10*i+1),
                    -1, d::kKnownToBoth, face});
  }
  for (std::int16_t id : {21, 22, 42, 43}) {
    if (blue-- <= 0) break;
    b.SetPlacement({d::MaterialKind::kBuilding, id},
                   {d::Zone::kPlayerArea, id, static_cast<std::int8_t>(p),
                    d::kKnownToBoth, owned});
  }
  return b;
}

l::ReplyProof Probe(const d::DuelState& s, int remaining, l::ReplyTrace& trace,
                    l::ReplyOptions options = {}) {
  l::ReplyTiming timing;
  const auto before = s.Serialize();
  const auto result = l::PoliticalReply(s, remaining, trace, timing, nullptr, options);
  Expect(s.Serialize() == before && trace.advances <= options.budget, "probe mutated its root");
  if (!result.line.empty()) {
    d::DuelState copy(s);
    int choices = 0;
    for (auto a : result.line) {
      Expect(copy.CurrentPlayer() == s.CurrentPlayer(), "wrong proving seat");
      choices += copy.LegalActionList().size() > 1;
      copy.ApplyAction(a);
    }
    Expect(copy.IsTerminal() && copy.Terminal().reason == d::TerminalReason::kPolitical &&
           copy.Returns()[s.CurrentPlayer()] == 1 && choices == result.choices &&
           choices <= remaining && trace.status == l::ReplyStatus::kPolitical,
           "false political reply");
  }
  return result;
}

void CheckLine(const d::DuelState& s, int required, std::vector<Action> line) {
  for (int b = 1; b <= 4; ++b) {
    l::ReplyTrace trace, full;
    const auto result = Probe(s, b, trace);
    const auto slow = Probe(s, b, full, {100000, false, false});
    Expect(full.status != l::ReplyStatus::kLimit &&
           slow.line.empty() == result.line.empty(), "pruning changed reachability");
    Expect(result.line == (b < required ? std::vector<Action>{} : line),
           "wrong line or depth");
  }
}

void CheckSenators(const Game& game, Player p) {
  const Cubes five{1, 1, 1, 1, 1, 0};
  l::ReplyTrace unpaid;
  auto costly = Senate(game, p, 79, five);
  costly.SetCoins(p, 0).SetPlacement({d::MaterialKind::kBuilding, 80},
      {d::Zone::kPlayerArea, 80, static_cast<std::int8_t>(p), d::kKnownToBoth, owned});
  Expect(Probe(*costly.Build(), 4, unpaid).line.empty() &&
         unpaid.status == l::ReplyStatus::kNoSenator, "unaffordable senator");
  CheckLine(*costly.SetCoins(p, 1).Build(), 2, {96, 3822});
  // Decree 16 promises another turn, not a second recruitment in this line.
  CheckLine(*Senate(game, p, 82, {0,0,1,1,1,1}, 0, 16).Build(), 5, {});
  CheckLine(*Senate(game, p, 79, five).Build(), 2, {96, 3822});
  CheckLine(*Senate(game, p, 76, {1,1,0,0,1,1}, 2).Build(), 3, {93,3819,3820});
  CheckLine(*Senate(game, p, 76, {1,1,0,0,1,1}, 0, 12).Build(), 3, {93,3819,3820});
  CheckLine(*Senate(game, p, 76, {1,1,0,0,1,1}, 1).Build(), 5, {});
  CheckLine(*Senate(game, p, 74, {1,1,0,1,1,1}, 2).Build(), 3, {91,3818,3825});
  CheckLine(*Senate(game, p, 74, {1,1,1,0,1,1}, 4).Build(), 4, {91,3818,3825,3827});
  CheckLine(*Senate(game, p, 74, {1,1,1,1,7,1}).SetSenate(1-p,{0,0,0,0,0,1},11)
                 .Build(), 2, {91,3831});
  CheckLine(*Senate(game, p, 82, {1,1,1,1,7,1}).SetSenate(1-p,{0,0,0,0,0,1},11)
                 .Build(), 5, {});
  CheckLine(*Senate(game, p, 74, five, 4).Build(), 5, {});
  CheckLine(*Senate(game, p, 79, five, 0, 9, 8).Build(), 5, {});
  CheckLine(*Senate(game, p, 79, five, 0, 9, 5).Build(), 5, {});
  CheckLine(*Senate(game, p, 79, five, 0, 9).Build(), 2, {96,3822});
  auto short_line = Senate(game, p, 74, five, 4);
  short_line.SetPlacement({d::MaterialKind::kBuilding, 82}, Draft(1505));
  CheckLine(*short_line.Build(), 2, {99,2325,3822});
  short_line.SetPlacement({d::MaterialKind::kConspiracy, 1},
      {d::Zone::kDeck, 1, -1, d::kKnownToBoth, 0});
  const auto s = short_line.Build();
  CheckLine(*s, 3, {99,2325,3822});
  l::ReplyTrace ok, limited, exact;
  const auto line = Probe(*s, 4, ok);
  Expect(ok.advances < 30, "short reply starved by deep tree");
  Expect(Probe(*s, 4, limited, {ok.advances-1}).line.empty() &&
         limited.status == l::ReplyStatus::kLimit, "must stop before next advance");
  Expect(Probe(*s, 4, exact, {ok.advances}).line == line.line, "lost last advance");
  l::ReplyTrace hidden;
  short_line.SetPlacement({d::MaterialKind::kDecree, 6},
      {d::Zone::kBoard, 61, -1, d::kKnownToNone, 0});
  Expect(Probe(*short_line.Build(), 4, hidden).line.empty() &&
         hidden.status == l::ReplyStatus::kHiddenDecree, "used hidden decree");
  l::ReplyTrace deficit;
  Expect(Probe(*Senate(game,p,79,{0,0,0,0,1,1},4).Build(),4,deficit).line.empty() &&
         deficit.status == l::ReplyStatus::kDeficit, "impossible deficit");
}

void CheckCaching(const Game& game, Player p) {
  auto builder = Senate(game, p, 74, {1,1,1,1,1,0}, 4);
  auto dead = builder.Build();
  const auto altered = builder.SetCoins(p, 90).Build();
  l::ReplyTrace exhausted;
  const auto no = Probe(*dead, 4, exhausted);
  Expect(no.line.empty() && exhausted.status == l::ReplyStatus::kExhausted &&
         exhausted.checked == 4 && exhausted.merged > 0, "missing pure transposition");
  l::ReplyCache cache;
  cache.Store(*dead, 1, 0, exhausted, no);
  l::ReplyTrace reused, collision;
  Expect(cache.Find(*dead,1,2,reused) && reused.cached_trial == 0 &&
         reused.advances == 0 && !cache.Find(*altered,1,2,collision),
         "cache missed shallower negative or accepted a hash collision");
  auto live = Senate(game, p, 74, {1,1,1,0,1,1}, 4).Build();
  l::ReplyTrace hit, shallow, miss;
  const auto proof = Probe(*live, 4, hit);
  Expect(proof.choices == 4, "unexpected proof depth");
  l::ReplyCache separate;
  const auto incomplete = Probe(*live, 3, shallow);
  separate.Store(*live, 2, 1, shallow, incomplete);
  Expect(!separate.Find(*live,2,4,miss), "shallow miss reused deeper");
  separate.Store(*live, 2, 3, hit, proof);
  Expect(separate.Find(*live,2,4,miss)->line == proof.line &&
         separate.Find(*live,2,3,miss)->line.empty() &&
         !cache.Find(*live,2,4,miss), "proof reused at wrong depth or root");
  l::ReplyTrace last, limit;
  last.advances = 256 - hit.advances;
  limit.advances = last.advances + 1;
  Expect(Probe(*live, 4, last).line == proof.line && last.advances == 256,
         "advance 256 must count");
  const auto unknown = Probe(*live, 4, limit);
  Expect(limit.status == l::ReplyStatus::kLimit && limit.advances == 256,
         "attempted advance 257");
  cache.Store(*live, 2, 4, limit, unknown);
  Expect(!cache.Find(*live,2,4,miss), "cached a cutoff as an exhaustive failure");
}

void SameSearch(l::Decision left, l::Decision right) {
  for (auto* d : {&left, &right}) {
    for (auto& trial : d->trials) trial.reply = {};
  }
  Expect(left.action == right.action && left.root.visits == right.root.visits &&
         left.root.sums == right.root.sums && left.target == right.target &&
         left.trials == right.trials && left.belief == right.belief,
         "changed search beyond the probe");
}

void CheckIntegrated(const Game& game, Player p) {
  auto b = Senate(game, p, 79, {0,0,0,0,0,0});
  // Keep the five-choice search in this age. This conditioned fixture
  // intentionally does not construct the next age's private offers.
  for (std::int16_t i = 4; i <= 7; ++i) {
    b.SetPlacement({d::MaterialKind::kBuilding, i}, Draft(1505 + 2*(i-4)));
  }
  const auto quiet = b.Build();
  SameSearch(Run(*quiet), Run(*quiet, -1, l::ReplyMode::kOn));
  auto state = b.SetSenate(1-p, {1,1,1,1,1,0}, 7).Build();
  // Always include discarding 79 among the candidates. The remaining
  // candidates leave it available to an opponent assigning it logit -80.
  const auto enabled = Run(*state, 96, l::ReplyMode::kOn, 187);
  SameSearch(enabled, Run(*state, 96, l::ReplyMode::kUncached, 187));
  int hits = 0, reused = 0;
  l::Scores sums(enabled.root.legal.size());
  for (const auto& t : enabled.trials) {
    const auto i = std::find(enabled.root.legal.begin(), enabled.root.legal.end(),
                             t.actions[0]) - enabled.root.legal.begin();
    sums.at(i) += t.from == p ? t.result : -t.result;
    if (t.stop == l::Stop::kPoliticalReply) {
      ++hits;
      reused += t.reply.cached_trial >= 0;
      Expect(t.from == 1-p && t.result == 1 && t.depth == 3 &&
             t.actions.size() == 3 && t.actions[1] == 96 && t.actions[2] == 3822 &&
             t.reply.offset == 1 && t.reply.depth == 1 &&
             (t.reply.cached_trial < 0 || t.reply.advances == 0),
             "wrong reply path or backup");
    }
  }
  Expect(enabled.root.count == 16 && sums == enabled.root.sums &&
         hits > 0 && hits < 16 && reused > 0, "missing cached terminal or double count");
  // The only unknowns are the two permutations of these two slots.
  for (const auto kind : {d::MaterialKind::kBuilding, d::MaterialKind::kDivinity,
                          d::MaterialKind::kConspiracy}) {
    auto pair = b;
    const auto other = static_cast<std::int8_t>(1-p);
    d::MaterialPlacement x{d::Zone::kDeck, 1, -1, d::kKnownToNone, 0};
    d::MaterialPlacement y{d::Zone::kDeck, 2, -1, d::kKnownToNone, 0};
    if (kind == d::MaterialKind::kDivinity) {
      x = {d::Zone::kPantheon, 1, -1, d::KnownToPlayer(other), 0};
      y.position = 11;
      pair.AppendVisibleEvent(p, {d::VisibleEventKind::kPrivateActionOccurred,
          other, open_spiel::kInvalidAction, d::kNoMaterialIndex, d::Zone::kPantheon, 1});
    }
    if (kind == d::MaterialKind::kConspiracy) {
      x = {d::Zone::kPlayerArea, 1, other, d::KnownToPlayer(other), 0};
    }
    const std::int16_t i = kind == d::MaterialKind::kBuilding ? 2 : 1;
    const std::int16_t j = i+1;
    auto a = pair.SetPlacement({kind,i},x).SetPlacement({kind,j},y).Build();
    auto c = pair.SetPlacement({kind,i},y).SetPlacement({kind,j},x).Build();
    Expect(l::SameNode(*a,*c) && d::DuelBeliefSampler().Sample(*a,p).size() == 2,
           "incomplete conditioned worlds");
    const auto first = Run(*a, 96, l::ReplyMode::kOn);
    const auto second = Run(*c, 96, l::ReplyMode::kOn);
    Expect(first.trials == second.trials, "hidden assignment changed reply trace");
    SameSearch(first, second);
  }
}

// Independently reachable pairs. These witnesses do not enumerate every
// hidden history compatible with a real game.
void ReplayPairs(const Game& game, const test::DuelSubgameFixture& fixture) {
  for (const auto& pair : fixture.counterfactuals) {
    Compare(*test::ReplayFixtureWorld(game, pair.provenance[0]),
            *test::ReplayFixtureWorld(game, pair.provenance[1]));
  }
}

}  // namespace

int main() {
  const auto game = open_spiel::LoadGame("seven_wonders_duel");
  CheckMath();
  for (Player p : {0, 1}) {
    std::cout << "tactics, seat " << p << std::endl;
    CheckTactics(game, p);
    CheckReply(game, p);
    CheckCaching(game, p);
    CheckIntegrated(game, p);
    CheckSenators(game, p);
    for (const auto kind : {d::MaterialKind::kBuilding,
                            d::MaterialKind::kConspiracy,
                            d::MaterialKind::kDivinity}) {
      std::cout << "two worlds, kind " << static_cast<int>(kind) << std::endl;
      Conditioned(game, p, kind);
    }
  }
  ReplayPairs(game, test::BuildAgeThreeHiddenBuildingFixture(game));
  ReplayPairs(game, test::BuildPrivateConspiracyFixture(game));
  ReplayPairs(game, test::BuildPantheonPrivateSelectionFixture(game));
  std::cout << "ladder search checks passed\n";
}
