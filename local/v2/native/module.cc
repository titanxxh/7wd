// CPU-only engine module for the local table's V2 u81 opponents.
//
// Replays a serve request, encodes actor-visible views and runs the frozen
// Phase 3b-3 decision rule: Gumbel-32, Gumbel-64 (kVariants) or bare sampling.
// The network is a Python callback, so this module has no Torch or CUDA code.
//
// The request contract (ConsumeChance, Rebuild, Handle) follows
// cpp/evaluation/duel_evaluation_runner.cc, which must stay unchanged and
// keeps these functions private to its own translation unit.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "cpp/evaluation/protocol.h"
#include "cpp/game/seven_wonders_duel.h"
#include "cpp/testing/duel_subgame_fixtures.h"
#include "fast_search.h"
#include "open_spiel/spiel.h"

namespace {

namespace py = pybind11;
namespace game = open_spiel::seven_wonders_duel;
namespace engine = game::engine16;
namespace protocol = ::duel::evaluation;
namespace testing = game::testing;
using Json = nlohmann::json;
using GamePtr = std::shared_ptr<const open_spiel::Game>;

// Phase 3b-2 sampling stream (school.cc): the word depends only on what the
// acting player knows, never on the root seed or the hidden world.
constexpr std::uint64_t kSamplingSeed = 20261216ULL;
constexpr int kEngineTier = 4;

// `c_scale` weighs the search values against the logits in every node of the
// tree. The network was trained with 0.10; Phase 3b-3 plays stronger with 0.45.
// Bare never searches, so its geometry and scale are unused.
struct Variant {
  std::string_view name;
  bool search;
  engine::Config geometry;
  double c_scale;
};
constexpr std::array<Variant, 3> kVariants{{
    {"g32", true, {32, 8, 7}, 0.45},
    {"g64", true, {64, 8, 9}, 0.45},
    {"bare", false, {32, 8, 7}, 0.10},
}};

const Variant& FindVariant(std::string_view name) {
  for (const Variant& variant : kVariants) {
    if (variant.name == name) return variant;
  }
  throw std::invalid_argument("search variant must be g32, g64 or bare");
}

class WorkerError final : public std::runtime_error {
 public:
  WorkerError(std::string code, std::string message)
      : std::runtime_error(std::move(message)), code(std::move(code)) {}

  std::string code;
};

std::uint64_t ReadUnsigned(const Json& request, const char* field) {
  if (!request.contains(field) || !request.at(field).is_number_unsigned()) {
    throw WorkerError(
        "invalid_request",
        std::string(field) + " must be an unsigned integer");
  }
  return request.at(field).get<std::uint64_t>();
}

game::MaterialKind MaterialKindForDeck(std::string_view deck) {
  if (deck == "wonder") return game::MaterialKind::kWonder;
  if (deck == "building") return game::MaterialKind::kBuilding;
  if (deck == "progress_token") return game::MaterialKind::kProgress;
  if (deck == "divinity") return game::MaterialKind::kDivinity;
  if (deck == "conspiracy") return game::MaterialKind::kConspiracy;
  if (deck == "decree") return game::MaterialKind::kDecree;
  if (deck == "mythology_token") return game::MaterialKind::kMythology;
  if (deck == "offering_token") return game::MaterialKind::kOffering;
  throw WorkerError("replay_mismatch", "unknown chance deck");
}

std::vector<game::MaterialIndex> MaterialIndexes(const Json& ids,
                                                 game::MaterialKind kind) {
  if (!ids.is_array()) {
    throw WorkerError("replay_mismatch", "chance materials must be an array");
  }
  std::vector<game::MaterialIndex> result;
  result.reserve(ids.size());
  for (const Json& id : ids) {
    if (!id.is_number_integer()) {
      throw WorkerError("replay_mismatch",
                        "chance material ID must be an integer");
    }
    const std::int64_t value = id.get<std::int64_t>();
    const auto index = value < 1 || value > 32767
        ? std::nullopt
        : game::ToMaterialIndex({kind, static_cast<std::int16_t>(value)});
    if (!index) {
      throw WorkerError("replay_mismatch",
                        "chance material ID is out of range");
    }
    result.push_back(*index);
  }
  return result;
}

void ConsumeChance(game::DuelState& state, const Json& event) {
  const auto descriptor = state.CurrentChanceDescriptor();
  if (!descriptor || !event.is_object() ||
      event.value("operation", "") != "shuffle") {
    throw WorkerError("replay_mismatch",
                      "chance event does not match a shuffle node");
  }
  const std::uint64_t scope = ReadUnsigned(event, "semantic_scope_id");
  const std::uint64_t invocation = ReadUnsigned(event, "invocation_index");
  if (scope >= game::kChanceScopeCount ||
      scope != static_cast<std::size_t>(descriptor->scope) ||
      invocation != descriptor->invocation_index) {
    throw WorkerError("replay_mismatch",
                      "chance scope or invocation does not match");
  }
  const auto& definition = game::ChanceScopeRegistry()[scope];
  const Json& event_scope = event.at("scope");
  if (!event_scope.is_object() ||
      event_scope.value("deck", "") != definition.deck ||
      event_scope.value("location", "") != definition.location ||
      event_scope.value("reason", "") != definition.reason) {
    throw WorkerError("replay_mismatch",
                      "chance scope definition does not match");
  }
  const game::MaterialKind kind = MaterialKindForDeck(definition.deck);
  std::vector<game::MaterialIndex> candidates =
      MaterialIndexes(event.at("candidates"), kind);
  std::sort(candidates.begin(), candidates.end());
  if (candidates != descriptor->sorted_material_ids) {
    throw WorkerError("replay_mismatch", "chance candidates do not match");
  }
  const std::vector<game::MaterialIndex> outcome =
      MaterialIndexes(event.at("outcome"), kind);
  std::vector<game::MaterialIndex> sorted_outcome = outcome;
  std::sort(sorted_outcome.begin(), sorted_outcome.end());
  if (sorted_outcome != candidates) {
    throw WorkerError("replay_mismatch",
                      "chance outcome is not a candidate permutation");
  }
  for (std::size_t index = 0; index + 1 < outcome.size(); ++index) {
    const auto current = state.CurrentChanceDescriptor();
    if (!current) {
      throw WorkerError("replay_mismatch", "chance ended before its outcome");
    }
    const auto found = std::find(current->sorted_material_ids.begin(),
                                 current->sorted_material_ids.end(),
                                 outcome[index]);
    if (found == current->sorted_material_ids.end()) {
      throw WorkerError("replay_mismatch",
                        "chance outcome is no longer available");
    }
    state.ApplyAction(found - current->sorted_material_ids.begin());
  }
}

std::unique_ptr<game::DuelState> Rebuild(const Json& request,
                                         const GamePtr& duel, int ai_seat,
                                         std::uint64_t& ai_decision_count) {
  if (!request.is_object() || request.contains("snapshot") ||
      request.value("game_action_registry_version", -1) !=
          game::kGameActionRegistryVersion ||
      request.value("game_action_registry_sha256", "") !=
          game::kGameActionRegistrySha256 ||
      request.value("chance_scope_registry_version", -1) !=
          game::kChanceScopeRegistryVersion ||
      request.value("chance_scope_registry_sha256", "") !=
          game::kChanceScopeRegistrySha256 ||
      !request.contains("chance_tape") ||
      !request.at("chance_tape").is_array() ||
      !request.contains("history") || !request.at("history").is_array()) {
    throw WorkerError("invalid_request",
                      "request contract or registry does not match");
  }
  auto state = std::make_unique<game::DuelState>(duel);
  ai_decision_count = 0;
  const Json& tape = request.at("chance_tape");
  std::size_t chance_cursor = 0;
  const auto consume_pending_chance = [&] {
    while (state->IsChanceNode()) {
      if (chance_cursor >= tape.size()) {
        throw WorkerError("replay_mismatch",
                          "chance tape ended before a player node");
      }
      ConsumeChance(*state, tape.at(chance_cursor++));
    }
  };
  for (const Json& item : request.at("history")) {
    consume_pending_chance();
    if (!item.is_string() || state->IsTerminal()) {
      throw WorkerError("replay_mismatch",
                        "canonical history exceeds the game state");
    }
    const std::string canonical = item.get<std::string>();
    const int actor = state->CurrentPlayer();
    if (actor == ai_seat) ++ai_decision_count;
    const std::vector<open_spiel::Action> legal = state->LegalActions();
    const auto found = std::find_if(
        legal.begin(), legal.end(), [&](open_spiel::Action action) {
          return state->ActionToString(actor, action) == canonical;
        });
    if (found == legal.end()) {
      throw WorkerError("replay_mismatch",
                        "canonical history contains an illegal action");
    }
    state->ApplyAction(*found);
  }
  consume_pending_chance();
  if (chance_cursor != tape.size()) {
    throw WorkerError("replay_mismatch",
                      "chance tape contains unused events");
  }
  return state;
}

template <class T, class Source>
py::array_t<T> Array(const Source& source, std::vector<py::ssize_t> shape) {
  py::array_t<T> result(std::move(shape));
  if (sizeof(source) != static_cast<std::size_t>(result.nbytes())) {
    throw std::logic_error("structured view layout");
  }
  std::memcpy(result.mutable_data(), source.data(), sizeof(source));
  return result;
}

// One view as the batch-of-one tensor pack that Light.graph_state and
// Light.by_action read.
py::dict Pack(const arch::View& view) {
  const py::ssize_t count = view.actions.size();
  const auto column = [&](arch::I arch::Candidate::*field) {
    py::array_t<arch::I> values({py::ssize_t{1}, count});
    for (py::ssize_t i = 0; i < count; ++i) {
      values.mutable_at(0, i) = view.actions[i].*field;
    }
    return values;
  };
  py::array_t<float> features({py::ssize_t{1}, count, py::ssize_t{24}});
  for (py::ssize_t i = 0; i < count; ++i) {
    const auto& source = view.actions[i].action_feats;
    std::memcpy(features.mutable_data(0, i, 0), source.data(), sizeof(source));
  }
  py::dict pack;
  pack["global_cont"] = Array<float>(view.global_cont, {1, 156});
  pack["global_cat"] = Array<arch::I>(view.global_cat, {1, 8});
  pack["entity_feats"] = Array<float>(view.entity_feats, {1, 64, 48});
  pack["entity_valid"] = Array<bool>(view.entity_valid, {1, 64});
  pack["material_ids"] = Array<arch::I>(view.material_ids, {1, 64});
  pack["decree_ids"] = Array<arch::I>(view.decree_ids, {1, 64, 2});
  pack["edge_type"] = Array<std::int8_t>(view.edge_type, {1, 64, 64});
  pack["legal_ids"] = column(&arch::Candidate::legal_id);
  pack["kind"] = column(&arch::Candidate::kind);
  pack["arg1_ref"] = column(&arch::Candidate::arg1_ref);
  pack["arg2_ref"] = column(&arch::Candidate::arg2_ref);
  pack["arg1_ctx"] = column(&arch::Candidate::arg1_ctx);
  pack["arg2_ctx"] = column(&arch::Candidate::arg2_ctx);
  pack["param_code"] = column(&arch::Candidate::param_code);
  pack["action_feats"] = std::move(features);
  return pack;
}

class Engine {
 public:
  // `evaluate` maps one tensor pack to (raw logits in legal order, value).
  // `audit` turns on the frozen engine's strict checks and compares every
  // encoded view with the information-state encoder; it is for check runs.
  Engine(const std::string& variant, std::uint64_t policy_id,
         std::string policy_hash, std::string policy_token,
         py::function evaluate, bool audit)
      : search_(FindVariant(variant).search),
        policy_id_(policy_id),
        policy_hash_(std::move(policy_hash)),
        policy_token_(std::move(policy_token)),
        evaluate_(std::move(evaluate)),
        audit_(audit),
        switches_{FindVariant(variant).geometry, kEngineTier, audit,
                  FindVariant(variant).c_scale},
        game_(open_spiel::LoadGame("seven_wonders_duel")) {
    if (switches_.geometry !=
        engine::Config::Get(switches_.geometry.budget)) {
      throw std::logic_error("search geometry differs from the frozen engine");
    }
  }

  std::string Ready() const {
    Json ready = Identity();
    ready["ok"] = true;
    ready["type"] = "ready";
    return ready.dump();
  }

  // Answers one serve line. Never throws for a bad request.
  std::string Handle(const std::string& line) {
    Json request_id = nullptr;
    const auto failure = [&](const std::string& code, const char* message) {
      return Json{{"ok", false},
                  {"request_id", request_id},
                  {"error", {{"code", code}, {"message", message}}}}
          .dump(-1, ' ', false, Json::error_handler_t::replace);
    };
    try {
      const Json request = Json::parse(line);
      if (request.is_object() && request.contains("request_id")) {
        request_id = request.at("request_id");
      }
      return Decide(request).dump();
    } catch (const WorkerError& error) {
      return failure(error.code, error.what());
    } catch (const Json::exception& error) {
      return failure("invalid_request", error.what());
    } catch (const std::exception& error) {
      return failure("internal_error", error.what());
    }
  }

  // Replays raw OpenSpiel actions (chance included) and reports the complete
  // decision, for comparison with the frozen Phase 3b-3 engine.
  py::dict Inspect(const std::vector<open_spiel::Action>& moves) {
    game::DuelState state(game_);
    for (open_spiel::Action action : moves) {
      const auto legal = state.LegalActions();
      if (std::find(legal.begin(), legal.end(), action) == legal.end()) {
        throw std::invalid_argument("illegal action in the inspected history");
      }
      state.ApplyAction(action);
    }
    engine::Metrics metrics;
    const auto decision = Run(state, metrics);
    py::dict result;
    result["player"] = decision.root.player;
    result["action"] = decision.action;
    result["legal"] = decision.root.legal;
    result["logits"] = decision.root.logits;
    result["value"] = decision.root.value;
    result["word"] = decision.word;
    result["knowledge"] = decision.knowledge;
    result["belief"] = decision.belief;
    result["pi"] = decision.target;
    result["visits"] = decision.root.visits;
    result["sums"] = decision.root.sums;
    result["wins"] = decision.wins;
    result["trials"] = decision.trials.size();
    result["c_scale"] = decision.root.c_scale;
    result["evaluations"] = evaluations_;
    return result;
  }

  std::string InformationBoundary() {
    const std::vector<testing::DuelSubgameFixture> fixtures{
        testing::BuildAgeThreeHiddenBuildingFixture(game_),
        testing::BuildPrivateConspiracyFixture(game_),
        testing::BuildPantheonPrivateSelectionFixture(game_),
        testing::BuildAgoraSenateEndgameFixture(game_),
    };
    Json pairs = Json::array();
    for (const auto& fixture : fixtures) {
      for (const auto& pair : fixture.counterfactuals) {
        const auto left =
            testing::ReplayFixtureWorld(game_, pair.provenance[0]);
        const auto right =
            testing::ReplayFixtureWorld(game_, pair.provenance[1]);
        if (left->CurrentPlayer() != pair.viewer ||
            right->CurrentPlayer() != pair.viewer ||
            left->InformationStateString(pair.viewer) !=
                right->InformationStateString(pair.viewer) ||
            left->InformationStateTensor(pair.viewer) !=
                right->InformationStateTensor(pair.viewer) ||
            left->LegalActions() != right->LegalActions()) {
          throw std::runtime_error(fixture.name +
                                   " counterfactual policy input differs");
        }
        engine::Metrics metrics;
        const auto first = Run(*left, metrics);
        const auto second = Run(*right, metrics);
        // The whole decision must match, not only the sampled action.
        if (first.action != second.action || first.word != second.word ||
            first.root.logits != second.root.logits ||
            first.root.value != second.root.value ||
            first.target != second.target || first.trials != second.trials) {
          throw std::runtime_error(fixture.name +
                                   " counterfactual policy decision differs");
        }
        pairs.push_back({{"fixture", fixture.name},
                         {"hidden_axis", pair.hidden_axis},
                         {"viewer", pair.viewer},
                         {"legal_action_count", first.root.legal.size()},
                         {"simulations", first.root.count},
                         {"left_action", first.action},
                         {"right_action", second.action}});
      }
    }
    Json result = Identity();
    result["ok"] = true;
    result["pairs"] = std::move(pairs);
    return result.dump();
  }

  // Check-only: answers one serve request that must batch a construction with
  // its Decree payment, then makes the same two decisions one at a time, as a
  // ladder game does. The request must come from a real game: the runner's
  // synthetic position has no cards left to search after the construction.
  std::string AtomicPayment(const std::string& line) {
    const Json request = Json::parse(line);
    const Json response = Decide(request);
    const int seat = request.at("ai_seat").get<int>();
    std::uint64_t ai_decision_count = 0;
    const auto state = Rebuild(request, game_, seat, ai_decision_count);
    engine::Metrics metrics;
    Json ladder = Json::array({Run(*state, metrics).action});
    state->ApplyAction(ladder.at(0).get<open_spiel::Action>());
    if (!state->IsTerminal() && state->CurrentPlayer() == seat) {
      ladder.push_back(Run(*state, metrics).action);
    }
    Json result = Identity();
    result["ladder_agrees"] = response.at("action_ids") == ladder;
    result["ok"] = ladder.size() == 2 && result.at("ladder_agrees") == true;
    result["action_ids"] = response.at("action_ids");
    result["canonical_actions"] = response.at("canonical_actions");
    result["ladder_action_ids"] = std::move(ladder);
    return result.dump();
  }

 private:
  struct Choice {
    Json action_ids = Json::array();
    Json canonical_actions = Json::array();
  };

  Json Identity() const {
    return {{"policy_id", std::to_string(policy_id_)},
            {"policy_hash", policy_hash_},
            {"policy_token", policy_token_}};
  }

  std::pair<std::vector<float>, float> Evaluate(const game::DuelState& state) {
    const arch::View view = arch::direct::Projection::Encode(state);
    const auto& legal = state.LegalActionList();
    if (view.actions.size() != legal.size() ||
        !std::equal(legal.begin(), legal.end(), view.actions.begin(),
                    [](open_spiel::Action action, const arch::Candidate& c) {
                      return action == c.legal_id;
                    })) {
      throw std::logic_error("encoded candidates differ from legal actions");
    }
    if (audit_) {
      std::array<float, 18134> information;
      state.InformationStateTensor(state.CurrentPlayer(),
                                   absl::MakeSpan(information));
      const std::vector<std::int32_t> ids(legal.begin(), legal.end());
      arch::direct::Compare(view, arch::EncodeStructuredView(information, ids));
    }
    ++evaluations_;
    return evaluate_(Pack(view))
        .cast<std::pair<std::vector<float>, float>>();
  }

  // One decision of the frozen rule. Bare is the same search object with the
  // tree disabled: a sample from the softmax over legal logits.
  engine::Decision Run(const game::DuelState& state,
                       engine::Metrics& metrics) {
    const int player = state.CurrentPlayer();
    const std::uint64_t word = protocol::PolicyWord(
        game::KnowledgeHash(state, player), player, kSamplingSeed, 0);
    evaluations_ = 0;
    engine::Search search(state, word, search_, audit_, false, metrics,
                          switches_, scratch_,
                          search_ ? game::ladder::ReplyMode::kOn
                                  : game::ladder::ReplyMode::kOff);
    for (;;) {
      const auto [logits, value] = Evaluate(search.Request());
      if (search.Predict(logits, value)) return search.Result();
    }
  }

  // Advances `state` past the first action. A Decree payment that follows is
  // answered in the same response, because the table commits both together.
  Choice Choose(game::DuelState& state) {
    const int seat = state.CurrentPlayer();
    Choice choice;
    engine::Metrics metrics;
    const auto add = [&] {
      const open_spiel::Action action = Run(state, metrics).action;
      choice.action_ids.push_back(action);
      choice.canonical_actions.push_back(state.ActionToString(seat, action));
      return action;
    };
    state.ApplyAction(add());
    if (!state.IsTerminal() && state.CurrentPlayer() == seat) {
      const std::vector<open_spiel::Action> legal = state.LegalActions();
      if (!legal.empty() &&
          std::all_of(legal.begin(), legal.end(), [](open_spiel::Action item) {
            return game::DecodePaymentAction(item).has_value();
          })) {
        add();
      }
    }
    return choice;
  }

  Json Decide(const Json& request) {
    if (!request.contains("request_id") ||
        !request.at("request_id").is_string() ||
        request.at("request_id").get_ref<const std::string&>().empty()) {
      throw WorkerError("invalid_request",
                        "request_id must be a non-empty string");
    }
    const std::uint64_t root_seed = ReadUnsigned(request, "root_seed");
    if (root_seed < 1 || root_seed > 2147483646) {
      throw WorkerError("invalid_request", "root_seed is out of range");
    }
    const std::uint64_t seat = ReadUnsigned(request, "ai_seat");
    if (seat > 1) {
      throw WorkerError("invalid_request", "ai_seat is out of range");
    }
    for (const char* flag : {"validate_only", "include_legal_actions"}) {
      if (request.contains(flag) && !request.at(flag).is_boolean()) {
        throw WorkerError("invalid_request",
                          std::string(flag) + " must be a boolean");
      }
    }
    std::uint64_t ai_decision_count = 0;
    const std::unique_ptr<game::DuelState> state =
        Rebuild(request, game_, static_cast<int>(seat), ai_decision_count);
    if (ReadUnsigned(request, "decision_index") != ai_decision_count) {
      throw WorkerError("replay_mismatch",
                        "AI decision index does not match replay history");
    }
    Json response = Identity();
    response["ok"] = true;
    response["request_id"] = request.at("request_id");
    if (request.value("validate_only", false)) {
      response["validation"] = {
          {"terminal", state->IsTerminal()},
          {"actor", state->IsTerminal() ? Json(nullptr)
                                        : Json(state->CurrentPlayer())},
          {"ai_decision_count", ai_decision_count},
          {"history_size", request.at("history").size()},
          {"chance_cursor", request.at("chance_tape").size()}};
      return response;
    }
    if (state->IsTerminal() ||
        state->CurrentPlayer() != static_cast<int>(seat)) {
      throw WorkerError("not_ai_turn",
                        "rebuilt state is not an AI player node");
    }
    const std::vector<open_spiel::Action> legal = state->LegalActions();
    if (request.value("include_legal_actions", false)) {
      Json names = Json::array();
      for (open_spiel::Action action : legal) {
        names.push_back(state->ActionToString(seat, action));
      }
      response["legal_actions"] = std::move(names);
    }
    Choice choice;
    try {
      choice = Choose(*state);
    } catch (const std::exception& error) {
      throw WorkerError("policy_failed", error.what());
    }
    response["action_id"] = choice.action_ids.at(0);
    response["canonical_action"] = choice.canonical_actions.at(0);
    response["action_ids"] = std::move(choice.action_ids);
    response["canonical_actions"] = std::move(choice.canonical_actions);
    response["legal_action_count"] = legal.size();
    response["chance_cursor"] = request.at("chance_tape").size();
    response["history_size"] = request.at("history").size();
    return response;
  }

  const bool search_;
  const std::uint64_t policy_id_;
  const std::string policy_hash_;
  const std::string policy_token_;
  const py::function evaluate_;
  const bool audit_;
  const engine::Switches switches_;
  const GamePtr game_;
  game::DuelState::ChildBuffer scratch_;
  int evaluations_ = 0;
};

}  // namespace

PYBIND11_MODULE(duel_v2_engine, module) {
  module.def("structured_materials", [] {
    return Array<float>(arch::StaticMaterials(), {184, 24});
  });
  py::class_<Engine>(module, "Engine", py::module_local())
      .def(py::init<const std::string&, std::uint64_t, std::string,
                    std::string, py::function, bool>(),
           py::arg("variant"), py::arg("policy_id"), py::arg("policy_hash"),
           py::arg("policy_token"), py::arg("evaluate"),
           py::arg("audit") = false)
      .def("ready", &Engine::Ready)
      .def("handle", &Engine::Handle)
      .def("inspect", &Engine::Inspect)
      .def("information_boundary", &Engine::InformationBoundary)
      .def("atomic_payment", &Engine::AtomicPayment);
}
