#include "cpp/game/seven_wonders_duel.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "open_spiel/observer.h"
#include "open_spiel/spiel_utils.h"

namespace open_spiel::seven_wonders_duel {
namespace {

using Json = nlohmann::json;

constexpr std::array<std::size_t, generated::kMaterialKindCount>
    kMaterialOffsets{{0, 16, 107, 122, 138, 154, 170, 180}};

const GameType kGameType{
    "seven_wonders_duel",
    "7 Wonders Duel",
    GameType::Dynamics::kSequential,
    GameType::ChanceMode::kExplicitStochastic,
    GameType::Information::kImperfectInformation,
    GameType::Utility::kZeroSum,
    GameType::RewardModel::kTerminal,
    2,
    2,
    true,
    true,
    true,
    true,
    {}};

struct ProjectedPlacement {
  std::uint16_t material = 0;
  Zone zone = Zone::kBox;
  std::int16_t position = 0;
  std::int8_t owner = -1;
  MaterialFlags flags = 0;

  friend bool operator<(const ProjectedPlacement& left,
                        const ProjectedPlacement& right) {
    return std::tie(left.zone, left.owner, left.position, left.flags,
                    left.material) <
           std::tie(right.zone, right.owner, right.position, right.flags,
                    right.material);
  }
};

void CheckPlayer(Player player) {
  SPIEL_CHECK_GE(player, 0);
  SPIEL_CHECK_LT(player, 2);
}

void RequireObjectKeys(
    const Json& json,
    std::initializer_list<std::string_view> expected_keys) {
  if (!json.is_object() || json.size() != expected_keys.size()) {
    SpielFatalError("Invalid 7 Wonders Duel object shape");
  }
  for (std::string_view key : expected_keys) {
    if (!json.contains(std::string(key))) {
      SpielFatalError("Missing 7 Wonders Duel state field");
    }
  }
}

void RequireArraySize(const Json& json, std::size_t expected_size) {
  if (!json.is_array() || json.size() != expected_size) {
    SpielFatalError("Invalid 7 Wonders Duel array shape");
  }
}

std::int64_t ReadInteger(const Json& json, std::int64_t minimum,
                         std::int64_t maximum) {
  if (json.is_number_unsigned()) {
    std::uint64_t value;
    try {
      value = json.get<std::uint64_t>();
    } catch (const nlohmann::json::exception&) {
      SpielFatalError("7 Wonders Duel integer is out of range");
    }
    if ((minimum > 0 && value < static_cast<std::uint64_t>(minimum)) ||
        maximum < 0 || value > static_cast<std::uint64_t>(maximum)) {
      SpielFatalError("7 Wonders Duel integer is out of range");
    }
    return static_cast<std::int64_t>(value);
  }
  if (!json.is_number_integer()) {
    SpielFatalError("7 Wonders Duel state field must be an integer");
  }
  std::int64_t value;
  try {
    value = json.get<std::int64_t>();
  } catch (const nlohmann::json::exception&) {
    SpielFatalError("7 Wonders Duel integer is out of range");
  }
  if (value < minimum || value > maximum) {
    SpielFatalError("7 Wonders Duel integer is out of range");
  }
  return value;
}

template <typename Integer>
Integer ReadInteger(const Json& json) {
  return static_cast<Integer>(ReadInteger(
      json, std::numeric_limits<Integer>::lowest(),
      std::numeric_limits<Integer>::max()));
}

std::string ReadString(const Json& json) {
  if (!json.is_string()) {
    SpielFatalError("7 Wonders Duel state field must be a string");
  }
  return json.get<std::string>();
}

bool IsPlayer(Player player) {
  return player == 0 || player == 1;
}

void ValidateNode(const NodeFrame& node) {
  SPIEL_CHECK_GE(static_cast<int>(node.kind), 0);
  SPIEL_CHECK_LT(static_cast<int>(node.kind),
                 static_cast<int>(NodeKind::kCount));
  if (node.kind == NodeKind::kTerminal) {
    SPIEL_CHECK_EQ(node.actor, kTerminalPlayerId);
  } else {
    SPIEL_CHECK_TRUE(IsPlayer(node.actor) || node.actor == kChancePlayerId);
  }
}

void ValidateEvent(const VisibleEvent& event) {
  SPIEL_CHECK_GE(static_cast<int>(event.kind), 0);
  SPIEL_CHECK_LT(static_cast<int>(event.kind),
                 static_cast<int>(VisibleEventKind::kCount));
  switch (event.kind) {
    case VisibleEventKind::kObservedAction:
      SPIEL_CHECK_TRUE(IsPlayer(event.actor));
      SPIEL_CHECK_TRUE(generated::DecodeAction(event.action) != nullptr);
      SPIEL_CHECK_EQ(event.material, kNoMaterialIndex);
      break;
    case VisibleEventKind::kPrivateActionOccurred:
      SPIEL_CHECK_TRUE(IsPlayer(event.actor));
      SPIEL_CHECK_EQ(event.action, kInvalidAction);
      SPIEL_CHECK_EQ(event.material, kNoMaterialIndex);
      break;
    case VisibleEventKind::kMaterialDiscovered:
      SPIEL_CHECK_TRUE(IsPlayer(event.actor) ||
                       event.actor == kChancePlayerId);
      SPIEL_CHECK_EQ(event.action, kInvalidAction);
      SPIEL_CHECK_LT(event.material, generated::kMaterialCount);
      break;
    case VisibleEventKind::kCount:
      SpielFatalError("Invalid visible event kind");
  }
}

void ValidateStateData(const DuelStateData& data) {
  ValidateNode(data.current);
  SPIEL_CHECK_TRUE(data.current.kind == NodeKind::kTerminal);
  for (const NodeFrame& node : data.pending) ValidateNode(node);
  for (const MaterialPlacement& placement : data.materials) {
    SPIEL_CHECK_GE(static_cast<int>(placement.zone), 0);
    SPIEL_CHECK_LT(static_cast<int>(placement.zone),
                   static_cast<int>(Zone::kCount));
    SPIEL_CHECK_GE(placement.owner, -1);
    SPIEL_CHECK_LE(placement.owner, 1);
    SPIEL_CHECK_EQ(placement.known_to & ~kKnownToBoth, 0);
    SPIEL_CHECK_EQ(placement.flags & ~kAllMaterialFlags, 0);
  }
  for (Player player = 0; player < 2; ++player) {
    int influence = data.senate_reserve[player];
    for (std::uint8_t count : data.senate_influence[player]) {
      influence += count;
    }
    SPIEL_CHECK_EQ(influence, 12);
    SPIEL_CHECK_LE(data.visible_history[player].size(), kMaxVisibleEvents);
    for (const VisibleEvent& event : data.visible_history[player]) {
      ValidateEvent(event);
    }
  }
  SPIEL_CHECK_GE(data.tracks.age, 0);
  SPIEL_CHECK_LE(data.tracks.age, 3);
  SPIEL_CHECK_TRUE(data.tracks.game_start_player == kInvalidPlayer ||
                   data.tracks.game_start_player == 0 ||
                   data.tracks.game_start_player == 1);
  SPIEL_CHECK_TRUE(data.tracks.age_start_player == kInvalidPlayer ||
                   data.tracks.age_start_player == 0 ||
                   data.tracks.age_start_player == 1);
  SPIEL_CHECK_GE(data.tracks.conflict_position, -9);
  SPIEL_CHECK_LE(data.tracks.conflict_position, 9);
  if (data.tracks.minerva_position) {
    SPIEL_CHECK_GE(*data.tracks.minerva_position, -9);
    SPIEL_CHECK_LE(*data.tracks.minerva_position, 9);
  }
  for (MilitaryTokenState token : data.tracks.military_tokens) {
    SPIEL_CHECK_GE(static_cast<int>(token), 0);
    SPIEL_CHECK_LT(static_cast<int>(token),
                   static_cast<int>(MilitaryTokenState::kCount));
  }
  SPIEL_CHECK_GE(static_cast<int>(data.terminal.reason), 0);
  SPIEL_CHECK_LT(static_cast<int>(data.terminal.reason),
                 static_cast<int>(TerminalReason::kCount));
  SPIEL_CHECK_TRUE(data.terminal.winner == kInvalidPlayer ||
                   data.terminal.winner == 0 || data.terminal.winner == 1);
  if (data.current.kind == NodeKind::kTerminal) {
    SPIEL_CHECK_TRUE(data.terminal.reason != TerminalReason::kNone);
    if (data.terminal.reason == TerminalReason::kDraw) {
      SPIEL_CHECK_EQ(data.terminal.winner, kInvalidPlayer);
    } else {
      SPIEL_CHECK_TRUE(IsPlayer(data.terminal.winner));
    }
  } else {
    SPIEL_CHECK_TRUE(data.terminal.reason == TerminalReason::kNone);
    SPIEL_CHECK_EQ(data.terminal.winner, kInvalidPlayer);
  }
}

std::vector<ProjectedPlacement> ProjectPlacements(const DuelStateData& data,
                                                  Player player) {
  std::vector<ProjectedPlacement> projected;
  projected.reserve(data.materials.size());
  const std::uint8_t player_bit = KnownToPlayer(player);
  for (std::size_t index = 0; index < data.materials.size(); ++index) {
    const MaterialPlacement& placement = data.materials[index];
    MaterialFlags visible_flags = placement.flags & kPublicMaterialFlags;
    if ((placement.known_to & player_bit) != 0) {
      visible_flags |= placement.flags & ~kPublicMaterialFlags;
    }
    projected.push_back({
        static_cast<std::uint16_t>(
            (placement.known_to & player_bit) != 0 ? index + 1 : 0),
        placement.zone,
        placement.position,
        placement.owner,
        visible_flags,
    });
  }
  std::sort(projected.begin(), projected.end());
  return projected;
}

Json NodeJson(const NodeFrame& node) {
  return Json::array({static_cast<int>(node.kind), node.actor});
}

Json EventJson(const VisibleEvent& event) {
  Json action = nullptr;
  if (event.action != kInvalidAction) {
    const generated::CanonicalAction* canonical =
        generated::DecodeAction(event.action);
    SPIEL_CHECK_TRUE(canonical != nullptr);
    action = Json::array(
        {static_cast<int>(canonical->kind), canonical->argument_count,
         canonical->arguments[0], canonical->arguments[1],
         canonical->arguments[2], canonical->arguments[3]});
  }
  return Json::array({static_cast<int>(event.kind), event.actor, action,
                      event.material == kNoMaterialIndex
                          ? 0
                          : static_cast<int>(event.material) + 1});
}

Json PlayerViewJson(const DuelStateData& data, Player player) {
  Json materials = Json::array();
  for (const ProjectedPlacement& placement :
       ProjectPlacements(data, player)) {
    materials.push_back(Json::array(
        {placement.material, static_cast<int>(placement.zone),
         placement.position, placement.owner, placement.flags}));
  }

  Json senate = Json::array();
  for (Player owner = 0; owner < 2; ++owner) {
    senate.push_back(data.senate_influence[owner]);
  }
  Json military_tokens = Json::array();
  for (MilitaryTokenState token : data.tracks.military_tokens) {
    military_tokens.push_back(static_cast<int>(token));
  }

  Json view;
  view["current"] = NodeJson(data.current);
  view["materials"] = std::move(materials);
  view["player"] = player;
  view["players"] = Json::array(
      {Json::array({data.players[0].coins}),
       Json::array({data.players[1].coins})});
  view["schema"] = kStateFormatVersion;
  view["schema_hash"] = kObservationSchemaSha256;
  view["senate"] = std::move(senate);
  view["senate_reserve"] = data.senate_reserve;
  view["terminal"] = Json::array(
      {static_cast<int>(data.terminal.reason), data.terminal.winner});
  view["tracks"] = Json::array(
      {data.tracks.age, data.tracks.game_start_player,
       data.tracks.age_start_player, data.tracks.conflict_position,
       data.tracks.minerva_position
           ? Json(static_cast<int>(*data.tracks.minerva_position))
           : Json(nullptr),
       std::move(military_tokens)});
  return view;
}

void WriteObservationTensor(const DuelStateData& data, Player player,
                            absl::Span<float> values) {
  SPIEL_CHECK_EQ(values.size(), kObservationTensorSize);
  std::fill(values.begin(), values.end(), 0.0f);
  std::size_t offset = 0;
  values[offset++] = 1;
  values[offset++] = kStateFormatVersion;
  values[offset++] = player + 1;
  values[offset++] = static_cast<int>(data.current.kind) + 1;
  values[offset++] = data.current.actor + 5;
  values[offset++] = data.tracks.age;
  values[offset++] = data.tracks.game_start_player + 4;
  values[offset++] = data.tracks.age_start_player + 4;
  values[offset++] = data.tracks.conflict_position;
  values[offset++] = data.tracks.minerva_position.has_value() ? 1 : 0;
  values[offset++] = data.tracks.minerva_position.value_or(0);
  values[offset++] = static_cast<int>(data.terminal.reason) + 1;
  values[offset++] = data.terminal.winner + 4;
  values[offset++] = data.players[0].coins;
  values[offset++] = data.players[1].coins;
  for (MilitaryTokenState token : data.tracks.military_tokens) {
    values[offset++] = static_cast<int>(token) + 1;
  }
  for (Player owner = 0; owner < 2; ++owner) {
    for (std::uint8_t influence : data.senate_influence[owner]) {
      values[offset++] = influence;
    }
  }
  values[offset++] = data.senate_reserve[0];
  values[offset++] = data.senate_reserve[1];
  SPIEL_CHECK_EQ(offset, kObservationHeaderWidth);

  for (const ProjectedPlacement& placement :
       ProjectPlacements(data, player)) {
    values[offset++] = 1;
    values[offset++] = placement.material;
    values[offset++] = static_cast<int>(placement.zone) + 1;
    values[offset++] = placement.position;
    values[offset++] = placement.owner + 2;
    values[offset++] = placement.flags;
  }
  SPIEL_CHECK_EQ(offset, values.size());
}

void WriteEventTensor(const VisibleEvent& event, absl::Span<float> values) {
  SPIEL_CHECK_EQ(values.size(), kVisibleEventTensorWidth);
  std::fill(values.begin(), values.end(), 0.0f);
  values[0] = 1;
  values[1] = static_cast<int>(event.kind) + 1;
  values[2] = event.actor + 4;
  if (event.action != kInvalidAction) {
    const generated::CanonicalAction* action =
        generated::DecodeAction(event.action);
    SPIEL_CHECK_TRUE(action != nullptr);
    values[3] = static_cast<int>(action->kind) + 1;
    values[4] = action->argument_count;
    for (std::size_t argument = 0; argument < action->argument_count;
         ++argument) {
      values[5 + argument] = action->arguments[argument];
    }
  }
  values[9] = event.material == kNoMaterialIndex ? 0 : event.material + 1;
}

Json SerializeData(const DuelStateData& data) {
  Json materials = Json::array();
  for (const MaterialPlacement& placement : data.materials) {
    materials.push_back(Json::array(
        {static_cast<int>(placement.zone), placement.position,
         placement.owner, placement.known_to, placement.flags}));
  }
  Json pending = Json::array();
  for (const NodeFrame& node : data.pending) pending.push_back(NodeJson(node));
  Json military_tokens = Json::array();
  for (MilitaryTokenState token : data.tracks.military_tokens) {
    military_tokens.push_back(static_cast<int>(token));
  }
  Json visible_history = Json::array();
  for (Player player = 0; player < 2; ++player) {
    Json events = Json::array();
    for (const VisibleEvent& event : data.visible_history[player]) {
      events.push_back(Json::array(
          {static_cast<int>(event.kind), event.actor, event.action,
           event.material}));
    }
    visible_history.push_back(std::move(events));
  }

  Json json;
  json["current"] = NodeJson(data.current);
  json["materials"] = std::move(materials);
  json["pending"] = std::move(pending);
  json["players"] = Json::array(
      {Json::array({data.players[0].coins}),
       Json::array({data.players[1].coins})});
  json["senate_influence"] = data.senate_influence;
  json["senate_reserve"] = data.senate_reserve;
  json["terminal"] = Json::array(
      {static_cast<int>(data.terminal.reason), data.terminal.winner});
  json["tracks"] = Json::array(
      {data.tracks.age, data.tracks.game_start_player,
       data.tracks.age_start_player, data.tracks.conflict_position,
       data.tracks.minerva_position
           ? Json(static_cast<int>(*data.tracks.minerva_position))
           : Json(nullptr),
       std::move(military_tokens)});
  json["visible_history"] = std::move(visible_history);
  return json;
}

NodeFrame ParseNode(const Json& json) {
  RequireArraySize(json, 2);
  return {static_cast<NodeKind>(ReadInteger(
              json.at(0), 0, static_cast<int>(NodeKind::kCount) - 1)),
          static_cast<Player>(ReadInteger(json.at(1), kTerminalPlayerId, 1))};
}

DuelStateData ParseData(const Json& json) {
  RequireObjectKeys(json,
                    {"current", "materials", "pending", "players",
                     "senate_influence", "senate_reserve", "terminal",
                     "tracks", "visible_history"});
  DuelStateData data;
  data.current = ParseNode(json.at("current"));
  if (!json.at("pending").is_array()) {
    SpielFatalError("Invalid pending node stack");
  }
  data.pending.clear();
  for (const Json& node : json.at("pending")) {
    data.pending.push_back(ParseNode(node));
  }
  const Json& players = json.at("players");
  RequireArraySize(players, 2);
  for (Player player = 0; player < 2; ++player) {
    RequireArraySize(players.at(player), 1);
    data.players[player].coins =
        ReadInteger<std::int16_t>(players.at(player).at(0));
  }
  const Json& materials = json.at("materials");
  RequireArraySize(materials, generated::kMaterialCount);
  for (std::size_t index = 0; index < materials.size(); ++index) {
    const Json& placement = materials.at(index);
    RequireArraySize(placement, 5);
    data.materials[index] = {
        static_cast<Zone>(ReadInteger(
            placement.at(0), 0, static_cast<int>(Zone::kCount) - 1)),
        ReadInteger<std::int16_t>(placement.at(1)),
        static_cast<std::int8_t>(ReadInteger(placement.at(2), -1, 1)),
        static_cast<std::uint8_t>(
            ReadInteger(placement.at(3), 0, kKnownToBoth)),
        static_cast<MaterialFlags>(
            ReadInteger(placement.at(4), 0, kAllMaterialFlags)),
    };
  }
  const Json& senate_influence = json.at("senate_influence");
  RequireArraySize(senate_influence, 2);
  for (Player player = 0; player < 2; ++player) {
    RequireArraySize(senate_influence.at(player), 6);
    for (std::size_t chamber = 0; chamber < 6; ++chamber) {
      data.senate_influence[player][chamber] =
          static_cast<std::uint8_t>(
              ReadInteger(senate_influence.at(player).at(chamber), 0, 12));
    }
  }
  const Json& senate_reserve = json.at("senate_reserve");
  RequireArraySize(senate_reserve, 2);
  for (Player player = 0; player < 2; ++player) {
    data.senate_reserve[player] = static_cast<std::uint8_t>(
        ReadInteger(senate_reserve.at(player), 0, 12));
  }
  const Json& tracks = json.at("tracks");
  RequireArraySize(tracks, 6);
  data.tracks.age = static_cast<std::int8_t>(ReadInteger(tracks.at(0), 0, 3));
  data.tracks.game_start_player =
      static_cast<Player>(ReadInteger(tracks.at(1), kInvalidPlayer, 1));
  data.tracks.age_start_player =
      static_cast<Player>(ReadInteger(tracks.at(2), kInvalidPlayer, 1));
  data.tracks.conflict_position =
      static_cast<std::int8_t>(ReadInteger(tracks.at(3), -9, 9));
  data.tracks.minerva_position =
      tracks.at(4).is_null()
          ? std::nullopt
          : std::optional<std::int8_t>(static_cast<std::int8_t>(
                ReadInteger(tracks.at(4), -9, 9)));
  RequireArraySize(tracks.at(5), 4);
  for (std::size_t index = 0; index < 4; ++index) {
    data.tracks.military_tokens[index] = static_cast<MilitaryTokenState>(
        ReadInteger(tracks.at(5).at(index), 0,
                    static_cast<int>(MilitaryTokenState::kCount) - 1));
  }
  const Json& terminal = json.at("terminal");
  RequireArraySize(terminal, 2);
  data.terminal = {
      static_cast<TerminalReason>(ReadInteger(
          terminal.at(0), 0, static_cast<int>(TerminalReason::kCount) - 1)),
      static_cast<Player>(ReadInteger(terminal.at(1), kInvalidPlayer, 1))};
  const Json& visible_history = json.at("visible_history");
  RequireArraySize(visible_history, 2);
  for (Player player = 0; player < 2; ++player) {
    if (!visible_history.at(player).is_array() ||
        visible_history.at(player).size() > kMaxVisibleEvents) {
      SpielFatalError("Invalid visible event history");
    }
    data.visible_history[player].clear();
    for (const Json& encoded : visible_history.at(player)) {
      RequireArraySize(encoded, 4);
      data.visible_history[player].push_back(
          {static_cast<VisibleEventKind>(ReadInteger(
               encoded.at(0), 0,
               static_cast<int>(VisibleEventKind::kCount) - 1)),
           static_cast<Player>(
               ReadInteger(encoded.at(1), kInvalidPlayer, 1)),
           static_cast<Action>(ReadInteger(
               encoded.at(2), kInvalidAction,
               generated::kNumDistinctActions - 1)),
           static_cast<MaterialIndex>(
               ReadInteger(encoded.at(3), 0, kNoMaterialIndex))});
    }
  }
  ValidateStateData(data);
  return data;
}

std::shared_ptr<const Game> SharedGame(const Game& game) {
  return game.shared_from_this();
}

std::shared_ptr<const Game> Factory(const GameParameters& params) {
  return std::make_shared<const DuelGame>(params);
}

REGISTER_SPIEL_GAME(kGameType, Factory);
RegisterSingleTensorObserver kSingleTensorObserver(kGameType.short_name);

}

std::optional<MaterialIndex> ToMaterialIndex(MaterialRef material) {
  const std::size_t kind = static_cast<std::size_t>(material.kind);
  if (kind >= generated::kMaterialKindCount || material.id < 1 ||
      material.id > generated::kMaterialCategoryCounts[kind]) {
    return std::nullopt;
  }
  return static_cast<MaterialIndex>(kMaterialOffsets[kind] + material.id - 1);
}

std::optional<MaterialRef> ToMaterialRef(MaterialIndex index) {
  if (index >= generated::kMaterialCount) return std::nullopt;
  for (std::size_t kind = 0; kind < generated::kMaterialKindCount; ++kind) {
    const std::size_t offset = kMaterialOffsets[kind];
    const std::size_t end = offset + generated::kMaterialCategoryCounts[kind];
    if (index >= offset && index < end) {
      return MaterialRef{static_cast<MaterialKind>(kind),
                         static_cast<std::int16_t>(index - offset + 1)};
    }
  }
  return std::nullopt;
}

DuelState::DuelState(std::shared_ptr<const Game> game)
    : State(std::move(game)) {
  ValidateData(data_);
}

DuelState::DuelState(std::shared_ptr<const Game> game, DuelStateData data,
                     std::vector<State::PlayerAction> history,
                     int move_number)
    : State(std::move(game)), data_(std::move(data)) {
  ValidateData(data_);
  SPIEL_CHECK_EQ(move_number, history.size());
  SPIEL_CHECK_LE(move_number, game_->MaxMoveNumber());
  SPIEL_CHECK_LE(history.size(), game_->MaxHistoryLength());
  for (const State::PlayerAction& entry : history) {
    SPIEL_CHECK_TRUE(IsPlayer(entry.player));
    SPIEL_CHECK_TRUE(generated::DecodeAction(entry.action) != nullptr);
  }
  history_ = std::move(history);
  move_number_ = move_number;
}

void DuelState::ValidateData(const DuelStateData& data) {
  ValidateStateData(data);
}

Player DuelState::CurrentPlayer() const {
  return IsTerminal() ? kTerminalPlayerId : data_.current.actor;
}

std::vector<Action> DuelState::LegalActions() const { return {}; }

std::string DuelState::ActionToString(Player player, Action action) const {
  CheckPlayer(player);
  const std::string_view text = generated::ActionToString(action);
  if (text.empty()) SpielFatalError("Unknown 7 Wonders Duel action");
  return std::string(text);
}

std::string DuelState::ToString() const { return Serialize(); }

bool DuelState::IsTerminal() const {
  return data_.current.kind == NodeKind::kTerminal;
}

std::vector<double> DuelState::Returns() const {
  if (!IsTerminal() || data_.terminal.winner == kInvalidPlayer) return {0, 0};
  return data_.terminal.winner == 0 ? std::vector<double>{1, -1}
                                    : std::vector<double>{-1, 1};
}

std::unique_ptr<State> DuelState::Clone() const {
  return std::make_unique<DuelState>(*this);
}

std::string DuelState::Serialize() const {
  Json history = Json::array();
  for (const State::PlayerAction& entry : history_) {
    history.push_back(Json::array({entry.player, entry.action}));
  }
  Json root;
  root["action_registry_hash"] = generated::kActionSha256;
  root["data"] = SerializeData(data_);
  root["format"] = kStateFormatVersion;
  root["material_schema_hash"] = generated::kMaterialSha256;
  root["move_number"] = move_number_;
  root["open_spiel_history"] = std::move(history);
  root["state_schema_hash"] = kStateSchemaSha256;
  return root.dump();
}

std::string DuelState::ObservationString(Player player) const {
  CheckPlayer(player);
  return PlayerViewJson(data_, player).dump();
}

void DuelState::ObservationTensor(Player player,
                                  absl::Span<float> values) const {
  CheckPlayer(player);
  WriteObservationTensor(data_, player, values);
}

std::string DuelState::InformationStateString(Player player) const {
  CheckPlayer(player);
  Json history = Json::array();
  for (const VisibleEvent& event : data_.visible_history[player]) {
    history.push_back(EventJson(event));
  }
  Json info;
  info["history"] = std::move(history);
  info["observation"] = PlayerViewJson(data_, player);
  info["player"] = player;
  info["schema"] = kStateFormatVersion;
  info["schema_hash"] = kObservationSchemaSha256;
  return info.dump();
}

void DuelState::InformationStateTensor(Player player,
                                       absl::Span<float> values) const {
  CheckPlayer(player);
  SPIEL_CHECK_EQ(values.size(), kInformationStateTensorSize);
  std::fill(values.begin(), values.end(), 0.0f);
  WriteObservationTensor(data_, player,
                         values.subspan(0, kObservationTensorSize));
  std::size_t offset = kObservationTensorSize;
  for (const VisibleEvent& event : data_.visible_history[player]) {
    WriteEventTensor(event,
                     values.subspan(offset, kVisibleEventTensorWidth));
    offset += kVisibleEventTensorWidth;
  }
}

void DuelState::DoApplyAction(Action) {
  SpielFatalError("7 Wonders Duel rules are not implemented yet");
}

DuelGame::DuelGame(const GameParameters& params) : Game(kGameType, params) {}

int DuelGame::NumDistinctActions() const {
  return generated::kNumDistinctActions;
}

std::unique_ptr<State> DuelGame::NewInitialState() const {
  return std::make_unique<DuelState>(SharedGame(*this));
}

std::unique_ptr<State> DuelGame::DeserializeState(
    const std::string& text) const {
  try {
    const Json root = Json::parse(text);
    RequireObjectKeys(
        root, {"action_registry_hash", "data", "format",
               "material_schema_hash", "move_number", "open_spiel_history",
               "state_schema_hash"});
    if (ReadInteger(root.at("format"), kStateFormatVersion,
                    kStateFormatVersion) != kStateFormatVersion ||
        ReadString(root.at("state_schema_hash")) != kStateSchemaSha256 ||
        ReadString(root.at("action_registry_hash")) !=
            generated::kActionSha256 ||
        ReadString(root.at("material_schema_hash")) !=
            generated::kMaterialSha256) {
      SpielFatalError("7 Wonders Duel state schema mismatch");
    }
    const int move_number = static_cast<int>(ReadInteger(
        root.at("move_number"), 0, MaxMoveNumber()));
    if (!root.at("open_spiel_history").is_array() ||
        root.at("open_spiel_history").size() > MaxHistoryLength()) {
      SpielFatalError("Invalid OpenSpiel history");
    }
    std::vector<State::PlayerAction> history;
    for (const Json& entry : root.at("open_spiel_history")) {
      RequireArraySize(entry, 2);
      const Player player =
          static_cast<Player>(ReadInteger(entry.at(0), 0, 1));
      const Action action = static_cast<Action>(ReadInteger(
          entry.at(1), 0, generated::kNumDistinctActions - 1));
      history.push_back({player, action});
    }
    DuelStateData data = ParseData(root.at("data"));
    return std::unique_ptr<State>(new DuelState(
        SharedGame(*this), std::move(data), std::move(history), move_number));
  } catch (const nlohmann::json::exception& error) {
    SpielFatalError(std::string("Invalid 7 Wonders Duel state: ") +
                    error.what());
  }
}

int DuelGame::NumPlayers() const { return 2; }
double DuelGame::MinUtility() const { return -1; }
double DuelGame::MaxUtility() const { return 1; }
absl::optional<double> DuelGame::UtilitySum() const { return 0; }
int DuelGame::MaxGameLength() const { return kMaxGameLength; }
int DuelGame::MaxChanceNodesInHistory() const {
  return kMaxChanceNodesInHistory;
}
std::vector<int> DuelGame::ObservationTensorShape() const {
  return {kObservationTensorSize};
}
std::vector<int> DuelGame::InformationStateTensorShape() const {
  return {kInformationStateTensorSize};
}

}
