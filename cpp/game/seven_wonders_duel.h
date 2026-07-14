#ifndef SEVEN_WONDERS_DUEL_CPP_GAME_SEVEN_WONDERS_DUEL_H_
#define SEVEN_WONDERS_DUEL_CPP_GAME_SEVEN_WONDERS_DUEL_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "cpp/generated/action_registry.h"
#include "cpp/generated/material_data.h"
#include "open_spiel/spiel.h"

namespace open_spiel::seven_wonders_duel {

inline constexpr int kMaxGameLength = 512;
inline constexpr int kMaxChanceNodesInHistory = 512;
inline constexpr std::size_t kMaxVisibleEvents =
    kMaxGameLength + kMaxChanceNodesInHistory + generated::kMaterialCount;
inline constexpr int kStateFormatVersion = 1;
inline constexpr std::string_view kStateSchemaSha256 =
    "3423511bd84fe3452cc1087bf7ef9d402d95d7b7d298301b0686ee1e6ff7ae02";
inline constexpr std::string_view kObservationSchemaSha256 =
    kStateSchemaSha256;

using MaterialIndex = std::uint16_t;
inline constexpr MaterialIndex kNoMaterialIndex = generated::kMaterialCount;
inline constexpr std::uint8_t kKnownToNone = 0;
inline constexpr std::uint8_t kKnownToBoth = 3;

constexpr std::uint8_t KnownToPlayer(Player player) {
  return player == 0 ? 1U : player == 1 ? 2U : kKnownToNone;
}

enum class MaterialKind : std::uint8_t {
  kWonder,
  kBuilding,
  kProgress,
  kDivinity,
  kConspiracy,
  kDecree,
  kMythology,
  kOffering,
  kCount,
};

struct MaterialRef {
  MaterialKind kind = MaterialKind::kWonder;
  std::int16_t id = 0;
  friend constexpr bool operator==(const MaterialRef&,
                                   const MaterialRef&) = default;
};

std::optional<MaterialIndex> ToMaterialIndex(MaterialRef material);
std::optional<MaterialRef> ToMaterialRef(MaterialIndex index);

enum class Zone : std::uint8_t {
  kBox,
  kDeck,
  kSelection,
  kBoard,
  kDraftPool,
  kDiscard,
  kPlayerArea,
  kWonderFoundation,
  kConspiracyFoundation,
  kPantheon,
  kSenate,
  kCount,
};

enum class MaterialFlag : std::uint16_t {
  kFaceUp = 1U << 0,
  kConstructed = 1U << 1,
  kPrepared = 1U << 2,
  kTriggered = 1U << 3,
  kLocked = 1U << 4,
  kSnakeMarked = 1U << 5,
};

using MaterialFlags = std::uint16_t;
inline constexpr MaterialFlags kAllMaterialFlags =
    static_cast<MaterialFlags>(MaterialFlag::kFaceUp) |
    static_cast<MaterialFlags>(MaterialFlag::kConstructed) |
    static_cast<MaterialFlags>(MaterialFlag::kPrepared) |
    static_cast<MaterialFlags>(MaterialFlag::kTriggered) |
    static_cast<MaterialFlags>(MaterialFlag::kLocked) |
    static_cast<MaterialFlags>(MaterialFlag::kSnakeMarked);
inline constexpr MaterialFlags kPublicMaterialFlags =
    kAllMaterialFlags & ~static_cast<MaterialFlags>(MaterialFlag::kLocked);

struct MaterialPlacement {
  Zone zone = Zone::kBox;
  std::int16_t position = 0;
  std::int8_t owner = -1;
  std::uint8_t known_to = kKnownToNone;
  MaterialFlags flags = 0;
  friend constexpr bool operator==(const MaterialPlacement&,
                                   const MaterialPlacement&) = default;
};

struct PlayerState {
  std::int16_t coins = 0;
  friend constexpr bool operator==(const PlayerState&,
                                   const PlayerState&) = default;
};

enum class NodeKind : std::uint8_t { kAwaitingSetup, kTerminal, kCount };

struct NodeFrame {
  NodeKind kind = NodeKind::kTerminal;
  Player actor = kTerminalPlayerId;
  friend constexpr bool operator==(const NodeFrame&, const NodeFrame&) =
      default;
};

enum class MilitaryTokenState : std::uint8_t {
  kAvailable,
  kDiscarded,
  kApplied,
  kCount,
};

struct GlobalTracks {
  std::int8_t age = 0;
  Player game_start_player = kInvalidPlayer;
  Player age_start_player = kInvalidPlayer;
  std::int8_t conflict_position = 0;
  std::optional<std::int8_t> minerva_position;
  std::array<MilitaryTokenState, 4> military_tokens{};
  friend constexpr bool operator==(const GlobalTracks&,
                                   const GlobalTracks&) = default;
};

enum class TerminalReason : std::uint8_t {
  kNone,
  kMilitary,
  kScientific,
  kPolitical,
  kCivilian,
  kDraw,
  kCount,
};

struct TerminalResult {
  TerminalReason reason = TerminalReason::kDraw;
  Player winner = kInvalidPlayer;
  friend constexpr bool operator==(const TerminalResult&,
                                   const TerminalResult&) = default;
};

enum class VisibleEventKind : std::uint8_t {
  kObservedAction,
  kPrivateActionOccurred,
  kMaterialDiscovered,
  kCount,
};

struct VisibleEvent {
  VisibleEventKind kind = VisibleEventKind::kPrivateActionOccurred;
  Player actor = kInvalidPlayer;
  Action action = kInvalidAction;
  MaterialIndex material = kNoMaterialIndex;
  friend constexpr bool operator==(const VisibleEvent&,
                                   const VisibleEvent&) = default;
};

struct DuelStateData {
  NodeFrame current;
  std::vector<NodeFrame> pending;
  std::array<PlayerState, 2> players{};
  std::array<MaterialPlacement, generated::kMaterialCount> materials{};
  std::array<std::array<std::uint8_t, 6>, 2> senate_influence{};
  std::array<std::uint8_t, 2> senate_reserve{{12, 12}};
  GlobalTracks tracks;
  TerminalResult terminal;
  std::array<std::vector<VisibleEvent>, 2> visible_history;
  friend bool operator==(const DuelStateData&, const DuelStateData&) = default;
};

inline constexpr int kObservationHeaderWidth = 33;
inline constexpr int kPlacementTensorWidth = 6;
inline constexpr int kVisibleEventTensorWidth = 10;
inline constexpr int kObservationTensorSize =
    kObservationHeaderWidth +
    generated::kMaterialCount * kPlacementTensorWidth;
inline constexpr int kInformationStateTensorSize =
    kObservationTensorSize + kMaxVisibleEvents * kVisibleEventTensorWidth;

namespace testing {
class DuelFixtureBuilder;
}

class DuelGame;

class DuelState final : public State {
 public:
  using State::InformationStateTensor;
  using State::LegalActions;
  using State::ObservationTensor;

  explicit DuelState(std::shared_ptr<const Game> game);

  Player CurrentPlayer() const override;
  std::vector<Action> LegalActions() const override;
  std::string ActionToString(Player player, Action action) const override;
  std::string ToString() const override;
  bool IsTerminal() const override;
  std::vector<double> Returns() const override;
  std::unique_ptr<State> Clone() const override;
  std::string Serialize() const override;
  std::string ObservationString(Player player) const override;
  void ObservationTensor(Player player,
                         absl::Span<float> values) const override;
  std::string InformationStateString(Player player) const override;
  void InformationStateTensor(Player player,
                              absl::Span<float> values) const override;

 private:
  DuelState(std::shared_ptr<const Game> game, DuelStateData data,
            std::vector<State::PlayerAction> history, int move_number);
  static void ValidateData(const DuelStateData& data);
  void DoApplyAction(Action action) override;

  DuelStateData data_;

  friend class DuelGame;
  friend class testing::DuelFixtureBuilder;
};

class DuelGame final : public Game {
 public:
  explicit DuelGame(const GameParameters& params);

  int NumDistinctActions() const override;
  std::unique_ptr<State> NewInitialState() const override;
  std::unique_ptr<State> DeserializeState(const std::string& text) const override;
  int NumPlayers() const override;
  double MinUtility() const override;
  double MaxUtility() const override;
  absl::optional<double> UtilitySum() const override;
  int MaxGameLength() const override;
  int MaxChanceNodesInHistory() const override;
  std::vector<int> ObservationTensorShape() const override;
  std::vector<int> InformationStateTensorShape() const override;
};

}

#endif
