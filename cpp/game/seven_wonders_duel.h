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
inline constexpr int kMaxChanceOutcomes = 25;
inline constexpr std::size_t kChanceScopeCount = 31;
inline constexpr std::size_t kSetupChanceScopeCount = 26;
inline constexpr int kChanceScopeRegistryVersion = 1;
inline constexpr std::string_view kChanceScopeRegistrySha256 =
    "ce6e5b115bac55781672c828b8bea4f800a7907068d3253827f4ab7749ed89b0";
inline constexpr std::size_t kMaxVisibleEvents =
    kMaxGameLength + kMaxChanceNodesInHistory + generated::kMaterialCount;
inline constexpr int kStateFormatVersion = 7;
inline constexpr std::string_view kStateSchemaSha256 =
    "eb0494c5aeb434e192169f46f6a179d21de000075169451e601d033fafd498b6";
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

enum class ChanceScope : std::uint8_t {
  kSetupWonderInitialPool,
  kSetupWonderSelectedPool,
  kSetupWonderRound1,
  kSetupWonderRound2,
  kSetupSenatorDeck,
  kSetupAge1Base,
  kSetupAge1Senators,
  kSetupAge2Base,
  kSetupAge2Senators,
  kSetupAge3Base,
  kSetupGrandTemples,
  kSetupAge3GrandTemples,
  kSetupAge3Senators,
  kSetupProgressInitialPool,
  kSetupProgressBoard,
  kSetupMythologyDeck1,
  kSetupMythologyDeck2,
  kSetupMythologyDeck3,
  kSetupMythologyDeck4,
  kSetupMythologyDeck5,
  kSetupMythologyTokenInitialPool,
  kSetupMythologyTokenBoard,
  kSetupOfferingTokenBoard,
  kSetupDecreeInitialPool,
  kSetupDecreeBoard,
  kSetupConspiracyDeck,
  kGreatLibraryBox,
  kGreatLibrarySelection,
  kEnkiBox,
  kObscurantismSelection,
  kEspionageSelection,
  kCount,
};

struct ChanceScopeDefinition {
  ChanceScope scope = ChanceScope::kSetupWonderInitialPool;
  std::string_view deck;
  std::string_view location;
  std::string_view reason;
  friend constexpr bool operator==(const ChanceScopeDefinition&,
                                   const ChanceScopeDefinition&) = default;
};

const std::array<ChanceScopeDefinition, kChanceScopeCount>&
ChanceScopeRegistry();
std::string_view ChanceScopeRegistryCanonicalBytes();

struct ChanceDescriptor {
  ChanceScope scope = ChanceScope::kSetupWonderInitialPool;
  std::uint32_t invocation_index = 0;
  std::vector<MaterialIndex> sorted_material_ids;
  friend bool operator==(const ChanceDescriptor&,
                         const ChanceDescriptor&) = default;
};

struct ChanceInvocation {
  ChanceScope scope = ChanceScope::kSetupWonderInitialPool;
  std::uint32_t invocation_index = 0;
  std::vector<MaterialIndex> initial_candidates;
  std::vector<MaterialIndex> outcome;
  bool is_random = true;
  bool complete = false;
  friend bool operator==(const ChanceInvocation&,
                         const ChanceInvocation&) = default;
};

struct ChanceTapeEntry {
  ChanceScope scope = ChanceScope::kSetupWonderInitialPool;
  std::uint32_t invocation_index = 0;
  std::vector<MaterialIndex> initial_candidates;
  std::vector<MaterialIndex> outcome;
  friend bool operator==(const ChanceTapeEntry&, const ChanceTapeEntry&) =
      default;
};

struct DraftPosition {
  std::int8_t age = 0;
  std::int8_t row = 0;
  std::int8_t column = 0;
  friend constexpr bool operator==(const DraftPosition&,
                                   const DraftPosition&) = default;
};

std::optional<DraftPosition> DecodeDraftPosition(std::int16_t position);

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
  std::int32_t coins = 0;
  std::int32_t astarte_coins = 0;
  friend constexpr bool operator==(const PlayerState&,
                                   const PlayerState&) = default;
};

enum class NodeKind : std::uint8_t {
  kAwaitingSetup,
  kChance,
  kSelectWonder,
  kTerminal,
  kChooseProgressToken,
  kSelectStartPlayer,
  kPlayerTurn,
  kChooseDiscardedBuilding,
  kChooseProgressTokenFromBox,
  kChooseAndPlaceDivinity,
  kChooseOpponentBuilding,
  kChooseConspiracy,
  kChooseConspireRemnantPosition,
  kTriggerUnpreparedConspiracy,
  kPlaceInfluence,
  kMoveInfluence,
  kChooseDivinityDeck,
  kChooseDivinityFromDeck,
  kChooseEnkiProgressToken,
  kPlaceSnakeToken,
  kTakeBuilding,
  kDiscardAgeCard,
  kDeconstructWonder,
  kConstructWonderWithDiscardedBuilding,
  kTakeUnconstructedWonder,
  kPlaceMinervaToken,
  kDiscardMilitaryToken,
  kApplyMilitaryToken,
  kChooseDivinityFromTopCards,
  kRemoveInfluence,
  kCount,
};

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
  Zone zone = Zone::kBox;
  std::int16_t position = 0;
  std::int8_t owner = -1;
  MaterialFlags flags = 0;
  friend constexpr bool operator==(const VisibleEvent&,
                                   const VisibleEvent&) = default;
};

struct PendingShuffle {
  ChanceScope scope = ChanceScope::kSetupWonderInitialPool;
  std::uint32_t invocation_index = 0;
  std::vector<MaterialIndex> initial_candidates;
  std::vector<MaterialIndex> outcome;
  std::vector<MaterialIndex> remaining;
  NodeFrame continuation;
  TerminalResult continuation_terminal;
  Player owner = kInvalidPlayer;
  friend bool operator==(const PendingShuffle&, const PendingShuffle&) =
      default;
};

struct PendingTurn {
  Player actor = kInvalidPlayer;
  bool extra_turn = false;
  friend constexpr bool operator==(const PendingTurn&,
                                   const PendingTurn&) = default;
};

struct PendingMilitary {
  Player actor = kInvalidPlayer;
  std::int8_t remaining_steps = 0;
  std::int8_t direction = 0;
  friend constexpr bool operator==(const PendingMilitary&,
                                   const PendingMilitary&) = default;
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
  std::array<std::uint32_t, kChanceScopeCount> chance_invocation_counters{};
  std::optional<PendingShuffle> pending_shuffle;
  std::optional<PendingTurn> pending_turn;
  std::optional<PendingMilitary> pending_military;
  generated::BuildingType pending_opponent_building_type =
      generated::BuildingType::kNone;
  friend bool operator==(const DuelStateData&, const DuelStateData&) = default;
};

inline constexpr std::size_t kMaxPendingNodes = 16;
inline constexpr int kObservationHeaderWidth =
    44 + static_cast<int>(kMaxPendingNodes) * 2;
inline constexpr int kPlacementTensorWidth = 6;
inline constexpr int kVisibleEventTensorWidth = 14;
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
  ActionsAndProbs ChanceOutcomes() const override;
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
  std::optional<ChanceDescriptor> CurrentChanceDescriptor() const;
  std::vector<ChanceInvocation> ChanceInvocationsSince(
      std::size_t cursor) const;
  std::uint32_t InvocationCount(ChanceScope scope) const;
  bool ChanceLedgerEnabled() const;
  std::unique_ptr<DuelState> ReplayChanceTape(
      const std::vector<ChanceTapeEntry>& tape) const;

 private:
  DuelState(std::shared_ptr<const Game> game, bool enable_chance_ledger);
  DuelState(std::shared_ptr<const Game> game, DuelStateData data,
            std::vector<State::PlayerAction> history, int move_number,
            bool enable_chance_ledger = false,
            std::vector<ChanceInvocation> chance_ledger = {});
  static void ValidateData(const DuelStateData& data);
  void StartShuffle(ChanceScope scope,
                    std::vector<MaterialIndex> candidates,
                    NodeFrame continuation, TerminalResult continuation_terminal,
                    Player owner = kInvalidPlayer);
  void FinishShuffle(PendingShuffle completed);
  void FinishSetupShuffle(const PendingShuffle& completed);
  void DoApplyAction(Action action) override;

  DuelStateData data_;
  bool chance_ledger_enabled_ = false;
  std::vector<ChanceInvocation> chance_ledger_;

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
  int MaxChanceOutcomes() const override;
  std::vector<int> ObservationTensorShape() const override;
  std::vector<int> InformationStateTensorShape() const override;
};

}

#endif
