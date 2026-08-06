#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

#include "cpp/bots/duel_bots.h"
#include "cpp/evaluation/protocol.h"

namespace {

void Check(bool condition) {
  if (!condition) {
    std::cerr << "check failed\n";
    std::exit(1);
  }
}

std::string ExpectedIsmctsCanonicalBytes(
    std::string_view profile, std::uint64_t simulations,
    std::uint64_t maximum_choice_depth,
    std::uint64_t proof_transitions_per_root_action,
    std::uint64_t root_action_limit, std::uint64_t root_sample_rounds,
    std::string_view root_override_margin, std::string_view uct_exploration,
    std::string_view leaf_scale) {
  return std::string("ismcts:v23\nprofile=") + std::string(profile) +
         "\nbelief=observation-closed-v1\nbelief-worlds=16\n"
         "world-id=full-synthetic-state-v3\n"
         "knowledge=canonical-information-state-v1\n"
         "simulation-schedule=policy-independent-v1\n"
         "simulation-schedule-id=5343484544554c31\n"
         "root-proof=bounded-information-frontier-v1\n"
         "proof-control-period=until-opponent-control-v1\n"
         "proof-transitions-per-root-action=" +
         std::to_string(proof_transitions_per_root_action) +
         "\nroot-guidance=one-step-all-actions-v2\n"
         "root-guidance-policy=770259415840d80e\n"
         "root-guidance-setup-worlds=1\n"
         "root-guidance-other-worlds=16\n"
         "root-guidance-gate=maximum-tactical-rank-v1\n"
         "root-action-order=one-step-better-v1\n"
         "root-action-limit=" +
         std::to_string(root_action_limit) +
         "\nroot-allocation=paired-sample-round-v1\n"
         "root-sample-rounds=" +
         std::to_string(root_sample_rounds) +
         "\nroot-override-margin=" + std::string(root_override_margin) +
         "\nroot-prior=none" +
         "\nsimulations=" + std::to_string(simulations) +
         "\nmaximum-choice-depth=" + std::to_string(maximum_choice_depth) +
         "\nuct=" + std::string(uct_exploration) +
         "\nbranching-node=multi-action-choice-v1\n"
         "single-action-prefix=forced-transition-no-depth-v1\n"
         "chance-ordinal=per-root-simulation-v1\n"
         "transition-guard=max-game-length-v1\n"
         "node-key=player-information-state-v1\n"
         "expansion=all-new-information-set-greedy-head-v1\n"
         "greedy-head-evaluation=parallel-indexed-caller-worker-v1\n"
         "root-expansion=preallocated-top-k-v1\n"
         "root-selection=paired-search-mean-minimum-advantage-v1\n"
         "leaf=player-zero-tanh-difference-v1\nleaf_scale=" +
         std::string(leaf_scale) +
         "\n"
         "simulation-stream=splitmix64-ismcts-belief-v3\n"
         "chance-stream=splitmix64-ismcts-chance-v3\n"
         "state="
         "9682e9b504750786d15fa744f4b53d0914034bc915485941c7264d01d9fc67ef\n"
         "action="
         "9bc81570c4362c352d2e6a39c7174bdbfc3b0b2d5213cdcaec062fcc388751f3\n"
         "material="
         "dd15a1e9076ee6dac3e33b43138774c3d7d8117fa551ce3be8a7f1fe61496a1d\n"
         "wonder="
         "ad0ef371db4bbcee70a366bca22f68a767c439ffa9835ecbd8f5ef1d8bb08a52";
}
}

int main() {
  using duel::evaluation::BeliefWord;
  using duel::evaluation::ChanceWord;
  using duel::evaluation::CanonicalTraceRecord;
  using duel::evaluation::EvaluationRootDomain;
  using duel::evaluation::EvaluationSet;
  using duel::evaluation::IsmctsBeliefWord;
  using duel::evaluation::IsmctsChanceWord;
  using duel::evaluation::IsRootRangeInDomain;
  using duel::evaluation::MaskedLogitsToProbabilities;
  using duel::evaluation::PlanningChanceWord;
  using duel::evaluation::PolicyKind;
  using duel::evaluation::PolicyRuntimeContract;
  using duel::evaluation::PolicyWord;
  using duel::evaluation::SampleIndex;
  using duel::evaluation::SelfPlayPolicyWord;
  using duel::evaluation::SplitMix64;
  using duel::evaluation::StableBytesHash;
  using duel::evaluation::StableTraceAppend;
  using duel::evaluation::StableTraceStart;

  Check(SplitMix64(0) == 0xE220A8397B1DCDAFULL);
  Check(SplitMix64(1) == 0x910A2DEC89025CC1ULL);
  Check(SplitMix64(20260714) == 0xE0C12AB31AB25545ULL);
  Check(SplitMix64(UINT64_MAX) == 0xE4D971771B652C20ULL);

  Check(ChanceWord(30000, 0, 0, {1, 2, 3}) ==
        0x22358A048A7E578FULL);
  Check(duel::evaluation::RapidV34TerminalChanceWord(
            1, 2, 3, 4, 5, 6, {1, 7, 12}) ==
        0x22D88E04AF308A31ULL);
  const std::uint64_t rapid_v39_word =
      duel::evaluation::RapidV39LateFullOneStepChanceWord(
          1, 2, 15, 4, 5, 6, {1, 7, 12});
  Check(rapid_v39_word ==
        duel::evaluation::RapidV39LateFullOneStepChanceWord(
            1, 2, 15, 4, 5, 6, {1, 7, 12}));
  Check(rapid_v39_word !=
        duel::evaluation::RapidV39LateFullOneStepChanceWord(
            1, 2, 14, 4, 5, 6, {1, 7, 12}));
  Check(PolicyWord(30000, 1, 0x123456789ABCDEF0ULL, 7) ==
        0x5A2497B844649689ULL);
  Check(SelfPlayPolicyWord(30000, 1, 0x123456789ABCDEF0ULL, 7) ==
        0x911A1E2CAC1DB6E6ULL);

  const std::uint64_t knowledge_hash =
      StableBytesHash("duel-information-v1");
  Check(knowledge_hash == 0xD25DC83C5AD1C6B2ULL);
  std::uint64_t trace = StableTraceStart();
  trace = StableTraceAppend(trace,
                            R"({"decision_index":0,"verbose":{"action":7}})");
  Check(trace == 0xEE0CE2BE457E9A0CULL);
  trace = StableTraceAppend(trace,
                            R"({"decision_index":1,"verbose":{"action":9}})");
  Check(trace == 0xD1DEB18699F29C30ULL);
  const nlohmann::json verbose_with_timing = nlohmann::json::parse(
      R"({"action":7,"decision_ns":11,)"
      R"("nested":{"timing":{"elapsed_ns":12},"value":2},)"
      R"("thread_schedule":"worker-1","value":1})");
  Check(CanonicalTraceRecord(3, verbose_with_timing) ==
        R"({"decision_index":3,"verbose":{"action":7,"nested":{"value":2},"value":1}})");
  Check(PolicyRuntimeContract(PolicyKind::kBuiltinStochastic) ==
        duel::evaluation::PolicyRuntime{"builtin_stochastic", true, false,
                                        false});
  Check(PolicyRuntimeContract(PolicyKind::kBuiltinDeterministic) ==
        duel::evaluation::PolicyRuntime{"builtin_deterministic", false, true,
                                        false});
  Check(PolicyRuntimeContract(PolicyKind::kTorchscriptStochastic) ==
        duel::evaluation::PolicyRuntime{"torchscript_stochastic", true, false,
                                        true});
  Check(PolicyRuntimeContract(PolicyKind::kTorchscriptLogitsStochastic) ==
        duel::evaluation::PolicyRuntime{"torchscript_logits_stochastic", true,
                                        false, true});
  Check(PolicyRuntimeContract(PolicyKind::kNeuralSearchDeterministic) ==
        duel::evaluation::PolicyRuntime{"neural_search_deterministic", false,
                                        true, false});
  Check(EvaluationRootDomain(EvaluationSet::kDevelopment) ==
        duel::evaluation::RootDomain{31280, 31408});
  Check(EvaluationRootDomain(EvaluationSet::kTune) ==
        duel::evaluation::RootDomain{31408, 31536});
  Check(EvaluationRootDomain(EvaluationSet::kHoldout) ==
        duel::evaluation::RootDomain{31536, 31664});
  Check(EvaluationRootDomain(EvaluationSet::kValidation) ==
        duel::evaluation::RootDomain{31664, 31920});
  Check(EvaluationRootDomain(EvaluationSet::kRapidTrend) ==
        duel::evaluation::RootDomain{50000, 50032});
  Check(EvaluationRootDomain(EvaluationSet::kRapidConfirmation) ==
        duel::evaluation::RootDomain{50128, 50192});
  Check(EvaluationRootDomain(EvaluationSet::kLearnerAblationV1Screen) ==
        duel::evaluation::RootDomain{50256, 50272});
  Check(EvaluationRootDomain(EvaluationSet::kLearnerAblationV1Confirmation) ==
        duel::evaluation::RootDomain{50384, 50416});
  Check(EvaluationRootDomain(EvaluationSet::kLearnerAblationV2Screen) ==
        duel::evaluation::RootDomain{50512, 50528});
  Check(EvaluationRootDomain(EvaluationSet::kLearnerAblationV2Confirmation) ==
        duel::evaluation::RootDomain{50640, 50672});
  Check(EvaluationRootDomain(EvaluationSet::kLearnerReplicationV1) ==
        duel::evaluation::RootDomain{50800, 50864});
  Check(EvaluationRootDomain(EvaluationSet::kLearnerRecoveryV1Screen) ==
        duel::evaluation::RootDomain{50928, 50944});
  Check(EvaluationRootDomain(EvaluationSet::kLearnerRecoveryV1Confirmation) ==
        duel::evaluation::RootDomain{51056, 51088});
  Check(EvaluationRootDomain(EvaluationSet::kLearnerRecoveryV2Screen) ==
        duel::evaluation::RootDomain{51200, 51216});
  Check(EvaluationRootDomain(EvaluationSet::kLearnerRecoveryV2Confirmation) ==
        duel::evaluation::RootDomain{51328, 51360});
  Check(EvaluationRootDomain(
            EvaluationSet::kLearnerMultigenerationV1Confirmation) ==
        duel::evaluation::RootDomain{51456, 51488});
  Check(EvaluationRootDomain(
            EvaluationSet::kLearnerMultigenerationV2Confirmation) ==
        duel::evaluation::RootDomain{51584, 51616});
  Check(EvaluationRootDomain(
            EvaluationSet::kLearnerMultigenerationReplicationV1) ==
        duel::evaluation::RootDomain{51712, 51776});
  Check(EvaluationRootDomain(EvaluationSet::kLearnerSuccessConditioningV1Screen) ==
        duel::evaluation::RootDomain{51840, 51856});
  Check(EvaluationRootDomain(
            EvaluationSet::kLearnerSuccessConditioningV1Confirmation) ==
        duel::evaluation::RootDomain{51968, 52000});
  Check(EvaluationRootDomain(EvaluationSet::kLearnerOneStepDaggerV1Screen) ==
        duel::evaluation::RootDomain{52096, 52112});
  Check(EvaluationRootDomain(
            EvaluationSet::kLearnerOneStepDaggerV1Confirmation) ==
        duel::evaluation::RootDomain{52224, 52256});
  Check(EvaluationRootDomain(EvaluationSet::kLearnerOneStepCrossfitV1Screen) ==
        duel::evaluation::RootDomain{52352, 52368});
  Check(EvaluationRootDomain(
            EvaluationSet::kLearnerOneStepCrossfitV1Confirmation) ==
        duel::evaluation::RootDomain{52480, 52512});
  Check(EvaluationRootDomain(EvaluationSet::kLearnerOneStepHalfstepV1Screen) ==
        duel::evaluation::RootDomain{52608, 52624});
  Check(EvaluationRootDomain(
            EvaluationSet::kLearnerOneStepHalfstepV1Confirmation) ==
        duel::evaluation::RootDomain{52736, 52768});
  Check(EvaluationRootDomain(EvaluationSet::kLearnerSeatRouterV1Screen) ==
        duel::evaluation::RootDomain{52864, 52880});
  Check(EvaluationRootDomain(
            EvaluationSet::kLearnerSeatRouterV1Confirmation) ==
        duel::evaluation::RootDomain{52992, 53024});
  Check(EvaluationRootDomain(
            EvaluationSet::kLearnerResidualCompositionV1Screen) ==
        duel::evaluation::RootDomain{53120, 53136});
  Check(EvaluationRootDomain(
            EvaluationSet::kLearnerResidualCompositionV1Confirmation) ==
        duel::evaluation::RootDomain{53248, 53280});
  Check(EvaluationRootDomain(
            EvaluationSet::kLearnerNeuralPriorHeuristicLeafV1Screen) ==
        duel::evaluation::RootDomain{53376, 53392});
  Check(EvaluationRootDomain(
            EvaluationSet::kLearnerNeuralPriorHeuristicLeafV1Confirmation) ==
        duel::evaluation::RootDomain{53504, 53536});
  Check(EvaluationRootDomain(
            EvaluationSet::kLearnerOneStepPreferenceV1Screen) ==
        duel::evaluation::RootDomain{53632, 53648});
  Check(EvaluationRootDomain(
            EvaluationSet::kLearnerOneStepPreferenceV1Confirmation) ==
        duel::evaluation::RootDomain{53760, 53792});
  Check(EvaluationRootDomain(
            EvaluationSet::kLearnerOneStepPreferenceV1Replication) ==
        duel::evaluation::RootDomain{53888, 53952});
  Check(EvaluationRootDomain(
            EvaluationSet::kLearnerPublicAgeRouterV1Screen) ==
        duel::evaluation::RootDomain{54016, 54032});
  Check(EvaluationRootDomain(
            EvaluationSet::kLearnerPublicAgeRouterV1Confirmation) ==
        duel::evaluation::RootDomain{54144, 54176});
  Check(EvaluationRootDomain(
            EvaluationSet::kLearnerPublicAgeRouterV1Replication) ==
        duel::evaluation::RootDomain{54272, 54336});
  Check(EvaluationRootDomain(
            EvaluationSet::kLearnerAnchoredStructuredV1Screen) ==
        duel::evaluation::RootDomain{54400, 54416});
  Check(EvaluationRootDomain(
            EvaluationSet::kLearnerAnchoredStructuredV1Confirmation) ==
        duel::evaluation::RootDomain{54528, 54560});
  Check(EvaluationRootDomain(
            EvaluationSet::kLearnerAnchoredStructuredV1Replication) ==
        duel::evaluation::RootDomain{54656, 54720});
  Check(EvaluationRootDomain(
            EvaluationSet::kLearnerAnchoredFrozenV1Screen) ==
        duel::evaluation::RootDomain{54784, 54800});
  Check(EvaluationRootDomain(
            EvaluationSet::kLearnerAnchoredFrozenV1Confirmation) ==
        duel::evaluation::RootDomain{54912, 54944});
  Check(EvaluationRootDomain(
            EvaluationSet::kLearnerAnchoredFrozenV1Replication) ==
        duel::evaluation::RootDomain{55040, 55104});
  Check(EvaluationRootDomain(
            EvaluationSet::kLearnerAnchoredRuntimeFrozenV1Screen) ==
        duel::evaluation::RootDomain{55168, 55184});
  Check(EvaluationRootDomain(
            EvaluationSet::kLearnerAnchoredRuntimeFrozenV1Confirmation) ==
        duel::evaluation::RootDomain{55296, 55328});
  Check(EvaluationRootDomain(
            EvaluationSet::kLearnerAnchoredRuntimeFrozenV1Replication) ==
        duel::evaluation::RootDomain{55424, 55488});
  Check(EvaluationRootDomain(
            EvaluationSet::kLearnerPopulationCrossplayV1Development) ==
        duel::evaluation::RootDomain{57216, 57280});
  Check(EvaluationRootDomain(
            EvaluationSet::kLearnerPopulationCrossplayV1Confirmation) ==
        duel::evaluation::RootDomain{57280, 57344});
  Check(EvaluationRootDomain(
            EvaluationSet::kLearnerRegularizedPgV1Calibration) ==
        duel::evaluation::RootDomain{57344, 57360});
  Check(EvaluationRootDomain(
            EvaluationSet::kLearnerRegularizedPgV1Development) ==
        duel::evaluation::RootDomain{57360, 57424});
  Check(EvaluationRootDomain(EvaluationSet::kSelection) ==
        duel::evaluation::RootDomain{60000, 60512});
  Check(EvaluationRootDomain(EvaluationSet::kNeuralValidation) ==
        duel::evaluation::RootDomain{60512, 61536});
  Check(EvaluationRootDomain(EvaluationSet::kTestV1) ==
        duel::evaluation::RootDomain{40000, 48192});
  Check(IsRootRangeInDomain(EvaluationSet::kDevelopment, 31280, 128));
  Check(IsRootRangeInDomain(EvaluationSet::kTune, 31408, 128));
  Check(IsRootRangeInDomain(EvaluationSet::kHoldout, 31536, 128));
  Check(IsRootRangeInDomain(EvaluationSet::kValidation, 31664, 256));
  Check(IsRootRangeInDomain(EvaluationSet::kLearnerAblationV1Screen,
                            50256, 16));
  Check(IsRootRangeInDomain(
      EvaluationSet::kLearnerAblationV1Confirmation, 50384, 32));
  Check(IsRootRangeInDomain(EvaluationSet::kLearnerAblationV2Screen,
                            50512, 16));
  Check(IsRootRangeInDomain(
      EvaluationSet::kLearnerAblationV2Confirmation, 50640, 32));
  Check(IsRootRangeInDomain(EvaluationSet::kLearnerReplicationV1,
                            50800, 64));
  Check(IsRootRangeInDomain(EvaluationSet::kLearnerRecoveryV1Screen,
                            50928, 16));
  Check(IsRootRangeInDomain(EvaluationSet::kLearnerRecoveryV1Confirmation,
                            51056, 32));
  Check(IsRootRangeInDomain(EvaluationSet::kLearnerRecoveryV2Screen,
                            51200, 16));
  Check(IsRootRangeInDomain(EvaluationSet::kLearnerRecoveryV2Confirmation,
                            51328, 32));
  Check(IsRootRangeInDomain(
      EvaluationSet::kLearnerMultigenerationV1Confirmation, 51456, 32));
  Check(IsRootRangeInDomain(
      EvaluationSet::kLearnerMultigenerationV2Confirmation, 51584, 32));
  Check(IsRootRangeInDomain(
      EvaluationSet::kLearnerMultigenerationReplicationV1, 51712, 64));
  Check(IsRootRangeInDomain(EvaluationSet::kLearnerSuccessConditioningV1Screen,
                            51840, 16));
  Check(IsRootRangeInDomain(
      EvaluationSet::kLearnerSuccessConditioningV1Confirmation, 51968, 32));
  Check(IsRootRangeInDomain(EvaluationSet::kLearnerOneStepDaggerV1Screen,
                            52096, 16));
  Check(IsRootRangeInDomain(
      EvaluationSet::kLearnerOneStepDaggerV1Confirmation, 52224, 32));
  Check(IsRootRangeInDomain(EvaluationSet::kLearnerOneStepCrossfitV1Screen,
                            52352, 16));
  Check(IsRootRangeInDomain(
      EvaluationSet::kLearnerOneStepCrossfitV1Confirmation, 52480, 32));
  Check(IsRootRangeInDomain(EvaluationSet::kLearnerOneStepHalfstepV1Screen,
                            52608, 16));
  Check(IsRootRangeInDomain(
      EvaluationSet::kLearnerOneStepHalfstepV1Confirmation, 52736, 32));
  Check(IsRootRangeInDomain(EvaluationSet::kLearnerSeatRouterV1Screen,
                            52864, 16));
  Check(IsRootRangeInDomain(
      EvaluationSet::kLearnerSeatRouterV1Confirmation, 52992, 32));
  Check(IsRootRangeInDomain(
      EvaluationSet::kLearnerResidualCompositionV1Screen, 53120, 16));
  Check(IsRootRangeInDomain(
      EvaluationSet::kLearnerResidualCompositionV1Confirmation, 53248, 32));
  Check(IsRootRangeInDomain(
      EvaluationSet::kLearnerNeuralPriorHeuristicLeafV1Screen, 53376, 16));
  Check(IsRootRangeInDomain(
      EvaluationSet::kLearnerNeuralPriorHeuristicLeafV1Confirmation,
      53504, 32));
  Check(IsRootRangeInDomain(
      EvaluationSet::kLearnerOneStepPreferenceV1Screen, 53632, 16));
  Check(IsRootRangeInDomain(
      EvaluationSet::kLearnerOneStepPreferenceV1Confirmation, 53760, 32));
  Check(IsRootRangeInDomain(
      EvaluationSet::kLearnerOneStepPreferenceV1Replication, 53888, 64));
  Check(IsRootRangeInDomain(
      EvaluationSet::kLearnerPublicAgeRouterV1Screen, 54016, 16));
  Check(IsRootRangeInDomain(
      EvaluationSet::kLearnerPublicAgeRouterV1Confirmation, 54144, 32));
  Check(IsRootRangeInDomain(
      EvaluationSet::kLearnerPublicAgeRouterV1Replication, 54272, 64));
  Check(IsRootRangeInDomain(
      EvaluationSet::kLearnerAnchoredStructuredV1Screen, 54400, 16));
  Check(IsRootRangeInDomain(
      EvaluationSet::kLearnerAnchoredStructuredV1Confirmation, 54528, 32));
  Check(IsRootRangeInDomain(
      EvaluationSet::kLearnerAnchoredStructuredV1Replication, 54656, 64));
  Check(IsRootRangeInDomain(
      EvaluationSet::kLearnerAnchoredFrozenV1Screen, 54784, 16));
  Check(IsRootRangeInDomain(
      EvaluationSet::kLearnerAnchoredFrozenV1Confirmation, 54912, 32));
  Check(IsRootRangeInDomain(
      EvaluationSet::kLearnerAnchoredFrozenV1Replication, 55040, 64));
  Check(IsRootRangeInDomain(
      EvaluationSet::kLearnerAnchoredRuntimeFrozenV1Screen, 55168, 16));
  Check(IsRootRangeInDomain(
      EvaluationSet::kLearnerAnchoredRuntimeFrozenV1Confirmation, 55296, 32));
  Check(IsRootRangeInDomain(
      EvaluationSet::kLearnerAnchoredRuntimeFrozenV1Replication, 55424, 64));
  Check(IsRootRangeInDomain(
      EvaluationSet::kLearnerPopulationCrossplayV1Development, 57216, 64));
  Check(IsRootRangeInDomain(
      EvaluationSet::kLearnerPopulationCrossplayV1Confirmation, 57280, 64));
  Check(IsRootRangeInDomain(
      EvaluationSet::kLearnerRegularizedPgV1Calibration, 57344, 16));
  Check(IsRootRangeInDomain(
      EvaluationSet::kLearnerRegularizedPgV1Development, 57360, 64));
  Check(!IsRootRangeInDomain(
      EvaluationSet::kLearnerOneStepPreferenceV1Screen, 53631, 16));
  Check(!IsRootRangeInDomain(
      EvaluationSet::kLearnerOneStepPreferenceV1Confirmation, 53760, 33));
  Check(!IsRootRangeInDomain(
      EvaluationSet::kLearnerOneStepPreferenceV1Replication, 53951, 2));
  Check(!IsRootRangeInDomain(
      EvaluationSet::kLearnerPublicAgeRouterV1Screen, 54015, 16));
  Check(!IsRootRangeInDomain(
      EvaluationSet::kLearnerPublicAgeRouterV1Confirmation, 54144, 33));
  Check(!IsRootRangeInDomain(
      EvaluationSet::kLearnerPublicAgeRouterV1Replication, 54335, 2));
  Check(!IsRootRangeInDomain(
      EvaluationSet::kLearnerAnchoredStructuredV1Screen, 54399, 16));
  Check(!IsRootRangeInDomain(
      EvaluationSet::kLearnerAnchoredStructuredV1Confirmation, 54528, 33));
  Check(!IsRootRangeInDomain(
      EvaluationSet::kLearnerAnchoredStructuredV1Replication, 54719, 2));
  Check(!IsRootRangeInDomain(
      EvaluationSet::kLearnerAnchoredFrozenV1Screen, 54783, 16));
  Check(!IsRootRangeInDomain(
      EvaluationSet::kLearnerAnchoredFrozenV1Confirmation, 54912, 33));
  Check(!IsRootRangeInDomain(
      EvaluationSet::kLearnerAnchoredFrozenV1Replication, 55103, 2));
  Check(!IsRootRangeInDomain(
      EvaluationSet::kLearnerAnchoredRuntimeFrozenV1Screen, 55167, 16));
  Check(!IsRootRangeInDomain(
      EvaluationSet::kLearnerAnchoredRuntimeFrozenV1Confirmation, 55296, 33));
  Check(!IsRootRangeInDomain(
      EvaluationSet::kLearnerAnchoredRuntimeFrozenV1Replication, 55487, 2));
  Check(!IsRootRangeInDomain(
      EvaluationSet::kLearnerPopulationCrossplayV1Development, 57215, 64));
  Check(!IsRootRangeInDomain(
      EvaluationSet::kLearnerPopulationCrossplayV1Confirmation, 57280, 65));
  Check(!IsRootRangeInDomain(
      EvaluationSet::kLearnerRegularizedPgV1Calibration, 57343, 16));
  Check(!IsRootRangeInDomain(
      EvaluationSet::kLearnerRegularizedPgV1Development, 57360, 65));
  Check(!IsRootRangeInDomain(EvaluationSet::kDevelopment, 24224, 128));
  Check(!IsRootRangeInDomain(EvaluationSet::kTune, 24352, 128));
  Check(!IsRootRangeInDomain(EvaluationSet::kHoldout, 24480, 128));
  Check(!IsRootRangeInDomain(EvaluationSet::kValidation, 30000, 256));
  Check(!IsRootRangeInDomain(EvaluationSet::kValidation, 31024, 256));
  Check(!IsRootRangeInDomain(EvaluationSet::kDevelopment, 31280, 0));
  Check(!IsRootRangeInDomain(EvaluationSet::kDevelopment, 31407, 2));
  Check(!IsRootRangeInDomain(EvaluationSet::kDevelopment, 31408, 1));
  Check(!IsRootRangeInDomain(EvaluationSet::kTune, 31407, 1));
  Check(!IsRootRangeInDomain(EvaluationSet::kTune, 31535, 2));
  Check(!IsRootRangeInDomain(EvaluationSet::kHoldout, 31535, 1));
  Check(!IsRootRangeInDomain(EvaluationSet::kHoldout, 31663, 2));
  Check(!IsRootRangeInDomain(EvaluationSet::kDevelopment, 23840, 128));
  Check(!IsRootRangeInDomain(EvaluationSet::kTune, 23968, 128));
  Check(!IsRootRangeInDomain(EvaluationSet::kHoldout, 24096, 128));
  Check(!IsRootRangeInDomain(EvaluationSet::kDevelopment, 23456, 128));
  Check(!IsRootRangeInDomain(EvaluationSet::kTune, 23584, 128));
  Check(!IsRootRangeInDomain(EvaluationSet::kHoldout, 23712, 128));
  Check(!IsRootRangeInDomain(EvaluationSet::kDevelopment, 23072, 128));
  Check(!IsRootRangeInDomain(EvaluationSet::kTune, 23200, 128));
  Check(!IsRootRangeInDomain(EvaluationSet::kHoldout, 23328, 128));
  Check(!IsRootRangeInDomain(EvaluationSet::kDevelopment, 22816, 128));
  Check(!IsRootRangeInDomain(EvaluationSet::kTune, 22944, 64));
  Check(!IsRootRangeInDomain(EvaluationSet::kHoldout, 23008, 64));
  Check(!IsRootRangeInDomain(EvaluationSet::kDevelopment, 22304, 128));
  Check(!IsRootRangeInDomain(EvaluationSet::kTune, 22432, 64));
  Check(!IsRootRangeInDomain(EvaluationSet::kHoldout, 22496, 64));
  Check(!IsRootRangeInDomain(EvaluationSet::kDevelopment, 22560, 128));
  Check(!IsRootRangeInDomain(EvaluationSet::kTune, 22688, 64));
  Check(!IsRootRangeInDomain(EvaluationSet::kHoldout, 22752, 64));
  Check(!IsRootRangeInDomain(EvaluationSet::kDevelopment, 20000, 64));
  Check(!IsRootRangeInDomain(EvaluationSet::kTune, 22176, 64));
  Check(!IsRootRangeInDomain(EvaluationSet::kHoldout, 22240, 64));
  Check(!IsRootRangeInDomain(EvaluationSet::kTune, 22048, 64));
  Check(!IsRootRangeInDomain(EvaluationSet::kHoldout, 22112, 64));
  Check(!IsRootRangeInDomain(EvaluationSet::kTune, 21920, 64));
  Check(!IsRootRangeInDomain(EvaluationSet::kHoldout, 21984, 64));
  Check(!IsRootRangeInDomain(EvaluationSet::kTune, 21792, 64));
  Check(!IsRootRangeInDomain(EvaluationSet::kHoldout, 21856, 64));
  Check(!IsRootRangeInDomain(EvaluationSet::kTune, 21664, 64));
  Check(!IsRootRangeInDomain(EvaluationSet::kHoldout, 21728, 64));
  Check(!IsRootRangeInDomain(EvaluationSet::kTune, 21536, 64));
  Check(!IsRootRangeInDomain(EvaluationSet::kHoldout, 21600, 64));
  Check(!IsRootRangeInDomain(EvaluationSet::kTune, 21408, 64));
  Check(!IsRootRangeInDomain(EvaluationSet::kHoldout, 21472, 64));
  Check(!IsRootRangeInDomain(EvaluationSet::kTune, 21280, 64));
  Check(!IsRootRangeInDomain(EvaluationSet::kHoldout, 21344, 64));
  Check(!IsRootRangeInDomain(EvaluationSet::kTune, 21152, 64));
  Check(!IsRootRangeInDomain(EvaluationSet::kHoldout, 21216, 64));
  Check(!IsRootRangeInDomain(EvaluationSet::kTune, 21024, 64));
  Check(!IsRootRangeInDomain(EvaluationSet::kHoldout, 21088, 64));
  Check(!IsRootRangeInDomain(EvaluationSet::kTune, 20896, 64));
  Check(!IsRootRangeInDomain(EvaluationSet::kHoldout, 20960, 64));
  Check(!IsRootRangeInDomain(EvaluationSet::kTune, 20768, 64));
  Check(!IsRootRangeInDomain(EvaluationSet::kHoldout, 20832, 64));
  Check(!IsRootRangeInDomain(EvaluationSet::kTune, 20640, 64));
  Check(!IsRootRangeInDomain(EvaluationSet::kHoldout, 20704, 64));
  Check(!IsRootRangeInDomain(EvaluationSet::kTune, 20512, 64));
  Check(!IsRootRangeInDomain(EvaluationSet::kHoldout, 20576, 64));
  Check(!IsRootRangeInDomain(EvaluationSet::kTune, 20128, 64));
  Check(!IsRootRangeInDomain(EvaluationSet::kHoldout, 20192, 64));
  Check(!IsRootRangeInDomain(EvaluationSet::kTune, 20256, 64));
  Check(!IsRootRangeInDomain(EvaluationSet::kHoldout, 20320, 64));
  Check(!IsRootRangeInDomain(EvaluationSet::kTune, 20384, 64));
  Check(!IsRootRangeInDomain(EvaluationSet::kHoldout, 20448, 64));
  Check(!IsRootRangeInDomain(EvaluationSet::kValidation, 40000, 1));
  Check(!IsRootRangeInDomain(EvaluationSet::kValidation, UINT64_MAX, 1));
  Check(BeliefWord(knowledge_hash, 7) == 0x9730E05796A1FACCULL);
  Check(PlanningChanceWord(knowledge_hash, 42, 3, 1, 9) ==
        0x02295E4C5496C23BULL);
  Check(IsmctsBeliefWord(duel::evaluation::kIsmctsScheduleId,
                         knowledge_hash, 7) ==
        0x5B6D0CCD9DCF4D8FULL);
  Check(IsmctsChanceWord(duel::evaluation::kIsmctsScheduleId,
                         knowledge_hash, 7, 26, 9, 2, {1, 2, 3}) ==
        0x005581D7C5802048ULL);
  Check(duel::evaluation::kChanceSplitId ==
        0x4348414E43450001ULL);
  Check(duel::evaluation::kPolicySplitId ==
        0x504F4C4943590001ULL);
  Check(duel::evaluation::kBeliefSplitId ==
        0x42454C4945460001ULL);
  Check(duel::evaluation::kPlanningChanceSplitId ==
        0x504C414E43480001ULL);
  Check(duel::evaluation::kIsmctsSplitId ==
        0x49534D4354530001ULL);
  Check(duel::evaluation::kIsmctsScheduleId ==
        0x5343484544554C31ULL);
  Check(duel::evaluation::kIsmctsBeliefLane ==
        0x42454C4945460001ULL);
  Check(duel::evaluation::kIsmctsChanceLane ==
        0x4348414E43450001ULL);
  Check(duel::evaluation::kChanceSplitId !=
        duel::evaluation::kPolicySplitId);
  Check(duel::evaluation::kChanceSplitId !=
        duel::evaluation::kBeliefSplitId);
  Check(duel::evaluation::kChanceSplitId !=
        duel::evaluation::kPlanningChanceSplitId);
  Check(duel::evaluation::kPolicySplitId !=
        duel::evaluation::kBeliefSplitId);
  Check(duel::evaluation::kPolicySplitId !=
        duel::evaluation::kPlanningChanceSplitId);
  Check(duel::evaluation::kBeliefSplitId !=
        duel::evaluation::kPlanningChanceSplitId);
  Check(duel::evaluation::kUniformPolicyId ==
        0x554E49464F524D01ULL);
  Check(open_spiel::seven_wonders_duel::GreedyPolicyId() ==
        0xA35B785804E78525ULL);
  Check(open_spiel::seven_wonders_duel::GreedyPolicyHash() ==
        "a35b785804e78525");
  Check(open_spiel::seven_wonders_duel::OneStepPolicyId() ==
        0x770259415840D80EULL);
  Check(open_spiel::seven_wonders_duel::OneStepPolicyHash() ==
        "770259415840d80e");

  using open_spiel::seven_wonders_duel::GetIsmctsConfig;
  using open_spiel::seven_wonders_duel::IsmctsConfig;
  using open_spiel::seven_wonders_duel::IsmctsPolicyCanonicalBytes;
  using open_spiel::seven_wonders_duel::IsmctsPolicyContractSha256;
  using open_spiel::seven_wonders_duel::IsmctsPolicyId;
  using open_spiel::seven_wonders_duel::IsmctsProfile;
  Check(GetIsmctsConfig(IsmctsProfile::kL0) ==
        IsmctsConfig{"ismcts:l0", 0, 8, 256, 1, 0, 0, 0, 8192});
  Check(GetIsmctsConfig(IsmctsProfile::kL1) ==
        IsmctsConfig{"ismcts:l1", 256, 8, 256, 2, 128, 1.0 / 256.0,
                     1.0 / 8.0, 8192});
  Check(GetIsmctsConfig(IsmctsProfile::kL2) ==
        IsmctsConfig{"ismcts:l2", 256, 8, 256, 2, 128, 1.0 / 256.0,
                     1.0 / 8.0, 7168});
  Check(GetIsmctsConfig(IsmctsProfile::kL3) ==
        IsmctsConfig{"ismcts:l3", 256, 8, 256, 2, 128, 1.0 / 256.0,
                     1.0 / 8.0, 6144});
  const std::array<IsmctsProfile, 4> profiles{
      IsmctsProfile::kL0, IsmctsProfile::kL1,
      IsmctsProfile::kL2, IsmctsProfile::kL3};
  const std::array<std::string_view, 4> hashes{
      "46908ecc4a35137e69717f91df4a745dfe3deece2ebcda215aef120715220489",
      "cf11748163f8378038ffbeaff4c19d7bf6538c9e56bc0fdf6645101ce776496b",
      "a4080a20883121488cd6042022943a54106431bd2b79dc74c27d9cb4cb89c1e0",
      "5c3bdda5804f50c56973cf9d299a76aba0cd05a2caada566c571a62004b0136d"};
  const std::array<std::uint64_t, 4> ids{
      0x46908ECC4A35137EULL, 0xCF11748163F83780ULL,
      0xA4080A2088312148ULL, 0x5C3BDDA5804F50C5ULL};
  const std::array<std::string_view, 4> margins{
      "0", "1/256", "1/256", "1/256"};
  const std::array<std::string_view, 4> uct_explorations{
      "0", "1/8", "1/8", "1/8"};
  const std::array<std::string_view, 4> leaf_scales{
      "8192", "8192", "7168", "6144"};
  for (std::size_t index = 0; index < profiles.size(); ++index) {
    const IsmctsConfig& config = GetIsmctsConfig(profiles[index]);
    Check(IsmctsPolicyCanonicalBytes(profiles[index]) ==
          ExpectedIsmctsCanonicalBytes(
              config.token, config.simulations, config.maximum_choice_depth,
              config.proof_transitions_per_root_action,
              config.root_action_limit, config.root_sample_rounds,
              margins[index], uct_explorations[index],
              leaf_scales[index]));
    Check(IsmctsPolicyContractSha256(profiles[index]) == hashes[index]);
    Check(IsmctsPolicyId(profiles[index]) == ids[index]);
    for (std::size_t other = 0; other < index; ++other) {
      Check(IsmctsPolicyContractSha256(profiles[index]) !=
            IsmctsPolicyContractSha256(profiles[other]));
      Check(IsmctsPolicyId(profiles[index]) != IsmctsPolicyId(profiles[other]));
    }
  }
  bool invalid_profile_rejected = false;
  try {
    GetIsmctsConfig(static_cast<IsmctsProfile>(4));
  } catch (const std::invalid_argument&) {
    invalid_profile_rejected = true;
  }
  Check(invalid_profile_rejected);
  bool unsorted_candidates_rejected = false;
  try {
    IsmctsChanceWord(0x123456789ABCDEF0ULL, knowledge_hash, 7,
                     26, 9, 2, {2, 1});
  } catch (const std::invalid_argument&) {
    unsorted_candidates_rejected = true;
  }
  Check(unsorted_candidates_rejected);

  Check(SampleIndex({0.2, 0.3, 0.5}, 0.0) == 0);
  Check(SampleIndex({0.2, 0.3, 0.5}, 0.2) == 1);
  Check(SampleIndex({0.2, 0.3, 0.5}, 0.5) == 2);
  Check(SampleIndex({0.2, 0.3, 0.5}, 0.999999) == 2);

  const std::vector<double> logit_probabilities =
      MaskedLogitsToProbabilities(
          {-1.0e9, 1000.0, 1001.0, -1.0e9},
          {false, true, true, false});
  Check(logit_probabilities.size() == 2);
  Check(std::abs(logit_probabilities[0] - 0.2689414213699951) < 1e-15);
  Check(std::abs(logit_probabilities[1] - 0.7310585786300049) < 1e-15);
  bool illegal_logit_rejected = false;
  try {
    MaskedLogitsToProbabilities({0.0, 1.0}, {false, true});
  } catch (const std::invalid_argument&) {
    illegal_logit_rejected = true;
  }
  Check(illegal_logit_rejected);
  bool empty_legal_mask_rejected = false;
  try {
    MaskedLogitsToProbabilities({-1.0e9}, {false});
  } catch (const std::invalid_argument&) {
    empty_legal_mask_rejected = true;
  }
  Check(empty_legal_mask_rejected);

  const double chance = duel::evaluation::UnitInterval(
      ChanceWord(30000, 0, 0, {1, 2, 3}));
  Check(std::abs(chance - 0.1336294423185731) < 1e-16);
}
