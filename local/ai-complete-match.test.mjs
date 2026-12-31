import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import test from 'node:test';

import { recoverAiSession } from './ai-recovery.mjs';
import {
  aiPolicies,
  createAiSession,
  dinoBoardExpertPolicy,
  greedyPolicy,
  oneStepPolicy,
  policyTimeoutMs,
  s2Update602Policy,
  s2Update704Policy,
  ppo50mPolicy,
  sessionContracts,
  strategistPolicy,
  tunedGreedyS1Policy,
  uniformPolicy,
  v2J4U20BarePolicy,
  v2J4U20CheckpointSha256,
  v2J4U20G32Policy,
  v2J4U20G64Policy,
  v2U81BarePolicy,
  v2U81CheckpointSha256,
  v2U81G32Policy,
  v2U81G64Policy,
} from './ai-session.mjs';
import { AiWorker } from './ai-worker.mjs';
import { chooseAction } from './auto-player.mjs';
import { callRuntime } from './runtime-client.mjs';
import { atomicPaymentHistory } from './fixtures/atomic-payment-history.mjs';

const runnerPath = process.env.DUEL_AI_RUNNER;
const dinoEnabled = Boolean(process.env.DUEL_DINO_RUNNER && process.env.DINO_MODEL_DIR);
const v2Enabled = Boolean(
  process.env.DUEL_V2_RUNNER
  && (process.env.V2_U81_CHECKPOINT || process.env.V2_J4_U20_CHECKPOINT),
);

async function runMatch(worker, policy, { humanSeat, rootSeed }) {
  const bootstrap = await callRuntime({
    type: 'bootstrap',
    seed: rootSeed,
    chance: { mode: 'record' },
    rulesOnly: true,
  });
  let response = await callRuntime({
    type: 'view',
    snapshot: bootstrap.snapshot,
    viewerId: humanSeat + 1,
    rulesOnly: true,
  });
  const history = [];
  const humanTrace = [];
  const decisionIndices = [0, 0];
  const legalSetComparisonsBySeat = [0, 0];
  let aiActions = 0;
  let humanActions = 0;
  const legalSetMismatchDetails = [];
  const violations = {
    illegalActions: 0,
    legalSetMismatches: 0,
    replayMismatches: 0,
    unhandledErrors: 0,
    seatDrifts: 0,
  };

  while (response.gamedatas.gamestate.name !== 'gameEnd' && history.length < 240) {
    const actor = response.snapshot.activePlayerId - 1;
    const requestId = `${humanSeat}-${actor}-${history.length}`;
    const decision = await worker.request({
      request_id: requestId,
      game_action_registry_version: sessionContracts.gameActionRegistryVersion,
      game_action_registry_sha256: sessionContracts.gameActionRegistrySha256,
      chance_scope_registry_version: sessionContracts.chanceScopeRegistryVersion,
      chance_scope_registry_sha256: sessionContracts.chanceScopeRegistrySha256,
      root_seed: rootSeed,
      ai_seat: actor,
      decision_index: decisionIndices[actor],
      chance_tape: response.snapshot.chance.tape.slice(0, response.snapshot.chance.cursor),
      history,
      include_legal_actions: true,
    });
    if (!decision.ok && decision.error?.code === 'replay_mismatch') {
      violations.replayMismatches += 1;
    } else if (!decision.ok) {
      violations.unhandledErrors += 1;
    }
    assert.equal(decision.ok, true, decision.error?.message);
    assert.equal(decision.request_id, requestId);
    assert.equal(decision.policy_id, policy.policyId);
    assert.equal(decision.policy_hash, policy.policyHash);
    assert.ok(decision.legal_action_count > 0);
    const phpLegal = await callRuntime({
      type: 'validate_actions',
      snapshot: response.snapshot,
      viewerId: actor + 1,
      rulesOnly: true,
    });
    assert.equal(phpLegal.ok, true, phpLegal.error);
    const phpLegalActions = [...phpLegal.legal].sort();
    const cppLegalActions = [...decision.legal_actions].sort();
    legalSetComparisonsBySeat[actor] += 1;
    if (phpLegalActions.join('\0') !== cppLegalActions.join('\0')) {
      violations.legalSetMismatches += 1;
      legalSetMismatchDetails.push({
        historyLength: history.length,
        actor,
        phpOnly: phpLegalActions.filter(action => !cppLegalActions.includes(action)),
        cppOnly: cppLegalActions.filter(action => !phpLegalActions.includes(action)),
      });
    }
    let committed;
    let canonicalActions;
    if (actor === humanSeat) {
      const choice = chooseAction(response, 'draw', humanTrace);
      const payment = ['actionConstructBuilding', 'actionConstructWonder'].includes(choice.action)
        ? await callRuntime({
          type: 'payment_options',
          snapshot: response.snapshot,
          viewerId: humanSeat + 1,
          action: choice.action,
          data: choice.data,
          rulesOnly: true,
        })
        : { ok: true, options: [] };
      assert.equal(payment.ok, true, payment.error);
      committed = await callRuntime({
        type: 'action',
        snapshot: response.snapshot,
        viewerId: humanSeat + 1,
        action: choice.action,
        data: choice.data,
        ...(payment.options.length === 0 ? {} : { paymentSymbol: payment.options[0].symbol }),
        rulesOnly: true,
      });
      canonicalActions = committed.canonicalActions ?? [committed.canonicalAction];
      humanTrace.push({ ...choice, succeeded: committed.ok });
    } else {
      const actionIds = decision.action_ids ?? [decision.action_id];
      canonicalActions = decision.canonical_actions ?? [decision.canonical_action];
      committed = await callRuntime({
        type: 'canonical_action',
        snapshot: response.snapshot,
        viewerId: actor + 1,
        actionId: actionIds[0],
        canonicalAction: canonicalActions[0],
        ...(canonicalActions.length === 1 ? {} : {
          paymentActionId: actionIds[1],
          paymentCanonicalAction: canonicalActions[1],
        }),
        rulesOnly: true,
      });
    }
    if (!committed.ok) violations.illegalActions += 1;
    assert.equal(committed.ok, true, committed.error);
    assert.ok(canonicalActions.every(action => typeof action === 'string'));
    decisionIndices[actor] += canonicalActions.length;
    if (actor === humanSeat) humanActions += canonicalActions.length;
    else aiActions += canonicalActions.length;
    history.push(...canonicalActions);

    response = await callRuntime({
      type: 'view',
      snapshot: committed.snapshot,
      viewerId: humanSeat + 1,
      rulesOnly: true,
    });
    assert.equal(response.ok, true, response.error);
    if (Number(response.gamedatas.me_id) !== humanSeat + 1) violations.seatDrifts += 1;
    assert.equal(Number(response.gamedatas.me_id), humanSeat + 1);
    assert.deepEqual(response.snapshot, committed.snapshot);
  }

  assert.equal(response.gamedatas.gamestate.name, 'gameEnd');
  assert.ok(history.length <= 240);
  if (policy.id === dinoBoardExpertPolicy.id) {
    const session = {
      ...createAiSession({ snapshot: response.snapshot, humanSeat, rootSeed, ai: policy }),
      // Each compared turn commits one revision, including any atomic payment.
      revision: legalSetComparisonsBySeat[0] + legalSetComparisonsBySeat[1],
      nextAiDecisionIndex: aiActions,
      canonicalHistory: history,
    };
    const recovered = await recoverAiSession({
      serialized: JSON.stringify(session),
      callRuntime: request => callRuntime({ ...request, rulesOnly: true }),
      callAi: payload => worker.request(payload.request),
    });
    assert.deepEqual(recovered.session, session);
    assert.equal(recovered.terminal, true);
    assert.equal(recovered.shouldPlayAi, false);
  }
  return {
    policy: policy.id,
    humanSeat,
    aiSeat: 1 - humanSeat,
    rootSeed,
    canonicalActions: history.length,
    canonicalHash: createHash('sha256').update(JSON.stringify(history)).digest('hex'),
    aiDecisionIndex: decisionIndices[1 - humanSeat],
    aiActions,
    humanActions,
    legalSetComparisonsBySeat,
    legalSetMismatchDetails,
    violations,
  };
}

test('real PHP and all AI workers complete fixed-view matches from both human seats', {
  skip: runnerPath || dinoEnabled || v2Enabled
    ? false
    : 'Set DUEL_AI_RUNNER, DinoBoard paths, or V2 runner and checkpoint paths',
}, async () => {
  const results = [];
  const selected = process.env.LOCAL_AI_MATCH_POLICIES?.split(';')
    ?? (runnerPath ? undefined : [
      ...(dinoEnabled ? [dinoBoardExpertPolicy.id] : []),
      ...(process.env.DUEL_V2_RUNNER && process.env.V2_U81_CHECKPOINT
        ? [v2U81G64Policy.id, v2U81G32Policy.id, v2U81BarePolicy.id]
        : []),
      ...(process.env.DUEL_V2_RUNNER && process.env.V2_J4_U20_CHECKPOINT
        ? [v2J4U20G64Policy.id, v2J4U20G32Policy.id, v2J4U20BarePolicy.id]
        : []),
    ]);
  // DinoBoard needs both paths explicitly set. The legacy PPO needs its checkpoint.
  const policies = aiPolicies
    .filter(policy => policy.id !== dinoBoardExpertPolicy.id || dinoEnabled)
    .map(policy => (policy.id === dinoBoardExpertPolicy.id
      ? { ...policy, runnerToken: process.env.DINO_MODEL_DIR }
      : policy))
    .filter(policy => policy.id !== ppo50mPolicy.id || existsSync(ppo50mPolicy.runnerToken))
    .map(policy => (policy.id === s2Update602Policy.id && process.env.S2_602_ACTOR
      ? { ...policy, runnerToken: process.env.S2_602_ACTOR }
      : policy))
    .map(policy => (policy.id === s2Update704Policy.id && process.env.S2_704_ACTOR
      ? { ...policy, runnerToken: process.env.S2_704_ACTOR }
      : policy))
    .map(policy => (policy.search && policy.policyHash === v2U81CheckpointSha256 && process.env.V2_U81_CHECKPOINT
      ? { ...policy, runnerToken: process.env.V2_U81_CHECKPOINT }
      : policy))
    .map(policy => (policy.search && policy.policyHash === v2J4U20CheckpointSha256 && process.env.V2_J4_U20_CHECKPOINT
      ? { ...policy, runnerToken: process.env.V2_J4_U20_CHECKPOINT }
      : policy))
    // Optional semicolon-separated subset, so separate processes can share the gate.
    .filter(policy => !selected || selected.includes(policy.id));
  assert.ok(policies.length > 0 && (!selected || policies.length === selected.length));
  for (const policy of policies) {
    if (policy.id === s2Update704Policy.id) {
      // The runner echoes the hash it is given; only the file proves it is 704.
      assert.equal(createHash('sha256').update(readFileSync(policy.runnerToken)).digest('hex'),
        policy.policyHash, `${policy.runnerToken} is not the formal 704 export`);
    }
    if (policy.id === dinoBoardExpertPolicy.id) {
      const hash = createHash('sha256');
      for (const name of ['sevenwondersduel_2p.onnx', 'sevenwondersduel_belief_2p.onnx']) {
        hash.update(readFileSync(join(policy.runnerToken, name)));
      }
      assert.equal(hash.digest('hex'), policy.policyHash, 'DinoBoard network pair SHA256 mismatch');
    }
    const worker = new AiWorker({
      runnerPath: policy.id === dinoBoardExpertPolicy.id ? process.env.DUEL_DINO_RUNNER
        : policy.search ? process.env.DUEL_V2_RUNNER ?? 'local/v2/serve.py' : runnerPath,
      policy,
      timeoutMs: policyTimeoutMs(policy),
    });
    try {
      for (const match of [
        { humanSeat: 0, rootSeed: 7 },
        { humanSeat: 1, rootSeed: 11 },
      ]) {
        const result = await runMatch(worker, policy, match);
        assert.ok(result.aiActions > 0 && result.humanActions > 0);
        assert.ok(result.legalSetComparisonsBySeat.every(count => count > 0));
        assert.equal(result.aiDecisionIndex, result.aiActions);
        assert.deepEqual(result.violations, {
          illegalActions: 0,
          legalSetMismatches: 0,
          replayMismatches: 0,
          unhandledErrors: 0,
          seatDrifts: 0,
        }, JSON.stringify(result.legalSetMismatchDetails));
        results.push(result);
      }
    } finally {
      worker.close();
    }
  }
  assert.equal(results.length, 2 * policies.length);
  for (const policy of [
    uniformPolicy, greedyPolicy, tunedGreedyS1Policy, oneStepPolicy,
    strategistPolicy, s2Update602Policy, s2Update704Policy,
    v2U81G64Policy, v2U81G32Policy, v2U81BarePolicy,
    v2J4U20G64Policy, v2J4U20G32Policy, v2J4U20BarePolicy,
    ...(dinoEnabled ? [dinoBoardExpertPolicy] : []),
  ].filter(policy => !selected || selected.includes(policy.id))) {
    const matches = results.filter(result => result.policy === policy.id);
    assert.deepEqual(matches.map(result => result.humanSeat), [0, 1], policy.id);
  }
  console.log(`local AI complete-match acceptance: ${JSON.stringify(results)}`);
});

test('real PHP and C++ recover a committed atomic Decree payment', {
  skip: runnerPath ? false : 'DUEL_AI_RUNNER is required for the atomic recovery gate',
}, async () => {
  const worker = new AiWorker({ runnerPath, policy: uniformPolicy, timeoutMs: 10000 });
  try {
    const replayed = await callRuntime({
      type: 'replay',
      rootSeed: 2,
      canonicalHistory: atomicPaymentHistory,
      viewerId: 2,
      rulesOnly: true,
    });
    assert.equal(replayed.ok, true, replayed.error);
    assert.deepEqual(atomicPaymentHistory.slice(-2), [
      'construct_building(buildingId=40)',
      'choose_payment_symbol(coin)',
    ]);
    const session = {
      ...createAiSession({
        snapshot: replayed.snapshot,
        humanSeat: 1,
        rootSeed: 2,
        sessionId: 'atomic-payment-recovery',
        ai: uniformPolicy,
      }),
      revision: atomicPaymentHistory.length - 1,
      nextAiDecisionIndex: 43,
      canonicalHistory: [...atomicPaymentHistory],
    };
    const recovered = await recoverAiSession({
      serialized: JSON.stringify(session),
      createRequestId: () => 'atomic-payment-recovery',
      callRuntime: request => callRuntime({ ...request, rulesOnly: true }),
      callAi: payload => worker.request(payload.request),
    });

    assert.deepEqual(recovered.session, session);
    assert.deepEqual(recovered.view.snapshot, replayed.snapshot);
  } finally {
    worker.close();
  }
});
