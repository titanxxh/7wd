import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import test from 'node:test';

import { recoverAiSession } from './ai-recovery.mjs';
import {
  createAiSession,
  greedyPolicy,
  oneStepPolicy,
  ppo50mPolicy,
  sessionContracts,
  uniformPolicy,
} from './ai-session.mjs';
import { AiWorker } from './ai-worker.mjs';
import { chooseAction } from './auto-player.mjs';
import { callRuntime } from './runtime-client.mjs';

const runnerPath = process.env.DUEL_AI_RUNNER;
const atomicPaymentHistory = Object.freeze([
  'select_wonder(wonderId=10)',
  'select_wonder(wonderId=8)',
  'select_wonder(wonderId=13)',
  'choose_conspiracy(conspiracyId=9)',
  'choose_conspire_remnant_position(top=0)',
  'select_wonder(wonderId=2)',
  'select_wonder(wonderId=6)',
  'select_wonder(wonderId=12)',
  'construct_building(buildingId=78)',
  'place_influence(chamber=3)',
  'construct_building(buildingId=14)',
  'discard_building(buildingId=5)',
  'discard_building(buildingId=3)',
  'choose_and_place_divinity(divinityId=5,space=5)',
  'discard_building(buildingId=6)',
  'construct_building(buildingId=13)',
  'discard_building(buildingId=22)',
  'choose_and_place_divinity(divinityId=10,space=2)',
  'discard_building(buildingId=11)',
  'discard_building(buildingId=20)',
  'discard_building(buildingId=8)',
  'discard_building(buildingId=4)',
  'discard_building(buildingId=12)',
  'discard_building(buildingId=18)',
  'choose_and_place_divinity(divinityId=13,space=3)',
  'construct_building(buildingId=16)',
  'discard_building(buildingId=7)',
  'discard_building(buildingId=2)',
  'discard_building(buildingId=21)',
  'discard_building(buildingId=75)',
  'discard_building(buildingId=1)',
  'discard_building(buildingId=84)',
  'discard_building(buildingId=9)',
  'choose_and_place_divinity(divinityId=4,space=4)',
  'discard_building(buildingId=86)',
  'construct_building(buildingId=74)',
  'place_influence(chamber=1)',
  'choose_and_place_divinity(divinityId=9,space=1)',
  'discard_building(buildingId=10)',
  'discard_building(buildingId=23)',
  'select_start_player(playerId=1)',
  'construct_building(buildingId=36)',
  'construct_building(buildingId=82)',
  'choose_conspirator_place_influence()',
  'place_influence(chamber=3)',
  'construct_building(buildingId=37)',
  'choose_progress_token(progressTokenId=3)',
  'construct_building(buildingId=79)',
  'place_influence(chamber=5)',
  'discard_building(buildingId=46)',
  'construct_building(buildingId=81)',
  'choose_conspirator_place_influence()',
  'place_influence(chamber=3)',
  'discard_building(buildingId=45)',
  'discard_building(buildingId=44)',
  'construct_building(buildingId=35)',
  'choose_progress_token(progressTokenId=4)',
  'discard_building(buildingId=27)',
  'discard_building(buildingId=39)',
  'construct_building(buildingId=85)',
  'choose_conspirator_place_influence()',
  'place_influence(chamber=3)',
  'discard_building(buildingId=42)',
  'construct_building(buildingId=77)',
  'place_influence(chamber=3)',
  'discard_building(buildingId=30)',
  'discard_building(buildingId=26)',
  'discard_building(buildingId=41)',
  'discard_building(buildingId=38)',
  'discard_building(buildingId=32)',
  'discard_building(buildingId=31)',
  'discard_building(buildingId=33)',
  'construct_building(buildingId=40)',
  'choose_payment_symbol(coin)',
]);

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
  skip: runnerPath ? false : 'DUEL_AI_RUNNER is required for the real complete-match gate',
}, async () => {
  const results = [];
  for (const policy of [uniformPolicy, ppo50mPolicy, greedyPolicy, oneStepPolicy]) {
    const worker = new AiWorker({ runnerPath, policy });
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
  assert.equal(results.length, 8);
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
