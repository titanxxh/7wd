import assert from 'node:assert/strict';
import test from 'node:test';

import {
  advanceAiSession,
  aiPolicies,
  createAiActionRequest,
  createAiReplayValidationRequest,
  createAiSession,
  defaultPpoPolicyPath,
  drawHumanSeat,
  drawRootSeed,
  greedyPolicy,
  oneStepPolicy,
  parseAiSession,
  policyCatalog,
  policyContract,
  policyTimeoutMs,
  ppo50mPolicy,
  s2Update602Policy,
  s2Update704Policy,
  sessionContracts,
  strategistPolicy,
  tunedGreedyS1Policy,
  uniformPolicy,
} from './ai-session.mjs';

function randomSource(value) {
  return {
    getRandomValues(array) {
      array[0] = value;
      return array;
    },
  };
}

test('new matches can draw either human seat and a valid root seed', () => {
  assert.equal(drawHumanSeat(randomSource(0)), 0);
  assert.equal(drawHumanSeat(randomSource(1)), 1);
  assert.equal(drawRootSeed(randomSource(0)), 1);
  assert.equal(drawRootSeed(randomSource(6)), 7);
  assert.equal(drawRootSeed(randomSource(0xffffffff)), 4);
});

test('default session and request IDs work without crypto.randomUUID', () => {
  const descriptor = Object.getOwnPropertyDescriptor(globalThis, 'crypto');
  Object.defineProperty(globalThis, 'crypto', {
    configurable: true,
    value: randomSource(7),
  });
  try {
    const session = createAiSession({
      snapshot: {
        activePlayerId: 1,
        chance: { cursor: 0, tape: [] },
      },
      humanSeat: 1,
      rootSeed: 7,
    });

    assert.equal(session.sessionId, '07000000-0000-4000-8000-000000000000');
    assert.equal(
      createAiActionRequest(session).request.request_id,
      '07000000-0000-4000-8000-000000000000',
    );
    assert.equal(
      createAiReplayValidationRequest(session).request.request_id,
      '07000000-0000-4000-8000-000000000000',
    );
  } finally {
    if (descriptor) {
      Object.defineProperty(globalThis, 'crypto', descriptor);
    } else {
      delete globalThis.crypto;
    }
  }
});

test('AI catalog exposes every local opponent contract in menu order', () => {
  assert.deepEqual(aiPolicies.map(policy => policy.id), [
    'uniform',
    'greedy:v1',
    'greedy-tuned:v1:67,8000,6873,4,370,408,2022,2060,233,1,8000',
    'one_step:v1',
    'strategist:v1',
    's2-602',
    's2-704',
    'ppo-50m',
  ]);
  assert.equal(aiPolicies[0], uniformPolicy);
  assert.equal(aiPolicies[1], greedyPolicy);
  assert.equal(aiPolicies[3], oneStepPolicy);
  assert.equal(aiPolicies.at(-1), ppo50mPolicy);
  assert.deepEqual(ppo50mPolicy, {
    id: 'ppo-50m',
    policyId: '1113273750196487997',
    policyHash: '8b0103133257cd30774f1bd6cd6202018067aa2c892d83d56624a7a3d058f809',
    runnerToken: defaultPpoPolicyPath,
  });
  // Identities observed from the C++ serve ready lines (strategist v8 included).
  assert.deepEqual(policyContract(strategistPolicy), {
    id: 'strategist:v1', policyId: '9426391285612411868', policyHash: '82d144ee5cc3fbdc',
  });
  assert.deepEqual(policyContract(tunedGreedyS1Policy), {
    id: 'greedy-tuned:v1:67,8000,6873,4,370,408,2022,2060,233,1,8000',
    policyId: '16891602072339161648',
    policyHash: 'ea6b0696d9072230',
  });
  // ISMCTS is not offered.
  assert.equal(aiPolicies.some(policy => policy.id.startsWith('ismcts:')), false);
  // 602 is identified by its read-only source checkpoint and the ladder
  // candidate sampling stream, never by a substitute policy.
  assert.equal(s2Update602Policy.policyId, '2026121601');
  assert.equal(s2Update602Policy.policyHash,
    '2b848e9e5a6e69c9630a1a00e96349dae742838f65ef86fefeb690861a812f6b');
  assert.equal(s2Update602Policy.logits, true);
  assert.notEqual(s2Update602Policy.policyHash, ppo50mPolicy.policyHash);
  // 704 is the training run's own export, identified by that file's SHA-256;
  // it samples on the same ladder candidate stream as 602 did in its
  // acceptance evaluation, so only the hash tells the two apart.
  assert.deepEqual(s2Update704Policy, {
    id: 's2-704',
    policyId: '2026121601',
    policyHash: '3ca8d6fe1d4010a77531729afcba5183f9b0db73f8163f321f26742384ded07b',
    runnerToken: 'artifacts/local-play/models/s2-704/actor-00704.ts',
    logits: true,
  });
  assert.notEqual(s2Update704Policy.policyHash, s2Update602Policy.policyHash);
  for (const policy of aiPolicies) assert.ok(policyCatalog[policy.id]?.label, policy.id);
  assert.ok(policyTimeoutMs(strategistPolicy) >= 60000);
});

test('every catalog policy identity survives session revisions and parsing', () => {
  for (const policy of aiPolicies) {
    const session = createAiSession({
      snapshot: {
        stateId: 5,
        activePlayerId: 1,
        chance: { mode: 'record', cursor: 0, tape: [], invocations: [] },
      },
      humanSeat: 1,
      rootSeed: 7,
      sessionId: policy.id,
      ai: policy,
    });
    const next = advanceAiSession(session, {
      snapshot: session.snapshot,
      canonicalActions: ['select_wonder(wonderId=1)'],
      aiDecisions: 1,
    });
    assert.deepEqual(parseAiSession(JSON.stringify(next)), next);
    assert.deepEqual(next.ai, policyContract(policy));
  }
});

test('PPO session identity is independent of its server-side checkpoint path', () => {
  const session = createAiSession({
    snapshot: {
      stateId: 5,
      activePlayerId: 1,
      chance: { mode: 'record', cursor: 0, tape: [], invocations: [] },
    },
    humanSeat: 1,
    rootSeed: 7,
    sessionId: 'ppo-session',
    ai: ppo50mPolicy,
  });
  const movedPolicy = { ...ppo50mPolicy, runnerToken: '/srv/models/policy.ts' };

  assert.equal(Object.hasOwn(session.ai, 'runnerToken'), false);
  assert.deepEqual(
    parseAiSession(JSON.stringify(session), { policies: [movedPolicy] }),
    session,
  );
});

test('AI sessions persist the final v1 recovery contract', () => {
  const snapshot = {
    activePlayerId: 1,
    chance: { cursor: 1, tape: [{ semantic_scope_id: 0 }] },
  };

  const session = createAiSession({
    snapshot,
    humanSeat: 1,
    rootSeed: 7,
    sessionId: 'session-1',
  });

  assert.deepEqual(session, {
    schemaVersion: 1,
    sessionId: 'session-1',
    revision: 0,
    snapshotVersion: 1,
    contracts: sessionContracts,
    ai: greedyPolicy,
    humanSeat: 1,
    rootSeed: 7,
    nextAiDecisionIndex: 0,
    canonicalHistory: [],
    snapshot,
  });
});

test('AI action requests carry replay data but never the PHP snapshot', () => {
  const session = createAiSession({
    snapshot: {
      activePlayerId: 1,
      chance: {
        cursor: 1,
        tape: [{ operation: 'shuffle', semantic_scope_id: 0 }],
      },
    },
    humanSeat: 1,
    rootSeed: 7,
    sessionId: 'session-1',
  });

  const request = createAiActionRequest(session, 'request-1');

  assert.deepEqual(request, {
    policy: greedyPolicy,
    request: {
      request_id: 'request-1',
      game_action_registry_version: 1,
      game_action_registry_sha256: sessionContracts.gameActionRegistrySha256,
      chance_scope_registry_version: 1,
      chance_scope_registry_sha256: sessionContracts.chanceScopeRegistrySha256,
      root_seed: 7,
      ai_seat: 0,
      decision_index: 0,
      chance_tape: [{ operation: 'shuffle', semantic_scope_id: 0 }],
      history: [],
    },
  });
  assert.equal(JSON.stringify(request).includes('snapshot'), false);
});

test('successful actions create a new revision without mutating the old session', () => {
  const session = createAiSession({
    snapshot: { activePlayerId: 1, chance: { cursor: 0, tape: [] } },
    humanSeat: 1,
    rootSeed: 7,
    sessionId: 'session-1',
  });
  const nextSnapshot = { activePlayerId: 2, chance: { cursor: 0, tape: [] } };

  const next = advanceAiSession(session, {
    snapshot: nextSnapshot,
    canonicalActions: ['select_wonder(wonderId=10)'],
    aiDecisions: 1,
  });

  assert.equal(session.revision, 0);
  assert.deepEqual(session.canonicalHistory, []);
  assert.deepEqual(next, {
    ...session,
    revision: 1,
    nextAiDecisionIndex: 1,
    canonicalHistory: ['select_wonder(wonderId=10)'],
    snapshot: nextSnapshot,
  });
});

test('stored AI sessions are accepted only when every v1 envelope field is valid', () => {
  const session = createAiSession({
    snapshot: {
      stateId: 5,
      activePlayerId: 1,
      chance: {
        mode: 'record',
        cursor: 1,
        tape: [{ operation: 'shuffle' }],
        invocations: [],
      },
    },
    humanSeat: 0,
    rootSeed: 2147483646,
    sessionId: 'session-1',
  });
  assert.deepEqual(parseAiSession(JSON.stringify(session)), session);

  const invalid = [
    value => { value.schemaVersion = 2; },
    value => { value.sessionId = ''; },
    value => { value.revision = -1; },
    value => { value.snapshotVersion = 2; },
    value => { value.contracts.gameActionRegistrySha256 = 'wrong'; },
    value => { value.ai.policyId = 11771134370497660197; },
    value => { value.ai.policyId = '011771134370497660197'; },
    value => { value.ai.policyHash = 'wrong'; },
    value => { value.humanSeat = 2; },
    value => { value.rootSeed = 0; },
    value => { value.rootSeed = 2147483647; },
    value => { value.nextAiDecisionIndex = -1; },
    value => { value.canonicalHistory = [1]; },
    value => { value.snapshot.activePlayerId = 3; },
    value => { value.snapshot.chance.cursor = 2; },
    value => { value.thinking = true; },
    value => { value.error = 'worker failed'; },
    value => { value.requestId = 'pending'; },
    value => { value.pending = true; },
    value => { value.actor = 0; },
    value => { value.terminal = false; },
    value => { value.payment = 'wood'; },
  ];
  for (const mutate of invalid) {
    const value = structuredClone(session);
    mutate(value);
    assert.throws(() => parseAiSession(JSON.stringify(value)), /stored AI session/i);
  }
  assert.throws(() => parseAiSession('{'), /stored AI session/i);
  assert.throws(() => parseAiSession(null), /stored AI session/i);
});

test('stored AI sessions reject impossible decision counts and unrecognized policies', () => {
  const session = createAiSession({
    snapshot: {
      stateId: 5,
      activePlayerId: 1,
      chance: { mode: 'record', cursor: 0, tape: [], invocations: [] },
    },
    humanSeat: 1,
    rootSeed: 7,
    sessionId: 'session-1',
  });
  session.nextAiDecisionIndex = 1;
  assert.throws(() => parseAiSession(JSON.stringify(session)), /stored AI session/i);

  session.nextAiDecisionIndex = 0;
  session.ai = { id: 'unknown:v1', policyId: '1', policyHash: 'unknown' };
  assert.throws(() => parseAiSession(JSON.stringify(session)), /stored AI session/i);

  // 602 and 704 share the ladder candidate stream; a stored match never
  // resolves to the other one through a mixed identity.
  for (const [policy, other] of [[s2Update602Policy, s2Update704Policy], [s2Update704Policy, s2Update602Policy]]) {
    session.ai = { ...policyContract(policy), policyHash: other.policyHash };
    assert.throws(() => parseAiSession(JSON.stringify(session)), /stored AI session/i);
    session.ai = policyContract(policy);
    assert.equal(parseAiSession(JSON.stringify(session)).ai.policyHash, policy.policyHash);
  }
});

test('stored revision is derived exactly from committed PHP transactions', () => {
  const snapshot = {
    stateId: 5,
    activePlayerId: 1,
    chance: { mode: 'record', cursor: 0, tape: [], invocations: [] },
  };
  const session = createAiSession({
    snapshot,
    humanSeat: 1,
    rootSeed: 7,
    sessionId: 'session-1',
  });
  const ordinary = advanceAiSession(session, {
    snapshot,
    canonicalActions: ['select_wonder(wonderId=1)'],
    aiDecisions: 1,
  });
  assert.deepEqual(parseAiSession(JSON.stringify(ordinary)), ordinary);
  assert.throws(
    () => parseAiSession(JSON.stringify({ ...ordinary, revision: 0 })),
    /stored AI session/i,
  );

  const atomicPayment = advanceAiSession(session, {
    snapshot,
    canonicalActions: [
      'construct_building(buildingId=74)',
      'choose_payment_symbol(wood)',
    ],
    aiDecisions: 2,
  });
  assert.deepEqual(parseAiSession(JSON.stringify(atomicPayment)), atomicPayment);
});
