import assert from 'node:assert/strict';
import test from 'node:test';

import { recoverAiSession } from './ai-recovery.mjs';
import {
  createAiSession,
  defaultPpoPolicyPath,
  ppo50mPolicy,
} from './ai-session.mjs';
import { createBrowserSession } from './browser-session.mjs';
import { callRuntime as callPhpRuntime } from './runtime-client.mjs';

function storedSession({ humanSeat, actor }) {
  return createAiSession({
    snapshot: {
      stateId: 5,
      activePlayerId: actor + 1,
      chance: { mode: 'record', cursor: 0, tape: [], invocations: [] },
    },
    humanSeat,
    rootSeed: 7,
    sessionId: `seat-${humanSeat}`,
  });
}

function validation(session, { terminal = false, actor = session.snapshot.activePlayerId - 1 } = {}) {
  return {
    ok: true,
    request_id: 'recovery-request',
    validation: {
      terminal,
      actor: terminal ? null : actor,
      ai_decision_count: session.nextAiDecisionIndex,
      history_size: session.canonicalHistory.length,
      chance_cursor: session.snapshot.chance.cursor,
    },
    policy_id: session.ai.policyId,
    policy_hash: session.ai.policyHash,
    policy_token: session.ai.id,
  };
}

async function recoverPosition({ humanSeat, actor, state = 'playerTurn' }) {
  const session = storedSession({ humanSeat, actor });
  const terminal = state === 'gameEnd';
  const view = {
    ok: true,
    snapshot: structuredClone(session.snapshot),
    gamedatas: { me_id: humanSeat + 1, gamestate: { name: state } },
    viewHtml: '<div></div>',
  };
  const calls = [];
  const recovered = await recoverAiSession({
    serialized: JSON.stringify(session),
    createRequestId: () => 'recovery-request',
    async callRuntime(request) {
      calls.push(request);
      return view;
    },
    async callAi(payload) {
      calls.push(payload);
      assert.equal(JSON.stringify(payload).includes('snapshot'), false);
      assert.equal(payload.request.validate_only, true);
      return validation(session, { terminal, actor });
    },
  });
  return { calls, recovered, session, view };
}

test('recovery restores either human seat through its fixed PHP view', async () => {
  const south = await recoverPosition({ humanSeat: 0, actor: 0 });
  const north = await recoverPosition({ humanSeat: 1, actor: 1 });

  assert.deepEqual(south.calls[0], {
    type: 'replay',
    rootSeed: south.session.rootSeed,
    canonicalHistory: south.session.canonicalHistory,
    viewerId: 1,
  });
  assert.deepEqual(north.calls[0], {
    type: 'replay',
    rootSeed: north.session.rootSeed,
    canonicalHistory: north.session.canonicalHistory,
    viewerId: 2,
  });
  assert.equal(south.recovered.shouldPlayAi, false);
  assert.equal(north.recovered.shouldPlayAi, false);
  assert.deepEqual(south.recovered.view, south.view);
  assert.deepEqual(north.recovered.session, north.session);
});

test('recovery distinguishes human, AI, and terminal refresh positions', async () => {
  const human = await recoverPosition({ humanSeat: 0, actor: 0 });
  const ai = await recoverPosition({ humanSeat: 1, actor: 0 });
  const terminal = await recoverPosition({ humanSeat: 1, actor: 0, state: 'gameEnd' });

  assert.deepEqual({
    human: human.recovered.shouldPlayAi,
    ai: ai.recovered.shouldPlayAi,
    terminal: terminal.recovered.shouldPlayAi,
  }, { human: false, ai: true, terminal: false });
  assert.equal(terminal.recovered.terminal, true);
});

test('refresh during Decree payment restores the uncommitted revision and allows reselection', async () => {
  const session = storedSession({ humanSeat: 0, actor: 0 });
  let serialized = JSON.stringify(session);
  const storage = {
    getItem() { return serialized; },
    setItem(_key, value) { serialized = value; },
  };
  let releaseChoice;
  let choiceStarted;
  const started = new Promise(resolve => choiceStarted = resolve);
  const firstGame = { ajaxcall() {} };
  const first = createBrowserSession({
    game: firstGame,
    session,
    storage,
    async choosePayment() {
      choiceStarted();
      return new Promise(resolve => releaseChoice = resolve);
    },
    async callRuntime(request) {
      assert.equal(request.type, 'payment_options');
      return {
        ok: true,
        snapshot: session.snapshot,
        options: [
          { symbol: 'coin', totalCost: 3, tradeCost: 3 },
          { symbol: 'clay', totalCost: 3, tradeCost: 0 },
        ],
      };
    },
  });
  first.install();
  const abandoned = firstGame.ajaxcall(
    '/sevenwondersduel/sevenwondersduel/actionConstructBuilding.html',
    { buildingId: 39 },
  );
  await started;
  first.dispose();
  releaseChoice('clay');
  await abandoned;
  assert.equal(serialized, JSON.stringify(session));

  const recovered = await recoverAiSession({
    serialized,
    createRequestId: () => 'payment-refresh',
    async callRuntime(request) {
      assert.deepEqual(request.canonicalHistory, []);
      return {
        ok: true,
        snapshot: structuredClone(session.snapshot),
        gamedatas: { me_id: 1, gamestate: { name: 'playerTurn' } },
      };
    },
    async callAi(payload) {
      assert.deepEqual(payload.request.history, []);
      return { ...validation(session), request_id: 'payment-refresh' };
    },
  });
  assert.equal(recovered.session.revision, 0);
  assert.deepEqual(recovered.session.canonicalHistory, []);

  const committedSnapshot = structuredClone(session.snapshot);
  committedSnapshot.marker = 'paid';
  const secondGame = { ajaxcall() {} };
  const second = createBrowserSession({
    game: secondGame,
    session: recovered.session,
    storage,
    async choosePayment() { return 'clay'; },
    async callRuntime(request) {
      if (request.type === 'payment_options') {
        return {
          ok: true,
          snapshot: session.snapshot,
          options: [
            { symbol: 'coin', totalCost: 3, tradeCost: 3 },
            { symbol: 'clay', totalCost: 3, tradeCost: 0 },
          ],
        };
      }
      if (request.type === 'action') {
        assert.equal(request.paymentSymbol, 'clay');
        return {
          ok: true,
          snapshot: committedSnapshot,
          canonicalAction: 'construct_building(buildingId=39)',
          canonicalActions: [
            'construct_building(buildingId=39)',
            'choose_payment_symbol(clay)',
          ],
          notifications: [],
        };
      }
      return {
        ok: true,
        snapshot: committedSnapshot,
        gamedatas: { me_id: 1, gamestate: { name: 'playerTurn' } },
      };
    },
    async rebuild() {},
  });
  second.install();
  await secondGame.ajaxcall(
    '/sevenwondersduel/sevenwondersduel/actionConstructBuilding.html',
    { buildingId: 39 },
  );
  const committed = JSON.parse(serialized);
  assert.equal(committed.revision, 1);
  assert.deepEqual(committed.canonicalHistory, [
    'construct_building(buildingId=39)',
    'choose_payment_symbol(clay)',
  ]);
});

test('AI failure is not persisted and refresh derives the pending AI turn', async () => {
  const session = storedSession({ humanSeat: 1, actor: 0 });
  let serialized = JSON.stringify(session);
  const driver = createBrowserSession({
    game: { ajaxcall() {}, gamedatas: { gamestate: { name: 'playerTurn' } } },
    session,
    storage: {
      getItem() { return serialized; },
      setItem(_key, value) { serialized = value; },
    },
    createRequestId: () => 'failed-before-refresh',
    async callAi(payload) {
      return {
        ok: false,
        request_id: payload.request.request_id,
        error: { code: 'worker_failed', message: 'worker exited' },
      };
    },
    async rebuild() {},
  });

  assert.equal(await driver.playAiTurn(), false);
  assert.deepEqual(driver.getPaused(), { code: 'worker_failed', message: 'worker exited' });
  assert.equal(serialized, JSON.stringify(session));

  const recovered = await recoverAiSession({
    serialized,
    createRequestId: () => 'refresh-after-failure',
    async callRuntime() {
      return {
        ok: true,
        snapshot: structuredClone(session.snapshot),
        gamedatas: { me_id: 2, gamestate: { name: 'playerTurn' } },
      };
    },
    async callAi() {
      return { ...validation(session), request_id: 'refresh-after-failure' };
    },
  });

  assert.deepEqual(recovered.session, session);
  assert.equal(recovered.shouldPlayAi, true);
  assert.equal(Object.hasOwn(recovered.session, 'error'), false);
});

test('recovery accepts a PPO checkpoint token validated by the server worker', async () => {
  const session = createAiSession({
    snapshot: {
      stateId: 5,
      activePlayerId: 2,
      chance: { mode: 'record', cursor: 0, tape: [], invocations: [] },
    },
    humanSeat: 1,
    rootSeed: 7,
    sessionId: 'ppo-recovery',
    ai: ppo50mPolicy,
  });
  const view = {
    ok: true,
    snapshot: structuredClone(session.snapshot),
    gamedatas: { me_id: 2, gamestate: { name: 'playerTurn' } },
  };

  const recovered = await recoverAiSession({
    serialized: JSON.stringify(session),
    createRequestId: () => 'recovery-request',
    async callRuntime() { return view; },
    async callAi() {
      return {
        ...validation(session),
        policy_token: defaultPpoPolicyPath,
      };
    },
  });

  assert.equal(recovered.session.ai.id, ppo50mPolicy.id);
  assert.equal(recovered.shouldPlayAi, false);
});

test('recovery rejects PHP or C++ state that does not match the stored envelope', async t => {
  const session = storedSession({ humanSeat: 0, actor: 0 });
  const validView = {
    ok: true,
    snapshot: structuredClone(session.snapshot),
    gamedatas: { me_id: 1, gamestate: { name: 'playerTurn' } },
    viewHtml: '<div></div>',
  };
  const cases = {
    'changed PHP snapshot': {
      view: { ...validView, snapshot: { ...validView.snapshot, stateId: 6 } },
      result: validation(session),
    },
    'wrong fixed viewer': {
      view: { ...validView, gamedatas: { ...validView.gamedatas, me_id: 2 } },
      result: validation(session),
    },
    'wrong replay actor': {
      view: validView,
      result: validation(session, { actor: 1 }),
    },
    'wrong AI decision count': {
      view: validView,
      result: {
        ...validation(session),
        validation: { ...validation(session).validation, ai_decision_count: 1 },
      },
    },
    'failed replay': {
      view: validView,
      result: {
        ok: false,
        request_id: 'recovery-request',
        error: { code: 'replay_mismatch', message: 'history mismatch' },
      },
    },
  };

  for (const [name, fixture] of Object.entries(cases)) {
    await t.test(name, async () => {
      await assert.rejects(recoverAiSession({
        serialized: JSON.stringify(session),
        createRequestId: () => 'recovery-request',
        async callRuntime() { return fixture.view; },
        async callAi() { return fixture.result; },
      }), /recover stored AI session/i);
    });
  }
});

test('recovery rejects a semantically altered PHP snapshot', async () => {
  const bootstrap = await callPhpRuntime({
    type: 'bootstrap',
    seed: 7,
    chance: { mode: 'record' },
    rulesOnly: true,
  });
  const session = createAiSession({
    snapshot: structuredClone(bootstrap.snapshot),
    humanSeat: 0,
    rootSeed: 7,
    sessionId: 'altered-snapshot',
  });
  session.snapshot.players[1].player_coins = 999;
  let aiCalled = false;

  await assert.rejects(recoverAiSession({
    serialized: JSON.stringify(session),
    async callRuntime(request) {
      return callPhpRuntime({ ...request, rulesOnly: true });
    },
    async callAi() {
      aiCalled = true;
      return validation(session);
    },
  }), /PHP replay does not match/i);
  assert.equal(aiCalled, false);
});
