import assert from 'node:assert/strict';
import test from 'node:test';

import { createAiSession, aiSessionStorageKey, greedyPolicy } from './ai-session.mjs';
import { createBrowserSession, parseActionUrl } from './browser-session.mjs';
import { dispatchNotifications } from './notification-flow.mjs';

function aiSession(snapshot, humanSeat = 0) {
  return createAiSession({
    snapshot,
    humanSeat,
    rootSeed: 7,
    sessionId: 'browser-session',
  });
}

const greedyDecisionMetadata = {
  policy_id: greedyPolicy.policyId,
  policy_hash: greedyPolicy.policyHash,
};

test('BGA action URLs resolve only the production action name', () => {
  assert.equal(
    parseActionUrl('/sevenwondersduel/sevenwondersduel/actionSelectWonder.html'),
    'actionSelectWonder',
  );
  assert.equal(
    parseActionUrl('/sevenwondersduel/sevenwondersduel/actionSelectWonder.html?table=1'),
    'actionSelectWonder',
  );
  assert.equal(parseActionUrl('/local/php-runtime'), null);
  assert.equal(parseActionUrl('/sevenwondersduel/other/actionSelectWonder.html'), null);
});

test('notifications call notif handlers in response order', async () => {
  const seen = [];
  const game = {
    notif_first(notification) {
      seen.push(`first:${notification.args.value}`);
    },
    notif_second(notification) {
      seen.push(`second:${notification.args.value}`);
    },
  };

  await dispatchNotifications(game, [
    { type: 'first', args: { value: 1 } },
    { type: 'second', args: { value: 2 } },
  ]);

  assert.deepEqual(seen, ['first:1', 'second:2']);
});

test('notifications log formatted messages without exposing another player notifications', async () => {
  const seen = [];
  const logs = [];
  const game = {
    player_id: 1,
    format_string_recursive(template, args) {
      return template.replace(/\$\{([^}]+)\}/g, (_match, key) => args[key] ?? '');
    },
    notif_public(notification) {
      seen.push(`public:${notification.args.value}`);
    },
    notif_private(notification) {
      seen.push(`private:${notification.args.value}`);
    },
    notif_empty(notification) {
      seen.push(`empty:${notification.args.value}`);
    },
  };

  await dispatchNotifications(game, [
    { type: 'public', message: '${player_name} chose ${value}', args: { player_name: 'Player 1', value: 1 } },
    { type: 'private', player_id: 2, message: 'Secret ${value}', args: { value: 2 } },
    { type: 'private', player_id: 1, message: 'Private ${value}', args: { value: 3 } },
    { type: 'message', message: 'Round ${value}', args: { value: 4 } },
    { type: 'empty', message: '', args: { value: 5 } },
  ], message => logs.push(message));

  assert.deepEqual(seen, ['public:1', 'private:3', 'empty:5']);
  assert.deepEqual(logs, ['Player 1 chose 1', 'Private 3', 'Round 4']);
});

test('successful human actions persist before notifications and keep the human view', async () => {
  const oldSnapshot = { activePlayerId: 1, marker: 'old', chance: { cursor: 0, tape: [] } };
  const newSnapshot = { activePlayerId: 1, marker: 'new', chance: { cursor: 0, tape: [] } };
  const originalSession = aiSession(oldSnapshot);
  const events = [];
  const stored = [];
  const game = {
    player_id: 1,
    format_string_recursive(template) {
      return template;
    },
    ajaxcall() {
      throw new Error('production ajax should not run for a local action');
    },
    notif_first() {
      events.push('notif:first');
    },
    notif_second() {
      events.push('notif:second');
    },
  };
  const context = {};
  const session = createBrowserSession({
    game,
    session: originalSession,
    storage: {
      setItem(key, value) {
        stored.push({ key, value: JSON.parse(value) });
        events.push('persist');
      },
    },
    async callRuntime(request) {
      events.push(`runtime:${request.type}`);
      if (request.type === 'action') {
        assert.deepEqual(request, {
          type: 'action',
          snapshot: oldSnapshot,
          action: 'actionSelectWonder',
          data: { lock: true, wonderId: 7 },
          viewerId: 1,
        });
        return {
          ok: true,
          snapshot: newSnapshot,
          canonicalAction: 'select_wonder(wonderId=7)',
          notifications: [
            { type: 'first', message: 'First move', args: {} },
            { type: 'second', message: 'Second move', args: {} },
          ],
        };
      }
      assert.deepEqual(request, { type: 'view', snapshot: newSnapshot, viewerId: 1 });
      return {
        ok: true,
        snapshot: newSnapshot,
        gamedatas: { me_id: 1 },
        viewHtml: '<div id="swd"></div>',
        notifications: [],
      };
    },
    async rebuild(view, nextSession) {
      assert.equal(view.gamedatas.me_id, 1);
      assert.equal(nextSession.revision, 1);
      events.push('rebuild');
    },
    onLog(message) {
      events.push(`log:${message}`);
    },
  });
  session.install();

  await game.ajaxcall(
    '/sevenwondersduel/sevenwondersduel/actionSelectWonder.html',
    { lock: true, wonderId: 7 },
    context,
    function success(result) {
      assert.equal(this, context);
      assert.equal(result.local, true);
      events.push('success');
    },
  );

  assert.deepEqual(events, [
    'runtime:action',
    'runtime:view',
    'persist',
    'success',
    'log:First move',
    'notif:first',
    'log:Second move',
    'notif:second',
    'rebuild',
  ]);
  assert.deepEqual(stored, [{
    key: aiSessionStorageKey,
    value: {
      ...originalSession,
      revision: 1,
      canonicalHistory: ['select_wonder(wonderId=7)'],
      snapshot: newSnapshot,
    },
  }]);
  assert.equal(session.getSnapshot(), newSnapshot);
});

test('human Decree payment stays uncommitted until one legal symbol is confirmed', async () => {
  const oldSnapshot = { activePlayerId: 1, marker: 'old', chance: { cursor: 0, tape: [] } };
  const newSnapshot = { activePlayerId: 2, marker: 'new', chance: { cursor: 0, tape: [] } };
  const originalSession = aiSession(oldSnapshot);
  const events = [];
  const stored = [];
  let releaseChoice;
  let choiceStarted;
  const started = new Promise(resolve => choiceStarted = resolve);
  const choice = new Promise(resolve => releaseChoice = resolve);
  const game = {
    ajaxcall() {},
    notif_constructBuilding() { events.push('notification'); },
  };
  const session = createBrowserSession({
    game,
    session: originalSession,
    storage: {
      setItem(_key, value) {
        stored.push(JSON.parse(value));
        events.push('persist');
      },
    },
    async choosePayment(options) {
      events.push('choose');
      assert.deepEqual(options.map(option => option.symbol), ['coin', 'clay']);
      choiceStarted();
      return choice;
    },
    finishPayment(symbol, saved) {
      events.push(`finish:${symbol}:${saved}`);
    },
    async callRuntime(request) {
      events.push(`runtime:${request.type}`);
      if (request.type === 'payment_options') {
        assert.deepEqual(request, {
          type: 'payment_options',
          snapshot: oldSnapshot,
          action: 'actionConstructBuilding',
          data: { buildingId: 39 },
          viewerId: 1,
        });
        return {
          ok: true,
          snapshot: oldSnapshot,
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
          snapshot: newSnapshot,
          canonicalAction: 'construct_building(buildingId=39)',
          canonicalActions: [
            'construct_building(buildingId=39)',
            'choose_payment_symbol(clay)',
          ],
          notifications: [{ type: 'constructBuilding', args: {} }],
        };
      }
      return {
        ok: true,
        snapshot: newSnapshot,
        gamedatas: { me_id: 1, gamestate: { name: 'playerTurn' } },
        notifications: [],
      };
    },
    async rebuild() { events.push('rebuild'); },
  });
  session.install();

  const pending = game.ajaxcall(
    '/sevenwondersduel/sevenwondersduel/actionConstructBuilding.html',
    { buildingId: 39 },
  );
  await Promise.race([
    started,
    new Promise((_, reject) => setTimeout(() => reject(new Error('payment chooser did not open')), 100)),
  ]);
  assert.equal(session.getSession(), originalSession);
  assert.deepEqual(stored, []);

  releaseChoice('clay');
  await pending;

  assert.deepEqual(events, [
    'runtime:payment_options',
    'choose',
    'runtime:action',
    'runtime:view',
    'persist',
    'notification',
    'rebuild',
    'finish:clay:true',
  ]);
  assert.equal(stored[0].revision, 1);
  assert.equal(stored[0].nextAiDecisionIndex, 0);
  assert.deepEqual(stored[0].canonicalHistory, [
    'construct_building(buildingId=39)',
    'choose_payment_symbol(clay)',
  ]);
});

test('failed actions retain the previous snapshot and report the error', async () => {
  const oldSnapshot = { activePlayerId: 1, marker: 'old', chance: { cursor: 0, tape: [] } };
  let stored = false;
  let rebuilt = false;
  let failure = null;
  const game = { ajaxcall() {} };
  const session = createBrowserSession({
    game,
    session: aiSession(oldSnapshot),
    storage: { setItem() { stored = true; } },
    async callRuntime() {
      return { ok: false, snapshot: oldSnapshot, error: 'not possible' };
    },
    async rebuild() {
      rebuilt = true;
    },
  });
  session.install();

  await game.ajaxcall(
    '/sevenwondersduel/sevenwondersduel/actionSelectWonder.html',
    { wonderId: 99 },
    null,
    null,
    (...args) => failure = args,
  );

  assert.equal(session.getSnapshot(), oldSnapshot);
  assert.equal(stored, false);
  assert.equal(rebuilt, false);
  assert.deepEqual(failure, [true, 'not possible', 'local']);
});

test('notification animation errors do not block the canonical rebuild', async () => {
  const oldSnapshot = { activePlayerId: 1, chance: { cursor: 0, tape: [] } };
  const newSnapshot = { activePlayerId: 1, marker: 'committed', chance: { cursor: 0, tape: [] } };
  const events = [];
  const game = {
    ajaxcall() {},
    notif_broken() {
      events.push('notification');
      throw new Error('missing animation node');
    },
  };
  const session = createBrowserSession({
    game,
    session: aiSession(oldSnapshot),
    storage: { setItem() { events.push('persist'); } },
    onNotificationError(error) { events.push(`ignored:${error.message}`); },
    async callRuntime(request) {
      if (request.type === 'action') {
        return {
          ok: true,
          snapshot: newSnapshot,
          canonicalAction: 'select_wonder(wonderId=1)',
          notifications: [{ type: 'broken', args: {} }],
        };
      }
      return {
        ok: true,
        snapshot: newSnapshot,
        gamedatas: { me_id: 1, gamestate: { name: 'selectWonder' } },
        notifications: [],
      };
    },
    async rebuild() { events.push('rebuild'); },
  });
  session.install();

  await game.ajaxcall(
    '/sevenwondersduel/sevenwondersduel/actionSelectWonder.html',
    { wonderId: 1 },
  );

  assert.deepEqual(events, [
    'persist',
    'notification',
    'ignored:missing animation node',
    'rebuild',
  ]);
  assert.equal(session.getSnapshot(), newSnapshot);
});

test('a success callback cannot hide the controls of the next state', async () => {
  // Turn of Events: the first discard's callback resets the Skip button by
  // element ID, and entering the second round shows it.
  const oldSnapshot = { activePlayerId: 1, chance: { cursor: 0, tape: [] } };
  const newSnapshot = { activePlayerId: 1, marker: 'round 2', chance: { cursor: 0, tape: [] } };
  let skipDisplay = 'none';
  const errors = [];
  const game = { ajaxcall() {} };
  const session = createBrowserSession({
    game,
    session: aiSession(oldSnapshot),
    storage: null,
    onNotificationError(error) { errors.push(error.message); },
    async callRuntime(request) {
      return request.type === 'action'
        ? { ok: true, snapshot: newSnapshot, canonicalAction: 'discard_available_card(buildingId=39)', notifications: [] }
        : { ok: true, snapshot: newSnapshot, gamedatas: { gamestate: { name: 'discardAvailableCard' } } };
    },
    async rebuild() { skipDisplay = 'block'; },
  });
  session.install();
  await game.ajaxcall(
    '/sevenwondersduel/sevenwondersduel/actionDiscardAvailableCard.html',
    { buildingId: 39 },
    {},
    () => {
      skipDisplay = '';
      throw new Error('callback failed');
    },
  );
  assert.equal(skipDisplay, 'block');
  assert.deepEqual(errors, ['callback failed']);
  assert.equal(session.getSnapshot(), newSnapshot);
});

test('settle waits for a step being applied but not for a thinking AI', async () => {
  const human = { activePlayerId: 1, chance: { cursor: 0, tape: [] } };
  const ai = { activePlayerId: 2, chance: { cursor: 0, tape: [] } };
  let releaseRebuild;
  const rebuilding = new Promise(resolve => releaseRebuild = resolve);
  let releaseAi;
  const thinking = new Promise(resolve => releaseAi = resolve);
  let runtimeCalls = 0;
  const game = { ajaxcall() {} };
  const session = createBrowserSession({
    game,
    session: aiSession(human),
    storage: null,
    callAi: () => thinking,
    async callRuntime(request) {
      runtimeCalls += 1;
      return request.type === 'action'
        ? { ok: true, snapshot: ai, canonicalAction: 'select_wonder(wonderId=1)', notifications: [] }
        : { ok: true, snapshot: ai, gamedatas: { gamestate: { name: 'selectWonder' } } };
    },
    rebuild: () => rebuilding,
  });
  session.install();
  await session.settle();
  const move = game.ajaxcall('/sevenwondersduel/sevenwondersduel/actionSelectWonder.html', { wonderId: 1 });
  let settled = false;
  const settling = session.settle().then(() => settled = true);
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(settled, false);
  releaseRebuild();
  await settling;
  assert.equal(session.getSession().revision, 1);

  // The undo disposes the session; the late AI answer must not be applied.
  session.dispose();
  const before = runtimeCalls;
  releaseAi({ ok: true });
  await move;
  assert.equal(runtimeCalls, before);
  assert.equal(session.getSession().revision, 1);
});

test('local actions are locked until the pending request settles', async () => {
  const snapshot = { activePlayerId: 1, chance: { cursor: 0, tape: [] } };
  let releaseFirst;
  const firstPending = new Promise(resolve => releaseFirst = resolve);
  let actionCalls = 0;
  const game = { ajaxcall() {} };
  const session = createBrowserSession({
    game,
    session: aiSession(snapshot),
    storage: null,
    async callRuntime(request) {
      if (request.type !== 'action') throw new Error('view should not run after a failed action');
      actionCalls += 1;
      if (actionCalls === 1) await firstPending;
      return { ok: false, snapshot, error: 'not possible' };
    },
    async rebuild() {},
  });
  session.install();
  const url = '/sevenwondersduel/sevenwondersduel/actionSelectWonder.html';

  const first = game.ajaxcall(url, { lock: true, wonderId: 1 });
  await Promise.resolve();
  await game.ajaxcall(url, { lock: true, wonderId: 1 });
  assert.equal(actionCalls, 1);

  releaseFirst();
  await first;
  await game.ajaxcall(url, { lock: true, wonderId: 1 });
  assert.equal(actionCalls, 2);
});

test('AI turns create request IDs without crypto.randomUUID', async () => {
  const descriptor = Object.getOwnPropertyDescriptor(globalThis, 'crypto');
  Object.defineProperty(globalThis, 'crypto', {
    configurable: true,
    value: {
      getRandomValues(array) {
        array[0] = 7;
        return array;
      },
    },
  });
  try {
    let requestId;
    let errorMessage;
    const session = createBrowserSession({
      game: { ajaxcall() {} },
      session: aiSession(
        { activePlayerId: 1, chance: { cursor: 0, tape: [] } },
        1,
      ),
      storage: null,
      async callAi(payload) {
        requestId = payload.request.request_id;
        return {
          ok: false,
          request_id: requestId,
          error: { message: 'expected stop' },
        };
      },
      async rebuild() {},
      onError(message) {
        errorMessage = message;
      },
    });

    assert.equal(await session.playAiTurn(), false);
    assert.equal(requestId, '07000000-0000-4000-8000-000000000000');
    assert.equal(errorMessage, 'expected stop');
  } finally {
    if (descriptor) {
      Object.defineProperty(globalThis, 'crypto', descriptor);
    } else {
      delete globalThis.crypto;
    }
  }
});

test('AI actions use replay-only input and persist before rendering the fixed human view', async () => {
  const oldSnapshot = { activePlayerId: 1, marker: 'old', chance: { cursor: 0, tape: [] } };
  const newSnapshot = { activePlayerId: 2, marker: 'new', chance: { cursor: 0, tape: [] } };
  const originalSession = aiSession(oldSnapshot, 1);
  const events = [];
  const stored = [];
  const game = {
    ajaxcall() {},
    notif_first() {
      events.push('notif:first');
    },
  };
  const session = createBrowserSession({
    game,
    session: originalSession,
    storage: {
      setItem(key, value) {
        stored.push({ key, value: JSON.parse(value) });
        events.push('persist');
      },
    },
    createRequestId: () => 'ai-request',
    setThinking(value) {
      events.push(`thinking:${value}`);
    },
    async callAi(payload) {
      events.push('ai');
      assert.equal(JSON.stringify(payload).includes('snapshot'), false);
      assert.equal(payload.request.ai_seat, 0);
      return {
        ok: true,
        ...greedyDecisionMetadata,
        request_id: 'ai-request',
        action_id: 1,
        canonical_action: 'select_wonder(wonderId=2)',
      };
    },
    async callRuntime(request) {
      events.push(`runtime:${request.type}`);
      if (request.type === 'canonical_action') {
        assert.deepEqual(request, {
          type: 'canonical_action',
          snapshot: oldSnapshot,
          viewerId: 1,
          actionId: 1,
          canonicalAction: 'select_wonder(wonderId=2)',
        });
        return {
          ok: true,
          snapshot: newSnapshot,
          canonicalAction: 'select_wonder(wonderId=2)',
          notifications: [{ type: 'first', args: {} }],
        };
      }
      assert.deepEqual(request, { type: 'view', snapshot: newSnapshot, viewerId: 2 });
      return {
        ok: true,
        snapshot: newSnapshot,
        gamedatas: { me_id: 2 },
        notifications: [],
      };
    },
    async rebuild(view, nextSession) {
      assert.equal(view.gamedatas.me_id, 2);
      assert.equal(nextSession.nextAiDecisionIndex, 1);
      events.push('rebuild');
    },
  });

  assert.equal(await session.playAiTurn(), true);
  assert.deepEqual(events, [
    'thinking:true',
    'ai',
    'runtime:canonical_action',
    'runtime:view',
    'persist',
    'notif:first',
    'rebuild',
    'thinking:false',
  ]);
  assert.deepEqual(stored[0], {
    key: aiSessionStorageKey,
    value: {
      ...originalSession,
      revision: 1,
      nextAiDecisionIndex: 1,
      canonicalHistory: ['select_wonder(wonderId=2)'],
      snapshot: newSnapshot,
    },
  });
});

test('AI construction and Decree payment commit as one revision and two decisions', async () => {
  const oldSnapshot = { activePlayerId: 1, marker: 'old', chance: { cursor: 0, tape: [] } };
  const newSnapshot = { activePlayerId: 2, marker: 'new', chance: { cursor: 0, tape: [] } };
  const originalSession = aiSession(oldSnapshot, 1);
  const stored = [];
  const session = createBrowserSession({
    game: { ajaxcall() {}, gamedatas: { gamestate: { name: 'playerTurn' } } },
    session: originalSession,
    storage: { setItem(_key, value) { stored.push(JSON.parse(value)); } },
    createRequestId: () => 'atomic-payment',
    async callAi(payload) {
      return {
        ok: true,
        ...greedyDecisionMetadata,
        request_id: payload.request.request_id,
        action_id: 56,
        canonical_action: 'construct_building(buildingId=39)',
        action_ids: [56, 4507],
        canonical_actions: [
          'construct_building(buildingId=39)',
          'choose_payment_symbol(clay)',
        ],
      };
    },
    async callRuntime(request) {
      if (request.type === 'canonical_action') {
        assert.deepEqual(request, {
          type: 'canonical_action',
          snapshot: oldSnapshot,
          viewerId: 1,
          actionId: 56,
          canonicalAction: 'construct_building(buildingId=39)',
          paymentActionId: 4507,
          paymentCanonicalAction: 'choose_payment_symbol(clay)',
        });
        return {
          ok: true,
          snapshot: newSnapshot,
          canonicalAction: request.canonicalAction,
          canonicalActions: [request.canonicalAction, request.paymentCanonicalAction],
          notifications: [],
        };
      }
      return {
        ok: true,
        snapshot: newSnapshot,
        gamedatas: { me_id: 2, gamestate: { name: 'playerTurn' } },
        notifications: [],
      };
    },
    async rebuild() {},
  });

  assert.equal(await session.playAiTurn(), true);
  assert.equal(stored.length, 1);
  assert.equal(stored[0].revision, 1);
  assert.equal(stored[0].nextAiDecisionIndex, 2);
  assert.deepEqual(stored[0].canonicalHistory, [
    'construct_building(buildingId=39)',
    'choose_payment_symbol(clay)',
  ]);
});

test('failed AI Decree payment leaves its revision and decision index unchanged', async () => {
  const snapshot = { activePlayerId: 1, chance: { cursor: 0, tape: [] } };
  const originalSession = aiSession(snapshot, 1);
  let stored = false;
  let error = '';
  const session = createBrowserSession({
    game: { ajaxcall() {}, gamedatas: { gamestate: { name: 'playerTurn' } } },
    session: originalSession,
    storage: { setItem() { stored = true; } },
    createRequestId: () => 'failed-payment',
    onError(message) { error = message; },
    async callAi(payload) {
      return {
        ok: true,
        ...greedyDecisionMetadata,
        request_id: payload.request.request_id,
        action_id: 56,
        canonical_action: 'construct_building(buildingId=39)',
        action_ids: [56, 4511],
        canonical_actions: [
          'construct_building(buildingId=39)',
          'choose_payment_symbol(papyrus)',
        ],
      };
    },
    async callRuntime(request) {
      assert.equal(request.type, 'canonical_action');
      return { ok: false, snapshot, notifications: [], error: 'payment is no longer legal' };
    },
    async rebuild() { throw new Error('failed payment rebuilt the UI'); },
  });

  assert.equal(await session.playAiTurn(), false);
  assert.equal(session.getSession(), originalSession);
  assert.equal(stored, false);
  assert.equal(error, 'payment is no longer legal');
});

test('AI retry preserves the baseline and changes only the request ID', async () => {
  const oldSnapshot = { activePlayerId: 1, marker: 'old', chance: { cursor: 0, tape: [] } };
  const newSnapshot = { activePlayerId: 2, marker: 'new', chance: { cursor: 0, tape: [] } };
  const originalSession = aiSession(oldSnapshot, 1);
  let stored = JSON.stringify(originalSession);
  const payloads = [];
  const restartWorker = [];
  const pauses = [];
  const requestIds = ['failed-request', 'retry-request'];
  let aiCalls = 0;
  const session = createBrowserSession({
    game: { ajaxcall() {}, gamedatas: { gamestate: { name: 'selectWonder' } } },
    session: originalSession,
    storage: {
      getItem() { return stored; },
      setItem(_key, value) { stored = value; },
    },
    createRequestId: () => requestIds.shift(),
    onAiPaused(value) { pauses.push(value); },
    async callAi(payload, options) {
      payloads.push(structuredClone(payload));
      restartWorker.push(options?.restartWorker === true);
      aiCalls += 1;
      if (aiCalls === 1) {
        return {
          ok: false,
          request_id: payload.request.request_id,
          error: { code: 'policy_failed', message: 'controlled failure' },
        };
      }
      return {
        ok: true,
        ...greedyDecisionMetadata,
        request_id: payload.request.request_id,
        action_id: 1,
        canonical_action: 'select_wonder(wonderId=2)',
      };
    },
    async callRuntime(request) {
      if (request.type === 'canonical_action') {
        return {
          ok: true,
          snapshot: newSnapshot,
          canonicalAction: request.canonicalAction,
          notifications: [],
        };
      }
      return {
        ok: true,
        snapshot: newSnapshot,
        gamedatas: { me_id: 2, gamestate: { name: 'selectWonder' } },
        notifications: [],
      };
    },
    async rebuild() {},
  });

  assert.equal(await session.playAiTurn(), false);
  assert.equal(session.getSession(), originalSession);
  assert.equal(stored, JSON.stringify(originalSession));
  assert.deepEqual(session.getPaused(), {
    code: 'policy_failed',
    message: 'controlled failure',
  });
  assert.equal(await session.retryAiTurn(), true);

  assert.equal(payloads.length, 2);
  assert.notEqual(payloads[0].request.request_id, payloads[1].request.request_id);
  payloads[0].request.request_id = null;
  payloads[1].request.request_id = null;
  assert.deepEqual(payloads[1], payloads[0]);
  assert.deepEqual(payloads.map(payload => payload.policy.id), [greedyPolicy.id, greedyPolicy.id]);
  assert.deepEqual(restartWorker, [false, true]);
  assert.equal(session.getSession().revision, 1);
  assert.equal(session.getSession().nextAiDecisionIndex, 1);
  assert.deepEqual(pauses, [
    { code: 'policy_failed', message: 'controlled failure' },
    null,
  ]);
});

test('retry drops its response when the stored baseline revision changes', async () => {
  const snapshot = { activePlayerId: 1, chance: { cursor: 0, tape: [] } };
  const originalSession = aiSession(snapshot, 1);
  let stored = JSON.stringify(originalSession);
  let releaseRetry;
  let retryStarted;
  const started = new Promise(resolve => retryStarted = resolve);
  const retryResponse = new Promise(resolve => releaseRetry = resolve);
  let calls = 0;
  let runtimeCalls = 0;
  const session = createBrowserSession({
    game: { ajaxcall() {}, gamedatas: { gamestate: { name: 'selectWonder' } } },
    session: originalSession,
    storage: {
      getItem() { return stored; },
      setItem(_key, value) { stored = value; },
    },
    createRequestId: () => `request-${calls}`,
    async callAi(payload) {
      calls += 1;
      if (calls === 1) {
        return {
          ok: false,
          request_id: payload.request.request_id,
          error: { code: 'worker_failed', message: 'worker exited' },
        };
      }
      retryStarted();
      await retryResponse;
      return {
        ok: true,
        ...greedyDecisionMetadata,
        request_id: payload.request.request_id,
        action_id: 1,
        canonical_action: 'select_wonder(wonderId=2)',
      };
    },
    async callRuntime() {
      runtimeCalls += 1;
      throw new Error('stale retry reached PHP');
    },
    async rebuild() {},
  });

  assert.equal(await session.playAiTurn(), false);
  const retry = session.retryAiTurn();
  await started;
  stored = JSON.stringify({ ...originalSession, revision: 1 });
  releaseRetry();

  assert.equal(await retry, false);
  assert.equal(runtimeCalls, 0);
  assert.equal(session.getSession(), originalSession);
});

test('AI policy metadata mismatch is rejected before PHP submission', async () => {
  const snapshot = { activePlayerId: 1, chance: { cursor: 0, tape: [] } };
  let runtimeCalls = 0;
  let message = '';
  const session = createBrowserSession({
    game: { ajaxcall() {}, gamedatas: { gamestate: { name: 'selectWonder' } } },
    session: aiSession(snapshot, 1),
    storage: null,
    createRequestId: () => 'policy-mismatch',
    onError(error) { message = error; },
    async callAi(payload) {
      return {
        ok: true,
        request_id: payload.request.request_id,
        action_id: 1,
        canonical_action: 'select_wonder(wonderId=2)',
        policy_id: '1',
        policy_hash: greedyPolicy.policyHash,
      };
    },
    async callRuntime() {
      runtimeCalls += 1;
      throw new Error('mismatched policy reached PHP');
    },
    async rebuild() {},
  });

  assert.equal(await session.playAiTurn(), false);
  assert.equal(runtimeCalls, 0);
  assert.equal(session.getSnapshot(), snapshot);
  assert.match(message, /policy contract/);
});

test('AI keeps acting from each committed snapshot until control returns to the human', async () => {
  const snapshots = [
    { activePlayerId: 1, marker: 'start', chance: { cursor: 0, tape: [] } },
    { activePlayerId: 1, marker: 'extra', chance: { cursor: 0, tape: [] } },
    { activePlayerId: 2, marker: 'handoff', chance: { cursor: 0, tape: [] } },
  ];
  const decisions = [
    { action_id: 1, canonical_action: 'select_wonder(wonderId=2)' },
    { action_id: 2, canonical_action: 'select_wonder(wonderId=3)' },
  ];
  const stored = [];
  const thinking = [];
  let aiCalls = 0;
  let actionCalls = 0;
  const session = createBrowserSession({
    game: { ajaxcall() {}, gamedatas: { gamestate: { name: 'selectWonder' } } },
    session: aiSession(snapshots[0], 1),
    storage: { setItem(_key, value) { stored.push(JSON.parse(value)); } },
    createRequestId: () => `decision-${aiCalls}`,
    setThinking(value) { thinking.push(value); },
    async callAi(payload) {
      const decision = decisions[aiCalls++];
      assert.equal(payload.request.decision_index, aiCalls - 1);
      return {
        ok: true,
        ...greedyDecisionMetadata,
        request_id: payload.request.request_id,
        ...decision,
      };
    },
    async callRuntime(request) {
      if (request.type === 'canonical_action') {
        const decision = decisions[actionCalls];
        assert.equal(request.canonicalAction, decision.canonical_action);
        actionCalls += 1;
        return {
          ok: true,
          snapshot: snapshots[actionCalls],
          canonicalAction: decision.canonical_action,
          notifications: [],
        };
      }
      return {
        ok: true,
        snapshot: request.snapshot,
        gamedatas: { me_id: 2, gamestate: { name: 'selectWonder' } },
        notifications: [],
      };
    },
    async rebuild() {},
  });

  assert.equal(await session.playAiTurn(), true);
  assert.equal(aiCalls, 2);
  assert.equal(actionCalls, 2);
  assert.deepEqual(stored.map(value => value.revision), [1, 2]);
  assert.deepEqual(stored.at(-1).canonicalHistory, decisions.map(value => value.canonical_action));
  assert.equal(stored.at(-1).nextAiDecisionIndex, 2);
  assert.equal(session.getSnapshot(), snapshots[2]);
  assert.deepEqual(thinking, [true, true, false]);
});

test('a committed human action automatically starts the following AI turn', async () => {
  const humanSnapshot = { activePlayerId: 1, marker: 'human', chance: { cursor: 0, tape: [] } };
  const aiSnapshot = { activePlayerId: 2, marker: 'ai', chance: { cursor: 0, tape: [] } };
  const handoffSnapshot = { activePlayerId: 1, marker: 'handoff', chance: { cursor: 0, tape: [] } };
  const game = { ajaxcall() {}, gamedatas: { gamestate: { name: 'selectWonder' } } };
  let aiCalls = 0;
  const session = createBrowserSession({
    game,
    session: aiSession(humanSnapshot, 0),
    storage: null,
    createRequestId: () => 'after-human',
    async callAi(payload) {
      aiCalls += 1;
      return {
        ok: true,
        ...greedyDecisionMetadata,
        request_id: payload.request.request_id,
        action_id: 1,
        canonical_action: 'select_wonder(wonderId=2)',
      };
    },
    async callRuntime(request) {
      if (request.type === 'action') {
        return {
          ok: true,
          snapshot: aiSnapshot,
          canonicalAction: 'select_wonder(wonderId=1)',
          notifications: [],
        };
      }
      if (request.type === 'canonical_action') {
        return {
          ok: true,
          snapshot: handoffSnapshot,
          canonicalAction: request.canonicalAction,
          notifications: [],
        };
      }
      return {
        ok: true,
        snapshot: request.snapshot,
        gamedatas: { me_id: 1, gamestate: { name: 'selectWonder' } },
        notifications: [],
      };
    },
    async rebuild() {},
  });
  session.install();

  await game.ajaxcall(
    '/sevenwondersduel/sevenwondersduel/actionSelectWonder.html',
    { wonderId: 1 },
  );

  assert.equal(aiCalls, 1);
  assert.equal(session.getSession().revision, 2);
  assert.deepEqual(session.getSession().canonicalHistory, [
    'select_wonder(wonderId=1)',
    'select_wonder(wonderId=2)',
  ]);
  assert.equal(session.getSnapshot(), handoffSnapshot);
});

test('every terminal profile stops the AI loop after its committed action', async t => {
  const conditions = {
    scientific: 1,
    military: 2,
    civilian: 3,
    draw: 5,
    political: 6,
  };
  for (const [profile, endGameCondition] of Object.entries(conditions)) {
    await t.test(profile, async () => {
      const start = { activePlayerId: 1, chance: { cursor: 0, tape: [] } };
      const terminal = {
        activePlayerId: 1,
        result: profile,
        globals: { end_game_condition: endGameCondition },
        chance: { cursor: 0, tape: [] },
      };
      let aiCalls = 0;
      let rebuilt = false;
      const session = createBrowserSession({
        game: { ajaxcall() {}, gamedatas: { gamestate: { name: 'playerTurn' } } },
        session: aiSession(start, 1),
        storage: null,
        createRequestId: () => profile,
        async callAi(payload) {
          aiCalls += 1;
          return {
            ok: true,
            ...greedyDecisionMetadata,
            request_id: payload.request.request_id,
            action_id: 1,
            canonical_action: 'select_wonder(wonderId=2)',
          };
        },
        async callRuntime(request) {
          if (request.type === 'canonical_action') {
            return {
              ok: true,
              snapshot: terminal,
              canonicalAction: request.canonicalAction,
              notifications: [],
            };
          }
          return {
            ok: true,
            snapshot: terminal,
            gamedatas: {
              me_id: 2,
              gamestate: { name: 'gameEnd' },
              endGameCondition,
            },
            notifications: [],
          };
        },
        async rebuild(view, nextSession) {
          assert.equal(view.gamedatas.gamestate.name, 'gameEnd');
          assert.equal(view.gamedatas.endGameCondition, endGameCondition);
          assert.equal(nextSession.snapshot.globals.end_game_condition, endGameCondition);
          rebuilt = true;
        },
      });

      assert.equal(await session.playAiTurn(), true);
      assert.equal(aiCalls, 1);
      assert.equal(rebuilt, true);
      assert.equal(session.getSnapshot(), terminal);
    });
  }
});

test('storage failure leaves the committed result out of memory and the UI', async () => {
  const oldSnapshot = { activePlayerId: 1, marker: 'old', chance: { cursor: 0, tape: [] } };
  const newSnapshot = { activePlayerId: 2, marker: 'new', chance: { cursor: 0, tape: [] } };
  const originalSession = aiSession(oldSnapshot);
  let rebuilt = false;
  let notified = false;
  let failure;
  const game = {
    ajaxcall() {},
    notif_committed() { notified = true; },
  };
  const session = createBrowserSession({
    game,
    session: originalSession,
    storage: {
      getItem() { return JSON.stringify(originalSession); },
      setItem() { throw new Error('quota exceeded'); },
    },
    async callRuntime(request) {
      if (request.type === 'action') {
        return {
          ok: true,
          snapshot: newSnapshot,
          canonicalAction: 'select_wonder(wonderId=1)',
          notifications: [{ type: 'committed', args: {} }],
        };
      }
      return {
        ok: true,
        snapshot: newSnapshot,
        gamedatas: { me_id: 1, gamestate: { name: 'selectWonder' } },
        notifications: [],
      };
    },
    async rebuild() { rebuilt = true; },
  });
  session.install();

  await game.ajaxcall(
    '/sevenwondersduel/sevenwondersduel/actionSelectWonder.html',
    { wonderId: 1 },
    null,
    null,
    (_isError, message) => failure = message,
  );

  assert.equal(failure, 'quota exceeded');
  assert.equal(session.getSession(), originalSession);
  assert.equal(notified, false);
  assert.equal(rebuilt, false);
});

test('late responses cannot overwrite another tab session or revision', async t => {
  for (const conflict of ['session', 'revision']) {
    await t.test(conflict, async () => {
      const oldSnapshot = { activePlayerId: 1, marker: 'old', chance: { cursor: 0, tape: [] } };
      const newSnapshot = { activePlayerId: 2, marker: 'new', chance: { cursor: 0, tape: [] } };
      const originalSession = aiSession(oldSnapshot);
      let stored = JSON.stringify(originalSession);
      let release;
      const response = new Promise(resolve => release = resolve);
      let viewCalls = 0;
      let writes = 0;
      let rebuilt = false;
      const game = { ajaxcall() {} };
      const session = createBrowserSession({
        game,
        session: originalSession,
        storage: {
          getItem() { return stored; },
          setItem(_key, value) { writes += 1; stored = value; },
        },
        async callRuntime(request) {
          if (request.type === 'action') {
            await response;
            return {
              ok: true,
              snapshot: newSnapshot,
              canonicalAction: 'select_wonder(wonderId=1)',
              notifications: [],
            };
          }
          viewCalls += 1;
          return { ok: true, snapshot: newSnapshot, gamedatas: { me_id: 1 } };
        },
        async rebuild() { rebuilt = true; },
      });
      session.install();
      const pending = game.ajaxcall(
        '/sevenwondersduel/sevenwondersduel/actionSelectWonder.html',
        { wonderId: 1 },
      );
      await Promise.resolve();
      stored = JSON.stringify({
        ...originalSession,
        sessionId: conflict === 'session' ? 'new-session' : originalSession.sessionId,
        revision: conflict === 'revision' ? 1 : originalSession.revision,
      });
      release();
      await pending;

      assert.equal(session.getSession(), originalSession);
      assert.equal(viewCalls, 0);
      assert.equal(writes, 0);
      assert.equal(rebuilt, false);
    });
  }
});

test('duplicate AI turn requests share the pending lock and commit once', async () => {
  const oldSnapshot = { activePlayerId: 1, chance: { cursor: 0, tape: [] } };
  const newSnapshot = { activePlayerId: 2, chance: { cursor: 0, tape: [] } };
  let release;
  const response = new Promise(resolve => release = resolve);
  let aiCalls = 0;
  let writes = 0;
  const originalSession = aiSession(oldSnapshot, 1);
  const session = createBrowserSession({
    game: { ajaxcall() {}, gamedatas: { gamestate: { name: 'selectWonder' } } },
    session: originalSession,
    storage: {
      getItem() { return JSON.stringify(originalSession); },
      setItem() { writes += 1; },
    },
    createRequestId: () => 'one-request',
    async callAi(payload) {
      aiCalls += 1;
      await response;
      return {
        ok: true,
        ...greedyDecisionMetadata,
        request_id: payload.request.request_id,
        action_id: 1,
        canonical_action: 'select_wonder(wonderId=1)',
      };
    },
    async callRuntime(request) {
      if (request.type === 'canonical_action') {
        return { ok: true, snapshot: newSnapshot, notifications: [] };
      }
      return {
        ok: true,
        snapshot: newSnapshot,
        gamedatas: { me_id: 2, gamestate: { name: 'selectWonder' } },
      };
    },
    async rebuild() {},
  });

  const first = session.playAiTurn();
  await Promise.resolve();
  const duplicate = session.playAiTurn();
  release();
  assert.equal(await duplicate, false);
  assert.equal(await first, true);
  assert.equal(aiCalls, 1);
  assert.equal(writes, 1);
});

test('disposing a session drops its late AI response without touching the replacement', async () => {
  const snapshot = { activePlayerId: 1, chance: { cursor: 0, tape: [] } };
  let release;
  let resolveStarted;
  const started = new Promise(resolve => resolveStarted = resolve);
  const response = new Promise(resolve => release = resolve);
  const thinking = [];
  let runtimeCalls = 0;
  let errors = 0;
  const session = createBrowserSession({
    game: { ajaxcall() {}, gamedatas: { gamestate: { name: 'selectWonder' } } },
    session: aiSession(snapshot, 1),
    storage: null,
    setThinking(value) { thinking.push(value); },
    onError() { errors += 1; },
    async callAi(payload) {
      resolveStarted();
      await response;
      return {
        ok: true,
        ...greedyDecisionMetadata,
        request_id: payload.request.request_id,
        action_id: 1,
        canonical_action: 'select_wonder(wonderId=1)',
      };
    },
    async callRuntime() {
      runtimeCalls += 1;
      throw new Error('disposed response reached the runtime');
    },
    async rebuild() {
      throw new Error('disposed response rebuilt the UI');
    },
  });

  const pending = session.playAiTurn();
  await started;
  session.dispose();
  release();

  assert.equal(await pending, false);
  assert.deepEqual(thinking, [true, false]);
  assert.equal(runtimeCalls, 0);
  assert.equal(errors, 0);
});

test('an old AI driver clears the newest thinking sink after a same-session rebuild', async () => {
  const snapshot = { activePlayerId: 1, chance: { cursor: 0, tape: [] } };
  let release;
  let resolveStarted;
  const started = new Promise(resolve => resolveStarted = resolve);
  const response = new Promise(resolve => release = resolve);
  const oldThinking = [];
  const newThinking = [];
  const driver = createBrowserSession({
    game: { ajaxcall() {}, gamedatas: { gamestate: { name: 'selectWonder' } } },
    session: aiSession(snapshot, 1),
    storage: null,
    setThinking(value) { oldThinking.push(value); },
    async callAi() {
      resolveStarted();
      await response;
      return { ok: false, error: { message: 'new request failed' } };
    },
    async rebuild() {},
  });
  const pending = driver.playAiTurn();
  await started;
  createBrowserSession({
    game: { ajaxcall() {}, gamedatas: { gamestate: { name: 'selectWonder' } } },
    session: driver.getSession(),
    storage: null,
    lifecycle: driver.getLifecycle(),
    setThinking(value) { newThinking.push(value); },
    async rebuild() {},
  });
  release();

  assert.equal(await pending, false);
  assert.deepEqual(oldThinking, [true]);
  assert.deepEqual(newThinking, [false]);
});

test('each committed step is handed to the archive after it is stored, and archive errors do not block play', async () => {
  const oldSnapshot = { activePlayerId: 1, marker: 'old', chance: { cursor: 0, tape: [] } };
  const newSnapshot = { activePlayerId: 1, marker: 'new', chance: { cursor: 0, tape: [] } };
  const events = [];
  const committed = [];
  const game = { player_id: 1, format_string_recursive: template => template };
  const session = createBrowserSession({
    game,
    session: aiSession(oldSnapshot),
    storage: { setItem() { events.push('persist'); } },
    async callRuntime(request) {
      if (request.type === 'action') {
        return { ok: true, snapshot: newSnapshot, canonicalAction: 'select_wonder(wonderId=7)', notifications: [] };
      }
      return { ok: true, snapshot: newSnapshot, gamedatas: { me_id: 1 }, viewHtml: '', notifications: [] };
    },
    async rebuild() { events.push('rebuild'); },
    onCommitted(next) {
      events.push('archive');
      committed.push(next);
      throw new Error('archive unavailable');
    },
    onNotificationError(error) { events.push(`warn:${error.message}`); },
  });
  session.install();
  let succeeded = false;
  await game.ajaxcall('/sevenwondersduel/sevenwondersduel/actionSelectWonder.html', { wonderId: 7 }, {},
    () => { succeeded = true; });
  assert.equal(succeeded, true);
  assert.deepEqual(events, ['persist', 'archive', 'warn:archive unavailable', 'rebuild']);
  assert.equal(committed.length, 1);
  assert.equal(committed[0].revision, 1);
  assert.deepEqual(committed[0].canonicalHistory, ['select_wonder(wonderId=7)']);
});
