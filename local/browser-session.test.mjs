import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';

import { createBrowserSession, parseActionUrl, snapshotStorageKey } from './browser-session.mjs';
import { dispatchNotifications } from './notification-flow.mjs';

test('fresh browser games bootstrap with fixed seed one', async () => {
  const source = await readFile(new URL('./boot.js', import.meta.url), 'utf8');

  assert.match(source, /type: 'bootstrap', seed: 1/);
  assert.doesNotMatch(source, /type: 'bootstrap', seed: 7/);
});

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

test('successful action switches viewer, rebuilds, then persists the snapshot', async () => {
  const oldSnapshot = { activePlayerId: 1, marker: 'old' };
  const newSnapshot = { activePlayerId: 2, marker: 'new' };
  const events = [];
  const stored = [];
  const game = {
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
    snapshot: oldSnapshot,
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
          notifications: [{ type: 'first', args: {} }, { type: 'second', args: {} }],
        };
      }
      assert.deepEqual(request, { type: 'view', snapshot: newSnapshot, viewerId: 2 });
      return {
        ok: true,
        snapshot: newSnapshot,
        gamedatas: { me_id: 2 },
        viewHtml: '<div id="swd"></div>',
        notifications: [],
      };
    },
    async rebuild(view) {
      assert.equal(view.gamedatas.me_id, 2);
      events.push('rebuild');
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
    'notif:first',
    'notif:second',
    'runtime:view',
    'rebuild',
    'persist',
    'success',
  ]);
  assert.deepEqual(stored, [{ key: snapshotStorageKey, value: newSnapshot }]);
  assert.equal(session.getSnapshot(), newSnapshot);
});

test('failed actions retain the previous snapshot and report the error', async () => {
  const oldSnapshot = { activePlayerId: 1, marker: 'old' };
  let stored = false;
  let rebuilt = false;
  let failure = null;
  const game = { ajaxcall() {} };
  const session = createBrowserSession({
    game,
    snapshot: oldSnapshot,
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

test('local actions are locked until the pending request settles', async () => {
  const snapshot = { activePlayerId: 1 };
  let releaseFirst;
  const firstPending = new Promise(resolve => releaseFirst = resolve);
  let actionCalls = 0;
  const game = { ajaxcall() {} };
  const session = createBrowserSession({
    game,
    snapshot,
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
