import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { once as onceEvent } from 'node:events';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

import { aiPolicies } from './ai-session.mjs';
import * as autoPlayer from './auto-player.mjs';
import { createServer } from './dev-server.mjs';

const requiredMechanisms = [
  'conspiracy-prepared',
  'conspiracy-triggered',
  'decree-controlled',
  'divinity-activated',
  'divinity-placed',
  'influence-placed',
  'mythology-resolved',
  'offering-used',
  'pantheon-wonder-resolved',
  'senate-control-changed',
];

const observerSource = `(() => {
  const tracked = { resize: new Set(), scroll: new Set() };
  const originalAdd = window.addEventListener;
  const originalRemove = window.removeEventListener;
  window.addEventListener = function (type, listener, options) {
    tracked[type]?.add(listener);
    return originalAdd.call(this, type, listener, options);
  };
  window.removeEventListener = function (type, listener, options) {
    tracked[type]?.delete(listener);
    return originalRemove.call(this, type, listener, options);
  };
  const smoke = {
    actionResponses: [],
    mutationResponses: [],
    listenerCounts: () => ({ resize: tracked.resize.size, scroll: tracked.scroll.size }),
  };
  const originalFetch = window.fetch;
  window.fetch = async function (input, init) {
    let request = null;
    try {
      request = JSON.parse(init?.body || 'null');
    } catch {}
    const response = await originalFetch.call(this, input, init);
    const url = input instanceof Request ? input.url : String(input);
    if (request?.type === 'action' && new URL(url, location.href).pathname === '/local/php-runtime') {
      response.clone().json().then(result => smoke.actionResponses.push(result));
    }
    if (['action', 'canonical_action'].includes(request?.type)
        && new URL(url, location.href).pathname === '/local/php-runtime') {
      response.clone().json().then(result => smoke.mutationResponses.push({
        request: {
          type: request.type,
          canonicalAction: request.canonicalAction,
          viewerId: request.viewerId,
        },
        notifications: result.notifications ?? [],
        busy: document.getElementById('game_play_area')?.getAttribute('aria-busy'),
        title: document.getElementById('pagemaintitletext')?.textContent,
        activePlayerId: result.snapshot?.activePlayerId,
        state: result.gamedatas?.gamestate?.name,
      }));
    }
    return response;
  };
  window.__localBrowserSmoke = smoke;
})();`;

function delay(milliseconds) {
  return new Promise(resolveDelay => setTimeout(resolveDelay, milliseconds));
}

function recordBackgroundMechanisms(records, mechanisms) {
  const prepared = new Set();
  for (const { request, notifications } of records) {
    if (request.type !== 'canonical_action') continue;
    const types = new Set(notifications.map(notification => notification.type));
    if (types.has('placeInfluence')) mechanisms.add('influence-placed');
    if (types.has('decreeControlChanged')) mechanisms.add('senate-control-changed');
    if (types.has('decreeControlChanged') && types.has('decreeReveal')) {
      mechanisms.add('decree-controlled');
    }
    for (const notification of notifications) {
      if (notification.type === 'prepareConspiracy') {
        prepared.add(notification.args.conspiracyId);
        mechanisms.add('conspiracy-prepared');
      }
      if (notification.type === 'triggerConspiracy'
          && prepared.has(notification.args.conspiracyId)) {
        mechanisms.add('conspiracy-triggered');
      }
      if (notification.type === 'activateDivinity'
          && notification.args.offeringTokenIds?.length > 0) {
        mechanisms.add('offering-used');
      }
    }
  }
}

async function waitFor(check, label, timeout = 15000) {
  const deadline = Date.now() + timeout;
  let lastError;
  while (Date.now() < deadline) {
    try {
      const value = await check();
      if (value) return value;
    } catch (error) {
      lastError = error;
    }
    await delay(25);
  }
  throw new Error(`${label} timed out${lastError ? `: ${lastError.message}` : ''}`);
}

export class CdpClient {
  constructor(url) {
    this.socket = new WebSocket(url);
    this.nextId = 1;
    this.pending = new Map();
    this.listeners = new Map();
    this.failure = null;
    this.closing = false;
    this.ready = new Promise((resolveReady, rejectReady) => {
      this.resolveReady = resolveReady;
      this.rejectReady = rejectReady;
    });
    this.socket.addEventListener('open', () => this.resolveReady(), { once: true });
    this.socket.addEventListener('error', () => this.fail(new Error(`CDP WebSocket error for ${url}`)));
    this.socket.addEventListener('close', event => {
      const error = this.closing
        ? new Error('CDP client is closed')
        : new Error(`CDP WebSocket closed unexpectedly with code ${event.code}`);
      this.fail(error);
    });
    this.socket.addEventListener('message', event => {
      const message = JSON.parse(event.data);
      if (message.id) {
        const pending = this.pending.get(message.id);
        if (!pending) return;
        this.pending.delete(message.id);
        clearTimeout(pending.timer);
        if (message.error) pending.reject(new Error(message.error.message));
        else pending.resolve(message.result ?? {});
        return;
      }
      for (const listener of this.listeners.get(message.method) ?? []) listener(message.params ?? {});
    });
  }

  fail(error) {
    if (this.failure) return;
    this.failure = error;
    this.rejectReady(error);
    for (const pending of this.pending.values()) {
      clearTimeout(pending.timer);
      pending.reject(error);
    }
    this.pending.clear();
  }

  on(method, listener) {
    this.listeners.set(method, [...(this.listeners.get(method) ?? []), listener]);
  }

  once(method, timeout = 15000) {
    return new Promise((resolveOnce, rejectOnce) => {
      const remove = () => {
        const listeners = this.listeners.get(method) ?? [];
        this.listeners.set(method, listeners.filter(candidate => candidate !== listener));
      };
      const listener = params => {
        clearTimeout(timer);
        remove();
        resolveOnce(params);
      };
      const timer = setTimeout(() => {
        remove();
        rejectOnce(new Error(`${method} timed out`));
      }, timeout);
      this.on(method, listener);
    });
  }

  async send(method, params = {}, timeout = 15000) {
    if (this.failure) throw this.failure;
    await this.ready;
    if (this.failure) throw this.failure;
    const id = this.nextId;
    this.nextId += 1;
    const response = new Promise((resolveResponse, rejectResponse) => {
      const timer = setTimeout(() => {
        if (!this.pending.delete(id)) return;
        rejectResponse(new Error(`${method} timed out after ${timeout}ms`));
      }, timeout);
      this.pending.set(id, { resolve: resolveResponse, reject: rejectResponse, timer });
    });
    try {
      this.socket.send(JSON.stringify({ id, method, params }));
    } catch (error) {
      this.fail(error);
    }
    return response;
  }

  close() {
    this.closing = true;
    this.fail(new Error('CDP client is closed'));
    if (this.socket.readyState < 2) this.socket.close();
  }
}

async function evaluate(client, expression) {
  const result = await client.send('Runtime.evaluate', {
    expression,
    awaitPromise: true,
    returnByValue: true,
    userGesture: true,
  });
  if (result.exceptionDetails) {
    throw new Error(result.exceptionDetails.exception?.description || result.exceptionDetails.text);
  }
  return result.result?.value;
}

async function stopChromium(browser) {
  if (!browser || browser.exitCode !== null) return;
  const exited = onceEvent(browser, 'exit');
  browser.kill('SIGTERM');
  await Promise.race([exited, delay(2000)]);
  if (browser.exitCode === null) {
    browser.kill('SIGKILL');
    await onceEvent(browser, 'exit');
  }
}

async function launchChromium(profile) {
  const browser = spawn(process.env.CHROMIUM || 'chromium', [
    '--headless=new',
    '--no-sandbox',
    '--disable-dev-shm-usage',
    '--disable-gpu',
    '--no-first-run',
    '--no-default-browser-check',
    '--remote-debugging-address=127.0.0.1',
    '--remote-debugging-port=0',
    `--user-data-dir=${profile}`,
    'about:blank',
  ], { stdio: ['ignore', 'ignore', 'pipe'] });
  browser.stderr.setEncoding('utf8');
  let stderr = '';
  try {
    const endpoint = await new Promise((resolveEndpoint, rejectEndpoint) => {
      const timer = setTimeout(() => rejectEndpoint(new Error(`Chromium DevTools endpoint timed out\n${stderr}`)), 15000);
      browser.stderr.on('data', chunk => {
        stderr += chunk;
        const match = stderr.match(/DevTools listening on (ws:\/\/\S+)/);
        if (match) {
          clearTimeout(timer);
          resolveEndpoint(match[1]);
        }
      });
      browser.once('exit', code => {
        clearTimeout(timer);
        rejectEndpoint(new Error(`Chromium exited with code ${code}\n${stderr}`));
      });
    });
    const address = new URL(endpoint);
    const targetsUrl = `http://${address.host}/json/list`;
    const target = await waitFor(async () => {
      const response = await fetch(targetsUrl);
      if (!response.ok) return null;
      return (await response.json()).find(candidate => candidate.type === 'page');
    }, 'Chromium page target');
    return { browser, pageUrl: target.webSocketDebuggerUrl, stderr: () => stderr };
  } catch (error) {
    await stopChromium(browser);
    throw error;
  }
}

export async function runAiFirstTurnSmoke() {
  assert.ok(process.env.DUEL_AI_RUNNER, 'DUEL_AI_RUNNER is required');
  const profile = await mkdtemp(join(tmpdir(), 'sevenwondersduel-ai-chromium-'));
    const server = createServer({
      // Smoke matches go to the temporary profile, never the real archive.
      archiveDirectory: join(profile, 'match-archive'),
      aiRunnerPath: process.env.DUEL_AI_RUNNER,
      ppoPolicyPath: '/tmp/seven-wonders-duel-missing-policy.ts',
    });
  let browser;
  let client;
  const errors = [];
  try {
    await new Promise((resolveListen, rejectListen) => {
      server.once('error', rejectListen);
      server.listen(0, '127.0.0.1', resolveListen);
    });
    const baseUrl = `http://127.0.0.1:${server.address().port}`;
    const launched = await launchChromium(profile);
    browser = launched.browser;
    client = new CdpClient(launched.pageUrl);
    await client.ready;
    client.on('Runtime.exceptionThrown', params => {
      errors.push(params.exceptionDetails?.exception?.description || params.exceptionDetails?.text);
    });
    client.on('Runtime.consoleAPICalled', params => {
      if (params.type === 'error') {
        errors.push(params.args.map(argument => argument.value ?? argument.description).join(' '));
      }
    });
    await Promise.all([
      client.send('Runtime.enable'),
      client.send('Page.enable'),
      client.send('Emulation.setDeviceMetricsOverride', {
        width: 1440,
        height: 700,
        deviceScaleFactor: 1,
        mobile: false,
      }),
    ]);
    await client.send('Page.addScriptToEvaluateOnNewDocument', {
      source: `(() => {
        const values = [6, 1];
        crypto.getRandomValues = array => {
          array[0] = values.shift() ?? 0;
          return array;
        };
        const originalFetch = window.fetch;
        window.__pauseNextAi = false;
        window.__aiPaused = false;
        window.__failNextAi = false;
        window.__failedAiPayload = null;
        window.__retriedAiPayload = null;
        window.fetch = async function (input, init) {
          const path = new URL(input instanceof Request ? input.url : String(input), location.href).pathname;
          if (path === '/local/ai-action' && window.__failNextAi) {
            window.__failNextAi = false;
            window.__failedAiPayload = JSON.parse(init.body);
            return new Response(JSON.stringify({
              ok: false,
              request_id: window.__failedAiPayload.request.request_id,
              error: { code: 'policy_failed', message: 'controlled browser policy failure' },
            }), {
              status: 200,
              headers: { 'content-type': 'application/json' },
            });
          }
          if (path === '/local/ai-action'
              && window.__failedAiPayload
              && !window.__retriedAiPayload) {
            window.__retriedAiPayload = JSON.parse(init.body);
          }
          if (path === '/local/ai-action' && window.__pauseNextAi) {
            window.__pauseNextAi = false;
            window.__aiPaused = true;
            await new Promise(resolve => window.__releasePausedAi = resolve);
          }
          return originalFetch.call(this, input, init);
        };
      })();`,
    });
    const loaded = client.once('Page.loadEventFired');
    await client.send('Page.navigate', { url: `${baseUrl}/local/` });
    await loaded;
    await waitFor(
      () => evaluate(client, `document.getElementById('local-ai-setup')?.open === true`),
      'AI setup dialog',
    );
    await waitFor(
      () => evaluate(client, `document.querySelectorAll('input[name="local-ai"]').length === ${aiPolicies.length}
        && document.querySelector('input[name="local-ai"][value="ppo-50m"]')?.disabled === true
        && document.querySelector('[data-policy-reason="ppo-50m"]')?.textContent.length > 0`),
      'AI policy catalog',
    );
    const catalog = await evaluate(client, `(() => ({
      ids: [...document.querySelectorAll('input[name="local-ai"]')].map(input => input.value),
      selected: document.querySelector('input[name="local-ai"]:checked')?.value,
      ppoDisabled: document.querySelector('input[name="local-ai"][value="ppo-50m"]').disabled,
      ppoReason: document.querySelector('[data-policy-reason="ppo-50m"]').textContent,
    }))()`);
    assert.deepEqual(catalog.ids, aiPolicies.map(policy => policy.id));
    assert.equal(catalog.selected, 'greedy:v1');
    assert.equal(catalog.ppoDisabled, true);
    assert.match(catalog.ppoReason, /PPO_POLICY_PATH/);
    const paymentAccessibility = await evaluate(client, `(() => {
      const dialog = document.getElementById('local-payment-choice');
      const status = document.getElementById('local-payment-status');
      return {
        labelledBy: dialog.getAttribute('aria-labelledby'),
        describedBy: dialog.getAttribute('aria-describedby'),
        statusRole: status.getAttribute('role'),
        statusLive: status.getAttribute('aria-live'),
      };
    })()`);
    assert.deepEqual(paymentAccessibility, {
      labelledBy: 'local-payment-title',
      describedBy: 'local-payment-description',
      statusRole: 'status',
      statusLive: 'polite',
    });
    const logAccessibility = await evaluate(client, `(() => {
      const panel = document.querySelector('.local-game-log');
      const entries = document.getElementById('local-game-log-entries');
      return {
        labelledBy: panel.getAttribute('aria-labelledby'),
        role: entries.getAttribute('role'),
        live: entries.getAttribute('aria-live'),
        relevant: entries.getAttribute('aria-relevant'),
        emptyHidden: document.getElementById('local-game-log-empty').hidden,
      };
    })()`);
    assert.deepEqual(logAccessibility, {
      labelledBy: 'local-game-log-title',
      role: 'log',
      live: 'polite',
      relevant: 'additions',
      emptyHidden: false,
    });
    await evaluate(client, `document.getElementById('local-ai-start').click()`);
    await waitFor(
      () => evaluate(client, `window.localSevenWondersDuelSession?.getSession().revision === 1`),
      'first AI action',
    );
    const result = await evaluate(client, `(() => {
      const session = window.localSevenWondersDuelSession.getSession();
      return {
        revision: session.revision,
        humanSeat: session.humanSeat,
        rootSeed: session.rootSeed,
        nextAiDecisionIndex: session.nextAiDecisionIndex,
        canonicalHistory: session.canonicalHistory,
        activePlayerId: session.snapshot.activePlayerId,
        playerId: Number(window.localSevenWondersDuel.player_id),
        dialogOpen: document.getElementById('local-ai-setup').open,
        busy: document.getElementById('game_play_area').getAttribute('aria-busy'),
        humanLabel: document.getElementById('local-seat-2').textContent,
        aiLabel: document.getElementById('local-seat-1').textContent,
        startPlayerButtons: Object.fromEntries([...document.querySelectorAll('#select_start_player .action_button')]
          .map(button => [button.dataset.playerId, button.querySelector('span').textContent])),
        paymentStatusConnected: document.getElementById('local-payment-status').isConnected,
        logEntries: Array.from(document.querySelectorAll('#local-game-log-entries > li'), entry => entry.textContent.trim()),
        logEmptyHidden: document.getElementById('local-game-log-empty').hidden,
        fitWidth: window.localSevenWondersDuel.getAvailableDimensions()[0],
        playAreaWidth: document.getElementById('game_play_area').clientWidth,
        stored: JSON.parse(localStorage.getItem('sevenwondersduel.localAiSession.v1')),
      };
    })()`);
    assert.equal(result.revision, 1);
    assert.equal(result.humanSeat, 1);
    assert.equal(result.rootSeed, 7);
    assert.equal(result.nextAiDecisionIndex, 1);
    assert.equal(result.canonicalHistory.length, 1);
    assert.match(result.canonicalHistory[0], /^select_wonder\(wonderId=[0-9]+\)$/);
    assert.equal(result.activePlayerId, 2);
    assert.equal(result.playerId, 2);
    assert.equal(result.dialogOpen, false);
    assert.equal(result.busy, 'false');
    assert.match(result.humanLabel, /You/);
    assert.match(result.aiLabel, /Greedy/);
    assert.deepEqual(result.startPlayerButtons, { 1: 'Greedy', 2: 'You' });
    assert.equal(result.paymentStatusConnected, true);
    assert.equal(result.logEntries.length, 1);
    assert.match(result.logEntries[0], /^Player 1 selected wonder /);
    assert.equal(result.logEmptyHidden, true);
    assert.ok(result.fitWidth <= result.playAreaWidth, JSON.stringify(result));
    assert.equal(result.stored.revision, result.revision);
    assert.equal(result.stored.humanSeat, result.humanSeat);
    assert.equal(result.stored.rootSeed, result.rootSeed);
    assert.deepEqual(result.stored.canonicalHistory, result.canonicalHistory);

    const humanReload = client.once('Page.loadEventFired');
    await client.send('Page.reload', { ignoreCache: true });
    await humanReload;
    await waitForReady(client);
    const recoveredHuman = await evaluate(client, `(() => {
      const session = window.localSevenWondersDuelSession.getSession();
      return {
        sessionId: session.sessionId,
        revision: session.revision,
        humanSeat: session.humanSeat,
        rootSeed: session.rootSeed,
        history: session.canonicalHistory,
        activePlayerId: session.snapshot.activePlayerId,
        playerId: Number(window.localSevenWondersDuel.player_id),
        dialogOpen: document.getElementById('local-ai-setup').open,
      };
    })()`);
    assert.deepEqual(recoveredHuman, {
      sessionId: result.stored.sessionId,
      revision: result.revision,
      humanSeat: result.humanSeat,
      rootSeed: result.rootSeed,
      history: result.canonicalHistory,
      activePlayerId: result.activePlayerId,
      playerId: result.playerId,
      dialogOpen: false,
    });

    const replacement = await evaluate(client, `(() => {
      const dialog = document.getElementById('local-ai-setup');
      const before = localStorage.getItem('sevenwondersduel.localAiSession.v1');
      let confirmations = 0;
      window.confirm = () => { confirmations += 1; return false; };
      document.getElementById('local-new-game').click();
      const denied = !dialog.open && localStorage.getItem('sevenwondersduel.localAiSession.v1') === before;
      window.confirm = () => { confirmations += 1; return true; };
      document.getElementById('local-new-game').click();
      const accepted = dialog.open && localStorage.getItem('sevenwondersduel.localAiSession.v1') === before;
      return { confirmations, denied, accepted };
    })()`);
    assert.deepEqual(replacement, { confirmations: 2, denied: true, accepted: true });
    const failedReplacement = await evaluate(client, `(async () => {
      const originalFetch = window.fetch;
      const ppo = document.querySelector('input[name="local-ai"][value="ppo-50m"]');
      ppo.disabled = false;
      ppo.checked = true;
      window.fetch = async function (input, init) {
        const path = new URL(input instanceof Request ? input.url : String(input), location.href).pathname;
        if (path === '/local/ai-policies') {
          return new Response(JSON.stringify({ ok: true, policies: [] }), {
            status: 200,
            headers: { 'content-type': 'application/json' },
          });
        }
        return originalFetch.call(this, input, init);
      };
      document.getElementById('local-ai-start').click();
      let message = '';
      try {
        await window.localSevenWondersDuelReady;
      } catch (error) {
        message = error.message;
      } finally {
        window.fetch = originalFetch;
      }
      const session = window.localSevenWondersDuelSession.getSession();
      const stored = JSON.parse(localStorage.getItem('sevenwondersduel.localAiSession.v1'));
      document.getElementById('local-ai-setup').close();
      return {
        message,
        sessionId: session.sessionId,
        revision: session.revision,
        storedSessionId: stored.sessionId,
        storedRevision: stored.revision,
        ready: document.documentElement.dataset.localRuntimeReady,
      };
    })()`);
    assert.deepEqual(failedReplacement, {
      message: '50M PPO (legacy) is unavailable: policy contract mismatch',
      sessionId: result.stored.sessionId,
      revision: result.revision,
      storedSessionId: result.stored.sessionId,
      storedRevision: result.revision,
      ready: 'true',
    });
    assert.ok(errors.some(message => message.includes('50M PPO (legacy) is unavailable')));
    errors.length = 0;

    const humanTrace = [];
    let retryBaseline;
    for (let attempt = 0; attempt < 3; attempt += 1) {
      const position = await evaluate(client, `(() => {
        const session = window.localSevenWondersDuelSession.getSession();
        return { gamedatas: window.localSevenWondersDuel.gamedatas, revision: session.revision };
      })()`);
      const choice = autoPlayer.chooseAction({ gamedatas: position.gamedatas }, 'draw', humanTrace);
      humanTrace.push({ ...choice, succeeded: true });
      await evaluate(client, `(({ action, data }) => {
        window.__failNextAi = true;
        window.localSevenWondersDuel.ajaxcall(
          '/sevenwondersduel/sevenwondersduel/' + action + '.html',
          data,
        );
        return true;
      })(${JSON.stringify(choice)})`);
      await waitFor(
        () => evaluate(client, `document.getElementById('local-ai-paused').hidden === false
          || (() => {
            const session = window.localSevenWondersDuelSession.getSession();
            return session.revision > ${position.revision}
              && session.snapshot.activePlayerId === session.humanSeat + 1
              && document.getElementById('game_play_area').getAttribute('aria-busy') === 'false';
          })()`),
        'controlled AI failure or next human action',
      );
      if (await evaluate(client, `document.getElementById('local-ai-paused').hidden === false`)) {
        retryBaseline = await evaluate(client, `(() => {
          const session = window.localSevenWondersDuelSession.getSession();
          const stored = JSON.parse(localStorage.getItem('sevenwondersduel.localAiSession.v1'));
          let confirmations = 0;
          window.confirm = () => { confirmations += 1; return false; };
          document.getElementById('local-ai-paused-new-game').click();
          return {
            session,
            stored,
            confirmations,
            title: document.getElementById('pagemaintitletext').textContent,
            message: document.getElementById('local-ai-paused-message').textContent,
            live: document.getElementById('local-ai-paused').getAttribute('aria-live'),
            tableInert: document.getElementById('game_play_area').inert,
            actionsInert: document.getElementById('generalactions').inert,
            boardsInert: document.getElementById('player_boards').inert,
            busy: document.getElementById('game_play_area').getAttribute('aria-busy'),
            focused: document.activeElement?.id,
            tableFocused: document.querySelector(
              '#game_play_area :focus, #generalactions :focus, #player_boards :focus',
            ) !== null,
          };
        })()`);
        break;
      }
    }
    assert.ok(retryBaseline);
    assert.deepEqual(retryBaseline.stored, retryBaseline.session);
    assert.equal(retryBaseline.confirmations, 1);
    assert.equal(retryBaseline.title, 'AI turn paused');
    assert.match(retryBaseline.message, /policy_failed: controlled browser policy failure/);
    assert.equal(retryBaseline.live, 'assertive');
    assert.equal(retryBaseline.tableInert, true);
    assert.equal(retryBaseline.actionsInert, true);
    assert.equal(retryBaseline.boardsInert, true);
    assert.equal(retryBaseline.busy, 'false');
    assert.equal(retryBaseline.focused, 'local-ai-retry');
    assert.equal(retryBaseline.tableFocused, false);
    assert.ok(errors.some(message => message.includes('controlled browser policy failure')));
    errors.length = 0;

    await evaluate(client, `document.getElementById('local-ai-retry').click()`);
    await waitForHumanOrTerminal(client);
    const retryResult = await evaluate(client, `(() => {
      const session = window.localSevenWondersDuelSession.getSession();
      const stored = JSON.parse(localStorage.getItem('sevenwondersduel.localAiSession.v1'));
      const first = structuredClone(window.__failedAiPayload);
      const retry = structuredClone(window.__retriedAiPayload);
      const firstId = first.request.request_id;
      const retryId = retry.request.request_id;
      first.request.request_id = null;
      retry.request.request_id = null;
      return {
        session,
        stored,
        first,
        retry,
        firstId,
        retryId,
        overlayHidden: document.getElementById('local-ai-paused').hidden,
        tableInert: document.getElementById('game_play_area').inert,
      };
    })()`);
    assert.notEqual(retryResult.firstId, retryResult.retryId);
    assert.deepEqual(retryResult.retry, retryResult.first);
    assert.equal(retryResult.first.policy.id, retryResult.retry.policy.id);
    assert.ok(retryResult.session.revision > retryBaseline.session.revision);
    assert.ok(retryResult.session.nextAiDecisionIndex
      > retryBaseline.session.nextAiDecisionIndex);
    assert.equal(retryResult.session.humanSeat, retryBaseline.session.humanSeat);
    assert.equal(retryResult.session.rootSeed, retryBaseline.session.rootSeed);
    assert.deepEqual(retryResult.stored, retryResult.session);
    assert.equal(retryResult.overlayHidden, true);
    assert.equal(retryResult.tableInert, false);

    let pausedSession;
    for (let attempt = 0; attempt < 3; attempt += 1) {
      const position = await evaluate(client, `(() => {
        const session = window.localSevenWondersDuelSession.getSession();
        return {
          gamedatas: window.localSevenWondersDuel.gamedatas,
          revision: session.revision,
        };
      })()`);
      const choice = autoPlayer.chooseAction({ gamedatas: position.gamedatas }, 'draw', humanTrace);
      humanTrace.push({ ...choice, succeeded: true });
      await evaluate(client, `(({ action, data }) => {
        window.__pauseNextAi = true;
        window.localSevenWondersDuel.ajaxcall(
          '/sevenwondersduel/sevenwondersduel/' + action + '.html',
          data,
        );
        return true;
      })(${JSON.stringify(choice)})`);
      await waitFor(
        () => evaluate(client, `window.__aiPaused === true
          || (() => {
            const session = window.localSevenWondersDuelSession.getSession();
            return session.revision > ${position.revision}
              && session.snapshot.activePlayerId === session.humanSeat + 1
              && document.getElementById('game_play_area').getAttribute('aria-busy') === 'false';
          })()`),
        'human commit before paused AI recovery',
      );
      if (await evaluate(client, 'window.__aiPaused === true')) {
        pausedSession = await evaluate(
          client,
          `JSON.parse(localStorage.getItem('sevenwondersduel.localAiSession.v1'))`,
        );
        break;
      }
      await waitFor(
        () => evaluate(client, `document.getElementById('game_play_area').getAttribute('aria-busy') === 'false'`),
        'next human action',
      );
      await evaluate(client, 'window.__pauseNextAi = false');
    }
    assert.ok(pausedSession);
    assert.notEqual(pausedSession.snapshot.activePlayerId, pausedSession.humanSeat + 1);

    const aiReload = client.once('Page.loadEventFired');
    await client.send('Page.reload', { ignoreCache: true });
    await aiReload;
    await waitForReady(client);
    const recoveredAi = await evaluate(client, `(() => {
      const session = window.localSevenWondersDuelSession.getSession();
      return {
        sessionId: session.sessionId,
        revision: session.revision,
        humanSeat: session.humanSeat,
        rootSeed: session.rootSeed,
        nextAiDecisionIndex: session.nextAiDecisionIndex,
        history: session.canonicalHistory,
        activePlayerId: session.snapshot.activePlayerId,
        busy: document.getElementById('game_play_area').getAttribute('aria-busy'),
      };
    })()`);
    assert.equal(recoveredAi.sessionId, pausedSession.sessionId);
    assert.equal(recoveredAi.humanSeat, pausedSession.humanSeat);
    assert.equal(recoveredAi.rootSeed, pausedSession.rootSeed);
    assert.ok(recoveredAi.revision > pausedSession.revision);
    assert.ok(recoveredAi.nextAiDecisionIndex > pausedSession.nextAiDecisionIndex);
    assert.deepEqual(
      recoveredAi.history.slice(0, pausedSession.canonicalHistory.length),
      pausedSession.canonicalHistory,
    );
    assert.equal(recoveredAi.activePlayerId, recoveredAi.humanSeat + 1);
    assert.equal(recoveredAi.busy, 'false');
    assert.deepEqual(errors, []);

    const failedBuildReplacement = await evaluate(client, `(async () => {
      const oldGame = window.localSevenWondersDuel;
      const oldSession = window.localSevenWondersDuelSession;
      const oldPlayArea = document.getElementById('game_play_area');
      const oldPageTitle = document.getElementById('page-title');
      const oldPlayerBoards = document.getElementById('player_boards');
      window.confirm = () => true;
      document.getElementById('local-new-game').click();
      const originalLoad = window.localBga.loadAmdModule;
      window.localBga.loadAmdModule = async function (url) {
        if (url === '/sevenwondersduel.js') throw new Error('staged UI build failed');
        return originalLoad.call(this, url);
      };
      document.getElementById('local-ai-start').click();
      let message = '';
      try {
        await window.localSevenWondersDuelReady;
      } catch (error) {
        message = error.message;
      } finally {
        window.localBga.loadAmdModule = originalLoad;
      }
      const session = window.localSevenWondersDuelSession.getSession();
      const stored = JSON.parse(localStorage.getItem('sevenwondersduel.localAiSession.v1'));
      document.getElementById('local-ai-setup').close();
      return {
        message,
        sessionId: session.sessionId,
        revision: session.revision,
        storedSessionId: stored.sessionId,
        storedRevision: stored.revision,
        gameRestored: window.localSevenWondersDuel === oldGame,
        sessionRestored: window.localSevenWondersDuelSession === oldSession,
        playAreaRestored: document.getElementById('game_play_area') === oldPlayArea,
        pageTitleRestored: document.getElementById('page-title') === oldPageTitle,
        playerBoardsRestored: document.getElementById('player_boards') === oldPlayerBoards,
      };
    })()`);
    assert.deepEqual(failedBuildReplacement, {
      message: 'staged UI build failed',
      sessionId: recoveredAi.sessionId,
      revision: recoveredAi.revision,
      storedSessionId: recoveredAi.sessionId,
      storedRevision: recoveredAi.revision,
      gameRestored: true,
      sessionRestored: true,
      playAreaRestored: true,
      pageTitleRestored: true,
      playerBoardsRestored: true,
    });
    assert.ok(errors.some(message => message.includes('staged UI build failed')));
    errors.length = 0;

    const failedPublishReplacement = await evaluate(client, `(async () => {
      const key = 'sevenwondersduel.localAiSession.v1';
      const oldGame = window.localSevenWondersDuel;
      const oldSession = window.localSevenWondersDuelSession;
      const oldProductionInstance = bgagame.sevenwondersduel.instance;
      const oldAnimators = [
        bgagame.CoinAnimator.get(),
        bgagame.CubeAnimator.get(),
        bgagame.MilitaryTrackAnimator.get(),
      ];
      const oldActivePlayer = document.getElementById('local-active-player').textContent;
      const oldGameState = document.getElementById('local-game-state').textContent;
      const oldRootStyle = document.documentElement.getAttribute('style');
      const originalSetItem = Storage.prototype.setItem;
      window.confirm = () => true;
      document.getElementById('local-new-game').click();
      Storage.prototype.setItem = function (storageKey, value) {
        if (this === localStorage && storageKey === key) {
          throw new Error('staged session store failed');
        }
        return originalSetItem.call(this, storageKey, value);
      };
      document.getElementById('local-ai-start').click();
      let message = '';
      try {
        await window.localSevenWondersDuelReady;
      } catch (error) {
        message = error.message;
      } finally {
        Storage.prototype.setItem = originalSetItem;
      }
      const session = window.localSevenWondersDuelSession.getSession();
      const stored = JSON.parse(localStorage.getItem(key));
      document.getElementById('local-ai-setup').close();
      return {
        message,
        sessionId: session.sessionId,
        revision: session.revision,
        storedSessionId: stored.sessionId,
        storedRevision: stored.revision,
        gameRestored: window.localSevenWondersDuel === oldGame,
        sessionRestored: window.localSevenWondersDuelSession === oldSession,
        productionInstanceRestored: bgagame.sevenwondersduel.instance === oldProductionInstance,
        animatorsRestored: [
          bgagame.CoinAnimator.prototype.instance,
          bgagame.CubeAnimator.prototype.instance,
          bgagame.MilitaryTrackAnimator.prototype.instance,
        ].every((animator, index) => animator === oldAnimators[index]),
        activePlayerRestored:
          document.getElementById('local-active-player').textContent === oldActivePlayer,
        gameStateRestored:
          document.getElementById('local-game-state').textContent === oldGameState,
        rootStyleRestored: document.documentElement.getAttribute('style') === oldRootStyle,
      };
    })()`);
    assert.deepEqual(failedPublishReplacement, {
      message: 'staged session store failed',
      sessionId: recoveredAi.sessionId,
      revision: recoveredAi.revision,
      storedSessionId: recoveredAi.sessionId,
      storedRevision: recoveredAi.revision,
      gameRestored: true,
      sessionRestored: true,
      productionInstanceRestored: true,
      animatorsRestored: true,
      activePlayerRestored: true,
      gameStateRestored: true,
      rootStyleRestored: true,
    });
    assert.ok(errors.some(message => message.includes('staged session store failed')));
    errors.length = 0;

    const rollbackPosition = await evaluate(client, `(() => ({
      gamedatas: window.localSevenWondersDuel.gamedatas,
      revision: window.localSevenWondersDuelSession.getSession().revision,
    }))()`);
    const rollbackChoice = autoPlayer.chooseAction(
      { gamedatas: rollbackPosition.gamedatas },
      'draw',
      humanTrace,
    );
    await evaluate(client, `(({ action, data }) => new Promise((resolve, reject) => {
      const game = window.localSevenWondersDuel;
      game.ajaxcall(
        '/sevenwondersduel/sevenwondersduel/' + action + '.html',
        data,
        game,
        () => window.localSevenWondersDuelSession.settle().then(resolve),
        (_isError, message) => reject(new Error(message)),
      );
    }))(${JSON.stringify(rollbackChoice)})`);
    await waitForHumanOrTerminal(client);
    const rollbackAction = await evaluate(client, `(() => {
      const session = window.localSevenWondersDuelSession.getSession();
      return {
        revision: session.revision,
        storedRevision: JSON.parse(
          localStorage.getItem('sevenwondersduel.localAiSession.v1'),
        ).revision,
        activePlayerId: session.snapshot.activePlayerId,
        humanSeat: session.humanSeat,
      };
    })()`);
    assert.ok(rollbackAction.revision > rollbackPosition.revision);
    assert.equal(rollbackAction.storedRevision, rollbackAction.revision);
    assert.equal(rollbackAction.activePlayerId, rollbackAction.humanSeat + 1);

    const legacy = await evaluate(client, `(() => {
      const raw = '{"legacy":true}';
      localStorage.setItem('sevenwondersduel.localRuntime.snapshot', raw);
      localStorage.removeItem('sevenwondersduel.localAiSession.v1');
      return raw;
    })()`);
    const legacyReload = client.once('Page.loadEventFired');
    await client.send('Page.reload', { ignoreCache: true });
    await legacyReload;
    await waitFor(
      () => evaluate(client, `document.getElementById('local-ai-setup')?.open === true`),
      'setup after ignored legacy snapshot',
    );
    assert.deepEqual(await evaluate(client, `(() => ({
      legacy: localStorage.getItem('sevenwondersduel.localRuntime.snapshot'),
      ai: localStorage.getItem('sevenwondersduel.localAiSession.v1'),
    }))()`), { legacy, ai: null });

    const corrupt = '{broken';
    await evaluate(client, `localStorage.setItem('sevenwondersduel.localAiSession.v1', ${JSON.stringify(corrupt)})`);
    const corruptReload = client.once('Page.loadEventFired');
    await client.send('Page.reload', { ignoreCache: true });
    await corruptReload;
    await waitFor(
      () => evaluate(client, `document.getElementById('local-ai-setup')?.open === true
        && document.getElementById('local-runtime-error')?.hidden === false`),
      'corrupt session recovery error',
    );
    assert.equal(
      await evaluate(client, `localStorage.getItem('sevenwondersduel.localAiSession.v1')`),
      corrupt,
    );
    const corruptReplacement = await evaluate(client, `(async () => {
      let confirmations = 0;
      window.confirm = () => { confirmations += 1; return false; };
      document.getElementById('local-ai-start').click();
      await window.localSevenWondersDuelReady;
      return {
        confirmations,
        dialogOpen: document.getElementById('local-ai-setup').open,
        stored: localStorage.getItem('sevenwondersduel.localAiSession.v1'),
      };
    })()`);
    assert.deepEqual(corruptReplacement, {
      confirmations: 1,
      dialogOpen: true,
      stored: corrupt,
    });
    assert.ok(errors.length > 0);
    delete result.stored;
    return {
      ...result,
      recoveredHuman,
      recoveredAi,
      retryResult: {
        revision: retryResult.session.revision,
        nextAiDecisionIndex: retryResult.session.nextAiDecisionIndex,
        policyId: retryResult.retry.policy.id,
      },
      replacement,
      failedReplacement,
      failedBuildReplacement,
      failedPublishReplacement,
      rollbackAction,
      corruptReplacement,
      legacyIgnored: true,
      corruptPreserved: true,
    };
  } finally {
    client?.close();
    await stopChromium(browser);
    await new Promise(resolveClose => server.close(resolveClose));
    await rm(profile, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 });
  }
}

async function waitForReady(client) {
  await waitFor(
    () => evaluate(client, `typeof window.localSevenWondersDuelReady !== 'undefined'`),
    'local browser bootstrap',
  );
  await evaluate(client, `(async () => { await window.localSevenWondersDuelReady; return true; })()`);
  try {
    await waitFor(
      () => evaluate(client, `document.documentElement.dataset.localRuntimeReady === 'true' && !!window.localSevenWondersDuelSession`),
      'local browser readiness',
    );
  } catch (error) {
    const state = await evaluate(client, `(() => ({
      dialogOpen: document.getElementById('local-ai-setup')?.open,
      error: document.getElementById('local-runtime-error')?.textContent,
    }))()`);
    error.message += `: ${JSON.stringify(state)}`;
    throw error;
  }
}

async function readBrowserState(client) {
  return evaluate(client, `(() => {
    const game = window.localSevenWondersDuel;
    const session = window.localSevenWondersDuelSession.getSession();
    const snapshot = session.snapshot;
    const panel = document.getElementById('local-runtime-error');
    return {
      gamedatas: game.gamedatas,
      snapshot,
      humanSeat: session.humanSeat,
      revision: session.revision,
      canonicalHistoryLength: session.canonicalHistory.length,
      playerId: Number(game.player_id),
      currentPlayerActive: document.body.classList.contains('current_player_is_active'),
      busy: document.getElementById('game_play_area').getAttribute('aria-busy'),
      actionResponseCount: window.__localBrowserSmoke.actionResponses.length,
      listenerCounts: window.__localBrowserSmoke.listenerCounts(),
      errorPanel: panel && !panel.hidden ? panel.textContent.trim() : '',
    };
  })()`);
}

async function probeTerminalUi(client) {
  return evaluate(client, `(async () => {
    const game = window.localSevenWondersDuel;
    const winner = Number(Object.keys(game.gamedatas.players)[0]);
    const render = condition => {
      const situation = structuredClone(game.gamedatas.playersSituation);
      situation.winner = winner;
      situation.endGameCondition = condition;
      game.updatePlayersSituation(situation);
    };
    render(1);
    const scientific = document.querySelector(
      '.player' + winner + ' .player_building_column.Green',
    )?.classList.contains('endgame_highlight') === true;
    render(2);
    const military = document.getElementById('conflict_pawn')
      ?.classList.contains('endgame_highlight') === true;
    render(6);
    const politicalCubes = [...document.querySelectorAll(
      '.influence_containers .agora_cube.player' + winner,
    )];
    const political = politicalCubes.length > 0
      && politicalCubes.every(node => node.classList.contains('endgame_highlight'));
    const endGame = document.getElementById('end_game_container');
    endGame.style.display = 'none';
    render(3);
    const civilian = getComputedStyle(endGame).display !== 'none';
    endGame.style.display = 'none';
    render(5);
    const draw = getComputedStyle(endGame).display !== 'none';
    await new Promise(resolve => setTimeout(resolve, 0));
    return { scientific, military, political, civilian, draw };
  })()`);
}

async function waitForHumanOrTerminal(client) {
  await waitFor(
    () => evaluate(client, `(() => {
      const session = window.localSevenWondersDuelSession?.getSession();
      const state = window.localSevenWondersDuel?.gamedatas?.gamestate?.name;
      return !!session
        && document.getElementById('game_play_area').getAttribute('aria-busy') === 'false'
        && (state === 'gameEnd' || session.snapshot.activePlayerId === session.humanSeat + 1);
    })()`),
    'AI handoff or terminal state',
  );
}

async function performAction(client, action, data, responseIndex) {
  const request = JSON.stringify({ action, data });
  await evaluate(client, `(({ action, data }) => new Promise((resolve, reject) => {
    const game = window.localSevenWondersDuel;
    game.ajaxcall(
      \`/sevenwondersduel/sevenwondersduel/\${action}.html\`,
      data,
      game,
      () => window.localSevenWondersDuelSession.settle().then(resolve),
      (_isError, message) => reject(new Error(message)),
    );
  }))(${request})`);
  return waitFor(
    async () => {
      const count = await evaluate(client, 'window.__localBrowserSmoke.actionResponses.length');
      if (count <= responseIndex) return null;
      return evaluate(client, `window.__localBrowserSmoke.actionResponses[${responseIndex}]`);
    },
    `browser response for ${action}`,
  );
}

async function performClick(client, selector, responseIndex, label, alignWithParent = false) {
  const target = await evaluate(client, `(({ selector }) => {
    const node = document.querySelector(selector);
    if (!node) return null;
    window.__localBrowserSmoke.clickedSession = window.localSevenWondersDuelSession;
    node.scrollIntoView({ block: 'center', inline: 'center' });
    return new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(() => {
      const rect = node.getBoundingClientRect();
      const parentRect = node.parentElement.getBoundingClientRect();
      const x = rect.left + rect.width / 2;
      const y = rect.top + rect.height / 2;
      const hit = document.elementFromPoint(x, y);
      resolve({
        x,
        y,
        hit: hit === node || node.contains(hit),
        parentOffset: { x: rect.left - parentRect.left, y: rect.top - parentRect.top },
      });
    })));
  })(${JSON.stringify({ selector })})`);
  assert.ok(target, `${label} must exist`);
  if (alignWithParent) {
    assert.ok(Math.abs(target.parentOffset.x) < 1, `${label} horizontal offset is ${target.parentOffset.x}`);
    assert.ok(Math.abs(target.parentOffset.y) < 1, `${label} vertical offset is ${target.parentOffset.y}`);
  }
  assert.equal(target.hit, true, `${label} must receive the physical click`);
  await client.send('Input.dispatchMouseEvent', { type: 'mousePressed', x: target.x, y: target.y, button: 'left', clickCount: 1 });
  await client.send('Input.dispatchMouseEvent', { type: 'mouseReleased', x: target.x, y: target.y, button: 'left', clickCount: 1 });
  const result = await waitFor(
    async () => {
      const count = await evaluate(client, 'window.__localBrowserSmoke.actionResponses.length');
      if (count <= responseIndex) return null;
      return evaluate(client, `window.__localBrowserSmoke.actionResponses[${responseIndex}]`);
    },
    `browser response for ${label}`,
  );
  if (!result.ok) return result;
  await waitFor(
    () => evaluate(client, 'window.localSevenWondersDuelSession !== window.__localBrowserSmoke.clickedSession'),
    `browser rebuild after ${label}`,
  );
  return result;
}

export async function runBrowserSmoke({
  humanSeat = 1,
  rootSeed = 1,
  requireMechanisms = true,
} = {}) {
  const startedAt = Date.now();
  const browserProfile = await mkdtemp(join(tmpdir(), 'sevenwondersduel-chromium-'));
  // Smoke matches go to the temporary profile, never the real archive.
  const server = createServer({ archiveDirectory: join(browserProfile, 'match-archive') });
  let browser;
  let client;
  const errors = [];
  const history = [];
  let current = null;

  try {
    await new Promise((resolveListen, rejectListen) => {
      server.once('error', rejectListen);
      server.listen(0, '127.0.0.1', resolveListen);
    });
    const baseUrl = `http://127.0.0.1:${server.address().port}`;
    const launched = await launchChromium(browserProfile);
    browser = launched.browser;
    client = new CdpClient(launched.pageUrl);
    await client.ready;

    client.on('Runtime.exceptionThrown', params => {
      errors.push(`exception: ${params.exceptionDetails?.exception?.description || params.exceptionDetails?.text}`);
    });
    client.on('Runtime.consoleAPICalled', params => {
      if (params.type === 'error') {
        errors.push(`console: ${params.args.map(argument => argument.value ?? argument.description).join(' ')}`);
      }
    });
    client.on('Log.entryAdded', params => {
      if (params.entry.level === 'error') errors.push(`log: ${params.entry.text}`);
    });
    client.on('Network.responseReceived', params => {
      if (params.response.status >= 400) errors.push(`http ${params.response.status}: ${params.response.url}`);
    });

    await Promise.all([
      client.send('Runtime.enable'),
      client.send('Log.enable'),
      client.send('Network.enable'),
      client.send('Page.enable'),
      client.send('Emulation.setDeviceMetricsOverride', { width: 1200, height: 700, deviceScaleFactor: 1, mobile: false }),
    ]);
    await client.send('Page.addScriptToEvaluateOnNewDocument', {
      source: `${observerSource}\n(() => {
        const values = [${rootSeed - 1}, ${humanSeat}];
        crypto.getRandomValues = array => {
          array[0] = values.shift() ?? 0;
          return array;
        };
      })();`,
    });
    const loaded = client.once('Page.loadEventFired');
    await client.send('Page.navigate', { url: `${baseUrl}/local/` });
    await loaded;
    await waitFor(
      () => evaluate(client, `document.getElementById('local-ai-setup')?.open === true`),
      'AI setup dialog',
    );
    await evaluate(client, `document.getElementById('local-ai-start').click()`);
    await waitForReady(client);

    const pageBackground = await evaluate(client, `(async () => {
      const html = getComputedStyle(document.documentElement).backgroundImage;
      const source = html.match(/url\\(["']?(.*?)["']?\\)/)?.[1] ?? '';
      const imageLoaded = await new Promise(resolve => {
        const image = new Image();
        image.onload = () => resolve(image.naturalWidth > 0 && image.naturalHeight > 0);
        image.onerror = () => resolve(false);
        image.src = source;
      });
      return { html, body: getComputedStyle(document.body).backgroundImage, imageLoaded };
    })()`);
    assert.match(pageBackground.html, /\/local\/back-main\.webp/);
    assert.equal(pageBackground.body, 'none');
    assert.equal(pageBackground.imageLoaded, true);

    const fitToScreen = await evaluate(client, `(async () => {
      const game = window.localSevenWondersDuel;
      const mode = document.getElementById('setting_auto_scale');
      const scale = document.getElementById('setting_scale');
      mode.value = '0';
      mode.dispatchEvent(new Event('change', { bubbles: true }));
      scale.value = '150';
      scale.dispatchEvent(new Event('change', { bubbles: true }));
      await new Promise(resolve => setTimeout(resolve, 120));
      const manualScale = game.scale;
      mode.value = '1';
      mode.dispatchEvent(new Event('change', { bubbles: true }));
      await new Promise(resolve => setTimeout(resolve, 120));
      const available = game.getAvailableDimensions();
      const current = game.getCurrentDimensions();
      return {
        autoScale: game.autoScale,
        manualScale,
        scale: game.scale,
        available,
        current,
      };
    })()`);
    assert.equal(fitToScreen.autoScale, 1);
    assert.ok(fitToScreen.scale < 1, JSON.stringify(fitToScreen));

    const fadeOut = await evaluate(client, `(() => {
      const probe = document.createElement('div');
      document.body.append(probe);
      const animation = window.localSevenWondersDuel.fadeOutAndDestroy(probe, 250, 0);
      return Promise.resolve().then(() => ({ animation: !!animation, removed: !probe.isConnected }));
    })()`);
    assert.deepEqual(fadeOut, { animation: true, removed: true });

    const offeringTokenSelection = await evaluate(client, `(() => {
      const game = window.localSevenWondersDuel;
      const token = document.createElement('div');
      token.className = 'offering_token';
      token.dataset.offeringTokenId = '2';
      const update = game.updateActivateDivinityDialog;
      game.activateDivinityOfferingTokenIds = [];
      game.updateActivateDivinityDialog = () => {};
      try {
        game.onActivityDivinityOfferingTokenAddClick({
          target: token,
          preventDefault() {},
          stopPropagation() {},
        });
        return [...game.activateDivinityOfferingTokenIds];
      } finally {
        game.activateDivinityOfferingTokenIds = [];
        game.updateActivateDivinityDialog = update;
      }
    })()`);
    assert.deepEqual(offeringTokenSelection, [2]);

    const mechanisms = new Set();
    let responseIndex = 0;
    let wonderClicks = 0;
    let conspiracyClicks = 0;
    current = await readBrowserState(client);

    while (current.gamedatas.gamestate.name !== 'gameEnd'
        && current.canonicalHistoryLength < 240) {
      assert.equal(current.errorPanel, '');
      assert.equal(current.playerId, current.humanSeat + 1);
      assert.equal(current.snapshot.activePlayerId, current.humanSeat + 1);
      assert.equal(current.currentPlayerActive, true);
      assert.equal(current.busy, 'false');

      const state = current.gamedatas.gamestate;
      const choice = autoPlayer.chooseAction({ gamedatas: current.gamedatas }, 'coverage', history);
      const entry = {
        step: history.length,
        state: current.gamedatas.gamestate.name,
        viewerId: current.playerId,
        ...choice,
      };
      history.push(entry);
      let result;
      if (choice.action === 'actionSelectWonder') {
        result = await performClick(
          client,
          `#wonder_selection_container .wonder[data-wonder-id="${choice.data.wonderId}"]`,
          responseIndex,
          `wonder ${choice.data.wonderId}`,
        );
      } else if (choice.action === 'actionChooseConspiracy') {
        result = await performClick(
          client,
          `#conspire .conspiracy[data-conspiracy-id="${choice.data.conspiracyId}"]`,
          responseIndex,
          `conspiracy ${choice.data.conspiracyId}`,
          true,
        );
      } else {
        result = await performAction(client, choice.action, choice.data, responseIndex);
      }
      if (choice.action === 'actionSelectWonder') wonderClicks += 1;
      if (choice.action === 'actionChooseConspiracy') conspiracyClicks += 1;
      responseIndex += 1;
      assert.equal(result.ok, true, result.error);
      entry.succeeded = true;
      autoPlayer.recordMechanisms(entry, result, mechanisms, history);
      await waitForHumanOrTerminal(client);
      current = await readBrowserState(client);
    }

    assert.equal(current.gamedatas.gamestate.name, 'gameEnd');
    const mutationResponses = await evaluate(
      client,
      'window.__localBrowserSmoke.mutationResponses',
    );
    recordBackgroundMechanisms(mutationResponses, mechanisms);
    const aiMutations = mutationResponses.filter(entry => entry.request.type === 'canonical_action');
    const aiExtraTurn = aiMutations.some(entry => entry.activePlayerId === entry.request.viewerId
      && entry.state === 'playerTurn');
    const aiConsecutiveSelection = aiMutations.some(entry => entry.activePlayerId === entry.request.viewerId
      && entry.state !== 'playerTurn');
    const aiHandoff = aiMutations.some(entry => entry.activePlayerId === current.humanSeat + 1);
    assert.ok(aiMutations.every(entry => entry.busy === 'true'));
    assert.ok(aiMutations.every(entry => /^Greedy is thinking · decision \d+ · \d+ s$/.test(entry.title)));
    if (requireMechanisms) {
      assert.equal(aiExtraTurn, true);
      assert.equal(aiConsecutiveSelection, true);
    }
    assert.equal(aiHandoff, true);
    if (requireMechanisms) assert.deepEqual([...mechanisms].sort(), requiredMechanisms);
    assert.ok(wonderClicks > 0);
    if (requireMechanisms) assert.ok(conspiracyClicks > 0);
    const terminalUi = requireMechanisms ? await probeTerminalUi(client) : null;
    if (requireMechanisms) {
      assert.deepEqual(terminalUi, {
        scientific: true,
        military: true,
        political: true,
        civilian: true,
        draw: true,
      });
    }
    let terminalRecovery = null;
    if (requireMechanisms) {
      const beforeReload = await evaluate(
        client,
        `window.localSevenWondersDuelSession.getSession()`,
      );
      const reloaded = client.once('Page.loadEventFired');
      await client.send('Page.reload', { ignoreCache: true });
      await reloaded;
      await waitForReady(client);
      current = await readBrowserState(client);
      const afterReload = await evaluate(
        client,
        `window.localSevenWondersDuelSession.getSession()`,
      );
      assert.equal(current.gamedatas.gamestate.name, 'gameEnd');
      assert.equal(afterReload.sessionId, beforeReload.sessionId);
      assert.equal(afterReload.revision, beforeReload.revision);
      assert.equal(afterReload.humanSeat, beforeReload.humanSeat);
      assert.equal(afterReload.rootSeed, beforeReload.rootSeed);
      assert.equal(afterReload.nextAiDecisionIndex, beforeReload.nextAiDecisionIndex);
      assert.deepEqual(afterReload.canonicalHistory, beforeReload.canonicalHistory);
      assert.deepEqual(afterReload.snapshot, beforeReload.snapshot);
      terminalRecovery = {
        revision: afterReload.revision,
        humanSeat: afterReload.humanSeat,
        rootSeed: afterReload.rootSeed,
      };
    }
    assert.deepEqual(current.listenerCounts, { resize: 1, scroll: 1 });
    if (current.errorPanel) errors.push(`panel: ${current.errorPanel}`);
    assert.deepEqual(errors, []);

    return {
      state: current.gamedatas.gamestate.name,
      steps: history.length,
      mechanisms: [...mechanisms].sort(),
      humanSeat: current.humanSeat,
      rootSeed,
      revision: current.revision,
      canonicalHistoryLength: current.canonicalHistoryLength,
      aiExtraTurn,
      aiConsecutiveSelection,
      aiHandoff,
      terminalUi,
      terminalRecovery,
      wonderClicks,
      conspiracyClicks,
      listenerCounts: current.listenerCounts,
      errors,
      fadeOut,
      fitToScreen,
      pageBackground,
      durationMs: Date.now() - startedAt,
    };
  } catch (error) {
    const failure = error instanceof Error ? error : new Error(String(error));
    failure.message = `${failure.message}\nBrowser state: ${current?.gamedatas?.gamestate?.name ?? 'unavailable'}\nRecent actions: ${JSON.stringify(history.slice(-20))}`;
    throw failure;
  } finally {
    client?.close();
    await stopChromium(browser);
    await new Promise(resolveClose => server.close(resolveClose));
    await rm(browserProfile, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 });
  }
}

export async function runBrowserBothSeatsSmoke() {
  return [
    await runBrowserSmoke({ humanSeat: 1, rootSeed: 1, requireMechanisms: true }),
    await runBrowserSmoke({ humanSeat: 0, rootSeed: 7, requireMechanisms: false }),
  ];
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  runBrowserBothSeatsSmoke().then(result => console.log(JSON.stringify(result, null, 2))).catch(error => {
    console.error(error);
    process.exitCode = 1;
  });
}
