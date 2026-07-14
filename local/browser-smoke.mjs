import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { once as onceEvent } from 'node:events';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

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
    return response;
  };
  window.__localBrowserSmoke = smoke;
})();`;

function delay(milliseconds) {
  return new Promise(resolveDelay => setTimeout(resolveDelay, milliseconds));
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

async function waitForReady(client) {
  await waitFor(
    () => evaluate(client, `typeof window.localSevenWondersDuelReady !== 'undefined'`),
    'local browser bootstrap',
  );
  await evaluate(client, `(async () => { await window.localSevenWondersDuelReady; return true; })()`);
  await waitFor(
    () => evaluate(client, `document.documentElement.dataset.localRuntimeReady === 'true' && !!window.localSevenWondersDuelSession`),
    'local browser readiness',
  );
}

async function readBrowserState(client) {
  return evaluate(client, `(() => {
    const game = window.localSevenWondersDuel;
    const snapshot = window.localSevenWondersDuelSession.getSnapshot();
    const panel = document.getElementById('local-runtime-error');
    return {
      gamedatas: game.gamedatas,
      snapshot,
      playerId: Number(game.player_id),
      currentPlayerActive: document.body.classList.contains('current_player_is_active'),
      actionResponseCount: window.__localBrowserSmoke.actionResponses.length,
      listenerCounts: window.__localBrowserSmoke.listenerCounts(),
      errorPanel: panel && !panel.hidden ? panel.textContent.trim() : '',
    };
  })()`);
}

async function performAction(client, action, data, responseIndex) {
  const request = JSON.stringify({ action, data });
  await evaluate(client, `(({ action, data }) => new Promise((resolve, reject) => {
    const game = window.localSevenWondersDuel;
    game.ajaxcall(
      \`/sevenwondersduel/sevenwondersduel/\${action}.html\`,
      data,
      game,
      resolve,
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

export async function runBrowserSmoke() {
  const startedAt = Date.now();
  const profile = await mkdtemp(join(tmpdir(), 'sevenwondersduel-chromium-'));
  const server = createServer();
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
    const launched = await launchChromium(profile);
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
    await client.send('Page.addScriptToEvaluateOnNewDocument', { source: observerSource });
    const loaded = client.once('Page.loadEventFired');
    await client.send('Page.navigate', { url: `${baseUrl}/local/` });
    await loaded;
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

    const mechanisms = new Set();
    const viewers = new Set();
    let refreshRestored = false;
    let responseIndex = 0;
    let wonderClicks = 0;
    let conspiracyClicks = 0;
    current = await readBrowserState(client);

    while (current.gamedatas.gamestate.name !== 'gameEnd' && history.length < 240) {
      assert.equal(current.errorPanel, '');
      assert.equal(current.playerId, current.snapshot.activePlayerId);
      assert.equal(current.currentPlayerActive, true);
      assert.ok(current.playerId === 1 || current.playerId === 2);
      viewers.add(current.playerId);

      const state = current.gamedatas.gamestate;
      if (!refreshRestored && state.name === 'playerTurn' && Number(state.args?.draftpool?.age) === 2) {
        const savedSnapshot = current.snapshot;
        const reloaded = client.once('Page.loadEventFired');
        await client.send('Page.reload', { ignoreCache: true });
        await reloaded;
        await waitForReady(client);
        current = await readBrowserState(client);
        assert.deepEqual(current.snapshot, savedSnapshot);
        assert.equal(current.snapshot.stateId, savedSnapshot.stateId);
        assert.equal(current.snapshot.activePlayerId, savedSnapshot.activePlayerId);
        refreshRestored = true;
        responseIndex = 0;
      }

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
      current = await readBrowserState(client);
    }

    assert.equal(current.gamedatas.gamestate.name, 'gameEnd');
    assert.deepEqual([...mechanisms].sort(), requiredMechanisms);
    assert.equal(refreshRestored, true);
    assert.deepEqual([...viewers].sort(), [1, 2]);
    assert.equal(wonderClicks, 6);
    assert.ok(conspiracyClicks > 0);
    assert.deepEqual(current.listenerCounts, { resize: 1, scroll: 1 });
    if (current.errorPanel) errors.push(`panel: ${current.errorPanel}`);
    assert.deepEqual(errors, []);

    return {
      state: current.gamedatas.gamestate.name,
      steps: history.length,
      mechanisms: [...mechanisms].sort(),
      refreshRestored,
      viewers: [...viewers].sort(),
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
    await rm(profile, { recursive: true, force: true });
  }
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  runBrowserSmoke().then(result => console.log(JSON.stringify(result, null, 2))).catch(error => {
    console.error(error);
    process.exitCode = 1;
  });
}
