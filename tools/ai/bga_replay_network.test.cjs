const assert = require('node:assert/strict');
const test = require('node:test');

const {
  installReplayNetworkCompatibility,
  isTransientHistoryError,
  readReplayView,
} = require('./bga_replay_network.cjs');

test('only transient history failures permit continuing without a manifest', () => {
  for (const message of [
    'page.goto: Timeout 120000ms exceeded.\nCall log:',
    'page.goto: net::ERR_CONNECTION_TIMED_OUT at https://boardgamearena.com/player',
    'page.goto: net::ERR_SOCKET_NOT_CONNECTED',
    'player history response timed out',
  ]) {
    assert.equal(isTransientHistoryError(new Error(message)), true);
  }
  for (const message of ['locator.waitFor: Timeout 60000ms exceeded.', 'player history request failed']) {
    assert.equal(isTransientHistoryError(new Error(message)), false);
  }
});

test('legacy archived replay assets load from the current BGA CDN', async () => {
  let registeredPattern = null;
  let registeredHandler = null;
  const page = {
    async route(pattern, handler) {
      registeredPattern = pattern;
      registeredHandler = handler;
    },
  };

  await installReplayNetworkCompatibility(page);
  let continued = null;
  await registeredHandler({
    request: () => ({
      url: () => 'https://cdn-xkey.boardgamearena.net/data/themereleases/251105-0938/js/dojoroot/dojo/dojo.js?v=7',
    }),
    continue: async options => { continued = options; },
  });

  assert.deepEqual({ registeredPattern, continued }, {
    registeredPattern: 'https://cdn-xkey.boardgamearena.net/**',
    continued: {
      url: 'https://x.boardgamearena.net/data/themereleases/251105-0938/js/dojoroot/dojo/dojo.js?v=7',
    },
  });
});

test('replays use the requested player frame for both data and HTML', async t => {
  const { chromium } = require('playwright');
  const browser = await chromium.launch({ channel: 'chrome', headless: true });
  t.after(() => browser.close());
  const page = await browser.newPage();
  const origin = 'https://boardgamearena.com';
  const playerFrame = '/archive/archive/frame.html?version=1&table=42&player=7&comments=';
  const game = `<div id="game_play_area"><div id="swd"></div></div>
    <script>
      window.g_gamelogs = [{ packet_id: 5 }];
      window.gameui = { player_id: 7, gamedatas: { me_id: 7 } };
    </script>`;
  await page.route('**/*', route => {
    const url = new URL(route.request().url());
    if (url.searchParams.get('player') === '8') {
      return route.fulfill({
        status: 500, contentType: 'text/html', body: 'You have reached a limit (replay)',
      });
    }
    const body = url.pathname === '/tablereplay'
      ? `<main>outer shell</main><iframe src="${playerFrame.replace('player=7', 'player=8')}"></iframe>
        <iframe src="${playerFrame.replace('table=42', 'table=99')}"></iframe>
        <script>
          setTimeout(() => {
            const frame = document.createElement('iframe');
            frame.src = '${playerFrame}';
            document.body.append(frame);
          }, 100);
        </script>`
      : url.searchParams.get('table') === '99' ? game.replace('packet_id: 5', 'packet_id: 9') : game;
    return route.fulfill({ contentType: 'text/html', body });
  });
  await page.goto(`${origin}/tablereplay?version=1&table=42&player=7`);
  const view = await readReplayView(page, 42, '7', true, 1500);
  assert.equal(view.playerId, '7');
  assert.equal(view.gamedatas.me_id, 7);
  assert.deepEqual(view.gamelogs, [{ packet_id: 5 }]);
  assert.match(view.viewHtml, /id="swd"/);
  assert.match(view.html, /game_play_area/);
  assert.doesNotMatch(view.html, /outer shell/);

  await page.goto(`${origin}/archive/replay/1/?table=42&player=7`);
  const legacy = await readReplayView(page, 42, '7', false, 1500);
  assert.deepEqual(legacy, { ...view, html: '' });
  await assert.rejects(readReplayView(page, 42, '8', false, 1500), /incomplete/);
});

test('a replay limit in the game frame, shell or legacy page stops capture', async t => {
  const { chromium } = require('playwright');
  const browser = await chromium.launch({ channel: 'chrome', headless: true });
  t.after(() => browser.close());
  const limit = 'You have reached a limit (replay)';
  const frame = '/archive/archive/frame.html?table=42&player=7';
  for (const scenario of ['frame', 'shell', 'legacy', 'server error']) {
    const page = await browser.newPage();
    await page.route('**/*', route => {
      const path = new URL(route.request().url()).pathname;
      if (path === '/archive/archive/frame.html') {
        const body = scenario === 'server error'
          ? '<p>Internal Server Error</p>'
          : `<p>${limit}</p>`;
        return route.fulfill({ status: 500, contentType: 'text/html', body });
      }
      const body = scenario === 'shell' || scenario === 'legacy'
        ? `<script>setTimeout(() => document.body.innerText = '${limit}', 50)</script>`
        : `<iframe src="${frame}"></iframe>`;
      return route.fulfill({ contentType: 'text/html', body });
    });
    const path = scenario === 'legacy' ? '/archive/replay/1/' : '/tablereplay';
    const response = await page.goto(`https://replay.invalid${path}?table=42&player=7`);
    assert.equal(response.status(), 200);
    await assert.rejects(
      readReplayView(page, 42, '7', false, scenario === 'server error' ? 250 : 1500),
      scenario === 'server error'
        ? { name: 'TimeoutError' }
        : { code: 'BGA_REPLAY_LIMIT', message: limit },
      scenario,
    );
    await page.close();
  }
});
