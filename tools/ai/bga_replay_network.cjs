const legacyReplayCdn = 'https://cdn-xkey.boardgamearena.net';
const currentReplayCdn = 'https://x.boardgamearena.net';
const HISTORY_UNAVAILABLE_EXIT = 75;
const REPLAY_LIMIT_MESSAGE = 'You have reached a limit (replay)';

function isTransientHistoryError(error) {
  return error.message === 'player history response timed out'
    || /^page\.goto: (?:Timeout \d+ms exceeded\.|net::ERR_(?:CONNECTION_|SOCKET_|TIMED_OUT|NETWORK_CHANGED|NAME_NOT_RESOLVED))/.test(error.message);
}

async function installReplayNetworkCompatibility(page) {
  await page.route(`${legacyReplayCdn}/**`, route => route.continue({
    url: route.request().url().replace(
      `${legacyReplayCdn}/`,
      `${currentReplayCdn}/`,
    ),
  }));
}

async function replayFrame(page, tableId, sourcePlayerId, timeout) {
  const url = new URL(page.url());
  if (!/^\/tablereplay\/?$/.test(url.pathname)) return waitForReplay(page.mainFrame(), timeout);

  // New archive links redirect to a shell. Only its game frame owns the replay.
  const matches = frame => {
    if (!URL.canParse(frame.url())) return false;
    const child = new URL(frame.url());
    return child.origin === url.origin
      && child.pathname === '/archive/archive/frame.html'
      && child.searchParams.get('table') === String(tableId)
      && child.searchParams.get('player') === sourcePlayerId;
  };
  const game = page.frames().find(matches)
    ?? page.waitForEvent('framenavigated', { predicate: matches, timeout });

  // A limited shell may never create a game frame. Let the game wait own the
  // timeout so ordinary failures keep their diagnostics. captureView closes
  // the page after each attempt, ending the outstanding wait.
  return Promise.race([
    Promise.resolve(game).then(frame => waitForReplay(frame, timeout)),
    page.getByText(REPLAY_LIMIT_MESSAGE).first().waitFor({ state: 'visible', timeout: 0 })
      .then(() => null),
  ]);
}

async function waitForReplay(frame, timeout) {
  const status = await frame.waitForFunction(
    limit => {
      if (document.body?.innerText.includes(limit)) return 'limit';
      return Array.isArray(window.g_gamelogs) && window.g_gamelogs.length > 0
        && !!window.gameui?.gamedatas && !!document.querySelector('#game_play_area #swd');
    },
    REPLAY_LIMIT_MESSAGE,
    { timeout, polling: 100 },
  );
  return await status.jsonValue() === 'limit' ? null : frame;
}

async function readReplayView(page, tableId, sourcePlayerId, saveHtml, timeout = 60000) {
  const frame = await replayFrame(page, tableId, sourcePlayerId, timeout);
  if (!frame) {
    throw Object.assign(new Error(REPLAY_LIMIT_MESSAGE), { code: 'BGA_REPLAY_LIMIT' });
  }
  const captured = await frame.evaluate(() => ({
    playerId: String(gameui.player_id),
    gamedatas: gameui.gamedatas,
    gamelogs: g_gamelogs,
    viewHtml: document.getElementById('game_play_area')?.innerHTML ?? '',
  }));
  if (captured.playerId !== sourcePlayerId
      || !captured.viewHtml.includes('id="swd"')
      || captured.gamelogs.length === 0) {
    throw new Error('Replay globals are incomplete');
  }
  return { ...captured, html: saveHtml ? await frame.content() : '' };
}

module.exports = {
  HISTORY_UNAVAILABLE_EXIT,
  REPLAY_LIMIT_MESSAGE,
  installReplayNetworkCompatibility,
  isTransientHistoryError,
  readReplayView,
};
