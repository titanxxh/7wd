const crypto = require('node:crypto');
const fs = require('node:fs');
const path = require('node:path');
const { chromium } = require('playwright');

const playerId = '94242289';
const playerUrl = `https://boardgamearena.com/player?id=${playerId}&section=lastresults`;
const requestedTableId = process.argv[2] ?? null;
if (requestedTableId !== null && !/^\d+$/.test(requestedTableId)) {
  throw new Error('Usage: npm run capture:bga -- [table-id]');
}
const statePath = '.scratch/bga-storage-state.json';
const historyPath = `.scratch/bga-sevenwondersduel-history-${playerId}.json`;
const manifestPath = requestedTableId === null
  ? `training-games/bga/manifest-${playerId}.json`
  : `training-games/bga/manifest-table-${requestedTableId}.json`;
const replayHealthUrl = 'https://boardgamearena.com/archive/replay/260709-1025/?table=881695541&player=94242289&comments=';
const now = new Date();
const cutoff = new Date(Date.UTC(now.getUTCFullYear() - 2, now.getUTCMonth(), now.getUTCDate()));
const sleep = milliseconds => new Promise(resolve => setTimeout(resolve, milliseconds));

function readEnv() {
  return Object.fromEntries(
    fs.readFileSync('.env', 'utf8')
      .split(/\r?\n/)
      .filter(line => /^[A-Za-z_][A-Za-z0-9_]*=/.test(line))
      .map(line => {
        const index = line.indexOf('=');
        let value = line.slice(index + 1).trim();
        if ((value.startsWith('"') && value.endsWith('"'))
            || (value.startsWith("'") && value.endsWith("'"))) {
          value = value.slice(1, -1);
        }
        return [line.slice(0, index), value];
      }),
  );
}

function writePrivate(file, value) {
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, `${JSON.stringify(value, null, 2)}\n`, { mode: 0o600 });
  fs.chmodSync(file, 0o600);
}

function sha256(value) {
  return crypto.createHash('sha256').update(value).digest('hex');
}

async function retry(label, action, attempts = 2) {
  let lastError;
  for (let attempt = 1; attempt <= attempts; attempt += 1) {
    try {
      return await action();
    } catch (error) {
      lastError = error;
      if (attempt < attempts) {
        console.log(`[retry] ${label}: ${error.message}`);
        await sleep(1500);
      }
    }
  }
  throw lastError;
}

async function waitFor(check, label, timeout = 60000) {
  const deadline = Date.now() + timeout;
  while (Date.now() < deadline) {
    const value = await check();
    if (value) return value;
    await sleep(100);
  }
  throw new Error(`${label} timed out`);
}

async function openSession(browser) {
  const context = await browser.newContext({
    locale: 'en-US',
    ...(fs.existsSync(statePath) ? { storageState: statePath } : {}),
  });
  const page = await context.newPage();
  let historyResponse;
  page.on('response', response => {
    if (!historyResponse
        && response.status() === 200
        && response.url().includes('/message/board?type=playerresult')) {
      historyResponse = response;
    }
  });
  await page.goto(playerUrl, { waitUntil: 'domcontentloaded', timeout: 60000 });
  if (page.url().includes('/account')) {
    const env = readEnv();
    if (!env.BGA_ACCOUNT || !env.BGA_PASSWORD) throw new Error('BGA credentials are missing');
    const form = page.locator('form').filter({
      has: page.getByRole('link', { name: 'Next', exact: true }),
    });
    await form.locator('input[name="email"]').waitFor({ state: 'visible', timeout: 60000 });
    await form.locator('input[name="email"]').fill(env.BGA_ACCOUNT);
    await form.getByRole('link', { name: 'Next', exact: true }).click();
    const password = page.locator('input[type="password"]:visible');
    await password.waitFor({ state: 'visible', timeout: 15000 });
    await password.fill(env.BGA_PASSWORD);
    await page.getByRole('link', { name: 'Login', exact: true }).click();
    const continueLink = page.getByRole('link', { name: "Let's play!", exact: true });
    await continueLink.waitFor({ state: 'visible', timeout: 15000 });
    await continueLink.click();
    await page.waitForURL(url => !url.pathname.includes('/account'), { timeout: 30000 });
    if (!page.url().includes('/player')) {
      await page.goto(playerUrl, { waitUntil: 'domcontentloaded', timeout: 60000 });
    }
  }
  const response = await waitFor(() => historyResponse, 'player history response');
  const body = await response.json();
  if (String(body.status) !== '1') {
    throw new Error(body.error || body.data?.error || 'player history request failed');
  }
  const requestHeaders = response.request().headers();
  const token = requestHeaders['x-request-token'];
  if (!token) throw new Error('BGA request token is missing');
  await context.storageState({ path: statePath });
  fs.chmodSync(statePath, 0o600);
  return { context, page, token };
}

async function apiJson(context, token, url) {
  const response = await context.request.get(url, {
    headers: {
      'x-request-token': token,
      'x-requested-with': 'XMLHttpRequest',
      referer: playerUrl,
    },
    timeout: 60000,
  });
  const body = await response.json();
  if (response.status() !== 200 || String(body.status) !== '1') {
    throw new Error(body.error || body.data?.error || `BGA request failed: ${response.status()}`);
  }
  return body.data;
}

async function scanHistory(context, token) {
  const games = new Map();
  let pages = 0;
  let items = 0;
  let cursor = null;
  while (true) {
    const params = new URLSearchParams({
      type: 'playerresult',
      id: playerId,
      social: 'false',
      per_page: '100',
      'dojo.preventCache': String(Date.now()),
    });
    if (cursor) {
      params.set('page', '0');
      params.set('from_time', cursor.timestamp);
      params.set('from_id', cursor.refid);
    }
    const data = await retry('history page', () => apiJson(
      context,
      token,
      `https://boardgamearena.com/message/board?${params}`,
    ));
    const news = data.news ?? [];
    pages += 1;
    items += news.length;
    for (const item of news) {
      const timestamp = Number(item.timestamp);
      if (timestamp * 1000 < cutoff.getTime() || String(item.subject_id) !== '1266') continue;
      const match = item.html.match(/\/table\?table=(\d+)/);
      if (!match || games.has(match[1])) continue;
      games.set(match[1], {
        table_id: Number(match[1]),
        history_id: String(item.id),
        history_refid: String(item.refid),
        history_timestamp: timestamp,
        history_finished_at: new Date(timestamp * 1000).toISOString(),
      });
    }
    const last = news.at(-1);
    console.log(`[history] page=${pages} items=${items} duel_games=${games.size} oldest=${last ? new Date(Number(last.timestamp) * 1000).toISOString() : 'none'}`);
    if (!last || news.length === 0 || Number(last.timestamp) * 1000 < cutoff.getTime()) break;
    const nextCursor = { timestamp: String(last.timestamp), refid: String(last.refid) };
    if (cursor && nextCursor.timestamp === cursor.timestamp && nextCursor.refid === cursor.refid) {
      throw new Error('History cursor did not advance');
    }
    cursor = nextCursor;
  }
  const result = {
    player_id: playerId,
    scanned_at: new Date().toISOString(),
    cutoff_at: cutoff.toISOString(),
    pages,
    items,
    games: [...games.values()].sort((left, right) =>
      right.history_timestamp - left.history_timestamp),
  };
  writePrivate(historyPath, result);
  return result;
}

async function tableInfo(context, token, tableId) {
  return retry(`table ${tableId} info`, () => apiJson(
    context,
    token,
    `https://boardgamearena.com/table/table/tableinfos.html?id=${tableId}&dojo.preventCache=${Date.now()}`,
  ));
}

async function captureView(context, replayUrl, tableId, sourcePlayerId, saveHtml) {
  return retry(`table ${tableId} player ${sourcePlayerId} replay`, async () => {
    const page = await context.newPage();
    try {
      const response = await page.goto(
        replayUrl,
        { waitUntil: 'domcontentloaded', timeout: 60000 },
      );
      if (!response?.ok()) throw new Error(`Replay returned HTTP ${response?.status() ?? 'unknown'}`);
      await page.waitForFunction(
        () => Array.isArray(window.g_gamelogs) && window.gameui?.gamedatas,
        null,
        { timeout: 60000 },
      );
      const captured = await page.evaluate(() => ({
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
      const raw = {
        playerId: captured.playerId,
        gamedatas: captured.gamedatas,
        gamelogs: captured.gamelogs,
      };
      const rawFile = `.scratch/bga-replay-${tableId}-player-${sourcePlayerId}.json`;
      writePrivate(rawFile, raw);
      const rawText = fs.readFileSync(rawFile, 'utf8');
      let html = '';
      if (saveHtml) {
        html = await page.content();
        const htmlFile = `.scratch/bga-replay-${tableId}-player-${sourcePlayerId}.html`;
        fs.writeFileSync(htmlFile, html, { mode: 0o600 });
        fs.chmodSync(htmlFile, 0o600);
      }
      return { raw, rawFile, rawText, html, viewHtml: captured.viewHtml };
    } finally {
      await page.close();
    }
  });
}

async function replayServiceAvailable(context) {
  try {
    const response = await context.request.get(replayHealthUrl, { timeout: 60000 });
    return response.ok() && (await response.text()).includes('globalThis.g_gamelogs');
  } catch {
    return false;
  }
}

function mergedLogs(left, right) {
  const packets = new Map();
  for (const packet of [...left, ...right]) {
    const key = `${packet.packet_id}:${packet.channel}`;
    const current = packets.get(key);
    if (!current || JSON.stringify(packet).length > JSON.stringify(current).length) {
      packets.set(key, packet);
    }
  }
  return [...packets.values()].sort((leftPacket, rightPacket) =>
    Number(leftPacket.packet_id) - Number(rightPacket.packet_id));
}

function convertCapture(tableId, info, selected, opponent, opponentId) {
  const ids = new Map([[playerId, 1], [opponentId, 2]]);
  function localize(value) {
    if (Array.isArray(value)) return value.map(localize);
    if (value && typeof value === 'object') {
      return Object.fromEntries(Object.entries(value).map(([key, item]) => [
        String(ids.get(key) ?? key),
        localize(item),
      ]));
    }
    if (typeof value === 'number' && ids.has(String(value))) return ids.get(String(value));
    if (typeof value === 'string') {
      if (ids.has(value)) return String(ids.get(value));
      let mapped = value;
      for (const [sourceId, localId] of ids) {
        mapped = mapped.replaceAll(sourceId, String(localId));
      }
      return mapped;
    }
    return value;
  }
  const logs = mergedLogs(selected.raw.gamelogs, opponent.raw.gamelogs);
  const packets = logs.map(packet => {
    const playerMatch = packet.channel.match(/^\/player\/p(\d+)$/);
    const tableMatch = packet.channel === `/table/t${tableId}`;
    if (!playerMatch && !tableMatch) throw new Error(`Unexpected channel ${packet.channel}`);
    const localPlayerId = playerMatch ? ids.get(playerMatch[1]) : null;
    if (playerMatch && localPlayerId === undefined) {
      throw new Error(`Unexpected player channel ${packet.channel}`);
    }
    return {
      packet_id: Number(packet.packet_id),
      move_id: Number(packet.move_id),
      time: Number(packet.time),
      scope: tableMatch ? 'table' : 'player',
      ...(localPlayerId === null ? {} : { player_id: localPlayerId }),
      notifications: packet.data.map(notification => ({
        uid: notification.uid,
        type: notification.type,
        message: notification.log ?? '',
        args: localize(notification.args ?? {}),
        ...(notification.synchro === undefined ? {} : { synchro: notification.synchro }),
      })),
    };
  });
  const notifications = logs.flatMap(packet => packet.data);
  const terminalState = notifications.findLast(notification =>
    notification.type === 'gameStateChange'
    && notification.args?.args?.playersSituation?.endGameCondition !== undefined);
  const managerState = notifications.findLast(notification =>
    notification.type === 'gameStateChange'
    && Number(notification.args?.id) === 99
    && Array.isArray(notification.args?.args?.result));
  if (!terminalState && !managerState) throw new Error('Terminal game state is missing');
  let victory;
  let winnerSourceId;
  let scoreFor;
  if (terminalState) {
    const situation = terminalState.args.args.playersSituation;
    const condition = Number(situation.endGameCondition);
    victory = {
      1: 'scientific',
      2: 'military',
      3: 'civilian',
      4: 'civilian',
      5: 'draw',
      6: 'political',
    }[condition];
    if (!victory) throw new Error(`Unknown end game condition ${condition}`);
    winnerSourceId = situation.winner === undefined ? null : String(situation.winner);
    scoreFor = sourceId => {
      const current = situation[sourceId]?.score;
      return current === undefined ? null : Number(current);
    };
  } else {
    const table = managerState.args.args.table ?? {};
    const result = managerState.args.args.result;
    victory = table.concede
      ? 'concession'
      : table.abandon_forced_by_tournament ? 'abandoned' : 'administrative';
    const winners = result.filter(player => Number(player.rank) === 1 && !player.tie);
    winnerSourceId = winners.length === 1 ? String(winners[0].player) : null;
    scoreFor = sourceId => {
      const current = result.find(player => String(player.player) === sourceId)?.score;
      return current === undefined ? null : Number(current);
    };
  }
  const sourcePlayers = selected.raw.gamedatas.players;
  const selectedLogsText = JSON.stringify(selected.raw.gamelogs);
  const opponentLogsText = JSON.stringify(opponent.raw.gamelogs);
  const capture = {
    kind: 'seven-wonders-duel-bga-replay',
    schema_version: 1,
    source: {
      platform: 'boardgamearena',
      table_id: tableId,
      table_url: `https://boardgamearena.com/table?table=${tableId}`,
      captured_at: new Date().toISOString(),
    },
    ruleset: {
      base_game: true,
      pantheon: Number(selected.raw.gamedatas.pantheon) === 1,
      agora: Number(selected.raw.gamedatas.agora) === 1,
    },
    players: [
      {
        local_id: 1,
        source_id: playerId,
        name: sourcePlayers[playerId].name,
        color: sourcePlayers[playerId].color,
      },
      {
        local_id: 2,
        source_id: opponentId,
        name: sourcePlayers[opponentId].name,
        color: sourcePlayers[opponentId].color,
      },
    ],
    result: {
      victory,
      winner_id: winnerSourceId === null ? null : ids.get(winnerSourceId),
      scores: {
        1: scoreFor(playerId),
        2: scoreFor(opponentId),
      },
    },
    training: {
      representation: 'bga-player-visible-demonstration-v1',
      perspectives: [1, 2],
      observations: 'per-player gameStateChange notifications',
      actions: 'ordered BGA action notifications',
      hidden_information: 'information revealed to either player is retained in its private channel',
      chance_tape: null,
    },
    replay: {
      viewer_id: 1,
      initial_move_id: Math.min(...packets.map(packet => packet.move_id)),
      view_html: localize(selected.viewHtml),
      initial_states: {
        1: localize(selected.raw.gamedatas),
        2: localize(opponent.raw.gamedatas),
      },
      packets,
    },
    integrity: {
      selected_source_sha256: sha256(selected.rawText),
      opponent_source_sha256: sha256(opponent.rawText),
      replay_html_sha256: sha256(selected.html),
      gamelogs_sha256: sha256(JSON.stringify(logs)),
      player_logs_identical: sha256(selectedLogsText) === sha256(opponentLogsText),
    },
  };
  if (!capture.ruleset.pantheon || !capture.ruleset.agora
      || capture.players.some(player => !player.name)
      || !Number.isInteger(capture.replay.initial_move_id)
      || capture.replay.packets.length === 0) {
    throw new Error('Converted replay failed validation');
  }
  const output = `training-games/bga/${tableId}.json`;
  writePrivate(output, capture);
  return { output, capture };
}

function existingCapture(tableId) {
  const output = `training-games/bga/${tableId}.json`;
  if (!fs.existsSync(output)) return null;
  const capture = JSON.parse(fs.readFileSync(output, 'utf8'));
  if (capture.kind !== 'seven-wonders-duel-bga-replay'
      || capture.source?.table_id !== tableId
      || !capture.ruleset?.pantheon
      || !capture.ruleset?.agora
      || !capture.players?.some(player => player.source_id === playerId)) {
    return null;
  }
  fs.chmodSync(output, 0o600);
  return capture;
}

async function main() {
  const browser = await chromium.launch({ channel: 'chrome', headless: true });
  let context;
  try {
    const session = await openSession(browser);
    context = session.context;
    const history = await scanHistory(context, session.token);
    const games = requestedTableId === null
      ? history.games
      : history.games.filter(game => String(game.table_id) === requestedTableId);
    if (requestedTableId !== null && games.length === 0) {
      throw new Error(`Table ${requestedTableId} is not in this player's two-year history`);
    }
    const manifest = {
      kind: 'seven-wonders-duel-bga-capture-manifest',
      schema_version: 1,
      player_id: playerId,
      window: {
        from: cutoff.toISOString(),
        to: now.toISOString(),
      },
      history: {
        pages: history.pages,
        items: history.items,
        duel_games: history.games.length,
      },
      stopped_at: null,
      games: [],
      updated_at: new Date().toISOString(),
    };
    writePrivate(manifestPath, manifest);
    for (const historyGame of games) {
      const tableId = historyGame.table_id;
      let info;
      try {
        info = await tableInfo(context, session.token, tableId);
      } catch (error) {
        manifest.games.push({
          ...historyGame,
          status: 'skipped_table_info',
          error: error.message,
        });
        writePrivate(manifestPath, { ...manifest, updated_at: new Date().toISOString() });
        console.log(`[skip] table=${tableId} table info unavailable: ${error.message}`);
        continue;
      }
      const pantheon = String(info.options?.['105']?.value) === '1';
      const agora = String(info.options?.['110']?.value) === '1';
      const game = {
        ...historyGame,
        finished_at: info.result?.time_end ?? null,
        pantheon,
        agora,
      };
      if (info.game_name !== 'sevenwondersduel' || !pantheon || !agora) {
        manifest.games.push({ ...game, status: 'skipped_ruleset' });
        writePrivate(manifestPath, { ...manifest, updated_at: new Date().toISOString() });
        console.log(`[skip] table=${tableId} pantheon=${pantheon} agora=${agora}`);
        continue;
      }
      const existing = existingCapture(tableId);
      if (existing) {
        manifest.games.push({
          ...game,
          status: 'existing',
          output: `training-games/bga/${tableId}.json`,
          packets: existing.replay.packets.length,
          moves: new Set(existing.replay.packets.map(packet => packet.move_id)).size,
        });
        writePrivate(manifestPath, { ...manifest, updated_at: new Date().toISOString() });
        console.log(`[existing] table=${tableId}`);
        continue;
      }
      const resultPlayers = info.result?.player ?? [];
      const opponentInfo = resultPlayers.find(player => String(player.player_id) !== playerId);
      if (String(info.log_archived) !== '1' || !info.siteversion || !opponentInfo) {
        manifest.games.push({ ...game, status: 'skipped_replay_unavailable' });
        writePrivate(manifestPath, { ...manifest, updated_at: new Date().toISOString() });
        console.log(`[skip] table=${tableId} replay unavailable`);
        continue;
      }
      const opponentId = String(opponentInfo.player_id);
      const replayBase = `https://boardgamearena.com/archive/replay/${info.siteversion}/`;
      const selectedUrl = `${replayBase}?table=${tableId}&player=${playerId}&comments=`;
      const opponentUrl = `${replayBase}?table=${tableId}&player=${opponentId}&comments=`;
      try {
        let results;
        while (true) {
          results = await Promise.allSettled([
            captureView(context, selectedUrl, tableId, playerId, true),
            captureView(context, opponentUrl, tableId, opponentId, false),
          ]);
          const failed = results.find(result => result.status === 'rejected');
          if (!failed) break;
          if (!failed.reason.message.includes('HTTP 500')
              || await replayServiceAvailable(context)) {
            throw failed.reason;
          }
          console.log('[pause] BGA replay service unavailable; retrying in 5 minutes');
          do {
            await sleep(300000);
          } while (!await replayServiceAvailable(context));
          console.log('[resume] BGA replay service is available');
        }
        const converted = convertCapture(
          tableId,
          info,
          results[0].value,
          results[1].value,
          opponentId,
        );
        manifest.games.push({
          ...game,
          status: 'captured',
          opponent_id: opponentId,
          output: converted.output,
          packets: converted.capture.replay.packets.length,
          moves: new Set(converted.capture.replay.packets.map(packet => packet.move_id)).size,
          player_logs_identical: converted.capture.integrity.player_logs_identical,
        });
        writePrivate(manifestPath, { ...manifest, updated_at: new Date().toISOString() });
        console.log(`[captured] table=${tableId} packets=${converted.capture.replay.packets.length}`);
      } catch (error) {
        manifest.games.push({
          ...game,
          status: 'skipped_replay_failed',
          error: error.message,
        });
        writePrivate(manifestPath, { ...manifest, updated_at: new Date().toISOString() });
        console.log(`[skip] table=${tableId} replay capture failed: ${error.message}`);
      }
      await sleep(500);
    }
    manifest.updated_at = new Date().toISOString();
    writePrivate(manifestPath, manifest);
    const counts = Object.fromEntries(
      [...new Set(manifest.games.map(game => game.status))]
        .map(status => [status, manifest.games.filter(game => game.status === status).length]),
    );
    console.log(JSON.stringify({
      history_games: games.length,
      processed: manifest.games.length,
      counts,
      stopped_at: manifest.stopped_at,
      manifest: manifestPath,
    }, null, 2));
  } finally {
    await context?.close();
    await browser.close();
  }
}

main().catch(error => {
  console.error(error.stack || error.message);
  process.exitCode = 1;
});
