const crypto = require('node:crypto');
const fs = require('node:fs');
const path = require('node:path');
const { chromium } = require('playwright');

const historyPlayerId = '94242289';
const playerUrl = `https://boardgamearena.com/player?id=${historyPlayerId}&section=lastresults`;
const captureRoot = process.env.BGA_CAPTURE_OUTPUT_ROOT
  ? path.resolve(process.env.BGA_CAPTURE_OUTPUT_ROOT)
  : 'training-games/bga';
const provenanceRoot = process.env.BGA_CAPTURE_PROVENANCE_ROOT
  ? path.resolve(process.env.BGA_CAPTURE_PROVENANCE_ROOT)
  : '.scratch';
const authRoot = process.env.BGA_CAPTURE_AUTH_ROOT
  ? path.resolve(process.env.BGA_CAPTURE_AUTH_ROOT)
  : '.scratch';
const forceRecapture = process.env.BGA_FORCE_RECAPTURE === '1';
const captureBothHtml = process.env.BGA_CAPTURE_BOTH_HTML === '1';
const redactLogs = process.env.BGA_REDACT_LOGS === '1';
const args = process.argv.slice(2);
const requestedTableId = args.length === 1 && /^\d+$/.test(args[0]) ? args[0] : null;
const requestedTablesPath = args.length === 2 && args[0] === '--tables-file' ? args[1] : null;
if (args.length !== 0 && requestedTableId === null && requestedTablesPath === null) {
  throw new Error('Usage: npm run capture:bga -- [table-id | --tables-file path]');
}
const requestedTableIds = requestedTablesPath === null
  ? (requestedTableId === null ? null : [requestedTableId])
  : [...new Set(fs.readFileSync(requestedTablesPath, 'utf8').split(/\r?\n/).filter(Boolean))];
if (requestedTableIds?.length === 0 || requestedTableIds?.some(tableId => !/^\d+$/.test(tableId))) {
  throw new Error('Tables file must contain one numeric table ID per line');
}
const accountSlot = process.env.BGA_ACCOUNT_SLOT ?? '1';
if (!/^[123]$/.test(accountSlot)) throw new Error('BGA_ACCOUNT_SLOT must be 1, 2, or 3');
const stopOnUnknownError = process.env.BGA_STOP_ON_UNKNOWN_ERROR === '1';
const accountSuffix = accountSlot === '1' ? '' : accountSlot;
const statePath = accountSlot === '1'
  ? path.join(authRoot, 'bga-storage-state.json')
  : path.join(authRoot, `bga-storage-state-account${accountSlot}.json`);
const historyPath = path.join(
  provenanceRoot,
  `bga-sevenwondersduel-history-${historyPlayerId}.json`,
);
const manifestPath = requestedTablesPath !== null
  ? path.join(captureRoot, `manifest-${path.basename(requestedTablesPath, path.extname(requestedTablesPath)).replaceAll(/[^A-Za-z0-9_-]/g, '-')}.json`)
  : requestedTableId === null
    ? path.join(captureRoot, `manifest-${historyPlayerId}.json`)
    : path.join(captureRoot, `manifest-table-${requestedTableId}.json`);
const now = new Date();
const cutoff = new Date(Date.UTC(now.getUTCFullYear() - 2, now.getUTCMonth(), now.getUTCDate()));
const sleep = milliseconds => new Promise(resolve => setTimeout(resolve, milliseconds));
const displayId = value => redactLogs ? '<redacted>' : value;
let requestedStopSignal = null;
let activeBrowser = null;
let activeContext = null;

for (const signal of ['SIGINT', 'SIGTERM']) {
  process.on(signal, () => {
    if (requestedStopSignal !== null) return;
    requestedStopSignal = signal;
    console.log(`[stop-requested] signal=${signal}`);
    Promise.resolve()
      .then(() => activeContext?.close())
      .then(() => activeBrowser?.close())
      .catch(() => {});
  });
}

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
      if (requestedStopSignal !== null) throw error;
      if (error.code === 'BGA_REPLAY_LIMIT') throw error;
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
  await retry('open player history page', () =>
    page.goto(playerUrl, { waitUntil: 'domcontentloaded', timeout: 120000 }), 3);
  if (page.url().includes('/account')) {
    const env = readEnv();
    const account = env[`BGA_ACCOUNT${accountSuffix}`];
    const passwordValue = env[`BGA_PASSWORD${accountSuffix}`];
    if (!account || !passwordValue) throw new Error(`BGA account ${accountSlot} credentials are missing`);
    const form = page.locator('form').filter({
      has: page.getByRole('link', { name: 'Next', exact: true }),
    });
    await form.locator('input[name="email"]').waitFor({ state: 'visible', timeout: 60000 });
    await form.locator('input[name="email"]').fill(account);
    await form.getByRole('link', { name: 'Next', exact: true }).click();
    const passwordInput = page.locator('input[type="password"]:visible');
    await passwordInput.waitFor({ state: 'visible', timeout: 15000 });
    await passwordInput.fill(passwordValue);
    await page.getByRole('link', { name: 'Login', exact: true }).click();
    const continueLink = page.getByRole('link', { name: "Let's play!", exact: true });
    await continueLink.waitFor({ state: 'visible', timeout: 15000 });
    await continueLink.click();
    await page.waitForURL(url => !url.pathname.includes('/account'), { timeout: 90000 });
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
      id: historyPlayerId,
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
    player_id: historyPlayerId,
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
  ), 5);
}

async function captureView(context, replayUrl, tableId, sourcePlayerId, saveHtml) {
  return retry(
    `table ${displayId(tableId)} player ${displayId(sourcePlayerId)} replay`,
    async () => {
    const page = await context.newPage();
    try {
      const response = await page.goto(
        replayUrl,
        { waitUntil: 'domcontentloaded', timeout: 60000 },
      );
      if (!response?.ok()) {
        const limitMessage = 'You have reached a limit (replay)';
        const body = await response?.text() ?? '';
        const error = new Error(body.includes(limitMessage)
          ? `${limitMessage} (HTTP ${response.status()})`
          : `Replay returned HTTP ${response?.status() ?? 'unknown'}`);
        if (body.includes(limitMessage)) error.code = 'BGA_REPLAY_LIMIT';
        throw error;
      }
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
      const rawFile = path.join(
        provenanceRoot,
        `bga-replay-${tableId}-player-${sourcePlayerId}.json`,
      );
      writePrivate(rawFile, raw);
      const rawText = fs.readFileSync(rawFile, 'utf8');
      let html = '';
      if (saveHtml) {
        html = await page.content();
        const htmlFile = path.join(
          provenanceRoot,
          `bga-replay-${tableId}-player-${sourcePlayerId}.html`,
        );
        fs.writeFileSync(htmlFile, html, { mode: 0o600 });
        fs.chmodSync(htmlFile, 0o600);
      }
      return { raw, rawFile, rawText, html, viewHtml: captured.viewHtml };
    } finally {
      await page.close();
    }
    },
  );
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

function convertCapture(tableId, info, selected, opponent, selectedPlayerId, opponentId) {
  const ids = new Map([[selectedPlayerId, 1], [opponentId, 2]]);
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
        source_id: selectedPlayerId,
        name: sourcePlayers[selectedPlayerId].name,
        color: sourcePlayers[selectedPlayerId].color,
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
        1: scoreFor(selectedPlayerId),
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
  const output = path.join(captureRoot, `${tableId}.json`);
  writePrivate(output, capture);
  return { output, capture };
}

function existingCapture(tableId) {
  if (forceRecapture) return null;
  const output = path.join(captureRoot, `${tableId}.json`);
  if (!fs.existsSync(output)) return null;
  const capture = JSON.parse(fs.readFileSync(output, 'utf8'));
  if (capture.kind !== 'seven-wonders-duel-bga-replay'
      || capture.source?.table_id !== tableId
      || !capture.ruleset?.pantheon
      || !capture.ruleset?.agora
      || capture.players?.length !== 2) {
    return null;
  }
  fs.chmodSync(output, 0o600);
  return capture;
}

async function main() {
  const browser = await chromium.launch({ channel: 'chrome', headless: true });
  activeBrowser = browser;
  let context;
  try {
    const session = await openSession(browser);
    context = session.context;
    activeContext = context;
    const history = requestedTableIds === null
      ? await scanHistory(context, session.token)
      : null;
    const games = requestedTableIds === null
      ? history.games
      : requestedTableIds.map(tableId => ({ table_id: Number(tableId) }));
    const manifest = {
      kind: 'seven-wonders-duel-bga-capture-manifest',
      schema_version: 1,
      account_slot: Number(accountSlot),
      player_id: requestedTableIds === null ? historyPlayerId : null,
      input: requestedTablesPath ?? requestedTableId,
      window: {
        from: cutoff.toISOString(),
        to: now.toISOString(),
      },
      history: {
        pages: history?.pages ?? null,
        items: history?.items ?? null,
        duel_games: history?.games.length ?? null,
      },
      stopped_at: null,
      games: [],
      updated_at: new Date().toISOString(),
    };
    writePrivate(manifestPath, manifest);
    for (const historyGame of games) {
      const tableId = historyGame.table_id;
      if (requestedStopSignal !== null) {
        manifest.games.push({
          ...historyGame,
          status: 'stopped_signal',
          signal: requestedStopSignal,
        });
        manifest.stopped_at = new Date().toISOString();
        writePrivate(manifestPath, { ...manifest, updated_at: new Date().toISOString() });
        console.log(`[stop] table=${displayId(tableId)} signal=${requestedStopSignal}`);
        break;
      }
      const existing = existingCapture(tableId);
      if (existing) {
        manifest.games.push({
          ...historyGame,
          status: 'existing',
          output: path.join(captureRoot, `${tableId}.json`),
          packets: existing.replay.packets.length,
          moves: new Set(existing.replay.packets.map(packet => packet.move_id)).size,
        });
        writePrivate(manifestPath, { ...manifest, updated_at: new Date().toISOString() });
        console.log(`[existing] table=${displayId(tableId)}`);
        continue;
      }
      let info;
      try {
        info = await tableInfo(context, session.token, tableId);
      } catch (error) {
        manifest.games.push({
          ...historyGame,
          status: stopOnUnknownError ? 'stopped_unknown_error' : 'skipped_table_info',
          error: error.message,
        });
        if (stopOnUnknownError) manifest.stopped_at = new Date().toISOString();
        writePrivate(manifestPath, { ...manifest, updated_at: new Date().toISOString() });
        if (stopOnUnknownError) {
          console.log(`[stop] table=${displayId(tableId)} table info unavailable: ${error.message}`);
          break;
        }
        console.log(`[skip] table=${displayId(tableId)} table info unavailable: ${error.message}`);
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
        console.log(`[skip] table=${displayId(tableId)} pantheon=${pantheon} agora=${agora}`);
        continue;
      }
      const resultPlayers = info.result?.player ?? [];
      const selectedInfo = resultPlayers.find(player =>
        String(player.player_id) === historyPlayerId) ?? resultPlayers[0];
      const selectedPlayerId = String(selectedInfo?.player_id ?? '');
      const opponentInfo = resultPlayers.find(player =>
        String(player.player_id) !== selectedPlayerId);
      if (String(info.log_archived) !== '1' || !info.siteversion
          || !selectedPlayerId || !opponentInfo) {
        manifest.games.push({ ...game, status: 'skipped_replay_unavailable' });
        writePrivate(manifestPath, { ...manifest, updated_at: new Date().toISOString() });
        console.log(`[skip] table=${displayId(tableId)} replay unavailable`);
        continue;
      }
      const opponentId = String(opponentInfo.player_id);
      const replayBase = `https://boardgamearena.com/archive/replay/${info.siteversion}/`;
      const selectedUrl = `${replayBase}?table=${tableId}&player=${selectedPlayerId}&comments=`;
      const opponentUrl = `${replayBase}?table=${tableId}&player=${opponentId}&comments=`;
      try {
        const selected = await captureView(
          context,
          selectedUrl,
          tableId,
          selectedPlayerId,
          true,
        );
        const opponent = await captureView(
          context,
          opponentUrl,
          tableId,
          opponentId,
          captureBothHtml,
        );
        const converted = convertCapture(
          tableId,
          info,
          selected,
          opponent,
          selectedPlayerId,
          opponentId,
        );
        manifest.games.push({
          ...game,
          status: 'captured',
          selected_player_id: selectedPlayerId,
          opponent_id: opponentId,
          output: converted.output,
          packets: converted.capture.replay.packets.length,
          moves: new Set(converted.capture.replay.packets.map(packet => packet.move_id)).size,
          player_logs_identical: converted.capture.integrity.player_logs_identical,
        });
        writePrivate(manifestPath, { ...manifest, updated_at: new Date().toISOString() });
        console.log(`[captured] table=${displayId(tableId)} packets=${converted.capture.replay.packets.length}`);
      } catch (error) {
        if (requestedStopSignal !== null) {
          manifest.games.push({
            ...game,
            status: 'stopped_signal',
            signal: requestedStopSignal,
            error: error.message,
          });
          manifest.stopped_at = new Date().toISOString();
          writePrivate(manifestPath, { ...manifest, updated_at: new Date().toISOString() });
          console.log(`[stop] table=${displayId(tableId)} signal=${requestedStopSignal}`);
          break;
        }
        if (error.code === 'BGA_REPLAY_LIMIT') {
          manifest.games.push({
            ...game,
            status: 'stopped_replay_limit',
            error: error.message,
          });
          manifest.stopped_at = new Date().toISOString();
          writePrivate(manifestPath, { ...manifest, updated_at: new Date().toISOString() });
          console.log(`[stop] table=${displayId(tableId)} ${error.message}`);
          break;
        }
        if (stopOnUnknownError && error.message !== 'Terminal game state is missing') {
          manifest.games.push({
            ...game,
            status: 'stopped_unknown_error',
            error: error.message,
          });
          manifest.stopped_at = new Date().toISOString();
          writePrivate(manifestPath, { ...manifest, updated_at: new Date().toISOString() });
          console.log(`[stop] table=${displayId(tableId)} replay capture failed: ${error.message}`);
          break;
        }
        manifest.games.push({
          ...game,
          status: 'skipped_replay_failed',
          error: error.message,
        });
        writePrivate(manifestPath, { ...manifest, updated_at: new Date().toISOString() });
        console.log(`[skip] table=${displayId(tableId)} replay capture failed: ${error.message}`);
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
      history_games: history?.games.length ?? null,
      requested_games: games.length,
      processed: manifest.games.length,
      counts,
      stopped_at: manifest.stopped_at,
      manifest: manifestPath,
    }, null, 2));
  } finally {
    await Promise.allSettled([context?.close(), browser.close()]);
    activeContext = null;
    activeBrowser = null;
  }
}

main().catch(error => {
  console.error(error.stack || error.message);
  process.exitCode = 1;
});
