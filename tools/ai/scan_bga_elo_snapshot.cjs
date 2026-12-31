const fs = require('node:fs');
const path = require('node:path');
const { chromium } = require('playwright');

const ROOT = path.resolve(__dirname, '../..');
const GAME_ID = '1266';
const GAME_NAME = 'sevenwondersduel';
const RANKING_SCOPE = 'all_time_elo';
const RANK_PAGE_SIZE = 10;
const ELO_THRESHOLD = 1800;
const HISTORY_PAGE_SIZE = 100;
const GAMEPANEL_URL = `https://boardgamearena.com/gamepanel?game=${GAME_NAME}`;
const ENDGAME_STATUS = new Map([
  ['normal_end', 'normal_end'],
  ['normal_concede_end', 'concession'],
]);
const SNAPSHOT_FILTERS = {
  game_id: GAME_ID,
  pantheon_option_105: '1',
  agora_option_110: '1',
  table_status: 'archive',
  abandoned: false,
  neutralized: false,
};
const DERIVATIONS = {
  elo_before: 'result.player[].rank_after_game - result.player[].point_win',
  finished_at: 'player result history timestamp',
  game_end_status: 'result.endgame_reason',
  victory_type: 'result.concede, refined by an existing local capture',
  ranked: 'result.player[].arena_points_win is present',
};
const GAMES_HEADER = [
  'table_id',
  'player_1_id',
  'player_1_elo_before',
  'player_2_id',
  'player_2_elo_before',
  'victory_type',
  'game_end_status',
  'finished_at',
  'capture_success',
  'ranked',
];
const PLAYERS_HEADER = [
  'rank',
  'player_id',
  'player_name',
  'elo',
  'games_played',
  'ranking_scope',
  'captured_at',
];
const PROGRESS_HEADER = [
  'table_id',
  'player_1_id',
  'player_2_id',
  'victory_type',
  'game_end_status',
  'finished_at',
  'capture_success',
];

const sleep = milliseconds => new Promise(resolve => setTimeout(resolve, milliseconds));

function briefError(error) {
  return String(error?.message ?? error).split('\n', 1)[0].slice(0, 200);
}

function parseArgs(argv, now = new Date()) {
  const options = {
    from: '2026-07-24T00:00:00.000Z',
    to: now.toISOString(),
    top: 100,
    out: null,
    stateRoot: null,
    rate: 6,
    concurrency: 4,
    accountSlot: process.env.BGA_ACCOUNT_SLOT ?? '1',
    fresh: false,
  };
  for (let index = 0; index < argv.length; index += 1) {
    const flag = argv[index];
    if (flag === '--fresh') {
      options.fresh = true;
      continue;
    }
    const value = argv[index + 1];
    if (value === undefined) throw new Error(`Missing value for ${flag}`);
    index += 1;
    if (flag === '--from' || flag === '--to') {
      const parsed = new Date(value);
      if (Number.isNaN(parsed.getTime())) throw new Error(`Invalid ${flag} timestamp`);
      options[flag.slice(2)] = parsed.toISOString();
    } else if (flag === '--top' || flag === '--rate' || flag === '--concurrency') {
      const parsed = Number(value);
      if (!Number.isFinite(parsed) || parsed <= 0) throw new Error(`Invalid ${flag} value`);
      options[flag.slice(2)] = parsed;
    } else if (flag === '--out') {
      options.out = value;
    } else if (flag === '--state-root') {
      options.stateRoot = value;
    } else if (flag === '--account') {
      options.accountSlot = value;
    } else {
      throw new Error(`Unknown option ${flag}`);
    }
  }
  if (!/^[123]$/.test(options.accountSlot)) throw new Error('Account slot must be 1, 2, or 3');
  if (Date.parse(options.from) >= Date.parse(options.to)) {
    throw new Error('Window --from must precede --to');
  }
  if (options.top % RANK_PAGE_SIZE !== 0) {
    throw new Error(`--top must be a multiple of ${RANK_PAGE_SIZE}`);
  }
  const slug = `${options.from.slice(0, 10)}-${options.to.slice(0, 10)}`.replaceAll('-', '');
  options.slug = `alltime-elo-top${options.top}-${slug.slice(0, 8)}-${slug.slice(8)}`;
  options.out ??= path.join(ROOT, 'training-games/bga', options.slug);
  options.stateRoot ??= path.join(ROOT, '.scratch', `bga-elo-scan-${options.slug}`);
  return options;
}

function formatElo(value) {
  return String(Number(value.toFixed(2)));
}

function numeric(value) {
  if (typeof value !== 'string' && typeof value !== 'number') return null;
  if (String(value).trim() === '') return null;
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : null;
}

function csvCell(value) {
  const text = value === null || value === undefined ? '' : String(value);
  return /["\n\r,]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text;
}

function toCsv(header, rows) {
  const lines = [header.join(',')];
  for (const row of rows) lines.push(header.map(key => csvCell(row[key])).join(','));
  return `${lines.join('\n')}\n`;
}

function historyRows(news, window) {
  const rows = [];
  for (const item of news ?? []) {
    if (String(item.subject_id) !== GAME_ID) continue;
    const timestamp = Number(item.timestamp);
    if (!Number.isFinite(timestamp)) continue;
    const milliseconds = timestamp * 1000;
    if (milliseconds < window.fromMs || milliseconds > window.toMs) continue;
    const match = String(item.html ?? '').match(/\/table\?table=(\d+)/);
    if (!match) continue;
    rows.push({
      table_id: Number(match[1]),
      finished_at: new Date(milliseconds).toISOString(),
      timestamp,
    });
  }
  return rows;
}

function deriveGameRow(info, context) {
  const reject = reason => ({ eligible: false, reason, row: null });
  if (String(info.game_id) !== GAME_ID) return reject('game_id');
  if (String(info.status) !== 'archive') return reject(`table_status_${info.status}`);
  if (String(info.cancelled) !== '0') return reject('cancelled');
  if (String(info.options?.['105']?.value) !== '1') return reject('ruleset_pantheon');
  if (String(info.options?.['110']?.value) !== '1') return reject('ruleset_agora');
  const result = info.result;
  if (!result) return reject('missing_result');
  const endgameStatus = ENDGAME_STATUS.get(String(result.endgame_reason));
  if (endgameStatus === undefined) return reject(`endgame_${result.endgame_reason ?? 'missing'}`);
  const players = Array.isArray(result.player) ? result.player : [];
  if (players.length !== 2) return reject('player_count');
  const elo = players.map(player => {
    const after = numeric(player.rank_after_game);
    const won = numeric(player.point_win);
    return after === null || won === null ? null : after - won;
  });
  if (elo.some(value => value === null)) return reject('missing_elo');
  if (players.some(player => numeric(player.player_id) === null)) return reject('missing_player_id');
  const conceded = String(result.concede) === '1';
  return {
    eligible: true,
    reason: null,
    row: {
      table_id: Number(context.tableId),
      player_1_id: Number(players[0].player_id),
      player_1_elo_before: formatElo(elo[0]),
      player_2_id: Number(players[1].player_id),
      player_2_elo_before: formatElo(elo[1]),
      victory_type: conceded ? 'concession' : (context.localVictory ?? 'unknown'),
      game_end_status: endgameStatus,
      finished_at: context.finishedAt,
      capture_success: context.localVictory === undefined ? 'pending' : 'yes',
      ranked: players.some(player => player.arena_points_win !== null
        && player.arena_points_win !== undefined) ? 'yes' : 'no',
    },
  };
}

function sortGames(rows) {
  return [...rows].sort((left, right) => (
    right.finished_at.localeCompare(left.finished_at)
    || right.table_id - left.table_id
  ));
}

function selectTargets(rows, threshold = ELO_THRESHOLD) {
  return rows
    .filter(row => Number(row.player_1_elo_before) > threshold
      && Number(row.player_2_elo_before) > threshold)
    .map(row => row.table_id);
}

module.exports = {
  parseArgs,
  briefError,
  formatElo,
  toCsv,
  historyRows,
  deriveGameRow,
  sortGames,
  selectTargets,
  GAMES_HEADER,
  PLAYERS_HEADER,
  PROGRESS_HEADER,
  SNAPSHOT_FILTERS,
  DERIVATIONS,
};

if (require.main !== module) return;

const options = parseArgs(process.argv.slice(2));
const captureRoot = process.env.BGA_CAPTURE_OUTPUT_ROOT
  ? path.resolve(process.env.BGA_CAPTURE_OUTPUT_ROOT)
  : path.join(ROOT, 'training-games/bga');
const authRoot = process.env.BGA_CAPTURE_AUTH_ROOT
  ? path.resolve(process.env.BGA_CAPTURE_AUTH_ROOT)
  : path.join(ROOT, '.scratch');
const redactLogs = process.env.BGA_REDACT_LOGS === '1';
const accountSuffix = options.accountSlot === '1' ? '' : options.accountSlot;
const statePath = options.accountSlot === '1'
  ? path.join(authRoot, 'bga-storage-state.json')
  : path.join(authRoot, `bga-storage-state-account${options.accountSlot}.json`);
const scanWindow = { fromMs: Date.parse(options.from), toMs: Date.parse(options.to) };
const displayId = value => redactLogs ? '<redacted>' : value;
let requestedStopSignal = null;
let activeBrowser = null;
let activeContext = null;

for (const signal of ['SIGINT', 'SIGTERM']) {
  process.on(signal, () => {
    if (requestedStopSignal !== null) return;
    requestedStopSignal = signal;
    console.log(`[stop-requested] signal=${signal}`);
  });
}

function readEnv() {
  return Object.fromEntries(
    fs.readFileSync(path.join(ROOT, '.env'), 'utf8')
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

function writePrivate(file, text) {
  fs.mkdirSync(path.dirname(file), { recursive: true });
  const temporary = `${file}.tmp`;
  fs.writeFileSync(temporary, text, { mode: 0o600 });
  fs.chmodSync(temporary, 0o600);
  fs.renameSync(temporary, file);
  fs.chmodSync(file, 0o600);
}

function appendPrivate(file, text) {
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.appendFileSync(file, text, { mode: 0o600 });
  fs.chmodSync(file, 0o600);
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

async function retry(label, action, attempts = 3) {
  let lastError;
  for (let attempt = 1; attempt <= attempts; attempt += 1) {
    try {
      return await action();
    } catch (error) {
      lastError = error;
      if (requestedStopSignal !== null) throw error;
      if (attempt < attempts) {
        console.log(`[retry] ${label}: ${briefError(error)}`);
        await sleep(1000 * attempt);
      }
    }
  }
  throw lastError;
}

function createLimiter(rate) {
  const interval = 1000 / rate;
  let next = 0;
  return async () => {
    const now = Date.now();
    const start = Math.max(now, next);
    next = start + interval;
    if (start > now) await sleep(start - now);
  };
}

const limit = createLimiter(options.rate);

async function openSession(browser) {
  const context = await browser.newContext({
    locale: 'en-US',
    ...(fs.existsSync(statePath) ? { storageState: statePath } : {}),
  });
  const page = await context.newPage();
  let token = null;
  page.on('request', request => {
    token ??= request.headers()['x-request-token'] ?? null;
  });
  await retry('open game panel', () =>
    page.goto(GAMEPANEL_URL, { waitUntil: 'domcontentloaded', timeout: 120000 }));
  if (page.url().includes('/account')) {
    const env = readEnv();
    const account = env[`BGA_ACCOUNT${accountSuffix}`];
    const passwordValue = env[`BGA_PASSWORD${accountSuffix}`];
    if (!account || !passwordValue) {
      throw new Error(`BGA account ${options.accountSlot} credentials are missing`);
    }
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
    await page.goto(GAMEPANEL_URL, { waitUntil: 'domcontentloaded', timeout: 60000 });
  }
  const requestToken = await waitFor(() => token, 'BGA request token');
  await context.storageState({ path: statePath });
  fs.chmodSync(statePath, 0o600);
  return { context, token: requestToken };
}

async function apiJson(context, token, url, data = null) {
  await limit();
  const request = {
    headers: {
      'x-request-token': token,
      'x-requested-with': 'XMLHttpRequest',
      referer: GAMEPANEL_URL,
      ...(data === null ? {} : { 'content-type': 'application/x-www-form-urlencoded' }),
    },
    timeout: 60000,
    ...(data === null ? {} : { data }),
  };
  const response = data === null
    ? await context.request.get(url, request)
    : await context.request.post(url, request);
  const body = await response.json();
  if (response.status() !== 200 || String(body.status) !== '1') {
    throw new Error(body.error || body.data?.error || `BGA request failed: ${response.status()}`);
  }
  return body.data;
}

async function scanRanking(context, token, capturedAt) {
  const players = [];
  for (let start = 0; start < options.top; start += RANK_PAGE_SIZE) {
    const data = await retry(`ranking page ${start}`, () => apiJson(
      context,
      token,
      'https://boardgamearena.com/gamepanel/gamepanel/getRanking.html',
      `game=${GAME_ID}&start=${start}&mode=elo`,
    ));
    const ranks = data.ranks ?? [];
    if (ranks.length === 0) break;
    for (const entry of ranks) {
      players.push({
        rank: Number(entry.rank_no),
        player_id: String(entry.id),
        player_name: String(entry.name),
        elo: String(entry.ranking),
        games_played: Number(entry.nbr_game),
        ranking_scope: RANKING_SCOPE,
        captured_at: capturedAt,
      });
    }
    console.log(`[ranking] start=${start} players=${players.length}`);
  }
  const ranked = players.slice(0, options.top);
  if (ranked.length !== options.top) {
    throw new Error(`Ranking returned ${ranked.length} players, expected ${options.top}`);
  }
  if (new Set(ranked.map(player => player.player_id)).size !== ranked.length) {
    throw new Error('Ranking returned duplicate players');
  }
  return ranked;
}

async function scanPlayerHistory(context, token, playerId) {
  const statefile = path.join(options.stateRoot, `history-${playerId}.json`);
  if (!options.fresh && fs.existsSync(statefile)) {
    const cached = JSON.parse(fs.readFileSync(statefile, 'utf8'));
    if (cached.from === options.from && cached.to === options.to) return cached;
  }
  const rows = new Map();
  let pages = 0;
  let items = 0;
  let cursor = null;
  while (requestedStopSignal === null) {
    const params = new URLSearchParams({
      type: 'playerresult',
      id: playerId,
      social: 'false',
      per_page: String(HISTORY_PAGE_SIZE),
      'dojo.preventCache': String(Date.now()),
    });
    if (cursor) {
      params.set('page', '0');
      params.set('from_time', cursor.timestamp);
      params.set('from_id', cursor.refid);
    }
    const data = await retry(`history ${displayId(playerId)} page ${pages + 1}`, () => apiJson(
      context,
      token,
      `https://boardgamearena.com/message/board?${params}`,
    ));
    const news = data.news ?? [];
    pages += 1;
    for (const row of historyRows(news, scanWindow)) {
      items += 1;
      const known = rows.get(row.table_id);
      if (known === undefined || row.timestamp < known.timestamp) {
        rows.set(row.table_id, row);
      }
    }
    const last = news.at(-1);
    if (!last || news.length === 0 || Number(last.timestamp) * 1000 < scanWindow.fromMs) break;
    const nextCursor = { timestamp: String(last.timestamp), refid: String(last.refid) };
    if (cursor && nextCursor.timestamp === cursor.timestamp && nextCursor.refid === cursor.refid) {
      throw new Error('History cursor did not advance');
    }
    cursor = nextCursor;
  }
  if (requestedStopSignal !== null) throw new Error('Stopped during history scan');
  const result = {
    player_id: playerId,
    from: options.from,
    to: options.to,
    pages,
    rows: items,
    tables: [...rows.values()],
  };
  writePrivate(statefile, `${JSON.stringify(result)}\n`);
  return result;
}

function localCapture(tableId) {
  const file = path.join(captureRoot, `${tableId}.json`);
  if (!fs.existsSync(file)) return null;
  try {
    const capture = JSON.parse(fs.readFileSync(file, 'utf8'));
    if (capture.kind !== 'seven-wonders-duel-bga-replay') return null;
    return { victory: capture.result?.victory ?? 'unknown' };
  } catch {
    return null;
  }
}

async function tableInfo(context, token, tableId) {
  return retry(`table ${displayId(tableId)} info`, () => apiJson(
    context,
    token,
    `https://boardgamearena.com/table/table/tableinfos.html?id=${tableId}&dojo.preventCache=${Date.now()}`,
  ), 4);
}

async function pool(items, size, worker) {
  let index = 0;
  const runners = Array.from({ length: Math.min(size, items.length) }, async () => {
    while (requestedStopSignal === null) {
      const current = index;
      index += 1;
      if (current >= items.length) return;
      await worker(items[current]);
    }
  });
  await Promise.all(runners);
}

function readTableState(candidates) {
  const statefile = path.join(options.stateRoot, 'tables.jsonl');
  const state = new Map();
  if (options.fresh || !fs.existsSync(statefile)) return { statefile, state };
  for (const line of fs.readFileSync(statefile, 'utf8').split('\n')) {
    if (!line) continue;
    const entry = JSON.parse(line);
    if (entry.error === undefined && candidates.has(entry.table_id)) {
      state.set(entry.table_id, entry);
    }
  }
  return { statefile, state };
}

async function main() {
  const createdAt = new Date().toISOString();
  fs.mkdirSync(options.stateRoot, { recursive: true, mode: 0o700 });
  fs.mkdirSync(options.out, { recursive: true, mode: 0o700 });
  console.log(`[scan] window=${options.from}..${options.to} top=${options.top}`);
  console.log(`[scan] out=${options.out}`);
  const browser = await chromium.launch({ channel: 'chrome', headless: true });
  activeBrowser = browser;
  try {
    const session = await openSession(browser);
    activeContext = session.context;
    const { context, token } = session;
    const players = await scanRanking(context, token, createdAt);
    writePrivate(path.join(options.out, 'players.csv'), toCsv(PLAYERS_HEADER, players));
    console.log(`[ranking] top=${players.length} elo=${players[0].elo}..${players.at(-1).elo}`);

    const candidates = new Map();
    const playerTables = new Map();
    let historyRowCount = 0;
    for (const [index, player] of players.entries()) {
      const history = await scanPlayerHistory(context, token, player.player_id);
      historyRowCount += history.rows;
      playerTables.set(player.player_id, history.tables.map(row => row.table_id));
      for (const row of history.tables) {
        const known = candidates.get(row.table_id);
        if (known === undefined || row.timestamp < known.timestamp) {
          candidates.set(row.table_id, row);
        }
      }
      console.log(
        `[history] ${index + 1}/${players.length} player=${displayId(player.player_id)} `
        + `pages=${history.pages} rows=${history.rows} candidates=${candidates.size}`,
      );
      if (requestedStopSignal !== null) throw new Error('Stopped during history scan');
    }

    const { statefile, state } = readTableState(candidates);
    const pending = [...candidates.keys()].filter(tableId => !state.has(tableId));
    console.log(`[tables] candidates=${candidates.size} cached=${state.size} pending=${pending.length}`);
    let done = 0;
    await pool(pending, options.concurrency, async tableId => {
      let entry;
      try {
        const info = await tableInfo(context, token, tableId);
        const capture = localCapture(tableId);
        const derived = deriveGameRow(info, {
          tableId,
          finishedAt: candidates.get(tableId).finished_at,
          localVictory: capture === null ? undefined : capture.victory,
        });
        entry = derived.eligible
          ? { table_id: tableId, ok: true, row: derived.row }
          : { table_id: tableId, ok: false, reason: derived.reason };
      } catch (error) {
        entry = { table_id: tableId, ok: false, error: briefError(error) };
      }
      state.set(tableId, entry);
      appendPrivate(statefile, `${JSON.stringify(entry)}\n`);
      done += 1;
      if (done % 250 === 0 || done === pending.length) {
        const eligible = [...state.values()].filter(value => value.ok).length;
        console.log(`[tables] done=${done}/${pending.length} eligible=${eligible}`);
      }
    });
    if (requestedStopSignal !== null) throw new Error('Stopped during table metadata scan');

    const errors = [...state.values()].filter(entry => entry.error !== undefined);
    const ineligible = [...state.values()].filter(entry => !entry.ok && entry.error === undefined);
    const games = sortGames([...state.values()].filter(entry => entry.ok).map(entry => entry.row));
    const byTable = new Map(games.map(row => [row.table_id, row]));
    const targets = selectTargets(games);

    writePrivate(path.join(options.out, 'games.csv'), toCsv(GAMES_HEADER, games));
    writePrivate(
      path.join(options.out, 'metadata-errors.csv'),
      toCsv(['table_id', 'error'], errors.map(entry => ({
        table_id: entry.table_id,
        error: entry.error,
      }))),
    );
    writePrivate(
      path.join(options.out, `capture-targets-elo-gt-${ELO_THRESHOLD}.txt`),
      targets.length === 0 ? '' : `${targets.join('\n')}\n`,
    );

    let progressRows = 0;
    const emptyPlayers = [];
    for (const player of players) {
      const rows = sortGames((playerTables.get(player.player_id) ?? [])
        .map(tableId => byTable.get(tableId))
        .filter(Boolean));
      progressRows += rows.length;
      if (rows.length === 0) emptyPlayers.push(player.player_id);
      writePrivate(
        path.join(options.out, `capture-progress-${player.player_id}.csv`),
        toCsv(PROGRESS_HEADER, rows),
      );
    }

    const victoryTypes = {};
    for (const row of games) {
      victoryTypes[row.victory_type] = (victoryTypes[row.victory_type] ?? 0) + 1;
    }
    const ineligibleReasons = {};
    for (const entry of ineligible) {
      ineligibleReasons[entry.reason] = (ineligibleReasons[entry.reason] ?? 0) + 1;
    }
    const summary = {
      kind: 'bga-sevenwondersduel-alltime-elo-top100-metadata',
      ranking_scope: RANKING_SCOPE,
      game_id: GAME_ID,
      game_name: GAME_NAME,
      from: options.from,
      to: options.to,
      created_at: createdAt,
      completed_at: new Date().toISOString(),
      players: players.length,
      player_history_rows: historyRowCount,
      unique_candidate_tables: candidates.size,
      table_info_success: state.size - errors.length,
      table_info_errors: errors.length,
      eligible_tables: games.length,
      victory_types: victoryTypes,
      capture_progress_rows: progressRows,
      players_with_no_eligible_tables: emptyPlayers,
      filters: SNAPSHOT_FILTERS,
      elo_threshold: ELO_THRESHOLD,
      targets: targets.length,
      already_captured: games.filter(row => row.capture_success === 'yes').length,
      ineligible_reasons: ineligibleReasons,
      derivations: DERIVATIONS,
      tool: 'tools/ai/scan_bga_elo_snapshot.cjs',
    };
    writePrivate(path.join(options.out, 'summary.json'), `${JSON.stringify(summary, null, 2)}\n`);
    console.log(JSON.stringify({
      eligible_tables: games.length,
      targets: targets.length,
      table_info_errors: errors.length,
      completed_at: summary.completed_at,
    }));
  } finally {
    await activeContext?.close().catch(() => {});
    await activeBrowser?.close().catch(() => {});
  }
}

main().catch(error => {
  console.error(briefError(error));
  process.exitCode = 1;
});
