const crypto = require('node:crypto');
const fs = require('node:fs');
const path = require('node:path');
const { spawn } = require('node:child_process');
const { readLocalCapture } = require('./bga_replay_file.cjs');
const { pausedUntil, recordReplayLimit } = require('./bga_replay_limit.cjs');
const { HISTORY_UNAVAILABLE_EXIT } = require('./bga_replay_network.cjs');

const { readReviews, today } = require('./bga_replay_review.cjs');

const root = path.resolve(__dirname, '../..');
const captureRoot = path.resolve(
  root,
  process.env.BGA_CAPTURE_OUTPUT_ROOT ?? 'training-games/bga',
);
const captureTool = path.resolve(
  root,
  process.env.BGA_CAPTURE_TOOL ?? 'tools/ai/capture_bga_replay.cjs',
);
const queuePath = path.resolve(
  root,
  process.env.BGA_CAPTURE_QUEUE
    ?? 'training-games/bga/scheduled-replay-queue.txt',
);
const queueInboxRoot = path.resolve(
  root,
  process.env.BGA_CAPTURE_QUEUE_INBOX
    ?? path.join(path.dirname(queuePath), 'queue-inbox'),
);
const accounts = ['1', '2', '3'];
const auditPath = process.env.BGA_CAPTURE_CYCLE_AUDIT
  ? path.resolve(root, process.env.BGA_CAPTURE_CYCLE_AUDIT)
  : null;
const redactLogs = process.env.BGA_REDACT_LOGS === '1';
const strictRecapture = process.env.BGA_STRICT_RECAPTURE === '1';
const unknownErrorsPath = path.resolve(
  root,
  process.env.BGA_CAPTURE_UNKNOWN_ERRORS
    ?? 'training-games/bga/unknown-error-tables.json',
);
const NETWORK_ERROR = /net::ERR_|socket hang up|ECONNRESET|ECONNREFUSED|EAI_AGAIN/;
const reconcileOnly = process.argv.length === 3
  && process.argv[2] === '--reconcile-only';
if (process.argv.length !== 2 && !reconcileOnly) {
  throw new Error('Usage: node tools/ai/run_bga_capture_cycle.cjs [--reconcile-only]');
}
const displayId = value => redactLogs ? '<redacted>' : value;
const deferredStatuses = new Set([
  'skipped_table_info',
  'skipped_ruleset',
  'skipped_replay_unavailable',
  'skipped_replay_failed',
]);
let requestedStopSignal = null;
let activeCaptureChild = null;

for (const signal of ['SIGINT', 'SIGTERM']) {
  process.on(signal, () => {
    requestedStopSignal ??= signal;
    activeCaptureChild?.kill(signal);
  });
}

function sha256File(target) {
  return crypto.createHash('sha256').update(fs.readFileSync(target)).digest('hex');
}

const RETRY_THRESHOLD = 3;
const reviewFile = `${queuePath}.review.json`;
const reviewBatch = `${queuePath}.daily.txt`;
const reviews = strictRecapture ? {} : readReviews(queuePath);

function park(table, reason) {
  reviews[table] = { reason, checked: today() };
  console.log(`[cycle] daily review table=${displayId(table)} reason=${reason}`);
}

const initialQueueSha256 = sha256File(queuePath);

function currentContract() {
  return {
    queue_sha256_at_start: initialQueueSha256,
    capture_tool_sha256: sha256File(
      path.join(root, 'tools/ai/capture_bga_replay.cjs'),
    ),
    cycle_tool_sha256: sha256File(__filename),
    force_recapture: process.env.BGA_FORCE_RECAPTURE === '1',
    capture_both_html: process.env.BGA_CAPTURE_BOTH_HTML === '1',
    redact_logs: redactLogs,
    strict_recapture: strictRecapture,
    retain_failed_tables: true,
  };
}

function recordTableFailure(tableId, error, { network }) {
  const log = fs.existsSync(unknownErrorsPath)
    ? JSON.parse(fs.readFileSync(unknownErrorsPath, 'utf8'))
    : {
      kind: 'seven-wonders-duel-bga-unknown-error-tables',
      schema_version: 1,
      tables: {},
    };
  const now = new Date().toISOString();
  const known = log.tables[tableId] ?? { attempts: 0, first_seen: now };
  const entry = {
    ...known,
    attempts: known.attempts + (network ? 0 : 1),
    ...(network
      ? { network_failures: (known.network_failures ?? 0) + 1, network_error: error }
      : { error }),
    last_seen: now,
  };
  log.tables[tableId] = entry;
  writePrivateJson(unknownErrorsPath, log);
  return entry.attempts;
}

function readQueue() {
  const tables = fs.readFileSync(queuePath, 'utf8').split(/\r?\n/).filter(Boolean);
  if (tables.some(table => !/^\d+$/.test(table))
      || new Set(tables).size !== tables.length) {
    throw new Error('Scheduled replay queue is invalid');
  }
  return tables;
}

function writeQueue(tables, target = queuePath) {
  const temporary = `${target}.tmp`;
  fs.writeFileSync(temporary, tables.length === 0 ? '' : `${tables.join('\n')}\n`, {
    mode: 0o600,
  });
  fs.chmodSync(temporary, 0o600);
  fs.renameSync(temporary, target);
}

function writePrivateJson(target, value) {
  fs.mkdirSync(path.dirname(target), { recursive: true });
  const temporary = `${target}.tmp`;
  fs.writeFileSync(temporary, `${JSON.stringify(value, null, 2)}\n`, {
    mode: 0o600,
  });
  fs.chmodSync(temporary, 0o600);
  fs.renameSync(temporary, target);
  fs.chmodSync(target, 0o600);
}

function appendAudit(accountSlot, manifest) {
  if (auditPath === null) return;
  const contract = currentContract();
  const audit = fs.existsSync(auditPath)
    ? JSON.parse(fs.readFileSync(auditPath, 'utf8'))
    : {
      kind: 'seven-wonders-duel-bga-recapture-cycle-audit',
      schema_version: 1,
      contract,
      runs: [],
    };
  if (JSON.stringify(audit.contract) !== JSON.stringify(contract)) {
    throw new Error('Capture cycle audit contract changed; use a new audit path');
  }
  audit.runs.push({
    account_slot: Number(accountSlot),
    recorded_at: new Date().toISOString(),
    games: manifest.games.map(game => ({
      table_id: game.table_id,
      status: game.status,
      ...(game.error === undefined ? {} : { error: game.error }),
    })),
  });
  writePrivateJson(auditPath, audit);
}

function manifestPath(input = queuePath) {
  const name = path.basename(input, path.extname(input))
    .replaceAll(/[^A-Za-z0-9_-]/g, '-');
  return path.join(captureRoot, `manifest-${name}.json`);
}

function readManifest(input = queuePath) {
  const target = manifestPath(input);
  if (!fs.existsSync(target)) return null;
  const manifest = JSON.parse(fs.readFileSync(target, 'utf8'));
  if (manifest.kind !== 'seven-wonders-duel-bga-capture-manifest'
      || manifest.schema_version !== 1
      || !['1', '2', '3'].includes(String(manifest.account_slot))
      || path.resolve(root, manifest.input) !== input
      || !Array.isArray(manifest.games)) {
    throw new Error('Capture manifest contract is invalid');
  }
  return manifest;
}

function commitManifestPrefix(queue, manifest, { interrupted = false, daily = false } = {}) {
  if (manifest.games.length === 0) {
    return { consumed: 0, remaining: queue.length, stop: interrupted ? 'interrupted' : null };
  }
  const deferred = [];
  let processed = 0;
  let stop = null;
  let failureError = null;
  for (const game of manifest.games) {
    if (String(game.table_id) !== queue[processed]) {
      throw new Error(`Account ${manifest.account_slot} manifest does not match queue`);
    }
    if (game.status === 'stopped_signal') {
      stop = 'interrupted';
      break;
    }
    if (game.status === 'stopped_replay_limit') {
      // A previous run may have stopped between saving its manifest and
      // settling the queue. Use the original timestamp during recovery.
      if (manifest.stopped_at || !interrupted) {
        recordReplayLimit(
          captureRoot, manifest.stopped_at ?? new Date().toISOString(), manifest.account_slot,
        );
      }
      stop = 'limit';
      break;
    }
    if (game.status === 'stopped_unknown_error') {
      if (interrupted) {
        stop = 'interrupted';
      } else if (/Replay returned HTTP 5\d\d/.test(game.error ?? '')) {
        stop = 'server_error';
        failureError = game.error;
      } else {
        stop = 'unknown_error';
        failureError = game.error;
      }
      break;
    }
    if (deferredStatuses.has(game.status)) {
      if (strictRecapture) {
        stop = 'strict_recapture';
        failureError = game.error ?? game.status;
        break;
      }
      deferred.push(queue[processed]);
      processed += 1;
      continue;
    }
    if (game.status !== 'captured' && game.status !== 'existing') {
      throw new Error(
        `Account ${manifest.account_slot} returned unexpected status ${game.status}`,
      );
    }
    const file = path.join(captureRoot, `${game.table_id}.json`);
    if (!readLocalCapture(file, game.table_id)) {
      throw new Error(
        `Account ${manifest.account_slot} capture ${displayId(game.table_id)} is not valid locally`,
      );
    }
    processed += 1;
  }
  if (stop === null && processed !== queue.length) {
    if (!interrupted) {
      throw new Error(`Account ${manifest.account_slot} stopped without a terminal status`);
    }
    stop = 'interrupted';
  }
  const consumed = processed - deferred.length;
  const nextQueue = queue.slice(processed);
  const separate = !strictRecapture && !reconcileOnly;
  if (separate) {
    for (const game of manifest.games.slice(0, processed)) {
      const id = String(game.table_id);
      if (game.status === 'captured' || game.status === 'existing') {
        delete reviews[id];
      } else if (game.status === 'skipped_replay_unavailable') {
        park(id, 'unavailable');
      } else if (daily || game.status === 'skipped_ruleset') {
        park(id, 'retry');
      } else if (!interrupted) {
        const network = NETWORK_ERROR.test(game.error ?? '');
        const attempts = recordTableFailure(id, game.error ?? game.status, { network });
        if (!network && attempts >= RETRY_THRESHOLD) park(id, 'retry');
      }
    }
  }
  if (stop === 'server_error' || stop === 'unknown_error') {
    const tableId = nextQueue.shift();
    const network = NETWORK_ERROR.test(failureError ?? '');
    const attempts = recordTableFailure(tableId, failureError, { network });
    if (separate && !network && attempts >= RETRY_THRESHOLD) {
      park(tableId, 'retry');
    } else {
      const reason = network ? 'network error (not counted)' : `${stop} ${attempts}`;
      console.log(
        `[cycle] account=${manifest.account_slot} rotating table `
        + `${displayId(tableId)} to queue tail after ${reason}: ${failureError}`,
      );
      deferred.push(tableId);
    }
  }
  // Persist the review copy first so interruption cannot lose a table.
  if (separate && (daily || Object.keys(reviews).length)) writePrivateJson(reviewFile, reviews);
  nextQueue.push(...deferred.filter(id => !separate || !reviews[id]));
  if (stop === null && nextQueue.length > 0) stop = 'deferred';
  if (!daily) writeQueue(nextQueue);
  console.log(
    `[cycle] account=${manifest.account_slot} consumed=${consumed} `
    + `remaining=${nextQueue.length} stop=${stop ?? 'complete'}`,
  );
  if (stop === 'strict_recapture') {
    throw new Error(
      `unknown error at table ${displayId(queue[processed])}: ${failureError}`,
    );
  }
  return { consumed, remaining: nextQueue.length, stop: stop ?? 'complete' };
}

function reconcilePendingManifest() {
  const manifest = readManifest();
  if (manifest === null || manifest.games.length === 0) return 0;
  const queue = readQueue();
  // A previously deferred first table can still head the queue after a
  // successful suffix was committed. Only reconcile an intact prefix.
  if (!manifest.games.every((game, index) => String(game.table_id) === queue[index])) {
    return 0;
  }
  const result = commitManifestPrefix(queue, manifest, { interrupted: true });
  console.log(
    `[cycle] recovered=${result.consumed} remaining=${result.remaining} `
    + `from=${path.basename(manifestPath())}`,
  );
  return result.consumed;
}

async function runAccount(accountSlot, daily = false) {
  const input = daily ? reviewBatch : queuePath;
  const queue = daily
    ? Object.keys(reviews).filter(id => reviews[id].checked < today())
    : readQueue();
  if (daily && queue.length) writeQueue(queue, input);
  if (queue.length === 0) return 'complete';
  console.log(`[cycle] account=${accountSlot} remaining=${queue.length}`);
  const previousManifestSha256 = fs.existsSync(manifestPath(input))
    ? sha256File(manifestPath(input))
    : null;
  const result = await new Promise((resolve, reject) => {
    const child = spawn(
      process.execPath,
      [captureTool, '--tables-file', input],
      {
        cwd: root,
        env: {
          ...process.env,
          BGA_ACCOUNT_SLOT: accountSlot,
          BGA_STOP_ON_UNKNOWN_ERROR: daily ? '0' : '1',
        },
        stdio: 'inherit',
      },
    );
    activeCaptureChild = child;
    child.once('error', reject);
    child.once('close', (status, signal) => {
      activeCaptureChild = null;
      resolve({ status, signal });
    });
  });
  const interrupted = requestedStopSignal !== null
    || result.signal === 'SIGINT'
    || result.signal === 'SIGTERM';
  const currentManifestSha256 = fs.existsSync(manifestPath(input))
    ? sha256File(manifestPath(input))
    : null;
  if (currentManifestSha256 === null
      || currentManifestSha256 === previousManifestSha256) {
    if (interrupted) return 'interrupted';
    if (result.status === 0 && pausedUntil(captureRoot, accountSlot)) return 'limit';
    if (result.status === HISTORY_UNAVAILABLE_EXIT && !strictRecapture) {
      console.warn(`[cycle] account=${accountSlot} history unavailable, queue unchanged`);
      return 'history_unavailable';
    }
    throw new Error(`Account ${accountSlot} capture produced no new manifest`);
  }
  const manifest = readManifest(input);
  if (manifest.account_slot !== Number(accountSlot)) {
    throw new Error(`Account ${accountSlot} manifest is invalid`);
  }
  appendAudit(accountSlot, manifest);
  const committed = commitManifestPrefix(queue, manifest, { interrupted, daily });
  if (result.status !== 0 && !interrupted) {
    throw new Error(
      `Account ${accountSlot} capture exited with ${result.status ?? result.signal}`,
    );
  }
  return interrupted ? 'interrupted' : committed.stop;
}

function mergeQueueInbox() {
  if (!fs.existsSync(queueInboxRoot)) return 0;
  const files = fs.readdirSync(queueInboxRoot)
    .filter(name => name.endsWith('.txt'))
    .sort();
  if (files.length === 0) return 0;
  const queue = readQueue();
  const known = new Set([...queue, ...Object.keys(reviews)]);
  const additions = [];
  const counts = new Map();
  for (const name of files) {
    const tables = fs.readFileSync(path.join(queueInboxRoot, name), 'utf8')
      .split(/\r?\n/)
      .filter(Boolean);
    if (tables.some(table => !/^\d+$/.test(table))) {
      throw new Error(`Queue inbox ${name} is invalid`);
    }
    const before = additions.length;
    for (const table of tables) {
      if (known.has(table)) continue;
      known.add(table);
      additions.push(table);
    }
    counts.set(name, additions.length - before);
  }
  if (additions.length > 0) writeQueue([...queue, ...additions]);
  console.log(`[cycle] inbox additions: ${JSON.stringify(Object.fromEntries(counts))}`);
  for (const name of files) fs.rmSync(path.join(queueInboxRoot, name));
  console.log(
    `[cycle] merged ${additions.length} tables from ${files.length} inbox files`,
  );
  return additions.length;
}

async function main() {
  reconcilePendingManifest();
  if (!reconcileOnly) {
    if (Object.keys(reviews).length) {
      const queue = readQueue();
      const active = queue.filter(id => !reviews[id]);
      if (active.length !== queue.length) writeQueue(active);
      for (const id of Object.keys(reviews)) {
        if (readLocalCapture(path.join(captureRoot, `${id}.json`), id)) delete reviews[id];
      }
      writePrivateJson(reviewFile, reviews);
    }
    mergeQueueInbox();
  }
  let interrupted = false;
  if (!reconcileOnly) {
    for (const account of accounts) {
      if (requestedStopSignal !== null) {
        interrupted = true;
        break;
      }
      const paused = pausedUntil(captureRoot, account);
      if (paused) {
        console.log(`[cycle] account=${account} paused until ${paused}`);
        continue;
      }
      let recovered = 0;
      let result = await runAccount(account);
      while (
        (result === 'server_error' || result === 'unknown_error')
        && recovered < 2
      ) {
        recovered += 1;
        result = await runAccount(account);
      }
      if (result === 'interrupted') {
        interrupted = true;
        break;
      }
      if (result === 'complete' || result === 'deferred') break;
    }
  }
  const remaining = readQueue().length;
  if (!reconcileOnly && !interrupted && !strictRecapture) {
    for (const account of accounts) {
      if (requestedStopSignal || pausedUntil(captureRoot, account)) continue;
      const result = await runAccount(account, true);
      if (result === 'interrupted') interrupted = true;
      if (result !== 'limit' && result !== 'history_unavailable') break;
    }
  }
  const pauses = accounts.map(account => pausedUntil(captureRoot, account));
  const resumeOn = pauses.every(Boolean) ? pauses.sort()[0] : null;
  console.log(JSON.stringify({
    completed_at: new Date().toISOString(),
    remaining,
    interrupted,
    reconcile_only: reconcileOnly,
    review: Object.keys(reviews).length,
    ...(resumeOn ? { stop: 'replay_limit', resume_on: resumeOn, time_zone: 'Asia/Singapore' } : {}),
  }));
  if (remaining > 0 && !interrupted && !reconcileOnly && !resumeOn) process.exitCode = 2;
}

main().catch(error => {
  console.error(error.stack || error.message);
  process.exitCode = 1;
});
