const crypto = require('node:crypto');
const fs = require('node:fs');
const path = require('node:path');
const { spawnSync } = require('node:child_process');

const root = path.resolve(__dirname, '../..');
const captureRoot = path.resolve(
  root,
  process.env.BGA_CAPTURE_OUTPUT_ROOT ?? 'training-games/bga',
);
const queuePath = path.resolve(
  root,
  process.env.BGA_CAPTURE_QUEUE
    ?? 'training-games/bga/scheduled-replay-queue.txt',
);
const accounts = ['1', '2', '3'];
const auditPath = process.env.BGA_CAPTURE_CYCLE_AUDIT
  ? path.resolve(root, process.env.BGA_CAPTURE_CYCLE_AUDIT)
  : null;
const redactLogs = process.env.BGA_REDACT_LOGS === '1';
const strictRecapture = process.env.BGA_STRICT_RECAPTURE === '1';
const displayId = value => redactLogs ? '<redacted>' : value;
const consumedStatuses = new Set([
  'captured',
  'existing',
  'skipped_ruleset',
  'skipped_replay_unavailable',
]);

function sha256File(target) {
  return crypto.createHash('sha256').update(fs.readFileSync(target)).digest('hex');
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
  };
}

function readQueue() {
  const tables = fs.readFileSync(queuePath, 'utf8').split(/\r?\n/).filter(Boolean);
  if (tables.some(table => !/^\d+$/.test(table))
      || new Set(tables).size !== tables.length) {
    throw new Error('Scheduled replay queue is invalid');
  }
  return tables;
}

function writeQueue(tables) {
  const temporary = `${queuePath}.tmp`;
  fs.writeFileSync(temporary, tables.length === 0 ? '' : `${tables.join('\n')}\n`, {
    mode: 0o600,
  });
  fs.chmodSync(temporary, 0o600);
  fs.renameSync(temporary, queuePath);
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

function manifestPath() {
  const name = path.basename(queuePath, path.extname(queuePath))
    .replaceAll(/[^A-Za-z0-9_-]/g, '-');
  return path.join(captureRoot, `manifest-${name}.json`);
}

function runAccount(accountSlot) {
  const queue = readQueue();
  if (queue.length === 0) return 'complete';
  console.log(`[cycle] account=${accountSlot} remaining=${queue.length}`);
  const result = spawnSync(
    process.execPath,
    [path.join(root, 'tools/ai/capture_bga_replay.cjs'),
      '--tables-file', queuePath],
    {
      cwd: root,
      env: {
        ...process.env,
        BGA_ACCOUNT_SLOT: accountSlot,
        BGA_STOP_ON_UNKNOWN_ERROR: '1',
      },
      stdio: 'inherit',
    },
  );
  if (result.error) throw result.error;
  if (result.status !== 0) {
    throw new Error(`Account ${accountSlot} capture exited with ${result.status}`);
  }
  const manifest = JSON.parse(fs.readFileSync(manifestPath(), 'utf8'));
  if (manifest.account_slot !== Number(accountSlot)
      || !Array.isArray(manifest.games)
      || manifest.games.length === 0) {
    throw new Error(`Account ${accountSlot} manifest is invalid`);
  }
  appendAudit(accountSlot, manifest);
  let consumed = 0;
  let stop = null;
  for (const game of manifest.games) {
    if (String(game.table_id) !== queue[consumed]) {
      throw new Error(`Account ${accountSlot} manifest does not match queue`);
    }
    if (game.status === 'stopped_replay_limit') {
      stop = 'limit';
      break;
    }
    if (game.status === 'stopped_unknown_error') {
      if (/Replay returned HTTP 5\d\d/.test(game.error ?? '')) {
        stop = 'server_error';
        break;
      }
      stop = `unknown error at table ${displayId(game.table_id)}: ${game.error}`;
      break;
    }
    if (game.status === 'skipped_replay_failed'
        && game.error === 'Terminal game state is missing') {
      if (strictRecapture) {
        stop = `unknown error at table ${displayId(game.table_id)}: ${game.error}`;
        break;
      }
      consumed += 1;
      continue;
    }
    if (!consumedStatuses.has(game.status)) {
      throw new Error(
        `Account ${accountSlot} returned unexpected status ${game.status}`,
      );
    }
    consumed += 1;
  }
  if (stop === null && consumed !== queue.length) {
    throw new Error(`Account ${accountSlot} stopped without a terminal status`);
  }
  let nextQueue = queue.slice(consumed);
  if (stop === 'server_error' && nextQueue.length > 0) {
    console.log(
      `[cycle] account=${accountSlot} rotating table ${displayId(nextQueue[0])} `
      + 'to queue tail after replay server error',
    );
    nextQueue = [...nextQueue.slice(1), nextQueue[0]];
  }
  writeQueue(nextQueue);
  console.log(
    `[cycle] account=${accountSlot} consumed=${consumed} `
    + `remaining=${queue.length - consumed} stop=${stop ?? 'complete'}`,
  );
  if (stop?.startsWith('unknown error')) throw new Error(stop);
  return stop ?? 'complete';
}

try {
  for (const account of accounts) {
    let serverErrors = 0;
    let result = runAccount(account);
    while (result === 'server_error' && serverErrors < 2) {
      serverErrors += 1;
      result = runAccount(account);
    }
    if (result === 'complete') break;
  }
  const remaining = readQueue().length;
  console.log(JSON.stringify({
    completed_at: new Date().toISOString(),
    remaining,
  }));
  if (remaining > 0) process.exitCode = 2;
} catch (error) {
  console.error(error.stack || error.message);
  process.exitCode = 1;
}
