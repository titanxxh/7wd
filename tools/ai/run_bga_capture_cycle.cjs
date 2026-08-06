const crypto = require('node:crypto');
const fs = require('node:fs');
const path = require('node:path');
const { spawn } = require('node:child_process');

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
const accounts = ['1', '2', '3'];
const auditPath = process.env.BGA_CAPTURE_CYCLE_AUDIT
  ? path.resolve(root, process.env.BGA_CAPTURE_CYCLE_AUDIT)
  : null;
const redactLogs = process.env.BGA_REDACT_LOGS === '1';
const strictRecapture = process.env.BGA_STRICT_RECAPTURE === '1';
const reconcileOnly = process.argv.length === 3
  && process.argv[2] === '--reconcile-only';
if (process.argv.length !== 2 && !reconcileOnly) {
  throw new Error('Usage: node tools/ai/run_bga_capture_cycle.cjs [--reconcile-only]');
}
const displayId = value => redactLogs ? '<redacted>' : value;
const consumedStatuses = new Set([
  'captured',
  'existing',
  'skipped_ruleset',
  'skipped_replay_unavailable',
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

function readManifest() {
  const target = manifestPath();
  if (!fs.existsSync(target)) return null;
  const manifest = JSON.parse(fs.readFileSync(target, 'utf8'));
  if (manifest.kind !== 'seven-wonders-duel-bga-capture-manifest'
      || manifest.schema_version !== 1
      || !['1', '2', '3'].includes(String(manifest.account_slot))
      || path.resolve(root, manifest.input) !== queuePath
      || !Array.isArray(manifest.games)) {
    throw new Error('Capture manifest contract is invalid');
  }
  return manifest;
}

function validLocalCapture(tableId) {
  const target = path.join(captureRoot, `${tableId}.json`);
  if (!fs.existsSync(target)) return false;
  try {
    const capture = JSON.parse(fs.readFileSync(target, 'utf8'));
    return capture.kind === 'seven-wonders-duel-bga-replay'
      && String(capture.source?.table_id) === String(tableId)
      && capture.ruleset?.pantheon === true
      && capture.ruleset?.agora === true
      && Array.isArray(capture.players)
      && capture.players.length === 2
      && Array.isArray(capture.replay?.packets);
  } catch {
    return false;
  }
}

function commitManifestPrefix(queue, manifest, { interrupted = false } = {}) {
  if (manifest.games.length === 0) {
    return { consumed: 0, remaining: queue.length, stop: interrupted ? 'interrupted' : null };
  }
  let consumed = 0;
  let stop = null;
  for (const game of manifest.games) {
    if (consumed >= queue.length || String(game.table_id) !== queue[consumed]) {
      throw new Error(`Account ${manifest.account_slot} manifest does not match queue`);
    }
    if (game.status === 'stopped_signal') {
      stop = 'interrupted';
      break;
    }
    if (game.status === 'stopped_replay_limit') {
      stop = 'limit';
      break;
    }
    if (game.status === 'stopped_unknown_error') {
      if (interrupted) {
        stop = 'interrupted';
      } else if (/Replay returned HTTP 5\d\d/.test(game.error ?? '')) {
        stop = 'server_error';
      } else {
        stop = `unknown error at table ${displayId(game.table_id)}: ${game.error}`;
      }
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
        `Account ${manifest.account_slot} returned unexpected status ${game.status}`,
      );
    }
    if ((game.status === 'captured' || game.status === 'existing')
        && !validLocalCapture(game.table_id)) {
      throw new Error(
        `Account ${manifest.account_slot} capture ${displayId(game.table_id)} is not valid locally`,
      );
    }
    consumed += 1;
  }
  if (stop === null && consumed !== queue.length) {
    if (!interrupted) {
      throw new Error(`Account ${manifest.account_slot} stopped without a terminal status`);
    }
    stop = 'interrupted';
  }
  let nextQueue = queue.slice(consumed);
  if (stop === 'server_error' && nextQueue.length > 0) {
    console.log(
      `[cycle] account=${manifest.account_slot} rotating table `
      + `${displayId(nextQueue[0])} to queue tail after replay server error`,
    );
    nextQueue = [...nextQueue.slice(1), nextQueue[0]];
  }
  writeQueue(nextQueue);
  console.log(
    `[cycle] account=${manifest.account_slot} consumed=${consumed} `
    + `remaining=${nextQueue.length} stop=${stop ?? 'complete'}`,
  );
  if (stop?.startsWith('unknown error')) throw new Error(stop);
  return { consumed, remaining: nextQueue.length, stop: stop ?? 'complete' };
}

function reconcilePendingManifest() {
  const manifest = readManifest();
  if (manifest === null || manifest.games.length === 0) return 0;
  const queue = readQueue();
  if (queue.length === 0
      || String(manifest.games[0].table_id) !== queue[0]) {
    return 0;
  }
  const result = commitManifestPrefix(queue, manifest, { interrupted: true });
  console.log(
    `[cycle] recovered=${result.consumed} remaining=${result.remaining} `
    + `from=${path.basename(manifestPath())}`,
  );
  return result.consumed;
}

async function runAccount(accountSlot) {
  const queue = readQueue();
  if (queue.length === 0) return 'complete';
  console.log(`[cycle] account=${accountSlot} remaining=${queue.length}`);
  const previousManifestSha256 = fs.existsSync(manifestPath())
    ? sha256File(manifestPath())
    : null;
  const result = await new Promise((resolve, reject) => {
    const child = spawn(
      process.execPath,
      [captureTool, '--tables-file', queuePath],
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
  const currentManifestSha256 = fs.existsSync(manifestPath())
    ? sha256File(manifestPath())
    : null;
  if (currentManifestSha256 === null
      || currentManifestSha256 === previousManifestSha256) {
    if (interrupted) return 'interrupted';
    throw new Error(`Account ${accountSlot} capture produced no new manifest`);
  }
  const manifest = readManifest();
  if (manifest.account_slot !== Number(accountSlot)) {
    throw new Error(`Account ${accountSlot} manifest is invalid`);
  }
  appendAudit(accountSlot, manifest);
  const committed = commitManifestPrefix(queue, manifest, { interrupted });
  if (result.status !== 0 && !interrupted) {
    throw new Error(
      `Account ${accountSlot} capture exited with ${result.status ?? result.signal}`,
    );
  }
  return interrupted ? 'interrupted' : committed.stop;
}

async function main() {
  reconcilePendingManifest();
  let interrupted = false;
  if (!reconcileOnly) {
    for (const account of accounts) {
      if (requestedStopSignal !== null) {
        interrupted = true;
        break;
      }
      let serverErrors = 0;
      let result = await runAccount(account);
      while (result === 'server_error' && serverErrors < 2) {
        serverErrors += 1;
        result = await runAccount(account);
      }
      if (result === 'interrupted') {
        interrupted = true;
        break;
      }
      if (result === 'complete') break;
    }
  }
  const remaining = readQueue().length;
  console.log(JSON.stringify({
    completed_at: new Date().toISOString(),
    remaining,
    interrupted,
    reconcile_only: reconcileOnly,
  }));
  if (remaining > 0 && !interrupted && !reconcileOnly) process.exitCode = 2;
}

main().catch(error => {
  console.error(error.stack || error.message);
  process.exitCode = 1;
});
