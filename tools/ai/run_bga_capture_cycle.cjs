const fs = require('node:fs');
const path = require('node:path');
const { spawnSync } = require('node:child_process');

const root = path.resolve(__dirname, '../..');
const queuePath = path.resolve(
  root,
  process.env.BGA_CAPTURE_QUEUE
    ?? 'training-games/bga/scheduled-replay-queue.txt',
);
const accounts = ['1', '2', '3'];
const consumedStatuses = new Set([
  'captured',
  'existing',
  'skipped_ruleset',
  'skipped_replay_unavailable',
]);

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

function manifestPath() {
  const name = path.basename(queuePath, path.extname(queuePath))
    .replaceAll(/[^A-Za-z0-9_-]/g, '-');
  return path.join(root, 'training-games/bga', `manifest-${name}.json`);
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
      stop = `unknown error at table ${game.table_id}: ${game.error}`;
      break;
    }
    if (game.status === 'skipped_replay_failed'
        && game.error === 'Terminal game state is missing') {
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
      `[cycle] account=${accountSlot} rotating table ${nextQueue[0]} `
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
  console.log(JSON.stringify({
    completed_at: new Date().toISOString(),
    remaining: readQueue().length,
  }));
} catch (error) {
  console.error(error.stack || error.message);
  process.exitCode = 1;
}
