const assert = require('node:assert/strict');
const { spawn } = require('node:child_process');
const { once } = require('node:events');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const test = require('node:test');

const ROOT = path.resolve(__dirname, '../..');
const CYCLE = path.join(ROOT, 'tools/ai/run_bga_capture_cycle.cjs');

async function waitForFile(file, timeoutMs = 2000) {
  const deadline = Date.now() + timeoutMs;
  while (!fs.existsSync(file)) {
    if (Date.now() >= deadline) throw new Error(`Timed out waiting for ${file}`);
    await new Promise(resolve => setTimeout(resolve, 10));
  }
}

function writeValidCapture(captureRoot, tableId) {
  fs.writeFileSync(path.join(captureRoot, `${tableId}.json`), JSON.stringify({
    kind: 'seven-wonders-duel-bga-replay',
    source: { table_id: tableId },
    ruleset: { pantheon: true, agora: true },
    players: [{}, {}],
    replay: { packets: [] },
  }), { mode: 0o600 });
}

test('SIGTERM commits the child manifest before the capture cycle exits', async t => {
  const temporary = fs.mkdtempSync(path.join(os.tmpdir(), 'duel-capture-cycle-'));
  t.after(() => fs.rmSync(temporary, { recursive: true, force: true }));
  const captureRoot = path.join(temporary, 'captures');
  const queue = path.join(temporary, 'scheduled-replay-queue.txt');
  const ready = path.join(temporary, 'ready');
  const fakeCapture = path.join(temporary, 'fake-capture.cjs');
  fs.mkdirSync(captureRoot, { mode: 0o700 });
  fs.writeFileSync(queue, '1001\n1002\n', { mode: 0o600 });
  fs.writeFileSync(fakeCapture, String.raw`
const fs = require('node:fs');
const path = require('node:path');
const queue = path.resolve(process.argv[3]);
const captureRoot = path.resolve(process.env.BGA_CAPTURE_OUTPUT_ROOT);
const manifestPath = path.join(captureRoot, 'manifest-scheduled-replay-queue.json');
const replayPath = path.join(captureRoot, '1001.json');
const manifest = {
  kind: 'seven-wonders-duel-bga-capture-manifest',
  schema_version: 1,
  account_slot: 1,
  input: queue,
  stopped_at: null,
  games: [{ table_id: 1001, status: 'captured', output: replayPath }],
};
fs.writeFileSync(replayPath, JSON.stringify({
  kind: 'seven-wonders-duel-bga-replay',
  source: { table_id: 1001 },
  ruleset: { pantheon: true, agora: true },
  players: [{}, {}],
  replay: { packets: [] },
}));
fs.writeFileSync(manifestPath, JSON.stringify(manifest));
fs.writeFileSync(process.env.BGA_TEST_READY, 'ready');
let stopping = false;
process.on('SIGTERM', () => {
  if (stopping) return;
  stopping = true;
  manifest.games.push({
    table_id: 1002,
    status: 'stopped_unknown_error',
    error: 'browserContext.newPage: Target page, context or browser has been closed',
  });
  manifest.stopped_at = new Date().toISOString();
  fs.writeFileSync(manifestPath, JSON.stringify(manifest));
  setTimeout(() => process.exit(0), 25);
});
setInterval(() => {}, 1000);
`, { mode: 0o700 });

  const child = spawn(process.execPath, [CYCLE], {
    cwd: ROOT,
    detached: true,
    env: {
      ...process.env,
      BGA_CAPTURE_OUTPUT_ROOT: captureRoot,
      BGA_CAPTURE_QUEUE: queue,
      BGA_CAPTURE_TOOL: fakeCapture,
      BGA_TEST_READY: ready,
    },
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  let stdout = '';
  let stderr = '';
  child.stdout.on('data', chunk => { stdout += chunk; });
  child.stderr.on('data', chunk => { stderr += chunk; });
  try {
    await waitForFile(ready);
    process.kill(-child.pid, 'SIGTERM');
    const [code, signal] = await once(child, 'close');
    assert.equal(signal, null, `cycle died from ${signal}; stdout=${stdout}; stderr=${stderr}`);
    assert.equal(code, 0, `cycle exited ${code}; stdout=${stdout}; stderr=${stderr}`);
    assert.equal(fs.readFileSync(queue, 'utf8'), '1002\n');
  } finally {
    try {
      process.kill(-child.pid, 'SIGKILL');
    } catch (error) {
      if (error.code !== 'ESRCH') throw error;
    }
  }
});

test('reconcile-only consumes a valid captured prefix without launching capture', async t => {
  const temporary = fs.mkdtempSync(path.join(os.tmpdir(), 'duel-capture-reconcile-'));
  t.after(() => fs.rmSync(temporary, { recursive: true, force: true }));
  const captureRoot = path.join(temporary, 'captures');
  const queue = path.join(temporary, 'scheduled-replay-queue.txt');
  const manifest = path.join(captureRoot, 'manifest-scheduled-replay-queue.json');
  fs.mkdirSync(captureRoot, { mode: 0o700 });
  fs.writeFileSync(queue, '1001\n1002\n', { mode: 0o600 });
  writeValidCapture(captureRoot, 1001);
  fs.writeFileSync(manifest, JSON.stringify({
    kind: 'seven-wonders-duel-bga-capture-manifest',
    schema_version: 1,
    account_slot: 1,
    input: queue,
    games: [
      { table_id: 1001, status: 'captured' },
      {
        table_id: 1002,
        status: 'stopped_unknown_error',
        error: 'browserContext.newPage: Target page, context or browser has been closed',
      },
    ],
  }), { mode: 0o600 });

  const child = spawn(process.execPath, [CYCLE, '--reconcile-only'], {
    cwd: ROOT,
    env: {
      ...process.env,
      BGA_CAPTURE_OUTPUT_ROOT: captureRoot,
      BGA_CAPTURE_QUEUE: queue,
      BGA_CAPTURE_TOOL: path.join(temporary, 'must-not-run.cjs'),
    },
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  let stdout = '';
  let stderr = '';
  child.stdout.on('data', chunk => { stdout += chunk; });
  child.stderr.on('data', chunk => { stderr += chunk; });
  const [code, signal] = await once(child, 'close');
  assert.equal(signal, null);
  assert.equal(code, 0, stderr);
  assert.match(stdout, /recovered=1 remaining=1/);
  assert.match(stdout, /"reconcile_only":true/);
  assert.equal(fs.readFileSync(queue, 'utf8'), '1002\n');
});

test('reconcile-only preserves the queue when local capture evidence is invalid', async t => {
  const temporary = fs.mkdtempSync(path.join(os.tmpdir(), 'duel-capture-invalid-'));
  t.after(() => fs.rmSync(temporary, { recursive: true, force: true }));
  const captureRoot = path.join(temporary, 'captures');
  const queue = path.join(temporary, 'scheduled-replay-queue.txt');
  const manifest = path.join(captureRoot, 'manifest-scheduled-replay-queue.json');
  fs.mkdirSync(captureRoot, { mode: 0o700 });
  fs.writeFileSync(queue, '1001\n1002\n', { mode: 0o600 });
  fs.writeFileSync(manifest, JSON.stringify({
    kind: 'seven-wonders-duel-bga-capture-manifest',
    schema_version: 1,
    account_slot: 1,
    input: queue,
    games: [{ table_id: 1001, status: 'captured' }],
  }), { mode: 0o600 });

  const child = spawn(process.execPath, [CYCLE, '--reconcile-only'], {
    cwd: ROOT,
    env: {
      ...process.env,
      BGA_CAPTURE_OUTPUT_ROOT: captureRoot,
      BGA_CAPTURE_QUEUE: queue,
    },
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  let stderr = '';
  child.stderr.on('data', chunk => { stderr += chunk; });
  const [code, signal] = await once(child, 'close');
  assert.equal(signal, null);
  assert.equal(code, 1);
  assert.match(stderr, /capture 1001 is not valid locally/);
  assert.equal(fs.readFileSync(queue, 'utf8'), '1001\n1002\n');
});
