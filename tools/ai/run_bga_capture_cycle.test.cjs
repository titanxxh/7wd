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

function writeCapture(captureRoot, tableId, packets = [
  { packet_id: 1, move_id: 1, scope: 'table', notifications: [] },
]) {
  fs.writeFileSync(path.join(captureRoot, `${tableId}.json`), JSON.stringify({
    kind: 'seven-wonders-duel-bga-replay',
    schema_version: 1,
    source: { table_id: tableId },
    ruleset: { pantheon: true, agora: true },
    players: [{}, {}],
    result: { victory: 'civilian' },
    replay: {
      viewer_id: 1,
      initial_move_id: 1,
      view_html: '<div id="swd"></div>',
      initial_states: { 1: { me_id: 1 }, 2: { me_id: 2 } },
      packets,
    },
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
  writeCapture(captureRoot, 1001);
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
  writeCapture(captureRoot, 1001);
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

function writeUnknownErrorCapture(file, status, error) {
  fs.writeFileSync(file, String.raw`
const fs = require('node:fs');
const path = require('node:path');
const queue = path.resolve(process.argv[3]);
const captureRoot = path.resolve(process.env.BGA_CAPTURE_OUTPUT_ROOT);
const manifestPath = path.join(captureRoot, 'manifest-scheduled-replay-queue.json');
const counter = process.env.BGA_TEST_COUNTER;
const attempt = (fs.existsSync(counter) ? Number(fs.readFileSync(counter, 'utf8')) : 0) + 1;
fs.writeFileSync(counter, String(attempt));
const tables = fs.readFileSync(queue, 'utf8').split('\n').filter(Boolean);
fs.writeFileSync(manifestPath, JSON.stringify({
  kind: 'seven-wonders-duel-bga-capture-manifest',
  schema_version: 1,
  account_slot: Number(process.env.BGA_ACCOUNT_SLOT),
  input: queue,
  attempt,
  stopped_at: new Date().toISOString(),
  games: [{
    table_id: Number(tables[0]),
    status: ` + JSON.stringify(status) + String.raw`,
    error: ` + JSON.stringify(error) + String.raw`,
  }],
}));
`, { mode: 0o700 });
}

function cycleEnvironment(temporary, captureRoot, queue, fakeCapture, extra = {}) {
  return {
    ...process.env,
    BGA_CAPTURE_OUTPUT_ROOT: captureRoot,
    BGA_CAPTURE_QUEUE: queue,
    BGA_CAPTURE_TOOL: fakeCapture,
    BGA_CAPTURE_UNKNOWN_ERRORS: path.join(temporary, 'unknown-error-tables.json'),
    BGA_TEST_COUNTER: path.join(temporary, 'attempts.txt'),
    ...extra,
  };
}

async function runCycle(environment, args = []) {
  const child = spawn(process.execPath, [CYCLE, ...args], {
    cwd: ROOT,
    env: environment,
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  let stdout = '';
  let stderr = '';
  child.stdout.on('data', chunk => { stdout += chunk; });
  child.stderr.on('data', chunk => { stderr += chunk; });
  const [code] = await once(child, 'close');
  return { code, stdout, stderr };
}

function reconciliationFixture(t, tables) {
  const temporary = fs.mkdtempSync(path.join(os.tmpdir(), 'duel-capture-reconcile-'));
  t.after(() => fs.rmSync(temporary, { recursive: true, force: true }));
  const queue = path.join(temporary, 'scheduled-replay-queue.txt');
  const manifest = path.join(temporary, 'manifest-scheduled-replay-queue.json');
  const env = cycleEnvironment(temporary, temporary, queue, path.join(temporary, 'must-not-run.cjs'));
  fs.writeFileSync(queue, `${tables.join('\n')}\n`, { mode: 0o600 });
  function writeManifest(games, stoppedAt = null) {
    fs.writeFileSync(manifest, JSON.stringify({
      kind: 'seven-wonders-duel-bga-capture-manifest',
      schema_version: 1,
      account_slot: 1,
      input: queue,
      stopped_at: stoppedAt,
      games,
    }), { mode: 0o600 });
  }
  return { temporary, queue, env, writeManifest };
}

test('history outages leave the queue intact for the next scheduled account', async t => {
  const { temporary, queue, env } = reconciliationFixture(t, [1001, 1002]);
  writeCapture(temporary, 1001);
  fs.writeFileSync(env.BGA_CAPTURE_TOOL, String.raw`
const fs = require('node:fs');
const path = require('node:path');
const slot = Number(process.env.BGA_ACCOUNT_SLOT);
const queue = process.argv[3];
fs.appendFileSync(process.env.BGA_TEST_COUNTER, String(slot));
if (slot === 1) process.exit(75);
if (fs.readFileSync(queue, 'utf8') !== '1001\n1002\n') process.exit(1);
fs.writeFileSync(path.join(process.env.BGA_CAPTURE_OUTPUT_ROOT, 'manifest-scheduled-replay-queue.json'), JSON.stringify({
  kind: 'seven-wonders-duel-bga-capture-manifest',
  schema_version: 1,
  account_slot: slot,
  input: queue,
  games: [{ table_id: 1001, status: 'existing' }, { table_id: 1002, status: 'skipped_replay_unavailable' }],
}));
`);
  const { code, stderr } = await runCycle(env);
  assert.equal(code, 0, stderr);
  assert.equal(fs.readFileSync(env.BGA_TEST_COUNTER, 'utf8'), '12');
  assert.equal(fs.readFileSync(queue, 'utf8'), '');
  assert.equal(JSON.parse(fs.readFileSync(`${queue}.review.json`))['1002'].reason, 'unavailable');
  assert.equal(fs.existsSync(env.BGA_CAPTURE_UNKNOWN_ERRORS), false);
});

test('a transient history outage on all three accounts preserves the queue for the next cycle', async t => {
  const { queue, env } = reconciliationFixture(t, [1001, 1002]);
  fs.writeFileSync(env.BGA_CAPTURE_TOOL, `
    const fs = require('node:fs');
    fs.appendFileSync(process.env.BGA_TEST_COUNTER, process.env.BGA_ACCOUNT_SLOT);
    process.exit(75);
  `);
  const result = await runCycle(env);
  assert.equal(result.code, 2, result.stderr);
  assert.equal(fs.readFileSync(env.BGA_TEST_COUNTER, 'utf8'), '123');
  assert.equal(fs.readFileSync(queue, 'utf8'), '1001\n1002\n');
  assert.equal(fs.existsSync(env.BGA_CAPTURE_UNKNOWN_ERRORS), false);
});

test('unexpected exits without a manifest still fail the cycle', async t => {
  const { queue, env } = reconciliationFixture(t, [1001]);
  fs.writeFileSync(env.BGA_CAPTURE_TOOL, 'process.exit(1);');
  const { code, stderr } = await runCycle(env);
  assert.equal(code, 1);
  assert.match(stderr, /Account 1 capture produced no new manifest/);
  assert.equal(fs.readFileSync(queue, 'utf8'), '1001\n');
});

test('empty or malformed replay packets cannot remove a table from the queue', async t => {
  const { temporary, queue, env, writeManifest } = reconciliationFixture(t, [1001, 1002]);
  for (const packets of [[], [{}]]) {
    writeCapture(temporary, 1001, packets);
    for (const status of ['existing', 'captured']) {
      writeManifest([{ table_id: 1001, status }]);
      const { code, stderr } = await runCycle(env, ['--reconcile-only']);
      assert.equal(fs.readFileSync(queue, 'utf8'), '1001\n1002\n');
      assert.equal(code, 1);
      assert.match(stderr, /capture 1001 is not valid locally/);
    }
  }
});

test('incomplete files or missing player views are not reusable captures', t => {
  const { readLocalCapture } = require('./bga_replay_file.cjs');
  const { temporary } = reconciliationFixture(t, [1001]);
  const file = path.join(temporary, '1001.json');
  fs.writeFileSync(file, '{"kind":');
  assert.equal(readLocalCapture(file, 1001), null);
  writeCapture(temporary, 1001);
  const capture = readLocalCapture(file, 1001);
  assert.equal(capture.source.table_id, 1001);
  assert.equal(readLocalCapture(file, 1002), null);
  delete capture.replay.initial_states[2];
  fs.writeFileSync(file, JSON.stringify(capture));
  assert.equal(readLocalCapture(file, 1001), null);
});

test('three timeouts move a table to daily retry without dropping or rescanning it', async t => {
  const temporary = fs.mkdtempSync(path.join(os.tmpdir(), 'duel-capture-unknown-'));
  t.after(() => fs.rmSync(temporary, { recursive: true, force: true }));
  const captureRoot = path.join(temporary, 'captures');
  const queue = path.join(temporary, 'scheduled-replay-queue.txt');
  const fakeCapture = path.join(temporary, 'fake-capture.cjs');
  fs.mkdirSync(captureRoot, { mode: 0o700 });
  fs.writeFileSync(queue, '1001\n', { mode: 0o600 });
  writeUnknownErrorCapture(
    fakeCapture,
    'stopped_unknown_error',
    'page.waitForFunction: Timeout 60000ms exceeded.',
  );

  const env = cycleEnvironment(temporary, captureRoot, queue, fakeCapture, {
    BGA_UNKNOWN_ERROR_LIMIT: '2',
  });
  installTestClock(temporary, env);
  env.BGA_TEST_NOW = '2026-12-29T02:00:00Z';
  for (let cycle = 0; cycle < 2; cycle += 1) {
    const { code, stdout, stderr } = await runCycle(env);
    assert.equal(fs.readFileSync(queue, 'utf8'), '');
    assert.equal(code, 0, stderr);
    assert.deepEqual(JSON.parse(fs.readFileSync(`${queue}.review.json`)), {
      1001: { reason: 'retry', checked: '2026-12-29' },
    });
    assert.equal(fs.readFileSync(env.BGA_TEST_COUNTER, 'utf8'), '3');
    assert.doesNotMatch(stdout, /dropping table/);
    if (cycle === 0) {
      const inbox = path.join(temporary, 'queue-inbox');
      fs.mkdirSync(inbox);
      fs.writeFileSync(path.join(inbox, 'scan.txt'), '1001\n');
    }
  }
  const log = JSON.parse(
    fs.readFileSync(path.join(temporary, 'unknown-error-tables.json'), 'utf8'),
  );
  assert.equal(log.tables['1001'].attempts, Number(fs.readFileSync(env.BGA_TEST_COUNTER)));
  assert.ok(log.tables['1001'].attempts > 2);
  assert.equal(log.tables['1001'].error, 'page.waitForFunction: Timeout 60000ms exceeded.');
  assert.equal(log.tables['1001'].dropped_at, undefined);
});

test('reconciliation keeps skipped tables around validated captures and is repeatable', async t => {
  const { temporary, queue, env, writeManifest } = reconciliationFixture(
    t, [1001, 1002, 1003, 1004, 1005, 1006],
  );
  writeCapture(temporary, 1002);
  writeCapture(temporary, 1004);
  writeManifest([
    { table_id: 1001, status: 'skipped_replay_unavailable' },
    { table_id: 1002, status: 'captured' },
    { table_id: 1003, status: 'skipped_replay_failed', error: 'Terminal game state is missing' },
    { table_id: 1004, status: 'existing' },
    { table_id: 1005, status: 'skipped_ruleset' },
    { table_id: 1006, status: 'skipped_table_info' },
  ]);

  for (let i = 0; i < 2; i += 1) {
    const { code, stderr, stdout } = await runCycle(env, ['--reconcile-only']);
    assert.equal(code, 0, stderr);
    if (i === 0) assert.match(stdout, /recovered=2 remaining=4/);
    assert.equal(fs.readFileSync(queue, 'utf8'), '1001\n1003\n1005\n1006\n');
  }
});

test('a complete pass of unavailable replays leaves work pending without looping', async t => {
  const temporary = fs.mkdtempSync(path.join(os.tmpdir(), 'duel-capture-unavailable-'));
  t.after(() => fs.rmSync(temporary, { recursive: true, force: true }));
  const queue = path.join(temporary, 'scheduled-replay-queue.txt');
  const fakeCapture = path.join(temporary, 'fake-capture.cjs');
  fs.writeFileSync(queue, '1001\n', { mode: 0o600 });
  writeUnknownErrorCapture(fakeCapture, 'skipped_replay_unavailable', 'unavailable');
  const env = cycleEnvironment(temporary, temporary, queue, fakeCapture);

  installTestClock(temporary, env);
  env.BGA_TEST_NOW = '2026-12-29T15:59:59Z';
  const { code, stdout, stderr } = await runCycle(env);
  assert.equal(fs.readFileSync(queue, 'utf8'), '');
  assert.equal(code, 0, stderr);
  assert.match(stdout, /"review":1/);
  assert.equal(JSON.parse(fs.readFileSync(`${queue}.review.json`))['1001'].reason, 'unavailable');
  env.BGA_TEST_NOW = '2026-12-29T16:00:00Z';
  fs.writeFileSync(env.BGA_CAPTURE_TOOL, String.raw`
const fs = require('node:fs');
const path = require('node:path');
const input = process.argv[3];
if (fs.readFileSync(input, 'utf8') !== '1001\n' || process.env.BGA_STOP_ON_UNKNOWN_ERROR !== '0') process.exit(1);
fs.copyFileSync(input + '.fixture', path.join(process.env.BGA_CAPTURE_OUTPUT_ROOT, '1001.json'));
fs.writeFileSync(path.join(process.env.BGA_CAPTURE_OUTPUT_ROOT, 'manifest-scheduled-replay-queue-txt-daily.json'), JSON.stringify({
  kind: 'seven-wonders-duel-bga-capture-manifest', schema_version: 1, account_slot: 1,
  input, games: [{ table_id: 1001, status: 'captured' }],
}));
`);
  writeCapture(temporary, 1001);
  fs.renameSync(path.join(temporary, '1001.json'), `${queue}.daily.txt.fixture`);
  const resumed = await runCycle(env);
  assert.equal(resumed.code, 0, resumed.stderr);
  assert.deepEqual(JSON.parse(fs.readFileSync(`${queue}.review.json`)), {});
  assert.equal(fs.readFileSync(env.BGA_TEST_COUNTER, 'utf8'), '1');
});

test('reconciliation of a partial manifest preserves the stop table and untouched suffix', async t => {
  const { temporary, queue, env, writeManifest } = reconciliationFixture(
    t, [1001, 1002, 1003, 1004, 1005],
  );
  writeCapture(temporary, 1001);
  writeCapture(temporary, 1003);
  writeManifest([
    { table_id: 1001, status: 'existing' },
    { table_id: 1002, status: 'skipped_replay_failed', error: 'Terminal game state is missing' },
    { table_id: 1003, status: 'captured' },
    { table_id: 1004, status: 'stopped_unknown_error', error: 'Interrupted' },
  ]);

  const { code, stdout, stderr } = await runCycle(env, ['--reconcile-only']);
  assert.equal(code, 0, stderr);
  assert.match(stdout, /recovered=2 remaining=3/);
  assert.equal(fs.readFileSync(queue, 'utf8'), '1004\n1005\n1002\n');
  assert.equal(fs.existsSync(env.BGA_CAPTURE_UNKNOWN_ERRORS), false);
});

test('strict recapture still fails closed on a tolerated skip', async t => {
  const temporary = fs.mkdtempSync(path.join(os.tmpdir(), 'duel-capture-strict-'));
  t.after(() => fs.rmSync(temporary, { recursive: true, force: true }));
  const captureRoot = path.join(temporary, 'captures');
  const queue = path.join(temporary, 'scheduled-replay-queue.txt');
  const fakeCapture = path.join(temporary, 'fake-capture.cjs');
  fs.mkdirSync(captureRoot, { mode: 0o700 });
  fs.writeFileSync(queue, '1001\n1002\n', { mode: 0o600 });
  writeUnknownErrorCapture(
    fakeCapture,
    'skipped_replay_failed',
    'Terminal game state is missing',
  );

  const env = cycleEnvironment(temporary, captureRoot, queue, fakeCapture, {
    BGA_STRICT_RECAPTURE: '1',
  });
  for (const args of [[], ['--reconcile-only']]) {
    const { code, stderr } = await runCycle(env, args);
    assert.equal(code, 1);
    assert.match(stderr, /unknown error at table 1001: Terminal game state is missing/);
    assert.equal(fs.readFileSync(queue, 'utf8'), '1001\n1002\n');
  }
  assert.equal(
    fs.existsSync(path.join(temporary, 'unknown-error-tables.json')),
    false,
  );
});

test('a network error rotates the table and only increments network failures', async t => {
  const temporary = fs.mkdtempSync(path.join(os.tmpdir(), 'duel-capture-network-'));
  t.after(() => fs.rmSync(temporary, { recursive: true, force: true }));
  const captureRoot = path.join(temporary, 'captures');
  const queue = path.join(temporary, 'scheduled-replay-queue.txt');
  const fakeCapture = path.join(temporary, 'fake-capture.cjs');
  fs.mkdirSync(captureRoot, { mode: 0o700 });
  const tables = Array.from({ length: 10 }, (_, index) => String(index + 1001));
  fs.writeFileSync(queue, `${tables.join('\n')}\n`, { mode: 0o600 });
  writeUnknownErrorCapture(
    fakeCapture,
    'stopped_unknown_error',
    'page.goto: net::ERR_CONNECTION_CLOSED at https://boardgamearena.com/archive/replay/1/',
  );

  const env = cycleEnvironment(temporary, captureRoot, queue, fakeCapture);
  const { code, stdout, stderr } = await runCycle(env);

  assert.equal(code, 2, `cycle exited ${code}; stdout=${stdout}; stderr=${stderr}`);
  const attempts = Number(fs.readFileSync(env.BGA_TEST_COUNTER));
  assert.ok(attempts > 0 && attempts < tables.length);
  assert.deepEqual(
    fs.readFileSync(queue, 'utf8').trim().split('\n'),
    [...tables.slice(attempts), ...tables.slice(0, attempts)],
  );
  assert.match(stdout, /rotating table 1001 to queue tail after network error \(not counted\)/);
  assert.doesNotMatch(stdout, /dropping table/);
  const log = JSON.parse(
    fs.readFileSync(path.join(temporary, 'unknown-error-tables.json'), 'utf8'),
  );
  assert.deepEqual(Object.keys(log.tables), tables.slice(0, attempts));
  for (const entry of Object.values(log.tables)) {
    assert.equal(entry.attempts, 0);
    assert.equal(entry.dropped_at, undefined);
    assert.equal(entry.network_failures, 1);
  }
});

function installTestClock(temporary, env) {
  const clock = path.join(temporary, 'clock.cjs');
  fs.writeFileSync(clock, `
    const OriginalDate = Date;
    global.Date = class extends OriginalDate {
      constructor(...args) { super(...(args.length ? args : [process.env.BGA_TEST_NOW])); }
      static now() { return OriginalDate.parse(process.env.BGA_TEST_NOW); }
    };
  `);
  env.TZ = 'UTC';
  env.NODE_OPTIONS = `--require="${clock}"`;
}

test('a limited first account leaves the same table for the next account', async t => {
  const { temporary, queue, env } = reconciliationFixture(t, [1001]);
  writeCapture(temporary, 1001);
  fs.writeFileSync(env.BGA_CAPTURE_TOOL, String.raw`
const fs = require('node:fs');
const path = require('node:path');
const slot = Number(process.env.BGA_ACCOUNT_SLOT);
const queue = process.argv[3];
fs.appendFileSync(process.env.BGA_TEST_COUNTER, String(slot));
fs.writeFileSync(path.join(process.env.BGA_CAPTURE_OUTPUT_ROOT, 'manifest-scheduled-replay-queue.json'), JSON.stringify({
  kind: 'seven-wonders-duel-bga-capture-manifest',
  schema_version: 1,
  account_slot: slot,
  input: queue,
  stopped_at: new Date().toISOString(),
  games: [{ table_id: 1001, status: slot === 1 ? 'stopped_replay_limit' : 'captured' }],
}));
`);
  const { code, stdout, stderr } = await runCycle(env);
  assert.equal(code, 0, stderr);
  assert.equal(fs.readFileSync(env.BGA_TEST_COUNTER, 'utf8'), '12');
  assert.equal(fs.readFileSync(queue, 'utf8'), '');
  assert.doesNotMatch(stdout, /"stop":"replay_limit"/);
  const { pausedUntil } = require('./bga_replay_limit.cjs');
  assert.ok(pausedUntil(temporary));
  assert.equal(pausedUntil(temporary, 2), null);
});

test('each account tries the blocked table and resumes next Singapore day', async t => {
  const { temporary, queue, env } = reconciliationFixture(t, [1001, 1002, 1003]);
  installTestClock(temporary, env);
  for (const id of [1001, 1002, 1003]) writeCapture(temporary, id);
  fs.writeFileSync(env.BGA_CAPTURE_TOOL, String.raw`
const fs = require('node:fs');
const path = require('node:path');
const queue = process.argv[3];
const slot = Number(process.env.BGA_ACCOUNT_SLOT);
const tables = fs.readFileSync(queue, 'utf8').trim().split('\n').map(Number);
fs.appendFileSync(process.env.BGA_TEST_COUNTER, slot + '/' + tables[0] + '\n');
const stopped = Date.now() < Date.parse('2026-12-31T16:00:00Z');
fs.writeFileSync(path.join(process.env.BGA_CAPTURE_OUTPUT_ROOT, 'manifest-scheduled-replay-queue.json'), JSON.stringify({
  kind: 'seven-wonders-duel-bga-capture-manifest',
  schema_version: 1,
  account_slot: slot,
  input: queue,
  stopped_at: stopped ? new Date().toISOString() : null,
  games: stopped
    ? [...(slot === 1 ? [{ table_id: 1001, status: 'captured' }] : []),
       { table_id: 1002, status: 'stopped_replay_limit' }]
    : tables.map(table_id => ({ table_id, status: 'existing' })),
}));
`);
  env.BGA_TEST_NOW = '2026-12-31T01:00:00Z';
  const first = await runCycle(env);
  assert.equal(fs.readFileSync(env.BGA_TEST_COUNTER, 'utf8'), '1/1001\n2/1002\n3/1002\n');
  assert.equal(first.code, 0, first.stderr);
  assert.match(first.stdout, /2027-01-01/);
  assert.equal(fs.readFileSync(queue, 'utf8'), '1002\n1003\n');
  assert.equal(fs.existsSync(env.BGA_CAPTURE_UNKNOWN_ERRORS), false);

  env.BGA_TEST_NOW = '2026-12-31T15:59:59Z';
  const paused = await runCycle(env);
  assert.equal(paused.code, 0, paused.stderr);
  assert.match(paused.stdout, /2027-01-01/);
  assert.equal(fs.readFileSync(env.BGA_TEST_COUNTER, 'utf8'), '1/1001\n2/1002\n3/1002\n');
  assert.equal(fs.readFileSync(queue, 'utf8'), '1002\n1003\n');

  env.BGA_TEST_NOW = '2026-12-31T16:00:00Z';
  const resumed = await runCycle(env);
  assert.equal(resumed.code, 0, resumed.stderr);
  assert.equal(fs.readFileSync(env.BGA_TEST_COUNTER, 'utf8'), '1/1001\n2/1002\n3/1002\n1/1002\n');
  assert.equal(fs.readFileSync(queue, 'utf8'), '');
});

test('recovering a limit manifest respects its original day without extending the pause', async t => {
  const { temporary, queue, env, writeManifest } = reconciliationFixture(t, [1001]);
  installTestClock(temporary, env);
  writeManifest([{ table_id: 1001, status: 'stopped_replay_limit' }], '2026-12-16T12:00:00Z');
  writeUnknownErrorCapture(env.BGA_CAPTURE_TOOL, 'stopped_replay_limit', 'You have reached a limit (replay)');
  env.BGA_TEST_NOW = '2026-12-16T15:59:59Z';
  const paused = await runCycle(env);
  assert.equal(paused.code, 0, paused.stderr);
  assert.equal(fs.readFileSync(env.BGA_TEST_COUNTER, 'utf8'), '2');
  assert.doesNotMatch(paused.stdout, /account=1 remaining=/);
  assert.match(paused.stdout, /"resume_on":"2026-12-17"/);
  assert.equal(fs.statSync(path.join(temporary, 'replay-limit-1.json')).mode & 0o777, 0o600);

  env.BGA_TEST_NOW = '2026-12-16T16:00:00Z';
  const resumed = await runCycle(env);
  assert.equal(resumed.code, 0, resumed.stderr);
  assert.equal(fs.readFileSync(env.BGA_TEST_COUNTER, 'utf8'), '5');
  assert.match(resumed.stdout, /"resume_on":"2026-12-18"/);
  assert.equal(fs.readFileSync(queue, 'utf8'), '1001\n');
  assert.equal(fs.existsSync(env.BGA_CAPTURE_UNKNOWN_ERRORS), false);
});

test('queue inbox files are merged onto the queue tail before capturing', async t => {
  const temporary = fs.mkdtempSync(path.join(os.tmpdir(), 'duel-capture-inbox-'));
  t.after(() => fs.rmSync(temporary, { recursive: true, force: true }));
  const captureRoot = path.join(temporary, 'captures');
  const queue = path.join(temporary, 'scheduled-replay-queue.txt');
  const inbox = path.join(temporary, 'queue-inbox');
  const fakeCapture = path.join(temporary, 'fake-capture.cjs');
  fs.mkdirSync(captureRoot, { mode: 0o700 });
  fs.mkdirSync(inbox, { mode: 0o700 });
  fs.writeFileSync(queue, '1001\n', { mode: 0o600 });
  fs.writeFileSync(path.join(inbox, 'a.txt'), '1002\n1001\n');
  const incremental = 'alltime-elo-top100-incremental-20261221021319253.txt';
  fs.writeFileSync(path.join(inbox, incremental), '1003\n1002\n');
  fs.writeFileSync(path.join(inbox, 'c.txt.tmp'), '1004\n');
  writeUnknownErrorCapture(
    fakeCapture,
    'stopped_replay_limit',
    'You have reached a limit (replay)',
  );

  const { code, stdout, stderr } = await runCycle(
    cycleEnvironment(temporary, captureRoot, queue, fakeCapture),
  );

  assert.equal(code, 0, `cycle exited ${code}; stdout=${stdout}; stderr=${stderr}`);
  assert.equal(fs.readFileSync(path.join(temporary, 'attempts.txt'), 'utf8'), '3');
  assert.equal(fs.readFileSync(queue, 'utf8'), '1001\n1002\n1003\n');
  assert.deepEqual(fs.readdirSync(inbox), ['c.txt.tmp']);
  assert.match(stdout, /merged 2 tables from 2 inbox files/);
  const counts = JSON.parse(stdout.match(/^\[cycle\] inbox additions: (.*)$/m)[1]);
  assert.deepEqual(counts, { 'a.txt': 1, [incremental]: 1 });
});

test('an invalid queue inbox is refused before the queue changes', async t => {
  const temporary = fs.mkdtempSync(path.join(os.tmpdir(), 'duel-capture-bad-inbox-'));
  t.after(() => fs.rmSync(temporary, { recursive: true, force: true }));
  const captureRoot = path.join(temporary, 'captures');
  const queue = path.join(temporary, 'scheduled-replay-queue.txt');
  const inbox = path.join(temporary, 'queue-inbox');
  fs.mkdirSync(captureRoot, { mode: 0o700 });
  fs.mkdirSync(inbox, { mode: 0o700 });
  fs.writeFileSync(queue, '1001\n', { mode: 0o600 });
  fs.writeFileSync(path.join(inbox, 'bad.txt'), '1002\nnot-a-table\n');

  const { code, stdout, stderr } = await runCycle(cycleEnvironment(
    temporary,
    captureRoot,
    queue,
    path.join(temporary, 'unused-capture.cjs'),
  ));

  assert.equal(code, 1);
  assert.match(stderr, /Queue inbox bad\.txt is invalid/);
  assert.doesNotMatch(stdout, /inbox additions/);
  assert.equal(fs.readFileSync(queue, 'utf8'), '1001\n');
  assert.deepEqual(fs.readdirSync(inbox), ['bad.txt']);
});
