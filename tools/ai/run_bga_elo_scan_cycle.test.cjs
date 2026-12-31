const assert = require('node:assert/strict');
const { spawn } = require('node:child_process');
const { once } = require('node:events');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const test = require('node:test');

const {
  ceilUtcDay,
  latestCompletedWindow,
  pendingPlan,
  planScan,
  selectQueueTargets,
  snapshotSlug,
} = require('./run_bga_elo_scan_cycle.cjs');

const ROOT = path.resolve(__dirname, '../..');
const CYCLE = path.join(ROOT, 'tools/ai/run_bga_elo_scan_cycle.cjs');
const DAY = 24 * 60 * 60 * 1000;
const SUMMARY_KIND = 'bga-sevenwondersduel-alltime-elo-top100-metadata';
const GAMES_HEADER = 'table_id,player_1_id,player_1_elo_before,player_2_id,'
  + 'player_2_elo_before,victory_type,game_end_status,finished_at,capture_success,ranked';

function temporaryRoot(t, prefix) {
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), prefix));
  t.after(() => fs.rmSync(directory, { recursive: true, force: true }));
  return directory;
}

function gamesCsv(rows) {
  const lines = rows.map(row => [
    row.table_id, 11, 1900, 22, 1950, 'unknown',
    row.game_end_status, row.finished_at, 'pending', 'no',
  ].join(','));
  return `${[GAMES_HEADER, ...lines].join('\n')}\n`;
}

function writeSnapshot(directory, { from, to, rows = [], plan = false, complete = true }) {
  fs.mkdirSync(directory, { recursive: true });
  if (plan) {
    fs.writeFileSync(path.join(directory, 'scan-plan.json'), JSON.stringify({ from, to, top: 100 }));
  }
  if (!complete) return;
  fs.writeFileSync(path.join(directory, 'games.csv'), gamesCsv(rows));
  fs.writeFileSync(
    path.join(directory, 'capture-targets-elo-gt-1800.txt'),
    rows.map(row => `${row.table_id}\n`).join(''),
  );
  fs.writeFileSync(
    path.join(directory, 'summary.json'),
    JSON.stringify({ kind: SUMMARY_KIND, from, to, completed_at: to }),
  );
}

function writeFakeScanTool(file) {
  fs.writeFileSync(file, String.raw`
const fs = require('node:fs');
const path = require('node:path');
const args = process.argv.slice(2);
const option = name => args[args.indexOf(name) + 1];
fs.writeFileSync(process.env.BGA_TEST_SCAN_ARGS, JSON.stringify(args));
if (process.env.BGA_TEST_SCAN_CALLS) {
  fs.appendFileSync(process.env.BGA_TEST_SCAN_CALLS, JSON.stringify(args) + '\n');
}
const rows = JSON.parse(fs.readFileSync(process.env.BGA_TEST_SCAN_FIXTURE, 'utf8'));
const out = option('--out');
const header = 'table_id,player_1_id,player_1_elo_before,player_2_id,player_2_elo_before,'
  + 'victory_type,game_end_status,finished_at,capture_success,ranked';
const lines = rows.map(row => [row.table_id, 11, 1900, 22, 1950, 'unknown',
  row.game_end_status, row.finished_at, 'pending', 'no'].join(','));
fs.mkdirSync(out, { recursive: true });
fs.writeFileSync(path.join(out, 'games.csv'), [header, ...lines].join('\n') + '\n');
fs.writeFileSync(path.join(out, 'capture-targets-elo-gt-1800.txt'),
  rows.map(row => row.table_id + '\n').join(''));
fs.writeFileSync(path.join(out, 'summary.json'), JSON.stringify({
  kind: 'bga-sevenwondersduel-alltime-elo-top100-metadata',
  from: option('--from'),
  to: option('--to'),
  completed_at: new Date().toISOString(),
  table_info_errors: Number(process.env.BGA_TEST_TABLE_ERRORS ?? 0),
}));
`, { mode: 0o700 });
}

function scanEnvironment(directory, extra = {}) {
  const captureRoot = path.join(directory, 'captures');
  fs.mkdirSync(captureRoot, { recursive: true });
  const queue = path.join(captureRoot, 'scheduled-replay-queue.txt');
  fs.writeFileSync(queue, '');
  const environment = {
    ...process.env,
    BGA_ELO_SNAPSHOT_ROOT: path.join(directory, 'snapshots'),
    BGA_ELO_SCAN_TOOL: path.join(directory, 'fake-scan.cjs'),
    BGA_CAPTURE_OUTPUT_ROOT: captureRoot,
    BGA_CAPTURE_QUEUE: queue,
    BGA_TEST_SCAN_ARGS: path.join(directory, 'scan-args.json'),
    BGA_TEST_SCAN_FIXTURE: path.join(directory, 'fixture.json'),
    ...extra,
  };
  writeFakeScanTool(environment.BGA_ELO_SCAN_TOOL);
  return environment;
}

async function runCycle(environment, ...args) {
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

test('a scan is due once the interval has passed since the last window', () => {
  const lastTo = new Date('2026-09-10T14:09:21.000Z');
  const early = planScan({
    lastTo,
    now: new Date('2026-10-08T20:00:00.000Z'),
    intervalDays: 28,
  });
  assert.equal(early.due, false);
  assert.equal(ceilUtcDay(early.nextDueAt).toISOString(), '2026-10-09T00:00:00.000Z');

  const due = planScan({
    lastTo,
    now: new Date('2026-10-09T03:30:00.000Z'),
    intervalDays: 28,
  });
  assert.equal(due.due, true);
  assert.equal(due.from.toISOString(), '2026-09-10T14:09:21.000Z');
  assert.equal(due.to.toISOString(), '2026-10-09T00:00:00.000Z');
});

test('the first scan covers one interval ending at the start of the UTC day', () => {
  const plan = planScan({
    lastTo: null,
    now: new Date('2026-10-09T03:30:00.000Z'),
    intervalDays: 28,
  });
  assert.equal(plan.due, true);
  assert.equal(plan.from.toISOString(), '2026-09-11T00:00:00.000Z');
  assert.equal(plan.to.toISOString(), '2026-10-09T00:00:00.000Z');
});

test('only completed snapshot summaries define the last window', t => {
  const snapshots = temporaryRoot(t, 'duel-elo-snapshots-');
  writeSnapshot(path.join(snapshots, 'alltime-elo-top100-1y'), {
    from: '2025-07-24T00:00:00.000Z',
    to: '2026-07-24T04:15:07.494Z',
  });
  writeSnapshot(path.join(snapshots, 'alltime-elo-top100-20260724-20260910'), {
    from: '2026-07-24T00:00:00.000Z',
    to: '2026-09-10T14:09:21.000Z',
  });
  writeSnapshot(path.join(snapshots, 'alltime-elo-top100-unfinished'), {
    from: '2026-09-10T14:09:21.000Z',
    to: '2027-01-01T00:00:00.000Z',
    plan: true,
    complete: false,
  });
  const foreign = path.join(snapshots, 'alltime-elo-top100-foreign');
  fs.mkdirSync(foreign);
  fs.writeFileSync(path.join(foreign, 'summary.json'), JSON.stringify({
    kind: 'something-else',
    from: '2026-09-10T00:00:00.000Z',
    to: '2027-01-01T00:00:00.000Z',
    completed_at: '2027-01-01T00:00:00.000Z',
  }));

  assert.equal(latestCompletedWindow(snapshots).toISOString(), '2026-09-10T14:09:21.000Z');
  assert.equal(latestCompletedWindow(path.join(snapshots, 'missing')), null);
});

test('an interrupted window is resumed instead of replanned', t => {
  const snapshots = temporaryRoot(t, 'duel-elo-pending-');
  const from = '2026-09-10T14:09:21.000Z';
  const directory = path.join(snapshots, 'alltime-elo-top100-interrupted');
  writeSnapshot(directory, { from, to: '2026-10-09T00:00:00.000Z', plan: true, complete: false });

  const resumed = pendingPlan(snapshots, new Date(from), 100);
  assert.equal(resumed.directory, directory);
  assert.equal(resumed.to.toISOString(), '2026-10-09T00:00:00.000Z');
  assert.equal(pendingPlan(snapshots, new Date('2026-09-11T00:00:00.000Z'), 100), null);
  assert.equal(pendingPlan(snapshots, new Date(from), 50), null);

  writeSnapshot(directory, { from, to: '2026-10-09T00:00:00.000Z', plan: true });
  assert.equal(pendingPlan(snapshots, new Date(from), 100), null);
});

test('queued targets skip what cannot or need not be captured, oldest first', () => {
  const now = new Date('2026-10-09T03:30:00.000Z');
  const rows = [
    { table_id: '1', game_end_status: 'normal_end', finished_at: '2026-09-20T10:00:00.000Z' },
    { table_id: '2', game_end_status: 'normal_end', finished_at: '2026-09-12T10:00:00.000Z' },
    { table_id: '3', game_end_status: 'concession', finished_at: '2026-09-25T10:00:00.000Z' },
    { table_id: '4', game_end_status: 'normal_end', finished_at: '2026-09-01T10:00:00.000Z' },
    { table_id: '5', game_end_status: 'normal_end', finished_at: '2026-09-22T10:00:00.000Z' },
    { table_id: '6', game_end_status: 'normal_end', finished_at: '2026-09-23T10:00:00.000Z' },
  ];
  const context = {
    now,
    retentionDays: 35,
    captured: new Set(['5']),
    queued: new Set(['6']),
  };

  const { tables, counts } = selectQueueTargets(rows, ['1', '2', '3', '4', '5', '6'], context);

  assert.deepEqual(tables, ['2', '1']);
  assert.deepEqual(counts, {
    targets: 6,
    not_normal_end: 1,
    expired: 1,
    captured: 1,
    queued: 1,
    enqueued: 2,
  });
  assert.throws(() => selectQueueTargets(rows, ['7'], context), /missing from games\.csv/);
});

test('a run before the interval elapses launches no scan', async t => {
  const directory = temporaryRoot(t, 'duel-elo-scan-idle-');
  const environment = scanEnvironment(directory);
  writeSnapshot(path.join(environment.BGA_ELO_SNAPSHOT_ROOT, 'alltime-elo-top100-recent'), {
    from: new Date(Date.now() - 20 * DAY).toISOString(),
    to: new Date(Date.now() - DAY).toISOString(),
  });

  const { code, stdout, stderr } = await runCycle(environment);

  assert.equal(code, 0, `stdout=${stdout}; stderr=${stderr}`);
  assert.match(stdout, /"due":false/);
  assert.equal(fs.existsSync(environment.BGA_TEST_SCAN_ARGS), false);
  assert.equal(
    fs.existsSync(path.join(environment.BGA_CAPTURE_OUTPUT_ROOT, 'queue-inbox')),
    false,
  );
});

test('each incremental run catches up, overlaps recent history, and stages only new tables', async t => {
  const directory = temporaryRoot(t, 'duel-elo-scan-incremental-');
  const environment = scanEnvironment(directory);
  const snapshotRoot = environment.BGA_ELO_SNAPSHOT_ROOT;
  const lastTo = Date.now() - 10 * DAY;
  writeSnapshot(path.join(snapshotRoot, 'alltime-elo-top100-periodic'), {
    from: new Date(lastTo - 28 * DAY).toISOString(),
    to: new Date(lastTo).toISOString(),
  });
  const finished = new Date(Date.now() - DAY / 2).toISOString();
  fs.writeFileSync(environment.BGA_TEST_SCAN_FIXTURE, JSON.stringify([
    { table_id: '301', game_end_status: 'normal_end', finished_at: finished },
    { table_id: '302', game_end_status: 'normal_end', finished_at: finished },
    { table_id: '303', game_end_status: 'normal_end', finished_at: finished },
    { table_id: '304', game_end_status: 'concession', finished_at: finished },
    { table_id: '305', game_end_status: 'normal_end', finished_at: finished },
  ]));
  fs.writeFileSync(`${environment.BGA_CAPTURE_QUEUE}.review.json`, JSON.stringify({
    305: { reason: 'retry', checked: '2026-12-29' },
  }));
  fs.writeFileSync(environment.BGA_CAPTURE_QUEUE, '302\n');
  fs.writeFileSync(path.join(environment.BGA_CAPTURE_OUTPUT_ROOT, '303.json'), '{}');
  const inbox = path.join(environment.BGA_CAPTURE_OUTPUT_ROOT, 'queue-inbox');
  const first = await runCycle(environment, '--incremental');
  assert.equal(first.code, 0, first.stderr);
  const firstArgs = JSON.parse(fs.readFileSync(environment.BGA_TEST_SCAN_ARGS));
  const afterFlag = (args, flag) => args[args.indexOf(flag) + 1];
  assert.equal(afterFlag(firstArgs, '--from'), new Date(lastTo - 2 * DAY).toISOString());
  const [file] = fs.readdirSync(inbox);
  assert.equal(fs.readFileSync(path.join(inbox, file), 'utf8'), '301\n');
  assert.equal(latestCompletedWindow(snapshotRoot).getTime(), lastTo);

  const second = await runCycle({ ...environment, BGA_TEST_TABLE_ERRORS: '1' }, '--incremental');
  assert.equal(second.code, 0, second.stderr);
  assert.match(second.stderr, /metadata scan incomplete/);
  const secondArgs = JSON.parse(fs.readFileSync(environment.BGA_TEST_SCAN_ARGS));
  const overlap = new Date(Date.parse(afterFlag(firstArgs, '--to')) - 2 * DAY);
  assert.equal(afterFlag(secondArgs, '--from'), overlap.toISOString());
  assert.deepEqual(fs.readdirSync(inbox), [file]);

  const third = await runCycle(environment, '--incremental');
  assert.equal(third.code, 0, third.stderr);
  const thirdArgs = JSON.parse(fs.readFileSync(environment.BGA_TEST_SCAN_ARGS));
  assert.equal(afterFlag(thirdArgs, '--from'), overlap.toISOString());
  assert(Date.parse(afterFlag(thirdArgs, '--to')) > Date.parse(afterFlag(secondArgs, '--to')));
});

test('a stopped incremental scan resumes before checking for newer tables', async t => {
  const directory = temporaryRoot(t, 'duel-elo-scan-resume-incremental-');
  const calls = path.join(directory, 'calls.jsonl');
  const environment = scanEnvironment(directory, { BGA_TEST_SCAN_CALLS: calls });
  fs.writeFileSync(environment.BGA_TEST_SCAN_FIXTURE, '[]');
  const snapshotRoot = environment.BGA_ELO_SNAPSHOT_ROOT;
  const lastTo = Date.now() - 4 * DAY;
  writeSnapshot(path.join(snapshotRoot, 'alltime-elo-top100-periodic'), {
    from: new Date(lastTo - 28 * DAY).toISOString(),
    to: new Date(lastTo).toISOString(),
  });
  const stopped = path.join(snapshotRoot, 'incremental-elo-scans', 'alltime-elo-top100-stopped');
  const from = new Date(lastTo - 2 * DAY).toISOString();
  const stoppedTo = Date.now() - DAY;
  const to = new Date(stoppedTo).toISOString();
  writeSnapshot(stopped, { from, to, plan: true, complete: false });

  const result = await runCycle(environment, '--incremental');
  assert.equal(result.code, 0, result.stderr);
  const [resumed, fresh] = fs.readFileSync(calls, 'utf8').trim().split('\n').map(JSON.parse);
  const afterFlag = (args, flag) => args[args.indexOf(flag) + 1];
  assert.equal(afterFlag(resumed, '--out'), stopped);
  assert.equal(afterFlag(resumed, '--to'), to);
  assert.equal(afterFlag(resumed, '--state-root'), path.join(stopped, 'state'));
  assert.equal(afterFlag(fresh, '--from'), new Date(stoppedTo - 2 * DAY).toISOString());
  assert(Date.parse(afterFlag(fresh, '--to')) > stoppedTo);
});

test('a due run scans the next contiguous window and queues capturable targets oldest first', async t => {
  const directory = temporaryRoot(t, 'duel-elo-scan-due-');
  const environment = scanEnvironment(directory, { BGA_REPLAY_RETENTION_DAYS: '8' });
  const now = Date.now();
  const today = new Date(now);
  today.setUTCHours(0, 0, 0, 0);
  const lastTo = new Date(today.getTime() - 30 * DAY).toISOString();
  writeSnapshot(path.join(environment.BGA_ELO_SNAPSHOT_ROOT, 'alltime-elo-top100-previous'), {
    from: new Date(today.getTime() - 60 * DAY).toISOString(),
    to: lastTo,
  });
  const ago = days => new Date(now - days * DAY).toISOString();
  fs.writeFileSync(environment.BGA_TEST_SCAN_FIXTURE, JSON.stringify([
    { table_id: '101', game_end_status: 'normal_end', finished_at: ago(3) },
    { table_id: '102', game_end_status: 'normal_end', finished_at: ago(6) },
    { table_id: '103', game_end_status: 'concession', finished_at: ago(4) },
    { table_id: '104', game_end_status: 'normal_end', finished_at: ago(9) },
    { table_id: '105', game_end_status: 'normal_end', finished_at: ago(5) },
    { table_id: '106', game_end_status: 'normal_end', finished_at: ago(7) },
  ]));
  fs.writeFileSync(path.join(environment.BGA_CAPTURE_OUTPUT_ROOT, '105.json'), '{}');
  fs.writeFileSync(environment.BGA_CAPTURE_QUEUE, '106\n');

  const { code, stdout, stderr } = await runCycle(environment);

  assert.equal(code, 0, `stdout=${stdout}; stderr=${stderr}`);
  const args = JSON.parse(fs.readFileSync(environment.BGA_TEST_SCAN_ARGS, 'utf8'));
  const option = name => args[args.indexOf(name) + 1];
  const slug = snapshotSlug(new Date(lastTo), today, 100);
  assert.equal(option('--from'), lastTo);
  assert.equal(option('--to'), today.toISOString());
  assert.equal(option('--account'), '3');
  assert.equal(option('--out'), path.join(environment.BGA_ELO_SNAPSHOT_ROOT, slug));
  assert.equal(
    fs.readFileSync(
      path.join(environment.BGA_CAPTURE_OUTPUT_ROOT, 'queue-inbox', `${slug}.txt`),
      'utf8',
    ),
    '102\n101\n',
  );
  const report = JSON.parse(fs.readFileSync(
    path.join(environment.BGA_ELO_SNAPSHOT_ROOT, slug, 'enqueue-report.json'),
    'utf8',
  ));
  assert.deepEqual(report.counts, {
    targets: 6,
    not_normal_end: 1,
    expired: 1,
    captured: 1,
    queued: 1,
    enqueued: 2,
  });
  assert.equal(report.source_snapshot_entry.id, slug);
  assert.deepEqual(
    Object.keys(report.source_snapshot_entry.sha256).sort(),
    ['capture-targets-elo-gt-1800.txt', 'games.csv', 'summary.json'],
  );
  assert.equal(fs.readFileSync(environment.BGA_CAPTURE_QUEUE, 'utf8'), '106\n');
});

test('a completed scan that was never queued is queued without scanning again', async t => {
  const directory = temporaryRoot(t, 'duel-elo-scan-recover-');
  const environment = scanEnvironment(directory);
  const slug = 'alltime-elo-top100-interrupted';
  writeSnapshot(path.join(environment.BGA_ELO_SNAPSHOT_ROOT, slug), {
    from: new Date(Date.now() - 20 * DAY).toISOString(),
    to: new Date(Date.now() - DAY).toISOString(),
    plan: true,
    rows: [{
      table_id: '201',
      game_end_status: 'normal_end',
      finished_at: new Date(Date.now() - 2 * DAY).toISOString(),
    }],
  });

  const { code, stdout, stderr } = await runCycle(environment);

  assert.equal(code, 0, `stdout=${stdout}; stderr=${stderr}`);
  assert.match(stdout, /"due":false/);
  assert.equal(fs.existsSync(environment.BGA_TEST_SCAN_ARGS), false);
  assert.equal(
    fs.readFileSync(
      path.join(environment.BGA_CAPTURE_OUTPUT_ROOT, 'queue-inbox', `${slug}.txt`),
      'utf8',
    ),
    '201\n',
  );
  assert.ok(fs.existsSync(
    path.join(environment.BGA_ELO_SNAPSHOT_ROOT, slug, 'enqueue-report.json'),
  ));
});
