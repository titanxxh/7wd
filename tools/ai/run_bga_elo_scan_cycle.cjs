const crypto = require('node:crypto');
const fs = require('node:fs');
const path = require('node:path');
const { spawn } = require('node:child_process');

const { readReviews } = require('./bga_replay_review.cjs');

const root = path.resolve(__dirname, '../..');
const DAY_MS = 24 * 60 * 60 * 1000;
const SUMMARY_KIND = 'bga-sevenwondersduel-alltime-elo-top100-metadata';
const REPORT_KIND = 'bga-sevenwondersduel-elo-scan-enqueue-report';
const TARGETS_FILE = 'capture-targets-elo-gt-1800.txt';
const SNAPSHOT_FILES = ['summary.json', 'games.csv', TARGETS_FILE];
const PLAN_FILE = 'scan-plan.json';
const REPORT_FILE = 'enqueue-report.json';
const RECENT_OVERLAP_MS = 2 * DAY_MS;

function startOfUtcDay(date) {
  return new Date(Date.UTC(
    date.getUTCFullYear(),
    date.getUTCMonth(),
    date.getUTCDate(),
  ));
}

function ceilUtcDay(date) {
  const start = startOfUtcDay(date);
  return start.getTime() === date.getTime()
    ? start
    : new Date(start.getTime() + DAY_MS);
}

function snapshotSlug(from, to, top) {
  const compact = date => date.toISOString().slice(0, 10).replaceAll('-', '');
  return `alltime-elo-top${top}-${compact(from)}-${compact(to)}`;
}

function planScan({ lastTo, now, intervalDays }) {
  const to = startOfUtcDay(now);
  const interval = intervalDays * DAY_MS;
  if (lastTo === null) {
    return { due: true, from: new Date(to.getTime() - interval), to, nextDueAt: null };
  }
  const nextDueAt = new Date(lastTo.getTime() + interval);
  return { due: to.getTime() >= nextDueAt.getTime(), from: lastTo, to, nextDueAt };
}

function readJson(file) {
  return JSON.parse(fs.readFileSync(file, 'utf8'));
}

function readTableIds(file) {
  if (!fs.existsSync(file)) return [];
  const tables = fs.readFileSync(file, 'utf8').split(/\r?\n/).filter(Boolean);
  if (tables.some(table => !/^\d+$/.test(table))) {
    throw new Error(`${path.basename(file)} must contain one numeric table ID per line`);
  }
  return tables;
}

function readCsv(file) {
  const [header, ...lines] = fs.readFileSync(file, 'utf8').split(/\r?\n/).filter(Boolean);
  const keys = header.split(',');
  return lines.map(line => {
    const cells = line.split(',');
    if (line.includes('"') || cells.length !== keys.length) {
      throw new Error(`${path.basename(file)} has a row this reader cannot parse`);
    }
    return Object.fromEntries(keys.map((key, index) => [key, cells[index]]));
  });
}

function snapshotDirectories(snapshotRoot) {
  if (!fs.existsSync(snapshotRoot)) return [];
  return fs.readdirSync(snapshotRoot, { withFileTypes: true })
    .filter(entry => entry.isDirectory() && entry.name.startsWith('alltime-elo-top'))
    .map(entry => path.join(snapshotRoot, entry.name))
    .sort();
}

function completedSummary(directory) {
  const file = path.join(directory, 'summary.json');
  if (!fs.existsSync(file)) return null;
  const summary = readJson(file);
  if (summary.kind !== SUMMARY_KIND || !summary.completed_at) return null;
  if (Number.isNaN(Date.parse(summary.from)) || Number.isNaN(Date.parse(summary.to))) {
    return null;
  }
  return summary;
}

function latestCompletedWindow(snapshotRoot, { requireEnqueued = false } = {}) {
  let latest = null;
  for (const directory of snapshotDirectories(snapshotRoot)) {
    const summary = completedSummary(directory);
    if (summary === null) continue;
    if (requireEnqueued && (
      summary.table_info_errors !== 0 || !fs.existsSync(path.join(directory, REPORT_FILE))
    )) continue;
    const to = new Date(summary.to);
    if (latest === null || to > latest) latest = to;
  }
  return latest;
}

function pendingPlan(snapshotRoot, from, top) {
  for (const directory of snapshotDirectories(snapshotRoot)) {
    const file = path.join(directory, PLAN_FILE);
    if (!fs.existsSync(file) || completedSummary(directory) !== null) continue;
    const plan = readJson(file);
    if (plan.from === from.toISOString() && plan.top === top) {
      return { directory, from: new Date(plan.from), to: new Date(plan.to) };
    }
  }
  return null;
}

function unreportedSnapshots(snapshotRoot) {
  return snapshotDirectories(snapshotRoot).filter(directory =>
    fs.existsSync(path.join(directory, PLAN_FILE))
    && completedSummary(directory) !== null
    && !fs.existsSync(path.join(directory, REPORT_FILE)));
}

function selectQueueTargets(rows, targets, { now, retentionDays, captured, queued }) {
  const cutoff = now.getTime() - retentionDays * DAY_MS;
  const byTable = new Map(rows.map(row => [String(row.table_id), row]));
  const counts = {
    targets: targets.length,
    not_normal_end: 0,
    expired: 0,
    captured: 0,
    queued: 0,
    enqueued: 0,
  };
  const selected = [];
  for (const table of targets) {
    const row = byTable.get(table);
    if (row === undefined) throw new Error(`Target ${table} is missing from games.csv`);
    if (row.game_end_status !== 'normal_end') counts.not_normal_end += 1;
    else if (Date.parse(row.finished_at) < cutoff) counts.expired += 1;
    else if (captured.has(table)) counts.captured += 1;
    else if (queued.has(table)) counts.queued += 1;
    else selected.push(row);
  }
  selected.sort((left, right) => (
    left.finished_at.localeCompare(right.finished_at)
    || Number(left.table_id) - Number(right.table_id)
  ));
  counts.enqueued = selected.length;
  return { tables: selected.map(row => String(row.table_id)), counts };
}

module.exports = {
  ceilUtcDay,
  latestCompletedWindow,
  pendingPlan,
  planScan,
  selectQueueTargets,
  snapshotSlug,
  startOfUtcDay,
  unreportedSnapshots,
};

if (require.main !== module) return;

function positiveInteger(name, fallback) {
  const value = Number(process.env[name] ?? fallback);
  if (!Number.isInteger(value) || value < 1) {
    throw new Error(`${name} must be a positive integer`);
  }
  return value;
}

const snapshotRoot = path.resolve(
  root,
  process.env.BGA_ELO_SNAPSHOT_ROOT ?? 'training-games/bga',
);
const incrementalRoot = path.join(snapshotRoot, 'incremental-elo-scans');
const incremental = process.argv[2] === '--incremental';
if (process.argv.length !== (incremental ? 3 : 2)) {
  throw new Error('Usage: node tools/ai/run_bga_elo_scan_cycle.cjs [--incremental]');
}
const captureRoot = path.resolve(
  root,
  process.env.BGA_CAPTURE_OUTPUT_ROOT ?? 'training-games/bga',
);
const queuePath = path.resolve(
  root,
  process.env.BGA_CAPTURE_QUEUE
    ?? 'training-games/bga/scheduled-replay-queue.txt',
);
const inboxRoot = path.resolve(
  root,
  process.env.BGA_CAPTURE_QUEUE_INBOX
    ?? path.join(path.dirname(queuePath), 'queue-inbox'),
);
const scanTool = path.resolve(
  root,
  process.env.BGA_ELO_SCAN_TOOL ?? 'tools/ai/scan_bga_elo_snapshot.cjs',
);
const intervalDays = positiveInteger('BGA_ELO_SCAN_INTERVAL_DAYS', 28);
const retentionDays = positiveInteger('BGA_REPLAY_RETENTION_DAYS', 35);
const top = positiveInteger('BGA_ELO_SCAN_TOP', 100);
const accountSlot = process.env.BGA_ELO_SCAN_ACCOUNT ?? '3';
if (!/^[123]$/.test(accountSlot)) {
  throw new Error('BGA_ELO_SCAN_ACCOUNT must be 1, 2, or 3');
}
let requestedStopSignal = null;
let activeChild = null;

for (const signal of ['SIGINT', 'SIGTERM']) {
  process.on(signal, () => {
    requestedStopSignal ??= signal;
    activeChild?.kill(signal);
  });
}

function writePrivate(file, text) {
  fs.mkdirSync(path.dirname(file), { recursive: true, mode: 0o700 });
  const temporary = `${file}.tmp`;
  fs.writeFileSync(temporary, text, { mode: 0o600 });
  fs.chmodSync(temporary, 0o600);
  fs.renameSync(temporary, file);
}

function sha256File(file) {
  return crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex');
}

function capturedTables() {
  if (!fs.existsSync(captureRoot)) return new Set();
  return new Set(fs.readdirSync(captureRoot)
    .filter(name => /^\d+\.json$/.test(name))
    .map(name => name.slice(0, -'.json'.length)));
}

function inboxTables(excluding) {
  if (!fs.existsSync(inboxRoot)) return [];
  return fs.readdirSync(inboxRoot)
    .filter(name => name.endsWith('.txt') && name !== excluding)
    .flatMap(name => readTableIds(path.join(inboxRoot, name)));
}

function enqueueSnapshot(directory, now) {
  const slug = path.basename(directory);
  const summary = completedSummary(directory);
  const inboxName = `${slug}.txt`;
  const { tables, counts } = selectQueueTargets(
    readCsv(path.join(directory, 'games.csv')),
    readTableIds(path.join(directory, TARGETS_FILE)),
    {
      now,
      retentionDays,
      captured: capturedTables(),
      queued: new Set([...readTableIds(queuePath), ...Object.keys(readReviews(queuePath)), ...inboxTables(inboxName)]),
    },
  );
  const inboxFile = path.join(inboxRoot, inboxName);
  if (tables.length > 0) {
    writePrivate(inboxFile, tables.map(table => `${table}\n`).join(''));
  }
  const report = {
    kind: REPORT_KIND,
    schema_version: 1,
    snapshot: slug,
    window: { from: summary.from, to: summary.to },
    enqueued_at: now.toISOString(),
    retention_days: retentionDays,
    counts,
    inbox: tables.length > 0 ? path.relative(root, inboxFile) : null,
    source_snapshot_entry: {
      id: slug,
      window: { from: summary.from, to: summary.to },
      sha256: Object.fromEntries(SNAPSHOT_FILES.map(name =>
        [name, sha256File(path.join(directory, name))])),
    },
  };
  writePrivate(path.join(directory, REPORT_FILE), `${JSON.stringify(report, null, 2)}\n`);
  console.log(`[elo-scan] queued ${slug}: ${JSON.stringify(counts)}`);
  return report;
}

function runScan(args) {
  return new Promise((resolve, reject) => {
    const child = spawn(process.execPath, [scanTool, ...args], {
      cwd: root,
      env: process.env,
      stdio: 'inherit',
    });
    activeChild = child;
    child.once('error', reject);
    child.once('close', (status, signal) => {
      activeChild = null;
      resolve({ status, signal });
    });
  });
}

async function scanAndEnqueue(directory, window, now, { resumed = false } = {}) {
  if (window.to.getTime() <= window.from.getTime()) {
    throw new Error('Planned scan window is empty');
  }
  if (completedSummary(directory) !== null) {
    throw new Error(`${path.basename(directory)} already holds a completed snapshot`);
  }
  if (!resumed) {
    writePrivate(path.join(directory, PLAN_FILE), `${JSON.stringify({
      from: window.from.toISOString(),
      to: window.to.toISOString(),
      top,
      planned_at: now.toISOString(),
    }, null, 2)}\n`);
  }
  console.log(
    `[elo-scan] ${resumed ? 'resuming' : 'scanning'} ${path.basename(directory)} `
    + `window=${window.from.toISOString()}..${window.to.toISOString()} account=${accountSlot}`,
  );
  const result = await runScan([
    '--from', window.from.toISOString(),
    '--to', window.to.toISOString(),
    '--top', String(top),
    '--out', directory,
    '--account', accountSlot,
    ...(incremental ? ['--state-root', path.join(directory, 'state')] : []),
  ]);
  if (requestedStopSignal !== null) {
    console.log(`[elo-scan] stopped by ${requestedStopSignal}`);
    return null;
  }
  if (result.status !== 0) {
    throw new Error(`Snapshot scan exited with ${result.status ?? result.signal}`);
  }
  const summary = completedSummary(directory);
  if (summary === null
      || summary.from !== window.from.toISOString()
      || summary.to !== window.to.toISOString()) {
    throw new Error('Snapshot scan did not complete the planned window');
  }
  const report = enqueueSnapshot(directory, now);
  console.log(JSON.stringify({ due: true, snapshot: report.snapshot, counts: report.counts }));
  if (incremental && summary.table_info_errors !== 0) {
    console.warn('[elo-scan] metadata scan incomplete; kept the last fully scanned window');
  }
  return summary;
}

async function main() {
  const now = new Date();
  const outputRoot = incremental ? incrementalRoot : snapshotRoot;
  for (const directory of unreportedSnapshots(outputRoot)) {
    enqueueSnapshot(directory, now);
  }
  if (incremental) {
    const lastTo = latestCompletedWindow(incrementalRoot, { requireEnqueued: true })
      ?? latestCompletedWindow(snapshotRoot)
      ?? now;
    const windowStart = lastEnd => new Date(Math.max(
      now.getTime() - retentionDays * DAY_MS,
      Math.min(lastEnd.getTime(), now.getTime()) - RECENT_OVERLAP_MS,
    ));
    let from = windowStart(lastTo);
    const resumed = pendingPlan(incrementalRoot, from, top);
    if (resumed !== null) {
      const summary = await scanAndEnqueue(resumed.directory, resumed, now, { resumed: true });
      if (summary === null || summary.table_info_errors !== 0) return;
      from = windowStart(resumed.to);
    }
    const stamp = now.toISOString().replace(/[^\d]/g, '');
    const directory = path.join(outputRoot, `alltime-elo-top${top}-incremental-${stamp}`);
    await scanAndEnqueue(directory, { from, to: now }, now);
    return;
  }
  const lastTo = latestCompletedWindow(snapshotRoot);
  const plan = planScan({ lastTo, now, intervalDays });
  if (!plan.due) {
    console.log(JSON.stringify({
      due: false,
      last_window_to: lastTo.toISOString(),
      next_scan_day: ceilUtcDay(plan.nextDueAt).toISOString(),
    }));
    return;
  }
  const resumed = pendingPlan(snapshotRoot, plan.from, top);
  const window = resumed ?? { from: plan.from, to: plan.to };
  const directory = resumed?.directory
    ?? path.join(snapshotRoot, snapshotSlug(window.from, window.to, top));
  await scanAndEnqueue(directory, window, now, { resumed: resumed !== null });
}

main().catch(error => {
  console.error(error.stack || error.message);
  process.exitCode = 1;
});
