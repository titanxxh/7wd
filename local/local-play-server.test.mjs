import assert from 'node:assert/strict';
import { createHash, randomUUID } from 'node:crypto';
import { mkdtemp, readdir, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';

import {
  createAiSession,
  s2Update602Policy,
  s2Update602SourceSha256,
  s2Update704ActorSha256,
  s2Update704Policy,
  uniformPolicy,
} from './ai-session.mjs';
import { callPhpRuntime, createServer, matchArchiveRoute } from './dev-server.mjs';

async function temporaryDirectory(t, prefix) {
  const directory = await mkdtemp(join(tmpdir(), prefix));
  t.after(() => rm(directory, { recursive: true, force: true }));
  return directory;
}

async function withServer(options, run) {
  const server = createServer({ logger: null, ppoPolicyPath: '/tmp/swd-missing-ppo.ts', ...options });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  try {
    await run(`http://127.0.0.1:${server.address().port}`);
  } finally {
    await new Promise(resolve => server.close(resolve));
  }
}

async function exportedActor(t, manifestChanges = {}) {
  const directory = await temporaryDirectory(t, 'swd-s2-actor-');
  const actor = join(directory, 'actor-00602.ts');
  await writeFile(actor, 'stand-in actor bytes');
  const actorSha256 = createHash('sha256').update('stand-in actor bytes').digest('hex');
  await writeFile(join(directory, 'actor-00602.manifest.json'), JSON.stringify({
    policy: 's2-602',
    update: 602,
    train_games: 1541120,
    source_sha256: s2Update602SourceSha256,
    actor_sha256: actorSha256,
    ...manifestChanges,
  }));
  return { actor, actorSha256 };
}

async function fakeRunner(t) {
  const directory = await temporaryDirectory(t, 'swd-s2-runner-');
  const path = join(directory, 'runner.mjs');
  await writeFile(path, `#!/usr/bin/env node
const args = process.argv.slice(2);
const value = name => args[args.indexOf(name) + 1];
console.log(JSON.stringify({ ok: true, type: 'ready', policy_id: value('--policy-id'),
  policy_hash: value('--policy-hash'), policy_token: value('--policy-logits'), logits: args.includes('--policy-logits') }));
process.stdin.resume();
`, { mode: 0o755 });
  return path;
}

async function policies(baseUrl, verify = '') {
  const body = await (await fetch(`${baseUrl}/local/ai-policies${verify}`)).json();
  return Object.fromEntries(body.policies.map(policy => [policy.id, policy]));
}

test('602 is unavailable, with the reason, when its export is missing or does not verify', async t => {
  await withServer({ s2ActorPath: '/tmp/swd-missing/actor-00602.ts' }, async baseUrl => {
    const status = (await policies(baseUrl))['s2-602'];
    assert.equal(status.available, false);
    assert.match(status.reason, /not exported/);
    assert.equal(status.label, 'S2 update 602');
  });
  const wrongSource = await exportedActor(t, { source_sha256: '0'.repeat(64) });
  await withServer({ s2ActorPath: wrongSource.actor }, async baseUrl => {
    assert.match((await policies(baseUrl))['s2-602'].reason, /does not name checkpoint/);
  });
  const wrongActor = await exportedActor(t, { actor_sha256: 'f'.repeat(64) });
  await withServer({ s2ActorPath: wrongActor.actor }, async baseUrl => {
    assert.match((await policies(baseUrl))['s2-602'].reason, /differs from its export manifest/);
  });
  // The compose export step records why it could not export; only 602 is
  // affected and the menu shows that reason.
  const failedExport = await temporaryDirectory(t, 'swd-s2-failed-');
  await writeFile(join(failedExport, 'actor-00602.status.json'), JSON.stringify({
    ok: false, reason: 'S2 update 602 checkpoint not found at /project/missing.pt',
  }));
  await withServer({ s2ActorPath: join(failedExport, 'actor-00602.ts') }, async baseUrl => {
    const statuses = await policies(baseUrl);
    assert.equal(statuses['s2-602'].available, false);
    assert.match(statuses['s2-602'].reason, /export failed: S2 update 602 checkpoint not found/);
    assert.equal(statuses['greedy:v1'].available, true);
  });
});

test('a verified 602 export starts the logits worker with the ladder identity', async t => {
  const { actor, actorSha256 } = await exportedActor(t);
  await withServer({ s2ActorPath: actor, aiRunnerPath: await fakeRunner(t) }, async baseUrl => {
    const status = (await policies(baseUrl, '?verify=s2-602'))['s2-602'];
    assert.equal(status.available, true);
    assert.equal(status.verified, true);
    assert.equal(status.policyId, s2Update602Policy.policyId);
    assert.equal(status.policyHash, s2Update602SourceSha256);
    assert.equal(status.actorSha256, actorSha256);
    assert.equal(status.sourceCheckpointSha256, s2Update602SourceSha256);
    assert.equal(Object.hasOwn(status, 'runnerToken'), false);
    assert.ok(status.timeoutMs >= 30000);
  });
});

test('704 is unavailable, with the reason, when its actor is missing, differs or failed to install', async t => {
  await withServer({ s2Update704ActorPath: '/tmp/swd-missing/actor-00704.ts' }, async baseUrl => {
    const status = (await policies(baseUrl))['s2-704'];
    assert.equal(status.available, false);
    assert.match(status.reason, /not installed/);
    assert.equal(status.label, 'S2 update 704');
  });
  // Any file other than the formal export is refused.
  const directory = await temporaryDirectory(t, 'swd-s2-704-');
  const other = join(directory, 'actor-00704.ts');
  await writeFile(other, 'not the formal 704 export');
  await withServer({ s2Update704ActorPath: other }, async baseUrl => {
    assert.match((await policies(baseUrl))['s2-704'].reason, /differs from the formal export 3ca8d6fe/);
  });
  // The compose install step records why it could not install; only 704 is
  // affected and the menu shows that reason.
  const failed = await temporaryDirectory(t, 'swd-s2-704-failed-');
  await writeFile(join(failed, 'actor-00704.status.json'), JSON.stringify({
    ok: false, reason: 'S2 update 704 actor not found at /project/missing.ts',
  }));
  await withServer({ s2Update704ActorPath: join(failed, 'actor-00704.ts') }, async baseUrl => {
    const statuses = await policies(baseUrl);
    assert.equal(statuses['s2-704'].available, false);
    assert.match(statuses['s2-704'].reason, /install failed: S2 update 704 actor not found/);
    assert.equal(statuses['greedy:v1'].available, true);
  });
});

test('the formal 704 actor starts the logits worker with its own identity', async t => {
  const directory = await temporaryDirectory(t, 'swd-s2-704-ok-');
  const actor = join(directory, 'actor-00704.ts');
  await writeFile(actor, 'stand-in for the formal export');
  // A failure recorded by an earlier install does not hide a matching file.
  await writeFile(join(directory, 'actor-00704.status.json'), JSON.stringify({
    ok: false, reason: 'S2 update 704 actor not found at /project/missing.ts',
  }));
  // Only this path hashes to the formal SHA-256; the real file is 20 MB.
  const hashPolicyFile = async path => {
    if (path !== actor) throw new Error(`unexpected hash of ${path}`);
    return s2Update704ActorSha256;
  };
  await withServer({ s2Update704ActorPath: actor, aiRunnerPath: await fakeRunner(t), hashPolicyFile },
    async baseUrl => {
      const status = (await policies(baseUrl, '?verify=s2-704'))['s2-704'];
      assert.equal(status.available, true);
      assert.equal(status.verified, true);
      assert.equal(status.policyId, s2Update704Policy.policyId);
      assert.equal(status.policyHash, s2Update704ActorSha256);
      assert.equal(status.actorSha256, s2Update704ActorSha256);
      assert.equal(status.update, 704);
      assert.equal(status.trainGames, 1802240);
      assert.equal(Object.hasOwn(status, 'sourceCheckpointSha256'), false);
      assert.equal(Object.hasOwn(status, 'runnerToken'), false);
      assert.ok(status.timeoutMs >= 30000);
    });
});

test('archive routes save, list, replay and export over HTTP in an isolated directory', async t => {
  const archiveDirectory = await temporaryDirectory(t, 'swd-archive-http-');
  const matchId = randomUUID();
  const boot = await callPhpRuntime({ type: 'bootstrap', seed: 99, chance: { mode: 'record' }, rulesOnly: true });
  const view = await callPhpRuntime({ type: 'view', snapshot: boot.snapshot, viewerId: 1, rulesOnly: true });
  const session = createAiSession({ snapshot: view.snapshot, humanSeat: 0, rootSeed: 99, sessionId: matchId, ai: uniformPolicy });
  await withServer({ archiveDirectory }, async baseUrl => {
    const put = await fetch(`${baseUrl}/local/matches/${matchId}`, {
      method: 'PUT', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ session }),
    });
    assert.equal(put.status, 200);
    assert.equal((await put.json()).summary.revision, 0);
    const list = await (await fetch(`${baseUrl}/local/matches`)).json();
    assert.deepEqual(list.matches.map(match => match.matchId), [matchId]);
    const replay = await (await fetch(`${baseUrl}/local/matches/${matchId}/replay`)).json();
    assert.equal(replay.frames.length, 1);
    const exported = await fetch(`${baseUrl}/local/matches/${matchId}/export`);
    assert.match(exported.headers.get('content-disposition'), /attachment/);
    assert.equal((await exported.json()).rootSeed, 99);
    const stale = await fetch(`${baseUrl}/local/matches/${matchId}`, {
      method: 'PUT', headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ session: { ...session, snapshot: { ...session.snapshot, stateId: 1 } } }),
    });
    assert.equal(stale.status, 409);
    const missing = await fetch(`${baseUrl}/local/matches/${randomUUID()}/replay`);
    assert.equal(missing.status, 404);
    const deleteAttempt = await fetch(`${baseUrl}/local/matches/${matchId}`, { method: 'DELETE' });
    assert.equal(deleteAttempt.status, 405);
  });
  assert.deepEqual(await readdir(join(archiveDirectory, 'matches')), [`${matchId}.json`]);
});

test('archive route parsing only accepts UUID match IDs', () => {
  assert.deepEqual(matchArchiveRoute('/local/matches'), { kind: 'list' });
  assert.deepEqual(matchArchiveRoute('/local/matches/0b7f3c1e-6a52-4f19-9d3e-2c5a8e4b1f00/replay'),
    { kind: 'replay', matchId: '0b7f3c1e-6a52-4f19-9d3e-2c5a8e4b1f00' });
  assert.deepEqual(matchArchiveRoute('/local/matches/0b7f3c1e-6a52-4f19-9d3e-2c5a8e4b1f00/undo'),
    { kind: 'undo', matchId: '0b7f3c1e-6a52-4f19-9d3e-2c5a8e4b1f00' });
  assert.equal(matchArchiveRoute('/local/matches/../../etc/passwd'), null);
  assert.equal(matchArchiveRoute('/local/matches/x/replay'), null);
});
