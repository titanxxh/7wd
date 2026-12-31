import assert from 'node:assert/strict';
import { createHash, randomUUID } from 'node:crypto';
import { mkdtemp, readdir, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';

import { recoverAiSession } from './ai-recovery.mjs';
import {
  createAiSession,
  createAiReplayValidationRequest,
  dinoBoardExpertPolicy,
  s2Update602Policy,
  s2Update602SourceSha256,
  s2Update704ActorSha256,
  s2Update704Policy,
  v2J4U20BarePolicy,
  v2J4U20CheckpointSha256,
  v2J4U20G32Policy,
  v2J4U20G64Policy,
  v2U81BarePolicy,
  v2U81CheckpointSha256,
  v2U81G32Policy,
  v2U81G64Policy,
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

test('V2 u81 is unavailable, with the reason, when its checkpoint is missing, differs or failed to install', async t => {
  const allUnavailable = async (v2U81CheckpointPath, reason) => {
    await withServer({ v2U81CheckpointPath }, async baseUrl => {
      const statuses = await policies(baseUrl);
      for (const id of ['v2-u81-g64', 'v2-u81-g32', 'v2-u81-bare']) {
        assert.equal(statuses[id].available, false);
        assert.match(statuses[id].reason, reason);
      }
      assert.equal(statuses['v2-u81-g64'].label, 'V2 u81 (G64)');
      assert.equal(statuses['v2-u81-g32'].label, 'V2 u81 (G32)');
      assert.equal(statuses['v2-u81-bare'].label, 'V2 u81 (Bare)');
      assert.equal(statuses['greedy:v1'].available, true);
    });
  };
  await allUnavailable('/tmp/swd-missing/state.pt', /not installed/);
  const directory = await temporaryDirectory(t, 'swd-v2-u81-');
  await writeFile(join(directory, 'state.pt'), 'not the pinned checkpoint');
  await allUnavailable(join(directory, 'state.pt'), /differs from the pinned c1550aae/);
  const failed = await temporaryDirectory(t, 'swd-v2-u81-failed-');
  await writeFile(join(failed, 'state.status.json'), JSON.stringify({
    ok: false, reason: 'V2 u81 checkpoint not found at /source/missing.pt',
  }));
  await allUnavailable(join(failed, 'state.pt'), /install failed: V2 u81 checkpoint not found/);
});

test('the pinned V2 u81 checkpoint starts one V2 worker per mode, never the C++ runner', async t => {
  const directory = await temporaryDirectory(t, 'swd-v2-u81-ok-');
  const checkpoint = join(directory, 'state.pt');
  await writeFile(checkpoint, 'stand-in for the pinned checkpoint');
  const runner = join(directory, 'runner.mjs');
  // Ready only when the mode belongs to the policy ID it is started with.
  await writeFile(runner, `#!/usr/bin/env node
const args = process.argv.slice(2);
const value = name => args[args.indexOf(name) + 1];
const id = { g32: '2026121632', g64: '2026121664', bare: '2026121600' }[value('--search')];
console.log(JSON.stringify({ ok: id === value('--policy-id'), type: 'ready', policy_id: id,
  policy_hash: value('--policy-hash'), policy_token: value('--policy') }));
process.stdin.resume();
`, { mode: 0o755 });
  await withServer({
    v2U81CheckpointPath: checkpoint,
    v2RunnerPath: runner,
    aiRunnerPath: '/tmp/swd-missing-runner',
    hashPolicyFile: async path => (path === checkpoint ? v2U81CheckpointSha256 : 'other'),
  }, async baseUrl => {
    for (const policy of [v2U81G64Policy, v2U81G32Policy, v2U81BarePolicy]) {
      const status = (await policies(baseUrl, `?verify=${policy.id}`))[policy.id];
      assert.equal(status.available, true, status.reason);
      assert.equal(status.verified, true);
      assert.equal(status.policyId, policy.policyId);
      assert.equal(status.policyHash, v2U81CheckpointSha256);
      assert.equal(status.checkpointSha256, v2U81CheckpointSha256);
      assert.deepEqual(status.search, {
        g32: { budget: 32, kmax: 8, depth: 7, reply: 'on', cScale: 0.45 },
        g64: { budget: 64, kmax: 8, depth: 9, reply: 'on', cScale: 0.45 },
        bare: null,
      }[policy.search]);
      assert.equal(Object.hasOwn(status, 'runnerToken'), false);
    }
  });
});

test('V2 J4 u20 is unavailable, with the reason, when its checkpoint is missing, differs or failed to install', async t => {
  const allUnavailable = async (v2J4U20CheckpointPath, reason) => {
    await withServer({ v2J4U20CheckpointPath }, async baseUrl => {
      const statuses = await policies(baseUrl);
      for (const id of ['v2-j4-u20-g64', 'v2-j4-u20-g32', 'v2-j4-u20-bare']) {
        assert.equal(statuses[id].available, false);
        assert.match(statuses[id].reason, reason);
      }
      assert.equal(statuses['v2-j4-u20-g64'].label, 'V2 J4 u20 (G64)');
      assert.equal(statuses['v2-j4-u20-g32'].label, 'V2 J4 u20 (G32)');
      assert.equal(statuses['v2-j4-u20-bare'].label, 'V2 J4 u20 (Bare)');
      assert.equal(statuses['greedy:v1'].available, true);
    });
  };
  await allUnavailable('/tmp/swd-missing/j4-state.pt', /not installed/);
  const directory = await temporaryDirectory(t, 'swd-v2-j4-u20-');
  await writeFile(join(directory, 'state.pt'), 'not the pinned J4 u20 checkpoint');
  await allUnavailable(join(directory, 'state.pt'), /differs from the pinned 192dcf39/);
  const failed = await temporaryDirectory(t, 'swd-v2-j4-u20-failed-');
  await writeFile(join(failed, 'state.status.json'), JSON.stringify({
    ok: false, reason: 'V2 J4 u20 checkpoint not found at /source/missing.pt',
  }));
  await allUnavailable(join(failed, 'state.pt'), /install failed: V2 J4 u20 checkpoint not found/);
});

test('the pinned V2 J4 u20 checkpoint starts one V2 worker per mode and stays isolated from V2 u81', async t => {
  const directory = await temporaryDirectory(t, 'swd-v2-j4-u20-ok-');
  const checkpoint = join(directory, 'state.pt');
  await writeFile(checkpoint, 'stand-in for the pinned J4 u20 checkpoint');
  const runner = join(directory, 'runner.mjs');
  await writeFile(runner, `#!/usr/bin/env node
const args = process.argv.slice(2);
const value = name => args[args.indexOf(name) + 1];
const id = { g32: '2026123032', g64: '2026123064', bare: '2026123000' }[value('--search')];
console.log(JSON.stringify({ ok: id === value('--policy-id') && value('--policy-hash') === '${v2J4U20CheckpointSha256}',
  type: 'ready', policy_id: id, policy_hash: value('--policy-hash'), policy_token: value('--policy') }));
process.stdin.resume();
`, { mode: 0o755 });
  await withServer({
    v2U81CheckpointPath: '/tmp/swd-missing/u81-state.pt',
    v2J4U20CheckpointPath: checkpoint,
    v2RunnerPath: runner,
    aiRunnerPath: '/tmp/swd-missing-runner',
    hashPolicyFile: async path => (path === checkpoint ? v2J4U20CheckpointSha256 : 'other'),
  }, async baseUrl => {
    for (const policy of [v2J4U20G64Policy, v2J4U20G32Policy, v2J4U20BarePolicy]) {
      const statuses = await policies(baseUrl, `?verify=${policy.id}`);
      const status = statuses[policy.id];
      assert.equal(status.available, true, status.reason);
      assert.equal(status.verified, true);
      assert.equal(status.policyId, policy.policyId);
      assert.equal(status.policyHash, v2J4U20CheckpointSha256);
      assert.equal(status.checkpointSha256, v2J4U20CheckpointSha256);
      assert.equal(status.update, 20);
      assert.equal(status.arm, 'J4');
      assert.equal(status.gateT, 4);
      assert.deepEqual(status.search, {
        g32: { budget: 32, kmax: 8, depth: 7, reply: 'on', cScale: 0.45 },
        g64: { budget: 64, kmax: 8, depth: 9, reply: 'on', cScale: 0.45 },
        bare: null,
      }[policy.search]);
      assert.equal(Object.hasOwn(status, 'runnerToken'), false);
      assert.equal(statuses['v2-u81-g64'].available, false);
    }
  });
});

const dinoModelSha256 = '60372b9aa570ec64185eae490e19f6e9106186f9f4c7ab619c3aa77de60a2b50';
const dinoBeliefSha256 = '52fee9a324c0e6c7540f9218300a7830e8ee9b0c276cf2d189f72c3083ea381d';

test('DinoBoard alone is disabled if its engine or either pinned model is unavailable', async t => {
  const dinoModelDir = await temporaryDirectory(t, 'swd-dinoboard-missing-');
  const options = { dinoModelDir, dinoRunnerPath: process.execPath };
  const unavailable = async (reason, hashPolicyFile) => {
    await withServer({ ...options, hashPolicyFile }, async baseUrl => {
      const statuses = await policies(baseUrl);
      assert.equal(statuses['greedy:v1'].available, true);
      assert.equal(statuses['dinoboard-expert'].available, false);
      assert.match(statuses['dinoboard-expert'].reason, reason);
    });
  };
  await unavailable(/dinoboard_engine\.so/);
  await writeFile(join(dinoModelDir, 'dinoboard_engine.so'), 'engine');
  await unavailable(/not installed/);
  await unavailable(/main network SHA256 mismatch/, async () => dinoBeliefSha256);
  await unavailable(/belief network SHA256 mismatch/, async () => dinoModelSha256);
});

test('DinoBoard verifies its own runner, restores the same opponent and archives its model pair', async t => {
  const dinoModelDir = await temporaryDirectory(t, 'swd-dinoboard-ok-');
  const archiveDirectory = await temporaryDirectory(t, 'swd-dinoboard-archive-');
  const dinoRunnerPath = join(dinoModelDir, 'runner.mjs');
  await writeFile(join(dinoModelDir, 'dinoboard_engine.so'), 'engine');
  const hashes = new Map([
    [join(dinoModelDir, 'sevenwondersduel_2p.onnx'), dinoModelSha256],
    [join(dinoModelDir, 'sevenwondersduel_belief_2p.onnx'), dinoBeliefSha256],
  ]);
  const boot = await callPhpRuntime({ type: 'bootstrap', seed: 99, chance: { mode: 'record' }, rulesOnly: true });
  const view = await callPhpRuntime({ type: 'view', snapshot: boot.snapshot, viewerId: 1, rulesOnly: true });
  const session = createAiSession({
    snapshot: view.snapshot, humanSeat: 0, rootSeed: 99, sessionId: randomUUID(), ai: dinoBoardExpertPolicy,
  });
  await writeFile(dinoRunnerPath, `#!/usr/bin/env node
import assert from 'node:assert/strict';
import { createInterface } from 'node:readline';
const id = ${JSON.stringify(session.ai.policyId)};
const hash = ${JSON.stringify(session.ai.policyHash)};
const token = ${JSON.stringify(dinoModelDir)};
assert.deepEqual(process.argv.slice(2), ['--mode', 'serve', '--policy', token, '--policy-id', id, '--policy-hash', hash]);
const identity = { ok: true, policy_id: id, policy_hash: hash, policy_token: token };
console.log(JSON.stringify({ ...identity, type: 'ready' }));
for await (const line of createInterface({ input: process.stdin })) {
  const request = JSON.parse(line);
  assert.equal(request.validate_only, true);
  assert.ok(Number.isInteger(request.simulations));
  assert.ok(Number.isInteger(request.world_cap));
  const validation = { terminal: false, actor: ${session.snapshot.activePlayerId - 1},
    ai_decision_count: 0, history_size: 0, chance_cursor: request.chance_tape.length };
  const simulations = request.request_id === 'wrong-budget' ? 99 : request.simulations;
  const world_cap = request.request_id === 'wrong-cap' ? 1 : request.world_cap;
  console.log(JSON.stringify({ ...identity, request_id: request.request_id, validation, simulations, world_cap }));
}
`, { mode: 0o755 });
  await withServer({
    dinoModelDir, dinoRunnerPath, archiveDirectory,
    aiRunnerPath: '/tmp/swd-missing-runner',
    v2RunnerPath: '/tmp/swd-missing-v2-runner',
    hashPolicyFile: async path => hashes.get(path),
  }, async baseUrl => {
    const status = (await policies(baseUrl, '?verify=dinoboard-expert'))['dinoboard-expert'];
    assert.equal(status.available, true, status.reason);
    assert.equal(status.verified, true);
    assert.equal(status.label, 'DinoBoard 专家');
    assert.equal(status.timeoutMs, 60_000);
    assert.equal(Object.hasOwn(status, 'runnerToken'), false);
    const recovered = await recoverAiSession({
      serialized: JSON.stringify(session),
      callRuntime: request => callPhpRuntime({ ...request, rulesOnly: true }),
      callAi: async payload => (await fetch(`${baseUrl}/local/ai-action`, {
        method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(payload),
      })).json(),
    });
    assert.deepEqual(recovered.session, session);
    const url = `${baseUrl}/local/matches/${session.sessionId}`;
    const put = await fetch(url, {
      method: 'PUT', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ session }),
    });
    assert.equal(put.status, 200);
    const replay = await (await fetch(`${url}/replay`)).json();
    assert.equal(replay.frames.length, 1);
    const exported = await (await fetch(`${url}/export`)).json();
    assert.deepEqual(exported.ai, {
      ...session.ai, label: 'DinoBoard 专家', kind: 'dinoboard_expert',
      modelSha256: dinoModelSha256, beliefSha256: dinoBeliefSha256,
    });
    const post = body => fetch(`${baseUrl}/local/ai-action`, {
      method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body),
    });
    const custom = {
      ...session, sessionId: randomUUID(), ai: { ...session.ai, simulations: 375 },
    };
    const capped = {
      ...session, sessionId: randomUUID(), ai: { ...custom.ai, worldCap: 8 },
    };
    const unlimited = { ...session, ai: { ...session.ai, worldCap: 0 } };
    for (const game of [custom, capped, unlimited, session, capped, custom]) {
      const response = await post(createAiReplayValidationRequest(game));
      assert.equal(response.status, 200);
      const payload = await response.json();
      assert.equal(payload.simulations, game.ai.simulations ?? 100);
      assert.equal(payload.world_cap, game.ai.worldCap ?? 32);
    }
    const validation = createAiReplayValidationRequest(custom);
    for (const malformed of [
      { ...validation, policy: { ...custom.ai, simulations: 1001 } },
      { ...validation, policy: { ...custom.ai, simulations: '5' } },
      { ...validation, request: { ...validation.request, simulations: 200 } },
      { ...validation, policy: { ...custom.ai, worldCap: -1 } },
      { ...validation, policy: { ...custom.ai, worldCap: '0' } },
      { ...validation, request: { ...validation.request, world_cap: 0 } },
      { ...validation, request: { ...validation.request, worldCap: 64 } },
    ]) {
      assert.equal((await post(malformed)).status, 400);
    }
    const wrong = await post(createAiReplayValidationRequest(custom, 'wrong-budget'));
    assert.equal(wrong.status, 503);
    assert.equal((await wrong.json()).error.code, 'policy_unavailable');
    const wrongCap = await post(createAiReplayValidationRequest(capped, 'wrong-cap'));
    assert.equal(wrongCap.status, 503);
    assert.equal((await wrongCap.json()).error.code, 'policy_unavailable');

    const customUrl = `${baseUrl}/local/matches/${custom.sessionId}`;
    const save = game => fetch(`${baseUrl}/local/matches/${game.sessionId}`, {
      method: 'PUT', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ session: game }),
    });
    assert.equal((await save(custom)).status, 200);
    const customRecord = await (await fetch(`${customUrl}/export`)).json();
    assert.equal(customRecord.ai.simulations, 375);
    assert.equal(customRecord.ai.label, 'DinoBoard 专家 · 375 次');
    assert.equal((await save({ ...custom, ai: { ...custom.ai, simulations: 50 } })).status, 409);
    assert.equal((await save(capped)).status, 200);
    const record = await (await fetch(`${baseUrl}/local/matches/${capped.sessionId}/export`)).json();
    assert.equal(record.ai.worldCap, 8);
    assert.equal(record.ai.label, 'DinoBoard 专家 · 375 次 · 8 组');
    assert.equal((await save({ ...capped, ai: { ...capped.ai, worldCap: 0 } })).status, 409);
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
