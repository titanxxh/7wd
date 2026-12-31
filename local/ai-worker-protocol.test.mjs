import assert from 'node:assert/strict';
import { execFile, spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createInterface } from 'node:readline';
import test from 'node:test';
import { promisify } from 'node:util';

import {
  defaultPpoPolicyPath,
  dinoBoardExpertPolicy,
  greedyPolicy,
  oneStepPolicy,
  ppo50mPolicy,
  sessionContracts,
  uniformPolicy,
  v2J4U20BarePolicy,
  v2J4U20G32Policy,
  v2J4U20G64Policy,
  v2U81BarePolicy,
  v2U81G32Policy,
  v2U81G64Policy,
} from './ai-session.mjs';
import { AiWorker } from './ai-worker.mjs';
import {
  atomicPaymentHistory,
  v2AtomicPaymentDecisionIndex,
  v2AtomicPaymentHistory,
} from './fixtures/atomic-payment-history.mjs';
import { callRuntime } from './runtime-client.mjs';

const runnerPath = process.env.DUEL_AI_RUNNER;
const execFileAsync = promisify(execFile);
const v2RunnerPath = process.env.DUEL_V2_RUNNER;
const v2CheckpointPath = process.env.V2_U81_CHECKPOINT;
const v2J4CheckpointPath = process.env.V2_J4_U20_CHECKPOINT;
const v2Policies = [v2U81G32Policy, v2U81BarePolicy, v2U81G64Policy]
  .map(policy => ({ ...policy, runnerToken: v2CheckpointPath }));
const v2J4Policies = [v2J4U20G32Policy, v2J4U20BarePolicy, v2J4U20G64Policy]
  .map(policy => ({ ...policy, runnerToken: v2J4CheckpointPath }));
const skipV2 = v2RunnerPath && v2CheckpointPath
  ? false
  : 'DUEL_V2_RUNNER and V2_U81_CHECKPOINT are required for the real V2 gate';
const skipV2J4 = v2RunnerPath && v2J4CheckpointPath
  ? false
  : 'DUEL_V2_RUNNER and V2_J4_U20_CHECKPOINT are required for the real V2 J4 u20 gate';

function v2Arguments(policy, mode) {
  return ['--mode', mode, '--policy', policy.runnerToken, '--policy-id', policy.policyId,
    '--policy-hash', policy.policyHash, '--search', policy.search];
}

function serveRequest(snapshot, fields) {
  return {
    game_action_registry_version: sessionContracts.gameActionRegistryVersion,
    game_action_registry_sha256: sessionContracts.gameActionRegistrySha256,
    chance_scope_registry_version: sessionContracts.chanceScopeRegistryVersion,
    chance_scope_registry_sha256: sessionContracts.chanceScopeRegistrySha256,
    ai_seat: snapshot.activePlayerId - 1,
    chance_tape: snapshot.chance.tape.slice(0, snapshot.chance.cursor),
    ...fields,
  };
}

test('DinoBoard commits a Decree payment and validates the resulting PHP history', {
  skip: process.env.DUEL_DINO_RUNNER && process.env.DINO_MODEL_DIR
    ? false : 'DUEL_DINO_RUNNER and DINO_MODEL_DIR are required for DinoBoard',
}, async t => {
  const worker = new AiWorker({
    runnerPath: process.env.DUEL_DINO_RUNNER,
    policy: { ...dinoBoardExpertPolicy, runnerToken: process.env.DINO_MODEL_DIR },
    timeoutMs: 60000,
  });
  t.after(() => worker.close());
  const replayed = await callRuntime({
    type: 'replay', rootSeed: 2, canonicalHistory: v2AtomicPaymentHistory, viewerId: 1, rulesOnly: true,
  });
  assert.equal(replayed.ok, true, replayed.error);
  const request = serveRequest(replayed.snapshot, {
    request_id: 'dino-payment',
    root_seed: 2,
    decision_index: v2AtomicPaymentDecisionIndex,
    history: v2AtomicPaymentHistory,
  });
  for (const [change, code] of [
    [{ game_action_registry_sha256: 'other' }, 'invalid_request'],
    [{ snapshot: {} }, 'invalid_request'],
    [{ decision_index: 0 }, 'replay_mismatch'],
    [{ chance_tape: request.chance_tape.slice(1) }, 'replay_mismatch'],
  ]) {
    const failed = await worker.request({ ...request, ...change });
    assert.equal(failed.error.code, code);
  }
  const result = await worker.request(request);
  assert.equal(result.ok, true, result.error?.message);
  assert.equal(result.canonical_actions.length, 2);
  assert.equal(result.canonical_action, 'construct_building(buildingId=40)');
  assert.match(result.canonical_actions[1], /^choose_payment_symbol\(/);
  const committed = await callRuntime({
    type: 'canonical_action', snapshot: replayed.snapshot, viewerId: 1, rulesOnly: true,
    actionId: result.action_id, canonicalAction: result.canonical_action,
    paymentActionId: result.action_ids[1], paymentCanonicalAction: result.canonical_actions[1],
  });
  assert.equal(committed.ok, true, committed.error);
  assert.deepEqual(committed.canonicalActions, result.canonical_actions);
  const restored = await worker.request(serveRequest(committed.snapshot, {
    request_id: 'dino-recover', root_seed: 2, ai_seat: request.ai_seat, validate_only: true,
    decision_index: request.decision_index + 2,
    history: [...request.history, ...result.canonical_actions],
  }));
  assert.equal(restored.ok, true, restored.error?.message);
  assert.equal(restored.validation.actor, committed.snapshot.activePlayerId - 1);
  assert.equal(restored.validation.ai_decision_count, request.decision_index + 2);
});

function send(child, lines, request) {
  child.stdin.write(`${JSON.stringify(request)}\n`);
  return lines[Symbol.asyncIterator]().next().then(result => {
    if (result.done) throw new Error('AI worker stopped without a response');
    return JSON.parse(result.value);
  });
}

async function createRunner(t, source) {
  const directory = await mkdtemp(join(tmpdir(), 'sevenwondersduel-failure-runner-'));
  const path = join(directory, 'runner.mjs');
  await writeFile(path, `#!/usr/bin/env node\n${source}`, { mode: 0o755 });
  t.after(() => rm(directory, { recursive: true, force: true }));
  return path;
}

test('worker transport failures use worker_failed and the default timeout is five seconds', async t => {
  const idle = new AiWorker({ runnerPath: '/unused', policy: greedyPolicy });
  assert.equal(idle.timeoutMs, 5000);

  const cases = {
    exit: 'process.exit(7);',
    'invalid JSON': "console.log('not-json'); process.stdin.resume();",
  };
  for (const [name, source] of Object.entries(cases)) {
    await t.test(name, async () => {
      const worker = new AiWorker({
        runnerPath: await createRunner(t, source),
        policy: greedyPolicy,
        timeoutMs: 100,
      });
      await assert.rejects(worker.start(), error => error.code === 'worker_failed');
    });
  }

  await t.test('timeout', async () => {
    const worker = new AiWorker({
      runnerPath: await createRunner(t, `
await new Promise(resolve => setTimeout(resolve, 1200));
console.log(JSON.stringify({
  ok: true,
  type: 'ready',
  policy_id: '${greedyPolicy.policyId}',
  policy_hash: '${greedyPolicy.policyHash}',
  policy_token: '${greedyPolicy.id}',
}));
process.stdin.resume();
`),
      policy: greedyPolicy,
    });
    const startedAt = Date.now();
    await assert.rejects(worker.request({ request_id: 'timeout' }), error =>
      error.code === 'worker_failed' && /timed out/.test(error.message));
    // The decision budget starts once the worker is ready, so a slow model
    // load (1.2 s here) does not consume the move's thinking time.
    const duration = Date.now() - startedAt;
    assert.ok(duration >= 6050 && duration < 7000, `timeout took ${duration}ms`);
  });
});

test('worker preserves structured policy and contract errors', async t => {
  for (const code of ['policy_failed', 'replay_mismatch']) {
    await t.test(code, async () => {
      const worker = new AiWorker({
        runnerPath: await createRunner(t, `
import { createInterface } from 'node:readline';
console.log(JSON.stringify({
  ok: true,
  type: 'ready',
  policy_id: '${greedyPolicy.policyId}',
  policy_hash: '${greedyPolicy.policyHash}',
  policy_token: '${greedyPolicy.id}',
}));
createInterface({ input: process.stdin }).on('line', line => {
  const request = JSON.parse(line);
  console.log(JSON.stringify({
    ok: false,
    request_id: request.request_id,
    error: { code: '${code}', message: '${code} fixture' },
  }));
});
`),
        policy: greedyPolicy,
      });
      try {
        const response = await worker.request({ request_id: code });
        assert.equal(response.error.code, code);
      } finally {
        worker.close();
      }
    });
  }
});

test('worker ignores a late response from an already failed request', async t => {
  const worker = new AiWorker({
    runnerPath: await createRunner(t, `
import { createInterface } from 'node:readline';
console.log(JSON.stringify({
  ok: true,
  type: 'ready',
  policy_id: '${greedyPolicy.policyId}',
  policy_hash: '${greedyPolicy.policyHash}',
  policy_token: '${greedyPolicy.id}',
}));
let count = 0;
createInterface({ input: process.stdin }).on('line', line => {
  const request = JSON.parse(line);
  count += 1;
  if (count === 1) {
    console.log(JSON.stringify({
      ok: false,
      request_id: request.request_id,
      error: { code: 'policy_failed', message: 'first failed' },
    }));
    setTimeout(() => console.log(JSON.stringify({
      ok: true,
      request_id: request.request_id,
      action_id: 99,
      canonical_action: 'stale_action',
      policy_id: '${greedyPolicy.policyId}',
      policy_hash: '${greedyPolicy.policyHash}',
      policy_token: '${greedyPolicy.id}',
    })), 10);
    return;
  }
  setTimeout(() => console.log(JSON.stringify({
    ok: true,
    request_id: request.request_id,
    action_id: 1,
    canonical_action: 'select_wonder(wonderId=2)',
    policy_id: '${greedyPolicy.policyId}',
    policy_hash: '${greedyPolicy.policyHash}',
    policy_token: '${greedyPolicy.id}',
  })), 30);
});
`),
    policy: greedyPolicy,
  });
  try {
    const failed = await worker.request({ request_id: 'old' });
    const retried = await worker.request({ request_id: 'new' });
    assert.equal(failed.error.code, 'policy_failed');
    assert.equal(retried.request_id, 'new');
    assert.equal(retried.action_id, 1);
  } finally {
    worker.close();
  }
});

test('worker rejects successful responses with mismatched policy metadata', async t => {
  const mismatches = [
    { policy_id: '1' },
    { policy_hash: 'wrong' },
    { policy_token: '/tmp/wrong-policy.ts' },
  ];
  for (const mismatch of mismatches) {
    await t.test(Object.keys(mismatch)[0], async () => {
      const worker = new AiWorker({ runnerPath: '/unused', policy: ppo50mPolicy });
      worker.ready = true;
      const pending = new Promise((resolve, reject) => {
        worker.pending.set('mismatch', {
          resolve,
          reject,
          timer: setTimeout(() => reject(new Error('response was not rejected')), 1000),
        });
      });
      worker.onLine(JSON.stringify({
        ok: true,
        request_id: 'mismatch',
        policy_id: ppo50mPolicy.policyId,
        policy_hash: ppo50mPolicy.policyHash,
        policy_token: ppo50mPolicy.runnerToken,
        ...mismatch,
      }));
      await assert.rejects(pending, error => error.code === 'policy_unavailable');
    });
  }
});

test('PPO worker sends the portable TorchScript policy contract', async t => {
  const directory = await mkdtemp(join(tmpdir(), 'sevenwondersduel-torchscript-runner-'));
  const fakePolicyPath = join(directory, 'policy.ts');
  const fakeRunnerPath = join(directory, 'runner.mjs');
  await writeFile(fakePolicyPath, 'portable protocol fixture');
  await writeFile(fakeRunnerPath, `#!/usr/bin/env node
import { createInterface } from 'node:readline';
const args = process.argv.slice(2);
const value = name => args[args.indexOf(name) + 1];
const policy = {
  id: value('--policy-id'),
  hash: value('--policy-hash'),
  token: value('--policy'),
};
console.log(JSON.stringify({
  ok: true,
  type: 'ready',
  policy_id: policy.id,
  policy_hash: policy.hash,
  policy_token: policy.token,
}));
createInterface({ input: process.stdin }).on('line', line => {
  const request = JSON.parse(line);
  console.log(JSON.stringify({
    ok: true,
    request_id: request.request_id,
    action_id: 0,
    canonical_action: 'fixture_action',
    policy_id: policy.id,
    policy_hash: policy.hash,
    policy_token: policy.token,
  }));
});
`, { mode: 0o755 });
  t.after(() => rm(directory, { recursive: true, force: true }));
  const policy = { ...ppo50mPolicy, runnerToken: fakePolicyPath };
  const worker = new AiWorker({ runnerPath: fakeRunnerPath, policy });

  try {
    const response = await worker.request({ request_id: 'portable-ppo' });
    assert.equal(response.ok, true);
    assert.equal(response.policy_id, ppo50mPolicy.policyId);
    assert.equal(response.policy_hash, ppo50mPolicy.policyHash);
    assert.equal(response.policy_token, fakePolicyPath);
  } finally {
    worker.close();
  }
});

test('Greedy worker deterministically replays and commits one PHP-legal action', {
  skip: runnerPath ? false : 'DUEL_AI_RUNNER is required for the real worker gate',
}, async () => {
  const start = await callRuntime({
    type: 'bootstrap',
    seed: 7,
    chance: { mode: 'record' },
    rulesOnly: true,
  });
  const child = spawn(runnerPath, ['--mode', 'serve', '--policy', greedyPolicy.id]);
  const lines = createInterface({ input: child.stdout });
  let stderr = '';
  child.stderr.setEncoding('utf8');
  child.stderr.on('data', chunk => stderr += chunk);

  try {
    const readyResult = await lines[Symbol.asyncIterator]().next();
    assert.equal(readyResult.done, false, stderr);
    assert.deepEqual(JSON.parse(readyResult.value), {
      ok: true,
      type: 'ready',
      policy_id: greedyPolicy.policyId,
      policy_hash: greedyPolicy.policyHash,
      policy_token: greedyPolicy.id,
    });
    const request = {
      request_id: 'first',
      game_action_registry_version: sessionContracts.gameActionRegistryVersion,
      game_action_registry_sha256: sessionContracts.gameActionRegistrySha256,
      chance_scope_registry_version: sessionContracts.chanceScopeRegistryVersion,
      chance_scope_registry_sha256: sessionContracts.chanceScopeRegistrySha256,
      root_seed: 7,
      ai_seat: start.snapshot.activePlayerId - 1,
      decision_index: 0,
      chance_tape: start.chanceTape,
      history: [],
    };

    const validated = await send(child, lines, { ...request, validate_only: true });
    assert.deepEqual(validated, {
      ok: true,
      request_id: 'first',
      validation: {
        terminal: false,
        actor: start.snapshot.activePlayerId - 1,
        ai_decision_count: 0,
        history_size: 0,
        chance_cursor: start.chanceTape.length,
      },
      policy_id: greedyPolicy.policyId,
      policy_hash: greedyPolicy.policyHash,
      policy_token: greedyPolicy.id,
    });
    const wrongDecisionCount = await send(child, lines, {
      ...request,
      request_id: 'wrong-count',
      decision_index: 1,
      validate_only: true,
    });
    assert.equal(wrongDecisionCount.ok, false);
    assert.equal(wrongDecisionCount.request_id, 'wrong-count');
    assert.equal(wrongDecisionCount.error.code, 'replay_mismatch');

    const first = await send(child, lines, { ...request, include_legal_actions: true });
    const retry = await send(child, lines, { ...request, request_id: 'retry' });
    assert.equal(first.ok, true, first.error?.message);
    assert.equal(retry.ok, true, retry.error?.message);
    assert.equal(first.action_id, retry.action_id);
    assert.equal(first.canonical_action, retry.canonical_action);
    assert.deepEqual(first.action_ids, [first.action_id]);
    assert.deepEqual(first.canonical_actions, [first.canonical_action]);
    assert.equal(first.legal_action_count, first.legal_actions.length);
    assert.ok(first.legal_actions.includes(first.canonical_action));
    assert.equal(Object.hasOwn(retry, 'legal_actions'), false);
    assert.deepEqual(retry.action_ids, first.action_ids);
    assert.deepEqual(retry.canonical_actions, first.canonical_actions);
    assert.equal(first.policy_id, greedyPolicy.policyId);

    const committed = await callRuntime({
      type: 'canonical_action',
      snapshot: start.snapshot,
      viewerId: start.snapshot.activePlayerId,
      actionId: first.action_id,
      canonicalAction: first.canonical_action,
      rulesOnly: true,
    });
    assert.equal(committed.ok, true, committed.error);
    assert.equal(committed.canonicalAction, first.canonical_action);
    assert.notDeepEqual(committed.snapshot, start.snapshot);
  } finally {
    child.stdin.end();
    lines.close();
    child.kill();
  }
});

test('all three built-in workers return deterministic PHP-legal actions with exact metadata', {
  skip: runnerPath ? false : 'DUEL_AI_RUNNER is required for the real worker gate',
}, async t => {
  const start = await callRuntime({
    type: 'bootstrap',
    seed: 7,
    chance: { mode: 'record' },
    rulesOnly: true,
  });
  for (const policy of [uniformPolicy, greedyPolicy, oneStepPolicy]) {
    await t.test(policy.id, async () => {
      const worker = new AiWorker({ runnerPath, policy });
      const request = {
        request_id: `${policy.id}-first`,
        game_action_registry_version: sessionContracts.gameActionRegistryVersion,
        game_action_registry_sha256: sessionContracts.gameActionRegistrySha256,
        chance_scope_registry_version: sessionContracts.chanceScopeRegistryVersion,
        chance_scope_registry_sha256: sessionContracts.chanceScopeRegistrySha256,
        root_seed: 7,
        ai_seat: start.snapshot.activePlayerId - 1,
        decision_index: 0,
        chance_tape: start.chanceTape,
        history: [],
      };
      try {
        const first = await worker.request(request);
        const retry = await worker.request({ ...request, request_id: `${policy.id}-retry` });
        assert.equal(first.ok, true, first.error?.message);
        assert.equal(first.policy_id, policy.policyId);
        assert.equal(first.policy_hash, policy.policyHash);
        assert.equal(first.policy_token, policy.id);
        assert.equal(retry.action_id, first.action_id);
        assert.equal(retry.canonical_action, first.canonical_action);
        assert.deepEqual(first.action_ids, [first.action_id]);
        assert.deepEqual(first.canonical_actions, [first.canonical_action]);
        const committed = await callRuntime({
          type: 'canonical_action',
          snapshot: start.snapshot,
          viewerId: start.snapshot.activePlayerId,
          actionId: first.action_id,
          canonicalAction: first.canonical_action,
          rulesOnly: true,
        });
        assert.equal(committed.ok, true, committed.error);
      } finally {
        worker.close();
      }
    });
  }
});

test('real policies batch Decree construction and payment from one C++ baseline', {
  skip: runnerPath ? false : 'DUEL_AI_RUNNER is required for the atomic payment gate',
}, async t => {
  for (const policy of [greedyPolicy, oneStepPolicy]) {
    await t.test(policy.id, async () => {
      const args = ['--mode', 'atomic-payment', '--policy', policy.id];
      const first = JSON.parse((await execFileAsync(runnerPath, args)).stdout);
      const retry = JSON.parse((await execFileAsync(runnerPath, args)).stdout);
      assert.deepEqual(first, retry);
      assert.equal(first.policy_id, policy.policyId);
      assert.equal(first.policy_hash, policy.policyHash);
      assert.deepEqual(first.action_ids, [56, 4507]);
      assert.deepEqual(first.canonical_actions, [
        'construct_building(buildingId=39)',
        'choose_payment_symbol(clay)',
      ]);
      assert.deepEqual(first.ladder_action_ids, first.action_ids);
      assert.equal(first.ladder_agrees, true);
    });
  }
});

test('50M PPO worker validates the TorchScript contract and returns a PHP-legal action', {
  skip: runnerPath && existsSync(defaultPpoPolicyPath)
    ? false
    : 'DUEL_AI_RUNNER and the default PPO checkpoint are required for the real TorchScript gate',
}, async () => {
  const start = await callRuntime({
    type: 'bootstrap',
    seed: 7,
    chance: { mode: 'record' },
    rulesOnly: true,
  });
  const worker = new AiWorker({ runnerPath, policy: ppo50mPolicy, timeoutMs: 5000 });
  const request = {
    request_id: 'ppo-first',
    game_action_registry_version: sessionContracts.gameActionRegistryVersion,
    game_action_registry_sha256: sessionContracts.gameActionRegistrySha256,
    chance_scope_registry_version: sessionContracts.chanceScopeRegistryVersion,
    chance_scope_registry_sha256: sessionContracts.chanceScopeRegistrySha256,
    root_seed: 7,
    ai_seat: start.snapshot.activePlayerId - 1,
    decision_index: 0,
    chance_tape: start.chanceTape,
    history: [],
  };
  try {
    const first = await worker.request(request);
    const retry = await worker.request({ ...request, request_id: 'ppo-retry' });
    assert.equal(first.ok, true, first.error?.message);
    assert.equal(first.policy_id, ppo50mPolicy.policyId);
    assert.equal(first.policy_hash, ppo50mPolicy.policyHash);
    assert.equal(first.policy_token, defaultPpoPolicyPath);
    assert.equal(retry.action_id, first.action_id);
    assert.equal(retry.canonical_action, first.canonical_action);
    assert.deepEqual(first.action_ids, [first.action_id]);
    assert.deepEqual(first.canonical_actions, [first.canonical_action]);
    const committed = await callRuntime({
      type: 'canonical_action',
      snapshot: start.snapshot,
      viewerId: start.snapshot.activePlayerId,
      actionId: first.action_id,
      canonicalAction: first.canonical_action,
      rulesOnly: true,
    });
    assert.equal(committed.ok, true, committed.error);
  } finally {
    worker.close();
  }
});

test('all policies choose the same action across the four information-boundary fixtures', {
  skip: runnerPath ? false : 'DUEL_AI_RUNNER is required for the information-boundary gate',
}, async t => {
  for (const policy of [uniformPolicy, greedyPolicy, oneStepPolicy, ppo50mPolicy]) {
    await t.test(policy.id, {
      skip: policy === ppo50mPolicy && !existsSync(defaultPpoPolicyPath)
        ? 'the default PPO checkpoint is unavailable'
        : false,
    }, async () => {
      const token = policy.runnerToken ?? policy.id;
      const args = ['--mode', 'information-boundary', '--policy', token];
      if (policy.runnerToken) {
        args.push('--policy-id', policy.policyId, '--policy-hash', policy.policyHash);
      }
      const { stdout } = await execFileAsync(runnerPath, args, {
        timeout: 30000,
        maxBuffer: 1024 * 1024,
      });
      const result = JSON.parse(stdout);
      assert.equal(result.ok, true);
      assert.equal(result.policy_id, policy.policyId);
      assert.equal(result.policy_hash, policy.policyHash);
      assert.deepEqual(new Set(result.pairs.map(pair => pair.fixture)), new Set([
        'age_three_hidden_building',
        'private_conspiracy',
        'pantheon_private_selection',
        'agora_senate_endgame',
      ]));
      assert.ok(result.pairs.every(pair => pair.left_action === pair.right_action));
    });
  }
});

test('V2 u81 workers follow the serve protocol and its error codes', { skip: skipV2 }, async t => {
  const start = await callRuntime({
    type: 'bootstrap', seed: 7, chance: { mode: 'record' }, rulesOnly: true,
  });
  const request = serveRequest(start.snapshot, { root_seed: 7, decision_index: 0, history: [] });
  for (const policy of v2Policies) {
    await t.test(policy.id, async () => {
      const worker = new AiWorker({ runnerPath: v2RunnerPath, policy, timeoutMs: 30000 });
      let count = 0;
      const ask = fields => worker.request({ ...request, request_id: `${policy.id}-${count += 1}`, ...fields });
      try {
        assert.deepEqual(await ask({ request_id: 'validate', validate_only: true }), {
          ok: true,
          request_id: 'validate',
          validation: {
            terminal: false,
            actor: request.ai_seat,
            ai_decision_count: 0,
            history_size: 0,
            chance_cursor: request.chance_tape.length,
          },
          policy_id: policy.policyId,
          policy_hash: policy.policyHash,
          policy_token: policy.runnerToken,
        });
        const first = await ask({ include_legal_actions: true });
        // The action depends on what the AI knows, not on the root seed.
        const retry = await ask({ root_seed: 8 });
        assert.equal(first.ok, true, first.error?.message);
        assert.deepEqual(retry.action_ids, first.action_ids);
        assert.deepEqual(first.action_ids, [first.action_id]);
        assert.deepEqual(first.canonical_actions, [first.canonical_action]);
        assert.equal(first.legal_action_count, first.legal_actions.length);
        assert.ok(first.legal_actions.includes(first.canonical_action));
        assert.equal(Object.hasOwn(retry, 'legal_actions'), false);
        const failures = [
          [{ snapshot: {} }, 'invalid_request'],
          [{ game_action_registry_sha256: 'other' }, 'invalid_request'],
          [{ chance_scope_registry_version: 2 }, 'invalid_request'],
          [{ validate_only: 1 }, 'invalid_request'],
          [{ decision_index: 1 }, 'replay_mismatch'],
          [{ history: ['not_an_action()'] }, 'replay_mismatch'],
          [{ chance_tape: [] }, 'replay_mismatch'],
          [{ ai_seat: 1 - request.ai_seat }, 'not_ai_turn'],
        ];
        for (const [fields, code] of failures) {
          const failed = await ask(fields);
          assert.equal(failed.ok, false);
          assert.equal(failed.error.code, code, JSON.stringify(fields));
        }
        assert.deepEqual((await ask({})).action_ids, first.action_ids);
      } finally {
        worker.close();
      }
    });
  }
  await t.test('refuses a mode, hash or file that is not the pinned policy', async () => {
    const [g32, bare, g64] = v2Policies;
    for (const policy of [
      { ...g32, search: bare.search },
      { ...g32, search: g64.search },
      { ...g32, policyHash: ppo50mPolicy.policyHash },
      { ...g32, runnerToken: v2RunnerPath },
    ]) {
      const worker = new AiWorker({ runnerPath: v2RunnerPath, policy });
      await assert.rejects(worker.start(), error => error.code === 'policy_unavailable');
    }
  });
});

test('V2 u81 workers choose the same action across the four information-boundary fixtures', {
  skip: skipV2,
}, async t => {
  for (const policy of v2Policies) {
    await t.test(policy.id, async () => {
      const { stdout } = await execFileAsync(v2RunnerPath, v2Arguments(policy, 'information-boundary'));
      const result = JSON.parse(stdout);
      assert.equal(result.ok, true);
      assert.equal(result.policy_id, policy.policyId);
      assert.equal(result.policy_hash, policy.policyHash);
      assert.deepEqual(new Set(result.pairs.map(pair => pair.fixture)), new Set([
        'age_three_hidden_building',
        'private_conspiracy',
        'pantheon_private_selection',
        'agora_senate_endgame',
      ]));
      assert.ok(result.pairs.every(pair => pair.left_action === pair.right_action
        && pair.simulations === { g32: 32, g64: 64, bare: 0 }[policy.search]));
    });
  }
});

test('V2 u81 workers batch a Decree payment that PHP commits with its construction', {
  skip: skipV2,
}, async t => {
  const replayed = await callRuntime({
    type: 'replay', rootSeed: 2, canonicalHistory: v2AtomicPaymentHistory, viewerId: 1, rulesOnly: true,
  });
  assert.equal(replayed.ok, true, replayed.error);
  const request = serveRequest(replayed.snapshot, {
    request_id: 'payment',
    root_seed: 2,
    decision_index: v2AtomicPaymentDecisionIndex,
    history: v2AtomicPaymentHistory,
  });
  for (const policy of v2Policies) {
    await t.test(policy.id, async () => {
      const child = spawn(v2RunnerPath, v2Arguments(policy, 'atomic-payment'));
      const lines = createInterface({ input: child.stdout });
      const result = await send(child, lines, request);
      child.stdin.end();
      assert.equal(result.ok, true);
      assert.equal(result.ladder_agrees, true);
      assert.deepEqual(result.ladder_action_ids, result.action_ids);
      assert.equal(result.canonical_actions[0], 'construct_building(buildingId=40)');
      assert.match(result.canonical_actions[1], /^choose_payment_symbol\(/);
      const committed = await callRuntime({
        type: 'canonical_action',
        snapshot: replayed.snapshot,
        viewerId: replayed.snapshot.activePlayerId,
        actionId: result.action_ids[0],
        canonicalAction: result.canonical_actions[0],
        paymentActionId: result.action_ids[1],
        paymentCanonicalAction: result.canonical_actions[1],
        rulesOnly: true,
      });
      assert.equal(committed.ok, true, committed.error);
    });
  }
});

test('V2 J4 u20 workers follow the serve protocol and its error codes', { skip: skipV2J4 }, async t => {
  const start = await callRuntime({
    type: 'bootstrap', seed: 7, chance: { mode: 'record' }, rulesOnly: true,
  });
  const request = serveRequest(start.snapshot, { root_seed: 7, decision_index: 0, history: [] });
  for (const policy of v2J4Policies) {
    await t.test(policy.id, async () => {
      const worker = new AiWorker({ runnerPath: v2RunnerPath, policy, timeoutMs: 30000 });
      let count = 0;
      const ask = fields => worker.request({ ...request, request_id: `${policy.id}-${count += 1}`, ...fields });
      try {
        assert.deepEqual(await ask({ request_id: 'validate', validate_only: true }), {
          ok: true,
          request_id: 'validate',
          validation: {
            terminal: false,
            actor: request.ai_seat,
            ai_decision_count: 0,
            history_size: 0,
            chance_cursor: request.chance_tape.length,
          },
          policy_id: policy.policyId,
          policy_hash: policy.policyHash,
          policy_token: policy.runnerToken,
        });
        const first = await ask({ include_legal_actions: true });
        const retry = await ask({ root_seed: 8 });
        assert.equal(first.ok, true, first.error?.message);
        assert.deepEqual(retry.action_ids, first.action_ids);
        assert.deepEqual(first.action_ids, [first.action_id]);
        assert.deepEqual(first.canonical_actions, [first.canonical_action]);
        assert.equal(first.legal_action_count, first.legal_actions.length);
        assert.ok(first.legal_actions.includes(first.canonical_action));
        assert.equal(Object.hasOwn(retry, 'legal_actions'), false);
        const failures = [
          [{ snapshot: {} }, 'invalid_request'],
          [{ game_action_registry_sha256: 'other' }, 'invalid_request'],
          [{ chance_scope_registry_version: 2 }, 'invalid_request'],
          [{ validate_only: 1 }, 'invalid_request'],
          [{ decision_index: 1 }, 'replay_mismatch'],
          [{ history: ['not_an_action()'] }, 'replay_mismatch'],
          [{ chance_tape: [] }, 'replay_mismatch'],
          [{ ai_seat: 1 - request.ai_seat }, 'not_ai_turn'],
        ];
        for (const [fields, code] of failures) {
          const failed = await ask(fields);
          assert.equal(failed.ok, false);
          assert.equal(failed.error.code, code, JSON.stringify(fields));
        }
        assert.deepEqual((await ask({})).action_ids, first.action_ids);
      } finally {
        worker.close();
      }
    });
  }
  await t.test('refuses a mode, hash, policy ID or file that is not pinned V2 J4 u20', async () => {
    const [g32, bare, g64] = v2J4Policies;
    const wrongPolicies = [
      { ...g32, search: bare.search },
      { ...g32, search: g64.search },
      { ...g32, policyId: v2U81G32Policy.policyId },
      { ...g32, policyHash: v2U81G32Policy.policyHash },
      { ...g32, runnerToken: v2RunnerPath },
    ];
    if (v2CheckpointPath) {
      wrongPolicies.push({ ...g64, runnerToken: v2CheckpointPath });
      wrongPolicies.push({ ...v2U81G64Policy, runnerToken: v2J4CheckpointPath });
    }
    for (const policy of wrongPolicies) {
      const worker = new AiWorker({ runnerPath: v2RunnerPath, policy });
      await assert.rejects(worker.start(), error => error.code === 'policy_unavailable');
    }
  });
});

test('V2 J4 u20 workers choose the same action across the four information-boundary fixtures', {
  skip: skipV2J4,
}, async t => {
  for (const policy of v2J4Policies) {
    await t.test(policy.id, async () => {
      const { stdout } = await execFileAsync(v2RunnerPath, v2Arguments(policy, 'information-boundary'));
      const result = JSON.parse(stdout);
      assert.equal(result.ok, true);
      assert.equal(result.policy_id, policy.policyId);
      assert.equal(result.policy_hash, policy.policyHash);
      assert.deepEqual(new Set(result.pairs.map(pair => pair.fixture)), new Set([
        'age_three_hidden_building',
        'private_conspiracy',
        'pantheon_private_selection',
        'agora_senate_endgame',
      ]));
      assert.ok(result.pairs.every(pair => pair.left_action === pair.right_action
        && pair.simulations === { g32: 32, g64: 64, bare: 0 }[policy.search]));
    });
  }
});

test('V2 J4 u20 workers batch a Decree payment that PHP commits with its construction', {
  skip: skipV2J4,
}, async t => {
  const searchHistory = atomicPaymentHistory.slice(0, 72);
  const fixtures = new Map();
  for (const [key, history, decisionIndex] of [
    ['search', searchHistory, 41],
    ['bare', v2AtomicPaymentHistory, v2AtomicPaymentDecisionIndex],
  ]) {
    const replayed = await callRuntime({
      type: 'replay', rootSeed: 2, canonicalHistory: history, viewerId: 1, rulesOnly: true,
    });
    assert.equal(replayed.ok, true, replayed.error);
    fixtures.set(key, {
      snapshot: replayed.snapshot,
      request: serveRequest(replayed.snapshot, {
        request_id: `j4-payment-${key}`,
        root_seed: 2,
        decision_index: decisionIndex,
        history,
      }),
    });
  }
  for (const policy of v2J4Policies) {
    await t.test(policy.id, async () => {
      const { snapshot, request } = fixtures.get(policy.search === 'bare' ? 'bare' : 'search');
      const child = spawn(v2RunnerPath, v2Arguments(policy, 'atomic-payment'));
      const lines = createInterface({ input: child.stdout });
      const result = await send(child, lines, request);
      child.stdin.end();
      assert.equal(result.ok, true);
      assert.equal(result.ladder_agrees, true);
      assert.deepEqual(result.ladder_action_ids, result.action_ids);
      assert.equal(result.canonical_actions[0], 'construct_building(buildingId=40)');
      assert.match(result.canonical_actions[1], /^choose_payment_symbol\(/);
      const committed = await callRuntime({
        type: 'canonical_action',
        snapshot,
        viewerId: snapshot.activePlayerId,
        actionId: result.action_ids[0],
        canonicalAction: result.canonical_actions[0],
        paymentActionId: result.action_ids[1],
        paymentCanonicalAction: result.canonical_actions[1],
        rulesOnly: true,
      });
      assert.equal(committed.ok, true, committed.error);
    });
  }
});
