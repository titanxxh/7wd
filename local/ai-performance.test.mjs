import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { once } from 'node:events';
import { readFile } from 'node:fs/promises';
import { performance } from 'node:perf_hooks';
import test from 'node:test';

import {
  greedyPolicy,
  oneStepPolicy,
  ppo50mPolicy,
  sessionContracts,
  uniformPolicy,
} from './ai-session.mjs';
import { AiWorker } from './ai-worker.mjs';
import { chooseAction } from './auto-player.mjs';
import { callRuntime } from './runtime-client.mjs';

const runnerPath = process.env.DUEL_AI_RUNNER;
const runPerformance = process.env.RUN_AI_PERFORMANCE === '1';

function percentile(values, fraction) {
  const sorted = [...values].sort((left, right) => left - right);
  return sorted[Math.ceil(sorted.length * fraction) - 1];
}

async function closeWorker(worker) {
  const child = worker.child;
  const exited = child && child.exitCode === null ? once(child, 'exit') : null;
  worker.close();
  if (exited) await exited;
}

async function peakRssKb(worker) {
  const status = await readFile(`/proc/${worker.child.pid}/status`, 'utf8');
  const value = status.match(/^VmHWM:\s+(\d+) kB$/m)?.[1];
  assert.ok(value, 'worker peak RSS is unavailable');
  return Number(value);
}

async function buildLateGameRequest() {
  const rootSeed = 23;
  const bootstrap = await callRuntime({
    type: 'bootstrap',
    seed: rootSeed,
    chance: { mode: 'record' },
    rulesOnly: true,
  });
  let response = await callRuntime({
    type: 'view',
    snapshot: bootstrap.snapshot,
    viewerId: bootstrap.snapshot.activePlayerId,
    rulesOnly: true,
  });
  const history = [];
  const trace = [];
  const decisionCounts = [0, 0];

  while (history.length < 80 && response.gamedatas.gamestate.name !== 'gameEnd') {
    const actor = response.snapshot.activePlayerId - 1;
    const choice = chooseAction(response, 'draw', trace);
    const payment = ['actionConstructBuilding', 'actionConstructWonder'].includes(choice.action)
      ? await callRuntime({
        type: 'payment_options',
        snapshot: response.snapshot,
        viewerId: actor + 1,
        action: choice.action,
        data: choice.data,
        rulesOnly: true,
      })
      : { ok: true, options: [] };
    assert.equal(payment.ok, true, payment.error);
    const committed = await callRuntime({
      type: 'action',
      snapshot: response.snapshot,
      viewerId: actor + 1,
      action: choice.action,
      data: choice.data,
      ...(payment.options.length === 0 ? {} : { paymentSymbol: payment.options[0].symbol }),
      rulesOnly: true,
    });
    assert.equal(committed.ok, true, committed.error);
    const canonicalActions = committed.canonicalActions ?? [committed.canonicalAction];
    assert.ok(canonicalActions.every(action => typeof action === 'string'));
    decisionCounts[actor] += canonicalActions.length;
    history.push(...canonicalActions);
    trace.push({ ...choice, succeeded: true });
    response = await callRuntime({
      type: 'view',
      snapshot: committed.snapshot,
      viewerId: committed.snapshot.activePlayerId,
      rulesOnly: true,
    });
  }

  assert.notEqual(response.gamedatas.gamestate.name, 'gameEnd');
  assert.ok(history.length >= 80);
  const aiSeat = response.snapshot.activePlayerId - 1;
  return {
    fixture: {
      rootSeed,
      aiSeat,
      historyLength: history.length,
      chanceEvents: response.snapshot.chance.cursor,
      canonicalHash: createHash('sha256').update(JSON.stringify(history)).digest('hex'),
    },
    request: {
      request_id: 'late-game',
      game_action_registry_version: sessionContracts.gameActionRegistryVersion,
      game_action_registry_sha256: sessionContracts.gameActionRegistrySha256,
      chance_scope_registry_version: sessionContracts.chanceScopeRegistryVersion,
      chance_scope_registry_sha256: sessionContracts.chanceScopeRegistrySha256,
      root_seed: rootSeed,
      ai_seat: aiSeat,
      decision_index: decisionCounts[aiSeat],
      chance_tape: response.snapshot.chance.tape.slice(0, response.snapshot.chance.cursor),
      history,
    },
  };
}

async function measurePersistentPolicy(policy, request) {
  const worker = new AiWorker({ runnerPath, policy });
  try {
    const warmup = await worker.request({ ...request, request_id: `${policy.id}-warmup` });
    assert.equal(warmup.ok, true, warmup.error?.message);
    const expected = warmup.canonical_actions;
    const durations = [];
    for (let index = 0; index < 100; index += 1) {
      const startedAt = performance.now();
      const decision = await worker.request({
        ...request,
        request_id: `${policy.id}-${index}`,
      });
      durations.push(performance.now() - startedAt);
      assert.equal(decision.ok, true, decision.error?.message);
      assert.equal(decision.policy_id, policy.policyId);
      assert.equal(decision.policy_hash, policy.policyHash);
      assert.deepEqual(decision.canonical_actions, expected);
    }
    return {
      policy: policy.id,
      samples: durations.length,
      p50Ms: percentile(durations, 0.5),
      p95Ms: percentile(durations, 0.95),
      maxMs: Math.max(...durations),
      peakRssKb: await peakRssKb(worker),
    };
  } finally {
    await closeWorker(worker);
  }
}

async function measurePpoColdStart(request, index) {
  const worker = new AiWorker({ runnerPath, policy: ppo50mPolicy });
  try {
    const startedAt = performance.now();
    const decision = await worker.request({
      ...request,
      request_id: `ppo-cold-${index}`,
    });
    const durationMs = performance.now() - startedAt;
    assert.equal(decision.ok, true, decision.error?.message);
    return { process: index + 1, durationMs, peakRssKb: await peakRssKb(worker) };
  } finally {
    await closeWorker(worker);
  }
}

test('all persistent policies meet replay latency and worker resource contracts', {
  skip: runnerPath && runPerformance
    ? false
    : 'DUEL_AI_RUNNER and RUN_AI_PERFORMANCE=1 are required for the performance gate',
  timeout: 120000,
}, async () => {
  const policyBytes = await readFile(ppo50mPolicy.runnerToken);
  assert.equal(createHash('sha256').update(policyBytes).digest('hex'), ppo50mPolicy.policyHash);
  const { fixture, request } = await buildLateGameRequest();
  const policies = [];
  for (const policy of [uniformPolicy, ppo50mPolicy, greedyPolicy, oneStepPolicy]) {
    const result = await measurePersistentPolicy(policy, request);
    assert.ok(result.p95Ms <= 100, `${policy.id} P95 was ${result.p95Ms} ms`);
    assert.ok(result.peakRssKb < 4 * 1024 * 1024, `${policy.id} RSS was ${result.peakRssKb} kB`);
    policies.push(result);
  }
  const ppoColdStarts = [];
  for (let index = 0; index < 3; index += 1) {
    const result = await measurePpoColdStart(request, index);
    assert.ok(result.durationMs <= 1000, `PPO cold start was ${result.durationMs} ms`);
    assert.ok(result.peakRssKb < 4 * 1024 * 1024, `PPO RSS was ${result.peakRssKb} kB`);
    ppoColdStarts.push(result);
  }
  console.log(`local AI performance acceptance: ${JSON.stringify({ fixture, policies, ppoColdStarts })}`);
});
