import assert from 'node:assert/strict';
import { mkdtemp, readdir, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import test from 'node:test';

import {
  createServer,
  isAiActionPath,
  isAiPoliciesPath,
  isPhpRuntimePath,
  phpRuntimeBodyLimit,
  resolveListenOptions,
  resolveStaticPath,
  actorSidecarPath,
} from './dev-server.mjs';
import {
  aiPolicies,
  createAiActionRequest,
  createAiSession,
  greedyPolicy,
  ppo50mPolicy,
} from './ai-session.mjs';
import { callRuntime } from './runtime-client.mjs';

const projectRoot = fileURLToPath(new URL('../', import.meta.url));
const runnerPath = process.env.DUEL_AI_RUNNER;
const builtinPolicyIds = new Set(aiPolicies.filter(policy => !policy.runnerToken).map(policy => policy.id));

async function createPolicyStatusRunner(t, { markerPath = null, ppoError = null } = {}) {
  const directory = await mkdtemp(join(tmpdir(), 'sevenwondersduel-policy-runner-'));
  const path = join(directory, 'runner.mjs');
  const source = `#!/usr/bin/env node
import { appendFileSync } from 'node:fs';
const args = process.argv.slice(2);
const value = name => {
  const index = args.indexOf(name);
  return index === -1 ? undefined : args[index + 1];
};
const token = value('--policy');
const markerPath = ${JSON.stringify(markerPath)};
if (markerPath) appendFileSync(markerPath, token + '\\n');
const builtins = {
  uniform: ['6146931107734637825', '554e49464f524d01'],
  'greedy:v1': ['7032185981609626786', '619757e46452cca2'],
  'one_step:v1': ['717146317535304579', '09f3d0c6b4abdb83'],
};
const error = ${JSON.stringify(ppoError)};
if (value('--policy-id') && error) {
  console.log(JSON.stringify({ ok: false, error: { code: 'policy_unavailable', message: error } }));
  process.exit(1);
}
const identity = value('--policy-id')
  ? [value('--policy-id'), value('--policy-hash')]
  : builtins[token];
console.log(JSON.stringify({
  ok: true,
  type: 'ready',
  policy_id: identity[0],
  policy_hash: identity[1],
  policy_token: token,
}));
process.stdin.resume();
`;
  await writeFile(path, source, { mode: 0o755 });
  t.after(() => rm(directory, { recursive: true, force: true }));
  return path;
}

async function withServer(run, options) {
  const server = createServer(options);
  await new Promise((resolve, reject) => {
    server.once('error', reject);
    server.listen(0, '127.0.0.1', resolve);
  });

  try {
    const { port } = server.address();
    await run(`http://127.0.0.1:${port}`);
  } finally {
    await new Promise(resolve => server.close(resolve));
  }
}

test('defaults to eth0 IPv4 on port 5101 and allows environment overrides', () => {
  const interfaces = {
    eth0: [
      { address: '::1', family: 'IPv6', internal: false },
      { address: '10.1.2.3', family: 'IPv4', internal: false },
    ],
  };

  assert.deepEqual(resolveListenOptions({ env: {}, interfaces }), {
    host: '10.1.2.3',
    port: 5101,
  });
  assert.deepEqual(resolveListenOptions({
    env: { HOST: '127.0.0.1', PORT: '6200' },
    interfaces,
  }), { host: '127.0.0.1', port: 6200 });
  assert.deepEqual(resolveListenOptions({ env: {}, interfaces: {} }), {
    host: '0.0.0.0',
    port: 5101,
  });
  assert.deepEqual(resolveListenOptions({ env: {}, interfaces: {
    eth0: [
      { address: '10.1.2.4', family: 4, internal: true },
      { address: '10.1.2.5', family: 4, internal: false },
    ],
  } }), { host: '10.1.2.5', port: 5101 });
});

test('/local/ resolves to the local entry page', () => {
  assert.equal(resolveStaticPath('/local/'), `${projectRoot}local/index.html`);
});

test('the AI menu follows catalog order and keeps Greedy selected by default', async () => {
  const html = await readFile(new URL('./index.html', import.meta.url), 'utf8');
  const inputs = [...html.matchAll(/<input type="radio" name="local-ai" value="([^"]+)"[^>]*>/g)];
  assert.deepEqual(inputs.map(match => match[1]), aiPolicies.map(policy => policy.id));
  assert.deepEqual(inputs.filter(match => match[0].includes('checked')).map(match => match[1]), [greedyPolicy.id]);
  assert.match(html, /<strong>DinoBoard 专家<\/strong>/);
  assert.match(html, /data-policy-reason="dinoboard-expert"/);
});

test('local entry exposes an accessible AI pause overlay and recovery actions', async () => {
  const html = await readFile(new URL('./index.html', import.meta.url), 'utf8');
  assert.match(html, /id="local-ai-paused"[^>]+role="alert"[^>]+aria-live="assertive"[^>]+hidden/);
  assert.match(html, /id="local-ai-retry"[^>]*>Retry same decision</);
  assert.match(html, /id="local-ai-paused-new-game"[^>]*>Start new match</);
});

test('/local/php-runtime is the PHP bridge route', () => {
  assert.equal(isPhpRuntimePath('/local/php-runtime'), true);
  assert.equal(isPhpRuntimePath('/local/php-runtime?seed=7'), true);
  assert.equal(isPhpRuntimePath('/local/php-runtime.php'), false);
});

test('AI routes match only their exact local endpoints', () => {
  assert.equal(isAiPoliciesPath('/local/ai-policies'), true);
  assert.equal(isAiPoliciesPath('/local/ai-policies?refresh=1'), true);
  assert.equal(isAiPoliciesPath('/local/ai-policy'), false);
  assert.equal(isAiActionPath('/local/ai-action'), true);
  assert.equal(isAiActionPath('/local/ai-action?request=1'), true);
  assert.equal(isAiActionPath('/local/ai-actions'), false);
});

test('PHP files are never exposed as static files', () => {
  assert.equal(resolveStaticPath('/local/php/BgaRuntime.php'), null);
});

test('static path resolution rejects traversal', () => {
  for (const path of [
    '/../package.json',
    '/local/../package.json',
    '/local/%2e%2e/package.json',
    '/local/%2e%2e%2fpackage.json',
  ]) {
    assert.equal(resolveStaticPath(path), null, path);
  }
});

test('static path resolution exposes only local runtime assets', () => {
  for (const path of [
    '/.env',
    '/.git/config',
    '/package.json',
    '/MAINTAINER_GUIDE.md',
    '/local/php/runtime.txt',
    '/local/dino/serve.py',
    '/local/dino/dinoboard_engine.so',
    '/local/dino/sevenwondersduel_2p.onnx',
    '/local/dino/sevenwondersduel_belief_2p%2Eonnx',
    '/artifacts/local-play/models/dinoboard/sevenwondersduel_2p.onnx',
    '/models/dinoboard/sevenwondersduel_2p.onnx',
  ]) {
    assert.equal(resolveStaticPath(path), null, path);
  }

  assert.equal(resolveStaticPath('/sevenwondersduel.js'), `${projectRoot}sevenwondersduel.js`);
  assert.equal(resolveStaticPath('/modules/js/CoinAnimator.js'), `${projectRoot}modules/js/CoinAnimator.js`);
  assert.equal(resolveStaticPath('/img/game_icon.png'), `${projectRoot}img/game_icon.png`);
});

test('static files are served without caching', async () => {
  await withServer(async baseUrl => {
    const response = await fetch(`${baseUrl}/local/runtime-client.mjs`);

    assert.equal(response.status, 200);
    assert.equal(response.headers.get('cache-control'), 'no-store');
    assert.match(await response.text(), /export function callRuntime/);
  });
});

test('missing production CSS is assembled from sorted css files in memory', async () => {
  const names = (await readdir(new URL('../css/', import.meta.url)))
    .filter(name => name.endsWith('.css'))
    .sort();
  const expected = (await Promise.all(names.map(name =>
    readFile(new URL(`../css/${name}`, import.meta.url), 'utf8')
  ))).join('\n');

  await withServer(async baseUrl => {
    const response = await fetch(`${baseUrl}/sevenwondersduel.css`);

    assert.equal(response.status, 200);
    assert.equal(response.headers.get('cache-control'), 'no-store');
    assert.equal(response.headers.get('content-type'), 'text/css; charset=utf-8');
    assert.equal(await response.text(), expected);
  });
});

test('POST /local/php-runtime forwards JSON to the PHP runtime', async () => {
  await withServer(async baseUrl => {
    const response = await fetch(`${baseUrl}/local/php-runtime`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ type: 'bootstrap', seed: 7 }),
    });
    const body = await response.json();

    assert.equal(response.status, 200);
    assert.equal(response.headers.get('cache-control'), 'no-store');
    assert.equal(body.ok, true);
    assert.equal(body.gamedatas.gamestate.name, 'selectWonder');
  });
});

test('PHP runtime rejects oversized request bodies before execution', async () => {
  await withServer(async baseUrl => {
    const response = await fetch(`${baseUrl}/local/php-runtime`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: 'x'.repeat(phpRuntimeBodyLimit + 1),
    });

    assert.equal(response.status, 413);
    assert.match((await response.json()).error, /too large/);
  });
});

test('PHP runtime terminates requests that exceed the execution timeout', async () => {
  await withServer(async baseUrl => {
    const response = await fetch(`${baseUrl}/local/php-runtime`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ type: 'bootstrap', seed: 1 }),
    });

    assert.equal(response.status, 504);
    assert.match((await response.json()).error, /timed out/);
  }, { runtimeTimeoutMs: 0 });
});

test('PHP runtime rejects requests beyond its concurrency limit', async () => {
  await withServer(async baseUrl => {
    const response = await fetch(`${baseUrl}/local/php-runtime`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ type: 'bootstrap', seed: 1 }),
    });

    assert.equal(response.status, 503);
    assert.match((await response.json()).error, /busy/);
  }, { runtimeConcurrencyLimit: 0 });
});

test('AI policy status keeps built-ins available when the PPO checkpoint is missing', async t => {
  const statusRunner = await createPolicyStatusRunner(t);
  await withServer(async baseUrl => {
    const response = await fetch(`${baseUrl}/local/ai-policies`);
    const body = await response.json();

    assert.equal(response.status, 200);
    assert.equal(body.ok, true);
    assert.deepEqual(body.policies.map(policy => policy.id), aiPolicies.map(policy => policy.id));
    assert.equal(body.policies.some(policy => Object.hasOwn(policy, 'runnerToken')), false);
    assert.deepEqual(
      body.policies.filter(policy => builtinPolicyIds.has(policy.id))
        .map(policy => policy.available),
      Array(5).fill(true),
    );
    const ppo = body.policies.find(policy => policy.id === ppo50mPolicy.id);
    assert.equal(ppo.available, false);
    assert.match(ppo.reason, /PPO_POLICY_PATH/);
  }, {
    aiRunnerPath: statusRunner,
    ppoPolicyPath: '/tmp/seven-wonders-duel-missing-policy.ts',
  });
});

test('AI policy status isolates a PPO checkpoint hash mismatch', async t => {
  const statusRunner = await createPolicyStatusRunner(t);
  const directory = await mkdtemp(join(tmpdir(), 'sevenwondersduel-policy-file-'));
  const policyPath = join(directory, 'policy.ts');
  await writeFile(policyPath, 'not the validated checkpoint');
  t.after(() => rm(directory, { recursive: true, force: true }));

  await withServer(async baseUrl => {
    const body = await (await fetch(`${baseUrl}/local/ai-policies`)).json();

    assert.deepEqual(
      body.policies.filter(policy => builtinPolicyIds.has(policy.id))
        .map(policy => policy.available),
      Array(5).fill(true),
    );
    const ppo = body.policies.find(policy => policy.id === ppo50mPolicy.id);
    assert.equal(ppo.available, false);
    assert.match(ppo.reason, /SHA256 mismatch/);
    assert.match(ppo.reason, /PPO_POLICY_PATH/);
  }, { aiRunnerPath: statusRunner, ppoPolicyPath: policyPath });
});

test('AI policy status isolates a PPO load failure', async t => {
  const statusRunner = await createPolicyStatusRunner(t, {
    ppoError: 'TorchScript load failed',
  });

  await withServer(async baseUrl => {
    const body = await (await fetch(`${baseUrl}/local/ai-policies?verify=ppo-50m`)).json();

    assert.deepEqual(
      body.policies.filter(policy => builtinPolicyIds.has(policy.id))
        .map(policy => policy.available),
      Array(5).fill(true),
    );
    const ppo = body.policies.find(policy => policy.id === ppo50mPolicy.id);
    assert.equal(ppo.available, false);
    assert.equal(ppo.reason, 'TorchScript load failed');
  }, {
    aiRunnerPath: statusRunner,
    ppoPolicyPath: '/tmp/seven-wonders-duel-invalid-policy.ts',
    hashPolicyFile: async () => ppo50mPolicy.policyHash,
  });
});

test('AI policy catalog starts only the explicitly verified worker', async t => {
  const directory = await mkdtemp(join(tmpdir(), 'sevenwondersduel-policy-marker-'));
  const markerPath = join(directory, 'started.txt');
  const statusRunner = await createPolicyStatusRunner(t, { markerPath });
  t.after(() => rm(directory, { recursive: true, force: true }));

  await withServer(async baseUrl => {
    const catalog = await (await fetch(`${baseUrl}/local/ai-policies`)).json();
    assert.equal(catalog.ok, true);
    await assert.rejects(readFile(markerPath), { code: 'ENOENT' });

    const verified = await (await fetch(
      `${baseUrl}/local/ai-policies?verify=greedy%3Av1`,
    )).json();
    assert.equal(verified.policies.find(policy => policy.id === greedyPolicy.id).available, true);
    assert.equal(await readFile(markerPath, 'utf8'), 'greedy:v1\n');
  }, {
    aiRunnerPath: statusRunner,
    ppoPolicyPath: '/tmp/seven-wonders-duel-missing-policy.ts',
  });
});

test('POST /local/ai-action reuses the worker and rejects PHP snapshots', {
  skip: runnerPath ? false : 'DUEL_AI_RUNNER is required for the real worker gate',
}, async () => {
  const bootstrap = await callRuntime({
    type: 'bootstrap',
    seed: 7,
    chance: { mode: 'record' },
    rulesOnly: true,
  });
  const session = createAiSession({
    snapshot: bootstrap.snapshot,
    humanSeat: 1,
    rootSeed: 7,
    sessionId: 'server-test',
  });
  const payload = createAiActionRequest(session, 'server-first');

  await withServer(async baseUrl => {
    const send = body => fetch(`${baseUrl}/local/ai-action`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(body),
    });
    const firstResponse = await send(payload);
    const first = await firstResponse.json();
    const retry = await (await send({
      ...payload,
      request: { ...payload.request, request_id: 'server-retry' },
    })).json();
    const rejectedResponse = await send({
      ...payload,
      request: { ...payload.request, snapshot: bootstrap.snapshot },
    });
    const rejected = await rejectedResponse.json();

    assert.equal(firstResponse.status, 200, JSON.stringify(first));
    assert.equal(first.ok, true, first.error?.message);
    assert.equal(retry.ok, true, retry.error?.message);
    assert.equal(first.action_id, retry.action_id);
    assert.equal(first.canonical_action, retry.canonical_action);
    assert.equal(rejectedResponse.status, 400);
    assert.equal(rejected.error.code, 'invalid_request');
  }, { aiRunnerPath: runnerPath });
});

test('failed AI requests discard the worker and retry without changing the decision payload', async t => {
  const directory = await mkdtemp(join(tmpdir(), 'sevenwondersduel-retry-runner-'));
  const runner = join(directory, 'runner.mjs');
  const eventsPath = join(directory, 'events.jsonl');
  await writeFile(runner, `#!/usr/bin/env node
import { appendFileSync, readFileSync } from 'node:fs';
import { createInterface } from 'node:readline';
const eventsPath = ${JSON.stringify(eventsPath)};
let launches = 0;
try {
  launches = readFileSync(eventsPath, 'utf8').trim().split('\\n')
    .filter(line => JSON.parse(line).type === 'start').length;
} catch {}
const launch = launches + 1;
appendFileSync(eventsPath, JSON.stringify({ type: 'start', launch, token: 'greedy:v1' }) + '\\n');
console.log(JSON.stringify({
  ok: true,
  type: 'ready',
  policy_id: '${greedyPolicy.policyId}',
  policy_hash: '${greedyPolicy.policyHash}',
  policy_token: '${greedyPolicy.id}',
}));
createInterface({ input: process.stdin }).on('line', line => {
  const request = JSON.parse(line);
  appendFileSync(eventsPath, JSON.stringify({ type: 'request', launch, request }) + '\\n');
  console.log(JSON.stringify(launch === 1 ? {
    ok: false,
    request_id: request.request_id,
    error: { code: 'policy_failed', message: 'controlled policy failure' },
  } : {
    ok: true,
    request_id: request.request_id,
    action_id: 0,
    canonical_action: 'select_wonder(wonderId=1)',
    policy_id: '${greedyPolicy.policyId}',
    policy_hash: '${greedyPolicy.policyHash}',
    policy_token: '${greedyPolicy.id}',
  }));
});
`, { mode: 0o755 });
  t.after(() => rm(directory, { recursive: true, force: true }));
  const session = createAiSession({
    snapshot: { activePlayerId: 1, chance: { cursor: 0, tape: [] } },
    humanSeat: 1,
    rootSeed: 7,
    sessionId: 'retry-server',
  });
  const firstPayload = createAiActionRequest(session, 'first-request');
  const retryPayload = {
    ...firstPayload,
    request: { ...firstPayload.request, request_id: 'retry-request' },
  };

  await withServer(async baseUrl => {
    const send = body => fetch(`${baseUrl}/local/ai-action`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(body),
    });
    const failed = await (await send(firstPayload)).json();
    const retried = await (await send(retryPayload)).json();
    assert.equal(failed.error.code, 'policy_failed');
    assert.equal(retried.ok, true, retried.error?.message);
  }, { aiRunnerPath: runner });

  const events = (await readFile(eventsPath, 'utf8')).trim().split('\n').map(JSON.parse);
  const starts = events.filter(event => event.type === 'start');
  const requests = events.filter(event => event.type === 'request');
  assert.deepEqual(starts.map(event => event.launch), [1, 2]);
  assert.ok(starts.every(event => event.token === greedyPolicy.id));
  assert.equal(requests.length, 2);
  assert.notEqual(requests[0].request.request_id, requests[1].request.request_id);
  const withoutId = request => ({ ...request, request_id: null });
  assert.deepEqual(withoutId(requests[0].request), withoutId(requests[1].request));
});

test('a worker that died while idle is not reported as verified and is replaced', async t => {
  const directory = await mkdtemp(join(tmpdir(), 'sevenwondersduel-dying-runner-'));
  const runner = join(directory, 'runner.mjs');
  const eventsPath = join(directory, 'events.txt');
  // Each launch reports ready, then exits shortly after, like a crashed worker.
  await writeFile(runner, `#!/usr/bin/env node
import { appendFileSync } from 'node:fs';
appendFileSync(${JSON.stringify(eventsPath)}, 'start\\n');
console.log(JSON.stringify({
  ok: true,
  type: 'ready',
  policy_id: '${greedyPolicy.policyId}',
  policy_hash: '${greedyPolicy.policyHash}',
  policy_token: '${greedyPolicy.id}',
}));
setTimeout(() => process.exit(3), 150);
`, { mode: 0o755 });
  t.after(() => rm(directory, { recursive: true, force: true }));

  await withServer(async baseUrl => {
    const status = async query => (await (await fetch(`${baseUrl}/local/ai-policies${query}`)).json())
      .policies.find(policy => policy.id === greedyPolicy.id);
    assert.equal((await status('?verify=greedy%3Av1')).verified, true);
    await new Promise(resolve => setTimeout(resolve, 600));
    assert.equal((await status('')).verified, false);
    assert.equal((await status('?verify=greedy%3Av1')).verified, true);
    const launches = (await readFile(eventsPath, 'utf8')).trim().split('\n').length;
    assert.equal(launches, 2);
  }, {
    aiRunnerPath: runner,
    ppoPolicyPath: '/tmp/seven-wonders-duel-missing-policy.ts',
  });
});

test('retry header discards a previously successful worker', async t => {
  const directory = await mkdtemp(join(tmpdir(), 'sevenwondersduel-restart-runner-'));
  const runner = join(directory, 'runner.mjs');
  const eventsPath = join(directory, 'events.jsonl');
  await writeFile(runner, `#!/usr/bin/env node
import { appendFileSync, readFileSync } from 'node:fs';
import { createInterface } from 'node:readline';
const eventsPath = ${JSON.stringify(eventsPath)};
let launches = 0;
try {
  launches = readFileSync(eventsPath, 'utf8').trim().split('\\n')
    .filter(line => JSON.parse(line).type === 'start').length;
} catch {}
const launch = launches + 1;
appendFileSync(eventsPath, JSON.stringify({ type: 'start', launch }) + '\\n');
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
    ok: true,
    request_id: request.request_id,
    action_id: 0,
    canonical_action: 'select_wonder(wonderId=1)',
    policy_id: '${greedyPolicy.policyId}',
    policy_hash: '${greedyPolicy.policyHash}',
    policy_token: '${greedyPolicy.id}',
  }));
});
`, { mode: 0o755 });
  t.after(() => rm(directory, { recursive: true, force: true }));
  const session = createAiSession({
    snapshot: { activePlayerId: 1, chance: { cursor: 0, tape: [] } },
    humanSeat: 1,
    rootSeed: 7,
    sessionId: 'restart-server',
  });

  await withServer(async baseUrl => {
    const send = (requestId, restart = false) => fetch(`${baseUrl}/local/ai-action`, {
      method: 'POST',
      headers: {
        'content-type': 'application/json',
        ...(restart ? { 'x-local-ai-restart': '1' } : {}),
      },
      body: JSON.stringify(createAiActionRequest(session, requestId)),
    });
    assert.equal((await (await send('first-request')).json()).ok, true);
    assert.equal((await (await send('retry-request', true)).json()).ok, true);
  }, { aiRunnerPath: runner });

  const events = (await readFile(eventsPath, 'utf8')).trim().split('\n').map(JSON.parse);
  assert.deepEqual(events.map(event => event.launch), [1, 2]);
});

test('602 sidecar paths follow the export script for any actor file name', () => {
  // export_s2_actor.py uses Path.with_suffix, which replaces the last suffix.
  assert.equal(actorSidecarPath('/models/s2-602/actor-00602.ts', '.status.json'),
    '/models/s2-602/actor-00602.status.json');
  assert.equal(actorSidecarPath('/m/actor-00602.pt', '.manifest.json'), '/m/actor-00602.manifest.json');
  assert.equal(actorSidecarPath('/m/actor', '.status.json'), '/m/actor.status.json');
  assert.equal(actorSidecarPath('/m.d/actor', '.status.json'), '/m.d/actor.status.json');
  assert.equal(actorSidecarPath('/m/actor.v2.ts', '.status.json'), '/m/actor.v2.status.json');
});
