import assert from 'node:assert/strict';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

import { playDeterministicGame, scenarioSeeds } from './auto-player.mjs';
import { createServer } from './dev-server.mjs';

const requiredMechanisms = [
  'conspiracy-prepared',
  'conspiracy-triggered',
  'decree-controlled',
  'divinity-activated',
  'divinity-placed',
  'influence-placed',
  'mythology-resolved',
  'offering-used',
  'pantheon-wonder-resolved',
  'senate-control-changed',
];

export function validateLocalSmokeResult(result) {
  assert.equal(result.page, true, 'local page must load');
  assert.equal(result.productionCss, true, 'production CSS must load');
  assert.equal(result.productionJavaScript, true, 'production JavaScript must load');
  assert.equal(result.pantheon, 1, 'Pantheon must be enabled');
  assert.equal(result.agora, 1, 'Agora must be enabled');
  assert.equal(result.state, 'gameEnd', 'coverage game must reach gameEnd');
  assert.ok(result.steps > 73 && result.steps < 240, 'coverage game step count must stay bounded');
  assert.deepEqual(result.mechanisms, requiredMechanisms, 'coverage game must exercise every required mechanism');
  return result;
}

async function post(baseUrl, request) {
  const response = await fetch(`${baseUrl}/local/php-runtime`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(request),
  });
  const result = await response.json();
  if (!response.ok || !result.ok) throw new Error(result.error || `Local runtime returned ${response.status}`);
  return result;
}

export async function runLocalSmoke() {
  const server = createServer();
  await new Promise((resolveListen, reject) => {
    server.once('error', reject);
    server.listen(0, '127.0.0.1', resolveListen);
  });

  try {
    const baseUrl = `http://127.0.0.1:${server.address().port}`;
    const [page, productionCss, productionJavaScript] = await Promise.all([
      fetch(`${baseUrl}/local/`),
      fetch(`${baseUrl}/sevenwondersduel.css`),
      fetch(`${baseUrl}/sevenwondersduel.js`),
    ]);
    const game = await playDeterministicGame({
      callRuntime: request => post(baseUrl, request),
      seed: scenarioSeeds.coverage,
      profile: 'coverage',
      maxSteps: 240,
    });

    return validateLocalSmokeResult({
      page: page.ok,
      productionCss: productionCss.ok,
      productionJavaScript: productionJavaScript.ok,
      pantheon: game.result.gamedatas.pantheon,
      agora: game.result.gamedatas.agora,
      state: game.result.gamedatas.gamestate.name,
      steps: game.history.length,
      mechanisms: [...game.mechanisms].sort(),
    });
  } finally {
    await new Promise(resolveClose => server.close(resolveClose));
  }
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  runLocalSmoke().then(result => console.log(JSON.stringify(result, null, 2))).catch(error => {
    console.error(error);
    process.exitCode = 1;
  });
}
