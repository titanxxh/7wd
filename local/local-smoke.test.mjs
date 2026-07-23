import assert from 'node:assert/strict';
import test from 'node:test';

import { runLocalSmoke, validateLocalSmokeResult } from './local-smoke.mjs';

test('local smoke validation rejects incomplete CLI results', () => {
  assert.throws(
    () => validateLocalSmokeResult({
      page: false,
      productionCss: true,
      productionJavaScript: true,
      pantheon: 1,
      agora: 1,
      state: 'playerTurn',
      steps: 95,
      mechanisms: [],
    }),
    /local page must load/,
  );
});

test('local smoke serves production assets and completes the deterministic expansion coverage game', async () => {
  const result = await runLocalSmoke();

  assert.equal(result.page, true);
  assert.equal(result.productionCss, true);
  assert.equal(result.productionJavaScript, true);
  assert.equal(result.pantheon, 1);
  assert.equal(result.agora, 1);
  assert.equal(result.state, 'gameEnd');
  assert.ok(result.steps > 73 && result.steps < 240);
  assert.deepEqual(result.mechanisms, [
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
  ]);
});
