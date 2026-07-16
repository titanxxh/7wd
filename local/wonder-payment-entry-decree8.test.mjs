import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import test from 'node:test';

import { callRuntime } from './runtime-client.mjs';


const ROOT = fileURLToPath(new URL('..', import.meta.url));
const SEED_36_PREFIX = [
  ['actionSelectWonder', { wonderId: 11 }],
  ['actionSelectWonder', { wonderId: 12 }],
  ['actionSelectWonder', { wonderId: 5 }],
  ['actionSelectWonder', { wonderId: 13 }],
  ['actionChooseConspiracy', { conspiracyId: 9 }],
  ['actionChooseConspireRemnantPosition', { top: 0 }],
  ['actionSelectWonder', { wonderId: 1 }],
  ['actionSelectWonder', { wonderId: 4 }],
  ['actionDiscardBuilding', { buildingId: 76 }],
  ['actionDiscardBuilding', { buildingId: 77 }],
  ['actionChooseAndPlaceDivinity', { divinityId: 13, space: 1 }],
  ['actionDiscardBuilding', { buildingId: 3 }],
  ['actionDiscardBuilding', { buildingId: 8 }],
  ['actionDiscardBuilding', { buildingId: 16 }],
  ['actionConstructWonder', { buildingId: 23, wonderId: 6 }],
  ['actionChooseProgressTokenFromBox', { progressTokenId: 3 }],
];


function takeAction(result, action, data) {
  return callRuntime({
    type: 'action',
    snapshot: result.snapshot,
    action,
    data,
    viewerId: result.snapshot.activePlayerId,
  });
}


async function replay(result, actions) {
  for (const [action, data] of actions) {
    result = await takeAction(result, action, data);
    assert.equal(result.ok, true, `${action}: ${result.error}`);
  }
  return result;
}


function wonderCosts() {
  const source = [
    "require 'local/php/BgaRuntime.php';",
    "require_once 'material.inc.php';",
    '$costs = [];',
    'foreach (SWD\\Material::get()->wonders->array as $wonder) {',
    '  $costs[$wonder->id] = $wonder->cost;',
    '}',
    'echo json_encode($costs);',
  ].join('\n');
  return JSON.parse(execFileSync('php', ['-r', source], {
    cwd: ROOT,
    encoding: 'utf8',
  }));
}


function decree8Quotes(snapshot) {
  const source = [
    "require 'local/php/BgaRuntime.php';",
    "require_once 'material.inc.php';",
    '$snapshot = json_decode(stream_get_contents(STDIN), true);',
    'LocalStore::load($snapshot);',
    'LocalStore::setCurrentPlayerId(LocalStore::activePlayerId());',
    '$game = new LocalSevenWondersDuel();',
    '$player = SWD\\Player::getActive();',
    '$wonder = SWD\\Wonder::get(1);',
    '$quotes = [];',
    'foreach ([CLAY, WOOD, STONE, GLASS, PAPYRUS] as $symbol) {',
    '  try {',
    '    SWD\\PaymentPlan::forceDecreeIgnoredResource($symbol, $wonder, $player->id);',
    '    $payment = $player->getPaymentPlan($wonder);',
    '    $tradeCost = 0;',
    '    foreach ($payment->steps as $step) {',
    '      if (!in_array($step->resource, [COINS, LINKED_BUILDING], true)) {',
    '        $tradeCost += $step->cost;',
    '      }',
    '    }',
    "    $quotes[] = ['symbol' => $symbol, 'totalCost' => $payment->totalCost(), 'tradeCost' => $tradeCost];",
    '  } catch (BgaUserException) {',
    '  } finally {',
    '    SWD\\PaymentPlan::forceDecreeIgnoredResource(null);',
    '  }',
    '}',
    'echo json_encode($quotes);',
  ].join('\n');
  return JSON.parse(execFileSync('php', ['-r', source], {
    cwd: ROOT,
    input: JSON.stringify(snapshot),
    encoding: 'utf8',
  }));
}


test('all sixteen Wonders have resource-only printed costs', () => {
  const costs = wonderCosts();
  assert.deepEqual(Object.keys(costs).map(Number), Array.from({ length: 16 }, (_, index) => index + 1));
  for (const cost of Object.values(costs)) {
    assert.equal(Object.hasOwn(cost, 'coin'), false);
  }
});


test('Decree 8 equivalent payments normalize before the Wonder effect chain', async () => {
  let result = await callRuntime({ type: 'bootstrap', seed: 36 });
  result = await replay(result, SEED_36_PREFIX);

  const economy = result.snapshot.decks.progress_token.find(card => card.id === 3);
  const decree = result.snapshot.decks.decree.find(card => card.id === 8);
  assert.equal(economy.location, 2);
  assert.deepEqual(
    { location: decree.location, position: decree.location_arg, faceUp: decree.type_arg },
    { location: 'board', position: 11, faceUp: 1 },
  );

  result = await replay(result, [
    ['actionConstructBuilding', { buildingId: 75 }],
    ['actionPlaceInfluence', { chamber: 1 }],
  ]);
  const chamberOne = result.snapshot.decks.influence_cube
    .filter(card => card.location === 'chamber1');
  assert.equal(chamberOne.filter(card => card.type === 1).length, 1);
  assert.equal(chamberOne.filter(card => card.type === 2).length, 0);

  result = await replay(result, [
    ['actionDiscardBuilding', { buildingId: 1 }],
    ['actionChooseAndPlaceDivinity', { divinityId: 1, space: 2 }],
  ]);
  assert.equal(result.snapshot.activePlayerId, 1);
  assert.equal(result.gamedatas.gamestate.name, 'playerTurn');

  const request = {
    snapshot: result.snapshot,
    viewerId: 1,
    action: 'actionConstructWonder',
    data: { buildingId: 14, wonderId: 1 },
  };
  const options = await callRuntime({ type: 'payment_options', ...request });
  assert.equal(options.ok, true, options.error);
  assert.deepEqual(options.options, []);
  assert.deepEqual(options.snapshot, result.snapshot);
  assert.deepEqual(decree8Quotes(result.snapshot), [
    { symbol: 'stone', totalCost: 6, tradeCost: 6 },
    { symbol: 'papyrus', totalCost: 6, tradeCost: 6 },
  ]);

  const actorCoins = result.snapshot.players[1].player_coins;
  const opponentCoins = result.snapshot.players[2].player_coins;
  const wonderScore = result.snapshot.players[1].player_score_wonders;
  const built = await callRuntime({ type: 'action', ...request });
  assert.equal(built.ok, true, built.error);
  assert.equal(built.snapshot.players[1].player_coins, actorCoins - 6);
  assert.equal(built.snapshot.players[2].player_coins, opponentCoins + 6);
  assert.equal(built.snapshot.players[1].player_score_wonders, wonderScore + 9);
  assert.equal(built.snapshot.decks.building.find(card => card.id === 14).location, 'wonder1');
  assert.equal(built.gamedatas.gamestate.name, 'playerTurn');
  assert.equal(built.snapshot.activePlayerId, 2);
});
