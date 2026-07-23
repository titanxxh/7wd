import assert from 'node:assert/strict';
import test from 'node:test';

import { chooseAction } from './auto-player.mjs';
import { callRuntime } from './runtime-client.mjs';

const seeds = { 1: 3, 2: 2, 3: 5, 4: 2, 5: 4, 7: 3, 8: 2 };
const fixtures = new Map();

function takeAction(result, action, data, paymentSymbol) {
  return callRuntime({
    type: 'action',
    snapshot: result.snapshot,
    action,
    data,
    paymentSymbol,
    viewerId: result.snapshot.activePlayerId,
  });
}

function availableBuilding(result) {
  return result.gamedatas.gamestate.args.draftpool.cards.find(card => card.available);
}

async function reachWonderTurn(wonderId, seed = seeds[wonderId]) {
  let result = await callRuntime({ type: 'bootstrap', seed });
  const history = [];
  for (let step = 0; step < 180; step += 1) {
    const view = await callRuntime({
      type: 'view',
      snapshot: result.snapshot,
      viewerId: result.snapshot.activePlayerId,
    });
    const { name, args = {} } = view.gamedatas.gamestate;
    if (name === 'playerTurn') {
      const playerId = view.gamedatas.me_id;
      const wonder = args.wondersSituation[playerId]
        .find(candidate => candidate.wonder === wonderId && !candidate.constructed);
      const building = args.draftpool.cards.find(candidate => candidate.available);
      if (wonder && building && wonder.cost <= args.playersSituation[playerId].coins) {
        return { ...result, gamedatas: view.gamedatas };
      }
    }
    let choice;
    if (name === 'chooseDivinityDeck') {
      const type = Number(Object.entries(args.deckCounts).find(([, count]) => count > 0)[0]);
      choice = { action: 'actionChooseDivinityDeck', data: { type } };
    } else if (name === 'chooseDivinityFromDeck') {
      const ids = Object.keys(args.divinities).map(Number).sort((left, right) => left - right);
      choice = { action: 'actionChooseDivinityFromDeck', data: { divinityId: ids[0] } };
      if (ids.length > 2) choice.data.divinityIdToTop = ids[1];
    } else if (name === 'chooseDiscardedBuilding') {
      const building = result.snapshot.decks.building.find(card => card.location === 'discard');
      choice = { action: 'actionChooseDiscardedBuilding', data: { buildingId: building.id } };
    } else {
      choice = chooseAction(view, 'draw', history);
    }
    history.push({ step, state: name, ...choice, succeeded: true });
    result = await takeAction(result, choice.action, choice.data);
    assert.equal(result.ok, true, result.error);
  }
  assert.fail(`Wonder ${wonderId} did not reach a construction turn`);
}

async function wonderTurn(wonderId, seed = seeds[wonderId]) {
  const key = `${wonderId}:${seed}`;
  if (!fixtures.has(key)) fixtures.set(key, reachWonderTurn(wonderId, seed));
  return structuredClone(await fixtures.get(key));
}

async function constructWonder(wonderId, mutate = () => {}, seed = seeds[wonderId]) {
  const turn = await wonderTurn(wonderId, seed);
  const playerId = turn.snapshot.activePlayerId;
  const sacrifice = availableBuilding(turn).building;
  const wonder = turn.gamedatas.gamestate.args.wondersSituation[playerId]
    .find(candidate => candidate.wonder === wonderId);
  mutate(turn.snapshot, playerId, sacrifice);
  const result = await takeAction(turn, 'actionConstructWonder', {
    buildingId: sacrifice,
    wonderId,
  });
  assert.equal(result.ok, true, result.error);
  return { turn, result, playerId, sacrifice, wonder };
}

async function removeWonder(result, wonderId, actor) {
  const snapshot = structuredClone(result.snapshot);
  snapshot.stateId = 51;
  snapshot.activePlayerId = actor;
  snapshot.currentPlayerId = actor;
  snapshot.globalVarchars[36] = JSON.stringify(['playerTurn']);
  const anubis = snapshot.decks.divinity.find(card => card.id === 10);
  anubis.location = actor;
  anubis.location_arg = 10;
  const removed = await takeAction(
    { ...result, snapshot },
    'actionDeconstructWonder',
    { wonderId },
  );
  assert.equal(removed.ok, true, removed.error);
  return removed;
}

async function rebuildWonder(result, wonderId, playerId) {
  const snapshot = structuredClone(result.snapshot);
  snapshot.stateId = 30;
  snapshot.activePlayerId = playerId;
  snapshot.currentPlayerId = playerId;
  snapshot.players[playerId].player_coins = 100;
  snapshot.globalVarchars[36] = JSON.stringify(['nextPlayerTurn']);
  const view = await callRuntime({ type: 'view', snapshot, viewerId: playerId });
  const fixture = { ...result, snapshot, gamedatas: view.gamedatas };
  const sacrifice = availableBuilding(fixture).building;
  const wonder = view.gamedatas.gamestate.args.wondersSituation[playerId]
    .find(candidate => candidate.wonder === wonderId);
  const rebuilt = await takeAction(fixture, 'actionConstructWonder', {
    buildingId: sacrifice,
    wonderId,
  });
  assert.equal(rebuilt.ok, true, rebuilt.error);
  return { rebuilt, wonder };
}

async function paymentFixture(result, playerId, buildingId) {
  const snapshot = structuredClone(result.snapshot);
  snapshot.stateId = 30;
  snapshot.activePlayerId = playerId;
  snapshot.currentPlayerId = playerId;
  snapshot.players[playerId].player_coins = 100;
  snapshot.globalVarchars[36] = JSON.stringify(['nextPlayerTurn']);
  for (const card of snapshot.decks.building) {
    if (Number(card.location) === 1 || Number(card.location) === 2) {
      card.location = 'box';
      card.location_arg = 0;
    }
  }
  const view = await callRuntime({ type: 'view', snapshot, viewerId: playerId });
  const available = availableBuilding({ ...result, snapshot, gamedatas: view.gamedatas });
  const current = snapshot.decks.building.find(card => card.id === available.building);
  const target = snapshot.decks.building.find(card => card.id === buildingId);
  const previous = { location: target.location, location_arg: target.location_arg };
  target.location = current.location;
  target.location_arg = current.location_arg;
  current.location = previous.location;
  current.location_arg = previous.location_arg;
  snapshot.globalVarchars[23] = JSON.stringify([buildingId]);
  const refreshed = await callRuntime({ type: 'view', snapshot, viewerId: playerId });
  const card = refreshed.gamedatas.gamestate.args.draftpool.cards
    .find(candidate => candidate.building === buildingId);
  assert.equal(card.available, true);
  return { snapshot, gamedatas: refreshed.gamedatas, card };
}

async function buildingPayment(result, playerId, buildingId) {
  const fixture = await paymentFixture(result, playerId, buildingId);
  const request = {
    snapshot: fixture.snapshot,
    viewerId: playerId,
    action: 'actionConstructBuilding',
    data: { buildingId },
  };
  const options = await callRuntime({ type: 'payment_options', ...request });
  assert.equal(options.ok, true, options.error);
  const paid = await callRuntime({ type: 'action', ...request });
  assert.equal(paid.ok, true, paid.error);
  return { fixture, options: options.options, paid };
}

test('W01 removal subtracts nine points and rebuilding restores them', async () => {
  const { result, playerId } = await constructWonder(1);
  const builtScore = result.snapshot.players[playerId].player_score_wonders;
  const removed = await removeWonder(result, 1, playerId);
  assert.equal(removed.snapshot.players[playerId].player_score_wonders, builtScore - 9);
  const { rebuilt } = await rebuildWonder(removed, 1, playerId);
  assert.equal(rebuilt.snapshot.players[playerId].player_score_wonders, builtScore);
});

test('W02 pauses at an Agora military token and resumes its second step', async () => {
  const { result, playerId } = await constructWonder(2, snapshot => {
    snapshot.globals.conflict_pawn_position = 2;
    snapshot.globals.military_token3 = 2;
  });
  assert.equal(playerId, 1);
  assert.equal(result.snapshot.globals.conflict_pawn_position, 3);
  assert.equal(result.gamedatas.gamestate.name, 'placeInfluence');
  const resumed = await takeAction(result, 'actionPlaceInfluence', { chamber: 1 });
  assert.equal(resumed.ok, true, resumed.error);
  assert.equal(resumed.snapshot.globals.conflict_pawn_position, 4);
});

test('W02 removal never reverses resolved military movement', async () => {
  const { result, playerId } = await constructWonder(2);
  const conflict = result.snapshot.globals.conflict_pawn_position;
  const removed = await removeWonder(result, 2, playerId);
  assert.equal(removed.snapshot.globals.conflict_pawn_position, conflict);
});

test('W03 raw-resource choice covers wood clay or stone but only one unit', async () => {
  const { result, playerId } = await constructWonder(3);
  for (const buildingId of [9, 10, 23]) {
    const { paid } = await buildingPayment(result, playerId, buildingId);
    assert.equal(paid.snapshot.players[playerId].player_coins, 100, `building ${buildingId}`);
  }
  const { paid } = await buildingPayment(result, playerId, 29);
  assert.equal(paid.snapshot.players[playerId].player_coins, 98);
});

test('W03 excludes manufactured resources and cannot pay for itself', async () => {
  const turn = await wonderTurn(3);
  const playerId = turn.snapshot.activePlayerId;
  const wonder = turn.gamedatas.gamestate.args.wondersSituation[playerId]
    .find(candidate => candidate.wonder === 3);
  assert.equal(wonder.cost, 8);
  assert.ok(wonder.payment.steps.every(step => step.itemId !== 3));
  for (const buildingId of [14, 16]) {
    const { paid } = await buildingPayment((await constructWonder(3)).result, playerId, buildingId);
    assert.equal(paid.snapshot.players[playerId].player_coins, 98, `building ${buildingId}`);
  }
});

test('W03 resource choice follows construction removal and rebuild lifecycle', async () => {
  const { result, playerId } = await constructWonder(3);
  assert.equal((await paymentFixture(result, playerId, 9)).card.cost[playerId], 0);
  const removed = await removeWonder(result, 3, playerId);
  assert.equal((await paymentFixture(removed, playerId, 9)).card.cost[playerId], 2);
  const { rebuilt } = await rebuildWonder(removed, 3, playerId);
  assert.equal((await paymentFixture(rebuilt, playerId, 9)).card.cost[playerId], 0);
});

test('W04 removal preserves its resolved twelve-coin reward', async () => {
  const { result, playerId } = await constructWonder(4);
  const coins = result.snapshot.players[playerId].player_coins;
  const removed = await removeWonder(result, 4, playerId);
  assert.equal(removed.snapshot.players[playerId].player_coins, coins);
});

test('W05 resolves free resource military science politician and conspirator effects', async () => {
  const { result, playerId } = await constructWonder(5);
  const direction = playerId === result.gamedatas.startPlayerId ? 1 : -1;
  const cases = [
    [1, 'playerTurn'],
    [48, 'gameEnd'],
    [37, 'chooseProgressToken'],
    [74, 'senateActions'],
    [81, 'chooseConspiratorAction'],
  ];
  for (const [buildingId, expectedState] of cases) {
    const snapshot = structuredClone(result.snapshot);
    const candidate = snapshot.decks.building.find(card => card.id === buildingId);
    candidate.location = 'discard';
    candidate.location_arg = 1;
    snapshot.players[playerId].player_coins = 17;
    if (buildingId === 48) snapshot.globals.conflict_pawn_position = direction * 6;
    if (buildingId === 37) {
      const pair = snapshot.decks.building.find(card => card.id === 13);
      pair.location = playerId;
      pair.location_arg = 1;
    }
    const chosen = await takeAction(
      { ...result, snapshot },
      'actionChooseDiscardedBuilding',
      { buildingId },
    );
    assert.equal(chosen.ok, true, chosen.error);
    assert.equal(chosen.snapshot.players[playerId].player_coins, 17, `building ${buildingId}`);
    assert.equal(chosen.gamedatas.gamestate.name, expectedState, `building ${buildingId}`);
    assert.equal(chosen.snapshot.decks.building.find(card => card.id === buildingId).location, playerId);
  }
});

test('W07 manufactured-resource choice covers papyrus or glass but only one unit', async () => {
  const { result, playerId } = await constructWonder(7);
  for (const buildingId of [14, 16]) {
    const { paid } = await buildingPayment(result, playerId, buildingId);
    assert.equal(paid.snapshot.players[playerId].player_coins, 100, `building ${buildingId}`);
  }
  const { paid } = await buildingPayment(result, playerId, 40);
  assert.equal(paid.snapshot.players[playerId].player_coins, 96);
});

test('W07 excludes raw resources and cannot pay for itself', async () => {
  const turn = await wonderTurn(7);
  const playerId = turn.snapshot.activePlayerId;
  const wonder = turn.gamedatas.gamestate.args.wondersSituation[playerId]
    .find(candidate => candidate.wonder === 7);
  assert.ok(wonder.cost > 0);
  assert.ok(wonder.payment.steps.every(step => step.itemId !== 7));
  for (const buildingId of [9, 10, 23]) {
    const { paid } = await buildingPayment((await constructWonder(7)).result, playerId, buildingId);
    assert.equal(paid.snapshot.players[playerId].player_coins, 98, `building ${buildingId}`);
  }
});

test('W07 manufactured choice disappears on removal and returns on rebuild', async () => {
  const { result, playerId } = await constructWonder(7);
  assert.equal((await paymentFixture(result, playerId, 14)).card.cost[playerId], 0);
  const removed = await removeWonder(result, 7, playerId);
  assert.equal((await paymentFixture(removed, playerId, 14)).card.cost[playerId], 2);
  const { rebuilt } = await rebuildWonder(removed, 7, playerId);
  assert.equal((await paymentFixture(rebuilt, playerId, 14)).card.cost[playerId], 0);
});

test('W07 Theology does not stack a second extra turn', async () => {
  const { turn, result, playerId } = await constructWonder(7, (snapshot, actor) => {
    const theology = snapshot.decks.progress_token.find(card => card.id === 9);
    theology.location = actor;
    theology.location_arg = 1;
  });
  assert.equal(result.snapshot.activePlayerId, playerId);
  assert.equal(
    result.snapshot.stats.player[playerId].extra_turns - turn.snapshot.stats.player[playerId].extra_turns,
    1,
  );
  assert.equal(result.snapshot.globals.extra_turn, 0);
  assert.equal(result.snapshot.globals.extra_turn_through_theology, 0);
});

test('W07 loses its extra turn when its foundation ends the age', async () => {
  const { turn, result, playerId } = await constructWonder(7, (snapshot, actor, sacrifice) => {
    for (const card of snapshot.decks.building) {
      if (card.location === 'age1' && card.id !== sacrifice) card.location = 'box';
    }
    snapshot.globalVarchars[23] = JSON.stringify([sacrifice]);
  });
  assert.equal(result.gamedatas.gamestate.name, 'selectStartPlayer');
  assert.equal(result.snapshot.globals.current_age, 2);
  assert.equal(result.snapshot.activePlayerId, playerId);
  assert.equal(
    result.snapshot.stats.player[playerId].extra_turns,
    turn.snapshot.stats.player[playerId].extra_turns,
  );
});

test('W08 age end drops its single extra turn even with Theology', async () => {
  const regular = await constructWonder(8, (snapshot, actor) => {
    const theology = snapshot.decks.progress_token.find(card => card.id === 9);
    theology.location = actor;
    theology.location_arg = 1;
  });
  assert.equal(
    regular.result.snapshot.stats.player[regular.playerId].extra_turns
      - regular.turn.snapshot.stats.player[regular.playerId].extra_turns,
    1,
  );
  const ended = await constructWonder(8, (snapshot, actor, sacrifice) => {
    const theology = snapshot.decks.progress_token.find(card => card.id === 9);
    theology.location = actor;
    theology.location_arg = 1;
    for (const card of snapshot.decks.building) {
      if (card.location === 'age1' && card.id !== sacrifice) card.location = 'box';
    }
    snapshot.globalVarchars[23] = JSON.stringify([sacrifice]);
  });
  assert.equal(ended.result.gamedatas.gamestate.name, 'selectStartPlayer');
  assert.equal(ended.result.snapshot.globals.current_age, 2);
  assert.equal(
    ended.result.snapshot.stats.player[ended.playerId].extra_turns,
    ended.turn.snapshot.stats.player[ended.playerId].extra_turns,
  );
});

test('W08 removal keeps coins and rebuilding grants six coins and three points again', async () => {
  const { result, playerId } = await constructWonder(8);
  const builtCoins = result.snapshot.players[playerId].player_coins;
  const builtScore = result.snapshot.players[playerId].player_score_wonders;
  const removed = await removeWonder(result, 8, playerId);
  assert.equal(removed.snapshot.players[playerId].player_coins, builtCoins);
  assert.equal(removed.snapshot.players[playerId].player_score_wonders, builtScore - 3);
  const { rebuilt, wonder } = await rebuildWonder(removed, 8, playerId);
  assert.equal(rebuilt.snapshot.players[playerId].player_coins, 100 - wonder.cost + 6);
  assert.equal(rebuilt.snapshot.players[playerId].player_score_wonders, builtScore);
});
