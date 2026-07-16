import assert from 'node:assert/strict';
import test from 'node:test';

import { chooseAction } from './auto-player.mjs';
import { callRuntime } from './runtime-client.mjs';


function takeAction(result, action, data) {
  return callRuntime({
    type: 'action',
    snapshot: result.snapshot,
    action,
    data,
    viewerId: result.snapshot.activePlayerId,
  });
}

function availableBuilding(result) {
  return result.gamedatas.gamestate.args.draftpool.cards.find(card => card.available);
}

async function reachWonderTurn(wonderId, seed) {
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
    const choice = chooseAction(view, 'draw', history);
    history.push({ state: name, ...choice });
    result = await takeAction(result, choice.action, choice.data);
    assert.equal(result.ok, true, result.error);
  }
  assert.fail(`Wonder ${wonderId} did not reach a constructible turn`);
}

async function reachState(seed, stateName) {
  let result = await callRuntime({ type: 'bootstrap', seed });
  const history = [];
  for (let step = 0; step < 180; step += 1) {
    const view = await callRuntime({
      type: 'view',
      snapshot: result.snapshot,
      viewerId: result.snapshot.activePlayerId,
    });
    if (view.gamedatas.gamestate.name === stateName) {
      return { ...result, gamedatas: view.gamedatas };
    }
    const choice = chooseAction(view, 'draw', history);
    history.push({ state: view.gamedatas.gamestate.name, ...choice });
    result = await takeAction(result, choice.action, choice.data);
    assert.equal(result.ok, true, result.error);
  }
  assert.fail(`State ${stateName} was not reached`);
}

function buildingIds(result, type, excluded = new Set()) {
  return Object.values(result.gamedatas.buildings)
    .filter(building => building.type === type && !excluded.has(building.id))
    .map(building => building.id);
}

function placeBuilding(snapshot, buildingId, location, position) {
  const card = snapshot.decks.building.find(candidate => candidate.id === buildingId);
  assert.ok(card);
  card.location = location;
  card.location_arg = position;
}

async function assertRejected(result, action, data) {
  const rejected = await takeAction(result, action, data);
  assert.equal(rejected.ok, false);
  assert.deepEqual(rejected.snapshot, result.snapshot);
  assert.deepEqual(rejected.notifications, []);
}

async function assertOpponentDiscardWonder({ wonderId, type, wrongType, seed }) {
  const turn = await reachWonderTurn(wonderId, seed);
  const actor = turn.snapshot.activePlayerId;
  const opponent = actor === 1 ? 2 : 1;
  const sacrifice = availableBuilding(turn).building;
  const excluded = new Set([sacrifice]);
  const [target, own, absent] = buildingIds(turn, type, excluded);
  const [wrong] = buildingIds(turn, wrongType, excluded);
  assert.ok(target && own && absent && wrong);

  const snapshot = structuredClone(turn.snapshot);
  snapshot.players[actor].player_coins = 100;
  placeBuilding(snapshot, target, opponent, 1);
  placeBuilding(snapshot, wrong, opponent, 2);
  placeBuilding(snapshot, own, actor, 1);
  placeBuilding(snapshot, absent, 'box', 0);
  const direction = actor === turn.gamedatas.startPlayerId ? 1 : -1;
  snapshot.globals.conflict_pawn_position = 2 * direction;
  snapshot.globals[`military_token${direction > 0 ? 3 : 2}`] = 2;
  const fixture = { ...turn, snapshot };
  const choice = await takeAction(fixture, 'actionConstructWonder', {
    buildingId: sacrifice,
    wonderId,
  });
  assert.equal(choice.ok, true, choice.error);
  assert.equal(choice.gamedatas.gamestate.name, 'chooseOpponentBuilding');
  assert.equal(choice.snapshot.globals.conflict_pawn_position, 3 * direction);
  for (const buildingId of [wrong, own, absent]) {
    await assertRejected(choice, 'actionChooseOpponentBuilding', { buildingId });
  }
  const resolved = await takeAction(choice, 'actionChooseOpponentBuilding', {
    buildingId: target,
  });
  assert.equal(resolved.ok, true, resolved.error);
  assert.equal(
    resolved.snapshot.decks.building.find(card => card.id === target).location,
    'discard',
  );
  assert.equal(resolved.gamedatas.gamestate.name, 'placeInfluence');
  assert.equal(resolved.snapshot.globals.optional_place_influence, 0);

  const noTargetSnapshot = structuredClone(turn.snapshot);
  noTargetSnapshot.players[actor].player_coins = 100;
  noTargetSnapshot.globals.conflict_pawn_position = 0;
  for (const card of noTargetSnapshot.decks.building) {
    const material = turn.gamedatas.buildings[card.id];
    if (Number(card.location) === opponent && material.type === type) {
      card.location = 'box';
      card.location_arg = 0;
    }
  }
  const noTarget = await takeAction(
    { ...turn, snapshot: noTargetSnapshot },
    'actionConstructWonder',
    { buildingId: sacrifice, wonderId },
  );
  assert.equal(noTarget.ok, true, noTarget.error);
  assert.notEqual(noTarget.gamedatas.gamestate.name, 'chooseOpponentBuilding');

  const victorySnapshot = structuredClone(turn.snapshot);
  victorySnapshot.players[actor].player_coins = 100;
  placeBuilding(victorySnapshot, target, opponent, 1);
  victorySnapshot.globals.conflict_pawn_position = 8 * direction;
  const victory = await takeAction(
    { ...turn, snapshot: victorySnapshot },
    'actionConstructWonder',
    { buildingId: sacrifice, wonderId },
  );
  assert.equal(victory.ok, true, victory.error);
  assert.equal(victory.gamedatas.gamestate.name, 'gameEnd');
  assert.equal(victory.snapshot.globals.end_game_condition, 2);
  assert.equal(
    victory.snapshot.decks.building.find(card => card.id === target).location,
    opponent,
  );
}

test('W09 Statue of Zeus targets, skips, orders, and military victory', async () => {
  await assertOpponentDiscardWonder({
    wonderId: 9,
    type: 'Brown',
    wrongType: 'Grey',
    seed: 8,
  });
});

test('W12 Circus Maximus targets, skips, orders, and military victory', async () => {
  await assertOpponentDiscardWonder({
    wonderId: 12,
    type: 'Grey',
    wrongType: 'Brown',
    seed: 1,
  });
});

test('W10 Sphinx scores, grants one turn, ends with the Age, and rebuilds', async () => {
  const turn = await reachWonderTurn(10, 1);
  const actor = turn.snapshot.activePlayerId;
  const opponent = actor === 1 ? 2 : 1;
  const sacrifice = availableBuilding(turn).building;
  const snapshot = structuredClone(turn.snapshot);
  snapshot.players[actor].player_coins = 100;
  const theology = snapshot.decks.progress_token.find(token => token.id === 9);
  theology.location = actor;
  theology.location_arg = 9;
  const beforeScore = snapshot.players[actor].player_score_wonders;
  const built = await takeAction(
    { ...turn, snapshot },
    'actionConstructWonder',
    { buildingId: sacrifice, wonderId: 10 },
  );
  assert.equal(built.ok, true, built.error);
  assert.equal(built.snapshot.players[actor].player_score_wonders, beforeScore + 6);
  assert.equal(built.snapshot.activePlayerId, actor);
  const continued = await takeAction(built, 'actionDiscardBuilding', {
    buildingId: availableBuilding(built).building,
  });
  assert.equal(continued.ok, true, continued.error);
  assert.equal(continued.snapshot.activePlayerId, opponent);

  const ageEndSnapshot = structuredClone(turn.snapshot);
  ageEndSnapshot.players[actor].player_coins = 100;
  const age = ageEndSnapshot.globals.current_age;
  for (const card of ageEndSnapshot.decks.building) {
    if (card.location === `age${age}` && card.id !== sacrifice) {
      card.location = 'box';
      card.location_arg = 0;
    }
  }
  const ageEnd = await takeAction(
    { ...turn, snapshot: ageEndSnapshot },
    'actionConstructWonder',
    { buildingId: sacrifice, wonderId: 10 },
  );
  assert.equal(ageEnd.ok, true, ageEnd.error);
  assert.equal(ageEnd.snapshot.globals.current_age, age + 1);
  assert.equal(ageEnd.gamedatas.gamestate.name, 'selectStartPlayer');

  const removalSnapshot = structuredClone(built.snapshot);
  removalSnapshot.stateId = 51;
  removalSnapshot.activePlayerId = actor;
  removalSnapshot.currentPlayerId = actor;
  removalSnapshot.globalVarchars[36] = JSON.stringify(['playerTurn']);
  const anubis = removalSnapshot.decks.divinity.find(card => card.id === 10);
  anubis.location = actor;
  anubis.location_arg = 10;
  const removed = await takeAction(
    { ...built, snapshot: removalSnapshot },
    'actionDeconstructWonder',
    { wonderId: 10 },
  );
  assert.equal(removed.ok, true, removed.error);
  assert.equal(removed.snapshot.players[actor].player_score_wonders, beforeScore);
  const rebuildSnapshot = structuredClone(removed.snapshot);
  rebuildSnapshot.players[actor].player_coins = 100;
  rebuildSnapshot.activePlayerId = actor;
  rebuildSnapshot.currentPlayerId = actor;
  rebuildSnapshot.stateId = 30;
  const rebuild = await takeAction(
    { ...removed, snapshot: rebuildSnapshot },
    'actionConstructWonder',
    { buildingId: availableBuilding(removed).building, wonderId: 10 },
  );
  assert.equal(rebuild.ok, true, rebuild.error);
  assert.equal(rebuild.snapshot.players[actor].player_score_wonders, beforeScore + 6);
});

test('W11 Appian Way treasury bounds, Astarte, reward, and Age end are exact', async () => {
  const turn = await reachWonderTurn(11, 3);
  const actor = turn.snapshot.activePlayerId;
  const opponent = actor === 1 ? 2 : 1;
  const sacrifice = availableBuilding(turn).building;
  const wonder = turn.gamedatas.gamestate.args.wondersSituation[actor]
    .find(candidate => candidate.wonder === 11);
  for (const coins of [0, 1, 2, 3, 7]) {
    const snapshot = structuredClone(turn.snapshot);
    snapshot.players[actor].player_coins = 100;
    snapshot.players[opponent].player_coins = coins;
    const beforeScore = snapshot.players[actor].player_score_wonders;
    const result = await takeAction(
      { ...turn, snapshot },
      'actionConstructWonder',
      { buildingId: sacrifice, wonderId: 11 },
    );
    assert.equal(result.ok, true, result.error);
    assert.equal(result.snapshot.players[actor].player_coins, 103 - wonder.cost);
    assert.equal(result.snapshot.players[opponent].player_coins, Math.max(0, coins - 3));
    assert.equal(result.snapshot.players[actor].player_score_wonders, beforeScore + 3);
    assert.equal(result.snapshot.activePlayerId, actor);
  }

  const astarteSnapshot = structuredClone(turn.snapshot);
  astarteSnapshot.players[actor].player_coins = 100;
  astarteSnapshot.players[opponent].player_coins = 2;
  astarteSnapshot.globals.astarte_coins = 7;
  const astarte = astarteSnapshot.decks.divinity.find(card => card.id === 4);
  astarte.location = opponent;
  astarte.location_arg = 4;
  const protectedCoins = await takeAction(
    { ...turn, snapshot: astarteSnapshot },
    'actionConstructWonder',
    { buildingId: sacrifice, wonderId: 11 },
  );
  assert.equal(protectedCoins.ok, true, protectedCoins.error);
  assert.equal(protectedCoins.snapshot.players[opponent].player_coins, 0);
  assert.equal(protectedCoins.snapshot.globals.astarte_coins, 7);

  const ageEndSnapshot = structuredClone(turn.snapshot);
  ageEndSnapshot.players[actor].player_coins = 100;
  const theology = ageEndSnapshot.decks.progress_token.find(token => token.id === 9);
  theology.location = actor;
  theology.location_arg = 9;
  const age = ageEndSnapshot.globals.current_age;
  for (const card of ageEndSnapshot.decks.building) {
    if (card.location === `age${age}` && card.id !== sacrifice) {
      card.location = 'box';
      card.location_arg = 0;
    }
  }
  const ageEnd = await takeAction(
    { ...turn, snapshot: ageEndSnapshot },
    'actionConstructWonder',
    { buildingId: sacrifice, wonderId: 11 },
  );
  assert.equal(ageEnd.ok, true, ageEnd.error);
  assert.equal(ageEnd.snapshot.globals.current_age, age + 1);
  assert.equal(ageEnd.gamedatas.gamestate.name, 'selectStartPlayer');
});

test('W13 Curia Julia keeps selection private and construction optional', async () => {
  const selection = await reachState(1, 'conspire');
  const actor = selection.snapshot.activePlayerId;
  const opponent = actor === 1 ? 2 : 1;
  const candidates = Object.keys(
    selection.gamedatas.gamestate.args._private.conspiracies,
  ).map(Number);
  assert.equal(candidates.length, 2);
  const opponentView = await callRuntime({
    type: 'view',
    snapshot: selection.snapshot,
    viewerId: opponent,
  });
  assert.deepEqual(
    opponentView.gamedatas.gamestate.args._private?.conspiracies ?? {},
    {},
  );
  const invalid = selection.snapshot.decks.conspiracy
    .find(card => !candidates.includes(card.id));
  await assertRejected(selection, 'actionChooseConspiracy', {
    conspiracyId: invalid.id,
  });
  const chosen = await takeAction(selection, 'actionChooseConspiracy', {
    conspiracyId: candidates[0],
  });
  assert.equal(chosen.ok, true, chosen.error);
  assert.equal(chosen.gamedatas.gamestate.name, 'chooseConspireRemnantPosition');
  const resumed = await takeAction(chosen, 'actionChooseConspireRemnantPosition', { top: 0 });
  assert.equal(resumed.ok, true, resumed.error);
  assert.equal(resumed.gamedatas.gamestate.name, 'playerTurn');

  const turn = await reachWonderTurn(13, 1);
  const builder = turn.snapshot.activePlayerId;
  const snapshot = structuredClone(turn.snapshot);
  snapshot.players[builder].player_coins = 100;
  const construction = await takeAction(
    { ...turn, snapshot },
    'actionConstructWonder',
    { buildingId: availableBuilding(turn).building, wonderId: 13 },
  );
  assert.equal(construction.ok, true, construction.error);
  assert.equal(construction.gamedatas.gamestate.name, 'triggerUnpreparedConspiracy');
  const skipped = await takeAction(
    construction,
    'actionSkipTriggerUnpreparedConspiracy',
    {},
  );
  assert.equal(skipped.ok, true, skipped.error);
  assert.equal(skipped.snapshot.activePlayerId, builder);
});

test('W14 Knossos selection and construction enforce Place then Move', async () => {
  const selection = await reachState(1, 'placeInfluence');
  for (const chamber of [0, 7]) {
    await assertRejected(selection, 'actionPlaceInfluence', { chamber });
  }
  const selectionSkipped = await takeAction(
    selection,
    'actionSkipMoveInfluence',
    {},
  );
  assert.equal(selectionSkipped.ok, true, selectionSkipped.error);
  assert.equal(selectionSkipped.gamedatas.gamestate.name, 'selectWonder');

  const turn = await reachWonderTurn(14, 1);
  const actor = turn.snapshot.activePlayerId;
  const snapshot = structuredClone(turn.snapshot);
  snapshot.players[actor].player_coins = 100;
  const placed = await takeAction(
    { ...turn, snapshot },
    'actionConstructWonder',
    { buildingId: availableBuilding(turn).building, wonderId: 14 },
  );
  assert.equal(placed.ok, true, placed.error);
  assert.equal(placed.gamedatas.gamestate.name, 'placeInfluence');
  await assertRejected(placed, 'actionMoveInfluence', {
    chamberFrom: 1,
    chamberTo: 2,
  });
  const placeSkipped = await takeAction(placed, 'actionSkipMoveInfluence', {});
  assert.equal(placeSkipped.ok, true, placeSkipped.error);
  assert.equal(placeSkipped.gamedatas.gamestate.name, 'moveInfluence');
  const moveSkipped = await takeAction(placeSkipped, 'actionSkipMoveInfluence', {});
  assert.equal(moveSkipped.ok, true, moveSkipped.error);
  assert.equal(moveSkipped.gamedatas.gamestate.name, 'playerTurn');

  const noReserveSnapshot = structuredClone(turn.snapshot);
  noReserveSnapshot.players[actor].player_coins = 100;
  const cubes = noReserveSnapshot.decks.influence_cube
    .filter(card => card.type === actor);
  cubes.forEach(cube => {
    cube.location = 'chamber1';
  });
  const noReserve = await takeAction(
    { ...turn, snapshot: noReserveSnapshot },
    'actionConstructWonder',
    { buildingId: availableBuilding(turn).building, wonderId: 14 },
  );
  assert.equal(noReserve.ok, true, noReserve.error);
  assert.equal(noReserve.gamedatas.gamestate.name, 'moveInfluence');

  const victorySnapshot = structuredClone(placed.snapshot);
  for (const cube of victorySnapshot.decks.influence_cube) {
    cube.location = cube.type;
  }
  const actorCubes = victorySnapshot.decks.influence_cube
    .filter(card => card.type === actor);
  actorCubes.slice(0, 5).forEach((cube, index) => {
    cube.location = `chamber${index + 1}`;
  });
  const victory = await takeAction(
    { ...placed, snapshot: victorySnapshot },
    'actionPlaceInfluence',
    { chamber: 6 },
  );
  assert.equal(victory.ok, true, victory.error);
  assert.equal(victory.gamedatas.gamestate.name, 'gameEnd');
  assert.equal(victory.snapshot.globals.end_game_condition, 6);
});

test('W16 Divine Theater excludes Gate and activates without coins or Offerings', async () => {
  const turn = await reachWonderTurn(16, 1);
  const actor = turn.snapshot.activePlayerId;
  const snapshot = structuredClone(turn.snapshot);
  snapshot.players[actor].player_coins = 100;
  for (const token of snapshot.decks.offering_token) {
    token.location = actor;
    token.location_arg = token.id;
  }
  const deckChoice = await takeAction(
    { ...turn, snapshot },
    'actionConstructWonder',
    { buildingId: availableBuilding(turn).building, wonderId: 16 },
  );
  assert.equal(deckChoice.ok, true, deckChoice.error);
  assert.equal(deckChoice.gamedatas.gamestate.name, 'chooseDivinityDeck');
  assert.deepEqual(
    Object.keys(deckChoice.gamedatas.gamestate.args.deckCounts).map(Number),
    [1, 2, 3, 4, 5],
  );
  await assertRejected(deckChoice, 'actionChooseDivinityDeck', { type: 6 });
  const type = Number(Object.entries(deckChoice.gamedatas.gamestate.args.deckCounts)
    .find(([, count]) => count === 3)?.[0]);
  assert.ok(type);
  const selection = await takeAction(
    deckChoice,
    'actionChooseDivinityDeck',
    { type },
  );
  assert.equal(selection.ok, true, selection.error);
  const candidates = Object.keys(selection.gamedatas.gamestate.args.divinities)
    .map(Number);
  assert.ok(!candidates.includes(16));
  const selected = candidates.find(id => [2, 4, 6, 7, 13].includes(id));
  assert.ok(selected);
  const coins = selection.snapshot.players[actor].player_coins;
  const offerings = structuredClone(selection.snapshot.decks.offering_token);
  const activated = await takeAction(
    selection,
    'actionChooseDivinityFromDeck',
    {
      divinityId: selected,
      divinityIdToTop: candidates.find(id => id !== selected),
    },
  );
  assert.equal(activated.ok, true, activated.error);
  assert.equal(activated.snapshot.players[actor].player_coins, coins);
  assert.deepEqual(activated.snapshot.decks.offering_token, offerings);
});
