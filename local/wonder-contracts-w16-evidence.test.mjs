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

function placeBuilding(snapshot, buildingId, location, position) {
  const building = snapshot.decks.building.find(card => card.id === buildingId);
  assert.ok(building);
  building.location = location;
  building.location_arg = position;
}

function replaceOwnedWonder(snapshot, wonderId, owner) {
  const target = snapshot.decks.wonder.find(card => card.id === wonderId);
  if (Number(target.location) === owner) return;
  const replaced = snapshot.decks.wonder
    .find(card => Number(card.location) === owner && card.id !== 16);
  assert.ok(replaced);
  const position = replaced.location_arg;
  replaced.location = 'box';
  replaced.location_arg = 0;
  replaced.type_arg = 0;
  target.location = owner;
  target.location_arg = position;
  target.type_arg = 0;
}

function prepareDivinityFixture(turn, divinityId) {
  const snapshot = structuredClone(turn.snapshot);
  const actor = snapshot.activePlayerId;
  const opponent = actor === 1 ? 2 : 1;
  snapshot.players[actor].player_coins = 100;
  for (const token of snapshot.decks.offering_token) {
    token.location = actor;
    token.location_arg = token.id;
  }
  for (const divinity of snapshot.decks.divinity) {
    if (divinity.id <= 15) {
      divinity.location = 'box';
      divinity.location_arg = 0;
    }
  }
  const divinity = snapshot.decks.divinity.find(card => card.id === divinityId);
  divinity.location = `mythology${divinity.type}`;
  divinity.location_arg = 1;
  placeBuilding(snapshot, 13, opponent, 13);
  placeBuilding(snapshot, 1, opponent, 1);
  placeBuilding(snapshot, 24, 'discard', 24);
  replaceOwnedWonder(snapshot, 1, actor);
  return { ...turn, snapshot };
}

async function chooseDivinity(turn, divinityId) {
  const fixture = prepareDivinityFixture(turn, divinityId);
  const deckChoice = await takeAction(fixture, 'actionConstructWonder', {
    buildingId: availableBuilding(turn).building,
    wonderId: 16,
  });
  assert.equal(deckChoice.ok, true, deckChoice.error);
  assert.equal(deckChoice.gamedatas.gamestate.name, 'chooseDivinityDeck');
  const selection = await takeAction(deckChoice, 'actionChooseDivinityDeck', {
    type: Math.ceil(divinityId / 3),
  });
  assert.equal(selection.ok, true, selection.error);
  assert.deepEqual(
    Object.keys(selection.gamedatas.gamestate.args.divinities).map(Number),
    [divinityId],
  );
  const coins = selection.snapshot.players[selection.snapshot.activePlayerId].player_coins;
  const offerings = structuredClone(selection.snapshot.decks.offering_token);
  const activated = await takeAction(selection, 'actionChooseDivinityFromDeck', {
    divinityId,
  });
  assert.equal(activated.ok, true, activated.error);
  return { activated, coins, offerings };
}

async function resolveNestedEffect(result, divinityId) {
  const actor = result.snapshot.activePlayerId;
  const opponent = actor === 1 ? 2 : 1;
  if (divinityId === 1) {
    return takeAction(result, 'actionChooseEnkiProgressToken', {
      progressTokenId: result.gamedatas.gamestate.args.enkiProgressTokenIds[0],
    });
  }
  if (divinityId === 3) {
    return takeAction(result, 'actionPlaceSnakeToken', { buildingId: 13 });
  }
  if (divinityId === 5) {
    return takeAction(result, 'actionTakeBuilding', { buildingId: 1 });
  }
  if (divinityId === 8) {
    return takeAction(result, 'actionChooseDiscardedBuilding', { buildingId: 24 });
  }
  if (divinityId === 9) {
    const availableIds = new Set(JSON.parse(result.snapshot.globalVarchars[23]));
    const building = result.snapshot.decks.building.find(card =>
      card.location === `age${result.snapshot.globals.current_age}`
      && availableIds.has(card.id));
    assert.ok(building);
    return takeAction(result, 'actionDiscardAgeCard', { location: building.location_arg });
  }
  if (divinityId === 10) {
    return takeAction(result, 'actionDeconstructWonder', { wonderId: 16 });
  }
  if (divinityId === 11) {
    return takeAction(result, 'actionConstructWonder', { buildingId: 24, wonderId: 1 });
  }
  if (divinityId === 12) {
    const wonder = result.gamedatas.wondersSituation[opponent]
      .find(candidate => !candidate.constructed);
    assert.ok(wonder);
    return takeAction(result, 'actionTakeUnconstructedWonder', { wonderId: wonder.wonder });
  }
  if (divinityId === 14) {
    return takeAction(result, 'actionPlaceMinervaToken', { position: -9 });
  }
  if (divinityId === 15) {
    const discarded = await takeAction(result, 'actionDiscardMilitaryToken', { token: 1 });
    assert.equal(discarded.ok, true, discarded.error);
    assert.equal(discarded.gamedatas.gamestate.name, 'applyMilitaryToken');
    return takeAction(discarded, 'actionApplyMilitaryToken', { token: 2 });
  }
  return result;
}

test('W16 activates all fifteen Mythology Divinities and resolves their nested effects', async () => {
  const turn = await reachWonderTurn(16, 1);
  const expectedStates = [
    'chooseEnkiProgressToken',
    'playerTurn',
    'placeSnakeToken',
    'playerTurn',
    'takeBuilding',
    'playerTurn',
    'playerTurn',
    'chooseDiscardedBuilding',
    'discardAgeCard',
    'deconstructWonder',
    'constructWonderWithDiscardedBuilding',
    'takeUnconstructedWonder',
    'playerTurn',
    'placeMinervaToken',
    'discardMilitaryToken',
  ];

  for (let divinityId = 1; divinityId <= 15; divinityId += 1) {
    const { activated, coins, offerings } = await chooseDivinity(turn, divinityId);
    assert.equal(
      activated.gamedatas.gamestate.name,
      expectedStates[divinityId - 1],
      `Divinity ${divinityId}`,
    );
    const actor = activated.snapshot.decks.divinity
      .find(card => card.id === divinityId).location;
    assert.ok([1, 2].includes(Number(actor)));
    assert.equal(
      activated.snapshot.players[actor].player_coins,
      coins + (divinityId === 6 ? 12 : 0),
    );
    assert.deepEqual(activated.snapshot.decks.offering_token, offerings);
    if (divinityId === 4) assert.equal(activated.snapshot.globals.astarte_coins, 7);
    const resolved = await resolveNestedEffect(activated, divinityId);
    assert.equal(resolved.ok, true, resolved.error);
  }
});

test('W16 resolves scientific victory after a nested Ishtar activation', async () => {
  const turn = await reachWonderTurn(16, 1);
  const fixture = prepareDivinityFixture(turn, 2);
  const actor = fixture.snapshot.activePlayerId;
  for (const [position, buildingId] of [13, 14, 15, 16, 52].entries()) {
    placeBuilding(fixture.snapshot, buildingId, actor, position + 1);
  }
  const deckChoice = await takeAction(fixture, 'actionConstructWonder', {
    buildingId: availableBuilding(turn).building,
    wonderId: 16,
  });
  assert.equal(deckChoice.ok, true, deckChoice.error);
  const selection = await takeAction(deckChoice, 'actionChooseDivinityDeck', { type: 1 });
  assert.equal(selection.ok, true, selection.error);
  const result = await takeAction(selection, 'actionChooseDivinityFromDeck', { divinityId: 2 });

  assert.equal(result.ok, true, result.error);
  assert.equal(result.gamedatas.gamestate.name, 'gameEnd');
  assert.equal(result.snapshot.players[actor].player_score, 1);
  assert.equal(result.snapshot.stats.table.scientific_supremacy, 1);
});

test('W16 skips its deck choice when every Mythology deck is empty', async () => {
  const turn = await reachWonderTurn(16, 1);
  const actor = turn.snapshot.activePlayerId;
  const snapshot = structuredClone(turn.snapshot);
  snapshot.players[actor].player_coins = 100;
  for (const divinity of snapshot.decks.divinity) {
    if (divinity.id <= 15) {
      divinity.location = 'box';
      divinity.location_arg = 0;
    }
  }

  const result = await takeAction(
    { ...turn, snapshot },
    'actionConstructWonder',
    { buildingId: availableBuilding(turn).building, wonderId: 16 },
  );

  assert.equal(result.ok, true, result.error);
  assert.equal(result.gamedatas.gamestate.name, 'playerTurn');
  assert.notEqual(result.snapshot.activePlayerId, actor);
});
