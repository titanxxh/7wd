import assert from 'node:assert/strict';
import test from 'node:test';

import { chooseAction } from './auto-player.mjs';
import { callRuntime } from './runtime-client.mjs';

const fixturePromises = new Map();
const ageTurnPromises = new Map();

function takeAction(result, action, data, extra = {}) {
  return callRuntime({
    type: 'action',
    snapshot: result.snapshot,
    action,
    data,
    viewerId: result.snapshot.activePlayerId,
    ...extra,
  });
}

function availableBuilding(result) {
  return result.gamedatas.gamestate.args.draftpool.cards.find(card => card.available);
}

async function buildWonderTurn(wonderId, seed) {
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
      const actor = view.gamedatas.me_id;
      const wonder = args.wondersSituation[actor]
        .find(candidate => candidate.wonder === wonderId && !candidate.constructed);
      const building = args.draftpool.cards.find(candidate => candidate.available);
      if (wonder && building && wonder.cost <= args.playersSituation[actor].coins) {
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

async function wonderTurn(wonderId, seed) {
  const key = `${wonderId}:${seed}`;
  if (!fixturePromises.has(key)) {
    fixturePromises.set(key, buildWonderTurn(wonderId, seed));
  }
  return structuredClone(await fixturePromises.get(key));
}

async function buildAgePlayerTurn(seed, age) {
  let result = await callRuntime({ type: 'bootstrap', seed });
  const history = [];
  for (let step = 0; step < 240; step += 1) {
    const view = await callRuntime({
      type: 'view',
      snapshot: result.snapshot,
      viewerId: result.snapshot.activePlayerId,
    });
    const name = view.gamedatas.gamestate.name;
    if (name === 'playerTurn' && result.snapshot.globals.current_age === age) {
      return { ...result, gamedatas: view.gamedatas };
    }
    let choice;
    if (name === 'playerTurn') {
      const building = view.gamedatas.gamestate.args.draftpool.cards
        .find(card => card.available);
      choice = {
        action: 'actionDiscardBuilding',
        data: { buildingId: building.building },
      };
    } else {
      choice = chooseAction(view, 'draw', history);
    }
    history.push({ state: name, ...choice });
    result = await takeAction(result, choice.action, choice.data);
    assert.equal(result.ok, true, result.error);
  }
  assert.fail(`Age ${age} player turn was not reached`);
}

async function agePlayerTurn(seed, age) {
  const key = `${seed}:${age}`;
  if (!ageTurnPromises.has(key)) {
    ageTurnPromises.set(key, buildAgePlayerTurn(seed, age));
  }
  return structuredClone(await ageTurnPromises.get(key));
}

async function assertRejected(result, action, data, extra = {}) {
  const rejected = await takeAction(result, action, data, extra);
  assert.equal(rejected.ok, false);
  assert.deepEqual(rejected.snapshot, result.snapshot);
  assert.deepEqual(rejected.notifications, []);
}

function addTheology(snapshot, actor) {
  const theology = snapshot.decks.progress_token.find(card => card.id === 9);
  theology.location = actor;
  theology.location_arg = 9;
}

function setControlledDecree(snapshot, decreeId, controller, faceUp = true) {
  for (const cube of snapshot.decks.influence_cube) {
    cube.location = cube.type;
    cube.location_arg = 0;
  }
  const decree = snapshot.decks.decree.find(card => card.id === decreeId);
  decree.location = 'board';
  decree.location_arg = 11;
  decree.type_arg = faceUp ? 1 : 0;
  const cube = snapshot.decks.influence_cube.find(card => card.type === controller);
  cube.location = 'chamber1';
  cube.location_arg = 1;
}

function setSingleAgeCard(snapshot, buildingId, age) {
  for (const card of snapshot.decks.building) {
    if (/^age[123]$/.test(String(card.location))) {
      card.location = 'box';
      card.location_arg = 0;
    }
  }
  const target = snapshot.decks.building.find(card => card.id === buildingId);
  target.location = `age${age}`;
  target.location_arg = age * 1000 + 501;
  snapshot.globals.current_age = age;
  snapshot.globalVarchars[23] = JSON.stringify([buildingId]);
}

function placeConstructedBuilding(snapshot, buildingId, owner, position) {
  const building = snapshot.decks.building.find(card => card.id === buildingId);
  building.location = owner;
  building.location_arg = position;
}

function setOwnedWonder(snapshot, wonderId, owner, position, constructed = false) {
  for (const wonder of snapshot.decks.wonder) {
    if (wonder.id !== wonderId
      && Number(wonder.location) === owner
      && wonder.location_arg === position) {
      wonder.location = 'box';
      wonder.location_arg = 0;
      wonder.type_arg = 0;
    }
  }
  const wonder = snapshot.decks.wonder.find(card => card.id === wonderId);
  wonder.location = owner;
  wonder.location_arg = position;
  wonder.type_arg = constructed ? 1 : 0;
}

function setConstructedWonder(snapshot, wonderId, owner, position, buildingId) {
  setOwnedWonder(snapshot, wonderId, owner, position, true);
  const foundation = snapshot.decks.building.find(card => card.id === buildingId);
  foundation.location = `wonder${wonderId}`;
  foundation.location_arg = 1;
}

function placePantheonDivinity(snapshot, divinityId, space = 1) {
  for (const divinity of snapshot.decks.divinity) {
    if (divinity.id !== divinityId && divinity.location === `space${space}`) {
      divinity.location = `mythology${divinity.type}`;
      divinity.location_arg = 0;
    }
  }
  const divinity = snapshot.decks.divinity.find(card => card.id === divinityId);
  divinity.location = `space${space}`;
  divinity.location_arg = space;
}

function prepareConspiracy(snapshot, conspiracyId, owner, buildingId) {
  const conspiracy = snapshot.decks.conspiracy.find(card => card.id === conspiracyId);
  conspiracy.location = owner;
  conspiracy.location_arg = conspiracyId;
  conspiracy.type_arg = 0;
  const foundation = snapshot.decks.building.find(card => card.id === buildingId);
  foundation.location = `conspiracy${conspiracyId}`;
  foundation.location_arg = 1;
}

function ageEndSnapshot(turn) {
  const snapshot = structuredClone(turn.snapshot);
  const actor = snapshot.activePlayerId;
  const foundation = availableBuilding(turn).building;
  snapshot.players[actor].player_coins = 100;
  addTheology(snapshot, actor);
  const age = snapshot.globals.current_age;
  for (const card of snapshot.decks.building) {
    if (card.location === `age${age}` && card.id !== foundation) {
      card.location = 'box';
      card.location_arg = 0;
    }
  }
  snapshot.globalVarchars[23] = JSON.stringify([foundation]);
  return { snapshot, actor, foundation, age };
}

async function constructAgeEndWonder(wonderId, seed) {
  const turn = await wonderTurn(wonderId, seed);
  const fixture = ageEndSnapshot(turn);
  const result = await takeAction(
    { ...turn, snapshot: fixture.snapshot },
    'actionConstructWonder',
    { buildingId: fixture.foundation, wonderId },
  );
  assert.equal(result.ok, true, result.error);
  return { ...fixture, result };
}

function assertAgeAdvanced(result, age, actor) {
  assert.equal(result.snapshot.globals.current_age, age + 1);
  assert.equal(result.gamedatas.gamestate.name, 'selectStartPlayer');
  assert.equal(result.snapshot.activePlayerId, actor);
  assert.equal(result.snapshot.globals.extra_turn, 0);
  assert.equal(result.snapshot.globals.extra_turn_through_theology, 0);
}

test('W-THEOLOGY grants one extra turn to a non-extra-turn wonder', async () => {
  const turn = await wonderTurn(1, 3);
  const actor = turn.snapshot.activePlayerId;
  const opponent = actor === 1 ? 2 : 1;
  const snapshot = structuredClone(turn.snapshot);
  snapshot.players[actor].player_coins = 100;
  addTheology(snapshot, actor);
  const built = await takeAction(
    { ...turn, snapshot },
    'actionConstructWonder',
    { buildingId: availableBuilding(turn).building, wonderId: 1 },
  );
  assert.equal(built.ok, true, built.error);
  assert.equal(built.snapshot.activePlayerId, actor);
  const continued = await takeAction(built, 'actionDiscardBuilding', {
    buildingId: availableBuilding(built).building,
  });
  assert.equal(continued.ok, true, continued.error);
  assert.equal(continued.snapshot.activePlayerId, opponent);
});

test('W-THEOLOGY never stacks a second turn on an extra-turn wonder', async () => {
  const turn = await wonderTurn(10, 1);
  const actor = turn.snapshot.activePlayerId;
  const opponent = actor === 1 ? 2 : 1;
  const snapshot = structuredClone(turn.snapshot);
  snapshot.players[actor].player_coins = 100;
  addTheology(snapshot, actor);
  const built = await takeAction(
    { ...turn, snapshot },
    'actionConstructWonder',
    { buildingId: availableBuilding(turn).building, wonderId: 10 },
  );
  assert.equal(built.ok, true, built.error);
  assert.equal(built.snapshot.activePlayerId, actor);
  const continued = await takeAction(built, 'actionDiscardBuilding', {
    buildingId: availableBuilding(built).building,
  });
  assert.equal(continued.ok, true, continued.error);
  assert.equal(continued.snapshot.activePlayerId, opponent);
});

test('W-AGE-END private choice resolves before the extra turn expires', async () => {
  const { result, actor, age } = await constructAgeEndWonder(6, 1);
  assert.equal(result.gamedatas.gamestate.name, 'chooseProgressTokenFromBox');
  const candidate = result.snapshot.decks.progress_token
    .find(card => card.location === 'selection');
  assert.ok(candidate);
  const invalid = result.snapshot.decks.progress_token
    .find(card => card.location !== 'selection');
  await assertRejected(result, 'actionChooseProgressTokenFromBox', {
    progressTokenId: invalid.id,
  });
  const resolved = await takeAction(result, 'actionChooseProgressTokenFromBox', {
    progressTokenId: candidate.id,
  });
  assert.equal(resolved.ok, true, resolved.error);
  assertAgeAdvanced(resolved, age, actor);
});

test('W-AGE-END conspiracy resolves before the extra turn expires', async () => {
  const { result, actor, age } = await constructAgeEndWonder(13, 1);
  assert.equal(result.gamedatas.gamestate.name, 'triggerUnpreparedConspiracy');
  const resolved = await takeAction(
    result,
    'actionSkipTriggerUnpreparedConspiracy',
    {},
  );
  assert.equal(resolved.ok, true, resolved.error);
  assertAgeAdvanced(resolved, age, actor);
});

test('W-AGE-END divinity resolves before the extra turn expires', async () => {
  const { result, actor, age } = await constructAgeEndWonder(16, 1);
  assert.equal(result.gamedatas.gamestate.name, 'chooseDivinityDeck');
  await assertRejected(result, 'actionChooseDivinityDeck', { type: 6 });
  const selection = await takeAction(result, 'actionChooseDivinityDeck', { type: 1 });
  assert.equal(selection.ok, true, selection.error);
  const candidates = Object.keys(selection.gamedatas.gamestate.args.divinities)
    .map(Number)
    .sort((left, right) => left - right);
  assert.ok(candidates.includes(2));
  const resolved = await takeAction(selection, 'actionChooseDivinityFromDeck', {
    divinityId: 2,
    divinityIdToTop: candidates.find(id => id !== 2),
  });
  assert.equal(resolved.ok, true, resolved.error);
  assertAgeAdvanced(resolved, age, actor);
});

test('W-AGE-END senate resolves before the extra turn expires', async () => {
  const { result, actor, age } = await constructAgeEndWonder(14, 1);
  assert.equal(result.gamedatas.gamestate.name, 'placeInfluence');
  await assertRejected(result, 'actionMoveInfluence', {
    chamberFrom: 1,
    chamberTo: 2,
  });
  const moving = await takeAction(result, 'actionSkipMoveInfluence', {});
  assert.equal(moving.ok, true, moving.error);
  assert.equal(moving.gamedatas.gamestate.name, 'moveInfluence');
  await assertRejected(moving, 'actionPlaceInfluence', { chamber: 1 });
  const resolved = await takeAction(moving, 'actionSkipMoveInfluence', {});
  assert.equal(resolved.ok, true, resolved.error);
  assertAgeAdvanced(resolved, age, actor);
});

test('W-DECREE-14 rewards each Age to either strict controller', async () => {
  const turn = await wonderTurn(1, 3);
  const actor = turn.snapshot.activePlayerId;
  const opponent = actor === 1 ? 2 : 1;
  for (const [age, buildingId] of [[1, 2], [2, 42], [3, 52]]) {
    for (const controller of [actor, opponent]) {
      const build = async (faceUp) => {
        const snapshot = structuredClone(turn.snapshot);
        snapshot.players[actor].player_coins = 100;
        snapshot.players[opponent].player_coins = 100;
        setSingleAgeCard(snapshot, buildingId, age);
        setControlledDecree(snapshot, 14, controller, faceUp);
        const result = await takeAction(
          { ...turn, snapshot },
          'actionConstructWonder',
          { buildingId, wonderId: 1 },
        );
        assert.equal(result.ok, true, result.error);
        return result;
      };
      const hidden = await build(false);
      const rewarded = await build(true);
      assert.equal(
        rewarded.snapshot.players[controller].player_coins,
        hidden.snapshot.players[controller].player_coins + age,
      );
      const other = controller === actor ? opponent : actor;
      assert.equal(
        rewarded.snapshot.players[other].player_coins,
        hidden.snapshot.players[other].player_coins,
      );
    }
  }
});

test('W-DECREE-14 rewards free and terminal wonder construction first', async () => {
  const freeTurn = await agePlayerTurn(7, 2);
  const freeActor = freeTurn.snapshot.activePlayerId;
  const freeOpponent = freeActor === 1 ? 2 : 1;
  const freeSnapshot = structuredClone(freeTurn.snapshot);
  freeSnapshot.players[freeActor].player_coins = 100;
  freeSnapshot.players[freeOpponent].player_coins = 100;
  setOwnedWonder(freeSnapshot, 1, freeActor, 1);
  placePantheonDivinity(freeSnapshot, 11);
  setControlledDecree(freeSnapshot, 14, freeOpponent);
  const discarded = freeSnapshot.decks.building.find(card => card.location === 'discard');
  assert.ok(discarded);
  const activated = await takeAction(
    { ...freeTurn, snapshot: freeSnapshot },
    'actionActivateDivinity',
    { divinityId: 11, offeringTokenIds: '' },
  );
  assert.equal(activated.ok, true, activated.error);
  assert.equal(activated.gamedatas.gamestate.name, 'constructWonderWithDiscardedBuilding');
  const free = await takeAction(activated, 'actionConstructWonder', {
    buildingId: discarded.id,
    wonderId: 1,
  });
  assert.equal(free.ok, true, free.error);
  assert.equal(free.snapshot.players[freeOpponent].player_coins, 102);

  const terminalTurn = await wonderTurn(2, 2);
  const terminalActor = terminalTurn.snapshot.activePlayerId;
  const terminalOpponent = terminalActor === 1 ? 2 : 1;
  const terminalSnapshot = structuredClone(terminalTurn.snapshot);
  terminalSnapshot.players[terminalActor].player_coins = 100;
  terminalSnapshot.players[terminalOpponent].player_coins = 100;
  setSingleAgeCard(terminalSnapshot, 52, 3);
  setControlledDecree(terminalSnapshot, 14, terminalOpponent);
  terminalSnapshot.globals.conflict_pawn_position = terminalActor === 1 ? 8 : -8;
  const terminal = await takeAction(
    { ...terminalTurn, snapshot: terminalSnapshot },
    'actionConstructWonder',
    { buildingId: 52, wonderId: 2 },
  );
  assert.equal(terminal.ok, true, terminal.error);
  assert.equal(terminal.gamedatas.gamestate.name, 'gameEnd');
  assert.equal(terminal.snapshot.globals.end_game_condition, 2);
  assert.equal(terminal.snapshot.players[terminalOpponent].player_coins, 103);
});

test('W-IMMEDIATE-VICTORY military stops before the wonder target choice', async () => {
  const turn = await wonderTurn(9, 8);
  const actor = turn.snapshot.activePlayerId;
  const opponent = actor === 1 ? 2 : 1;
  const snapshot = structuredClone(turn.snapshot);
  snapshot.players[actor].player_coins = 100;
  const target = snapshot.decks.building.find(card => card.id === 2);
  target.location = opponent;
  target.location_arg = 1;
  const direction = actor === turn.gamedatas.startPlayerId ? 1 : -1;
  snapshot.globals.conflict_pawn_position = 8 * direction;
  const result = await takeAction(
    { ...turn, snapshot },
    'actionConstructWonder',
    { buildingId: availableBuilding(turn).building, wonderId: 9 },
  );
  assert.equal(result.ok, true, result.error);
  assert.equal(result.gamedatas.gamestate.name, 'gameEnd');
  assert.equal(result.snapshot.globals.end_game_condition, 2);
  assert.equal(
    result.snapshot.decks.building.find(card => card.id === target.id).location,
    opponent,
  );
  await assertRejected(result, 'actionChooseOpponentBuilding', {
    buildingId: target.id,
  });
});

test('W-IMMEDIATE-VICTORY scientific stops before the wonder continuation', async () => {
  const turn = await wonderTurn(16, 1);
  const actor = turn.snapshot.activePlayerId;
  const snapshot = structuredClone(turn.snapshot);
  snapshot.players[actor].player_coins = 100;
  [13, 14, 15, 16, 52].forEach((buildingId, index) => {
    placeConstructedBuilding(snapshot, buildingId, actor, index + 1);
  });
  const built = await takeAction(
    { ...turn, snapshot },
    'actionConstructWonder',
    { buildingId: availableBuilding(turn).building, wonderId: 16 },
  );
  assert.equal(built.ok, true, built.error);
  const selection = await takeAction(built, 'actionChooseDivinityDeck', { type: 1 });
  assert.equal(selection.ok, true, selection.error);
  const candidates = Object.keys(selection.gamedatas.gamestate.args.divinities)
    .map(Number);
  assert.ok(candidates.includes(2));
  const result = await takeAction(selection, 'actionChooseDivinityFromDeck', {
    divinityId: 2,
    divinityIdToTop: candidates.find(id => id !== 2),
  });
  assert.equal(result.ok, true, result.error);
  assert.equal(result.gamedatas.gamestate.name, 'gameEnd');
  assert.equal(result.snapshot.globals.end_game_condition, 1);
  assert.equal(result.snapshot.stats.table.scientific_supremacy, 1);
  await assertRejected(result, 'actionChooseEnkiProgressToken', {
    progressTokenId: 1,
  });
});

test('W-IMMEDIATE-VICTORY political stops before the Senate move', async () => {
  const turn = await wonderTurn(14, 1);
  const actor = turn.snapshot.activePlayerId;
  const snapshot = structuredClone(turn.snapshot);
  snapshot.players[actor].player_coins = 100;
  const placed = await takeAction(
    { ...turn, snapshot },
    'actionConstructWonder',
    { buildingId: availableBuilding(turn).building, wonderId: 14 },
  );
  assert.equal(placed.ok, true, placed.error);
  const victorySnapshot = structuredClone(placed.snapshot);
  for (const cube of victorySnapshot.decks.influence_cube) {
    cube.location = cube.type;
    cube.location_arg = 0;
  }
  const actorCubes = victorySnapshot.decks.influence_cube
    .filter(card => card.type === actor);
  actorCubes.slice(0, 5).forEach((cube, index) => {
    cube.location = `chamber${index + 1}`;
    cube.location_arg = index + 1;
  });
  const result = await takeAction(
    { ...placed, snapshot: victorySnapshot },
    'actionPlaceInfluence',
    { chamber: 6 },
  );
  assert.equal(result.ok, true, result.error);
  assert.equal(result.gamedatas.gamestate.name, 'gameEnd');
  assert.equal(result.snapshot.globals.end_game_condition, 6);
  await assertRejected(result, 'actionSkipMoveInfluence', {});
});

test('W-PAYMENT-ENTRY Architecture discount enters the wonder chain', async () => {
  const turn = await wonderTurn(1, 3);
  const actor = turn.snapshot.activePlayerId;
  const snapshot = structuredClone(turn.snapshot);
  snapshot.players[actor].player_coins = 100;
  const architecture = snapshot.decks.progress_token.find(card => card.id === 2);
  architecture.location = actor;
  architecture.location_arg = 2;
  const foundation = availableBuilding(turn).building;
  const result = await takeAction(
    { ...turn, snapshot },
    'actionConstructWonder',
    { buildingId: foundation, wonderId: 1 },
  );
  assert.equal(result.ok, true, result.error);
  assert.equal(result.snapshot.players[actor].player_coins, 96);
  assert.equal(
    result.snapshot.decks.building.find(card => card.id === foundation).location,
    'wonder1',
  );
});

test('W-PAYMENT-ENTRY Economy transfer enters the wonder chain', async () => {
  const turn = await wonderTurn(2, 2);
  const actor = turn.snapshot.activePlayerId;
  const opponent = actor === 1 ? 2 : 1;
  const snapshot = structuredClone(turn.snapshot);
  snapshot.players[actor].player_coins = 100;
  snapshot.players[opponent].player_coins = 10;
  const economy = snapshot.decks.progress_token.find(card => card.id === 3);
  economy.location = opponent;
  economy.location_arg = 3;
  const foundation = availableBuilding(turn).building;
  const result = await takeAction(
    { ...turn, snapshot },
    'actionConstructWonder',
    { buildingId: foundation, wonderId: 2 },
  );
  assert.equal(result.ok, true, result.error);
  assert.equal(result.snapshot.players[actor].player_coins, 92);
  assert.equal(result.snapshot.players[opponent].player_coins, 18);
  assert.equal(
    result.snapshot.decks.building.find(card => card.id === foundation).location,
    'wonder2',
  );
});

test('W-PAYMENT-ENTRY Isis free payment enters the wonder chain', async () => {
  const turn = await agePlayerTurn(7, 2);
  const actor = turn.snapshot.activePlayerId;
  const snapshot = structuredClone(turn.snapshot);
  snapshot.players[actor].player_coins = 100;
  setOwnedWonder(snapshot, 1, actor, 1);
  placePantheonDivinity(snapshot, 11);
  const discarded = snapshot.decks.building.find(card => card.location === 'discard');
  assert.ok(discarded);
  const activated = await takeAction(
    { ...turn, snapshot },
    'actionActivateDivinity',
    { divinityId: 11, offeringTokenIds: '' },
  );
  assert.equal(activated.ok, true, activated.error);
  assert.equal(activated.gamedatas.gamestate.name, 'constructWonderWithDiscardedBuilding');
  const coins = activated.snapshot.players[actor].player_coins;
  const score = activated.snapshot.players[actor].player_score_wonders;
  const result = await takeAction(activated, 'actionConstructWonder', {
    buildingId: discarded.id,
    wonderId: 1,
  });
  assert.equal(result.ok, true, result.error);
  assert.equal(result.snapshot.players[actor].player_coins, coins);
  assert.equal(result.snapshot.players[actor].player_score_wonders, score + 9);
  assert.equal(
    result.snapshot.decks.building.find(card => card.id === discarded.id).location,
    'wonder1',
  );
});

test('W-TRANSFER Ra takes Curia without firing selection effects', async () => {
  const turn = await agePlayerTurn(7, 2);
  const actor = turn.snapshot.activePlayerId;
  const opponent = actor === 1 ? 2 : 1;
  const snapshot = structuredClone(turn.snapshot);
  snapshot.players[actor].player_coins = 100;
  setOwnedWonder(snapshot, 13, opponent, 1);
  setConstructedWonder(snapshot, 5, opponent, 2, 24);
  placePantheonDivinity(snapshot, 12);
  const conspiracies = structuredClone(snapshot.decks.conspiracy);
  const activated = await takeAction(
    { ...turn, snapshot },
    'actionActivateDivinity',
    { divinityId: 12, offeringTokenIds: '' },
  );
  assert.equal(activated.ok, true, activated.error);
  assert.equal(activated.gamedatas.gamestate.name, 'takeUnconstructedWonder');
  const own = activated.snapshot.decks.wonder
    .find(card => Number(card.location) === actor && card.type_arg === 0);
  await assertRejected(activated, 'actionTakeUnconstructedWonder', {
    wonderId: own.id,
  });
  await assertRejected(activated, 'actionTakeUnconstructedWonder', {
    wonderId: 5,
  });
  const result = await takeAction(activated, 'actionTakeUnconstructedWonder', {
    wonderId: 13,
  });
  assert.equal(result.ok, true, result.error);
  const curia = result.snapshot.decks.wonder.find(card => card.id === 13);
  assert.equal(Number(curia.location), actor);
  assert.equal(curia.type_arg, 0);
  assert.deepEqual(result.snapshot.decks.conspiracy, conspiracies);
  assert.equal(result.gamedatas.gamestate.name, 'playerTurn');
  assert.equal(result.snapshot.activePlayerId, opponent);
});

test('W-TRANSFER Extortion takes Knossos without firing selection effects', async () => {
  const turn = await agePlayerTurn(7, 2);
  const actor = turn.snapshot.activePlayerId;
  const opponent = actor === 1 ? 2 : 1;
  const snapshot = structuredClone(turn.snapshot);
  setOwnedWonder(snapshot, 14, opponent, 1);
  setConstructedWonder(snapshot, 5, opponent, 2, 24);
  prepareConspiracy(snapshot, 1, actor, 22);
  for (const cube of snapshot.decks.influence_cube.filter(card => card.type === actor)) {
    cube.location = actor;
    cube.location_arg = 0;
  }
  const placedCube = snapshot.decks.influence_cube.find(card => card.type === actor);
  placedCube.location = 'chamber1';
  placedCube.location_arg = 1;
  const triggered = await takeAction(
    { ...turn, snapshot },
    'actionTriggerConspiracy',
    { conspiracyId: 1 },
  );
  assert.equal(triggered.ok, true, triggered.error);
  assert.equal(triggered.gamedatas.gamestate.name, 'takeUnconstructedWonder');
  const own = triggered.snapshot.decks.wonder
    .find(card => Number(card.location) === actor && card.type_arg === 0);
  await assertRejected(triggered, 'actionTakeUnconstructedWonder', {
    wonderId: own.id,
  });
  await assertRejected(triggered, 'actionTakeUnconstructedWonder', {
    wonderId: 5,
  });
  const result = await takeAction(triggered, 'actionTakeUnconstructedWonder', {
    wonderId: 14,
  });
  assert.equal(result.ok, true, result.error);
  const knossos = result.snapshot.decks.wonder.find(card => card.id === 14);
  assert.equal(Number(knossos.location), actor);
  assert.equal(knossos.type_arg, 0);
  assert.equal(result.gamedatas.gamestate.name, 'moveInfluence');
  const resumed = await takeAction(result, 'actionSkipMoveInfluence', {});
  assert.equal(resumed.ok, true, resumed.error);
  assert.equal(resumed.gamedatas.gamestate.name, 'playerTurn');
  assert.equal(resumed.snapshot.activePlayerId, actor);
});

test('W-REMOVAL Anubis removes either foundation and permits retriggered rebuild', async () => {
  const turn = await agePlayerTurn(7, 2);
  const actor = turn.snapshot.activePlayerId;
  const opponent = actor === 1 ? 2 : 1;
  const snapshot = structuredClone(turn.snapshot);
  snapshot.players[actor].player_coins = 100;
  setOwnedWonder(snapshot, 10, actor, 1);
  setConstructedWonder(snapshot, 3, opponent, 1, 24);
  const firstFoundation = availableBuilding(turn).building;
  const score = snapshot.players[actor].player_score_wonders;
  const built = await takeAction(
    { ...turn, snapshot },
    'actionConstructWonder',
    { buildingId: firstFoundation, wonderId: 10 },
  );
  assert.equal(built.ok, true, built.error);
  assert.equal(built.snapshot.players[actor].player_score_wonders, score + 6);
  const anubisSnapshot = structuredClone(built.snapshot);
  anubisSnapshot.players[actor].player_coins = 100;
  placePantheonDivinity(anubisSnapshot, 10);
  const activated = await takeAction(
    { ...built, snapshot: anubisSnapshot },
    'actionActivateDivinity',
    { divinityId: 10, offeringTokenIds: '' },
  );
  assert.equal(activated.ok, true, activated.error);
  assert.equal(activated.gamedatas.gamestate.name, 'deconstructWonder');
  const unbuilt = activated.snapshot.decks.wonder
    .find(card => Number(card.location) === actor
      && !activated.snapshot.decks.building.some(
        building => building.location === `wonder${card.id}`,
      ));
  await assertRejected(activated, 'actionDeconstructWonder', {
    wonderId: unbuilt.id,
  });

  const opponentRemoved = await takeAction(activated, 'actionDeconstructWonder', {
    wonderId: 3,
  });
  assert.equal(opponentRemoved.ok, true, opponentRemoved.error);
  assert.equal(Number(opponentRemoved.snapshot.decks.wonder
    .find(card => card.id === 3).location), opponent);
  assert.equal(opponentRemoved.snapshot.decks.building
    .find(card => card.id === 24).location, 'discard');

  const removed = await takeAction(activated, 'actionDeconstructWonder', {
    wonderId: 10,
  });
  assert.equal(removed.ok, true, removed.error);
  assert.equal(Number(removed.snapshot.decks.wonder
    .find(card => card.id === 10).location), actor);
  assert.equal(removed.snapshot.decks.building
    .find(card => card.id === firstFoundation).location, 'discard');
  assert.equal(removed.snapshot.players[actor].player_score_wonders, score);

  let actorTurn = removed;
  if (actorTurn.snapshot.activePlayerId !== actor) {
    actorTurn = await takeAction(actorTurn, 'actionDiscardBuilding', {
      buildingId: availableBuilding(actorTurn).building,
    });
    assert.equal(actorTurn.ok, true, actorTurn.error);
  }
  const rebuildSnapshot = structuredClone(actorTurn.snapshot);
  rebuildSnapshot.players[actor].player_coins = 100;
  const secondFoundation = availableBuilding(actorTurn).building;
  const rebuilt = await takeAction(
    { ...actorTurn, snapshot: rebuildSnapshot },
    'actionConstructWonder',
    { buildingId: secondFoundation, wonderId: 10 },
  );
  assert.equal(rebuilt.ok, true, rebuilt.error);
  assert.equal(rebuilt.snapshot.players[actor].player_score_wonders, score + 6);
  assert.equal(rebuilt.snapshot.decks.building
    .find(card => card.id === secondFoundation).location, 'wonder10');
});

test('W-REMOVAL Sabotage boxes only an opponent constructed wonder', async () => {
  const turn = await agePlayerTurn(7, 2);
  const actor = turn.snapshot.activePlayerId;
  const opponent = actor === 1 ? 2 : 1;
  const snapshot = structuredClone(turn.snapshot);
  prepareConspiracy(snapshot, 16, actor, 22);
  setConstructedWonder(snapshot, 3, opponent, 1, 24);
  setConstructedWonder(snapshot, 4, actor, 1, 25);
  setOwnedWonder(snapshot, 5, opponent, 2);
  const triggered = await takeAction(
    { ...turn, snapshot },
    'actionTriggerConspiracy',
    { conspiracyId: 16 },
  );
  assert.equal(triggered.ok, true, triggered.error);
  assert.equal(triggered.gamedatas.gamestate.name, 'destroyConstructedWonder');
  await assertRejected(triggered, 'actionDestroyConstructedWonder', {
    wonderId: 4,
  });
  await assertRejected(triggered, 'actionDestroyConstructedWonder', {
    wonderId: 5,
  });
  const result = await takeAction(triggered, 'actionDestroyConstructedWonder', {
    wonderId: 3,
  });
  assert.equal(result.ok, true, result.error);
  assert.equal(result.snapshot.decks.wonder.find(card => card.id === 3).location, 'box');
  assert.equal(result.snapshot.decks.building.find(card => card.id === 24).location, 'discard');
  await assertRejected(result, 'actionConstructWonder', {
    buildingId: availableBuilding(result).building,
    wonderId: 3,
  });
});

test('W-REMOVAL never restores the boxed eighth wonder', async () => {
  const turn = await agePlayerTurn(7, 2);
  const actor = turn.snapshot.activePlayerId;
  const opponent = actor === 1 ? 2 : 1;
  const snapshot = structuredClone(turn.snapshot);
  prepareConspiracy(snapshot, 16, actor, 17);
  for (let wonderId = 1; wonderId <= 7; wonderId += 1) {
    const owner = wonderId % 2 === 1 ? opponent : actor;
    setConstructedWonder(snapshot, wonderId, owner, Math.ceil(wonderId / 2), 29 + wonderId);
  }
  const eighth = snapshot.decks.wonder.find(card => card.id === 8);
  eighth.location = 'box';
  eighth.location_arg = 0;
  eighth.type_arg = 0;
  const triggered = await takeAction(
    { ...turn, snapshot },
    'actionTriggerConspiracy',
    { conspiracyId: 16 },
  );
  assert.equal(triggered.ok, true, triggered.error);
  const result = await takeAction(triggered, 'actionDestroyConstructedWonder', {
    wonderId: 1,
  });
  assert.equal(result.ok, true, result.error);
  const boxed = result.snapshot.decks.wonder.find(card => card.id === 8);
  assert.equal(boxed.location, 'box');
  assert.equal(boxed.location_arg, 0);
  assert.equal(boxed.type_arg, 0);
});
