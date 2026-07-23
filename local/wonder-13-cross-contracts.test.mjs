import assert from 'node:assert/strict';
import test from 'node:test';

import { chooseAction } from './auto-player.mjs';
import { callRuntime } from './runtime-client.mjs';

const fixturePromises = new Map();

function takeAction(result, action, data) {
  return callRuntime({
    type: 'action',
    snapshot: result.snapshot,
    action,
    data,
    viewerId: result.snapshot.activePlayerId,
  });
}

async function activeView(result) {
  return callRuntime({
    type: 'view',
    snapshot: result.snapshot,
    viewerId: result.snapshot.activePlayerId,
  });
}

function availableBuilding(result) {
  return result.gamedatas.gamestate.args.draftpool.cards.find(card => card.available);
}

async function buildWonderTurn(seed = 1) {
  let result = await callRuntime({ type: 'bootstrap', seed });
  const history = [];
  for (let step = 0; step < 180; step += 1) {
    const view = await activeView(result);
    const { name, args = {} } = view.gamedatas.gamestate;
    if (name === 'playerTurn') {
      const actor = view.gamedatas.me_id;
      const wonder = args.wondersSituation[actor]
        .find(candidate => candidate.wonder === 13 && !candidate.constructed);
      const building = args.draftpool.cards.find(candidate => candidate.available);
      if (wonder && building && wonder.cost <= args.playersSituation[actor].coins) {
        return { ...result, gamedatas: view.gamedatas };
      }
    }
    const choice = chooseAction(view, 'draw', history);
    history.push({ state: name, ...choice, succeeded: true });
    result = await takeAction(result, choice.action, choice.data);
    assert.equal(result.ok, true, result.error);
  }
  assert.fail('W13 did not reach a constructible turn');
}

async function wonderTurn() {
  if (!fixturePromises.has('wonder')) {
    fixturePromises.set('wonder', buildWonderTurn());
  }
  return structuredClone(await fixturePromises.get('wonder'));
}

async function buildAgeTwoTurn() {
  let result = await callRuntime({ type: 'bootstrap', seed: 7 });
  const history = [];
  for (let step = 0; step < 220; step += 1) {
    const view = await activeView(result);
    const { name, args = {} } = view.gamedatas.gamestate;
    if (name === 'playerTurn' && result.snapshot.globals.current_age === 2) {
      return { ...result, gamedatas: view.gamedatas };
    }
    let choice;
    if (name === 'playerTurn') {
      const building = args.draftpool.cards.find(card => card.available);
      choice = { action: 'actionDiscardBuilding', data: { buildingId: building.building } };
    } else {
      choice = chooseAction(view, 'draw', history);
    }
    history.push({ state: name, ...choice, succeeded: true });
    result = await takeAction(result, choice.action, choice.data);
    assert.equal(result.ok, true, result.error);
  }
  assert.fail('Age II player turn was not reached');
}

async function ageTwoTurn() {
  if (!fixturePromises.has('age2')) {
    fixturePromises.set('age2', buildAgeTwoTurn());
  }
  return structuredClone(await fixturePromises.get('age2'));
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

function resetConspiracies(snapshot, actor, entries, excludedBuildingIds = new Set()) {
  for (const conspiracy of snapshot.decks.conspiracy) {
    if (Number(conspiracy.location) === actor) {
      conspiracy.location = 'deck';
      conspiracy.location_arg = 100 + conspiracy.id;
    }
    conspiracy.type_arg = 0;
  }
  for (const building of snapshot.decks.building) {
    if (/^conspiracy\d+$/.test(String(building.location))) {
      building.location = 'box';
      building.location_arg = 0;
    }
  }
  const foundations = snapshot.decks.building
    .filter(card => card.location === 'box' && !excludedBuildingIds.has(card.id));
  let foundationIndex = 0;
  entries.forEach((entry, index) => {
    const conspiracy = snapshot.decks.conspiracy.find(card => card.id === entry.id);
    conspiracy.location = actor;
    conspiracy.location_arg = index + 1;
    conspiracy.type_arg = entry.triggered ? 1 : 0;
    if (entry.prepared) {
      const foundation = foundations[foundationIndex];
      foundationIndex += 1;
      foundation.location = `conspiracy${entry.id}`;
      foundation.location_arg = 1;
    }
  });
}

function setAllCubesUnplaced(snapshot) {
  for (const cube of snapshot.decks.influence_cube) {
    cube.location = cube.type;
    cube.location_arg = 0;
  }
}

function placeCube(snapshot, owner, chamber = 1) {
  const cube = snapshot.decks.influence_cube.find(card => card.type === owner);
  cube.location = `chamber${chamber}`;
  cube.location_arg = 1;
}

function placeBuilding(snapshot, buildingId, owner, position = 1) {
  const building = snapshot.decks.building.find(card => card.id === buildingId);
  building.location = owner;
  building.location_arg = position;
}

async function constructW13(entries) {
  const turn = await wonderTurn();
  const actor = turn.snapshot.activePlayerId;
  const sacrifice = availableBuilding(turn).building;
  const snapshot = structuredClone(turn.snapshot);
  snapshot.players[actor].player_coins = 100;
  resetConspiracies(snapshot, actor, entries, new Set([sacrifice]));
  const result = await takeAction(
    { ...turn, snapshot },
    'actionConstructWonder',
    { buildingId: sacrifice, wonderId: 13 },
  );
  assert.equal(result.ok, true, result.error);
  return { result, actor, sacrifice };
}

async function validateConspiracyActions(result, actor, ids) {
  const candidates = ids.map(id => ({
    key: `trigger-${id}`,
    action: 'actionTriggerConspiracy',
    data: { conspiracyId: id },
  }));
  candidates.push({
    key: 'skip',
    action: 'actionSkipTriggerUnpreparedConspiracy',
    data: {},
  });
  return callRuntime({
    type: 'validate_actions',
    snapshot: result.snapshot,
    viewerId: actor,
    candidates,
  });
}

async function resolveTurn(result, actor) {
  const history = [];
  for (let step = 0; step < 20; step += 1) {
    const view = await activeView(result);
    const { name, args = {} } = view.gamedatas.gamestate;
    if (name === 'playerTurn') {
      assert.equal(result.snapshot.activePlayerId, actor);
      return result;
    }
    let choice;
    if (name === 'discardAvailableCard') {
      const building = args.draftpool.cards.find(card => card.available);
      choice = { action: 'actionDiscardAvailableCard', data: { buildingId: building.building } };
    } else if (name === 'moveInfluence') {
      choice = { action: 'actionSkipMoveInfluence', data: {} };
    } else {
      choice = chooseAction(view, 'draw', history);
    }
    history.push({ state: name, ...choice, succeeded: true });
    result = await takeAction(result, choice.action, choice.data);
    assert.equal(result.ok, true, `${name}: ${result.error}`);
  }
  assert.fail('W13 nested chain did not return to playerTurn');
}

function normalizeUsefulness(snapshot, actor, entries) {
  const opponent = actor === 1 ? 2 : 1;
  resetConspiracies(snapshot, actor, entries);
  setAllCubesUnplaced(snapshot);
  snapshot.players[opponent].player_coins = 0;
  for (const building of snapshot.decks.building) {
    if (Number(building.location) === actor || Number(building.location) === opponent) {
      building.location = 'box';
      building.location_arg = 0;
    }
    if (building.location === `age${snapshot.globals.current_age}`) {
      building.location = 'box';
      building.location_arg = 0;
    }
  }
  snapshot.globalVarchars[23] = JSON.stringify([]);
  return opponent;
}

function addCurrentAgeCard(snapshot, buildingId) {
  const age = snapshot.globals.current_age;
  const building = snapshot.decks.building.find(card => card.id === buildingId);
  building.location = `age${age}`;
  building.location_arg = 0;
  snapshot.globalVarchars[23] = JSON.stringify([buildingId]);
}

function constructAllOpponentWonders(snapshot, opponent) {
  const wonders = snapshot.decks.wonder.filter(card => Number(card.location) === opponent);
  wonders.forEach((wonder, index) => {
    const foundation = snapshot.decks.building.find(card => card.id === index + 1);
    wonder.type_arg = 1;
    foundation.location = `wonder${wonder.id}`;
    foundation.location_arg = 1;
  });
}

async function usefulness(result, actor, conspiracyId) {
  const view = await callRuntime({
    type: 'view',
    snapshot: result.snapshot,
    viewerId: actor,
  });
  const privateCards = view.gamedatas.gamestate.args._private.myConspiracies;
  const position = Number(Object.entries(privateCards)
    .find(([, card]) => card.id === conspiracyId)[0]);
  return view.gamedatas.gamestate.args.conspiraciesSituation[actor]
    .find(row => row.position === position).useful;
}

async function assertUsefulness(base, actor, conspiracyId, expected, mutate = () => {}) {
  const snapshot = structuredClone(base.snapshot);
  const opponent = normalizeUsefulness(snapshot, actor, [{ id: conspiracyId }]);
  mutate(snapshot, actor, opponent);
  const fixture = { ...base, snapshot };
  assert.equal(await usefulness(fixture, actor, conspiracyId), expected, `C${conspiracyId}`);
  const validation = await validateConspiracyActions(fixture, actor, [conspiracyId]);
  assert.deepEqual(validation.legal.sort(), [`trigger-${conspiracyId}`, 'skip'].sort());
  assert.deepEqual(validation.snapshot, snapshot);
}

test('W13 selection acquisition modes distinguish draft effects from transfers', async () => {
  let manual = await callRuntime({ type: 'bootstrap', seed: 2 });
  const manualActor = manual.snapshot.activePlayerId;
  manual = await takeAction(manual, 'actionSelectWonder', { wonderId: 13 });
  assert.equal(manual.ok, true, manual.error);
  assert.equal(manual.gamedatas.gamestate.name, 'conspire');
  assert.equal(Number(manual.snapshot.decks.wonder.find(card => card.id === 13).location), manualActor);
  assert.equal(Object.keys(manual.gamedatas.gamestate.args._private.conspiracies).length, 2);

  let automatic = await callRuntime({ type: 'bootstrap', seed: 4 });
  for (const wonderId of [1, 5, 8]) {
    automatic = await takeAction(automatic, 'actionSelectWonder', { wonderId });
    assert.equal(automatic.ok, true, automatic.error);
  }
  assert.equal(automatic.gamedatas.gamestate.name, 'conspire');
  assert.equal(Number(automatic.snapshot.decks.wonder.find(card => card.id === 13).location), 1);
  assert.deepEqual(
    automatic.notifications
      .filter(notification => notification.type === 'wonderSelected')
      .map(notification => notification.args.wonderId),
    [8, 13],
  );

  const raTurn = await ageTwoTurn();
  const raActor = raTurn.snapshot.activePlayerId;
  const raOpponent = raActor === 1 ? 2 : 1;
  const raSnapshot = structuredClone(raTurn.snapshot);
  raSnapshot.players[raActor].player_coins = 100;
  setOwnedWonder(raSnapshot, 13, raOpponent, 1);
  placePantheonDivinity(raSnapshot, 12);
  const raActivated = await takeAction(
    { ...raTurn, snapshot: raSnapshot },
    'actionActivateDivinity',
    { divinityId: 12, offeringTokenIds: '' },
  );
  assert.equal(raActivated.ok, true, raActivated.error);
  assert.equal(raActivated.gamedatas.gamestate.name, 'takeUnconstructedWonder');
  const beforeRaTake = structuredClone(raActivated.snapshot.decks.conspiracy);
  const raTaken = await takeAction(raActivated, 'actionTakeUnconstructedWonder', { wonderId: 13 });
  assert.equal(raTaken.ok, true, raTaken.error);
  assert.equal(Number(raTaken.snapshot.decks.wonder.find(card => card.id === 13).location), raActor);
  assert.deepEqual(raTaken.snapshot.decks.conspiracy, beforeRaTake);
  assert.notEqual(raTaken.gamedatas.gamestate.name, 'conspire');

  const extortionTurn = await ageTwoTurn();
  const extortionActor = extortionTurn.snapshot.activePlayerId;
  const extortionOpponent = extortionActor === 1 ? 2 : 1;
  const extortionSnapshot = structuredClone(extortionTurn.snapshot);
  setOwnedWonder(extortionSnapshot, 13, extortionOpponent, 1);
  setAllCubesUnplaced(extortionSnapshot);
  resetConspiracies(extortionSnapshot, extortionActor, [{ id: 1, prepared: true }]);
  const extortion = await takeAction(
    { ...extortionTurn, snapshot: extortionSnapshot },
    'actionTriggerConspiracy',
    { conspiracyId: 1 },
  );
  assert.equal(extortion.ok, true, extortion.error);
  assert.equal(extortion.gamedatas.gamestate.name, 'takeUnconstructedWonder');
  const beforeExtortionTake = structuredClone(extortion.snapshot.decks.conspiracy);
  const extorted = await takeAction(extortion, 'actionTakeUnconstructedWonder', { wonderId: 13 });
  assert.equal(extorted.ok, true, extorted.error);
  assert.equal(Number(extorted.snapshot.decks.wonder.find(card => card.id === 13).location), extortionActor);
  assert.deepEqual(extorted.snapshot.decks.conspiracy, beforeExtortionTake);
  assert.notEqual(extorted.gamedatas.gamestate.name, 'conspire');
});

test('W13 construction options cover trigger skip no-target and candidate exclusions', async () => {
  const { result, actor } = await constructW13([{ id: 5 }]);
  assert.equal(result.gamedatas.gamestate.name, 'triggerUnpreparedConspiracy');
  const validation = await validateConspiracyActions(result, actor, [5]);
  assert.deepEqual(validation.legal.sort(), ['trigger-5', 'skip'].sort());

  const skipped = await takeAction(result, 'actionSkipTriggerUnpreparedConspiracy', {});
  assert.equal(skipped.ok, true, skipped.error);
  assert.equal(skipped.gamedatas.gamestate.name, 'playerTurn');
  assert.equal(skipped.snapshot.activePlayerId, actor);

  let triggered = await takeAction(result, 'actionTriggerConspiracy', { conspiracyId: 5 });
  assert.equal(triggered.ok, true, triggered.error);
  assert.equal(triggered.gamedatas.gamestate.name, 'lockProgressToken');
  const lock = chooseAction(await activeView(triggered), 'draw', []);
  triggered = await takeAction(triggered, lock.action, lock.data);
  assert.equal(triggered.ok, true, triggered.error);
  assert.equal(triggered.gamedatas.gamestate.name, 'playerTurn');
  assert.equal(triggered.snapshot.decks.conspiracy.find(card => card.id === 5).type_arg, 1);

  const mixed = await constructW13([
    { id: 5 },
    { id: 1, prepared: true },
    { id: 2, triggered: true },
  ]);
  assert.equal(mixed.result.gamedatas.gamestate.name, 'triggerUnpreparedConspiracy');
  const mixedValidation = await validateConspiracyActions(mixed.result, mixed.actor, [1, 2, 5]);
  assert.deepEqual(mixedValidation.legal.sort(), ['trigger-5', 'skip'].sort());

  const noTarget = await constructW13([
    { id: 1, prepared: true },
    { id: 2, triggered: true },
  ]);
  assert.equal(noTarget.result.gamedatas.gamestate.name, 'playerTurn');
  assert.equal(noTarget.result.snapshot.activePlayerId, noTarget.actor);
});

test('W13 prepared conspiracy can precede Curia unprepared conspiracy in one turn', async () => {
  const turn = await wonderTurn();
  const actor = turn.snapshot.activePlayerId;
  const opponent = actor === 1 ? 2 : 1;
  const snapshot = structuredClone(turn.snapshot);
  snapshot.players[actor].player_coins = 100;
  setAllCubesUnplaced(snapshot);
  setOwnedWonder(snapshot, 1, opponent, 1);
  resetConspiracies(snapshot, actor, [
    { id: 1, prepared: true },
    { id: 11 },
  ], new Set([availableBuilding(turn).building]));

  const prepared = await takeAction(
    { ...turn, snapshot },
    'actionTriggerConspiracy',
    { conspiracyId: 1 },
  );
  assert.equal(prepared.ok, true, prepared.error);
  assert.equal(prepared.gamedatas.gamestate.name, 'takeUnconstructedWonder');
  assert.equal(
    prepared.notifications.find(notification => notification.type === 'triggerConspiracy')
      .args.conspiracyId,
    1,
  );
  const returned = await takeAction(prepared, 'actionTakeUnconstructedWonder', { wonderId: 1 });
  assert.equal(returned.ok, true, returned.error);
  assert.equal(returned.gamedatas.gamestate.name, 'playerTurn');
  assert.equal(returned.snapshot.activePlayerId, actor);

  const returnedView = await activeView(returned);
  const foundation = availableBuilding({ ...returned, gamedatas: returnedView.gamedatas }).building;
  const constructed = await takeAction(returned, 'actionConstructWonder', {
    buildingId: foundation,
    wonderId: 13,
  });
  assert.equal(constructed.ok, true, constructed.error);
  assert.equal(constructed.gamedatas.gamestate.name, 'triggerUnpreparedConspiracy');
  assert.equal(
    constructed.notifications.find(notification => notification.type === 'constructWonder')
      .args.wonderId,
    13,
  );
  const validation = await validateConspiracyActions(constructed, actor, [1, 11]);
  assert.deepEqual(validation.legal.sort(), ['trigger-11', 'skip'].sort());

  let unprepared = await takeAction(constructed, 'actionTriggerConspiracy', { conspiracyId: 11 });
  assert.equal(unprepared.ok, true, unprepared.error);
  assert.equal(
    unprepared.notifications.find(notification => notification.type === 'triggerConspiracy')
      .args.conspiracyId,
    11,
  );
  unprepared = await resolveTurn(unprepared, actor);
  assert.equal(unprepared.snapshot.decks.conspiracy.find(card => card.id === 1).type_arg, 1);
  assert.equal(unprepared.snapshot.decks.conspiracy.find(card => card.id === 11).type_arg, 1);
});

test('W13 usefulness adjudication covers every provable predicate boundary', async () => {
  const { result: base, actor } = await constructW13([{ id: 5 }]);
  const alwaysUseful = [5, 6, 8, 9, 10, 15];
  for (const conspiracyId of alwaysUseful) {
    await assertUsefulness(base, actor, conspiracyId, 1);
  }

  const opponent = actor === 1 ? 2 : 1;
  await assertUsefulness(base, actor, 1, 0, snapshot => {
    constructAllOpponentWonders(snapshot, opponent);
  });
  await assertUsefulness(base, actor, 1, 1);
  await assertUsefulness(base, actor, 2, 0);
  await assertUsefulness(base, actor, 2, 1, snapshot => {
    snapshot.players[opponent].player_coins = 1;
  });
  await assertUsefulness(base, actor, 3, 0);
  await assertUsefulness(base, actor, 3, 1, snapshot => {
    placeBuilding(snapshot, 21, opponent);
  });
  await assertUsefulness(base, actor, 4, 0);
  await assertUsefulness(base, actor, 4, 1, snapshot => {
    placeBuilding(snapshot, 17, opponent);
  });
  await assertUsefulness(base, actor, 7, 0);
  await assertUsefulness(base, actor, 7, 1, snapshot => {
    addCurrentAgeCard(snapshot, 1);
  });
  await assertUsefulness(base, actor, 11, 0);
  await assertUsefulness(base, actor, 11, 1, snapshot => {
    addCurrentAgeCard(snapshot, 1);
  });
  await assertUsefulness(base, actor, 12, 0);
  await assertUsefulness(base, actor, 12, 1, snapshot => {
    placeCube(snapshot, actor);
  });
  await assertUsefulness(base, actor, 12, 0, snapshot => {
    placeCube(snapshot, opponent);
  });
  await assertUsefulness(base, actor, 12, 1, snapshot => {
    placeCube(snapshot, opponent);
    snapshot.players[opponent].player_coins = 1;
  });
  await assertUsefulness(base, actor, 13, 0);
  await assertUsefulness(base, actor, 13, 1, snapshot => {
    placeBuilding(snapshot, 1, opponent);
  });
  await assertUsefulness(base, actor, 14, 0);
  await assertUsefulness(base, actor, 14, 1, snapshot => {
    placeBuilding(snapshot, 13, actor);
    placeBuilding(snapshot, 14, opponent);
  });
  await assertUsefulness(base, actor, 16, 0);
  await assertUsefulness(base, actor, 16, 1, snapshot => {
    setConstructedWonder(snapshot, 1, opponent, 1, 1);
  });

  for (const conspiracyId of [1, 2, 3, 4, 11, 14]) {
    await assertUsefulness(base, actor, conspiracyId, 1, snapshot => {
      if (conspiracyId === 1) constructAllOpponentWonders(snapshot, opponent);
      placeCube(snapshot, actor);
    });
  }
  await assertUsefulness(base, actor, 9, 1, snapshot => {
    for (const cube of snapshot.decks.influence_cube.filter(card => card.type === actor)) {
      cube.location = 'chamber1';
      cube.location_arg = 1;
    }
  });

  const triggeredSnapshot = structuredClone(base.snapshot);
  normalizeUsefulness(triggeredSnapshot, actor, [
    { id: 5, triggered: true },
    { id: 6 },
  ]);
  const triggeredFixture = { ...base, snapshot: triggeredSnapshot };
  assert.equal(await usefulness(triggeredFixture, actor, 5), 0);
  const triggeredValidation = await validateConspiracyActions(triggeredFixture, actor, [5, 6]);
  assert.deepEqual(triggeredValidation.legal.sort(), ['trigger-6', 'skip'].sort());
});
