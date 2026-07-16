import assert from 'node:assert/strict';
import test from 'node:test';

import { chooseAction } from './auto-player.mjs';
import { callRuntime } from './runtime-client.mjs';

let ageTwoFixture;

function takeAction(result, action, data) {
  return callRuntime({
    type: 'action',
    snapshot: result.snapshot,
    action,
    data,
    viewerId: result.snapshot.activePlayerId,
  });
}

async function reachAgeTwoTurn() {
  let result = await callRuntime({ type: 'bootstrap', seed: 7 });
  const history = [];
  for (let step = 0; step < 240; step += 1) {
    const view = await callRuntime({
      type: 'view',
      snapshot: result.snapshot,
      viewerId: result.snapshot.activePlayerId,
    });
    const name = view.gamedatas.gamestate.name;
    if (name === 'playerTurn' && result.snapshot.globals.current_age === 2) {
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
  assert.fail('Age II player turn was not reached');
}

async function ageTwoTurn() {
  ageTwoFixture ??= reachAgeTwoTurn();
  return structuredClone(await ageTwoFixture);
}

function setSanctuary(snapshot, owner, constructed) {
  const position = 4;
  for (const wonder of snapshot.decks.wonder) {
    if (wonder.id !== 15
      && Number(wonder.location) === owner
      && wonder.location_arg === position) {
      wonder.location = 'box';
      wonder.location_arg = 0;
      wonder.type_arg = 0;
    }
  }
  const sanctuary = snapshot.decks.wonder.find(card => card.id === 15);
  sanctuary.location = owner;
  sanctuary.location_arg = position;
  sanctuary.type_arg = constructed ? 1 : 0;
  for (const building of snapshot.decks.building) {
    if (building.location === 'wonder15') {
      building.location = 'box';
      building.location_arg = 0;
    }
  }
  if (!constructed) return null;
  const foundation = snapshot.decks.building.find(card => card.location === 'box');
  assert.ok(foundation);
  foundation.location = 'wonder15';
  foundation.location_arg = 1;
  return foundation.id;
}

function placeDivinity(snapshot, divinityId, space) {
  for (const divinity of snapshot.decks.divinity) {
    if (divinity.id !== divinityId && divinity.location === `space${space}`) {
      divinity.location = 'box';
      divinity.location_arg = 0;
    }
  }
  const divinity = snapshot.decks.divinity.find(card => card.id === divinityId);
  assert.ok(divinity);
  divinity.location = `space${space}`;
  divinity.location_arg = space;
}

async function viewCosts(snapshot) {
  const view = await callRuntime({
    type: 'view',
    snapshot,
    viewerId: snapshot.activePlayerId,
  });
  assert.equal(view.ok, true, view.error);
  const spaces = Object.entries(view.gamedatas.divinitiesSituation.spaces)
    .sort(([left], [right]) => Number(left) - Number(right));
  assert.equal(spaces.length, 6);
  return {
    view,
    ids: spaces.map(([, space]) => space.id),
    forPlayer: playerId => spaces.map(([, space]) => space.cost[playerId]),
  };
}

async function sanctuaryFixture({ owner, constructed = true } = {}) {
  const turn = await ageTwoTurn();
  const actor = turn.snapshot.activePlayerId;
  const opponent = actor === 1 ? 2 : 1;
  const snapshot = structuredClone(turn.snapshot);
  snapshot.players[actor].player_coins = 100;
  snapshot.players[opponent].player_coins = 100;
  const foundationId = setSanctuary(snapshot, owner ?? actor, constructed);
  return { turn, snapshot, actor, opponent, foundationId };
}

async function offeringFixture(space) {
  const fixture = await sanctuaryFixture({});
  placeDivinity(fixture.snapshot, 7, space);
  const offering = fixture.snapshot.decks.offering_token.find(card => card.id === 1);
  offering.location = fixture.actor;
  offering.location_arg = offering.id;
  const costs = await viewCosts(fixture.snapshot);
  return { ...fixture, costs };
}

test('W15 space_costs: all six first/second-player costs and Gate order are exact', async () => {
  const { snapshot, actor, opponent, turn } = await sanctuaryFixture({});
  assert.equal(actor, turn.gamedatas.startPlayerId);
  const costs = await viewCosts(snapshot);
  assert.deepEqual(costs.ids, [1, 4, 2, 10, 5, 16]);
  assert.deepEqual(costs.forPlayer(actor), [6, 5, 4, 3, 2, 4]);
  assert.deepEqual(costs.forPlayer(opponent), [3, 4, 5, 6, 7, 16]);
});

test('W15 ownership_lifecycle: only a constructed owner receives the discount', async () => {
  const unbuilt = await sanctuaryFixture({ constructed: false });
  const unbuiltCosts = await viewCosts(unbuilt.snapshot);
  assert.deepEqual(unbuiltCosts.forPlayer(unbuilt.actor), [8, 7, 6, 5, 4, 6]);
  assert.deepEqual(unbuiltCosts.forPlayer(unbuilt.opponent), [3, 4, 5, 6, 7, 16]);

  const ownerBuilt = await sanctuaryFixture({});
  const ownerBuiltCosts = await viewCosts(ownerBuilt.snapshot);
  assert.deepEqual(ownerBuiltCosts.forPlayer(ownerBuilt.actor), [6, 5, 4, 3, 2, 4]);
  assert.deepEqual(ownerBuiltCosts.forPlayer(ownerBuilt.opponent), [3, 4, 5, 6, 7, 16]);

  const opponentBuilt = await sanctuaryFixture({ owner: unbuilt.opponent });
  const opponentBuiltCosts = await viewCosts(opponentBuilt.snapshot);
  assert.deepEqual(opponentBuiltCosts.forPlayer(opponentBuilt.actor), [8, 7, 6, 5, 4, 6]);
  assert.deepEqual(opponentBuiltCosts.forPlayer(opponentBuilt.opponent), [1, 2, 3, 4, 5, 14]);
});

test('W15 discount_stack: Offering stacks with Sanctuary to exact zero', async () => {
  const fixture = await offeringFixture(5);
  assert.equal(fixture.costs.forPlayer(fixture.actor)[4], 2);
  const coins = fixture.snapshot.players[fixture.actor].player_coins;
  const activated = await takeAction(
    { ...fixture.turn, snapshot: fixture.snapshot },
    'actionActivateDivinity',
    { divinityId: 7, offeringTokenIds: '1' },
  );
  assert.equal(activated.ok, true, activated.error);
  assert.equal(activated.snapshot.players[fixture.actor].player_coins, coins);
  const notification = activated.notifications
    .find(candidate => candidate.type === 'activateDivinity');
  assert.ok(notification);
  assert.equal(notification.args.payment.cost, 0);
  assert.equal(
    activated.snapshot.decks.offering_token.find(card => card.id === 1).location,
    'box',
  );
  assert.equal(
    Number(activated.snapshot.decks.divinity.find(card => card.id === 7).location),
    fixture.actor,
  );
});

test('W15 zero_floor: overdiscount clamps public payment and never refunds', async () => {
  const fixture = await offeringFixture(6);
  assert.equal(fixture.costs.forPlayer(fixture.actor)[5], 1);
  const coins = fixture.snapshot.players[fixture.actor].player_coins;
  const activated = await takeAction(
    { ...fixture.turn, snapshot: fixture.snapshot },
    'actionActivateDivinity',
    { divinityId: 7, offeringTokenIds: '1' },
  );
  assert.equal(activated.ok, true, activated.error);
  assert.equal(activated.snapshot.players[fixture.actor].player_coins, coins);
  const notification = activated.notifications
    .find(candidate => candidate.type === 'activateDivinity');
  assert.ok(notification);
  assert.equal(notification.args.payment.cost, 0);
  assert.equal(notification.args.payment.steps.at(-1).cost, 0);
});

test('W15 removal: Anubis removal immediately restores undiscounted costs', async () => {
  const fixture = await sanctuaryFixture({});
  const before = await viewCosts(fixture.snapshot);
  assert.deepEqual(before.forPlayer(fixture.actor), [6, 5, 4, 3, 2, 4]);
  const activated = await takeAction(
    { ...fixture.turn, snapshot: fixture.snapshot },
    'actionActivateDivinity',
    { divinityId: 10, offeringTokenIds: '' },
  );
  assert.equal(activated.ok, true, activated.error);
  assert.equal(activated.gamedatas.gamestate.name, 'deconstructWonder');
  const removed = await takeAction(activated, 'actionDeconstructWonder', { wonderId: 15 });
  assert.equal(removed.ok, true, removed.error);
  assert.equal(
    removed.snapshot.decks.building.find(card => card.id === fixture.foundationId).location,
    'discard',
  );
  const afterView = await callRuntime({
    type: 'view',
    snapshot: removed.snapshot,
    viewerId: removed.snapshot.activePlayerId,
  });
  assert.equal(afterView.ok, true, afterView.error);
  const afterSpaces = Object.entries(afterView.gamedatas.divinitiesSituation.spaces)
    .sort(([left], [right]) => Number(left) - Number(right));
  assert.deepEqual(afterSpaces.map(([space]) => Number(space)), [1, 2, 3, 5, 6]);
  assert.deepEqual(
    afterSpaces.map(([, space]) => space.cost[fixture.actor]),
    [8, 7, 6, 4, 6],
  );
  assert.deepEqual(
    afterSpaces.map(([, space]) => space.cost[fixture.opponent]),
    [3, 4, 5, 7, 16],
  );
});
