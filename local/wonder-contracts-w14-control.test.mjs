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

function controlledChambers(gamedatas, playerId) {
  return Object.entries(gamedatas.senateSituation.chambers)
    .filter(([, chamber]) => chamber.controller === playerId)
    .map(([chamber]) => Number(chamber));
}

async function playerView(snapshot, playerId) {
  const result = await callRuntime({
    type: 'view',
    snapshot,
    viewerId: playerId,
  });
  assert.equal(result.ok, true, result.error);
  return result.gamedatas;
}

test('W14 final Place reveals its Decree publicly and wins before Move', async () => {
  const turn = await reachWonderTurn(14, 1);
  const actor = turn.snapshot.activePlayerId;
  const constructionSnapshot = structuredClone(turn.snapshot);
  constructionSnapshot.players[actor].player_coins = 100;
  const placed = await takeAction(
    { ...turn, snapshot: constructionSnapshot },
    'actionConstructWonder',
    { buildingId: availableBuilding(turn).building, wonderId: 14 },
  );
  assert.equal(placed.ok, true, placed.error);
  assert.equal(placed.gamedatas.gamestate.name, 'placeInfluence');

  const victorySnapshot = structuredClone(placed.snapshot);
  for (const cube of victorySnapshot.decks.influence_cube) {
    cube.location = cube.type;
    cube.location_arg = 0;
  }
  victorySnapshot.decks.influence_cube
    .filter(cube => Number(cube.type) === actor)
    .slice(0, 5)
    .forEach((cube, index) => {
      cube.location = `chamber${index + 1}`;
      cube.location_arg = index + 1;
    });
  const decree = victorySnapshot.decks.decree.find(
    card => card.location === 'board' && Math.floor(Number(card.location_arg) / 10) === 6,
  );
  assert.ok(decree);
  decree.type_arg = 0;

  const beforeViews = await Promise.all([
    playerView(victorySnapshot, 1),
    playerView(victorySnapshot, 2),
  ]);
  for (const view of beforeViews) {
    assert.deepEqual(controlledChambers(view, actor), [1, 2, 3, 4, 5]);
    assert.equal(view.senateSituation.chambers[6].controller, null);
    const hidden = view.decreesSituation.find(
      card => Number(card.location_arg) === Number(decree.location_arg),
    );
    assert.equal(hidden.id, 17);
    assert.equal(Number(hidden.type_arg), 0);
  }

  const victory = await takeAction(
    { ...placed, snapshot: victorySnapshot },
    'actionPlaceInfluence',
    { chamber: 6 },
  );
  assert.equal(victory.ok, true, victory.error);
  assert.equal(victory.gamedatas.gamestate.name, 'gameEnd');
  assert.equal(victory.snapshot.globals.end_game_condition, 6);
  assert.equal(victory.snapshot.stats.table.political_supremacy, 1);
  assert.deepEqual(controlledChambers(victory.gamedatas, actor), [1, 2, 3, 4, 5, 6]);
  assert.equal(
    victory.snapshot.decks.decree.find(card => card.id === decree.id).type_arg,
    1,
  );
  assert.ok(victory.notifications.some(notification => notification.type === 'decreeReveal'));
  assert.ok(victory.notifications.some(notification => notification.type === 'decreeControlChanged'));
  assert.equal(victory.notifications.some(notification => notification.type === 'moveInfluence'), false);

  const afterViews = await Promise.all([
    playerView(victory.snapshot, 1),
    playerView(victory.snapshot, 2),
  ]);
  for (const view of afterViews) {
    assert.deepEqual(controlledChambers(view, actor), [1, 2, 3, 4, 5, 6]);
    const revealed = view.decreesSituation.find(
      card => Number(card.location_arg) === Number(decree.location_arg),
    );
    assert.equal(revealed.id, decree.id);
    assert.equal(Number(revealed.type_arg), 1);
  }

  const rejected = await takeAction(victory, 'actionSkipMoveInfluence', {});
  assert.equal(rejected.ok, false);
  assert.deepEqual(rejected.snapshot, victory.snapshot);
  assert.deepEqual(rejected.notifications, []);
});
