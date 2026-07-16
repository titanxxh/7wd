import assert from 'node:assert/strict';
import test from 'node:test';

import { chooseAction } from './auto-player.mjs';
import { callRuntime } from './runtime-client.mjs';

const seed = 10002;
const selectionPrefix = [
  ['selectWonder', 'actionSelectWonder', { wonderId: 16 }],
  ['selectWonder', 'actionSelectWonder', { wonderId: 1 }],
  ['selectWonder', 'actionSelectWonder', { wonderId: 4 }],
  ['selectWonder', 'actionSelectWonder', { wonderId: 15 }],
  ['selectWonder', 'actionSelectWonder', { wonderId: 13 }],
  ['conspire', 'actionChooseConspiracy', { conspiracyId: 11 }],
  ['chooseConspireRemnantPosition', 'actionChooseConspireRemnantPosition', { top: 0 }],
  ['selectWonder', 'actionSelectWonder', { wonderId: 5 }],
];
const preSeventhWonders = [1, 3, 4, 9, 13, 15];

function constructedWonderIds(snapshot) {
  return snapshot.decks.building
    .map(card => /^wonder(\d+)$/.exec(String(card.location)))
    .filter(Boolean)
    .map(match => Number(match[1]));
}

function availableBuildings(args) {
  return args.draftpool.cards
    .filter(card => card.available)
    .sort((left, right) => left.building - right.building);
}

function safeBuilding(cards) {
  return [...cards].sort((left, right) => {
    const safeDifference = Number(left.building > 8) - Number(right.building > 8);
    return safeDifference || left.building - right.building;
  })[0];
}

async function activeView(result) {
  return callRuntime({
    type: 'view',
    snapshot: result.snapshot,
    viewerId: result.snapshot.activePlayerId,
  });
}

async function takeAction(result, action, data) {
  return callRuntime({
    type: 'action',
    snapshot: result.snapshot,
    action,
    data,
    viewerId: result.snapshot.activePlayerId,
  });
}

function playerTurnChoice(view, snapshot) {
  const { args } = view.gamedatas.gamestate;
  const playerId = view.gamedatas.me_id;
  const cards = availableBuildings(args);
  const coins = args.playersSituation[playerId].coins;
  const targetIds = constructedWonderIds(snapshot).length < 6
    ? preSeventhWonders
    : [5];
  const wonders = args.wondersSituation[playerId];
  const wonder = targetIds
    .map(wonderId => wonders.find(candidate => (
      candidate.wonder === wonderId
      && !candidate.constructed
      && candidate.cost <= coins
    )))
    .find(Boolean);
  if (wonder) {
    return {
      action: 'actionConstructWonder',
      data: { buildingId: cards[0].building, wonderId: wonder.wonder },
    };
  }
  return {
    action: 'actionDiscardBuilding',
    data: { buildingId: safeBuilding(cards).building },
  };
}

async function reachSeventhWonder() {
  let result = await callRuntime({ type: 'bootstrap', seed });
  const history = [];
  for (const [state, action, data] of selectionPrefix) {
    const view = await activeView(result);
    assert.equal(view.gamedatas.gamestate.name, state);
    result = await takeAction(result, action, data);
    assert.equal(result.ok, true, result.error);
    history.push({ state, action, data, succeeded: true });
  }

  for (let step = 0; step < 160; step += 1) {
    const view = await activeView(result);
    const state = view.gamedatas.gamestate.name;
    const choice = state === 'playerTurn'
      ? playerTurnChoice(view, result.snapshot)
      : chooseAction(view, 'draw', history);
    const before = structuredClone(result.snapshot);
    const actor = view.gamedatas.me_id;
    const next = await takeAction(result, choice.action, choice.data);
    assert.equal(next.ok, true, `${state}: ${next.error}`);
    history.push({ state, ...choice, succeeded: true });
    if (choice.action === 'actionConstructWonder' && choice.data.wonderId === 5) {
      return { before, result: next, playerId: actor, history };
    }
    result = next;
  }
  assert.fail('seed 10002 did not construct W05 as the seventh wonder');
}

test('W-SEVENTH boxes W16 before entering the W05 discarded-building choice', async () => {
  const { before, result, playerId } = await reachSeventhWonder();
  const beforeConstructed = constructedWonderIds(before);
  const afterConstructed = constructedWonderIds(result.snapshot);
  const beforeUnconstructed = before.decks.wonder
    .filter(card => [1, 2].includes(Number(card.location)))
    .filter(card => !beforeConstructed.includes(card.id))
    .map(card => card.id)
    .sort((left, right) => left - right);
  const movedToBox = before.decks.wonder
    .filter(card => [1, 2].includes(Number(card.location)))
    .filter(card => result.snapshot.decks.wonder
      .find(candidate => candidate.id === card.id).location === 'box')
    .map(card => card.id);

  assert.equal(beforeConstructed.length, 6);
  assert.deepEqual(beforeUnconstructed, [5, 16]);
  assert.equal(afterConstructed.length, 7);
  assert.ok(afterConstructed.includes(5));
  assert.deepEqual(movedToBox, [16]);
  assert.equal(result.snapshot.decks.wonder.find(card => card.id === 16).location, 'box');
  assert.equal(result.gamedatas.gamestate.name, 'chooseDiscardedBuilding');
  const construction = result.notifications.find(notification => notification.type === 'constructWonder');
  assert.equal(Number(construction.args.payment.eightWonderId), 16);

  const discarded = result.snapshot.decks.building
    .filter(card => card.location === 'discard')
    .map(card => ({ building: card.id }));
  const chosen = safeBuilding(discarded).building;
  const resolved = await takeAction(result, 'actionChooseDiscardedBuilding', { buildingId: chosen });
  assert.equal(resolved.ok, true, resolved.error);
  assert.equal(resolved.gamedatas.gamestate.name, 'playerTurn');
  assert.notEqual(resolved.snapshot.activePlayerId, playerId);
  assert.equal(resolved.snapshot.decks.wonder.find(card => card.id === 16).location, 'box');

  const opponentView = await activeView(resolved);
  const opponentDiscard = safeBuilding(availableBuildings(opponentView.gamedatas.gamestate.args));
  const ownerTurn = await takeAction(
    resolved,
    'actionDiscardBuilding',
    { buildingId: opponentDiscard.building },
  );
  assert.equal(ownerTurn.ok, true, ownerTurn.error);
  assert.equal(ownerTurn.gamedatas.gamestate.name, 'playerTurn');
  assert.equal(ownerTurn.snapshot.activePlayerId, playerId);

  const ownerView = await activeView(ownerTurn);
  const foundation = availableBuildings(ownerView.gamedatas.gamestate.args)[0].building;
  const snapshot = structuredClone(ownerTurn.snapshot);
  const validation = await callRuntime({
    type: 'validate_actions',
    snapshot,
    viewerId: playerId,
    candidates: [{
      key: 'boxed-w16',
      action: 'actionConstructWonder',
      data: { buildingId: foundation, wonderId: 16 },
    }],
  });
  assert.equal(validation.ok, true, validation.error);
  assert.deepEqual(validation.legal, []);
  assert.deepEqual(validation.snapshot, snapshot);
  assert.equal(validation.chanceCursor, snapshot.chance.cursor);
});
