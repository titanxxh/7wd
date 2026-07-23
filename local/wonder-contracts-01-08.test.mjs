import assert from 'node:assert/strict';
import test from 'node:test';

import { chooseAction } from './auto-player.mjs';
import { callRuntime } from './runtime-client.mjs';

const seeds = [0, 3, 1, 5, 2, 4, 1, 3, 2];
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

function availableBuilding(result) {
  return result.gamedatas.gamestate.args.draftpool.cards.find(card => card.available);
}

async function buildWonderFixture(wonderId, seed = seeds[wonderId]) {
  let result = await callRuntime({ type: 'bootstrap', seed });
  const history = [];
  for (let step = 0; step < 180; step += 1) {
    const viewerId = result.snapshot.activePlayerId;
    const view = await callRuntime({ type: 'view', snapshot: result.snapshot, viewerId });
    const { name, args = {} } = view.gamedatas.gamestate;
    if (name === 'playerTurn') {
      const playerId = view.gamedatas.me_id;
      const wonder = args.wondersSituation[playerId]
        .find(candidate => candidate.wonder === wonderId && !candidate.constructed);
      const building = args.draftpool.cards.find(candidate => candidate.available);
      if (wonder && building && wonder.cost <= args.playersSituation[playerId].coins) {
        return result;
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

    history.push({ step, state: name, viewerId, ...choice, succeeded: true });
    result = await takeAction(result, choice.action, choice.data);
    assert.equal(result.ok, true, result.error);
  }
  assert.fail(`Wonder ${wonderId} did not reach a legal construction turn`);
}

async function wonderFixture(wonderId, seed = seeds[wonderId]) {
  const key = `${wonderId}:${seed}`;
  if (!fixturePromises.has(key)) {
    fixturePromises.set(key, buildWonderFixture(wonderId, seed));
  }
  return structuredClone(await fixturePromises.get(key));
}

async function constructWonder(wonderId, seed = seeds[wonderId], mutate = () => {}) {
  const fixture = await wonderFixture(wonderId, seed);
  const playerId = fixture.snapshot.activePlayerId;
  const building = availableBuilding(fixture);
  const wonder = fixture.gamedatas.gamestate.args.wondersSituation[playerId]
    .find(candidate => candidate.wonder === wonderId);
  mutate(fixture.snapshot, playerId, building.building);
  const result = await takeAction(fixture, 'actionConstructWonder', {
    buildingId: building.building,
    wonderId,
  });
  assert.equal(result.ok, true, result.error);
  return { fixture, result, playerId, buildingId: building.building, wonder };
}

test('W01 payment and trade cost are exact', async () => {
  const { fixture, result, playerId, wonder } = await constructWonder(1);
  assert.equal(wonder.cost, 8);
  assert.deepEqual(
    wonder.payment.steps.map(step => [step.resource, step.amount, step.cost]),
    [['papyrus', 1, 2], ['stone', 1, 2], ['stone', 1, 2], ['stone', 1, 2]],
  );
  assert.equal(
    result.snapshot.players[playerId].player_coins,
    fixture.snapshot.players[playerId].player_coins - 8,
  );
});

test('W01 sacrificed card moves only to the Pyramids foundation', async () => {
  const { fixture, result, buildingId } = await constructWonder(1);
  const before = fixture.snapshot.decks.building.find(card => card.id === buildingId);
  const after = result.snapshot.decks.building.find(card => card.id === buildingId);
  assert.equal(before.location, 'age1');
  assert.equal(after.location, 'wonder1');
  assert.equal(result.snapshot.decks.building.filter(card => card.location === 'wonder1').length, 1);
});

test('W01 scores exactly nine wonder points', async () => {
  const { fixture, result, playerId } = await constructWonder(1);
  assert.equal(
    result.snapshot.players[playerId].player_score_wonders
      - fixture.snapshot.players[playerId].player_score_wonders,
    9,
  );
  assert.equal(
    result.snapshot.players[playerId].player_score_total
      - fixture.snapshot.players[playerId].player_score_total,
    9,
  );
});

test('W01 resolves directly to the opponent turn', async () => {
  const { result, playerId } = await constructWonder(1);
  assert.equal(result.gamedatas.gamestate.name, 'playerTurn');
  assert.notEqual(result.snapshot.activePlayerId, playerId);
  assert.equal(result.snapshot.globals.extra_turn, 0);
  assert.equal(result.snapshot.globals.extra_turn_through_theology, 0);
});

test('W02 moves two spaces in both player directions', async () => {
  for (const [seed, playerId, expected] of [[2, 1, 2], [1, 2, -2]]) {
    const { fixture, result } = await constructWonder(2, seed);
    assert.equal(fixture.snapshot.activePlayerId, playerId);
    assert.equal(result.snapshot.globals.conflict_pawn_position, expected);
  }
});

test('W02 reaches military victory immediately at either capital', async () => {
  for (const [seed, position, winner] of [[2, 8, 1], [1, -8, 2]]) {
    const { result } = await constructWonder(2, seed, snapshot => {
      snapshot.globals.conflict_pawn_position = position;
    });
    assert.equal(result.snapshot.globals.conflict_pawn_position, Math.sign(position) * 9);
    assert.equal(result.gamedatas.gamestate.name, 'gameEnd');
    assert.equal(result.snapshot.players[winner].player_score, 1);
    assert.equal(result.snapshot.stats.table.military_supremacy, 1);
  }
});

test('W02 ignores Strategy because the Colossus is not a red building', async () => {
  const { fixture, result, playerId } = await constructWonder(2, 2, (snapshot, actor) => {
    const strategy = snapshot.decks.progress_token.find(card => card.id === 8);
    strategy.location = actor;
    strategy.location_arg = 1;
  });
  assert.equal(playerId, 1);
  assert.equal(
    result.snapshot.globals.conflict_pawn_position
      - fixture.snapshot.globals.conflict_pawn_position,
    2,
  );
  assert.equal(
    result.snapshot.stats.player[playerId].shields
      - fixture.snapshot.stats.player[playerId].shields,
    2,
  );
});

test('W04 pays before granting twelve coins', async () => {
  const { fixture, result, playerId, wonder } = await constructWonder(4);
  assert.equal(wonder.cost, 8);
  assert.equal(
    result.snapshot.players[playerId].player_coins,
    fixture.snapshot.players[playerId].player_coins - 8 + 12,
  );
});

test('W04 loses its extra turn when its foundation empties the age', async () => {
  const { result, playerId } = await constructWonder(4, seeds[4], (snapshot, actor, buildingId) => {
    for (const card of snapshot.decks.building) {
      if (card.location === 'age1' && card.id !== buildingId) card.location = 'box';
    }
    snapshot.globalVarchars[23] = JSON.stringify([buildingId]);
  });
  assert.equal(result.gamedatas.gamestate.name, 'selectStartPlayer');
  assert.equal(result.snapshot.activePlayerId, playerId);
  assert.equal(result.snapshot.globals.extra_turn, 0);
});

test('W04 Theology does not stack a second extra turn', async () => {
  const { fixture, result, playerId } = await constructWonder(4, seeds[4], (snapshot, actor) => {
    const theology = snapshot.decks.progress_token.find(card => card.id === 9);
    theology.location = actor;
    theology.location_arg = 1;
  });
  assert.equal(result.snapshot.activePlayerId, playerId);
  assert.equal(result.snapshot.globals.extra_turn, 0);
  assert.equal(result.snapshot.globals.extra_turn_through_theology, 0);
  assert.equal(
    result.snapshot.stats.player[playerId].extra_turns
      - fixture.snapshot.stats.player[playerId].extra_turns,
    1,
  );
});

test('W05 skips only the discarded-building choice when discard is empty', async () => {
  const { result, playerId, buildingId } = await constructWonder(5, seeds[5], snapshot => {
    for (const card of snapshot.decks.building) {
      if (card.location === 'discard') card.location = 'box';
    }
  });
  assert.equal(result.gamedatas.gamestate.name, 'playerTurn');
  assert.notEqual(result.snapshot.activePlayerId, playerId);
  assert.equal(result.snapshot.decks.building.find(card => card.id === buildingId).location, 'wonder5');
  assert.equal(result.snapshot.players[playerId].player_score_wonders, 2);
});

test('W05 exposes every discarded building as a legal free candidate', async () => {
  const { result, playerId } = await constructWonder(5);
  const discarded = result.snapshot.decks.building
    .filter(card => card.location === 'discard')
    .map(card => card.id)
    .sort((left, right) => left - right);
  assert.equal(result.gamedatas.gamestate.name, 'chooseDiscardedBuilding');
  assert.ok(discarded.length > 1);
  for (const buildingId of discarded) {
    const chosen = await takeAction(result, 'actionChooseDiscardedBuilding', { buildingId });
    assert.equal(chosen.ok, true, `${buildingId}: ${chosen.error}`);
    assert.equal(chosen.snapshot.decks.building.find(card => card.id === buildingId).location, playerId);
  }
});

test('W05 rejects a non-discarded candidate atomically', async () => {
  const { result } = await constructWonder(5);
  const invalid = result.snapshot.decks.building.find(card => card.location !== 'discard');
  const rejected = await takeAction(result, 'actionChooseDiscardedBuilding', { buildingId: invalid.id });
  assert.equal(rejected.ok, false);
  assert.deepEqual(rejected.snapshot, result.snapshot);
  assert.deepEqual(rejected.notifications, []);
});

test('W06 selected Law token resolves its nested scientific victory', async () => {
  const { result, playerId } = await constructWonder(6);
  const snapshot = structuredClone(result.snapshot);
  for (const [position, buildingId] of [13, 14, 15, 52, 53].entries()) {
    const card = snapshot.decks.building.find(candidate => candidate.id === buildingId);
    card.location = playerId;
    card.location_arg = position + 1;
  }
  const law = snapshot.decks.progress_token.find(card => card.id === 4);
  for (const card of snapshot.decks.progress_token) {
    if (card.location === 'selection') card.location = 'box';
  }
  law.location = 'selection';
  law.location_arg = 1;
  const chosen = await callRuntime({
    type: 'action',
    snapshot,
    action: 'actionChooseProgressTokenFromBox',
    data: { progressTokenId: 4 },
    viewerId: playerId,
  });
  assert.equal(chosen.ok, true, chosen.error);
  assert.equal(chosen.gamedatas.gamestate.name, 'gameEnd');
  assert.equal(chosen.snapshot.players[playerId].player_score, 1);
  assert.equal(chosen.snapshot.stats.table.scientific_supremacy, 1);
  assert.equal(chosen.snapshot.decks.progress_token.find(card => card.id === 4).location, playerId);
});

test('W06 small-box adjudication chooses every available token or skips empty', async () => {
  for (const count of [0, 1, 2]) {
    const { result, playerId } = await constructWonder(6, seeds[6], (snapshot, actor) => {
      const opponent = actor === 1 ? 2 : 1;
      let kept = 0;
      let position = 1;
      for (const token of snapshot.decks.progress_token.filter(card => card.location === 'box')) {
        if (kept < count) {
          kept += 1;
          continue;
        }
        token.location = opponent;
        token.location_arg = position;
        position += 1;
      }
    });
    if (count === 0) {
      assert.equal(result.gamedatas.gamestate.name, 'playerTurn');
      assert.notEqual(result.snapshot.activePlayerId, playerId);
      assert.equal(result.snapshot.decks.progress_token.some(card => card.location === 'selection'), false);
    } else {
      assert.equal(result.gamedatas.gamestate.name, 'chooseProgressTokenFromBox');
      assert.equal(
        Object.keys(result.gamedatas.gamestate.args._private.progressTokensFromBox).length,
        count,
      );
    }
  }
});

test('W08 grants six coins three points and exactly one extra turn', async () => {
  const { fixture, result, playerId, wonder } = await constructWonder(8);
  assert.equal(result.snapshot.activePlayerId, playerId);
  assert.equal(
    result.snapshot.players[playerId].player_coins,
    fixture.snapshot.players[playerId].player_coins - wonder.cost + 6,
  );
  assert.equal(
    result.snapshot.players[playerId].player_score_wonders
      - fixture.snapshot.players[playerId].player_score_wonders,
    3,
  );
  assert.equal(
    result.snapshot.stats.player[playerId].extra_turns
      - fixture.snapshot.stats.player[playerId].extra_turns,
    1,
  );
});
