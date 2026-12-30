import assert from 'node:assert/strict';
import test from 'node:test';

import {
  createReplayFrames,
  parseBgaReplay,
  replayView,
  stateFromNotification,
} from './bga-replay.mjs';

function fixture() {
  return {
    kind: 'seven-wonders-duel-bga-replay',
    schema_version: 1,
    source: { table_id: 7 },
    replay: {
      viewer_id: 1,
      initial_move_id: 1,
      view_html: '<div id="swd"></div>',
      initial_states: {
        1: {
          gamestates: {
            30: { name: 'playerTurn', description: 'turn', possibleactions: [] },
          },
        },
      },
      packets: [
        {
          packet_id: 3,
          move_id: 2,
          scope: 'table',
          notifications: [
            { type: 'constructBuilding', args: { buildingId: 8 } },
            {
              type: 'gameStateChange',
              args: { id: 30, active_player: 2, type: 'activeplayer', args: { public: true } },
            },
          ],
        },
        {
          packet_id: 2,
          move_id: 2,
          scope: 'player',
          player_id: 2,
          notifications: [{ type: 'opponentSecret', args: {} }],
        },
        {
          packet_id: 1,
          move_id: 2,
          scope: 'player',
          player_id: 1,
          notifications: [
            { type: 'viewerSecret', args: {} },
            {
              type: 'gameStateChange',
              args: { id: 30, active_player: 2, type: 'activeplayer', args: { private: true } },
            },
          ],
        },
      ],
    },
  };
}

test('BGA replay frames retain public and viewer-private notifications only', () => {
  const capture = parseBgaReplay(JSON.stringify(fixture()));
  const frames = createReplayFrames(capture);

  assert.equal(frames.length, 1);
  assert.equal(frames[0].move_id, 2);
  assert.deepEqual(
    frames[0].notifications.map(notification => notification.type),
    ['viewerSecret', 'constructBuilding'],
  );
  assert.deepEqual(frames[0].states[0].args.args, { private: true });
});

test('BGA replay state combines the state registry with private state args', () => {
  const capture = fixture();
  const [state] = createReplayFrames(capture)[0].states;

  assert.deepEqual(stateFromNotification(capture.replay.initial_states[1], state), {
    name: 'playerTurn',
    description: 'turn',
    possibleactions: [],
    id: 30,
    active_player: 2,
    type: 'activeplayer',
    args: { private: true },
  });
});

test('BGA replay parser rejects unknown files', () => {
  assert.throws(
    () => parseBgaReplay('{"kind":"other"}'),
    /Unsupported or invalid/,
  );
});

test('BGA replay parser accepts BGA system notifications with list args', () => {
  const capture = fixture();
  capture.replay.packets[0].notifications.push({ type: 'simpleNode', args: [] });

  assert.equal(parseBgaReplay(capture), capture);
});

test('player views stay on the same move and keep legacy private choices separate', () => {
  const capture = fixture();
  const { initial_states: seats, packets } = capture.replay;
  seats[1].gamestates[30].possibleactions = ['chooseDivinity'];
  seats[2] = structuredClone(seats[1]);
  packets[1].notifications.push({
    type: 'gameStateChangePrivateArg', args: { divinityIds: [3, 6] },
  });
  packets.push({
    packet_id: 4, move_id: 3, scope: 'player', player_id: 2,
    notifications: [{ type: 'secret', args: { id: 9 } }],
  });
  const [first, second, both] = [1, 2, 'all'].map(view => replayView(capture, view));
  for (const { frames } of [first, second, both]) {
    assert.deepEqual(frames.map(frame => frame.move_id), [2, 3]);
  }
  assert.deepEqual(first.frames[1].notifications, []);
  assert.equal(first.frames[0].states[0].args.args._private, undefined);
  for (const { frames } of [second, both]) {
    assert.deepEqual(frames[0].states[0].args.args._private.divinityIds, [3, 6]);
    assert.equal(frames[1].notifications[0].args.id, 9);
  }
  assert.throws(() => replayView(fixture(), 'all'), /missing/);
});

test('omniscient replay reveals only recorded identities without changing either player view', () => {
  const capture = fixture();
  const { initial_states: seats } = capture.replay;
  Object.assign(seats[1], {
    buildings: { 5: { spriteXY: [0, 5] }, 6: { spriteXY: [0, 6] } },
    draftpool: { age: 0, cards: [
      { row: 2, column: 4, available: false }, { row: 2, column: 6 },
    ] },
    decreesSituation: [{ id: 17, location_arg: '21' }, { id: 17, location_arg: '41' }],
    divinitiesSituation: { spaces: { 3: { id: 0 } } },
    conspiraciesSituation: { 2: [{ position: 1, triggered: 0, conspiracy: 18 }] },
  });
  seats[2] = structuredClone(seats[1]);
  capture.replay.packets = [
    { packet_id: 1, move_id: 2, scope: 'player', player_id: 2, notifications: [
      { type: 'constructConspiracy', args: { playerId: '2', conspiracyPosition: '1', conspiracyId: 3 } },
      { type: 'placeDivinity', args: { space: '3', divinityId: 12 } },
      { type: 'conspireKeepBoth', args: { conspiracyIds: [4, 5] } },
      { type: 'lockProgressToken', args: { progressTokenId: 8 } },
    ] },
    { packet_id: 2, move_id: 2, scope: 'table', notifications: [
      { type: 'constructConspiracy', args: { playerId: '2', conspiracyPosition: '1' } },
      { type: 'placeDivinity', args: { space: '3' } },
      { type: 'conspireKeepBoth', args: { conspiracyIds: [17, 17] } },
      { type: 'lockProgressToken', args: { progressTokenId: 16 } },
      { type: 'discardBuilding', args: { buildingRow: 2, buildingColumn: 4, buildingId: 5,
        draftpool: { age: 1, cards: [] } } },
      { type: 'moveDecree', args: { chamberFrom: 2, chamberTo: 3 } },
      { type: 'decreeReveal', args: { senateAction: { chambers: {
        3: { revealDecrees: [{ position: 32, id: 7 }] },
      } } } },
      { type: 'gameStateChange', args: { id: 30, args: {
        draftpool: { age: 2, cards: [{ row: 2, column: 6, building: 6 }] },
      } } },
    ] },
  ];
  const original = structuredClone(capture);
  const { initial, frames } = replayView(capture, 'all');
  assert.deepEqual(initial.draftpool.cards[0], {
    row: 2, column: 4, building: 5, spriteXY: [0, 5], hidden: true, available: false,
  });
  assert.equal(initial.draftpool.cards[1].building, undefined);
  assert.deepEqual(initial.decreesSituation.map(card => card.id), [7, 17]);
  assert.equal(initial.divinitiesSituation.spaces[3].id, 12);
  assert.equal(initial.conspiraciesSituation[2][0].conspiracy, 3);
  assert.equal(frames[0].notifications.length, 7);
  assert.deepEqual(frames[0].notifications[2].args.conspiracyIds, [4, 5]);
  assert.equal(frames[0].notifications[3].args.progressTokenId, 8);
  initial.draftpool.cards[0].spriteXY[1] = -1;
  frames[0].notifications[2].args.conspiracyIds.pop();
  assert.deepEqual(capture, original);
  assert.equal(replayView(capture, 1).frames[0].notifications[0].args.conspiracyId, undefined);
  assert.equal(replayView(capture, 2).initial.draftpool.cards[0].building, undefined);
});
