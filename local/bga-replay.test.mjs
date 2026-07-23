import assert from 'node:assert/strict';
import test from 'node:test';

import {
  createReplayFrames,
  parseBgaReplay,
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
