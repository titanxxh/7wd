import assert from 'node:assert/strict';
import test from 'node:test';

import { hiddenGroups, prepareReplayState } from './replay-perspective.mjs';

const names = { 1: 'South', 2: 'North' };

test('only the selected seat’s private decisions are made available to the board', () => {
  const state = { args: { _private: { divinityIds: [1, 2], myConspiracies: { 1: { id: 3 } } } } };
  prepareReplayState(state);
  assert.deepEqual(state.args.divinityIds, [1, 2]);
  assert.equal(state.args.myConspiracies, undefined);
  const publicState = { args: {} };
  prepareReplayState(publicState);
  assert.deepEqual(publicState.args, {});
});

test('recorded hidden cards include later deals, unknown backs and cards under current wonders', () => {
  const data = {
    buildings: { 4: { name: 'Baths' }, 8: { name: 'Library' } },
    wonders: { 3: { name: 'Piraeus' } },
    gamestate: { args: {} },
    draftpool: { age: 1, cards: [{ row: 2, column: 4 }] },
  };
  const frames = [
    { notifications: [{ type: 'constructWonder', args: { wonderId: 3, buildingId: 4 } }], states: [] },
    { notifications: [{ type: 'deconstructWonder', args: { wonderId: '3' } }], states: [] },
    { notifications: [], states: [{ args: { args: { draftpool: { age: 2, cards: [{ building: 8 }, {}] } } } }] },
  ];
  const at = cursor => Object.fromEntries(hiddenGroups(data, { names, frames, cursor }));
  assert.equal(at(0).Piraeus, undefined);
  assert.deepEqual(at(1), {
    'Row 2': 'C4  Unknown', Piraeus: 'Baths', 'Buildings · Age 2': 'Library · Unknown',
  });
  assert.equal(at(2).Piraeus, undefined);
  assert.equal(at(3)['Buildings · Age 2'], undefined);
});

test('the archive lists stacks top first without reordering the saved deck', () => {
  const conspiracy = [
    { location: 'deck', location_arg: 0, type: 'Bottom' },
    { location: 'deck', location_arg: 2, type: 'Top' },
    { location: 1, location_arg: 1, type: 'In hand' },
  ];
  const replay = { names, cursor: 0, data: { frames: [{ hiddenDecks: { conspiracy } }] } };
  const groups = hiddenGroups({ gamestate: {} }, replay);
  assert.deepEqual(groups, [['Conspiracies · Deck', 'Top · Bottom']]);
  assert.equal(conspiracy[0].type, 'Bottom');
});
