import assert from 'node:assert/strict';
import test from 'node:test';

import { chooseAction, playDeterministicGame, scenarioSeeds } from './auto-player.mjs';

function view(name, args = {}, activePlayerId = 1, gamedatas = {}) {
  return {
    gamedatas: {
      ...gamedatas,
      gamestate: { name, args },
      me_id: activePlayerId,
    },
  };
}

test('scenario seeds are fixed integers', () => {
  assert.deepEqual(Object.keys(scenarioSeeds), [
    'coverage',
    'scientific',
    'military',
    'political',
    'civilian',
    'draw',
  ]);
  assert.ok(Object.values(scenarioSeeds).every(Number.isInteger));
  assert.deepEqual([...new Set(Object.values(scenarioSeeds))], [1]);
});

test('coverage wonder draft prioritizes expansion wonders', () => {
  const selection = [{ id: 12 }, { id: 16 }, { id: 14 }, { id: 3 }];

  assert.deepEqual(chooseAction(view('selectWonder', { wonderSelection: selection }), 'coverage', []), {
    action: 'actionSelectWonder',
    data: { wonderId: 14 },
  });
});

test('private conspiracy choices use only viewer state args', () => {
  assert.deepEqual(chooseAction(view('conspire', {
    _private: { conspiracies: { 9: { id: 9 }, 4: { id: 4 } } },
  }), 'coverage', []), {
    action: 'actionChooseConspiracy',
    data: { conspiracyId: 4 },
  });
  assert.deepEqual(chooseAction(view('chooseConspireRemnantPosition', {
    _private: { conspiracyId: 4 },
  }), 'coverage', []), {
    action: 'actionChooseConspireRemnantPosition',
    data: { top: 0 },
  });
});

test('conspirator first conspires and later places influence', () => {
  assert.deepEqual(chooseAction(view('chooseConspiratorAction'), 'coverage', []), {
    action: 'actionConspire',
    data: {},
  });
  assert.deepEqual(chooseAction(view('chooseConspiratorAction'), 'coverage', [
    { action: 'actionConspire', succeeded: true },
  ]), {
    action: 'actionChooseConspiratorActionPlaceInfluence',
    data: {},
  });
});

test('influence actions select the lowest chamber from state args', () => {
  const senateSituation = {
    chambers: {
      3: { 1: 0, 2: 0, controller: null },
      1: { 1: 0, 2: 0, controller: null },
      2: { 1: 0, 2: 0, controller: null },
    },
  };

  for (const state of ['placeInfluence', 'senateActions']) {
    assert.deepEqual(chooseAction(view(state, { senateSituation }), 'coverage', []), {
      action: 'actionPlaceInfluence',
      data: { chamber: 1 },
    });
  }
  assert.deepEqual(chooseAction(view('senateActions', {
    senateSituation,
    senateActionsSection: 2,
  }), 'coverage', []), {
    action: 'actionPlaceInfluence',
    data: { chamber: 3 },
  });
});

test('coverage influence prioritizes a chamber with a face-down decree', () => {
  const senateSituation = {
    chambers: {
      1: { 1: 0, 2: 0, controller: null },
      2: { 1: 0, 2: 0, controller: null },
      3: { 1: 0, 2: 0, controller: null },
    },
  };
  const decreesSituation = [
    { id: 6, type_arg: 1, location_arg: 11 },
    { id: 17, type_arg: 0, location_arg: 21 },
    { id: 17, type_arg: 0, location_arg: 31 },
  ];

  assert.deepEqual(chooseAction(view('placeInfluence', { senateSituation }, 1, {
    decreesSituation,
  }), 'coverage', []), {
    action: 'actionPlaceInfluence',
    data: { chamber: 2 },
  });
  assert.deepEqual(chooseAction(view('senateActions', {
    senateSituation,
    senateActionsSection: 2,
  }, 1, { decreesSituation }), 'coverage', []), {
    action: 'actionPlaceInfluence',
    data: { chamber: 3 },
  });
});

test('influence movement uses the lowest owned chamber and its next neighbor', () => {
  const senateSituation = {
    chambers: {
      1: { 1: 2, 2: 0, controller: 1 },
      2: { 1: 0, 2: 0, controller: null },
      3: { 1: 1, 2: 0, controller: 1 },
    },
  };

  assert.deepEqual(chooseAction(view('moveInfluence', { senateSituation }), 'coverage', []), {
    action: 'actionMoveInfluence',
    data: { chamberFrom: 1, chamberTo: 2 },
  });
});

test('divinity and age starter choices use viewer-visible data', () => {
  assert.deepEqual(chooseAction(view('chooseAndPlaceDivinity', {
    _private: { divinities: { 7: { id: 7 }, 8: { id: 8 } } },
    divinitiesSituation: { spaces: { 1: { id: 2 }, 3: { id: 3 } } },
  }), 'coverage', []), {
    action: 'actionChooseAndPlaceDivinity',
    data: { divinityId: 7, space: 2 },
  });
  const activeView = new Proxy(view('selectStartPlayer', {}, 2), {
    get(target, property, receiver) {
      if (property === 'snapshot') throw new Error('chooser read snapshot');
      return Reflect.get(target, property, receiver);
    },
  });
  assert.deepEqual(chooseAction(activeView, 'coverage', []), {
    action: 'actionSelectStartPlayer',
    data: { playerId: 2 },
  });
});

test('Divine Theater choices use only the exposed deck and divinity candidates', () => {
  assert.deepEqual(chooseAction(view('chooseDivinityDeck', {
    deckCounts: { 1: 0, 2: 3, 3: 2 },
  }), 'coverage', []), {
    action: 'actionChooseDivinityDeck',
    data: { type: 2 },
  });
  assert.deepEqual(chooseAction(view('chooseDivinityFromDeck', {
    divinities: { 9: { id: 9 }, 4: { id: 4 }, 7: { id: 7 } },
  }), 'coverage', []), {
    action: 'actionChooseDivinityFromDeck',
    data: { divinityId: 4, divinityIdToTop: 7 },
  });
  assert.deepEqual(chooseAction(view('chooseEnkiProgressToken', {
    enkiProgressTokenIds: [8, 3, 6],
  }), 'coverage', []), {
    action: 'actionChooseEnkiProgressToken',
    data: { progressTokenId: 3 },
  });
});

test('private progress token lock chooses the first visible card', () => {
  assert.deepEqual(chooseAction(view('lockProgressToken', {
    _private: { progressTokensFromBox: { 4: { id: 4 }, 8: { id: 8 } } },
  }), 'coverage', []), {
    action: 'actionLockProgressToken',
    data: { progressTokenId: 4 },
  });
});

test('player turn falls back to first available discard', () => {
  assert.deepEqual(chooseAction(view('playerTurn', {
    draftpool: { cards: [{ building: 8, available: false }, { building: 6, available: true }] },
  }), 'draw', []), {
    action: 'actionDiscardBuilding',
    data: { buildingId: 6 },
  });
});

test('victory profiles construct their visible affordable target cards', () => {
  const buildings = {
    13: { id: 13, type: 'Green', scientificSymbol: 6, military: 0, victoryPoints: 0 },
    31: { id: 31, type: 'Red', scientificSymbol: 0, military: 2, victoryPoints: 0 },
    32: { id: 32, type: 'Red', scientificSymbol: 0, military: 3, victoryPoints: 0 },
    75: { id: 75, type: 'Senator', scientificSymbol: 0, military: 0, victoryPoints: 0 },
    40: { id: 40, type: 'Blue', scientificSymbol: 0, military: 0, victoryPoints: 5 },
  };
  const args = {
    draftpool: {
      cards: Object.keys(buildings).map(building => ({
        building: Number(building),
        available: true,
        cost: { 1: 1, 2: 1 },
      })),
    },
    playersSituation: { 1: { coins: 7 } },
    wondersSituation: { 1: [] },
  };
  const gamedatas = { buildings, playerBuildings: { 1: [] } };

  assert.equal(chooseAction(view('playerTurn', args, 1, gamedatas), 'scientific', []).data.buildingId, 13);
  assert.equal(chooseAction(view('playerTurn', args, 1, gamedatas), 'military', []).data.buildingId, 32);
  assert.equal(chooseAction(view('playerTurn', args, 1, gamedatas), 'political', []).data.buildingId, 75);
  assert.equal(chooseAction(view('playerTurn', args, 1, gamedatas), 'civilian', []).data.buildingId, 40);
});

test('draw profile makes one neutral construction and assigns Knossos to player two', () => {
  const buildings = {
    1: {
      id: 1,
      type: 'Brown',
      scientificSymbol: 0,
      military: 0,
      victoryPoints: 0,
      coins: 0,
    },
  };
  const args = {
    draftpool: { cards: [{ building: 1, available: true, cost: { 1: 2 } }] },
    playersSituation: { 1: { coins: 7 } },
  };
  const active = view('playerTurn', args, 1, { buildings });
  assert.equal(chooseAction(active, 'draw', []).action, 'actionConstructBuilding');
  assert.equal(chooseAction(active, 'draw', [
    { action: 'actionConstructBuilding', succeeded: true },
  ]).action, 'actionDiscardBuilding');

  const selection = [{ id: 14 }, { id: 3 }];
  assert.equal(chooseAction(view('selectWonder', { wonderSelection: selection }), 'draw', []).data.wonderId, 3);
  assert.equal(chooseAction(view('selectWonder', { wonderSelection: selection }, 2), 'draw', []).data.wonderId, 14);
});

test('observed military and political states choose legal neutral actions', () => {
  const senateSituation = {
    chambers: {
      1: { 1: 0, 2: 0, controller: null },
      2: { 1: 0, 2: 1, controller: 2 },
    },
  };
  assert.deepEqual(chooseAction(view('removeInfluence', { senateSituation }), 'military', []), {
    action: 'actionRemoveInfluence',
    data: { chamber: 2 },
  });
  assert.deepEqual(chooseAction(view('triggerUnpreparedConspiracy'), 'political', []), {
    action: 'actionSkipTriggerUnpreparedConspiracy',
    data: {},
  });
  assert.deepEqual(chooseAction(view('placeMinervaToken', {
    militaryTrack: { conflictPawn: -9 },
  }), 'coverage', []), {
    action: 'actionPlaceMinervaToken',
    data: { position: -8 },
  });
});

test('coverage player prepares and later triggers its private conspiracy', () => {
  const args = {
    draftpool: { cards: [{ building: 6, available: true }] },
    conspiraciesSituation: { 1: [{ position: 1, prepared: 0, triggered: 0 }] },
    _private: { myConspiracies: { 1: { id: 5, location_arg: 1 } } },
    mayTriggerConspiracy: 1,
  };

  assert.deepEqual(chooseAction(view('playerTurn', args), 'coverage', []), {
    action: 'actionPrepareConspiracy',
    data: { buildingId: 6, conspiracyId: 5 },
  });
  args.conspiraciesSituation[1][0].prepared = 1;
  assert.deepEqual(chooseAction(view('playerTurn', args), 'coverage', []), {
    action: 'actionTriggerConspiracy',
    data: { conspiracyId: 5 },
  });
});

test('coverage player constructs a politician and both expansion wonders', () => {
  const args = {
    draftpool: { cards: [{ building: 75, available: true }, { building: 6, available: true }] },
    conspiraciesSituation: { 1: [] },
    _private: { myConspiracies: [] },
    wondersSituation: { 1: [
      { wonder: 15, constructed: 0, cost: 8 },
      { wonder: 14, constructed: 0, cost: 9 },
    ] },
    playersSituation: { 1: { coins: 9 } },
    offeringTokensSituation: { 1: [] },
    divinitiesSituation: { spaces: {} },
  };

  assert.deepEqual(chooseAction(view('playerTurn', args), 'coverage', []), {
    action: 'actionConstructBuilding',
    data: { buildingId: 75 },
  });
  assert.deepEqual(chooseAction(view('playerTurn', args), 'coverage', [
    { action: 'actionConstructBuilding', data: { buildingId: 75 }, succeeded: true },
  ]), {
    action: 'actionConstructWonder',
    data: { buildingId: 75, wonderId: 15 },
  });
  assert.deepEqual(chooseAction(view('playerTurn', args), 'coverage', [
    { action: 'actionConstructBuilding', data: { buildingId: 75 }, succeeded: true },
    { action: 'actionConstructWonder', data: { buildingId: 6, wonderId: 15 }, succeeded: true },
  ]), {
    action: 'actionConstructWonder',
    data: { buildingId: 75, wonderId: 14 },
  });
});

test('coverage player spends an owned offering token to activate a divinity', () => {
  const args = {
    draftpool: { cards: [{ building: 6, available: true }] },
    conspiraciesSituation: { 1: [] },
    _private: { myConspiracies: [] },
    wondersSituation: { 1: [] },
    playersSituation: { 1: { coins: 9 } },
    offeringTokensSituation: { 1: [{ id: 3 }] },
    divinitiesSituation: {
      spaces: {
        1: { id: 7, activatable: { 1: 1 } },
        2: { id: 14, activatable: { 1: 0 } },
      },
    },
  };

  assert.deepEqual(chooseAction(view('playerTurn', args), 'coverage', []), {
    action: 'actionActivateDivinity',
    data: { divinityId: 7, offeringTokenIds: '3' },
  });
});

test('runtime loop marks states without private data as unchecked', async () => {
  const snapshot = { activePlayerId: 1, players: { 1: {}, 2: {} } };
  const start = { ok: true, snapshot, ...view('selectStartPlayer'), notifications: [] };
  const end = {
    ok: true,
    snapshot,
    gamedatas: { gamestate: { name: 'gameEnd' } },
    notifications: [],
  };
  const callRuntime = async request => request.type === 'action' ? end : start;

  const game = await playDeterministicGame({ callRuntime, seed: 1, profile: 'coverage', maxSteps: 1 });

  assert.equal(game.history[0].privateIsolated, null);
});

test('runtime loop reports fixed seed and recent actions when max steps are exhausted', async () => {
  const snapshot = { activePlayerId: 1, players: { 1: {}, 2: {} } };
  const running = { ok: true, snapshot, ...view('selectStartPlayer'), notifications: [] };
  const callRuntime = async () => running;

  await assert.rejects(
    playDeterministicGame({ callRuntime, seed: 1, profile: 'coverage', maxSteps: 1 }),
    error => error.message.includes('Deterministic game seed 1 failed')
      && error.message.includes('exceeded 1 steps in selectStartPlayer')
      && error.message.includes('actionSelectStartPlayer'),
  );
});

test('trigger notification alone does not prove a prepared conspiracy flow', async () => {
  const snapshot = { activePlayerId: 1, players: { 1: {}, 2: {} } };
  const activeArgs = {
    conspiraciesSituation: { 1: [{ position: 1, prepared: 1, triggered: 0 }] },
    _private: { myConspiracies: { 1: { id: 5, location_arg: 1 } } },
    mayTriggerConspiracy: 1,
  };
  const active = { ok: true, snapshot, ...view('playerTurn', activeArgs), notifications: [] };
  const opponent = {
    ok: true,
    snapshot,
    ...view('playerTurn', { ...activeArgs, _private: { myConspiracies: {} } }, 2),
    notifications: [],
  };
  const end = {
    ok: true,
    snapshot,
    gamedatas: { gamestate: { name: 'gameEnd' }, decreesSituation: [] },
    notifications: [{ type: 'triggerConspiracy', args: { conspiracyId: 5 } }],
  };
  const callRuntime = async request => {
    if (request.type === 'action') return end;
    if (request.type === 'view' && request.viewerId === 2) return opponent;
    return active;
  };

  const game = await playDeterministicGame({ callRuntime, seed: 1, profile: 'coverage', maxSteps: 1 });

  assert.equal(game.mechanisms.has('conspiracy-triggered'), false);
});

test('unsupported states include the last twenty trace entries', () => {
  const trace = Array.from({ length: 25 }, (_, step) => ({ step }));

  assert.throws(
    () => chooseAction(view('unexpectedState'), 'coverage', trace),
    error => error.message.includes('Unsupported deterministic state: unexpectedState')
      && error.message.includes('"step":5')
      && !error.message.includes('"step":4'),
  );
});
