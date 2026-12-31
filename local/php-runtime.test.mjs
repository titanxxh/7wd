import assert from 'node:assert/strict';
import { execFileSync, spawnSync } from 'node:child_process';
import test from 'node:test';

import { playDeterministicGame, scenarioSeeds } from './auto-player.mjs';
import { callRuntime } from './runtime-client.mjs';

async function completeWonderDraft(seed = 7, initial = null) {
  let result = initial ?? await callRuntime({ type: 'bootstrap', seed });
  for (let turn = 0; turn < 8 && result.gamedatas.gamestate.name === 'selectWonder'; turn++) {
    const round = result.snapshot.globals.current_wonder_selection_round;
    const wonder = result.snapshot.decks.wonder.find(card => card.location === `selection${round}`);
    assert.ok(wonder, `selection${round} must contain a wonder`);

    result = await callRuntime({
      type: 'action',
      snapshot: result.snapshot,
      action: 'actionSelectWonder',
      data: { wonderId: wonder.id },
      viewerId: result.snapshot.activePlayerId,
    });
    assert.equal(result.ok, true, result.error);
  }
  return result;
}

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

function withAvailableBuilding(result, buildingId) {
  const snapshot = structuredClone(result.snapshot);
  const target = snapshot.decks.building.find(card => card.id === buildingId);
  const replaced = snapshot.decks.building
    .filter(card => card.location === 'age1' && card.id !== buildingId)
    .sort((left, right) => right.location_arg - left.location_arg)[0];
  assert.ok(target && replaced);
  replaced.location = 'box';
  target.location = 'age1';
  target.location_arg = replaced.location_arg;
  snapshot.globalVarchars[23] = JSON.stringify([buildingId]);
  snapshot.players[snapshot.activePlayerId].player_coins = 100;
  return { ...result, snapshot };
}

async function playDiscardOnlyGame(seed = 7) {
  let result = await completeWonderDraft(seed);
  for (let turn = 0; turn < 90 && result.gamedatas.gamestate.name !== 'gameEnd'; turn++) {
    const state = result.gamedatas.gamestate.name;
    let action;
    let data;
    if (state === 'playerTurn') {
      const card = result.gamedatas.gamestate.args.draftpool.cards.find(candidate => candidate.available);
      assert.ok(card, `Age ${result.snapshot.globals.current_age} must contain an available building`);
      action = 'actionDiscardBuilding';
      data = { buildingId: card.building };
    } else if (state === 'selectStartPlayer') {
      action = 'actionSelectStartPlayer';
      data = { playerId: result.snapshot.activePlayerId };
    } else if (state === 'chooseAndPlaceDivinity') {
      const divinity = result.snapshot.decks.divinity.find(card => card.location === 'selection');
      const occupiedSpaces = new Set(
        result.snapshot.decks.divinity
          .filter(card => /^space\d+$/.test(card.location))
          .map(card => Number(card.location.slice(5))),
      );
      action = 'actionChooseAndPlaceDivinity';
      data = { divinityId: divinity.id, space: [1, 2, 3, 4, 5].find(space => !occupiedSpaces.has(space)) };
    } else {
      assert.fail(`Unexpected interactive state: ${state}`);
    }

    result = await callRuntime({
      type: 'action',
      snapshot: result.snapshot,
      action,
      data,
      viewerId: result.snapshot.activePlayerId,
    });
    assert.equal(result.ok, true, result.error);
  }
  return result;
}

const terminalStats = [
  'scientific_supremacy',
  'military_supremacy',
  'political_supremacy',
  'civilian_victory',
  'draw',
];

test('batch action validation uses production validators without mutating the snapshot', async () => {
  const start = await callRuntime({ type: 'bootstrap', seed: 10000 });
  const snapshot = structuredClone(start.snapshot);
  const result = await callRuntime({
    type: 'validate_actions',
    snapshot,
    viewerId: snapshot.activePlayerId,
    candidates: [
      { key: 'available', action: 'actionSelectWonder', data: { wonderId: start.gamedatas.gamestate.args.wonderSelection[0].id } },
      { key: 'missing', action: 'actionSelectWonder', data: { wonderId: 16 } },
      { key: 'wrong-state', action: 'actionDiscardBuilding', data: { buildingId: 1 } },
    ],
  });

  assert.equal(result.ok, true);
  assert.deepEqual(result.legal, ['available']);
  assert.deepEqual(result.snapshot, snapshot);
  assert.equal(result.chanceCursor, start.chanceCursor);
});

test('PHP enumerates the complete canonical legal set when candidates are omitted', async () => {
  const start = await callRuntime({
    type: 'bootstrap',
    seed: 10000,
    chance: { mode: 'record' },
    rulesOnly: true,
  });
  const result = await callRuntime({
    type: 'validate_actions',
    snapshot: start.snapshot,
    viewerId: start.snapshot.activePlayerId,
  });

  assert.equal(result.ok, true);
  assert.deepEqual(
    result.legal.sort(),
    start.gamedatas.gamestate.args.wonderSelection
      .map(wonder => `select_wonder(wonderId=${wonder.id})`)
      .sort(),
  );
  assert.deepEqual(result.snapshot, start.snapshot);
});

test('automatic action validation uses the acting seat for private conspiracies', async () => {
  const start = await completeWonderDraft(7);
  const available = start.gamedatas.gamestate.args.draftpool.cards.filter(card => card.available);
  assert.ok(available.length > 0);
  for (const actor of [1, 2]) {
    const snapshot = structuredClone(start.snapshot);
    const opponent = actor === 1 ? 2 : 1;
    snapshot.activePlayerId = actor;
    snapshot.currentPlayerId = opponent;
    for (const [id, owner] of [[15, actor], [16, opponent]]) {
      const card = snapshot.decks.conspiracy.find(card => card.id === id);
      card.location = owner;
      card.location_arg = 1;
    }

    const result = await callRuntime({ type: 'validate_actions', snapshot, viewerId: actor });
    assert.equal(result.ok, true, result.error);
    assert.deepEqual(
      result.legal.filter(action => action.startsWith('prepare_conspiracy(')).sort(),
      available.map(card => `prepare_conspiracy(buildingId=${card.building},conspiracyId=15)`).sort(),
    );
    assert.deepEqual(result.snapshot, snapshot);

    const denied = await callRuntime({ type: 'validate_actions', snapshot, viewerId: opponent });
    assert.equal(denied.ok, true, denied.error);
    assert.deepEqual(denied.legal, []);
    assert.deepEqual(denied.snapshot, snapshot);
  }
});

test('PHP action responses identify the committed canonical action', async () => {
  const start = await callRuntime({
    type: 'bootstrap',
    seed: 7,
    chance: { mode: 'record' },
    rulesOnly: true,
  });
  const wonderId = start.gamedatas.gamestate.args.wonderSelection[0].id;
  const result = await callRuntime({
    type: 'action',
    snapshot: start.snapshot,
    viewerId: start.snapshot.activePlayerId,
    action: 'actionSelectWonder',
    data: { wonderId },
    rulesOnly: true,
  });

  assert.equal(result.ok, true, result.error);
  assert.equal(result.canonicalAction, `select_wonder(wonderId=${wonderId})`);
  assert.notDeepEqual(result.snapshot, start.snapshot);
});

test('PHP commits a legal canonical action and rejects an invalid ID atomically', async () => {
  const start = await callRuntime({
    type: 'bootstrap',
    seed: 7,
    chance: { mode: 'record' },
    rulesOnly: true,
  });
  const wonderId = start.gamedatas.gamestate.args.wonderSelection[0].id;
  const request = {
    type: 'canonical_action',
    snapshot: start.snapshot,
    viewerId: start.snapshot.activePlayerId,
    actionId: wonderId - 1,
    canonicalAction: `select_wonder(wonderId=${wonderId})`,
    rulesOnly: true,
  };

  const accepted = await callRuntime(request);
  const mismatched = await callRuntime({ ...request, actionId: wonderId % 16 });
  const rejected = await callRuntime({ ...request, actionId: 4512 });

  assert.equal(accepted.ok, true, accepted.error);
  assert.equal(accepted.canonicalAction, request.canonicalAction);
  assert.notDeepEqual(accepted.snapshot, start.snapshot);
  assert.equal(mismatched.ok, false);
  assert.equal(mismatched.errorCategory, 'invalid_request');
  assert.deepEqual(mismatched.snapshot, start.snapshot);
  assert.equal(rejected.ok, false);
  assert.equal(rejected.errorCategory, 'invalid_request');
  assert.deepEqual(rejected.snapshot, start.snapshot);
});

test('PHP replay reconstructs the committed snapshot from seed and canonical history', async () => {
  const start = await callRuntime({
    type: 'bootstrap',
    seed: 7,
    chance: { mode: 'record' },
    rulesOnly: true,
  });
  const wonderId = start.gamedatas.gamestate.args.wonderSelection[0].id;
  const canonicalAction = `select_wonder(wonderId=${wonderId})`;
  const committed = await callRuntime({
    type: 'canonical_action',
    snapshot: start.snapshot,
    viewerId: start.snapshot.activePlayerId,
    actionId: wonderId - 1,
    canonicalAction,
    rulesOnly: true,
  });
  const replayed = await callRuntime({
    type: 'replay',
    rootSeed: 7,
    canonicalHistory: [canonicalAction],
    viewerId: 1,
    rulesOnly: true,
  });

  assert.equal(replayed.ok, true, replayed.error);
  assert.equal(replayed.gamedatas.me_id, 1);
  assert.deepEqual(replayed.snapshot, committed.snapshot);
});

test('action validation does not consume future replay chance events', async () => {
  const recorded = await callRuntime({
    type: 'bootstrap',
    seed: 11,
    chance: { mode: 'record' },
  });
  const replayed = await completeWonderDraft(11, await callRuntime({
    type: 'bootstrap',
    seed: 999,
    chance: { mode: 'replay', tape: recorded.chanceTape },
  }));
  const playerId = [1, 2].find(id => replayed.gamedatas.gamestate.args.wondersSituation[id]
    .some(wonder => wonder.wonder === 6));
  const snapshot = structuredClone(replayed.snapshot);
  snapshot.activePlayerId = playerId;
  snapshot.currentPlayerId = playerId;
  snapshot.players[playerId].player_coins = 100;
  const buildingId = availableBuilding(replayed).building;
  const result = await callRuntime({
    type: 'validate_actions',
    snapshot,
    viewerId: playerId,
    candidates: [{
      key: 'great-library',
      action: 'actionConstructWonder',
      data: { buildingId, wonderId: 6 },
    }],
  });

  assert.deepEqual(result.legal, ['great-library']);
  assert.deepEqual(result.snapshot, snapshot);
  assert.equal(result.chanceCursor, snapshot.chance.cursor);
});

test('rules-only runtime responses skip HTML rendering without changing rules data', async () => {
  const rendered = await callRuntime({ type: 'bootstrap', seed: 10000 });
  const rulesOnly = await callRuntime({ type: 'bootstrap', seed: 10000, rulesOnly: true });

  assert.equal(rulesOnly.viewHtml, '');
  assert.deepEqual(rulesOnly.snapshot, rendered.snapshot);
  assert.deepEqual(rulesOnly.gamedatas, rendered.gamedatas);
  assert.deepEqual(rulesOnly.refereeState, rendered.refereeState);
});

test('one deterministic game exercises every core expansion mechanism and ends', async () => {
  const game = await playDeterministicGame({
    callRuntime,
    seed: 1,
    profile: 'coverage',
    maxSteps: 240,
  });

  assert.equal(game.result.gamedatas.gamestate.name, 'gameEnd');
  assert.deepEqual([...game.mechanisms].sort(), [
    'conspiracy-prepared',
    'conspiracy-triggered',
    'decree-controlled',
    'divinity-activated',
    'divinity-placed',
    'influence-placed',
    'mythology-resolved',
    'offering-used',
    'pantheon-wonder-resolved',
    'senate-control-changed',
  ]);
  assert.ok(game.history.length < 240);
  assert.equal(game.result.snapshot.globals.current_age, 3);
  assert.ok(game.history.some(entry => entry.action === 'actionSelectStartPlayer'));
  assert.equal(terminalStats.reduce(
    (sum, name) => sum + game.result.snapshot.stats.table[name],
    0,
  ), 1);
  const privateChecks = game.history
    .map(entry => entry.privateIsolated)
    .filter(result => result !== null);
  assert.ok(privateChecks.length > 0);
  assert.ok(privateChecks.every(result => result === true));
  assert.equal(game.result.gamedatas.pantheon, 1);
  assert.equal(game.result.gamedatas.agora, 1);
  assert.ok(game.history.some(entry => entry.action === 'actionChooseConspiracy'));
  assert.ok(game.history.some(entry => entry.action === 'actionChooseConspireRemnantPosition'));
  const prepared = game.history.find(entry => entry.succeeded && entry.action === 'actionPrepareConspiracy');
  const triggered = game.history.find(entry => entry.succeeded
    && entry.action === 'actionTriggerConspiracy'
    && entry.data.conspiracyId === prepared?.data.conspiracyId);
  assert.ok(prepared);
  assert.ok(triggered);
  assert.ok(triggered.step > prepared.step);
  const offeringAcquisition = game.history.find(entry => entry.evidence?.some(evidence => evidence.type === 'offering-acquired'));
  const offeringEvidence = offeringAcquisition?.evidence.find(evidence => evidence.type === 'offering-acquired');
  const offeringActivation = game.history.find(entry => entry.succeeded
    && entry.action === 'actionActivateDivinity'
    && entry.data.offeringTokenIds.split(',').includes(String(offeringEvidence?.tokenId)));
  assert.ok(offeringAcquisition);
  assert.ok(offeringActivation);
  assert.ok(offeringAcquisition.step < offeringActivation.step);
  assert.ok(game.history.some(entry => entry.action === 'actionConstructBuilding'
    && entry.data.buildingId >= 74 && entry.data.buildingId <= 80));
  assert.ok(game.history.some(entry => entry.action === 'actionConstructWonder' && entry.data.wonderId === 14));
  assert.ok(game.history.some(entry => entry.notifications.includes('decreeReveal')));
});

const scoreCategories = [
  'blue',
  'green',
  'yellow',
  'purple',
  'divinities',
  'wonders',
  'progresstokens',
  'coins',
  'military',
  'senate',
];

for (const [profile, stat] of [
  ['scientific', 'scientific_supremacy'],
  ['military', 'military_supremacy'],
  ['political', 'political_supremacy'],
  ['civilian', 'civilian_victory'],
  ['draw', 'draw'],
]) {
  test(`${profile} fixed-seed game reaches its expected terminal condition`, async () => {
    const game = await playDeterministicGame({
      callRuntime,
      seed: scenarioSeeds[profile],
      profile,
      maxSteps: 240,
    });
    const replay = await playDeterministicGame({
      callRuntime,
      seed: scenarioSeeds[profile],
      profile,
      maxSteps: 240,
    });

    for (const completed of [game, replay]) {
      assert.equal(completed.result.gamedatas.gamestate.name, 'gameEnd');
      assert.equal(completed.result.gamedatas.pantheon, 1);
      assert.equal(completed.result.gamedatas.agora, 1);
      assert.equal(completed.result.snapshot.stats.table[stat], 1);
      assert.equal(completed.result.snapshot.globals.end_game_condition, {
        scientific: 1,
        military: 2,
        civilian: 3,
        draw: 5,
        political: 6,
      }[profile]);
      assert.equal(terminalStats.reduce(
        (sum, name) => sum + completed.result.snapshot.stats.table[name],
        0,
      ), 1);
      const winners = Object.values(completed.result.snapshot.players)
        .filter(player => player.player_score === 1)
        .map(player => player.player_id);
      assert.deepEqual(winners, profile === 'draw' ? [] : [1]);

      const { snapshot, gamedatas } = completed.result;
      if (profile === 'scientific') {
        assert.equal(snapshot.stats.player[1].science_symbols, 6);
        assert.ok(snapshot.stats.player[2].science_symbols < 6);
      } else if (profile === 'military') {
        assert.equal(snapshot.globals.conflict_pawn_position, 9);
      } else if (profile === 'political') {
        const chambers = Object.values(gamedatas.senateSituation.chambers);
        assert.equal(chambers.length, 6);
        assert.ok(chambers.every(chamber => chamber.controller === 1));
      } else {
        assert.equal(snapshot.globals.current_age, 3);
        assert.equal(snapshot.decks.building.filter(
          card => /^age[123]$/.test(String(card.location)),
        ).length, 0);
        for (const player of Object.values(snapshot.players)) {
          assert.equal(
            scoreCategories.reduce((sum, category) => sum + player[`player_score_${category}`], 0),
            player.player_score_total,
          );
        }
        if (profile === 'civilian') {
          assert.ok(snapshot.players[1].player_score_total > snapshot.players[2].player_score_total);
          assert.equal(snapshot.stats.table.scientific_supremacy, 0);
          assert.equal(snapshot.stats.table.military_supremacy, 0);
          assert.equal(snapshot.stats.table.political_supremacy, 0);
        } else {
          assert.equal(snapshot.players[1].player_score_total, snapshot.players[2].player_score_total);
          assert.equal(snapshot.players[1].player_score_blue, snapshot.players[2].player_score_blue);
          assert.ok(snapshot.stats.player[1].science_symbols < 6);
          assert.ok(snapshot.stats.player[2].science_symbols < 6);
        }
      }
    }
    assert.equal(replay.history.length, game.history.length);
    assert.deepEqual(
      replay.history.map(({ state, viewerId, action, data }) => ({ state, viewerId, action, data })),
      game.history.map(({ state, viewerId, action, data }) => ({ state, viewerId, action, data })),
    );
    assert.deepEqual(replay.result.snapshot, game.result.snapshot);
  });
}

test('extension BGA primitives preserve zero values and expose state and deck queries', () => {
  const source = [
    "require 'local/php/BgaRuntime.php';",
    "APP_GameAction::setRequestData(['top' => 0]);",
    "$top = APP_GameAction::getArg('top', AT_posint, true);",
    "LocalStore::reset(1);",
    "$game = new LocalSevenWondersDuel();",
    "$deck = new Bga\\GameFramework\\Components\\Deck('probe');",
    "$ids = $deck->createCards([['type' => 1, 'type_arg' => 0, 'nbr' => 2], ['type' => 1, 'type_arg' => 2, 'nbr' => 1], ['type' => 1, 'type_arg' => 0, 'nbr' => 1]]);",
    "$deck->moveCard($ids[0], 'choice', 0);",
    "$deck->moveCard($ids[1], 'choice', 1);",
    "$deck->moveCard($ids[2], 'choice', 1);",
    "$deck->moveCard($ids[3], 'choice', 2);",
    "$defaultId = $deck->createCards([['type' => 2, 'nbr' => 1]])[0];",
    "$deck->moveCard($defaultId, 'defaulted');",
    "$cards = $deck->getCardsOfTypeInLocation(1, null, 'choice');",
    "$filteredCards = $deck->getCardsOfTypeInLocation(1, 0, 'choice', 1);",
    "$states = $game->gamestate->getStatesAsArray();",
    "echo json_encode(['top' => $top, 'cards' => $cards, 'filteredCards' => $filteredCards, 'defaultPosition' => $deck->getCard($defaultId)['location_arg'], 'state' => $states[5]['name'], 'endState' => $states[99]]);",
  ].join('\n');

  const result = JSON.parse(execFileSync('php', ['-r', source], { encoding: 'utf8' }));
  assert.equal(result.top, 0);
  assert.deepEqual(Object.keys(result.cards), ['1', '2', '3', '4']);
  assert.deepEqual(Object.values(result.cards).map(card => card.location_arg), [0, 1, 1, 2]);
  assert.deepEqual(Object.keys(result.filteredCards), ['2']);
  assert.equal(result.filteredCards['2'].type_arg, 0);
  assert.equal(result.filteredCards['2'].location_arg, 1);
  assert.equal(result.defaultPosition, 0);
  assert.equal(result.state, 'selectWonder');
  assert.deepEqual(result.endState, { name: 'gameEnd', type: 'manager' });
});

test('local store supports the production expansion SQL', () => {
  const source = [
    "require 'local/php/BgaFramework.php';",
    'LocalStore::reset(1);',
    "$decrees = new Bga\\GameFramework\\Components\\Deck('decree');",
    "$decrees->createCards([['type' => 1, 'nbr' => 6]], 'board');",
    "$decrees->shuffle('board');",
    'LocalStore::query("UPDATE decree SET card_location_arg = CONCAT(card_location_arg + 1, \'1\') WHERE card_location = \'board\'");',
    'LocalStore::query("UPDATE decree SET card_type_arg = 1 WHERE card_location_arg IN (11, 31 , 51)");',
    "$conspiracies = new Bga\\GameFramework\\Components\\Deck('conspiracy');",
    "$conspiracies->createCards([['type' => 1, 'nbr' => 4]], 'deck');",
    'LocalStore::query("UPDATE conspiracy SET card_type_arg = 1 WHERE card_id=\'4\'");',
    "$buildings = new Bga\\GameFramework\\Components\\Deck('building');",
    "$buildings->createCards([['type' => 1, 'nbr' => 2]], 'box');",
    "$buildings->createCards([['type' => 1, 'nbr' => 64]], 'deck');",
    "$buildings->createCards([['type' => 67, 'nbr' => 1]], 'box');",
    "$decreeRows = $decrees->getCardsInLocation('board');",
    "$positions = array_map('intval', array_column($decreeRows, 'location_arg')); sort($positions);",
    "$visible = array_map('intval', array_column(array_filter($decreeRows, fn($card) => (int) $card['type_arg'] === 1), 'location_arg')); sort($visible);",
    'LocalStore::query("UPDATE decree SET card_type_arg = 1 WHERE card_id = 3");',
    "$box = LocalStore::collection(\"SELECT * FROM building WHERE card_location = 'box' AND card_id >= 1 AND card_id <= 66 ORDER BY card_id\");",
    "$chamber = LocalStore::collection(\"SELECT * FROM decree WHERE card_location = 'board' AND card_location_arg >= 30 AND card_location_arg <= 39 ORDER BY card_location_arg\");",
    "echo json_encode(['decreePositions' => $positions, 'visibleDecrees' => $visible, 'triggeredConspiracyTypeArg' => $conspiracies->getCard(4)['type_arg'], 'revealedDecreeTypeArg' => $decrees->getCard(3)['type_arg'], 'boxBuildingIds' => array_map('intval', array_keys($box)), 'chamberDecreePositions' => array_map('intval', array_column($chamber, 'card_location_arg'))]);",
  ].join('\n');

  const result = JSON.parse(execFileSync('php', ['-r', source], { encoding: 'utf8' }));
  assert.deepEqual(result, {
    decreePositions: [11, 21, 31, 41, 51, 61],
    visibleDecrees: [11, 31, 51],
    triggeredConspiracyTypeArg: 1,
    revealedDecreeTypeArg: 1,
    boxBuildingIds: [1, 2],
    chamberDecreePositions: [31],
  });
});

test('bootstrap deterministically creates a Pantheon and Agora game', async () => {
  const first = await callRuntime({ type: 'bootstrap', seed: 1 });
  const second = await callRuntime({ type: 'bootstrap', seed: 1 });
  const count = (deck, location) => deck.filter(card => card.location === location).length;
  const deckNames = [
    'building',
    'conspiracy',
    'decree',
    'divinity',
    'influence_cube',
    'mythology_token',
    'offering_token',
    'progress_token',
    'wonder',
  ];

  assert.equal(first.gamedatas.gamestate.name, 'selectWonder');
  assert.equal(Object.keys(first.gamedatas.players).length, 2);
  assert.equal(first.gamedatas.pantheon, 1);
  assert.equal(first.gamedatas.agora, 1);
  assert.deepEqual([
    first.snapshot.globals.option_pantheon_wonders,
    first.snapshot.globals.option_pantheon_progress_tokens,
    first.snapshot.globals.option_agora_wonders,
    first.snapshot.globals.option_agora_progress_tokens,
  ], [0, 0, 0, 0]);
  assert.deepEqual(Object.keys(first.snapshot.decks).sort(), deckNames);
  assert.deepEqual(first.snapshot.decks, second.snapshot.decks);
  assert.deepEqual([1, 2, 3].map(age => count(first.snapshot.decks.building, `age${age}`)), [25, 25, 23]);
  assert.equal(first.snapshot.decks.wonder.filter(card => /^selection[12]$/.test(card.location)).length, 8);
  assert.deepEqual(
    first.snapshot.decks.wonder
      .filter(card => /^selection[12]$/.test(card.location))
      .map(card => card.id)
      .sort((left, right) => left - right),
    [2, 6, 10, 12, 13, 14, 15, 16],
  );
  assert.equal(count(first.snapshot.decks.progress_token, 'board'), 5);
  assert.equal(first.snapshot.decks.divinity.length, 16);
  assert.equal(count(first.snapshot.decks.mythology_token, 'board'), 5);
  assert.equal(count(first.snapshot.decks.offering_token, 'board'), 3);
  assert.equal(count(first.snapshot.decks.decree, 'board'), 6);
  assert.deepEqual(
    first.snapshot.decks.decree
      .filter(card => card.location === 'board')
      .map(card => card.location_arg)
      .sort((left, right) => left - right),
    [11, 21, 31, 41, 51, 61],
  );
  assert.deepEqual(
    first.snapshot.decks.decree
      .filter(card => card.location === 'board' && card.type_arg === 1)
      .map(card => card.location_arg)
      .sort((left, right) => left - right),
    [11, 31, 51],
  );
  assert.equal(count(first.snapshot.decks.conspiracy, 'deck'), 16);
  assert.equal(count(first.snapshot.decks.influence_cube, 1), 12);
  assert.equal(count(first.snapshot.decks.influence_cube, 2), 12);

  const wonderId = first.gamedatas.gamestate.args.wonderSelection[0].id;
  const action = await callRuntime({
    type: 'action',
    snapshot: first.snapshot,
    action: 'actionSelectWonder',
    data: { wonderId },
    viewerId: first.snapshot.activePlayerId,
  });
  assert.equal(action.ok, true, action.error);
  assert.equal(action.gamedatas.pantheon, 1);
  assert.equal(action.gamedatas.agora, 1);
  assert.deepEqual(Object.keys(action.snapshot.decks).sort(), deckNames);
  assert.deepEqual(action.notifications.map(notification => notification.type), ['wonderSelected']);

  const view = await callRuntime({ type: 'view', snapshot: action.snapshot, viewerId: action.snapshot.activePlayerId });
  assert.equal(view.ok, true, view.error);
  assert.equal(view.gamedatas.pantheon, 1);
  assert.equal(view.gamedatas.agora, 1);
  assert.deepEqual(Object.keys(view.snapshot.decks).sort(), deckNames);
  assert.deepEqual(view.snapshot, action.snapshot);
  assert.deepEqual(view.notifications, []);
});

test('chance tape records and replays every semantic setup shuffle', async () => {
  const recorded = await callRuntime({
    type: 'bootstrap',
    seed: 7,
    chance: { mode: 'record' },
  });
  assert.equal(
    recorded.chanceScopeRegistryHash,
    'ce6e5b115bac55781672c828b8bea4f800a7907068d3253827f4ab7749ed89b0',
  );
  assert.equal(recorded.chanceCursor, 26);
  assert.equal(recorded.chanceTape.length, 26);
  assert.deepEqual(recorded.consumedChanceEvents, recorded.chanceTape);
  assert.deepEqual(recorded.chanceTape[0].scope, {
    deck: 'wonder',
    location: 'deck',
    reason: 'setup_initial_pool',
  });
  for (const [semanticScopeId, event] of recorded.chanceTape.entries()) {
    assert.equal(event.operation, 'shuffle');
    assert.equal(event.semantic_scope_id, semanticScopeId);
    assert.equal(event.invocation_index, 0);
    assert.deepEqual(event.candidates, [...event.candidates].sort((left, right) => left - right));
    assert.deepEqual([...event.outcome].sort((left, right) => left - right), event.candidates);
  }

  const replayed = await callRuntime({
    type: 'bootstrap',
    seed: 999,
    chance: { mode: 'replay', tape: recorded.chanceTape },
  });
  assert.deepEqual(replayed.snapshot.decks, recorded.snapshot.decks);
  assert.equal(replayed.chanceCursor, 26);
  assert.deepEqual(replayed.consumedChanceEvents, recorded.chanceTape);

  const invalidTape = structuredClone(recorded.chanceTape);
  invalidTape[0].candidates.pop();
  await assert.rejects(
    callRuntime({
      type: 'bootstrap',
      seed: 7,
      chance: { mode: 'replay', tape: invalidTape },
    }),
    /Chance tape candidates do not match/,
  );
});

test('chance tape assigns stable runtime scopes to Enki and both shuffle conspiracies', () => {
  const source = [
    "require 'local/php/BgaRuntime.php';",
    "LocalStore::reset(7, 'record');",
    '$game = new LocalSevenWondersDuel();',
    "$game->localSetup([1 => ['player_canal' => '', 'player_name' => 'Player 1', 'player_avatar' => ''], 2 => ['player_canal' => '', 'player_name' => 'Player 2', 'player_avatar' => '']]);",
    '$game->gamestate->nextState();',
    'LocalStore::setCurrentPlayerId(LocalStore::activePlayerId());',
    '$baseline = LocalStore::export();',
    '$scopeIds = [];',
    'foreach ([28, 29, 30] as $scopeId) {',
    '  LocalStore::load($baseline);',
    '  $game = new LocalSevenWondersDuel();',
    '  if ($scopeId === 28) { SWD\\Divinities::setEnkiProgressTokens(); }',
    '  else { SWD\\Conspiracy::get($scopeId === 29 ? 5 : 10)->trigger(SWD\\Player::getActive()); }',
    '  $events = LocalStore::chanceEventsSince(26);',
    "  $scopeIds[] = $events[0]['semantic_scope_id'];",
    '}',
    'echo json_encode($scopeIds);',
  ].join('\n');

  const scopeIds = JSON.parse(execFileSync('php', ['-r', source], { encoding: 'utf8' }));
  assert.deepEqual(scopeIds, [28, 29, 30]);
});

test('chance tape records and replays both Great Library shuffles', async () => {
  const constructGreatLibrary = async boot => {
    const turn = await completeWonderDraft(11, boot);
    const playerId = [1, 2].find(id => turn.gamedatas.gamestate.args.wondersSituation[id]
      .some(wonder => wonder.wonder === 6));
    const snapshot = structuredClone(turn.snapshot);
    snapshot.activePlayerId = playerId;
    snapshot.currentPlayerId = playerId;
    snapshot.players[playerId].player_coins = 100;
    const fixture = { ...turn, snapshot };
    return takeAction(fixture, 'actionConstructWonder', {
      buildingId: availableBuilding(fixture).building,
      wonderId: 6,
    });
  };

  const recorded = await constructGreatLibrary(await callRuntime({
    type: 'bootstrap',
    seed: 11,
    chance: { mode: 'record' },
  }));
  assert.equal(recorded.ok, true, recorded.error);
  assert.deepEqual(
    recorded.consumedChanceEvents.map(event => event.semantic_scope_id),
    [26, 27],
  );
  assert.equal(recorded.chanceCursor, 28);

  const replayed = await constructGreatLibrary(await callRuntime({
    type: 'bootstrap',
    seed: 999,
    chance: { mode: 'replay', tape: recorded.chanceTape },
  }));
  assert.equal(replayed.ok, true, replayed.error);
  assert.deepEqual(replayed.snapshot.decks, recorded.snapshot.decks);
  assert.deepEqual(replayed.consumedChanceEvents, recorded.consumedChanceEvents);
});

test('bootstrap renders the production template for the active viewer', async () => {
  const result = await callRuntime({ type: 'bootstrap', seed: 7 });

  assert.match(result.viewHtml, /id="swd"/);
  assert.match(result.viewHtml, /id="draftpool"/);
  assert.doesNotMatch(result.viewHtml, /<!-- BEGIN [A-Za-z0-9_]+ -->/);
  assert.doesNotMatch(result.viewHtml, /\{PLAYER_ID\}/);
  assert.match(result.viewHtml, /\$\{jsId\}/);
});

test('view renders either player perspective without changing the snapshot', async () => {
  const boot = await callRuntime({ type: 'bootstrap', seed: 7 });
  const player1 = await callRuntime({ type: 'view', snapshot: boot.snapshot, viewerId: 1 });
  const player2 = await callRuntime({ type: 'view', snapshot: boot.snapshot, viewerId: 2 });

  assert.equal(player1.ok, true);
  assert.equal(player2.ok, true);
  assert.equal(player1.gamedatas.me_id, 1);
  assert.equal(player1.gamedatas.opponent_id, 2);
  assert.equal(player2.gamedatas.me_id, 2);
  assert.equal(player2.gamedatas.opponent_id, 1);
  assert.match(player1.viewHtml, /id="swd"/);
  assert.match(player2.viewHtml, /id="swd"/);
  assert.deepEqual(player1.snapshot, boot.snapshot);
  assert.deepEqual(player2.snapshot, boot.snapshot);
  assert.deepEqual(player1.notifications, []);
  assert.deepEqual(player2.notifications, []);
});

test('Gate reveals its Divinities and Enki Progress tokens to both players', async () => {
  const boot = await callRuntime({ type: 'bootstrap', seed: 10000 });
  const snapshot = structuredClone(boot.snapshot);
  const divinityIds = [1, 5, 8, 10, 14];
  const progressTokenIds = [1, 11];
  snapshot.stateId = 59;
  snapshot.activePlayerId = 2;
  snapshot.currentPlayerId = 2;
  snapshot.decks.divinity.forEach(card => {
    if (divinityIds.includes(card.id)) {
      card.location = 'selection';
      card.location_arg = 0;
    }
  });
  snapshot.decks.progress_token.forEach(card => {
    if (progressTokenIds.includes(card.id)) {
      card.location = 'enki';
      card.location_arg = 0;
    }
  });

  for (const viewerId of [1, 2]) {
    const view = await callRuntime({ type: 'view', snapshot, viewerId });

    assert.equal(view.ok, true, view.error);
    assert.deepEqual([...view.gamedatas.gamestate.args.divinityIds].sort((a, b) => a - b), divinityIds);
    assert.deepEqual(
      [...view.gamedatas.gamestate.args.enkiProgressTokenIds].sort((a, b) => a - b),
      progressTokenIds,
    );
  }

  const rejected = await callRuntime({
    type: 'action',
    snapshot,
    viewerId: 2,
    action: 'actionChooseDivinityFromTopCards',
    data: { divinityId: 2 },
  });
  assert.equal(rejected.ok, false);
  assert.deepEqual(rejected.snapshot, snapshot);
  assert.deepEqual(rejected.notifications, []);
});

test('view rejects a viewer who is not at the table', async () => {
  const boot = await callRuntime({ type: 'bootstrap', seed: 7 });
  const result = await callRuntime({ type: 'view', snapshot: boot.snapshot, viewerId: 3 });

  assert.equal(result.ok, false);
  assert.deepEqual(result.snapshot, boot.snapshot);
  assert.deepEqual(result.notifications, []);
});

test('view rejects invalid rng state and malformed deck cards', async () => {
  const boot = await callRuntime({ type: 'bootstrap', seed: 7 });
  const snapshots = [
    { ...boot.snapshot, rngState: 0 },
    { ...boot.snapshot, decks: { ...boot.snapshot.decks, wonder: [{ id: 0 }] } },
    {
      ...boot.snapshot,
      decks: {
        ...boot.snapshot.decks,
        building: [...boot.snapshot.decks.building, { ...boot.snapshot.decks.building[0] }],
      },
    },
  ];

  for (const snapshot of snapshots) {
    const result = await callRuntime({ type: 'view', snapshot, viewerId: 1 });

    assert.equal(result.ok, false);
    assert.match(result.error, /Invalid local runtime snapshot/);
    assert.deepEqual(result.snapshot, snapshot);
    assert.deepEqual(result.notifications, []);
  }
});

test('view rejects snapshots outside the two-player dual-expansion contract', async () => {
  const boot = await callRuntime({ type: 'bootstrap', seed: 7 });
  const player3 = { ...boot.snapshot.players[2], player_id: 3, player_no: 3 };
  const hiddenOptions = [
    'option_pantheon_wonders',
    'option_pantheon_progress_tokens',
    'option_agora_wonders',
    'option_agora_progress_tokens',
  ];
  const snapshots = [
    { ...boot.snapshot, stateId: 999 },
    { ...boot.snapshot, stateId: 60 },
    { ...boot.snapshot, globals: { ...boot.snapshot.globals, option_pantheon: 0 } },
    ...hiddenOptions.map(option => ({
      ...boot.snapshot,
      globals: { ...boot.snapshot.globals, [option]: 1 },
    })),
    {
      ...boot.snapshot,
      globals: { ...boot.snapshot.globals, option_pantheon_wonders: '0' },
    },
    {
      ...boot.snapshot,
      players: { ...boot.snapshot.players, 3: player3 },
      stats: {
        ...boot.snapshot.stats,
        player: { ...boot.snapshot.stats.player, 3: { ...boot.snapshot.stats.player[2] } },
      },
    },
    { ...boot.snapshot, activePlayerId: null },
  ];

  for (const snapshot of snapshots) {
    const result = await callRuntime({ type: 'view', snapshot, viewerId: 1 });

    assert.equal(result.ok, false);
    assert.match(result.error, /Invalid local runtime snapshot/);
    assert.deepEqual(result.snapshot, snapshot);
    assert.deepEqual(result.notifications, []);
  }
});

test('local template page snapshots nested blocks and preserves unknown placeholders', () => {
  const source = [
    "require 'local/php/LocalView.php';",
    "$template = '<!-- BEGIN parent --><section>{GLOBAL}<!-- BEGIN child --><i>{VALUE}</i>${jsId}{UNKNOWN}<!-- END child --></section><!-- END parent -->';",
    "$page = new LocalTemplatePage($template);",
    "$page->begin_block('game', 'child');",
    "$page->begin_block('game', 'parent');",
    "$page->insert_block('child', ['VALUE' => 'first']);",
    "$page->insert_block('parent');",
    "$page->reset_subblocks('child');",
    "$page->insert_block('child', ['VALUE' => 'second']);",
    "$page->insert_block('parent');",
    "echo $page->render(['GLOBAL' => 'global']);",
  ].join('\n');

  const html = execFileSync('php', ['-r', source], { encoding: 'utf8' });

  assert.equal(
    html,
    '<section>global<i>first</i>${jsId}{UNKNOWN}</section><section>global<i>second</i>${jsId}{UNKNOWN}</section>',
  );
});

test('actionSelectWonder executes the production snake draft', async () => {
  const boot = await callRuntime({ type: 'bootstrap', seed: 7 });
  const wonderId = boot.gamedatas.gamestate.args.wonderSelection[0].id;
  const result = await callRuntime({
    type: 'action',
    snapshot: boot.snapshot,
    action: 'actionSelectWonder',
    data: { wonderId },
    viewerId: boot.snapshot.activePlayerId,
  });

  assert.equal(result.notifications[0].type, 'wonderSelected');
  assert.notDeepEqual(result.snapshot.decks.wonder, boot.snapshot.decks.wonder);
  assert.equal(result.gamedatas.gamestate.name, 'selectWonder');
  assert.equal(result.snapshot.activePlayerId, 2);
  assert.equal(result.gamedatas.me_id, boot.snapshot.activePlayerId);
});

test('selecting an unknown wonder returns the unchanged snapshot', async () => {
  const boot = await callRuntime({ type: 'bootstrap', seed: 7 });
  const result = await takeAction(boot, 'actionSelectWonder', { wonderId: 999 });

  assert.equal(result.ok, false);
  assert.deepEqual(result.snapshot, boot.snapshot);
  assert.deepEqual(result.notifications, []);
});

test('Curia Julia rejects a conspiracy outside its private selection', async () => {
  const choice = await completeWonderDraft(1);
  assert.equal(choice.gamedatas.gamestate.name, 'conspire');
  const candidates = new Set(Object.keys(
    choice.gamedatas.gamestate.args._private.conspiracies,
  ).map(Number));
  const invalid = choice.snapshot.decks.conspiracy
    .find(conspiracy => !candidates.has(conspiracy.id));

  const result = await takeAction(choice, 'actionChooseConspiracy', {
    conspiracyId: invalid.id,
  });
  assert.equal(result.ok, false);
  assert.deepEqual(result.snapshot, choice.snapshot);
  assert.deepEqual(result.notifications, []);
});

test('Treason rejects buildings from a future Age', async () => {
  const boot = await callRuntime({ type: 'bootstrap', seed: 7 });
  const snapshot = structuredClone(boot.snapshot);
  const building = snapshot.decks.building.find(card => card.id === 56);
  building.location = 'box';
  building.location_arg = 0;
  snapshot.stateId = 39;
  snapshot.globals.current_age = 2;
  snapshot.globalVarchars[36] = JSON.stringify(['nextPlayerTurn']);

  const result = await callRuntime({
    type: 'action',
    snapshot,
    action: 'actionConstructBuildingFromBox',
    data: { buildingId: building.id },
    viewerId: snapshot.activePlayerId,
  });

  assert.equal(result.ok, false);
  assert.deepEqual(result.snapshot, snapshot);
  assert.deepEqual(result.notifications, []);
});

test('Curia Julia resolves its automatic selection before revealing round two', async () => {
  let result = await callRuntime({ type: 'bootstrap', seed: 4 });
  for (let choice = 0; choice < 3; choice += 1) {
    const round = result.snapshot.globals.current_wonder_selection_round;
    const wonder = result.snapshot.decks.wonder.find(card => card.location === `selection${round}`);
    result = await takeAction(result, 'actionSelectWonder', { wonderId: wonder.id });
    assert.equal(result.ok, true, result.error);
  }

  assert.equal(result.gamedatas.gamestate.name, 'conspire');
  assert.equal(result.snapshot.globals.current_wonder_selection_round, 1);
  for (const viewerId of [1, 2]) {
    const view = await callRuntime({ type: 'view', snapshot: result.snapshot, viewerId });
    assert.deepEqual(view.gamedatas.wondersSituation.selection, []);
  }
});

test('Knossos place influence enforces chamber bounds and allows skipping', async () => {
  const choice = await completeWonderDraft(3);
  assert.equal(choice.gamedatas.gamestate.name, 'placeInfluence');

  for (const chamber of [0, 7]) {
    const rejected = await takeAction(choice, 'actionPlaceInfluence', { chamber });
    assert.equal(rejected.ok, false);
    assert.deepEqual(rejected.snapshot, choice.snapshot);
    assert.deepEqual(rejected.notifications, []);
  }

  const skipped = await takeAction(choice, 'actionSkipMoveInfluence', {});
  assert.equal(skipped.ok, true, skipped.error);
  assert.notEqual(skipped.gamedatas.gamestate.name, 'placeInfluence');
  assert.ok(skipped.notifications.some(notification => notification.type === 'message'));
});

test('forced military influence placement rejects skipping', async () => {
  const boot = await callRuntime({ type: 'bootstrap', seed: 7 });
  const snapshot = structuredClone(boot.snapshot);
  snapshot.stateId = 35;
  snapshot.globals.optional_place_influence = 0;
  snapshot.globalVarchars[36] = JSON.stringify(['nextPlayerTurn']);

  const result = await callRuntime({
    type: 'action',
    snapshot,
    action: 'actionSkipMoveInfluence',
    data: {},
    viewerId: snapshot.activePlayerId,
  });

  assert.equal(result.ok, false);
  assert.deepEqual(result.snapshot, snapshot);
  assert.deepEqual(result.notifications, []);
});

test('Minerva rejects occupied and off-track spaces but can protect either capital', async () => {
  const boot = await callRuntime({ type: 'bootstrap', seed: 10000 });
  const snapshot = structuredClone(boot.snapshot);
  snapshot.stateId = 56;

  for (const conflict of [-3, 0, 4]) {
    snapshot.globals.conflict_pawn_position = conflict;
    const choices = await callRuntime({
      type: 'validate_actions',
      snapshot,
      viewerId: snapshot.activePlayerId,
    });
    assert.equal(choices.ok, true, choices.error);
    const positions = Array.from({ length: 19 }, (_, index) => index - 9);
    assert.deepEqual(
      choices.legal.sort(),
      positions.filter(p => p !== conflict).map(p => `place_minerva_token(position=${p})`).sort(),
    );
    assert.deepEqual(choices.snapshot, snapshot);

    for (const position of [conflict, -10, 10]) {
      const result = await takeAction({ snapshot }, 'actionPlaceMinervaToken', { position });
      assert.equal(result.ok, false, `position ${position} with conflict at ${conflict}`);
      assert.deepEqual(result.snapshot, snapshot);
      assert.deepEqual(result.notifications, []);
    }
    for (const position of [-9, 9]) {
      const result = await takeAction({ snapshot }, 'actionPlaceMinervaToken', { position });
      assert.equal(result.ok, true, result.error);
      assert.equal(result.snapshot.globals.minerva_pawn_position, position);
      assert.equal(result.snapshot.globals.conflict_pawn_position, conflict);
    }
  }
});

async function militaryTokenInterruptionFixture(actor = 1, reserve = 12, start = 2) {
  const turn = await completeWonderDraft(7);
  const building = Object.values(turn.gamedatas.buildings).find(candidate => candidate.military === 2);
  assert.ok(building);
  const fixture = withAvailableBuilding(turn, building.id);
  const { snapshot } = fixture;
  snapshot.activePlayerId = actor;
  snapshot.currentPlayerId = actor;
  snapshot.globals.conflict_pawn_position = actor === 1 ? start : -start;
  snapshot.globals[actor === 1 ? 'military_token3' : 'military_token2'] = 2;
  snapshot.players[actor].player_coins = 100;
  const cubes = snapshot.decks.influence_cube.filter(cube => cube.type === actor);
  assert.equal(cubes.length, 12);
  for (const cube of cubes.slice(reserve)) cube.location = 'chamber1';
  return takeAction(fixture, 'actionConstructBuilding', { buildingId: building.id });
}

for (const actor of [1, 2]) {
  test(`small military token with no cubes continues the turn for player ${actor}`, async () => {
    for (const start of [2, 1]) {
      const result = await militaryTokenInterruptionFixture(actor, 0, start);
      assert.equal(result.ok, true, result.error);
      const { snapshot, notifications } = result;
      assert.equal(result.gamedatas.gamestate.name, 'playerTurn');
      assert.equal(snapshot.activePlayerId, 3 - actor);
      assert.equal(snapshot.globals.conflict_pawn_position, (actor === 1 ? 1 : -1) * (start + 2));
      assert.equal(snapshot.globals[actor === 1 ? 'military_token3' : 'military_token2'], 0);
      assert.equal(snapshot.globals.optional_place_influence, 0);
      assert.deepEqual(JSON.parse(snapshot.globalVarchars[36]), []);
      assert.equal(notifications.filter(n => n.type === 'placeInfluence').length, 0);
      assert.equal(notifications.filter(n => n.type === 'militaryMovement').length, start === 2 ? 1 : 0);
      assert.equal(notifications.filter(n => n.message.includes('no more Influence cubes')).length, 1);
      for (const viewerId of [1, 2]) {
        const view = await callRuntime({ type: 'view', snapshot, viewerId });
        assert.equal(view.ok, true, view.error);
        assert.equal(view.gamedatas.gamestate.name, 'playerTurn');
        assert.equal(view.gamedatas.senateSituation.chambers[1][actor], 12);
      }
      const rejected = await takeAction(result, 'actionPlaceInfluence', { chamber: 2 });
      assert.equal(rejected.ok, false);
      assert.deepEqual(rejected.snapshot, snapshot);
      assert.deepEqual(rejected.notifications, []);
    }
  });

  test(`small military token with one cube still requires placement for player ${actor}`, async () => {
    const result = await militaryTokenInterruptionFixture(actor, 1);
    assert.equal(result.ok, true, result.error);
    assert.equal(result.snapshot.activePlayerId, actor);
    assert.equal(result.gamedatas.gamestate.name, 'placeInfluence');
    assert.equal(result.snapshot.globals.optional_place_influence, 0);
    const skipped = await takeAction(result, 'actionSkipMoveInfluence', {});
    assert.equal(skipped.ok, false);
    assert.deepEqual(skipped.snapshot, result.snapshot);
    assert.deepEqual(skipped.notifications, []);
    const resumed = await takeAction(result, 'actionPlaceInfluence', { chamber: 1 });
    assert.equal(resumed.ok, true, resumed.error);
    assert.equal(resumed.snapshot.globals.conflict_pawn_position, actor === 1 ? 4 : -4);
    assert.equal(resumed.snapshot.activePlayerId, 3 - actor);
    assert.equal(resumed.notifications.filter(n => n.type === 'placeInfluence').length, 1);
  });
}

test('Agora military movement pauses at a token and resumes after its effect', async () => {
  const interrupted = await militaryTokenInterruptionFixture();

  assert.equal(interrupted.ok, true, interrupted.error);
  assert.equal(interrupted.gamedatas.gamestate.name, 'placeInfluence');
  assert.equal(interrupted.snapshot.globals.conflict_pawn_position, 3);
  assert.equal(interrupted.snapshot.globals.military_token3, 0);

  const decree9 = interrupted.snapshot.decks.decree.find(card => card.id === 9 && card.location === 'board');
  const chamber = [1, 2, 3, 4, 5, 6].find(candidate => candidate !== Number(String(decree9?.location_arg ?? 0)[0]));
  const resumed = await takeAction(interrupted, 'actionPlaceInfluence', { chamber });

  assert.equal(resumed.ok, true, resumed.error);
  assert.equal(resumed.snapshot.globals.conflict_pawn_position, 4);
  assert.ok(resumed.notifications.some(notification => notification.type === 'militaryMovement'));
});

test('political victory interrupts remaining military movement', async () => {
  const interrupted = await militaryTokenInterruptionFixture();
  const snapshot = structuredClone(interrupted.snapshot);
  const decree9 = snapshot.decks.decree.find(card => card.id === 9 && card.location === 'board');
  const finalChamber = [1, 2, 3, 4, 5, 6].find(candidate => candidate !== Number(String(decree9?.location_arg ?? 0)[0]));
  const controlledChambers = [1, 2, 3, 4, 5, 6].filter(chamber => chamber !== finalChamber);
  const cubes = snapshot.decks.influence_cube.filter(card => Number(card.location) === 1).slice(0, controlledChambers.length);
  cubes.forEach((cube, index) => {
    cube.location = `chamber${controlledChambers[index]}`;
  });

  const result = await callRuntime({
    type: 'action',
    snapshot,
    action: 'actionPlaceInfluence',
    data: { chamber: finalChamber },
    viewerId: snapshot.activePlayerId,
  });

  assert.equal(result.ok, true, result.error);
  assert.equal(result.gamedatas.gamestate.name, 'gameEnd');
  assert.equal(result.snapshot.globals.conflict_pawn_position, 3);
  assert.equal(result.snapshot.globals.end_game_condition, 6);
  assert.equal(result.snapshot.stats.table.political_supremacy, 1);
});

test('placing influence or moving it into control reveals a face-down decree', async () => {
  const boot = await callRuntime({ type: 'bootstrap', seed: 7 });
  const hidden = boot.snapshot.decks.decree.find(card => card.location === 'board' && card.type_arg === 0);
  const chamber = Math.floor(hidden.location_arg / 10);
  const source = chamber - 1;

  const movingSnapshot = structuredClone(boot.snapshot);
  movingSnapshot.stateId = 36;
  movingSnapshot.globalVarchars[36] = JSON.stringify(['nextPlayerTurn']);
  movingSnapshot.decks.influence_cube.find(card => Number(card.location) === 1).location = `chamber${source}`;
  const moved = await callRuntime({
    type: 'action',
    snapshot: movingSnapshot,
    action: 'actionMoveInfluence',
    data: { chamberFrom: source, chamberTo: chamber },
    viewerId: movingSnapshot.activePlayerId,
  });

  assert.equal(moved.ok, true, moved.error);
  assert.equal(moved.snapshot.decks.decree.find(card => card.id === hidden.id).type_arg, 1);
  assert.equal(moved.notifications.filter(n => n.type === 'decreeReveal').length, 1);

  const placingSnapshot = structuredClone(boot.snapshot);
  placingSnapshot.stateId = 35;
  placingSnapshot.globals.optional_place_influence = 1;
  placingSnapshot.globalVarchars[36] = JSON.stringify(['nextPlayerTurn']);
  placingSnapshot.decks.influence_cube
    .filter(card => Number(card.location) === 2)
    .slice(0, 2)
    .forEach(card => {
      card.location = `chamber${chamber}`;
    });
  const placed = await callRuntime({
    type: 'action',
    snapshot: placingSnapshot,
    action: 'actionPlaceInfluence',
    data: { chamber },
    viewerId: placingSnapshot.activePlayerId,
  });

  assert.equal(placed.ok, true, placed.error);
  assert.equal(placed.snapshot.decks.decree.find(card => card.id === hidden.id).type_arg, 1);
});

async function moveMilitaryDecreeFixture(controllers) {
  const { snapshot } = await callRuntime({ type: 'bootstrap', seed: 7 });
  const source = snapshot.decks.decree.find(card => card.location_arg === 41 && card.location === 'board');
  const decree = snapshot.decks.decree.find(card => card.id === 9);
  Object.assign(source, { location: 'box', location_arg: 0 });
  Object.assign(decree, { location: 'board', location_arg: 41, type_arg: 0 });
  for (const player of controllers) {
    snapshot.decks.influence_cube.find(card => Number(card.location) === player).location = 'chamber3';
  }
  snapshot.decks.influence_cube.find(card => Number(card.location) === 1).location = 'chamber2';
  snapshot.stateId = 44;
  snapshot.globalVarchars[36] = JSON.stringify(['moveInfluence', 'playerTurn']);
  return { snapshot };
}

async function checkMovedDecree(result, revealed, conflict) {
  assert.equal(result.ok, true, result.error);
  assert.equal(result.snapshot.globals.conflict_pawn_position, conflict);
  assert.equal(result.snapshot.decks.decree.find(card => card.id === 9).type_arg, Number(revealed));
  const reveals = result.notifications.filter(n => n.type === 'decreeReveal');
  assert.equal(reveals.length, Number(revealed));
  if (revealed) {
    assert.deepEqual(reveals[0].args.senateAction.chambers[3].revealDecrees, [{ position: 32, id: 9 }]);
  }
  for (const viewerId of [1, 2]) {
    const view = await callRuntime({ type: 'view', snapshot: result.snapshot, viewerId });
    assert.equal(view.ok, true, view.error);
    assert.equal(view.gamedatas.decreesSituation.find(card => card.location_arg === 32).id, revealed ? 9 : 17);
  }
}

test('a hidden decree moved into control reveals once and benefits the controlling player', async () => {
  for (const player of [1, 2]) {
    const fixture = await moveMilitaryDecreeFixture([player]);
    const moved = await takeAction(fixture, 'actionMoveDecree', { chamberFrom: 4, chamberTo: 3 });
    await checkMovedDecree(moved, true, player === 1 ? 1 : -1);
  }
});

test('a moved decree stays hidden until an influence move or removal breaks the tie', async () => {
  for (const players of [[], [1, 2]]) {
    const fixture = await moveMilitaryDecreeFixture(players);
    const moved = await takeAction(fixture, 'actionMoveDecree', { chamberFrom: 4, chamberTo: 3 });
    await checkMovedDecree(moved, false, 0);
    const gained = await takeAction(moved, 'actionMoveInfluence', { chamberFrom: 2, chamberTo: 3 });
    await checkMovedDecree(gained, true, 1);
    if (players.length) {
      const left = await takeAction(moved, 'actionMoveInfluence', { chamberFrom: 3, chamberTo: 4 });
      await checkMovedDecree(left, true, -1);
      const removal = structuredClone(moved);
      removal.snapshot.stateId = 37;
      const removed = await takeAction(removal, 'actionRemoveInfluence', { chamber: 3 });
      await checkMovedDecree(removed, true, 1);
    }
  }
});

test('invalid Senate moves leave hidden decrees, influence and notifications untouched', async () => {
  const fixture = await moveMilitaryDecreeFixture([1]);
  fixture.snapshot.decks.influence_cube.find(card => Number(card.location) === 1).location = 'chamber6';
  const moved = await takeAction(fixture, 'actionMoveDecree', { chamberFrom: 4, chamberTo: 3 });
  assert.equal(moved.ok, true, moved.error);
  for (const [base, stateId, action, data] of [
    [fixture, 44, 'actionMoveDecree', { chamberFrom: 4, chamberTo: 4 }],
    [moved, 44, 'actionMoveDecree', { chamberFrom: 2, chamberTo: 3 }],
    [moved, 44, 'actionMoveDecree', { chamberFrom: 3, chamberTo: 2 }],
    [moved, 44, 'actionMoveDecree', { chamberFrom: 4, chamberTo: 2 }],
    [moved, 44, 'actionMoveDecree', { chamberFrom: 2, chamberTo: 4 }],
    [fixture, 36, 'actionMoveInfluence', { chamberFrom: 2, chamberTo: 4 }],
    [fixture, 36, 'actionMoveInfluence', { chamberFrom: 6, chamberTo: 7 }],
    [fixture, 37, 'actionRemoveInfluence', { chamber: 3 }],
  ]) {
    const snapshot = { ...base.snapshot, stateId };
    const rejected = await takeAction({ snapshot }, action, data);
    assert.equal(rejected.ok, false, action);
    assert.deepEqual(rejected.snapshot, snapshot);
    assert.deepEqual(rejected.notifications, []);
  }
});

test('losing control of a face-down military decree has no effect', async () => {
  const boot = await callRuntime({ type: 'bootstrap', seed: 7 });
  const snapshot = structuredClone(boot.snapshot);
  const chamber = 4;
  const position = chamber * 10 + 1;
  const occupant = snapshot.decks.decree.find(card => card.location === 'board' && card.location_arg === position);
  const decree = snapshot.decks.decree.find(card => card.id === 9);
  occupant.location = 'box';
  occupant.location_arg = 0;
  decree.location = 'board';
  decree.location_arg = position;
  decree.type_arg = 0;
  snapshot.stateId = 36;
  snapshot.globalVarchars[36] = JSON.stringify(['nextPlayerTurn']);
  snapshot.decks.influence_cube.find(card => Number(card.location) === snapshot.activePlayerId).location = `chamber${chamber}`;
  const conflictPosition = snapshot.globals.conflict_pawn_position;

  const result = await callRuntime({
    type: 'action',
    snapshot,
    action: 'actionMoveInfluence',
    data: { chamberFrom: chamber, chamberTo: chamber + 1 },
    viewerId: snapshot.activePlayerId,
  });

  assert.equal(result.ok, true, result.error);
  assert.equal(result.snapshot.globals.conflict_pawn_position, conflictPosition);
  assert.equal(result.snapshot.decks.decree.find(card => card.id === 9).type_arg, 0);
});

test('revealing a military decree into an uncontrolled chamber has no effect', async () => {
  const boot = await callRuntime({ type: 'bootstrap', seed: 7 });
  const snapshot = structuredClone(boot.snapshot);
  const chamber = 1;
  const position = chamber * 10 + 1;
  const opponentId = snapshot.activePlayerId === 1 ? 2 : 1;
  const occupant = snapshot.decks.decree.find(card => card.location === 'board' && card.location_arg === position);
  const decree = snapshot.decks.decree.find(card => card.id === 9);
  if (occupant.id !== decree.id) {
    occupant.location = 'box';
    occupant.location_arg = 0;
  }
  decree.location = 'board';
  decree.location_arg = position;
  decree.type_arg = 0;
  snapshot.stateId = 35;
  snapshot.globals.optional_place_influence = 1;
  snapshot.globalVarchars[36] = JSON.stringify(['playerTurn']);
  snapshot.decks.influence_cube.find(card => Number(card.location) === opponentId).location = `chamber${chamber}`;
  const conflictPosition = snapshot.globals.conflict_pawn_position;

  const result = await callRuntime({
    type: 'action',
    snapshot,
    action: 'actionPlaceInfluence',
    data: { chamber },
    viewerId: snapshot.activePlayerId,
  });

  assert.equal(result.ok, true, result.error);
  assert.equal(result.snapshot.globals.conflict_pawn_position, conflictPosition);
  assert.equal(result.snapshot.decks.decree.find(card => card.id === 9).type_arg, 1);
});

test('placing influence without changing control does not retrigger a face-up military decree', async () => {
  const boot = await callRuntime({ type: 'bootstrap', seed: 7 });
  const snapshot = structuredClone(boot.snapshot);
  const chamber = 4;
  const position = chamber * 10 + 1;
  const occupant = snapshot.decks.decree.find(card => card.location === 'board' && card.location_arg === position);
  const decree = snapshot.decks.decree.find(card => card.id === 9);
  occupant.location = 'box';
  occupant.location_arg = 0;
  decree.location = 'board';
  decree.location_arg = position;
  decree.type_arg = 1;
  snapshot.stateId = 35;
  snapshot.globals.optional_place_influence = 1;
  snapshot.globalVarchars[36] = JSON.stringify(['nextPlayerTurn']);
  snapshot.decks.influence_cube.find(card => Number(card.location) === snapshot.activePlayerId).location = `chamber${chamber}`;
  const conflictPosition = snapshot.globals.conflict_pawn_position;

  const result = await callRuntime({
    type: 'action',
    snapshot,
    action: 'actionPlaceInfluence',
    data: { chamber },
    viewerId: snapshot.activePlayerId,
  });

  assert.equal(result.ok, true, result.error);
  assert.equal(result.snapshot.globals.conflict_pawn_position, conflictPosition);
  assert.equal(result.notifications.some(notification => notification.type === 'decreeReveal'), false);
});

test('politician influence placement is limited to its Senate section', async () => {
  const boot = await callRuntime({ type: 'bootstrap', seed: 7 });
  const snapshot = structuredClone(boot.snapshot);
  snapshot.stateId = 34;
  snapshot.globals.senate_actions_section = 1;
  snapshot.globals.senate_actions_left = 1;
  snapshot.globalVarchars[36] = JSON.stringify([]);

  const result = await callRuntime({
    type: 'action',
    snapshot,
    action: 'actionPlaceInfluence',
    data: { chamber: 3 },
    viewerId: snapshot.activePlayerId,
  });

  assert.equal(result.ok, false);
  assert.deepEqual(result.snapshot, snapshot);
  assert.deepEqual(result.notifications, []);
});

test('only the active viewer may submit an active-player action', async () => {
  const boot = await callRuntime({ type: 'bootstrap', seed: 7 });
  const wonderId = boot.gamedatas.gamestate.args.wonderSelection[0].id;
  const result = await callRuntime({
    type: 'action',
    snapshot: boot.snapshot,
    action: 'actionSelectWonder',
    data: { wonderId },
    viewerId: 2,
  });

  assert.equal(result.ok, false);
  assert.deepEqual(result.snapshot, boot.snapshot);
  assert.deepEqual(result.notifications, []);
});

test('the production wonder draft advances into the first player turn', async () => {
  const result = await completeWonderDraft();
  const draftpool = result.gamedatas.gamestate.args.draftpool;

  assert.equal(result.gamedatas.gamestate.name, 'playerTurn');
  assert.equal(result.snapshot.globals.current_age, 1);
  assert.equal(draftpool.cards.length, 25);
  assert.ok(draftpool.cards.some(card => card.available && Number.isInteger(card.building)));
});

test('discarding an available building pays coins and advances the turn', async () => {
  const turn = await completeWonderDraft();
  const playerId = turn.snapshot.activePlayerId;
  const card = turn.gamedatas.gamestate.args.draftpool.cards.find(candidate => candidate.available);
  const coins = turn.snapshot.players[playerId].player_coins;
  const result = await callRuntime({
    type: 'action',
    snapshot: turn.snapshot,
    action: 'actionDiscardBuilding',
    data: { buildingId: card.building },
    viewerId: playerId,
  });

  assert.equal(result.ok, true, result.error);
  assert.ok(result.notifications.some(notification => notification.type === 'discardBuilding'));
  assert.equal(result.snapshot.decks.building.find(building => building.id === card.building).location, 'discard');
  assert.ok(result.snapshot.players[playerId].player_coins > coins);
  assert.notEqual(result.snapshot.activePlayerId, playerId);
});

test('Glassworks accepts the string building ID sent by the browser', async () => {
  const turn = withAvailableBuilding(await completeWonderDraft(), 7);
  const request = {
    snapshot: turn.snapshot,
    action: 'actionConstructBuilding',
    data: { buildingId: '7' },
    viewerId: turn.snapshot.activePlayerId,
  };
  const payment = await callRuntime({ type: 'payment_options', ...request });

  assert.equal(payment.ok, true, payment.error);
  assert.deepEqual(payment.options, []);
  const result = await callRuntime({ type: 'action', ...request });
  assert.equal(result.ok, true, result.error);
});

test('every face-up draft card shows both costs, also while covered; face-down cards show nothing', async () => {
  const turn = await completeWonderDraft();
  const { cards } = turn.gamedatas.gamestate.args.draftpool;
  const faceUp = cards.filter(card => card.building !== undefined);
  assert.ok(faceUp.some(card => !card.available));
  assert.ok(faceUp.length < cards.length);
  for (const card of faceUp) {
    for (const playerId of [1, 2]) {
      const steps = card.payment[playerId].steps;
      assert.equal(card.cost[playerId], steps.reduce((total, step) => total + step.cost, 0));
      assert.equal(typeof card.hasLinkedBuilding[playerId], 'boolean');
    }
  }
  for (const card of cards.filter(candidate => candidate.building === undefined)) {
    assert.deepEqual(Object.keys(card).sort(), ['column', 'location', 'row', 'spriteXY']);
  }
});

test('constructing the cheapest available building pays its exact cost', async () => {
  const turn = await completeWonderDraft();
  const playerId = turn.snapshot.activePlayerId;
  const card = turn.gamedatas.gamestate.args.draftpool.cards
    .filter(candidate => candidate.available)
    .sort((left, right) => left.cost[playerId] - right.cost[playerId])[0];
  const coins = turn.snapshot.players[playerId].player_coins;
  const result = await takeAction(turn, 'actionConstructBuilding', { buildingId: card.building });

  assert.equal(result.ok, true, result.error);
  assert.equal(result.snapshot.players[playerId].player_coins, coins - card.cost[playerId]);
  assert.equal(result.snapshot.decks.building.find(building => building.id === card.building).location, playerId);
  assert.ok(result.notifications.some(notification => notification.type === 'constructBuilding'));
  assert.notEqual(result.snapshot.activePlayerId, playerId);
});

test('payment seam preserves Economy-visible Decree choices', async () => {
  const turn = withAvailableBuilding(await completeWonderDraft(), 39);
  const snapshot = structuredClone(turn.snapshot);
  const playerId = snapshot.activePlayerId;
  const opponentId = playerId === 1 ? 2 : 1;
  snapshot.players[playerId].player_coins = 10;
  snapshot.players[opponentId].player_coins = 10;
  const clay = snapshot.decks.building.find(card => card.id === 3);
  clay.location = opponentId;
  clay.location_arg = 1;
  const economy = snapshot.decks.progress_token.find(card => card.id === 3);
  economy.location = opponentId;
  economy.location_arg = 1;
  const decree = snapshot.decks.decree.find(card => card.id === 5);
  decree.location = 'board';
  decree.location_arg = 11;
  decree.type_arg = 1;
  const cube = snapshot.decks.influence_cube.find(card => card.type === playerId);
  cube.location = 'chamber1';
  cube.location_arg = 1;

  const request = {
    snapshot,
    action: 'actionConstructBuilding',
    data: { buildingId: 39 },
    viewerId: playerId,
  };
  const options = await callRuntime({ type: 'payment_options', ...request });
  assert.equal(options.ok, true, options.error);
  assert.deepEqual(options.options, [
    { symbol: 'coin', totalCost: 3, tradeCost: 3 },
    { symbol: 'clay', totalCost: 3, tradeCost: 0 },
  ]);
  assert.deepEqual(options.snapshot, snapshot);

  const unaffordableSnapshot = structuredClone(snapshot);
  unaffordableSnapshot.players[playerId].player_coins = 2;
  const unaffordableRequest = { ...request, snapshot: unaffordableSnapshot };
  const unaffordableOptions = await callRuntime({
    type: 'payment_options',
    ...unaffordableRequest,
  });
  assert.equal(unaffordableOptions.ok, true, unaffordableOptions.error);
  assert.deepEqual(unaffordableOptions.options, []);
  const unaffordableAction = await callRuntime({ type: 'action', ...unaffordableRequest });
  assert.equal(unaffordableAction.ok, false);
  assert.deepEqual(unaffordableAction.snapshot, unaffordableSnapshot);
  assert.deepEqual(unaffordableAction.notifications, []);

  const missingPayment = await callRuntime({ type: 'action', ...request });
  assert.equal(missingPayment.ok, false);
  assert.deepEqual(missingPayment.snapshot, snapshot);
  assert.deepEqual(missingPayment.notifications, []);

  const paidTrade = await callRuntime({
    type: 'action',
    paymentSymbol: 'coin',
    ...request,
  });
  assert.equal(paidTrade.ok, true, paidTrade.error);
  assert.equal(paidTrade.snapshot.players[playerId].player_coins, 7);
  assert.equal(paidTrade.snapshot.players[opponentId].player_coins, 13);

  const avoidedTrade = await callRuntime({
    type: 'action',
    paymentSymbol: 'clay',
    ...request,
  });
  assert.equal(avoidedTrade.ok, true, avoidedTrade.error);
  assert.deepEqual(avoidedTrade.canonicalActions, [
    'construct_building(buildingId=39)',
    'choose_payment_symbol(clay)',
  ]);
  assert.equal(avoidedTrade.snapshot.players[playerId].player_coins, 7);
  assert.equal(
    avoidedTrade.snapshot.players[opponentId].player_coins,
    10,
    JSON.stringify(avoidedTrade.notifications),
  );

  const aiRequest = {
    type: 'canonical_action',
    snapshot,
    viewerId: playerId,
    actionId: 56,
    canonicalAction: 'construct_building(buildingId=39)',
    paymentActionId: 4507,
    paymentCanonicalAction: 'choose_payment_symbol(clay)',
  };
  const aiPayment = await callRuntime(aiRequest);
  assert.equal(aiPayment.ok, true, aiPayment.error);
  assert.deepEqual(aiPayment.canonicalActions, [
    aiRequest.canonicalAction,
    aiRequest.paymentCanonicalAction,
  ]);

  for (const invalid of [
    { paymentActionId: 4506, paymentCanonicalAction: 'choose_payment_symbol(clay)' },
    { paymentActionId: 4507, paymentCanonicalAction: 'choose_payment_symbol(papyrus)' },
    { paymentActionId: 4507, paymentCanonicalAction: null },
  ]) {
    const rejected = await callRuntime({ ...aiRequest, ...invalid });
    assert.equal(rejected.ok, false);
    assert.deepEqual(rejected.snapshot, snapshot);
    assert.deepEqual(rejected.notifications, []);
  }
});

test('Decrees 6 through 8 expose no payment symbols when PHP collapses equivalent plans', async () => {
  const turn = await completeWonderDraft();
  for (const fixture of [
    { decreeId: 6, buildingId: 29 },
    { decreeId: 7, buildingId: 34 },
  ]) {
    const available = withAvailableBuilding(turn, fixture.buildingId);
    const snapshot = structuredClone(available.snapshot);
    const playerId = snapshot.activePlayerId;
    const opponentId = playerId === 1 ? 2 : 1;
    snapshot.players[playerId].player_coins = 100;
    const economy = snapshot.decks.progress_token.find(card => card.id === 3);
    economy.location = opponentId;
    economy.location_arg = 1;
    const decree = snapshot.decks.decree.find(card => card.id === fixture.decreeId);
    decree.location = 'board';
    decree.location_arg = 11;
    decree.type_arg = 1;
    const cube = snapshot.decks.influence_cube.find(card => card.type === playerId);
    cube.location = 'chamber1';
    cube.location_arg = 1;
    const options = await callRuntime({
      type: 'payment_options',
      snapshot,
      action: 'actionConstructBuilding',
      data: { buildingId: fixture.buildingId },
      viewerId: playerId,
    });
    assert.equal(options.ok, true, options.error);
    assert.deepEqual(options.options, []);
  }

  const snapshot = structuredClone(turn.snapshot);
  const playerId = snapshot.activePlayerId;
  const opponentId = playerId === 1 ? 2 : 1;
  const economy = snapshot.decks.progress_token.find(card => card.id === 3);
  economy.location = opponentId;
  economy.location_arg = 1;
  const decree = snapshot.decks.decree.find(card => card.id === 8);
  decree.location = 'board';
  decree.location_arg = 11;
  decree.type_arg = 1;
  const cube = snapshot.decks.influence_cube.find(card => card.type === playerId);
  cube.location = 'chamber1';
  cube.location_arg = 1;
  const wonderId = turn.gamedatas.gamestate.args.wondersSituation[playerId][0].wonder;
  const options = await callRuntime({
    type: 'payment_options',
    snapshot,
    action: 'actionConstructWonder',
    data: { buildingId: availableBuilding(turn).building, wonderId },
    viewerId: playerId,
  });
  assert.equal(options.ok, true, options.error);
  assert.deepEqual(options.options, []);
});

test('constructing an unaffordable wonder returns the unchanged snapshot', async () => {
  const turn = await completeWonderDraft();
  const playerId = turn.snapshot.activePlayerId;
  const building = availableBuilding(turn);
  const wonder = turn.gamedatas.gamestate.args.wondersSituation[playerId]
    .find(candidate => candidate.cost > turn.snapshot.players[playerId].player_coins);
  assert.ok(wonder);
  const result = await takeAction(turn, 'actionConstructWonder', {
    buildingId: building.building,
    wonderId: wonder.wonder,
  });

  assert.equal(result.ok, false);
  assert.deepEqual(result.snapshot, turn.snapshot);
  assert.deepEqual(result.notifications, []);
});

test('constructing an extra-turn wonder keeps the active player', async () => {
  let turn = await completeWonderDraft(11);
  turn = await takeAction(turn, 'actionDiscardBuilding', { buildingId: availableBuilding(turn).building });
  assert.equal(turn.ok, true, turn.error);
  turn = await takeAction(turn, 'actionDiscardBuilding', { buildingId: availableBuilding(turn).building });
  assert.equal(turn.ok, true, turn.error);
  if (turn.gamedatas.gamestate.name === 'chooseAndPlaceDivinity') {
    const divinity = turn.snapshot.decks.divinity.find(card => card.location === 'selection');
    turn = await takeAction(turn, 'actionChooseAndPlaceDivinity', { divinityId: divinity.id, space: 1 });
    assert.equal(turn.ok, true, turn.error);
  }

  const playerId = turn.snapshot.activePlayerId;
  const wonder = turn.gamedatas.gamestate.args.wondersSituation[playerId]
    .find(candidate => turn.gamedatas.wonders[candidate.wonder].extraTurn && candidate.cost <= turn.snapshot.players[playerId].player_coins);
  assert.ok(wonder);
  const building = availableBuilding(turn);
  const result = await takeAction(turn, 'actionConstructWonder', {
    buildingId: building.building,
    wonderId: wonder.wonder,
  });

  assert.equal(result.ok, true, result.error);
  assert.equal(result.snapshot.decks.building.find(card => card.id === building.building).location, `wonder${wonder.wonder}`);
  assert.ok(result.notifications.some(notification => notification.type === 'constructWonder'));
  assert.equal(result.snapshot.activePlayerId, playerId);
});

test('constructing the Great Library exposes its private progress-token choice', async () => {
  const turn = await completeWonderDraft(11);
  const playerId = [1, 2].find(id => turn.gamedatas.gamestate.args.wondersSituation[id]
    .some(candidate => candidate.wonder === 6));
  const snapshot = structuredClone(turn.snapshot);
  snapshot.activePlayerId = playerId;
  snapshot.currentPlayerId = playerId;
  snapshot.players[playerId].player_coins = 100;
  const fixture = { ...turn, snapshot };
  const wonder = fixture.gamedatas.gamestate.args.wondersSituation[playerId]
    .find(candidate => candidate.wonder === 6);
  assert.ok(wonder);

  const result = await takeAction(fixture, 'actionConstructWonder', {
    buildingId: availableBuilding(fixture).building,
    wonderId: wonder.wonder,
  });

  assert.equal(result.ok, true, result.error);
  assert.equal(result.gamedatas.gamestate.name, 'chooseProgressTokenFromBox');
  assert.ok(Object.keys(result.gamedatas.gamestate.args._private.progressTokensFromBox).length > 0);
  assert.equal(result.gamedatas.gamestate.args._private[playerId], undefined);

  const selected = new Set(Object.keys(
    result.gamedatas.gamestate.args._private.progressTokensFromBox,
  ).map(Number));
  const invalid = result.snapshot.decks.progress_token
    .find(token => !selected.has(token.id));
  const rejected = await takeAction(result, 'actionChooseProgressTokenFromBox', {
    progressTokenId: invalid.id,
  });
  assert.equal(rejected.ok, false);
  assert.deepEqual(rejected.snapshot, result.snapshot);
  assert.deepEqual(rejected.notifications, []);
});

test('Obscurantism rejects progress tokens outside its three legal sources', async () => {
  const boot = await callRuntime({ type: 'bootstrap', seed: 10015 });

  for (const location of [boot.snapshot.activePlayerId, 'box', 'enki']) {
    const snapshot = structuredClone(boot.snapshot);
    const progressToken = snapshot.decks.progress_token[0];
    snapshot.stateId = 43;
    progressToken.location = location;
    progressToken.location_arg = 0;

    const result = await callRuntime({
      type: 'action',
      snapshot,
      viewerId: snapshot.activePlayerId,
      action: 'actionLockProgressToken',
      data: { progressTokenId: progressToken.id },
    });

    assert.equal(result.ok, false);
    assert.deepEqual(result.snapshot, snapshot);
    assert.deepEqual(result.notifications, []);
  }
});

test('Property Fraud rejects Senator cards from the last row', async () => {
  const boot = await callRuntime({ type: 'bootstrap', seed: 10021 });
  const snapshot = structuredClone(boot.snapshot);
  const senator = snapshot.decks.building.find(card => card.id === 75);
  const replaced = snapshot.decks.building.find(card => card.location === 'age1' && card.location_arg === 0);
  replaced.location = 'box';
  senator.location = 'age1';
  senator.location_arg = 0;
  snapshot.stateId = 40;
  snapshot.globals.current_age = 1;
  snapshot.globalVarchars[36] = JSON.stringify(['nextPlayerTurn']);

  const result = await callRuntime({
    type: 'action',
    snapshot,
    viewerId: snapshot.activePlayerId,
    action: 'actionConstructBuilding',
    data: { buildingId: senator.id },
  });

  assert.equal(result.ok, false);
  assert.deepEqual(result.snapshot, snapshot);
  assert.deepEqual(result.notifications, []);
});

test('Property Fraud free construction never requests or records a Decree payment', async () => {
  const boot = await callRuntime({ type: 'bootstrap', seed: 10021 });
  const snapshot = structuredClone(boot.snapshot);
  const playerId = snapshot.activePlayerId;
  const opponentId = playerId === 1 ? 2 : 1;
  const building = snapshot.decks.building.find(card => card.id === 39);
  const replaced = snapshot.decks.building.find(card => card.location === 'age1' && card.location_arg === 0);
  replaced.location = 'box';
  building.location = 'age1';
  building.location_arg = 0;
  snapshot.stateId = 40;
  snapshot.globals.current_age = 1;
  snapshot.globalVarchars[36] = JSON.stringify(['nextPlayerTurn']);
  snapshot.players[playerId].player_coins = 10;
  snapshot.players[opponentId].player_coins = 10;
  const clay = snapshot.decks.building.find(card => card.id === 3);
  clay.location = opponentId;
  clay.location_arg = 1;
  const economy = snapshot.decks.progress_token.find(card => card.id === 3);
  economy.location = opponentId;
  economy.location_arg = 1;
  const decree = snapshot.decks.decree.find(card => card.id === 5);
  decree.location = 'board';
  decree.location_arg = 11;
  decree.type_arg = 1;
  const cube = snapshot.decks.influence_cube.find(card => card.type === playerId);
  cube.location = 'chamber1';
  cube.location_arg = 1;
  const request = {
    snapshot,
    action: 'actionConstructBuilding',
    data: { buildingId: building.id },
    viewerId: playerId,
  };

  const options = await callRuntime({ type: 'payment_options', ...request });
  assert.equal(options.ok, true, options.error);
  assert.deepEqual(options.options, []);
  assert.deepEqual(options.snapshot, snapshot);

  const result = await callRuntime({ type: 'action', ...request });
  assert.equal(result.ok, true, result.error);
  assert.deepEqual(result.canonicalActions, ['construct_building(buildingId=39)']);
  assert.equal(result.snapshot.players[playerId].player_coins, 10);
  assert.equal(result.snapshot.players[opponentId].player_coins, 10);
});

test('Coercion rejects matching-color cards outside the two players cities', async () => {
  const boot = await callRuntime({ type: 'bootstrap', seed: 10019 });
  const snapshot = structuredClone(boot.snapshot);
  const opponentId = snapshot.activePlayerId === 1 ? 2 : 1;
  const ownBuilding = snapshot.decks.building.find(card => card.id === 14);
  const opponentBuilding = snapshot.decks.building.find(card => card.id === 16);
  const invalidBuilding = snapshot.decks.building.find(card => card.id === 13);
  ownBuilding.location = snapshot.activePlayerId;
  opponentBuilding.location = opponentId;
  invalidBuilding.location = 'box';
  snapshot.stateId = 46;

  const result = await callRuntime({
    type: 'action',
    snapshot,
    viewerId: snapshot.activePlayerId,
    action: 'actionSwapBuilding',
    data: {
      opponentBuildingId: invalidBuilding.id,
      meBuildingId: ownBuilding.id,
    },
  });

  assert.equal(result.ok, false);
  assert.deepEqual(result.snapshot, snapshot);
  assert.deepEqual(result.notifications, []);
});

function discardAgeCard(snapshot, location) {
  // The runtime client accepts a successful exit even when PHP emits warnings.
  const { status, stdout, stderr } = spawnSync('php', ['-d', 'display_errors=stderr', 'local/php/BgaRuntime.php'], {
    encoding: 'utf8',
    input: JSON.stringify({
      type: 'action', snapshot, viewerId: snapshot.activePlayerId, rulesOnly: true,
      action: 'actionDiscardAgeCard', data: { location },
    }),
  });
  assert.equal(status, 0, stderr);
  assert.equal(stderr, '');
  return JSON.parse(stdout);
}

test('Zeus discards a card without warnings and collects only the current Age token', async () => {
  const { snapshot } = await callRuntime({ type: 'bootstrap', seed: 3, rulesOnly: true });
  snapshot.stateId = 55; // discardAgeCard
  snapshot.globalVarchars[36] = JSON.stringify(['playerTurn']);
  for (const [age, location, tokenTypes, next] of [
    [1, 4, ['mythology'], 'chooseAndPlaceDivinity'],
    [2, 7, ['offering'], 'playerTurn'],
    [3, 0, [], 'playerTurn'],
  ]) {
    snapshot.globals.current_age = age;
    const target = snapshot.decks.building.find(card =>
      card.location === `age${age}` && card.location_arg === location);
    assert.ok(target);
    const result = discardAgeCard(snapshot, location);
    assert.equal(result.ok, true, result.error);
    assert.equal(result.snapshot.decks.building.find(card => card.id === target.id).location, 'discard');
    const taken = result.notifications.filter(n => n.type === 'takeToken');
    assert.deepEqual(taken.map(n => n.args.type), tokenTypes);
    assert.equal(result.gamedatas.gamestate.name, next);
    if (age === 3) {
      assert.deepEqual(result.snapshot.decks.mythology_token, snapshot.decks.mythology_token);
      assert.deepEqual(result.snapshot.decks.offering_token, snapshot.decks.offering_token);
    }
  }
});

test('Zeus rejects an empty card position without a warning or a partial discard', async () => {
  const { snapshot } = await callRuntime({ type: 'bootstrap', seed: 3, rulesOnly: true });
  snapshot.stateId = 55;
  snapshot.globals.current_age = 3;
  const card = snapshot.decks.building.find(item => item.location === 'age3' && item.location_arg === 0);
  card.location = 'discard';
  const result = discardAgeCard(snapshot, 0);
  assert.equal(result.ok, false);
  assert.match(result.error, /building you selected is not available/);
  assert.deepEqual(result.snapshot, snapshot);
  assert.deepEqual(result.notifications, []);
});

test('placing a Divinity continues the Turn of Events reveal chain', async () => {
  const boot = await callRuntime({ type: 'bootstrap', seed: 10033 });
  const snapshot = structuredClone(boot.snapshot);
  const divinity = snapshot.decks.divinity[0];
  const companion = snapshot.decks.divinity.find(card => card.id !== divinity.id && card.type === divinity.type);
  const removedLocations = new Set([18, 19]);
  for (const building of snapshot.decks.building) {
    if (building.location === 'age1' && removedLocations.has(building.location_arg)) {
      building.location = 'discard';
    }
  }
  divinity.location = 'selection';
  divinity.location_arg = 0;
  companion.location = 'selection';
  companion.location_arg = 1;
  snapshot.stateId = 50;
  snapshot.globals.current_age = 1;
  snapshot.globalVarchars[23] = JSON.stringify(snapshot.decks.building
    .filter(card => card.location === 'age1' && card.location_arg >= 18)
    .map(card => card.id));
  snapshot.globalVarchars[36] = JSON.stringify(['playerTurn']);

  const result = await callRuntime({
    type: 'action',
    snapshot,
    viewerId: snapshot.activePlayerId,
    action: 'actionChooseAndPlaceDivinity',
    data: { divinityId: divinity.id, space: 1 },
  });

  assert.equal(result.ok, true, result.error);
  assert.equal(result.gamedatas.gamestate.name, 'chooseAndPlaceDivinity');
  assert.equal(result.snapshot.decks.divinity.filter(card => card.location === 'selection').length, 2);
});

test('a lone remaining Divinity can be placed after its Mythology deck is depleted', async () => {
  const boot = await callRuntime({ type: 'bootstrap', seed: 10066 });
  const snapshot = structuredClone(boot.snapshot);
  const divinity = snapshot.decks.divinity[0];
  divinity.location = 'selection';
  divinity.location_arg = 0;
  snapshot.stateId = 50;
  snapshot.globals.current_age = 1;
  snapshot.globalVarchars[23] = JSON.stringify(snapshot.decks.building
    .filter(card => card.location === 'age1' && card.location_arg >= 18)
    .map(card => card.id));
  snapshot.globalVarchars[36] = JSON.stringify(['playerTurn']);

  const result = await callRuntime({
    type: 'action',
    snapshot,
    viewerId: snapshot.activePlayerId,
    action: 'actionChooseAndPlaceDivinity',
    data: { divinityId: divinity.id, space: 1 },
  });

  assert.equal(result.ok, true, result.error);
  assert.equal(result.snapshot.decks.divinity.find(card => card.id === divinity.id).location, 'space1');
});

test('science-pair progress choice rejects tokens outside the board', async () => {
  const boot = await callRuntime({ type: 'bootstrap', seed: 10000 });
  const snapshot = structuredClone(boot.snapshot);
  const invalid = snapshot.decks.progress_token.find(token => token.location === 'box');
  snapshot.stateId = 45;

  const result = await callRuntime({
    type: 'action',
    snapshot,
    viewerId: snapshot.activePlayerId,
    action: 'actionChooseProgressToken',
    data: { progressTokenId: invalid.id },
  });

  assert.equal(result.ok, false);
  assert.deepEqual(result.snapshot, snapshot);
  assert.deepEqual(result.notifications, []);
});

test('Circus Maximus rejects opponent buildings that are not grey', async () => {
  const turn = await completeWonderDraft(13);
  const playerId = 1;
  const opponentId = 2;
  const sacrifice = availableBuilding(turn).building;
  const brown = Object.values(turn.gamedatas.buildings)
    .find(building => building.type === 'Brown' && building.id !== sacrifice);
  const grey = Object.values(turn.gamedatas.buildings)
    .find(building => building.type === 'Grey' && building.id !== sacrifice);
  assert.ok(turn.gamedatas.gamestate.args.wondersSituation[playerId]
    .some(wonder => wonder.wonder === 12));
  assert.ok(brown && grey);

  const snapshot = structuredClone(turn.snapshot);
  snapshot.activePlayerId = playerId;
  snapshot.currentPlayerId = playerId;
  snapshot.players[playerId].player_coins = 100;
  for (const [position, building] of [brown, grey].entries()) {
    const card = snapshot.decks.building.find(candidate => candidate.id === building.id);
    card.location = opponentId;
    card.location_arg = position + 1;
  }
  const fixture = { ...turn, snapshot };
  const choice = await takeAction(fixture, 'actionConstructWonder', {
    buildingId: sacrifice,
    wonderId: 12,
  });
  assert.equal(choice.ok, true, choice.error);
  assert.equal(choice.gamedatas.gamestate.name, 'chooseOpponentBuilding');

  const result = await takeAction(choice, 'actionChooseOpponentBuilding', {
    buildingId: brown.id,
  });
  assert.equal(result.ok, false);
  assert.deepEqual(result.snapshot, choice.snapshot);
  assert.deepEqual(result.notifications, []);
});

test('Divine Theater exposes and validates its deck selection', async () => {
  const turn = await completeWonderDraft(14);
  const playerId = 2;
  assert.ok(turn.gamedatas.gamestate.args.wondersSituation[playerId]
    .some(wonder => wonder.wonder === 16));
  const snapshot = structuredClone(turn.snapshot);
  snapshot.activePlayerId = playerId;
  snapshot.currentPlayerId = playerId;
  snapshot.players[playerId].player_coins = 100;
  const fixture = { ...turn, snapshot };
  const deckChoice = await takeAction(fixture, 'actionConstructWonder', {
    buildingId: availableBuilding(fixture).building,
    wonderId: 16,
  });
  assert.equal(deckChoice.ok, true, deckChoice.error);
  assert.equal(deckChoice.gamedatas.gamestate.name, 'chooseDivinityDeck');

  const invalidDeck = await takeAction(deckChoice, 'actionChooseDivinityDeck', { type: 6 });
  assert.equal(invalidDeck.ok, false);
  assert.deepEqual(invalidDeck.snapshot, deckChoice.snapshot);
  assert.deepEqual(invalidDeck.notifications, []);

  const type = Object.entries(deckChoice.gamedatas.gamestate.args.deckCounts)
    .find(([, count]) => count > 0)[0];
  const selection = await takeAction(deckChoice, 'actionChooseDivinityDeck', { type });
  assert.equal(selection.ok, true, selection.error);
  assert.equal(selection.gamedatas.gamestate.name, 'chooseDivinityFromDeck');
  assert.ok(Object.keys(selection.gamedatas.gamestate.args.divinities).length > 0);
  const opponentView = await callRuntime({
    type: 'view',
    snapshot: selection.snapshot,
    viewerId: 1,
  });
  assert.deepEqual(
    opponentView.gamedatas.gamestate.args.divinities,
    selection.gamedatas.gamestate.args.divinities,
  );

  const selectedIds = Object.keys(selection.gamedatas.gamestate.args.divinities).map(Number);
  const outside = selection.snapshot.decks.divinity
    .find(divinity => !selectedIds.includes(divinity.id));
  for (const data of [
    { divinityId: outside.id, divinityIdToTop: selectedIds[0] },
    { divinityId: selectedIds[0], divinityIdToTop: outside.id },
  ]) {
    const rejected = await takeAction(selection, 'actionChooseDivinityFromDeck', data);
    assert.equal(rejected.ok, false);
    assert.deepEqual(rejected.snapshot, selection.snapshot);
    assert.deepEqual(rejected.notifications, []);
  }

  const enkiCard = deckChoice.snapshot.decks.divinity.find(divinity => divinity.id === 1);
  const enkiType = Number(enkiCard.location.replace('mythology', ''));
  const enkiSelection = await takeAction(
    deckChoice,
    'actionChooseDivinityDeck',
    { type: enkiType },
  );
  const enkiIds = Object.keys(enkiSelection.gamedatas.gamestate.args.divinities).map(Number);
  const enkiChoice = await takeAction(enkiSelection, 'actionChooseDivinityFromDeck', {
    divinityId: 1,
    divinityIdToTop: enkiIds.find(id => id !== 1),
  });
  assert.equal(enkiChoice.ok, true, enkiChoice.error);
  assert.equal(enkiChoice.gamedatas.gamestate.name, 'chooseEnkiProgressToken');
  const enkiTokens = new Set(
    enkiChoice.gamedatas.gamestate.args.enkiProgressTokenIds,
  );
  const enkiOpponentView = await callRuntime({
    type: 'view',
    snapshot: enkiChoice.snapshot,
    viewerId: 1,
  });
  assert.deepEqual(
    enkiOpponentView.gamedatas.gamestate.args.enkiProgressTokenIds,
    enkiChoice.gamedatas.gamestate.args.enkiProgressTokenIds,
  );
  const invalidToken = enkiChoice.snapshot.decks.progress_token
    .find(token => !enkiTokens.has(token.id));
  const rejectedToken = await takeAction(enkiChoice, 'actionChooseEnkiProgressToken', {
    progressTokenId: invalidToken.id,
  });
  assert.equal(rejectedToken.ok, false);
  assert.deepEqual(rejectedToken.snapshot, enkiChoice.snapshot);
  assert.deepEqual(rejectedToken.notifications, []);

  const anubisCard = deckChoice.snapshot.decks.divinity.find(divinity => divinity.id === 10);
  const anubisType = Number(anubisCard.location.replace('mythology', ''));
  const anubisSelection = await takeAction(
    deckChoice,
    'actionChooseDivinityDeck',
    { type: anubisType },
  );
  const anubisIds = Object.keys(anubisSelection.gamedatas.gamestate.args.divinities).map(Number);
  const anubisChoice = await takeAction(anubisSelection, 'actionChooseDivinityFromDeck', {
    divinityId: 10,
    divinityIdToTop: anubisIds.find(id => id !== 10),
  });
  assert.equal(anubisChoice.ok, true, anubisChoice.error);
  assert.equal(anubisChoice.gamedatas.gamestate.name, 'deconstructWonder');
  const unconstructed = anubisChoice.gamedatas.wondersSituation[playerId]
    .find(wonder => !wonder.constructed);
  const rejectedWonder = await takeAction(anubisChoice, 'actionDeconstructWonder', {
    wonderId: unconstructed.wonder,
  });
  assert.equal(rejectedWonder.ok, false);
  assert.match(rejectedWonder.error, /Wonder you selected is not available/);
  assert.deepEqual(rejectedWonder.snapshot, anubisChoice.snapshot);
  assert.deepEqual(rejectedWonder.notifications, []);
});

test('a null divinityIdToTop from the BGA client counts as not sent', async () => {
  // sevenwondersduel.js sends divinityIdToTop: null when no Divinity goes back
  // on top (two cards or fewer); a local match got stuck on it as its last move.
  const turn = await completeWonderDraft(14);
  const playerId = 2;
  const snapshot = structuredClone(turn.snapshot);
  snapshot.activePlayerId = playerId;
  snapshot.currentPlayerId = playerId;
  snapshot.players[playerId].player_coins = 100;
  // Leave one card in the Greek deck, as in the stuck match.
  const type = 3;
  const greek = snapshot.decks.divinity.filter(card => card.location === `mythology${type}`);
  assert.ok(greek.length > 1);
  for (const card of greek.slice(1)) card.location = 'box';
  const fixture = { ...turn, snapshot };
  const deckChoice = await takeAction(fixture, 'actionConstructWonder', {
    buildingId: availableBuilding(fixture).building,
    wonderId: 16,
  });
  assert.equal(deckChoice.ok, true, deckChoice.error);
  assert.equal(deckChoice.gamedatas.gamestate.args.deckCounts[type], 1);
  const selection = await takeAction(deckChoice, 'actionChooseDivinityDeck', { type });
  assert.equal(selection.ok, true, selection.error);
  const ids = Object.keys(selection.gamedatas.gamestate.args.divinities).map(Number);
  assert.deepEqual(ids, [greek[0].id]);

  const chosen = await takeAction(selection, 'actionChooseDivinityFromDeck', {
    divinityId: String(ids[0]),
    divinityIdToTop: null,
  });
  assert.equal(chosen.ok, true, chosen.error);
  assert.deepEqual(chosen.canonicalActions, [
    `choose_divinity_from_deck(divinityId=${ids[0]},divinityIdToTop=_)`,
  ]);

  const missing = await takeAction(selection, 'actionChooseDivinityFromDeck', {
    divinityId: null,
  });
  assert.equal(missing.ok, false);
  assert.match(missing.error, /Missing argument: divinityId/);
  assert.deepEqual(missing.snapshot, selection.snapshot);
  assert.deepEqual(missing.notifications, []);
});

test('constructing a sixth scientific symbol wins immediately', async () => {
  const turn = await completeWonderDraft();
  const symbols = new Set();
  const buildings = Object.values(turn.gamedatas.buildings)
    .filter(building => building.scientificSymbol > 0 && !symbols.has(building.scientificSymbol) && symbols.add(building.scientificSymbol))
    .slice(0, 6);
  assert.equal(buildings.length, 6);

  const snapshot = structuredClone(turn.snapshot);
  buildings.slice(0, 5).forEach((building, index) => {
    const card = snapshot.decks.building.find(candidate => candidate.id === building.id);
    card.location = snapshot.activePlayerId;
    card.location_arg = index + 1;
  });
  const fixture = withAvailableBuilding({ ...turn, snapshot }, buildings[5].id);
  const playerId = fixture.snapshot.activePlayerId;
  const result = await takeAction(fixture, 'actionConstructBuilding', { buildingId: buildings[5].id });

  assert.equal(result.ok, true, result.error);
  assert.equal(result.gamedatas.gamestate.name, 'gameEnd');
  assert.equal(result.snapshot.players[playerId].player_score, 1);
  assert.equal(result.snapshot.stats.table.scientific_supremacy, 1);
});

test('moving the conflict pawn to nine wins immediately', async () => {
  const turn = await completeWonderDraft();
  const building = Object.values(turn.gamedatas.buildings).find(candidate => candidate.military > 0);
  const fixture = withAvailableBuilding(turn, building.id);
  fixture.snapshot.activePlayerId = 1;
  fixture.snapshot.currentPlayerId = 1;
  fixture.snapshot.globals.conflict_pawn_position = 8;
  fixture.snapshot.players[1].player_coins = 100;
  const result = await takeAction(fixture, 'actionConstructBuilding', { buildingId: building.id });

  assert.equal(result.ok, true, result.error);
  assert.equal(result.snapshot.globals.conflict_pawn_position, 9);
  assert.equal(result.gamedatas.gamestate.name, 'gameEnd');
  assert.equal(result.snapshot.players[1].player_score, 1);
  assert.equal(result.snapshot.stats.table.military_supremacy, 1);
});

test('a discard-only dual-expansion game advances through all ages and final scoring', async () => {
  const result = await playDiscardOnlyGame();

  assert.equal(result.gamedatas.gamestate.name, 'gameEnd');
  assert.equal(result.snapshot.globals.current_age, 3);
  assert.equal(result.snapshot.decks.building.filter(card => /^age[123]$/.test(card.location)).length, 0);
  assert.equal([
    'civilian_victory',
    'scientific_supremacy',
    'military_supremacy',
    'political_supremacy',
    'draw',
  ].reduce((total, stat) => total + result.snapshot.stats.table[stat], 0), 1);
});

test('illegal actions return the unchanged snapshot', async () => {
  const boot = await callRuntime({ type: 'bootstrap', seed: 7 });
  for (const [action, data] of [
    ['actionDiscardBuilding', { buildingId: 1 }],
    ['actionSkipTriggerUnpreparedConspiracy', {}],
  ]) {
    const result = await callRuntime({
      type: 'action',
      snapshot: boot.snapshot,
      action,
      data,
    });

    assert.equal(result.ok, false);
    assert.deepEqual(result.snapshot, boot.snapshot);
    assert.deepEqual(result.notifications, []);
  }
});

test('action requests validate action and data at the boundary', async () => {
  const boot = await callRuntime({ type: 'bootstrap', seed: 7 });
  const requests = [
    { action: 1, data: {} },
    { action: 'actionSelectWonder', data: 'invalid' },
  ];

  for (const request of requests) {
    const result = await callRuntime({
      type: 'action',
      snapshot: boot.snapshot,
      ...request,
    });

    assert.equal(result.ok, false);
    assert.deepEqual(result.snapshot, boot.snapshot);
    assert.deepEqual(result.notifications, []);
  }
});

test('malformed snapshots are rejected and returned unchanged', async () => {
  const boot = await callRuntime({ type: 'bootstrap', seed: 7 });
  const snapshots = [
    { ...boot.snapshot, players: 'invalid' },
    { ...boot.snapshot, stateId: [] },
  ];

  for (const snapshot of snapshots) {
    const result = await callRuntime({
      type: 'action',
      snapshot,
      action: 'actionSelectWonder',
      data: { wonderId: 1 },
      viewerId: 1,
    });

    assert.equal(result.ok, false);
    assert.match(result.error, /Invalid local runtime snapshot/);
    assert.deepEqual(result.snapshot, snapshot);
    assert.deepEqual(result.notifications, []);
  }
});
