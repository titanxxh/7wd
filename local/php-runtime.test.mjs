import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import test from 'node:test';

import { playDeterministicGame, scenarioSeeds } from './auto-player.mjs';
import { callRuntime } from './runtime-client.mjs';

async function completeWonderDraft(seed = 7) {
  let result = await callRuntime({ type: 'bootstrap', seed });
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
  const result = await callRuntime({
    type: 'action',
    snapshot: boot.snapshot,
    action: 'actionDiscardBuilding',
    data: { buildingId: 1 },
  });

  assert.equal(result.ok, false);
  assert.deepEqual(result.snapshot, boot.snapshot);
  assert.deepEqual(result.notifications, []);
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
