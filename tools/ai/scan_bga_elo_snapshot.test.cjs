const assert = require('node:assert/strict');
const test = require('node:test');

const {
  parseArgs,
  briefError,
  formatElo,
  toCsv,
  historyRows,
  deriveGameRow,
  sortGames,
  selectTargets,
  GAMES_HEADER,
} = require('./scan_bga_elo_snapshot.cjs');

const WINDOW = {
  fromMs: Date.parse('2026-07-24T00:00:00.000Z'),
  toMs: Date.parse('2026-09-10T00:00:00.000Z'),
};

function newsItem(overrides) {
  return {
    subject_id: '1266',
    timestamp: String(Date.parse('2026-08-01T00:00:00.000Z') / 1000),
    refid: '1',
    html: '<a href="/table?table=900000001">result</a>',
    ...overrides,
  };
}

function tableInfo(overrides = {}, resultOverrides = {}, playerOverrides = [{}, {}]) {
  return {
    game_id: '1266',
    status: 'archive',
    cancelled: '0',
    options: { 105: { value: '1' }, 110: { value: '1' } },
    ...overrides,
    result: {
      endgame_reason: 'normal_end',
      concede: '0',
      player: [
        {
          player_id: '94242289',
          rank_after_game: '2181.04',
          point_win: '4.86',
          arena_points_win: null,
          ...playerOverrides[0],
        },
        {
          player_id: '84140691',
          rank_after_game: '1974.06',
          point_win: '-4.86',
          arena_points_win: null,
          ...playerOverrides[1],
        },
      ],
      ...resultOverrides,
    },
  };
}

test('history rows keep only in-window duel results', () => {
  const rows = historyRows([
    newsItem({}),
    newsItem({ subject_id: '1', html: '<a href="/table?table=900000002">other game</a>' }),
    newsItem({
      timestamp: String(Date.parse('2026-07-01T00:00:00.000Z') / 1000),
      html: '<a href="/table?table=900000003">before window</a>',
    }),
    newsItem({
      timestamp: String(Date.parse('2026-09-11T00:00:00.000Z') / 1000),
      html: '<a href="/table?table=900000004">after window</a>',
    }),
    newsItem({ html: 'no table link' }),
  ], WINDOW);
  assert.deepEqual(rows.map(row => row.table_id), [900000001]);
  assert.equal(rows[0].finished_at, '2026-08-01T00:00:00.000Z');
});

test('elo before is the post-game rank minus the points won', () => {
  const derived = deriveGameRow(tableInfo(), {
    tableId: 884307674,
    finishedAt: '2026-07-20T20:22:15.000Z',
    localVictory: undefined,
  });
  assert.equal(derived.eligible, true);
  assert.deepEqual(derived.row, {
    table_id: 884307674,
    player_1_id: 94242289,
    player_1_elo_before: '2176.18',
    player_2_id: 84140691,
    player_2_elo_before: '1978.92',
    victory_type: 'unknown',
    game_end_status: 'normal_end',
    finished_at: '2026-07-20T20:22:15.000Z',
    capture_success: 'pending',
    ranked: 'no',
  });
});

test('a conceded table stays eligible but records the concession', () => {
  const derived = deriveGameRow(
    tableInfo({}, { concede: '1', endgame_reason: 'normal_concede_end' }),
    { tableId: 887659255, finishedAt: '2026-07-23T16:49:45.000Z', localVictory: undefined },
  );
  assert.equal(derived.eligible, true);
  assert.equal(derived.row.victory_type, 'concession');
  assert.equal(derived.row.game_end_status, 'concession');
});

test('an existing local capture refines the victory type', () => {
  const derived = deriveGameRow(tableInfo(), {
    tableId: 884307674,
    finishedAt: '2026-07-20T20:22:15.000Z',
    localVictory: 'civilian',
  });
  assert.equal(derived.row.victory_type, 'civilian');
  assert.equal(derived.row.capture_success, 'yes');
});

test('an arena result is reported as ranked', () => {
  const derived = deriveGameRow(
    tableInfo({}, {}, [{ arena_points_win: '3.2' }, {}]),
    { tableId: 1, finishedAt: '2026-08-01T00:00:00.000Z', localVictory: undefined },
  );
  assert.equal(derived.row.ranked, 'yes');
});

test('ineligible tables report why they were rejected', () => {
  const context = { tableId: 1, finishedAt: '2026-08-01T00:00:00.000Z', localVictory: undefined };
  const cases = [
    [tableInfo({ game_id: '1' }), 'game_id'],
    [tableInfo({ status: 'play' }), 'table_status_play'],
    [tableInfo({ cancelled: '1' }), 'cancelled'],
    [tableInfo({ options: { 105: { value: '0' }, 110: { value: '1' } } }), 'ruleset_pantheon'],
    [tableInfo({ options: { 105: { value: '1' }, 110: { value: '0' } } }), 'ruleset_agora'],
    [tableInfo({}, { endgame_reason: 'abandon_end' }), 'endgame_abandon_end'],
    [tableInfo({}, { player: [{ player_id: '1' }] }), 'player_count'],
    [tableInfo({}, {}, [{ point_win: null }, {}]), 'missing_elo'],
  ];
  for (const [info, reason] of cases) {
    const derived = deriveGameRow(info, context);
    assert.equal(derived.eligible, false, reason);
    assert.equal(derived.reason, reason);
    assert.equal(derived.row, null);
  }
});

test('targets need both seats strictly above the elo threshold', () => {
  const rows = [
    { table_id: 1, player_1_elo_before: '1800.01', player_2_elo_before: '1800.01' },
    { table_id: 2, player_1_elo_before: '1800', player_2_elo_before: '2000' },
    { table_id: 3, player_1_elo_before: '2000', player_2_elo_before: '1799.99' },
  ];
  assert.deepEqual(selectTargets(rows), [1]);
});

test('games are ordered newest first with a stable tie-break', () => {
  const rows = [
    { table_id: 10, finished_at: '2026-08-01T00:00:00.000Z' },
    { table_id: 12, finished_at: '2026-08-02T00:00:00.000Z' },
    { table_id: 11, finished_at: '2026-08-01T00:00:00.000Z' },
  ];
  assert.deepEqual(sortGames(rows).map(row => row.table_id), [12, 11, 10]);
});

test('csv cells quote separators inside player names', () => {
  const text = toCsv(['player_id', 'player_name'], [
    { player_id: 1, player_name: 'plain' },
    { player_id: 2, player_name: 'last, first' },
    { player_id: 3, player_name: 'say "hi"' },
  ]);
  assert.equal(text, 'player_id,player_name\n1,plain\n2,"last, first"\n3,"say ""hi"""\n');
  assert.equal(GAMES_HEADER[0], 'table_id');
});

test('elo formatting drops the trailing precision the ranking omits', () => {
  assert.equal(formatElo(2181.04 - 4.86), '2176.18');
  assert.equal(formatElo(2170.0 - 3.2), '2166.8');
});

test('the window names the snapshot directory and must move forward', () => {
  const options = parseArgs(['--from', '2026-07-24T00:00:00.000Z', '--to', '2026-09-10T09:00:00.000Z']);
  assert.equal(options.slug, 'alltime-elo-top100-20260724-20260910');
  assert.match(options.out, /training-games\/bga\/alltime-elo-top100-20260724-20260910$/);
  assert.throws(() => parseArgs(['--from', '2026-09-10T00:00:00.000Z', '--to', '2026-07-24T00:00:00.000Z']));
  assert.throws(() => parseArgs(['--top', '95']));
  assert.throws(() => parseArgs(['--unknown', '1']));
});

test('logged errors drop the request call log', () => {
  const error = new Error('socket hang up\nCall log:\n  - cookie: PHPSESSID=secret');
  assert.equal(briefError(error), 'socket hang up');
});
