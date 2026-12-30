import { execFileSync } from 'node:child_process';
import { tmpdir } from 'node:os';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import test from 'node:test';
import assert from 'node:assert/strict';
import { selectGames } from './replay-library.mjs';

const player = (id, elo) => ({ id, elo });
const games = [
  { id: '1', time: '2026-12-21', players: [player('a', 2200), player('b', 1900)] },
  { id: '2', time: '2026-12-22', players: [player('c', 2000), player('a', 1810)], rank: 2 },
  { id: '3', time: null, players: [player('b', null), player('c', null)] },
];
const ids = (...args) => selectGames(games, ...args).map(g => g.id);

test('library sorts by average Elo or finish time, with missing metadata last', () => {
  assert.deepEqual(ids('', 'elo'), ['1', '2', '3']);
  assert.deepEqual(ids('', 'time'), ['2', '1', '3']);
  assert.deepEqual(ids('', 'time', true), ['2']);
});

test('player filter handles both seats and compares the other player rating', () => {
  assert.deepEqual(ids('a', 'elo'), ['2', '1']);
  assert.deepEqual(ids('a', 'time'), ['2', '1']);
  assert.deepEqual(ids('b', 'elo'), ['1', '3']);
  assert.deepEqual(ids('unknown', 'time'), []);
});

test('catalog joins by player ID and recommends distinct recent normal finishes', t => {
  const root = mkdtempSync(join(tmpdir(), 'duel-library-'));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  const scan = join(root, 'alltime-elo-top100-1y');
  mkdirSync(scan);
  writeFileSync(join(scan, 'players.csv'), [
    'rank,player_id,captured_at',
    '1,a,2026-12-29T00:00:00Z',
    '2,b,2026-12-29T00:00:00Z',
  ].join('\n'));
  writeFileSync(join(scan, 'games.csv'), [
    'table_id,player_1_id,player_1_elo_before,player_2_id,player_2_elo_before,game_end_status,finished_at',
    '1,a,2000,b,1950,normal_end,2026-12-20T00:00:00Z',
    '2,a,2000,b,1900,normal_end,2026-12-25T00:00:00Z',
    '3,a,2000,b,2100,concession,2026-12-27T00:00:00Z',
    '4,a,2000,b,2200,normal_end,2026-11-01T00:00:00Z',
  ].join('\n'));
  for (let id = 1; id <= 6; id++) {
    writeFileSync(join(root, id + '.json'), JSON.stringify({
      kind: 'seven-wonders-duel-bga-replay', source: { table_id: id },
      ruleset: { base_game: true, pantheon: true, agora: id !== 6 },
      players: ['b', 'a'].map(name => ({ name, source_id: name })), replay: {},
    }, null, 2));
  }
  const script = fileURLToPath(new URL('./replay_catalog.py', import.meta.url));
  const list = JSON.parse(execFileSync('python3', [script, root])).sort((a, b) => a.id - b.id);
  assert.deepEqual(list.map(g => g.rank), [1, 2, undefined, undefined, undefined]);
  assert.deepEqual(list[0].players.map(p => p.elo), [1950, 2000]);
  assert.equal(list[4].time, null);
});
