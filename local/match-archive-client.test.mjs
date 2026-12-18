import assert from 'node:assert/strict';
import test from 'node:test';

import { createMatchArchiveClient, matchOutboxStorageKey } from './match-archive-client.mjs';

function memoryStorage() {
  const values = new Map();
  return {
    getItem: key => (values.has(key) ? values.get(key) : null),
    setItem: (key, value) => values.set(key, String(value)),
    removeItem: key => values.delete(key),
  };
}

function session(id, revision) {
  return { sessionId: id, revision, canonicalHistory: Array(revision).fill('x') };
}

function reply(status, body) {
  return { ok: status >= 200 && status < 300, status, json: async () => body };
}

const settle = () => new Promise(resolve => setTimeout(resolve, 0));

test('a failed save stays in the outbox, retries, and survives a reload', async () => {
  const storage = memoryStorage();
  const timers = [];
  const statuses = [];
  let online = false;
  const sent = [];
  const fetchImpl = async (url, init) => {
    const body = JSON.parse(init.body);
    sent.push([url, body.session.revision]);
    if (!online) throw new Error('connection refused');
    return reply(200, { ok: true, summary: { revision: body.session.revision, status: 'in_progress' } });
  };
  const client = createMatchArchiveClient({
    storage,
    fetchImpl,
    onStatus: status => statuses.push(status),
    schedule: (callback, delay) => timers.push({ callback, delay }),
  });
  await client.save(session('a', 0));
  await client.save(session('a', 1));
  assert.deepEqual(client.pending(), ['a']);
  assert.equal(JSON.parse(storage.getItem(matchOutboxStorageKey)).a.revision, 1);
  assert.equal(statuses.at(-1).state, 'retrying');
  assert.ok(timers.length >= 1);

  // The page reloads before the server comes back: a new client sends the
  // outbox entry it finds in storage.
  online = true;
  const reloaded = createMatchArchiveClient({ storage, fetchImpl, onStatus: status => statuses.push(status) });
  await reloaded.flush();
  assert.deepEqual(reloaded.pending(), []);
  assert.deepEqual(sent.at(-1), ['/local/matches/a', 1]);
  assert.equal(statuses.at(-1).state, 'saved');
  assert.equal(statuses.at(-1).revision, 1);
});

test('an older revision never replaces a newer pending one', async () => {
  const storage = memoryStorage();
  let release;
  const gate = new Promise(resolve => { release = resolve; });
  const sent = [];
  const client = createMatchArchiveClient({
    storage,
    fetchImpl: async (url, init) => {
      const revision = JSON.parse(init.body).session.revision;
      sent.push(revision);
      await gate;
      return reply(200, { ok: true, summary: { revision } });
    },
  });
  const first = client.save(session('b', 4));
  await settle();
  await client.save(session('b', 5));
  await client.save(session('b', 3));
  release();
  await first;
  await client.flush();
  assert.deepEqual(sent, [4, 5]);
  assert.deepEqual(client.pending(), []);
});

test('stale saves are dropped and reported; conflicts stop and keep the entry', async () => {
  const storage = memoryStorage();
  const statuses = [];
  const client = createMatchArchiveClient({
    storage,
    onStatus: status => statuses.push(status),
    fetchImpl: async (url) => (url.endsWith('/stale')
      ? reply(409, { ok: false, error: { code: 'stale_revision', message: 'already at 9', storedRevision: 9 } })
      : reply(409, { ok: false, error: { code: 'conflict', message: 'diverged' } })),
  });
  await client.save(session('stale', 2));
  assert.equal(statuses.at(-1).state, 'stale');
  assert.equal(statuses.at(-1).storedRevision, 9);
  assert.deepEqual(client.pending(), []);

  await client.save(session('diverged', 2));
  assert.equal(statuses.at(-1).state, 'conflict');
  assert.deepEqual(client.pending(), ['diverged']);

  // A later move of the diverged line is kept too, and discarding the match
  // (after it was saved under a new ID) clears it.
  await client.save(session('diverged', 3));
  assert.equal(statuses.at(-1).state, 'conflict');
  assert.equal(JSON.parse(storage.getItem(matchOutboxStorageKey)).diverged.revision, 3);
  client.discard('diverged');
  assert.deepEqual(client.pending(), []);
  assert.equal(client.status('diverged'), null);
});

test('one match that keeps failing does not hold back the others', async () => {
  const storage = memoryStorage();
  const timers = [];
  const sent = [];
  const client = createMatchArchiveClient({
    storage,
    schedule: (callback, delay) => timers.push({ callback, delay }),
    fetchImpl: async (url, init) => {
      sent.push(url);
      if (url.endsWith('/broken')) return reply(500, { ok: false, error: { code: 'archive_corrupt', message: 'bad file' } });
      return reply(200, { ok: true, summary: { revision: JSON.parse(init.body).session.revision } });
    },
  });
  storage.setItem(matchOutboxStorageKey, JSON.stringify({ broken: session('broken', 4) }));
  await client.save(session('live', 1));
  assert.deepEqual(sent, ['/local/matches/broken', '/local/matches/live']);
  assert.deepEqual(client.pending(), ['broken']);
  assert.equal(client.status('live').state, 'saved');
  assert.equal(client.status('broken').state, 'retrying');
  assert.equal(timers.length, 1);
});

test('a full localStorage still sends the save and reports it as not kept locally', async () => {
  const storage = memoryStorage();
  storage.setItem = () => {
    const error = new Error('QuotaExceededError');
    error.name = 'QuotaExceededError';
    throw error;
  };
  const statuses = [];
  let online = false;
  const sent = [];
  const client = createMatchArchiveClient({
    storage,
    onStatus: status => statuses.push(status),
    schedule: () => {},
    fetchImpl: async (url, init) => {
      sent.push(JSON.parse(init.body).session.revision);
      if (!online) throw new Error('connection refused');
      return reply(200, { ok: true, summary: { revision: JSON.parse(init.body).session.revision } });
    },
  });
  await client.save(session('full', 3));
  assert.deepEqual(sent, [3]);
  assert.equal(statuses.at(-1).state, 'retrying');
  assert.equal(statuses.at(-1).localCopy, false);
  assert.deepEqual(client.pending(), ['full']);

  online = true;
  await client.flush();
  assert.equal(statuses.at(-1).state, 'saved');
  assert.deepEqual(client.pending(), []);
});

test('several matches in the outbox are all delivered', async () => {
  const storage = memoryStorage();
  const sent = [];
  const client = createMatchArchiveClient({
    storage,
    fetchImpl: async (url, init) => {
      sent.push(url);
      return reply(200, { ok: true, summary: { revision: JSON.parse(init.body).session.revision } });
    },
  });
  storage.setItem(matchOutboxStorageKey, JSON.stringify({ old: session('old', 7), other: session('other', 2) }));
  await client.save(session('new', 0));
  assert.deepEqual(new Set(sent), new Set(['/local/matches/old', '/local/matches/other', '/local/matches/new']));
  assert.deepEqual(client.pending(), []);
});

function line(id, revision, move) {
  return { sessionId: id, revision, canonicalHistory: [...Array(revision - 1).fill('x'), move] };
}

test('a save of another line never overwrites unsaved moves of the same match', async () => {
  // Match x has a diverging line B at step 6 in the outbox (the archive said
  // conflict). The browser then starts match y, and later continues x from the
  // archive (line A, step 8). Line B must survive under a new match ID.
  const storage = memoryStorage();
  const statuses = [];
  const archive = new Map([['x', line('x', 5, 'a')]]);
  const sent = [];
  const ids = ['kept-0001'];
  const client = createMatchArchiveClient({
    storage,
    createId: () => ids.shift(),
    onStatus: status => statuses.push(status),
    fetchImpl: async (url, init) => {
      const saved = JSON.parse(init.body).session;
      sent.push([saved.sessionId, saved.revision, saved.canonicalHistory.at(-1)]);
      const stored = archive.get(saved.sessionId);
      const extendsStored = !stored || stored.canonicalHistory.every((action, index) => action === saved.canonicalHistory[index]);
      if (!extendsStored) return reply(409, { ok: false, error: { code: 'conflict', message: 'diverged' } });
      archive.set(saved.sessionId, saved);
      return reply(200, { ok: true, summary: { revision: saved.revision } });
    },
  });
  const lineB = line('x', 6, 'b');
  await client.save(lineB);
  assert.equal(client.status('x').state, 'conflict');
  await client.save(session('y', 1));
  assert.deepEqual(client.pending(), ['x']);

  const lineA = { sessionId: 'x', revision: 8, canonicalHistory: [...Array(4).fill('x'), 'a', 'a', 'a', 'a'] };
  archive.set('x', lineA);
  await client.save(lineA);
  const forked = statuses.find(status => status.state === 'forked');
  assert.equal(forked.matchId, 'x');
  assert.equal(forked.forkedMatchId, 'kept-0001');
  assert.deepEqual(archive.get('kept-0001').canonicalHistory, lineB.canonicalHistory);
  assert.equal(archive.get('kept-0001').revision, 6);
  assert.deepEqual(archive.get('x'), lineA);
  assert.deepEqual(client.pending(), []);
  assert.equal(client.status('x').state, 'saved');
});

test('the same line only replaces older copies, and keepAsNew moves a copy to a new ID', async () => {
  const storage = memoryStorage();
  const client = createMatchArchiveClient({
    storage,
    createId: () => 'kept-0002',
    schedule: () => {},
    fetchImpl: async () => { throw new Error('offline'); },
  });
  await client.save(line('m', 4, 'c'));
  // A shorter copy of the same line does not replace the longer one, and a
  // longer one replaces it without forking.
  await client.save(session('m', 3));
  assert.equal(client.unsaved('m').revision, 4);
  await client.save({ sessionId: 'm', revision: 5, canonicalHistory: ['x', 'x', 'x', 'c', 'd'] });
  assert.equal(client.unsaved('m').revision, 5);
  assert.deepEqual(client.pending(), ['m']);

  const kept = client.keepAsNew('m');
  assert.equal(kept.sessionId, 'kept-0002');
  assert.deepEqual(kept.canonicalHistory, ['x', 'x', 'x', 'c', 'd']);
  assert.equal(client.unsaved('m'), null);
  assert.deepEqual(client.pending(), ['kept-0002']);
  assert.equal(JSON.parse(storage.getItem(matchOutboxStorageKey))['kept-0002'].revision, 5);
});
