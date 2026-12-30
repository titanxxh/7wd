import assert from 'node:assert/strict';
import { mkdtemp, readdir, readFile, rm, utimes, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';

import { aiPolicies, createAiSession, greedyPolicy, policyContract, uniformPolicy } from './ai-session.mjs';
import { chooseAction } from './auto-player.mjs';
import { callPhpRuntime, createServer } from './dev-server.mjs';
import { atomicPaymentHistory } from './fixtures/atomic-payment-history.mjs';
import { createMatchArchive, isMatchId } from './match-archive.mjs';

const matchId = '0b7f3c1e-6a52-4f19-9d3e-2c5a8e4b1f00';

async function archiveIn(t, options = {}) {
  const directory = await mkdtemp(join(tmpdir(), 'swd-archive-test-'));
  t.after(() => rm(directory, { recursive: true, force: true }));
  const make = () => createMatchArchive({
    directory,
    callRuntime: callPhpRuntime,
    policies: aiPolicies,
    describePolicy: policy => ({ label: `label:${policy.id}` }),
    ...options,
  });
  return { directory, archive: make(), make };
}

// Plays a complete real PHP match from a fixed seed and returns every
// committed step with the actor, so tests can build the browser's envelopes.
async function playMatch(rootSeed, humanSeat, strategy = 'civilian') {
  let result = await callPhpRuntime({
    type: 'bootstrap', seed: rootSeed, chance: { mode: 'record' }, rulesOnly: true,
  });
  const steps = [];
  const trace = [];
  while (result.gamedatas.gamestate.name !== 'gameEnd') {
    const viewerId = result.snapshot.activePlayerId;
    const view = await callPhpRuntime({ type: 'view', snapshot: result.snapshot, viewerId, rulesOnly: true });
    const choice = chooseAction(view, strategy, trace);
    const payment = ['actionConstructBuilding', 'actionConstructWonder'].includes(choice.action)
      ? await callPhpRuntime({
        type: 'payment_options', snapshot: result.snapshot, action: choice.action, data: choice.data, viewerId,
      })
      : { options: [] };
    result = await callPhpRuntime({
      type: 'action',
      snapshot: result.snapshot,
      action: choice.action,
      data: choice.data,
      viewerId,
      rulesOnly: true,
      ...(payment.options[0] ? { paymentSymbol: payment.options[0].symbol } : {}),
    });
    assert.equal(result.ok, true, result.error);
    trace.push({ ...choice, succeeded: true });
    steps.push({ actorSeat: viewerId - 1, actions: result.canonicalActions ?? [result.canonicalAction] });
  }
  return { rootSeed, humanSeat, steps };
}

async function sessionAt(match, revision, policy = uniformPolicy) {
  const steps = match.steps.slice(0, revision);
  const canonicalHistory = steps.flatMap(step => step.actions);
  const replay = await callPhpRuntime({
    type: 'replay',
    rootSeed: match.rootSeed,
    canonicalHistory,
    viewerId: match.humanSeat + 1,
    rulesOnly: true,
  });
  assert.equal(replay.ok, true, replay.error);
  return {
    ...createAiSession({
      snapshot: replay.snapshot,
      humanSeat: match.humanSeat,
      rootSeed: match.rootSeed,
      sessionId: matchId,
      ai: policyContract(policy),
    }),
    revision,
    canonicalHistory,
    nextAiDecisionIndex: steps
      .filter(step => step.actorSeat !== match.humanSeat)
      .reduce((total, step) => total + step.actions.length, 0),
  };
}

let fullMatch;
async function getFullMatch() {
  fullMatch ??= await playMatch(424242, 1);
  return fullMatch;
}

test('archive saves the opening and every step, derives actors and records the result', async t => {
  const match = await getFullMatch();
  const { archive, directory, make } = await archiveIn(t);
  const total = match.steps.length;

  const opening = await archive.save(matchId, { session: await sessionAt(match, 0) });
  assert.equal(opening.summary.revision, 0);
  assert.equal(opening.summary.status, 'in_progress');
  for (const revision of [1, 2, 10, total - 1, total]) {
    const saved = await archive.save(matchId, { session: await sessionAt(match, revision) });
    assert.equal(saved.ok, true);
    assert.equal(saved.summary.revision, revision);
  }

  // A fresh archive over the same directory (new container) reads the record.
  const record = await make().get(matchId);
  assert.equal(record.format, 'seven-wonders-duel-local-match');
  assert.equal(record.status, 'finished');
  assert.equal(record.rootSeed, 424242);
  assert.equal(record.humanSeat, 1);
  assert.deepEqual(record.seats.map(seat => seat.controller), ['ai', 'human']);
  assert.deepEqual(record.ai, { ...policyContract(uniformPolicy), label: 'label:uniform' });
  assert.equal(record.steps.length, total);
  assert.deepEqual(record.steps.map(step => step.seat), match.steps.map(step => step.actorSeat));
  assert.deepEqual(record.steps.map(step => step.actor),
    match.steps.map(step => (step.actorSeat === 1 ? 'human' : 'ai')));
  assert.deepEqual(record.steps.flatMap(step => step.canonicalActions), record.canonicalHistory);
  assert.ok(record.chance.tape.length > 0);
  assert.equal(record.chance.cursor, record.session.snapshot.chance.cursor);
  assert.ok(['civilian', 'civilian_tiebreak', 'military', 'scientific', 'political', 'draw']
    .includes(record.terminal.reason));
  assert.equal(record.terminal.scores[1] > 0 || record.terminal.scores[2] > 0, true);
  assert.deepEqual(await readdir(join(directory, 'matches')), [`${matchId}.json`]);

  const listed = await archive.list();
  assert.equal(listed.matches.length, 1);
  assert.equal(listed.matches[0].status, 'finished');
  assert.equal(Object.hasOwn(listed.matches[0], 'rootSeed'), false);
});

test('old Greedy moves still replay but cannot be continued under a different policy', async t => {
  const old = { id: 'greedy:v1', policyId: '11771134370497660197', policyHash: 'a35b785804e78525' };
  const { archive, directory } = await archiveIn(t, { policies: [old] });
  const match = await getFullMatch();
  const session = await sessionAt(match, 6, old);
  await archive.save(matchId, { session });

  const current = createMatchArchive({ directory, callRuntime: callPhpRuntime, policies: aiPolicies });
  const replay = await current.frames(matchId);
  assert.equal(replay.frames.length, session.revision + 1);
  await assert.rejects(current.save(matchId, { session }), error => error.code === 'invalid_request');
  const changed = await sessionAt(match, 7, greedyPolicy);
  await assert.rejects(current.save(matchId, { session: changed }), error => error.code === 'conflict');
  assert.deepEqual((await current.get(matchId)).session, session);
});

test('archive rejects stale, divergent and tampered saves without changing the record', async t => {
  const match = await getFullMatch();
  const { archive, directory } = await archiveIn(t);
  await archive.save(matchId, { session: await sessionAt(match, 6) });
  const path = join(directory, 'matches', `${matchId}.json`);
  const before = await readFile(path, 'utf8');

  await assert.rejects(archive.save(matchId, { session: await sessionAt(match, 5) }),
    error => error.status === 409 && error.code === 'stale_revision' && error.details.storedRevision === 6);

  const unchanged = await archive.save(matchId, { session: await sessionAt(match, 6) });
  assert.equal(unchanged.unchanged, true);

  const other = await playMatch(77, 1);
  const divergent = { ...(await sessionAt(other, 7)), rootSeed: 424242 };
  await assert.rejects(archive.save(matchId, { session: divergent }), error => error.status >= 409);

  const tampered = await sessionAt(match, 7);
  tampered.snapshot = { ...tampered.snapshot, stateId: tampered.snapshot.stateId + 1 };
  await assert.rejects(archive.save(matchId, { session: tampered }),
    error => error.status === 422 && error.code === 'replay_mismatch');

  const wrongCount = { ...(await sessionAt(match, 7)), nextAiDecisionIndex: 0 };
  await assert.rejects(archive.save(matchId, { session: wrongCount }), error => error.status >= 400);

  await assert.rejects(archive.save('../escape', { session: await sessionAt(match, 7) }),
    error => error.status === 400);
  assert.equal(await readFile(path, 'utf8'), before);
  assert.deepEqual(await readdir(join(directory, 'matches')), [`${matchId}.json`]);
});

test('a save that diverges from the archive is a conflict, never dropped as stale', async t => {
  // Another browser continued the match from the archive and played a
  // different line. Whether this browser's line is shorter, equal or longer,
  // it must be reported as a conflict (kept by the browser), not as stale
  // (which the browser drops because the archive already holds it).
  const match = await getFullMatch();
  const other = await playMatch(match.rootSeed, match.humanSeat, 'military');
  assert.notEqual(other.steps[0].actions[0], match.steps[0].actions[0]);
  const { archive, directory } = await archiveIn(t);
  await archive.save(matchId, { session: await sessionAt(match, 3) });
  const path = join(directory, 'matches', `${matchId}.json`);
  const before = await readFile(path, 'utf8');
  for (const revision of [1, 2, 3, 4]) {
    await assert.rejects(archive.save(matchId, { session: await sessionAt(other, revision) }),
      error => error.status === 409 && error.code === 'conflict' && error.details.storedRevision === 3,
      `diverging save at step ${revision}`);
  }
  await assert.rejects(archive.save(matchId, { session: await sessionAt(match, 2) }),
    error => error.code === 'stale_revision');
  assert.equal(await readFile(path, 'utf8'), before);
});

test('undo continues the match under a new ID and keeps the undone line', async t => {
  const match = await getFullMatch();
  const { archive } = await archiveIn(t);
  // A position after an AI reply, so the undo also takes back AI steps.
  const revision = match.steps.findIndex((step, index) => index > 12
    && step.actorSeat === match.humanSeat && match.steps[index - 1].actorSeat !== match.humanSeat);
  const target = match.steps.slice(0, revision).findLastIndex(step => step.actorSeat === match.humanSeat);
  assert.ok(target > 0 && target < revision - 1);
  await archive.save(matchId, { session: await sessionAt(match, target) });
  const createdAt = (await archive.get(matchId)).createdAt;

  // The current step was not archived yet: the undo stores it first.
  const session = await sessionAt(match, revision);
  const undone = await archive.undo(matchId, { session });
  const next = undone.session.sessionId;
  assert.notEqual(next, matchId);
  assert.deepEqual(undone.session, { ...(await sessionAt(match, target)), sessionId: next });
  const record = await archive.get(next);
  assert.equal(record.undoneFrom, matchId);
  assert.equal(record.createdAt, createdAt);
  assert.deepEqual(record.session, undone.session);

  const old = await archive.get(matchId);
  assert.equal(old.supersededBy, next);
  assert.deepEqual(old.session, session);
  assert.deepEqual((await archive.list()).matches.map(entry => entry.matchId), [next]);

  // An old tab: its known steps are still accepted as saved, new ones are a
  // conflict it can keep as a new match, and it cannot undo a second time.
  assert.equal((await archive.save(matchId, { session })).unchanged, true);
  await assert.rejects(archive.save(matchId, { session: await sessionAt(match, revision + 1) }),
    error => error.status === 409 && error.code === 'conflict');
  await assert.rejects(archive.undo(matchId, { session }), error => error.code === 'conflict');
  assert.deepEqual((await archive.get(matchId)).session, session);

  // The same moves can be played again in the new match.
  const again = { ...session, sessionId: next };
  assert.equal((await archive.save(next, { session: again })).summary.revision, revision);
});

test('undo of a finished match keeps the result; without a human move it is refused', async t => {
  const match = await getFullMatch();
  const { archive } = await archiveIn(t);
  const session = await sessionAt(match, match.steps.length);
  const undone = await archive.undo(matchId, { session });
  assert.equal(undone.summary.status, 'in_progress');
  const listed = (await archive.list()).matches;
  assert.equal(listed.length, 2);
  assert.equal(listed.find(entry => entry.matchId === matchId).status, 'finished');

  const openingId = '0b7f3c1e-6a52-4f19-9d3e-2c5a8e4b1f01';
  const opening = { ...(await sessionAt(match, 0)), sessionId: openingId };
  await assert.rejects(archive.undo(openingId, { session: opening }),
    error => error.status === 409 && error.code === 'nothing_to_undo');
  assert.equal((await archive.get(openingId)).supersededBy, undefined);
});

test('concurrent saves of one match serialize and keep the newest revision', async t => {
  const match = await getFullMatch();
  const { archive } = await archiveIn(t);
  const sessions = await Promise.all([3, 4, 5].map(revision => sessionAt(match, revision)));
  const results = await Promise.allSettled([sessions[2], sessions[0], sessions[1]]
    .map(session => archive.save(matchId, { session })));
  assert.equal(results[0].status, 'fulfilled');
  assert.ok(results.slice(1).every(result => result.status === 'rejected'
    && result.reason.code === 'stale_revision'));
  assert.equal((await archive.get(matchId)).revision, 5);
});

test('two server processes sharing the directory cannot both accept diverging steps', async t => {
  // The Docker table and `npm run local` can use the same archive directory.
  // Each has its own in-memory lock, so the file lock must serialize them:
  // the second save sees the first and is a conflict.
  const match = await getFullMatch();
  const other = await playMatch(match.rootSeed, match.humanSeat, 'military');
  const slowRuntime = async request => {
    if (request.type === 'replay') await new Promise(resolve => setTimeout(resolve, 300));
    return callPhpRuntime(request);
  };
  const { archive, make, directory } = await archiveIn(t, { callRuntime: slowRuntime });
  await archive.save(matchId, { session: await sessionAt(match, 0) });
  const lines = [await sessionAt(match, 1), await sessionAt(other, 1)];
  assert.notDeepEqual(lines[0].canonicalHistory, lines[1].canonicalHistory);
  const results = await Promise.allSettled([
    archive.save(matchId, { session: lines[0] }),
    make().save(matchId, { session: lines[1] }),
  ]);
  const accepted = results.filter(result => result.status === 'fulfilled');
  const refused = results.filter(result => result.status === 'rejected');
  assert.equal(accepted.length, 1, JSON.stringify(results.map(result => result.status)));
  assert.equal(refused[0].reason.code, 'conflict');
  const winner = results.findIndex(result => result.status === 'fulfilled');
  assert.deepEqual((await make().get(matchId)).canonicalHistory, lines[winner].canonicalHistory);
  assert.deepEqual((await readdir(join(directory, 'matches'))).sort(), [`${matchId}.json`]);
});

test('a held lock delays saves, a stale one is taken over, and a removed directory comes back', async t => {
  const match = await getFullMatch();
  const { directory, make } = await archiveIn(t);
  const archive = make();
  await archive.save(matchId, { session: await sessionAt(match, 0) });

  const lockPath = join(directory, 'matches', `${matchId}.lock`);
  await writeFile(lockPath, 'other process\n');
  const impatient = createMatchArchive({
    directory, callRuntime: callPhpRuntime, policies: aiPolicies, lockWaitMs: 100,
  });
  await assert.rejects(impatient.save(matchId, { session: await sessionAt(match, 1) }),
    error => error.status === 503 && error.code === 'archive_busy');
  const old = new Date(Date.now() - 10 * 60 * 1000);
  await utimes(lockPath, old, old);
  assert.equal((await impatient.save(matchId, { session: await sessionAt(match, 1) })).summary.revision, 1);
  assert.deepEqual((await readdir(join(directory, 'matches'))).sort(), [`${matchId}.json`]);

  // Someone clears the history while the server runs.
  await rm(join(directory, 'matches'), { recursive: true });
  assert.deepEqual((await archive.list()).matches, []);
  assert.equal((await archive.save(matchId, { session: await sessionAt(match, 2) })).summary.revision, 2);
  assert.equal((await archive.get(matchId)).revision, 2);
});

test('construction and its Decree payment are archived as one step', async t => {
  const { archive } = await archiveIn(t);
  const replay = await callPhpRuntime({
    type: 'replay', rootSeed: 2, canonicalHistory: [...atomicPaymentHistory], viewerId: 2, rulesOnly: true,
  });
  assert.equal(replay.ok, true, replay.error);
  const session = {
    ...createAiSession({ snapshot: replay.snapshot, humanSeat: 1, rootSeed: 2, sessionId: matchId, ai: uniformPolicy }),
    revision: atomicPaymentHistory.length - 1,
    nextAiDecisionIndex: 43,
    canonicalHistory: [...atomicPaymentHistory],
  };
  await archive.save(matchId, { session });
  const record = await archive.get(matchId);
  assert.deepEqual(record.steps.at(-1).canonicalActions,
    ['construct_building(buildingId=40)', 'choose_payment_symbol(coin)']);
  assert.equal(record.steps.length, atomicPaymentHistory.length - 1);
  const replayFrames = await archive.frames(matchId);
  assert.equal(replayFrames.frames.length, record.steps.length + 1);
});

// Seed 31337 gives both players private notifications (Pantheon divinities
// for both, an Agora conspiracy for player 2), so each viewpoint has
// something of the opponent's that the replay must withhold.
for (const humanSeat of [0, 1]) {
  test(`replay frames show only the human viewpoint from step 0 to the end (human seat ${humanSeat})`, async t => {
    const match = await playMatch(31337, humanSeat);
    const viewerId = humanSeat + 1;
    const opponentId = 3 - viewerId;
    const { archive } = await archiveIn(t);
    await archive.save(matchId, { session: await sessionAt(match, match.steps.length) });
    const replay = await archive.frames(matchId);
    assert.equal(replay.viewerId, viewerId);
    assert.equal(replay.frames.length, match.steps.length + 1);
    assert.equal(replay.frames[0].actor, null);
    assert.equal(replay.frames.at(-1).gamedatas.gamestate.name, 'gameEnd');
    const text = JSON.stringify(replay);
    for (const hidden of ['"snapshot"', '"chance', '"rngState"', '"refereeState"', '"rootSeed"', '"canonicalHistory"']) {
      assert.equal(text.includes(hidden), false, `replay leaks ${hidden}`);
    }
    for (const frame of replay.frames) {
      for (const notification of frame.notifications) {
        assert.ok(notification.player_id === undefined || Number(notification.player_id) === viewerId,
          `step ${frame.step} leaks a private ${notification.type} of player ${notification.player_id}`);
      }
      if (frame.actor === 'ai') assert.equal(frame.humanActions, null);
    }
    // The opponent did receive private notifications in this match: the
    // filter above had something to remove.
    const opponentView = await callPhpRuntime({
      type: 'replay_frames',
      rootSeed: match.rootSeed,
      canonicalHistory: match.steps.flatMap(step => step.actions),
      viewerId: opponentId,
    });
    const opponentPrivate = opponentView.frames.flatMap(frame => frame.notifications)
      .filter(notification => Number(notification.player_id) === opponentId);
    assert.ok(opponentPrivate.some(notification => notification.type === 'placeDivinity'));
    if (opponentId === 2) assert.ok(opponentPrivate.some(notification => notification.type === 'constructConspiracy'));
    const ownPrivate = replay.frames.flatMap(frame => frame.notifications)
      .filter(notification => notification.player_id !== undefined);
    assert.ok(ownPrivate.length > 0, 'the human sees their own private notifications');
    // Each frame equals the live view the human had after that step.
    for (const revision of [0, 1, 17, 40, match.steps.length]) {
      const session = await sessionAt(match, revision);
      const live = await callPhpRuntime({
        type: 'view', snapshot: session.snapshot, viewerId, rulesOnly: true,
      });
      assert.deepEqual(replay.frames[revision].gamedatas, live.gamedatas, `step ${revision}`);
      assert.equal(replay.frames[revision].activePlayerId, session.snapshot.activePlayerId);
    }
  });
}

test('a live archive only accepts the human replay view', async t => {
  const { archive, directory } = await archiveIn(t);
  const opening = { rootSeed: 31337, humanSeat: 1, steps: [] };
  await archive.save(matchId, { session: await sessionAt(opening, 0) });
  const server = createServer({ archiveDirectory: directory });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  t.after(() => server.close());
  const url = `http://127.0.0.1:${server.address().port}/local/matches/${matchId}/replay`;
  for (const [view, status] of [['all', 403], ['1', 403], ['3', 400], ['', 400]]) {
    const response = await fetch(`${url}?view=${view}`);
    assert.equal(response.status, status, view);
    assert.equal((await response.json()).frames, undefined);
  }
  const replay = await (await fetch(`${url}?view=2`)).json();
  assert.equal(replay.viewerId, 2);
  assert.equal(replay.frames[0].hiddenDecks, undefined);
  const runtime = await callPhpRuntime({
    type: 'replay_frames', rootSeed: opening.rootSeed, viewerId: 2, canonicalHistory: [], omniscient: true,
  });
  assert.equal(runtime.ok, false);
  assert.equal(runtime.frames, undefined);
});

test('finished replays isolate player views and reveal the true hidden cards on request', async t => {
  const match = await playMatch(31337, 1);
  const { archive, directory } = await archiveIn(t);
  await archive.save(matchId, { session: await sessionAt(match, match.steps.length) });
  const server = createServer({ archiveDirectory: directory });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  t.after(() => server.close());
  const url = `http://127.0.0.1:${server.address().port}/local/matches/${matchId}/replay`;
  const response = await fetch(`${url}?view=all`, { headers: { 'accept-encoding': 'gzip' } });
  assert.equal(response.status, 200);
  assert.equal(response.headers.get('content-encoding'), 'gzip');
  const all = await response.json();
  assert.equal(all.viewerId, 2);
  assert.equal(all.frames.length, match.steps.length + 1);
  const opening = all.frames[0];
  const card = opening.gamedatas.gamestate.args.draftpool.cards[3];
  assert.equal(card.hidden, true);
  assert.equal(card.building, 13);
  assert.deepEqual(card.spriteXY, opening.gamedatas.buildings[card.building].spriteXY);
  assert.equal(card.available, false);
  const decree = opening.gamedatas.decreesSituation.find(d => d.hidden);
  assert.equal(decree.id, opening.hiddenDecks.decree.find(d =>
    d.location === 'board' && d.location_arg === decree.location_arg).id);
  assert.ok(all.frames.some(frame => Object.values(frame.gamedatas.divinitiesSituation.spaces)
    .some(space => space.hidden && space.id > 0)));
  assert.ok(all.frames.some(frame => frame.gamedatas.conspiraciesSituation[2]
    .some(row => row.hidden && row.conspiracy < 17)));
  const notifications = all.frames.flatMap(frame => frame.notifications);
  const opponentChoices = all.frames.find(frame => frame.activePlayerId === 1
    && frame.gamedatas.gamestate.args._private?.divinities);
  assert.ok(opponentChoices);
  for (const id of [1, 2]) {
    assert.ok(notifications.some(n => Number(n.player_id) === id));
    const replay = await (await fetch(`${url}?view=${id}`)).json();
    assert.equal(replay.viewerId, id);
    assert.equal(replay.frames.length, all.frames.length);
    assert.ok(replay.frames.every(frame => frame.hiddenDecks === undefined
      && frame.gamedatas.me_id === id
      && frame.notifications.every(n => n.player_id === undefined || Number(n.player_id) === id)));
    assert.equal(replay.frames[0].gamedatas.gamestate.args.draftpool.cards[3].building, undefined);
    const choices = replay.frames[opponentChoices.step].gamedatas.gamestate.args._private?.divinities;
    assert.deepEqual(choices, id === 1 ? opponentChoices.gamedatas.gamestate.args._private.divinities : undefined);
    if (id === all.viewerId) {
      for (const frame of replay.frames) {
        assert.deepEqual(all.frames[frame.step].gamedatas.gamestate.args._private?.myConspiracies,
          frame.gamedatas.gamestate.args._private?.myConspiracies);
      }
    }
  }
  const human = await (await fetch(url)).json();
  assert.equal(human.viewerId, 2);
  assert.equal(human.frames[0].hiddenDecks, undefined);
});

test('replay refuses a record whose history no longer reaches the saved table', async t => {
  const match = await getFullMatch();
  const { archive, directory, make } = await archiveIn(t);
  await archive.save(matchId, { session: await sessionAt(match, 5) });
  const path = join(directory, 'matches', `${matchId}.json`);
  const record = JSON.parse(await readFile(path, 'utf8'));
  // Simulate a rules change: the stored final table no longer matches what
  // replaying the history produces.
  record.session.snapshot = (await sessionAt(match, 4)).snapshot;
  await writeFile(path, JSON.stringify(record));
  await assert.rejects(make().frames(matchId), error => error.status === 422 && error.code === 'replay_mismatch');
});

test('list reports unreadable files instead of failing and match IDs are validated', async t => {
  const match = await getFullMatch();
  const { archive, directory } = await archiveIn(t);
  await archive.save(matchId, { session: await sessionAt(match, 2) });
  await writeFile(join(directory, 'matches', '11111111-2222-4333-8444-555555555555.json'), '{broken');
  const listed = await archive.list();
  assert.equal(listed.matches.length, 1);
  assert.equal(listed.errors.length, 1);
  assert.equal(isMatchId(matchId), true);
  assert.equal(isMatchId('../../etc/passwd'), false);
  await assert.rejects(archive.get('nope'), error => error.status === 400);
  await assert.rejects(archive.get('11111111-2222-4333-8444-000000000000'), error => error.status === 404);
});
