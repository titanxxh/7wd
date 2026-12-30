// Server-side archive of local human-vs-AI matches.
//
// Every match is one JSON file named by its session ID. The browser saves the
// complete AI session envelope after it opens a match and after every committed
// human or AI step. The archive replays the canonical history through the PHP
// rules, accepts the save only when the replayed snapshot is identical, and
// derives each step's actor from that replay. Writes are atomic (temporary
// file, fsync, rename) and serialized per match. A save whose history is a
// prefix of the stored one is stale (nothing in it is missing from the
// archive); a save whose history diverges is a conflict that the browser keeps
// until it is resolved, so an old tab or browser can neither erase moves nor
// have its own moves dropped.
//
// Undo follows the same rule. The match continues under a new match ID from
// before the last human step; the old record keeps every step and names its
// successor in `supersededBy`, so other browsers can follow it.
import { randomUUID } from 'node:crypto';
import { mkdir, open, readdir, readFile, rename, rm, stat } from 'node:fs/promises';
import { join } from 'node:path';

import { parseAiSession, resolveSessionPolicy } from './ai-session.mjs';

export const matchArchiveFormat = 'seven-wonders-duel-local-match';
export const matchArchiveFormatVersion = 1;
const matchIdPattern = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;

export const endGameConditions = Object.freeze({
  1: 'scientific',
  2: 'military',
  3: 'civilian',
  4: 'civilian_tiebreak',
  5: 'draw',
  6: 'political',
});

export class MatchArchiveError extends Error {
  constructor(status, code, message, details = undefined) {
    super(message);
    this.status = status;
    this.code = code;
    this.details = details;
  }
}

export function isMatchId(value) {
  return typeof value === 'string' && matchIdPattern.test(value);
}

function sameJson(left, right) {
  return JSON.stringify(canonical(left)) === JSON.stringify(canonical(right));
}

function canonical(value) {
  if (Array.isArray(value)) return value.map(canonical);
  if (value === null || typeof value !== 'object') return value;
  return Object.fromEntries(Object.keys(value).sort().map(key => [key, canonical(value[key])]));
}

function isPrefix(prefix, values) {
  return prefix.length <= values.length && prefix.every((value, index) => value === values[index]);
}

function terminalFrom(view, humanSeat) {
  if (view.gamedatas?.gamestate?.name !== 'gameEnd') return null;
  const situation = view.gamedatas.playersSituation ?? {};
  const scores = {};
  for (const playerId of [1, 2]) scores[playerId] = Number(situation[playerId]?.score ?? 0);
  const winnerPlayerId = situation.winner === undefined ? null : Number(situation.winner);
  const condition = Number(situation.endGameCondition ?? 0);
  return {
    reason: endGameConditions[condition] ?? `condition_${condition}`,
    winnerPlayerId,
    winnerSeat: winnerPlayerId === null ? null : winnerPlayerId - 1,
    humanResult: winnerPlayerId === null ? 'draw'
      : (winnerPlayerId === humanSeat + 1 ? 'win' : 'loss'),
    scores,
  };
}

function summary(record) {
  return {
    matchId: record.matchId,
    createdAt: record.createdAt,
    updatedAt: record.updatedAt,
    status: record.status,
    revision: record.revision,
    humanSeat: record.humanSeat,
    ai: { id: record.ai.id, label: record.ai.label },
    terminal: record.terminal,
  };
}

function revealBoard({ gamedatas, hiddenDecks }) {
  if (!hiddenDecks) {
    throw new MatchArchiveError(422, 'replay_failed', 'Hidden decks are missing from the replay');
  }
  // The board first draws the full view and then applies the current state
  // arguments. During wonder selection only the latter holds the draft.
  for (const data of [gamedatas, gamedatas.gamestate.args]) {
    if (!data) continue;
    for (const card of data.draftpool?.cards ?? []) {
      if (card.building != null) continue;
      const location = `age${data.draftpool.age || 1}`;
      const building = hiddenDecks.building.find(b =>
        b.location === location && b.location_arg === card.location);
      if (!building) continue;
      card.building = building.id;
      card.spriteXY = gamedatas.buildings[building.id].spriteXY;
      card.available = false;
      card.hidden = true;
    }
    for (const decree of data.decreesSituation ?? []) {
      if (decree.id !== 17) continue;
      const card = hiddenDecks.decree.find(d =>
        d.location === 'board' && d.location_arg === decree.location_arg);
      if (card) Object.assign(decree, { id: card.id, hidden: true });
    }
    for (const [space, god] of Object.entries(data.divinitiesSituation?.spaces ?? {})) {
      if (god.id !== 0) continue;
      const card = hiddenDecks.divinity.find(d => d.location === `space${space}`);
      if (!card) continue;
      Object.assign(god, { id: card.id, hidden: true });
      if (card.id === 1) {
        god.enkiProgressTokenIds = hiddenDecks.progress_token.filter(t => t.location === 'enki').map(t => t.id);
      }
    }
    for (const id of [1, 2]) {
      for (const row of data.conspiraciesSituation?.[id] ?? []) {
        if (row.triggered) continue;
        const card = hiddenDecks.conspiracy.find(c =>
          Number(c.location) === id && c.location_arg === row.position);
        if (card) Object.assign(row, { conspiracy: card.id, hidden: true });
      }
    }
  }
  return gamedatas;
}

export function createMatchArchive({
  directory,
  callRuntime,
  policies,
  describePolicy = policy => ({ label: policy.id }),
  now = () => new Date().toISOString(),
  lockWaitMs = 20000,
  staleLockMs = 120000,
}) {
  const matchesDirectory = join(directory, 'matches');
  const locks = new Map();

  // Checked on every use, so the directory comes back if it is removed while
  // the server runs.
  function ensureDirectory() {
    return mkdir(matchesDirectory, { recursive: true });
  }

  function pathFor(matchId) {
    if (!isMatchId(matchId)) throw new MatchArchiveError(400, 'invalid_request', 'Invalid match ID');
    return join(matchesDirectory, `${matchId}.json`);
  }

  // A lock file shared by every server process that uses this directory
  // (for example the Docker table and `npm run local`). A lock left by a
  // process that died is taken over once it is older than staleLockMs.
  async function withFileLock(matchId, task) {
    await ensureDirectory();
    const lockPath = join(matchesDirectory, `${matchId}.lock`);
    const deadline = Date.now() + lockWaitMs;
    for (;;) {
      try {
        const handle = await open(lockPath, 'wx', 0o644);
        try {
          await handle.writeFile(`${process.pid} ${new Date().toISOString()}\n`);
        } finally {
          await handle.close();
        }
        break;
      } catch (error) {
        if (error.code !== 'EEXIST') throw error;
      }
      try {
        if (Date.now() - (await stat(lockPath)).mtimeMs > staleLockMs) {
          await rm(lockPath, { force: true });
          continue;
        }
      } catch (error) {
        if (error.code !== 'ENOENT') throw error;
        continue;
      }
      if (Date.now() > deadline) {
        throw new MatchArchiveError(503, 'archive_busy', `Match ${matchId} is being saved by another process`);
      }
      await new Promise(resolve => setTimeout(resolve, 50));
    }
    try {
      return await task();
    } finally {
      await rm(lockPath, { force: true });
    }
  }

  function withLock(matchId, task) {
    const previous = locks.get(matchId) ?? Promise.resolve();
    const next = previous.catch(() => {}).then(() => withFileLock(matchId, task));
    const settled = next.catch(() => {});
    locks.set(matchId, settled);
    settled.then(() => {
      if (locks.get(matchId) === settled) locks.delete(matchId);
    });
    return next;
  }

  async function read(matchId) {
    let text;
    try {
      text = await readFile(pathFor(matchId), 'utf8');
    } catch (error) {
      if (error.code === 'ENOENT') return null;
      throw error;
    }
    const record = JSON.parse(text);
    if (record.format !== matchArchiveFormat || record.matchId !== matchId) {
      throw new MatchArchiveError(500, 'archive_corrupt', `Archived match ${matchId} is not a valid record`);
    }
    return record;
  }

  async function writeAtomic(matchId, record) {
    await ensureDirectory();
    const target = pathFor(matchId);
    const temporary = `${target}.${process.pid}.${randomUUID()}.tmp`;
    const handle = await open(temporary, 'wx', 0o644);
    try {
      try {
        await handle.writeFile(`${JSON.stringify(record, null, 1)}\n`);
        await handle.sync();
      } finally {
        await handle.close();
      }
      await rename(temporary, target);
    } catch (error) {
      await rm(temporary, { force: true });
      throw error;
    }
    const directoryHandle = await open(matchesDirectory, 'r');
    try {
      await directoryHandle.sync();
    } finally {
      await directoryHandle.close();
    }
  }

  async function replaySteps(session) {
    const frames = await callRuntime({
      type: 'replay_frames',
      rootSeed: session.rootSeed,
      canonicalHistory: session.canonicalHistory,
      viewerId: session.humanSeat + 1,
      stepsOnly: true,
    });
    if (!frames?.ok) {
      throw new MatchArchiveError(422, 'replay_failed', `PHP replay rejected the match: ${frames?.error ?? 'unknown error'}`);
    }
    return frames.frames.slice(1).map(frame => ({ actorId: frame.actorId, actionCount: frame.actionCount }));
  }

  async function save(matchId, body) {
    if (!isMatchId(matchId)) throw new MatchArchiveError(400, 'invalid_request', 'Invalid match ID');
    let session;
    try {
      session = parseAiSession(JSON.stringify(body?.session), { policies });
    } catch (error) {
      throw new MatchArchiveError(400, 'invalid_request', error.message);
    }
    if (session.sessionId !== matchId) {
      throw new MatchArchiveError(400, 'invalid_request', 'Match ID does not match the session');
    }
    const policy = resolveSessionPolicy(session.ai, policies);
    return withLock(matchId, async () => {
      const stored = await read(matchId);
      if (stored) {
        const immutable = ['rootSeed', 'humanSeat'];
        if (immutable.some(key => stored[key] !== session[key])
            || !sameJson(stored.session.ai, session.ai)
            || !sameJson(stored.session.contracts, session.contracts)) {
          throw new MatchArchiveError(409, 'conflict', 'Saved match has a different seed, seat, AI or contract');
        }
        if (session.revision <= stored.revision
            && isPrefix(session.canonicalHistory, stored.canonicalHistory)) {
          if (session.revision < stored.revision) {
            throw new MatchArchiveError(409, 'stale_revision',
              `Saved match is already at step ${stored.revision}; this save is for step ${session.revision}`,
              { storedRevision: stored.revision });
          }
          if (!sameJson(stored.session, session)) {
            throw new MatchArchiveError(409, 'conflict', 'A different save exists for this step',
              { storedRevision: stored.revision });
          }
          return { ok: true, unchanged: true, summary: summary(stored) };
        }
        if (session.revision <= stored.revision
            || !isPrefix(stored.canonicalHistory, session.canonicalHistory)) {
          throw new MatchArchiveError(409, 'conflict',
            `This browser's moves diverge from the saved match (saved at step ${stored.revision})`,
            { storedRevision: stored.revision });
        }
        if (stored.supersededBy) {
          throw new MatchArchiveError(409, 'conflict',
            `Steps of this match were undone; it continues as match ${stored.supersededBy}`,
            { storedRevision: stored.revision });
        }
      }
      const record = await writeSession(session, policy, stored);
      return { ok: true, unchanged: false, summary: summary(record) };
    });
  }

  // Replays the session, then writes it as the match's record. `stored` is the
  // record it continues: the match's own, or the one an undo starts from.
  async function writeSession(session, policy, stored, extra = {}) {
    const matchId = session.sessionId;
    const view = await callRuntime({
      type: 'replay',
      rootSeed: session.rootSeed,
      canonicalHistory: session.canonicalHistory,
      viewerId: session.humanSeat + 1,
      rulesOnly: true,
    });
    if (!view?.ok || !sameJson(view.snapshot, session.snapshot)) {
      throw new MatchArchiveError(422, 'replay_mismatch',
        `PHP replay does not reproduce the saved table${view?.error ? `: ${view.error}` : ''}`);
    }
    const replayed = await replaySteps(session);
    if (replayed.length !== session.revision) {
      throw new MatchArchiveError(422, 'replay_mismatch', 'Replayed step count does not match the revision');
    }
    const timestamp = now();
    let historyIndex = 0;
    const steps = replayed.map((step, index) => {
      const canonicalActions = session.canonicalHistory.slice(historyIndex, historyIndex + step.actionCount);
      historyIndex += step.actionCount;
      const previous = stored?.steps?.[index];
      return {
        step: index + 1,
        actor: step.actorId === session.humanSeat + 1 ? 'human' : 'ai',
        seat: step.actorId - 1,
        playerId: step.actorId,
        canonicalActions,
        // When the archive first stored this step. A step saved after an
        // outage shares the time of the save that delivered it.
        archivedAt: previous && sameJson(previous.canonicalActions, canonicalActions)
          ? previous.archivedAt
          : timestamp,
      };
    });
    const aiDecisions = steps
      .filter(step => step.actor === 'ai')
      .reduce((total, step) => total + step.canonicalActions.length, 0);
    if (aiDecisions !== session.nextAiDecisionIndex) {
      throw new MatchArchiveError(422, 'replay_mismatch', 'AI decision count does not match the replay');
    }
    const terminal = terminalFrom(view, session.humanSeat);
    const description = policy ? describePolicy(policy) : { label: session.ai.id };
    const record = {
      format: matchArchiveFormat,
      formatVersion: matchArchiveFormatVersion,
      matchId,
      createdAt: stored?.createdAt ?? timestamp,
      updatedAt: timestamp,
      status: terminal ? 'finished' : 'in_progress',
      rulesets: ['base', 'pantheon', 'agora'],
      rootSeed: session.rootSeed,
      humanSeat: session.humanSeat,
      seats: [0, 1].map(seat => ({
        seat,
        playerId: seat + 1,
        controller: seat === session.humanSeat ? 'human' : 'ai',
      })),
      // The identity seen when the match opened is kept; fields that were
      // not known yet (for example before a policy preflight) are added.
      ai: {
        ...session.ai,
        ...description,
        ...(stored?.ai ?? {}),
        id: session.ai.id,
      },
      contracts: session.contracts,
      revision: session.revision,
      nextAiDecisionIndex: session.nextAiDecisionIndex,
      canonicalHistory: session.canonicalHistory,
      steps,
      chance: {
        tape: session.snapshot.chance.tape,
        cursor: session.snapshot.chance.cursor,
        invocations: session.snapshot.chance.invocations,
      },
      terminal,
      ...extra,
      session,
    };
    await writeAtomic(matchId, record);
    return record;
  }

  // Take back the last human step and every AI step after it. The browser
  // sends its current session, so a step that was not archived yet is kept too.
  async function undo(matchId, body) {
    await save(matchId, body);
    return withLock(matchId, async () => {
      const source = await read(matchId);
      if (!source || source.supersededBy || source.revision !== body.session.revision) {
        throw new MatchArchiveError(409, 'conflict', 'The saved match changed before the undo');
      }
      const revision = source.steps.findLastIndex(step => step.actor === 'human');
      if (revision < 0) {
        throw new MatchArchiveError(409, 'nothing_to_undo', 'You have not made a move to undo');
      }
      const kept = source.steps.slice(0, revision);
      const canonicalHistory = kept.flatMap(step => step.canonicalActions);
      const view = await callRuntime({
        type: 'replay',
        rootSeed: source.rootSeed,
        canonicalHistory,
        viewerId: source.humanSeat + 1,
        rulesOnly: true,
      });
      if (!view?.ok) {
        throw new MatchArchiveError(422, 'replay_failed', `PHP replay rejected the undo: ${view?.error ?? 'unknown error'}`);
      }
      const session = {
        ...source.session,
        sessionId: randomUUID(),
        revision,
        nextAiDecisionIndex: kept
          .filter(step => step.actor === 'ai')
          .reduce((total, step) => total + step.canonicalActions.length, 0),
        canonicalHistory,
        snapshot: view.snapshot,
      };
      const policy = resolveSessionPolicy(session.ai, policies);
      const record = await writeSession(session, policy, source, { undoneFrom: matchId });
      // A finished match stays in the history as a result of its own.
      if (source.status === 'in_progress') {
        await writeAtomic(matchId, { ...source, supersededBy: session.sessionId });
      }
      return { ok: true, session, summary: summary(record) };
    });
  }

  async function list() {
    await ensureDirectory();
    const names = (await readdir(matchesDirectory)).filter(name => /^[0-9a-f-]{36}\.json$/.test(name));
    const records = [];
    const errors = [];
    for (const name of names) {
      const matchId = name.slice(0, -5);
      try {
        const record = await read(matchId);
        if (record && !record.supersededBy) records.push(summary(record));
      } catch (error) {
        errors.push({ matchId, error: error.message });
      }
    }
    records.sort((left, right) => right.updatedAt.localeCompare(left.updatedAt));
    return { matches: records, errors };
  }

  async function get(matchId) {
    const record = await read(matchId);
    if (!record) throw new MatchArchiveError(404, 'not_found', 'Match not found');
    return record;
  }

  const frameCache = new Map();
  async function frames(matchId, view = null) {
    const record = await get(matchId);
    if (![null, '1', '2', 'all'].includes(view)) {
      throw new MatchArchiveError(400, 'invalid_request', 'Replay view must be 1, 2 or all');
    }
    const omniscient = view === 'all';
    const viewerId = view === null || omniscient ? record.humanSeat + 1 : Number(view);
    const alternate = omniscient || viewerId !== record.humanSeat + 1;
    if (alternate && record.status !== 'finished') {
      throw new MatchArchiveError(403, 'match_in_progress', 'Alternate views require a finished match');
    }
    const key = `${matchId}:${record.revision}:${omniscient ? 'all' : viewerId}`;
    if (!frameCache.has(key)) {
      const pending = (async () => {
        const replay = await callRuntime({
          type: 'replay_frames',
          rootSeed: record.rootSeed,
          canonicalHistory: record.canonicalHistory,
          viewerId,
          omniscient,
        });
        if (!replay?.ok || replay.frames.length !== record.steps.length + 1) {
          throw new MatchArchiveError(422, 'replay_failed',
            `Archived match could not be replayed: ${replay?.error ?? 'step count differs'}`);
        }
        if (alternate && replay.frames.at(-1).gamedatas.gamestate.name !== 'gameEnd') {
          throw new MatchArchiveError(403, 'match_in_progress', 'Alternate views require a finished match');
        }
        // The frames must end at exactly the table that was saved; otherwise
        // the rules changed since the match was played and the replay would
        // show a different game.
        const final = await callRuntime({
          type: 'replay',
          rootSeed: record.rootSeed,
          canonicalHistory: record.canonicalHistory,
          viewerId: record.humanSeat + 1,
          rulesOnly: true,
        });
        if (!final?.ok || !sameJson(final.snapshot, record.session.snapshot)) {
          throw new MatchArchiveError(422, 'replay_mismatch',
            'Archived match no longer replays to the saved table; the rules may have changed since it was played');
        }
        return {
          ok: true,
          match: summary(record),
          viewerId: replay.viewerId,
          viewHtml: replay.viewHtml,
          frames: replay.frames.map((frame, index) => ({
            step: index,
            actor: index === 0 ? null : record.steps[index - 1].actor,
            archivedAt: index === 0 ? record.createdAt : record.steps[index - 1].archivedAt,
            activePlayerId: frame.activePlayerId,
            humanActions: frame.humanActions,
            gamedatas: omniscient ? revealBoard(frame) : frame.gamedatas,
            ...(omniscient ? { hiddenDecks: frame.hiddenDecks } : {}),
            notifications: frame.notifications,
          })),
        };
      })();
      frameCache.set(key, pending);
      pending.catch(() => frameCache.delete(key));
      while (frameCache.size > 8) frameCache.delete(frameCache.keys().next().value);
    }
    return frameCache.get(key);
  }

  return { directory: matchesDirectory, save, undo, list, get, frames };
}
