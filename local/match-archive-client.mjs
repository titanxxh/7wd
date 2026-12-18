// Browser side of the automatic match archive.
//
// Each committed session envelope is first written to a localStorage outbox,
// then sent to the server. The outbox entry is removed only after the server
// confirms that revision, so a failed request, a refresh, a closed tab or a
// new match never silently drops an unsaved step. Transient failures retry
// with backoff, and one match that keeps failing does not hold back the
// others. A stale save (its history is already in the archive) is dropped; a
// conflicting or rejected save stays in the outbox and is reported. A new
// save never overwrites an unsaved copy of the same match whose moves it does
// not contain: that copy is first kept under a new match ID. When
// localStorage is full the save is still sent from memory and reported as not
// kept locally.
import { createRandomId } from './ai-session.mjs';

export const matchOutboxStorageKey = 'sevenwondersduel.localMatchOutbox.v1';

const retryDelaysMs = [1000, 2000, 5000, 10000, 30000];

export function historyExtends(prefix, history) {
  return Array.isArray(prefix) && Array.isArray(history)
    && prefix.length <= history.length
    && prefix.every((action, index) => action === history[index]);
}

export function createMatchArchiveClient({
  storage = globalThis.localStorage,
  fetchImpl = (...args) => globalThis.fetch(...args),
  onStatus = () => {},
  schedule = (callback, delayMs) => setTimeout(callback, delayMs),
  createId = () => createRandomId(),
} = {}) {
  const states = new Map();
  // Saves that could not be written to localStorage (for example, quota
  // exceeded). They are still sent, but do not survive a reload.
  const volatile = new Map();
  let flushing = false;
  let retryTimer = null;
  let retryIndex = 0;

  function readStoredOutbox() {
    try {
      const value = JSON.parse(storage?.getItem(matchOutboxStorageKey) ?? '{}');
      return value && typeof value === 'object' && !Array.isArray(value) ? value : {};
    } catch {
      return {};
    }
  }

  function readOutbox() {
    const outbox = readStoredOutbox();
    for (const [matchId, session] of volatile) {
      if (!outbox[matchId] || outbox[matchId].revision < session.revision) outbox[matchId] = session;
    }
    return outbox;
  }

  function writeStoredOutbox(outbox) {
    try {
      storage?.setItem(matchOutboxStorageKey, JSON.stringify(outbox));
      return true;
    } catch {
      return false;
    }
  }

  function report(matchId, status) {
    const localCopy = !volatile.has(matchId);
    const next = localCopy ? status : { ...status, localCopy: false };
    states.set(matchId, next);
    onStatus({ matchId, ...next });
  }

  // Write one session into the outbox, falling back to memory.
  function store(session) {
    const outbox = readStoredOutbox();
    outbox[session.sessionId] = session;
    if (writeStoredOutbox(outbox)) {
      volatile.delete(session.sessionId);
    } else {
      volatile.set(session.sessionId, session);
    }
  }

  // The newest unsaved copy of one match, or null.
  function unsaved(matchId) {
    return readOutbox()[matchId] ?? null;
  }

  // Move the unsaved copy of a match to a new match ID so that nothing can
  // overwrite it, and return the new copy.
  function keepAsNew(matchId) {
    const copy = unsaved(matchId);
    if (!copy) return null;
    const kept = { ...copy, sessionId: createId() };
    store(kept);
    discard(matchId);
    report(kept.sessionId, { state: 'saving', revision: kept.revision });
    return kept;
  }

  function enqueue(session) {
    const existing = unsaved(session.sessionId);
    if (existing && !historyExtends(existing.canonicalHistory, session.canonicalHistory)
        && !historyExtends(session.canonicalHistory, existing.canonicalHistory)) {
      // Two lines of the same match. Keep the unsaved one as its own match
      // instead of dropping its moves.
      const kept = keepAsNew(session.sessionId);
      report(session.sessionId, {
        state: 'forked',
        revision: session.revision,
        forkedMatchId: kept.sessionId,
        message: `Unsaved moves of this match (step ${kept.revision}) were kept as match ${kept.sessionId}`,
      });
      store(session);
    } else if (!existing || existing.revision <= session.revision) {
      store(session);
    }
    report(session.sessionId, { state: 'saving', revision: session.revision });
    return flush();
  }

  function settle(matchId, revision) {
    const outbox = readStoredOutbox();
    if (outbox[matchId] && outbox[matchId].revision <= revision) {
      delete outbox[matchId];
      writeStoredOutbox(outbox);
    }
    if (volatile.get(matchId)?.revision <= revision) volatile.delete(matchId);
  }

  // Forget every unsaved copy of one match. Used after the browser saved its
  // diverging moves under a new match ID.
  function discard(matchId) {
    const outbox = readStoredOutbox();
    if (outbox[matchId]) {
      delete outbox[matchId];
      writeStoredOutbox(outbox);
    }
    volatile.delete(matchId);
    states.delete(matchId);
  }

  async function send(session) {
    let response;
    try {
      response = await fetchImpl(`/local/matches/${session.sessionId}`, {
        method: 'PUT',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ session }),
      });
    } catch (error) {
      return { retry: true, message: error.message };
    }
    let body = null;
    try {
      body = await response.json();
    } catch {
    }
    if (response.ok && body?.ok) return { ok: true, summary: body.summary };
    const code = body?.error?.code ?? `http_${response.status}`;
    const message = body?.error?.message ?? `Archive returned HTTP ${response.status}`;
    return { retry: response.status >= 500 || response.status === 429, code, message, body };
  }

  async function flush() {
    if (flushing) return;
    flushing = true;
    clearTimeout(retryTimer);
    retryTimer = null;
    let retryNeeded = false;
    const failedThisPass = new Set();
    try {
      for (;;) {
        const outbox = readOutbox();
        const blocked = id => failedThisPass.has(id)
          || (['conflict', 'rejected'].includes(states.get(id)?.state)
            && states.get(id)?.revision === outbox[id]?.revision);
        const next = Object.values(outbox).find(session => !blocked(session.sessionId));
        if (!next) break;
        report(next.sessionId, { state: 'saving', revision: next.revision });
        const result = await send(next);
        if (result.ok) {
          settle(next.sessionId, next.revision);
          retryIndex = 0;
          report(next.sessionId, {
            state: 'saved',
            revision: result.summary?.revision ?? next.revision,
            status: result.summary?.status,
          });
          continue;
        }
        if (result.retry) {
          report(next.sessionId, { state: 'retrying', revision: next.revision, message: result.message });
          failedThisPass.add(next.sessionId);
          retryNeeded = true;
          continue;
        }
        if (result.code === 'stale_revision') {
          // The archive holds this history and more, so this older copy adds
          // nothing and can be dropped.
          settle(next.sessionId, next.revision);
          report(next.sessionId, {
            state: 'stale',
            revision: next.revision,
            message: result.message,
            storedRevision: result.body?.error?.storedRevision,
          });
          continue;
        }
        report(next.sessionId, {
          state: result.code === 'conflict' ? 'conflict' : 'rejected',
          revision: next.revision,
          message: result.message,
          storedRevision: result.body?.error?.storedRevision,
        });
      }
    } finally {
      flushing = false;
    }
    if (retryNeeded) {
      const delay = retryDelaysMs[Math.min(retryIndex, retryDelaysMs.length - 1)];
      retryIndex += 1;
      retryTimer = schedule(() => {
        retryTimer = null;
        flush();
      }, delay);
    }
  }

  return {
    save: enqueue,
    flush,
    discard,
    keepAsNew,
    unsaved,
    pending: () => Object.keys(readOutbox()),
    status: matchId => states.get(matchId) ?? null,
  };
}
