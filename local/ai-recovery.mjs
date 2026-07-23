import {
  createAiReplayValidationRequest,
  parseAiSession,
} from './ai-session.mjs';

function sameValue(left, right) {
  if (left === right) return true;
  if (Array.isArray(left) || Array.isArray(right)) {
    return Array.isArray(left)
      && Array.isArray(right)
      && left.length === right.length
      && left.every((value, index) => sameValue(value, right[index]));
  }
  if (left === null || right === null
      || typeof left !== 'object' || typeof right !== 'object') return false;
  const leftKeys = Object.keys(left).sort();
  const rightKeys = Object.keys(right).sort();
  return leftKeys.length === rightKeys.length
    && leftKeys.every((key, index) => key === rightKeys[index]
      && sameValue(left[key], right[key]));
}

export async function recoverAiSession({
  serialized,
  callRuntime,
  callAi,
  createRequestId = () => globalThis.crypto.randomUUID(),
  policies,
}) {
  try {
    const session = parseAiSession(serialized, policies ? { policies } : undefined);
    const viewerId = session.humanSeat + 1;
    const view = await callRuntime({
      type: 'replay',
      rootSeed: session.rootSeed,
      canonicalHistory: session.canonicalHistory,
      viewerId,
    });
    if (!view?.ok || Number(view.gamedatas?.me_id) !== viewerId
        || !sameValue(view.snapshot, session.snapshot)) {
      throw new Error(view?.error || 'PHP replay does not match the stored snapshot or fixed viewer');
    }
    const requestId = createRequestId();
    const replay = await callAi(createAiReplayValidationRequest(session, requestId));
    if (!replay?.ok) throw new Error(replay?.error?.message || 'C++ replay failed');
    const terminal = view.gamedatas?.gamestate?.name === 'gameEnd';
    const expectedActor = terminal ? null : session.snapshot.activePlayerId - 1;
    const validation = replay.validation;
    if (replay.request_id !== requestId
        || replay.policy_id !== session.ai.policyId
        || replay.policy_hash !== session.ai.policyHash
        || validation?.terminal !== terminal
        || validation?.actor !== expectedActor
        || validation?.ai_decision_count !== session.nextAiDecisionIndex
        || validation?.history_size !== session.canonicalHistory.length
        || validation?.chance_cursor !== session.snapshot.chance.cursor) {
      throw new Error('C++ replay result does not match the stored envelope');
    }
    return {
      session,
      view,
      terminal,
      actor: validation.actor,
      shouldPlayAi: !terminal && validation.actor !== session.humanSeat,
    };
  } catch (error) {
    throw new Error(`Could not recover stored AI session: ${error.message}`);
  }
}
