export const aiSessionStorageKey = 'sevenwondersduel.localAiSession.v1';

export const sessionContracts = Object.freeze({
  gameActionRegistryVersion: 1,
  gameActionRegistrySha256: '9bc81570c4362c352d2e6a39c7174bdbfc3b0b2d5213cdcaec062fcc388751f3',
  chanceScopeRegistryVersion: 1,
  chanceScopeRegistrySha256: 'ce6e5b115bac55781672c828b8bea4f800a7907068d3253827f4ab7749ed89b0',
});

export const greedyPolicy = Object.freeze({
  id: 'greedy:v1',
  policyId: '11771134370497660197',
  policyHash: 'a35b785804e78525',
});

export const uniformPolicy = Object.freeze({
  id: 'uniform',
  policyId: '6146931107734637825',
  policyHash: '554e49464f524d01',
});

export const defaultPpoPolicyPath =
  'artifacts/ppo/4a-main/checkpoints/update-002017/policy.ts';

export const ppo50mPolicy = Object.freeze({
  id: 'ppo-50m',
  policyId: '1113273750196487997',
  policyHash: '8b0103133257cd30774f1bd6cd6202018067aa2c892d83d56624a7a3d058f809',
  runnerToken: defaultPpoPolicyPath,
});

export const oneStepPolicy = Object.freeze({
  id: 'one_step:v1',
  policyId: '8575514777655236622',
  policyHash: '770259415840d80e',
});

// S1 selection winner, identical to tools/ai/ladder/opponents.py tuned_opponent("s1").
export const tunedGreedyS1Policy = Object.freeze({
  id: 'greedy-tuned:v1:67,8000,6873,4,370,408,2022,2060,233,1,8000',
  policyId: '16891602072339161648',
  policyHash: 'ea6b0696d9072230',
});

export const strategistPolicy = Object.freeze({
  id: 'strategist:v1',
  policyId: '9426391285612411868',
  policyHash: '82d144ee5cc3fbdc',
});

// ISMCTS L0–L3 are not offered: their development stopped on 2026-07-25
// without beating OneStep (docs/specs/ai-training, 04c r27).

// Formal S2 update 602. The TorchScript export is not byte-reproducible, so
// the policy hash is the SHA-256 of the read-only source checkpoint. The
// server only serves an actor whose export manifest names this checkpoint and
// whose own SHA-256 matches that manifest. The policy ID is the ladder's
// candidate sampling stream, so the same input samples the same legal action.
export const s2Update602SourceSha256 =
  '2b848e9e5a6e69c9630a1a00e96349dae742838f65ef86fefeb690861a812f6b';
export const defaultS2Update602ActorPath =
  'artifacts/local-play/models/s2-602/actor-00602.ts';

export const s2Update602Policy = Object.freeze({
  id: 's2-602',
  policyId: '2026121601',
  policyHash: s2Update602SourceSha256,
  runnerToken: defaultS2Update602ActorPath,
  logits: true,
});

// Formal S2 update 704, where S2 passed its Development acceptance. It is
// served from the training run's own TorchScript export, unchanged, so the
// policy hash is that file's SHA-256 (artifacts/restart-s2/milestone.sha256).
// Its acceptance evaluation sampled on the same ladder candidate stream as 602.
export const s2Update704ActorSha256 =
  '3ca8d6fe1d4010a77531729afcba5183f9b0db73f8163f321f26742384ded07b';
export const defaultS2Update704ActorPath =
  'artifacts/local-play/models/s2-704/actor-00704.ts';

export const s2Update704Policy = Object.freeze({
  id: 's2-704',
  policyId: '2026121601',
  policyHash: s2Update704ActorSha256,
  runnerToken: defaultS2Update704ActorPath,
  logits: true,
});

export const aiPolicies = Object.freeze([
  uniformPolicy,
  greedyPolicy,
  tunedGreedyS1Policy,
  oneStepPolicy,
  strategistPolicy,
  s2Update602Policy,
  s2Update704Policy,
  ppo50mPolicy,
]);

const fastTimeoutMs = 30_000;
const searchTimeoutMs = 300_000;

// Display names and service limits. They are not part of the session contract.
export const policyCatalog = Object.freeze({
  uniform: { label: 'Random', timeoutMs: fastTimeoutMs },
  'greedy:v1': { label: 'Greedy', timeoutMs: fastTimeoutMs },
  [tunedGreedyS1Policy.id]: { label: 'TunedGreedy (S1)', timeoutMs: fastTimeoutMs },
  'one_step:v1': { label: 'OneStep', timeoutMs: fastTimeoutMs },
  'strategist:v1': { label: 'Strategist v8', timeoutMs: searchTimeoutMs },
  's2-602': { label: 'S2 update 602', timeoutMs: fastTimeoutMs },
  's2-704': { label: 'S2 update 704', timeoutMs: fastTimeoutMs },
  'ppo-50m': { label: '50M PPO (legacy)', timeoutMs: fastTimeoutMs },
});

export function policyLabel(policy) {
  return policyCatalog[policy?.id]?.label ?? policy?.id ?? 'AI';
}

export function policyTimeoutMs(policy) {
  return policyCatalog[policy?.id]?.timeoutMs ?? fastTimeoutMs;
}

const envelopeKeys = [
  'ai',
  'canonicalHistory',
  'contracts',
  'humanSeat',
  'nextAiDecisionIndex',
  'revision',
  'rootSeed',
  'schemaVersion',
  'sessionId',
  'snapshot',
  'snapshotVersion',
];

function isObject(value) {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

function hasExactKeys(value, keys) {
  return isObject(value)
    && Object.keys(value).sort().join('\0') === [...keys].sort().join('\0');
}

function sameContract(value, expected) {
  return hasExactKeys(value, Object.keys(expected))
    && Object.entries(expected).every(([key, expectedValue]) => value[key] === expectedValue);
}

export function policyContract(policy) {
  return {
    id: policy?.id,
    policyId: policy?.policyId,
    policyHash: policy?.policyHash,
  };
}

export function parseAiSession(serialized, { policies = aiPolicies } = {}) {
  let session;
  try {
    if (typeof serialized !== 'string') throw new TypeError();
    session = JSON.parse(serialized);
  } catch {
    throw new TypeError('Stored AI session is not valid JSON');
  }
  const policy = policies.find(candidate => sameContract(session?.ai, policyContract(candidate)));
  const chance = session?.snapshot?.chance;
  const expectedRevision = Array.isArray(session?.canonicalHistory)
    ? session.canonicalHistory.filter(action => typeof action === 'string'
      && !action.startsWith('choose_payment_symbol(')).length
    : -1;
  const valid = hasExactKeys(session, envelopeKeys)
    && session.schemaVersion === 1
    && typeof session.sessionId === 'string'
    && session.sessionId.length > 0
    && Number.isSafeInteger(session.revision)
    && session.revision >= 0
    && session.snapshotVersion === 1
    && sameContract(session.contracts, sessionContracts)
    && Boolean(policy)
    && typeof session.ai.policyId === 'string'
    && /^(0|[1-9][0-9]*)$/.test(session.ai.policyId)
    && (session.humanSeat === 0 || session.humanSeat === 1)
    && Number.isInteger(session.rootSeed)
    && session.rootSeed >= 1
    && session.rootSeed <= 2147483646
    && Number.isSafeInteger(session.nextAiDecisionIndex)
    && session.nextAiDecisionIndex >= 0
    && Array.isArray(session.canonicalHistory)
    && session.canonicalHistory.every(action => typeof action === 'string' && action.length > 0)
    && session.revision === expectedRevision
    && session.nextAiDecisionIndex <= session.canonicalHistory.length
    && isObject(session.snapshot)
    && Number.isInteger(session.snapshot.stateId)
    && (session.snapshot.activePlayerId === 1 || session.snapshot.activePlayerId === 2)
    && isObject(chance)
    && chance.mode === 'record'
    && Array.isArray(chance.tape)
    && Number.isSafeInteger(chance.cursor)
    && chance.cursor === chance.tape.length
    && Array.isArray(chance.invocations)
    && chance.invocations.every(value => Number.isSafeInteger(value) && value >= 0);
  if (!valid) throw new TypeError('Stored AI session does not match the v1 contract');
  return session;
}

export function drawHumanSeat(random = globalThis.crypto) {
  return random.getRandomValues(new Uint32Array(1))[0] & 1;
}

export function drawRootSeed(random = globalThis.crypto) {
  return random.getRandomValues(new Uint32Array(1))[0] % 2147483646 + 1;
}

export function createRandomId(random = globalThis.crypto) {
  if (typeof random.randomUUID === 'function') return random.randomUUID();
  const bytes = random.getRandomValues(new Uint8Array(16));
  bytes[6] = (bytes[6] & 0x0f) | 0x40;
  bytes[8] = (bytes[8] & 0x3f) | 0x80;
  const hex = Array.from(bytes, byte => byte.toString(16).padStart(2, '0')).join('');
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`;
}

export function createAiSession({
  snapshot,
  humanSeat,
  rootSeed,
  sessionId = createRandomId(),
  ai = greedyPolicy,
}) {
  if (!snapshot || (humanSeat !== 0 && humanSeat !== 1)) {
    throw new TypeError('AI session requires a snapshot and human seat');
  }
  if (!Number.isInteger(rootSeed) || rootSeed < 1 || rootSeed > 2147483646) {
    throw new RangeError('AI session root seed is out of range');
  }
  return {
    schemaVersion: 1,
    sessionId,
    revision: 0,
    snapshotVersion: 1,
    contracts: sessionContracts,
    ai: policyContract(ai),
    humanSeat,
    rootSeed,
    nextAiDecisionIndex: 0,
    canonicalHistory: [],
    snapshot,
  };
}

export function createAiActionRequest(session, requestId = createRandomId()) {
  const chance = session.snapshot.chance;
  return {
    policy: session.ai,
    request: {
      request_id: requestId,
      game_action_registry_version: session.contracts.gameActionRegistryVersion,
      game_action_registry_sha256: session.contracts.gameActionRegistrySha256,
      chance_scope_registry_version: session.contracts.chanceScopeRegistryVersion,
      chance_scope_registry_sha256: session.contracts.chanceScopeRegistrySha256,
      root_seed: session.rootSeed,
      ai_seat: 1 - session.humanSeat,
      decision_index: session.nextAiDecisionIndex,
      chance_tape: chance.tape.slice(0, chance.cursor),
      history: [...session.canonicalHistory],
    },
  };
}

export function createAiReplayValidationRequest(
  session,
  requestId = createRandomId(),
) {
  const payload = createAiActionRequest(session, requestId);
  payload.request.validate_only = true;
  return payload;
}

export function advanceAiSession(session, { snapshot, canonicalActions, aiDecisions = 0 }) {
  return {
    ...session,
    revision: session.revision + 1,
    nextAiDecisionIndex: session.nextAiDecisionIndex + aiDecisions,
    canonicalHistory: [...session.canonicalHistory, ...canonicalActions],
    snapshot,
  };
}
