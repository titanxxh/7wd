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

export const aiPolicies = Object.freeze([
  uniformPolicy,
  ppo50mPolicy,
  greedyPolicy,
  oneStepPolicy,
]);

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
