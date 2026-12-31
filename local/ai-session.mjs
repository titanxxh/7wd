export const aiSessionStorageKey = 'sevenwondersduel.localAiSession.v1';

export const sessionContracts = Object.freeze({
  gameActionRegistryVersion: 1,
  gameActionRegistrySha256: '9bc81570c4362c352d2e6a39c7174bdbfc3b0b2d5213cdcaec062fcc388751f3',
  chanceScopeRegistryVersion: 1,
  chanceScopeRegistrySha256: 'ce6e5b115bac55781672c828b8bea4f800a7907068d3253827f4ab7749ed89b0',
});

export const greedyPolicy = Object.freeze({
  id: 'greedy:v1',
  policyId: '7032185981609626786',
  policyHash: '619757e46452cca2',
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
  policyId: '717146317535304579',
  policyHash: '09f3d0c6b4abdb83',
});

// S1 selection winner, identical to tools/ai/ladder/opponents.py tuned_opponent("s1").
export const tunedGreedyS1Policy = Object.freeze({
  id: 'greedy-tuned:v1:67,8000,6873,4,370,408,2022,2060,233,1,8000',
  policyId: '694236439950804463',
  policyHash: '09a26c5d296645ef',
});

export const strategistPolicy = Object.freeze({
  id: 'strategist:v1',
  policyId: '11255345130337722185',
  policyHash: '9c3304c33e33df49',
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

// V2 u81, the Phase 3b-2 champion: one pinned checkpoint, three opponents. The
// policy hash is that file's SHA-256; the ID and policy ID tell G32 search, G64
// search and bare sampling apart, so an archived match names the one it played. `search`
// selects local/v2/serve.py, which runs on the CPU only.
export const v2U81CheckpointSha256 =
  'c1550aae4d2733662169866e3347f36e6a0a805b480aab6a9e5b8d9ea9b143f8';
export const defaultV2U81CheckpointPath =
  'artifacts/local-play/models/v2-u81/state.pt';

export const v2U81G32Policy = Object.freeze({
  id: 'v2-u81-g32',
  policyId: '2026121632',
  policyHash: v2U81CheckpointSha256,
  runnerToken: defaultV2U81CheckpointPath,
  search: 'g32',
});

export const v2U81G64Policy = Object.freeze({
  id: 'v2-u81-g64',
  policyId: '2026121664',
  policyHash: v2U81CheckpointSha256,
  runnerToken: defaultV2U81CheckpointPath,
  search: 'g64',
});

export const v2U81BarePolicy = Object.freeze({
  id: 'v2-u81-bare',
  policyId: '2026121600',
  policyHash: v2U81CheckpointSha256,
  runnerToken: defaultV2U81CheckpointPath,
  search: 'bare',
});

// V2 J4 u20, the Phase 3b-5-fix9 / 3b-5-eval9 promoted official champion
// (V2-96-Aux-GatedResV, T=4): one pinned checkpoint, three opponents served
// on CPU by local/v2/serve.py alongside V2 u81.
export const v2J4U20CheckpointSha256 =
  '192dcf39fd532b5ccf0a74f63575b2f5cf317c7d20c6f6eb296962507f34352d';
export const defaultV2J4U20CheckpointPath =
  'artifacts/local-play/models/v2-j4-u20/state.pt';

export const v2J4U20G64Policy = Object.freeze({
  id: 'v2-j4-u20-g64',
  policyId: '2026123064',
  policyHash: v2J4U20CheckpointSha256,
  runnerToken: defaultV2J4U20CheckpointPath,
  search: 'g64',
});

export const v2J4U20G32Policy = Object.freeze({
  id: 'v2-j4-u20-g32',
  policyId: '2026123032',
  policyHash: v2J4U20CheckpointSha256,
  runnerToken: defaultV2J4U20CheckpointPath,
  search: 'g32',
});

export const v2J4U20BarePolicy = Object.freeze({
  id: 'v2-j4-u20-bare',
  policyId: '2026123000',
  policyHash: v2J4U20CheckpointSha256,
  runnerToken: defaultV2J4U20CheckpointPath,
  search: 'bare',
});

export const defaultDinoSimulations = 100;
export const defaultDinoWorldCap = 32;
export const maxDinoSimulations = 1000;

// SHA-256 of the main network bytes followed by the belief network bytes.
export const dinoBoardExpertPolicy = Object.freeze({
  id: 'dinoboard-expert',
  policyId: '2026122801',
  policyHash: 'fc3011e2283084993697c7f7bad60a644316fcc30a2380571b707fef3cf1327f',
  runnerToken: 'artifacts/local-play/models/dinoboard',
});

export const aiPolicies = Object.freeze([
  uniformPolicy,
  greedyPolicy,
  tunedGreedyS1Policy,
  oneStepPolicy,
  strategistPolicy,
  s2Update602Policy,
  s2Update704Policy,
  v2U81G64Policy,
  v2U81G32Policy,
  v2U81BarePolicy,
  v2J4U20G64Policy,
  v2J4U20G32Policy,
  v2J4U20BarePolicy,
  dinoBoardExpertPolicy,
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
  'strategist:v1': { label: 'Strategist v12', timeoutMs: searchTimeoutMs },
  's2-602': { label: 'S2 update 602', timeoutMs: fastTimeoutMs },
  's2-704': { label: 'S2 update 704', timeoutMs: fastTimeoutMs },
  'v2-u81-g64': { label: 'V2 u81 (G64)', timeoutMs: fastTimeoutMs },
  'v2-u81-g32': { label: 'V2 u81 (G32)', timeoutMs: fastTimeoutMs },
  'v2-u81-bare': { label: 'V2 u81 (Bare)', timeoutMs: fastTimeoutMs },
  'v2-j4-u20-g64': { label: 'V2 J4 u20 (G64)', timeoutMs: fastTimeoutMs },
  'v2-j4-u20-g32': { label: 'V2 J4 u20 (G32)', timeoutMs: fastTimeoutMs },
  'v2-j4-u20-bare': { label: 'V2 J4 u20 (Bare)', timeoutMs: fastTimeoutMs },
  'dinoboard-expert': { label: 'DinoBoard 专家', timeoutMs: 60_000 },
  'ppo-50m': { label: '50M PPO (legacy)', timeoutMs: fastTimeoutMs },
});

export function policyLabel(policy) {
  const label = policyCatalog[policy?.id]?.label ?? policy?.id ?? 'AI';
  if (policy?.id !== dinoBoardExpertPolicy.id) return label;
  const parts = [label];
  if (policy.simulations !== undefined) parts.push(`${policy.simulations} 次`);
  if (policy.worldCap !== undefined) parts.push(policy.worldCap === 0 ? '采样不限' : `${policy.worldCap} 组`);
  return parts.join(' · ');
}

export function policyTimeoutMs(policy) {
  if (policy?.id === dinoBoardExpertPolicy.id && policy.simulations > defaultDinoSimulations) {
    return searchTimeoutMs;
  }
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

function validBudget({ id, simulations, worldCap }) {
  if (simulations === undefined && worldCap === undefined) return true;
  return id === dinoBoardExpertPolicy.id
    && (simulations === undefined
      || (Number.isInteger(simulations) && simulations >= 1 && simulations <= maxDinoSimulations))
    && (worldCap === undefined
      || (Number.isInteger(worldCap) && worldCap >= 0 && worldCap <= maxDinoSimulations));
}

export function policyContract(policy) {
  if (policy && !validBudget(policy)) {
    throw new RangeError('Invalid DinoBoard search budget');
  }
  return {
    id: policy?.id,
    policyId: policy?.policyId,
    policyHash: policy?.policyHash,
    ...(policy?.simulations === undefined ? {} : { simulations: policy.simulations }),
    ...(policy?.worldCap === undefined ? {} : { worldCap: policy.worldCap }),
  };
}

// Keep legacy archives intact. Only apply missing defaults for the worker.
export function resolveSessionPolicy(identity, policies = aiPolicies) {
  if (!isObject(identity) || !validBudget(identity)) return null;
  const policy = policies.find(candidate => candidate.id === identity.id);
  if (!policy) return null;
  const resolved = { ...policy };
  if (identity.simulations !== undefined) resolved.simulations = identity.simulations;
  if (identity.worldCap !== undefined) resolved.worldCap = identity.worldCap;
  return sameContract(identity, policyContract(resolved)) ? resolved : null;
}

export function matchesPolicyResponse(ai, response) {
  return response.policy_id === ai.policyId && response.policy_hash === ai.policyHash
    && (ai.id !== dinoBoardExpertPolicy.id
      || (response.simulations === (ai.simulations ?? defaultDinoSimulations)
        && response.world_cap === (ai.worldCap ?? defaultDinoWorldCap)));
}

export function parseAiSession(serialized, { policies = aiPolicies } = {}) {
  let session;
  try {
    if (typeof serialized !== 'string') throw new TypeError();
    session = JSON.parse(serialized);
  } catch {
    throw new TypeError('Stored AI session is not valid JSON');
  }
  const policy = resolveSessionPolicy(session?.ai, policies);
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
