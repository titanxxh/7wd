import { execFile, spawn } from 'node:child_process';
import { promisify } from 'node:util';
import { createHash } from 'node:crypto';
import { constants, createReadStream } from 'node:fs';
import { access, readdir, readFile, stat } from 'node:fs/promises';
import { gzipSync } from 'node:zlib';
import http from 'node:http';
import { networkInterfaces } from 'node:os';
import { extname, join, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

import {
  aiPolicies,
  defaultDinoSimulations,
  defaultDinoWorldCap,
  defaultPpoPolicyPath,
  defaultS2Update602ActorPath,
  defaultS2Update704ActorPath,
  defaultV2J4U20CheckpointPath,
  defaultV2U81CheckpointPath,
  dinoBoardExpertPolicy,
  matchesPolicyResponse,
  policyContract,
  policyLabel,
  policyTimeoutMs,
  resolveSessionPolicy,
  ppo50mPolicy,
  s2Update602Policy,
  s2Update602SourceSha256,
  s2Update704ActorSha256,
  s2Update704Policy,
  v2J4U20CheckpointSha256,
  v2U81CheckpointSha256,
} from './ai-session.mjs';
import { AiWorker, AiWorkerError } from './ai-worker.mjs';
import { createMatchArchive, MatchArchiveError } from './match-archive.mjs';

const projectRoot = resolve(fileURLToPath(new URL('../', import.meta.url)));
export const phpRuntimeBodyLimit = 1024 * 1024;
const defaultRuntimeTimeoutMs = 15000;
// What each searching V2 mode runs (kVariants in local/v2/native/module.cc).
const v2Searches = {
  g32: { budget: 32, kmax: 8, depth: 7, reply: 'on', cScale: 0.45 },
  g64: { budget: 64, kmax: 8, depth: 9, reply: 'on', cScale: 0.45 },
};
const v2Checkpoints = {
  [v2U81CheckpointSha256]: {
    name: 'V2 u81',
    service: 'v2-u81-install',
    installer: 'local/docker/install_v2_u81.py',
    envPath: 'V2_U81_CHECKPOINT',
    sourceEnv: 'V2_U81_SOURCE_ROOT, V2_U81_SOURCE',
    identity: { update: 81 },
  },
  [v2J4U20CheckpointSha256]: {
    name: 'V2 J4 u20',
    service: 'v2-j4-u20-install',
    installer: 'local/docker/install_v2_j4_u20.py',
    envPath: 'V2_J4_U20_CHECKPOINT',
    sourceEnv: 'V2_J4_U20_SOURCE_ROOT, V2_J4_U20_SOURCE',
    identity: { update: 20, arm: 'J4', gateT: 4 },
  },
};
const dinoModelSha256 = '60372b9aa570ec64185eae490e19f6e9106186f9f4c7ab619c3aa77de60a2b50';
const dinoBeliefSha256 = '52fee9a324c0e6c7540f9218300a7830e8ee9b0c276cf2d189f72c3083ea381d';
const defaultRuntimeConcurrencyLimit = 4;
const contentTypes = {
  '.css': 'text/css; charset=utf-8',
  '.gif': 'image/gif',
  '.html': 'text/html; charset=utf-8',
  '.jpeg': 'image/jpeg',
  '.jpg': 'image/jpeg',
  '.js': 'text/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.png': 'image/png',
  '.svg': 'image/svg+xml',
  '.webp': 'image/webp',
  '.woff': 'font/woff',
  '.woff2': 'font/woff2',
};

export function resolveListenOptions({ env = process.env, interfaces = networkInterfaces() } = {}) {
  const eth0 = (interfaces.eth0 || []).find(entry =>
    (entry.family === 'IPv4' || entry.family === 4) && entry.internal !== true && entry.address
  );
  return {
    host: env.HOST || eth0?.address || '0.0.0.0',
    port: Number(env.PORT || 5101),
  };
}

function requestPath(requestTarget) {
  try {
    return decodeURIComponent(requestTarget.split('?', 1)[0]).replaceAll('\\', '/');
  } catch {
    return null;
  }
}

export function isPhpRuntimePath(requestTarget) {
  return requestPath(requestTarget) === '/local/php-runtime';
}

export function isAiPoliciesPath(requestTarget) {
  return requestPath(requestTarget) === '/local/ai-policies';
}

export function isAiActionPath(requestTarget) {
  return requestPath(requestTarget) === '/local/ai-action';
}

// The export writes its manifest and status next to the actor with Python's
// Path.with_suffix, which replaces the last suffix whatever it is.
export function actorSidecarPath(actorPath, suffix) {
  const slash = actorPath.lastIndexOf('/');
  const dot = actorPath.lastIndexOf('.');
  return (dot > slash + 1 ? actorPath.slice(0, dot) : actorPath) + suffix;
}

export function matchArchiveRoute(requestTarget) {
  const pathname = requestPath(requestTarget);
  if (pathname === '/local/matches') return { kind: 'list' };
  const match = pathname?.match(/^\/local\/matches\/([0-9a-f-]{36})(?:\/(replay|export|undo))?$/);
  if (!match) return null;
  return { kind: match[2] ?? 'record', matchId: match[1] };
}

export function replayTableId(requestTarget) {
  const match = requestPath(requestTarget)?.match(/^\/local\/replays\/(\d{1,12})\.json$/);
  return match ? match[1] : null;
}

export function resolveStaticPath(requestTarget) {
  const pathname = requestPath(requestTarget);
  if (pathname === null || pathname.includes('\0') || pathname.split('/').includes('..')) {
    return null;
  }

  const localAsset = pathname.startsWith('/local/')
    && !pathname.startsWith('/local/php/')
    && !pathname.endsWith('.test.mjs');
  const productionAsset = pathname === '/sevenwondersduel.js'
    || pathname === '/sevenwondersduel.css'
    || pathname.startsWith('/modules/js/')
    || pathname.startsWith('/img/');
  if (!localAsset && !productionAsset) {
    return null;
  }

  const relativePath = pathname === '/local/'
    ? 'local/index.html'
    : pathname.replace(/^\/+/, '');
  const extension = extname(relativePath).toLowerCase();
  if (extension === '.php' || (localAsset && !Object.hasOwn(contentTypes, extension))) {
    return null;
  }

  const absolutePath = resolve(projectRoot, relativePath);
  return absolutePath === projectRoot || absolutePath.startsWith(`${projectRoot}${sep}`)
    ? absolutePath
    : null;
}

function send(response, status, body, headers = {}) {
  response.writeHead(status, { 'cache-control': 'no-store', ...headers });
  response.end(body);
}

async function readStaticFile(filePath) {
  try {
    return await readFile(filePath);
  } catch (error) {
    if (filePath !== resolve(projectRoot, 'sevenwondersduel.css') || error.code !== 'ENOENT') {
      throw error;
    }
  }

  const cssDirectory = resolve(projectRoot, 'css');
  const names = (await readdir(cssDirectory)).filter(name => name.endsWith('.css')).sort();
  const files = await Promise.all(names.map(name => readFile(resolve(cssDirectory, name), 'utf8')));
  return Buffer.from(files.join('\n'));
}

function servePhpRuntime(request, response, { acquireRuntime, runtimeTimeoutMs }) {
  if (request.method !== 'POST') {
    send(response, 405, 'Method Not Allowed', { allow: 'POST' });
    return;
  }

  const rejectBody = () => {
    send(response, 413, JSON.stringify({ ok: false, error: 'PHP runtime request body is too large' }), {
      'content-type': 'application/json; charset=utf-8',
    });
  };
  const contentLength = Number(request.headers['content-length'] ?? 0);
  if (Number.isFinite(contentLength) && contentLength > phpRuntimeBodyLimit) {
    rejectBody();
    request.resume();
    return;
  }

  const chunks = [];
  let bytes = 0;
  let rejected = false;
  request.on('data', chunk => {
    if (rejected) return;
    bytes += chunk.length;
    if (bytes > phpRuntimeBodyLimit) {
      rejected = true;
      chunks.length = 0;
      rejectBody();
      return;
    }
    chunks.push(chunk);
  });
  request.on('error', error => {
    if (rejected || response.headersSent) return;
    send(response, 400, JSON.stringify({ ok: false, error: error.message }), {
      'content-type': 'application/json; charset=utf-8',
    });
  });
  request.on('end', () => {
    if (rejected || response.headersSent) return;
    const releaseRuntime = acquireRuntime();
    if (releaseRuntime === null) {
      send(response, 503, JSON.stringify({ ok: false, error: 'PHP runtime is busy' }), {
        'content-type': 'application/json; charset=utf-8',
      });
      return;
    }

    const child = spawn('php', ['local/php/BgaRuntime.php'], { cwd: projectRoot });
    let stdout = '';
    let stderr = '';
    let finished = false;
    let timer;
    const finish = (status, body) => {
      if (finished) return;
      finished = true;
      clearTimeout(timer);
      releaseRuntime();
      send(response, status, body, { 'content-type': 'application/json; charset=utf-8' });
    };
    timer = setTimeout(() => {
      child.kill('SIGKILL');
      finish(504, JSON.stringify({ ok: false, error: 'PHP runtime timed out' }));
    }, runtimeTimeoutMs);

    child.stdout.setEncoding('utf8');
    child.stderr.setEncoding('utf8');
    child.stdout.on('data', chunk => stdout += chunk);
    child.stderr.on('data', chunk => stderr += chunk);
    child.on('error', error => finish(500, JSON.stringify({ ok: false, error: error.message })));
    child.stdin.on('error', error => finish(500, JSON.stringify({ ok: false, error: error.message })));
    child.on('close', code => {
      if (code !== 0) {
        finish(500, JSON.stringify({
          ok: false,
          error: stderr.trim() || stdout.trim() || `PHP runtime exited with code ${code}`,
        }));
        return;
      }
      finish(200, stdout);
    });
    response.on('close', () => {
      if (finished) return;
      finished = true;
      clearTimeout(timer);
      releaseRuntime();
      child.kill();
    });
    child.stdin.end(Buffer.concat(chunks));
  });
}

async function readJsonBody(request) {
  const contentLength = Number(request.headers['content-length'] ?? 0);
  if (Number.isFinite(contentLength) && contentLength > phpRuntimeBodyLimit) {
    request.resume();
    throw new AiWorkerError('invalid_request', 'AI request body is too large');
  }
  const chunks = [];
  let bytes = 0;
  for await (const chunk of request) {
    bytes += chunk.length;
    if (bytes > phpRuntimeBodyLimit) {
      throw new AiWorkerError('invalid_request', 'AI request body is too large');
    }
    chunks.push(chunk);
  }
  try {
    return JSON.parse(Buffer.concat(chunks).toString('utf8'));
  } catch {
    throw new AiWorkerError('invalid_request', 'AI request body must be JSON');
  }
}

function sha256File(path) {
  return new Promise((resolveHash, rejectHash) => {
    const hash = createHash('sha256');
    const stream = createReadStream(path);
    stream.on('error', rejectHash);
    stream.on('data', chunk => hash.update(chunk));
    stream.on('end', () => resolveHash(hash.digest('hex')));
  });
}

// Archive requests use their own PHP processes: a save must not fail because
// the interactive runtime is momentarily busy.
export function callPhpRuntime(request, { timeoutMs = 60000 } = {}) {
  return new Promise((resolvePhp, rejectPhp) => {
    const child = spawn('php', ['local/php/BgaRuntime.php'], { cwd: projectRoot });
    const chunks = [];
    let stderr = '';
    const timer = setTimeout(() => {
      child.kill('SIGKILL');
      rejectPhp(new Error('PHP runtime timed out'));
    }, timeoutMs);
    child.stdout.on('data', chunk => chunks.push(chunk));
    child.stderr.setEncoding('utf8');
    child.stderr.on('data', chunk => stderr += chunk);
    child.on('error', error => {
      clearTimeout(timer);
      rejectPhp(error);
    });
    child.on('close', code => {
      clearTimeout(timer);
      const stdout = Buffer.concat(chunks).toString('utf8');
      if (code !== 0) {
        rejectPhp(new Error(stderr.trim() || stdout.trim() || `PHP runtime exited with code ${code}`));
        return;
      }
      try {
        resolvePhp(JSON.parse(stdout));
      } catch (error) {
        rejectPhp(new Error(`Invalid PHP runtime response: ${error.message}`));
      }
    });
    child.stdin.end(JSON.stringify(request));
  });
}

function sendJson(request, response, status, value, headers = {}) {
  let body = Buffer.from(JSON.stringify(value));
  const extra = { 'content-type': 'application/json; charset=utf-8', ...headers };
  if (body.length > 64 * 1024 && /\bgzip\b/.test(request.headers['accept-encoding'] ?? '')) {
    body = gzipSync(body);
    extra['content-encoding'] = 'gzip';
  }
  send(response, status, body, extra);
}

function serveMatchArchive(request, response, route, archive) {
  const fail = error => {
    const status = error instanceof MatchArchiveError ? error.status : 500;
    sendJson(request, response, status, {
      ok: false,
      error: {
        code: error instanceof MatchArchiveError ? error.code : 'archive_failed',
        message: error.message,
        ...(error.details ?? {}),
      },
    });
  };
  if (route.kind === 'record' && request.method === 'PUT') {
    readJsonBody(request)
      .catch(error => {
        throw new MatchArchiveError(400, 'invalid_request', error.message);
      })
      .then(body => archive.save(route.matchId, body))
      .then(result => sendJson(request, response, 200, result))
      .catch(fail);
    return;
  }
  if (route.kind === 'undo' && request.method === 'POST') {
    readJsonBody(request)
      .catch(error => {
        throw new MatchArchiveError(400, 'invalid_request', error.message);
      })
      .then(body => archive.undo(route.matchId, body))
      .then(result => sendJson(request, response, 200, result))
      .catch(fail);
    return;
  }
  if (route.kind === 'undo' || request.method !== 'GET') {
    const allow = { record: 'GET, PUT', undo: 'POST' }[route.kind] ?? 'GET';
    send(response, 405, 'Method Not Allowed', { allow });
    return;
  }
  const task = route.kind === 'list'
    ? archive.list().then(result => ({ ok: true, ...result }))
    : route.kind === 'replay'
      ? archive.frames(route.matchId, new URL(request.url, 'http://localhost').searchParams.get('view'))
      : archive.get(route.matchId);
  task.then(result => {
    if (route.kind === 'export') {
      sendJson(request, response, 200, result, {
        'content-disposition': `attachment; filename="seven-wonders-duel-${route.matchId}.json"`,
      });
      return;
    }
    sendJson(request, response, 200, route.kind === 'record' ? { ok: true, match: result } : result);
  }).catch(fail);
}

let catalogRequest;
function replayCatalog() {
  if (!catalogRequest) {
    catalogRequest = promisify(execFile)('python3', ['local/replay_catalog.py', 'training-games/bga'],
      { cwd: projectRoot, maxBuffer: 32 * 1024 * 1024, timeout: 60000 })
      .then(({ stdout }) => JSON.parse(stdout))
      .finally(() => { catalogRequest = null; });
  }
  return catalogRequest;
}

export function createServer({
  runtimeTimeoutMs = defaultRuntimeTimeoutMs,
  runtimeConcurrencyLimit = defaultRuntimeConcurrencyLimit,
  aiRunnerPath = process.env.DUEL_AI_RUNNER || '/tmp/seven-wonders-duel-clang/duel_evaluation_runner',
  v2RunnerPath = process.env.DUEL_V2_RUNNER || resolve(projectRoot, 'local/v2/serve.py'),
  dinoRunnerPath = process.env.DUEL_DINO_RUNNER || resolve(projectRoot, 'local/dino/serve.py'),
  dinoModelDir = process.env.DINO_MODEL_DIR || dinoBoardExpertPolicy.runnerToken,
  ppoPolicyPath = process.env.PPO_POLICY_PATH || defaultPpoPolicyPath,
  s2ActorPath = process.env.S2_602_ACTOR || defaultS2Update602ActorPath,
  s2Update704ActorPath = process.env.S2_704_ACTOR || defaultS2Update704ActorPath,
  v2U81CheckpointPath = process.env.V2_U81_CHECKPOINT || defaultV2U81CheckpointPath,
  v2J4U20CheckpointPath = process.env.V2_J4_U20_CHECKPOINT || defaultV2J4U20CheckpointPath,
  archiveDirectory = process.env.LOCAL_PLAY_DATA || resolve(projectRoot, 'artifacts/local-play/data'),
  hashPolicyFile = sha256File,
  readTextFile = path => readFile(path, 'utf8'),
  callArchiveRuntime = request => callPhpRuntime(request),
  logger = console,
} = {}) {
  let activeRuntimeRequests = 0;
  const acquireRuntime = () => {
    if (activeRuntimeRequests >= runtimeConcurrencyLimit) return null;
    activeRuntimeRequests += 1;
    let released = false;
    return () => {
      if (released) return;
      released = true;
      activeRuntimeRequests -= 1;
    };
  };
  const policies = aiPolicies.map(policy => {
    if (policy.id === ppo50mPolicy.id) return { ...policy, runnerToken: ppoPolicyPath };
    if (policy.id === s2Update602Policy.id) return { ...policy, runnerToken: s2ActorPath };
    if (policy.id === s2Update704Policy.id) return { ...policy, runnerToken: s2Update704ActorPath };
    if (policy.search) {
      return {
        ...policy,
        runnerToken: policy.policyHash === v2J4U20CheckpointSha256
          ? v2J4U20CheckpointPath
          : v2U81CheckpointPath,
      };
    }
    if (policy.id === dinoBoardExpertPolicy.id) return { ...policy, runnerToken: dinoModelDir };
    return policy;
  });
  const identities = new Map();
  const fileHashes = new Map();
  const hashFileCached = async path => {
    let key = path;
    try {
      const info = await stat(path);
      key = `${path}:${info.size}:${info.mtimeMs}`;
    } catch {
    }
    if (!fileHashes.has(key)) {
      const pending = hashPolicyFile(path);
      fileHashes.set(key, pending);
      pending.catch(() => fileHashes.delete(key));
    }
    return fileHashes.get(key);
  };
  const describePolicy = policy => ({
    label: policyLabel(policy),
    ...(identities.get(policy.id) ?? {}),
  });
  const archive = createMatchArchive({
    directory: archiveDirectory,
    callRuntime: callArchiveRuntime,
    policies,
    describePolicy,
  });
  const workers = new Map();
  const discardWorker = (policy, instance) => {
    if (workers.get(policy.id) !== instance) return;
    workers.delete(policy.id);
    instance.close();
  };
  const discardPolicyWorker = policy => {
    const worker = workers.get(policy.id);
    if (worker) discardWorker(policy, worker);
  };
  const acquireWorker = expected => {
    let worker = workers.get(expected.id);
    if (!worker) {
      worker = new AiWorker({
        runnerPath: expected.id === dinoBoardExpertPolicy.id ? dinoRunnerPath
          : expected.search ? v2RunnerPath : aiRunnerPath,
        policy: expected,
        timeoutMs: policyTimeoutMs(expected),
      });
      workers.set(expected.id, worker);
    }
    return worker;
  };
  const preflightPolicy = async policy => {
    if (policy.id === dinoBoardExpertPolicy.id) {
      let modelSha256;
      let beliefSha256;
      try {
        await access(dinoRunnerPath, constants.X_OK);
        await access(join(dinoModelDir, 'dinoboard_engine.so'), constants.R_OK);
        [modelSha256, beliefSha256] = await Promise.all([
          hashFileCached(join(dinoModelDir, 'sevenwondersduel_2p.onnx')),
          hashFileCached(join(dinoModelDir, 'sevenwondersduel_belief_2p.onnx')),
        ]);
      } catch (error) {
        throw new AiWorkerError(
          'policy_unavailable',
          `DinoBoard is not installed or accessible: ${error.message}. Check DUEL_DINO_RUNNER and DINO_MODEL_DIR.`,
        );
      }
      if (modelSha256 !== dinoModelSha256 || beliefSha256 !== dinoBeliefSha256) {
        const model = modelSha256 !== dinoModelSha256 ? 'main' : 'belief';
        throw new AiWorkerError('policy_unavailable', `DinoBoard ${model} network SHA256 mismatch. Check DINO_MODEL_DIR.`);
      }
      identities.set(policy.id, { kind: 'dinoboard_expert', modelSha256, beliefSha256 });
      return policy;
    }
    if (policy.id === s2Update602Policy.id) {
      const manifestPath = actorSidecarPath(policy.runnerToken, '.manifest.json');
      const statusPath = actorSidecarPath(policy.runnerToken, '.status.json');
      let exportStatus = null;
      try {
        exportStatus = JSON.parse(await readTextFile(statusPath));
      } catch {
      }
      if (exportStatus?.ok === false) {
        throw new AiWorkerError(
          'policy_unavailable',
          `S2 update 602 export failed: ${exportStatus.reason}. Check S2_602_CHECKPOINT and docker compose logs s2-602-export.`,
        );
      }
      let manifest;
      try {
        manifest = JSON.parse(await readTextFile(manifestPath));
      } catch (error) {
        throw new AiWorkerError(
          'policy_unavailable',
          `S2 update 602 actor is not exported at ${policy.runnerToken}: ${error.message}. Run docker compose up (s2-602-export) or local/docker/export_s2_actor.py, or set S2_602_ACTOR.`,
        );
      }
      if (manifest?.source_sha256 !== s2Update602SourceSha256
          || manifest?.update !== 602
          || manifest?.train_games !== 1541120) {
        throw new AiWorkerError(
          'policy_unavailable',
          `S2 update 602 export manifest does not name checkpoint ${s2Update602SourceSha256}`,
        );
      }
      let actorSha256;
      try {
        actorSha256 = await hashFileCached(policy.runnerToken);
      } catch (error) {
        throw new AiWorkerError('policy_unavailable', `S2 update 602 actor is unreadable: ${error.message}`);
      }
      if (actorSha256 !== manifest.actor_sha256) {
        throw new AiWorkerError(
          'policy_unavailable',
          `S2 update 602 actor SHA256 ${actorSha256} differs from its export manifest ${manifest.actor_sha256}`,
        );
      }
      identities.set(policy.id, {
        kind: 'torchscript_logits_stochastic',
        update: 602,
        trainGames: 1541120,
        sourceCheckpointSha256: manifest.source_sha256,
        actorSha256,
        sampling: 'ladder_cpu_logits, legal-action mask, ladder candidate stream 2026121601',
      });
      return policy;
    }
    if (policy.id === s2Update704Policy.id) {
      // The pinned SHA-256 alone identifies 704. The install status only
      // explains why a file that does not match is missing or wrong.
      let actorSha256 = null;
      let hashError = null;
      try {
        actorSha256 = await hashFileCached(policy.runnerToken);
      } catch (error) {
        hashError = error;
      }
      if (actorSha256 !== s2Update704ActorSha256) {
        let installStatus = null;
        try {
          installStatus = JSON.parse(await readTextFile(actorSidecarPath(policy.runnerToken, '.status.json')));
        } catch {
        }
        if (installStatus?.ok === false) {
          throw new AiWorkerError(
            'policy_unavailable',
            `S2 update 704 install failed: ${installStatus.reason}. Check S2_704_SOURCE and docker compose logs s2-704-install.`,
          );
        }
        throw new AiWorkerError(
          'policy_unavailable',
          hashError
            ? `S2 update 704 actor is not installed at ${policy.runnerToken}: ${hashError.message}. Run docker compose up (s2-704-install) or local/docker/install_s2_actor.py, or set S2_704_ACTOR.`
            : `S2 update 704 actor SHA256 ${actorSha256} differs from the formal export ${s2Update704ActorSha256}`,
        );
      }
      identities.set(policy.id, {
        kind: 'torchscript_logits_stochastic',
        update: 704,
        trainGames: 1802240,
        actorSha256,
        sampling: 'ladder_cpu_logits, legal-action mask, ladder candidate stream 2026121601',
      });
      return policy;
    }
    if (policy.search) {
      // As for 704, the pinned SHA-256 decides; the status explains a failure.
      const meta = v2Checkpoints[policy.policyHash];
      let checkpointSha256 = null;
      let hashError = null;
      try {
        checkpointSha256 = await hashFileCached(policy.runnerToken);
      } catch (error) {
        hashError = error;
      }
      if (!meta || checkpointSha256 !== policy.policyHash) {
        let installStatus = null;
        try {
          installStatus = JSON.parse(await readTextFile(actorSidecarPath(policy.runnerToken, '.status.json')));
        } catch {
        }
        if (installStatus?.ok === false) {
          throw new AiWorkerError(
            'policy_unavailable',
            `${meta.name} install failed: ${installStatus.reason}. Check ${meta.sourceEnv} and docker compose logs ${meta.service}.`,
          );
        }
        throw new AiWorkerError(
          'policy_unavailable',
          hashError
            ? `${meta.name} checkpoint is not installed at ${policy.runnerToken}: ${hashError.message}. Run docker compose up (${meta.service}) or ${meta.installer}, or set ${meta.envPath}.`
            : `${meta.name} checkpoint SHA256 ${checkpointSha256} differs from the pinned ${policy.policyHash}`,
        );
      }
      identities.set(policy.id, {
        kind: v2Searches[policy.search] ? 'v2_gumbel_search' : 'v2_logits_stochastic',
        ...meta.identity,
        checkpointSha256,
        search: v2Searches[policy.search] ?? null,
        sampling: 'PolicyWord(KnowledgeHash, seat, 20261216, 0)',
      });
      return policy;
    }
    if (policy.id === ppo50mPolicy.id) {
      let actualHash;
      try {
        actualHash = await hashFileCached(policy.runnerToken);
      } catch (error) {
        throw new AiWorkerError(
          'policy_unavailable',
          `50M PPO checkpoint is unavailable at ${policy.runnerToken}: ${error.message}. Set PPO_POLICY_PATH to the checkpoint.`,
        );
      }
      if (actualHash !== policy.policyHash) {
        throw new AiWorkerError(
          'policy_unavailable',
          `50M PPO SHA256 mismatch: expected ${policy.policyHash}, received ${actualHash}. Set PPO_POLICY_PATH to the validated checkpoint.`,
        );
      }
    }
    return policy;
  };
  // A worker that exited or failed since its last request is replaced.
  const liveWorker = policy => {
    const worker = workers.get(policy.id);
    if (worker?.failed) {
      discardWorker(policy, worker);
      return undefined;
    }
    return worker;
  };
  const verifyPolicy = async policy => {
    let worker = liveWorker(policy);
    if (!worker) {
      await preflightPolicy(policy);
      worker = acquireWorker(policy);
    }
    try {
      await worker.start();
      return worker;
    } catch (error) {
      discardWorker(policy, worker);
      throw error;
    }
  };
  const server = http.createServer((request, response) => {
    const requestTarget = request.url ?? '/';
    if (isPhpRuntimePath(requestTarget)) {
      servePhpRuntime(request, response, { acquireRuntime, runtimeTimeoutMs });
      return;
    }
    if (isAiPoliciesPath(requestTarget)) {
      if (request.method !== 'GET') {
        send(response, 405, 'Method Not Allowed', { allow: 'GET' });
        return;
      }
      const verifyId = new URL(requestTarget, 'http://localhost').searchParams.get('verify');
      if (verifyId !== null && verifyId !== 'all' && !policies.some(policy => policy.id === verifyId)) {
        send(response, 400, JSON.stringify({ ok: false, error: 'Unknown AI policy' }), {
          'content-type': 'application/json; charset=utf-8',
        });
        return;
      }
      Promise.all(policies.map(async policy => {
        try {
          await preflightPolicy(policy);
          const verify = policy.id === verifyId || verifyId === 'all';
          if (verify) await verifyPolicy(policy);
          return {
            ...policyContract(policy),
            ...describePolicy(policy),
            timeoutMs: policyTimeoutMs(policy),
            available: true,
            verified: workers.get(policy.id)?.alive === true,
          };
        } catch (error) {
          return {
            ...policyContract(policy),
            label: policyLabel(policy),
            available: false,
            reason: error.message,
          };
        }
      })).then(statuses => {
        send(response, 200, JSON.stringify({
          ok: true,
          policies: statuses,
        }), { 'content-type': 'application/json; charset=utf-8' });
      });
      return;
    }
    if (isAiActionPath(requestTarget)) {
      if (request.method !== 'POST') {
        send(response, 405, 'Method Not Allowed', { allow: 'POST' });
        return;
      }
      readJsonBody(request).then(async body => {
        const policy = resolveSessionPolicy(body?.policy, policies);
        if (!policy
            || !body.request
            || typeof body.request !== 'object'
            || Array.isArray(body.request)
            || Object.hasOwn(body.request, 'simulations')
            || Object.hasOwn(body.request, 'world_cap')
            || Object.hasOwn(body.request, 'worldCap')
            || Object.hasOwn(body.request, 'snapshot')) {
          throw new AiWorkerError('invalid_request', 'Invalid AI action request');
        }
        if (request.headers['x-local-ai-restart'] === '1') discardPolicyWorker(policy);
        let worker = liveWorker(policy);
        if (!worker) {
          await preflightPolicy(policy);
          worker = acquireWorker(policy);
        }
        const started = Date.now();
        try {
          // One persistent worker can serve several matches at different budgets.
          const isDino = policy.id === dinoBoardExpertPolicy.id;
          const decision = isDino
            ? {
              ...body.request,
              simulations: policy.simulations ?? defaultDinoSimulations,
              world_cap: policy.worldCap ?? defaultDinoWorldCap,
            }
            : body.request;
          const payload = await worker.request(decision, policyTimeoutMs(policy));
          if (payload.ok && !matchesPolicyResponse(policy, payload)) {
            throw new AiWorkerError('policy_unavailable', 'AI worker returned a different policy or search budget');
          }
          if (!payload.ok) discardWorker(policy, worker);
          const search = isDino && payload.ok && !payload.validation
            ? ` [${payload.search_count} × ${payload.simulations} = ${payload.total_simulations} simulations, world_cap=${payload.world_cap}]` : '';
          logger?.log?.(`[ai] ${policy.id} decision ${body.request.decision_index} `
            + `${payload.ok ? (payload.validation ? 'replay validated' : payload.canonical_actions?.join(' + '))
              : payload.error?.code}${search} in ${Date.now() - started} ms`);
          return payload;
        } catch (error) {
          discardWorker(policy, worker);
          logger?.log?.(`[ai] ${policy.id} decision ${body.request.decision_index} failed after `
            + `${Date.now() - started} ms: ${error.message}`);
          throw error;
        }
      }).then(payload => {
        send(response, 200, JSON.stringify(payload), {
          'content-type': 'application/json; charset=utf-8',
        });
      }).catch(error => {
        const code = error instanceof AiWorkerError ? error.code : 'worker_failed';
        send(response, code === 'invalid_request' ? 400 : 503, JSON.stringify({
          ok: false,
          request_id: null,
          error: { code, message: error.message },
        }), { 'content-type': 'application/json; charset=utf-8' });
      });
      return;
    }

    const archiveRoute = matchArchiveRoute(requestTarget);
    if (archiveRoute !== null) {
      serveMatchArchive(request, response, archiveRoute, archive);
      return;
    }

    if (request.method !== 'GET' && request.method !== 'HEAD') {
      send(response, 405, 'Method Not Allowed', { allow: 'GET, HEAD' });
      return;
    }

    if (requestPath(requestTarget) === '/local/replay-library.json') {
      replayCatalog().then(games => sendJson(request, response, 200, games))
        .catch(() => send(response, 500, 'Replay catalog unavailable'));
      return;
    }
    const replayId = replayTableId(requestTarget);
    if (replayId !== null) {
      readFile(resolve(projectRoot, 'training-games/bga', `${replayId}.json`)).then(content => {
        response.writeHead(200, {
          'cache-control': 'no-store',
          'content-type': 'application/json; charset=utf-8',
        });
        response.end(request.method === 'HEAD' ? undefined : content);
      }).catch(() => {
        send(response, 404, 'Not Found');
      });
      return;
    }

    const filePath = resolveStaticPath(requestTarget);
    if (filePath === null) {
      send(response, 404, 'Not Found');
      return;
    }

    readStaticFile(filePath).then(content => {
      response.writeHead(200, {
        'cache-control': 'no-store',
        'content-type': contentTypes[extname(filePath).toLowerCase()] ?? 'application/octet-stream',
      });
      response.end(request.method === 'HEAD' ? undefined : content);
    }).catch(() => {
        send(response, 404, 'Not Found');
    });
  });
  server.on('close', () => {
    for (const worker of workers.values()) worker.close();
    workers.clear();
  });
  server.requestTimeout = defaultRuntimeTimeoutMs;
  return server;
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const { host, port } = resolveListenOptions();
  createServer().listen(port, host, () => {
    console.log(`Local server listening on http://${host}:${port}/local/`);
    console.log(`Match archive: ${process.env.LOCAL_PLAY_DATA || resolve(projectRoot, 'artifacts/local-play/data')}`);
  });
}
