import { spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { createReadStream } from 'node:fs';
import { readdir, readFile } from 'node:fs/promises';
import http from 'node:http';
import { networkInterfaces } from 'node:os';
import { extname, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

import {
  aiPolicies,
  defaultPpoPolicyPath,
  policyContract,
  ppo50mPolicy,
} from './ai-session.mjs';
import { AiWorker, AiWorkerError } from './ai-worker.mjs';

const projectRoot = resolve(fileURLToPath(new URL('../', import.meta.url)));
export const phpRuntimeBodyLimit = 1024 * 1024;
const defaultRuntimeTimeoutMs = 15000;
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
  if (extname(relativePath).toLowerCase() === '.php') {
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

function matchesPolicy(policy, expected) {
  const contract = policyContract(expected);
  return policy !== null
    && typeof policy === 'object'
    && !Array.isArray(policy)
    && Object.keys(policy).sort().join('\0') === Object.keys(contract).sort().join('\0')
    && Object.entries(contract).every(([key, value]) => policy[key] === value);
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

export function createServer({
  runtimeTimeoutMs = defaultRuntimeTimeoutMs,
  runtimeConcurrencyLimit = defaultRuntimeConcurrencyLimit,
  aiRunnerPath = process.env.DUEL_AI_RUNNER || '/tmp/seven-wonders-duel-clang/duel_evaluation_runner',
  ppoPolicyPath = process.env.PPO_POLICY_PATH || defaultPpoPolicyPath,
  hashPolicyFile = sha256File,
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
  const policies = aiPolicies.map(policy => policy.id === ppo50mPolicy.id
    ? { ...policy, runnerToken: ppoPolicyPath }
    : policy);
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
        runnerPath: aiRunnerPath,
        policy: expected,
      });
      workers.set(expected.id, worker);
    }
    return worker;
  };
  const preflightPolicy = async policy => {
    if (policy.id === ppo50mPolicy.id) {
      let actualHash;
      try {
        actualHash = await hashPolicyFile(policy.runnerToken);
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
  const verifyPolicy = async policy => {
    let worker = workers.get(policy.id);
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
      if (verifyId !== null && !policies.some(policy => policy.id === verifyId)) {
        send(response, 400, JSON.stringify({ ok: false, error: 'Unknown AI policy' }), {
          'content-type': 'application/json; charset=utf-8',
        });
        return;
      }
      Promise.all(policies.map(async policy => {
        try {
          await preflightPolicy(policy);
          if (policy.id === verifyId) await verifyPolicy(policy);
          return { ...policyContract(policy), available: true };
        } catch (error) {
          return { ...policyContract(policy), available: false, reason: error.message };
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
        const policy = policies.find(candidate => matchesPolicy(body?.policy, candidate));
        if (!policy
            || !body.request
            || typeof body.request !== 'object'
            || Array.isArray(body.request)
            || Object.hasOwn(body.request, 'snapshot')) {
          throw new AiWorkerError('invalid_request', 'Invalid AI action request');
        }
        if (request.headers['x-local-ai-restart'] === '1') discardPolicyWorker(policy);
        let worker = workers.get(policy.id);
        if (!worker) {
          await preflightPolicy(policy);
          worker = acquireWorker(policy);
        }
        try {
          const payload = await worker.request(body.request);
          if (!payload.ok) discardWorker(policy, worker);
          return payload;
        } catch (error) {
          discardWorker(policy, worker);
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

    if (request.method !== 'GET' && request.method !== 'HEAD') {
      send(response, 405, 'Method Not Allowed', { allow: 'GET, HEAD' });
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
  });
}
