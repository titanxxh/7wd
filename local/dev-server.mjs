import { spawn } from 'node:child_process';
import { readdir, readFile } from 'node:fs/promises';
import http from 'node:http';
import { networkInterfaces } from 'node:os';
import { extname, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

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

export function createServer({
  runtimeTimeoutMs = defaultRuntimeTimeoutMs,
  runtimeConcurrencyLimit = defaultRuntimeConcurrencyLimit,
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
  const server = http.createServer((request, response) => {
    const requestTarget = request.url ?? '/';
    if (isPhpRuntimePath(requestTarget)) {
      servePhpRuntime(request, response, { acquireRuntime, runtimeTimeoutMs });
      return;
    }

    if (request.method !== 'GET' && request.method !== 'HEAD') {
      send(response, 405, 'Method Not Allowed', { allow: 'GET, HEAD' });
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
  server.requestTimeout = defaultRuntimeTimeoutMs;
  return server;
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const { host, port } = resolveListenOptions();
  createServer().listen(port, host, () => {
    console.log(`Local server listening on http://${host}:${port}/local/`);
  });
}
