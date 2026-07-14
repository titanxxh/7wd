import assert from 'node:assert/strict';
import { readdir, readFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import test from 'node:test';

import {
  createServer,
  isPhpRuntimePath,
  phpRuntimeBodyLimit,
  resolveListenOptions,
  resolveStaticPath,
} from './dev-server.mjs';

const projectRoot = fileURLToPath(new URL('../', import.meta.url));

async function withServer(run, options) {
  const server = createServer(options);
  await new Promise((resolve, reject) => {
    server.once('error', reject);
    server.listen(0, '127.0.0.1', resolve);
  });

  try {
    const { port } = server.address();
    await run(`http://127.0.0.1:${port}`);
  } finally {
    await new Promise(resolve => server.close(resolve));
  }
}

test('defaults to eth0 IPv4 on port 5101 and allows environment overrides', () => {
  const interfaces = {
    eth0: [
      { address: '::1', family: 'IPv6', internal: false },
      { address: '10.1.2.3', family: 'IPv4', internal: false },
    ],
  };

  assert.deepEqual(resolveListenOptions({ env: {}, interfaces }), {
    host: '10.1.2.3',
    port: 5101,
  });
  assert.deepEqual(resolveListenOptions({
    env: { HOST: '127.0.0.1', PORT: '6200' },
    interfaces,
  }), { host: '127.0.0.1', port: 6200 });
  assert.deepEqual(resolveListenOptions({ env: {}, interfaces: {} }), {
    host: '0.0.0.0',
    port: 5101,
  });
  assert.deepEqual(resolveListenOptions({ env: {}, interfaces: {
    eth0: [
      { address: '10.1.2.4', family: 4, internal: true },
      { address: '10.1.2.5', family: 4, internal: false },
    ],
  } }), { host: '10.1.2.5', port: 5101 });
});

test('/local/ resolves to the local entry page', () => {
  assert.equal(resolveStaticPath('/local/'), `${projectRoot}local/index.html`);
});

test('/local/php-runtime is the PHP bridge route', () => {
  assert.equal(isPhpRuntimePath('/local/php-runtime'), true);
  assert.equal(isPhpRuntimePath('/local/php-runtime?seed=7'), true);
  assert.equal(isPhpRuntimePath('/local/php-runtime.php'), false);
});

test('PHP files are never exposed as static files', () => {
  assert.equal(resolveStaticPath('/local/php/BgaRuntime.php'), null);
});

test('static path resolution rejects traversal', () => {
  for (const path of [
    '/../package.json',
    '/local/../package.json',
    '/local/%2e%2e/package.json',
    '/local/%2e%2e%2fpackage.json',
  ]) {
    assert.equal(resolveStaticPath(path), null, path);
  }
});

test('static path resolution exposes only local runtime assets', () => {
  for (const path of [
    '/.env',
    '/.git/config',
    '/package.json',
    '/MAINTAINER_GUIDE.md',
    '/local/php/runtime.txt',
  ]) {
    assert.equal(resolveStaticPath(path), null, path);
  }

  assert.equal(resolveStaticPath('/sevenwondersduel.js'), `${projectRoot}sevenwondersduel.js`);
  assert.equal(resolveStaticPath('/modules/js/CoinAnimator.js'), `${projectRoot}modules/js/CoinAnimator.js`);
  assert.equal(resolveStaticPath('/img/game_icon.png'), `${projectRoot}img/game_icon.png`);
});

test('static files are served without caching', async () => {
  await withServer(async baseUrl => {
    const response = await fetch(`${baseUrl}/local/runtime-client.mjs`);

    assert.equal(response.status, 200);
    assert.equal(response.headers.get('cache-control'), 'no-store');
    assert.match(await response.text(), /export function callRuntime/);
  });
});

test('missing production CSS is assembled from sorted css files in memory', async () => {
  const names = (await readdir(new URL('../css/', import.meta.url)))
    .filter(name => name.endsWith('.css'))
    .sort();
  const expected = (await Promise.all(names.map(name =>
    readFile(new URL(`../css/${name}`, import.meta.url), 'utf8')
  ))).join('\n');

  await withServer(async baseUrl => {
    const response = await fetch(`${baseUrl}/sevenwondersduel.css`);

    assert.equal(response.status, 200);
    assert.equal(response.headers.get('cache-control'), 'no-store');
    assert.equal(response.headers.get('content-type'), 'text/css; charset=utf-8');
    assert.equal(await response.text(), expected);
  });
});

test('POST /local/php-runtime forwards JSON to the PHP runtime', async () => {
  await withServer(async baseUrl => {
    const response = await fetch(`${baseUrl}/local/php-runtime`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ type: 'bootstrap', seed: 7 }),
    });
    const body = await response.json();

    assert.equal(response.status, 200);
    assert.equal(response.headers.get('cache-control'), 'no-store');
    assert.equal(body.ok, true);
    assert.equal(body.gamedatas.gamestate.name, 'selectWonder');
  });
});

test('PHP runtime rejects oversized request bodies before execution', async () => {
  await withServer(async baseUrl => {
    const response = await fetch(`${baseUrl}/local/php-runtime`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: 'x'.repeat(phpRuntimeBodyLimit + 1),
    });

    assert.equal(response.status, 413);
    assert.match((await response.json()).error, /too large/);
  });
});

test('PHP runtime terminates requests that exceed the execution timeout', async () => {
  await withServer(async baseUrl => {
    const response = await fetch(`${baseUrl}/local/php-runtime`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ type: 'bootstrap', seed: 1 }),
    });

    assert.equal(response.status, 504);
    assert.match((await response.json()).error, /timed out/);
  }, { runtimeTimeoutMs: 0 });
});

test('PHP runtime rejects requests beyond its concurrency limit', async () => {
  await withServer(async baseUrl => {
    const response = await fetch(`${baseUrl}/local/php-runtime`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ type: 'bootstrap', seed: 1 }),
    });

    assert.equal(response.status, 503);
    assert.match((await response.json()).error, /busy/);
  }, { runtimeConcurrencyLimit: 0 });
});
