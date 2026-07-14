import assert from 'node:assert/strict';
import test from 'node:test';

import * as browserSmoke from './browser-smoke.mjs';

class FakeWebSocket {
  constructor() {
    this.listeners = new Map();
    this.sent = [];
    this.readyState = 0;
    this.closeCalls = 0;
    queueMicrotask(() => {
      this.readyState = 1;
      this.emit('open', {});
    });
  }

  addEventListener(type, listener, options = {}) {
    this.listeners.set(type, [...(this.listeners.get(type) ?? []), { listener, once: options.once === true }]);
  }

  emit(type, event) {
    const entries = this.listeners.get(type) ?? [];
    for (const entry of entries) entry.listener(event);
    this.listeners.set(type, entries.filter(entry => !entry.once));
  }

  send(message) {
    this.sent.push(JSON.parse(message));
  }

  close() {
    this.closeCalls += 1;
    this.readyState = 3;
    this.emit('close', { code: 1000, wasClean: true });
  }
}

function delay(milliseconds) {
  return new Promise(resolve => setTimeout(resolve, milliseconds));
}

async function outcome(promise, timeout = 50) {
  return Promise.race([
    promise.then(
      value => ({ status: 'resolved', value }),
      error => ({ status: 'rejected', error }),
    ),
    delay(timeout).then(() => ({ status: 'timeout' })),
  ]);
}

async function createClient(t) {
  const originalWebSocket = globalThis.WebSocket;
  globalThis.WebSocket = FakeWebSocket;
  const client = new browserSmoke.CdpClient('ws://local.test');
  await client.ready;
  t.after(() => {
    client.close();
    globalThis.WebSocket = originalWebSocket;
  });
  return { client, socket: client.socket };
}

test('unexpected WebSocket close rejects pending and future CDP sends', async t => {
  const { client, socket } = await createClient(t);
  const pending = client.send('Runtime.evaluate', {}, 1000);
  const pendingOutcome = outcome(pending);
  await Promise.resolve();

  socket.readyState = 3;
  socket.emit('close', { code: 1006, wasClean: false });

  const first = await pendingOutcome;
  assert.equal(first.status, 'rejected');
  assert.match(first.error.message, /closed unexpectedly/);
  assert.equal(client.pending.size, 0);
  const future = await outcome(client.send('Runtime.enable'));
  assert.equal(future.status, 'rejected');
  assert.match(future.error.message, /closed unexpectedly/);
});

test('WebSocket error rejects pending and future CDP sends', async t => {
  const { client, socket } = await createClient(t);
  const pending = client.send('Runtime.evaluate', {}, 1000);
  const pendingOutcome = outcome(pending);
  await Promise.resolve();

  socket.emit('error', {});

  const first = await pendingOutcome;
  assert.equal(first.status, 'rejected');
  assert.match(first.error.message, /WebSocket error/);
  assert.equal(client.pending.size, 0);
  const future = await outcome(client.send('Runtime.enable'));
  assert.equal(future.status, 'rejected');
  assert.match(future.error.message, /WebSocket error/);
});

test('active CDP close is distinguished from an unexpected disconnect', async t => {
  const { client, socket } = await createClient(t);

  client.close();

  assert.equal(socket.closeCalls, 1);
  const future = await outcome(client.send('Runtime.enable'));
  assert.equal(future.status, 'rejected');
  assert.match(future.error.message, /client is closed/);
  assert.doesNotMatch(future.error.message, /unexpected/);
});

test('CDP send timeout rejects and removes only that pending command', async t => {
  const { client } = await createClient(t);

  const result = await outcome(client.send('Runtime.evaluate', {}, 10), 100);

  assert.equal(result.status, 'rejected');
  assert.match(result.error.message, /Runtime\.evaluate timed out/);
  assert.equal(client.pending.size, 0);
});

test('CDP event timeout removes its listener', async t => {
  const { client } = await createClient(t);

  const result = await outcome(client.once('Page.loadEventFired', 10), 100);

  assert.equal(result.status, 'rejected');
  assert.match(result.error.message, /Page\.loadEventFired timed out/);
  assert.deepEqual(client.listeners.get('Page.loadEventFired'), []);
});
