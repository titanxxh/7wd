import { spawn } from 'node:child_process';
import { createInterface } from 'node:readline';

export const defaultAiWorkerTimeoutMs = 5000;
export const defaultAiWorkerStartupTimeoutMs = 60000;

export class AiWorkerError extends Error {
  constructor(code, message) {
    super(message);
    this.code = code;
  }
}

export class AiWorker {
  constructor({
    runnerPath,
    policy,
    timeoutMs = defaultAiWorkerTimeoutMs,
    startupTimeoutMs = Math.max(timeoutMs, defaultAiWorkerStartupTimeoutMs),
  }) {
    this.runnerPath = runnerPath;
    this.policy = policy;
    this.timeoutMs = timeoutMs;
    this.startupTimeoutMs = startupTimeoutMs;
    this.pending = new Map();
    this.ready = false;
    this.failed = false;
  }

  // True only while the worker process is running and has passed its policy
  // handshake. A worker that exited or failed is never reused.
  get alive() {
    return this.ready
      && !this.failed
      && this.child?.exitCode === null
      && this.child?.signalCode === null;
  }

  start() {
    if (this.startPromise) return this.startPromise;
    this.startPromise = new Promise((resolve, reject) => {
      this.resolveStart = resolve;
      this.rejectStart = reject;
    });
    const token = this.policy.runnerToken ?? this.policy.id;
    const args = ['--mode', 'serve', this.policy.logits ? '--policy-logits' : '--policy', token];
    if (this.policy.runnerToken) {
      args.push(
        '--policy-id', this.policy.policyId,
        '--policy-hash', this.policy.policyHash,
      );
    }
    if (this.policy.search) args.push('--search', this.policy.search);
    this.child = spawn(this.runnerPath, args, { stdio: ['pipe', 'pipe', 'pipe'] });
    this.lines = createInterface({ input: this.child.stdout });
    this.stderr = '';
    this.child.stderr.setEncoding('utf8');
    this.child.stderr.on('data', chunk => this.stderr += chunk);
    this.lines.on('line', line => this.onLine(line));
    this.child.on('error', error => this.fail(error.message, 'worker_failed'));
    this.child.on('exit', code => this.fail(
      this.stderr.trim() || `AI worker exited with code ${code}`,
      'worker_failed',
    ));
    this.startTimer = setTimeout(() => this.fail(
      'AI worker startup timed out',
      'worker_failed',
    ), this.startupTimeoutMs);
    return this.startPromise;
  }

  onLine(line) {
    let payload;
    try {
      payload = JSON.parse(line);
    } catch {
      this.fail('AI worker returned invalid JSON', 'worker_failed');
      return;
    }
    if (!this.ready) {
      if (payload.ok !== true
          || payload.type !== 'ready'
          || payload.policy_id !== this.policy.policyId
          || payload.policy_hash !== this.policy.policyHash
          || payload.policy_token !== (this.policy.runnerToken ?? this.policy.id)) {
        const error = payload.error;
        this.fail(error?.message || 'AI worker policy contract does not match', error?.code);
        return;
      }
      clearTimeout(this.startTimer);
      this.ready = true;
      this.resolveStart(payload);
      return;
    }
    if (payload.ok === true
        && (payload.policy_id !== this.policy.policyId
          || payload.policy_hash !== this.policy.policyHash
          || payload.policy_token !== (this.policy.runnerToken ?? this.policy.id))) {
      this.fail('AI worker response policy contract does not match', 'policy_unavailable');
      return;
    }
    const pending = this.pending.get(payload.request_id);
    if (!pending) return;
    clearTimeout(pending.timer);
    this.pending.delete(payload.request_id);
    pending.resolve(payload);
  }

  async request(payload, timeoutMs = this.timeoutMs) {
    const requestId = payload?.request_id;
    if (typeof requestId !== 'string' || requestId === '' || this.pending.has(requestId)) {
      throw new AiWorkerError('invalid_request', 'AI request ID is invalid or pending');
    }
    await this.start();
    if (timeoutMs <= 0) {
      this.close();
      throw new AiWorkerError('worker_failed', 'AI worker request timed out');
    }
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(requestId);
        reject(new AiWorkerError(
          'worker_failed',
          `AI worker request timed out after ${Math.round(timeoutMs / 1000)} seconds`,
        ));
        this.close();
      }, timeoutMs);
      this.pending.set(requestId, { resolve, reject, timer });
      this.child.stdin.write(`${JSON.stringify(payload)}\n`, error => {
        if (!error) return;
        clearTimeout(timer);
        this.pending.delete(requestId);
        reject(new AiWorkerError('worker_failed', error.message));
      });
    });
  }

  fail(message, code = 'worker_failed') {
    this.failed = true;
    const error = new AiWorkerError(code, message);
    clearTimeout(this.startTimer);
    if (!this.ready) this.rejectStart?.(error);
    for (const pending of this.pending.values()) {
      clearTimeout(pending.timer);
      pending.reject(error);
    }
    this.pending.clear();
    this.close();
  }

  close() {
    this.lines?.close();
    if (this.child && this.child.exitCode === null && !this.child.killed) {
      this.child.kill();
    }
  }
}
