#!/usr/bin/env node
// Test-only wrapper around the real AI runner for browser checks of slow and
// timed-out AI turns. Every answer still comes from the real runner; the
// wrapper only holds chosen decisions back:
//   SLOW_AI_DELAY_DECISIONS=1,4  SLOW_AI_DELAY_MS=8000   delay those decisions
//   SLOW_AI_STALL_DECISION=2     SLOW_AI_STALL_MS=45000  hold one decision once
// The stall happens once per container (marker file), so a retry succeeds.
import { spawn } from 'node:child_process';
import { existsSync, writeFileSync } from 'node:fs';
import { createInterface } from 'node:readline';

const real = process.env.SLOW_AI_REAL_RUNNER ?? '/opt/7wd/bin/duel_evaluation_runner';
const delayed = new Set((process.env.SLOW_AI_DELAY_DECISIONS ?? '')
  .split(',').filter(Boolean).map(Number));
const delayMs = Number(process.env.SLOW_AI_DELAY_MS ?? 8000);
const stall = process.env.SLOW_AI_STALL_DECISION ? Number(process.env.SLOW_AI_STALL_DECISION) : null;
const stallMs = Number(process.env.SLOW_AI_STALL_MS ?? 45000);
const marker = process.env.SLOW_AI_STALL_MARKER ?? '/tmp/slow-ai-stalled';

const child = spawn(real, process.argv.slice(2), { stdio: ['pipe', 'pipe', 'inherit'] });
child.on('exit', code => process.exit(code ?? 1));
const requests = new Map();
createInterface({ input: process.stdin }).on('line', line => {
  try {
    const request = JSON.parse(line);
    if (request?.request_id) requests.set(request.request_id, request);
  } catch {
  }
  child.stdin.write(`${line}\n`);
}).on('close', () => child.stdin.end());
createInterface({ input: child.stdout }).on('line', line => {
  let wait = 0;
  try {
    const payload = JSON.parse(line);
    const request = requests.get(payload.request_id);
    requests.delete(payload.request_id);
    if (payload.ok && request && !request.validate_only && Number.isInteger(request.decision_index)) {
      if (request.decision_index === stall && !existsSync(marker)) {
        writeFileSync(marker, `${new Date().toISOString()}\n`);
        wait = stallMs;
      } else if (delayed.has(request.decision_index)) {
        wait = delayMs;
      }
    }
  } catch {
  }
  setTimeout(() => process.stdout.write(`${line}\n`), wait);
});
