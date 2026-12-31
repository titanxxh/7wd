// End-to-end check of the local human-vs-AI table in a real browser.
//
//   node local/local-play-e2e.mjs opponents   --base URL --out FILE
//   node local/local-play-e2e.mjs full-match  --base URL --out FILE [--policy ID] [--simulations N] [--world-cap N]
//   node local/local-play-e2e.mjs replay      --base URL --out FILE --match ID
//   node local/local-play-e2e.mjs continue    --base URL --out FILE --match ID
//   node local/local-play-e2e.mjs slow        --base URL --out FILE
//       (server started with local/docker/test/compose.slow-ai.yaml)
//   node local/local-play-e2e.mjs tooltips    --base URL --out FILE
//   node local/local-play-e2e.mjs position    --base URL --out FILE --position FILE
//   node local/local-play-e2e.mjs bga-replay  --base URL --out FILE --table ID
//   node local/local-play-e2e.mjs fork        --base URL --out FILE [--via button|continue]
//   node local/local-play-e2e.mjs undo        --base URL --out FILE [--policy ID]
//
// Run it against an isolated server (for example a separate compose project
// with its own LOCAL_PLAY_DATA). It starts new matches and writes archives,
// so --base is required and the user's table port 5101 is refused unless
// --allow-user-archive is given.
import assert from 'node:assert/strict';
import { mkdir, writeFile } from 'node:fs/promises';
import { dirname } from 'node:path';
import { chromium } from 'playwright';

const args = process.argv.slice(2);
const command = args[0];
const option = (name, fallback = undefined) => {
  const index = args.indexOf(`--${name}`);
  return index === -1 ? fallback : args[index + 1];
};
const base = option('base');
if (!base) {
  console.error('--base URL of an isolated test server is required');
  process.exit(2);
}
if (new URL(base).port === '5101' && !args.includes('--allow-user-archive')) {
  console.error(`Refusing to write test matches to ${base}: port 5101 is the user's table. `
    + 'Start an isolated server on another port, or pass --allow-user-archive.');
  process.exit(2);
}
const out = option('out');
const screenshots = out ? out.replace(/\.json$/, '') : null;
const opponentIds = [
  'uniform',
  'greedy:v1',
  'greedy-tuned:v1:67,8000,6873,4,370,408,2022,2060,233,1,8000',
  'one_step:v1',
  'strategist:v1',
  's2-602',
  's2-704',
  'v2-u81-g64',
  'v2-u81-g32',
  'v2-u81-bare',
  'v2-j4-u20-g64',
  'v2-j4-u20-g32',
  'v2-j4-u20-bare',
];

const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));

async function waitFor(check, label, timeoutMs = 60000, intervalMs = 150) {
  const deadline = Date.now() + timeoutMs;
  let last;
  for (;;) {
    last = await check();
    if (last) return last;
    if (Date.now() > deadline) throw new Error(`Timed out waiting for ${label}`);
    await sleep(intervalMs);
  }
}

async function openBrowser() {
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM || '/usr/bin/google-chrome',
    args: ['--no-sandbox', '--disable-dev-shm-usage'],
  });
  return browser;
}

async function openPage(context) {
  const page = await context.newPage();
  await page.setViewportSize({ width: 1440, height: 900 });
  page.errors = [];
  page.on('pageerror', error => page.errors.push(error.message));
  page.on('dialog', dialog => dialog.accept());
  await page.goto(`${base}/local/`);
  await page.waitForFunction(() => typeof window.localSevenWondersDuelReady !== 'undefined');
  await page.evaluate(() => window.localSevenWondersDuelReady?.catch(() => null));
  return page;
}

async function shot(page, name) {
  if (!screenshots) return;
  await mkdir(screenshots, { recursive: true });
  await page.screenshot({ path: `${screenshots}/${name}.png` });
}

function tableState(page) {
  return page.evaluate(() => {
    const session = window.localSevenWondersDuelSession?.getSession?.();
    const game = window.localSevenWondersDuel;
    const paused = !document.getElementById('local-ai-paused').hidden;
    const state = game?.gamedatas?.gamestate?.name;
    const busy = document.getElementById('game_play_area').getAttribute('aria-busy') === 'true';
    return {
      sessionId: session?.sessionId ?? null,
      revision: session?.revision ?? null,
      humanSeat: session?.humanSeat ?? null,
      activePlayerId: session?.snapshot?.activePlayerId ?? null,
      nextAiDecisionIndex: session?.nextAiDecisionIndex ?? null,
      historyLength: session?.canonicalHistory?.length ?? null,
      state,
      busy,
      paused,
      title: document.getElementById('pagemaintitletext').textContent,
      archive: {
        state: document.getElementById('local-archive-status').dataset.state,
        text: document.getElementById('local-archive-status').textContent,
      },
      error: document.getElementById('local-runtime-error').hidden
        ? '' : document.getElementById('local-runtime-error').textContent,
    };
  });
}

async function waitForHumanTurn(page, timeoutMs = 600000) {
  const titles = new Set();
  const state = await waitFor(async () => {
    const current = await tableState(page);
    if (/is thinking/.test(current.title)) titles.add(current.title);
    if (current.paused) return current;
    if (!current.sessionId || current.busy) return null;
    if (current.state === 'gameEnd') return current;
    return current.activePlayerId === current.humanSeat + 1 ? current : null;
  }, 'the human turn or the end of the match', timeoutMs, 250);
  return { ...state, thinkingTitles: [...titles] };
}

async function startMatch(page, policyId, simulations, worldCap) {
  await page.evaluate(() => {
    if (!document.getElementById('local-ai-setup').open) document.getElementById('local-new-game').click();
  });
  await page.waitForFunction(() => document.getElementById('local-ai-setup').open);
  await page.waitForFunction(id => {
    const input = document.querySelector(`input[name="local-ai"][value="${CSS.escape(id)}"]`);
    return input && !input.disabled;
  }, policyId);
  if (simulations !== undefined || worldCap !== undefined) {
    assert.equal(policyId, 'dinoboard-expert');
    await page.check('input[value="dinoboard-expert"]');
    const field = page.locator('#local-dino-simulations');
    const cap = page.locator('#local-dino-world-cap');
    assert.equal(await field.inputValue(), '100');
    assert.equal(await cap.inputValue(), '32');
    await page.locator('#local-dino-presets').getByText('500', { exact: true }).click();
    assert.equal(await field.inputValue(), '500');
    assert.equal(await cap.inputValue(), '32');
    const presets = page.locator('#local-dino-world-presets');
    await presets.getByText('8', { exact: true }).click();
    assert.equal(await cap.inputValue(), '8');
    await presets.getByText('不限', { exact: true }).click();
    assert.equal(await cap.inputValue(), '0');
    assert.equal(await field.inputValue(), '500');
    await field.fill(String(simulations ?? 100));
    await cap.fill(String(worldCap ?? 32));
    assert.ok(await field.evaluate(input => input.checkValidity()));
    assert.ok(await cap.evaluate(input => input.checkValidity()));
    await shot(page, 'budget');
  }
  await page.evaluate(id => {
    document.querySelector(`input[name="local-ai"][value="${CSS.escape(id)}"]`).checked = true;
    document.getElementById('local-ai-start').click();
  }, policyId);
  await waitFor(async () => (await tableState(page)).revision !== null
    && !(await page.evaluate(() => document.getElementById('local-ai-setup').open)), 'the new match', 120000);
  return tableState(page);
}

// Plays one human step with the repository's deterministic auto-player,
// answering the Decree payment dialog when it appears.
// `forced` plays the given move instead of the auto-player's choice.
async function humanMove(page, trace, forced = null) {
  for (let attempt = 0; attempt < 6; attempt += 1) {
    const before = await tableState(page);
    const choice = await page.evaluate(async ({ trace, forced }) => {
      const { chooseAction } = await import('/local/auto-player.mjs');
      const game = window.localSevenWondersDuel;
      const session = window.localSevenWondersDuelSession.getSession();
      const choice = forced ?? chooseAction({ gamedatas: game.gamedatas, snapshot: session.snapshot }, 'civilian', trace);
      window.__e2eMove = { done: false, failed: null };
      game.ajaxcall(`/sevenwondersduel/sevenwondersduel/${choice.action}.html`, choice.data, game,
        () => { window.__e2eMove.done = true; },
        (_error, message) => { window.__e2eMove.failed = message; });
      return choice;
    }, { trace, forced });
    let payment = null;
    const outcome = await waitFor(async () => {
      const dialogOpen = await page.evaluate(() => document.getElementById('local-payment-choice').open);
      if (dialogOpen) {
        payment = await page.evaluate(() => {
          const button = document.querySelector('#local-payment-options button:not([disabled])');
          if (!button) return null;
          const label = button.textContent;
          button.click();
          return label;
        });
      }
      const move = await page.evaluate(() => window.__e2eMove);
      const now = await tableState(page);
      if (move.failed) return { ok: false, message: move.failed };
      if (now.revision > before.revision) return { ok: true };
      return null;
    }, `human ${choice.action}`, 60000);
    trace.push({ ...choice, succeeded: outcome.ok });
    if (outcome.ok) return { choice, payment };
    if (forced) throw new Error(`forced move ${forced.action} failed: ${outcome.message}`);
    await page.evaluate(() => {
      document.getElementById('local-runtime-error').hidden = true;
    });
  }
  throw new Error('The auto-player could not find a legal human move');
}

async function fetchJson(page, path) {
  return page.evaluate(async path => {
    const response = await fetch(path);
    return { status: response.status, body: await response.json() };
  }, path);
}

async function waitArchived(page, revision) {
  return waitFor(async () => {
    const state = await tableState(page);
    return state.archive.state === 'saved' && state.archive.text.includes(`step ${revision}`) ? state : null;
  }, `archive of step ${revision}`, 60000);
}

async function checkCatalog(page) {
  await page.waitForFunction(() => document.getElementById('local-ai-setup').open
    || !!window.localSevenWondersDuelSession);
  if (!(await page.evaluate(() => document.getElementById('local-ai-setup').open))) {
    await page.evaluate(() => document.getElementById('local-new-game').click());
  }
  await page.waitForFunction(() =>
    document.querySelector('[data-policy-reason="ppo-50m"]')?.textContent.length > 0, null, { timeout: 30000 });
  const catalog = await page.evaluate(() => [...document.querySelectorAll('input[name="local-ai"]')].map(input => ({
    id: input.value,
    disabled: input.disabled,
    reason: document.querySelector(`[data-policy-reason="${CSS.escape(input.value)}"]`).textContent,
  })));
  assert.deepEqual(catalog.map(entry => entry.id), [...opponentIds, 'dinoboard-expert', 'ppo-50m']);
  for (const entry of catalog.slice(0, opponentIds.length)) assert.equal(entry.disabled, false, `${entry.id}: ${entry.reason}`);
  if (catalog.at(-2).disabled) assert.match(catalog.at(-2).reason, /DinoBoard/);
  assert.equal(catalog.at(-1).disabled, true);
  assert.match(catalog.at(-1).reason, /PPO/);
  await shot(page, 'setup');
  return catalog;
}

async function runOpponents() {
  const browser = await openBrowser();
  const results = [];
  try {
    const context = await browser.newContext();
    const page = await openPage(context);
    const catalog = await checkCatalog(page);
    const policies = (await fetchJson(page, '/local/ai-policies?verify=all')).body.policies;
    for (const { id: policyId } of catalog.filter(entry => !entry.disabled)) {
      const started = Date.now();
      let state = await startMatch(page, policyId);
      const trace = [];
      state = await waitForHumanTurn(page);
      // Make sure the AI has acted at least once (it may have opened).
      let humanSteps = 0;
      while (state.nextAiDecisionIndex === 0 && state.state !== 'gameEnd') {
        await humanMove(page, trace);
        humanSteps += 1;
        state = await waitForHumanTurn(page);
      }
      assert.equal(state.paused, false, state.title);
      await waitArchived(page, state.revision);
      const record = (await fetchJson(page, `/local/matches/${state.sessionId}`)).body.match;
      const aiStep = record.steps.find(step => step.actor === 'ai');
      const status = policies.find(policy => policy.id === policyId);
      assert.equal(record.ai.id, policyId);
      assert.equal(record.ai.policyId, status.policyId);
      assert.equal(record.ai.policyHash, status.policyHash);
      assert.ok(aiStep, `${policyId} made no archived move`);
      results.push({
        policy: policyId,
        label: record.ai.label,
        policyId: record.ai.policyId,
        policyHash: record.ai.policyHash,
        actorSha256: record.ai.actorSha256 ?? null,
        matchId: record.matchId,
        rootSeed: record.rootSeed,
        humanSeat: record.humanSeat,
        humanStepsBeforeAi: humanSteps,
        firstAiStep: aiStep,
        revision: record.revision,
        seconds: (Date.now() - started) / 1000,
        thinkingTitles: state.thinkingTitles.slice(0, 3),
      });
      console.log(JSON.stringify(results.at(-1)));
    }
    assert.deepEqual(page.errors, []);
    return { catalog, policies, results };
  } finally {
    await browser.close();
  }
}

async function routeOnce(page, pattern, method, handler) {
  let used = false;
  const route = async request => {
    if (!used && request.request().method() === method) {
      used = true;
      return handler(request);
    }
    return request.continue();
  };
  await page.route(pattern, route);
  return { used: () => used, remove: () => page.unroute(pattern, route) };
}

async function runFullMatch(policyId) {
  const browser = await openBrowser();
  const evidence = { policy: policyId, events: [] };
  try {
    const context = await browser.newContext();
    let page = await openPage(context);
    await checkCatalog(page);
    const simulations = option('simulations');
    const worldCap = option('world-cap');
    let state = await startMatch(page, policyId, simulations, worldCap);
    const matchId = state.sessionId;
    evidence.matchId = matchId;
    evidence.humanSeat = state.humanSeat;
    await waitArchived(page, 0).catch(() => null);
    const opening = (await fetchJson(page, `/local/matches/${matchId}`)).body.match;
    assert.equal(opening.matchId, matchId);
    if (policyId === 'dinoboard-expert') {
      assert.equal(opening.session.ai.simulations, Number(simulations ?? 100));
      assert.equal(opening.session.ai.worldCap, Number(worldCap ?? 32));
    }
    evidence.events.push({ event: 'opening archived', revision: opening.revision });
    const trace = [];
    let humanSteps = 0;
    let aiFailure = null;
    const thinking = new Set();
    for (;;) {
      state = await waitForHumanTurn(page);
      for (const title of state.thinkingTitles) thinking.add(title);
      if (state.paused && aiFailure && !aiFailure.handled) {
        await aiFailure.remove();
        aiFailure.handled = true;
        const message = await page.evaluate(() => document.getElementById('local-ai-paused-message').textContent);
        const paused = await tableState(page);
        await shot(page, 'ai-paused');
        await page.click('#local-ai-retry');
        await page.waitForFunction(() => document.getElementById('local-ai-paused').hidden, null, { timeout: 120000 });
        state = await waitForHumanTurn(page);
        evidence.events.push({
          event: 'AI failure paused and retried',
          message,
          pausedTitle: paused.title,
          pausedRevision: paused.revision,
          revisionAfter: state.revision,
        });
        if (state.state === 'gameEnd') break;
      }
      if (state.paused) throw new Error(`AI paused unexpectedly: ${state.title}`);
      if (state.state === 'gameEnd') break;
      if (humanSteps === 2) await shot(page, 'mid-game');
      if (humanSteps === 4) {
        // Refresh in the middle of the match: the stored session recovers.
        const before = state;
        await page.reload();
        await page.evaluate(() => window.localSevenWondersDuelReady);
        state = await waitForHumanTurn(page);
        assert.equal(state.sessionId, before.sessionId);
        assert.equal(state.revision, before.revision);
        const restoredAi = await page.evaluate(() => window.localSevenWondersDuelSession.getSession().ai);
        assert.deepEqual(restoredAi, opening.session.ai);
        evidence.events.push({ event: 'reload recovered', revision: state.revision });
      }
      if (humanSteps === 6) {
        // Archive outage for one save: the step stays in the outbox, the
        // indicator says so, and it is delivered once the server is back.
        const outage = await routeOnce(page, '**/local/matches/*', 'PUT', route => route.abort());
        const move = await humanMove(page, trace);
        humanSteps += 1;
        const retrying = await waitFor(async () => {
          const current = await tableState(page);
          return current.archive.state === 'retrying' ? current : null;
        }, 'archive retry indicator', 30000, 50).catch(() => null);
        await outage.remove();
        state = await waitForHumanTurn(page);
        const delivered = await waitArchived(page, state.revision);
        evidence.events.push({
          event: 'archive outage recovered',
          move: move.choice.action,
          retryingShown: Boolean(retrying),
          retryingText: retrying?.archive.text ?? null,
          deliveredRevision: delivered.revision,
        });
        continue;
      }
      if (humanSteps === 9 && !aiFailure) {
        // Arm one failed AI decision: the next AI request fails, the table
        // pauses, then retries the same decision with a new worker.
        aiFailure = await routeOnce(page, '**/local/ai-action', 'POST', route => route.fulfill({
          status: 503,
          contentType: 'application/json',
          body: JSON.stringify({ ok: false, request_id: null, error: { code: 'worker_failed', message: 'injected AI failure' } }),
        }));
        aiFailure.revisionBefore = state.revision;
      }
      const move = await humanMove(page, trace);
      if (move.payment) evidence.events.push({ event: 'payment chosen', payment: move.payment });
      humanSteps += 1;
    }
    assert.ok(aiFailure?.handled, 'the injected AI failure was exercised');
    evidence.humanSteps = humanSteps;
    evidence.thinkingTitles = [...thinking].slice(0, 5);
    await shot(page, 'final');
    const final = await waitArchived(page, state.revision);
    const record = (await fetchJson(page, `/local/matches/${matchId}`)).body.match;
    assert.equal(record.status, 'finished');
    assert.equal(record.revision, final.revision);
    assert.equal(record.canonicalHistory.length, final.historyLength);
    evidence.finalRevision = record.revision;
    evidence.terminal = record.terminal;
    evidence.rootSeed = record.rootSeed;
    evidence.ai = record.ai;
    evidence.events.push({ event: 'finished and archived', revision: record.revision, terminal: record.terminal });

    // A second match against 602, left in progress.
    state = await startMatch(page, 's2-602');
    const secondId = state.sessionId;
    assert.notEqual(secondId, matchId);
    state = await waitForHumanTurn(page);
    await humanMove(page, []);
    state = await waitForHumanTurn(page);
    await waitArchived(page, state.revision);
    const second = { matchId: secondId, revision: state.revision, historyLength: state.historyLength };
    evidence.secondMatch = second;

    // Replay the first match from the history list while the second is live.
    await page.click('#local-open-history');
    await page.waitForSelector(`#local-history-list li[data-match-id="${matchId}"]`);
    const listed = await page.textContent(`#local-history-list li[data-match-id="${matchId}"]`);
    assert.match(listed, /won|Draw/);
    await page.click(`#local-history-list li[data-match-id="${matchId}"] button:has-text("Replay")`);
    await page.waitForFunction(() => document.documentElement.dataset.localArchiveReady === 'true');
    const replayState = () => page.evaluate(() => ({ ...window.localSevenWondersDuelArchiveReplay,
      title: document.getElementById('pagemaintitletext').textContent,
      log: document.querySelectorAll('#local-game-log-entries li').length,
      locked: document.getElementById('game_play_area').inert }));
    const waitCursor = cursor => page.waitForFunction(cursor =>
      window.localSevenWondersDuelArchiveReplay?.cursor === cursor
      && document.documentElement.dataset.localArchiveReady === 'true', cursor);
    const zero = await replayState();
    assert.equal(zero.cursor, 0);
    assert.equal(zero.total, record.revision);
    assert.equal(zero.locked, true);
    const steps = [];
    for (let cursor = 1; cursor <= 3; cursor += 1) {
      await page.click('#local-archive-next');
      await waitCursor(cursor);
      steps.push(await replayState());
    }
    await page.click('#local-archive-previous');
    await waitCursor(2);
    await page.click('#local-archive-last');
    await waitCursor(record.revision);
    const last = await replayState();
    assert.equal(last.stateName, 'gameEnd');
    assert.match(last.title, /won|Draw/);
    await shot(page, 'replay-final');
    await page.click('#local-archive-first');
    await waitCursor(0);
    evidence.replay = { zero, steps, last };

    const exported = await page.evaluate(async href => {
      const response = await fetch(href);
      return { disposition: response.headers.get('content-disposition'), body: await response.json() };
    }, await page.getAttribute('#local-archive-export', 'href'));
    assert.match(exported.disposition, /attachment/);
    assert.deepEqual(exported.body.canonicalHistory, record.canonicalHistory);
    assert.equal(exported.body.rootSeed, record.rootSeed);
    if (policyId === 'dinoboard-expert') {
      assert.equal(exported.body.ai.simulations, Number(simulations ?? 100));
      assert.equal(exported.body.session.ai.simulations, Number(simulations ?? 100));
      assert.equal(exported.body.ai.worldCap, Number(worldCap ?? 32));
      assert.equal(exported.body.session.ai.worldCap, Number(worldCap ?? 32));
    }
    evidence.export = { disposition: exported.disposition, steps: exported.body.steps.length };

    // Leaving the replay returns to the live second match, unchanged.
    await page.click('#local-archive-exit');
    state = await waitForHumanTurn(page);
    assert.equal(state.sessionId, secondId);
    assert.equal(state.revision, second.revision);
    assert.equal(state.historyLength, second.historyLength);
    const secondRecord = (await fetchJson(page, `/local/matches/${secondId}`)).body.match;
    assert.equal(secondRecord.revision, second.revision);
    evidence.events.push({ event: 'returned to live match unchanged', revision: state.revision });
    evidence.pageErrors = page.errors;
    return evidence;
  } finally {
    await browser.close();
  }
}

async function runReplay(matchId) {
  const browser = await openBrowser();
  try {
    // A fresh browser profile: no localStorage from the browser that played.
    const context = await browser.newContext();
    const page = await openPage(context);
    const record = (await fetchJson(page, `/local/matches/${matchId}`)).body.match;
    const frames = (await fetchJson(page, `/local/matches/${matchId}/replay`)).body;
    await page.evaluate(() => {
      if (document.getElementById('local-ai-setup').open) document.getElementById('local-ai-setup').close();
    });
    await page.click('#local-open-history');
    await page.waitForSelector(`#local-history-list li[data-match-id="${matchId}"]`);
    await page.click(`#local-history-list li[data-match-id="${matchId}"] button:has-text("Replay")`);
    await page.waitForFunction(() => document.documentElement.dataset.localArchiveReady === 'true');
    const visited = [];
    for (let cursor = 0; cursor <= record.revision; cursor += 1) {
      if (cursor > 0) {
        await page.keyboard.press('ArrowRight');
        await page.waitForFunction(cursor => window.localSevenWondersDuelArchiveReplay?.cursor === cursor
          && document.documentElement.dataset.localArchiveReady === 'true', cursor);
      }
      const view = await page.evaluate(() => window.localSevenWondersDuelArchiveReplay);
      visited.push(view.activePlayerId);
    }
    assert.deepEqual(visited, frames.frames.map(frame => frame.activePlayerId));
    for (let cursor = record.revision - 1; cursor >= record.revision - 5; cursor -= 1) {
      await page.click('#local-archive-previous');
      await page.waitForFunction(cursor => window.localSevenWondersDuelArchiveReplay?.cursor === cursor
        && document.documentElement.dataset.localArchiveReady === 'true', cursor);
    }
    await page.click('#local-archive-last');
    await page.waitForFunction(total => window.localSevenWondersDuelArchiveReplay?.cursor === total
      && document.documentElement.dataset.localArchiveReady === 'true', record.revision);
    const final = await page.evaluate(() => ({
      title: document.getElementById('pagemaintitletext').textContent,
      state: window.localSevenWondersDuel.gamedatas.gamestate.name,
      situation: window.localSevenWondersDuel.gamedatas.playersSituation,
      storage: localStorage.getItem('sevenwondersduel.localAiSession.v1'),
    }));
    assert.equal(final.state, 'gameEnd');
    assert.equal(Number(final.situation[1].score), record.terminal.scores[1]);
    assert.equal(Number(final.situation[2].score), record.terminal.scores[2]);
    assert.equal(final.situation.winner === undefined ? null : Number(final.situation.winner),
      record.terminal.winnerPlayerId);
    assert.equal(final.storage, null, 'viewing a replay must not create a live match');
    await shot(page, 'replay-after-rebuild');
    const after = (await fetchJson(page, `/local/matches/${matchId}`)).body.match;
    assert.equal(after.updatedAt, record.updatedAt, 'replay must not modify the archive');
    return {
      matchId,
      steps: record.revision,
      visitedFrames: visited.length,
      terminal: record.terminal,
      finalTitle: final.title,
      pageErrors: page.errors,
    };
  } finally {
    await browser.close();
  }
}

async function runContinue(matchId) {
  const browser = await openBrowser();
  try {
    // Another browser profile picks up an unfinished match from the archive.
    const context = await browser.newContext();
    const page = await openPage(context);
    const before = (await fetchJson(page, `/local/matches/${matchId}`)).body.match;
    assert.equal(before.status, 'in_progress');
    await page.evaluate(() => {
      if (document.getElementById('local-ai-setup').open) document.getElementById('local-ai-setup').close();
    });
    await page.click('#local-open-history');
    const row = `#local-history-list li[data-match-id="${matchId}"]`;
    await page.waitForSelector(row);
    await page.click(`${row} button:has-text("Continue")`);
    let state = await waitForHumanTurn(page);
    assert.equal(state.sessionId, matchId);
    assert.equal(state.revision, before.revision);
    await humanMove(page, []);
    state = await waitForHumanTurn(page);
    await waitArchived(page, state.revision);
    const after = (await fetchJson(page, `/local/matches/${matchId}`)).body.match;
    assert.ok(after.revision > before.revision);
    assert.deepEqual(after.canonicalHistory.slice(0, before.canonicalHistory.length), before.canonicalHistory);
    assert.equal(after.createdAt, before.createdAt);
    return { matchId, revisionBefore: before.revision, revisionAfter: after.revision, pageErrors: page.errors };
  } finally {
    await browser.close();
  }
}

// A slow AI turn and a timed-out one, with every answer from the real runner.
// The server runs AI workers through slow-ai-runner.mjs: Greedy decision 1 is
// held for 8 s and decision 2 for 45 s once, past its 30 s budget.
async function runSlow() {
  const browser = await openBrowser();
  const evidence = { policy: 'greedy:v1', events: [] };
  try {
    const context = await browser.newContext();
    const page = await openPage(context);
    await checkCatalog(page);
    let state = await startMatch(page, 'greedy:v1');
    evidence.matchId = state.sessionId;
    evidence.humanSeat = state.humanSeat;
    const trace = [];
    const titles = [];
    let timeout = null;
    while (state.nextAiDecisionIndex === null || state.nextAiDecisionIndex < 4) {
      const started = Date.now();
      state = await waitForHumanTurn(page, 180000);
      titles.push(...state.thinkingTitles);
      if (state.paused) {
        const message = await page.evaluate(() => document.getElementById('local-ai-paused-message').textContent);
        await shot(page, 'ai-timed-out');
        timeout = { message, waitedSeconds: (Date.now() - started) / 1000, title: state.title,
          nextAiDecisionIndex: state.nextAiDecisionIndex };
        await page.click('#local-ai-retry');
        await page.waitForFunction(() => document.getElementById('local-ai-paused').hidden, null, { timeout: 120000 });
        continue;
      }
      if (state.state === 'gameEnd') break;
      evidence.events.push({ revision: state.revision, nextAiDecisionIndex: state.nextAiDecisionIndex,
        seconds: (Date.now() - started) / 1000 });
      if (state.nextAiDecisionIndex >= 4) break;
      await humanMove(page, trace);
    }
    await waitArchived(page, state.revision);
    const record = (await fetchJson(page, `/local/matches/${state.sessionId}`)).body.match;
    const seconds = titles.map(title => Number(title.match(/· (\d+) s$/)?.[1] ?? -1));
    evidence.thinkingTitles = [...new Set(titles)];
    evidence.maxThinkingSeconds = Math.max(...seconds);
    evidence.timeout = timeout;
    evidence.archivedRevision = record.revision;
    evidence.aiSteps = record.steps.filter(step => step.actor === 'ai').map(step => step.canonicalActions);
    assert.ok(evidence.maxThinkingSeconds >= 7, `slow decision shown for ${evidence.maxThinkingSeconds} s`);
    assert.ok(timeout, 'the stalled decision did not pause the table');
    assert.match(timeout.message, /timed out after 30 seconds/);
    assert.ok(record.nextAiDecisionIndex >= 3, 'the retried decision was not archived');
    assert.equal(state.paused, false);
    evidence.pageErrors = page.errors;
    assert.deepEqual(page.errors, []);
    await shot(page, 'after-retry');
    return evidence;
  } finally {
    await browser.close();
  }
}

// Opens a saved position in the browser and plays its next step: either the
// AI moves (the position file comes from a search for PHP-dealt positions
// where the AI answers with a construction plus its Decree payment), or the
// human makes the given construction and picks the payment in the dialog.
async function runPosition(path) {
  const { readFile } = await import('node:fs/promises');
  const position = JSON.parse(await readFile(path, 'utf8'));
  const browser = await openBrowser();
  try {
    const context = await browser.newContext();
    const page = await openPage(context);
    const created = await page.evaluate(async position => {
      const { createAiSession, policyContract, aiPolicies } = await import('/local/ai-session.mjs');
      const runtime = async request => (await fetch('/local/php-runtime', {
        method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(request),
      })).json();
      const replay = await runtime({
        type: 'replay', rootSeed: position.rootSeed, canonicalHistory: position.history,
        viewerId: position.humanSeat + 1, rulesOnly: true,
      });
      if (!replay.ok) throw new Error(replay.error);
      const policy = aiPolicies.find(candidate => candidate.id === position.policy);
      const session = {
        ...createAiSession({ snapshot: replay.snapshot, humanSeat: position.humanSeat, rootSeed: position.rootSeed,
          ai: policyContract(policy) }),
        revision: position.history.filter(action => !action.startsWith('choose_payment_symbol(')).length,
        canonicalHistory: position.history,
        nextAiDecisionIndex: position.decisionIndex,
      };
      const response = await fetch(`/local/matches/${session.sessionId}`, {
        method: 'PUT', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ session }),
      });
      return { status: response.status, body: await response.json(), matchId: session.sessionId };
    }, position);
    assert.equal(created.status, 200, JSON.stringify(created.body));
    const matchId = created.matchId;
    await page.evaluate(() => {
      if (document.getElementById('local-ai-setup').open) document.getElementById('local-ai-setup').close();
    });
    await page.click('#local-open-history');
    const row = `#local-history-list li[data-match-id="${matchId}"]`;
    await page.waitForSelector(row);
    await page.click(`${row} button:has-text("Continue")`);
    let state = await waitForHumanTurn(page, 300000);
    assert.equal(state.paused, false, state.title);
    let paymentDialog = null;
    if (position.humanMove) {
      // The human constructs and answers the Decree payment dialog; both are
      // committed and archived as one step.
      const before = state.revision;
      await page.evaluate(move => {
        const game = window.localSevenWondersDuel;
        window.__e2eMove = { done: false, failed: null };
        game.ajaxcall(`/sevenwondersduel/sevenwondersduel/${move.action}.html`, move.data, game,
          () => { window.__e2eMove.done = true; },
          (_error, message) => { window.__e2eMove.failed = message; });
      }, position.humanMove);
      await page.waitForFunction(() => document.getElementById('local-payment-choice').open, null, { timeout: 60000 });
      await shot(page, 'payment-dialog');
      paymentDialog = await page.evaluate(symbolName => {
        const buttons = [...document.querySelectorAll('#local-payment-options button')];
        const labels = buttons.map(button => button.textContent);
        const button = buttons.find(candidate => candidate.textContent.startsWith(symbolName));
        button.click();
        return { labels, clicked: button.textContent };
      }, position.humanMove.paymentLabel);
      await waitFor(async () => (await tableState(page)).revision > before
        || (await page.evaluate(() => window.__e2eMove.failed)), 'the human payment step', 60000);
      assert.equal(await page.evaluate(() => window.__e2eMove.failed), null);
      state = await waitForHumanTurn(page, 300000);
    }
    await waitArchived(page, state.revision);
    const record = (await fetchJson(page, `/local/matches/${matchId}`)).body.match;
    const step = record.steps[position.history.filter(action => !action.startsWith('choose_payment_symbol(')).length];
    await shot(page, 'after-step');
    assert.equal(step.actor, position.humanMove ? 'human' : 'ai');
    assert.deepEqual(step.canonicalActions, position.actions);
    assert.equal(step.canonicalActions.length, 2);
    assert.match(step.canonicalActions[1], /^choose_payment_symbol\(/);
    assert.deepEqual(page.errors, []);
    return {
      matchId,
      policy: position.policy,
      rootSeed: position.rootSeed,
      humanSeat: position.humanSeat,
      decisionIndex: position.decisionIndex,
      humanMove: position.humanMove ?? null,
      paymentDialog,
      expectedActions: position.actions,
      archivedStep: step,
      nextSteps: record.steps.slice(record.steps.indexOf(step) + 1, record.steps.indexOf(step) + 3),
      ai: record.ai,
      thinkingTitles: state.thinkingTitles,
      pageErrors: page.errors,
    };
  } finally {
    await browser.close();
  }
}

// Two browsers continue the same match and play different moves. The one
// whose save no longer fits the archive shows a conflict, keeps its moves,
// and saves them as a new match; the other line stays in the original record.
// Two browsers continue one match and play different moves. Browser A keeps
// its moves either with the fork button (via=button) or, after starting
// another match, by continuing the saved match from History (via=continue),
// which must keep A's unsaved moves as a new match before loading the saved
// line.
async function runFork(via) {
  assert.ok(['button', 'continue'].includes(via), `unknown --via ${via}`);
  const browser = await openBrowser();
  try {
    const contextA = await browser.newContext();
    const pageA = await openPage(contextA);
    await checkCatalog(pageA);
    let stateA = await startMatch(pageA, 'greedy:v1');
    const matchId = stateA.sessionId;
    // Browser A plays until it is about to take a card from the draft pool
    // while another card is also available, so the other browser can take a
    // different card at the same step.
    const traceA = [];
    let planned = null;
    let alternative = null;
    for (let turn = 0; turn < 60; turn += 1) {
      stateA = await waitForHumanTurn(pageA);
      assert.notEqual(stateA.state, 'gameEnd');
      ({ planned, alternative } = await pageA.evaluate(async trace => {
        const { chooseAction } = await import('/local/auto-player.mjs');
        const game = window.localSevenWondersDuel;
        const session = window.localSevenWondersDuelSession.getSession();
        const planned = chooseAction({ gamedatas: game.gamedatas, snapshot: session.snapshot }, 'civilian', trace);
        const other = (game.gamedatas.gamestate.args?.draftpool?.cards ?? [])
          .find(card => card.available && card.building !== planned.data?.buildingId);
        return {
          planned,
          alternative: planned.action === 'actionDiscardBuilding' && other
            ? { action: 'actionDiscardBuilding', data: { buildingId: other.building } }
            : null,
        };
      }, traceA));
      if (alternative) break;
      await humanMove(pageA, traceA);
    }
    assert.ok(alternative, 'no step with two available cards');
    await waitArchived(pageA, stateA.revision);

    const contextB = await browser.newContext();
    const pageB = await openPage(contextB);
    await pageB.evaluate(() => {
      if (document.getElementById('local-ai-setup').open) document.getElementById('local-ai-setup').close();
    });
    await pageB.click('#local-open-history');
    await pageB.waitForSelector(`#local-history-list li[data-match-id="${matchId}"]`);
    await pageB.click(`#local-history-list li[data-match-id="${matchId}"] button:has-text("Continue")`);
    let stateB = await waitForHumanTurn(pageB);
    assert.equal(stateB.revision, stateA.revision);
    const moveB = await humanMove(pageB, [], alternative);
    stateB = await waitForHumanTurn(pageB);
    await waitArchived(pageB, stateB.revision);
    const archivedB = (await fetchJson(pageB, `/local/matches/${matchId}`)).body.match;

    const moveA = await humanMove(pageA, traceA, planned);
    const conflict = await waitFor(async () => {
      const state = await tableState(pageA);
      const forkVisible = await pageA.evaluate(() => !document.getElementById('local-archive-fork').hidden);
      return state.archive.state === 'conflict' && forkVisible ? state : null;
    }, 'the conflict in browser A', 120000);
    await shot(pageA, 'conflict');
    const outbox = await pageA.evaluate(key => Object.keys(JSON.parse(localStorage.getItem(key) ?? '{}')),
      'sevenwondersduel.localMatchOutbox.v1');
    assert.ok(outbox.includes(matchId), 'the diverging moves left the outbox');
    if (via === 'continue') {
      return await forkViaContinue({ pageA, pageB, matchId, stateA, archivedB, moveA, moveB, conflict, outbox });
    }

    await pageA.click('#local-archive-fork');
    const forked = await waitFor(async () => {
      const state = await tableState(pageA);
      return state.sessionId && state.sessionId !== matchId && state.archive.state === 'saved' && !state.busy
        ? state : null;
    }, 'the new match in browser A', 180000);
    await waitForHumanTurn(pageA);
    const forkRecord = (await fetchJson(pageA, `/local/matches/${forked.sessionId}`)).body.match;
    const original = (await fetchJson(pageA, `/local/matches/${matchId}`)).body.match;
    const prefix = stateA.revision;
    assert.deepEqual(forkRecord.steps.slice(0, prefix), original.steps.slice(0, prefix).map((step, index) => ({
      ...step, archivedAt: forkRecord.steps[index].archivedAt,
    })));
    assert.notDeepEqual(forkRecord.steps[prefix].canonicalActions, original.steps[prefix].canonicalActions);
    assert.equal(forkRecord.rootSeed, original.rootSeed);
    assert.equal(forkRecord.humanSeat, original.humanSeat);
    assert.deepEqual(original.canonicalHistory.slice(0, archivedB.canonicalHistory.length), archivedB.canonicalHistory);
    const outboxAfter = await pageA.evaluate(key => Object.keys(JSON.parse(localStorage.getItem(key) ?? '{}')),
      'sevenwondersduel.localMatchOutbox.v1');
    await shot(pageA, 'after-fork');
    assert.deepEqual(pageA.errors, []);
    assert.deepEqual(pageB.errors, []);
    return {
      matchId,
      forkedMatchId: forked.sessionId,
      divergedAtStep: prefix + 1,
      browserB: moveB.choice,
      browserA: moveA.choice,
      conflictText: conflict.archive.text,
      originalRevision: original.revision,
      forkRevision: forkRecord.revision,
      outboxBeforeFork: outbox,
      outboxAfterFork: outboxAfter,
      pageErrors: [...pageA.errors, ...pageB.errors],
    };
  } finally {
    await browser.close();
  }
}

async function forkViaContinue({ pageA, pageB, matchId, stateA, archivedB, moveA, moveB, conflict, outbox }) {
  const outboxKey = 'sevenwondersduel.localMatchOutbox.v1';
  await waitForHumanTurn(pageA);
  const lineA = await pageA.evaluate(({ key, id }) => JSON.parse(localStorage.getItem(key))[id], { key: outboxKey, id: matchId });
  assert.ok(lineA, 'browser A has no unsaved copy of the match');
  // Start another match; the diverging copy stays in the outbox.
  const other = await startMatch(pageA, 'greedy:v1');
  assert.notEqual(other.sessionId, matchId);
  const outboxWithOther = await pageA.evaluate(key => Object.keys(JSON.parse(localStorage.getItem(key) ?? '{}')), outboxKey);
  assert.ok(outboxWithOther.includes(matchId), 'starting another match dropped the diverging moves');
  await waitForHumanTurn(pageA);

  await pageA.click('#local-open-history');
  const continueButton = `#local-history-list li[data-match-id="${matchId}"] button:has-text("Continue")`;
  await pageA.waitForSelector(continueButton);
  await pageA.click(continueButton);
  const resumed = await waitFor(async () => {
    const state = await tableState(pageA);
    return state.sessionId === matchId && !state.busy && state.revision >= archivedB.revision ? state : null;
  }, 'the saved line in browser A', 180000);
  await waitForHumanTurn(pageA);

  const kept = await waitFor(async () => {
    const { matches } = (await fetchJson(pageA, '/local/matches')).body;
    for (const match of matches) {
      if ([matchId, other.sessionId].includes(match.matchId)) continue;
      const record = (await fetchJson(pageA, `/local/matches/${match.matchId}`)).body.match;
      if (JSON.stringify(record.canonicalHistory) === JSON.stringify(lineA.canonicalHistory)) return record;
    }
    return null;
  }, 'the kept copy of browser A in the archive', 120000);
  const original = (await fetchJson(pageA, `/local/matches/${matchId}`)).body.match;
  const resumedHistory = await pageA.evaluate(() => window.localSevenWondersDuelSession.getSession().canonicalHistory);
  assert.equal(kept.rootSeed, original.rootSeed);
  assert.equal(kept.humanSeat, original.humanSeat);
  assert.equal(kept.revision, lineA.revision);
  assert.deepEqual(original.canonicalHistory.slice(0, archivedB.canonicalHistory.length), archivedB.canonicalHistory);
  assert.deepEqual(resumedHistory.slice(0, archivedB.canonicalHistory.length), archivedB.canonicalHistory);
  const outboxAfter = await waitFor(async () => {
    const keys = await pageA.evaluate(key => Object.keys(JSON.parse(localStorage.getItem(key) ?? '{}')), outboxKey);
    return keys.length === 0 ? keys : null;
  }, 'an empty outbox in browser A', 60000);
  await waitFor(async () => {
    const text = await pageA.evaluate(() => document.getElementById('local-game-log-entries').textContent);
    return text.includes(`kept as match ${kept.matchId}`) ? text : null;
  }, 'the game log entry naming the kept match', 60000);
  await shot(pageA, 'after-continue');
  assert.deepEqual(pageA.errors, []);
  assert.deepEqual(pageB.errors, []);
  return {
    via: 'continue',
    matchId,
    otherMatchId: other.sessionId,
    keptMatchId: kept.matchId,
    keptRevision: kept.revision,
    divergedAtStep: stateA.revision + 1,
    browserB: moveB.choice,
    browserA: moveA.choice,
    conflictText: conflict.archive.text,
    originalRevision: original.revision,
    resumedRevision: resumed.revision,
    outboxBeforeContinue: outbox,
    outboxWithOtherMatch: outboxWithOther,
    outboxAfter,
    pageErrors: [...pageA.errors, ...pageB.errors],
  };
}

// Undo takes back the last human move and the AI's replies, twice in a row and
// while the AI is thinking; a second browser that still holds the undone
// steps follows the match after a reload.
async function runUndo(policyId) {
  const browser = await openBrowser();
  try {
    const contextA = await browser.newContext();
    const pageA = await openPage(contextA);
    let state = await startMatch(pageA, policyId);
    const trace = [];
    const positions = [];
    for (let turn = 0; turn < 5; turn += 1) {
      state = await waitForHumanTurn(pageA);
      positions.push(state);
      await humanMove(pageA, trace);
    }
    state = await waitForHumanTurn(pageA);
    await waitArchived(pageA, state.revision);
    const played = state;

    const contextB = await browser.newContext({ storageState: await contextA.storageState() });
    const pageB = await openPage(contextB);
    assert.equal((await waitForHumanTurn(pageB)).sessionId, played.sessionId);

    const undo = async expected => {
      const from = (await tableState(pageA)).sessionId;
      const started = Date.now();
      await pageA.click('#local-undo');
      const undone = await waitFor(async () => {
        const current = await tableState(pageA);
        const enabled = await pageA.evaluate(() => !document.getElementById('local-undo').disabled);
        return current.sessionId !== from && !current.busy && enabled ? current : null;
      }, 'the undone position', 120000);
      assert.equal(undone.revision, expected.revision);
      assert.equal(undone.state, expected.state);
      assert.equal(undone.error, '');
      assert.equal(undone.activePlayerId, undone.humanSeat + 1);
      await waitArchived(pageA, undone.revision);
      return { sessionId: undone.sessionId, revision: undone.revision, seconds: (Date.now() - started) / 1000 };
    };
    const first = await undo(positions[4]);
    const second = await undo(positions[3]);
    await shot(pageA, 'after-undo');

    await pageB.reload();
    await pageB.evaluate(() => window.localSevenWondersDuelReady);
    const followed = await waitForHumanTurn(pageB);
    assert.equal(followed.sessionId, second.sessionId);
    assert.equal(followed.revision, second.revision);

    // Undo right after a move, before or during the AI's reply.
    await humanMove(pageA, []);
    const whileBusy = await undo(positions[3]);
    // The table is still playable.
    await humanMove(pageA, []);
    const last = await waitForHumanTurn(pageA);
    await waitArchived(pageA, last.revision);
    const listed = (await fetchJson(pageA, '/local/matches')).body.matches.map(match => match.matchId);
    assert.ok(listed.includes(last.sessionId));
    for (const old of [played.sessionId, first.sessionId, second.sessionId]) assert.ok(!listed.includes(old));
    assert.deepEqual(pageA.errors, []);
    assert.deepEqual(pageB.errors, []);
    return { policy: policyId, played: played.sessionId, playedRevision: played.revision, first, second, whileBusy, lastRevision: last.revision };
  } finally {
    await browser.close();
  }
}

// Hovering a face-up draft card shows both construction costs, also while the
// card is covered and while the table is locked (a replay, like an AI turn).
async function runTooltips() {
  const browser = await openBrowser();
  try {
    const page = await openPage(await browser.newContext());
    let state = await startMatch(page, 'greedy:v1');
    const trace = [];
    for (let turn = 0; turn < 40; turn += 1) {
      state = await waitForHumanTurn(page);
      if (state.state === 'playerTurn') break;
      await humanMove(page, trace);
    }
    assert.equal(state.state, 'playerTurn');
    await waitArchived(page, state.revision);

    const popup = () => page.evaluate(() => {
      const node = document.getElementById('dijit__MasterTooltip_0');
      if (!node || node.hidden) return null;
      const box = node.getBoundingClientRect();
      return {
        text: node.textContent.replace(/\s+/g, ' ').trim(),
        inside: box.left >= 0 && box.top >= 0 && box.right <= innerWidth && box.bottom <= innerHeight,
      };
    });
    // A point where the card itself is on top: a covered card shows only a part.
    const point = id => page.evaluate(id => {
      const area = document.getElementById('game_play_area');
      const locked = area.inert;
      area.inert = false;
      const node = document.querySelector(`#draftpool [data-building-id="${id}"]`);
      node.scrollIntoView({ block: 'center' });
      const box = node.getBoundingClientRect();
      let found = null;
      for (let y = box.top + 4; y < box.bottom && !found; y += 4) {
        for (let x = box.left + 4; x < box.right && !found; x += 4) {
          if (document.elementFromPoint(x, y)?.closest('[data-building-id]') === node) found = { x, y };
        }
      }
      area.inert = locked;
      // Scrolling closes a tooltip, so let its event pass first.
      return new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(() => resolve(found))));
    }, id);
    const leave = async () => {
      await page.mouse.move(2, 2);
      await waitFor(async () => !(await popup()), 'the tooltip to close', 5000, 50);
    };
    const checkCards = async label => {
      const cards = await page.evaluate(() => window.localSevenWondersDuel.gamedatas.draftpool.cards
        .filter(card => card.building !== undefined)
        .map(card => ({ building: card.building, available: card.available, cost: card.cost })));
      const human = await page.evaluate(() => Number(window.localSevenWondersDuel.me_id));
      const show = cost => (Number(cost) === 0 ? '✓' : String(cost));
      const checked = [];
      for (const available of [false, true]) {
        for (const card of cards.filter(candidate => candidate.available === available).slice(0, 3)) {
          const at = await point(card.building);
          assert.ok(at, `card ${card.building} is not visible`);
          await page.mouse.move(at.x, at.y);
          const shown = await waitFor(popup, `the tooltip of card ${card.building}`, 5000, 50);
          assert.match(shown.text, /Current construction cost for opponent.*Current construction cost for you/);
          const totals = await page.evaluate(() => [...document.querySelectorAll('#dijit__MasterTooltip_0 .cardinfos .coin')]
            .filter(coin => /Total/.test(coin.previousElementSibling?.textContent ?? '')).map(coin => coin.textContent.trim()));
          assert.deepEqual(totals, [show(card.cost[3 - human]), show(card.cost[human])], `card ${card.building}`);
          assert.equal(shown.inside, true);
          // Only a card that can be taken shows its costs on the card itself.
          assert.equal(await page.evaluate(id => getComputedStyle(document.querySelector(
            `#draftpool [data-building-id="${id}"] .draftpool_building_cost.me`)).display, card.building),
          available ? 'block' : 'none');
          if (checked.length === 0) await shot(page, label);
          checked.push({ ...card, totals });
          await leave();
        }
      }
      assert.ok(checked.some(card => !card.available) && checked.some(card => card.available));
      return checked;
    };
    const live = await checkCards('covered-card');

    // A click closes the tooltip; a rebuilt table does not keep an old one.
    const covered = await point(live[0].building);
    await page.mouse.move(covered.x, covered.y);
    await waitFor(popup, 'the tooltip before the click', 5000, 50);
    await page.mouse.click(covered.x, covered.y);
    assert.equal(await popup(), null);
    await leave();
    await page.mouse.move(covered.x, covered.y);
    await waitFor(popup, 'the tooltip before the move', 5000, 50);
    await humanMove(page, trace);
    state = await waitForHumanTurn(page);
    assert.equal(await popup(), null);

    await waitArchived(page, state.revision);
    await page.click('#local-open-history');
    await page.click(`#local-history-list li[data-match-id="${state.sessionId}"] button:has-text("Replay")`);
    await page.waitForFunction(() => document.documentElement.dataset.localArchiveReady === 'true');
    await page.click('#local-archive-last');
    await page.waitForFunction(() => document.documentElement.dataset.localArchiveReady === 'true'
      && window.localSevenWondersDuelArchiveReplay.cursor === window.localSevenWondersDuelArchiveReplay.total);
    assert.equal(await page.evaluate(() => document.getElementById('game_play_area').inert), true);
    const locked = await checkCards('locked-table');
    assert.equal(await page.evaluate(() => document.getElementById('game_play_area').inert), true);
    assert.deepEqual(page.errors, []);
    return { matchId: state.sessionId, live, locked };
  } finally {
    await browser.close();
  }
}

// The original BGA replay viewer still opens a capture by table ID (served
// from LOCAL_PLAY_BGA_REPLAYS) and from a file.
async function runBgaReplay(tableId) {
  const browser = await openBrowser();
  try {
    const context = await browser.newContext();
    const page = await context.newPage();
    await page.setViewportSize({ width: 1440, height: 900 });
    page.errors = [];
    page.on('pageerror', error => page.errors.push(error.message));
    await page.goto(`${base}/local/?replay=${tableId}`);
    await page.waitForFunction(() => document.documentElement.dataset.localReplayReady === 'true', null, { timeout: 60000 });
    const opened = await page.evaluate(() => ({ ...window.localSevenWondersDuelReplay }));
    assert.equal(String(opened.tableId), String(tableId));
    const positions = [opened.cursor];
    for (let index = 0; index < 5; index += 1) {
      await page.click('#local-replay-next');
      await page.waitForFunction(cursor => window.localSevenWondersDuelReplay?.cursor === cursor
        && document.documentElement.dataset.localReplayReady === 'true', positions.at(-1) + 1);
      positions.push(await page.evaluate(() => window.localSevenWondersDuelReplay.cursor));
    }
    await page.click('#local-replay-previous');
    await page.waitForFunction(cursor => window.localSevenWondersDuelReplay?.cursor === cursor, positions.at(-1) - 1);
    await shot(page, 'bga-by-table-id');

    // The same capture through the file picker.
    const text = await page.evaluate(async id => (await fetch(`/local/replays/${id}.json`)).text(), tableId);
    const fresh = await context.newPage();
    fresh.errors = [];
    fresh.on('pageerror', error => fresh.errors.push(error.message));
    await fresh.goto(`${base}/local/`);
    await fresh.waitForFunction(() => typeof window.localSevenWondersDuelReady !== 'undefined');
    await fresh.evaluate(() => window.localSevenWondersDuelReady?.catch(() => null));
    await fresh.setInputFiles('#local-replay-file', { name: `${tableId}.json`, mimeType: 'application/json',
      buffer: Buffer.from(text) });
    await fresh.waitForFunction(id => String(window.localSevenWondersDuelReplay?.tableId) === String(id)
      && document.documentElement.dataset.localReplayReady === 'true', tableId, { timeout: 60000 });
    const fromFile = await fresh.evaluate(() => ({ ...window.localSevenWondersDuelReplay }));
    await shot(fresh, 'bga-from-file');
    assert.deepEqual(page.errors, []);
    assert.deepEqual(fresh.errors, []);
    return { tableId, total: opened.total, visited: positions, fromFile, pageErrors: [...page.errors, ...fresh.errors] };
  } finally {
    await browser.close();
  }
}

const started = Date.now();
let result;
if (command === 'opponents') result = await runOpponents();
else if (command === 'full-match') result = await runFullMatch(option('policy', 'greedy:v1'));
else if (command === 'replay') result = await runReplay(option('match'));
else if (command === 'continue') result = await runContinue(option('match'));
else if (command === 'slow') result = await runSlow();
else if (command === 'fork') result = await runFork(option('via', 'button'));
else if (command === 'undo') result = await runUndo(option('policy', 'greedy:v1'));
else if (command === 'tooltips') result = await runTooltips();
else if (command === 'position') result = await runPosition(option('position'));
else if (command === 'bga-replay') result = await runBgaReplay(option('table'));
else throw new Error(`Unknown command ${command}`);
result = { command, base, seconds: (Date.now() - started) / 1000, ...result };
if (out) {
  await mkdir(dirname(out), { recursive: true });
  await writeFile(out, `${JSON.stringify(result, null, 2)}\n`);
}
console.log(JSON.stringify({ command, ok: true, seconds: result.seconds }));
