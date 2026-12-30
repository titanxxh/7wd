import { setupLibrary } from './replay-library.mjs';
import { createBrowserSession } from './browser-session.mjs';
import {
  replayView,
  parseBgaReplay,
  stateFromNotification,
} from './bga-replay.mjs';
import {
  flipReplayBoard, markHiddenCards, openHiddenCards, prepareReplayState, setupOmniscientBoard,
} from './replay-perspective.mjs';
import { dispatchNotifications } from './notification-flow.mjs';
import { recoverAiSession } from './ai-recovery.mjs';
import {
  aiSessionStorageKey,
  createAiSession,
  createRandomId,
  defaultDinoSimulations,
  defaultDinoWorldCap,
  dinoBoardExpertPolicy,
  drawHumanSeat,
  drawRootSeed,
  maxDinoSimulations,
  policyLabel,
} from './ai-session.mjs';
import { createMatchArchiveClient, historyExtends } from './match-archive-client.mjs';

const errorPanel = document.getElementById('local-runtime-error');
const undoButton = document.getElementById('local-undo');
const newGameButton = document.getElementById('local-new-game');
const openReplayButton = document.getElementById('local-open-replay');
const setupOpenReplayButton = document.getElementById('local-ai-open-replay');
const replayFileInput = document.getElementById('local-replay-file');
const replayPicker = document.getElementById('local-view-picker');
const viewSelect = document.getElementById('local-replay-view');
const secretsButton = document.getElementById('local-replay-secrets');
const replayControls = document.getElementById('local-replay-controls');
const replayPreviousButton = document.getElementById('local-replay-previous');
const replayNextButton = document.getElementById('local-replay-next');
const replayPosition = document.getElementById('local-replay-position');
const setupDialog = document.getElementById('local-ai-setup');
const setupError = document.getElementById('local-ai-setup-error');
const startButton = document.getElementById('local-ai-start');
const dinoSimulations = document.getElementById('local-dino-simulations');
const dinoWorldCap = document.getElementById('local-dino-world-cap');

function bindDinoPresets(input, defaultValue) {
  input.max = String(maxDinoSimulations);
  input.defaultValue = String(defaultValue);
  const buttons = input.closest('.local-dino-budget').querySelectorAll('button');
  function update() {
    for (const button of buttons) {
      button.setAttribute('aria-pressed', String(Number(button.value) === input.valueAsNumber));
    }
  }
  for (const button of buttons) {
    if (!button.value) button.value = button.textContent;
    button.addEventListener('click', () => {
      input.value = button.value;
      update();
    });
  }
  input.addEventListener('input', update);
  update();
}
bindDinoPresets(dinoSimulations, defaultDinoSimulations);
bindDinoPresets(dinoWorldCap, defaultDinoWorldCap);

const paymentDialog = document.getElementById('local-payment-choice');
const paymentOptions = document.getElementById('local-payment-options');
const pausedOverlay = document.getElementById('local-ai-paused');
const pausedMessage = document.getElementById('local-ai-paused-message');
const retryButton = document.getElementById('local-ai-retry');
const pausedNewGameButton = document.getElementById('local-ai-paused-new-game');
const gameLogEntries = document.getElementById('local-game-log-entries');
const gameLogEmpty = document.getElementById('local-game-log-empty');
// The game log fills the window below the status bar, which grows when it wraps.
const runtimeBar = document.querySelector('.local-runtime-bar');
const tableFrame = document.querySelector('.local-table-frame');
new ResizeObserver(() => {
  tableFrame.style.setProperty('--local-bar-height', `${runtimeBar.offsetHeight}px`);
}).observe(runtimeBar);
// Keep showing the newest entry when the log is resized, unless the reader
// has scrolled up to older ones.
let gameLogPinned = true;
gameLogEntries.addEventListener('scroll', () => {
  gameLogPinned = gameLogEntries.scrollHeight - gameLogEntries.clientHeight - gameLogEntries.scrollTop < 4;
});
new ResizeObserver(() => {
  if (gameLogPinned) gameLogEntries.scrollTop = gameLogEntries.scrollHeight;
}).observe(gameLogEntries);
let playArea = document.getElementById('game_play_area');
let productionWindowListeners = [];
let undoing = false;
let replacementBaseline = null;
let pausedSession = null;
let activeReplay = null;
let archiveReplay = null;
let thinkingClock = null;
const archiveStatusNode = document.getElementById('local-archive-status');
const archiveForkButton = document.getElementById('local-archive-fork');
const historyDialog = document.getElementById('local-history');
const historyList = document.getElementById('local-history-list');
const historyStatus = document.getElementById('local-history-status');
const archiveControls = document.getElementById('local-archive-controls');
const archivePosition = document.getElementById('local-archive-position');
const archiveExport = document.getElementById('local-archive-export');
const archiveButtons = {
  first: document.getElementById('local-archive-first'),
  previous: document.getElementById('local-archive-previous'),
  next: document.getElementById('local-archive-next'),
  last: document.getElementById('local-archive-last'),
  exit: document.getElementById('local-archive-exit'),
};

function storedMatchSession() {
  try {
    return JSON.parse(localStorage.getItem(aiSessionStorageKey)) ?? null;
  } catch {
    return null;
  }
}

function currentMatchId() {
  const live = window.localSevenWondersDuelSession?.getSession?.().sessionId;
  if (live) return live;
  return storedMatchSession()?.sessionId ?? null;
}

const archiveStatusText = {
  saving: status => `Saving step ${status.revision}…`,
  saved: status => `Saved · step ${status.revision}${status.status === 'finished' ? ' · final' : ''}`,
  retrying: status => `Not saved (step ${status.revision}) · retrying`,
  stale: status => `Behind · archive at step ${status.storedRevision ?? '?'}`,
  conflict: status => `Conflict · step ${status.revision} not saved`,
  rejected: status => `Rejected · step ${status.revision} not saved`,
  forked: status => `Other moves kept as a new match`,
};

function showArchiveStatus(status) {
  if (!status || status.matchId !== currentMatchId()) return;
  archiveStatusNode.dataset.state = status.state;
  const text = archiveStatusText[status.state]?.(status) ?? status.state;
  archiveStatusNode.textContent = status.localCopy === false ? `${text} · browser storage full` : text;
  archiveStatusNode.title = [text, status.message].filter(Boolean).join('\n');
  archiveForkButton.hidden = status.state !== 'conflict';
  if (['stale', 'conflict', 'rejected', 'forked'].includes(status.state)) {
    appendGameLog(`Archive: ${status.message}`);
  }
}

const archiveClient = createMatchArchiveClient({ onStatus: showArchiveStatus });
window.localSevenWondersDuelArchive = archiveClient;

function refreshArchiveStatus() {
  const matchId = currentMatchId();
  const status = matchId ? archiveClient.status(matchId) : null;
  if (status) {
    showArchiveStatus({ matchId, ...status });
  } else {
    archiveStatusNode.dataset.state = 'idle';
    archiveStatusNode.textContent = '—';
    archiveStatusNode.title = '';
    archiveForkButton.hidden = true;
  }
}

// Another browser continued this match from the archive and played a
// different line, so this browser's moves cannot be added to that record.
// Keep them as a separate match: same seed, seats, AI and history, new ID.
// The live match is used when it is open; otherwise (a replay is shown, or
// recovery has not finished or failed) the match stored in this browser.
async function saveLiveMatchAsNew() {
  const source = window.localSevenWondersDuelSession?.getSession?.() ?? storedMatchSession();
  if (!source?.sessionId) {
    showError(new Error('This browser has no match to save as a new one.'));
    return;
  }
  const fork = { ...source, sessionId: createRandomId() };
  archiveForkButton.disabled = true;
  try {
    localStorage.setItem(aiSessionStorageKey, JSON.stringify(fork));
    // Queue the new match before forgetting the old copy, so the moves are
    // always in the outbox or the archive.
    archiveClient.save(fork);
    archiveClient.discard(source.sessionId);
    archiveForkButton.hidden = true;
    clearArchiveReplay();
    window.localSevenWondersDuelSession?.dispose?.();
    window.localSevenWondersDuelReady = resumeStoredMatch();
    const game = await window.localSevenWondersDuelReady;
    appendGameLog(game
      ? `Archive: this browser's moves are saved as a new match (${fork.sessionId})`
      : `Archive: this browser's moves are queued as match ${fork.sessionId}, but the match could not be reopened`);
  } finally {
    archiveForkButton.disabled = false;
  }
}
archiveForkButton.addEventListener('click', () => {
  saveLiveMatchAsNew().catch(showError);
});

function updateUndoButton() {
  const session = window.localSevenWondersDuelSession?.getSession?.();
  undoButton.disabled = undoing || !session
    || session.canonicalHistory.length === session.nextAiDecisionIndex;
}

// Take back the last human move and every AI move after it, also while the AI
// is thinking. The server keeps the undone line and returns the match under a
// new ID.
async function undoLastMove() {
  if (undoing || !window.localSevenWondersDuelSession) return;
  undoing = true;
  updateUndoButton();
  try {
    await window.localSevenWondersDuelSession.settle();
    const live = window.localSevenWondersDuelSession;
    const session = live?.getSession();
    if (!session) return;
    const aiToMove = session.snapshot.activePlayerId !== session.humanSeat + 1;
    live.dispose();
    document.getElementById('pagemaintitletext').textContent = 'Undoing your last move…';
    let failure = null;
    try {
      const response = await fetch(`/local/matches/${session.sessionId}/undo`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ session }),
      });
      const body = await response.json();
      if (!response.ok || !body.ok) throw new Error(body.error?.message ?? `Undo failed (HTTP ${response.status})`);
      if (storedMatchSession()?.sessionId !== session.sessionId) {
        throw new Error('Another tab opened a different match');
      }
      localStorage.setItem(aiSessionStorageKey, JSON.stringify(body.session));
      appendGameLog(`Undo: back to step ${body.session.revision} (from step ${session.revision})`);
    } catch (error) {
      failure = error;
    }
    // A worker that is still thinking about the undone position would hold up
    // the reopened match, so it is replaced.
    window.localSevenWondersDuelReady = resumeStoredMatch({ restartWorker: aiToMove });
    await window.localSevenWondersDuelReady;
    if (failure) showError(failure);
  } finally {
    undoing = false;
    updateUndoButton();
  }
}
undoButton.addEventListener('click', () => {
  undoLastMove().catch(showError);
});

// Another browser may have undone steps of this match, which then continues
// under a new ID. Moves that the old record does not hold are never replaced.
async function followUndo(session) {
  let current = session;
  try {
    for (;;) {
      const response = await fetch(`/local/matches/${current.sessionId}`);
      const { match } = await response.json();
      if (!match?.supersededBy
          || !historyExtends(current.canonicalHistory, match.canonicalHistory)) return current;
      const next = await (await fetch(`/local/matches/${match.supersededBy}`)).json();
      if (!next.match) return current;
      current = next.match.session;
    }
  } catch {
    return current;
  }
}

function startThinkingClock(node, policy, decisionIndex) {
  const key = `${policy.id}:${decisionIndex}`;
  if (thinkingClock?.key !== key) {
    stopThinkingClock();
    thinkingClock = { key, started: Date.now(), timer: null, node };
  }
  thinkingClock.node = node;
  const render = () => {
    const seconds = Math.floor((Date.now() - thinkingClock.started) / 1000);
    thinkingClock.node.textContent =
      `${policyName(policy)} is thinking · decision ${decisionIndex} · ${seconds} s`;
  };
  render();
  thinkingClock.timer ??= setInterval(() => thinkingClock && render(), 1000);
}

function stopThinkingClock() {
  if (!thinkingClock) return;
  clearInterval(thinkingClock.timer);
  thinkingClock = null;
}

const paymentNames = {
  coin: 'Coin',
  clay: 'Clay',
  wood: 'Wood',
  stone: 'Stone',
  glass: 'Glass',
  papyrus: 'Papyrus',
};

paymentDialog.addEventListener('cancel', event => event.preventDefault());

function choosePayment(options) {
  paymentOptions.replaceChildren();
  document.getElementById('local-payment-status').textContent = 'Choose a Decree payment symbol.';
  return new Promise(resolve => {
    for (const option of options) {
      const button = document.createElement('button');
      button.type = 'button';
      button.textContent = `${paymentNames[option.symbol]} · ${option.totalCost} coins`;
      button.addEventListener('click', () => {
        for (const candidate of paymentOptions.querySelectorAll('button')) candidate.disabled = true;
        document.getElementById('local-payment-status').textContent =
          `Saving ${paymentNames[option.symbol]} payment…`;
        resolve(option.symbol);
      }, { once: true });
      paymentOptions.append(button);
    }
    paymentDialog.showModal();
  });
}

function finishPayment(symbol, saved) {
  paymentDialog.close();
  paymentOptions.replaceChildren();
  document.getElementById('local-payment-status').textContent = saved
    ? `${paymentNames[symbol]} payment saved.`
    : 'Payment was not saved.';
}

function policyName(policy) {
  return policyLabel(policy);
}

function appendGameLog(message) {
  const entry = document.createElement('li');
  entry.textContent = message;
  gameLogEntries.append(entry);
  gameLogEmpty.hidden = true;
  gameLogEntries.scrollTop = gameLogEntries.scrollHeight;
  gameLogPinned = true;
}

function clearGameLog() {
  gameLogEntries.replaceChildren();
  gameLogEmpty.hidden = false;
}

function normalizeResponse(response) {
  const payloads = [response.gamedatas, ...(response.notifications || []).map(notification => notification.args)];
  for (const payload of payloads) {
    for (const decree of payload?.decreesSituation || []) {
      decree.location_arg = String(decree.location_arg);
    }
    for (const chamber of Object.values(payload?.senateAction?.chambers || {})) {
      for (const decree of chamber.revealDecrees || []) decree.position = String(decree.position);
    }
  }
  return response;
}

async function callRuntime(request) {
  const response = await fetch('/local/php-runtime', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(request),
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || `Local runtime returned ${response.status}`);
  return normalizeResponse(result);
}

async function callPolicies(verifyId = null) {
  const query = verifyId === null ? '' : `?verify=${encodeURIComponent(verifyId)}`;
  const response = await fetch(`/local/ai-policies${query}`);
  const result = await response.json();
  if (!response.ok || !result.ok) throw new Error(result.error || 'AI policy check failed');
  return result.policies;
}

function applyPolicyStatuses(policies) {
  for (const input of setupDialog.querySelectorAll('input[name="local-ai"]')) {
    const policy = policies.find(candidate => candidate.id === input.value);
    input.disabled = policy?.available !== true;
    const reason = setupDialog.querySelector(`[data-policy-reason="${input.value}"]`);
    reason.textContent = policy?.available === false ? policy.reason : '';
  }
}

function refreshPolicies(verifyId = null) {
  return callPolicies(verifyId).then(policies => {
    applyPolicyStatuses(policies);
    return policies;
  });
}

async function callAi(payload, { restartWorker = false } = {}) {
  const response = await fetch('/local/ai-action', {
    method: 'POST',
    headers: {
      'content-type': 'application/json',
      ...(restartWorker ? { 'x-local-ai-restart': '1' } : {}),
    },
    body: JSON.stringify(payload),
  });
  return response.json();
}

function showError(error) {
  const message = error instanceof Error ? error.stack || error.message : String(error);
  errorPanel.textContent = message;
  errorPanel.hidden = false;
  if (setupDialog.open) setupError.textContent = message;
  console.error(error);
}

function clearError() {
  errorPanel.hidden = true;
  errorPanel.textContent = '';
  setupError.textContent = '';
}

function showAiPause(failure, session) {
  if (!failure) {
    pausedOverlay.hidden = true;
    pausedMessage.textContent = '';
    pausedSession = null;
    return;
  }
  clearError();
  pausedSession = session;
  pausedMessage.textContent = `${failure.code}: ${failure.message}`;
  retryButton.disabled = false;
  pausedOverlay.hidden = false;
  retryButton.focus();
}

retryButton.addEventListener('click', async () => {
  const session = pausedSession;
  if (!session || retryButton.disabled) return;
  retryButton.disabled = true;
  pausedMessage.textContent = 'Retrying the same decision with a new worker…';
  try {
    await session.retryAiTurn();
  } catch (error) {
    showError(error);
    retryButton.disabled = false;
  }
});

pausedNewGameButton.addEventListener('click', () => newGameButton.click());

function openSetup() {
  if (!setupDialog.open) setupDialog.showModal();
  refreshPolicies().catch(showError);
}

function installViewHtml(html, flipPlayers) {
  const template = document.createElement('template');
  template.innerHTML = html.replace(/@import\s+(?:url\()?[^;]+;/gi, '');
  for (const script of template.content.querySelectorAll('script')) {
    (0, eval)(script.textContent);
    script.remove();
  }
  if (flipPlayers) flipReplayBoard(template.content, flipPlayers);
  playArea.replaceChildren(template.content.cloneNode(true));
}

function updateShell(response, session, readOnly = false) {
  const humanId = session.humanSeat + 1;
  document.getElementById('local-active-player-label').textContent = readOnly ? 'View' : 'Human';
  document.getElementById('local-active-player').textContent = readOnly
    ? response.gamedatas.players[humanId].name
    : `Player ${humanId}`;
  document.getElementById('local-game-state').textContent = response.gamedatas.gamestate.name;
  document.getElementById('local-game-state').title = response.gamedatas.gamestate.name;
  for (const [playerId, player] of Object.entries(response.gamedatas.players)) {
    const human = Number(playerId) === humanId;
    const name = readOnly ? player.name : (human ? 'You' : policyName(session.ai));
    const score = response.gamedatas.playersSituation?.[playerId]?.score
      ?? player.score ?? player.player_score ?? 0;
    const nameNode = document.getElementById(`player_name_${playerId}`);
    const scoreNode = document.getElementById(`player_score_${playerId}`);
    const seatNode = document.getElementById(`local-seat-${playerId}`);
    if (nameNode) nameNode.textContent = name;
    if (scoreNode) scoreNode.textContent = score;
    const south = readOnly ? human : Number(playerId) === 1;
    if (seatNode) seatNode.textContent = `${south ? 'South seat' : 'North seat'} · ${name}`;
    // The game labels the "who begins the next Age" buttons with the BGA
    // player names; use the same names as the player panels.
    const startButtonLabel = document.querySelector(
      `#select_start_player .action_button[data-player-id="${playerId}"] span`,
    );
    if (startButtonLabel) startButtonLabel.textContent = name;
  }
}

function disposeGame(game, listeners) {
  if (game) {
    clearTimeout(game.windowResizeTimeoutId);
    clearTimeout(game.autoUpdateScaleTimeoutId);
  }
  for (const [type, listener, options] of listeners) {
    window.removeEventListener(type, listener, options);
  }
}

function setupGame(game, gamedatas) {
  const addEventListener = window.addEventListener;
  window.addEventListener = function (type, listener, options) {
    productionWindowListeners.push([type, listener, options]);
    return addEventListener.call(this, type, listener, options);
  };
  try {
    game.setup(gamedatas);
  } finally {
    window.addEventListener = addEventListener;
  }
}

async function build(response, aiSession, { beforePublish = null, readOnly = false } = {}) {
  if (!response.ok) throw new Error(response.error || 'Local runtime failed');
  const animatorNames = ['CoinAnimator', 'CubeAnimator', 'MilitaryTrackAnimator'];
  const productionGameClass = window.bgagame?.sevenwondersduel;
  const previous = {
    playArea,
    pageTitle: document.getElementById('page-title'),
    playerBoards: document.getElementById('player_boards'),
    game: window.localSevenWondersDuel,
    session: window.localSevenWondersDuelSession,
    listeners: productionWindowListeners,
    activePlayerId: window.localBga.activePlayerId,
    archiveMode: window.g_archive_mode,
    activeClass: document.body.classList.contains('current_player_is_active'),
    ready: document.documentElement.dataset.localRuntimeReady,
    activePlayerLabel: document.getElementById('local-active-player-label').textContent,
    activePlayerText: document.getElementById('local-active-player').textContent,
    gameStateText: document.getElementById('local-game-state').textContent,
    rootStyle: document.documentElement.getAttribute('style'),
    hadProductionGameInstance: productionGameClass
      ? Object.prototype.hasOwnProperty.call(productionGameClass, 'instance')
      : false,
    productionGameInstance: productionGameClass?.instance,
    animatorInstances: animatorNames.map(name => {
      const Animator = window.bgagame?.[name];
      return {
        name,
        hadInstance: Animator
          ? Object.prototype.hasOwnProperty.call(Animator.prototype, 'instance')
          : false,
        instance: Animator?.prototype.instance,
      };
    }),
  };
  const staged = {
    playArea: previous.playArea.cloneNode(false),
    pageTitle: previous.pageTitle.cloneNode(true),
    playerBoards: previous.playerBoards.cloneNode(true),
  };
  const eventScope = window.localBga.beginEventScope();
  previous.playArea.replaceWith(staged.playArea);
  previous.pageTitle.replaceWith(staged.pageTitle);
  previous.playerBoards.replaceWith(staged.playerBoards);
  playArea = staged.playArea;
  productionWindowListeners = [];
  let game;
  try {
    window.g_archive_mode = readOnly;
    window.localBga.activePlayerId = response.snapshot.activePlayerId;
    installViewHtml(response.viewHtml, response.flipPlayers);

    const animatorClasses = [];
    for (const name of animatorNames) {
      animatorClasses.push(await window.localBga.loadAmdModule(`/modules/js/${name}.js`));
    }
    animatorClasses.forEach(Animator => delete Animator.prototype.instance);
    const Game = await window.localBga.loadAmdModule('/sevenwondersduel.js');
    game = new Game();
    game.player_id = aiSession.humanSeat + 1;
    game.instantaneousMode = readOnly;
    if (readOnly) prepareReplayState(response.gamedatas.gamestate);
    if (readOnly && response.omniscient) setupOmniscientBoard(game);
    const getAvailableDimensions = game.getAvailableDimensions.bind(game);
    game.getAvailableDimensions = () => {
      const dimensions = getAvailableDimensions();
      dimensions[0] = Math.min(dimensions[0], playArea.clientWidth);
      return dimensions;
    };
    document.body.classList.toggle('current_player_is_active', game.isCurrentPlayerActive());
    game.prefs = {};
    game.scoreCtrl = {};
    for (const playerId of Object.keys(response.gamedatas.players)) {
      const counter = new window.ebg.counter();
      counter.create(`player_score_${playerId}`);
      game.scoreCtrl[playerId] = counter;
    }

    setupGame(game, response.gamedatas);
    const state = response.gamedatas.gamestate;
    game.onEnteringState(state.name, { args: state.args || {} });
    game.removeActionButtons();
    if (!readOnly) game.onUpdateActionButtons(state.name, state.args || {});
    game.updatePageTitle();

    const sameSession = !readOnly
      && previous.session?.getSession().sessionId === aiSession.sessionId
      && previous.session.getLifecycle().active;
    const sessionPlayArea = playArea;
    const sessionPageTitleText = document.getElementById('pagemaintitletext');
    const sessionGeneralActions = document.getElementById('generalactions');
    const sessionPlayerBoards = document.getElementById('player_boards');
    let thinking = false;
    let paused = false;
    const updateInteractionLock = () => {
      const locked = readOnly || thinking || paused;
      sessionPlayArea.inert = locked;
      sessionGeneralActions.inert = locked;
      sessionPlayerBoards.inert = locked;
      sessionPlayArea.setAttribute('aria-busy', String(thinking));
    };
    let session = null;
    if (readOnly) {
      game.ajaxcall = () => {};
    } else {
      session = createBrowserSession({
        game,
        session: aiSession,
        lifecycle: sameSession ? previous.session.getLifecycle() : undefined,
        callRuntime,
        rebuild: build,
        choosePayment,
        finishPayment,
        setThinking(value) {
          thinking = value;
          updateInteractionLock();
          if (value) {
            startThinkingClock(sessionPageTitleText, aiSession.ai, session.getSession().nextAiDecisionIndex);
          } else {
            stopThinkingClock();
          }
        },
        onCommitted(committed) {
          archiveClient.save(committed);
        },
        onAiPaused(failure) {
          paused = failure !== null;
          updateInteractionLock();
          showAiPause(failure, session);
          if (failure) sessionPageTitleText.textContent = 'AI turn paused';
        },
        onError: showError,
        onLog: appendGameLog,
        onNotificationError(error) {
          console.warn(error);
        },
      });
      session.install();
    }
    const aiThinking = !readOnly
      && response.gamedatas.gamestate.name !== 'gameEnd'
      && response.snapshot.activePlayerId !== aiSession.humanSeat + 1;
    thinking = aiThinking;
    paused = session !== null && session.getPaused() !== null;
    updateInteractionLock();
    if (paused) {
      sessionPageTitleText.textContent = 'AI turn paused';
    } else if (aiThinking) {
      startThinkingClock(sessionPageTitleText, aiSession.ai, session.getSession().nextAiDecisionIndex);
    }
    updateShell(response, aiSession, readOnly);
    clearError();
    beforePublish?.();
    if (!sameSession) previous.session?.dispose();
    disposeGame(previous.game, previous.listeners);
    window.localBga.commitEventScope(eventScope);
    document.documentElement.dataset.localRuntimeReady = 'true';
    window.localSevenWondersDuel = game;
    window.localSevenWondersDuelSession = session;
    updateUndoButton();
    if (!session?.getPaused()) showAiPause(null, session);
    return game;
  } catch (error) {
    disposeGame(game, productionWindowListeners);
    window.localBga.rollbackEventScope(eventScope);
    staged.playArea.replaceWith(previous.playArea);
    staged.pageTitle.replaceWith(previous.pageTitle);
    staged.playerBoards.replaceWith(previous.playerBoards);
    playArea = previous.playArea;
    productionWindowListeners = previous.listeners;
    window.localBga.activePlayerId = previous.activePlayerId;
    window.g_archive_mode = previous.archiveMode;
    document.body.classList.toggle('current_player_is_active', previous.activeClass);
    document.documentElement.dataset.localRuntimeReady = previous.ready;
    document.getElementById('local-active-player-label').textContent = previous.activePlayerLabel;
    document.getElementById('local-active-player').textContent = previous.activePlayerText;
    document.getElementById('local-game-state').textContent = previous.gameStateText;
    if (previous.rootStyle === null) {
      document.documentElement.removeAttribute('style');
    } else {
      document.documentElement.setAttribute('style', previous.rootStyle);
    }
    const currentProductionGameClass = window.bgagame?.sevenwondersduel;
    if (currentProductionGameClass) {
      if (previous.hadProductionGameInstance) {
        currentProductionGameClass.instance = previous.productionGameInstance;
      } else {
        delete currentProductionGameClass.instance;
      }
    }
    for (const animator of previous.animatorInstances) {
      const Animator = window.bgagame?.[animator.name];
      if (!Animator) continue;
      if (animator.hadInstance) {
        Animator.prototype.instance = animator.instance;
      } else {
        delete Animator.prototype.instance;
      }
    }
    window.localSevenWondersDuel = previous.game;
    window.localSevenWondersDuelSession = previous.session;
    throw error;
  }
}

function updateViewPicker() {
  const replay = activeReplay ?? archiveReplay;
  const visible = Boolean(replay?.names);
  replayPicker.hidden = !visible;
  document.getElementById('local-active-player').parentElement.hidden = visible;
  if (replay?.view !== 'all') document.querySelector('#local-hidden-cards dl').replaceChildren();
  if (!visible) return;
  const selected = replay.view;
  if (viewSelect.dataset.source !== replay.source) {
    viewSelect.replaceChildren(
      new Option('P1 · ' + replay.names[1], '1'),
      new Option('P2 · ' + replay.names[2], '2'),
      new Option('Omniscient', 'all'),
    );
    viewSelect.dataset.source = replay.source;
  }
  viewSelect.value = selected;
  viewSelect.disabled = replay.busy;
  secretsButton.hidden = selected !== 'all';
  secretsButton.disabled = replay.busy;
}

secretsButton.addEventListener('click', () => {
  const replay = activeReplay ?? archiveReplay;
  if (!replay || replay.busy || replay.view !== 'all') return;
  openHiddenCards(window.localSevenWondersDuel, replay);
});

function updateReplayControls() {
  updateViewPicker();
  if (!activeReplay) {
    replayControls.hidden = true;
    document.documentElement.dataset.localReplayReady = 'false';
    delete window.localSevenWondersDuelReplay;
    return;
  }
  replayControls.hidden = false;
  replayPreviousButton.disabled = activeReplay.busy || activeReplay.cursor === 0;
  replayNextButton.disabled = activeReplay.busy || activeReplay.cursor === activeReplay.frames.length;
  replayPosition.textContent = `${activeReplay.cursor} / ${activeReplay.frames.length}`;
  const moveId = activeReplay.cursor === 0
    ? activeReplay.capture.replay.initial_move_id
    : activeReplay.frames[activeReplay.cursor - 1].move_id;
  window.localSevenWondersDuelReplay = {
    tableId: activeReplay.capture.source.table_id,
    view: activeReplay.view,
    cursor: activeReplay.cursor,
    moveId,
    total: activeReplay.frames.length,
  };
  document.documentElement.dataset.localReplayReady = String(!activeReplay.busy);
}

function applyReplayState(game, notification) {
  const state = stateFromNotification(game.gamedatas, notification);
  if (!state) return;
  game.onLeavingState?.(game.gamedatas.gamestate.name);
  prepareReplayState(state);
  game.gamedatas.gamestate = state;
  window.localBga.activePlayerId = state.active_player;
  document.body.classList.toggle('current_player_is_active', game.isCurrentPlayerActive());
  const handlerName = `onEnter${state.name.charAt(0).toUpperCase()}${state.name.slice(1)}`;
  const hidePrivateHandler = state.type === 'activeplayer' && !game.isCurrentPlayerActive();
  if (hidePrivateHandler) game[handlerName] = undefined;
  try {
    game.onEnteringState(state.name, { args: state.args });
  } catch (error) {
    console.warn(`Replay state handler failed for ${state.name}:`, error);
  } finally {
    if (hidePrivateHandler) delete game[handlerName];
  }
  for (const [playerId, situation] of Object.entries(state.args.playersSituation ?? {})) {
    if (game.gamedatas.players[playerId] && situation?.score !== undefined) {
      document.getElementById(`player_score_${playerId}`).textContent = situation.score;
    }
  }
  game.removeActionButtons();
  game.updatePageTitle();
}

async function applyReplayFrame(game, frame) {
  await dispatchNotifications(game, frame.notifications, appendGameLog, true);
  // Public reveals animate the decree but don't replace the initial board data.
  for (const { args } of frame.notifications) {
    for (const chamber of Object.values(args.senateAction?.chambers ?? {})) {
      for (const { position } of chamber.revealDecrees ?? []) {
        const card = game.gamedatas.decreesSituation?.find(d => String(d.location_arg) === String(position));
        if (card?.hidden) delete card.hidden;
      }
    }
  }
  for (const state of frame.states) applyReplayState(game, state);
}

function replayResponse(replay) {
  const gamedatas = structuredClone(replay.initial);
  return {
    ok: true,
    snapshot: { activePlayerId: Number(gamedatas.gamestate.active_player) },
    gamedatas,
    viewHtml: replay.capture.replay.view_html,
    flipPlayers: replay.viewerId !== replay.capture.replay.viewer_id ? gamedatas.players : null,
    omniscient: replay.view === 'all',
    notifications: [],
  };
}

async function showReplayCursor(cursor, view = activeReplay?.view) {
  if (!activeReplay || activeReplay.busy
      || cursor < 0 || cursor > activeReplay.frames.length) return;
  activeReplay.busy = true;
  document.getElementById('local-open-history').disabled = true;
  openReplayButton.disabled = true;
  setupOpenReplayButton.disabled = true;
  newGameButton.disabled = true;
  updateReplayControls();
  try {
    if (!activeReplay.game || view !== activeReplay.view || cursor !== activeReplay.cursor + 1) {
      const projection = view === activeReplay.view ? activeReplay : replayView(activeReplay.capture, view);
      const response = replayResponse({ ...projection, capture: activeReplay.capture, view });
      const displaySession = {
        humanSeat: projection.viewerId - 1,
        sessionId: `bga-replay-${activeReplay.capture.source.table_id}`,
      };
      const game = await build(response, displaySession, { readOnly: true });
      if (projection !== activeReplay) Object.assign(activeReplay, projection);
      Object.assign(activeReplay, { view, game });
      activeReplay.cursor = 0;
      clearGameLog();
    }
    // Skip intermediate browser layouts when rebuilding the same move for a different seat.
    const catchingUp = cursor - activeReplay.cursor > 1;
    if (catchingUp) playArea.style.display = 'none';
    try {
      while (activeReplay.cursor < cursor) {
        await applyReplayFrame(
          activeReplay.game,
          structuredClone(activeReplay.frames[activeReplay.cursor]),
        );
        activeReplay.cursor += 1;
      }
    } catch (error) {
      activeReplay.game = null;
      throw error;
    } finally {
      if (catchingUp) playArea.style.removeProperty('display');
    }
    if (catchingUp) {
      activeReplay.game.updateLayout();
      activeReplay.game.autoUpdateScale();
    }
    if (view === 'all') markHiddenCards(activeReplay.game);
    document.getElementById('local-active-player').textContent = view === 'all'
      ? 'Omniscient' : activeReplay.names?.[view] ?? activeReplay.game.gamedatas.players[view].name;
    const moveId = activeReplay.cursor === 0
      ? activeReplay.capture.replay.initial_move_id
      : activeReplay.frames[activeReplay.cursor - 1].move_id;
    document.getElementById('local-game-state').textContent =
      activeReplay.game.gamedatas.gamestate.name;
    document.getElementById('pagemaintitletext').textContent =
      `BGA table ${activeReplay.capture.source.table_id} · move ${moveId}`;
    clearError();
  } finally {
    if (activeReplay) activeReplay.busy = false;
    document.getElementById('local-open-history').disabled = false;
    openReplayButton.disabled = false;
    setupOpenReplayButton.disabled = false;
    newGameButton.disabled = false;
    updateReplayControls();
  }
}

async function openReplayFile(file) {
  if (file.size > 64 * 1024 * 1024) throw new Error('Replay file is larger than 64 MiB');
  return openReplayText(await file.text());
}

async function openReplayText(text) {
  const capture = parseBgaReplay(text);
  clearArchiveReplay();
  const previousReplay = activeReplay;
  activeReplay = {
    capture,
    source: 'bga-' + capture.source.table_id,
    view: String(capture.replay.viewer_id),
    names: capture.replay.initial_states[1] && capture.replay.initial_states[2]
      ? Object.fromEntries([1, 2].map(id => [id, capture.replay.initial_states[id].players[id].name]))
      : null,
    ...replayView(capture, capture.replay.viewer_id),
    cursor: 0,
    game: null,
    busy: false,
  };
  try {
    await showReplayCursor(0);
    if (setupDialog.open) setupDialog.close();
  } catch (error) {
    activeReplay = previousReplay;
    updateReplayControls();
    throw error;
  }
}

function clearReplayMode() {
  activeReplay = null;
  updateReplayControls();
}

async function startNewMatch() {
  const selectedId = setupDialog.querySelector('input[name="local-ai"]:checked')?.value;
  const isDino = selectedId === dinoBoardExpertPolicy.id;
  if (isDino && (!dinoSimulations.reportValidity() || !dinoWorldCap.reportValidity())) return null;
  const simulations = dinoSimulations.valueAsNumber;
  const worldCap = dinoWorldCap.valueAsNumber;
  const storageBaseline = localStorage.getItem(aiSessionStorageKey);
  if (storageBaseline !== null && replacementBaseline !== storageBaseline) {
    if (!window.confirm('Replace the current recoverable AI match?')) {
      return window.localSevenWondersDuel ?? null;
    }
    replacementBaseline = storageBaseline;
  }
  startButton.disabled = true;
  newGameButton.disabled = true;
  document.documentElement.dataset.localRuntimeReady = 'false';
  clearError();
  try {
    const policies = await refreshPolicies(selectedId);
    const available = policies.find(policy => policy.id === selectedId && policy.available === true);
    if (!available) {
      const unavailable = policies.find(policy => policy.id === selectedId);
      throw new Error(`${policyLabel({ id: selectedId })} is unavailable: ${unavailable?.reason ?? 'policy contract mismatch'}`);
    }
    const rootSeed = drawRootSeed();
    const humanSeat = drawHumanSeat();
    const bootstrap = await callRuntime({
      type: 'bootstrap',
      seed: rootSeed,
      chance: { mode: 'record' },
    });
    if (!bootstrap.ok) throw new Error(bootstrap.error || 'Local bootstrap failed');
    const view = await callRuntime({
      type: 'view',
      snapshot: bootstrap.snapshot,
      viewerId: humanSeat + 1,
    });
    if (!view.ok) throw new Error(view.error || 'Local view failed');
    const aiSession = createAiSession({
      snapshot: view.snapshot,
      humanSeat,
      rootSeed,
      ai: isDino ? { ...available, simulations, worldCap } : available,
    });
    const game = await build(view, aiSession, {
      beforePublish() {
        if (localStorage.getItem(aiSessionStorageKey) !== storageBaseline) {
          throw new Error('Stored AI session changed while the new match was starting');
        }
        localStorage.setItem(aiSessionStorageKey, JSON.stringify(aiSession));
      },
    });
    clearReplayMode();
    clearArchiveReplay();
    clearGameLog();
    replacementBaseline = null;
    setupDialog.close();
    archiveClient.save(aiSession);
    refreshArchiveStatus();
    window.localSevenWondersDuelAiTurn = window.localSevenWondersDuelSession.playAiTurn();
    await window.localSevenWondersDuelAiTurn;
    return game;
  } catch (error) {
    showError(error);
    if (window.localSevenWondersDuel) {
      document.documentElement.dataset.localRuntimeReady = 'true';
    }
    throw error;
  } finally {
    startButton.disabled = false;
    newGameButton.disabled = false;
  }
}

async function resumeStoredMatch({ restartWorker = false } = {}) {
  let serialized = localStorage.getItem(aiSessionStorageKey);
  if (serialized === null) {
    openSetup();
    return null;
  }
  document.documentElement.dataset.localRuntimeReady = 'false';
  try {
    const stored = storedMatchSession();
    const current = stored?.sessionId ? await followUndo(stored) : stored;
    if (current !== stored) {
      serialized = JSON.stringify(current);
      localStorage.setItem(aiSessionStorageKey, serialized);
      appendGameLog(`Undo: this match continues from step ${current.revision}`);
    }
    const policies = await refreshPolicies();
    const recovered = await recoverAiSession({
      serialized,
      callRuntime,
      callAi: payload => callAi(payload, { restartWorker }),
      policies,
    });
    if (setupDialog.open) setupDialog.close();
    const game = await build(recovered.view, recovered.session);
    clearReplayMode();
    clearArchiveReplay();
    archiveClient.save(recovered.session);
    refreshArchiveStatus();
    if (recovered.shouldPlayAi) {
      window.localSevenWondersDuelAiTurn = window.localSevenWondersDuelSession.playAiTurn();
      await window.localSevenWondersDuelAiTurn;
    }
    return game;
  } catch (error) {
    showError(error);
    openSetup();
    return null;
  }
}

newGameButton.addEventListener('click', () => {
  const stored = localStorage.getItem(aiSessionStorageKey);
  if ((stored !== null || window.localSevenWondersDuelSession)
      && !window.confirm('Replace the current recoverable AI match?')) return;
  replacementBaseline = stored;
  openSetup();
});
const openLibrary = setupLibrary(replayFileInput);
for (const button of [openReplayButton, setupOpenReplayButton]) {
  button.addEventListener('click', () => openLibrary());
}
replayFileInput.addEventListener('change', () => {
  const [file] = replayFileInput.files;
  replayFileInput.value = '';
  if (!file) return;
  window.localSevenWondersDuelReady = openReplayFile(file).catch(error => {
    showError(error);
    return null;
  });
});
let replayStepQueue = Promise.resolve();
function queueReplayStep(delta, view) {
  const replay = activeReplay;
  if (!replay) return;
  replayStepQueue = replayStepQueue
    .then(() => {
      if (activeReplay !== replay) return undefined;
      return showReplayCursor(activeReplay.cursor + delta, view);
    })
    .catch(error => showError(error));
  window.localSevenWondersDuelReady = replayStepQueue;
}
replayPreviousButton.addEventListener('click', () => queueReplayStep(-1));
replayNextButton.addEventListener('click', () => queueReplayStep(1));
startButton.addEventListener('click', () => {
  window.localSevenWondersDuelReady = startNewMatch();
});
async function openReplayFromQuery() {
  const tableId = new URLSearchParams(window.location.search).get('replay');
  if (!tableId || !/^\d{1,12}$/.test(tableId)) return null;
  const response = await fetch(`/local/replays/${tableId}.json`);
  if (!response.ok) {
    throw new Error(`Replay ${tableId} is not available locally (HTTP ${response.status})`);
  }
  await openReplayText(await response.text());
  return tableId;
}

function formatResult(terminal, aiLabel) {
  if (!terminal) return 'in progress';
  const outcome = { win: 'You won', loss: `${aiLabel} won`, draw: 'Draw' }[terminal.humanResult]
    ?? terminal.humanResult;
  return `${outcome} · ${terminal.reason.replace('_', ' ')} · ${terminal.scores[1]}–${terminal.scores[2]}`;
}

function clearArchiveReplay() {
  archiveReplay = null;
  updateViewPicker();
  archiveControls.hidden = true;
  document.documentElement.dataset.localArchiveReady = 'false';
  delete window.localSevenWondersDuelArchiveReplay;
}

function updateArchiveControls() {
  if (!archiveReplay) {
    clearArchiveReplay();
    return;
  }
  updateViewPicker();
  const total = archiveReplay.data.frames.length - 1;
  archiveControls.hidden = false;
  archiveButtons.first.disabled = archiveReplay.busy || archiveReplay.cursor === 0;
  archiveButtons.previous.disabled = archiveReplay.busy || archiveReplay.cursor === 0;
  archiveButtons.next.disabled = archiveReplay.busy || archiveReplay.cursor === total;
  archiveButtons.last.disabled = archiveReplay.busy || archiveReplay.cursor === total;
  archivePosition.textContent = `${archiveReplay.cursor} / ${total}`;
  archiveExport.href = `/local/matches/${archiveReplay.matchId}/export`;
  archiveExport.setAttribute('download', `seven-wonders-duel-${archiveReplay.matchId}.json`);
  window.localSevenWondersDuelArchiveReplay = {
    matchId: archiveReplay.matchId,
    view: archiveReplay.view,
    cursor: archiveReplay.cursor,
    total,
    activePlayerId: archiveReplay.data.frames[archiveReplay.cursor].activePlayerId,
    stateName: window.localSevenWondersDuel?.gamedatas?.gamestate?.name,
  };
  document.documentElement.dataset.localArchiveReady = archiveReplay.busy ? 'false' : 'true';
}

async function showArchiveCursor(cursor, view = archiveReplay?.view) {
  const replay = archiveReplay;
  if (!replay || replay.busy) return;
  const total = replay.data.frames.length - 1;
  cursor = Math.max(0, Math.min(total, cursor));
  replay.busy = true;
  updateArchiveControls();
  try {
    const data = view === replay.view ? replay.data : await fetchArchiveReplay(replay.matchId, view);
    if (archiveReplay !== replay) return;
    const frame = data.frames[cursor];
    const response = normalizeResponse({
      ok: true,
      snapshot: { activePlayerId: frame.activePlayerId },
      gamedatas: structuredClone(frame.gamedatas),
      viewHtml: data.viewHtml,
      omniscient: view === 'all',
      notifications: [],
    });
    const humanSeat = data.match.humanSeat;
    const displaySession = { humanSeat: data.viewerId - 1, sessionId: `archive-${replay.matchId}`, ai: data.match.ai };
    const game = await build(response, displaySession, { readOnly: true });
    if (archiveReplay !== replay) return;
    Object.assign(replay, { data, cursor, view });
    if (view === 'all') markHiddenCards(game);
    const aiLabel = replay.data.match.ai.label ?? replay.data.match.ai.id;
    for (const playerId of [1, 2]) {
      const name = playerId === humanSeat + 1 ? 'You' : aiLabel;
      const nameNode = document.getElementById(`player_name_${playerId}`);
      const seatNode = document.getElementById(`local-seat-${playerId}`);
      if (nameNode) nameNode.textContent = name;
      if (seatNode) seatNode.textContent = `${playerId === data.viewerId ? 'South seat' : 'North seat'} · ${name}`;
    }
    clearGameLog();
    for (let index = 1; index <= cursor; index += 1) {
      for (const notification of replay.data.frames[index].notifications) {
        if (!notification.message) continue;
        const args = structuredClone(notification.args ?? {});
        let text;
        try {
          text = game.format_string_recursive?.(notification.message, args) ?? notification.message;
        } catch {
          text = notification.message;
        }
        appendGameLog(`Step ${index} · ${String(text).replace(/<[^>]*>/g, '')}`);
      }
    }
    const actor = frame.actor === null ? 'opening' : (frame.actor === 'human' ? 'your move' : `${aiLabel} move`);
    const ending = cursor === total && replay.data.match.status === 'finished'
      ? ` · ${formatResult(replay.data.match.terminal, aiLabel)}`
      : '';
    document.getElementById('pagemaintitletext').textContent =
      `Saved match · step ${cursor} / ${total} · ${actor}${ending}`;
    document.getElementById('local-active-player-label').textContent = 'Replay';
    document.getElementById('local-active-player').textContent = view === 'all'
      ? 'Omniscient' : `${replay.names?.[view] ?? 'You'} · Player ${view}`;
    clearError();
  } finally {
    replay.busy = false;
    if (archiveReplay === replay) updateArchiveControls();
  }
}

async function fetchArchiveReplay(matchId, view) {
  const response = await fetch(`/local/matches/${matchId}/replay` + (view ? '?view=' + view : ''));
  const data = await response.json();
  if (!response.ok || !data.ok) throw new Error(data.error?.message ?? `Replay failed (HTTP ${response.status})`);
  return data;
}

async function openArchiveReplay(matchId) {
  const data = await fetchArchiveReplay(matchId);
  clearReplayMode();
  if (historyDialog.open) historyDialog.close();
  if (setupDialog.open) setupDialog.close();
  showAiPause(null, null);
  const names = { 1: 'You', 2: 'You' };
  names[2 - data.match.humanSeat] = data.match.ai.label ?? data.match.ai.id;
  archiveReplay = { matchId, data, cursor: 0, busy: false, source: matchId,
    view: String(data.viewerId), names: data.match.status === 'finished' ? names : null };
  archiveStatusNode.dataset.state = 'idle';
  archiveStatusNode.textContent = 'Viewing saved match';
  await showArchiveCursor(0);
  return data.frames.length - 1;
}

let archiveStepQueue = Promise.resolve();
function queueArchiveStep(target, view) {
  const replay = archiveReplay;
  if (!replay) return;
  archiveStepQueue = archiveStepQueue
    .then(() => archiveReplay === replay ? showArchiveCursor(target(replay), view) : undefined)
    .catch(error => showError(error));
  window.localSevenWondersDuelReady = archiveStepQueue;
}
viewSelect.addEventListener('change', () => {
  if (activeReplay) queueReplayStep(0, viewSelect.value);
  else if (archiveReplay) queueArchiveStep(replay => replay.cursor, viewSelect.value);
});
archiveButtons.first.addEventListener('click', () => queueArchiveStep(() => 0));
archiveButtons.previous.addEventListener('click', () => queueArchiveStep(replay => replay.cursor - 1));
archiveButtons.next.addEventListener('click', () => queueArchiveStep(replay => replay.cursor + 1));
archiveButtons.last.addEventListener('click', () => queueArchiveStep(replay => replay.data.frames.length - 1));
archiveButtons.exit.addEventListener('click', () => {
  clearArchiveReplay();
  window.localSevenWondersDuelReady = resumeStoredMatch();
});
document.addEventListener('keydown', event => {
  if (!archiveReplay || event.target?.closest?.('input, select, textarea, dialog[open]')) return;
  if (event.key === 'ArrowLeft') queueArchiveStep(replay => replay.cursor - 1);
  if (event.key === 'ArrowRight') queueArchiveStep(replay => replay.cursor + 1);
});

function historyButton(label, onClick) {
  const button = document.createElement('button');
  button.type = 'button';
  button.textContent = label;
  button.addEventListener('click', onClick);
  return button;
}

async function continueArchivedMatch(matchId) {
  const stored = localStorage.getItem(aiSessionStorageKey);
  const storedId = currentMatchId();
  if (stored !== null && storedId !== matchId
      && !window.confirm('Switch this browser to the saved match? The current match stays in the archive.')) {
    return;
  }
  const response = await fetch(`/local/matches/${matchId}`);
  const body = await response.json();
  if (!response.ok || !body.ok) throw new Error(body.error?.message ?? 'Saved match is unavailable');
  if (body.match.status !== 'in_progress') throw new Error('Saved match is already finished');
  let session = body.match.session;
  // This browser may hold moves of the same match that the archive does not
  // have yet. If they continue the saved line, resume from them. If they
  // diverge, keep them as a new match before loading the saved line.
  const local = archiveClient.unsaved(matchId);
  let kept = null;
  if (local && historyExtends(session.canonicalHistory, local.canonicalHistory)) {
    session = local;
  } else if (local && !historyExtends(local.canonicalHistory, session.canonicalHistory)) {
    if (!window.confirm(`This browser has moves of this match (step ${local.revision}) `
        + 'that differ from the saved version. OK keeps them as a new match in History '
        + 'and loads the saved version; Cancel changes nothing.')) {
      return;
    }
    kept = archiveClient.keepAsNew(matchId);
  }
  localStorage.setItem(aiSessionStorageKey, JSON.stringify(session));
  if (historyDialog.open) historyDialog.close();
  clearArchiveReplay();
  window.localSevenWondersDuelSession?.dispose?.();
  window.localSevenWondersDuelReady = resumeStoredMatch();
  await window.localSevenWondersDuelReady;
  if (kept) appendGameLog(`Archive: this browser's other moves were kept as match ${kept.sessionId}`);
}

async function refreshHistory() {
  historyStatus.textContent = 'Loading…';
  const response = await fetch('/local/matches');
  const body = await response.json();
  if (!response.ok || !body.ok) throw new Error(body.error?.message ?? 'Match history is unavailable');
  historyList.replaceChildren();
  const currentId = currentMatchId();
  const liveRevision = window.localSevenWondersDuelSession?.getSession?.().revision ?? null;
  const pending = new Set(archiveClient.pending());
  for (const match of body.matches) {
    const item = document.createElement('li');
    item.dataset.matchId = match.matchId;
    const meta = document.createElement('div');
    meta.className = 'local-history-meta';
    const title = document.createElement('strong');
    const aiLabel = match.ai.label ?? match.ai.id;
    title.textContent = `${new Date(match.createdAt).toLocaleString()} · vs ${aiLabel}`;
    const detail = document.createElement('span');
    detail.textContent = [
      `You: Player ${match.humanSeat + 1} (seat ${match.humanSeat})`,
      `${match.revision} steps`,
      formatResult(match.terminal, aiLabel),
      match.matchId === currentId ? 'current match' : null,
      pending.has(match.matchId) ? 'unsaved steps pending' : null,
    ].filter(Boolean).join(' · ');
    meta.append(title, detail);
    const buttons = document.createElement('div');
    buttons.className = 'local-history-buttons';
    buttons.append(historyButton('Replay', () => {
      window.localSevenWondersDuelReady = openArchiveReplay(match.matchId).catch(showHistoryError);
    }));
    const exportLink = document.createElement('a');
    exportLink.className = 'local-button-link';
    exportLink.textContent = 'Export';
    exportLink.href = `/local/matches/${match.matchId}/export`;
    exportLink.setAttribute('download', `seven-wonders-duel-${match.matchId}.json`);
    buttons.append(exportLink);
    // The current match can be reloaded when the archive is ahead of this
    // browser (it was continued elsewhere).
    const aheadOfThisBrowser = match.matchId === currentId
      && (liveRevision === null || match.revision > liveRevision);
    if (match.status === 'in_progress' && (match.matchId !== currentId || aheadOfThisBrowser)) {
      buttons.append(historyButton(match.matchId === currentId ? 'Load saved version' : 'Continue', () => {
        continueArchivedMatch(match.matchId).catch(showHistoryError);
      }));
    }
    item.append(meta, buttons);
    historyList.append(item);
  }
  const problems = body.errors?.length ? ` · ${body.errors.length} unreadable file(s)` : '';
  historyStatus.textContent = body.matches.length === 0
    ? `No saved matches yet${problems}.`
    : `${body.matches.length} saved match(es), newest first${problems}.`;
  return body.matches;
}

function showHistoryError(error) {
  historyStatus.textContent = error.message;
  showError(error);
}

function openHistory() {
  if (setupDialog.open) setupDialog.close();
  if (!historyDialog.open) historyDialog.showModal();
  window.localSevenWondersDuelHistory = refreshHistory().catch(showHistoryError);
}
document.getElementById('local-open-history').addEventListener('click', openHistory);
document.getElementById('local-ai-open-history').addEventListener('click', openHistory);
document.getElementById('local-history-refresh').addEventListener('click', () => {
  window.localSevenWondersDuelHistory = refreshHistory().catch(showHistoryError);
});
document.getElementById('local-history-close').addEventListener('click', () => {
  historyDialog.close();
  if (!window.localSevenWondersDuel && !archiveReplay) openSetup();
});

clearArchiveReplay();
archiveClient.flush();
updateReplayControls();
window.localSevenWondersDuelReady = openReplayFromQuery().then(tableId => {
  if (tableId === null) {
    const library = new URLSearchParams(location.search).get('library');
    if (library) {
      openSetup();
      return openLibrary(library === 'top');
    }
    return resumeStoredMatch();
  }
  return null;
}).catch(error => {
  showError(error);
  return resumeStoredMatch();
});
