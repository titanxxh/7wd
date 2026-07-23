import { createBrowserSession } from './browser-session.mjs';
import { recoverAiSession } from './ai-recovery.mjs';
import {
  aiSessionStorageKey,
  createAiSession,
  drawHumanSeat,
  drawRootSeed,
  policyContract,
} from './ai-session.mjs';

const errorPanel = document.getElementById('local-runtime-error');
const newGameButton = document.getElementById('local-new-game');
const setupDialog = document.getElementById('local-ai-setup');
const setupError = document.getElementById('local-ai-setup-error');
const startButton = document.getElementById('local-ai-start');
const paymentDialog = document.getElementById('local-payment-choice');
const paymentOptions = document.getElementById('local-payment-options');
const pausedOverlay = document.getElementById('local-ai-paused');
const pausedMessage = document.getElementById('local-ai-paused-message');
const retryButton = document.getElementById('local-ai-retry');
const pausedNewGameButton = document.getElementById('local-ai-paused-new-game');
const gameLogEntries = document.getElementById('local-game-log-entries');
const gameLogEmpty = document.getElementById('local-game-log-empty');
let playArea = document.getElementById('game_play_area');
let productionWindowListeners = [];
let replacementBaseline = null;
let pausedSession = null;

const policyNames = {
  uniform: 'Uniform',
  'ppo-50m': '50M PPO',
  'greedy:v1': 'Greedy v1',
  'one_step:v1': 'One-step v1',
};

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
  return policyNames[policy.id] ?? policy.id;
}

function appendGameLog(message) {
  const entry = document.createElement('li');
  entry.textContent = message;
  gameLogEntries.append(entry);
  gameLogEmpty.hidden = true;
  gameLogEntries.scrollTop = gameLogEntries.scrollHeight;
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

function installViewHtml(html) {
  const template = document.createElement('template');
  template.innerHTML = html.replace(/@import\s+(?:url\()?[^;]+;/gi, '');
  for (const script of template.content.querySelectorAll('script')) {
    (0, eval)(script.textContent);
    script.remove();
  }
  playArea.replaceChildren(template.content.cloneNode(true));
}

function updateShell(response, session) {
  const humanId = session.humanSeat + 1;
  document.getElementById('local-active-player').textContent = `Player ${humanId}`;
  document.getElementById('local-game-state').textContent = response.gamedatas.gamestate.name;
  for (const [playerId, player] of Object.entries(response.gamedatas.players)) {
    const human = Number(playerId) === humanId;
    const name = human ? 'You' : policyName(session.ai);
    const score = player.score ?? player.player_score ?? 0;
    const nameNode = document.getElementById(`player_name_${playerId}`);
    const scoreNode = document.getElementById(`player_score_${playerId}`);
    const seatNode = document.getElementById(`local-seat-${playerId}`);
    if (nameNode) nameNode.textContent = name;
    if (scoreNode) scoreNode.textContent = score;
    if (seatNode) seatNode.textContent = `${Number(playerId) === 1 ? 'South seat' : 'North seat'} · ${name}`;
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

async function build(response, aiSession, { beforePublish = null } = {}) {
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
    activeClass: document.body.classList.contains('current_player_is_active'),
    ready: document.documentElement.dataset.localRuntimeReady,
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
    window.localBga.activePlayerId = response.snapshot.activePlayerId;
    installViewHtml(response.viewHtml);

    const animatorClasses = [];
    for (const name of animatorNames) {
      animatorClasses.push(await window.localBga.loadAmdModule(`/modules/js/${name}.js`));
    }
    animatorClasses.forEach(Animator => delete Animator.prototype.instance);
    const Game = await window.localBga.loadAmdModule('/sevenwondersduel.js');
    game = new Game();
    game.player_id = aiSession.humanSeat + 1;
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
    game.onUpdateActionButtons(state.name, state.args || {});
    game.updatePageTitle();

    const sameSession = previous.session?.getSession().sessionId === aiSession.sessionId;
    const sessionPlayArea = playArea;
    const sessionPageTitleText = document.getElementById('pagemaintitletext');
    const sessionGeneralActions = document.getElementById('generalactions');
    const sessionPlayerBoards = document.getElementById('player_boards');
    let thinking = false;
    let paused = false;
    const updateInteractionLock = () => {
      const locked = thinking || paused;
      sessionPlayArea.inert = locked;
      sessionGeneralActions.inert = locked;
      sessionPlayerBoards.inert = locked;
      sessionPlayArea.setAttribute('aria-busy', String(thinking));
    };
    const session = createBrowserSession({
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
          sessionPageTitleText.textContent =
            `${policyName(aiSession.ai)} is thinking · decision ${session.getSession().nextAiDecisionIndex}`;
        }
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
    const aiThinking = response.gamedatas.gamestate.name !== 'gameEnd'
      && response.snapshot.activePlayerId !== aiSession.humanSeat + 1;
    thinking = aiThinking;
    paused = session.getPaused() !== null;
    updateInteractionLock();
    if (paused) {
      sessionPageTitleText.textContent = 'AI turn paused';
    } else if (aiThinking) {
      sessionPageTitleText.textContent =
        `${policyName(aiSession.ai)} is thinking · decision ${session.getSession().nextAiDecisionIndex}`;
    }
    updateShell(response, aiSession);
    clearError();
    beforePublish?.();
    if (!sameSession) previous.session?.dispose();
    disposeGame(previous.game, previous.listeners);
    window.localBga.commitEventScope(eventScope);
    document.documentElement.dataset.localRuntimeReady = 'true';
    window.localSevenWondersDuel = game;
    window.localSevenWondersDuelSession = session;
    if (!session.getPaused()) showAiPause(null, session);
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
    document.body.classList.toggle('current_player_is_active', previous.activeClass);
    document.documentElement.dataset.localRuntimeReady = previous.ready;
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

async function startNewMatch() {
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
    const selectedId = setupDialog.querySelector('input[name="local-ai"]:checked')?.value;
    const policies = await refreshPolicies(selectedId);
    const available = policies.find(policy => policy.id === selectedId && policy.available === true);
    if (!available) {
      const unavailable = policies.find(policy => policy.id === selectedId);
      throw new Error(`${policyNames[selectedId] ?? selectedId} is unavailable: ${unavailable?.reason ?? 'policy contract mismatch'}`);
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
      ai: policyContract(available),
    });
    const game = await build(view, aiSession, {
      beforePublish() {
        if (localStorage.getItem(aiSessionStorageKey) !== storageBaseline) {
          throw new Error('Stored AI session changed while the new match was starting');
        }
        localStorage.setItem(aiSessionStorageKey, JSON.stringify(aiSession));
      },
    });
    clearGameLog();
    replacementBaseline = null;
    setupDialog.close();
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

async function resumeStoredMatch() {
  const serialized = localStorage.getItem(aiSessionStorageKey);
  if (serialized === null) {
    openSetup();
    return null;
  }
  document.documentElement.dataset.localRuntimeReady = 'false';
  try {
    const policies = await refreshPolicies();
    const recovered = await recoverAiSession({
      serialized,
      callRuntime,
      callAi,
      policies,
    });
    if (setupDialog.open) setupDialog.close();
    const game = await build(recovered.view, recovered.session);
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
startButton.addEventListener('click', () => {
  window.localSevenWondersDuelReady = startNewMatch();
});
window.localSevenWondersDuelReady = resumeStoredMatch();
