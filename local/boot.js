import { createBrowserSession, snapshotStorageKey } from './browser-session.mjs';

const errorPanel = document.getElementById('local-runtime-error');
const newGameButton = document.getElementById('local-new-game');
const playArea = document.getElementById('game_play_area');
let productionWindowListeners = [];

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

function showError(error) {
  const message = error instanceof Error ? error.stack || error.message : String(error);
  errorPanel.textContent = message;
  errorPanel.hidden = false;
  console.error(error);
}

function clearError() {
  errorPanel.hidden = true;
  errorPanel.textContent = '';
}

function loadStoredSnapshot() {
  try {
    const snapshot = JSON.parse(localStorage.getItem(snapshotStorageKey));
    return snapshot && Number.isInteger(snapshot.activePlayerId) ? snapshot : null;
  } catch {
    return null;
  }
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

function updateShell(response) {
  const activePlayerId = response.snapshot.activePlayerId;
  const activePlayer = response.gamedatas.players[activePlayerId];
  document.getElementById('local-active-player').textContent = activePlayer?.name || `Player ${activePlayerId}`;
  document.getElementById('local-game-state').textContent = response.gamedatas.gamestate.name;
  for (const [playerId, player] of Object.entries(response.gamedatas.players)) {
    const name = player.name || player.player_name || `Player ${playerId}`;
    const score = player.score ?? player.player_score ?? 0;
    const nameNode = document.getElementById(`player_name_${playerId}`);
    const scoreNode = document.getElementById(`player_score_${playerId}`);
    if (nameNode) nameNode.textContent = name;
    if (scoreNode) scoreNode.textContent = score;
  }
}

function resetPreviousGame() {
  const previousGame = window.localSevenWondersDuel;
  if (previousGame) {
    clearTimeout(previousGame.windowResizeTimeoutId);
    clearTimeout(previousGame.autoUpdateScaleTimeoutId);
  }
  for (const [type, listener, options] of productionWindowListeners) {
    window.removeEventListener(type, listener, options);
  }
  productionWindowListeners = [];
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

async function build(response) {
  if (!response.ok) throw new Error(response.error || 'Local runtime failed');
  resetPreviousGame();
  window.localBga.resetEvents();
  window.localBga.activePlayerId = response.snapshot.activePlayerId;
  installViewHtml(response.viewHtml);

  const animatorClasses = [];
  for (const url of [
    '/modules/js/CoinAnimator.js',
    '/modules/js/CubeAnimator.js',
    '/modules/js/MilitaryTrackAnimator.js',
  ]) {
    animatorClasses.push(await window.localBga.loadAmdModule(url));
  }
  animatorClasses.forEach(Animator => delete Animator.prototype.instance);
  const Game = await window.localBga.loadAmdModule('/sevenwondersduel.js');
  const game = new Game();
  game.player_id = Number(response.gamedatas.me_id);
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

  const session = createBrowserSession({
    game,
    snapshot: response.snapshot,
    callRuntime,
    rebuild: build,
    onError: showError,
  });
  session.install();
  localStorage.setItem(snapshotStorageKey, JSON.stringify(response.snapshot));
  updateShell(response);
  clearError();
  document.documentElement.dataset.localRuntimeReady = 'true';
  window.localSevenWondersDuel = game;
  window.localSevenWondersDuelSession = session;
  return game;
}

async function start(fresh = false) {
  newGameButton.disabled = true;
  document.documentElement.dataset.localRuntimeReady = 'false';
  try {
    if (fresh) localStorage.removeItem(snapshotStorageKey);
    const snapshot = fresh ? null : loadStoredSnapshot();
    let response = snapshot
      ? await callRuntime({ type: 'view', snapshot, viewerId: snapshot.activePlayerId })
      : null;
    if (response && !response.ok) {
      localStorage.removeItem(snapshotStorageKey);
      response = null;
    }
    return await build(response || await callRuntime({ type: 'bootstrap', seed: 1 }));
  } catch (error) {
    showError(error);
    throw error;
  } finally {
    newGameButton.disabled = false;
  }
}

newGameButton.addEventListener('click', () => {
  window.localSevenWondersDuelReady = start(true);
});
window.localSevenWondersDuelReady = start();
