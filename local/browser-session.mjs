import { dispatchNotifications } from './notification-flow.mjs';
import {
  advanceAiSession,
  aiSessionStorageKey,
  createAiActionRequest,
  createRandomId,
} from './ai-session.mjs';

export function parseActionUrl(url) {
  let pathname;
  try {
    pathname = new URL(url, 'http://local').pathname;
  } catch {
    return null;
  }
  return pathname.match(/^\/sevenwondersduel\/sevenwondersduel\/(action[A-Za-z0-9_]+)\.html$/)?.[1] ?? null;
}

async function callBrowserRuntime(request) {
  const response = await fetch('/local/php-runtime', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(request),
  });
  return response.json();
}

async function callBrowserAi(request) {
  const response = await fetch('/local/ai-action', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(request),
  });
  return response.json();
}

export function createBrowserSession({
  game,
  session,
  storage = globalThis.localStorage,
  callRuntime = callBrowserRuntime,
  callAi = callBrowserAi,
  createRequestId = createRandomId,
  rebuild,
  setThinking = () => {},
  choosePayment = async () => { throw new Error('Payment chooser is unavailable'); },
  finishPayment = () => {},
  onError = null,
  onAiPaused = null,
  onLog = null,
  onNotificationError = null,
  onCommitted = null,
  lifecycle = { active: true },
}) {
  let currentSession = session;
  let currentGame = game;
  let pendingAction = false;
  let terminal = game.gamedatas?.gamestate?.name === 'gameEnd';
  lifecycle.thinkingSink = setThinking;
  lifecycle.pausedSink = onAiPaused;

  function setSessionThinking(value) {
    lifecycle.thinkingSink?.(value);
  }

  function setSessionPaused(value) {
    lifecycle.pausedSink?.(value);
  }

  function aiFailure(code, message) {
    const error = new Error(message);
    error.code = code;
    return error;
  }

  function pauseAi(error, attempt) {
    const value = {
      code: typeof error?.code === 'string' ? error.code : 'worker_failed',
      message: error instanceof Error ? error.message : String(error),
      payload: attempt.payload,
      revision: attempt.baseline.revision,
      sessionId: attempt.baseline.sessionId,
    };
    lifecycle.aiPause = value;
    setSessionPaused({ code: value.code, message: value.message });
  }

  function clearAiPause() {
    if (!lifecycle.aiPause) return;
    lifecycle.aiPause = null;
    setSessionPaused(null);
  }

  function currentPause() {
    if (!lifecycle.aiPause) return null;
    return {
      code: lifecycle.aiPause.code,
      message: lifecycle.aiPause.message,
    };
  }

  function assertActive() {
    if (lifecycle.active !== true) throw new Error('AI session is no longer active');
  }

  // A step from its first request to the rebuilt table. The lifecycle holds it
  // because every rebuild creates a new session object.
  function beginStep() {
    let finish;
    const step = new Promise(resolve => finish = resolve);
    lifecycle.step = step;
    return () => {
      if (lifecycle.step === step) lifecycle.step = null;
      finish();
    };
  }

  // Resolves once no step is being applied. An AI that is only thinking does
  // not count: its answer is ignored after dispose().
  async function settle() {
    while (lifecycle.step) await lifecycle.step;
  }

  function assertBaseline(baseline) {
    assertActive();
    if (currentSession.sessionId !== baseline.sessionId
        || currentSession.revision !== baseline.revision) {
      throw new Error('AI session changed before the response completed');
    }
    if (typeof storage?.getItem !== 'function') return;
    let stored;
    try {
      stored = JSON.parse(storage.getItem(aiSessionStorageKey));
    } catch {
      throw new Error('Stored AI session changed before the response completed');
    }
    if (stored?.sessionId !== baseline.sessionId
        || stored?.revision !== baseline.revision) {
      throw new Error('Stored AI session changed before the response completed');
    }
  }

  function fail(error, context, failure) {
    if (lifecycle.active !== true) return;
    const message = error instanceof Error ? error.message : String(error);
    onError?.(message);
    failure?.call(context, true, message, 'local');
  }

  async function commit(result, canonicalActions, aiDecisions, baseline, onAccepted = null) {
    if (!result.ok) throw new Error(result.error ?? 'Local action failed');
    assertBaseline(baseline);
    const viewerId = currentSession.humanSeat + 1;
    const view = await callRuntime({ type: 'view', snapshot: result.snapshot, viewerId });
    if (!view.ok) throw new Error(view.error ?? 'Local view failed');
    assertBaseline(baseline);
    const nextSession = advanceAiSession(baseline, {
      snapshot: view.snapshot ?? result.snapshot,
      canonicalActions,
      aiDecisions,
    });
    storage?.setItem(aiSessionStorageKey, JSON.stringify(nextSession));
    currentSession = nextSession;
    try {
      onCommitted?.(nextSession);
    } catch (error) {
      onNotificationError?.(error);
    }
    // As on BGA, the request's callback runs before its notifications and the
    // next state. It clears the finished state's controls by element ID, so
    // after the rebuild it would clear those of the new state instead.
    try {
      onAccepted?.();
    } catch (error) {
      onNotificationError?.(error);
    }
    try {
      await dispatchNotifications(currentGame, result.notifications, onLog);
    } catch (error) {
      onNotificationError?.(error);
    }
    assertActive();
    const rebuiltGame = await rebuild(view, nextSession);
    assertActive();
    if (rebuiltGame) currentGame = rebuiltGame;
    terminal = view.gamedatas?.gamestate?.name === 'gameEnd';
    return nextSession;
  }

  function install() {
    const targetGame = currentGame;
    const originalAjaxcall = targetGame.ajaxcall?.bind(targetGame);
    targetGame.ajaxcall = async (url, data, context, success, failure) => {
      if (lifecycle.active !== true) return;
      const action = parseActionUrl(url);
      if (action === null) {
        return originalAjaxcall?.(url, data, context, success, failure);
      }
      if (pendingAction || currentSession.snapshot.activePlayerId !== currentSession.humanSeat + 1) return;

      pendingAction = true;
      const finishStep = beginStep();
      let continueWithAi = false;
      let paymentOpen = false;
      let paymentSaved = false;
      let paymentSymbol = null;
      const baseline = currentSession;
      try {
        if (action === 'actionConstructBuilding' || action === 'actionConstructWonder') {
          const payment = await callRuntime({
            type: 'payment_options',
            snapshot: currentSession.snapshot,
            action,
            data,
            viewerId: currentSession.humanSeat + 1,
          });
          assertActive();
          assertBaseline(baseline);
          if (!payment.ok) throw new Error(payment.error ?? 'Payment options failed');
          if (!Array.isArray(payment.options)) throw new Error('Payment options are invalid');
          const symbols = payment.options.map(option => option?.symbol);
          if (new Set(symbols).size !== symbols.length
              || symbols.some(symbol => !['coin', 'clay', 'wood', 'stone', 'glass', 'papyrus'].includes(symbol))) {
            throw new Error('Payment options are invalid');
          }
          if (payment.options.length > 0) {
            paymentOpen = true;
            paymentSymbol = await choosePayment(payment.options);
            assertActive();
            assertBaseline(baseline);
            if (!symbols.includes(paymentSymbol)) throw new Error('Selected payment symbol is invalid');
          }
        }
        const result = await callRuntime({
          type: 'action',
          snapshot: currentSession.snapshot,
          action,
          data,
          viewerId: currentSession.humanSeat + 1,
          ...(paymentSymbol === null ? {} : { paymentSymbol }),
        });
        assertActive();
        if (!result.ok) {
          fail(result.error ?? 'Local action failed', context, failure);
          return;
        }
        if (typeof result.canonicalAction !== 'string') {
          throw new Error('Local action did not identify its canonical action');
        }
        const canonicalActions = result.canonicalActions ?? [result.canonicalAction];
        const expectedActions = paymentSymbol === null
          ? [result.canonicalAction]
          : [result.canonicalAction, `choose_payment_symbol(${paymentSymbol})`];
        if (!Array.isArray(canonicalActions)
            || canonicalActions.some(value => typeof value !== 'string')
            || canonicalActions.length !== expectedActions.length
            || canonicalActions.some((value, index) => value !== expectedActions[index])) {
          throw new Error('Local action canonical history is invalid');
        }
        await commit(result, canonicalActions, 0, baseline, () => {
          success?.call(context, { ok: true, local: true, action });
        });
        paymentSaved = true;
        assertActive();
        continueWithAi = !terminal
          && currentSession.snapshot.activePlayerId !== currentSession.humanSeat + 1;
      } catch (error) {
        fail(error, context, failure);
      } finally {
        if (paymentOpen) {
          const saved = paymentSaved
            || (currentSession.sessionId === baseline.sessionId
              && currentSession.revision === baseline.revision + 1);
          finishPayment(paymentSymbol, saved);
        }
        pendingAction = false;
        finishStep();
      }
      if (continueWithAi) await playAiTurn();
    };
  }

  async function runAiTurn(firstPayload = null) {
    if (lifecycle.active !== true || pendingAction || terminal
        || currentSession.snapshot.activePlayerId === currentSession.humanSeat + 1
        || (firstPayload === null && lifecycle.aiPause)) {
      return false;
    }
    pendingAction = true;
    let acted = false;
    let attempt = null;
    let retryPayload = firstPayload;
    let restartWorker = firstPayload !== null;
    try {
      while (!terminal
          && currentSession.snapshot.activePlayerId !== currentSession.humanSeat + 1) {
        setSessionThinking(true);
        const baseline = currentSession;
        const payload = retryPayload ?? createAiActionRequest(currentSession, createRequestId());
        retryPayload = null;
        attempt = { baseline, payload };
        const decision = await callAi(payload, { restartWorker });
        restartWorker = false;
        assertActive();
        if (!decision?.ok) {
          if (decision?.request_id !== null
              && decision?.request_id !== payload.request.request_id) {
            throw aiFailure('invalid_request', 'AI failure response does not match its request');
          }
          throw aiFailure(
            decision?.error?.code ?? 'worker_failed',
            decision?.error?.message ?? 'AI decision failed',
          );
        }
        if (decision.request_id !== payload.request.request_id
            || !Number.isInteger(decision.action_id)
            || typeof decision.canonical_action !== 'string') {
          throw aiFailure('invalid_request', 'AI decision response does not match its request');
        }
        if (decision.policy_id !== baseline.ai.policyId
            || decision.policy_hash !== baseline.ai.policyHash) {
          throw aiFailure('policy_unavailable', 'AI decision policy contract does not match the session');
        }
        assertBaseline(baseline);
        const hasActionIds = Array.isArray(decision.action_ids);
        const hasCanonicalActions = Array.isArray(decision.canonical_actions);
        if (hasActionIds !== hasCanonicalActions) {
          throw aiFailure('invalid_request', 'AI decision response has an incomplete atomic action');
        }
        const actionIds = hasActionIds ? decision.action_ids : [decision.action_id];
        const canonicalActions = hasCanonicalActions
          ? decision.canonical_actions
          : [decision.canonical_action];
        if (actionIds.length < 1 || actionIds.length > 2
            || actionIds.length !== canonicalActions.length
            || actionIds.some(value => !Number.isInteger(value))
            || canonicalActions.some(value => typeof value !== 'string')
            || actionIds[0] !== decision.action_id
            || canonicalActions[0] !== decision.canonical_action) {
          throw aiFailure('invalid_request', 'AI decision response has an invalid atomic action');
        }
        if (canonicalActions.length === 2) {
          const payment = canonicalActions[1].match(/^choose_payment_symbol\((coin|clay|wood|stone|glass|papyrus)\)$/);
          const symbols = ['coin', 'clay', 'wood', 'stone', 'glass', 'papyrus'];
          if (payment === null || actionIds[1] !== 4506 + symbols.indexOf(payment[1])) {
            throw aiFailure('invalid_request', 'AI decision response has an invalid payment action');
          }
        }
        const result = await callRuntime({
          type: 'canonical_action',
          snapshot: currentSession.snapshot,
          viewerId: 2 - currentSession.humanSeat,
          actionId: actionIds[0],
          canonicalAction: canonicalActions[0],
          ...(canonicalActions.length === 1 ? {} : {
            paymentActionId: actionIds[1],
            paymentCanonicalAction: canonicalActions[1],
          }),
        });
        if (result.ok && canonicalActions.length === 2
            && (!Array.isArray(result.canonicalActions)
              || result.canonicalActions.some((value, index) => value !== canonicalActions[index])
              || result.canonicalActions.length !== canonicalActions.length)) {
          throw aiFailure('replay_mismatch', 'PHP atomic action does not match the AI decision');
        }
        if (!result.ok) {
          throw aiFailure(
            result.errorCategory ?? 'runtime_error',
            result.error ?? 'Local action failed',
          );
        }
        const finishStep = beginStep();
        try {
          await commit(result, canonicalActions, canonicalActions.length, baseline);
        } finally {
          finishStep();
        }
        clearAiPause();
        attempt = null;
        acted = true;
      }
      return acted;
    } catch (error) {
      const shouldPause = lifecycle.active === true && attempt
          && currentSession.sessionId === attempt.baseline.sessionId
          && currentSession.revision === attempt.baseline.revision;
      fail(error);
      if (shouldPause) pauseAi(error, attempt);
      return false;
    } finally {
      if (lifecycle.active === true) setSessionThinking(false);
      pendingAction = false;
    }
  }

  function playAiTurn() {
    return runAiTurn();
  }

  function retryAiTurn() {
    const paused = lifecycle.aiPause;
    if (!paused || lifecycle.active !== true || pendingAction || terminal
        || currentSession.sessionId !== paused.sessionId
        || currentSession.revision !== paused.revision
        || currentSession.snapshot.activePlayerId === currentSession.humanSeat + 1) {
      return Promise.resolve(false);
    }
    return runAiTurn({
      ...paused.payload,
      request: {
        ...paused.payload.request,
        request_id: createRequestId(),
      },
    });
  }

  function dispose() {
    if (lifecycle.active !== true) return;
    lifecycle.active = false;
    try {
      setSessionThinking(false);
    } catch {
    }
  }

  return {
    dispose,
    getPaused: currentPause,
    getLifecycle: () => lifecycle,
    getSession: () => currentSession,
    getSnapshot: () => currentSession.snapshot,
    install,
    playAiTurn,
    retryAiTurn,
    settle,
  };
}
