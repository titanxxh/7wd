import { dispatchNotifications } from './notification-flow.mjs';

export const snapshotStorageKey = 'sevenwondersduel.localRuntime.snapshot';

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

export function createBrowserSession({
  game,
  snapshot,
  storage = globalThis.localStorage,
  callRuntime = callBrowserRuntime,
  rebuild,
  onError = null,
}) {
  let currentSnapshot = snapshot;
  let pendingAction = false;

  function fail(error, context, failure) {
    const message = error instanceof Error ? error.message : String(error);
    onError?.(message);
    failure?.call(context, true, message, 'local');
  }

  function install() {
    const originalAjaxcall = game.ajaxcall?.bind(game);
    game.ajaxcall = async (url, data, context, success, failure) => {
      const action = parseActionUrl(url);
      if (action === null) {
        return originalAjaxcall?.(url, data, context, success, failure);
      }
      if (pendingAction) return;

      pendingAction = true;
      const previousSnapshot = currentSnapshot;
      try {
        const result = await callRuntime({
          type: 'action',
          snapshot: previousSnapshot,
          action,
          data,
          viewerId: previousSnapshot.activePlayerId,
        });
        if (!result.ok) {
          fail(result.error ?? 'Local action failed', context, failure);
          return;
        }

        await dispatchNotifications(game, result.notifications);
        const viewerId = result.snapshot.activePlayerId;
        const view = await callRuntime({ type: 'view', snapshot: result.snapshot, viewerId });
        if (!view.ok) {
          fail(view.error ?? 'Local view failed', context, failure);
          return;
        }

        await rebuild(view);
        currentSnapshot = view.snapshot ?? result.snapshot;
        storage?.setItem(snapshotStorageKey, JSON.stringify(currentSnapshot));
        success?.call(context, { ok: true, local: true, action });
      } catch (error) {
        currentSnapshot = previousSnapshot;
        fail(error, context, failure);
      } finally {
        pendingAction = false;
      }
    };
  }

  return {
    getSnapshot: () => currentSnapshot,
    install,
  };
}
