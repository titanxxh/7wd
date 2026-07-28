export async function dispatchNotifications(game, notifications = [], onLog = null, tolerant = false) {
  for (const notification of notifications) {
    if (notification.player_id !== undefined
        && String(notification.player_id) !== String(game.player_id)) continue;
    const args = notification.args ?? {};
    if (notification.message) {
      const message = game.format_string_recursive?.(notification.message, args)
        ?? String(notification.message);
      onLog?.(message);
    }
    const handler = game[`notif_${notification.type}`];
    if (typeof handler !== 'function') continue;
    try {
      await handler.call(game, {
        log: notification.message ?? '',
        args,
        uid: notification.uid,
      });
    } catch (error) {
      if (!tolerant) throw error;
      console.warn(`Replay notification handler failed for ${notification.type}:`, error);
    }
  }
  return notifications.length;
}
