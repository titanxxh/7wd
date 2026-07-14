export async function dispatchNotifications(game, notifications = []) {
  for (const notification of notifications) {
    const handler = game[`notif_${notification.type}`];
    if (typeof handler !== 'function') continue;
    await handler.call(game, {
      log: notification.message ?? '',
      args: notification.args ?? {},
      uid: notification.uid,
    });
  }
  return notifications.length;
}
