const replayKind = 'seven-wonders-duel-bga-replay';
const replaySchemaVersion = 1;

function isObject(value) {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

export function parseBgaReplay(text) {
  const capture = typeof text === 'string' ? JSON.parse(text) : text;
  if (!isObject(capture)
      || capture.kind !== replayKind
      || capture.schema_version !== replaySchemaVersion
      || !Number.isInteger(capture.source?.table_id)
      || !isObject(capture.replay)
      || ![1, 2].includes(capture.replay.viewer_id)
      || !Number.isInteger(capture.replay.initial_move_id)
      || typeof capture.replay.view_html !== 'string'
      || !capture.replay.view_html.includes('id="swd"')
      || !isObject(capture.replay.initial_states?.[capture.replay.viewer_id])
      || !Array.isArray(capture.replay.packets)
      || capture.replay.packets.some(packet =>
        !isObject(packet)
        || !Number.isInteger(packet.packet_id)
        || !Number.isInteger(packet.move_id)
        || !['table', 'player'].includes(packet.scope)
        || (packet.scope === 'player' && ![1, 2].includes(packet.player_id))
        || !Array.isArray(packet.notifications)
        || packet.notifications.some(notification =>
          !isObject(notification)
          || typeof notification.type !== 'string'
          || (!isObject(notification.args) && !Array.isArray(notification.args))
        )
      )) {
    throw new Error('Unsupported or invalid Seven Wonders Duel BGA replay');
  }
  return capture;
}

export function createReplayFrames(capture) {
  const { initial_move_id: initialMoveId, packets, viewer_id: viewerId } = capture.replay;
  const moves = new Map();
  for (const packet of [...packets].sort((left, right) => left.packet_id - right.packet_id)) {
    if (packet.move_id <= initialMoveId
        || (packet.scope === 'player' && packet.player_id !== viewerId)) continue;
    let frame = moves.get(packet.move_id);
    if (!frame) {
      frame = {
        move_id: packet.move_id,
        notifications: [],
        player_states: [],
        table_states: [],
      };
      moves.set(packet.move_id, frame);
    }
    for (const notification of packet.notifications) {
      if (notification.type === 'gameStateChange') {
        if (notification.args.id !== null && notification.args.id !== undefined) {
          if (packet.scope === 'player') frame.player_states.push(notification);
          else frame.table_states.push(notification);
        }
      } else {
        frame.notifications.push(notification);
      }
    }
  }
  return [...moves.values()].map(frame => ({
    move_id: frame.move_id,
    notifications: frame.notifications,
    states: frame.player_states.length > 0 ? frame.player_states : frame.table_states,
  }));
}

export function stateFromNotification(gamedatas, notification) {
  if (!notification) return null;
  const change = notification.args;
  const template = gamedatas.gamestates?.[change.id] ?? {};
  return {
    ...template,
    id: change.id,
    active_player: change.active_player,
    type: change.type ?? template.type,
    args: change.args ?? {},
  };
}
