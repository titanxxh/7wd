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
  const templates = capture.replay.initial_states[viewerId].gamestates ?? {};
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
        private_args: [],
      };
      moves.set(packet.move_id, frame);
    }
    for (const notification of packet.notifications) {
      if (notification.type === 'gameStateChange') {
        if (notification.args.id !== null && notification.args.id !== undefined) {
          if (packet.scope === 'player') frame.player_states.push(notification);
          else frame.table_states.push(notification);
        }
      } else if (notification.type === 'gameStateChangePrivateArg'
          && packet.scope === 'player') {
        frame.private_args.push(notification.args);
      } else {
        frame.notifications.push(notification);
      }
    }
  }
  return [...moves.values()].map(frame => {
    const playerStates = [...frame.player_states];
    const privateArgs = [...frame.private_args];
    const states = frame.table_states.map(notification => {
      const stateId = notification.args.id;
      const playerIndex = playerStates.findIndex(
        candidate => candidate.args.id === stateId,
      );
      if (playerIndex !== -1) return playerStates.splice(playerIndex, 1)[0];
      const template = templates[stateId] ?? {};
      const decisionState = Array.isArray(template.possibleactions)
        && template.possibleactions.length > 0;
      if (decisionState && privateArgs.length > 0) {
        return {
          ...notification,
          args: {
            ...notification.args,
            args: { ...(notification.args.args ?? {}), _private: privateArgs.shift() },
          },
        };
      }
      return notification;
    });
    states.push(...playerStates);
    return {
      move_id: frame.move_id,
      notifications: frame.notifications,
      states,
    };
  });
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
