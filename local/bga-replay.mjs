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

function actionKey({ type, args }) {
  return [type, args.playerId, args.conspiracyPosition, args.space].join('/');
}

export function createReplayFrames(capture, viewerId = capture.replay.viewer_id, omniscient = false) {
  const { initial_move_id: initialMoveId, packets } = capture.replay;
  const templates = capture.replay.initial_states[viewerId].gamestates ?? {};
  const moves = new Map();
  for (const packet of [...packets].sort((left, right) => left.packet_id - right.packet_id)) {
    if (packet.move_id <= initialMoveId) continue;
    let frame = moves.get(packet.move_id);
    if (!frame) {
      frame = {
        move_id: packet.move_id,
        notifications: [],
        privateActions: new Set(),
        player_states: [],
        table_states: [],
        private_args: [],
      };
      moves.set(packet.move_id, frame);
    }
    // A private-only move still occupies the same cursor in every view.
    const otherSeat = packet.scope === 'player' && packet.player_id !== viewerId;
    if (otherSeat && !omniscient) continue;
    for (const notification of packet.notifications) {
      if (notification.type === 'gameStateChange') {
        if (!otherSeat && notification.args.id !== null && notification.args.id !== undefined) {
          if (packet.scope === 'player') frame.player_states.push(notification);
          else frame.table_states.push(notification);
        }
      } else if (notification.type === 'gameStateChangePrivateArg'
          && packet.scope === 'player') {
        if (!otherSeat) frame.private_args.push(notification.args);
      } else {
        // The public copy of a private action contains card backs.
        if (omniscient && packet.scope === 'player') frame.privateActions.add(notification);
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
        candidate => Number(candidate.args.id) === Number(stateId),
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
    const privateKeys = new Set([...frame.privateActions].map(actionKey));
    return {
      move_id: frame.move_id,
      notifications: omniscient ? frame.notifications.filter(n =>
        frame.privateActions.has(n) || !privateKeys.has(actionKey(n))) : frame.notifications,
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

// Age I is already dealt during wonder selection, when the reported age is 0.
function slot(age, row, column) {
  return [Number(age) || 1, row, column].join('/');
}

function collectReveals(replay) {
  const buildings = new Map();
  const decrees = new Map();
  const divinities = new Map();
  const conspiracies = new Map();
  const initial = replay.initial_states[replay.viewer_id];
  function inspect(args, owner) {
    if (!args) return;
    for (const card of args.draftpool?.cards ?? []) {
      if (card.building) buildings.set(slot(args.draftpool.age, card.row, card.column), card.building);
    }
    for (const [position, card] of Object.entries(args._private?.myConspiracies ?? args.myConspiracies ?? {})) {
      conspiracies.set(owner + '/' + position, card.id);
    }
    for (const [space, card] of Object.entries(args.divinitiesSituation?.spaces ?? {})) {
      if (Number(card.id) && Number(args.divinitiesSituation.age) === 2 && !divinities.has(space)) {
        divinities.set(space, card.id);
      }
    }
  }
  for (const [seat, data] of Object.entries(replay.initial_states)) {
    inspect(data, seat);
    inspect(data.gamestate?.args, seat);
  }
  const moves = [];
  for (const packet of [...replay.packets].sort((a, b) => a.packet_id - b.packet_id)) {
    for (const { type, args } of packet.notifications) {
      inspect(type === 'gameStateChange' ? args.args : args, packet.player_id);
      if (type === 'discardBuilding' && args.buildingRow && args.draftpool) {
        buildings.set(slot(args.draftpool.age, args.buildingRow, args.buildingColumn), args.buildingId);
      }
      if (type === 'placeDivinity' && args.divinityId) divinities.set(String(args.space), args.divinityId);
      if (type === 'constructConspiracy' && args.conspiracyId) {
        conspiracies.set(args.playerId + '/' + args.conspiracyPosition, args.conspiracyId);
      }
      if (type === 'moveDecree') moves.push([args.chamberFrom + '1', args.chamberTo + '2']);
      for (const chamber of Object.values(args.senateAction?.chambers ?? {})) {
        for (const card of chamber.revealDecrees ?? []) decrees.set(String(card.position), card.id);
      }
    }
  }
  for (const [from, to] of moves.reverse()) {
    if (decrees.has(to)) decrees.set(from, decrees.get(to));
  }

  // Copy only the identity. Costs, availability and ownership belong to this move.
  return args => {
    if (!args) return;
    for (const card of args.draftpool?.cards ?? []) {
      if (card.building) continue;
      const id = buildings.get(slot(args.draftpool.age, card.row, card.column));
      const spriteXY = initial.buildings?.[id]?.spriteXY;
      if (spriteXY) Object.assign(card, { building: id, spriteXY: structuredClone(spriteXY), hidden: true });
    }
    for (const card of args.decreesSituation ?? []) {
      const id = decrees.get(String(card.location_arg));
      if (Number(card.id) === 17 && id) Object.assign(card, { id, hidden: true });
    }
    for (const [space, card] of Object.entries(args.divinitiesSituation?.spaces ?? {})) {
      const id = divinities.get(space);
      if (Number(card.id) === 0 && id) Object.assign(card, { id, hidden: true });
    }
    for (const seat of [1, 2]) {
      for (const card of Object.values(args.conspiraciesSituation?.[seat] ?? {})) {
        const id = conspiracies.get(seat + '/' + card.position);
        if (!Number(card.triggered) && id) Object.assign(card, { conspiracy: id, hidden: true });
      }
    }
  };
}

export function replayView(capture, view) {
  const { replay } = capture;
  const all = view === 'all';
  const viewerId = all ? replay.viewer_id : Number(view);
  if (![1, 2].includes(viewerId) || !replay.initial_states[viewerId]
      || (all && !replay.initial_states[3 - viewerId])) {
    throw new Error('Player view missing from this replay');
  }
  const initial = structuredClone(replay.initial_states[viewerId]);
  const frames = createReplayFrames(capture, viewerId, all);
  if (!all) return { viewerId, initial, frames };

  const other = 3 - viewerId;
  const alternate = createReplayFrames(capture, other);
  const reveal = collectReveals(replay);
  function mergeState(state, second) {
    if (!state) return;
    if (Number(state.active_player) === other && second?.args?._private) {
      state.args = { ...state.args, _private: { ...second.args._private,
        myConspiracies: state.args?._private?.myConspiracies ?? initial.myConspiracies } };
    }
    reveal(state.args);
  }
  reveal(initial);
  mergeState(initial.gamestate, replay.initial_states[other].gamestate);
  for (const [index, frame] of frames.entries()) {
    const second = alternate[index];
    frame.notifications = structuredClone(frame.notifications);
    for (const notification of frame.notifications) reveal(notification.args);
    const remaining = [...second.states];
    frame.states = structuredClone(frame.states);
    for (const n of frame.states) {
      const match = remaining.findIndex(item => Number(item.args.id) === Number(n.args.id)
        && String(item.args.active_player) === String(n.args.active_player));
      mergeState(n.args, match < 0 ? null : remaining.splice(match, 1)[0].args);
    }
  }
  return { viewerId, initial, frames };
}
