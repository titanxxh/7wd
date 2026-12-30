// A BGA capture has two initial states but only the original viewer's HTML.
// Keep the physical top/bottom slots and reassign just their seat attributes.
export function flipReplayBoard(root, players) {
  for (const node of root.querySelectorAll('[id^="player_"]')) {
    node.id = node.id.replace(/^(player_(?:area|wonders(?:_mobile)?(?:_container)?|conspiracies)_)([12])(?=_|$)/,
      (_, prefix, seat) => prefix + (3 - Number(seat)));
  }
  for (const node of root.querySelectorAll('.player1, .player2')) {
    if (node.closest('#end_game') || node.className.startsWith('end_game_')) continue;
    const old = node.classList.contains('player1') ? 1 : 2;
    node.classList.replace('player' + old, 'player' + (3 - old));
    const title = node.querySelector('.player_info h3');
    if (title) {
      title.textContent = players[3 - old].name;
      title.style.color = '#' + players[3 - old].color;
    }
  }
  for (const node of root.querySelectorAll('.pantheon_space[data-space]')) {
    node.dataset.space = 7 - Number(node.dataset.space);
  }
  for (const node of root.querySelectorAll('.military_position[data-position]')) {
    node.dataset.position = -Number(node.dataset.position);
  }
  for (const node of root.querySelectorAll('[data-military-token-number]')) {
    node.dataset.militaryTokenNumber = 5 - Number(node.dataset.militaryTokenNumber);
  }
  for (const style of root.querySelectorAll('style')) {
    style.textContent = style.textContent.replace(/(--invert-military-positions:\s*)(-?1)\b/,
      (_, prefix, direction) => prefix + -Number(direction));
  }
}

// Some BGA releases moved divinity selection arguments to the private channel.
export function prepareReplayState(state) {
  const args = state?.args;
  if (!args?._private) return;
  for (const key of ['divinityIds', 'enkiProgressTokenIds', 'divinities']) {
    if (args._private[key] != null) args[key] = args._private[key];
  }
}

export function setupOmniscientBoard(game) {
  // Render the decision maker's private selection in this read-only instance.
  game.isCurrentPlayerActive = () => true;
  const render = game.getConspiracyDivHtml.bind(game);
  game.getConspiracyDivHtml = (id, sprite, ...rest) =>
    render(id, Number(sprite) === 18 && id > 0 && id <= 16 ? id : sprite, ...rest);
}

export function markHiddenCards(game) {
  const data = game.gamedatas;
  for (const node of document.querySelectorAll('#swd .local-replay-hidden')) {
    node.classList.remove('local-replay-hidden');
  }
  const mark = node => node?.classList.add('local-replay-hidden');
  for (const card of data.draftpool?.cards ?? []) {
    if (card.hidden) mark(document.getElementById(card.row + '_' + card.column));
  }
  for (const card of data.decreesSituation ?? []) {
    if (card.hidden) mark(game.getDecreeNode(String(card.location_arg)));
  }
  for (const [space, card] of Object.entries(data.divinitiesSituation?.spaces ?? {})) {
    if (!card.hidden) continue;
    const slot = document.querySelector(`.pantheon_space_containers [data-space="${space}"]`);
    // The placement animation always builds a face-down card.
    if (slot?.querySelector('.divinity_back')) {
      slot.innerHTML = game.getDivinityDivHtml(card.id, card.type, false, card.enkiProgressTokenIds);
    }
    mark(slot?.querySelector('.divinity'));
  }
  for (const seat of [1, 2]) {
    for (const card of Object.values(data.conspiraciesSituation?.[seat] ?? {})) {
      if (card.hidden) mark(document.querySelector(
        `#player_conspiracies_${seat} [data-conspiracy-position="${card.position}"]`));
    }
  }
}

// A capture records the cards tucked under wonders and conspiracies at play
// time, but later board snapshots only identify their backs.
function addRecordedCards({ frames, cursor, names }, data, add, name) {
  const wonders = new Map();
  for (const frame of frames.slice(0, cursor)) {
    for (const { type, args } of frame.notifications) {
      if (type === 'constructWonder') wonders.set(String(args.wonderId), args.buildingId);
      if (type === 'destroyConstructedWonder' || type === 'deconstructWonder') {
        wonders.delete(String(args.wonderId));
      }
      if (type === 'prepareConspiracy') {
        add(names[args.playerId] + ' · Conspiracy ' + args.position, [name('buildings', args.buildingId)]);
      }
      if (type === 'lockProgressToken') add('Locked token', [name('progressTokens', args.progressTokenId)]);
    }
  }
  for (const [id, building] of wonders) add(name('wonders', id), [name('buildings', building)]);

  const age = Number(data.draftpool?.age) || 1;
  const deals = new Map();
  for (const frame of frames.slice(cursor)) {
    for (const state of frame.states) {
      const args = state.args.args;
      if (Number(args?.wonderSelectionRound) === 2 && args.wonderSelection?.length === 4) {
        deals.set('Wonders · Round 2', args.wonderSelection.map(card => name('wonders', card.id)));
      }
      const draft = args?.draftpool;
      if (!draft?.cards?.length || Number(draft.age) <= age) continue;
      const label = 'Buildings · Age ' + draft.age;
      if (!deals.has(label)) deals.set(label, draft.cards.map(card => name('buildings', card.building)));
    }
  }
  for (const [label, cards] of deals) add(label, cards);
}

export function hiddenGroups(data, replay) {
  const { names } = replay;
  const decks = replay.data?.frames[replay.cursor].hiddenDecks;
  const groups = [];
  function add(label, entries) {
    if (entries.length) groups.push([label, entries.join(' · ')]);
  }
  const unknown = 'Unknown';
  const name = (kind, id) => data[kind]?.[id]?.name || unknown;
  const draft = data.draftpool?.cards ?? [];
  for (const row of new Set(draft.map(card => card.row))) {
    add('Row ' + row, draft.filter(card => card.row === row && (card.hidden || !card.building))
      .map(card => 'C' + card.column + '  ' + name('buildings', card.building)));
  }
  for (const seat of [1, 2]) {
    add(names[seat], Object.values(data.conspiraciesSituation?.[seat] ?? {})
      .filter(card => !Number(card.triggered))
      .map(card => 'Conspiracy ' + card.position + '  ' + name('conspiracies', card.conspiracy)));
  }
  add('Pantheon', Object.entries(data.divinitiesSituation?.spaces ?? {})
    .filter(([, card]) => card.hidden || !Number(card.id))
    .map(([space, card]) => space + '  ' + name('divinities', card.id)));
  add('Senate', (data.decreesSituation ?? []).filter(card => card.hidden || Number(card.id) === 17)
    .map(card => 'Chamber ' + String(card.location_arg)[0] + '  ' +
      (Number(card.id) === 17 ? unknown : 'Decree ' + card.id)));

  const choices = data.gamestate.args?._private ?? {};
  for (const [key, label, type] of [
    ['conspiracies', 'Conspiracies', 'conspiracies'], ['conspiracyId', 'Remnant', 'conspiracies'],
    ['progressTokensFromBox', 'Progress tokens', 'progressTokens'],
    ['divinities', 'Divinities', 'divinities'], ['divinityIds', 'Divinities', 'divinities'],
    ['enkiProgressTokenIds', 'Enki', 'progressTokens'], ['buildingsFromBox', 'Buildings', 'buildings'],
  ]) {
    const values = choices[key];
    if (values == null) continue;
    const cards = typeof values === 'object' ? Object.values(values).flat() : [values];
    add(label, cards.map(card => name(type, card.id ?? card)));
  }
  if (!decks) {
    addRecordedCards(replay, data, add, name);
    return groups;
  }
  const kinds = { building: 'Buildings', wonder: 'Wonders', progress_token: 'Progress',
    divinity: 'Divinities', mythology_token: 'Mythology', offering_token: 'Offerings',
    decree: 'Decrees', conspiracy: 'Conspiracies' };
  for (const [kind, cards] of Object.entries(decks)) {
    const locations = new Map();
    for (const card of cards) {
      const zone = String(card.location);
      if (/^[12]$|^space\d|^discard$/.test(zone) || (zone === 'board' && kind !== 'offering_token')) continue;
      if (!locations.has(zone)) locations.set(zone, []);
      locations.get(zone).push(card);
    }
    for (const [zone, items] of [...locations].sort(([a], [b]) => a.localeCompare(b))) {
      const stack = /^(deck|mythology\d)$/.test(zone);
      items.sort((a, b) => (stack ? -1 : 1) * (a.location_arg - b.location_arg));
      const location = zone.replace(/^./, char => char.toUpperCase()).replace(/(\D)(\d)/, '$1 $2');
      add(kinds[kind] + ' · ' + location, items.map(card => {
        if (kind === 'divinity') return name('divinities', card.id);
        if (kind === 'mythology_token') return data.divinityTypeNames[card.type];
        return card.type || '#' + card.id;
      }));
    }
  }
  return groups;
}

export function openHiddenCards(game, replay) {
  const dialog = document.getElementById('local-hidden-cards');
  const list = dialog.querySelector('dl');
  list.replaceChildren();
  for (const [label, text] of hiddenGroups(game.gamedatas, replay)) {
    const term = document.createElement('dt');
    const value = document.createElement('dd');
    term.textContent = label;
    value.textContent = text;
    list.append(term, value);
  }
  dialog.querySelector('p').textContent = replay.data
    ? 'Decks are listed top card first.'
    : 'Only recorded cards can be identified. Unrevealed cards may be unknown.';
  dialog.showModal();
}
