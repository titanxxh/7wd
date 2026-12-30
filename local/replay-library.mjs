export function selectGames(games, player, order, picks) {
  const list = games.filter(game => (!picks || game.rank)
    && (!player || game.players.some(p => p.id === player)));
  function score(game) {
    if (player) return game.players.find(p => p.id !== player)?.elo ?? -1;
    const [a, b] = game.players;
    return a.elo == null || b.elo == null ? -1 : (a.elo + b.elo) / 2;
  }
  return list.sort((a, b) => (order === 'elo' && score(b) - score(a))
    || (b.time ?? '').localeCompare(a.time ?? '') || Number(b.id) - Number(a.id));
}

const dateFormat = new Intl.DateTimeFormat('sv-SE', {
  timeZone: 'Asia/Singapore', dateStyle: 'short', timeStyle: 'short',
});

function gameLink(game, player, picks) {
  const link = document.createElement('a');
  link.href = '?replay=' + game.id;
  link.target = '_blank';
  link.rel = 'noopener';
  const [a, b] = game.players;
  const [left, right] = b.id === (player || game.featured) ? [b, a] : [a, b];
  function cell(tag, label) {
    const node = document.createElement(tag);
    node.textContent = label;
    link.append(node);
  }
  cell('time', game.time ? dateFormat.format(new Date(game.time)) : '—');
  cell('strong', (picks ? '#' + game.rank + '  ' : '') + left.name);
  cell('b', left.elo?.toFixed(2) ?? '—');
  cell('small', 'vs');
  cell('strong', right.name);
  cell('b', right.elo?.toFixed(2) ?? '—');
  return link;
}

export function setupLibrary(fileInput) {
  const dialog = document.getElementById('replay-library');
  const player = document.getElementById('library-player');
  const sort = document.getElementById('library-sort');
  const picks = document.getElementById('library-picks');
  const count = document.getElementById('library-count');
  const rows = document.getElementById('library-rows');
  let games = [];
  let featured = false;
  function render() {
    const list = selectGames(games, player.value, sort.value, featured);
    picks.setAttribute('aria-pressed', String(featured));
    sort.options[1].text = player.value ? 'Opponent Elo ↓' : 'Average Elo ↓';
    count.textContent = list.length.toLocaleString() + ' replays · SGT · Pre-game Elo';
    rows.replaceChildren();
    rows.scrollTop = 0;
    let offset = 0;
    function more() {
      rows.append(...list.slice(offset, offset + 60).map(game => gameLink(game, player.value, featured)));
      offset += 60;
      if (offset < list.length) {
        const button = document.createElement('button');
        button.textContent = 'Show more';
        button.onclick = () => { button.remove(); more(); };
        rows.append(button);
      }
    }
    more();
  }
  player.onchange = () => { featured = false; render(); };
  sort.onchange = render;
  picks.onclick = () => { featured = !featured; player.value = ''; render(); };
  document.getElementById('library-close').onclick = () => dialog.close();
  document.getElementById('library-file').onclick = () => fileInput.click();
  fileInput.addEventListener('change', () => { if (fileInput.files.length) dialog.close(); });
  return async function openLibrary(top = false) {
    dialog.showModal();
    count.textContent = 'Loading replays…';
    rows.replaceChildren();
    player.disabled = sort.disabled = picks.disabled = true;
    try {
      const response = await fetch('/local/replay-library.json');
      if (!response.ok) throw new Error('Catalog unavailable');
      games = await response.json();
      const names = new Map();
      for (const game of games) {
        for (const p of game.players) names.set(p.id, p.name);
      }
      const previous = player.value;
      player.replaceChildren(new Option('All players', ''),
        ...[...names].sort((a, b) => a[1].localeCompare(b[1]))
          .map(([id, name]) => new Option(name, id)));
      if (names.has(previous) && !top) player.value = previous;
      if (top) featured = true;
      render();
      player.disabled = sort.disabled = picks.disabled = false;
    } catch {
      count.textContent = 'Unable to load local replays. You can still open a JSON file.';
    }
  };
}
