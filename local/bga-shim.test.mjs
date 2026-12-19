import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';

const source = readFileSync(new URL('./bga-shim.js', import.meta.url), 'utf8');

function loadShim(elements) {
  const document = { getElementById: id => elements[id] ?? null };
  const window = {};
  vm.runInNewContext(source, { window, document, CSS: { escape: value => value }, console });
  return window;
}

function titleFor({ playerId, activePlayerId, gamestate }) {
  const title = { textContent: '' };
  const window = loadShim({
    pagemaintitletext: title,
    player_name_1: { textContent: 'You' },
    player_name_2: { textContent: 'Greedy' },
  });
  window.localBga.activePlayerId = activePlayerId;
  const game = new window.ebg.core.gamegui();
  game.player_id = playerId;
  game.gamedatas = { players: { 1: { name: 'Player 1' }, 2: { name: 'Player 2' } }, gamestate };
  game.updatePageTitle();
  return title.textContent;
}

const divinityDeck = {
  name: 'chooseDivinityFromDeck',
  description: '${actplayer} must choose a Divinity from the ${mythologyType} Mythology deck and activate it for free',
  descriptionmyturn: '${you} must choose a Divinity from the ${mythologyType} Mythology deck and activate it for free',
  args: { mythologyType: 'Greek' },
};

test('the page title fills state arguments for the active human', () => {
  assert.equal(
    titleFor({ playerId: 1, activePlayerId: 1, gamestate: divinityDeck }),
    'You must choose a Divinity from the Greek Mythology deck and activate it for free',
  );
  assert.equal(
    titleFor({
      playerId: 1,
      activePlayerId: 1,
      gamestate: {
        name: 'playerTurn',
        description: 'Age ${ageRoman}: ${actplayer} must choose and use an age card',
        descriptionmyturn: 'Age ${ageRoman}: ${you} must choose an age card',
        args: { ageRoman: 'II' },
      },
    }),
    'Age II: You must choose an age card',
  );
});

test('the page title names the AI while it is the active player', () => {
  assert.equal(
    titleFor({ playerId: 1, activePlayerId: 2, gamestate: divinityDeck }),
    'Greedy must choose a Divinity from the Greek Mythology deck and activate it for free',
  );
});
