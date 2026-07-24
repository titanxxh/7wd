import { readFile } from 'node:fs/promises';

import { chooseAction } from '../../local/auto-player.mjs';
import { callRuntime } from '../../local/runtime-client.mjs';

const manifest = JSON.parse(await readFile(new URL('./wonder_contracts.json', import.meta.url)));

const wonderId = Number(process.argv[2]);
const contract = manifest.contracts.find(candidate => candidate.wonder_id === wonderId);
const seed = Number(process.argv[3] ?? contract?.seed);

if (!contract || !Number.isSafeInteger(seed)) {
  throw new Error('Usage: node tools/ai/wonder_trace.mjs <wonder-id> [seed]');
}

let result = await callRuntime({ type: 'bootstrap', seed });
const history = [];
let constructed = false;

for (let step = 0; step < 180; step += 1) {
  const viewerId = result.snapshot.activePlayerId;
  const view = await callRuntime({ type: 'view', snapshot: result.snapshot, viewerId });
  const { name, args = {} } = view.gamedatas.gamestate;
  let choice;
  if (name === 'playerTurn' && !constructed) {
    const playerId = view.gamedatas.me_id;
    const wonder = args.wondersSituation[playerId]
      .find(candidate => candidate.wonder === wonderId && !candidate.constructed);
    const building = args.draftpool.cards.find(candidate => candidate.available);
    if (wonder && building && wonder.cost <= args.playersSituation[playerId].coins) {
      choice = {
        action: 'actionConstructWonder',
        data: { buildingId: building.building, wonderId },
      };
    } else {
      choice = {
        action: 'actionDiscardBuilding',
        data: { buildingId: building.building },
      };
    }
  } else if (name === 'chooseDivinityDeck') {
    const type = Number(Object.entries(args.deckCounts)
      .find(([candidate, count]) => Number(candidate) === 2 && count > 0)?.[0]
      ?? Object.entries(args.deckCounts).find(([, count]) => count > 0)[0]);
    choice = { action: 'actionChooseDivinityDeck', data: { type } };
  } else if (name === 'chooseDivinityFromDeck') {
    const ids = Object.keys(args.divinities).map(Number).sort((left, right) => left - right);
    const divinityId = ids.find(id => id === 4 || id === 6) ?? ids[0];
    const data = { divinityId };
    if (ids.length > 2) data.divinityIdToTop = ids.find(id => id !== divinityId);
    choice = { action: 'actionChooseDivinityFromDeck', data };
  } else if (name === 'chooseDiscardedBuilding') {
    const building = result.snapshot.decks.building.find(card => card.location === 'discard');
    choice = {
      action: 'actionChooseDiscardedBuilding',
      data: { buildingId: building.id },
    };
  } else {
    choice = chooseAction(view, 'draw', history);
  }

  history.push({ step, state: name, viewerId, ...choice });
  result = await callRuntime({
    type: 'action',
    snapshot: result.snapshot,
    action: choice.action,
    data: choice.data,
    viewerId,
  });
  if (!result.ok) throw new Error(result.error);
  if (choice.action === 'actionConstructWonder' && choice.data.wonderId === wonderId) {
    constructed = true;
  }
  if (constructed && ['playerTurn', 'gameEnd'].includes(result.gamedatas.gamestate.name)) {
    break;
  }
}

if (!constructed) {
  throw new Error(`Wonder ${wonderId} was not constructed with seed ${seed}`);
}

process.stdout.write(JSON.stringify({
  seed,
  wonderId,
  history,
  finalState: result.gamedatas.gamestate.name,
}));
