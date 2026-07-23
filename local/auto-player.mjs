export const scenarioSeeds = Object.freeze({
  coverage: 1,
  scientific: 1,
  military: 1,
  political: 1,
  civilian: 1,
  draw: 1,
});

const wonderPriority = [13, 14, 15, 16];
const profileWonderPriority = Object.freeze({
  scientific: [6],
  military: [2, 9, 12],
  political: [14, 13],
  civilian: [1, 10, 3, 8, 11, 7, 4],
  draw: [],
});

function firstAvailable(args) {
  return args.draftpool?.cards?.find(card => card.available);
}

function firstChamber(args, section) {
  return Object.keys(args.senateSituation?.chambers ?? {})
    .map(Number)
    .filter(chamber => !section || Math.ceil(chamber / 2) === Number(section))
    .sort((left, right) => left - right)[0];
}

function targetChamber(args, section, playerId) {
  const chambers = Object.keys(args.senateSituation?.chambers ?? {})
    .map(Number)
    .filter(chamber => !section || Math.ceil(chamber / 2) === Number(section))
    .sort((left, right) => left - right);
  return chambers.find(chamber => args.senateSituation.chambers[chamber].controller !== playerId)
    ?? chambers[0];
}

function faceDownDecreeChamber(view, section) {
  return (view.gamedatas.decreesSituation ?? [])
    .filter(card => Number(card.type_arg) === 0)
    .map(card => Math.floor(Number(card.location_arg) / 10))
    .filter(chamber => !section || Math.ceil(chamber / 2) === Number(section))
    .sort((left, right) => left - right)[0];
}

function availableCards(view, args) {
  const playerId = view.gamedatas.me_id;
  return (args.draftpool?.cards ?? [])
    .filter(card => card.available)
    .map(card => ({
      ...card,
      costForPlayer: Number(card.cost?.[playerId] ?? Infinity),
      material: view.gamedatas.buildings?.[card.building] ?? {},
    }));
}

function targetCard(profile, card) {
  if (profile === 'scientific') return card.material.scientificSymbol > 0;
  if (profile === 'military') return card.material.military > 0;
  if (profile === 'political') return card.material.type === 'Senator';
  if (profile === 'civilian') {
    return card.material.type === 'Blue'
      || (card.material.victoryPoints > 0
        && card.material.scientificSymbol === 0
        && card.material.military === 0
        && card.material.type !== 'Senator');
  }
  return false;
}

function discardCard(cards, profile) {
  return cards.find(card => !targetCard(profile, card)) ?? cards[0];
}

function builtScienceSymbols(view, playerId) {
  return new Set(Object.values(view.gamedatas.playerBuildings?.[playerId] ?? {})
    .map(card => view.gamedatas.buildings[card.id]?.scientificSymbol)
    .filter(Boolean));
}

function wonderChoice(view, profile, selection) {
  if (profile === 'coverage') {
    return wonderPriority.map(id => selection.find(card => card.id === id)).find(Boolean) ?? selection[0];
  }
  if (profile === 'draw') {
    return view.gamedatas.me_id === 1
      ? selection.find(card => card.id !== 14) ?? selection[0]
      : selection.find(card => card.id === 14) ?? selection[0];
  }
  const priority = profileWonderPriority[profile] ?? [];
  if (view.gamedatas.me_id === 1) {
    return priority.map(id => selection.find(card => card.id === id)).find(Boolean) ?? selection[0];
  }
  return selection.find(card => !priority.includes(card.id)) ?? selection[0];
}

function profileWonder(view, args, profile, cards, coins) {
  const playerId = view.gamedatas.me_id;
  const priorities = profileWonderPriority[profile] ?? [];
  const wonders = args.wondersSituation?.[playerId] ?? [];
  return priorities
    .map(id => wonders.find(wonder => wonder.wonder === id
      && !wonder.constructed
      && wonder.cost <= coins
      && cards.some(card => !targetCard(profile, card))))
    .find(Boolean);
}

function did(trace, action, predicate = () => true) {
  return trace.some(entry => entry.succeeded && entry.action === action && predicate(entry.data));
}

function conspiracyChoice(args, playerId, prepared) {
  const situations = args.conspiraciesSituation?.[playerId] ?? [];
  return Object.values(args._private?.myConspiracies ?? {}).find(card => {
    const situation = situations.find(candidate => candidate.position === card.location_arg);
    return situation && Boolean(situation.prepared) === prepared && !situation.triggered;
  });
}

export function chooseAction(view, profile, trace) {
  const { name, args = {} } = view.gamedatas.gamestate;

  if (name === 'selectWonder') {
    const selection = args.wonderSelection ?? view.gamedatas.wondersSituation.selection;
    const wonder = wonderChoice(view, profile, selection);
    return { action: 'actionSelectWonder', data: { wonderId: wonder.id } };
  }
  if (name === 'conspire') {
    return {
      action: 'actionChooseConspiracy',
      data: { conspiracyId: Object.values(args._private.conspiracies)[0].id },
    };
  }
  if (name === 'chooseConspireRemnantPosition') {
    return { action: 'actionChooseConspireRemnantPosition', data: { top: 0 } };
  }
  if (name === 'chooseConspiratorAction') {
    if (profile === 'political' && view.gamedatas.me_id === 1) {
      return { action: 'actionChooseConspiratorActionPlaceInfluence', data: {} };
    }
    const conspired = trace.some(entry => entry.action === 'actionConspire' && entry.succeeded);
    return conspired
      ? { action: 'actionChooseConspiratorActionPlaceInfluence', data: {} }
      : { action: 'actionConspire', data: {} };
  }
  if (name === 'placeInfluence' || name === 'senateActions') {
    const section = name === 'senateActions' ? args.senateActionsSection : null;
    const chamber = profile === 'political' && view.gamedatas.me_id === 1
      ? targetChamber(args, section, 1)
      : profile === 'coverage'
        ? faceDownDecreeChamber(view, section) ?? firstChamber(args, section)
        : firstChamber(args, section);
    return { action: 'actionPlaceInfluence', data: { chamber } };
  }
  if (name === 'moveInfluence') {
    const playerId = view.gamedatas.me_id;
    const chamberFrom = Object.keys(args.senateSituation.chambers)
      .map(Number)
      .sort((left, right) => left - right)
      .find(chamber => args.senateSituation.chambers[chamber][playerId] > 0);
    const chamberTo = chamberFrom < 6 ? chamberFrom + 1 : chamberFrom - 1;
    return { action: 'actionMoveInfluence', data: { chamberFrom, chamberTo } };
  }
  if (name === 'removeInfluence') {
    const opponentId = view.gamedatas.me_id === 1 ? 2 : 1;
    const chamber = Object.keys(args.senateSituation.chambers)
      .map(Number)
      .sort((left, right) => left - right)
      .find(candidate => args.senateSituation.chambers[candidate][opponentId] > 0);
    return { action: 'actionRemoveInfluence', data: { chamber } };
  }
  if (name === 'placeMinervaToken') {
    const position = Array.from({ length: 19 }, (_, index) => index - 9)
      .find(candidate => candidate !== Number(args.militaryTrack.conflictPawn));
    return { action: 'actionPlaceMinervaToken', data: { position } };
  }
  if (name === 'triggerUnpreparedConspiracy') {
    return { action: 'actionSkipTriggerUnpreparedConspiracy', data: {} };
  }
  if (name === 'chooseDivinityDeck') {
    const type = Object.entries(args.deckCounts)
      .filter(([, count]) => count > 0)
      .map(([candidate]) => Number(candidate))
      .sort((left, right) => left - right)[0];
    return { action: 'actionChooseDivinityDeck', data: { type } };
  }
  if (name === 'chooseDivinityFromDeck') {
    const ids = Object.keys(args.divinities)
      .map(Number)
      .sort((left, right) => left - right);
    const data = { divinityId: ids[0] };
    if (ids.length > 2) data.divinityIdToTop = ids[1];
    return { action: 'actionChooseDivinityFromDeck', data };
  }
  if (name === 'chooseAndPlaceDivinity') {
    const occupied = new Set(Object.keys(args.divinitiesSituation.spaces).map(Number));
    const space = [1, 2, 3, 4, 5].find(candidate => !occupied.has(candidate));
    return {
      action: 'actionChooseAndPlaceDivinity',
      data: { divinityId: Object.values(args._private.divinities)[0].id, space },
    };
  }
  if (name === 'selectStartPlayer') {
    return {
      action: 'actionSelectStartPlayer',
      data: { playerId: profile === 'coverage' || profile === 'draw' ? view.gamedatas.me_id : 1 },
    };
  }
  if (name === 'chooseProgressToken') {
    const tokens = view.gamedatas.progressTokensSituation.board;
    const progressToken = tokens.find(card => profile === 'scientific' && card.id === 4) ?? tokens[0];
    return { action: 'actionChooseProgressToken', data: { progressTokenId: progressToken.id } };
  }
  if (name === 'chooseProgressTokenFromBox') {
    const tokens = Object.values(args._private.progressTokensFromBox);
    const progressToken = tokens.find(card => profile === 'scientific' && card.id === 4) ?? tokens[0];
    return { action: 'actionChooseProgressTokenFromBox', data: { progressTokenId: progressToken.id } };
  }
  if (name === 'chooseEnkiProgressToken') {
    const progressTokenId = [...args.enkiProgressTokenIds]
      .sort((left, right) => left - right)[0];
    return { action: 'actionChooseEnkiProgressToken', data: { progressTokenId } };
  }
  if (name === 'lockProgressToken') {
    const progressToken = Object.values(args._private.progressTokensFromBox)[0];
    return { action: 'actionLockProgressToken', data: { progressTokenId: progressToken.id } };
  }
  if (name === 'playerTurn') {
    const playerId = view.gamedatas.me_id;
    if (profile === 'coverage') {
      const prepared = conspiracyChoice(args, playerId, true);
      if (args.mayTriggerConspiracy && prepared) {
        return { action: 'actionTriggerConspiracy', data: { conspiracyId: prepared.id } };
      }

      const unprepared = conspiracyChoice(args, playerId, false);
      if (!did(trace, 'actionPrepareConspiracy') && unprepared) {
        return {
          action: 'actionPrepareConspiracy',
          data: { buildingId: firstAvailable(args).building, conspiracyId: unprepared.id },
        };
      }

      const offering = args.offeringTokensSituation?.[playerId]?.[0];
      const divinity = Object.values(args.divinitiesSituation?.spaces ?? {})
        .find(card => card.activatable?.[playerId]);
      if (!did(trace, 'actionActivateDivinity') && offering && divinity) {
        return {
          action: 'actionActivateDivinity',
          data: { divinityId: divinity.id, offeringTokenIds: String(offering.id) },
        };
      }

      const politician = args.draftpool.cards.find(card => card.available && card.building >= 74 && card.building <= 80);
      if (!did(trace, 'actionConstructBuilding', data => data.buildingId >= 74 && data.buildingId <= 80) && politician) {
        return { action: 'actionConstructBuilding', data: { buildingId: politician.building } };
      }

      const coins = args.playersSituation?.[playerId]?.coins ?? 0;
      const pantheonWonderBuilt = did(trace, 'actionConstructWonder', data => [15, 16].includes(data.wonderId));
      const targetWonderIds = pantheonWonderBuilt ? [14] : [15, 16];
      const wonder = args.wondersSituation[playerId]
        .find(card => targetWonderIds.includes(card.wonder) && !card.constructed && card.cost <= coins);
      if (wonder) {
        return {
          action: 'actionConstructWonder',
          data: { buildingId: firstAvailable(args).building, wonderId: wonder.wonder },
        };
      }
    }
    if (profile !== 'coverage') {
      const cards = availableCards(view, args);
      const coins = args.playersSituation?.[playerId]?.coins ?? 0;
      if (profile === 'draw' && playerId === 1 && !did(trace, 'actionConstructBuilding')) {
        const neutral = cards.find(card => card.costForPlayer === 2
          && card.material.victoryPoints === 0
          && card.material.military === 0
          && card.material.scientificSymbol === 0
          && card.material.coins === 0
          && ['Brown', 'Grey'].includes(card.material.type));
        if (neutral) {
          return { action: 'actionConstructBuilding', data: { buildingId: neutral.building } };
        }
      }
      if (playerId === 1 && profile !== 'draw') {
        const wonder = profileWonder(view, args, profile, cards, coins);
        if (wonder) {
          return {
            action: 'actionConstructWonder',
            data: { buildingId: discardCard(cards, profile).building, wonderId: wonder.wonder },
          };
        }

        let building;
        if (profile === 'scientific') {
          const symbols = builtScienceSymbols(view, playerId);
          building = cards.find(card => card.costForPlayer <= coins
            && card.material.scientificSymbol > 0
            && !symbols.has(card.material.scientificSymbol));
        } else if (profile === 'military') {
          building = cards
            .filter(card => card.costForPlayer <= coins && card.material.military > 0)
            .sort((left, right) => right.material.military - left.material.military)[0];
        } else if (profile === 'political') {
          building = cards.find(card => card.costForPlayer <= coins && card.material.type === 'Senator');
        } else if (profile === 'civilian') {
          building = cards
            .filter(card => card.costForPlayer <= coins && targetCard(profile, card))
            .sort((left, right) => {
              const typeDifference = Number(right.material.type === 'Blue') - Number(left.material.type === 'Blue');
              return typeDifference || right.material.victoryPoints - left.material.victoryPoints;
            })[0];
        }
        if (building) {
          return { action: 'actionConstructBuilding', data: { buildingId: building.building } };
        }
      }
      const discarded = discardCard(cards, profile);
      return { action: 'actionDiscardBuilding', data: { buildingId: discarded.building } };
    }
    return {
      action: 'actionDiscardBuilding',
      data: { buildingId: firstAvailable(args).building },
    };
  }

  throw new Error(`Unsupported deterministic state: ${name}\n${JSON.stringify(trace.slice(-20))}`);
}

function diagnosticError(error, seed, history) {
  return new Error(`Deterministic game seed ${seed} failed: ${error}\n${JSON.stringify(history.slice(-20))}`);
}

function notificationTypes(result) {
  return result.notifications.map(notification => notification.type);
}

export function recordMechanisms(entry, result, mechanisms, history) {
  const notifications = result.notifications;
  const types = notificationTypes(result);
  const observed = [];
  const evidence = [];
  const add = mechanism => {
    mechanisms.add(mechanism);
    observed.push(mechanism);
  };

  if (types.includes('prepareConspiracy')) add('conspiracy-prepared');
  const triggered = notifications.find(notification => notification.type === 'triggerConspiracy');
  if (triggered && history.some(candidate => candidate.step < entry.step
    && candidate.succeeded
    && candidate.action === 'actionPrepareConspiracy'
    && candidate.data.conspiracyId === triggered.args.conspiracyId)) {
    add('conspiracy-triggered');
  }
  if (types.includes('placeInfluence')) add('influence-placed');
  if (types.includes('decreeControlChanged')) {
    add('senate-control-changed');
    const chambers = notifications
      .filter(notification => notification.type === 'decreeControlChanged')
      .map(notification => notification.args.chamber);
    if (types.includes('decreeReveal')
      && result.gamedatas.decreesSituation.some(card => chambers.includes(Math.floor(card.location_arg / 10)))) {
      add('decree-controlled');
    }
  }
  if (entry.state === 'chooseAndPlaceDivinity' && types.includes('placeDivinity')) {
    add('mythology-resolved');
    add('divinity-placed');
  }
  if (entry.action === 'actionConstructWonder' && [15, 16].includes(entry.data.wonderId) && types.includes('constructWonder')) {
    add('pantheon-wonder-resolved');
  }
  const activation = notifications.find(notification => notification.type === 'activateDivinity');
  if (activation) {
    add('divinity-activated');
    if (activation.args.offeringTokenIds?.length > 0) add('offering-used');
  }
  const offering = notifications.find(notification => notification.type === 'takeToken'
    && notification.args.type === 'offering');
  if (offering) {
    evidence.push({
      type: 'offering-acquired',
      notification: offering.type,
      tokenId: offering.args.tokenId,
      playerId: offering.args.playerId,
      discount: offering.args.discount,
    });
  }

  entry.notifications = types;
  entry.mechanisms = observed;
  entry.evidence = evidence;
}

function privateCardIds(privateData) {
  return new Set(Object.values(privateData?.myConspiracies ?? {}).map(card => card.id));
}

async function verifyPrivateIsolation(callRuntime, snapshot, view, viewerId, history) {
  const activePrivate = view.gamedatas.gamestate.args?._private;
  if (!activePrivate || Object.keys(activePrivate).length === 0) return null;

  const opponentId = Object.keys(snapshot.players).map(Number).find(id => id !== viewerId);
  const opponent = await callRuntime({ type: 'view', snapshot, viewerId: opponentId });
  const opponentPrivate = opponent.gamedatas.gamestate.args?._private ?? {};
  const activeOnlyKeys = Object.keys(activePrivate).filter(key => key !== 'myConspiracies');
  const leakedKey = activeOnlyKeys.find(key => Object.hasOwn(opponentPrivate, key));
  const opponentIds = privateCardIds(opponentPrivate);
  const leakedCard = [...privateCardIds(activePrivate)].find(id => opponentIds.has(id));
  if (leakedKey || leakedCard) {
    throw diagnosticError(`Private state leaked to player ${opponentId}`, snapshot.rngState, history);
  }
  return true;
}

export async function playDeterministicGame({ callRuntime, seed, profile, maxSteps }) {
  let result = await callRuntime({ type: 'bootstrap', seed });
  const history = [];
  const mechanisms = new Set();

  for (let step = 0; step < maxSteps && result.gamedatas.gamestate.name !== 'gameEnd'; step += 1) {
    const viewerId = result.snapshot.activePlayerId;
    const view = await callRuntime({ type: 'view', snapshot: result.snapshot, viewerId });
    const choice = chooseAction(view, profile, history);
    const entry = { step, state: view.gamedatas.gamestate.name, viewerId, ...choice };
    history.push(entry);
    entry.privateIsolated = await verifyPrivateIsolation(callRuntime, result.snapshot, view, viewerId, history);
    const payment = ['actionConstructBuilding', 'actionConstructWonder'].includes(choice.action)
      ? await callRuntime({
        type: 'payment_options',
        snapshot: result.snapshot,
        action: choice.action,
        data: choice.data,
        viewerId,
      })
      : { ok: true, options: [] };
    if (!payment.ok) throw diagnosticError(payment.error, seed, history);
    const paymentSymbol = payment.options[0]?.symbol;
    result = await callRuntime({
      type: 'action',
      snapshot: result.snapshot,
      action: choice.action,
      data: choice.data,
      viewerId,
      ...(paymentSymbol === undefined ? {} : { paymentSymbol }),
    });
    if (!result.ok) throw diagnosticError(result.error, seed, history);
    entry.succeeded = true;
    recordMechanisms(entry, result, mechanisms, history);
  }

  if (result.gamedatas.gamestate.name !== 'gameEnd') {
    throw diagnosticError(
      `exceeded ${maxSteps} steps in ${result.gamedatas.gamestate.name}`,
      seed,
      history,
    );
  }

  return { result, history, mechanisms };
}
