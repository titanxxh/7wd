const fs = require('node:fs');
const { parseBgaReplay } = require('../../local/bga-replay.mjs');

function validateCapture(value, tableId) {
  const capture = parseBgaReplay(value);
  if (String(capture.source.table_id) !== String(tableId)
      || capture.ruleset?.pantheon !== true
      || capture.ruleset?.agora !== true
      || !Array.isArray(capture.players)
      || capture.players.length !== 2
      || !capture.result?.victory
      || capture.replay.packets.length === 0
      || ![1, 2].every(id => Number(capture.replay.initial_states[id]?.me_id) === id)) {
    throw new Error('Incomplete BGA replay capture');
  }
  return capture;
}

function readLocalCapture(file, tableId) {
  if (!fs.existsSync(file)) return null;
  const text = fs.readFileSync(file, 'utf8');
  try {
    return validateCapture(text, tableId);
  } catch {
    // An interrupted or malformed capture still needs to be fetched.
    return null;
  }
}

module.exports = { readLocalCapture, validateCapture };
