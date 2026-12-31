const fs = require('node:fs');
const path = require('node:path');

const singaporeDay = new Intl.DateTimeFormat('sv-SE', { timeZone: 'Asia/Singapore' });
const limitFile = (root, slot) => path.join(root, `replay-limit-${slot}.json`);

function pausedUntil(root, slot = '1') {
  const file = limitFile(root, slot);
  if (!fs.existsSync(file)) return null;
  const { resume_on: day } = JSON.parse(fs.readFileSync(file, 'utf8'));
  if (!/^\d{4}-\d{2}-\d{2}$/.test(day)) throw new Error('Invalid replay limit date');
  return singaporeDay.format(new Date()) < day ? day : null;
}

function recordReplayLimit(root, stoppedAt, slot = '1') {
  // Recovering an old manifest must never extend yesterday's pause.
  const stopped = new Date(stoppedAt);
  const day = singaporeDay.format(stopped);
  if (day < singaporeDay.format(new Date()) || pausedUntil(root, slot)) return;
  const tomorrow = new Date(day);
  tomorrow.setUTCDate(tomorrow.getUTCDate() + 1);
  const state = {
    stopped_at: stopped.toISOString(),
    resume_on: tomorrow.toISOString().slice(0, 10),
    time_zone: 'Asia/Singapore',
  };
  fs.mkdirSync(root, { recursive: true, mode: 0o700 });
  const file = limitFile(root, slot);
  const temporary = `${file}.${process.pid}.tmp`;
  fs.writeFileSync(temporary, `${JSON.stringify(state, null, 2)}\n`, { mode: 0o600 });
  fs.renameSync(temporary, file);
}

module.exports = { pausedUntil, recordReplayLimit };
