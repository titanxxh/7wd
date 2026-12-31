const fs = require('node:fs');

const day = new Intl.DateTimeFormat('sv-SE', { timeZone: 'Asia/Singapore' });

function readReviews(queuePath) {
  const file = `${queuePath}.review.json`;
  if (!fs.existsSync(file)) return {};
  const entries = JSON.parse(fs.readFileSync(file, 'utf8'));
  for (const [id, entry] of Object.entries(entries)) {
    if (!/^\d+$/.test(id) || !['retry', 'unavailable'].includes(entry.reason)
        || !/^\d{4}-\d{2}-\d{2}$/.test(entry.checked)) {
      throw new Error('Invalid replay review entry');
    }
  }
  return entries;
}

module.exports = { readReviews, today: () => day.format(new Date()) };
