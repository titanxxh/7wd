import { playDeterministicGame, scenarioSeeds } from '../../local/auto-player.mjs';
import { callRuntime } from '../../local/runtime-client.mjs';

const profile = process.argv[2];
const seed = Number(process.argv[3] ?? scenarioSeeds[profile]);

if (!Object.hasOwn(scenarioSeeds, profile) || !Number.isSafeInteger(seed)) {
  throw new Error('Usage: node tools/ai/profile_trace.mjs <profile> [seed]');
}

const game = await playDeterministicGame({
  callRuntime,
  seed,
  profile,
  maxSteps: 240,
});

process.stdout.write(JSON.stringify({
  seed,
  profile,
  history: game.history.map(({ state, viewerId, action, data }) => ({
    state,
    viewerId,
    action,
    data,
  })),
  mechanisms: [...game.mechanisms].sort(),
  terminal: game.result.snapshot.globals.end_game_condition,
}));
