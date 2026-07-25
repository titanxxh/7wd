# Repository Guidelines

## Project Structure & Module Organization

The BGA server entry points are `sevenwondersduel.game.php`, `sevenwondersduel.action.php`, and `states.inc.php`. Rule objects live in `modules/php/`; state-machine traits are in `modules/php/States/`. Browser behavior is primarily in `sevenwondersduel.js`, with reusable animation code under `modules/js/`, ordered stylesheets under `css/`, templates at the repository root, and licensed artwork in `img/`.

`local/` provides the standalone development runtime and its Node tests. The OpenSpiel-compatible C++20 engine is under `cpp/game/`, with generated registries in `cpp/generated/` and tests in `cpp/tests/`. AI schemas and generators live in `tools/ai/`; design specifications are in `docs/specs/`.

## Build, Test, and Development Commands

- `npm run local` starts the local UI/PHP runtime on port 5101, binding to the `eth0` IPv4 address when available.
- `npm run check:local` syntax-checks local JavaScript modules.
- `npm run test:local` runs all Node tests in `local/*.test.mjs`.
- `npm run smoke:local` and `npm run smoke:browser` exercise server and browser flows.
- `CC=clang-17 CXX=clang++-17 cmake -S . -B /tmp/seven-wonders-duel-clang -DCMAKE_BUILD_TYPE=Release` configures the only supported C++ toolchain.
- `cmake --build /tmp/seven-wonders-duel-clang --parallel && ctest --test-dir /tmp/seven-wonders-duel-clang --output-on-failure` builds and tests the engine.
- CMake `FetchContent` pins OpenSpiel and Abseil source revisions. Do not describe intentionally disabled upstream OpenSpiel tests as missing dependencies.
- CMake configuration alone does not build `pyspiel`. After configuring, run `cmake --build /tmp/seven-wonders-duel-clang --target pyspiel --parallel 2`, then verify with `PYTHONPATH=/tmp/seven-wonders-duel-clang/open_spiel-build/python .venv/bin/python -c 'import pyspiel; pyspiel.load_game("seven_wonders_duel")'`; use that same `PYTHONPATH` for long Python or differential gates.
- `python3 tools/ai/generate.py --check && python3 -m unittest tools/ai/tests/test_generation.py` checks generated materials and action tables.
- `python3 -m venv .venv && .venv/bin/python -m pip install -r requirements-ai.lock` recreates the pinned Python 3.11/x86_64 CPU training environment. Do not use the system Python for PPO tests or training.
- `.venv/bin/python -m tools.ai.ppo.contract --output artifacts/ppo/preflight.json` verifies PyTorch, pyspiel, Clang, schemas, dependency lock, and stage-two/three report hashes before training.
- Add `-DSEVEN_WONDERS_DUEL_BUILD_EVALUATION_RUNNER=ON -DPython3_EXECUTABLE=$PWD/.venv/bin/python` to the Clang CMake configure command when building `duel_evaluation_runner`.
- `.venv/bin/python -m tools.ai.train_ppo --target-decisions 10000 --output artifacts/ppo/run` starts the fixed-seed Smoke; resume only from a checkpoint under the same output root.
- `.venv/bin/python -m tools.ai.evaluate_ppo --mode validation --checkpoint CHECKPOINT --output REPORT` runs the reserved 256-root double-seat Validation suite. Never use Test roots during 4A training or selection.

## Coding Style & Naming Conventions

Match surrounding code: four-space PHP indentation, two-space C++ and JavaScript indentation, and semicolons in JavaScript. C++ targets C++20 and must compile with Clang 17. Use `PascalCase` for C++ types/tests, `camelCase` for PHP and JavaScript methods, and existing numeric prefixes for CSS files. Do not hand-edit files in `cpp/generated/`; update their source schema and rerun the generator.

## Testing Guidelines

Name tests `*_test.cc`, `*.test.mjs`, or `test_*.py`. Add a focused regression test for every rule change, including illegal-action atomicity and both player viewpoints where information differs. Randomized scenarios must use fixed seeds. Run the focused test while iterating, then the relevant full suite before review.

## AI Rule & Spec Completion Gates

Complete and verify one AI spec before starting the next. Build a requirement-to-evidence checklist from each spec; never mark a stage complete from document status or one aggregate green test alone.

The supported ruleset is always the base game plus Pantheon and Agora. Fixed seeds provide reproducibility, not coverage: preserve W01–W16 tests, 10 cross-wonder contracts, five terminal profiles, the all-extension flow, and full stress/differential gates.

For information-set fixtures, document the conditioned public boundary and prove the enumerated hidden worlds are complete for that boundary. Do not describe a selected subset as globally information-set closed.

Run focused tests while iterating, then each expensive full gate once. Update `docs/reports/` only from fresh results, including commands, counts, timings, and schema/contract hashes. Retain failures under ignored `artifacts/`; never commit them.

Run PPO tests with `.venv/bin/python`. A recorded dependency lock hash is insufficient unless preflight also reports `lock_matches_environment: true`.

Run performance benchmarks only while other CPU-intensive gates are idle. Correctness suites may run concurrently, but loaded benchmark results are not acceptance evidence.

Keep version domains distinct: `schema_manifest.json` schema version 1 and `kGameActionRegistryVersion` 1 are training contracts; `kStateFormatVersion` 11 independently versions serialized game state.

Stop after each stage at a reviewable checkpoint. Commit, merge, or create a worktree only when explicitly requested.

## Commit & Pull Request Guidelines

History follows Conventional Commit subjects such as `feat:`, `fix:`, `test:`, `docs:`, `build:`, and `refactor:`. Keep commits narrowly scoped. Pull requests should describe the rule or behavior changed, list exact verification commands, cite the applicable rule/spec, and include screenshots for visible UI changes. Never commit secrets, local caches, build directories, or unlicensed assets.

## Agent skills

### Issue tracker

Issues and PRDs are tracked in GitHub Issues via `gh`. See `docs/agents/issue-tracker.md`.

### Triage labels

The default canonical triage labels are used unchanged. See `docs/agents/triage-labels.md`.

### Domain docs

This is a single-context repo. See `docs/agents/domain.md`.
