# Local table: play the AI, replay every match

One command builds and starts the web table, the PHP rules and the C++ AI
service on this ARM64 DGX Spark. Base game, Pantheon and Agora are always on.

```bash
docker compose up --build -d     # first build compiles the runner (a few minutes)
# open http://127.0.0.1:5101/local/
docker compose logs -f table     # AI decisions and timings
docker compose down              # stop; saved matches stay on disk
```

Requirements: the local base image `seven-wonders-duel-dgx:25.11-v1` (used for
training) and network access to Docker Hub for `node:24-bookworm-slim` on the
first build.

Docker never creates host directories for this stack, because they would
belong to root. In a fresh checkout, create them once:

```bash
mkdir -p artifacts/local-play/data artifacts/local-play/models
```

Otherwise `up` stops with `bind source path does not exist`.

The compose project name is fixed (`seven-wonders-duel-local`), so there is one
table per host. `docker compose up` in another checkout replaces the running
table with that checkout's code and data directory, and `docker compose down`
in any checkout stops it. Use `-p <name>` for a second stack.

By default the port is bound to `127.0.0.1` only. To reach the table from
other devices, set `LOCAL_PLAY_BIND`, for example to this host's Tailscale
address in a git-ignored `.env` file next to `compose.yaml`. The table has no
login: anyone who can reach the port can play, list, export and continue
matches.

`docker compose up` first runs the one-shot `s2-602-export` service. It reads
the formal S2 update 602 checkpoint read-only, checks its SHA-256 and then
exports the actor (or re-checks an existing export) before the table starts.
A 602 problem never stops the table. If the checkpoint is missing or differs,
an actor exported earlier from the formal checkpoint stays in use. Without
such an actor, 602 is disabled in the menu with the reason (`docker compose
logs s2-602-export` has the details).

Next, the one-shot `s2-704-install` service checks the formal S2 update 704
actor (the training run's own export, `S2_704_SOURCE`) by SHA-256 and copies it
unchanged to `models/s2-704/`. 704 is not re-exported. It fails the same way as
602: an installed copy with the formal SHA-256 stays in use, otherwise only 704
is disabled, with the reason (`docker compose logs s2-704-install`).

The one-shot `v2-u81-install` service does the same for the V2 u81 checkpoint
(`V2_U81_SOURCE` below `V2_U81_SOURCE_ROOT`). It copies the file to
`models/v2-u81/`, and a problem only disables the three V2 u81 opponents
(`docker compose logs v2-u81-install`). In a worktree without the training
artifacts, set `V2_U81_SOURCE_ROOT` to the main checkout.

The one-shot `v2-j4-u20-install` service does the same for the promoted official
champion V2 J4 u20 (`V2-96-Aux-GatedResV, T=4`, `V2_J4_U20_SOURCE` below
`V2_J4_U20_SOURCE_ROOT`). It copies the file to `models/v2-j4-u20/`, and a
problem only disables the three V2 J4 u20 opponents (`docker compose logs
v2-j4-u20-install`).

For [DinoBoard 专家](../dino/README.md), install the optional CPU extension
and both ONNX files under `$LOCAL_PLAY_MODELS/dinoboard`. The table mounts
the directory read-only. Restart the table after replacing a running model.

## Opponents

| Menu | Runner policy | Identity checked |
| --- | --- | --- |
| Random | `uniform` | `554e49464f524d01` |
| Greedy | `greedy:v1` | `619757e46452cca2` |
| TunedGreedy (S1) | `greedy-tuned:v1:67,8000,6873,4,370,408,2022,2060,233,1,8000` | `09a26c5d296645ef` |
| OneStep | `one_step:v1` | `09f3d0c6b4abdb83` |
| Strategist v12 | `strategist:v1` | `9c3304c33e33df49` |
| S2 update 602 | `--policy-logits` actor, policy ID `2026121601` | source checkpoint `2b848e9e…f6b`, exported actor SHA-256 from its manifest |
| S2 update 704 | `--policy-logits` actor, policy ID `2026121601` | formal export `actor-00704.ts`, SHA-256 `3ca8d6fe…d07b` (`artifacts/restart-s2/milestone.sha256`) |
| V2 u81 (G64) | `local/v2/serve.py --search g64`, policy ID `2026121664` | Phase 3b-2 checkpoint `u0081/state.pt`, SHA-256 `c1550aae…43f8` |
| V2 u81 (G32) | `local/v2/serve.py --search g32`, policy ID `2026121632` | the same file |
| V2 u81 (Bare) | `local/v2/serve.py --search bare`, policy ID `2026121600` | the same file |
| V2 J4 u20 (G64) | `local/v2/serve.py --search g64`, policy ID `2026123064` | Phase 3b-5-fix9 / 3b-5-eval9 promoted champion `j404/u0020/state.pt` (`GatedResV, T=4`), SHA-256 `192dcf39…352d` |
| V2 J4 u20 (G32) | `local/v2/serve.py --search g32`, policy ID `2026123032` | the same file |
| V2 J4 u20 (Bare) | `local/v2/serve.py --search bare`, policy ID `2026123000` | the same file |
| DinoBoard 专家 | `local/dino/serve.py`, policy ID `2026122801` | main and belief ONNX files, combined SHA-256 `fc3011e2…327f` |
| 50M PPO (legacy) | `PPO_POLICY_PATH` | `8b0103…f809`; disabled with the reason when the file is absent |

When the runner starts, it reports its policy ID, policy hash and token. The
server serves a policy only if all three match the menu entry. An opponent
that is missing or fails to verify is disabled in the menu with the reason;
no other policy is substituted for it. A worker process that has exited is
replaced before its next use and never reported as verified.

The December 20, 2026 hidden-card fix changes the identities of Greedy,
TunedGreedy, OneStep and Strategist. Rebuild the runner and the local table
together. History still replays the recorded moves. Continuing an unfinished
match requires the original opponent version.

602 and 704 are served with the ladder's sampling rule: the actor's
`ladder_cpu_logits`, the legal-action mask, and the ladder candidate stream
`2026121601` (the stream 704's acceptance evaluation used).
Only the policy hash tells the two apart. Two runner checks compare serve with the ladder sampler:

- `--mode serve-parity` (Development roots only, at most 64 per run) replays
  ladder games and checks every serve decision against the ladder decision.
  When serve returns a construction together with its Decree payment, the
  payment is compared with the ladder's choice at the payment node.
- `--mode atomic-payment` checks the same on a fixed Decree position.

The V2 opponents use pinned checkpoints (`V2 u81` and `V2 J4 u20`) and
`local/v2/serve.py`, a separate worker that speaks the runner's protocol:

- It runs on the CPU only, with one thread by default (`--threads`,
  `V2_THREADS`, or `V2_U81_THREADS`), and hides every GPU before it loads Torch.
- It also checks the parameter digest (`85` tensors for `u81`, `91` tensors for
  `J4 u20` with the `T=4` gated residual value head) and the material table.
  Each opponent accepts only its own checkpoint SHA-256 and policy ID, so an
  archived match names the checkpoint and mode it was played with.
- G32 and G64 are the exact Gumbel searches of Phase 3b-3: budget 32, depth 7
  and budget 64, depth 9; both with kmax 8, political reply on and `c_scale`
  0.45. Bare samples once from the softmax over legal logits.
- Until December 26, 2026 G32 used the training value, `c_scale` 0.10, under the
  same policy ID. Phase 3b-3 measured 68.0% (G32) and 73.4% (G64) against
  Strategist v12 with 0.45, over 512 games each.
- All three draw from `PolicyWord(KnowledgeHash, seat, 20261216, 0)`. The same
  position, as the AI knows it, always gives the same move.
- `local/v2/frozen/` and `local/v2/native/frozen/` are unmodified copies of the
  sealed Phase 3b-2 and 3b-3 sources. Do not edit them. `local/v2/native/module.cc` holds the
  protocol and is built as `duel_v2_engine.so` in the image.

Strategist may think for several seconds. The timeout is 300 seconds for
Strategist and for DinoBoard budgets above 100 simulations per search.
DinoBoard allows 60 seconds at lower budgets, including the default of 100.
The other policies allow 30 seconds.
The page shows the elapsed time. If a
decision fails or times out, the table pauses. **Retry same decision** asks a
fresh worker for the same decision, and nothing is committed until it
succeeds.

## Automatic archive and replay

Every match has its own ID. The browser saves it when the match opens and
after every committed human or AI step. A construction and its Decree payment
are saved as one step. The server accepts a save only if replaying the stored
seed and actions through the PHP rules reproduces the same table. Each file is
written atomically. Unsent steps wait in the browser and are retried; the
**Archive** readout in the header shows the save state.

**Undo** in the header takes back your last move and every AI move after it. It
can be repeated, and it also works while the AI is thinking. The match
continues under a new match ID with the same seed, so the same moves draw the
same cards again. The old record keeps the undone moves, names the new match in
`supersededBy` and is no longer listed in **History**. Another browser that
still holds the undone moves follows to the new match when it is reloaded.
After a finished match, **Undo** opens a new unfinished match and the result
stays in **History**.

Hover a card to read its tooltip. A face-up draft card shows the construction
cost for both players, also while it is still covered, while the AI is
thinking and in a replay.

If the same match is continued in two browsers:

- A browser that is merely behind the archive shows **Behind · archive at step N**.
  Its older copy adds nothing and is not resent. **History → Load saved
  version** brings it up to date.
- A browser whose moves differ from the archive shows **Conflict**. Its moves
  stay in that browser and are never dropped. **Save my moves as a new match**
  stores them as a separate match: same seed, seats and AI, new ID.
- **Continue** or **Load saved version** in a browser that still holds unsaved
  moves of that match resumes from them when they extend the saved version.
  When they differ, it asks first, then keeps them as a new match in History
  before loading the saved version. A save never overwrites unsaved moves of
  another line of the same match; they are kept as a new match instead.

Details:

- Files are written to `artifacts/local-play/data/matches/<match-id>.json` (`LOCAL_PLAY_DATA`).
  Starting a new match, switching browsers and rebuilding the container all keep earlier matches.
  Saves of one match are serialized with a lock file (`<match-id>.lock`), also
  between the Docker table and `npm run local` when they share the directory.
  The default directory is inside this checkout (ignored by git). Removing the
  checkout or worktree removes it too. Set `LOCAL_PLAY_DATA` to keep matches elsewhere.
- Each record holds the seed, every chance event (the tape), both seats, the AI
  identity, the canonical action order, every step and its actor, the result,
  and the session envelope needed to continue. `steps[].archivedAt` is when the
  archive first stored the step. Steps that waited during an outage share the
  time of the save that delivered them.
- **History** lists matches. **Replay** steps read-only from step 0 to the end
  (buttons or ←/→). The live match stays unchanged and the AI stays idle.
  Unfinished matches allow only your own seat. The server rejects a replay
  if its actions no longer reach the saved table.
- **View** switches between the two players and **Omniscient** at the same
  step in finished matches and two-seat BGA captures. Dashed outlines mark
  revealed hidden cards. **Hidden cards** lists private choices and, for
  local matches, the reconstructed decks. BGA captures omit the shuffle.
  The viewer combines both seats and later reveals, leaving unrecorded
  cards face down and listing them as **Unknown**.
- **Export** downloads the full record, including the seed, so it reveals
  hidden cards.
- **Continue** resumes an unfinished match, also from another browser.
- **Open replay** lists local full-expansion BGA matches. Use **Open JSON file**
  to import a file. `?library=all` opens the library and `?library=top` shows
  up to ten recent picks. The server uses Python 3 to join replay headers
  with the mounted Elo scans by table and player ID. Missing ratings and
  finish times sort last. Picks use the latest global ranking snapshot,
  one distinct normal finish per featured player in the preceding 30 days,
  both pre-game ratings above 1800, strongest opponent first.
- `?replay=<table>` reads
  `<table>.json` from `LOCAL_PLAY_BGA_REPLAYS`. BGA captures are personal data
  and not in the repository, so the default is an empty directory.

## Settings (environment variables for `docker compose`, or a `.env` file)

| Variable | Default |
| --- | --- |
| `LOCAL_PLAY_BIND` / `LOCAL_PLAY_PORT` | `127.0.0.1` / `5101` |
| `LOCAL_PLAY_DATA` | `./artifacts/local-play/data` (must exist) |
| `LOCAL_PLAY_MODELS` | `./artifacts/local-play/models` (must exist; 602 export, 704, V2 u81 and V2 J4 u20 copies, optional `ppo-50m/policy.ts`) |
| `S2_602_CHECKPOINT` | `artifacts/restart-s2/paused-602/latest.pt`, relative to the repository root (read-only) |
| `S2_704_SOURCE` | `artifacts/restart-s2/ppo-s2/actor-00704.ts`, relative to the repository root (read-only) |
| `V2_U81_SOURCE_ROOT` | `.`; checkout that holds the training artifacts (read-only, must exist) |
| `V2_U81_SOURCE` | `artifacts/restart-s3/arch-v2/phase3-search/3b-2/runs/g03/u0081/state.pt`, relative to `V2_U81_SOURCE_ROOT` |
| `V2_J4_U20_SOURCE_ROOT` | `.`; checkout that holds the V2 J4 u20 training artifacts (read-only, must exist) |
| `V2_J4_U20_SOURCE` | `artifacts/restart-s3/arch-v2/phase3-search/3b-5-fix9/runs/j404/u0020/state.pt`, relative to `V2_J4_U20_SOURCE_ROOT` |
| `LOCAL_PLAY_BGA_REPLAYS` | `./local/docker/no-bga-replays` (empty), for example `./training-games/bga` |
| `LOCAL_PLAY_UID` / `LOCAL_PLAY_GID` | `1000` |
| `LOCAL_PLAY_BUILD_PARALLEL` | `4` compile jobs for the runner |
| `LOCAL_PLAY_IMAGE` | `seven-wonders-duel-local:dev` |

The build context is an allowlist (`Dockerfile.dockerignore`). Artifacts,
checkpoints and BGA captures are mounted at run time and never copied into the
image. The runner's build cache is shared by all checkouts, so the sources are
mirrored into it by content before each build (`sync_tree.py`), and it is
locked while a build uses it.

## Without Docker

`npm run local` still works as before. It saves to the same data directory by
default. It listens on the `eth0` address, or on all interfaces when there is
no `eth0`; use `HOST=127.0.0.1 npm run local` to keep the archive private. 602
needs `S2_602_ACTOR` to point to an exported actor and 704 needs `S2_704_ACTOR`
to point to the formal export (default `artifacts/local-play/models/s2-704/actor-00704.ts`),
and a runner built from
a tree that includes `--policy-logits` serve support. `tools/ai/run_ladder_dgx.sh`
does not expose `artifacts/` to the runner, so 602 and 704 show as unavailable there.
V2 u81 needs `V2_U81_CHECKPOINT`, V2 J4 u20 needs `V2_J4_U20_CHECKPOINT`, and
both need `DUEL_V2_ENGINE_DIR` pointing to a `duel_v2_engine.so` built with
`-DSEVEN_WONDERS_DUEL_BUILD_LOCAL_V2=ON`.

## Checks

```bash
node --test local/match-archive.test.mjs local/match-archive-client.test.mjs local/local-play-server.test.mjs
# Isolated stack: its own image tag, port, data and model directories, never
# the user's table, archive or image.
mkdir -p /tmp/swd-test-data /tmp/swd-test-models
export LOCAL_PLAY_IMAGE=seven-wonders-duel-local:test LOCAL_PLAY_BIND=127.0.0.1 \
  LOCAL_PLAY_PORT=5191 LOCAL_PLAY_DATA=/tmp/swd-test-data LOCAL_PLAY_MODELS=/tmp/swd-test-models
docker compose -p swd-local-test up -d --build
node local/local-play-e2e.mjs opponents  --base http://127.0.0.1:5191 --out /tmp/e2e-opponents.json
node local/local-play-e2e.mjs full-match --base http://127.0.0.1:5191 --out /tmp/e2e-full.json
node local/local-play-e2e.mjs replay     --base http://127.0.0.1:5191 --match <id> --out /tmp/e2e-replay.json
node local/local-play-e2e.mjs fork       --base http://127.0.0.1:5191 --via continue --out /tmp/e2e-fork.json
node local/local-play-e2e.mjs undo       --base http://127.0.0.1:5191 --out /tmp/e2e-undo.json
node local/local-play-e2e.mjs tooltips   --base http://127.0.0.1:5191 --out /tmp/e2e-tooltips.json
# Slow and timed-out AI turns: add -f local/docker/test/compose.slow-ai.yaml, then
node local/local-play-e2e.mjs slow       --base http://127.0.0.1:5191 --out /tmp/e2e-slow.json
docker compose -p swd-local-test down
```

The e2e driver refuses port 5101 (the user's table) unless `--allow-user-archive` is given.
