---
status: accepted
---

# Limit Deep CFR to closed subgames

## Context

A fixed-seed structural probe expanded 2.2 million nodes without completing one full-game traversal in 20 seconds. The original dense sample contract would also require about 88.6 GiB per million samples. Meanwhile, the completed 50M PPO remains far below GreedyBot and OneStepBot, so a small Deep CFR experiment cannot close the complete-game strength gap.

## Decision

Stage 4B is a non-blocking diagnostic over only the four stage-three information-closed subgames. It uses a repository-local Python/PyTorch adaptation over the existing C++ `pyspiel` rules, strict legal masks, the shared `signed_log1p_v1` preprocessing, and native exact exploitability.

Each fixture runs independently for seeds `11,23,37,53,71`. Every fixture must reach median exploitability at most `0.05` and improve at least 80% over uniform. Runs are single-process, in-memory, sequential, fixed to CPU `0-23`, and limited to 24 Torch threads and 40 GiB RSS. A smoke and one-fixture calibration freeze one candidate budget before the `4×5` matrix.

## Consequences

Stage 4B does not produce a complete-game policy, use Validation/Test roots, enter stage five, or compare against PPO. Multiprocess traversal, mmap, WAL, compression, Stretch, mid-cell checkpoints, new Python dependencies, and a C++ Deep CFR solver are deferred until measurements establish a need.

Stage five treats OneStepBot as the current practical baseline. Improving complete-game strength requires a separate specification rather than expanding Stage 4B.
