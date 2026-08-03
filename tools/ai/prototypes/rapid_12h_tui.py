#!/usr/bin/env python3
"""SSH-friendly TUI for the throwaway 12-hour experiment specification."""

from __future__ import annotations

import shlex
import sys
from pathlib import Path


if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tools.ai.prototypes.rapid_12h_logic import (  # noqa: E402
    DATA_CONFIG,
    IMAGE_ID,
    MODEL_CONFIG,
    SCENARIOS,
    SEARCH_CONFIG,
    STAGES,
    TOTAL_MINUTES,
    ExperimentState,
    advance,
    final_gate_results,
    reset,
    run_to_terminal,
)


BOLD = "\033[1m"
DIM = "\033[2m"
RESET = "\033[0m"


def clock(minutes: int) -> str:
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def field(name: str, value: object) -> None:
    print(f"{BOLD}{name:<15}{RESET} {value}")


def render_state(state: ExperimentState) -> None:
    next_stage = state.next_stage
    field("Scenario", f"{state.scenario_key}: {state.scenario.description}")
    field("Clock", f"{clock(state.elapsed_minutes)} / 12:00")
    field("Verdict", state.verdict)
    field("Reason", state.reason)
    field("Next stage", next_stage.title if next_stage else "none")
    field("Generations", state.generations)
    field("Self-play games", state.self_play_games)
    field("Learner steps", state.learner_steps)
    field("Checkpoints", ", ".join(state.checkpoints) or "none")
    field("Artifacts", len(state.artifacts))
    print(f"\n{BOLD}Observed metrics{RESET}")
    for event in state.metric_events[-7:]:
        print(f"  {event}")
    if not state.metric_events:
        print(f"  {DIM}none; no evaluation set has been read{RESET}")
    print(f"\n{BOLD}Last transition{RESET}\n  {state.last_event}")


def render_timeline(state: ExperimentState) -> None:
    print(f"{BOLD}Frozen 12-hour timeline{RESET}")
    for index, stage in enumerate(STAGES):
        if index < state.stage_index:
            marker = "✓"
        elif index == state.stage_index and state.verdict == "RUNNING":
            marker = "→"
        else:
            marker = "·"
        print(
            f"{marker} {clock(stage.start_minute)}–{clock(stage.end_minute)} "
            f"{stage.title} {DIM}[{stage.resources}]{RESET}"
        )


def render_config() -> None:
    print(f"{BOLD}Runtime{RESET}")
    print(f"  image={IMAGE_ID}")
    print("  seed=20260803; SplitMix64-v1 domain-separated streams")
    print("  BF16 requires >=1.20x FP32 and numeric parity; otherwise FP32/TF32")
    print("  compile requires <=300s cold, no break/recompile, >=1.10x eager")
    print("  actors selected once from 8/12/16 by stable games/s knee")
    print(f"\n{BOLD}Model{RESET}")
    for line in MODEL_CONFIG:
        print(f"  {line}")
    print(f"\n{BOLD}Search{RESET}")
    for line in SEARCH_CONFIG:
        print(f"  {line}")
    print(f"\n{BOLD}Data{RESET}")
    for line in DATA_CONFIG:
        print(f"  {line}")


def render_gates(state: ExperimentState) -> None:
    confirmation = state.scenario.confirmation
    print(f"{BOLD}Final Go gates for preset {state.scenario_key}{RESET}")
    print(
        "  t11 vs t2: "
        f"score={confirmation.direct_vs_t2:.2f}, "
        f"CI-low={confirmation.direct_ci_lower:.2f}, "
        f"seats={confirmation.direct_seats}"
    )
    print(
        "  OneStep delta: "
        f"overall={confirmation.one_step_delta:+.2f}, "
        f"seats={confirmation.one_step_seat_deltas}"
    )
    scores = [metric.vs_one_step for metric in state.scenario.trend]
    print(f"  Trend S2/S4/S8/S11: {scores}")
    print()
    for name, passed in final_gate_results(state.scenario):
        print(f"  [{'PASS' if passed else 'FAIL'}] {name}")
    print(f"\n{BOLD}Always Invalid{RESET}")
    print("  illegal action; NaN/Inf; hidden-information/closure failure")
    print("  policy/search/hash drift; worker loss; OOM; deadline >12:00")
    print("  confirmation roots read early, retried, or checkpoint changed")


def render(state: ExperimentState, view: str, interactive: bool) -> None:
    if interactive:
        print("\033[2J\033[H", end="")
    print(f"{BOLD}RAPID DA-IS-EXIT — 12 HOUR LOGIC PROTOTYPE{RESET}")
    print(f"{DIM}Throwaway scheduler only; it does not train, evaluate, or read Test roots.{RESET}\n")
    if view == "state":
        render_state(state)
    elif view == "timeline":
        render_timeline(state)
    elif view == "config":
        render_config()
    elif view == "gates":
        render_gates(state)
    print(
        f"\n{BOLD}Commands{RESET}: "
        "[step] [run] [preset go|flat|early|invalid|overrun] "
        "[view state|timeline|config|gates] [reset] [quit]"
    )


def execute(
    state: ExperimentState, view: str, line: str
) -> tuple[ExperimentState, str, bool]:
    parts = shlex.split(line)
    if not parts:
        return state, view, True
    command, *arguments = parts
    command = command.lower()
    if command in {"q", "quit", "exit"}:
        return state, view, False
    if command == "step":
        return advance(state), "state", True
    if command == "run":
        return run_to_terminal(state), "state", True
    if command == "preset":
        if len(arguments) != 1:
            raise ValueError("usage: preset go|flat|early|invalid|overrun")
        return reset(arguments[0]), "state", True
    if command == "reset":
        return reset(state.scenario_key), "state", True
    if command == "view":
        if len(arguments) != 1 or arguments[0] not in {
            "state",
            "timeline",
            "config",
            "gates",
        }:
            raise ValueError("usage: view state|timeline|config|gates")
        return state, arguments[0], True
    raise ValueError(f"unknown command: {command}")


def main() -> int:
    state = reset("go")
    view = "state"
    interactive = sys.stdin.isatty() and sys.stdout.isatty()
    render(state, view, interactive)
    while True:
        try:
            if interactive:
                line = input("rapid-12h> ")
            else:
                line = sys.stdin.readline()
                if not line:
                    break
                print(f"> {line.rstrip()}")
            state, view, running = execute(state, view, line)
            if not running:
                break
            render(state, view, interactive)
        except ValueError as error:
            print(f"ERROR: {error}")
            if interactive:
                input("Press Enter to continue...")
                render(state, view, interactive)
        except (EOFError, KeyboardInterrupt):
            break
    print("Prototype ended; repository runtime and datasets were not changed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
