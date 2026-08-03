#!/usr/bin/env python3
"""Line-oriented TUI for the throwaway training/search interface prototype."""

from __future__ import annotations

import shlex
import sys
from pathlib import Path


if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tools.ai.prototypes.system_interface_logic import (  # noqa: E402
    DEMO_POLICY_ANCHORS,
    DESIGNS,
    Prototype,
)


HELP = """Commands:
  design 1|2|3          select a design and reset the simulation
  start [1-16]          start CPU actor games (default: 4)
  queue                 queue one neural-search wave for every active game
  publish               publish the next model while games may be active
  flush                 run pending guide requests through the current route
  finish                finish complete games and emit training targets
  mode training|release switch runtime after finishing active games
  check                 show the architecture contract gates
  demo                   run the publish-during-game scenario from a clean state
  reset                  reset the selected design
  help                   show this command list
  quit                   exit

Fast comparison: run `demo`, then `design 1`, `demo`, `design 2`, `demo`.
"""


def render(prototype: Prototype, *, clear: bool) -> None:
    if clear:
        print("\033[2J\033[H", end="")
    design = prototype.design
    active = ", ".join(
        f"g{game.game_id}:{game.generation_label}:d{game.decisions}"
        for game in prototype.active_games
    ) or "none"
    pending = ", ".join(
        f"q{request.request_id}=g{request.game_id}/v{request.generation}"
        for request in prototype.pending_requests
    ) or "none"
    checks = prototype.checks()
    passing = sum(check.passed for check in checks)

    print("AI TRAINING / SEARCH INTERFACE — LOGIC PROTOTYPE")
    print("Question: can the seam preserve generations, batching, target sources, and release parity?")
    print()
    print(f"Design : {design.key}. {design.name}")
    print(f"Surface: {design.interface}")
    print(f"Intent : {design.description}")
    print(f"Mode   : {prototype.mode}")
    print(f"Model  : published v{prototype.published_generation}")
    print(f"Games  : {active}")
    print(f"Pending: {pending}")
    print(
        "Batches: "
        f"total={prototype.batch_count}, last={list(prototype.last_batch_sizes) or 'none'}"
    )
    print(
        "Targets: "
        f"demo-policy-only={DEMO_POLICY_ANCHORS}, "
        f"search-policy={prototype.search_policy_targets}, "
        f"terminal-value={prototype.terminal_value_targets}, "
        f"belief={prototype.belief_targets}"
    )
    print(f"Contract: {passing}/{len(checks)} gates currently pass")
    print()
    print("Recent events:")
    for event in prototype.events[-5:]:
        print(f"  - {event}")
    print()
    print("Type `help`, or try: start 4 -> queue -> flush -> publish -> queue -> flush -> finish -> check")


def render_designs() -> None:
    print("Design choices:")
    for key in ("1", "2", "3"):
        design = DESIGNS[key]
        print(f"\n{key}. {design.name}")
        print(f"   {design.description}")
        print(f"   Interface: {design.interface}")
        print("   Strengths: " + "; ".join(design.strengths))
        print("   Risks: " + "; ".join(design.risks))


def render_checks(prototype: Prototype) -> None:
    print(f"Contract gates for design {prototype.design_key}:")
    for check in prototype.checks():
        marker = "PASS" if check.passed else "FAIL"
        print(f"  [{marker}] {check.name}: {check.detail}")
    print()
    print("Design 2 can satisfy the gates, but its public graph keeps a much larger invalid-combination surface.")
    print("Design 3 makes those combinations construction-time implementation details behind Open/Decide.")


def run_demo(prototype: Prototype) -> str:
    prototype.reset()
    prototype.start_games(4)
    prototype.queue_search_wave()
    prototype.flush_inference()
    prototype.publish_model()
    prototype.queue_search_wave()
    prototype.flush_inference()
    return prototype.finish_games()


def execute(prototype: Prototype, line: str) -> tuple[bool, str | None]:
    parts = shlex.split(line)
    if not parts:
        return True, None
    command, *arguments = parts
    command = command.lower()

    if command in {"quit", "exit", "q"}:
        return False, "Prototype ended without changing repository runtime code."
    if command == "help":
        return True, HELP
    if command == "designs":
        render_designs()
        return True, None
    if command == "design":
        if len(arguments) != 1:
            raise ValueError("usage: design 1|2|3")
        return True, prototype.choose_design(arguments[0])
    if command == "mode":
        if len(arguments) != 1:
            raise ValueError("usage: mode training|release")
        return True, prototype.set_mode(arguments[0].lower())
    if command == "start":
        if len(arguments) > 1:
            raise ValueError("usage: start [1-16]")
        count = int(arguments[0]) if arguments else 4
        return True, prototype.start_games(count)
    if command == "queue":
        return True, prototype.queue_search_wave()
    if command == "publish":
        return True, prototype.publish_model()
    if command == "flush":
        return True, prototype.flush_inference()
    if command == "finish":
        return True, prototype.finish_games()
    if command == "reset":
        return True, prototype.reset()
    if command == "check":
        render_checks(prototype)
        return True, None
    if command == "demo":
        return True, run_demo(prototype)
    raise ValueError(f"unknown command: {command}; type `help`")


def main() -> int:
    prototype = Prototype()
    interactive = sys.stdin.isatty() and sys.stdout.isatty()
    render(prototype, clear=False)
    render_designs()
    print()

    while True:
        try:
            if interactive:
                line = input("interface> ")
            else:
                line = sys.stdin.readline()
                if not line:
                    break
                print(f"> {line.rstrip()}")
            keep_running, message = execute(prototype, line)
            if message:
                print(message)
            if not keep_running:
                break
            render(prototype, clear=False)
        except (ValueError, EOFError) as error:
            if isinstance(error, EOFError):
                break
            print(f"ERROR: {error}")
            if interactive:
                input("Press Enter to continue...")
                render(prototype, clear=False)
        except KeyboardInterrupt:
            print("\nPrototype ended.")
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
