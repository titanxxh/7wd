#!/usr/bin/env python3
from __future__ import annotations

import json
import stat
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.ai.check_frozen_policy_bundle import ContractModel, create_bundle  # noqa: E402
from tools.ai.check_gpu_inference_route import OwnerThread  # noqa: E402
from tools.ai.neural_search import bundle  # noqa: E402
from tools.ai.neural_search.gpu_owner import GpuInferenceOwner  # noqa: E402


def validate_game(path: Path, policy_hash: str) -> dict[str, object]:
    if stat.S_IMODE(path.stat().st_mode) != 0o600:
        raise RuntimeError("self-play game permissions are exposed")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) < 3 or rows[0].get("kind") != "header" or rows[-1].get("kind") != "terminal":
        raise RuntimeError("self-play game is not header/decisions/terminal")
    header = rows[0]
    terminal = rows[-1]
    decisions = rows[1:-1]
    if header["policy_hash"] != policy_hash or terminal["player_decisions"] != len(decisions):
        raise RuntimeError("self-play identity or decision count differs")
    if terminal["search_decisions"] != len(decisions) or len(terminal["returns"]) != 2:
        raise RuntimeError("self-play terminal target contract differs")
    branching_seen = 0
    for index, row in enumerate(decisions):
        legal = row["legal_action_ids"]
        roots = row["root_actions"]
        if (
            row["kind"] != "decision"
            or row["decision_index"] != index
            or len(row["information_state"]) != bundle.INFORMATION_STATE_SIZE
            or [root["action"] for root in roots] != legal
            or sum(root["visits"] for root in roots)
            != bundle.SEARCH_CONTRACT["simulations"]
            or row["chosen_action_id"] not in legal
        ):
            raise RuntimeError(f"self-play decision contract differs at {index}")
        expected_temperature = 1.0 if branching_seen < 24 else 0.25
        if row["temperature"] != expected_temperature:
            raise RuntimeError("self-play temperature schedule differs")
        if len(legal) > 1:
            if row["branching_index"] != branching_seen:
                raise RuntimeError("self-play branching index differs")
            branching_seen += 1
    if terminal["branching_choices"] != branching_seen:
        raise RuntimeError("self-play terminal branching count differs")
    return {
        "decisions": len(decisions),
        "branching_choices": branching_seen,
        "terminal_reason": terminal["terminal_reason"],
        "transcript_hash": terminal["transcript_hash"],
    }


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("usage: check_self_play_actor.py RUNNER")
    runner = str(Path(sys.argv[1]).resolve())
    with tempfile.TemporaryDirectory(prefix="duel-self-play-") as temporary:
        root = Path(temporary)
        bundle_path = root / "bundle"
        manifest = create_bundle(bundle_path, ContractModel())
        socket_path = root / "owner.sock"
        game_path = root / "game.jsonl"
        owner = GpuInferenceOwner(
            socket_path=socket_path,
            model_path=bundle_path / bundle.MODEL_FILE,
            expected_clients=1,
            maximum_batch_size=1,
            batch_delay_ms=0,
        )
        thread = OwnerThread(owner)
        thread.start()
        result = subprocess.run(
            [
                runner,
                "--mode",
                "self-play-actor",
                "--policy-bundle",
                str(bundle_path),
                "--inference-socket",
                str(socket_path),
                "--root-seed",
                "700001",
                "--seat-swap",
                "0",
                "--output",
                str(game_path),
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=300,
        )
        stats = thread.join()
        if result.returncode:
            raise RuntimeError(
                f"self-play actor failed: stdout={result.stdout!r} stderr={result.stderr!r}"
            )
        summary = json.loads(result.stdout)
        game = validate_game(game_path, manifest["bundle_sha256"])
        if not summary["ok"] or summary["player_decisions"] != game["decisions"]:
            raise RuntimeError("self-play actor summary differs from its game")
        print(
            json.dumps(
                {
                    "ok": True,
                    **game,
                    "inference_requests": stats["requests"],
                    "inference_batches": stats["batches"],
                    "partial_exists": game_path.with_suffix(".jsonl.partial").exists(),
                },
                indent=2,
                sort_keys=True,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
