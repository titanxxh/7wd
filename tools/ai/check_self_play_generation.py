#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.ai.check_frozen_policy_bundle import ContractModel, create_bundle  # noqa: E402
from tools.ai.neural_search.selfplay import (  # noqa: E402
    MappedSelfPlayGeneration,
    generate_self_play_generation,
)


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("usage: check_self_play_generation.py RUNNER")
    runner = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory(prefix="duel-generation-") as temporary:
        root = Path(temporary)
        bundle_root = root / "bundle"
        create_bundle(bundle_root, ContractModel())
        manifest = generate_self_play_generation(
            runner=runner,
            bundle_root=bundle_root,
            output=root / "generation-000097",
            collection_generation=97,
            actor_count=2,
            game_count=2,
        )
        repeated = generate_self_play_generation(
            runner=runner,
            bundle_root=bundle_root,
            output=root / "generation-000097-repeat",
            collection_generation=97,
            actor_count=2,
            game_count=2,
        )
        mapped = MappedSelfPlayGeneration(
            root / "generation-000097", verify_hashes=True
        )
        batch = mapped.batch([0, manifest["admission"]["decisions"] - 1])
        if (
            not manifest["admission"]["complete"]
            or manifest["admission"]["games"] != 2
            or manifest["execution"]["maximum_observed_batch_size"] != 2
            or manifest["execution"]["accepted_clients"] != 2
            or manifest["execution"]["owner_stopped"]
            or len(manifest["games"]) != 2
            or manifest["games"][0]["root_seed"]
            != manifest["games"][1]["root_seed"]
            or {game["seat_swap"] for game in manifest["games"]} != {0, 1}
            or batch[0].shape != (2, 18134)
            or batch[1].shape != (2, 4512)
            or batch[2].shape != (2, 4512)
            or batch[3].shape != (2,)
            or [game["sha256"] for game in manifest["games"]]
            != [game["sha256"] for game in repeated["games"]]
        ):
            raise RuntimeError(f"self-play generation contract differs: {manifest!r}")
        print(
            json.dumps(
                {
                    "ok": True,
                    "games": manifest["admission"]["games"],
                    "decisions": manifest["admission"]["decisions"],
                    "maximum_batch_size": manifest["execution"][
                        "maximum_observed_batch_size"
                    ],
                    "game_bytes_deterministic": True,
                    "manifest_sha256": manifest["manifest_sha256"],
                },
                indent=2,
                sort_keys=True,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
