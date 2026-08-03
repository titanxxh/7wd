#!/usr/bin/env python3

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ai"))

from neural_search import bundle  # noqa: E402


class ContractModel(torch.nn.Module):
    def forward(self, information_state, legal_mask):
        baseline = information_state[:, :1].expand(
            -1, bundle.ACTION_COUNT
        ) * 0.0
        logits = torch.where(
            legal_mask,
            baseline,
            torch.full_like(baseline, -1.0e9),
        )
        value = torch.tanh(information_state[:, 0] * 0.0)
        return logits, value


class WrongShapeModel(torch.nn.Module):
    def forward(self, information_state, legal_mask):
        baseline = information_state[:, :1].expand(
            -1, bundle.ACTION_COUNT - 1
        ) * 0.0
        value = torch.tanh(information_state[:, 0] * 0.0)
        return baseline, value


def save_model(model, path):
    information_state = torch.zeros(
        (1, bundle.INFORMATION_STATE_SIZE), dtype=torch.float32
    )
    legal_mask = torch.zeros((1, bundle.ACTION_COUNT), dtype=torch.bool)
    legal_mask[0, 0] = True
    traced = torch.jit.trace(model.eval(), (information_state, legal_mask))
    torch.jit.save(traced, path)


def create_bundle(path, model):
    path.mkdir()
    model_path = path / bundle.MODEL_FILE
    save_model(model, model_path)
    manifest = bundle.create_manifest(
        model_path,
        generation=96,
        run_seed=20260803,
        checkpoint_sha256="1" * 64,
        training_mix_sha256="2" * 64,
    )
    bundle.write_manifest(path, manifest)
    return manifest


def invoke(runner, path):
    return subprocess.run(
        [runner, "--mode", "bundle-contract", "--policy-bundle", str(path)],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )


def require_failure(result, text):
    if result.returncode == 0 or text not in result.stderr:
        raise RuntimeError(
            f"expected failure containing {text!r}: "
            f"exit={result.returncode} stdout={result.stdout!r} "
            f"stderr={result.stderr!r}"
        )


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: check_frozen_policy_bundle.py RUNNER")
    runner = str(Path(sys.argv[1]).resolve())
    with tempfile.TemporaryDirectory(prefix="duel-frozen-bundle-") as temporary:
        temporary = Path(temporary)
        good_path = temporary / "good"
        manifest = create_bundle(good_path, ContractModel())
        result = invoke(runner, good_path)
        if result.returncode != 0:
            raise RuntimeError(
                f"valid bundle rejected: stdout={result.stdout!r} "
                f"stderr={result.stderr!r}"
            )
        report = json.loads(result.stdout)
        expected = {
            "ok": True,
            "candidate_kind": bundle.CANDIDATE_KIND,
            "algorithm_id": bundle.ALGORITHM_ID,
            "policy_id": manifest["policy_id"],
            "policy_hash": manifest["bundle_sha256"],
            "policy_contract_sha256": manifest["bundle_sha256"],
            "policy_token": str(good_path.resolve()),
            "search_contract": bundle.SEARCH_CONTRACT["id"],
            "generation": 96,
            "run_seed": 20260803,
            "information_state_size": bundle.INFORMATION_STATE_SIZE,
            "action_count": bundle.ACTION_COUNT,
        }
        if report != expected:
            raise RuntimeError(f"bundle report differs: {report!r}")

        with (good_path / bundle.MODEL_FILE).open("ab") as target:
            target.write(b"tampered")
        require_failure(invoke(runner, good_path), "model SHA256 does not match")

        wrong_path = temporary / "wrong-shape"
        create_bundle(wrong_path, WrongShapeModel())
        require_failure(invoke(runner, wrong_path), "output shape mismatch")

        link_path = temporary / "bundle-link"
        link_path.symlink_to(wrong_path, target_is_directory=True)
        require_failure(invoke(runner, link_path), "non-symlinked")

    print("frozen policy bundle contract checks passed")


if __name__ == "__main__":
    main()
