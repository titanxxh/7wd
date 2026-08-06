#!/usr/bin/env python3

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[2]
# Static release contract from the pre-restart runner. Only the generated
# TorchScript model and its derived identity vary across test cases.
TEMPLATE = json.loads(
    (ROOT / "cpp/tests/fixtures/frozen_policy_manifest.json.in").read_text()
)
ACTION_COUNT = TEMPLATE["model"]["action_count"]
INFORMATION_STATE_SIZE = TEMPLATE["model"]["information_state_size"]
MODEL_FILE = TEMPLATE["model"]["file"]
SEARCH_CONTRACT = TEMPLATE["search"]


class ContractModel(torch.nn.Module):
    def forward(self, information_state, legal_mask):
        baseline = information_state[:, :1].expand(
            -1, ACTION_COUNT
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
            -1, ACTION_COUNT - 1
        ) * 0.0
        value = torch.tanh(information_state[:, 0] * 0.0)
        return baseline, value


def save_model(model, path):
    information_state = torch.zeros(
        (1, INFORMATION_STATE_SIZE), dtype=torch.float32
    )
    legal_mask = torch.zeros((1, ACTION_COUNT), dtype=torch.bool)
    legal_mask[0, 0] = True
    traced = torch.jit.trace(model.eval(), (information_state, legal_mask))
    torch.jit.save(traced, path)


def create_bundle(path, model, *, model_architecture="dense-resmlp-v1"):
    path.mkdir()
    model_path = path / MODEL_FILE
    save_model(model, model_path)
    manifest = {
        **TEMPLATE,
        "model": {
            **TEMPLATE["model"],
            "architecture": model_architecture,
            "sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        },
    }
    payload = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    digest = hashlib.sha256(payload).hexdigest()
    manifest.update(bundle_sha256=digest, policy_id=str(int(digest[:16], 16)))
    (path / "manifest.json").write_text(json.dumps(manifest))
    return manifest


def invoke(runner, path):
    return subprocess.run(
        [runner, "--mode", "bundle-contract", "--policy-bundle", str(path)],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )


def invoke_runtime(runner, path):
    return subprocess.run(
        [
            runner,
            "--mode",
            "bundle-runtime-contract",
            "--policy-bundle",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )


def invoke_information_boundary(runner, path):
    return subprocess.run(
        [
            runner,
            "--mode",
            "information-boundary",
            "--policy-bundle",
            str(path),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )


def require_failure(result, text):
    if result.returncode == 0 or text not in result.stdout + result.stderr:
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
            "candidate_kind": TEMPLATE["candidate_kind"],
            "algorithm_id": TEMPLATE["algorithm_id"],
            "policy_id": manifest["policy_id"],
            "policy_hash": manifest["bundle_sha256"],
            "policy_contract_sha256": manifest["bundle_sha256"],
            "policy_token": str(good_path.resolve()),
            "search_contract": SEARCH_CONTRACT["id"],
            "generation": 96,
            "run_seed": 20260803,
            "information_state_size": INFORMATION_STATE_SIZE,
            "action_count": ACTION_COUNT,
        }
        if report != expected:
            raise RuntimeError(f"bundle report differs: {report!r}")
        runtime_report = json.loads(invoke_runtime(runner, good_path).stdout)
        if runtime_report != {
            "ok": True,
            "policy_id": manifest["policy_id"],
            "policy_hash": manifest["bundle_sha256"],
            "runtime_model_transform": "none-v1",
        }:
            raise RuntimeError(f"dense runtime report differs: {runtime_report!r}")

        anchored_path = temporary / "anchored"
        anchored_manifest = create_bundle(
            anchored_path,
            ContractModel(),
            model_architecture="anchored-structured-residual-v1",
        )
        anchored_result = invoke(runner, anchored_path)
        if anchored_result.returncode != 0:
            raise RuntimeError(
                "valid anchored bundle rejected: "
                f"stdout={anchored_result.stdout!r} "
                f"stderr={anchored_result.stderr!r}"
            )
        anchored_report = json.loads(anchored_result.stdout)
        if (
            anchored_report["policy_hash"]
            != anchored_manifest["bundle_sha256"]
            or anchored_report["policy_id"] != anchored_manifest["policy_id"]
        ):
            raise RuntimeError(f"anchored bundle report differs: {anchored_report!r}")
        anchored_runtime = json.loads(
            invoke_runtime(runner, anchored_path).stdout
        )
        if anchored_runtime != {
            "ok": True,
            "policy_id": anchored_manifest["policy_id"],
            "policy_hash": anchored_manifest["bundle_sha256"],
            "runtime_model_transform": "torch-jit-freeze-v1",
        }:
            raise RuntimeError(
                f"anchored runtime report differs: {anchored_runtime!r}"
            )

        search_contract = subprocess.run(
            [
                runner,
                "--mode",
                "bundle-search-contract",
                "--policy-bundle",
                str(good_path),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=120,
        )
        search_report = json.loads(search_contract.stdout)
        trace = search_report["trace"]
        if (
            not search_report["ok"]
            or search_report["action"] not in search_report["legal_actions"]
            or trace["action"] != search_report["action"]
            or trace["simulations"] != SEARCH_CONTRACT["simulations"]
            or trace["search_workers"]
            != SEARCH_CONTRACT["search_workers"]
            or trace["maximum_choice_depth"]
            > SEARCH_CONTRACT["maximum_choice_depth"]
            or trace["selection"] != SEARCH_CONTRACT["selection"]
            or sum(action["visits"] for action in trace["root_actions"])
            != SEARCH_CONTRACT["simulations"]
        ):
            raise RuntimeError(
                f"bundle search contract report differs: {search_report!r}"
            )

        route_parity = subprocess.run(
            [
                runner,
                "--mode",
                "bundle-route-parity",
                "--policy-bundle",
                str(good_path),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=120,
        )
        parity_report = json.loads(route_parity.stdout)
        if (
            not parity_report["ok"]
            or parity_report["parallel_decisions"] != 1
            or parity_report["sequential_decisions"] != 1
            or parity_report["visits"]
            != SEARCH_CONTRACT["simulations"]
            or parity_report["trace"]["action"] != parity_report["action"]
        ):
            raise RuntimeError(
                f"bundle route parity report differs: {parity_report!r}"
            )

        described = subprocess.run(
            [
                runner,
                "--describe-policies",
                "true",
                "--candidate-bundle",
                str(good_path),
                "--opponent",
                "one_step:v1",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        description = json.loads(described.stdout)
        if (
            description["candidate_id"] != int(manifest["policy_id"])
            or description["candidate_policy_hash"]
            != manifest["bundle_sha256"]
            or description["candidate_policy_kind"]
            != TEMPLATE["candidate_kind"]
        ):
            raise RuntimeError(
                f"runner bundle policy metadata differs: {description!r}"
            )

        served = subprocess.run(
            [
                runner,
                "--mode",
                "serve",
                "--policy-bundle",
                str(good_path),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        ready = json.loads(served.stdout)
        if (
            ready.get("type") != "ready"
            or ready.get("policy_id") != manifest["policy_id"]
            or ready.get("policy_hash") != manifest["bundle_sha256"]
        ):
            raise RuntimeError(f"bundle serve readiness differs: {ready!r}")

        first_decisions = invoke_information_boundary(runner, good_path)
        second_decisions = invoke_information_boundary(runner, good_path)
        if first_decisions.returncode != 0 or second_decisions.returncode != 0:
            raise RuntimeError(
                "bundle information-boundary decision failed: "
                f"first={first_decisions.stderr!r} "
                f"second={second_decisions.stderr!r}"
            )
        if first_decisions.stdout != second_decisions.stdout:
            raise RuntimeError("bundle decisions are not byte deterministic")
        decision_report = json.loads(first_decisions.stdout)
        if (
            decision_report["policy_id"] != manifest["policy_id"]
            or decision_report["policy_hash"] != manifest["bundle_sha256"]
            or not decision_report["pairs"]
        ):
            raise RuntimeError(
                f"bundle information-boundary report differs: {decision_report!r}"
            )

        mutually_exclusive = subprocess.run(
            [
                runner,
                "--mode",
                "serve",
                "--policy",
                "one_step:v1",
                "--policy-bundle",
                str(good_path),
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
        require_failure(mutually_exclusive, "exactly one")

        with (good_path / MODEL_FILE).open("ab") as target:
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
