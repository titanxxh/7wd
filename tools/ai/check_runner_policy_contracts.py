import hashlib
import json
import subprocess
import sys


def check_root_domain(runner, evaluation_set, root_start):
    completed = subprocess.run(
        [
            runner,
            "--candidate",
            "greedy:v1",
            "--opponent",
            "one_step:v1",
            "--evaluation-set",
            evaluation_set,
            "--root-start",
            str(root_start),
            "--root-count",
            "0",
        ],
        capture_output=True,
        text=True,
    )
    expected = f"runner accepts {evaluation_set} roots only"
    if completed.returncode == 0 or completed.stderr.strip() != expected:
        raise RuntimeError(f"{evaluation_set} runner domain is unavailable")


def main():
    runner = sys.argv[1]
    profiles = {}
    for profile in ("l0", "l1", "l2", "l3"):
        completed = subprocess.run(
            [
                runner,
                "--describe-policies",
                "true",
                "--candidate",
                f"ismcts:{profile}",
                "--opponent",
                "one_step:v1",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        payload = json.loads(completed.stdout)
        profiles[profile] = payload
        contract = hashlib.sha256(
            payload["candidate_policy_canonical_bytes"].encode()
        ).hexdigest()
        if payload["candidate_policy_contract_sha256"] != contract:
            raise RuntimeError(f"ISMCTS {profile} policy contract hash mismatch")
        if payload["candidate_id"] != int(contract[:16], 16):
            raise RuntimeError(f"ISMCTS {profile} policy ID mismatch")
    for token in ("ismcts:v19", "ismcts:v21", "ismcts:v22"):
        retired = subprocess.run(
            [
                runner,
                "--describe-policies",
                "true",
                "--candidate",
                token,
                "--opponent",
                "one_step:v1",
            ],
            capture_output=True,
            text=True,
        )
        if retired.returncode == 0 or "unknown policy token" not in retired.stderr:
            raise RuntimeError(f"retired {token} final remains available")
    check_root_domain(runner, "learner-anchored-structured-v1-screen", 54_400)
    check_root_domain(
        runner, "learner-anchored-structured-v1-confirmation", 54_528
    )
    check_root_domain(
        runner, "learner-anchored-structured-v1-replication", 54_656
    )
    check_root_domain(runner, "learner-anchored-frozen-v1-screen", 54_784)
    check_root_domain(
        runner, "learner-anchored-frozen-v1-confirmation", 54_912
    )
    check_root_domain(
        runner, "learner-anchored-frozen-v1-replication", 55_040
    )
    check_root_domain(
        runner, "learner-anchored-runtime-frozen-v1-screen", 55_168
    )
    check_root_domain(
        runner, "learner-anchored-runtime-frozen-v1-confirmation", 55_296
    )
    check_root_domain(
        runner, "learner-anchored-runtime-frozen-v1-replication", 55_424
    )
    check_root_domain(
        runner, "learner-regularized-pg-v1-calibration", 57_344
    )
    check_root_domain(
        runner, "learner-regularized-pg-v1-development", 57_360
    )


if __name__ == "__main__":
    main()
