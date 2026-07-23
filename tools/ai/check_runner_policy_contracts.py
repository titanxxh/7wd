import hashlib
import json
import subprocess
import sys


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
    completed = subprocess.run(
        [
            runner,
            "--describe-policies",
            "true",
            "--candidate",
            "ismcts:v19",
            "--opponent",
            "one_step:v1",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    final = json.loads(completed.stdout)
    selected = profiles["l1"]
    for field in (
        "candidate_id",
        "candidate_policy_hash",
        "candidate_policy_kind",
        "candidate_policy_contract_sha256",
        "candidate_policy_canonical_bytes",
    ):
        if final[field] != selected[field]:
            raise RuntimeError(f"ISMCTS final {field} mismatch")
    if final["candidate_token"] != "ismcts:v19":
        raise RuntimeError("ISMCTS final token mismatch")
    rejected = subprocess.run(
        [
            runner,
            "--candidate",
            "ismcts:v19",
            "--opponent",
            "one_step:v1",
            "--evaluation-set",
            "tune",
            "--root-start",
            "22944",
            "--root-count",
            "1",
        ],
        capture_output=True,
        text=True,
    )
    if (
        rejected.returncode == 0
        or "ISMCTS final policy accepts Validation roots only"
        not in rejected.stderr
    ):
        raise RuntimeError("ISMCTS final policy accepted Tune roots")


if __name__ == "__main__":
    main()
