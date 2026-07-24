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


if __name__ == "__main__":
    main()
