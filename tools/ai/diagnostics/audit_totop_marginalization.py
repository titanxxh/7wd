import hashlib
import hmac
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

root = Path(__file__).resolve().parents[3]
baseline_ref = sys.argv[1] if len(sys.argv) > 1 else "HEAD"
baseline_path = root / "tools/ai/_totop_baseline.py"
baseline_path.write_text(
    subprocess.run(
        ["git", "show", f"{baseline_ref}:tools/ai/bga_canonical.py"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
)

salt = (root / "training-games/bga/.corpus-hmac-salt").read_bytes()
CONTRACT = "bga-demonstration-source-v1"


def digest(table):
    return hmac.new(
        salt, f"{CONTRACT}:game:{int(table)}".encode(), hashlib.sha256
    ).hexdigest()


tables = [
    line.strip()
    for line in (root / "training-games/bga/corpus-source-v1.txt").read_text().splitlines()
    if line.strip()
]
by_digest = {digest(t): t for t in tables}
manifest = json.load(open(root / "artifacts/bga-canonical/corpus/manifest.json"))
targets = []
for entry in manifest["source_audit"]["quarantine"]:
    if entry["stage"] != "canonical":
        continue
    table = by_digest.get(entry["game_id"])
    if table:
        targets.append(table)

try:
    import tools.ai._totop_baseline as old
    import tools.ai.bga_canonical as new

    output_path = root / ".scratch/totop-audit.jsonl"
    output_path.parent.mkdir(exist_ok=True)
    counts = Counter()
    done = {}
    if output_path.exists():
        for line in output_path.read_text().splitlines():
            record = json.loads(line)
            done[record["table"]] = record
    with output_path.open("a") as output:
        for index, table in enumerate(targets, 1):
            if table in done:
                counts[done[table]["verdict"]] += 1
                continue
            record = {"table": table}
            for tag, module in (("old", old), ("new", new)):
                capture = json.load(open(root / f"training-games/bga/{table}.json"))
                try:
                    _, summary = module.convert_capture(capture)
                    record[tag] = {
                        "outcome": "admitted",
                        "trajectory_sha256": summary["trajectory_sha256"],
                        "dataset_rows": summary["dataset_rows"],
                    }
                except module.Quarantine as error:
                    record[tag] = {"outcome": str(error)}
            if record["old"]["outcome"] == "admitted":
                if record["new"] != record["old"]:
                    verdict = "REGRESSION_recovered_game_changed"
                else:
                    verdict = "recovered_unchanged"
            elif record["old"]["outcome"] == "ambiguous_training_trajectory":
                verdict = (
                    "newly_admitted"
                    if record["new"]["outcome"] == "admitted"
                    else f"still_{record['new']['outcome']}"
                )
            else:
                verdict = f"old_{record['old']['outcome']}_new_{record['new']['outcome']}"
            record["verdict"] = verdict
            counts[verdict] += 1
            output.write(json.dumps(record) + "\n")
            output.flush()
            print(
                f"[{index}/{len(targets)}] {table} {verdict}",
                flush=True,
            )
    print("=== summary ===", flush=True)
    for verdict, count in counts.most_common():
        print(f"  {count:3d}  {verdict}", flush=True)
finally:
    baseline_path.unlink()
