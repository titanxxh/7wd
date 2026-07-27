import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.ai.ppo.evaluation import (
    EvaluationError,
    POLICY_FIELDS,
    PROTOCOL_FIELDS,
    ROOT_DOMAINS,
    run_validation,
    summarize_runner_output,
)


SEARCH_PROFILES = ("l0", "l1", "l2", "l3")
BENCHMARK_CATEGORIES = {
    "baseline": 119,
    "complex_payment": 1,
    "w06": 1,
    "w13": 1,
    "w16": 1,
    "senate_influence": 1,
    "immediate_victory": 1,
}
RSS_LIMIT_BYTES = 4 * 1024**3
SEARCH_P95_LIMIT_MS = 500.0
SEARCH_MIN_PAIRED_SCORE = 0.57
SEARCH_MIN_PAIRED_CONFIDENCE_LOWER = 0.50
SEARCH_MIN_SEAT_SCORE = 0.55
SELECTION_INPUT_FIELDS = frozenset(
    ("selection_input_version", "search_closure", "profiles")
)
PROFILE_INPUT_FIELDS = frozenset(
    (
        "profile",
        "policy_contract_sha256",
        "development_qualified",
        "tactical_pass",
        "search_closure_pass",
        "search_closure_sha256",
        "benchmarks",
        "tune_report",
    )
)
SEARCH_CLOSURE_FIELDS = frozenset(
    ("contract", "counterexample", "observation", "profiles", "public_distinctions")
)
OBSERVATION_CLOSURE_FIELDS = frozenset(
    (
        "action_families",
        "contract",
        "corpus_games",
        "counterexample",
        "counterfactual_pairs",
        "cross_wonder_contracts",
        "decision_roots",
        "disclosure_transitions",
        "field_families",
        "node_kinds",
        "private_action_families",
        "rules_visibility",
        "seats",
        "viewers",
        "wonders",
    )
)
SEARCH_CLOSURE_PROFILE_FIELDS = frozenset(
    (
        "action_families",
        "executed_counterfactual_pairs",
        "payments",
        "policy_contract_sha256",
        "policy_id",
        "prepared_input_contract",
        "seats",
        "structurally_closed_pairs",
        "unique_decisions",
        "viewers",
        "wonders",
    )
)
BENCHMARK_FIELDS = frozenset(
    (
        "benchmark_contract",
        "profile",
        "policy_contract_sha256",
        "policy_id",
        "category_counts",
        "decision_count",
        "p50_ms",
        "p95_ms",
        "max_ms",
        "peak_rss_bytes",
        "illegal_action_count",
        "non_finite_count",
        "checksum",
    )
)
REPORT_POLICY_FIELDS = frozenset(
    (
        "policy_id",
        "policy_hash",
        "token",
        "kind",
        "policy_contract_sha256",
        "policy_canonical_bytes",
        "artifact_sha256",
    )
)
RUNNER_REPORT_FIELDS = frozenset(PROTOCOL_FIELDS) | frozenset(
    ("sha256", "manifest_sha256", "peak_rss_kb")
)
TUNE_REPORT_FIELDS = frozenset(
    (
        "report_version",
        "evaluation_set",
        "candidate",
        "opponent",
        "runner",
        "evaluation_roots",
        "summary",
        "games",
    )
)


def _policy_id(value):
    return int(value, 0)


def _selection_require(condition, message):
    if not condition:
        raise EvaluationError(message)


def _selection_integer(value, name, minimum=0):
    _selection_require(
        isinstance(value, int) and not isinstance(value, bool) and value >= minimum,
        f"{name} is invalid",
    )
    return value


def _selection_number(value, name):
    _selection_require(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0,
        f"{name} is invalid",
    )
    return float(value)


def _selection_sha256(value, name):
    _selection_require(
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value),
        f"{name} is invalid",
    )
    return value


def _canonical_sha256(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _positive_counts(value, name, expected_size=None, expected_keys=None):
    _selection_require(isinstance(value, dict) and value, f"{name} is invalid")
    if expected_size is not None:
        _selection_require(len(value) == expected_size, f"{name} coverage mismatch")
    if expected_keys is not None:
        _selection_require(set(value) == set(expected_keys), f"{name} keys mismatch")
    for key, count in value.items():
        _selection_require(isinstance(key, str) and key, f"{name} key is invalid")
        _selection_integer(count, f"{name} count", minimum=1)


def _search_closure_evidence(value):
    _selection_require(
        isinstance(value, dict) and set(value) == SEARCH_CLOSURE_FIELDS,
        "search closure fields mismatch",
    )
    _selection_require(
        value["contract"] == "ismcts-search-closure-v1",
        "search closure contract mismatch",
    )
    _selection_require(
        value["counterexample"] is None,
        "search closure counterexample is not empty",
    )
    _selection_integer(value["public_distinctions"], "public distinctions", minimum=1)
    observation = value["observation"]
    _selection_require(
        isinstance(observation, dict)
        and set(observation) == OBSERVATION_CLOSURE_FIELDS,
        "observation closure fields mismatch",
    )
    _selection_require(
        observation["contract"] == "observation-closed-v1"
        and observation["rules_visibility"] == "rules-visible-v1",
        "observation closure contract mismatch",
    )
    _selection_require(
        observation["counterexample"] is None,
        "observation closure counterexample is not empty",
    )
    _selection_require(
        _selection_integer(observation["corpus_games"], "observation corpus games")
        == 512,
        "search closure requires 512 corpus games",
    )
    for field in ("counterfactual_pairs", "decision_roots"):
        _selection_integer(observation[field], f"observation {field}", minimum=1)
    _positive_counts(observation["action_families"], "observation actions", 41)
    _positive_counts(
        observation["cross_wonder_contracts"], "observation wonder contracts", 10
    )
    _positive_counts(
        observation["disclosure_transitions"], "observation disclosures", 6
    )
    _positive_counts(observation["field_families"], "observation fields")
    _positive_counts(observation["node_kinds"], "observation nodes")
    _positive_counts(
        observation["private_action_families"], "observation private actions", 5
    )
    _positive_counts(observation["seats"], "observation seats", expected_keys=("0", "1"))
    _positive_counts(
        observation["viewers"], "observation viewers", expected_keys=("0", "1")
    )
    _positive_counts(observation["wonders"], "observation wonders", 16)
    profiles = value["profiles"]
    expected_profiles = {profile.upper() for profile in SEARCH_PROFILES}
    _selection_require(
        isinstance(profiles, dict) and set(profiles) == expected_profiles,
        "search closure profile set mismatch",
    )
    evidence = {}
    for profile in SEARCH_PROFILES:
        label = profile.upper()
        item = profiles[label]
        _selection_require(
            isinstance(item, dict) and set(item) == SEARCH_CLOSURE_PROFILE_FIELDS,
            f"{label} closure fields mismatch",
        )
        contract = _selection_sha256(
            item["policy_contract_sha256"], f"{label} closure policy contract"
        )
        policy_id = _selection_integer(item["policy_id"], f"{label} closure policy ID")
        _selection_require(
            policy_id == int(contract[:16], 16),
            f"{label} closure policy ID mismatch",
        )
        _selection_require(
            item["prepared_input_contract"]
            == "information-key+legal-actions+belief-signature-v1",
            f"{label} prepared input contract mismatch",
        )
        _selection_require(
            _selection_integer(
                item["structurally_closed_pairs"],
                f"{label} structurally closed pairs",
                minimum=1,
            )
            == observation["counterfactual_pairs"],
            f"{label} structurally closed pairs mismatch",
        )
        _selection_integer(item["unique_decisions"], f"{label} decisions", minimum=1)
        _positive_counts(item["action_families"], f"{label} actions", 41)
        _positive_counts(
            item["executed_counterfactual_pairs"], f"{label} counterfactuals", 5
        )
        _positive_counts(item["payments"], f"{label} payments", 4)
        _positive_counts(item["seats"], f"{label} seats", expected_keys=("0", "1"))
        _positive_counts(
            item["viewers"], f"{label} viewers", expected_keys=("0", "1")
        )
        _positive_counts(item["wonders"], f"{label} wonders", 16)
        evidence[profile] = {"policy_contract_sha256": contract, "policy_id": policy_id}
    return _canonical_sha256(value), evidence


def _eligibility_reasons(item):
    if not item.get("development_qualified", True):
        return ["development"]
    reasons = []
    if not item["tactical_pass"]:
        reasons.append("tactical_pass")
    if item["median_p95_ms"] > SEARCH_P95_LIMIT_MS:
        reasons.append("median_p95_ms")
    if item["max_p95_ms"] > SEARCH_P95_LIMIT_MS:
        reasons.append("max_p95_ms")
    if item["peak_rss_bytes"] >= RSS_LIMIT_BYTES:
        reasons.append("peak_rss_bytes")
    if (
        "tune_paired_mean_score" in item
        and item["tune_paired_mean_score"] < SEARCH_MIN_PAIRED_SCORE
    ):
        reasons.append("tune_paired_mean_score")
    if (
        "tune_paired_confidence_lower" in item
        and item["tune_paired_confidence_lower"]
        <= SEARCH_MIN_PAIRED_CONFIDENCE_LOWER
    ):
        reasons.append("tune_paired_confidence_lower")
    if (
        "tune_seat_0_mean_score" in item
        and item["tune_seat_0_mean_score"] < SEARCH_MIN_SEAT_SCORE
    ):
        reasons.append("tune_seat_0_mean_score")
    if (
        "tune_seat_1_mean_score" in item
        and item["tune_seat_1_mean_score"] < SEARCH_MIN_SEAT_SCORE
    ):
        reasons.append("tune_seat_1_mean_score")
    return reasons


def select_search_profile(profiles):
    tune_fields = (
        "tune_paired_mean_score",
        "tune_paired_confidence_lower",
        "tune_seat_0_mean_score",
        "tune_seat_1_mean_score",
    )
    eligible = [
        item
        for item in profiles
        if all(field in item for field in tune_fields)
        and not _eligibility_reasons(item)
    ]
    if not eligible:
        raise EvaluationError("no eligible ISMCTS profile")
    return min(
        eligible,
        key=lambda item: (
            -min(
                item["tune_seat_0_mean_score"],
                item["tune_seat_1_mean_score"],
            ),
            -item["tune_paired_mean_score"],
            item["median_p95_ms"],
            item["policy_id"],
        ),
    )


def _benchmark_aggregate(profile, contract, records):
    _selection_require(
        isinstance(records, list) and len(records) == 5,
        f"{profile} requires five benchmark records",
    )
    p50_values = []
    p95_values = []
    maximum_values = []
    rss_values = []
    checksums = set()
    for record in records:
        _selection_require(
            isinstance(record, dict) and set(record) == BENCHMARK_FIELDS,
            f"{profile} benchmark fields mismatch",
        )
        _selection_require(
            record["benchmark_contract"]
            == "ismcts-single-decision-benchmark:v1",
            f"{profile} benchmark contract mismatch",
        )
        _selection_require(record["profile"] == profile, "benchmark profile mismatch")
        _selection_require(
            record["policy_contract_sha256"] == contract,
            f"{profile} policy contract mismatch",
        )
        policy_id = _selection_integer(record["policy_id"], "benchmark policy ID")
        _selection_require(
            policy_id == int(contract[:16], 16),
            f"{profile} benchmark policy ID mismatch",
        )
        categories = record["category_counts"]
        _selection_require(
            isinstance(categories, dict)
            and set(categories) == set(BENCHMARK_CATEGORIES)
            and all(
                _selection_integer(categories[name], f"{name} category count")
                == count
                for name, count in BENCHMARK_CATEGORIES.items()
            ),
            f"{profile} benchmark category counts mismatch",
        )
        _selection_require(
            _selection_integer(record["decision_count"], "decision count") == 125,
            f"{profile} benchmark decision count mismatch",
        )
        p50 = _selection_number(record["p50_ms"], "benchmark p50")
        p95 = _selection_number(record["p95_ms"], "benchmark p95")
        maximum = _selection_number(record["max_ms"], "benchmark maximum")
        _selection_require(p50 <= p95 <= maximum, "benchmark timings are unordered")
        p50_values.append(p50)
        p95_values.append(p95)
        maximum_values.append(maximum)
        rss_values.append(
            _selection_integer(record["peak_rss_bytes"], "benchmark peak RSS", 1)
        )
        _selection_require(
            _selection_integer(
                record["illegal_action_count"], "illegal action count"
            )
            == 0,
            f"{profile} benchmark has illegal actions",
        )
        _selection_require(
            _selection_integer(record["non_finite_count"], "non-finite count")
            == 0,
            f"{profile} benchmark has non-finite output",
        )
        checksum = record["checksum"]
        _selection_require(
            isinstance(checksum, str)
            and len(checksum) == 16
            and all(character in "0123456789abcdef" for character in checksum),
            "benchmark checksum is invalid",
        )
        checksums.add(checksum)
    _selection_require(len(checksums) == 1, f"{profile} benchmark checksum mismatch")
    return {
        "record_count": 5,
        "median_p50_ms": sorted(p50_values)[2],
        "median_p95_ms": sorted(p95_values)[2],
        "max_p95_ms": max(p95_values),
        "max_ms": max(maximum_values),
        "peak_rss_bytes": max(rss_values),
        "checksum": checksums.pop(),
    }


def _runner_policy_payload(report, name):
    policy = report[name]
    _selection_require(
        isinstance(policy, dict) and set(policy) == REPORT_POLICY_FIELDS,
        f"Tune {name} fields mismatch",
    )
    mapping = {"id": "policy_id", "policy_kind": "kind"}
    return {
        f"{name}_{field}": policy[mapping.get(field, field)]
        for field in POLICY_FIELDS
    }


def _tune_summary(profile, contract, report):
    tune_begin, tune_end = ROOT_DOMAINS["tune"]
    _selection_require(
        isinstance(report, dict) and set(report) == TUNE_REPORT_FIELDS,
        f"{profile} Tune report fields mismatch",
    )
    report_version = report.get("report_version")
    _selection_require(
        isinstance(report_version, int)
        and not isinstance(report_version, bool)
        and report_version == 2,
        "Tune report version mismatch",
    )
    _selection_require(report.get("evaluation_set") == "Tune", "Tune report set mismatch")
    roots = report.get("evaluation_roots")
    _selection_require(
        isinstance(roots, list)
        and len(roots) == 2
        and all(isinstance(root, int) and not isinstance(root, bool) for root in roots)
        and roots == [tune_begin, tune_end - 1],
        "Tune root domain mismatch",
    )
    candidate = report.get("candidate")
    opponent = report.get("opponent")
    _selection_require(
        isinstance(candidate, dict)
        and candidate.get("token") == f"ismcts:{profile}"
        and candidate.get("policy_contract_sha256") == contract,
        f"{profile} Tune policy contract mismatch",
    )
    _selection_require(
        isinstance(opponent, dict) and opponent.get("token") == "one_step:v1",
        f"{profile} Tune opponent mismatch",
    )
    runner = report.get("runner")
    _selection_require(
        isinstance(runner, dict) and set(runner) == RUNNER_REPORT_FIELDS,
        f"{profile} Tune runner fields mismatch",
    )
    runner_sha256 = _selection_sha256(runner["sha256"], "Tune runner hash")
    _selection_sha256(runner["manifest_sha256"], "Tune manifest hash")
    peak_rss_kb = _selection_integer(runner["peak_rss_kb"], "Tune peak RSS", 1)
    raw = {field: runner[field] for field in PROTOCOL_FIELDS}
    raw.update(_runner_policy_payload(report, "candidate"))
    raw.update(_runner_policy_payload(report, "opponent"))
    raw.update(
        {
            "candidate_artifact_sha256": candidate["artifact_sha256"],
            "opponent_artifact_sha256": opponent["artifact_sha256"],
            "evaluation_set": "tune",
            "root_start": tune_begin,
            "root_count": tune_end - tune_begin,
            "peak_rss_kb": peak_rss_kb,
            "games": report["games"],
        }
    )
    verified = summarize_runner_output(raw)
    summary = report.get("summary")
    _selection_require(
        isinstance(summary, dict)
        and _canonical_sha256(summary) == _canonical_sha256(verified),
        f"{profile} Tune summary mismatch",
    )
    runner_contract = {
        "runner_sha256": runner_sha256,
        **{field: runner[field] for field in PROTOCOL_FIELDS},
    }
    runner_contract_sha256 = _canonical_sha256(runner_contract)
    return (
        {
            "paired_mean_score": verified["paired_mean_score"],
            "paired_confidence_interval_95": verified[
                "paired_confidence_interval_95"
            ],
            "seat_0_mean_score": verified["by_seat"]["0"]["mean_score"],
            "seat_1_mean_score": verified["by_seat"]["1"]["mean_score"],
            "canonical_result_sha256": verified["canonical_result_sha256"],
            "report_sha256": _canonical_sha256(report),
            "runner_contract_sha256": runner_contract_sha256,
        },
        runner_contract_sha256,
    )


def build_search_profile_selection(value):
    input_version = value.get("selection_input_version") if isinstance(value, dict) else None
    _selection_require(
        isinstance(value, dict)
        and set(value) == SELECTION_INPUT_FIELDS
        and isinstance(input_version, int)
        and not isinstance(input_version, bool)
        and input_version == 4,
        "selection input fields mismatch",
    )
    closure_hash, closure_profiles = _search_closure_evidence(
        value["search_closure"]
    )
    inputs = value["profiles"]
    _selection_require(
        isinstance(inputs, list) and len(inputs) == 4,
        "selection requires exactly four profiles",
    )
    _selection_require(
        all(isinstance(item, dict) and set(item) == PROFILE_INPUT_FIELDS for item in inputs),
        "selection profile fields mismatch",
    )
    _selection_require(
        all(isinstance(item["profile"], str) for item in inputs),
        "selection profile set mismatch",
    )
    by_profile = {item["profile"]: item for item in inputs}
    _selection_require(
        set(by_profile) == set(SEARCH_PROFILES) and len(by_profile) == 4,
        "selection profile set mismatch",
    )
    policy_contracts = set()
    runner_contract_hashes = set()
    output_profiles = []
    selector_profiles = []
    for profile in SEARCH_PROFILES:
        item = by_profile[profile]
        contract = _selection_sha256(
            item["policy_contract_sha256"], f"{profile} policy contract"
        )
        policy_contracts.add(contract)
        _selection_require(
            closure_profiles[profile]["policy_contract_sha256"] == contract,
            f"{profile.upper()} closure policy contract mismatch",
        )
        development_qualified = item["development_qualified"]
        _selection_require(
            isinstance(development_qualified, bool),
            f"{profile} Development qualification is invalid",
        )
        _selection_require(item["tactical_pass"] is True, f"{profile} tactical failure")
        _selection_require(
            item["search_closure_pass"] is True,
            f"{profile} closure failure",
        )
        reported_closure_hash = _selection_sha256(
            item["search_closure_sha256"], f"{profile} closure hash"
        )
        _selection_require(
            reported_closure_hash == closure_hash,
            f"{profile} closure hash does not match evidence",
        )
        if development_qualified:
            benchmark = _benchmark_aggregate(profile, contract, item["benchmarks"])
            selector_profile = {
                "profile": profile,
                "policy_id": closure_profiles[profile]["policy_id"],
                "development_qualified": True,
                "tactical_pass": True,
                "median_p95_ms": benchmark["median_p95_ms"],
                "max_p95_ms": benchmark["max_p95_ms"],
                "peak_rss_bytes": benchmark["peak_rss_bytes"],
            }
        else:
            _selection_require(
                item["benchmarks"] == [],
                f"{profile} Development-ineligible profile has benchmarks",
            )
            _selection_require(
                item["tune_report"] is None,
                f"{profile} Development-ineligible profile has a Tune report",
            )
            benchmark = None
            selector_profile = {
                "profile": profile,
                "policy_id": closure_profiles[profile]["policy_id"],
                "development_qualified": False,
                "tactical_pass": True,
            }
        reasons = _eligibility_reasons(selector_profile)
        tune = None
        if not reasons:
            tune, runner_contract_sha256 = _tune_summary(
                profile, contract, item["tune_report"]
            )
            runner_contract_hashes.add(runner_contract_sha256)
            selector_profile.update(
                {
                    "tune_paired_mean_score": tune["paired_mean_score"],
                    "tune_paired_confidence_lower": tune[
                        "paired_confidence_interval_95"
                    ][0],
                    "tune_seat_0_mean_score": tune["seat_0_mean_score"],
                    "tune_seat_1_mean_score": tune["seat_1_mean_score"],
                }
            )
            reasons = _eligibility_reasons(selector_profile)
        else:
            _selection_require(
                item["tune_report"] is None,
                f"{profile} ineligible profile must not have a Tune report",
            )
        eligible = not reasons
        output_profiles.append(
            {
                "profile": profile,
                "policy_contract_sha256": contract,
                "development_qualified": development_qualified,
                "search_closure_sha256": reported_closure_hash,
                "tactical_pass": True,
                "search_closure_pass": True,
                "eligible": eligible,
                "eligibility_reasons": reasons,
                "benchmark": benchmark,
                "tune": tune,
            }
        )
        selector_profiles.append(selector_profile)
    _selection_require(
        len(policy_contracts) == 4,
        "selection requires unique policy contracts",
    )
    selected = select_search_profile(selector_profiles)
    _selection_require(
        len(runner_contract_hashes) == 1,
        "Tune runner contract mismatch",
    )
    selected_output = output_profiles[SEARCH_PROFILES.index(selected["profile"])]
    return {
        "selection_rule_version": "ismcts-selection:v4",
        "selection_input_sha256": _canonical_sha256(value),
        "search_closure_sha256": closure_hash,
        "tune_runner_contract_sha256": runner_contract_hashes.pop(),
        "profiles": output_profiles,
        "selected_profile": selected["profile"],
        "selected_policy_contract_sha256": selected_output[
            "policy_contract_sha256"
        ],
    }


def _write_json_atomic(value, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=output.parent, delete=False
    ) as temporary:
        json.dump(value, temporary, indent=2, sort_keys=True)
        temporary.write("\n")
        temporary_path = Path(temporary.name)
    os.replace(temporary_path, output)


def select_search_profile_file(input_path, output):
    try:
        value = json.loads(Path(input_path).read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise EvaluationError(f"search profile input is invalid: {error}") from error
    result = build_search_profile_selection(value)
    _write_json_atomic(result, Path(output))
    return result


def evaluate_agent(
    runner,
    candidate,
    opponent,
    output,
    candidate_id=None,
    opponent_id=None,
    root_start=None,
    root_count=256,
    root_batch_size=None,
    progress=None,
    evaluation_set="validation",
    workers=1,
    scratch_dir=None,
):
    root_start = ROOT_DOMAINS[evaluation_set][0] if root_start is None else root_start
    result = run_validation(
        runner,
        candidate,
        candidate_id,
        opponent,
        opponent_id,
        root_start=root_start,
        root_count=root_count,
        root_batch_size=root_batch_size,
        progress=progress,
        evaluation_set=evaluation_set,
        workers=workers,
        scratch_dir=scratch_dir,
    )
    report = {
        "report_version": 2,
        "evaluation_set": evaluation_set.capitalize(),
        "candidate": {
            "policy_id": result["candidate_id"],
            "policy_hash": result["candidate_policy_hash"],
            "token": result["candidate_token"],
            "kind": result["candidate_policy_kind"],
            "policy_contract_sha256": result[
                "candidate_policy_contract_sha256"
            ],
            "policy_canonical_bytes": result[
                "candidate_policy_canonical_bytes"
            ],
            "artifact_sha256": result["candidate_artifact_sha256"],
        },
        "opponent": {
            "policy_id": result["opponent_id"],
            "policy_hash": result["opponent_policy_hash"],
            "token": result["opponent_token"],
            "kind": result["opponent_policy_kind"],
            "policy_contract_sha256": result[
                "opponent_policy_contract_sha256"
            ],
            "policy_canonical_bytes": result[
                "opponent_policy_canonical_bytes"
            ],
            "artifact_sha256": result["opponent_artifact_sha256"],
        },
        "runner": {
            "sha256": result["runner_sha256"],
            "manifest_sha256": result["manifest_sha256"],
            "protocol_version": result["protocol_version"],
            "trace_hash_contract": result["trace_hash_contract"],
            "chance_split_id": result["chance_split_id"],
            "policy_split_id": result["policy_split_id"],
            "state_schema_sha256": result["state_schema_sha256"],
            "observation_schema_sha256": result[
                "observation_schema_sha256"
            ],
            "action_registry_sha256": result["action_registry_sha256"],
            "material_sha256": result["material_sha256"],
            "wonder_contract_sha256": result["wonder_contract_sha256"],
            "chance_scope_registry_sha256": result[
                "chance_scope_registry_sha256"
            ],
            "peak_rss_kb": result["peak_rss_kb"],
        },
        "evaluation_roots": [
            result["root_start"],
            result["root_start"] + result["root_count"] - 1,
        ],
        "summary": result["summary"],
        "games": result["games"],
    }
    if evaluation_set == "validation":
        report["validation_roots"] = report["evaluation_roots"]
    _write_json_atomic(report, Path(output))
    return report


def _print_progress(completed, total, elapsed):
    remaining = total - completed
    eta = elapsed * remaining / completed
    print(
        f"progress roots={completed}/{total} games={completed * 2}/{total * 2} "
        f"elapsed={elapsed:.1f}s eta={eta:.1f}s",
        file=sys.stderr,
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--select-search-profile", type=Path)
    parser.add_argument("--runner", type=Path)
    parser.add_argument("--candidate")
    parser.add_argument("--candidate-id", type=_policy_id)
    parser.add_argument("--opponent")
    parser.add_argument("--opponent-id", type=_policy_id)
    parser.add_argument(
        "--evaluation-set",
        choices=tuple(ROOT_DOMAINS),
    )
    parser.add_argument("--root-start", type=int)
    parser.add_argument("--root-count", type=int)
    parser.add_argument("--root-batch-size", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--scratch-dir", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    if arguments.select_search_profile is not None:
        if any(
            value is not None
            for value in (
                arguments.runner,
                arguments.candidate,
                arguments.candidate_id,
                arguments.opponent,
                arguments.opponent_id,
                arguments.evaluation_set,
                arguments.root_start,
                arguments.root_count,
                arguments.root_batch_size,
                arguments.workers,
                arguments.scratch_dir,
            )
        ):
            parser.error("selection mode does not accept evaluation policies")
        report = select_search_profile_file(
            arguments.select_search_profile, arguments.output
        )
        print(json.dumps(report, sort_keys=True))
        return
    if (
        arguments.runner is None
        or arguments.candidate is None
        or arguments.opponent is None
    ):
        parser.error("evaluation mode requires --runner, --candidate, and --opponent")
    evaluation_set = arguments.evaluation_set or "validation"
    domain_start, domain_stop = ROOT_DOMAINS[evaluation_set]
    root_start = arguments.root_start
    if root_start is None:
        root_start = domain_start
    root_count = arguments.root_count
    if root_count is None:
        root_count = domain_stop - root_start
    report = evaluate_agent(
        arguments.runner,
        arguments.candidate,
        arguments.opponent,
        arguments.output,
        candidate_id=arguments.candidate_id,
        opponent_id=arguments.opponent_id,
        root_start=root_start,
        root_count=root_count,
        root_batch_size=(
            arguments.root_batch_size
            if arguments.root_batch_size is not None
            else 1
        ),
        progress=_print_progress,
        evaluation_set=evaluation_set,
        workers=arguments.workers if arguments.workers is not None else 1,
        scratch_dir=arguments.scratch_dir,
    )
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
