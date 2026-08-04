from __future__ import annotations

import hashlib
import json
import statistics
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .bundle import load_bundle
from .rapid import (
    MILESTONE_GENERATIONS,
    RAPID_CONFIRMATION_ROOTS,
    RAPID_CONFIRMATION_START,
    RAPID_MAXIMUM_SECONDS,
    RAPID_RUN_CONTRACT_ID,
    RAPID_STAGE_DEADLINE_MINUTES,
    RAPID_STAGE_START_MINUTES,
    RAPID_TREND_ROOTS,
    RAPID_TREND_START,
    early_no_go,
    final_verdict,
    validate_milestone_bundles,
    validate_strength_report,
    write_json_once,
)
from .runtime import runtime_snapshot
from .split import semantic_sha256


STRENGTH_EVALUATION_WORKERS = 4
CONFIRMATION_EVALUATIONS = {
    "g4_vs_g0": "confirmation-g4-vs-g0",
    "g0_vs_one_step": "confirmation-g0-vs-one-step",
    "g4_vs_one_step": "confirmation-g4-vs-one-step",
}
STAGE_START_MINUTES = RAPID_STAGE_START_MINUTES
STAGE_DEADLINE_MINUTES = RAPID_STAGE_DEADLINE_MINUTES


class OrchestratorError(RuntimeError):
    pass


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, object]:
    if not path.is_file() or path.is_symlink():
        raise OrchestratorError(f"rapid artifact is missing or symlinked: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise OrchestratorError(f"rapid artifact is invalid JSON: {path}") from error


def _load_sealed(path: Path, field: str) -> dict[str, object]:
    value = _load_json(path)
    claimed = value.get(field)
    identity = {key: item for key, item in value.items() if key != field}
    if claimed != semantic_sha256(identity):
        raise OrchestratorError(f"rapid artifact {field} differs: {path}")
    return value


def _utc(value: str) -> datetime:
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if result.tzinfo is None:
        raise OrchestratorError("rapid wall clock has no timezone")
    return result.astimezone(timezone.utc)


def _runtime_event_evidence(root: Path) -> dict[str, object]:
    events = [
        _load_sealed(path, "event_sha256")
        for path in sorted((Path(root) / "events").glob("event-*.json"))
    ]
    if [event["index"] for event in events] != list(range(len(events))):
        raise OrchestratorError("rapid runtime event sequence is not contiguous")
    if not events:
        return {
            "count": 0,
            "event_sha256": [],
            "minimum_mem_available_kb": None,
            "minimum_swap_free_kb": None,
            "maximum_process_peak_rss_kb": None,
            "maximum_cgroup_memory_peak_bytes": None,
        }
    memory = [event["runtime"]["memory"] for event in events]
    cgroups = [event["runtime"]["cgroup"] for event in events]
    return {
        "count": len(events),
        "event_sha256": [event["event_sha256"] for event in events],
        "minimum_mem_available_kb": min(
            row["memavailable_kb"] for row in memory
        ),
        "minimum_swap_free_kb": min(row["swapfree_kb"] for row in memory),
        "maximum_process_peak_rss_kb": max(
            event["runtime"]["process_peak_rss_kb"] for event in events
        ),
        "maximum_cgroup_memory_peak_bytes": max(
            (row.get("memory_peak_bytes", 0) for row in cgroups),
            default=0,
        ),
    }


class RapidOrchestrator:
    def __init__(
        self,
        *,
        root: Path,
        run_manifest_path: Path,
        runner: Path,
        python: Path | None = None,
    ) -> None:
        self.root = Path(root).resolve()
        self.run_manifest_path = Path(run_manifest_path).resolve()
        self.runner = Path(runner).resolve()
        self.python = Path(python or sys.executable).resolve()
        self.repo = Path(__file__).resolve().parents[3]
        self.manifest = _load_sealed(self.run_manifest_path, "manifest_sha256")
        schedule = self.manifest.get("schedule", {})
        wall_clock = self.manifest.get("wall_clock", {})
        if (
            self.manifest.get("contract_id") != RAPID_RUN_CONTRACT_ID
            or wall_clock.get("maximum_seconds") != RAPID_MAXIMUM_SECONDS
            or schedule.get("milestone_generations") != MILESTONE_GENERATIONS
            or schedule.get("total_generations") != 4
            or schedule.get("total_self_play_games") != 1_024
            or schedule.get("total_learner_updates") != 256
            or schedule.get("stage_start_minutes") != STAGE_START_MINUTES
            or schedule.get("stage_deadline_minutes") != STAGE_DEADLINE_MINUTES
            or schedule.get("rapid_trend")
            != {"root_start": RAPID_TREND_START, "root_count": RAPID_TREND_ROOTS}
            or schedule.get("rapid_confirmation")
            != {
                "root_start": RAPID_CONFIRMATION_START,
                "root_count": RAPID_CONFIRMATION_ROOTS,
                "read_once_after_g4_freeze": True,
            }
        ):
            raise OrchestratorError("rapid v2 manifest schedule differs")
        if not self.runner.is_file() or self.runner.is_symlink():
            raise OrchestratorError("rapid evaluation runner is missing or symlinked")
        if _sha256_file(self.runner) != self.manifest["runtime"][
            "preflight_runner_sha256"
        ]:
            raise OrchestratorError("rapid runner differs from preflight")
        self.started = _utc(self.manifest["wall_clock"]["started_at"])
        self.deadline = _utc(self.manifest["wall_clock"]["deadline"])
        if (self.deadline - self.started).total_seconds() != RAPID_MAXIMUM_SECONDS:
            raise OrchestratorError("rapid v2 manifest deadline differs")
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.root.chmod(0o700)
        if self.run_manifest_path.parent != self.root:
            raise OrchestratorError("rapid run manifest must live at the run root")

    def _now(self) -> datetime:
        return datetime.now(timezone.utc)

    def _minute(self, minute: int) -> datetime:
        return self.started + timedelta(minutes=minute)

    def _wait_until(self, stage: str) -> None:
        target = self._minute(STAGE_START_MINUTES[stage])
        while self._now() < target:
            remaining = (target - self._now()).total_seconds()
            print(
                f"rapid stage {stage} opens in {remaining:.0f}s",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(min(30.0, max(0.1, remaining)))

    def _before(self, stage: str) -> None:
        if self._now() > self._minute(STAGE_DEADLINE_MINUTES[stage]):
            raise OrchestratorError(f"rapid stage missed its deadline: {stage}")

    def _run(self, arguments: list[object]) -> None:
        command = [str(self.python), *(str(argument) for argument in arguments)]
        subprocess.run(command, cwd=self.repo, check=True)

    def _event(self, stage: str, value: dict[str, object]) -> None:
        events = self.root / "events"
        events.mkdir(parents=True, exist_ok=True, mode=0o700)
        for path in sorted(events.glob("event-*.json")):
            existing = _load_sealed(path, "event_sha256")
            if existing.get("stage") != stage:
                continue
            if any(existing.get(key) != item for key, item in value.items()):
                raise OrchestratorError(f"rapid event {stage} identity changed")
            return
        index = len(list(events.glob("event-*.json")))
        event = {
            "contract_id": "rapid-da-is-exit-event-v2",
            "index": index,
            "stage": stage,
            "recorded_at": self._now().isoformat(),
            "runtime": runtime_snapshot(),
            **value,
        }
        event["event_sha256"] = semantic_sha256(event)
        write_json_once(events / f"event-{index:06d}.json", event)

    def _freeze_milestone(self, name: str, bundle_path: Path) -> dict[str, object]:
        manifest = load_bundle(bundle_path)
        expected_generation = MILESTONE_GENERATIONS[name]
        if manifest["training"]["generation"] != expected_generation:
            raise OrchestratorError(f"rapid milestone {name} generation differs")
        value: dict[str, object] = {
            "contract_id": "rapid-da-is-exit-milestone-v2",
            "name": name,
            "generation": expected_generation,
            "bundle": str(bundle_path.relative_to(self.root)),
            "bundle_sha256": manifest["bundle_sha256"],
            "checkpoint_sha256": manifest["training"]["checkpoint_sha256"],
            "training_mix_sha256": manifest["training"]["training_mix_sha256"],
            "frozen_at": self._now().isoformat(),
        }
        value["milestone_sha256"] = semantic_sha256(value)
        path = self.root / "milestones" / f"{name}.json"
        if path.exists():
            existing = _load_sealed(path, "milestone_sha256")
            for key in (
                "name",
                "generation",
                "bundle",
                "bundle_sha256",
                "checkpoint_sha256",
                "training_mix_sha256",
            ):
                if existing[key] != value[key]:
                    raise OrchestratorError(f"rapid milestone {name} changed")
            return existing
        write_json_once(path, value)
        self._event(f"freeze-{name}", {"milestone_sha256": value["milestone_sha256"]})
        return value

    def _warm_start(self) -> Path:
        output = self.root / "warm-start"
        bundle = output / "bundle"
        if not bundle.exists():
            command: list[object] = [
                "tools/ai/run_neural_search_warm_start.py",
                "--run-manifest",
                self.run_manifest_path,
                "--output",
                output,
                "--device",
                "cuda",
            ]
            if output.exists():
                checkpoints = sorted(
                    path
                    for path in output.glob("checkpoint-*")
                    if path.is_dir() and ".building-" not in path.name
                )
                if not checkpoints:
                    raise OrchestratorError(
                        "interrupted warm-start has no resumable checkpoint"
                    )
                command.extend(["--resume", checkpoints[-1]])
            self._run(command)
            self._event("warm-start", {"bundle_sha256": load_bundle(bundle)["bundle_sha256"]})
        if load_bundle(bundle)["training"]["generation"] != 0:
            raise OrchestratorError("warm-start bundle is not generation zero")
        return bundle

    def _guide_parity(self, bundle: Path) -> None:
        output = self.root / "runtime" / "g0-guide-parity.json"
        if not output.exists():
            self._run(
                [
                    "tools/ai/check_gpu_inference_route.py",
                    self.runner,
                    "--bundle",
                    bundle,
                    "--output",
                    output,
                ]
            )
        report = _load_sealed(output, "report_sha256")
        if not report.get("ok") or report.get("bundle_sha256") != load_bundle(bundle)[
            "bundle_sha256"
        ]:
            raise OrchestratorError("g0 CPU/GPU guide parity failed")

    def _generation_checkpoint(self, generation: int) -> Path:
        return (
            self.root
            / "generations"
            / f"generation-{generation:06d}"
            / "learner/checkpoints"
            / f"generation-{generation:06d}-update-064"
        )

    def _generation_bundle(self, generation: int) -> Path:
        if generation == 0:
            return self.root / "warm-start/bundle"
        return (
            self.root
            / "generations"
            / f"generation-{generation:06d}"
            / "bundle"
        )

    def _run_generation(self, generation: int) -> float:
        output = self.root / "generations" / f"generation-{generation:06d}"
        bundle = output / "bundle"
        if bundle.exists():
            if load_bundle(bundle)["training"]["generation"] != generation:
                raise OrchestratorError("completed rapid generation identity differs")
            return 0.0
        command: list[object] = [
            "tools/ai/run_neural_search_generation.py",
            "--runner",
            self.runner,
            "--run-manifest",
            self.run_manifest_path,
            "--parent-bundle",
            self._generation_bundle(generation - 1),
            "--output",
            output,
            "--actor-count",
            self.manifest["runtime"]["selected_actor_count"],
            "--device",
            "cuda",
        ]
        checkpoints = sorted((output / "learner/checkpoints").glob("generation-*-update-*"))
        if checkpoints:
            command.extend(["--resume", checkpoints[-1]])
        elif generation == 1:
            warm_checkpoint = self.root / "warm-start/checkpoint-000256"
            warm_manifest = _load_sealed(
                self.root / "warm-start/run-manifest.json", "manifest_sha256"
            )
            command.extend(
                [
                    "--parent-warm-start-checkpoint",
                    warm_checkpoint,
                    "--warm-start-run-manifest-sha256",
                    warm_manifest["manifest_sha256"],
                ]
            )
        else:
            command.extend(
                [
                    "--parent-learner-checkpoint",
                    self._generation_checkpoint(generation - 1),
                ]
            )
        for previous in range(max(1, generation - 3), generation):
            command.extend(
                [
                    "--previous-self-play",
                    self.root
                    / "generations"
                    / f"generation-{previous:06d}"
                    / "self-play",
                ]
            )
        started = time.monotonic()
        self._run(command)
        elapsed = time.monotonic() - started
        manifest = load_bundle(bundle)
        if manifest["training"]["generation"] != generation:
            raise OrchestratorError("rapid generation bundle was not published")
        self_play_report = _load_sealed(
            output / "self-play/manifest.json", "manifest_sha256"
        )
        learner_report = _load_sealed(
            output / "learner/manifest.json", "manifest_sha256"
        )
        self._event(
            f"generation-{generation}",
            {
                "elapsed_seconds": elapsed,
                "bundle_sha256": manifest["bundle_sha256"],
                "self_play": {
                    key: self_play_report["execution"][key]
                    for key in (
                        "elapsed_seconds",
                        "games_per_second",
                        "decisions_per_second",
                        "queue_wait_p50_ms",
                        "queue_wait_p95_ms",
                        "maximum_actor_peak_rss_kb",
                    )
                },
                "learner": learner_report["learner_runtime"],
            },
        )
        return elapsed

    def _evaluation(
        self,
        *,
        name: str,
        candidate: Path,
        opponent: Path | str,
        evaluation_set: str,
    ) -> dict[str, object]:
        root = self.root / "evaluations" / name
        output = root / "report.json"
        if not output.exists():
            self._run(
                [
                    "tools/ai/run_neural_search_evaluation.py",
                    "--runner",
                    self.runner,
                    "--candidate",
                    candidate,
                    "--opponent",
                    opponent,
                    "--evaluation-set",
                    evaluation_set,
                    "--scratch",
                    root / "scratch",
                    "--output",
                    output,
                    "--workers",
                    STRENGTH_EVALUATION_WORKERS,
                ]
            )
        report = _load_sealed(output, "report_sha256")
        if evaluation_set == "rapid-trend":
            validate_strength_report(
                report,
                evaluation_set=evaluation_set,
                root_start=RAPID_TREND_START,
                root_count=RAPID_TREND_ROOTS,
            )
        else:
            validate_strength_report(
                report,
                evaluation_set=evaluation_set,
                root_start=RAPID_CONFIRMATION_START,
                root_count=RAPID_CONFIRMATION_ROOTS,
            )
        self._validate_evaluation_identity(report, candidate, opponent)
        timings = report["summary"]["timings_ns"]
        self._event(
            f"evaluation-{name}",
            {
                "report_sha256": report["report_sha256"],
                "peak_rss_kb": report["peak_rss_kb"],
                "candidate_decision_p95_ns": timings["candidate"]["decision"][
                    "p95"
                ],
                "opponent_decision_p95_ns": timings["opponent"]["decision"]["p95"],
            },
        )
        return report

    def _validate_evaluation_identity(
        self,
        report: dict[str, object],
        candidate: Path,
        opponent: Path | str,
    ) -> None:
        if report.get("runner_sha256") != _sha256_file(self.runner):
            raise OrchestratorError("rapid evaluation runner identity differs")
        candidate_hash = load_bundle(candidate)["bundle_sha256"]
        if (
            report.get("candidate_policy_hash") != candidate_hash
            or report.get("candidate_policy_contract_sha256") != candidate_hash
            or report.get("candidate_artifact_sha256") != candidate_hash
            or report.get("candidate_policy_kind")
            != "neural_search_deterministic"
        ):
            raise OrchestratorError("rapid evaluation candidate identity differs")
        if isinstance(opponent, Path):
            opponent_hash = load_bundle(opponent)["bundle_sha256"]
            if (
                report.get("opponent_policy_hash") != opponent_hash
                or report.get("opponent_policy_contract_sha256")
                != opponent_hash
                or report.get("opponent_artifact_sha256") != opponent_hash
                or report.get("opponent_policy_kind")
                != "neural_search_deterministic"
            ):
                raise OrchestratorError("rapid evaluation opponent identity differs")
        elif (
            opponent != "one_step:v1"
            or report.get("opponent_token") != "one_step:v1"
            or report.get("opponent_artifact_sha256") is not None
            or report.get("opponent_policy_kind") != "builtin_deterministic"
        ):
            raise OrchestratorError("rapid evaluation OneStep identity differs")

    def _arm_confirmation(self, g4_bundle: Path, g0_bundle: Path) -> bool:
        marker_path = self.root / "confirmation" / "armed.json"
        evaluation_roots = {
            name: self.root / "evaluations" / directory
            for name, directory in CONFIRMATION_EVALUATIONS.items()
        }
        expected: dict[str, object] = {
            "contract_id": "rapid-confirmation-read-once-v2",
            "run_manifest_sha256": self.manifest["manifest_sha256"],
            "runner_sha256": _sha256_file(self.runner),
            "evaluation_set": "rapid-confirmation",
            "root_start": RAPID_CONFIRMATION_START,
            "root_count": RAPID_CONFIRMATION_ROOTS,
            "workers": STRENGTH_EVALUATION_WORKERS,
            "g0_bundle_sha256": load_bundle(g0_bundle)["bundle_sha256"],
            "g4_bundle_sha256": load_bundle(g4_bundle)["bundle_sha256"],
            "one_step_policy": "one_step:v1",
            "outputs": {
                name: str((root / "report.json").relative_to(self.root))
                for name, root in evaluation_roots.items()
            },
        }
        if marker_path.exists():
            marker = _load_sealed(marker_path, "arm_sha256")
            for key, value in expected.items():
                if marker.get(key) != value:
                    raise OrchestratorError(
                        "rapid confirmation read-once identity changed"
                    )
            complete = [
                (root / "report.json").is_file()
                and not (root / "report.json").is_symlink()
                for root in evaluation_roots.values()
            ]
            if not all(complete):
                raise OrchestratorError(
                    "rapid confirmation was armed but did not complete; "
                    "read-once roots cannot be resumed"
                )
            return False
        if any(root.exists() for root in evaluation_roots.values()):
            raise OrchestratorError(
                "rapid confirmation artifacts exist without the read-once marker"
            )
        marker = {
            **expected,
            "armed_at": self._now().isoformat(),
        }
        marker["arm_sha256"] = semantic_sha256(marker)
        write_json_once(marker_path, marker)
        self._event(
            "confirmation-armed",
            {"arm_sha256": marker["arm_sha256"]},
        )
        return True

    def _terminal(self, verdict: str, reason: str, evidence: dict[str, object]) -> dict[str, object]:
        finished = self._now()
        if finished > self.deadline:
            raise OrchestratorError("rapid terminal report exceeded the 5h15 deadline")
        report: dict[str, object] = {
            "contract_id": "rapid-da-is-exit-report-v2",
            "schema_version": 1,
            "run_manifest_sha256": self.manifest["manifest_sha256"],
            "verdict": verdict,
            "reason": reason,
            "finished_at": finished.isoformat(),
            "elapsed_seconds": (finished - self.started).total_seconds(),
            "evidence": {
                **evidence,
                "runtime_events": self._runtime_event_evidence(),
            },
        }
        report["report_sha256"] = semantic_sha256(report)
        path = self.root / "rapid-report.json"
        if path.exists():
            existing = _load_sealed(path, "report_sha256")
            if existing != report:
                raise OrchestratorError("rapid terminal report already differs")
            return existing
        write_json_once(path, report)
        return report

    def _runtime_event_evidence(self) -> dict[str, object]:
        return _runtime_event_evidence(self.root)

    def run(self) -> dict[str, object]:
        if (self.root / "rapid-report.json").exists():
            return _load_sealed(self.root / "rapid-report.json", "report_sha256")
        self._wait_until("warm-start")
        warm_bundle = self._warm_start()
        self._before("warm-start")
        self._wait_until("g0-freeze")
        self._guide_parity(warm_bundle)
        self._freeze_milestone("g0", warm_bundle)
        self._before("g0-freeze")
        self._wait_until("g0-trend")
        trend: dict[str, dict[str, object]] = {
            "g0": self._evaluation(
                name="trend-g0-vs-one-step",
                candidate=warm_bundle,
                opponent="one_step:v1",
                evaluation_set="rapid-trend",
            )
        }
        direct_trend: dict[str, dict[str, object]] = {}
        self._before("g0-trend")

        generation_durations = []
        for generation in range(1, 5):
            if generation in (1, 3):
                self._wait_until(f"generation-{generation}")
            window_end = 2 if generation <= 2 else 4
            if not self._generation_bundle(generation).exists():
                positive = [value for value in generation_durations if value > 0]
                estimate = (
                    statistics.median(positive)
                    if positive
                    else 256
                    / self.manifest["runtime"][
                        "selected_actor_games_per_second"
                    ]
                    + 2 * 60
                )
                if self._now() + timedelta(seconds=estimate) > self._minute(
                    STAGE_DEADLINE_MINUTES[f"generation-{window_end}"]
                ):
                    raise OrchestratorError(
                        f"checkpoint guard refused generation {generation}"
                    )
            generation_durations.append(self._run_generation(generation))
            if generation in (2, 4):
                stage = f"generation-{generation}"
                self._before(stage)
                name = {2: "g2", 4: "g4"}[generation]
                self._wait_until(f"{name}-freeze")
                bundle = self._generation_bundle(generation)
                self._freeze_milestone(name, bundle)
                self._wait_until(f"{name}-trend")
                trend[name] = self._evaluation(
                    name=f"trend-{name}-vs-one-step",
                    candidate=bundle,
                    opponent="one_step:v1",
                    evaluation_set="rapid-trend",
                )
                direct = self._evaluation(
                    name=f"trend-{name}-vs-g0",
                    candidate=bundle,
                    opponent=warm_bundle,
                    evaluation_set="rapid-trend",
                )
                direct_trend[name] = direct
                self._before(f"{name}-trend")
                if name == "g2" and early_no_go(
                    g0_vs_one_step=trend["g0"],
                    g2_vs_one_step=trend["g2"],
                    g2_vs_g0=direct,
                ):
                    return self._terminal(
                        "NO-GO",
                        "pre-registered g2 two-seat regression gate fired",
                        {
                            "g0_vs_one_step": trend["g0"]["report_sha256"],
                            "g2_vs_one_step": trend["g2"]["report_sha256"],
                            "g2_vs_g0": direct["report_sha256"],
                        },
                    )

        self._wait_until("confirmation")
        g4_bundle = self._generation_bundle(4)
        self._arm_confirmation(g4_bundle, warm_bundle)
        confirmation_direct = self._evaluation(
            name=CONFIRMATION_EVALUATIONS["g4_vs_g0"],
            candidate=g4_bundle,
            opponent=warm_bundle,
            evaluation_set="rapid-confirmation",
        )
        confirmation_g0 = self._evaluation(
            name=CONFIRMATION_EVALUATIONS["g0_vs_one_step"],
            candidate=warm_bundle,
            opponent="one_step:v1",
            evaluation_set="rapid-confirmation",
        )
        confirmation_g4 = self._evaluation(
            name=CONFIRMATION_EVALUATIONS["g4_vs_one_step"],
            candidate=g4_bundle,
            opponent="one_step:v1",
            evaluation_set="rapid-confirmation",
        )
        self._before("confirmation")
        self._wait_until("report")
        bundle_contract = validate_milestone_bundles(
            {
                name: self.root / descriptor["bundle"]
                for name in MILESTONE_GENERATIONS
                for descriptor in [
                    _load_sealed(
                        self.root / "milestones" / f"{name}.json",
                        "milestone_sha256",
                    )
                ]
            }
        )
        verdict = final_verdict(
            trend_vs_one_step=trend,
            confirmation_g4_vs_g0=confirmation_direct,
            confirmation_g0_vs_one_step=confirmation_g0,
            confirmation_g4_vs_one_step=confirmation_g4,
        )
        evidence = {
            "milestone_bundle_contract_sha256": bundle_contract[
                "comparison_contract_sha256"
            ],
            "trend_reports": {
                name: report["report_sha256"] for name, report in trend.items()
            },
            "direct_trend_reports": {
                name: report["report_sha256"]
                for name, report in direct_trend.items()
            },
            "confirmation_reports": {
                "g4_vs_g0": confirmation_direct["report_sha256"],
                "g0_vs_one_step": confirmation_g0["report_sha256"],
                "g4_vs_one_step": confirmation_g4["report_sha256"],
            },
            "gates": {
                "direct": verdict.direct_gate,
                "one_step_delta": verdict.one_step_gate,
                "trend": verdict.trend_gate,
            },
        }
        self._before("report")
        result = self._terminal(verdict.verdict, verdict.reason, evidence)
        return result


def invalid_report(root: Path, run_manifest_path: Path, reason: str) -> dict[str, object]:
    manifest = _load_sealed(run_manifest_path, "manifest_sha256")
    now = datetime.now(timezone.utc)
    started = _utc(manifest["wall_clock"]["started_at"])
    try:
        runtime_events = _runtime_event_evidence(root)
    except (KeyError, OSError, OrchestratorError, TypeError, ValueError):
        runtime_events = {
            "count": None,
            "status": "event evidence is unavailable or invalid",
        }
    report: dict[str, object] = {
        "contract_id": "rapid-da-is-exit-report-v2",
        "schema_version": 1,
        "run_manifest_sha256": manifest["manifest_sha256"],
        "verdict": "INVALID",
        "reason": reason,
        "finished_at": now.isoformat(),
        "elapsed_seconds": (now - started).total_seconds(),
        "evidence": {"runtime_events": runtime_events},
    }
    report["report_sha256"] = semantic_sha256(report)
    path = Path(root) / "rapid-report.json"
    if path.exists():
        return _load_sealed(path, "report_sha256")
    write_json_once(path, report)
    return report
