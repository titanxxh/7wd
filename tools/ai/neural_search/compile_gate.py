from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .demonstrations import MappedDemonstrationCorpus
from .learner import LearnerConfig
from .sampling import learner_batch_composition
from .split import RUN_SEED, semantic_sha256
from .warmstart import initialize_model
from .runtime import configure_fp32_tf32


COMPILE_GATE_CONTRACT_ID = "neural-search-compile-gate-v1"
COMPILE_MODE = "reduce-overhead"
COMPILE_DYNAMIC = False
COLD_LIMIT_SECONDS = 300.0
STEADY_SPEEDUP_THRESHOLD = 1.10
WARMUP_STEPS = 10
MEASURE_STEPS = 1000


class CompileGateError(RuntimeError):
    pass


def selected_precision(path: Path) -> str:
    path = Path(path)
    if not path.is_file() or path.is_symlink():
        raise CompileGateError("precision gate report is missing or symlinked")
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise CompileGateError("precision gate report is invalid JSON") from error
    claimed = report.get("report_sha256")
    identity = {key: value for key, value in report.items() if key != "report_sha256"}
    if claimed != semantic_sha256(identity):
        raise CompileGateError("precision gate report SHA256 differs")
    precision = report.get("selected_precision")
    if precision not in ("bfloat16", "float32_tf32") or (
        precision == "bfloat16"
    ) != bool(report.get("bf16_qualified")):
        raise CompileGateError("precision gate selection is inconsistent")
    return precision


class LearnerGraph(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = initialize_model()

    def forward(
        self,
        information: Tensor,
        legal_mask: Tensor,
        expert_action: Tensor,
        visit_distribution: Tensor,
        terminal_return: Tensor,
    ) -> tuple[Tensor, Tensor]:
        logits, value = self.model(information, legal_mask)
        demonstration_count = expert_action.shape[0]
        demonstration_policy = F.cross_entropy(
            logits[:demonstration_count], expert_action
        )
        search_logits = logits[demonstration_count:]
        search_policy = -(
            visit_distribution * F.log_softmax(search_logits, dim=1)
        ).sum(dim=1).mean()
        value_loss = F.mse_loss(value[demonstration_count:], terminal_return)
        total = 0.25 * demonstration_policy + 0.75 * search_policy + value_loss
        return total, logits


def _inputs(corpus_root: Path):
    corpus = MappedDemonstrationCorpus(corpus_root)
    config = LearnerConfig()
    demo_count, search_count = learner_batch_composition(config.batch_size)
    references = corpus.sampler(stream="compile-qualification").sample_batch(
        0, config.batch_size
    )
    batch = corpus.batch(references)
    information = torch.from_numpy(batch.information_state).to("cuda")
    legal_mask = torch.from_numpy(batch.legal_mask).to("cuda")
    all_expert = torch.from_numpy(batch.expert_action).to("cuda")
    visits = torch.zeros(
        (search_count, legal_mask.shape[1]), device="cuda", dtype=torch.float32
    )
    visits.scatter_(1, all_expert[demo_count:, None], 1.0)
    returns = torch.where(
        torch.arange(search_count, device="cuda") % 2 == 0,
        torch.ones(search_count, device="cuda"),
        -torch.ones(search_count, device="cuda"),
    )
    reference_sha256 = semantic_sha256(
        [
            [reference.group_id, reference.game_id, reference.decision_offset]
            for reference in references
        ]
    )
    return corpus, reference_sha256, (
        information,
        legal_mask,
        all_expert[:demo_count],
        visits,
        returns,
    )


def _gradient_vector(module: nn.Module) -> Tensor:
    gradients = []
    for parameter in module.parameters():
        if parameter.grad is None:
            raise CompileGateError("compile numeric gate lost a gradient")
        gradients.append(parameter.grad.detach().float().cpu().reshape(-1))
    return torch.cat(gradients)


def _numeric(module, inputs, *, use_bfloat16: bool) -> dict[str, object]:
    module.zero_grad(set_to_none=True)
    with torch.autocast(
        device_type="cuda", dtype=torch.bfloat16, enabled=use_bfloat16
    ):
        loss, logits = module(*inputs)
    loss.backward()
    if not bool(torch.isfinite(loss).item()) or not bool(torch.isfinite(logits).all().item()):
        raise CompileGateError("compile numeric gate produced non-finite output")
    return {
        "loss": float(loss.detach().cpu()),
        "top1": torch.argmax(logits.detach(), dim=1).cpu(),
        "gradient": _gradient_vector(module),
    }


def _throughput(module, inputs, *, use_bfloat16: bool) -> float:
    config = LearnerConfig()
    optimizer = torch.optim.AdamW(
        module.parameters(),
        lr=config.learning_rate,
        betas=(config.beta1, config.beta2),
        weight_decay=config.weight_decay,
    )

    def step() -> None:
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type="cuda", dtype=torch.bfloat16, enabled=use_bfloat16
        ):
            loss, _ = module(*inputs)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(module.parameters(), config.gradient_clip)
        optimizer.step()

    for _ in range(WARMUP_STEPS):
        step()
    torch.cuda.synchronize()
    started = time.monotonic()
    for _ in range(MEASURE_STEPS):
        step()
    torch.cuda.synchronize()
    return config.batch_size * MEASURE_STEPS / (time.monotonic() - started)


def qualify_compile(
    corpus_root: Path, *, precision: str = "float32_tf32"
) -> dict[str, object]:
    if not torch.cuda.is_available():
        raise CompileGateError("compile gate requires CUDA")
    if precision not in ("bfloat16", "float32_tf32"):
        raise CompileGateError("compile gate precision is invalid")
    use_bfloat16 = precision == "bfloat16"
    torch.use_deterministic_algorithms(True)
    configure_fp32_tf32()
    corpus, reference_sha256, inputs = _inputs(corpus_root)
    eager_numeric_module = LearnerGraph().to("cuda")
    eager_numeric = _numeric(
        eager_numeric_module, inputs, use_bfloat16=use_bfloat16
    )
    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()
    compiled_numeric_module = LearnerGraph().to("cuda")
    compiled = torch.compile(
        compiled_numeric_module, mode=COMPILE_MODE, dynamic=COMPILE_DYNAMIC
    )
    cold_started = time.monotonic()
    compiled_numeric = _numeric(compiled, inputs, use_bfloat16=use_bfloat16)
    torch.cuda.synchronize()
    cold_seconds = time.monotonic() - cold_started
    loss_relative = abs(compiled_numeric["loss"] - eager_numeric["loss"]) / max(
        abs(eager_numeric["loss"]), 1.0e-12
    )
    cosine = float(
        F.cosine_similarity(
            eager_numeric["gradient"], compiled_numeric["gradient"], dim=0
        ).item()
    )
    top1_agreement = float(
        torch.mean(
            (eager_numeric["top1"] == compiled_numeric["top1"]).float()
        ).item()
    )
    eager_rate = _throughput(
        LearnerGraph().to("cuda"), inputs, use_bfloat16=use_bfloat16
    )
    compiled_rate = _throughput(
        torch.compile(
            LearnerGraph().to("cuda"), mode=COMPILE_MODE, dynamic=COMPILE_DYNAMIC
        ),
        inputs,
        use_bfloat16=use_bfloat16,
    )
    counters = {
        category: {name: int(value) for name, value in values.items()}
        for category, values in torch._dynamo.utils.counters.items()
    }
    graph_breaks = sum(counters.get("graph_break", {}).values())
    unique_graphs = counters.get("stats", {}).get("unique_graphs", 0)
    recompiles = max(0, unique_graphs - 2)
    speedup = compiled_rate / eager_rate
    numeric_passed = (
        loss_relative <= 0.01
        and cosine >= 0.99
        and top1_agreement >= 0.99
    )
    qualified = (
        cold_seconds <= COLD_LIMIT_SECONDS
        and graph_breaks == 0
        and recompiles == 0
        and numeric_passed
        and speedup >= STEADY_SPEEDUP_THRESHOLD
    )
    report: dict[str, object] = {
        "contract_id": COMPILE_GATE_CONTRACT_ID,
        "schema_version": 1,
        "run_seed": RUN_SEED,
        "diagnostic_only": True,
        "corpus_manifest_sha256": corpus.manifest["manifest_sha256"],
        "sample_reference_sha256": reference_sha256,
        "batch_size": LearnerConfig().batch_size,
        "precision": precision,
        "candidate": {
            "mode": COMPILE_MODE,
            "dynamic": COMPILE_DYNAMIC,
            "cold_seconds": cold_seconds,
            "graph_breaks": graph_breaks,
            "recompiles": recompiles,
            "dynamo_counters": counters,
        },
        "numeric": {
            "eager_loss": eager_numeric["loss"],
            "compiled_loss": compiled_numeric["loss"],
            "loss_relative_difference": loss_relative,
            "gradient_cosine_similarity": cosine,
            "legal_top1_agreement": top1_agreement,
            "passed": numeric_passed,
        },
        "throughput": {
            "warmup_steps": WARMUP_STEPS,
            "measure_steps": MEASURE_STEPS,
            "eager_samples_per_second": eager_rate,
            "compiled_samples_per_second": compiled_rate,
            "speedup": speedup,
        },
        "thresholds": {
            "cold_seconds": COLD_LIMIT_SECONDS,
            "graph_breaks": 0,
            "recompiles": 0,
            "steady_speedup": STEADY_SPEEDUP_THRESHOLD,
        },
        "compile_qualified": qualified,
        "selected_execution": "compiled" if qualified else "eager",
    }
    report["report_sha256"] = semantic_sha256(report)
    return report


def write_report_once(path: Path, report: dict[str, object]) -> None:
    if path.exists():
        raise CompileGateError("compile gate report already exists")
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as target:
        target.write(json.dumps(report, indent=2, sort_keys=True))
        target.write("\n")
