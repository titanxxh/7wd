from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from .demonstrations import MappedDemonstrationCorpus
from .model import expert_policy_loss
from .split import RUN_SEED, semantic_sha256
from .warmstart import (
    WarmStartConfig,
    build_optimizer,
    initialize_model,
    policy_parameters,
)
from .runtime import configure_fp32_tf32


PRECISION_GATE_CONTRACT_ID = "neural-search-precision-gate-v1"
QUALIFICATION_SAMPLES = 4096
NUMERIC_BATCHES = 2
THROUGHPUT_WARMUP_STEPS = 10
THROUGHPUT_MEASURE_STEPS = 50
BF16_THRESHOLDS = {
    "non_finite": 0,
    "illegal_probability_mass": 0.0,
    "maximum_legal_probability_sum_error": 1.0e-5,
    "policy_loss_relative_difference": 0.01,
    "gradient_cosine_similarity": 0.99,
    "legal_top1_agreement": 0.99,
    "throughput_ratio": 1.20,
}


class ExecutionGateError(RuntimeError):
    pass


def _sample_hash(references) -> str:
    return semantic_sha256(
        [
            [reference.group_id, reference.game_id, reference.decision_offset]
            for reference in references
        ]
    )


def _load_batches(corpus: MappedDemonstrationCorpus):
    config = WarmStartConfig()
    sampler = corpus.sampler(stream="precision-qualification")
    references = sampler.sample_batch(0, QUALIFICATION_SAMPLES)
    batches = []
    for start in range(0, QUALIFICATION_SAMPLES, config.batch_size):
        batch = corpus.batch(references[start : start + config.batch_size])
        batches.append(
            (
                torch.from_numpy(batch.information_state).to("cuda"),
                torch.from_numpy(batch.legal_mask).to("cuda"),
                torch.from_numpy(batch.expert_action).to("cuda"),
            )
        )
    if len(batches) != NUMERIC_BATCHES:
        raise ExecutionGateError("precision qualification batch count differs")
    return references, batches


def _numeric_path(batches, *, use_bfloat16: bool) -> dict[str, object]:
    model = initialize_model().to("cuda").train()
    for parameter in model.parameters():
        parameter.grad = None
    losses = []
    top1 = []
    illegal_mass = 0.0
    legal_sum_error = 0.0
    non_finite = 0
    for information, legal_mask, expert_action in batches:
        with torch.autocast(
            device_type="cuda", dtype=torch.bfloat16, enabled=use_bfloat16
        ):
            logits, _ = model(information, legal_mask)
            loss = expert_policy_loss(logits, legal_mask, expert_action)
        probabilities = torch.softmax(logits.float(), dim=1)
        illegal_mass += float(probabilities.masked_select(~legal_mask).sum().cpu())
        legal_sums = probabilities.masked_fill(~legal_mask, 0).sum(dim=1)
        legal_sum_error = max(
            legal_sum_error,
            float(torch.max(torch.abs(legal_sums - 1.0)).cpu()),
        )
        top1.append(torch.argmax(logits, dim=1).cpu())
        non_finite += int((~torch.isfinite(logits)).sum().item())
        non_finite += int(not bool(torch.isfinite(loss).item()))
        (loss / len(batches)).backward()
        losses.append(float(loss.detach().cpu()))
    gradients = []
    for parameter in policy_parameters(model):
        if parameter.grad is None:
            raise ExecutionGateError("precision gate lost a policy gradient")
        non_finite += int((~torch.isfinite(parameter.grad)).sum().item())
        gradients.append(parameter.grad.detach().float().cpu().reshape(-1))
    non_finite += sum(
        int((~torch.isfinite(parameter)).sum().item())
        for parameter in model.parameters()
    )
    return {
        "policy_loss": sum(losses) / len(losses),
        "illegal_probability_mass": illegal_mass,
        "maximum_legal_probability_sum_error": legal_sum_error,
        "non_finite": non_finite,
        "top1": torch.cat(top1),
        "gradient": torch.cat(gradients),
    }


def _throughput(batch, *, use_bfloat16: bool) -> float:
    config = WarmStartConfig()
    model = initialize_model().to("cuda").train()
    optimizer = build_optimizer(model, config)
    information, legal_mask, expert_action = batch

    def step() -> None:
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type="cuda", dtype=torch.bfloat16, enabled=use_bfloat16
        ):
            logits, _ = model(information, legal_mask)
            loss = expert_policy_loss(logits, legal_mask, expert_action)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy_parameters(model), config.gradient_clip)
        optimizer.step()

    for _ in range(THROUGHPUT_WARMUP_STEPS):
        step()
    torch.cuda.synchronize()
    started = time.monotonic()
    for _ in range(THROUGHPUT_MEASURE_STEPS):
        step()
    torch.cuda.synchronize()
    elapsed = time.monotonic() - started
    return config.batch_size * THROUGHPUT_MEASURE_STEPS / elapsed


def qualify_precision(corpus_root: Path) -> dict[str, object]:
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ExecutionGateError("precision gate requires GB10 CUDA BF16 support")
    torch.use_deterministic_algorithms(True)
    corpus = MappedDemonstrationCorpus(corpus_root)
    references, batches = _load_batches(corpus)
    configure_fp32_tf32()
    fp32 = _numeric_path(batches, use_bfloat16=False)
    bf16 = _numeric_path(batches, use_bfloat16=True)
    dot = torch.dot(fp32["gradient"], bf16["gradient"])
    denominator = torch.linalg.vector_norm(fp32["gradient"]) * torch.linalg.vector_norm(
        bf16["gradient"]
    )
    cosine = float((dot / denominator).item())
    top1_agreement = float(
        torch.mean((fp32["top1"] == bf16["top1"]).float()).item()
    )
    loss_relative = abs(bf16["policy_loss"] - fp32["policy_loss"]) / max(
        abs(fp32["policy_loss"]), 1.0e-12
    )
    fp32_throughput = _throughput(batches[0], use_bfloat16=False)
    bf16_throughput = _throughput(batches[0], use_bfloat16=True)
    throughput_ratio = bf16_throughput / fp32_throughput
    metrics = {
        "non_finite": fp32["non_finite"] + bf16["non_finite"],
        "illegal_probability_mass": max(
            fp32["illegal_probability_mass"], bf16["illegal_probability_mass"]
        ),
        "maximum_legal_probability_sum_error": max(
            fp32["maximum_legal_probability_sum_error"],
            bf16["maximum_legal_probability_sum_error"],
        ),
        "fp32_policy_loss": fp32["policy_loss"],
        "bf16_policy_loss": bf16["policy_loss"],
        "policy_loss_relative_difference": loss_relative,
        "gradient_cosine_similarity": cosine,
        "legal_top1_agreement": top1_agreement,
        "fp32_samples_per_second": fp32_throughput,
        "bf16_samples_per_second": bf16_throughput,
        "throughput_ratio": throughput_ratio,
    }
    passed = (
        metrics["non_finite"] == 0
        and metrics["illegal_probability_mass"] == 0
        and metrics["maximum_legal_probability_sum_error"]
        <= BF16_THRESHOLDS["maximum_legal_probability_sum_error"]
        and loss_relative <= BF16_THRESHOLDS["policy_loss_relative_difference"]
        and cosine >= BF16_THRESHOLDS["gradient_cosine_similarity"]
        and top1_agreement >= BF16_THRESHOLDS["legal_top1_agreement"]
        and throughput_ratio >= BF16_THRESHOLDS["throughput_ratio"]
    )
    report: dict[str, object] = {
        "contract_id": PRECISION_GATE_CONTRACT_ID,
        "schema_version": 1,
        "run_seed": RUN_SEED,
        "diagnostic_only": True,
        "corpus_manifest_sha256": corpus.manifest["manifest_sha256"],
        "sample_count": QUALIFICATION_SAMPLES,
        "sample_reference_sha256": _sample_hash(references),
        "batch_size": WarmStartConfig().batch_size,
        "thresholds": BF16_THRESHOLDS,
        "metrics": metrics,
        "bf16_qualified": passed,
        "selected_precision": "bfloat16" if passed else "float32_tf32",
        "throughput_protocol": {
            "warmup_steps": THROUGHPUT_WARMUP_STEPS,
            "measure_steps": THROUGHPUT_MEASURE_STEPS,
        },
    }
    report["report_sha256"] = semantic_sha256(report)
    return report


def write_report_once(path: Path, report: dict[str, object]) -> None:
    path = Path(path)
    if path.exists():
        raise ExecutionGateError("precision gate report already exists")
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as target:
        target.write(json.dumps(report, indent=2, sort_keys=True))
        target.write("\n")
