from __future__ import annotations

import copy
import hashlib
from dataclasses import dataclass
from pathlib import Path

import torch

from tools.ai.neural_search.bundle import load_bundle
from tools.ai.neural_search.model import DenseResMlp, parameter_count
from tools.ai.neural_search.warmstart import semantic_state_sha256
from tools.ai.ppo.model import ACTION_COUNT, INFORMATION_STATE_SIZE, masked_distribution

from .contract import frozen_contract


class RegularizedPgExperimentError(RuntimeError):
    pass


@dataclass(frozen=True)
class LoadedParent:
    model: DenseResMlp
    manifest: dict[str, object]
    policy_path: Path


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def load_parent(repository_root: Path) -> LoadedParent:
    repository_root = Path(repository_root).resolve()
    expected = frozen_contract()["parent"]
    bundle = (repository_root / expected["bundle_relative"]).resolve()
    if not bundle.is_relative_to(repository_root):
        raise RegularizedPgExperimentError("parent bundle escapes repository")
    manifest_path = bundle / "manifest.json"
    policy_path = bundle / "policy.ts"
    if _sha256_file(manifest_path) != expected["manifest_sha256"]:
        raise RegularizedPgExperimentError("parent manifest file differs")
    manifest = load_bundle(bundle, root=repository_root)
    if (
        manifest["bundle_sha256"] != expected["bundle_sha256"]
        or manifest["model"]["sha256"] != expected["model_sha256"]
    ):
        raise RegularizedPgExperimentError("parent bundle identity differs")
    scripted = torch.jit.load(str(policy_path), map_location="cpu")
    state = scripted.state_dict()
    if semantic_state_sha256(state) != expected["model_state_sha256"]:
        raise RegularizedPgExperimentError("parent model state differs")
    model = DenseResMlp()
    model.load_state_dict(state, strict=True)
    if (
        parameter_count(model) != expected["parameter_count"]
        or manifest["model"]["architecture"] != expected["architecture"]
    ):
        raise RegularizedPgExperimentError("parent architecture differs")
    return LoadedParent(model=model, manifest=manifest, policy_path=policy_path)


def _maximum_centered_logit_error(left, right, masks):
    maximum = 0.0
    for left_row, right_row, mask in zip(left, right, masks, strict=True):
        left_legal = left_row[mask].to(torch.float64)
        right_legal = right_row[mask].to(torch.float64)
        error = torch.max(
            torch.abs(
                (left_legal - left_legal.mean()) - (right_legal - right_legal.mean())
            )
        ).item()
        maximum = max(maximum, error)
    return maximum


def _comparison(left_logits, left_values, right_logits, right_values, masks):
    left_distribution = masked_distribution(left_logits, masks).probabilities
    right_distribution = masked_distribution(right_logits, masks).probabilities
    left_argmax = torch.argmax(left_logits.masked_fill(~masks, -torch.inf), dim=1)
    right_argmax = torch.argmax(right_logits.masked_fill(~masks, -torch.inf), dim=1)
    return {
        "maximum_legal_probability_error": float(
            torch.max(
                torch.abs(left_distribution[masks] - right_distribution[masks])
            ).item()
        ),
        "maximum_value_error": float(
            torch.max(torch.abs(left_values - right_values)).item()
        ),
        "argmax_mismatches": int(torch.count_nonzero(left_argmax != right_argmax)),
        "maximum_raw_legal_logit_error": float(
            torch.max(torch.abs(left_logits[masks] - right_logits[masks])).item()
        ),
        "maximum_centered_legal_logit_error": _maximum_centered_logit_error(
            left_logits, right_logits, masks
        ),
    }


def compare_parent_runtime(parent, cases, *, cuda_device="cuda:0", batch_size=128):
    cases = tuple(cases)
    if not cases:
        raise RegularizedPgExperimentError("parent parity requires cases")
    if not isinstance(batch_size, int) or batch_size <= 0:
        raise RegularizedPgExperimentError("parent parity batch size differs")
    validated_cases = []
    for information_state, legal_actions in cases:
        if (
            information_state.shape != (INFORMATION_STATE_SIZE,)
            or information_state.dtype != torch.int16
            or not legal_actions
            or tuple(sorted(set(legal_actions))) != tuple(legal_actions)
            or legal_actions[0] < 0
            or legal_actions[-1] >= ACTION_COUNT
        ):
            raise RegularizedPgExperimentError("parent parity case contract differs")
        validated_cases.append((information_state, legal_actions))
    device = torch.device(cuda_device)
    if device != torch.device("cuda:0") or not torch.cuda.is_available():
        raise RegularizedPgExperimentError("parent parity requires cuda:0")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    torch.backends.cudnn.conv.fp32_precision = "ieee"
    torch.backends.cudnn.rnn.fp32_precision = "ieee"
    scripted = torch.jit.load(str(parent.policy_path), map_location="cpu").eval()
    cpu_model = copy.deepcopy(parent.model).to(torch.float32).eval()
    torch.cuda.set_device(device)
    torch.empty(0, device=device)
    torch.cuda.reset_peak_memory_stats(0)
    cuda_model = (
        copy.deepcopy(parent.model).to(device=device, dtype=torch.float32).eval()
    )
    aggregate = {
        name: {
            "maximum_legal_probability_error": 0.0,
            "maximum_value_error": 0.0,
            "argmax_mismatches": 0,
            "maximum_raw_legal_logit_error": 0.0,
            "maximum_centered_legal_logit_error": 0.0,
        }
        for name in ("scripted_cpu", "cpu_cuda")
    }
    for offset in range(0, len(validated_cases), batch_size):
        chunk = validated_cases[offset : offset + batch_size]
        states = torch.stack([item[0] for item in chunk]).to(torch.float32)
        masks = torch.zeros((len(chunk), ACTION_COUNT), dtype=torch.bool)
        for row, (_, legal_actions) in enumerate(chunk):
            masks[row, list(legal_actions)] = True
        with torch.inference_mode():
            scripted_logits, scripted_values = scripted(states, masks)
            cpu_logits, cpu_values = cpu_model(states, masks)
            cuda_logits, cuda_values = cuda_model(states.to(device), masks.to(device))
            torch.cuda.synchronize(device)
            cuda_logits = cuda_logits.cpu()
            cuda_values = cuda_values.cpu()
        comparisons = {
            "scripted_cpu": _comparison(
                scripted_logits,
                scripted_values,
                cpu_logits,
                cpu_values,
                masks,
            ),
            "cpu_cuda": _comparison(
                cpu_logits,
                cpu_values,
                cuda_logits,
                cuda_values,
                masks,
            ),
        }
        for name, comparison in comparisons.items():
            for field, value in comparison.items():
                if field == "argmax_mismatches":
                    aggregate[name][field] += value
                else:
                    aggregate[name][field] = max(aggregate[name][field], value)
    scripted_cpu = aggregate["scripted_cpu"]
    cpu_cuda = aggregate["cpu_cuda"]
    if (
        scripted_cpu["maximum_legal_probability_error"] > 1.0e-6
        or scripted_cpu["maximum_value_error"] > 1.0e-6
        or scripted_cpu["argmax_mismatches"] != 0
        or cpu_cuda["maximum_legal_probability_error"] > 5.0e-6
        or cpu_cuda["maximum_value_error"] > 1.0e-6
        or cpu_cuda["argmax_mismatches"] != 0
    ):
        raise RegularizedPgExperimentError("parent runtime parity gate failed")
    return {
        "case_count": len(cases),
        "model_file_sha256": _sha256_file(parent.policy_path),
        "model_state_sha256": semantic_state_sha256(parent.model.state_dict()),
        "scripted_cpu": scripted_cpu,
        "cpu_cuda": cpu_cuda,
        "peak_cuda_allocation_bytes": torch.cuda.max_memory_allocated(0),
    }
