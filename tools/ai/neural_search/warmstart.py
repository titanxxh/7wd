from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import Tensor

from .demonstrations import MappedDemonstrationCorpus
from .model import DenseResMlp, expert_policy_loss
from .split import RUN_SEED, SplitError, semantic_sha256, splitmix64
from .runtime import configure_fp32_tf32


WARM_START_CONTRACT_ID = "neural-search-policy-warm-start-v1"
CHECKPOINT_CONTRACT_ID = "neural-search-warm-start-checkpoint-v1"
WARM_START_STEPS = 256
WARM_START_BATCH_SIZE = 2048
WARM_START_LEARNING_RATE = 3.0e-4
ADAM_BETAS = (0.9, 0.95)
WEIGHT_DECAY = 1.0e-4
GRADIENT_CLIP = 1.0
MODEL_INIT_DOMAIN = 0xD3A51E5E


class WarmStartError(RuntimeError):
    pass


@dataclass(frozen=True)
class WarmStartConfig:
    steps: int = WARM_START_STEPS
    batch_size: int = WARM_START_BATCH_SIZE
    learning_rate: float = WARM_START_LEARNING_RATE
    beta1: float = ADAM_BETAS[0]
    beta2: float = ADAM_BETAS[1]
    weight_decay: float = WEIGHT_DECAY
    gradient_clip: float = GRADIENT_CLIP
    policy_only: bool = True
    value_target: str = "absent"

    def validate(self) -> None:
        if self != WarmStartConfig():
            raise WarmStartError("warm-start configuration differs from the frozen contract")


@dataclass(frozen=True)
class WarmStartProgress:
    step: int
    sample_counter: int

    def validate(self, config: WarmStartConfig) -> None:
        if self.step < 0 or self.step > config.steps:
            raise WarmStartError("warm-start checkpoint step is out of range")
        if self.sample_counter != self.step * config.batch_size:
            raise WarmStartError("warm-start sampler counter does not match its step")


@dataclass(frozen=True)
class WarmStartMetric:
    loss: float
    gradient_norm: float


def model_initialization_seed(run_seed: int = RUN_SEED) -> int:
    return splitmix64(run_seed ^ MODEL_INIT_DOMAIN) & ((1 << 63) - 1)


def initialize_model(run_seed: int = RUN_SEED) -> DenseResMlp:
    torch.manual_seed(model_initialization_seed(run_seed))
    return DenseResMlp()


def policy_parameters(model: DenseResMlp) -> tuple[Tensor, ...]:
    modules = (
        model.encoder,
        model.blocks,
        model.final_normalization,
        model.policy,
    )
    result = []
    seen = set()
    for module in modules:
        for parameter in module.parameters():
            if id(parameter) not in seen:
                result.append(parameter)
                seen.add(id(parameter))
    if any(id(parameter) in seen for parameter in model.value.parameters()):
        raise WarmStartError("value head leaked into policy-only parameters")
    return tuple(result)


def build_optimizer(
    model: DenseResMlp, config: WarmStartConfig = WarmStartConfig()
) -> torch.optim.AdamW:
    config.validate()
    return torch.optim.AdamW(
        policy_parameters(model),
        lr=config.learning_rate,
        betas=(config.beta1, config.beta2),
        weight_decay=config.weight_decay,
    )


def warm_start_step(
    model: DenseResMlp,
    optimizer: torch.optim.AdamW,
    information_state: Tensor,
    legal_mask: Tensor,
    expert_action: Tensor,
    *,
    config: WarmStartConfig = WarmStartConfig(),
    use_bfloat16: bool = False,
    forward_model=None,
) -> WarmStartMetric:
    config.validate()
    if use_bfloat16 and information_state.device.type != "cuda":
        raise WarmStartError("BF16 warm-start is only valid on the gated CUDA path")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(
        device_type=information_state.device.type,
        dtype=torch.bfloat16,
        enabled=use_bfloat16,
    ):
        logits, _ = (forward_model or model)(information_state, legal_mask)
        loss = expert_policy_loss(logits, legal_mask, expert_action)
    loss.backward()
    if any(parameter.grad is not None for parameter in model.value.parameters()):
        raise WarmStartError("value head received a warm-start gradient")
    gradient_norm = torch.nn.utils.clip_grad_norm_(
        policy_parameters(model), config.gradient_clip
    )
    if not bool(torch.isfinite(loss).item()) or not bool(torch.isfinite(gradient_norm).item()):
        raise WarmStartError("warm-start produced a non-finite loss or gradient")
    optimizer.step()
    if any(bool(torch.count_nonzero(parameter).item()) for parameter in model.value.parameters()):
        raise WarmStartError("zero-initialized value head changed during warm-start")
    return WarmStartMetric(float(loss.detach().cpu()), float(gradient_norm.detach().cpu()))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def semantic_state_sha256(value: object) -> str:
    digest = hashlib.sha256()

    def update(item: object) -> None:
        if isinstance(item, Tensor):
            tensor = item.detach().cpu().contiguous()
            digest.update(b"tensor\0")
            digest.update(str(tensor.dtype).encode())
            digest.update(b"\0")
            digest.update(json.dumps(list(tensor.shape), separators=(",", ":")).encode())
            digest.update(b"\0")
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(item, dict):
            digest.update(b"dict\0")
            for key in sorted(item, key=lambda candidate: (type(candidate).__name__, repr(candidate))):
                update(key)
                update(item[key])
        elif isinstance(item, (list, tuple)):
            digest.update(b"list\0" if isinstance(item, list) else b"tuple\0")
            for child in item:
                update(child)
        elif isinstance(item, (str, int, float, bool)) or item is None:
            digest.update(type(item).__name__.encode())
            digest.update(b"\0")
            digest.update(json.dumps(item, separators=(",", ":"), sort_keys=True).encode())
            digest.update(b"\0")
        else:
            raise WarmStartError(
                f"checkpoint state contains an unsupported value: {type(item).__name__}"
            )

    update(value)
    return digest.hexdigest()


def _write_json_once(path: Path, value: object) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as target:
        target.write(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))
        target.write("\n")
    path.chmod(0o600)


def create_run_manifest(
    *,
    rapid_run_manifest_sha256: str,
    corpus_manifest_sha256: str,
    runtime_image_id: str,
    device: str,
    use_bfloat16: bool,
    execution_mode: str = "eager",
    config: WarmStartConfig = WarmStartConfig(),
) -> dict[str, object]:
    config.validate()
    if any(
        len(digest) != 64
        or any(character not in "0123456789abcdef" for character in digest)
        for digest in (rapid_run_manifest_sha256, corpus_manifest_sha256)
    ):
        raise WarmStartError("run or corpus manifest SHA256 is invalid")
    if not runtime_image_id.startswith("sha256:") or len(runtime_image_id) != 71:
        raise WarmStartError("runtime image ID is invalid")
    if execution_mode not in ("eager", "compiled"):
        raise WarmStartError("warm-start execution mode is invalid")
    manifest: dict[str, object] = {
        "contract_id": WARM_START_CONTRACT_ID,
        "schema_version": 1,
        "run_seed": RUN_SEED,
        "model_initialization_seed": model_initialization_seed(),
        "rapid_run_manifest_sha256": rapid_run_manifest_sha256,
        "corpus_manifest_sha256": corpus_manifest_sha256,
        "runtime_image_id": runtime_image_id,
        "configuration": asdict(config),
        "sampler": {
            "id": "neural-search-counter-sampler-v1",
            "order": "uniform-group-then-game-then-decision",
            "stream": "expert-policy-anchor",
        },
        "execution": {
            "device": device,
            "dtype": "bfloat16" if use_bfloat16 else "float32",
            "mode": execution_mode,
            "torch_version": torch.__version__,
        },
    }
    manifest["manifest_sha256"] = semantic_sha256(manifest)
    return manifest


def save_checkpoint(
    root: Path,
    *,
    model: DenseResMlp,
    optimizer: torch.optim.AdamW,
    progress: WarmStartProgress,
    run_manifest_sha256: str,
    config: WarmStartConfig = WarmStartConfig(),
) -> Path:
    progress.validate(config)
    root = Path(root).resolve()
    checkpoint = root / f"checkpoint-{progress.step:06d}"
    building = root / f"checkpoint-{progress.step:06d}.building-{os.getpid()}"
    if checkpoint.exists() or building.exists():
        raise WarmStartError("warm-start checkpoint already exists")
    building.mkdir(parents=True, mode=0o700)
    building.chmod(0o700)
    model_path = building / "model.pt"
    optimizer_path = building / "optimizer.pt"
    model_state = model.state_dict()
    optimizer_state = optimizer.state_dict()
    torch.save(model_state, model_path)
    torch.save(optimizer_state, optimizer_path)
    model_path.chmod(0o600)
    optimizer_path.chmod(0o600)
    manifest: dict[str, object] = {
        "contract_id": CHECKPOINT_CONTRACT_ID,
        "schema_version": 1,
        "run_manifest_sha256": run_manifest_sha256,
        "progress": asdict(progress),
        "files": {
            "model": {
                "file": "model.pt",
                "bytes": model_path.stat().st_size,
                "sha256": _sha256_file(model_path),
                "state_sha256": semantic_state_sha256(model_state),
            },
            "optimizer": {
                "file": "optimizer.pt",
                "bytes": optimizer_path.stat().st_size,
                "sha256": _sha256_file(optimizer_path),
                "state_sha256": semantic_state_sha256(optimizer_state),
            },
        },
    }
    manifest["checkpoint_sha256"] = semantic_sha256(manifest)
    _write_json_once(building / "manifest.json", manifest)
    os.rename(building, checkpoint)
    return checkpoint


def _load_json(path: Path) -> dict[str, object]:
    if not path.is_file() or path.is_symlink():
        raise WarmStartError(f"checkpoint manifest is missing or symlinked: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise WarmStartError("checkpoint manifest is invalid JSON") from error


def load_checkpoint(
    checkpoint: Path,
    *,
    device: torch.device,
    run_manifest_sha256: str,
    config: WarmStartConfig = WarmStartConfig(),
) -> tuple[DenseResMlp, torch.optim.AdamW, WarmStartProgress]:
    checkpoint = Path(checkpoint).resolve()
    manifest = _load_json(checkpoint / "manifest.json")
    claimed = manifest.pop("checkpoint_sha256", None)
    if claimed != semantic_sha256(manifest):
        raise WarmStartError("checkpoint semantic SHA256 does not match")
    if (
        manifest.get("contract_id") != CHECKPOINT_CONTRACT_ID
        or manifest.get("run_manifest_sha256") != run_manifest_sha256
    ):
        raise WarmStartError("checkpoint belongs to another warm-start run")
    progress = WarmStartProgress(**manifest["progress"])
    progress.validate(config)
    for descriptor in manifest["files"].values():
        path = checkpoint / descriptor["file"]
        if (
            not path.is_file()
            or path.is_symlink()
            or path.stat().st_size != descriptor["bytes"]
            or _sha256_file(path) != descriptor["sha256"]
        ):
            raise WarmStartError("checkpoint payload no longer matches its manifest")
    model_state = torch.load(
        checkpoint / manifest["files"]["model"]["file"], map_location=device
    )
    optimizer_state = torch.load(
        checkpoint / manifest["files"]["optimizer"]["file"], map_location=device
    )
    if (
        semantic_state_sha256(model_state)
        != manifest["files"]["model"]["state_sha256"]
        or semantic_state_sha256(optimizer_state)
        != manifest["files"]["optimizer"]["state_sha256"]
    ):
        raise WarmStartError("checkpoint tensor-state SHA256 does not match")
    model = initialize_model().to(device)
    optimizer = build_optimizer(model, config)
    model.load_state_dict(model_state)
    optimizer.load_state_dict(optimizer_state)
    return model, optimizer, progress


def run_warm_start(
    *,
    rapid_run_manifest_sha256: str,
    corpus_root: Path,
    output: Path,
    runtime_image_id: str,
    device_name: str,
    use_bfloat16: bool = False,
    execution_mode: str = "eager",
    checkpoint_every: int = 64,
    stop_after_step: int = WARM_START_STEPS,
    resume_checkpoint: Path | None = None,
    config: WarmStartConfig = WarmStartConfig(),
) -> dict[str, object]:
    config.validate()
    if checkpoint_every < 1 or stop_after_step < 1 or stop_after_step > config.steps:
        raise WarmStartError("warm-start checkpoint or stop step is invalid")
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise WarmStartError("CUDA warm-start requested but CUDA is unavailable")
    if device.type != "cuda" and device.type != "cpu":
        raise WarmStartError("warm-start device must be cpu or cuda")
    torch.use_deterministic_algorithms(True)
    if device.type == "cuda":
        configure_fp32_tf32()
    corpus = MappedDemonstrationCorpus(corpus_root)
    corpus_sha = corpus.manifest["manifest_sha256"]
    output = Path(output).resolve()
    run_manifest = create_run_manifest(
        rapid_run_manifest_sha256=rapid_run_manifest_sha256,
        corpus_manifest_sha256=corpus_sha,
        runtime_image_id=runtime_image_id,
        device=str(device),
        use_bfloat16=use_bfloat16,
        execution_mode=execution_mode,
        config=config,
    )
    run_manifest_path = output / "run-manifest.json"
    if resume_checkpoint is None:
        if output.exists():
            raise WarmStartError("warm-start output already exists")
        output.mkdir(parents=True, mode=0o700)
        output.chmod(0o700)
        _write_json_once(run_manifest_path, run_manifest)
        model = initialize_model().to(device)
        optimizer = build_optimizer(model, config)
        progress = WarmStartProgress(0, 0)
    else:
        recorded = _load_json(run_manifest_path)
        if recorded != run_manifest:
            raise WarmStartError("warm-start run manifest changed before resume")
        resume_checkpoint = Path(resume_checkpoint).resolve()
        if resume_checkpoint.parent != output:
            raise WarmStartError("warm-start can resume only within the same output root")
        model, optimizer, progress = load_checkpoint(
            resume_checkpoint,
            device=device,
            run_manifest_sha256=run_manifest["manifest_sha256"],
            config=config,
        )
    forward_model = (
        torch.compile(model, mode="reduce-overhead", dynamic=False)
        if execution_mode == "compiled"
        else model
    )
    sampler = corpus.sampler()
    metrics = []
    while progress.step < stop_after_step:
        references = sampler.sample_batch(progress.sample_counter, config.batch_size)
        batch = corpus.batch(references)
        information = torch.from_numpy(batch.information_state).to(device)
        legal_mask = torch.from_numpy(batch.legal_mask).to(device)
        expert_action = torch.from_numpy(batch.expert_action).to(device)
        metric = warm_start_step(
            model,
            optimizer,
            information,
            legal_mask,
            expert_action,
            config=config,
            use_bfloat16=use_bfloat16,
            forward_model=forward_model,
        )
        progress = WarmStartProgress(
            progress.step + 1, progress.sample_counter + config.batch_size
        )
        metrics.append({"step": progress.step, **asdict(metric)})
        if progress.step % checkpoint_every == 0 or progress.step == stop_after_step:
            save_checkpoint(
                output,
                model=model,
                optimizer=optimizer,
                progress=progress,
                run_manifest_sha256=run_manifest["manifest_sha256"],
                config=config,
            )
    return {
        "run_manifest_sha256": run_manifest["manifest_sha256"],
        "step": progress.step,
        "sample_counter": progress.sample_counter,
        "metrics": metrics,
    }
