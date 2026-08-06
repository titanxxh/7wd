from __future__ import annotations

import hashlib
import json
import os
import stat
import tempfile
from pathlib import Path


OUTPUT_RELATIVE = Path("artifacts/ai-training/regularized-pg-v1")


class RegularizedArtifactError(RuntimeError):
    pass


def canonical_bytes(value) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()


def canonical_sha256(value) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def file_sha256(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def seal_payload(value, *, field="report_sha256"):
    if not isinstance(value, dict) or field in value:
        raise RegularizedArtifactError("only an unsealed object can be sealed")
    sealed = dict(value)
    sealed[field] = canonical_sha256(value)
    return sealed


def validate_sealed_payload(value, *, field="report_sha256"):
    if not isinstance(value, dict) or not isinstance(value.get(field), str):
        raise RegularizedArtifactError("sealed payload contract differs")
    unsealed = {name: item for name, item in value.items() if name != field}
    if value[field] != canonical_sha256(unsealed):
        raise RegularizedArtifactError("sealed payload hash mismatch")
    return value


def _require_private_directory(path: Path) -> None:
    try:
        metadata = path.lstat()
    except OSError as error:
        raise RegularizedArtifactError(
            f"private directory is unavailable: {path}"
        ) from error
    if path.is_symlink() or not stat.S_ISDIR(metadata.st_mode):
        raise RegularizedArtifactError(
            f"private directory must not be a symlink: {path}"
        )
    if stat.S_IMODE(metadata.st_mode) != 0o700:
        raise RegularizedArtifactError(f"private directory must use mode 0700: {path}")
    if metadata.st_uid != os.getuid():
        raise RegularizedArtifactError(f"private directory owner differs: {path}")


def prepare_empty_preflight_root(repository_root) -> Path:
    repository_root = Path(repository_root).resolve()
    output = repository_root / OUTPUT_RELATIVE
    current = repository_root
    for component in OUTPUT_RELATIVE.parts:
        current = current / component
        if current.is_symlink():
            raise RegularizedArtifactError(
                "formal output path must not contain a symlink"
            )
    _require_private_directory(output)
    if any(output.iterdir()):
        raise RegularizedArtifactError("formal preflight output root must be empty")
    return output


def _private_parent(root: Path, parent: Path) -> None:
    relative = parent.relative_to(root)
    current = root
    _require_private_directory(current)
    for component in relative.parts:
        current = current / component
        if current.exists() or current.is_symlink():
            _require_private_directory(current)
        else:
            current.mkdir(mode=0o700)
            _require_private_directory(current)


def write_private_bytes_once(root, target, payload: bytes) -> Path:
    root = Path(root).resolve()
    target = Path(target)
    if not target.is_absolute():
        target = root / target
    target = Path(os.path.abspath(target))
    try:
        target.relative_to(root)
    except ValueError as error:
        raise RegularizedArtifactError("private target escapes output root") from error
    _private_parent(root, target.parent)
    if target.exists() or target.is_symlink():
        raise RegularizedArtifactError(f"private target already exists: {target}")
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{target.name}.tmp-", dir=target.parent
    )
    temporary = Path(temporary_name)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "wb") as output:
            output.write(payload)
            output.flush()
            os.fsync(output.fileno())
        try:
            os.link(temporary, target, follow_symlinks=False)
        except FileExistsError as error:
            raise RegularizedArtifactError(
                f"private target already exists: {target}"
            ) from error
        directory_descriptor = os.open(target.parent, os.O_RDONLY)
        try:
            os.fsync(directory_descriptor)
        finally:
            os.close(directory_descriptor)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def write_private_json_once(root, target, value) -> Path:
    payload = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
    return write_private_bytes_once(root, target, payload)
