from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def object_sha256(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def library_versions(names: tuple[str, ...] = ()) -> dict[str, str]:
    selected = names or (
        "accelerate",
        "bitsandbytes",
        "datasets",
        "peft",
        "torch",
        "transformers",
    )
    versions: dict[str, str] = {}
    for name in selected:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not-installed"
    return versions


def runtime_metadata(
    *,
    seed: int,
    model_revision: str | None,
    config: object,
    data_files: dict[str, str | Path],
) -> dict:
    hardware: dict[str, object] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
    }
    try:
        import torch

        hardware.update(
            {
                "cuda_available": torch.cuda.is_available(),
                "cuda_version": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            }
        )
    except ImportError:
        hardware["cuda_available"] = False
    return {
        "seed": seed,
        "model_revision": model_revision,
        "library_versions": library_versions(),
        "hardware": hardware,
        "config_sha256": object_sha256(config),
        "data_sha256": {name: file_sha256(path) for name, path in sorted(data_files.items())},
    }
