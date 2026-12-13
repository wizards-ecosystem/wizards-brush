"""Where a training run keeps its files.

A run's working files (dataset crops, latent and text caches, optimizer state,
probe renders) live under `models/training/<token>/`. The adapters it saves at
each checkpoint live under the LoRA library's hidden `.training/<token>/`
folder, so the ordinary generation path can load one for a probe while the
picker and the resource scan skip it. The chosen adapter is copied into
`trained/` in the library, where it is catalogued like any other LoRA. All three
are inside the project's gitignored `models/` folder; nothing is written
anywhere else.
"""
from __future__ import annotations

import re
import shutil
from pathlib import Path

from ..config import settings

CHECKPOINTS = ".training"
TRAINED = "trained"
_TOKEN = re.compile(r"^[0-9a-f]{16,32}$")


def _token(token: str) -> str:
    if not _TOKEN.fullmatch(token):
        raise ValueError("a run token is 16-32 lowercase hex characters")
    return token


def run_dir(token: str) -> Path:
    return settings.training_path / _token(token)


def dataset_dir(token: str) -> Path:
    return run_dir(token) / "dataset"


def cache_dir(token: str) -> Path:
    return run_dir(token) / "cache"


def probe_dir(token: str) -> Path:
    return run_dir(token) / "probes"


def state_file(token: str) -> Path:
    return run_dir(token) / "state.pt"


def checkpoint_dir(token: str) -> Path:
    return settings.loras_dir / CHECKPOINTS / _token(token)


def checkpoint_name(step: int) -> str:
    return f"step-{step:06d}.safetensors"


def checkpoint_file(token: str, step: int) -> Path:
    return checkpoint_dir(token) / checkpoint_name(step)


def checkpoint_library_path(token: str, step: int) -> str:
    """The LoRA-library relative path the generation path takes."""
    return f"{CHECKPOINTS}/{_token(token)}/{checkpoint_name(step)}"


def trained_dir() -> Path:
    return settings.loras_dir / TRAINED


def remove_run_files(token: str) -> None:
    """Delete a run's working files and checkpoints; the attached adapter stays."""
    for path in (run_dir(token), checkpoint_dir(token)):
        shutil.rmtree(path, ignore_errors=True)
