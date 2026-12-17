"""Locate existing archived training data without altering it."""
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


def checkpoint_dir(token: str) -> Path:
    return settings.loras_dir / CHECKPOINTS / _token(token)


def checkpoint_name(step: int) -> str:
    return f"step-{step:06d}.safetensors"


def checkpoint_file(token: str, step: int) -> Path:
    return checkpoint_dir(token) / checkpoint_name(step)


def trained_dir() -> Path:
    return settings.loras_dir / TRAINED


def remove_run_files(token: str) -> None:
    """Delete a run's working files and checkpoints; the attached adapter stays."""
    for path in (run_dir(token), checkpoint_dir(token)):
        shutil.rmtree(path, ignore_errors=True)
