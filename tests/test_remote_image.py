"""The Remote GPU image: this app as a session host, built from a hash-locked
closure of the app's own dependencies, identified by the same build id the
checkout computes, and carrying no secret. Nothing here builds the image."""
from __future__ import annotations

import hashlib
import importlib.util
import re
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = ROOT / "docker" / "remote-gpu" / "Dockerfile"
LOCK = ROOT / "scripts" / "remote-gpu-requirements.lock"


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _locked() -> dict[str, str]:
    return {m.group(1).lower(): m.group(2)
            for m in re.finditer(r"^([A-Za-z0-9_.-]+)==(\S+?) \\$", LOCK.read_text(), re.MULTILINE)}


def test_the_lock_is_hashed_and_leaves_cuda_to_the_torch_install():
    lock = LOCK.read_text()
    inputs = (ROOT / "scripts" / "remote-gpu-requirements.in").read_text()
    logical = [line for line in lock.splitlines() if line and not line.startswith(("#", " "))]
    requested = [line for line in inputs.splitlines() if line and not line.startswith("#")]
    assert logical and {line.removesuffix(" \\") for line in logical} == set(requested)
    assert lock.count("--hash=sha256:") >= len(logical)
    for forbidden in ("torch==", "numpy==", "nvidia-", "triton=="):
        assert forbidden not in lock
    body = DOCKERFILE.read_text()
    for flag in ("--require-hashes", "--only-binary=:all:", "--no-deps", "python -m pip check"):
        assert flag in body


def test_shared_packages_are_at_the_apps_versions():
    """A remote worker once ran a diffusers that ignored Qwen-Image-Edit-2511's
    `zero_cond_t` flag for weeks. The image's closure is resolved from uv.lock."""
    app = {p["name"]: p["version"]
           for p in tomllib.loads((ROOT / "uv.lock").read_text())["package"]}
    locked = _locked()
    for name in ("diffusers", "transformers", "huggingface-hub", "peft", "accelerate",
                 "safetensors"):
        assert locked.get(name) == app[name], name


@pytest.mark.xfail(strict=True, reason="the committed lock is the retired worker's closure; "
                                       "run `make remote-gpu-lock` (needs the package index)")
def test_the_lock_covers_every_runtime_dependency_of_the_app():
    locked = _locked()
    missing = [name for name in _script("lock_remote_gpu").direct()
               if name.lower() not in locked]
    assert not missing, missing


def test_the_build_id_covers_sources_locks_and_dockerfile(tmp_path):
    """A host reports `build_id()` and the client compares it with its own; the
    image tag is the same value. Hashing the sources alone once let a lock-only
    change keep a tag the release workflow declined to rebuild."""
    from backend.app import version

    inputs = version.build_inputs()
    assert inputs is not None
    labels = [label for label, _ in inputs]
    assert labels[-3:] == ["uv.lock", "scripts/remote-gpu-requirements.lock",
                           "docker/remote-gpu/Dockerfile"]
    assert "remote/host.py" in labels and "generators/pipelines.py" in labels

    def fingerprint(items):
        digest = hashlib.sha256()
        for label, path in items:
            digest.update(label.encode())
            digest.update(path.read_bytes())
        return digest.hexdigest()[:12]

    assert fingerprint(inputs) == version.build_id()
    for label in ("generators/pipelines.py", "scripts/remote-gpu-requirements.lock",
                  "docker/remote-gpu/Dockerfile"):
        edited = tmp_path / label.replace("/", "_")
        edited.write_bytes(dict(inputs)[label].read_bytes() + b"\n# edit\n")
        swapped = [(name, edited if name == label else path) for name, path in inputs]
        assert fingerprint(swapped) != version.build_id(), label


def test_the_image_holds_its_build_inputs_where_the_checkout_does():
    body = DOCKERFILE.read_text()
    assert "COPY backend /app/backend" in body
    assert "COPY uv.lock /app/uv.lock" in body
    assert ("COPY scripts/remote-gpu-requirements.lock "
            "/app/scripts/remote-gpu-requirements.lock") in body
    assert "COPY docker/remote-gpu/Dockerfile /app/docker/remote-gpu/Dockerfile" in body
    ignore = (ROOT / ".dockerignore").read_text().splitlines()
    for kept in ("!backend/", "!uv.lock", "!scripts/remote-gpu-requirements.lock",
                 "!docker/remote-gpu/Dockerfile"):
        assert kept in ignore
    assert ignore[0] == "*", "the build context is an allowlist: no .env, output or models"


def test_the_image_runs_the_app_as_a_session_host_and_carries_no_secret():
    body = DOCKERFILE.read_text()
    sources = [part for line in body.splitlines()
               if line.strip().split(" ")[0] in {"COPY", "ADD"}
               for part in line.split()[1:-1] if not part.startswith("--")]
    for forbidden in (".env", "output", "runtime_settings.json"):
        assert forbidden not in sources
    assert "SESSION_HOST=true" in body and "backend.app.main:app" in body
    assert "API_TOKEN" not in re.sub(r"#.*", "", body), "the token is deploy-time only"
    assert "libgomp1" in body and "git" in body
    assert ":latest" not in body


def test_the_baked_model_slots_carry_no_secret(tmp_path, monkeypatch):
    from backend.app.config import settings

    monkeypatch.setattr(settings, "hf_token", "hf_SECRETVALUE")
    monkeypatch.setattr(settings, "remote_gpu_shared_secret", "s3cr3tvalue")
    monkeypatch.setattr(settings, "api_token", "t0kenvalue")
    out = tmp_path / "remote-gpu-config.env"
    _script("make_remote_gpu_config").write_config(out)
    raw = out.read_text()
    for secret in ("hf_SECRETVALUE", "s3cr3tvalue", "t0kenvalue"):
        assert secret not in raw
    lines = dict(line.split("=", 1) for line in raw.splitlines())
    assert lines["QWEN_EDIT_MODEL"] == settings.qwen_edit_model
    assert lines["LOCAL_IMAGE_MODEL"] == settings.local_image_model


def test_every_slot_a_host_resolves_is_sent_to_it():
    """A host refuses a job whose model it resolves differently, so every
    setting `resolved_model` can read must travel to a rented host."""
    from backend.app import host_config
    from backend.app.generators import variants

    sent = set(host_config.fields())
    assert {v.setting for v in variants.VARIANTS} <= sent
    assert {"qwen_edit_model", "video_model", "hunyuan_video_model", "ltx_video_model"} <= sent
    assert all(name.isupper() for name in host_config.deploy_env())
