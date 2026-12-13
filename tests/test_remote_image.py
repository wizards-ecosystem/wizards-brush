"""The Remote GPU image: this app as a session host, installing exactly the
versions in uv.lock, identified by the same build id the checkout computes,
and carrying no secret. Nothing here builds the image or reaches the network."""
from __future__ import annotations

import hashlib
import importlib.util
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = ROOT / "docker" / "remote-gpu" / "Dockerfile"


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _locked() -> dict[str, str]:
    return {p["name"]: p["version"]
            for p in tomllib.loads((ROOT / "uv.lock").read_text())["package"]}


def _arg(name: str) -> str:
    found = re.search(rf"^ARG {name}=(\S+)$", DOCKERFILE.read_text(), re.MULTILINE)
    assert found, name
    return found.group(1)


def test_the_image_installs_uv_lock_itself_leaving_only_torchs_cuda_build_out():
    """No second closure to go stale: the requirements are exported from uv.lock
    during the build, with hashes, and only the torch install's packages are
    left out of it."""
    image = _script("image_requirements")
    left_out = image.cuda_side()
    assert {"torch", "torchvision", "triton"} <= set(left_out)
    assert all(image.CUDA_SIDE.match(name) for name in left_out)
    kept = set(_locked()) - set(left_out)
    for name in ("diffusers", "transformers", "huggingface-hub", "peft", "accelerate",
                 "safetensors", "numpy", "setuptools", "sqlmodel", "mcp", "fastapi"):
        assert name in kept, name
    command = image.command(Path("/tmp/out.txt"))
    assert command[:3] == ["uv", "export", "--frozen"]
    assert "--no-hashes" not in command and "--no-emit-project" in command
    assert "--no-header" in command, "the header names the builder's checkout path"
    assert command.count("--no-emit-package") == len(left_out)
    setup = (ROOT / "scripts" / "setup.sh").read_text()
    assert all(f"--extra {extra}" in setup for extra in image.EXTRAS)
    body = DOCKERFILE.read_text()
    assert "COPY docker/remote-gpu/requirements.txt /tmp/requirements.txt" in body
    for flag in ("--require-hashes", "--no-deps", "python scripts/check_dependencies.py"):
        assert flag in body
    assert "pip check" not in re.sub(r"#.*", "", body), "the locked overrides fail pip check"
    makefile = (ROOT / "Makefile").read_text()
    assert ("scripts/image_requirements.py docker/remote-gpu/requirements.txt" in makefile
            and "remote-gpu-image: remote-gpu-config remote-gpu-requirements" in makefile)
    assert "make remote-gpu-requirements" in (
        ROOT / ".github" / "workflows" / "worker-image.yml").read_text()
    assert "docker/remote-gpu/requirements.txt" in (ROOT / ".gitignore").read_text()


def test_a_package_the_index_dropped_is_installed_from_its_locked_wheel():
    """mediapipe 0.10.14 is gone from PyPI's index, so pip cannot find it by
    name: the export names the locked linux x86_64 wheel and its hash instead,
    and leaves every other requirement as it was."""
    image = _script("image_requirements")
    assert "mediapipe" in image.OFF_INDEX
    url, digest = image.image_wheel("mediapipe")
    assert f"mediapipe-{_locked()['mediapipe']}-" in url and url.startswith("https://")
    assert "manylinux" in url and "x86_64" in url and digest.startswith("sha256:")
    exported = ("markupsafe==3.0.4 \\\n    --hash=sha256:aa\n    # via jinja2\n"
                "mediapipe==0.10.14 \\\n    --hash=sha256:bb \\\n    --hash=sha256:cc\n"
                "    # via wizards-brush\nml-dtypes==0.6.0 \\\n    --hash=sha256:dd\n")
    written = image.by_url(exported, "mediapipe", url, digest)
    assert written == exported.replace(
        "mediapipe==0.10.14 \\\n    --hash=sha256:bb \\\n    --hash=sha256:cc\n",
        f"mediapipe @ {url} \\\n    --hash={digest}\n")


def test_the_image_installs_the_locked_torch_as_its_cu128_build():
    locked = _locked()
    assert locked["torch"].split("+")[0] == _arg("TORCH_VERSION")
    assert locked["torchvision"].split("+")[0] == _arg("TORCHVISION_VERSION")
    assert _arg("TORCH_INDEX_URL").endswith("/cu128")


def test_the_dependency_check_accepts_the_images_torch_build():
    checker = (ROOT / "scripts" / "check_dependencies.py").read_text()
    assert '"2.11.0+cu128"' in checker and _arg("TORCH_VERSION") == "2.11.0"


def test_the_build_id_covers_sources_locks_and_dockerfile(tmp_path):
    """A host reports `build_id()` and the client compares it with its own; the
    image tag is the same value. Hashing the sources alone once let a lock-only
    change keep a tag the release workflow declined to rebuild."""
    from backend.app import version

    inputs = version.build_inputs()
    assert inputs is not None
    labels = [label for label, _ in inputs]
    assert labels[-4:] == ["uv.lock", "scripts/image_requirements.py",
                           "scripts/check_dependencies.py", "docker/remote-gpu/Dockerfile"]
    assert "remote/host.py" in labels and "generators/pipelines.py" in labels

    def fingerprint(items):
        digest = hashlib.sha256()
        for label, path in items:
            digest.update(label.encode())
            digest.update(path.read_bytes())
        return digest.hexdigest()[:12]

    assert fingerprint(inputs) == version.build_id()
    for label in ("generators/pipelines.py", "uv.lock", "scripts/image_requirements.py",
                  "docker/remote-gpu/Dockerfile"):
        edited = tmp_path / label.replace("/", "_")
        edited.write_bytes(dict(inputs)[label].read_bytes() + b"\n# edit\n")
        swapped = [(name, edited if name == label else path) for name, path in inputs]
        assert fingerprint(swapped) != version.build_id(), label


def test_the_image_holds_its_build_inputs_where_the_checkout_does():
    body = DOCKERFILE.read_text()
    from backend.app import version

    assert "COPY backend /app/backend" in body
    ignore = (ROOT / ".dockerignore").read_text().splitlines()
    for name in version.BUILD_FILES:
        assert f"COPY {name} /app/{name}" in body, name
        assert f"!{name}" in ignore, name
    assert "!backend/" in ignore
    assert ignore[0] == "*", "the build context is an allowlist: no .env, output or models"


def test_the_image_holds_the_file_the_app_reads_its_version_from():
    assert "COPY pyproject.toml /app/pyproject.toml" in DOCKERFILE.read_text()
    assert "!pyproject.toml" in (ROOT / ".dockerignore").read_text().splitlines()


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
