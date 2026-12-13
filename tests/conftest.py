"""Test bootstrap: point the app at a throwaway output dir BEFORE any backend
import, so the module-level Settings/engine bind to the temp DB, not ./output."""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_TEST_TEMP_ROOT = _ROOT / ".runtime" / "tmp" / "tests"
_TEST_TEMP_ROOT.mkdir(parents=True, exist_ok=True)
_SESSION_TEMP_ROOT = Path(tempfile.mkdtemp(prefix="pytest-session-", dir=_TEST_TEMP_ROOT))
os.environ["TMPDIR"] = str(_SESSION_TEMP_ROOT)
os.environ["TMP"] = str(_SESSION_TEMP_ROOT)
os.environ["TEMP"] = str(_SESSION_TEMP_ROOT)
tempfile.tempdir = str(_SESSION_TEMP_ROOT)
_OUTPUT_ROOT = _SESSION_TEMP_ROOT / "output"
os.environ["OUTPUT_DIR"] = str(_OUTPUT_ROOT)
# The LoRA library is a REAL user directory holding multi-gigabyte downloads,
# and LORA_DIR is read from the developer's own .env. test_loras_catalog writes
# fixtures into settings.loras_dir and unlinks them on cleanup, so inheriting
# that setting meant `make test` silently deleted whatever the developer had
# installed. Redirected here, before any backend import, for the same reason
# OUTPUT_DIR is: a test must never be able to reach a real library.
os.environ["LORA_DIR"] = str(_SESSION_TEMP_ROOT / "loras")
os.environ["TRAINING_DIR"] = str(_SESSION_TEMP_ROOT / "training")
# The same rule for model weights. A checkout with weights downloaded once let a
# test load Z-Image onto the GPU and download a ControlNet, and the suite wrote a
# real encoder fingerprint into models/quantized. Every model cache points into
# the session temp root, and the Hub is offline: a test that wants weights must
# make its own fixture files.
_MODELS_ROOT = _SESSION_TEMP_ROOT / "models"
os.environ["MODELS_DIR"] = str(_MODELS_ROOT)
os.environ["WEIGHTS_DIR"] = str(_MODELS_ROOT / "weights")
os.environ["HF_HOME"] = str(_MODELS_ROOT / "huggingface")
for _name, _path in {
    "HF_HUB_CACHE": "hub", "HUGGINGFACE_HUB_CACHE": "hub", "HF_XET_CACHE": "xet",
    "HF_ASSETS_CACHE": "assets", "HF_MODULES_CACHE": "modules",
}.items():
    os.environ[_name] = str(_MODELS_ROOT / "huggingface" / _path)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["WARM_UP"] = "false"
# The startup device probe imports torch to read the GPU's name and VRAM. That
# is correct in production and fatal here: the heavy-import guard below is what
# proves the torch-free CI job is safe.
os.environ["PROBE_DEVICE"] = "false"
# Same reason, and the same class of bug: resolving the nunchaku backend imports
# nunchaku (hence torch) to ask whether its kernels are usable. Pinned rather
# than inherited so the suite's behaviour does not depend on which backend the
# developer happens to have in their own .env — a machine set to LOCAL_QUANT=
# nunchaku would otherwise fail the heavy-import guard on an unrelated change.
os.environ["LOCAL_QUANT"] = "4bit"
# Tests that exercise model switching need a deterministic second slot. Public
# defaults deliberately ship only the starter model, while a developer's .env
# often configures this slot; pin it here so CI and local runs see one contract.
os.environ["LOCAL_IMAGE_MODEL_HQ"] = "Tongyi-MAI/Z-Image"
os.environ["LOG_LEVEL"] = "WARNING"
os.environ["REMOTE_GPU_BASE_URL"] = ""  # env beats .env — keep tests off any real tunnel
# Persisting an asset calls enrichment.enqueue(), which spawns a daemon thread
# that imports transformers to load Florence-2. Off by default in tests: it is
# a heavy import on a background thread, so it lands in sys.modules at a
# nondeterministic point and trips the guard below from an unrelated test.
os.environ["ENRICH_CAPTIONS"] = "false"
# The post-save evaluation pass runs YuNet through OpenCV on the same background
# thread, with the same consequence for the guard. Tests that exercise the pass
# turn it on and inject face detections.
os.environ["EVALUATE_OUTPUTS"] = "false"
# Set empty rather than removed: a variable that is absent lets pydantic fall
# back to the developer's own .env, so a token set there turned every API test
# into a 401. An empty value beats .env, like REMOTE_GPU_BASE_URL above.
os.environ["API_TOKEN"] = ""
# Never authenticate against a developer's real tunnel from the test suite.
os.environ["REMOTE_GPU_SHARED_SECRET"] = ""
# The provisioning tests assert the shipped defaults - that nothing can spend
# until a user opts in. A developer whose .env has Start GPU enabled turned
# three of them red without touching the code. Same rule as above: set, not
# removed, so .env cannot fill the gap.
os.environ["REMOTE_GPU_PROVISIONER"] = "manual"
os.environ["RUNPOD_API_KEY"] = ""
os.environ["RUNPOD_IMAGE"] = ""
os.environ["RUNPOD_GPU_TYPE"] = "NVIDIA A100-SXM4-80GB"
os.environ["RUNPOD_MIN_CUDA"] = "12.8"
os.environ["RUNPOD_NETWORK_VOLUME_ID"] = ""
os.environ["RUNPOD_DATA_CENTER_IDS"] = ""
os.environ["COLAB_CLI"] = "colab"
os.environ["COLAB_GPU"] = "L4"
os.environ["COLAB_HIGH_MEM"] = "false"
os.environ["COLAB_SESSION"] = "brush"
os.environ["COLAB_IDLE_STOP_MINUTES"] = "30"

import pytest


def pytest_sessionfinish(session, exitstatus):
    """The test database and temporary files are project-local and ephemeral."""
    shutil.rmtree(_SESSION_TEMP_ROOT, ignore_errors=True)

# The heavy stack that must only ever be imported inside functions. CI installs
# none of these, so a module-level import would crash collection there — this
# guard makes the same mistake fail loudly in a full dev env too.
_HEAVY = ("torch", "diffusers", "transformers", "imageio", "numpy", "cv2", "timm")


def _heavy_loaded() -> list[str]:
    return [m for m in _HEAVY if m in sys.modules]


@pytest.fixture(autouse=True)
def _no_heavy_imports_per_test(request):
    """Enforce the lazy-import convention: no test may pull in torch (or the rest
    of the heavy diffusion/imaging stack). This is what makes the torch-free CI
    job safe.

    Checked per test rather than once at session teardown so the failure names
    the test that did it. A background thread can still land an import during a
    later test, so this reports the first test where it became visible, not
    necessarily the one that started it — the session-scoped backstop below
    catches anything that slips in after the last test finishes."""
    before = set(_heavy_loaded())
    yield
    new = [m for m in _heavy_loaded() if m not in before]
    assert not new, (
        f"{request.node.nodeid} triggered heavy imports: {new}. "
        "Move the import inside the function that needs it."
    )


@pytest.fixture(autouse=True, scope="session")
def _no_heavy_imports_session():
    yield
    loaded = _heavy_loaded()
    assert not loaded, f"the test session triggered heavy imports: {loaded}"


async def _async_noop(*a, **kw):
    return None


@pytest.fixture()
def no_queue(monkeypatch):
    """Stub the job-queue submit so generate endpoints create DB rows but never
    execute handlers (which would import torch / hit the network)."""
    import backend.app.routers.common as common

    monkeypatch.setattr(common, "enqueue", _async_noop)
    return


@pytest.fixture()
def host_runs_here(monkeypatch):
    """The session host is this process: a job sent to the remote device runs
    its kind's own handler. Only jobs created after the fixture starts get it;
    an older job a live lane picks up raises instead of reaching a pipeline
    after another test's fakes are gone."""
    from sqlmodel import func, select

    from backend.app import db, operations
    from backend.app import queue as qmod
    from backend.app.models import Job

    with db.session() as s:
        floor = s.exec(select(func.max(Job.id))).one() or 0

    def host_handler(kind: str):
        handler = operations.handler(kind)

        def run(job_id, params, cb):
            if job_id <= floor or handler is None:
                raise RuntimeError(f"job {job_id} was not submitted by this test")
            return handler(job_id, params, cb)

        return run

    monkeypatch.setattr(qmod, "_host_handler", host_handler)


@pytest.fixture(autouse=True)
def _remote_gpu_answers(request, monkeypatch):
    """The suite has no remote session. The job API and Variant Set creation
    refuse remote work while none is connected, so one counts as connected,
    able to run every kind a session host may, unless a test asks for the
    `remote_gpu_offline` fixture. Only the status the gates await is replaced:
    the cached health the forms read (`client.last_host`) stays empty, so
    forms describe this machine, and remote_gpu_health() itself stays real."""
    if "remote_gpu_offline" in request.fixturenames:
        return
    from backend.app import operations, remote_gpu_client
    from backend.app.remote import client

    answer = {"connected": True, "url": "http://remote-gpu.test", "reason": ""}
    host = {"role": "session_host", "kinds": list(operations.kinds(
        lambda e: e.host_runnable)), "features": []}

    async def online(max_age: float = 15.0) -> dict:
        return answer

    async def status(max_age: float = 15.0) -> dict:
        return client.last_host() or host

    monkeypatch.setattr(remote_gpu_client, "remote_gpu_status", online)
    monkeypatch.setattr(client, "status", status)


@pytest.fixture()
def remote_gpu_offline(monkeypatch):
    """No remote session answers."""
    from backend.app import remote_gpu_client
    from backend.app.remote import client

    async def offline(max_age: float = 15.0) -> dict:
        return {"connected": False, "url": "http://remote-gpu.test",
                "reason": "[Errno -2] Name or service not known"}

    async def status(max_age: float = 15.0) -> None:
        return None

    monkeypatch.setattr(remote_gpu_client, "remote_gpu_status", offline)
    monkeypatch.setattr(client, "status", status)


def _settle_leftover_jobs() -> None:
    """Cancel rows other modules left `queued`.

    Most tests stub the queue out (`no_queue`), so their jobs stay queued in
    the shared database. The app resumes queued rows at startup and its lanes
    really run them, so without this each module would start by executing the
    previous modules' jobs with real handlers.
    """
    from backend.app import db
    from backend.app.models import JobStatus

    db.init_db()
    for job in db.list_jobs(status=JobStatus.queued.value, limit=100_000):
        if job.id is not None:
            db.set_job_status(job.id, JobStatus.canceled,
                              message="canceled: left queued by an earlier test module")


@pytest.fixture(scope="module")
def client():
    """TestClient with lifespan (init_db + lanes), starting on an empty queue.
    Module-scoped so per-module reconcile_orphans doesn't cancel jobs created
    by earlier tests in the same file."""
    from fastapi.testclient import TestClient

    from backend.app.main import app

    _settle_leftover_jobs()
    with TestClient(app, base_url="http://localhost") as c:
        yield c


@pytest.fixture()
def remote_gpu_env():
    """Point remote_gpu_client at a fake URL/secret via the runtime-overrides file."""
    from backend.app.config import settings

    prev = settings.load_overrides()
    settings.save_overrides({"remote_gpu_base_url": "http://colab.test",
                             "remote_gpu_shared_secret": "s3cr3t-xyz"})
    yield {"url": "http://colab.test", "secret": "s3cr3t-xyz"}
    settings.save_overrides(prev)
