"""Start a throwaway copy of the app against the stand-in session host.

A development and evaluation tool. Each scratch app has its own name and lives
under `.runtime/tmp/<name>/`: its library and database in `output/`, its logs,
the stand-in worker's secret, the PIDs and a `run/` directory for client logs
and saved files. The local GPU is hidden from the app (its device probe is
answered "no GPU" before it runs, and `CUDA_VISIBLE_DEVICES` is empty), so the
kinds that run are the ones whose default device is the remote session, and that
session is the stand-in, which draws placeholders with Pillow. Nothing downloads (`HF_HUB_OFFLINE=1`).

    python scripts/dev_scratch_app.py <name> [port] [-- <stand-in worker args>]
    python scripts/dev_scratch_app.py stop <name>
    python scripts/dev_scratch_app.py status <name>

The worker listens on port + 1. Without worker arguments it runs with
`--delay 2 --slow-prompt panorama --slow-delay 600`, which the MCP benchmark
expects. When it shuts down the app records which heavy modules it imported and
whether CUDA was initialised in `imported-at-exit.json`.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import secrets
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PORT = 8765
DEFAULT_WORKER_ARGS = ["--delay", "2", "--slow-prompt", "panorama", "--slow-delay", "600"]
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
HEAVY = ("torch", "diffusers", "transformers", "cv2", "onnxruntime", "timm", "insightface",
         "accelerate", "nunchaku", "bitsandbytes")


class Refused(Exception):
    pass


def scratch_dir(name: str, root: Path = ROOT) -> Path:
    if not NAME.match(name) or name in ("stop", "status"):
        raise Refused(f"invalid scratch name {name!r}: use letters, digits, '-' and '_'")
    return root / ".runtime" / "tmp" / name


def output_dir(name: str, root: Path = ROOT) -> Path:
    """The scratch app's OUTPUT_DIR, refused when it would be the real library."""
    out = (scratch_dir(name, root) / "output").resolve()
    real = (root / "output").resolve()
    if out == real or real in out.parents or out in real.parents:
        raise Refused(f"refusing to run: OUTPUT_DIR {out} resolves to the checkout's {real}")
    return out


def app_env(name: str, port: int, worker_port: int, secret: str,
            root: Path = ROOT) -> dict[str, str]:
    """The environment overrides the scratch app runs with."""
    return {
        "OUTPUT_DIR": str(output_dir(name, root)),
        "WARM_UP": "false",
        "PROBE_DEVICE": "true",
        "CUDA_VISIBLE_DEVICES": "",
        "ENRICH_CAPTIONS": "false",
        "ENRICH_EMBEDDINGS": "false",
        "API_TOKEN": "",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "REMOTE_GPU_BASE_URL": f"http://127.0.0.1:{worker_port}",
        "REMOTE_GPU_SHARED_SECRET": secret,
        "REMOTE_GPU_PROVISIONER": "manual",
        "RUNPOD_API_KEY": "",
        "NOTIFY_QUEUE_START_URL": "",
        "NOTIFY_QUEUE_IDLE_URL": "",
        "NOTIFY_JOB_DONE_URL": "",
        "HOST": "127.0.0.1",
        "PORT": str(port),
    }


def _python() -> str:
    return os.environ.get("PYTHON") or str(ROOT / ".venv" / "bin" / "python")


def _contained(argv: list[str]) -> list[str]:
    """argv run inside scripts/project-env.sh, so HOME, caches and temp stay in the checkout."""
    return ["bash", "-c", 'source scripts/project-env.sh >/dev/null && exec "$@"', "bash", *argv]


def _port_free(port: int) -> bool:
    with socket.socket() as sock:
        return sock.connect_ex(("127.0.0.1", port)) != 0


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _pid(path: Path) -> int | None:
    try:
        pid = int(path.read_text().strip())
    except (OSError, ValueError):
        return None
    return pid if _alive(pid) else None


def _wait_http(url: str, headers: dict[str, str], timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=2) as response:
                if response.status == 200:
                    return True
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(0.3)
    return False


def start(name: str, port: int, worker_args: list[str]) -> int:
    base = scratch_dir(name)
    out = output_dir(name)
    worker_port = port + 1
    for pid_file in ("app.pid", "worker.pid"):
        if _pid(base / pid_file):
            raise Refused(f"scratch app {name!r} is already running; stop it first")
    for p in (port, worker_port):
        if not _port_free(p):
            raise Refused(f"port {p} is in use")
    out.mkdir(parents=True, exist_ok=True)
    (base / "run").mkdir(exist_ok=True)
    secret = secrets.token_hex(16)
    secret_file = base / "worker.secret"
    secret_file.write_text(secret)
    secret_file.chmod(0o600)
    python = _python()
    env = {**os.environ, "FAKE_WORKER_SECRET": secret}
    with open(base / "worker.log", "ab") as log:
        worker = subprocess.Popen(
            _contained([python, "scripts/dev_fake_worker.py", "--port", str(worker_port),
                        *worker_args]),
            cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    (base / "worker.pid").write_text(str(worker.pid))
    overrides = base / "app-env.json"
    overrides.write_text(json.dumps(app_env(name, port, worker_port, secret)))
    overrides.chmod(0o600)
    with open(base / "app.log", "ab") as log:
        app = subprocess.Popen(
            _contained([python, "scripts/dev_scratch_app.py", "_serve", str(overrides),
                        str(base / "imported-at-exit.json")]),
            cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    (base / "app.pid").write_text(str(app.pid))
    worker_ok = _wait_http(f"http://127.0.0.1:{worker_port}/api/host/health",
                           {"X-API-Token": secret}, 30)
    app_ok = _wait_http(f"http://127.0.0.1:{port}/llms.txt", {}, 90)
    if not (worker_ok and app_ok):
        stop(name)
        raise Refused(f"the scratch app did not come up; see {base}/app.log and worker.log")
    url = f"http://127.0.0.1:{port}"
    print(f"base url   {url}")
    print(f"mcp url    {url}/api/mcp")
    print(f"worker     http://127.0.0.1:{worker_port} ({' '.join(worker_args)})")
    print(f"scratch    {base}")
    print(f"run dir    {base / 'run'}")
    print(f"stop with  {sys.executable} scripts/dev_scratch_app.py stop {name}")
    return 0


def _terminate(pid: int, timeout: float = 20.0) -> None:
    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _alive(pid):
            return
        time.sleep(0.2)
    with contextlib.suppress(ProcessLookupError):
        os.killpg(pid, signal.SIGKILL)


def stop(name: str) -> int:
    base = scratch_dir(name)
    for pid_file in ("app.pid", "worker.pid"):
        path = base / pid_file
        pid = _pid(path)
        if pid is not None:
            _terminate(pid)
            print(f"stopped {pid_file[:-4]} ({pid})")
        path.unlink(missing_ok=True)
    report = base / "imported-at-exit.json"
    if report.exists():
        print(f"imports    {report}: {report.read_text().strip()}")
    return 0


def status(name: str) -> int:
    base = scratch_dir(name)
    running = 0
    for pid_file in ("app.pid", "worker.pid"):
        pid = _pid(base / pid_file)
        print(f"{pid_file[:-4]:<7}{'running (' + str(pid) + ')' if pid else 'stopped'}")
        running += pid is not None
    return 0 if running == 2 else 1


def apply_overrides(path: Path) -> Path:
    """Put the scratch app's environment in place and check where its library will be.

    Applied inside the app's own process, after scripts/project-env.sh has run:
    that script exports OUTPUT_DIR as the checkout's real output directory, so an
    override passed through the parent's environment is silently replaced.
    """
    overrides = json.loads(path.read_text())
    os.environ.update(overrides)
    expected = Path(overrides["OUTPUT_DIR"]).resolve()
    sys.path.insert(0, str(ROOT))
    from backend.app.config import settings

    real = (ROOT / "output").resolve()
    actual = settings.output_path.resolve()
    if actual != expected or actual == real or real in actual.parents:
        raise Refused(f"refusing to serve: the app would use {actual}, not {expected}")
    return actual


def hide_local_gpu() -> None:
    """Answer the app's device probe with "no GPU" before it runs.

    The probe imports torch and asks CUDA, which opens the GPU driver even with
    CUDA_VISIBLE_DEVICES empty. Its cached answer is all the app reads, so
    setting it first keeps torch and the driver out of the process, and closes
    the window after startup in which local generation looks available.
    """
    from backend.app.backends import local

    local._DEVICE = ("hidden by the scratch app", 0.0)


def _serve(overrides: Path, report: str) -> int:
    """Run the app in this process and record its heavy imports once it has shut down."""
    port = int(json.loads(overrides.read_text())["PORT"])
    apply_overrides(overrides)
    hide_local_gpu()

    def record() -> None:
        loaded = sorted(m for m in HEAVY if m in sys.modules)
        cuda = None
        torch = sys.modules.get("torch")
        if torch is not None:
            try:
                cuda = bool(torch.cuda.is_initialized())
            except Exception:  # noqa: BLE001 - a broken torch is still "not initialised"
                cuda = None
        generation = sorted(m for m in sys.modules if m.startswith("backend.app.generators."))
        Path(report).write_text(json.dumps({"heavy_modules": loaded,
                                            "cuda_initialized": cuda,
                                            "generator_modules": generation}) + "\n")

    def stopped(signum: int, _frame: Any) -> None:
        record()
        raise SystemExit(128 + signum)

    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, stopped)
    import uvicorn

    uvicorn.run("backend.app.main:app", host="127.0.0.1", port=port, log_level="info")
    record()
    return 0


def main(argv: list[str]) -> int:
    try:
        if argv[:1] == ["_serve"]:
            return _serve(Path(argv[1]), argv[2])
        if argv[:1] in (["stop"], ["status"]) and len(argv) == 2:
            return stop(argv[1]) if argv[0] == "stop" else status(argv[1])
        worker_args = DEFAULT_WORKER_ARGS
        if "--" in argv:
            cut = argv.index("--")
            argv, worker_args = argv[:cut], argv[cut + 1:]
        if len(argv) not in (1, 2) or argv[0].startswith("-"):
            print(__doc__, file=sys.stderr)
            return 2
        port = int(argv[1]) if len(argv) == 2 else DEFAULT_PORT
        return start(argv[0], port, worker_args)
    except Refused as error:
        print(f"!! {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
