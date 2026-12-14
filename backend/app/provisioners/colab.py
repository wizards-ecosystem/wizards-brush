"""Run this app as a session host on the owner's Google Colab account.

Driven by the Colab CLI (`google-colab-cli`, command `colab`), which holds its
own sign-in, so no credential of the account passes through this app. Start
creates a session, uploads this exact source tree, installs it, starts it with
`SESSION_HOST=true` and a fresh token, and reaches it through an SSH port
forward on loopback; nothing on the VM is exposed publicly.

A Colab runtime allows exactly one SSH connection at a time: a second one is
refused with HTTP 429 ("Already-active SSH session") and `--force` ends the
first. So the setup runs as one SSH invocation that has exited before the
forward opens, and `--force` is used only to replace a connection of ours.
"""
from __future__ import annotations

import atexit
import contextlib
import os
import re
import secrets
import shlex
import shutil
import signal
import socket
import subprocess
import tarfile
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NoReturn

import httpx

from .. import host_config, log
from ..agent import files as agent_files
from ..config import ROOT, settings
from ..redaction import redact_text
from . import store as store_mod
from .base import (
    ERROR,
    READY,
    STARTING,
    STOP_FAILED,
    STOP_STATES,
    STOP_UNCONFIRMED,
    STOPPING,
    ProvisionerError,
    Session,
)

logger = log.get("colab")

SSH = "ssh"
SSH_KEYGEN = "ssh-keygen"
GPUS = ("T4", "L4", "A100")
RATE_UNIT = "compute units"

REMOTE_DIR = "/content/wizards-brush"
REMOTE_ARCHIVE = "/content/wizards-brush-src.tar.gz"
REMOTE_ENV = "/content/wizards-brush-host.env"
HOST_PORT = 8000
HEALTH_PATH = "/api/host/health"

CLI_TIMEOUT = 120.0
CREATE_TIMEOUT = 900.0
UPLOAD_TIMEOUT = 900.0
SETUP_TIMEOUT = 2700.0
HEALTH_WAIT = 120.0
OBSERVE_TTL = 20.0
IDLE_TICK = 30.0
MAX_ARCHIVE_BYTES = 512 * 1024 * 1024

_NEVER_SHIPPED_TOP = frozenset({".git", ".runtime", ".venv", "output", "models", "release",
                                "explorations", "node_modules"})
_NEVER_SHIPPED_NAMES = frozenset({".env", "runtime_settings.json", "remote-gpu-config.env"})
_LISTED = re.compile(r"^\s*\[(?P<name>[^\]]+)\]\s+(?P<id>[^\s|]+)\s*(?:\|(?P<rest>.*))?$")
_HARDWARE = re.compile(r"Hardware:\s*([^|]+)")
_BALANCE = re.compile(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)")
_RATE = re.compile(r"Usage rate:\s*([0-9]+(?:\.[0-9]+)?)\s*/\s*hr")
_WINDOWS_HOME = re.compile(r"[A-Za-z]:[\\/]+Users[\\/]+[^\\/\s'\"]+")
_BUSY = ("Already-active SSH session", "HTTP 429")

# Every read-modify-write of the recorded session.
_LOCK = threading.RLock()
# Held while a session is being created, so a second Start cannot create another.
_START_LOCK = threading.Lock()
_CANCEL = threading.Event()
_FORWARD: dict[str, Any] = {}
_WORKER: dict[str, threading.Thread] = {}
_GUARD: dict[str, Any] = {}
_IDLE: dict[str, float] = {}
_OBSERVED: dict[str, Any] = {"at": float("-inf"), "sessions": {}, "usage": {}}


@dataclass(frozen=True)
class Listed:
    name: str
    id: str
    hardware: str


class _Canceled(Exception):
    pass


# ---- the CLI -----------------------------------------------------------------
def _cli() -> str | None:
    raw = (settings.colab_cli or "").strip() or "colab"
    if "/" in raw or os.sep in raw:
        return raw if Path(raw).is_file() else None
    return shutil.which(raw)


def _windows_cli() -> bool:
    exe = _cli() or ""
    return exe.lower().endswith(".exe") and agent_files.under_wsl()


def _cli_cwd() -> str | None:
    """A Windows `colab.exe` finds its sign-in only from a Windows directory."""
    exe = _cli()
    return str(Path(exe).parent) if exe and _windows_cli() else None


def _cli_arg(path: Path) -> str:
    return agent_files.windows_path(path) if _windows_cli() else str(path)


def _scrub(text: str, *secrets_: str) -> str:
    for secret in (*secrets_, settings.hf_token or ""):
        if secret:
            text = text.replace(secret, "***")
    text = redact_text(text)
    return _WINDOWS_HOME.sub("~", text)


def _tail(text: str, lines: int = 12) -> str:
    kept = [line.rstrip() for line in text.strip().splitlines() if line.strip()]
    return " | ".join(kept[-lines:]) or "no output"


def _run_cli(args: list[str], *, timeout: float, step: str) -> str:
    exe = _cli()
    if exe is None:
        raise ProvisionerError(_missing_cli(), code="not_configured")
    try:
        done = subprocess.run([exe, *args], cwd=_cli_cwd(), capture_output=True, text=True,
                              errors="replace", timeout=timeout, stdin=subprocess.DEVNULL,
                              check=False)
    except subprocess.TimeoutExpired as exc:
        raise ProvisionerError(f"{step}: the Colab CLI did not finish within {timeout:.0f} s",
                               uncertain=True, code="provider_timeout") from exc
    except OSError as exc:
        raise ProvisionerError(_scrub(f"{step}: the Colab CLI could not run ({exc})"),
                               code="provider_unreachable") from exc
    out = (done.stdout or "") + (done.stderr or "")
    if done.returncode != 0:
        raise ProvisionerError(_scrub(f"{step}: {_tail(out)}"), status=done.returncode,
                               code="cli_failed")
    return out


def _missing_cli() -> str:
    return (f"The Colab CLI ({settings.colab_cli or 'colab'}) was not found. Install "
            "google-colab-cli, sign in once with `colab sessions`, and set COLAB_CLI if it "
            "is not on PATH. See docs/colab.md.")


def _parse_sessions(text: str) -> dict[str, Listed]:
    found = {}
    for line in text.splitlines():
        match = _LISTED.match(line)
        if match:
            hardware = _HARDWARE.search(match.group("rest") or "")
            found[match.group("name")] = Listed(match.group("name"), match.group("id"),
                                                hardware.group(1).strip() if hardware else "")
    return found


def _parse_usage(text: str) -> dict[str, float]:
    out = {}
    for key, pattern in (("balance", _BALANCE), ("rate_per_hour", _RATE)):
        match = pattern.search(text)
        if match:
            out[key] = float(match.group(1))
    return out


def _observe(*, force: bool = False) -> tuple[dict[str, Listed], dict[str, float]]:
    """The listed sessions and the account's usage, at most OBSERVE_TTL old."""
    if not force and time.monotonic() - _OBSERVED["at"] < OBSERVE_TTL:
        return dict(_OBSERVED["sessions"]), dict(_OBSERVED["usage"])
    sessions = _parse_sessions(_run_cli(["sessions"], timeout=CLI_TIMEOUT,
                                        step="Listing Colab sessions"))
    try:
        usage = _parse_usage(_run_cli(["usage"], timeout=CLI_TIMEOUT, step="Reading usage"))
    except ProvisionerError as exc:
        logger.warning("could not read Colab usage: %s", exc)
        usage = {}
    _OBSERVED.update(at=time.monotonic(), sessions=sessions, usage=usage)
    return dict(sessions), dict(usage)


# ---- local files ---------------------------------------------------------------
def _state_dir() -> Path:
    path = settings.runtime_path / "colab"
    path.mkdir(parents=True, exist_ok=True)
    path.chmod(0o700)
    return path


def _keys() -> tuple[Path, Path]:
    """This app's own ed25519 key pair, made on first use; never the user's keys."""
    key = _state_dir() / "id_ed25519"
    pub = key.with_suffix(".pub")
    if not (key.is_file() and pub.is_file()):
        key.unlink(missing_ok=True)
        pub.unlink(missing_ok=True)
        try:
            subprocess.run([SSH_KEYGEN, "-q", "-t", "ed25519", "-N", "", "-C",
                            "wizards-brush-colab", "-f", str(key)],
                           capture_output=True, check=True, timeout=60)
        except (OSError, subprocess.SubprocessError) as exc:
            raise ProvisionerError(_scrub(f"Could not create the SSH key for Colab: {exc}"),
                                   code="not_configured") from exc
    key.chmod(0o600)
    return key, pub


def _shipped() -> tuple[list[str], bool]:
    """The files that make up this install, relative to the root, and whether a git
    checkout has uncommitted changes. Files on disk are shipped as they are, so the
    session host hashes the same bytes as `version.build_id()` here."""
    from ..version import build_inputs

    if (ROOT / ".git").exists():
        try:
            listed = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z", "-co",
                                     "--exclude-standard"], capture_output=True, check=True,
                                    timeout=60).stdout.decode("utf-8", "surrogateescape")
            status = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"],
                                    capture_output=True, check=True, timeout=60).stdout
        except (OSError, subprocess.SubprocessError) as exc:
            raise ProvisionerError(f"Could not list this checkout's files with git ({exc}). "
                                   "Nothing was created.") from exc
        names = [name for name in listed.split("\0") if name]
        dirty = bool(status.strip())
    elif (ROOT / "MANIFEST.sha256").is_file():
        lines = (ROOT / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines()
        names = [line.split("  ", 1)[1] for line in lines if "  " in line]
        names += ["MANIFEST.sha256", "RELEASE-MANIFEST.json"]
        dirty = False
    else:
        raise ProvisionerError("Cannot tell which files make up this install: it is neither "
                               "a git checkout nor a release bundle. Nothing was created.")
    names += [path.relative_to(ROOT).as_posix() for _, path in (build_inputs() or [])]
    kept = []
    for name in dict.fromkeys(names):
        parts = Path(name).parts
        path = ROOT / name
        if (not parts or parts[0] in _NEVER_SHIPPED_TOP or parts[-1] in _NEVER_SHIPPED_NAMES
                or path.is_symlink() or not path.is_file()):
            continue
        kept.append(name)
    return sorted(kept), dirty


def _pack(target: Path) -> bool:
    names, dirty = _shipped()
    total = sum((ROOT / name).stat().st_size for name in names)
    if total > MAX_ARCHIVE_BYTES:
        raise ProvisionerError(f"This install is {total // 2**20} MB of files, more than the "
                               f"{MAX_ARCHIVE_BYTES // 2**20} MB a Colab upload is allowed here. "
                               "Move large untracked files out of the checkout.")

    def owner(info: tarfile.TarInfo) -> tarfile.TarInfo:
        info.uid = info.gid = 0
        info.uname = info.gname = "root"
        return info

    target.unlink(missing_ok=True)
    with tarfile.open(target, "w:gz") as archive:
        for name in names:
            archive.add(ROOT / name, arcname=name, recursive=False, filter=owner)
    target.chmod(0o600)
    return dirty


def _host_env(token: str) -> dict[str, str]:
    env = {**host_config.deploy_env(), "SESSION_HOST": "true", "WARM_UP": "false",
           "LOCAL_QUANT": settings.colab_quant, "API_TOKEN": token}
    if settings.hf_token:
        env["HF_TOKEN"] = settings.hf_token
    for key, value in env.items():
        if "\n" in value or "\r" in value:
            raise ProvisionerError(f"The setting {key} contains a line break, which cannot be "
                                   "passed to the session host. Nothing was created.")
    return env


def setup_script(env: dict[str, str]) -> str:
    """The one script the setup SSH connection runs, read from its stdin so the
    token never appears on a command line here."""
    exports = "\n".join(f"export {key}={shlex.quote(value)}" for key, value in env.items())
    return f"""set -eo pipefail
umask 077
cat > {REMOTE_ENV} <<'WIZARDS_BRUSH_ENV'
{exports}
WIZARDS_BRUSH_ENV
echo '::stage installing'
pkill -f '[u]vicorn backend.app.main' || true
rm -rf {REMOTE_DIR}
mkdir -p {REMOTE_DIR}
tar -xzf {REMOTE_ARCHIVE} -C {REMOTE_DIR}
rm -f {REMOTE_ARCHIVE}
cd {REMOTE_DIR}
if ! {{ make bootstrap && make install; }} > /content/wizards-brush-install.log 2>&1; then
  echo 'make bootstrap && make install failed; the end of its log:'
  tail -n 30 /content/wizards-brush-install.log
  exit 3
fi
echo '::stage starting'
source scripts/project-env.sh
set -a
. {REMOTE_ENV}
set +a
setsid nohup .venv/bin/python -m uvicorn backend.app.main:app --host 127.0.0.1 \\
  --port {HOST_PORT} > /content/wizards-brush-host.log 2>&1 < /dev/null &
for _ in $(seq 1 150); do
  code=$(curl -s -o /dev/null -w '%{{http_code}}' http://127.0.0.1:{HOST_PORT}{HEALTH_PATH} || true)
  if [ "$code" = 401 ] || [ "$code" = 200 ]; then echo '::stage up'; exit 0; fi
  pgrep -f '[u]vicorn backend.app.main' > /dev/null || break
  sleep 2
done
echo 'the session host did not answer; the end of its log:'
tail -n 30 /content/wizards-brush-host.log
exit 4
"""


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _base_url(port: int) -> str:
    return f"http://127.0.0.1:{port}"


def _point_app(port: int, token: str | None = None) -> None:
    data = settings.load_overrides()
    data["remote_gpu_base_url"] = _base_url(port)
    if token is not None:
        data["remote_gpu_shared_secret"] = token
    settings.save_overrides(data)


def _unpoint_app(port: Any) -> None:
    data = settings.load_overrides()
    if port and data.get("remote_gpu_base_url") == _base_url(int(port)):
        data.pop("remote_gpu_base_url", None)
        settings.save_overrides(data)


def _token() -> str:
    from ..remote_gpu_client import connection

    return connection()[1]


# ---- ssh -----------------------------------------------------------------------
def _ssh(name: str, *, force: bool, args: list[str]) -> list[str]:
    exe = _cli()
    if exe is None:
        raise ProvisionerError(_missing_cli(), code="not_configured")
    key, pub = _keys()
    proxy = shlex.join([exe, "ssh", "--proxy-mode", *(["--force"] if force else []),
                        "-s", name, "-i", _cli_arg(pub)]).replace("%", "%%")
    return [SSH, "-i", str(key), "-o", "IdentitiesOnly=yes",
            "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
            "-o", "LogLevel=ERROR", "-o", "BatchMode=yes",
            "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4",
            "-o", f"ProxyCommand={proxy}", *args, f"root@colab-{name}"]


def _busy(text: str) -> bool:
    return any(marker in text for marker in _BUSY)


def _forward_alive() -> bool:
    proc = _FORWARD.get("proc")
    return proc is not None and proc.poll() is None


def _close_forward() -> None:
    proc = _FORWARD.pop("proc", None)
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


atexit.register(_close_forward)


def _kill_orphan_forward(pid: Any, name: str) -> None:
    """A forward left by a process that died without running its exit hooks."""
    if not pid or _forward_alive():
        return
    try:
        cmdline = Path(f"/proc/{int(pid)}/cmdline").read_bytes().replace(b"\0", b" ")
    except (OSError, ValueError):
        return
    if f"root@colab-{name}".encode() in cmdline and b" -N " in cmdline:
        with contextlib.suppress(OSError):
            os.kill(int(pid), signal.SIGTERM)


def _healthy(port: int, token: str) -> bool:
    try:
        with httpx.Client(timeout=5.0, trust_env=False) as client:
            response = client.get(f"{_base_url(port)}{HEALTH_PATH}",
                                  headers={"X-API-Token": token})
        return response.status_code == 200 and response.json().get("role") == "session_host"
    except (httpx.HTTPError, ValueError):
        return False


def _remote_busy() -> bool:
    """Whether a job for the remote device is queued or running."""
    from .. import db, queue
    from ..models import JobStatus

    for status in (JobStatus.queued.value, JobStatus.running.value):
        if any(queue.lane_of(job) == "remote" for job in db.list_jobs(limit=500, status=status)):
            return True
    return False


class ColabProvisioner:
    id = "colab"
    label = "Google Colab"

    def __init__(self, store: Any) -> None:
        self._store = store

    # ---- protocol ---------------------------------------------------------
    def configured(self) -> bool:
        return bool(_cli() and shutil.which(SSH) and shutil.which(SSH_KEYGEN))

    def start(self) -> Session:
        gpu = self._preflight()
        if not _START_LOCK.acquire(blocking=False):
            raise ProvisionerError("A Colab session is already being created.",
                                   code="session_exists")
        try:
            reused = self._reuse()
            if reused is not None:
                return reused
            return self._create(gpu)
        finally:
            _START_LOCK.release()

    def status(self) -> Session | None:
        session = self._store.load()
        if session is None or session.provisioner != self.id:
            return None
        try:
            return self._refresh(session)
        except ProvisionerError as exc:
            return session.replace(observe_error=str(exc))

    def adopt(self) -> Session | None:
        session = self._store.load()
        if session is None or session.provisioner != self.id:
            return None
        if session.state == ERROR and session.extra.get("stopped"):
            return None
        _kill_orphan_forward(session.extra.get("forward_pid"), session.id)
        return self.status()

    def stop(self) -> None:
        _CANCEL.set()
        _close_forward()
        session = self._store.load()
        if session is None or session.provisioner != self.id:
            return
        colab_id = str(session.extra.get("colab_id") or "")
        try:
            mine = _observe(force=True)[0].get(session.id)
        except ProvisionerError as exc:
            self._record_stop(session, exc)
            raise self._stop_error(session, exc) from exc
        if not colab_id:
            if _START_LOCK.locked():
                raise ProvisionerError(
                    f"Colab session {session.id} is still being created. Press Stop again "
                    "in a moment; it is stopped once Colab has made it.",
                    uncertain=True, code="stop_unconfirmed")
            # The name was free when this app recorded its intent to create it.
            colab_id = mine.id if mine else ""
        if mine is None or mine.id != colab_id:
            self._clear(session, "already gone")
            return
        attempt = session.replace(state=STOPPING, detail="stopping the Colab session",
                                  stop_error="", stop_attempts=session.stop_attempts + 1,
                                  extra={**session.extra, "colab_id": colab_id})
        with _LOCK:
            self._store.save(attempt)
        try:
            _run_cli(["stop", "-s", session.id], timeout=CLI_TIMEOUT, step="Stopping the session")
        except ProvisionerError as exc:
            try:
                still = _observe(force=True)[0].get(session.id)
            except ProvisionerError:
                still = mine
            if still is None or still.id != colab_id:
                self._clear(attempt, "stopped")
                return
            self._record_stop(attempt, exc)
            raise self._stop_error(attempt, exc) from exc
        self._clear(attempt, "stopped")

    def forget(self, session_id: str) -> bool:
        with _LOCK:
            current = self._store.load()
            if current is None or current.provisioner != self.id or current.id != session_id:
                return False
            self._store.clear()
        _close_forward()
        logger.warning("forgot Colab session %s at the user's request; the app can no longer "
                       "stop it", session_id)
        return True

    # ---- start --------------------------------------------------------------
    def _preflight(self) -> str:
        gpu = (settings.colab_gpu or "").strip().upper()
        if gpu not in GPUS:
            raise ProvisionerError(f"COLAB_GPU must be one of {', '.join(GPUS)}, not "
                                   f"{settings.colab_gpu!r}. Nothing was created.")
        if _cli() is None:
            raise ProvisionerError(_missing_cli(), code="not_configured")
        for tool in (SSH, SSH_KEYGEN):
            if shutil.which(tool) is None:
                raise ProvisionerError(f"{tool} was not found. The Colab provisioner needs an "
                                       "OpenSSH client. Nothing was created.",
                                       code="not_configured")
        return gpu

    def _reuse(self) -> Session | None:
        """The recorded session when it is ours and still listed, reconnected if its
        forward is down. None when there is nothing of ours to reuse."""
        existing = self._store.load()
        if existing is None:
            return None
        if existing.provisioner != self.id:
            raise ProvisionerError(
                f"A {existing.provisioner} session ({existing.id}) is still recorded. Set "
                f"REMOTE_GPU_PROVISIONER={existing.provisioner} and stop it first.",
                code="session_exists")
        if existing.unresolved_stop:
            raise ProvisionerError(
                f"Stopping Colab session {existing.id} was not confirmed, so it may still be "
                "spending compute units. Retry Stop, or forget the session once `colab "
                "sessions` no longer lists it.", code="stop_unresolved")
        worker = _WORKER.get("thread")
        if worker is not None and worker.is_alive():
            return existing
        listed = _observe(force=True)[0].get(existing.id)
        if listed is None or listed.id != existing.extra.get("colab_id"):
            self._clear(existing, "no longer exists")
            return None
        port = existing.extra.get("port")
        if port and _forward_alive() and _healthy(int(port), _token()):
            return existing
        # A start the previous process did not finish installs again; a session that
        # was ready only needs its forward back.
        fresh = existing.extra.get("stage") not in ("connecting", "ready")
        _CANCEL.clear()
        updated = self._update(existing.id, detail="starting again" if fresh else "reconnecting",
                               extra={"connection": "down"})
        self._spawn(existing.id, token=_token(), fresh=fresh)
        return updated or existing

    def _create(self, gpu: str) -> Session:
        name = settings.colab_session
        worker = _WORKER.get("thread")
        if worker is not None and worker.is_alive():
            raise ProvisionerError("The previous Colab session is still shutting down. Try "
                                   "again in a moment.", code="session_exists")
        listed = _observe(force=True)[0]
        if name in listed:
            raise ProvisionerError(
                f"A Colab session named {name} already exists, and this app did not start "
                f"it. Stop it with `colab stop -s {name}`, or set COLAB_SESSION to another "
                "name. Nothing was created.", code="session_exists")
        _keys()
        token = secrets.token_hex(32)
        port = _free_port()
        _point_app(port, token)
        high_mem = bool(settings.colab_high_mem)
        session = Session(
            id=name, provisioner=self.id, state=STARTING, base_url=_base_url(port),
            detail="creating the Colab session", started_at=time.time(), gpu=gpu,
            extra={"colab_id": "", "port": port, "stage": "creating", "connection": "",
                   "rate_unit": RATE_UNIT, "high_mem": high_mem},
        )
        _CANCEL.clear()
        store_mod.clear_stop_note()
        with _LOCK:
            self._store.save(session)
        logger.info("creating Colab session %s (%s%s)", name, gpu, ", high RAM" if high_mem else "")
        try:
            out = _run_cli(["new", "-s", name, "--gpu", gpu, *(["--high-mem"] if high_mem else [])],
                           timeout=CREATE_TIMEOUT, step="Creating the session")
        except ProvisionerError as exc:
            if not exc.uncertain or self._listed_after(name) is None:
                self._abort_create(session, exc, gpu)
            out = ""
        if "allocation refused" in out.lower():
            self._abort_create(session, ProvisionerError(_scrub(_tail(out))), gpu)
        mine = self._listed_after(name)
        if mine is None:
            self._abort_create(session, ProvisionerError(
                "Colab did not list the session after creating it. Check `colab sessions` "
                f"and stop {name} there if it exists."), gpu)
        updated = self._update(name, gpu=mine.hardware or gpu, detail="uploading this build",
                               extra={"colab_id": mine.id, "stage": "uploading"}) or session
        self._spawn(name, token=token, fresh=True)
        return updated

    def _listed_after(self, name: str) -> Listed | None:
        for attempt in range(3):
            try:
                found = _observe(force=True)[0].get(name)
            except ProvisionerError:
                found = None
            if found is not None:
                return found
            if attempt < 2:
                time.sleep(2)
        return None

    def _abort_create(self, session: Session, exc: ProvisionerError, gpu: str) -> NoReturn:
        self._clear(session, "was not created")
        message = str(exc)
        if "allocation refused" in message.lower():
            others = " or ".join(g for g in GPUS if g != gpu)
            raise ProvisionerError(
                f"Colab refused to allocate a {gpu} session: {message}. That is usually no "
                f"capacity or too many sessions on the account; try COLAB_GPU={others}, or "
                "stop another session. Nothing is running.", code="allocation_refused") from exc
        raise ProvisionerError(f"{message}. Nothing is running.", uncertain=exc.uncertain,
                               code=exc.code) from exc

    # ---- bring-up, on a worker thread -----------------------------------------
    def _spawn(self, sid: str, *, token: str, fresh: bool) -> None:
        thread = threading.Thread(target=self._bring_up, args=(sid, token, fresh),
                                  name="colab-start", daemon=True)
        _WORKER["thread"] = thread
        thread.start()

    def _stage(self, sid: str, stage: str, detail: str) -> None:
        if _CANCEL.is_set():
            raise _Canceled
        self._update(sid, detail=detail, extra={"stage": stage})

    def _bring_up(self, sid: str, token: str, fresh: bool) -> None:
        step = "Connecting"
        try:
            if fresh:
                step = "Uploading"
                archive = _state_dir() / "wizards-brush-src.tar.gz"
                dirty = _pack(archive)
                if dirty:
                    logger.info("shipping this checkout with its uncommitted changes")
                self._stage(sid, "uploading", "uploading this build"
                            + (" (with uncommitted changes)" if dirty else ""))
                self._update(sid, extra={"dirty": dirty})
                try:
                    _run_cli(["upload", "-s", sid, _cli_arg(archive), REMOTE_ARCHIVE],
                             timeout=UPLOAD_TIMEOUT, step="Uploading")
                finally:
                    archive.unlink(missing_ok=True)
                step = "Installing"
                self._stage(sid, "installing", "installing Brush on the session")
                self._setup(sid, token)
            step = "Connecting"
            self._stage(sid, "connecting", "opening the SSH forward")
            self._connect(sid, token)
            if _CANCEL.is_set():
                raise _Canceled
            self._update(sid, state=READY, detail="connected through the SSH forward",
                         extra={"stage": "ready", "connection": "up"})
            _IDLE["last_active"] = time.monotonic()
            self._ensure_guard()
            logger.info("Colab session %s is ready", sid)
        except _Canceled:
            _close_forward()
        except ProvisionerError as exc:
            if not _CANCEL.is_set():
                self._fail(sid, step, exc, token, fresh)
        except Exception as exc:  # noqa: BLE001 - a worker thread must record why it stopped
            if not _CANCEL.is_set():
                self._fail(sid, step, ProvisionerError(_scrub(repr(exc), token)), token, fresh)

    def _setup(self, sid: str, token: str) -> None:
        script = setup_script(_host_env(token))
        log_path = _state_dir() / "setup.log"
        proc = subprocess.Popen([*_ssh(sid, force=False, args=[]), "bash", "-s"],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, errors="replace",
                                cwd=_cli_cwd())
        timer = threading.Timer(SETUP_TIMEOUT, proc.kill)
        timer.start()
        tail: deque[str] = deque(maxlen=40)
        try:
            assert proc.stdin is not None and proc.stdout is not None
            proc.stdin.write(script)
            proc.stdin.close()
            with log_path.open("w", encoding="utf-8") as log_file:
                log_path.chmod(0o600)
                for line in proc.stdout:
                    clean = _scrub(line.rstrip("\n"), token)
                    log_file.write(clean + "\n")
                    if clean.startswith("::stage starting"):
                        self._stage(sid, "starting", "starting the session host")
                    elif not clean.startswith("::stage"):
                        tail.append(clean)
            code = proc.wait()
        finally:
            timer.cancel()
            if proc.poll() is None:
                proc.kill()
        if code != 0:
            text = "\n".join(tail)
            if _busy(text):
                raise ProvisionerError("another SSH connection to the session is open, and "
                                       "a Colab runtime allows only one. Close it and start "
                                       "again", code="ssh_busy")
            raise ProvisionerError(_scrub(f"exit {code}: {_tail(text)}", token))

    def _connect(self, sid: str, token: str) -> None:
        session = self._store.load()
        if session is None or session.id != sid:
            raise _Canceled
        port = int(session.extra.get("port") or _free_port())
        _close_forward()
        log_path = _state_dir() / "forward.log"
        force = False
        for attempt in range(3):
            with log_path.open("w", encoding="utf-8") as log_file:
                log_path.chmod(0o600)
                proc = subprocess.Popen(
                    _ssh(sid, force=force, args=["-N", "-o", "ExitOnForwardFailure=yes",
                                                 "-L", f"127.0.0.1:{port}:127.0.0.1:{HOST_PORT}"]),
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=log_file,
                    cwd=_cli_cwd())
            _FORWARD.update(proc=proc, session=sid)
            self._update(sid, extra={"forward_pid": proc.pid})
            deadline = time.monotonic() + HEALTH_WAIT
            while time.monotonic() < deadline and proc.poll() is None:
                if _CANCEL.is_set():
                    raise _Canceled
                if _healthy(port, token):
                    return
                time.sleep(1.0)
            alive = proc.poll() is None
            _close_forward()
            said = log_path.read_text(encoding="utf-8", errors="replace")
            if alive:
                raise ProvisionerError("the forward is up but the session host does not answer "
                                       f"within {HEALTH_WAIT:.0f} s")
            if _busy(said) and attempt < 2:
                # The connection holding the slot is this app's: the setup that has
                # just exited, or the forward this session recorded.
                force = True
                if _CANCEL.wait(2.0 * (attempt + 1)):
                    raise _Canceled
                continue
            if "already in use" in said.lower():
                port = _free_port()
                _point_app(port)
                self._update(sid, base_url=_base_url(port), extra={"port": port})
                continue
            raise ProvisionerError(_scrub(f"ssh exited: {_tail(said)}", token))
        raise ProvisionerError("the SSH forward could not be opened")

    def _fail(self, sid: str, step: str, exc: ProvisionerError, token: str, fresh: bool) -> None:
        message = _scrub(f"{step} failed: {exc}", token)
        logger.error("Colab session %s: %s", sid, message)
        _close_forward()
        if not fresh:
            self._update(sid, detail=message, extra={"connection": "down", "stage": "ready"})
            return
        session = self._store.load()
        started = session.started_at if session is not None else time.time()
        try:
            self.stop()
        except ProvisionerError as stop_exc:
            self._update(sid, detail=f"{message}. Stopping the session did not complete: "
                                     f"{stop_exc}")
            return
        with _LOCK:
            self._store.save(Session(
                id=sid, provisioner=self.id, state=ERROR, started_at=started,
                detail=f"{message}. The session was stopped, so it is not spending compute "
                       "units.", extra={"stopped": True}))

    # ---- status ---------------------------------------------------------------
    def _refresh(self, session: Session) -> Session:
        listed, usage = _observe()
        mine = listed.get(session.id)
        colab_id = session.extra.get("colab_id")
        now = time.time()
        if mine is None or (colab_id and mine.id != colab_id):
            if session.state == ERROR or (not colab_id and _START_LOCK.locked()):
                return session
            self._clear(session, "no longer exists")
            return Session(id=session.id, provisioner=self.id, state=ERROR,
                           detail="the Colab session no longer exists",
                           started_at=session.started_at, observed_at=now)
        alive = _forward_alive()
        connection = "up" if alive else ("down" if session.state == READY else "")
        extra: dict[str, Any] = {"connection": connection, "rate_unit": RATE_UNIT,
                                 "rate_per_hour": usage.get("rate_per_hour"),
                                 "balance": usage.get("balance"),
                                 "idle_stop_in_s": self._idle_remaining()}
        changes: dict[str, Any] = {"gpu": mine.hardware or session.gpu, "observed_at": now,
                                   "observe_error": ""}
        if (session.state == READY and not alive and session.extra.get("connection") == "up"):
            changes["detail"] = "the SSH forward closed; press Reconnect"
            logger.warning("the SSH forward to Colab session %s closed", session.id)
        if session.state == READY:
            self._ensure_guard()
        return self._update(session.id, extra=extra, **changes) or session

    # ---- idle guard ----------------------------------------------------------
    def _idle_remaining(self) -> float | None:
        minutes = float(settings.colab_idle_stop_minutes or 0)
        if minutes <= 0 or "last_active" not in _IDLE:
            return None
        return round(max(0.0, minutes * 60 - (time.monotonic() - _IDLE["last_active"])), 1)

    def _ensure_guard(self) -> None:
        thread = _GUARD.get("thread")
        if thread is not None and thread.is_alive():
            return
        _IDLE.setdefault("last_active", time.monotonic())
        thread = threading.Thread(target=self._guard, name="colab-idle", daemon=True)
        _GUARD["thread"] = thread
        thread.start()

    def _guard(self) -> None:
        while True:
            time.sleep(IDLE_TICK)
            try:
                if not self.idle_tick(time.monotonic()):
                    return
            except Exception as exc:  # noqa: BLE001 - the guard must outlive one bad check
                logger.warning("Colab idle check failed: %s", exc)

    def idle_tick(self, now: float) -> bool:
        """One idle check. False once there is nothing left to watch."""
        session = self._store.load()
        if session is None or session.provisioner != self.id or session.state in STOP_STATES:
            return False
        minutes = float(settings.colab_idle_stop_minutes or 0)
        if session.state != READY or minutes <= 0:
            return True
        if _remote_busy():
            _IDLE["last_active"] = now
            return True
        last = _IDLE.setdefault("last_active", now)
        if now - last < minutes * 60:
            return True
        reason = (f"Stopped Colab session {session.id} after {minutes:g} min with no remote "
                  "job (COLAB_IDLE_STOP_MINUTES).")
        logger.warning(reason)
        try:
            self.stop()
        except ProvisionerError as exc:
            logger.error("the idle stop of Colab session %s did not complete: %s",
                         session.id, exc)
            return True
        store_mod.note_stop(reason)
        _IDLE.pop("last_active", None)
        return False

    # ---- bookkeeping -----------------------------------------------------------
    def _update(self, sid: str, *, extra: dict[str, Any] | None = None,
                **changes: Any) -> Session | None:
        """Merge into the recorded session; never revive a cleared one, and never move
        one out of a stop state."""
        with _LOCK:
            current = self._store.load()
            if current is None or current.id != sid or current.provisioner != self.id:
                return None
            if current.state in STOP_STATES:
                changes.pop("state", None)
            updated = current.replace(extra={**current.extra, **(extra or {})}, **changes)
            self._store.save(updated)
            return updated

    def _clear(self, session: Session, how: str) -> None:
        with _LOCK:
            current = self._store.load()
            if current is not None and current.id == session.id:
                self._store.clear()
        _close_forward()
        _unpoint_app(session.extra.get("port"))
        logger.info("Colab session %s %s", session.id, how)

    def _record_stop(self, session: Session, exc: ProvisionerError) -> None:
        state = STOP_UNCONFIRMED if exc.uncertain else STOP_FAILED
        detail = ("the stop was not confirmed; the session may still exist"
                  if exc.uncertain else "Colab did not stop the session; it still exists")
        with _LOCK:
            current = self._store.load()
            if current is None or current.id != session.id:
                return
            self._store.save(session.replace(state=state, detail=detail, stop_error=str(exc)))
        logger.error("stopping Colab session %s did not complete (%s): %s",
                     session.id, state, exc)

    def _stop_error(self, session: Session, exc: ProvisionerError) -> ProvisionerError:
        code = "stop_unconfirmed" if exc.uncertain else "stop_failed"
        return ProvisionerError(
            f"Colab session {session.id} was not confirmed stopped, so it may still be "
            f"spending compute units. The session is kept: retry Stop, which lists the "
            f"sessions first. ({exc})", uncertain=exc.uncertain, status=exc.status, code=code)
