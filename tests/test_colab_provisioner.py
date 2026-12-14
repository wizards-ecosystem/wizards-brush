"""The Colab provisioner against a fake `colab` CLI and a fake `ssh`.

The fakes are real executables: the provisioner runs them as it runs the real
ones, and the fake forward serves `/api/host/health` on the loopback port it
was asked to forward, with the token the setup script delivered on stdin.
"""
from __future__ import annotations

import json
import shlex
import sys
import tarfile
from pathlib import Path

import httpx
import pytest

from backend.app import provisioners
from backend.app.agent import files as agent_files
from backend.app.config import ROOT, settings
from backend.app.provisioners import ERROR, READY, ProvisionerError, SessionStore
from backend.app.provisioners import colab as colab_mod
from backend.app.provisioners import store as store_mod
from backend.app.remote import client as host_client

pytestmark = pytest.mark.skipif(sys.platform == "win32",
                                reason="the fake colab and ssh are POSIX executables")

FAKE_COLAB = """#!{python}
import json, os, pathlib, shutil, sys
state = pathlib.Path(os.environ["FAKE_COLAB_STATE"])
cfg_path, sessions_path = state / "config.json", state / "sessions.json"
cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {{}}
sessions = json.loads(sessions_path.read_text()) if sessions_path.exists() else {{}}
args = sys.argv[1:]
with open(state / "calls.jsonl", "a") as log:
    log.write(json.dumps({{"tool": "colab", "argv": args, "cwd": os.getcwd()}}) + "\\n")
def flag(name):
    return args[args.index(name) + 1]
cmd = args[0]
if cmd == "new":
    if cfg.get("refuse"):
        print("Allocation refused (precondition failed): no capacity")
        sys.exit(1)
    sessions[flag("-s")] = {{"id": cfg.get("id", "a1b2c3"), "hw": flag("--gpu")}}
    print("Session READY.")
elif cmd == "sessions":
    for name, item in sessions.items():
        print(f"[{{name}}] {{item['id']}} | Hardware: {{item['hw']}} | Running")
elif cmd == "stop":
    if cfg.get("stop_fails"):
        print("Error: backend unavailable")
        sys.exit(1)
    sessions.pop(flag("-s"), None)
    print("Stopped.")
elif cmd == "usage":
    print("Current balance: 87.5 compute units")
    print("Usage rate: 2.7/hr")
    print(f"Active assignments: {{len(sessions)}}")
elif cmd == "upload":
    local = args[3]
    prefix = "//wsl.localhost/" + os.environ.get("WSL_DISTRO_NAME", "")
    if local.startswith(prefix):
        local = local[len(prefix):]
    shutil.copyfile(local, state / "upload.tar.gz")
sessions_path.write_text(json.dumps(sessions))
"""

FAKE_SSH = """#!{python}
import http.server, json, os, pathlib, re, shlex, sys
state = pathlib.Path(os.environ["FAKE_COLAB_STATE"])
args = sys.argv[1:]
with open(state / "calls.jsonl", "a") as log:
    log.write(json.dumps({{"tool": "ssh", "argv": args, "cwd": os.getcwd()}}) + "\\n")
proxy = next(a for a in args if a.startswith("ProxyCommand="))
busy = state / "busy"
if busy.exists() and int(busy.read_text()) > 0:
    busy.write_text(str(int(busy.read_text()) - 1))
    sys.stderr.write("HTTP 429: Already-active SSH session\\n")
    sys.exit(255)
busy.unlink(missing_ok=True)
cfg_path = state / "config.json"
cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {{}}
if args[-2:] == ["bash", "-s"]:
    script = sys.stdin.read()
    (state / "script.sh").write_text(script)
    token = shlex.split(re.search(r"^export API_TOKEN=(.*)$", script, re.M).group(1))[0]
    (state / "token").write_text(token)
    print("::stage installing", flush=True)
    if cfg.get("install_fail"):
        print("uv sync failed reading " + cfg["path"] + " with API_TOKEN=" + token)
        sys.exit(3)
    print("::stage starting")
    print("::stage up")
    sys.exit(0)
port = int(args[args.index("-L") + 1].split(":")[1])
token = (state / "token").read_text()

class Health(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        ok = self.headers.get("X-API-Token") == token and self.path == "/api/host/health"
        body = json.dumps({{"role": "session_host", "build": ""}} if ok else {{}}).encode()
        self.send_response(200 if ok else 401)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def log_message(self, *args):
        pass

http.server.HTTPServer(("127.0.0.1", port), Health).serve_forever()
"""

FAKE_KEYGEN = """#!{python}
import pathlib, sys
key = pathlib.Path(sys.argv[sys.argv.index("-f") + 1])
key.write_text("PRIVATE")
key.with_suffix(".pub").write_text("ssh-ed25519 AAAAfake wizards-brush-colab")
"""


def _script(path: Path, body: str) -> Path:
    path.write_text(body.format(python=sys.executable))
    path.chmod(0o755)
    return path


class Fake:
    def __init__(self, root: Path) -> None:
        self.state = root / "state"
        self.state.mkdir()

    def config(self, **values) -> None:
        (self.state / "config.json").write_text(json.dumps(values))

    def sessions(self, **items) -> None:
        (self.state / "sessions.json").write_text(json.dumps(items))

    def listed(self) -> dict:
        path = self.state / "sessions.json"
        return json.loads(path.read_text()) if path.exists() else {}

    def calls(self, tool: str | None = None) -> list[dict]:
        path = self.state / "calls.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
        return [row for row in rows if tool is None or row["tool"] == tool]

    def colab(self, command: str) -> list[list[str]]:
        return [row["argv"] for row in self.calls("colab") if row["argv"][0] == command]

    def busy(self, attempts: int = 1) -> None:
        (self.state / "busy").write_text(str(attempts))


@pytest.fixture()
def fake(tmp_path, monkeypatch):
    fake = Fake(tmp_path)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    cli = _script(bin_dir / "colab", FAKE_COLAB)
    monkeypatch.setenv("FAKE_COLAB_STATE", str(fake.state))
    monkeypatch.setattr(colab_mod, "SSH", str(_script(bin_dir / "ssh", FAKE_SSH)))
    monkeypatch.setattr(colab_mod, "SSH_KEYGEN", str(_script(bin_dir / "ssh-keygen", FAKE_KEYGEN)))
    state_dir = tmp_path / "runtime"
    state_dir.mkdir()
    monkeypatch.setattr(colab_mod, "_state_dir", lambda: state_dir)
    monkeypatch.setattr(colab_mod, "HEALTH_WAIT", 15.0)
    monkeypatch.setattr(colab_mod, "OBSERVE_TTL", 0.0)
    monkeypatch.setattr(colab_mod.ColabProvisioner, "_ensure_guard", lambda self: None)
    monkeypatch.setattr(colab_mod, "_remote_busy", lambda: False)
    monkeypatch.setattr(settings, "remote_gpu_provisioner", "colab")
    monkeypatch.setattr(settings, "colab_cli", str(cli))
    monkeypatch.setattr(settings, "colab_gpu", "L4")
    monkeypatch.setattr(settings, "colab_high_mem", False)
    monkeypatch.setattr(settings, "colab_session", "brush")
    monkeypatch.setattr(settings, "colab_idle_stop_minutes", 30.0)
    monkeypatch.setattr(settings, "hf_token", "hf_SECRETVALUE")
    saved = settings.load_overrides()
    SessionStore().clear()
    colab_mod._IDLE.clear()
    fake.cli = cli
    fake.runtime = state_dir
    yield fake
    colab_mod._CANCEL.set()
    worker = colab_mod._WORKER.pop("thread", None)
    if worker is not None:
        worker.join(timeout=30)
    colab_mod._close_forward()
    colab_mod._CANCEL.clear()
    host_client.forget()
    colab_mod._IDLE.clear()
    settings.save_overrides(saved)


def _settle():
    worker = colab_mod._WORKER.get("thread")
    if worker is not None:
        worker.join(timeout=60)
        assert not worker.is_alive()


def _ready(fake):
    session = provisioners.get_provisioner().start()
    _settle()
    return session


def test_colab_is_a_registered_provisioner(fake):
    provisioner = provisioners.get_provisioner()
    assert provisioner.id == "colab" and provisioner.configured()
    assert "colab" in provisioners.available()


def test_colab_precision_is_independent_of_client(monkeypatch):
    monkeypatch.setattr(settings, "local_quant", "4bit")
    monkeypatch.setattr(settings, "colab_quant", "none")
    assert colab_mod._host_env("test")["LOCAL_QUANT"] == "none"
    assert settings.local_quant == "4bit"


def test_start_ships_this_tree_and_connects_through_the_forward(fake):
    first = provisioners.get_provisioner().start()
    assert first.id == "brush" and first.gpu == "L4"
    assert first.extra["colab_id"] == "a1b2c3"
    _settle()

    session = provisioners.get_provisioner().status()
    assert session is not None and session.state == READY
    assert session.extra["connection"] == "up"
    assert session.extra["rate_per_hour"] == 2.7 and session.extra["balance"] == 87.5
    assert fake.colab("new") == [["new", "-s", "brush", "--gpu", "L4"]]

    token = (fake.state / "token").read_text()
    overrides = settings.load_overrides()
    assert overrides["remote_gpu_base_url"] == session.base_url
    assert overrides["remote_gpu_shared_secret"] == token and len(token) == 64
    answer = httpx.get(f"{session.base_url}/api/host/health", headers={"X-API-Token": token})
    assert answer.status_code == 200 and answer.json()["role"] == "session_host"

    # The token travels on the setup connection's stdin, never on a command line.
    assert all(token not in json.dumps(row["argv"]) for row in fake.calls())
    script = (fake.state / "script.sh").read_text()
    assert "export SESSION_HOST=true" in script and "export WARM_UP=false" in script
    for key, value in colab_mod.host_config.deploy_env().items():
        assert f"export {key}={shlex.quote(value)}" in script

    with tarfile.open(fake.state / "upload.tar.gz") as archive:
        names = set(archive.getnames())
    assert {"backend/app/version.py", "uv.lock", "pyproject.toml"} <= names
    assert not any(name == ".env" or name.startswith((".git/", "output/", ".venv/"))
                   for name in names)
    key = fake.runtime / "id_ed25519"
    assert key.stat().st_mode & 0o777 == 0o600


def test_allocation_refused_says_so_and_leaves_nothing(fake):
    fake.config(refuse=True)
    with pytest.raises(ProvisionerError) as excinfo:
        provisioners.get_provisioner().start()
    assert excinfo.value.code == "allocation_refused"
    assert "Allocation refused" in str(excinfo.value) and "COLAB_GPU=" in str(excinfo.value)
    assert SessionStore().load() is None
    assert "remote_gpu_base_url" not in settings.load_overrides()


def test_a_session_name_this_app_did_not_start_is_refused(fake):
    fake.sessions(brush={"id": "someone-else", "hw": "A100"})
    with pytest.raises(ProvisionerError) as excinfo:
        provisioners.get_provisioner().start()
    assert excinfo.value.code == "session_exists"
    assert "colab stop -s brush" in str(excinfo.value)
    assert fake.colab("new") == [] and fake.colab("stop") == []


def test_install_failure_is_named_redacted_and_stops_the_session(fake):
    fake.config(install_fail=True, path=str(ROOT / "uv.lock"))
    _ready(fake)
    token = (fake.state / "token").read_text()
    session = provisioners.get_provisioner().status()
    assert session is not None and session.state == ERROR
    assert session.detail.startswith("Installing failed: exit 3")
    assert "uv sync failed" in session.detail
    assert token not in session.detail and str(ROOT) not in session.detail
    assert "not spending compute units" in session.detail
    assert fake.colab("stop") == [["stop", "-s", "brush"]] and fake.listed() == {}
    assert token not in (fake.runtime / "setup.log").read_text()
    # A failed start can be started again.
    fake.config()
    _ready(fake)
    assert provisioners.get_provisioner().status().state == READY


@pytest.mark.parametrize("busy_attempts", [1, 2])
def test_forward_death_is_reported_and_start_reconnects(fake, busy_attempts):
    _ready(fake)
    colab_mod._FORWARD["proc"].kill()
    colab_mod._FORWARD["proc"].wait()
    session = provisioners.get_provisioner().status()
    assert session.extra["connection"] == "down" and "Reconnect" in session.detail

    fake.busy(busy_attempts)
    provisioners.get_provisioner().start()
    _settle()
    session = provisioners.get_provisioner().status()
    assert session.state == READY and session.extra["connection"] == "up"
    assert len(fake.colab("new")) == 1
    forwards = [row["argv"] for row in fake.calls("ssh") if "-N" in row["argv"]]
    proxies = [next(a for a in argv if a.startswith("ProxyCommand=")) for argv in forwards]
    assert "--force" not in proxies[0] and "--force" in proxies[-1]
    assert len(forwards) == busy_attempts + 2


def test_stop_is_idempotent_and_only_stops_the_session_it_started(fake):
    _ready(fake)
    provisioner = provisioners.get_provisioner()
    provisioner.stop()
    assert fake.colab("stop") == [["stop", "-s", "brush"]]
    assert SessionStore().load() is None and not colab_mod._forward_alive()
    assert "remote_gpu_base_url" not in settings.load_overrides()
    provisioner.stop()
    assert len(fake.colab("stop")) == 1

    _ready(fake)
    fake.sessions(brush={"id": "replaced-elsewhere", "hw": "T4"})
    provisioners.get_provisioner().stop()
    assert len(fake.colab("stop")) == 1 and "brush" in fake.listed()
    assert not any("--all" in argv for argv in fake.colab("stop"))


def test_a_refused_stop_keeps_the_session(fake):
    _ready(fake)
    fake.config(stop_fails=True)
    with pytest.raises(ProvisionerError) as excinfo:
        provisioners.get_provisioner().stop()
    assert excinfo.value.code == "stop_failed"
    kept = SessionStore().load()
    assert kept is not None and kept.unresolved_stop
    with pytest.raises(ProvisionerError) as again:
        provisioners.get_provisioner().start()
    assert again.value.code == "stop_unresolved"


def test_idle_session_is_stopped_and_says_so(fake, monkeypatch):
    _ready(fake)
    provisioner = provisioners.get_provisioner()
    monkeypatch.setattr(settings, "colab_idle_stop_minutes", 1.0)
    now = colab_mod._IDLE["last_active"]
    monkeypatch.setattr(colab_mod, "_remote_busy", lambda: True)
    assert provisioner.idle_tick(now + 120)
    assert fake.colab("stop") == []
    monkeypatch.setattr(colab_mod, "_remote_busy", lambda: False)
    assert provisioner.idle_tick(now + 150)
    assert not provisioner.idle_tick(now + 181)
    assert fake.colab("stop") == [["stop", "-s", "brush"]]
    assert "after 1 min with no remote job" in store_mod.last_stop()

    monkeypatch.setattr(settings, "colab_idle_stop_minutes", 0.0)
    _ready(fake)
    assert store_mod.last_stop() == ""
    assert provisioner.idle_tick(colab_mod._IDLE["last_active"] + 10**6)
    assert len(fake.colab("stop")) == 1


def test_windows_cli_under_wsl_gets_windows_paths_and_cwd(fake, monkeypatch, tmp_path):
    exe_dir = tmp_path / "Scripts"
    exe_dir.mkdir()
    exe = exe_dir / "colab.exe"
    exe.write_bytes(fake.cli.read_bytes())
    exe.chmod(0o755)
    monkeypatch.setattr(settings, "colab_cli", str(exe))
    monkeypatch.setattr(agent_files, "under_wsl", lambda: True)
    monkeypatch.setenv("WSL_DISTRO_NAME", "TestDistro")
    _ready(fake)
    assert provisioners.get_provisioner().status().state == READY

    unc = "//wsl.localhost/TestDistro"
    upload = fake.colab("upload")[0]
    assert upload[3] == f"{unc}{fake.runtime}/wizards-brush-src.tar.gz"
    assert all(row["cwd"] == str(exe_dir) for row in fake.calls("colab"))
    proxy = next(a for a in fake.calls("ssh")[0]["argv"] if a.startswith("ProxyCommand="))
    assert f"-i {unc}{fake.runtime}/id_ed25519.pub" in proxy
    assert agent_files.windows_path(Path("/mnt/c/Users/someone/key.pub")) == "C:/Users/someone/key.pub"


def test_session_view_reports_the_rate_in_compute_units(fake, client):
    _ready(fake)
    view = client.get("/api/remote-gpu/session").json()
    assert view["provisioner"] == "colab" and view["running"]
    assert view["rate_per_hour"] == 2.7 and view["rate_unit"] == "compute units"
    assert view["hourly_usd"] is None and view["cost_estimate_usd"] is None
    assert view["balance"] == 87.5 and view["connection"] == "up"
    stopped = client.delete("/api/remote-gpu/session").json()
    assert stopped["running"] is False
