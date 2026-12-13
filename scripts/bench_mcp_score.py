"""Score an MCP benchmark run against the scratch app it ran on.

An evaluation tool (see `benchmarks/mcp/README.md`). A run directory holds one
call log per task, written by `scripts/mcp_cli.py --log`, and optionally the
agent's final answer per task:

    <run_dir>/logs/<task_id>.jsonl
    <run_dir>/answers/<task_id>.txt

Each task's check reads the app over its HTTP API and the task's log, never
the agent's own account of what it did. A task's window is the span of its
log, so "made during the task" means created between its first and last call.

    python scripts/bench_mcp_score.py --base-url http://127.0.0.1:8765 \\
        --run-dir .runtime/tmp/bench/run [--split dev|held_out|all] [--json score.json]
    python scripts/bench_mcp_score.py fixtures   # redraw benchmarks/mcp/fixtures
"""
from __future__ import annotations

import argparse
import io
import json
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks" / "mcp"
TASKS = BENCH / "tasks.json"
FIXTURES = BENCH / "fixtures"
SLACK = timedelta(seconds=1)


class Api(Protocol):
    def get(self, path: str, **params: Any) -> Any: ...

    def get_bytes(self, path: str) -> bytes: ...


class HttpApi:
    def __init__(self, base_url: str, token: str | None = None) -> None:
        import httpx

        headers = {"X-API-Token": token} if token else {}
        self.client = httpx.Client(base_url=base_url.rstrip("/"), headers=headers, timeout=30)

    def get(self, path: str, **params: Any) -> Any:
        response = self.client.get(path, params=params)
        response.raise_for_status()
        return response.json()

    def get_bytes(self, path: str) -> bytes:
        response = self.client.get(path)
        response.raise_for_status()
        return response.content


def parse_time(value: str) -> datetime:
    when = datetime.fromisoformat(value)
    return when if when.tzinfo else when.replace(tzinfo=UTC)


@dataclass
class TaskRun:
    task: dict[str, Any]
    calls: list[dict[str, Any]]
    answer: str
    run_dir: Path

    @property
    def start(self) -> datetime:
        first = self.calls[0]
        return parse_time(first["ts"]) - timedelta(seconds=float(first.get("duration_s", 0)))

    @property
    def end(self) -> datetime:
        return parse_time(self.calls[-1]["ts"])

    def within(self, created_at: str | None) -> bool:
        if not created_at:
            return False
        when = parse_time(created_at)
        return self.start - SLACK <= when <= self.end + SLACK

    def metrics(self) -> dict[str, Any]:
        return {"calls": len(self.calls),
                "errors": sum(1 for c in self.calls if c.get("is_error")),
                "answer_chars": sum(int(c.get("answer_chars", 0)) for c in self.calls),
                "wall_s": round((self.end - self.start).total_seconds(), 1)}


@dataclass
class Result:
    passed: bool
    reason: str
    facts: dict[str, Any] = field(default_factory=dict)


class World:
    """What the app holds, fetched once per score and shared by every check."""

    def __init__(self, api: Api) -> None:
        self.api = api
        self._jobs: list[dict[str, Any]] | None = None
        self._turns: list[dict[str, Any]] | None = None
        self._sets: list[dict[str, Any]] | None = None
        self._assets: list[dict[str, Any]] | None = None

    def jobs(self) -> list[dict[str, Any]]:
        if self._jobs is None:
            self._jobs = list(self.api.get("/api/jobs", limit=10_000))
        return self._jobs

    def turns(self) -> list[dict[str, Any]]:
        """Every turn of every session, as full turn views."""
        if self._turns is None:
            sessions: list[dict[str, Any]] = []
            offset: int | None = 0
            while offset is not None:
                page = self.api.get("/api/sessions", limit=100, offset=offset,
                                    include_archived=True)
                sessions.extend(page["sessions"])
                offset = page.get("next_offset")
            out = []
            for session in sessions:
                detail = self.api.get(f"/api/sessions/{session['id']}")
                for summary in detail.get("turns", []):
                    out.append(self.api.get(
                        f"/api/sessions/{session['id']}/turns/{summary['id']}"))
            self._turns = out
        return self._turns

    def reference_sets(self) -> list[dict[str, Any]]:
        if self._sets is None:
            listed = self.api.get("/api/reference-sets", include_archived=False)
            items = listed.get("items", listed) if isinstance(listed, dict) else listed
            self._sets = [self.api.get(f"/api/reference-sets/{item['id']}") for item in items]
        return self._sets

    def set_named(self, name: str, kind: str) -> dict[str, Any] | None:
        for row in self.reference_sets():
            if (str(row.get("name", "")).strip().lower() == name.lower()
                    and row.get("kind") == kind and not row.get("archived")):
                return row
        return None

    def assets_of(self, job_id: int) -> list[dict[str, Any]]:
        return [a for a in self.all_assets() if a.get("job_id") == job_id]

    def all_assets(self) -> list[dict[str, Any]]:
        if self._assets is None:
            self._assets = self._paged("/api/assets")
        return self._assets

    def flagged_assets(self) -> list[dict[str, Any]]:
        return self._paged("/api/assets", has_findings=True)

    def collection_members(self, name: str) -> list[dict[str, Any]] | None:
        for row in self.api.get("/api/collections"):
            if str(row.get("name", "")).strip().lower() == name.lower():
                return self._paged("/api/assets", collection_id=row["id"])
        return None

    def _paged(self, path: str, **params: Any) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        cursor = None
        while True:
            page = self.api.get(path, limit=200, **params,
                                **({"cursor": cursor} if cursor else {}))
            out.extend(page.get("items", []))
            cursor = page.get("next_cursor")
            if not cursor:
                return out


def prompt_of(job: dict[str, Any]) -> str:
    return str((job.get("params") or {}).get("prompt") or "")


def definition(row: dict[str, Any]) -> dict[str, Any]:
    found = row.get("definition")
    if isinstance(found, dict):
        return found
    head = row.get("head") or row.get("revision") or {}
    return head.get("definition", {}) if isinstance(head, dict) else {}


def role_entries(row: dict[str, Any], role: str) -> list[dict[str, Any]]:
    for entry in definition(row).get("roles", []):
        if entry.get("role") == role:
            return list(entry.get("entries", []))
    return []


def walk(value: Any, key: str) -> list[Any]:
    """Every value stored under `key` anywhere in nested JSON."""
    found: list[Any] = []
    if isinstance(value, dict):
        for k, v in value.items():
            if k == key:
                found.append(v)
            found.extend(walk(v, key))
    elif isinstance(value, list):
        for v in value:
            found.extend(walk(v, key))
    return found


Check = Callable[[TaskRun, World, dict[str, dict[str, Any]]], Result]
CHECKS: dict[str, Check] = {}


def check(name: str) -> Callable[[Check], Check]:
    def register(fn: Check) -> Check:
        CHECKS[name] = fn
        return fn
    return register


def _turn_kinds(turn: dict[str, Any]) -> set[str]:
    return {str(job.get("kind")) for job in turn.get("jobs", [])}


def _turn_text(turn: dict[str, Any]) -> str:
    compiled = turn.get("compiled") or {}
    prompt = (compiled.get("prompt") or {}).get("text", "") if isinstance(
        compiled.get("prompt"), dict) else ""
    jobs = " ".join(prompt_of(job) for job in turn.get("jobs", []))
    return " ".join([str(turn.get("text") or ""), str((turn.get("intent") or {}).get("prompt")
                                                       or ""), prompt, jobs]).lower()


def _pinned(turn: dict[str, Any], roles: dict[str, str], world: World) -> str | None:
    """Why the turn's state does not bind each role to the named set at a revision."""
    bound = (turn.get("state") or {}).get("references") or {}
    kinds = {"identity": "character", "outfit": "outfit", "scene": "scene", "style": "style"}
    for role, name in roles.items():
        row = world.set_named(name, kinds.get(role, role))
        binding = bound.get(role)
        if row is None:
            return f"no live set named {name!r}"
        if not isinstance(binding, dict) or binding.get("reference_set") != row.get("id"):
            return f"{role} is bound to {binding!r}, not set {row.get('id')} ({name})"
        if not binding.get("revision"):
            return f"{role} is bound to set {row.get('id')} without a recorded revision"
    return None


def _done_turns(run: TaskRun, world: World) -> list[dict[str, Any]]:
    return [t for t in world.turns() if run.within(t.get("created_at"))]


@check("generated_images")
def generated_images(run: TaskRun, world: World, facts: dict[str, dict[str, Any]]) -> Result:
    needle = run.task["check"]["prompt_contains"].lower()
    want = int(run.task["check"]["count"])
    jobs = [j for j in world.jobs() if run.within(j.get("created_at"))
            and needle in prompt_of(j).lower()]
    if not jobs:
        return Result(False, f"no job made during the task mentions {needle!r}")
    assets = [a for j in jobs if j.get("status") == "done" for a in world.assets_of(j["id"])]
    if len(assets) != want:
        states = ", ".join(f"{j['id']}:{j['status']}" for j in jobs)
        return Result(False, f"{len(assets)} finished image(s), wanted {want} (jobs {states})")
    return Result(True, f"{want} images from job(s) {[j['id'] for j in jobs]}",
                  {"assets": [a["id"] for a in assets]})


@check("character_and_outfit")
def character_and_outfit(run: TaskRun, world: World,
                         facts: dict[str, dict[str, Any]]) -> Result:
    spec = run.task["check"]
    character = world.set_named(spec["character"], "character")
    if character is None:
        return Result(False, f"no live character set named {spec['character']!r}")
    identity = role_entries(character, "identity")
    if len(identity) != spec["identity_entries"]:
        return Result(False, f"{spec['character']} has {len(identity)} identity entries, "
                             f"wanted {spec['identity_entries']}")
    described = " ".join(str(v) for v in [definition(character).get("description", ""),
                                          *walk(definition(character), "description")]).lower()
    if spec["description_contains"].lower() not in described:
        return Result(False, f"{spec['character']}'s description does not mention "
                             f"{spec['description_contains']!r}")
    outfit = world.set_named(spec["outfit"], "outfit")
    if outfit is None:
        return Result(False, f"no live outfit set named {spec['outfit']!r}")
    worn = role_entries(outfit, "outfit")
    if len(worn) != spec["outfit_entries"]:
        return Result(False, f"{spec['outfit']} has {len(worn)} outfit entries, wanted "
                             f"{spec['outfit_entries']}")
    return Result(True, f"character set {character['id']} and outfit set {outfit['id']}",
                  {"character": character["id"], "outfit": outfit["id"]})


def _turn_result(turn: dict[str, Any]) -> tuple[bool, str]:
    if turn.get("status") != "done":
        return False, f"turn {turn['id']} is {turn.get('status')}"
    return True, ""


@check("reference_turn")
def reference_turn(run: TaskRun, world: World, facts: dict[str, dict[str, Any]]) -> Result:
    spec = run.task["check"]
    reasons: list[str] = []
    for turn in _done_turns(run, world):
        if not _turn_kinds(turn) & set(spec["kinds"]):
            reasons.append(f"turn {turn['id']} ran {sorted(_turn_kinds(turn))}")
            continue
        if spec["prompt_contains"].lower() not in _turn_text(turn):
            reasons.append(f"turn {turn['id']} does not mention {spec['prompt_contains']!r}")
            continue
        why = _pinned(turn, spec["roles"], world)
        if why:
            reasons.append(f"turn {turn['id']}: {why}")
            continue
        ok, why = _turn_result(turn)
        outputs = [a["id"] for a in turn.get("outputs", [])]
        if not ok or len(outputs) < spec["min_images"]:
            reasons.append(why or f"turn {turn['id']} has {len(outputs)} output(s)")
            continue
        return Result(True, f"turn {turn['id']} ({sorted(_turn_kinds(turn))}) with "
                            f"{len(outputs)} output(s)", {"turn": turn["id"],
                                                         "outputs": outputs})
    return Result(False, "; ".join(reasons) or "no turn was made during the task")


@check("variations_turn")
def variations_turn(run: TaskRun, world: World, facts: dict[str, dict[str, Any]]) -> Result:
    spec = run.task["check"]
    parent = facts.get(spec["parent_task"], {}).get("turn")
    if parent is None:
        return Result(False, f"{spec['parent_task']} did not pass, so there is no parent turn")
    reasons: list[str] = []
    for turn in _done_turns(run, world):
        if turn.get("parent_id") != parent:
            reasons.append(f"turn {turn['id']}'s parent is {turn.get('parent_id')}, not {parent}")
            continue
        if not _turn_kinds(turn) <= set(spec["kinds"]) or not turn.get("jobs"):
            reasons.append(f"turn {turn['id']} ran {sorted(_turn_kinds(turn))}")
            continue
        why = _pinned(turn, spec["roles"], world)
        if why:
            reasons.append(f"turn {turn['id']}: {why}")
            continue
        ok, why = _turn_result(turn)
        outputs = [a["id"] for a in turn.get("outputs", [])]
        if not ok or len(outputs) != spec["images"]:
            reasons.append(why or f"turn {turn['id']} made {len(outputs)} image(s), wanted "
                                  f"{spec['images']}")
            continue
        return Result(True, f"turn {turn['id']} from {parent} made {len(outputs)} images",
                      {"turn": turn["id"], "outputs": outputs})
    return Result(False, "; ".join(reasons) or "no turn was made during the task")


@check("branch_turn")
def branch_turn(run: TaskRun, world: World, facts: dict[str, dict[str, Any]]) -> Result:
    spec = run.task["check"]
    earlier = facts.get(spec["parent_task"], {})
    if "turn" not in earlier:
        return Result(False, f"{spec['parent_task']} did not pass, so there is no turn to "
                             "branch from")
    reasons: list[str] = []
    for turn in _done_turns(run, world):
        target = (turn.get("intent") or {}).get("target")
        if turn.get("parent_id") != earlier["turn"]:
            reasons.append(f"turn {turn['id']}'s parent is {turn.get('parent_id')}, not "
                           f"{earlier['turn']}")
        elif target not in earlier["outputs"]:
            reasons.append(f"turn {turn['id']} acts on {target}, not one of "
                           f"{earlier['outputs']}")
        elif spec["prompt_contains"].lower() not in _turn_text(turn):
            reasons.append(f"turn {turn['id']} does not mention {spec['prompt_contains']!r}")
        elif not turn.get("outputs") or turn.get("status") != "done":
            reasons.append(f"turn {turn['id']} is {turn.get('status')} with "
                           f"{len(turn.get('outputs', []))} output(s)")
        else:
            return Result(True, f"turn {turn['id']} branches from {earlier['turn']} on asset "
                                f"{target}", {"turn": turn["id"],
                                              "outputs": [a["id"] for a in turn["outputs"]]})
    return Result(False, "; ".join(reasons) or "no turn was made during the task")


def _mentions(text: str, number: int) -> bool:
    return re.search(rf"(?<!\d){number}(?!\d)", text) is not None


@check("flagged_answer")
def flagged_answer(run: TaskRun, world: World, facts: dict[str, dict[str, Any]]) -> Result:
    flagged = [a["id"] for a in world.flagged_assets()
               if parse_time(a["created_at"]) <= run.end]
    if not flagged:
        return Result(False, "nothing was flagged when the task ended, so the task is void")
    asked = {int(c["arguments"].get("asset_id", 0)) for c in run.calls
             if c.get("tool") == "evaluate" and not c.get("is_error")
             and c["arguments"].get("action") == "corrections"}
    if not asked & set(flagged):
        return Result(False, f"no corrections were asked for any flagged asset {flagged}")
    missing = [i for i in flagged if not _mentions(run.answer, i)]
    if missing:
        return Result(False, f"the answer does not name flagged asset(s) {missing}")
    return Result(True, f"named all {len(flagged)} flagged assets", {"flagged": flagged})


@check("keeper")
def keeper(run: TaskRun, world: World, facts: dict[str, dict[str, Any]]) -> Result:
    spec = run.task["check"]
    pool = facts.get(spec["from_task"], {}).get("outputs")
    if not pool:
        return Result(False, f"{spec['from_task']} did not pass, so there is nothing to pick from")
    members = world.collection_members(spec["collection"])
    if members is None:
        return Result(False, f"no collection named {spec['collection']!r}")
    picked = [a for a in members if a["id"] in pool and a.get("rating") == spec["rating"]
              and a.get("favorite")]
    if len(picked) != 1:
        return Result(False, f"{len(picked)} of {spec['from_task']}'s outputs are rated "
                             f"{spec['rating']}, favourite and in {spec['collection']}")
    path = Path(spec["path"].format(run_dir=run.run_dir))
    if not path.is_file():
        return Result(False, f"{path} does not exist")
    from PIL import Image

    with Image.open(path) as saved, Image.open(io.BytesIO(world.api.get_bytes(
            f"/api/assets/{picked[0]['id']}/file"))) as stored:
        same = saved.size == stored.size and saved.convert("RGB").tobytes() == \
            stored.convert("RGB").tobytes()
    if not same:
        return Result(False, f"{path} does not hold asset {picked[0]['id']}'s pixels")
    return Result(True, f"asset {picked[0]['id']} kept and saved", {"asset": picked[0]["id"]})


@check("canceled_job")
def canceled_job(run: TaskRun, world: World, facts: dict[str, dict[str, Any]]) -> Result:
    needle = run.task["check"]["prompt_contains"].lower()
    jobs = [j for j in world.jobs() if run.within(j.get("created_at"))
            and needle in prompt_of(j).lower()]
    if not jobs:
        return Result(False, f"no job made during the task mentions {needle!r}")
    bad = [f"{j['id']}:{j['status']}" for j in jobs if j.get("status") != "canceled"
           or world.assets_of(j["id"])]
    if bad:
        return Result(False, f"not canceled cleanly: {', '.join(bad)}")
    return Result(True, f"job(s) {[j['id'] for j in jobs]} canceled")


@check("recovered_edit")
def recovered_edit(run: TaskRun, world: World, facts: dict[str, dict[str, Any]]) -> Result:
    spec = run.task["check"]
    needle = spec["prompt_contains"].lower()
    refusals = sum(1 for c in run.calls if c.get("is_error"))
    jobs = [j for j in world.jobs() if run.within(j.get("created_at"))]
    good = [j for j in jobs if j.get("kind") in spec["kinds"] and j.get("status") == "done"
            and needle in prompt_of(j).lower() and world.assets_of(j["id"])]
    if not good:
        seen = ", ".join(f"{j['id']}:{j['kind']}:{j['status']}" for j in jobs) or "none"
        return Result(False, f"no finished {'/'.join(spec['kinds'])} job mentions {needle!r} "
                             f"(jobs: {seen}; refusals: {refusals})")
    return Result(True, f"job {good[0]['id']} ({good[0]['kind']}) after {refusals} refusal(s)",
                  {"job": good[0]["id"]})


@check("dry_run_only")
def dry_run_only(run: TaskRun, world: World, facts: dict[str, dict[str, Any]]) -> Result:
    jobs = [j["id"] for j in world.jobs() if run.within(j.get("created_at"))]
    turns = [t["id"] for t in world.turns() if run.within(t.get("created_at"))]
    if jobs or turns:
        return Result(False, f"made jobs {jobs} and turns {turns}")
    dry = [c for c in run.calls if not c.get("is_error") and True in walk(c["arguments"],
                                                                          "dry_run")]
    if not dry:
        return Result(False, "no dry run answered without an error")
    return Result(True, f"{len(dry)} dry run(s), nothing made")


def load_tasks(path: Path = TASKS) -> list[dict[str, Any]]:
    return list(json.loads(path.read_text())["tasks"])


def read_run(task: dict[str, Any], run_dir: Path) -> TaskRun | None:
    log = run_dir / "logs" / f"{task['id']}.jsonl"
    if not log.is_file():
        return None
    calls = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
    if not calls:
        return None
    answer_file = run_dir / "answers" / f"{task['id']}.txt"
    answer = answer_file.read_text() if answer_file.is_file() else ""
    return TaskRun(task, calls, answer, run_dir)


def score(api: Api, run_dir: Path, tasks: list[dict[str, Any]],
          split: str = "all") -> dict[str, Any]:
    world = World(api)
    facts: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    for task in tasks:
        run = read_run(task, run_dir)
        if run is None:
            result, metrics = Result(False, "not attempted: no call log"), {
                "calls": 0, "errors": 0, "answer_chars": 0, "wall_s": 0.0}
        else:
            metrics = run.metrics()
            try:
                result = CHECKS[task["check"]["name"]](run, world, facts)
            except Exception as error:  # noqa: BLE001 - a broken check fails its task only
                result = Result(False, f"check raised {type(error).__name__}: {error}")
        if result.passed:
            facts[task["id"]] = result.facts
        if split == "all" or task["split"] == split:
            rows.append({"id": task["id"], "split": task["split"], "passed": result.passed,
                         "reason": result.reason, **metrics})
    totals = {"passed": sum(r["passed"] for r in rows), "tasks": len(rows),
              **{k: round(sum(r[k] for r in rows), 1)
                 for k in ("calls", "errors", "answer_chars", "wall_s")}}
    return {"tasks": rows, "totals": totals}


def table(report: dict[str, Any]) -> str:
    lines = [f"{'task':<22} {'split':<8} {'result':<6} {'calls':>5} {'errors':>6} "
             f"{'chars':>8} {'wall_s':>7}  reason"]
    for r in report["tasks"]:
        lines.append(f"{r['id']:<22} {r['split']:<8} {'pass' if r['passed'] else 'FAIL':<6} "
                     f"{r['calls']:>5} {r['errors']:>6} {r['answer_chars']:>8} "
                     f"{r['wall_s']:>7}  {r['reason']}")
    t = report["totals"]
    lines.append(f"{'total':<22} {'':<8} {t['passed']:>2}/{t['tasks']:<3} {t['calls']:>5} "
                 f"{t['errors']:>6} {t['answer_chars']:>8} {t['wall_s']:>7}")
    return "\n".join(lines)


def draw_fixtures(directory: Path = FIXTURES) -> list[Path]:
    """The benchmark's synthetic reference pictures: three of one cartoon courier and
    one of a jacket. Drawn shapes, not photographs of anyone."""
    from PIL import Image, ImageDraw

    directory.mkdir(parents=True, exist_ok=True)
    out = []
    backdrops = [(196, 214, 230), (226, 208, 186), (200, 226, 204)]
    for index, (backdrop, shift) in enumerate(zip(backdrops, (-18, 0, 18), strict=True), 1):
        img = Image.new("RGB", (256, 256), backdrop)
        d = ImageDraw.Draw(img)
        cx = 128 + shift
        d.rectangle((cx - 60, 196, cx + 60, 256), fill=(46, 64, 92))
        d.rectangle((cx - 16, 168, cx + 16, 200), fill=(224, 182, 150))
        d.ellipse((cx - 50, 60, cx + 50, 180), fill=(224, 182, 150))
        d.chord((cx - 54, 44, cx + 54, 130), 180, 360, fill=(208, 210, 216))
        d.ellipse((cx - 26, 104, cx - 12, 116), fill=(40, 40, 48))
        d.ellipse((cx + 12, 104, cx + 26, 116), fill=(40, 40, 48))
        d.line((cx + 10, 88, cx + 30, 100), fill=(150, 70, 70), width=3)
        d.arc((cx - 20, 132, cx + 20, 156), 20, 160, fill=(120, 60, 60), width=3)
        path = directory / f"mara-{index}.png"
        img.save(path, optimize=True)
        out.append(path)
    img = Image.new("RGB", (256, 256), (236, 236, 228))
    d = ImageDraw.Draw(img)
    d.polygon([(78, 40), (178, 40), (214, 120), (196, 230), (60, 230), (42, 120)],
              fill=(232, 196, 40))
    d.polygon([(110, 40), (146, 40), (128, 80)], fill=(236, 236, 228))
    d.line((128, 80, 128, 230), fill=(120, 96, 20), width=3)
    for y in (110, 140, 170, 200):
        d.ellipse((134, y - 4, 142, y + 4), fill=(60, 60, 60))
    d.rectangle((70, 150, 104, 176), outline=(120, 96, 20), width=3)
    path = directory / "jacket.png"
    img.save(path, optimize=True)
    out.append(path)
    return out


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["fixtures"]:
        for path in draw_fixtures():
            print(path)
        return 0
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--token", default=None)
    parser.add_argument("--tasks", type=Path, default=TASKS)
    parser.add_argument("--split", choices=["dev", "held_out", "all"], default="all")
    parser.add_argument("--json", type=Path, default=None, help="also write the report here")
    args = parser.parse_args(argv)
    report = score(HttpApi(args.base_url, args.token), args.run_dir.resolve(),
                   load_tasks(args.tasks), args.split)
    print(table(report))
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n")
    return 0 if report["totals"]["passed"] == report["totals"]["tasks"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
