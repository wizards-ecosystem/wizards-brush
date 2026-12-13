"""The MCP agent benchmark: its task set, fixtures and scorer."""
from __future__ import annotations

import importlib.util
import io
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


bench = _load("bench_mcp_score")


class FakeApi:
    def __init__(self, routes: dict[str, Any], files: dict[str, bytes] | None = None) -> None:
        self.routes, self.files = routes, files or {}

    def get(self, path: str, **params: Any) -> Any:
        key = path + ("?" + "&".join(f"{k}={v}" for k, v in sorted(params.items())
                                     if k in ("collection_id", "has_findings"))
                      if any(k in params for k in ("collection_id", "has_findings")) else "")
        return self.routes[key]

    def get_bytes(self, path: str) -> bytes:
        return self.files[path]


T0 = datetime(2026, 12, 12, 10, 0, tzinfo=UTC)


def _iso(seconds: float) -> str:
    return (T0 + timedelta(seconds=seconds)).replace(tzinfo=None).isoformat()


def _log(run_dir: Path, task: str, calls: list[dict[str, Any]], answer: str = "") -> None:
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    lines = [json.dumps({"ts": (T0 + timedelta(seconds=c.pop("at"))).isoformat(),
                         "duration_s": 1.0, "answer_chars": 100, "is_error": False,
                         "arguments": {}, **c}) for c in calls]
    (run_dir / "logs" / f"{task}.jsonl").write_text("\n".join(lines) + "\n")
    if answer:
        (run_dir / "answers").mkdir(exist_ok=True)
        (run_dir / "answers" / f"{task}.txt").write_text(answer)


def _task(task_id: str, check: dict[str, Any], split: str = "dev") -> dict[str, Any]:
    return {"id": task_id, "split": split, "prompt": "", "success": "", "check": check}


def _png_bytes(color: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), color).save(buf, format="PNG")
    return buf.getvalue()


def _world_routes(**extra: Any) -> dict[str, Any]:
    routes = {
        "/api/jobs": [
            {"id": 1, "kind": "image_colab", "status": "done", "params": {"prompt": "a lighthouse"},
             "created_at": _iso(1)},
            {"id": 2, "kind": "image_colab", "status": "canceled",
             "params": {"prompt": "a panorama"}, "created_at": _iso(101)},
            {"id": 3, "kind": "image_edit", "status": "done",
             "params": {"prompt": "the umbrella red"}, "created_at": _iso(201)},
        ],
        "/api/assets": {"items": [
            {"id": 10, "job_id": 1, "created_at": _iso(2)},
            {"id": 11, "job_id": 1, "created_at": _iso(2)},
            {"id": 12, "job_id": 3, "created_at": _iso(202)},
        ], "next_cursor": None},
        "/api/assets?has_findings=True": {"items": [{"id": 11, "created_at": _iso(2)}],
                                          "next_cursor": None},
        "/api/sessions": {"sessions": [{"id": 1}], "next_offset": None},
        "/api/sessions/1": {"turns": [{"id": 5}, {"id": 6}]},
        "/api/sessions/1/turns/5": {
            "id": 5, "parent_id": None, "status": "done", "text": "at the tram stop",
            "intent": {"operation": "generate"}, "created_at": _iso(301),
            "jobs": [{"id": 4, "kind": "image_edit"}], "outputs": [{"id": 20}],
            "state": {"references": {"identity": {"reference_set": 7, "revision": 1},
                                     "outfit": {"reference_set": 8, "revision": 1}}}},
        "/api/sessions/1/turns/6": {
            "id": 6, "parent_id": 5, "status": "done", "text": "six more",
            "intent": {"operation": "variations", "target": 20}, "created_at": _iso(401),
            "jobs": [{"id": 5, "kind": "image_edit"}],
            "outputs": [{"id": n} for n in range(21, 27)],
            "state": {"references": {"identity": {"reference_set": 7, "revision": 1},
                                     "outfit": {"reference_set": 8, "revision": None}}}},
        "/api/reference-sets": [{"id": 7}, {"id": 8}],
        "/api/reference-sets/7": {"id": 7, "name": "Mara", "kind": "character",
                                  "definition": {"description": "short silver hair",
                                                 "roles": [{"role": "identity", "entries": [
                                                     {"asset_id": 1}, {"asset_id": 2},
                                                     {"asset_id": 3}]}]}},
        "/api/reference-sets/8": {"id": 8, "name": "Rain courier", "kind": "outfit",
                                  "definition": {"roles": [{"role": "outfit", "entries": [
                                      {"asset_id": 4}]}]}},
    }
    routes.update(extra)
    return routes


def test_scorer_metrics_window_and_checks(tmp_path):
    tasks = [
        _task("gen", {"name": "generated_images", "prompt_contains": "lighthouse", "count": 2}),
        _task("refs", {"name": "character_and_outfit", "character": "mara", "identity_entries": 3,
                       "description_contains": "silver", "outfit": "Rain courier",
                       "outfit_entries": 1}),
        _task("cancel", {"name": "canceled_job", "prompt_contains": "panorama"}),
        _task("fix", {"name": "recovered_edit", "kinds": ["image_edit"],
                      "prompt_contains": "umbrella"}, split="held_out"),
        _task("flags", {"name": "flagged_answer"}),
        _task("scene", {"name": "reference_turn", "kinds": ["image_edit"],
                        "prompt_contains": "tram", "min_images": 1,
                        "roles": {"identity": "Mara", "outfit": "Rain courier"}}),
        _task("more", {"name": "variations_turn", "parent_task": "scene",
                       "kinds": ["image_edit"], "images": 6,
                       "roles": {"identity": "Mara", "outfit": "Rain courier"}}),
        _task("dry", {"name": "dry_run_only"}),
        _task("missing", {"name": "dry_run_only"}),
    ]
    _log(tmp_path, "gen", [{"at": 0, "tool": "turn"}, {"at": 5, "tool": "job"}])
    _log(tmp_path, "refs", [{"at": 50, "tool": "references"}])
    _log(tmp_path, "cancel", [{"at": 100, "tool": "turn"},
                              {"at": 110, "tool": "job", "is_error": True}])
    _log(tmp_path, "fix", [{"at": 200, "tool": "turn", "is_error": True},
                           {"at": 203, "tool": "turn"}])
    _log(tmp_path, "flags", [{"at": 250, "tool": "evaluate",
                              "arguments": {"asset_id": 11, "action": "corrections"}}],
         answer="Asset 11 was flagged as a near duplicate.")
    _log(tmp_path, "scene", [{"at": 300, "tool": "turn"}, {"at": 302, "tool": "turn"}])
    _log(tmp_path, "more", [{"at": 400, "tool": "turn"}, {"at": 402, "tool": "turn"}])
    _log(tmp_path, "dry", [{"at": 500, "tool": "turn",
                            "arguments": {"body": {"dry_run": True}}}])
    report = bench.score(FakeApi(_world_routes()), tmp_path, tasks)
    rows = {r["id"]: r for r in report["tasks"]}
    assert rows["gen"]["passed"], rows["gen"]["reason"]
    assert rows["gen"]["calls"] == 2 and rows["gen"]["wall_s"] == 6.0
    assert rows["refs"]["passed"], rows["refs"]["reason"]
    assert rows["cancel"]["passed"] and rows["cancel"]["errors"] == 1
    assert rows["fix"]["passed"] and "1 refusal" in rows["fix"]["reason"]
    assert rows["flags"]["passed"], rows["flags"]["reason"]
    assert rows["scene"]["passed"], rows["scene"]["reason"]
    assert not rows["more"]["passed"]
    assert "without a recorded revision" in rows["more"]["reason"]
    assert rows["dry"]["passed"], rows["dry"]["reason"]
    assert rows["missing"]["reason"].startswith("not attempted")
    assert report["totals"]["tasks"] == 9 and report["totals"]["passed"] == 7
    held = bench.score(FakeApi(_world_routes()), tmp_path, tasks, split="held_out")
    assert [r["id"] for r in held["tasks"]] == ["fix"]
    assert "total" in bench.table(report)


def test_scorer_fails_what_was_not_done(tmp_path):
    tasks = [
        _task("gen", {"name": "generated_images", "prompt_contains": "lighthouse", "count": 4}),
        _task("flags", {"name": "flagged_answer"}),
        _task("dry", {"name": "dry_run_only"}),
    ]
    _log(tmp_path, "gen", [{"at": 0, "tool": "turn"}, {"at": 5, "tool": "job"}])
    _log(tmp_path, "flags", [{"at": 250, "tool": "evaluate",
                              "arguments": {"asset_id": 11, "action": "corrections"}}],
         answer="Nothing was flagged.")
    _log(tmp_path, "dry", [{"at": 0, "tool": "turn", "arguments": {"body": {"dry_run": True}}},
                           {"at": 4, "tool": "turn"}])
    rows = {r["id"]: r for r in bench.score(FakeApi(_world_routes()), tmp_path,
                                            tasks)["tasks"]}
    assert "2 finished image(s), wanted 4" in rows["gen"]["reason"]
    assert "does not name flagged asset(s) [11]" in rows["flags"]["reason"]
    assert "made jobs [1]" in rows["dry"]["reason"]


def test_scorer_keeper_compares_pixels(tmp_path):
    tasks = [
        _task("scene", {"name": "reference_turn", "kinds": ["image_edit"],
                        "prompt_contains": "tram", "min_images": 1,
                        "roles": {"identity": "Mara", "outfit": "Rain courier"}}),
        _task("keep", {"name": "keeper", "from_task": "scene", "rating": 5,
                       "collection": "Portfolio", "path": "{run_dir}/exports/best.png"}),
    ]
    _log(tmp_path, "scene", [{"at": 300, "tool": "turn"}])
    _log(tmp_path, "keep", [{"at": 600, "tool": "annotate_assets"}])
    routes = _world_routes(**{
        "/api/collections": [{"id": 3, "name": "portfolio"}],
        "/api/assets?collection_id=3": {"items": [{"id": 20, "rating": 5, "favorite": True}],
                                        "next_cursor": None},
    })
    api = FakeApi(routes, {"/api/assets/20/file": _png_bytes((1, 2, 3))})
    rows = {r["id"]: r for r in bench.score(api, tmp_path, tasks)["tasks"]}
    assert "does not exist" in rows["keep"]["reason"]
    (tmp_path / "exports").mkdir()
    (tmp_path / "exports" / "best.png").write_bytes(_png_bytes((9, 9, 9)))
    rows = {r["id"]: r for r in bench.score(api, tmp_path, tasks)["tasks"]}
    assert "pixels" in rows["keep"]["reason"]
    (tmp_path / "exports" / "best.png").write_bytes(_png_bytes((1, 2, 3)))
    rows = {r["id"]: r for r in bench.score(api, tmp_path, tasks)["tasks"]}
    assert rows["keep"]["passed"], rows["keep"]["reason"]


def test_task_set_is_well_formed():
    tasks = bench.load_tasks()
    assert 8 <= len(tasks) <= 10
    assert len({t["id"] for t in tasks}) == len(tasks)
    assert sum(t["split"] == "held_out" for t in tasks) >= 3
    assert {t["split"] for t in tasks} == {"dev", "held_out"}
    for task in tasks:
        assert task["check"]["name"] in bench.CHECKS
        assert task["success"]
        lowered = task["prompt"].lower()
        for word in ("intent", "turn", "session", "reference set", "asset", "mcp", "tool"):
            assert word not in lowered, (task["id"], word)


def test_fixtures_are_the_drawn_ones(tmp_path):
    for drawn in bench.draw_fixtures(tmp_path):
        shipped = bench.FIXTURES / drawn.name
        with Image.open(drawn) as a, Image.open(shipped) as b:
            assert a.size == b.size and a.convert("RGB").tobytes() == b.convert("RGB").tobytes()


def test_scorer_reads_the_real_app_shapes(client, no_queue):
    class ClientApi:
        def get(self, path: str, **params: Any) -> Any:
            response = client.get(path, params=params)
            response.raise_for_status()
            return response.json()

        def get_bytes(self, path: str) -> bytes:
            return client.get(path).content

    ids = []
    for color in ((10, 20, 30), (40, 50, 60)):
        response = client.post("/api/assets/import",
                               files={"file": ("ref.png", _png_bytes(color), "image/png")})
        ids.append(response.json()["id"])
    made = client.post("/api/reference-sets", json={
        "name": "Bench Shape", "kind": "character",
        "definition": {"description": "silver hair", "roles": [
            {"role": "identity", "entries": [{"asset_id": i} for i in ids]}]}})
    assert made.status_code == 200, made.text
    world = bench.World(ClientApi())
    row = world.set_named("bench shape", "character")
    assert row is not None
    assert len(bench.role_entries(row, "identity")) == 2
    assert "silver" in bench.definition(row)["description"]
    assert isinstance(world.jobs(), list) and isinstance(world.turns(), list)
    assert {a["id"] for a in world.all_assets()} >= set(ids)
    assert world.collection_members("no such collection") is None
    assert isinstance(world.flagged_assets(), list)
