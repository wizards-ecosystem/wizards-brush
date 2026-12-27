"""The operation registry is the one statement of every fact about a job kind."""
from __future__ import annotations

from typing import get_args

from backend.app import operations, queue
from backend.app.generators import registry as generator_registry
from backend.app.models import JobKind
from backend.app.routers import tools
from backend.app.studio import contracts, targets
from backend.app.variant_sets import operations as set_operations


def test_every_kind_has_one_executor_and_every_surface_agrees(client, monkeypatch):
    monkeypatch.setattr(generator_registry.settings, "enable_controlnet", True)
    rows = operations.EXECUTORS
    assert sorted(e.kind for e in rows) == sorted(k.value for k in JobKind if k != JobKind.adapter_train)
    assert len({e.kind for e in rows}) == len(rows)

    for row in rows:
        assert callable(operations.handler(row.kind)), f"{row.kind} has no handler"
        assert queue.lane_for(row.kind) == row.backend
        assert (row.profile is not None) == (row.category == "image"), row.kind

    generators = [e for e in rows if e.generates]
    assert {e.category for e in rows if not e.generates} == {"tool"}
    pairs = [(e.operation, e.backend) for e in generators]
    assert len(set(pairs)) == len(pairs)
    assert {e.operation for e in generators} == set(get_args(contracts.Operation))
    for operation, backend in pairs:
        found = operations.executor_for(operation, backend)
        assert found is not None and (found.operation, found.backend) == (operation, backend)
    assert set(tools.TOOLS) == set(operations.kinds(lambda e: e.category == "tool"))

    specs = {str(s["kind"]): s for s in generator_registry.registry()}
    assert set(specs) <= {e.kind for e in generators}
    for kind, spec in specs.items():
        row = operations.executor(kind)
        assert spec["output"] == row.output
        assert spec["default_device"] == row.backend
    for target in ("local", "remote"):
        offered, kinds = targets._kinds_for(target, specs)
        live = [e for e in generators if e.backend == target and e.kind in specs]
        assert kinds == sorted(e.kind for e in live)
        assert offered == sorted({e.operation for e in live})

    listed = {k["kind"]: k for k in client.get("/api/jobs/kinds").json()}
    for kind, entry in listed.items():
        if kind == "refine":
            continue
        row = operations.executor(kind)
        assert (entry["operation"], entry["backend"], entry["lane"], entry["output"]) == (
            row.operation, row.backend, row.backend, row.output), kind
        assert entry["category"] == ("tool" if row.category == "tool" else "generator")
        assert entry["inputs"]["images"] == {"min": row.inputs.min_images,
                                             "max": row.inputs.max_images,
                                             "asset_kind": row.inputs.image_kind}, kind
        assert entry["inputs"]["mask"] == row.inputs.mask, kind

    assert set(set_operations.OPERATIONS) == set(operations.kinds(lambda e: bool(e.set_note)))
    for kind, op in set_operations.OPERATIONS.items():
        row = operations.executor(kind)
        assert (op.min_sources, op.max_sources, op.mask) == (
            row.inputs.min_images, row.inputs.max_images, row.inputs.mask)
    capabilities = client.get("/api/variant-sets/capabilities").json()["operations"]
    assert {c["kind"]: c["lane"] for c in capabilities} == {
        kind: operations.executor(kind).backend for kind in set_operations.OPERATIONS}
