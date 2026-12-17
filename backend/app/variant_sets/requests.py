"""Variant Set requests: preview, create, read and wait, as HTTP and MCP send them.

A recipe arrives inline or by saved id, may have its sources replaced, and is
checked against the same lane gates the generate routes apply before anything
is queued. Refusals are HTTP exceptions with the route's status and detail.
"""
from __future__ import annotations

import asyncio
from typing import Any

from fastapi import HTTPException

from . import service, store


def http_error(error: service.VariantSetError) -> HTTPException:
    return HTTPException(status_code=error.status, detail=error.detail)


async def detail(set_id: int, *, items: bool) -> dict[str, Any]:
    """The set, its recipe snapshot and, when asked, every item, reconciled first."""
    if store.get_set(set_id) is None:
        raise HTTPException(status_code=404, detail="variant set not found")
    await service.reconcile_set(set_id)
    row = store.get_set(set_id)
    assert row is not None
    out = {**service.set_view(row), "recipe": row.recipe}
    if items:
        out["items"] = service.item_views(store.items_for_set(set_id))
    return out


async def wait(set_id: int, timeout: float, *, items: bool) -> dict[str, Any]:
    """Return once the set is no longer active, or at `timeout` seconds."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while True:
        row = store.get_set(set_id)
        if row is None:
            raise HTTPException(status_code=404, detail="variant set not found")
        if row.status != store.ACTIVE or loop.time() >= deadline:
            break
        await asyncio.sleep(min(0.5, max(0.0, deadline - loop.time())))
    view = await detail(set_id, items=items)
    return {"set": view, "settled": view["status"] != store.ACTIVE}
