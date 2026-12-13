"""Which existing operations a Variant Set may drive, and how.

A set never has an image-generation path of its own. Each operation here is an
existing job kind with its existing registered handler, and a child's params
are built by the same function the generate route uses (``images.build_params``)
— so a child is indistinguishable from a job someone queued by hand, and lanes,
model affinity, rerun, restart and asset replay treat it exactly the same.

The executors a set may drive are the ones with a `set_note` in
`app/operations.py`, which also says how many source images each consumes and
whether it needs a mask, and so whether a later stage can feed it the previous
stage's output. Controls, their options and their defaults come from the
generator registry.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from .. import operations

# Controls a set supplies itself, so a recipe may not set them as plain params:
# the prompt and negative come from templates, one combination is one image,
# seeds follow the set's seed policy, and finishing is the stage's own list.
SET_CONTROLLED = frozenset({
    "prompt", "negative_prompt", "batch", "combinatorial", "seed", "seed_mode",
    "finish_steps",
})


@dataclass(frozen=True)
class Operation:
    executor: operations.Executor

    @property
    def kind(self) -> str:
        return self.executor.kind

    @property
    def min_sources(self) -> int:
        return self.executor.inputs.min_images

    @property
    def max_sources(self) -> int:
        return self.executor.inputs.max_images

    @property
    def mask(self) -> Literal["none", "required"]:
        return self.executor.inputs.mask

    @property
    def note(self) -> str:
        return self.executor.set_note

    @property
    def takes_source(self) -> bool:
        """Whether a later stage can hand this operation the previous output."""
        return self.max_sources > 0

    def build(self, raw: dict[str, Any], source_paths: Sequence[str],
              mask_path: str | None) -> dict[str, Any]:
        from ..routers.images import build_params
        from ..routers.job_api import split_device, with_device

        rest, device = split_device(self.kind, raw)
        return with_device(self.kind, build_params(self.kind, rest, source_paths, mask_path),
                           device)

    def handler(self) -> Callable:
        handler = operations.handler(self.kind)
        if handler is None:
            raise RuntimeError(f"no handler is registered for {self.kind}")
        return handler


OPERATIONS: dict[str, Operation] = {
    e.kind: Operation(e) for e in operations.executors(lambda e: bool(e.set_note))}


def registry_specs() -> dict[str, dict[str, Any]]:
    """Registry entries by kind, as the frontend sees them right now."""
    from ..generators.registry import registry

    return {str(spec["kind"]): spec for spec in registry()}


def available(specs: dict[str, dict[str, Any]] | None = None) -> list[Operation]:
    """Supported operations the live registry currently offers.

    ControlNet only appears when ENABLE_CONTROLNET is on, and the same gate
    applies here: an operation the registry does not list cannot be chosen.
    """
    live = registry_specs() if specs is None else specs
    return [op for kind, op in OPERATIONS.items() if kind in live]


def controls_for(spec: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """The registry controls a recipe may set for this operation, by name."""
    return {str(c["name"]): c for c in spec.get("controls", [])
            if c.get("name") not in SET_CONTROLLED}
