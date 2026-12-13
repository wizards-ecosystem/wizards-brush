"""Every job kind as one executor row: what it does, where it runs, what it takes.

A persisted `Job.kind` names one (operation, backend) pair. The kind strings are
API and are stored in every job row, so they are never renamed or removed; the
facts about each one live here and nowhere else. `backend` is the kind's default
device: every kind runs on either device, and `device()` says which one a job
uses (its queue lane). The job API's input contract is `inputs`, the resolver's
(operation, target) lookup is `executor_for`, and so on.

Pure: the standard library only, so the queue, error rules and contracts can
import it without pulling in routers or the imaging stack. Handlers are named
by dotted path and imported on first use.
"""
from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

Backend = Literal["local", "remote"]
Category = Literal["image", "video", "tool", "training"]
AssetOut = Literal["image", "video"]
Output = Literal["image", "video", "adapter"]


@dataclass(frozen=True)
class Inputs:
    """What a kind takes besides its settings, as gallery asset ids."""
    min_images: int = 0
    max_images: int = 0
    image_kind: AssetOut = "image"
    mask: Literal["none", "required"] = "none"
    last_frame: bool = False


@dataclass(frozen=True)
class Profile:
    """Image builder defaults: device for sizing, step group, guidance, steps."""
    device: str
    step_group: str
    guidance: float
    steps: int


REMOTE_PROMPT_CHARS = 2000

_LOCAL_PROFILE = Profile("local", "local", 1.0, 9)
_A100_PROFILE = Profile("a100", "a100", 4.0, 30)


@dataclass(frozen=True)
class Executor:
    """One persisted kind.

    `backend` is where a job of this kind runs when its params name no device:
    the component-store models default to this machine, the large pipelines to
    the remote session. `handler` is "module:attribute" under this package. `model_keyed` jobs run
    through a resident pipeline chosen by `model_variant`, so they carry a
    model key for queue affinity. `model_access` refuses a cold gated local
    download before queuing. `fans_out` splits a combinatorial prompt into
    jobs; `gridable` may be an X/Y grid cell. `composite` output keeps real
    source pixels (IPTC). A `set_note` lets a Variant Set stage drive it.
    `host_handler` runs a job of the kind sent to the session host here, in place
    of the generic `remote.client.run`, when its work is not image or video
    outputs.
    """
    kind: str
    operation: str
    backend: Backend
    category: Category
    output: Output
    handler: str
    inputs: Inputs = Inputs()
    profile: Profile | None = None
    model_keyed: bool = False
    model_access: bool = False
    fans_out: bool = False
    gridable: bool = False
    composite: bool = False
    set_note: str = ""
    host_refusal: str = ""
    host_handler: str = ""

    @property
    def variant_lane(self) -> str:
        """The `variants` catalogue key for this kind's models: the component-store
        models ("local") or the large pipelines' slots (the legacy key "colab")."""
        return "local" if self.backend == "local" else "colab"

    @property
    def loads_local_model(self) -> bool:
        """A component-store generator: checks the card before queuing, and a
        gated-download error from it is about a store model."""
        return self.backend == "local" and self.category == "image"

    @property
    def prompt_chars(self) -> int | None:
        """The longest prompt the kind accepts. The large-pipeline kinds have
        always refused more than 2000 characters, and stored jobs and clients
        were built against that; the store models take any."""
        return REMOTE_PROMPT_CHARS if self.backend == "remote" else None

    @property
    def generates(self) -> bool:
        """An image or video generator: offered by the resolver, the targets and
        the job API's generator catalogue. Tools and training are not."""
        return self.category in ("image", "video")

    @property
    def single_input(self) -> bool:
        return self.category == "image" and self.inputs.max_images == 1

    @property
    def host_runnable(self) -> bool:
        """A kind a connected session host may run with `device: "remote"`."""
        return not self.host_refusal


EXECUTORS: tuple[Executor, ...] = (
    Executor("image_edit", "edit", "remote", "image", "image",
             "routers.images:_remote_edit_handler", Inputs(1, 3), _A100_PROFILE,
             composite=True,
             set_note="Edits by instruction; every variant shares the same 1-3 reference "
                      "images."),
    Executor("image_edit_local", "edit", "local", "image", "image",
             "routers.images:_local_edit_handler", Inputs(1, 1), _LOCAL_PROFILE,
             model_keyed=True, model_access=True),
    Executor("img2img", "image_to_image", "local", "image", "image",
             "routers.images:_img2img_handler", Inputs(1, 1), _LOCAL_PROFILE,
             model_keyed=True, model_access=True, composite=True,
             set_note="Transforms the source; strength sets how far each variant departs."),
    Executor("inpaint", "inpaint", "local", "image", "image",
             "routers.images:_inpaint_handler", Inputs(1, 1, mask="required"), _LOCAL_PROFILE,
             model_keyed=True, model_access=True, composite=True,
             set_note="Regenerates only a masked region; everything outside it is kept."),
    Executor("inpaint_remote", "inpaint", "remote", "image", "image",
             "routers.images:_remote_inpaint_handler", Inputs(1, 1, mask="required"),
             _A100_PROFILE, composite=True,
             set_note="Masked remote inpaint; unmasked pixels stay the source photograph."),
    Executor("outpaint", "outpaint", "local", "image", "image",
             "routers.images:_outpaint_handler", Inputs(1, 1), _LOCAL_PROFILE,
             model_keyed=True, model_access=True, composite=True,
             set_note="Extends the canvas around the source."),
    Executor("control_local", "control", "local", "image", "image",
             "routers.images:_control_handler", Inputs(1, 1), _LOCAL_PROFILE,
             model_keyed=True,
             set_note="Keeps the source's structure (edges, depth or pose)."),
    Executor("image_local", "text_to_image", "local", "image", "image",
             "routers.images:_txt2img_handler", profile=_LOCAL_PROFILE,
             model_keyed=True, model_access=True, fans_out=True, gridable=True,
             set_note="Generates from the prompt alone on the local GPU."),
    Executor("image_colab", "text_to_image", "remote", "image", "image",
             "routers.images:_remote_image_handler", profile=_A100_PROFILE,
             model_keyed=True, fans_out=True, gridable=True,
             set_note="Generates from the prompt alone on the Remote GPU."),
    Executor("t2v", "text_to_video", "remote", "video", "video",
             "routers.videos:_t2v_handler"),
    Executor("i2v", "image_to_video", "remote", "video", "video",
             "routers.videos:_i2v_handler", Inputs(1, 1, last_frame=True), composite=True),
    Executor("long_video", "long_video", "remote", "video", "video",
             "routers.videos:_long_video_handler"),
    Executor("upscale", "upscale", "local", "tool", "image",
             "routers.tools:_upscale_handler", Inputs(1, 1), composite=True),
    Executor("face_restore", "face_restore", "local", "tool", "image",
             "routers.tools:_face_handler", Inputs(1, 1), composite=True),
    Executor("detail", "detail", "local", "tool", "image",
             "routers.tools:_detail_handler", Inputs(1, 1), composite=True),
    Executor("matte", "matte", "local", "tool", "image",
             "routers.tools:_matte_handler", Inputs(1, 1), composite=True),
    Executor("region_mask", "region_mask", "local", "tool", "image",
             "routers.tools:_region_mask_handler", Inputs(1, 1)),
    Executor("interpolate", "interpolate", "local", "tool", "video",
             "routers.tools:_interpolate_handler", Inputs(1, 1, image_kind="video"),
             composite=True),
    Executor("extend_video", "extend_video", "remote", "tool", "video",
             "routers.tools:_extend_handler", Inputs(1, 1, image_kind="video"),
             composite=True),
    Executor("adapter_train", "adapter_train", "local", "training", "adapter",
             "training.job:run_training", host_handler="training.remote:run_on_host"),
)

_BY_KIND: dict[str, Executor] = {e.kind: e for e in EXECUTORS}


def executor(kind: str) -> Executor:
    return _BY_KIND[kind]


def find(kind: str) -> Executor | None:
    return _BY_KIND.get(kind)


def kinds(where: Callable[[Executor], bool] = lambda e: True) -> tuple[str, ...]:
    return tuple(e.kind for e in EXECUTORS if where(e))


def executors(where: Callable[[Executor], bool] = lambda e: True) -> tuple[Executor, ...]:
    return tuple(e for e in EXECUTORS if where(e))


def executor_for(operation: str, backend: str) -> Executor | None:
    """The generator that runs `operation` on `backend`, if one exists."""
    return next((e for e in EXECUTORS if e.generates
                 and e.operation == operation and e.backend == backend), None)


def device(kind: str, params: Mapping[str, Any] | None = None) -> Backend:
    """Where a job runs, which is also its queue lane.

    `params["device"]` chooses; absent, the kind's default device answers, so
    every job stored before the key existed replays where it ran (a stored
    `image_colab` job still goes to the remote session). An unknown kind keeps
    the remote lane.
    """
    row = _BY_KIND.get(kind)
    if row is None:
        return "remote"
    asked = (params or {}).get("device")
    if asked in ("local", "remote") and not (asked == "remote" and row.host_refusal):
        return asked
    return row.backend


def on_host(kind: str, params: Mapping[str, Any] | None = None) -> bool:
    """A job the remote session runs: the remote lane sends it through
    `remote.client` instead of calling its handler here."""
    return kind in _BY_KIND and device(kind, params) == "remote"


def _imported(dotted: str) -> Callable[..., Any]:
    module, _, attr = dotted.partition(":")
    found: Callable[..., Any] = getattr(importlib.import_module(f".{module}", __package__), attr)
    return found


def handler(kind: str) -> Callable[..., Any] | None:
    """The function that runs a job of `kind`, or None for an unknown kind."""
    row = _BY_KIND.get(kind)
    return None if row is None else _imported(row.handler)


def host_handler(kind: str) -> Callable[..., Any] | None:
    """The kind's own runner for a job sent to the session host, or None when the
    generic one serves it."""
    row = _BY_KIND.get(kind)
    return None if row is None or not row.host_handler else _imported(row.host_handler)
