"""The unified job API: every generator and tool through one JSON endpoint.

The per-generator routes take multipart uploads because a browser form holds
files. A program usually holds something better — gallery asset ids, from its
own earlier jobs or from `POST /api/assets/import` — and wants one request
shape for everything:

    GET  /api/jobs/kinds       every kind, the inputs it takes and a JSON
                               Schema for its settings
    POST /api/jobs             {"kind", "params", "inputs", "request_id"}
    GET  /api/jobs/{id}/wait   long-poll until the job settles, with its outputs

There is no second implementation behind it. Settings go through the builders
the upload routes use (`images.build_params`, `videos.build_params`,
`tools.TOOLS`), so a job made here is indistinguishable from one made in the
UI: rerun, retry, queue ordering and Variant Sets treat it the same. What it
adds is strictness. The form routes clamp a bad value silently because a form
cannot send one; a program can, so here an unknown setting or an out-of-range
value is a 400 that names it.
"""
from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field

from .. import controls, db, edit_references, operations
from ..edit_references import Binding, EditRequest
from ..models import Asset, AssetKind, AssetRead, JobKind, JobRead, JobStatus
from ..operations import Inputs
from ..problems import RequestError, as_request_error, close_suggestions
from . import images, tools, videos
from .common import (
    _submission_response,
    as_int,
    error_responses,
    normalize_request_id,
    submit,
)

router = APIRouter(tags=["jobs"])

TERMINAL = frozenset({JobStatus.done.value, JobStatus.error.value, JobStatus.canceled.value})
MAX_WAIT_SECONDS = 60.0
_POLL_SECONDS = 0.4


def inputs_for(kind: str, spec: dict[str, Any] | None = None) -> Inputs:
    """The inputs `kind` takes right now.

    i2v's last frame is only offered while the connected worker can condition
    on one, which the registry already knows; see its `image_inputs`.
    """
    base = operations.executor(kind).inputs
    if base.last_frame and spec is not None:
        offered = {str(i.get("name")) for i in spec.get("image_inputs") or []}
        if "last_frame" not in offered:
            return replace(base, last_frame=False)
    return base


# ---- request / response models -------------------------------------------------------------
class ReferenceSetBinding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: int = Field(ge=1)
    revision: int | None = Field(default=None, ge=1)


class JobInputs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    images: list[int] = Field(default_factory=list, max_length=3,
                              description="Source asset ids, in order (image_edit takes 1-3). "
                                          "With references, at most one: the image to edit.")
    mask: int | None = Field(default=None, description="Mask asset id: white = change.")
    last_frame: int | None = Field(default=None, description="i2v only: a last-frame asset id.")
    references: dict[str, Binding] = Field(
        default_factory=dict,
        description="Edit kinds: role (identity, outfit, pose, scene, style) -> asset ids in "
                    "order, or {reference_set, revision?}. A preset request may also fill "
                    "the roles its preset declares.")
    reference_sets: dict[str, ReferenceSetBinding] = Field(
        default_factory=dict,
        description="Preset requests only: role -> {id, revision?} of a reference set to fill "
                    "that role from. The plan records the revision used.")


class StyleFragmentIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=48, pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
    text: str = Field(min_length=1, max_length=600)


class PromptComposition(BaseModel):
    """A subject and style fragments the server composes into `prompt`.

    The form appends each selected style's text to what was typed, joined by
    ", ". Sending the parts instead of the result lets the job keep them apart
    (`raw_prompt`, `style_ids`), so reusing it never appends a style twice.
    """
    model_config = ConfigDict(extra="forbid")

    subject: str = Field(default="", max_length=8000)
    styles: list[StyleFragmentIn] = Field(default_factory=list, max_length=32)


class JobCreate(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"examples": [
            {"kind": "image_edit", "params": {"prompt": "Make the jacket red"},
             "inputs": {"images": [12]}, "request_id": "my-client-000000000001"},
            {"kind": "upscale", "params": {"scale": 2}, "inputs": {"images": [12]}},
        ]},
    )

    kind: str | None = Field(
        default=None,
        description="A kind from GET /api/jobs/kinds. Omit it to send a preset request "
                    "(preset_id or operation) instead; the two forms cannot be mixed.")
    params: dict[str, Any] = Field(
        default_factory=dict,
        description="Settings; see the kind's `params` schema. Omitted ones take their defaults.")
    inputs: JobInputs = Field(default_factory=JobInputs)
    dry_run: bool = Field(
        default=False,
        description="Validate and return the params that would be queued, without creating a job.")
    request_id: str | None = Field(
        default=None,
        description="Idempotency key (16-128 of A-Z a-z 0-9 _ -). Resubmitting it returns "
                    "the original jobs instead of queuing new ones.")
    composition: PromptComposition | None = Field(
        default=None,
        description="Instead of params.prompt: a subject and style fragments, composed "
                    "as subject, then each style text, joined by ', '.")
    # ---- preset requests (no `kind`): resolved into an execution plan ----------------
    preset_id: str | None = Field(default=None, max_length=96,
                                  description="A studio preset; GET /api/studio/presets.")
    revision: int | None = Field(default=None, ge=1,
                                 description="A preset revision; the head when omitted.")
    operation: str | None = Field(default=None, description="Without a preset: the logical "
                                  "operation (text_to_image, edit, ...).")
    model: str | None = Field(default=None, max_length=320,
                              description="A model resource id; overrides the preset's.")
    adapters: list[dict[str, Any]] | None = Field(
        default=None, description="Ordered [{resource, strength}]; replaces the preset's list, "
                                  "and [] means none.")
    prompt: str | None = Field(default=None, max_length=8000,
                               description="The subject prompt the preset template wraps.")
    negative_prompt: str | None = Field(default=None, max_length=8000)
    styles: list[str] | None = Field(default=None, description="The preset's style ids to use.")
    style_fragments: list[dict[str, str]] | None = Field(
        default=None, description="Without a preset: [{id, text}] composed after the prompt.")
    enhance: bool | None = Field(default=None,
                                 description="The preset's declared enhancement text, on or off.")
    notes: str | None = Field(default=None, max_length=2000,
                              description="Reference notes for a {{notes}} placeholder.")
    settings: dict[str, Any] | None = Field(
        default=None, description="Explicit overrides; validated strictly, never clamped.")
    finish: list[dict[str, Any]] | None = Field(
        default=None, description="Ordered finishing steps; replaces the preset's.")
    target: Literal["local", "remote", "auto"] | None = Field(
        default=None, description="Where to run: local, remote or auto (default).")
    allow_remote: bool | None = Field(
        default=None, description="Let auto routing use a connected remote worker. Never rents "
                                  "hardware.")
    seed: int | None = Field(default=None, ge=0, le=2**32 - 1,
                             description="Omit for a random seed, chosen once on preparation.")
    capability_revision: str | None = Field(
        default=None, max_length=80, description="The capability revision of the plan you saw.")
    expected_plan_hash: str | None = Field(
        default=None, max_length=80,
        description="The execution_plan_hash you previewed. A submission whose fresh plan "
                    "would run differently is refused as plan_stale instead of queued.")

    def plan_fields(self) -> list[str]:
        """Names of the preset-request fields this body sets."""
        return [name for name in _PLAN_FIELDS if getattr(self, name) is not None]


_PLAN_FIELDS = ("preset_id", "revision", "operation", "model", "adapters", "prompt",
                "negative_prompt", "styles", "style_fragments", "enhance", "notes", "settings",
                "finish", "target", "allow_remote", "seed", "capability_revision",
                "expected_plan_hash")
_SUBMISSION_ONLY = frozenset({"expected_plan_hash"})


class PreparedPlan(BaseModel):
    """A preset request resolved into its execution plan, not queued."""

    dry_run: Literal[True] = True
    ready: bool = Field(description="True only when the plan runs as is; see plan.readiness.")
    submittable: bool = Field(default=True,
                              description="False when readiness lists blockers.")
    seed: int = Field(description="The base seed. Send it back to keep this exact request.")
    plan: dict[str, Any]
    duplicate: bool = False
    job_id: int | None = None
    job_ids: list[int] = Field(default_factory=list)


class JobSubmission(BaseModel):
    job_id: int = Field(description="The first (usually the only) job.")
    job_ids: list[int] = Field(description="Every job queued; several for a {a|b} fan-out.")
    group_id: str | None = None
    duplicate: bool = Field(
        default=False, description="True when request_id named an earlier submission.")


class DryRunResult(BaseModel):
    """A validated request that was not queued."""

    dry_run: Literal[True] = True
    kind: str
    params: dict[str, Any]
    would_queue: int = Field(description="How many jobs a real submit would create. 0 when "
                                         "request_id already names one.")
    duplicate: bool = False
    job_id: int | None = None
    job_ids: list[int] = Field(default_factory=list)


class KindImages(BaseModel):
    min: int
    max: int
    asset_kind: str


class KindInputs(BaseModel):
    images: KindImages
    mask: Literal["none", "required"]
    last_frame: bool
    references: list[str] = Field(
        default_factory=list, description="The roles inputs.references may fill; empty when "
                                          "the kind takes no references.")


class JobKindInfo(BaseModel):
    kind: str
    title: str
    description: str = ""
    category: Literal["generator", "tool"]
    operation: str = Field(description="What it does, independent of where it runs.")
    backend: Literal["local", "remote"] = Field(description="Where it runs; the same as `lane`.")
    output: str
    lane: Literal["local", "remote"]
    available: bool
    unavailable_reason: str | None = None
    inputs: KindInputs
    params: dict[str, Any] = Field(description="JSON Schema for `params`.")


class JobWait(BaseModel):
    job: JobRead
    settled: bool = Field(description="False when the wait timed out first; wait again.")
    assets: list[AssetRead] = Field(
        default_factory=list, description="Outputs, including any saved before a failure.")


# ---- catalogue ------------------------------------------------------------------------------
async def remote_state() -> dict[str, Any]:
    """The Remote GPU's connection state, at most a few seconds old."""
    from .. import remote_gpu_client

    return await remote_gpu_client.remote_gpu_status()


def remote_blocker(state: dict[str, Any] | None) -> str | None:
    """Why remote-lane work cannot run right now, or None when it can.

    Configured is not the same as reachable: a remote kind is only available
    while the worker actually answers, or a job would be queued only to fail.
    """
    if state is None or state.get("connected"):
        return None
    reason = str(state.get("reason") or "no answer")
    if reason == "no url set":
        return ("The Remote GPU is not set up: add its URL and secret in "
                "Settings -> Connections.")
    return (f"The Remote GPU is not connected ({reason}). Start its worker, then check "
            "Settings -> Connections.")


def _catalogue(remote: dict[str, Any] | None = None) -> dict[str, JobKindInfo]:
    """Every kind with its availability. `remote` is the Remote GPU's state;
    without it, remote kinds are judged on configuration alone."""
    from ..variant_sets.operations import registry_specs

    offline = remote_blocker(remote)
    out: dict[str, JobKindInfo] = {}
    for kind, spec in registry_specs().items():
        row = operations.find(kind)
        if row is None or not row.generates:
            continue
        inputs = inputs_for(kind, spec)
        reason = spec.get("unavailable_reason") or (
            offline if row.backend == "remote" else None)
        out[kind] = JobKindInfo(
            kind=kind, title=str(spec.get("title") or kind),
            description=str(spec.get("subtitle") or ""), category="generator",
            operation=row.operation, backend=row.backend, output=row.output, lane=row.backend,
            available=not reason, unavailable_reason=reason,
            inputs=_inputs_view(inputs, row.operation == "edit"),
            params=controls.params_schema(_controls_of(spec)),
        )
    for kind, tool in tools.TOOLS.items():
        row = operations.executor(kind)
        reason = tool.unavailable() or (offline if row.backend == "remote" else None)
        out[kind] = JobKindInfo(
            kind=kind, title=tool.title, description=tool.description, category="tool",
            operation=row.operation, backend=row.backend, output=row.output, lane=row.backend,
            available=not reason, unavailable_reason=reason,
            inputs=_inputs_view(inputs_for(kind)),
            params=controls.params_schema({str(c["name"]): c for c in tool.controls}),
        )
    if (target := out.get("inpaint_remote") or out.get("image_edit")) is not None:
        from ..generators import parsing

        extra: dict[str, dict[str, Any]] = {
            "region": {
                "name": "region", "label": "Region", "type": "select", "default": "",
                "options": ["", *parsing.REGIONS],
            },
            "click_x": {"name": "click_x", "label": "Click X", "type": "number",
                        "default": -1, "min": -1, "max": 16384},
            "click_y": {"name": "click_y", "label": "Click Y", "type": "number",
                        "default": -1, "min": -1, "max": 16384},
        }
        spec = registry_specs().get(target.kind, {})
        known = {**_controls_of(spec), **extra}
        out["refine"] = JobKindInfo(
            kind="refine", title="Refine",
            description="One-sentence edit of a gallery image. Routes to masked "
                        "inpaint or a restyle; each turn is an ordinary job.",
            category="generator", operation="refine", backend=target.backend,
            output="image", lane=target.lane,
            available=target.available, unavailable_reason=target.unavailable_reason,
            inputs=_inputs_view(Inputs(1, 1)),
            params=controls.params_schema(known),
        )
    return out


def _controls_of(spec: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(c["name"]): c for c in spec.get("controls") or []}


def _inputs_view(inputs: Inputs, references: bool = False) -> KindInputs:
    from ..references import ROLES

    return KindInputs(
        images=KindImages(min=inputs.min_images, max=inputs.max_images,
                          asset_kind=inputs.image_kind),
        mask=inputs.mask, last_frame=inputs.last_frame,
        references=list(ROLES) if references else [])


async def live_catalogue() -> dict[str, JobKindInfo]:
    """Every kind with its availability right now, the Remote GPU's included."""
    return _catalogue(await remote_state())


@router.get("/jobs/kinds")
async def job_kinds() -> list[JobKindInfo]:
    """Every kind `POST /api/jobs` accepts here, with its inputs and settings schema.

    Live, like the UI's own registry: a generator whose device or model is not
    configured is absent, and one that cannot run right now - its local device
    failed its probe, or the Remote GPU is not connected - is listed with
    `available: false` and the reason.
    """
    return list((await live_catalogue()).values())


# ---- submission -----------------------------------------------------------------------------
def require_input_asset(asset_id: int, kind: str, role: str):
    """The gallery asset `role` names, or a structured refusal.

    Recipes and the job API share this so a frozen asset id is judged the same
    way as one passed to `POST /api/jobs`.
    """
    return _asset(asset_id, kind, role)


def _asset(asset_id: int, kind: str, role: str):
    a = db.get_asset(asset_id)
    if a is None:
        raise RequestError(
            404, f"{role}: asset {asset_id} does not exist or is in the trash",
            code="not_found", field=role,
            suggestions=["Import the image first, then pass its asset id."],
        )
    if a.kind != kind:
        raise RequestError(
            400, f"{role}: asset {asset_id} is a {a.kind}, not a {kind}",
            code="invalid_request", field=role,
            suggestions=[f"Pass a {kind} asset id."],
        )
    if not Path(a.path).exists():
        raise RequestError(
            409, f"{role}: asset {asset_id}'s file is missing from disk",
            code="conflict", field=role,
            suggestions=["Re-import the file; the library row points at nothing."],
        )
    return a


def _resolve(kind: str, spec: Inputs, given: JobInputs) -> tuple[list[str], str | None, str | None]:
    count = len(given.images)
    if not spec.min_images <= count <= spec.max_images:
        want = (f"{spec.min_images}" if spec.min_images == spec.max_images
                else f"{spec.min_images}-{spec.max_images}")
        hint = (f"Pass {want} {spec.image_kind} asset id(s) in inputs.images."
                if spec.min_images else "This kind takes no images; use generate, not edit.")
        raise RequestError(
            400, f"{kind} takes {want} input {spec.image_kind}(s); got {count}",
            code="invalid_request", field="inputs.images",
            suggestions=[hint],
        )
    sources = [_asset(i, spec.image_kind, f"inputs.images[{n}]")
               for n, i in enumerate(given.images)]
    mask_path = None
    if given.mask is not None and spec.mask == "none":
        raise RequestError(
            400, f"{kind} does not take a mask",
            code="invalid_request", field="inputs.mask",
            suggestions=["Omit inputs.mask for this kind."],
        )
    if spec.mask == "required" and given.mask is None:
        raise RequestError(
            400, f"{kind} needs inputs.mask: white = change, black = keep",
            code="invalid_request", field="inputs.mask",
            suggestions=["Add inputs.mask: white marks what should change, same size as the image."],
        )
    if given.mask is not None:
        mask = _asset(given.mask, AssetKind.image.value, "inputs.mask")
        src = sources[0]
        if (mask.width, mask.height) != (src.width, src.height):
            raise RequestError(
                400,
                f"inputs.mask is {mask.width}x{mask.height} but the image is "
                f"{src.width}x{src.height}; a mask must match its image",
                code="invalid_request", field="inputs.mask",
                suggestions=["Use a mask the same width and height as the image."],
            )
        mask_path = mask.path
    last_path = None
    if given.last_frame is not None:
        if not spec.last_frame:
            raise RequestError(
                400, f"{kind} does not take a last frame here",
                code="invalid_request", field="inputs.last_frame",
                suggestions=["Omit inputs.last_frame for this kind."],
            )
        last_path = _asset(given.last_frame, AssetKind.image.value, "inputs.last_frame").path
    return [a.path for a in sources], mask_path, last_path


def edit_request(kind: str, spec: Inputs, given: JobInputs) -> EditRequest:
    """An edit's optional base image and its references by role, every asset checked.

    With references the base image is optional and at most one: a request
    with references and no base is "this subject in a new picture".
    """
    from .. import references

    if len(given.images) > 1:
        raise RequestError(
            400, f"with inputs.references, inputs.images is at most one image to edit; "
                 f"got {len(given.images)}", code="invalid_request", field="inputs.images",
            suggestions=["Put the extra images under a role in inputs.references."])
    _resolve(kind, replace(spec, min_images=0, max_images=1), given)
    groups = []
    skipped: list[dict[str, Any]] = []
    for group in edit_references.bind(given.references, references.role_entries):
        if group.reference_set is None:
            for n, asset_id in enumerate(group.asset_ids):
                _asset(asset_id, AssetKind.image.value, f"inputs.references.{group.role}[{n}]")
            groups.append(group)
            continue
        kept = []
        for asset_id in group.asset_ids:
            reason = _unusable(asset_id)
            if reason is None:
                kept.append(asset_id)
            else:
                skipped.append({"role": group.role, "asset_id": asset_id,
                                "reference_set": group.reference_set,
                                "revision": group.revision, "reason": reason})
        if not kept:
            raise RequestError(
                409, f"inputs.references.{group.role}: no image in reference set "
                     f"{group.reference_set} revision {group.revision} can be used; each is "
                     "in the trash, deleted or missing from disk",
                code="conflict", field=f"inputs.references.{group.role}",
                suggestions=["Restore an image from the trash or add one to the set."])
        groups.append(replace(group, asset_ids=tuple(kept)))
    return EditRequest(base=given.images[0] if given.images else None, groups=tuple(groups),
                       skipped=tuple(skipped))


def _unusable(asset_id: int) -> str | None:
    """Why a reference set's entry cannot be sent, or None when it can."""
    a = db.get_asset(asset_id)
    if a is None:
        return "in the trash or deleted"
    if a.kind != AssetKind.image.value:
        return f"a {a.kind}, not an image"
    if not Path(a.path).exists():
        return "missing from disk"
    return None


def _asset_path(asset_id: int) -> str:
    row = db.get_asset(int(asset_id))
    if row is None:
        raise RequestError(404, f"asset {asset_id} does not exist or is in the trash",
                           code="not_found", field="inputs")
    return str(row.path)


def _submission(result: dict[str, Any], *, duplicate: bool) -> JobSubmission:
    ids = [int(i) for i in result.get("job_ids") or [result["job_id"]]]
    return JobSubmission(job_id=int(result["job_id"]), job_ids=ids,
                         group_id=result.get("group_id"), duplicate=duplicate)


@router.post("/jobs", responses=error_responses(400, 404, 409, 503))
async def create_job(body: JobCreate) -> JobSubmission | DryRunResult | PreparedPlan:
    """Queue one generation or tool job from asset ids and JSON settings.

    Settings are validated strictly against the kind's schema: an unknown name or
    a value outside its control's range is refused with a 400 naming it, rather
    than clamped. A `combinatorial` prompt with `{a|b}` choices fans out into one
    job per combination, exactly as the form does.

    The request itself is judged before the server's state: a malformed request
    is a 400 even when the kind is unavailable here, because a 503 would tell the
    client to retry something that can never succeed. `dry_run` runs that same
    check and returns the params that would be stored, without creating a job
    or writing a mask file. It does not ask whether the kind can run right now,
    so a remote kind still validates while its worker is offline.
    """
    try:
        return await _create_job(body)
    except HTTPException as exc:
        raise as_request_error(exc) from None


async def _create_job(body: JobCreate) -> JobSubmission | DryRunResult | PreparedPlan:
    planned = body.plan_fields()
    if body.kind and planned:
        raise RequestError(
            400, f"a request names a job kind or a preset request, not both "
                 f"(kind with {', '.join(planned)})",
            code="ambiguous_request", field=planned[0],
            suggestions=["Drop kind to send a preset request, or drop the preset fields."],
        )
    if not body.kind:
        if not planned:
            raise RequestError(
                400, "send a kind, or a preset request (preset_id or operation)",
                code="missing_input", field="kind",
            )
        return await _plan_job(body)
    request_id, prior = duplicate_of(body.request_id, dry_run=body.dry_run)
    if prior is not None:
        return prior
    prepared = prepare_job(body, request_id)
    if isinstance(prepared, DryRunResult):
        return prepared
    await _require_runnable(prepared.info)
    if operations.executor(prepared.kind).fans_out:
        fanned = await images.maybe_fanout(prepared.kind, prepared.params, prepared.handler)
        if fanned:
            return _submission(fanned, duplicate=False)
    return _submission(await submit(prepared.kind, prepared.params, prepared.handler,
                                    request_id=request_id), duplicate=False)


@dataclass(frozen=True)
class PreparedJob:
    """A kind-form request validated and built into the params a job stores.

    `kind` is what runs, which differs from the request's for `refine`.
    `params` may still name a combinatorial prompt; see `fanout_children`.
    """
    kind: str
    params: dict[str, Any]
    handler: Callable
    info: JobKindInfo


def prepare_job(body: JobCreate, request_id: str | None = None) -> PreparedJob | DryRunResult:
    """Judge a kind-form body strictly and build its params, creating no job.

    With `dry_run` nothing is written and the dry-run answer comes back.
    Otherwise the built params come back unqueued; a refine may have written
    its mask file. Whether the kind can run right now is not asked here.
    """
    assert body.kind
    if body.inputs.reference_sets:
        raise RequestError(400, "inputs.reference_sets are for preset requests",
                           code="invalid_request", field="inputs.reference_sets",
                           suggestions=["Bind a set to a role as inputs.references.<role> = "
                                        "{reference_set, revision}."])
    info = _require_known(body.kind)
    takes_references = (body.kind not in tools.TOOLS and body.kind != "refine"
                        and operations.executor(body.kind).operation == "edit")
    if body.inputs.references and not takes_references:
        edits = ", ".join(operations.kinds(lambda e: e.operation == "edit"))
        raise RequestError(400, f"{body.kind} takes no inputs.references; the edit operation "
                                f"({edits}) is the one that takes references by role",
                           code="invalid_request", field="inputs.references")
    if body.composition is not None and (body.kind in tools.TOOLS or body.kind == "refine"):
        raise RequestError(
            400, f"{body.kind} does not compose a prompt from styles",
            code="invalid_request", field="composition",
            suggestions=["Send params.prompt for refine; tools take no prompt."],
        )
    if body.kind in tools.TOOLS:
        tool = tools.TOOLS[body.kind]
        clean = _validated(body.kind, body.params, {str(c["name"]): c for c in tool.controls})
        _resolve(body.kind, inputs_for(body.kind), body.inputs)
        source = db.get_asset(body.inputs.images[0])
        assert source is not None  # _resolve already refused a missing id
        built = tool.build(source, clean)
        if body.dry_run:
            return _dry(body.kind, built, 1)
        return PreparedJob(body.kind, built, _handler(body.kind), info)

    if body.kind == "refine":
        return _prepare_refine(body, info, request_id)

    from ..variant_sets.operations import registry_specs

    spec = registry_specs()[body.kind]
    known = _controls_of(spec)
    clean = _validated(body.kind, body.params, known)
    edit = None
    paths: list[str] = []
    mask_path: str | None = None
    last_path: str | None = None
    if body.inputs.references:
        edit = edit_request(body.kind, inputs_for(body.kind, spec), body.inputs)
    else:
        paths, mask_path, last_path = _resolve(body.kind, inputs_for(body.kind, spec),
                                               body.inputs)
    row = operations.executor(body.kind)
    if row.loads_local_model:
        images.require_local_gpu()
    raw = {**clean, **_composed(body, known), "request_id": request_id}
    if row.category == "image":
        params = images.build_params(body.kind, raw, paths, mask_path, edit=edit,
                                     path_of=_asset_path)
        images.refuse_adjusted(clean, params)
    else:
        params = videos.build_params(body.kind, raw, paths, last_path)
    if row.model_access:
        images.require_model_access(params)
    if body.dry_run:
        return _dry(body.kind, params, _would_queue(body.kind, params))
    return PreparedJob(body.kind, params, _handler(body.kind), info)


def fanout_children(prepared: PreparedJob) -> list[dict[str, Any]]:
    """The params of every job `prepared` becomes: one per {a|b} combination
    for a combinatorial prompt, otherwise just its own."""
    if operations.executor(prepared.kind).fans_out:
        variants = images.fanout_variants(prepared.params)
        if variants:
            return [{**prepared.params, **variant} for variant in variants]
    return [dict(prepared.params)]


def _handler(kind: str) -> Callable:
    handler = operations.handler(kind)
    if handler is None:  # pragma: no cover — every catalogued kind has an executor
        raise HTTPException(status_code=500, detail=f"no handler for {kind}")
    return handler


def _composed(body: JobCreate, known: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The prompt parts a composition names, or nothing without one."""
    if body.composition is None:
        return {}
    if "prompt" in body.params:
        raise RequestError(
            400, "send params.prompt or composition, not both",
            code="ambiguous_request", field="composition",
            suggestions=["Put what was typed in composition.subject and drop params.prompt."],
        )
    if "prompt" not in known:
        raise RequestError(
            400, f"{body.kind} has no prompt to compose",
            code="invalid_request", field="composition",
        )
    from ..recipes import compose_prompt

    styles = [style.model_dump() for style in body.composition.styles]
    prompt = compose_prompt(body.composition.subject, styles)
    _validated(str(body.kind), {"prompt": prompt}, known)  # the composed text obeys the same cap
    return {"prompt": prompt, "raw_prompt": body.composition.subject,
            "style_ids": [style["id"] for style in styles]}


def plan_request(body: JobCreate, seed: int | None = None) -> Any:
    """The resolver's input for a preset-form body, or a structured refusal."""
    from pydantic import ValidationError

    from ..studio.resolver import ResolveRequest

    if body.params or body.composition is not None:
        raise RequestError(400, "a preset request sends settings and prompt, not params or "
                                "composition", code="ambiguous_request",
                           field="params" if body.params else "composition")
    fields: dict[str, Any] = {name: getattr(body, name) for name in _PLAN_FIELDS
                              if getattr(body, name) is not None and name not in _SUBMISSION_ONLY}
    if seed is not None:
        fields["seed"] = seed
    fields["inputs"] = body.inputs.model_dump()
    try:
        return ResolveRequest.model_validate(fields)
    except ValidationError as error:
        first = error.errors()[0]
        path = ".".join(str(p) for p in first.get("loc", ()))
        raise RequestError(400, f"{path}: {first.get('msg')}", code="invalid_request",
                           field=path or None) from None


async def plan_context() -> Any:
    """The resolver's live context with the Remote GPU's state read once here
    (refreshed when older than 15 s, as every other gate does): the resolver
    itself never touches the network."""
    from ..remote_gpu_client import last_health
    from ..studio import targets
    from ..studio.resolver import live

    state = await remote_state()
    context = live()
    context.remote_state = lambda: {**last_health(), "connected": bool(state.get("connected"))}
    context.capability_revision = lambda: targets.reports(
        connected=bool(state.get("connected")))["capability_revision"]
    return context


async def _plan_job(body: JobCreate) -> PreparedPlan | JobSubmission:
    import asyncio
    import secrets

    from ..studio.resolver import resolve

    # A random seed is chosen once, here at the preparation boundary, and
    # returned: sending it back keeps the same request on every preview.
    seed = body.seed if body.seed is not None else secrets.randbelow(2**32)
    request = plan_request(body, seed)
    origin: Literal["override", "runtime"] = "override" if body.seed is not None else "runtime"
    from ..studio import submission

    context = await plan_context()
    plan = await asyncio.to_thread(resolve, request, context, seed_origin=origin)
    if body.dry_run:
        submission.remember(plan)
        return PreparedPlan(ready=plan["readiness"]["ready"],
                            submittable=plan["readiness"]["submittable"], seed=seed, plan=plan)
    return await submission.submit_plan(body, plan, request)


async def require_runnable(kind: str) -> None:
    """503 when ``kind`` cannot run here now.

    A dry run judges the request without asking this. Callers that store
    uploads only after ``dry_run_unsaved`` still ask here before writing.
    """
    await _require_runnable(_require_known(kind))


async def _require_runnable(info: JobKindInfo) -> None:
    """503 when the kind cannot run here now; remote kinds need a live worker."""
    if not info.available:
        remote = info.lane == "remote" or "remote gpu" in (info.unavailable_reason or "").lower()
        raise RequestError(
            503, info.unavailable_reason or "unavailable",
            code="remote_offline" if remote else "unavailable", field="kind",
            suggestions=(["Start the Remote GPU worker, then retry."] if remote else []),
        )
    if info.lane == "remote" and (blocker := remote_blocker(await remote_state())):
        raise RequestError(
            503, blocker, code="remote_offline", field="kind",
            suggestions=["Start the Remote GPU worker, then retry."],
        )


def _validated(kind: str, params: dict[str, Any],
               known: dict[str, dict[str, Any]]) -> dict[str, Any]:
    try:
        return controls.check_params(params, known, subject=kind)
    except controls.ControlError as error:
        raise RequestError(
            400, str(error), code=error.code, field=error.field,
            valid_options=error.valid_options, suggestions=error.suggestions,
        ) from None


def _dry(kind: str, params: dict[str, Any], would_queue: int) -> DryRunResult:
    from ..redaction import redact

    return DryRunResult(kind=kind, params=redact(params), would_queue=would_queue)


def _would_queue(kind: str, params: dict[str, Any]) -> int:
    if not operations.executor(kind).fans_out or not params.get("combinatorial"):
        return 1
    from ..prompt_engine import count_variants

    return max(1, count_variants(str(params.get("prompt") or "")))


@dataclass(frozen=True)
class MemoryImage:
    """An edit input that may exist only as decoded pixels."""

    asset_id: int | None
    width: int
    height: int
    image: Any = None


def duplicate_of(
    request_id: str | None, *, dry_run: bool,
) -> tuple[str | None, JobSubmission | DryRunResult | None]:
    """The earlier submission for `request_id`, before any new files are written.

    Callers that import images must ask this first. A retry otherwise stores
    the new bytes and then discovers the key was already used.
    """
    normalized = normalize_request_id(request_id)
    if not normalized:
        return None, None
    existing = db.job_for_request(normalized)
    if existing is None:
        return normalized, None
    submission = _submission(_submission_response(existing), duplicate=True)
    if not dry_run:
        return normalized, submission
    return normalized, DryRunResult(
        kind=existing.kind,
        params=_dry(existing.kind, existing.params, 0).params,
        would_queue=0,
        duplicate=True,
        job_id=submission.job_id,
        job_ids=list(submission.job_ids),
    )


def kind_contract(kind: str) -> tuple[dict[str, dict[str, Any]], Inputs]:
    """Controls and input rules for a kind `POST /api/jobs` accepts.

    Availability is not judged. A recipe can be saved while its device is
    offline; running it still asks whether the kind can run, unless the caller
    set `dry_run`.
    """
    found = _contract(kind)
    if found is None:
        known = sorted(_catalogue())
        raise RequestError(
            400,
            f"unknown or unavailable kind '{kind}' (available: {', '.join(known)})",
            code="kind_unavailable", field="kind", valid_options=known,
            suggestions=close_suggestions(kind, known),
        )
    return found


def _contract(kind: str) -> tuple[dict[str, dict[str, Any]], Inputs] | None:
    if kind in tools.TOOLS:
        tool = tools.TOOLS[kind]
        return {str(c["name"]): c for c in tool.controls}, inputs_for(kind)
    if kind == "refine":
        if "refine" not in _catalogue():
            return None
        return _refine_known(), Inputs(1, 1)
    from ..variant_sets.operations import registry_specs

    specs = registry_specs()
    row = operations.find(kind)
    if kind not in specs or row is None or not row.generates:
        return None
    spec = specs[kind]
    return _controls_of(spec), inputs_for(kind, spec)


def _require_known(kind: str) -> JobKindInfo:
    catalogue = _catalogue()
    info = catalogue.get(kind)
    if info is None:
        known = sorted(catalogue)
        raise RequestError(
            400,
            f"unknown or unavailable kind '{kind}' (available: {', '.join(known)})",
            code="kind_unavailable", field="kind", valid_options=known,
            suggestions=close_suggestions(kind, known),
        )
    return info


def _image_settings(kind: str, raw: dict[str, Any]) -> dict[str, Any]:
    """Image-job settings with no input files attached."""
    params = images.common_params(raw, kind)
    if kind == JobKind.control_local.value:
        return images.control_extras(params, raw)
    if kind == JobKind.outpaint.value:
        return images.outpaint_extras(params, raw)
    return params


def _measure(image: MemoryImage, asset_kind: str, role: str) -> tuple[int, int]:
    if image.asset_id is None:
        return image.width, image.height
    row = _asset(image.asset_id, asset_kind, role)
    return int(row.width or 0), int(row.height or 0)


def _expect_memory(kind: str, spec: Inputs, given: list[MemoryImage],
                   mask: MemoryImage | None) -> None:
    """The same input rules as `_resolve`, for images that were not stored."""
    count = len(given)
    if not spec.min_images <= count <= spec.max_images:
        want = (f"{spec.min_images}" if spec.min_images == spec.max_images
                else f"{spec.min_images}-{spec.max_images}")
        hint = (f"Pass {want} {spec.image_kind} asset id(s) in inputs.images."
                if spec.min_images else "This kind takes no images; use generate, not edit.")
        raise RequestError(
            400, f"{kind} takes {want} input {spec.image_kind}(s); got {count}",
            code="invalid_request", field="inputs.images",
            suggestions=[hint],
        )
    sources = [_measure(image, spec.image_kind, f"inputs.images[{n}]")
               for n, image in enumerate(given)]
    if mask is not None and spec.mask == "none":
        raise RequestError(
            400, f"{kind} does not take a mask",
            code="invalid_request", field="inputs.mask",
            suggestions=["Omit inputs.mask for this kind."],
        )
    if spec.mask == "required" and mask is None:
        raise RequestError(
            400, f"{kind} needs inputs.mask: white = change, black = keep",
            code="invalid_request", field="inputs.mask",
            suggestions=["Add inputs.mask: white marks what should change, same size as the image."],
        )
    if mask is not None:
        mask_size = _measure(mask, AssetKind.image.value, "inputs.mask")
        if mask_size != sources[0]:
            raise RequestError(
                400,
                f"inputs.mask is {mask_size[0]}x{mask_size[1]} but the image is "
                f"{sources[0][0]}x{sources[0][1]}; a mask must match its image",
                code="invalid_request", field="inputs.mask",
                suggestions=["Use a mask the same width and height as the image."],
            )


def _refine_known() -> dict[str, dict[str, Any]]:
    from ..generators import parsing
    from ..variant_sets.operations import registry_specs

    target_kind = (JobKind.inpaint_remote.value
                   if JobKind.inpaint_remote.value in registry_specs()
                   else JobKind.image_edit.value)
    extra: dict[str, dict[str, Any]] = {
        "region": {"name": "region", "type": "select", "default": "",
                   "options": ["", *parsing.REGIONS]},
        "click_x": {"name": "click_x", "type": "number", "default": -1, "min": -1, "max": 16384},
        "click_y": {"name": "click_y", "type": "number", "default": -1, "min": -1, "max": 16384},
    }
    return {**_controls_of(registry_specs()[target_kind]), **extra}


def _plan_refine(source: Any, raw: dict[str, Any], paths: list[str], *,
                 dry_run: bool) -> tuple[str, dict[str, Any]]:
    """Choose inpaint or restyle. A dry run returns before any mask file is written."""
    from ..generators import parsing
    from ..refine import infer_region, is_restyle
    from ..utils.io import save_image
    from ..variant_sets.operations import registry_specs

    prompt = str(raw.get("prompt") or "")
    region = str(raw.get("region") or "").strip()
    click_x = as_int(raw.get("click_x"), -1, -1, 16384)
    click_y = as_int(raw.get("click_y"), -1, -1, 16384)
    if click_x >= 0 and click_y >= 0:
        region = parsing.region_at(source, click_x, click_y)
        raw["region"] = region
    restyle = is_restyle(prompt) and not region
    if restyle and str(raw.get("input_fidelity") or "high") != "high":
        return JobKind.image_edit.value, _refine_params(JobKind.image_edit.value, raw, paths)
    if not region:
        region = infer_region(prompt) or "subject_minus_face"
        raw["region"] = region
    try:
        mask = parsing.mask_for(source, region)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from None
    if mask.getbbox() is None:
        raise HTTPException(status_code=400, detail=f"region {region!r} is empty on this image")
    raw.setdefault("input_fidelity", "high")
    inpaint = JobKind.inpaint_remote.value in registry_specs()
    kind = JobKind.inpaint_remote.value if inpaint else JobKind.image_edit.value
    if dry_run:
        params = _refine_params(kind, raw, paths)
        params.pop("mask_path", None)
        if not inpaint:
            params["input_fidelity"] = "high"
        return kind, params
    mask_path = str(save_image(mask.convert("L"), "mask").path)
    if inpaint:
        return kind, images.build_params(kind, raw, paths, mask_path)
    params = images.build_params(kind, raw, paths)
    params["mask_path"] = mask_path
    params["input_fidelity"] = "high"
    return kind, params


def _refine_params(kind: str, raw: dict[str, Any], paths: list[str]) -> dict[str, Any]:
    if not paths:
        return _image_settings(kind, raw)
    return images.build_params(kind, raw, paths)


async def dry_run_unsaved(
    kind: str,
    params: dict[str, Any],
    images_in: list[MemoryImage],
    mask: MemoryImage | None,
    *,
    request_id: str | None = None,
) -> DryRunResult:
    """Validate an edit whose data URLs were checked in memory and not stored.

    Asset ids in the list are still looked up. Nothing here creates a job,
    an asset, or a mask file, and a remote kind does not need its worker.
    """
    _require_known(kind)
    normalized = normalize_request_id(request_id)
    if kind in tools.TOOLS:
        tool = tools.TOOLS[kind]
        clean = _validated(kind, params, {str(c["name"]): c for c in tool.controls})
        taken = inputs_for(kind)
        _expect_memory(kind, taken, images_in, mask)
        stand_in = Asset(
            kind=taken.image_kind, path="", filename="dry-run",
            width=images_in[0].width, height=images_in[0].height,
        )
        built = tool.build(stand_in, clean)
        for key in ("src_path", "src_meta", "source_asset_id"):
            built.pop(key, None)
        return _dry(kind, built, 1)
    if kind == "refine":
        from ..refine import refine_defaults

        clean = _validated("refine", params, _refine_known())
        _expect_memory("refine", Inputs(1, 1), images_in, mask)
        source = images_in[0].image
        if source is None:
            raise RequestError(
                400, "refine needs the image bytes to judge the region",
                code="invalid_request", field="images",
                suggestions=["Pass a data URL, or an asset id of an image already in the gallery."],
            )
        prompt = str(clean.get("prompt") or "")
        raw = refine_defaults(prompt, {**clean, "request_id": normalized})
        if images_in[0].asset_id is not None:
            raw["parent_asset_id"] = images_in[0].asset_id
        planned, built = _plan_refine(source.convert("RGB"), raw, [], dry_run=True)
        return _dry(planned, built, 1)

    from ..variant_sets.operations import registry_specs

    spec = registry_specs().get(kind)
    taken = inputs_for(kind, spec)
    clean = _validated(kind, params, _controls_of(spec or {}))
    _expect_memory(kind, taken, images_in, mask)
    raw = {**clean, "request_id": normalized}
    row = operations.executor(kind)
    if row.loads_local_model:
        images.require_local_gpu()
    if row.category == "image":
        built = _image_settings(kind, raw)
        images.refuse_adjusted(clean, built)
    elif kind == JobKind.i2v.value:
        built = videos.build_params(kind, raw, ["."])
        built.pop("image_path", None)
        built.pop("last_image_path", None)
    elif row.category == "video":
        built = videos.build_params(kind, raw)
    else:
        raise RequestError(
            400, f"{kind} cannot be checked from an image that is not in the gallery",
            code="invalid_request", field="kind",
            suggestions=["Import the file, then pass its asset id."],
        )
    if row.model_access:
        images.require_model_access(built)
    return _dry(kind, built, _would_queue(kind, built))


def _prepare_refine(body: JobCreate, info: JobKindInfo,
                    request_id: str | None) -> PreparedJob | DryRunResult:
    """Facade: one sentence becomes an ordinary inpaint_remote or image_edit job."""
    from PIL import Image as PILImage

    from ..refine import refine_defaults

    clean = _validated("refine", body.params, _refine_known())
    paths, _mask, _last = _resolve("refine", Inputs(1, 1), body.inputs)
    prompt = str(clean.get("prompt") or "")
    raw = refine_defaults(prompt, {**clean, "request_id": request_id})
    raw["parent_asset_id"] = body.inputs.images[0]
    with PILImage.open(paths[0]) as opened:
        opened.load()
        source = opened.convert("RGB")
    kind, params = _plan_refine(source, raw, paths, dry_run=body.dry_run)
    if body.dry_run:
        return _dry(kind, params, 1)
    return PreparedJob(kind, params, _handler(kind), info)


# ---- plans and replay -----------------------------------------------------------------------
class PlanRead(BaseModel):
    id: int
    plan: dict[str, Any]
    request: dict[str, Any]
    replay_of: int | None = None
    created_at: Any


class ReplayBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["exact", "latest"] = Field(
        default="exact",
        description="exact: the stored plan, resources and seed, or replay_resource_unavailable. "
                    "latest: resolve the original request against the preset's current "
                    "revision and today's resources (a new plan, recorded as an upgrade).")
    request_id: str | None = None
    dry_run: bool = False


@router.get("/plans/{plan_id}", response_model=PlanRead, responses=error_responses(404))
async def read_plan(plan_id: int) -> PlanRead:
    """An execution plan and the request that produced it. Paths are not part of a plan."""
    row = db.get_plan(plan_id)
    if row is None or row.id is None:
        raise RequestError(404, "plan not found", code="not_found", field="plan_id")
    return PlanRead(id=row.id, plan=row.plan, request=row.request, replay_of=row.replay_of,
                    created_at=row.created_at)


@router.post("/jobs/{job_id}/replay", responses=error_responses(400, 404, 409, 503))
async def replay(job_id: int, body: ReplayBody) -> JobSubmission | PreparedPlan:
    """Run a preset job again. `exact` reproduces its plan or refuses;
    `latest` makes a new plan from the same request and today's preset."""
    from ..studio import submission

    if body.mode == "exact":
        if body.dry_run:
            job = db.get_job(job_id)
            if job is None or job.plan_id is None:
                raise RequestError(409, "this job has no execution plan",
                                   code="legacy_unverified", field="job_id")
            row = db.get_plan(int(job.plan_id))
            assert row is not None
            problems = submission.replay_problems(row.plan)
            if problems:
                raise RequestError(409, problems[0]["message"],
                                   code="replay_resource_unavailable", field=problems[0]["field"],
                                   state={"problems": problems})
            return PreparedPlan(ready=True, seed=int(row.plan["seed"]["base"]), plan=row.plan)
        return await submission.replay_job(job_id, request_id=body.request_id)
    job = db.get_job(job_id)
    if job is None or job.plan_id is None:
        raise RequestError(409, "only a preset job can be upgraded to the latest preset",
                           code="legacy_unverified", field="job_id")
    row = db.get_plan(int(job.plan_id))
    if row is None:
        raise RequestError(409, "the job's plan is missing", code="not_found", field="job_id")
    original = dict(row.request)
    original.pop("revision", None)
    upgraded = JobCreate.model_validate({
        **{k: v for k, v in original.items() if k != "inputs"},
        "inputs": original.get("inputs") or {}, "dry_run": body.dry_run,
        "request_id": body.request_id,
    })
    return await create_job(upgraded)  # type: ignore[return-value]


# ---- waiting --------------------------------------------------------------------------------
def _view(job) -> JobWait:
    ids = db.asset_ids_for_job(int(job.id))
    found = {int(a.id): a for a in db.get_assets(ids) if a.id is not None}
    return JobWait(job=JobRead.of(job), settled=job.status in TERMINAL,
                   assets=[AssetRead.of(found[i]) for i in ids if i in found])


@router.get("/jobs/{job_id}/wait", responses=error_responses(404))
async def wait_job(
    job_id: int,
    timeout: float = Query(30.0, ge=0.0, le=MAX_WAIT_SECONDS,
                           description="Seconds to wait for the job to settle."),
) -> JobWait:
    """Long-poll: return once the job is done, failed or canceled, or at `timeout`.

    Always answers within `timeout` (60 s at most, so a proxy's idle limit is
    never the thing that ends the request). `settled: false` means wait again.
    """
    try:
        return await _wait_job(job_id, timeout)
    except HTTPException as exc:
        raise as_request_error(exc) from None


async def _wait_job(job_id: int, timeout: float) -> JobWait:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while True:
        job = db.get_job(job_id)
        if job is None:
            raise RequestError(
                404, "job not found", code="not_found", field="job_id",
                suggestions=["Check the job id, or submit the job again."],
            )
        if job.status in TERMINAL or loop.time() >= deadline:
            return _view(job)
        await asyncio.sleep(min(_POLL_SECONDS, max(0.0, deadline - loop.time())))
