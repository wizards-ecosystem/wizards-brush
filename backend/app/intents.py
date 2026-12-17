"""The intent compiler: a turn's intent and resulting state, made into job bodies.

Deterministic and model-free. `compile` reads the structured intent, the state
the turn leaves behind and the few facts it must ask the app (`Context`), and
returns the `POST /api/jobs` kind-form bodies to run, with every choice it made
written out for a person to read. It never reads the turn's free text except
to use it verbatim as the prompt.

The rules, in the order they apply:

* the operation picks an executor operation; `generate` becomes an edit when
  an image role is bound, and `variations` becomes an edit of the kept roles
  (a text-to-image when nothing is kept) with the target never sent as the
  image to edit, so the new pictures are not near copies of it;
* the backend is `state.settings.backend`, or the local executor when it is
  available, else the remote one;
* the prompt is `intent.prompt`, else the text; `variations` uses the prompt
  that made its target instead of the text, which asks for the variations;
* settings that are controls of the chosen kind become params, and the rest,
  like any role or input no executor can take, are listed in `unused`;
* a character bound to identity brings its attached adapters: each one that
  fits the job's model is added to `loras` at its stored scale with its
  trigger in the prompt, and each one left out is a decision saying why.
  The model is never changed to fit an adapter.

Whatever cannot be honoured as asked is refused with the intent or state
field to change, never approximated.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from . import operations
from .problems import RequestError
from .prompt_engine import count_variants
from .references import ROLES
from .sessions import Intent, SetBinding, State, StateChange

Backend = Literal["local", "remote"]
BACKEND_KEY = "backend"
ADAPTERS_KEY = "character_adapters"
FACE_DETAIL_KEY = "face_detail"
RESERVED = {
    "prompt": "The prompt comes from intent.prompt or the turn's text.",
    "batch": "The number of images comes from intent.count.",
}
OPERATIONS = {
    "generate": "Make new images from the prompt, using any identity, outfit, pose, scene "
                "or style bound in the state.",
    "edit": "Change intent.target as the prompt says, using the references bound in the "
            "state.",
    "variations": "Make intent.count new images that keep the roles in intent.keep from the "
                  "state or, when a kept role is unbound, from intent.target.",
    "inpaint": "Repaint the white area of intent.mask in intent.target.",
    "outpaint": "Extend intent.target beyond its edges.",
    "upscale": "Enlarge intent.target.",
    "remove_background": "Cut the subject of intent.target out onto transparency.",
    "other": "Not compiled; send the turn's jobs explicitly.",
}
REFUSALS = {
    "ambiguous_request": "compile was sent with jobs (field compile).",
    "not_compilable": "operation other is never compiled (field intent.operation).",
    "missing_input": "the operation needs intent.target, intent.mask or a prompt, and the "
                     "field names which.",
    "invalid_request": "intent.count above 1 for a tool, or a job the request produced was "
                       "refused; the field names the intent or state value to change.",
    "invalid_option": "state.settings.backend is not local or remote, or a setting is not "
                      "one of its control's options.",
    "out_of_range": "a setting is outside its control's range (field state.settings.<key>).",
    "invalid_type": "a setting has the wrong type (field state.settings.<key>).",
    "no_executor": "no kind runs the operation on the device asked for (a session host "
                   "never trains adapters).",
    "over_capacity": "the bound and kept roles need more images than the edit model takes.",
    "unavailable": "503: nothing can run the operation now (field intent.operation or "
                   "state.settings.backend).",
    "remote_offline": "503: state.settings.backend asks for the Remote GPU and no connected "
                      "session host runs the operation.",
}
TOOLS = {"upscale": "upscale", "remove_background": "matte"}
NEEDS_TARGET = frozenset({"edit", "variations", "inpaint", "outpaint", *TOOLS})
_NAMES = {"local": "the local GPU", "remote": "the Remote GPU"}


def _cap(text: str) -> str:
    return text[:1].upper() + text[1:]


@dataclass(frozen=True)
class Context:
    """What the compiler asks the app.

    `unavailable(kind)` says why a kind cannot run on this machine now, or
    None when it can; `host_runs(kind)` whether the connected session host
    runs it. `controls(kind)` names its settings. `target_prompt(asset)` is the
    prompt that made an asset, if one is known, and `ancestor_prompt` the
    prompt of the nearest earlier turn that had one.
    """
    unavailable: Callable[[str], str | None]
    controls: Callable[[str], Collection[str]]
    target_prompt: Callable[[int], str | None] = lambda _asset: None
    ancestor_prompt: str | None = None
    character: Callable[[int, int | None], dict[str, Any] | None] = (
        lambda _set, _revision: None)
    model: Callable[[str, Mapping[str, Any]], dict[str, Any] | None] = (
        lambda _kind, _params: None)
    host_runs: Callable[[str], bool] = lambda _kind: False


@dataclass
class Compiled:
    """The jobs to run and the account of how they were chosen.

    `blame` maps a path in the job bodies (`params.aspect`, `inputs.images`)
    to the intent or state field it came from, so a refusal from the job API
    names what the person can change.
    """
    jobs: list[dict[str, Any]]
    backend: Backend
    backend_reason: str
    prompt: str
    prompt_source: str
    decisions: list[dict[str, str]] = field(default_factory=list)
    unused: list[dict[str, str]] = field(default_factory=list)
    blame: dict[str, str] = field(default_factory=dict)

    def view(self) -> dict[str, Any]:
        return {"jobs": self.jobs, "backend": self.backend,
                "backend_reason": self.backend_reason,
                "prompt": {"text": self.prompt, "source": self.prompt_source},
                "decisions": self.decisions, "unused": self.unused}

    def field_for(self, path: str) -> str | None:
        """The request field behind a job-body path, by its longest known prefix."""
        for known in sorted(self.blame, key=len, reverse=True):
            if path == known or path.startswith(f"{known}.") or path.startswith(f"{known}["):
                return self.blame[known]
        return None


def _bad(message: str, field_name: str, code: str = "invalid_request",
         suggestions: list[str] | None = None, status: int = 400) -> RequestError:
    return RequestError(status, message, code=code, field=field_name, suggestions=suggestions)


def _plain(binding: Any) -> Any:
    return binding.model_dump() if isinstance(binding, SetBinding) else list(binding)


def _series(items: list[str]) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def _be(items: Collection[str]) -> str:
    return "is" if len(items) == 1 else "are"


def executor(operation: str, backend: str) -> operations.Executor | None:
    """The executor that runs an executor operation on a backend, tools included."""
    found = operations.executor_for(operation, backend)
    if found is not None:
        return found
    return next(iter(operations.executors(
        lambda e: e.operation == operation and e.backend == backend)), None)


class _Build:
    def __init__(self, intent: Intent, state: State, change: StateChange,
                 context: Context, text: str) -> None:
        self.intent, self.state, self.change = intent, state, change
        self.context, self.text = context, text
        self.decisions: list[dict[str, str]] = []
        self.unused: list[dict[str, str]] = []
        self.blame: dict[str, str] = {}

    def decide(self, code: str, message: str) -> None:
        self.decisions.append({"code": code, "message": message})

    def leave(self, field_name: str, reason: str) -> None:
        self.unused.append({"field": field_name, "reason": reason})

    def origin(self, role: str) -> str:
        if role in self.intent.references:
            return f"intent.references.{role}"
        return f"state.references.{role}"

    # ---- what runs ---------------------------------------------------------------------
    def bound_images(self) -> dict[str, Any]:
        return {role: value for role, value in self.state.references.items() if role in ROLES}

    def leave_unsendable_roles(self) -> None:
        for role in self.state.references:
            if role in ROLES:
                continue
            if role == "base":
                self.leave("state.references.base", "The image to edit is intent.target; a "
                                                    "base bound in the state is not sent.")
            else:
                self.leave(self.origin(role),
                           f"No edit model takes a {role} image. Describe the {role} in the "
                           "prompt instead.")

    def leave_every_role(self) -> None:
        op = self.intent.operation
        for role in self.state.references:
            self.leave(self.origin(role), f"{op} takes no references; the {role} binding "
                                          "stays in the state for later turns.")
        for role in self.intent.keep:
            self.leave("intent.keep", f"{op} takes no references, so {role} is not sent.")

    def variation_roles(self) -> dict[str, Any]:
        target = self.intent.target
        assert target is not None
        bound = self.bound_images()
        here = set(self.intent.references) | {
            role for role, value in self.change.references.items() if value is not None}
        sent: dict[str, Any] = {}
        from_target: list[str] = []
        for role in self.intent.keep:
            if role not in ROLES:
                self.leave("intent.keep", f"{role} cannot be kept as an image: no edit model "
                                          f"takes a {role} reference.")
            elif role in bound:
                sent[role] = bound[role]
                self.blame[f"inputs.references.{role}"] = self.origin(role)
            else:
                sent[role] = [target]
                from_target.append(role)
                self.blame[f"inputs.references.{role}"] = "intent.target"
        for unbound in from_target:
            self.decide(f"{unbound}_from_target",
                        f"No {unbound} is bound, so the target image is used as the {unbound} "
                        "reference.")
        for name in ROLES:
            if name in bound and name in here and name not in sent:
                sent[name] = bound[name]
                self.blame[f"inputs.references.{name}"] = self.origin(name)
        dropped = [role for role in ROLES if role in bound and role not in sent]
        if dropped:
            them = "it" if len(dropped) == 1 else "them"
            self.decide("roles_not_kept",
                        f"{_series(dropped).capitalize()} {_be(dropped)} bound but not kept, "
                        f"so this turn does not send {them}; the state still holds {them}.")
        return sent

    def plan(self) -> tuple[str, dict[str, Any], int | None]:
        """(executor operation, references by role, base image) for the intent."""
        op = self.intent.operation
        target = self.intent.target
        if op in TOOLS or op in ("inpaint", "outpaint"):
            self.leave_every_role()
            return TOOLS.get(op, op), {}, target
        self.leave_unsendable_roles()
        if op == "variations":
            sent = self.variation_roles()
            if not sent:
                self.decide("nothing_kept",
                            "No role is kept, so the variations are made from the prompt "
                            "alone, with new seeds.")
                return "text_to_image", {}, None
            self.decide("target_not_base",
                        "The target is not sent as the image to edit, so the new images are "
                        "not near copies of it; what is kept reaches the model as references.")
            return "edit", sent, None
        bound = self.bound_images()
        for role in bound:
            self.blame[f"inputs.references.{role}"] = self.origin(role)
        self.account_for_keeps(bound, target if op == "edit" else None)
        if op == "edit":
            if bound:
                self.decide("references_from_state",
                            f"{_series(list(bound)).capitalize()} from the state "
                            f"{_be(bound)} sent with the image to edit.")
            return "edit", bound, target
        if bound:
            self.decide("generate_with_references",
                        f"{_series(list(bound)).capitalize()} {_be(bound)} bound, so the "
                        "reference edit model makes the image instead of text alone.")
            return "edit", bound, None
        return "text_to_image", {}, None

    def account_for_keeps(self, bound: Mapping[str, Any], target: int | None) -> None:
        for role in self.intent.keep:
            if role in bound:
                continue
            if role not in ROLES:
                self.leave("intent.keep", f"{role} cannot be kept as an image: no edit model "
                                          f"takes a {role} reference.")
            elif target is not None:
                self.decide(f"{role}_in_target", f"Nothing is bound to {role}; the image to "
                                                 "edit carries it.")
            else:
                self.leave("intent.keep", f"Nothing is bound to {role}, so there is nothing "
                                          "to keep. Bind a reference set or image to it.")

    # ---- where it runs -----------------------------------------------------------------
    def backend(self, op: str,
                references: Mapping[str, Any]) -> tuple[operations.Executor, Backend, str]:
        """The kind and the device it runs on. Every kind takes a device, so an
        asked-for device uses any kind of the operation that can run there, its
        own default kind first unless a requested edit model or a character
        adapter selects another kind. The fit check on that device refuses a
        model too large for it. With nothing asked, a kind runs on its default
        device when that is available, else on the other one. A kind whose model
        takes the identity character's adapter comes before one that does not:
        the model within a kind is never changed for an adapter, but the adapter
        decides between two kinds that both run."""
        asked = self.state.settings.get(BACKEND_KEY)
        if asked is not None and asked not in ("local", "remote"):
            raise RequestError(400, f"state.settings.backend is {asked!r}; it may be local, "
                                    "remote, or absent for automatic", code="invalid_option",
                               field="state.settings.backend", valid_options=["local", "remote"])
        rows = [row for row in (executor(op, "local"), executor(op, "remote")) if row is not None]
        if not rows:
            raise _bad(f"Nothing here runs {self.intent.operation}", "intent.operation",
                       "no_executor")
        fitting, who = self._adapter_kinds(rows, references)
        if asked is not None:
            return self._asked(rows, asked, fitting, who)
        rows.sort(key=lambda row: row.kind not in fitting)
        for row in rows:
            if self._why_not(row, row.backend) is None:
                if row.backend == "local":
                    return row, "local", (f"No backend was asked for, and {_NAMES['local']} "
                                          f"can run {row.kind}.")
                local_why = self._local_why(rows)
                return row, "remote", (f"No backend was asked for, and {_NAMES['local']} "
                                       f"cannot run this ({local_why}), so {_NAMES['remote']} "
                                       f"runs {row.kind}.")
        for row in rows:
            other: Backend = "remote" if row.backend == "local" else "local"
            if self._why_not(row, other) is None:
                why = self._why_not(row, row.backend)
                self._moved(row, other, f"{row.kind} cannot run on {_NAMES[row.backend]} now "
                                        f"({why})")
                return row, other, (f"No backend was asked for, and {row.kind} cannot run on "
                                    f"{_NAMES[row.backend]} ({why}), so it runs with device "
                                    f"{other}.")
        local_why = self._local_why(rows)
        remote_why = "; ".join(f"{row.kind}: {self._why_not(row, 'remote')}" for row in rows)
        raise RequestError(
            503, f"Nothing can run {self.intent.operation} now. {_cap(_NAMES['local'])}:"
                 f" {local_why} {_cap(_NAMES['remote'])}: {remote_why}",
            code="unavailable", field="intent.operation",
            suggestions=["Connect a session host or configure the local model, then retry."])

    def _adapter_kinds(self, rows: list[operations.Executor],
                       references: Mapping[str, Any]) -> tuple[set[str], str]:
        """The kinds among `rows` whose model takes an installed adapter of the
        identity character, and that character's name."""
        binding = references.get("identity")
        if not isinstance(binding, SetBinding) or not _switch(self.state, ADAPTERS_KEY):
            return set(), ""
        character = self.context.character(binding.reference_set, binding.revision)
        adapters = [a for a in (character or {}).get("adapters") or []
                    if a.get("path") is not None]
        if not character or not adapters:
            return set(), ""
        from .training.adapters import fits

        kinds: set[str] = set()
        for row in rows:
            known = set(self.context.controls(row.kind))
            if "loras" not in known:
                continue
            chosen = self.state.settings.get("model_variant")
            model = self.context.model(
                row.kind, {"model_variant": chosen} if chosen and "model_variant" in known else {})
            if model and any(fits(a, model["variant"], model["family"]) for a in adapters):
                kinds.add(row.kind)
        return kinds, str(character["name"])

    def _asked(self, rows: list[operations.Executor], asked: Backend,
               fitting: set[str], who: str) -> tuple[operations.Executor, Backend, str]:
        variant = self.state.settings.get("model_variant")
        matching: set[str] = set()
        if isinstance(variant, str) and variant:
            for row in rows:
                if row.operation != "edit" or "model_variant" not in self.context.controls(row.kind):
                    continue
                model = self.context.model(row.kind, {})
                if model and any(option["variant"] == variant for option in model["options"]):
                    matching.add(row.kind)
        ordered = sorted(rows, key=lambda row: (row.kind not in matching, row.kind not in fitting,
                                                row.backend != asked))
        for row in ordered:
            if self._why_not(row, asked) is None:
                if row.backend != asked:
                    own = next((r for r in ordered if r.backend == asked), None)
                    if own is None:
                        why = (f"{_cap(_NAMES[asked])} has no executor of its own for "
                               f"{self.intent.operation}")
                    elif (own_why := self._why_not(own, asked)) is not None:
                        why = f"{own.kind} cannot run on {_NAMES[asked]} now ({own_why})"
                    elif row.kind in matching and own.kind not in matching:
                        why = f"{row.kind} offers the requested {variant} model and {own.kind} does not"
                    else:
                        why = (f"{row.kind} runs the model {who}'s adapter is for, and "
                               f"{own.kind} does not")
                    self._moved(row, asked, why)
                    return row, asked, (f"state.settings.backend asks for {_NAMES[asked]}; "
                                        f"{row.kind} runs there with device {asked}.")
                return row, asked, f"state.settings.backend asks for {_NAMES[asked]}."
        if asked == "remote" and rows and all(row.host_refusal for row in rows):
            raise _bad(f"{self.intent.operation} cannot run on a session host: "
                       f"{rows[0].host_refusal}", "state.settings.backend", "no_executor",
                       ["Set state.settings.backend to local, or clear it with null."])
        reasons = "; ".join(f"{row.kind}: {self._why_not(row, asked)}" for row in ordered)
        raise RequestError(
            503, f"state.settings.backend asks for {_NAMES[asked]}, which cannot run "
                 f"{self.intent.operation} now: {reasons}",
            code="remote_offline" if asked == "remote" else "unavailable",
            field="state.settings.backend",
            suggestions=["Clear state.settings.backend to let the server choose."])

    def _why_not(self, row: operations.Executor, device: str) -> str | None:
        """Why `row` cannot run on `device` now, or None when it can."""
        if device == "local":
            return self.context.unavailable(row.kind)
        if row.host_refusal:
            return row.host_refusal
        return None if self.context.host_runs(row.kind) else "no connected session host runs it"

    def _local_why(self, rows: list[operations.Executor]) -> str:
        local = next((row for row in rows if row.backend == "local"), None)
        if local is None:
            return "it has no executor for this operation"
        return self._why_not(local, "local") or "it can"

    def _moved(self, row: operations.Executor, device: Backend, why: str) -> None:
        where = ("on the connected session host" if device == "remote" else "on this machine")
        self.decide(f"device_{device}", f"{why}, so {row.kind} runs {where} with device "
                                        f"{device}.")

    # ---- what it says ------------------------------------------------------------------
    def prompt(self, takes_prompt: bool) -> tuple[str, str]:
        intent = self.intent
        if not takes_prompt:
            if intent.prompt.strip():
                self.leave("intent.prompt", f"{intent.operation} takes no prompt.")
            return "", "none"
        if intent.prompt.strip():
            self.blame["params.prompt"] = "intent.prompt"
            return intent.prompt.strip(), "intent.prompt"
        if intent.operation != "variations" and self.text.strip():
            self.blame["params.prompt"] = "text"
            self.decide("prompt_from_text", "There is no intent.prompt, so the turn's text is "
                                            "the prompt.")
            return self.text.strip(), "text"
        if intent.operation == "variations":
            found = (self.context.target_prompt(intent.target)
                     if intent.target is not None else None)
            if found:
                self.blame["params.prompt"] = "intent.prompt"
                self.decide("prompt_from_target",
                            "There is no intent.prompt, so the prompt that made the target is "
                            "used again; the turn's text asks for the variations and is not "
                            "sent to the model.")
                return found, "target"
        if self.context.ancestor_prompt:
            self.blame["params.prompt"] = "intent.prompt"
            self.decide("prompt_from_ancestor", "There is no intent.prompt, so the prompt of "
                                                "the nearest earlier turn is used.")
            return self.context.ancestor_prompt, "ancestor"
        if intent.operation in ("generate", "edit", "variations"):
            raise _bad(f"{intent.operation} needs a prompt and none was given or found",
                       "intent.prompt", "missing_input",
                       ["Send intent.prompt or the turn's text."])
        return "", "none"

    def settings(self, row: operations.Executor, known: Collection[str]) -> dict[str, Any]:
        params: dict[str, Any] = {}
        keeps_framing = self.intent.operation == "edit" and row.backend == "local"
        for key, value in self.state.settings.items():
            where = f"state.settings.{key}"
            if key in (BACKEND_KEY, ADAPTERS_KEY, FACE_DETAIL_KEY):
                continue
            if key in RESERVED:
                self.leave(where, RESERVED[key])
            elif keeps_framing and key in {"aspect", "width", "height"}:
                self.leave(where, f"{row.kind} keeps the target's framing.")
            elif key in known:
                params[key] = value
                self.blame[f"params.{key}"] = where
            else:
                self.leave(where, f"{row.kind} has no {key} setting.")
        return params


def compile(intent: Intent, state: State, context: Context, *, text: str = "",
            change: StateChange | None = None) -> Compiled:
    """The jobs a turn runs, from its intent and the state it leaves behind.

    `state` is the turn's resulting state (`sessions.derive_state`) and
    `change` the turn's own state change, which says which roles this turn
    bound. Raises `RequestError` naming the intent or state field to change.
    """
    op = intent.operation
    if op == "other":
        raise _bad("an 'other' turn is not compiled; send its jobs explicitly",
                   "intent.operation", "not_compilable",
                   ["Send compile: false with jobs, or choose an operation the compiler "
                    "knows."])
    if op in NEEDS_TARGET and intent.target is None:
        raise _bad(f"{op} needs intent.target, the asset it acts on", "intent.target",
                   "missing_input")
    if op == "inpaint" and intent.mask is None:
        raise _bad("inpaint needs intent.mask: an image asset the size of the target, white "
                   "where it should change", "intent.mask", "missing_input",
                   ["Pass a shape in fractions of the target, such as intent.mask = "
                    "{box: [0.2, 0.1, 0.8, 0.6]}, or an ellipse or polygon.",
                    "Or pass a mask asset id: run {kind: \"region_mask\", inputs: {images: "
                    "[target]}, params: {region: \"face\"}} makes one for a named region.",
                    "With no region in mind, use operation edit: the prompt changes the "
                    "whole image."])
    if op in TOOLS and intent.count > 1:
        raise _bad(f"{op} makes one image from its target; intent.count must be 1",
                   "intent.count", "invalid_request")
    build = _Build(intent, state, change or StateChange(), context, text)
    if intent.target is not None and op not in NEEDS_TARGET:
        build.leave("intent.target", f"{op} makes new images; it does not act on a target.")
    if intent.mask is not None and op != "inpaint":
        build.leave("intent.mask", f"Only inpaint takes a mask; {op} does not.")
    exec_op, references, base = build.plan()
    row, backend, reason = build.backend(exec_op, references)
    known = set(context.controls(row.kind))
    prompt, source = build.prompt("prompt" in known)
    params = build.settings(row, known)
    if row.backend != backend:
        params["device"] = backend
    if prompt:
        params["prompt"] = prompt
    inputs: dict[str, Any] = {}
    if base is not None:
        inputs["images"] = [base]
        build.blame["inputs.images"] = "intent.target"
    if references:
        inputs["references"] = {role: _plain(value) for role, value in references.items()}
        build.blame["inputs.references"] = (
            "intent.references" if any(role in intent.references for role in references)
            else "intent.keep" if op == "variations" else "state.references")
    if op == "inpaint":
        inputs["mask"] = intent.mask
        build.blame["inputs.mask"] = "intent.mask"
    adapted = _apply_adapters(build, row, params, references, known)
    prompt = adapted.prompt or prompt
    if adapted.applied:
        _detail_small_faces(build, params, known, adapted.who,
                            has_identity_images=row.operation == "edit"
                            and "identity" in references)
    jobs = _spread(build, row, params, inputs, intent.count, known)
    return Compiled(jobs=jobs, backend=backend, backend_reason=reason, prompt=prompt,
                    prompt_source=source, decisions=build.decisions, unused=build.unused,
                    blame=build.blame)


def _switch(state: State, key: str) -> bool:
    value = state.settings.get(key, True)
    if not isinstance(value, bool):
        raise RequestError(400, f"state.settings.{key} must be true or false",
                           code="invalid_type", field=f"state.settings.{key}")
    return value


@dataclass(frozen=True)
class _Adapted:
    prompt: str | None = None
    applied: bool = False
    who: str = ""


def _apply_adapters(build: _Build, row: operations.Executor, params: dict[str, Any],
                    references: Mapping[str, Any], known: Collection[str]) -> _Adapted:
    """Add the identity character's fitting adapters to `params`: the new prompt
    when a trigger was added to it, and whether any adapter was applied."""
    enabled = _switch(build.state, ADAPTERS_KEY)
    binding = references.get("identity")
    if not isinstance(binding, SetBinding):
        return _Adapted()
    character = build.context.character(binding.reference_set, binding.revision)
    if not character or not character.get("adapters"):
        return _Adapted()
    from .training.adapters import fits as _fits

    who = character["name"]
    model = build.context.model(row.kind, params) if "loras" in known else None
    prompt = str(params.get("prompt") or "")
    added: list[dict[str, Any]] = []
    for adapter in character["adapters"]:
        name, scale = adapter["name"], float(adapter["scale"])
        left = f"Adapter {name} for {who} was not applied: "
        if not enabled:
            build.decide("adapter_off", left + f"state.settings.{ADAPTERS_KEY} is false. Clear "
                                               "it with null to apply it again.")
        elif model is None:
            build.decide("adapter_not_applied",
                         left + f"{row.kind} on {_NAMES[row.backend]} takes no adapters.")
        elif adapter.get("path") is None:
            build.decide("adapter_not_applied",
                         left + "its file is no longer installed in the LoRA library.")
        elif not _fits(adapter, model["variant"], model["family"]):
            fitting = [o["variant"] for o in model["options"]
                       if _fits(adapter, o["variant"], o["family"])]
            hint = (f" Set state.settings.model_variant to {fitting[0]} to use it."
                    if fitting else " No configured model here can use it.")
            build.decide("adapter_not_applied",
                         left + f"it is for {_for(adapter)}, and this job runs the "
                                f"{model['variant']} model ({model['family']}); the model is "
                                f"not changed to fit an adapter.{hint}")
        else:
            added.append({"path": adapter["path"], "weight": scale})
            trigger = adapter.get("trigger") or ""
            note = ""
            if trigger and "prompt" in params and not re.search(
                    rf"\b{re.escape(trigger)}\b", prompt, flags=re.IGNORECASE):
                prompt = f"{trigger} {prompt}".strip()
                note = f"; its trigger {trigger} was added to the front of the prompt"
            build.decide("adapter_applied",
                         f"Applied adapter {name} at {scale:g} for {who}{note}.")
    if not added:
        return _Adapted()
    present = list(params.get("loras") or [])
    paths = {str(item.get("path")) for item in present if isinstance(item, dict)}
    params["loras"] = present + [a for a in added if a["path"] not in paths]
    build.blame.setdefault("params.loras", build.origin("identity"))
    if "prompt" in params and params["prompt"] != prompt:
        params["prompt"] = prompt
        return _Adapted(prompt, True, who)
    return _Adapted(None, True, who)


_FINISH_WITH_DETAIL = {"faces", "faces + upscale"}
_FINISH_FLAGS = {"none": (False, False), "upscale": (False, True)}


def _detail_small_faces(build: _Build, params: dict[str, Any], known: Collection[str],
                        who: str, *, has_identity_images: bool) -> None:
    """Turn on the detail pass for small faces when a character's adapter was
    applied, unless state.settings.face_detail is false or the finishing set in
    the state cannot carry it."""
    key = f"state.settings.{FACE_DETAIL_KEY}"
    if not _switch(build.state, FACE_DETAIL_KEY):
        build.decide("face_detail_off", f"Small faces are not re-rendered: {key} is false. "
                                        "Clear it with null to turn it back on.")
        return
    if not {"post_detail", "detail_faces", "finish"} <= set(known):
        return
    finish = str(params.get("finish") or "none").strip().lower()
    if params.get("post_detail") is not None or finish in _FINISH_WITH_DETAIL:
        build.decide("face_detail_as_set",
                     "Face detailing is left as state.settings sets it.")
        return
    if finish == "custom":
        face, upscale = bool(params.get("post_face")), bool(params.get("post_upscale"))
    elif finish in _FINISH_FLAGS:
        face, upscale = _FINISH_FLAGS[finish]
    else:
        build.decide("face_detail_not_applied",
                     f"Small faces are not re-rendered: state.settings.finish is {finish}, "
                     "which does not combine with a detail pass. Set it to custom with "
                     "post_detail true to have both.")
        return
    params.update(finish="custom", post_detail=True, post_face=face, post_upscale=upscale,
                  detail_faces="small")
    origin = build.origin("identity")
    for name in ("finish", "post_detail", "post_face", "post_upscale", "detail_faces"):
        build.blame.setdefault(f"params.{name}", origin)
    from .generators.detailer import SMALL_FACE_FRACTION

    using = "its adapter and identity references" if has_identity_images else "its adapter"
    build.decide("face_detail_on",
                 f"Faces smaller than {SMALL_FACE_FRACTION:.1%} of the image's side are "
                 f"re-rendered after generation with the same model and {using}, so a "
                 f"full-body shot keeps {who}'s likeness. Set {key} to false to turn it off.")


def _for(adapter: Mapping[str, Any]) -> str:
    pins = list(adapter.get("variants") or [])
    family = adapter.get("family") or "an unknown family"
    return f"the {_series(pins)} model ({family})" if pins else f"{family} models"


def _spread(build: _Build, row: operations.Executor, params: dict[str, Any],
            inputs: dict[str, Any], count: int, known: Collection[str]) -> list[dict[str, Any]]:
    """`count` images: one job with a batch when the kind has one, else one job each.

    A combinatorial prompt on a kind that fans out makes one image per
    combination whatever the count, so the count is listed as unused.
    """
    kind = row.kind
    combinations = (count_variants(str(params.get("prompt") or ""))
                    if row.fans_out and params.get("combinatorial") else 1)
    if count > 1 and combinations > 1:
        build.leave("intent.count", f"The prompt is combinatorial, so one image is made for "
                                    f"each of its {combinations} combinations.")
        return [{"kind": kind, "params": params, "inputs": inputs}]
    if count == 1 or "batch" in known:
        if "batch" in known and count > 1:
            params = {**params, "batch": count}
            build.blame["params.batch"] = "intent.count"
        return [{"kind": kind, "params": params, "inputs": inputs}]
    seed = params.get("seed")
    start = seed if isinstance(seed, int) and not isinstance(seed, bool) and seed >= 0 else None
    build.decide("one_job_per_image",
                 f"{kind} has no batch setting, so {count} jobs are made, one image each"
                 + (f", with seeds {start} to {start + count - 1}." if start is not None
                    else ", each with its own random seed."))
    return [{"kind": kind, "inputs": inputs,
             "params": {**params, "seed": start + n} if start is not None else dict(params)}
            for n in range(count)]


def schema() -> dict[str, Any]:
    """One document for a client or planner: the intent's schema, the roles, the
    operations and the settings the compiler reads."""
    roles = {
        "identity": "Who the person is: a character set or face images.",
        "outfit": "What they wear: an outfit set or clothing images.",
        "pose": "How they stand or move: a pose image.",
        "scene": "Where they are: a scene set or background images.",
        "style": "How the picture looks: a style set or example images.",
        "lighting": "Recorded in the state only; no edit model takes a lighting image.",
        "composition": "Recorded in the state only; no edit model takes a composition image.",
        "base": "Recorded in the state only; the image to edit is intent.target.",
    }
    return {
        "intent": Intent.model_json_schema(),
        "state": StateChange.model_json_schema(),
        "roles": [{"role": role, "meaning": meaning, "sent_to_models": role in ROLES}
                  for role, meaning in roles.items()],
        "operations": [{"operation": op, "meaning": meaning}
                       for op, meaning in OPERATIONS.items()],
        "settings": {
            "backend": "local, remote, or absent for automatic: local when it can run the "
                       "operation, else the Remote GPU.",
            FACE_DETAIL_KEY: "true (the default) or false. When a character's adapter is "
                             "applied, its job re-renders faces smaller than about a ninth "
                             "of the image's side after generation (finish custom with "
                             "post_detail and detail_faces small), with the same model, "
                             "adapter and identity references. false leaves the finishing "
                             "as set.",
            ADAPTERS_KEY: "true (the default) or false. A character bound to identity brings "
                          "the adapters trained for it: each one that fits the job's model is "
                          "added to params.loras at its stored scale, with its trigger in the "
                          "prompt. false leaves them out; the reference images are still "
                          "sent. compiled.decisions says what was applied or why not.",
            "reserved": RESERVED,
            "controls": "Any other key that is a setting of the chosen kind (GET "
                        "/api/jobs/kinds) is passed to it and validated strictly; the rest "
                        "are listed in compiled.unused.",
        },
        "request": {
            "compile": "true: the server derives the turn's jobs; jobs must then be empty.",
            "dry_run": "true with compile: nothing is stored or queued; the answer is "
                       "{dry_run, state, compiled}.",
            "expected_plan_hash": "On compiled submit, the dry run's compiled.execution_plan_hash. "
                                  "A change is 409 plan_stale with the updated compilation.",
        },
        "refusals": REFUSALS,
    }
