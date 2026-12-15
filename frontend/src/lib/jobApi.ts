import { api } from "../api/client";
import type { GeneratorSpec, JobCreate, JobWait } from "../api/types";
import { effectiveControlValue } from "./generators";

/**
 * Queue one job through the unified job API and resolve once it settles.
 *
 * The UI's own small helpers (an automatic mask, say) use the same path a
 * script would — POST /api/jobs, then long-poll GET /api/jobs/{id}/wait — so
 * the documented API is exercised by the app itself, not only by examples.
 * `isCancelled` lets a component stop waiting when it unmounts; the job
 * itself keeps running and stays in the Queue.
 */
export async function runJob(body: JobCreate, isCancelled: () => boolean = () => false): Promise<JobWait> {
  const { job_id } = await api.createJob(body);
  for (;;) {
    const answer = await api.waitJob(job_id, 30);
    if (answer.settled || isCancelled()) return answer;
  }
}

const libraryCopies = new WeakMap<File, number>();

/** Mark `file` as the bytes of library asset `id`, so a form names the asset instead of importing a copy. */
export function rememberAsset(file: File, id: number): File {
  libraryCopies.set(file, id);
  return file;
}

async function assetIdFor(file: File, role: "source" | "mask"): Promise<number> {
  const known = libraryCopies.get(file);
  if (known !== undefined) return known;
  const asset = await api.importAsset(file, { role });
  libraryCopies.set(file, asset.id);
  return asset.id;
}

export type FormInputs = NonNullable<JobCreate["inputs"]>;

/**
 * A form's image slots as gallery asset ids, in slot order. A file that did
 * not come from the library is imported first, once: the same File object
 * names the same asset on every later submission.
 */
export async function formInputs(
  slots: string[],
  files: Record<string, File | null | undefined>,
  mask: File | null,
): Promise<FormInputs> {
  const inputs: FormInputs = { images: [] };
  for (const slot of slots) {
    const file = files[slot];
    if (!file) continue;
    const id = await assetIdFor(file, "source");
    if (slot === "last_frame") inputs.last_frame = id;
    else inputs.images!.push(id);
  }
  if (mask) inputs.mask = await assetIdFor(mask, "mask");
  return inputs;
}

function formParams(spec: GeneratorSpec, values: Record<string, unknown>): Record<string, unknown> {
  const params: Record<string, unknown> = {};
  for (const control of spec.controls) {
    const raw = values[control.name];
    if (control.name === "prompt" || raw === undefined) continue;
    params[control.name] = control.constrained_by ? effectiveControlValue(control, values) : raw;
  }
  return params;
}

/**
 * A generator form as the `POST /api/jobs` body it submits: the kind's own
 * settings, the typed prompt and selected styles as a composition the server
 * joins, and the inputs as asset ids.
 */
export function formJobRequest(
  spec: GeneratorSpec,
  values: Record<string, unknown>,
  styles: { id: string; text: string }[],
  inputs: FormInputs,
  requestId: string,
): JobCreate {
  const body: JobCreate = { kind: spec.kind, params: formParams(spec, values), request_id: requestId };
  if (spec.controls.some((control) => control.name === "prompt")) {
    body.composition = { subject: String(values.prompt ?? ""), styles };
  }
  if (inputs.images?.length || inputs.mask != null || inputs.last_frame != null) body.inputs = inputs;
  return body;
}

/** The control a refusal names, or null when it names something else (an input, the kind). */
export function refusedControl(spec: GeneratorSpec, field: string | undefined | null): string | null {
  if (!field) return null;
  const name = field === "composition" ? "prompt" : field.split(/[.[]/)[0];
  return spec.controls.some((control) => control.name === name) ? name : null;
}

/** The first line of a failed job's error, for a toast. */
export function jobFailure(answer: JobWait): string {
  const first = (answer.job.error || answer.job.message || answer.job.status).split("\n")[0];
  return first || "the job did not finish";
}

/** A request as a runnable curl command (docs/api.md). The token header is
 *  harmless when the app sets none, so one command works either way. */
export function apiRequestText(path: string, body: unknown, origin: string, notes: string[] = []): string {
  const json = JSON.stringify(body, null, 2).replace(/'/g, "'\\''");
  return [
    ...notes.map((note) => `# ${note}`),
    `curl -X POST ${origin}${path} \\`,
    `  -H 'Content-Type: application/json' \\`,
    `  -H "X-API-Token: \${API_TOKEN:-}" \\`,
    `  -d '${json}'`,
  ].join("\n");
}

/**
 * A generator form as a `POST /api/jobs` request: only the kind's own
 * settings, which is all the strict API accepts, with the prompt as it will
 * actually be sent (styles applied). Inputs are asset ids there, not files, so
 * a kind that takes images comes with a note on how to get ids.
 */
export function jobRequestFor(
  spec: GeneratorSpec,
  values: Record<string, unknown>,
  prompt: string,
): { body: JobCreate; notes: string[] } {
  const params = formParams(spec, values);
  if (spec.controls.some((control) => control.name === "prompt")) params.prompt = prompt;
  const body: JobCreate = { kind: spec.kind, params };
  const notes: string[] = [];
  if (spec.needs_image) {
    body.inputs = { images: [], ...(spec.needs_mask ? { mask: null } : {}) };
    notes.push(
      "Put input asset ids in inputs.images" +
        (spec.needs_mask ? " and the mask's id in inputs.mask" : "") +
        "; import local files with POST /api/assets/import" +
        (spec.needs_mask ? " (role=mask for the mask)." : "."),
    );
  }
  notes.push("Then wait for it: GET /api/jobs/{job_id}/wait (see docs/api.md).");
  return { body, notes };
}

/**
 * The same form as an MCP `generate` or `edit` call. `wait: true` is in the
 * call, so the job API's "then wait" note is left off. Import notes stay.
 */
export function mcpCallText(
  spec: GeneratorSpec,
  values: Record<string, unknown>,
  prompt: string,
): { text: string; notes: string[] } {
  const { body, notes } = jobRequestFor(spec, values, prompt);
  const params = { ...(body.params ?? {}) };
  const spoken = String(params.prompt ?? prompt);
  delete params.prompt;
  const call = spec.needs_image
    ? {
        tool: "edit",
        arguments: {
          kind: spec.kind,
          instruction: spoken,
          images: ["<asset id>"],
          ...(spec.needs_mask ? { mask: "<mask asset id>" } : {}),
          ...(Object.keys(params).length ? { params } : {}),
          wait: true,
        },
      }
    : {
        tool: "generate",
        arguments: {
          kind: spec.kind,
          prompt: spoken,
          ...(Object.keys(params).length ? { params } : {}),
          wait: true,
        },
      };
  return {
    text: JSON.stringify(call, null, 2),
    notes: notes.filter((note) => !note.startsWith("Then wait")),
  };
}
