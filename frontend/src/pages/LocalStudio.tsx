import { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { api, markUsed } from "../api/client";
import type { Asset, Operation, PlanRequest, TargetsView } from "../api/types";
import { GalleryPicker } from "../components/GalleryPicker";
import { Button, IconButton } from "../components/ui";
import { usePreparedRun } from "../lib/usePreparedRun";
import { useSessionResults } from "../lib/useSessionResults";
import { paths } from "../routes/paths";
import { useStore } from "../store/useStore";

type Media = "image" | "video";
type Framing = "" | "portrait" | "landscape" | "square";

export function LocalStudio() {
  const capability = useStore((s) => s.system?.capability_revision);
  const [read, setRead] = useState<{ targets?: TargetsView; error?: string }>({});
  const [media, setMedia] = useState<Media>("image");
  const [modelIds, setModelIds] = useState({ image: "", video: "" });
  const [prompts, setPrompts] = useState({ image: "", video: "" });
  const [length, setLength] = useState(49);
  const [resolution, setResolution] = useState("480p");
  const [orientation, setOrientation] = useState<Framing>("");
  const [source, setSource] = useState<Asset | null>(null);
  const [sourceError, setSourceError] = useState("");
  const [uploading, setUploading] = useState(false);
  const [picking, setPicking] = useState(false);
  const latestAttempt = useRef({ image: 0, video: 0 });
  const [jobs, setJobs] = useState<Partial<Record<Media, number>>>({});

  useEffect(() => {
    let alive = true;
    api.targets().then(
      (targets) => alive && setRead({ targets }),
      (error) => alive && setRead({ error: String(error) }),
    );
    return () => {
      alive = false;
    };
  }, [capability]);

  const local = read.targets?.local;
  const video = media === "video";
  const noun = video ? "clip" : "image";
  const modelId = modelIds[media];
  const prompt = prompts[media];
  const plain: Operation = video ? "text_to_video" : "text_to_image";
  const operation: Operation = source ? (video ? "image_to_video" : "edit") : plain;
  const models = local?.models.filter((model) => model.operations?.includes(plain)) ?? [];
  const suggested = models.find((model) => model.installed) ?? models[0];
  const model = modelId ? models.find((choice) => choice.resource === modelId) : suggested;
  const supported = model?.operations?.includes(operation);
  const settings = video
    ? { resolution, num_frames: length, fps: 24, ...(!source && orientation && { orientation }) }
    : !source && orientation
      ? { aspect: { portrait: "3:4", landscape: "4:3", square: "1:1" }[orientation] }
      : null;
  const request: PlanRequest | null =
    model && supported && prompt.trim() && !local?.unavailable_reason
      ? {
          operation,
          model: model.resource,
          prompt: prompt.trim(),
          target: "local",
          allow_remote: false,
          ...(source && { inputs: { images: [source.id] } }),
          ...(settings && { settings }),
        }
      : null;
  const run = usePreparedRun(request);
  const sending = run.state.submit.status === "submitting";
  const jobIds = Object.values(jobs);
  const [resultRefresh, setResultRefresh] = useState(0);
  const jobView = useSessionResults(jobIds, resultRefresh);
  const latestJob = jobs[media];
  const result = latestJob === undefined ? null : jobView[latestJob];
  const pending = jobIds.some((id) => !jobView[id]?.settled);
  const assets = result?.assets.filter((asset) => asset.kind === media) ?? [];
  const blocked =
    local?.unavailable_reason ||
    (modelId && !model && "That model is no longer configured. Choose another.") ||
    (source &&
      model &&
      !supported &&
      "Choose a model that supports image references, or remove the reference.");
  const issue =
    run.state.submit.error?.detail ??
    (run.state.preview.forRevision === run.state.revision
      ? (run.state.preview.error?.detail ?? run.state.preview.plan?.readiness.blockers[0]?.message)
      : undefined);

  const attach = (image: Asset) => {
    setSource(image);
    setSourceError("");
    setPicking(false);
  };
  const upload = async (file: File | undefined) => {
    if (!file) return;
    setUploading(true);
    setSourceError("");
    try {
      attach(await api.importAsset(file));
    } catch (error) {
      setSourceError(String(error));
    } finally {
      setUploading(false);
    }
  };

  const generate = async () => {
    if (!request || uploading || pending) return;
    const attempt = ++latestAttempt.current[media];
    const submitted = await run.submit();
    if (submitted && latestAttempt.current[media] === attempt) {
      setJobs((previous) => ({ ...previous, [media]: submitted.job_id }));
      if (submitted.currentDraft) run.newSeed();
    }
  };

  return (
    <div className="mx-auto max-w-3xl space-y-6 p-4 sm:p-8">
      <section className="space-y-4" aria-labelledby="studio-title">
        <header className="flex flex-wrap items-end justify-between gap-3">
          <div>
            <div className="page-kicker">Runs on this computer</div>
            <h1 id="studio-title" className="text-3xl font-semibold">
              {video ? "Make a clip" : "Make an image"}
            </h1>
          </div>
          <label>
            <span className="label">Create</span>
            <select
              className="input mt-1"
              value={media}
              disabled={sending || uploading}
              onChange={(event) => setMedia(event.target.value as Media)}
            >
              <option value="image">Image</option>
              <option value="video">Video</option>
            </select>
          </label>
        </header>
        <form
          className="space-y-4 rounded-panel border border-edge bg-panel p-4"
          onSubmit={(event) => {
            event.preventDefault();
            if (run.canSubmit) void generate();
          }}
        >
          <label className="block">
            <span className="label">Model</span>
            <select
              className="input mt-1"
              value={model?.resource ?? ""}
              disabled={!models.length || sending}
              onChange={(event) => setModelIds({ ...modelIds, [media]: event.target.value })}
            >
              {!model && <option value="">{local ? "No model selected" : "Loading models…"}</option>}
              {models.map((choice) => (
                <option key={choice.resource} value={choice.resource}>
                  {choice.repo}
                  {choice.installed === false ? " · not installed" : ""}
                </option>
              ))}
            </select>
          </label>
          {read.error && (
            <p role="alert" className="text-sm text-danger">
              {read.error}
            </p>
          )}
          {local && !models.length && (
            <p className="text-sm text-fg-muted">
              {video ? (
                <>
                  No supported local clip model is enabled. Set <code>ENABLE_LOCAL_VIDEO=true</code> for the
                  Wan 2.2 TI2V 5B Diffusers model and restart Brush. See{" "}
                </>
              ) : (
                "Configure a supported local image model in "
              )}
              <Link className="underline" to={paths.models}>
                Models
              </Link>
              .
            </p>
          )}
          {blocked && (
            <p role="status" className="text-sm text-fg-muted">
              {blocked}{" "}
              {local?.unavailable_reason && (
                <Link className="underline" to={paths.diagnosis}>
                  Check hardware
                </Link>
              )}
            </p>
          )}
          <label className="block">
            <span className="label">Prompt</span>
            <textarea
              className="input mt-1 min-h-32 resize-y"
              rows={5}
              maxLength={video ? 2000 : 8000}
              value={prompt}
              onChange={(event) => setPrompts({ ...prompts, [media]: event.target.value })}
              placeholder={
                video
                  ? "Describe the scene and how it moves"
                  : source
                    ? "Describe what to change"
                    : "Describe the image you want"
              }
            />
          </label>

          <div className="space-y-2">
            <p className="label">{video ? "First frame (optional)" : "Reference image (optional)"}</p>
            {source ? (
              <div className="flex items-center gap-2 text-xs text-fg-muted">
                <img
                  className="size-12 rounded-control object-cover"
                  src={source.thumb_url || source.url}
                  alt="Source image"
                />
                <span className="min-w-0 truncate">{source.filename}</span>
                <IconButton label="Remove reference" icon="close" onClick={() => setSource(null)} />
              </div>
            ) : (
              <div className="flex flex-wrap items-center gap-2">
                <label className="btn relative cursor-pointer focus-within:ring-2 focus-within:ring-accent">
                  Upload image
                  <input
                    className="sr-only"
                    type="file"
                    accept="image/*"
                    disabled={uploading || sending}
                    onChange={(event) => {
                      const file = event.currentTarget.files?.[0];
                      event.currentTarget.value = "";
                      void upload(file);
                    }}
                  />
                </label>
                <Button type="button" disabled={uploading || sending} onClick={() => setPicking(true)}>
                  Choose from Library
                </Button>
              </div>
            )}
            {uploading && (
              <p role="status" className="text-sm text-fg-muted">
                Importing image…
              </p>
            )}
            {sourceError && (
              <p role="alert" className="text-sm text-danger">
                {sourceError}
              </p>
            )}
            <p className="text-xs text-fg-muted">
              {video
                ? "Animate a still image. Without one, start from the prompt."
                : "Use an image as the starting point for an edit."}
            </p>
          </div>

          <div className="flex flex-wrap gap-3">
            {!source && (
              <label>
                <span className="label">Framing</span>
                <select
                  className="input mt-1"
                  value={orientation}
                  onChange={(event) => setOrientation(event.target.value as Framing)}
                >
                  <option value="">Model default</option>
                  <option value="portrait">Portrait</option>
                  <option value="landscape">Landscape</option>
                  <option value="square">Square</option>
                </select>
              </label>
            )}
            {video && (
              <>
                <label>
                  <span className="label">Length</span>
                  <select
                    className="input mt-1"
                    value={length}
                    onChange={(event) => setLength(Number(event.target.value))}
                  >
                    <option value={25}>1 second</option>
                    <option value={49}>2 seconds</option>
                    <option value={97}>4 seconds</option>
                  </select>
                </label>
                <label>
                  <span className="label">Resolution</span>
                  <select
                    className="input mt-1"
                    value={resolution}
                    onChange={(event) => setResolution(event.target.value)}
                  >
                    <option value="480p">480p</option>
                    <option value="720p">720p</option>
                  </select>
                </label>
              </>
            )}
          </div>
          {video && model && (
            <p className="text-xs text-fg-muted">
              Local video uses more GPU memory than images. Start with a short 480p clip if fit is unknown.
            </p>
          )}
          {model && model.installed === false && (
            <p className="text-xs text-fg-muted">This model downloads on first use.</p>
          )}
          {issue && (
            <div role="alert" className="space-y-2 text-sm text-danger">
              <p>{issue}</p>
              <Button size="sm" type="button" onClick={run.recheck}>
                Check again
              </Button>
            </div>
          )}
          <Button
            variant="primary"
            type="submit"
            icon="make"
            disabled={!request || !run.canSubmit || uploading || pending}
            loading={sending}
          >
            {model?.installed === false ? "Download model and generate" : "Generate"}
          </Button>
        </form>
      </section>

      <section
        className="min-w-0 space-y-3 rounded-panel border border-edge bg-panel p-4"
        aria-labelledby="result-title"
      >
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h2 id="result-title" className="text-lg font-semibold">
            Result
          </h2>
          <Link className="text-sm text-fg-muted underline-offset-4 hover:underline" to={paths.library}>
            Open Library
          </Link>
        </div>

        {latestJob === undefined ? (
          <p className="text-sm text-fg-muted">Your {noun} will appear here and be saved to your Library.</p>
        ) : !result?.settled ? (
          <p role="status" className="text-sm text-fg-muted">
            {result?.job.message || `Generating ${noun}…`}{" "}
            <Button type="button" size="sm" onClick={() => setResultRefresh((version) => version + 1)}>
              Refresh result
            </Button>{" "}
            <Link className="underline" to={paths.queue}>
              Open queue
            </Link>
          </p>
        ) : result.job.status === "error" || result.job.status === "canceled" ? (
          <p role="alert" className="text-sm text-danger">
            {result.job.error || result.job.message || "Generation did not finish."}
          </p>
        ) : assets.length === 0 ? (
          <p role="status" className="text-sm text-fg-muted">
            No {noun} was saved for this run.
          </p>
        ) : (
          assets.map((asset) => (
            <figure key={asset.id} className="space-y-2">
              {video ? (
                <video
                  aria-label="Generated clip"
                  className="max-h-[70dvh] w-full rounded-control bg-bg object-contain"
                  src={asset.url}
                  controls
                  playsInline
                  preload="metadata"
                />
              ) : (
                <img
                  className="max-h-[70dvh] w-full rounded-control bg-bg object-contain"
                  src={asset.url}
                  alt="Generated image"
                />
              )}
              <figcaption className="flex flex-wrap items-center justify-between gap-2 text-xs text-fg-muted">
                <span className="min-w-0 truncate">{asset.filename}</span>
                <div className="flex flex-wrap items-center gap-2">
                  {!video && (
                    <Button type="button" size="sm" onClick={() => attach(asset)}>
                      Use as reference
                    </Button>
                  )}
                  <a
                    className="btn"
                    href={asset.url}
                    download={asset.filename}
                    onClick={() => markUsed(asset.id)}
                  >
                    Download {noun}
                  </a>
                </div>
              </figcaption>
            </figure>
          ))
        )}
      </section>

      {picking && (
        <GalleryPicker title="Choose a reference image" onPick={attach} onClose={() => setPicking(false)} />
      )}
    </div>
  );
}
