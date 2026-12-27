import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../api/client";
import type { RoutingPolicy, TargetsView } from "../api/types";
import { Icon } from "../components/icons";
import { PrivacyToggle, SettingsRow, SettingsSection } from "../components/SettingsSection";
import { Button, PageHeader, Spinner } from "../components/ui";
import { FORCED_OFFLOAD_NOTE } from "../lib/offload";
import { useAppSettings } from "../lib/useAppSettings";
import { paths } from "../routes/paths";
import { useStore } from "../store/useStore";

/** Where work runs: the Remote GPU connection, the routing policy and the
 *  configured model inventory. */
export function SystemConnection() {
  const refreshSystem = useStore((s) => s.refreshSystem);
  const toast = useStore((s) => s.toast);
  const { data, load, loadError } = useAppSettings();
  const [url, setUrl] = useState<string | null>(null);
  const [secret, setSecret] = useState("");
  const [saving, setSaving] = useState(false);
  const [msg, setMsg] = useState("");
  const shownUrl = url ?? data?.remote_gpu_base_url ?? "";

  const save = async () => {
    setSaving(true);
    setMsg("");
    try {
      const res = await api.saveSettings({
        remote_gpu_base_url: shownUrl,
        remote_gpu_shared_secret: secret || undefined,
      });
      await refreshSystem();
      await load();
      setUrl(null);
      setSecret("");
      const ok = res.remote_gpu?.connected;
      setMsg(ok ? "Connected to Remote GPU" : `Saved. Remote GPU: ${res.remote_gpu?.reason || "offline"}`);
      toast(ok ? "Connected to Remote GPU" : "Saved (Remote GPU offline)", ok ? "success" : "info");
    } catch (e) {
      setMsg(`Error: ${e}`);
      toast(`${e}`, "error");
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="page-shell page-pad mx-auto max-w-5xl">
      <PageHeader
        kicker="Models and hardware"
        title="Connection"
        description="Connect the Remote GPU, decide where work may run, and see which models this install is set up for."
      />
      {loadError && (
        <div className="mt-6 border-l-2 border-warn bg-warn/8 px-4 py-3 text-xs leading-relaxed text-warn">
          The protected settings could not be loaded: {loadError}. Authenticate this browser under{" "}
          <Link className="underline" to={`${paths.settings}#access`}>
            Settings, API access
          </Link>
          .
        </div>
      )}
      <div className="mt-8 space-y-12">
        <SettingsSection
          id="connections"
          icon="cloud"
          title="Remote GPU connection"
          description="Connect the Remote GPU lane used for image and video jobs."
        >
          <p className="text-xs leading-relaxed text-muted">
            A remote session is another install of this app started as a session host: the published image{" "}
            <code className="technical text-accent">ghcr.io/wizards-ecosystem/wizards-brush-remote-gpu</code>{" "}
            on GPU hardware you operate. Brush does not start or stop cloud rentals. Enter its URL below. The
            shared secret is the host's <code className="technical">API_TOKEN</code> and is sent with every
            request. See the{" "}
            <a
              className="text-accent underline hover:text-ink"
              href="https://github.com/wizards-ecosystem/wizards-brush/blob/main/docs/remote-gpu.md"
            >
              Remote GPU guide
            </a>{" "}
            for deployment and network requirements.
          </p>
          <div className="grid gap-4 md:grid-cols-2">
            <div>
              <label className="label" htmlFor="remote-gpu-url">
                Remote GPU URL
              </label>
              <input
                id="remote-gpu-url"
                className="input"
                placeholder="https://host.example"
                value={shownUrl}
                disabled={!data}
                onChange={(event) => setUrl(event.target.value)}
              />
            </div>
            <div>
              <label className="label" htmlFor="remote-gpu-secret">
                Shared secret
              </label>
              <input
                id="remote-gpu-secret"
                className="input"
                type="password"
                placeholder="Required again when the URL host changes"
                value={secret}
                disabled={!data}
                onChange={(event) => setSecret(event.target.value)}
              />
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-3">
            <Button variant="primary" icon="cloud" loading={saving} disabled={!data} onClick={save}>
              {saving ? "Testing connection…" : "Save and test"}
            </Button>
            {msg && (
              <span
                className={`flex items-center gap-2 text-sm ${msg.startsWith("Error") ? "text-danger" : "text-muted"}`}
              >
                <Icon name={msg.startsWith("Error") ? "alert" : "check"} size={15} />
                {msg}
              </span>
            )}
          </div>
        </SettingsSection>

        <RoutingSection />

        <SettingsSection
          id="models"
          icon="gpu"
          title="Model inventory"
          description="Read-only runtime configuration; edit model identifiers and tokens in the project-root .env file."
        >
          {!data ? (
            <div className="flex items-center gap-2 text-xs text-muted">
              {!loadError && <Spinner />} {loadError ? "Not available." : "Reading the configuration…"}
            </div>
          ) : (
            <div className="divide-y divide-edge border-y border-edge">
              {data.models?.map((model) => (
                <SettingsRow
                  key={`${model.lane}:${model.kind}:${model.label}`}
                  k={model.label}
                  v={model.id}
                />
              ))}
              <SettingsRow
                k="Local quant"
                v={`${data.local?.quant} · offload ${data.local?.offload ?? "auto"}`}
              />
              {data.local?.offload === "on" && (
                <p className="py-2 text-xs text-warn">{FORCED_OFFLOAD_NOTE}</p>
              )}
              <SettingsRow k="HF token" v={data.hf_token_hint || "(not set)"} />
              <SettingsRow k="Model cache" v={data.storage?.huggingface || "models/huggingface"} />
              <SettingsRow k="Tool weights" v={data.storage?.weights || "models/weights"} />
              <SettingsRow k="LoRAs" v={data.storage?.loras || "models/loras"} />
              <SettingsRow k="Generated data" v={data.storage?.output || "output"} />
              <SettingsRow k="Runtime/cache" v={data.storage?.runtime || ".runtime"} />
            </div>
          )}
          <Link to={paths.diagnosis} className="btn w-fit text-xs">
            <Icon name="info" size={15} /> Inspect readiness and hardware profile
          </Link>
        </SettingsSection>
      </div>
    </div>
  );
}

const POLICY_TOGGLES: Array<{ key: keyof RoutingPolicy; label: string; description: string }> = [
  {
    key: "remote_enabled",
    label: "Use the Remote GPU",
    description:
      "Off refuses any job that would run on the Remote GPU. Nothing is moved to this machine silently.",
  },
  {
    key: "auto_may_use_remote",
    label: "Auto may choose the Remote GPU",
    description:
      "Off means Auto picks the Remote GPU only for a request that allows it (Allow remote in the Studio).",
  },
  {
    key: "send_inputs_to_remote",
    label: "Send input images to the Remote GPU",
    description:
      "Off refuses remote jobs that would upload a source image, mask or reference, unless the request allows it.",
  },
];

/** Where jobs may run, and what each place reports it can do. Changing the
 *  policy never starts, stops or rents anything. */
function RoutingSection() {
  const toast = useStore((s) => s.toast);
  const refreshControls = useStore((s) => s.refreshControls);
  const [view, setView] = useState<TargetsView | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    let alive = true;
    api
      .targets()
      .then((v) => alive && setView(v))
      .catch((e) => alive && setError(`${e}`));
    return () => {
      alive = false;
    };
  }, []);

  const change = async (key: keyof RoutingPolicy, value: boolean) => {
    if (!view) return;
    const before = view;
    setView({ ...view, policy: { ...view.policy, [key]: value } });
    try {
      const policy = await api.setRoutingPolicy({ [key]: value });
      setView(await api.targets().catch(() => ({ ...before, policy })));
      await refreshControls();
      toast("Routing policy saved", "success");
    } catch (e) {
      setView(before);
      toast(`${e}`, "error");
    }
  };

  return (
    <SettingsSection
      id="routing"
      icon="gpu"
      title="Routing"
      description="Where a preset on Auto may run, and whether your inputs may leave this machine."
    >
      {error && <div className="text-xs text-danger">Could not read the targets: {error}</div>}
      {!view && !error && (
        <div className="flex items-center gap-2 text-xs text-muted">
          <Spinner /> Reading targets…
        </div>
      )}
      {view && (
        <>
          <div>
            {POLICY_TOGGLES.map((toggle) => (
              <PrivacyToggle
                key={toggle.key}
                label={toggle.label}
                description={toggle.description}
                checked={view.policy[toggle.key]}
                onChange={(value) => void change(toggle.key, value)}
              />
            ))}
          </div>
          <div className="grid gap-4 md:grid-cols-2" data-testid="target-summary">
            {[view.local, view.remote].map((report) => (
              <div key={report.target} className="border border-edge p-3 text-xs">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-medium">
                    {report.target === "local" ? "This machine" : "Remote GPU"}
                  </span>
                  <span className="technical text-[10px] uppercase text-muted">{report.confidence}</span>
                </div>
                <div className="technical mt-1 break-all text-[10px] text-muted">{report.identity}</div>
                {report.unavailable_reason ? (
                  <div className="mt-2 text-warn">{report.unavailable_reason}</div>
                ) : report.connected === false ? (
                  <div className="mt-2 text-muted">
                    Not connected · {report.configured_operations?.length ?? 0} operations configured
                  </div>
                ) : (
                  <div className="mt-2 text-muted">
                    {report.operations.length} operations · {report.models.length} models
                    {report.models.some((m) => m.installed === false)
                      ? ` · ${report.models.filter((m) => m.installed === false).length} not installed`
                      : ""}
                  </div>
                )}
              </div>
            ))}
          </div>
          <div className="flex items-center justify-between gap-2 text-[11px] text-muted">
            <span className="technical">capability revision {view.capability_revision.slice(0, 12)}</span>
            <Link className="text-accent underline hover:text-ink" to={paths.models}>
              Manage models and adapters
            </Link>
          </div>
        </>
      )}
    </SettingsSection>
  );
}
