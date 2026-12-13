import { useEffect, useState } from "react";
import { Link, Navigate, useLocation } from "react-router-dom";
import { api, saveBrowserSession } from "../api/client";
import type { UserPreset } from "../api/types";
import { Icon } from "../components/icons";
import { PrivacyToggle, SettingsRow, SettingsSection } from "../components/SettingsSection";
import { WildcardManager } from "../components/WildcardManager";
import { Button, EmptyState, PageHeader, Spinner } from "../components/ui";
import { useAppSettings } from "../lib/useAppSettings";
import { MOVED_SETTINGS_ANCHORS, paths } from "../routes/paths";
import { useStore } from "../store/useStore";

const SHORTCUTS: Array<[string, string]> = [
  ["Ctrl or Cmd + Enter", "Generate from the Studio or a process form"],
  ["Left and right arrows", "Previous and next item in the media viewer"],
  ["Up and down arrows", "Previous and next run in the queue ledger"],
  ["Ctrl or Cmd + Z", "Undo on a canvas; add Shift to redo"],
  ["Escape", "Close a dialog, the viewer or the activity panel"],
];

/** What remains once the hardware and connection settings moved to Models and
 *  hardware: privacy, reusable language, browser access, shortcuts, about. */
export function Settings() {
  const { hash } = useLocation();
  const moved = hash.slice(1);
  if (MOVED_SETTINGS_ANCHORS.has(moved)) return <Navigate replace to={`${paths.connection}#${moved}`} />;
  return <SettingsPage />;
}

function SettingsPage() {
  const system = useStore((s) => s.system);
  const refreshPresets = useStore((s) => s.refreshPresets);
  const toast = useStore((s) => s.toast);
  const { data, setData, load, loadError } = useAppSettings();
  const [apiToken, setApiToken] = useState("");
  const [savingAccess, setSavingAccess] = useState(false);
  const [presets, setPresets] = useState<UserPreset[]>([]);

  const loadPresets = () => api.userPresets().then(setPresets);
  useEffect(() => {
    loadPresets().catch(() => undefined);
  }, []);

  const delPreset = async (id: number) => {
    await api.deletePreset(id);
    await loadPresets();
    await refreshPresets();
    toast("Preset deleted", "info");
  };

  const saveExportSetting = async (name: "embed_metadata" | "embed_provenance", value: boolean) => {
    setData((current) => (current ? { ...current, [name]: value } : current));
    try {
      const updated = await api.saveSettings({ [name]: value });
      setData(updated);
      toast("File export preference saved", "success");
    } catch (error) {
      await load();
      toast(`${error}`, "error");
    }
  };

  const saveApiToken = async () => {
    setSavingAccess(true);
    try {
      await saveBrowserSession(apiToken);
      toast(
        apiToken ? "Browser session saved — reloading" : "Browser session cleared — reloading",
        "success",
      );
      setTimeout(() => location.reload(), 400);
    } catch (error) {
      toast(`${error}`, "error");
    } finally {
      setSavingAccess(false);
    }
  };

  const accessSection = (
    <SettingsSection
      id="access"
      icon="settings"
      title="API access"
      description="Authenticate this browser with backend-issued, script-inaccessible cookies. Use make browser-dev or make browser to keep that profile inside the project."
    >
      <p className="text-xs leading-relaxed text-muted">
        When the backend has <code className="technical text-accent">API_TOKEN</code> set, enter the same
        token here. It is never written to browser storage. Leave this blank and save to clear the current
        browser session.
      </p>
      <div className="flex flex-col gap-3 sm:flex-row">
        <label className="min-w-0 flex-1">
          <span className="sr-only">API token</span>
          <input
            className="input"
            type="password"
            autoComplete="off"
            spellCheck={false}
            placeholder="No browser token"
            value={apiToken}
            onChange={(event) => setApiToken(event.target.value)}
          />
        </label>
        <Button loading={savingAccess} onClick={() => void saveApiToken()}>
          Save token
        </Button>
      </div>
    </SettingsSection>
  );

  if (!data)
    return (
      <div className="page-shell page-pad mx-auto max-w-3xl">
        <PageHeader
          kicker="Workshop configuration"
          title="Settings"
          description="Authenticate this browser or wait for the workshop settings to load."
        />
        {loadError ? (
          <div className="mt-6 border-l-2 border-warn bg-warn/8 px-4 py-3 text-xs leading-relaxed text-warn">
            The protected settings could not be loaded: {loadError}
          </div>
        ) : (
          <div className="mt-6 flex items-center gap-3 text-sm text-muted">
            <Spinner /> Loading workshop settings…
          </div>
        )}
        <div className="mt-10">{accessSection}</div>
      </div>
    );

  return (
    <div className="page-shell page-pad mx-auto max-w-6xl">
      <PageHeader
        kicker="Workshop configuration"
        title="Settings"
        description="Privacy, reusable language, browser access and shortcuts."
      />

      {data.configuration_warning && (
        <div className="mb-5 mt-6 border-l-2 border-warn bg-warn/8 px-4 py-3 text-xs leading-relaxed text-warn">
          <div className="mb-1 font-medium text-ink">Configuration recovered</div>
          {data.configuration_warning}
        </div>
      )}

      <p className="mt-4 text-xs text-muted">
        The Remote GPU connection, routing and the model inventory are under{" "}
        <Link className="text-accent underline hover:text-ink" to={paths.connection}>
          Models and hardware
        </Link>
        .
      </p>

      <div className="mt-8 grid items-start gap-10 lg:grid-cols-[180px_minmax(0,1fr)]">
        <nav className="sticky top-6 hidden border-l border-edge lg:block" aria-label="Settings sections">
          {[
            ["presets", "Presets"],
            ["wildcards", "Wildcards"],
            ["files", "File metadata"],
            ["access", "API access"],
            ["shortcuts", "Shortcuts"],
            ["about", "About"],
          ].map(([id, label]) => (
            <a
              key={id}
              href={`#${id}`}
              className="block border-l-2 border-transparent px-4 py-2 text-xs text-muted hover:border-accent hover:text-ink"
            >
              {label}
            </a>
          ))}
        </nav>

        <div className="min-w-0 space-y-12">
          <SettingsSection
            id="presets"
            icon="bookmark"
            title={`Saved presets · ${presets.length}`}
            description="Prompt and style fragments saved from generator inspectors."
          >
            {presets.length === 0 ? (
              <EmptyState
                icon="bookmark"
                title="No saved presets"
                description="Use the bookmark control beside a generator prompt to keep language you want to reuse."
              />
            ) : (
              <div className="divide-y divide-edge border-y border-edge">
                {presets.map((preset) => (
                  <div key={preset.id} className="flex items-center justify-between gap-3 py-2.5">
                    <span className="min-w-0 truncate text-sm">
                      <span className="technical mr-3 text-[9px] uppercase text-muted">{preset.type}</span>
                      {preset.name}
                    </span>
                    <Button
                      variant="quiet"
                      size="sm"
                      className="text-danger"
                      icon="trash"
                      onClick={() => delPreset(preset.id)}
                    >
                      Delete
                    </Button>
                  </div>
                ))}
              </div>
            )}
          </SettingsSection>

          <SettingsSection
            id="wildcards"
            icon="braces"
            title="Wildcards"
            description="Manage the local text lists used by the prompt engine."
          >
            <WildcardManager />
          </SettingsSection>

          <SettingsSection
            id="files"
            icon="info"
            title="File metadata & provenance"
            description="Choose what new media and future exports reveal when they leave this library."
          >
            <p className="text-xs leading-relaxed text-muted">
              Reproducibility settings include the prompt, seed, model, and adapters. Provenance is the
              separate IPTC declaration that AI contributed to the pixels.
            </p>
            <PrivacyToggle
              label="Embed generation settings"
              description="Lets The Wizard's Brush and A1111-compatible tools restore the generation setup."
              checked={data.embed_metadata ?? true}
              onChange={(value) => void saveExportSetting("embed_metadata", value)}
            />
            <PrivacyToggle
              label="Embed AI provenance"
              description="Adds the standard IPTC DigitalSourceType declaration without exposing the prompt."
              checked={data.embed_provenance ?? true}
              onChange={(value) => void saveExportSetting("embed_provenance", value)}
            />
          </SettingsSection>

          {accessSection}

          <SettingsSection
            id="shortcuts"
            icon="braces"
            title="Keyboard shortcuts"
            description="Every page is reachable by keyboard; these save a few steps."
          >
            <div className="divide-y divide-edge border-y border-edge">
              {SHORTCUTS.map(([keys, action]) => (
                <SettingsRow key={keys} k={keys} v={action} />
              ))}
            </div>
          </SettingsSection>

          <SettingsSection
            id="about"
            icon="info"
            title="About The Wizard's Brush"
            description="Project version, documentation, licensing, and source."
          >
            <div className="divide-y divide-edge border-y border-edge">
              <SettingsRow k="Version" v={system?.version || "unknown"} />
              <SettingsRow k="Application license" v="Apache-2.0" />
            </div>
            <div className="flex flex-wrap gap-2">
              <a className="btn text-xs" href="https://github.com/wizards-ecosystem/wizards-brush">
                <Icon name="external" size={15} /> Source and documentation
              </a>
              <a
                className="btn text-xs"
                href="https://github.com/wizards-ecosystem/wizards-brush/blob/main/LICENSE"
              >
                <Icon name="external" size={15} /> Apache-2.0 license
              </a>
              <a className="btn text-xs" href="/third-party-notices.txt">
                <Icon name="info" size={15} /> Third-party notices
              </a>
            </div>
          </SettingsSection>
        </div>
      </div>
    </div>
  );
}
