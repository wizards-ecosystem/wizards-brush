import type { ReactNode } from "react";
import { Icon, type IconName } from "./icons";

export function PrivacyToggle({
  label,
  description,
  checked,
  onChange,
}: {
  label: string;
  description: string;
  checked: boolean;
  onChange: (value: boolean) => void;
}) {
  return (
    <label className="flex cursor-pointer items-center justify-between gap-4 border-y border-edge py-3 select-none">
      <span>
        <span className="block text-sm text-ink/85">{label}</span>
        <span className="mt-0.5 block text-[11px] leading-relaxed text-muted">{description}</span>
      </span>
      <input
        type="checkbox"
        className="peer sr-only"
        checked={checked}
        onChange={(event) => onChange(event.target.checked)}
      />
      <span
        className={`h-5 w-9 shrink-0 rounded-full p-0.5 transition-colors peer-focus-visible:outline-2 peer-focus-visible:outline-focus ${checked ? "bg-accent" : "bg-edge"}`}
      >
        <span
          className={`block size-4 rounded-full bg-bg transition-transform ${checked ? "translate-x-4" : ""}`}
        />
      </span>
    </label>
  );
}

export function SettingsSection({
  id,
  icon,
  title,
  description,
  children,
}: {
  id: string;
  icon: IconName;
  title: string;
  description: string;
  children: ReactNode;
}) {
  return (
    <section id={id} className="scroll-mt-6 border-t border-edge pt-5">
      <div className="mb-5 flex items-start gap-3">
        <span className="flex size-9 shrink-0 items-center justify-center rounded-[7px] bg-panel2 text-accent">
          <Icon name={icon} size={18} />
        </span>
        <div>
          <h2 className="text-lg font-semibold">{title}</h2>
          <p className="mt-0.5 text-xs leading-relaxed text-muted">{description}</p>
        </div>
      </div>
      <div className="space-y-4">{children}</div>
    </section>
  );
}

export function SettingsRow({ k, v }: { k: string; v: string }) {
  return (
    <div className="grid gap-1 py-2.5 text-sm sm:grid-cols-[140px_minmax(0,1fr)]">
      <span className="text-muted">{k}</span>
      <span className="technical break-all text-xs text-ink sm:text-right">{v}</span>
    </div>
  );
}
