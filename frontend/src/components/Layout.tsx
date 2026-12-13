import { Suspense, useCallback, useRef, useState } from "react";
import { Link, Outlet, useLocation } from "react-router-dom";
import { paths } from "../routes/paths";
import { useActivityCounts } from "../store/selectors";
import { useStore } from "../store/useStore";
import { BrushMark, Icon } from "./icons";
import { ActivityButton, ActivityPopover } from "./shell/Activity";
import { NAVIGATION, isCurrent, type Destination } from "./shell/navigation";
import { RouteFallback } from "./shell/SectionLayout";
import { Toaster } from "./Toaster";

type RemoteState = "connected" | "offline" | "unconfigured";

/** Hardware status for the Models and hardware entry, from the polled system
 *  report and the job counts the store already keeps. */
function useHardwareStatus() {
  const localReady = useStore((s) => !!s.system?.local_gpu?.available);
  const remote = useStore<RemoteState>((s) =>
    s.system?.remote_gpu?.connected ? "connected" : s.system?.remote_gpu?.url ? "offline" : "unconfigured",
  );
  const { running } = useActivityCounts();
  const description = [
    localReady ? "local GPU ready" : "local GPU unavailable",
    remote === "connected"
      ? "Remote GPU connected"
      : remote === "offline"
        ? "Remote GPU not connected"
        : "no Remote GPU configured",
    running ? `${running} running` : "",
  ]
    .filter(Boolean)
    .join(", ");
  return { localReady, remote, running, description };
}

function StatusDots({ localReady, remote }: { localReady: boolean; remote: RemoteState }) {
  return (
    <span className="flex items-center gap-1" aria-hidden="true">
      <span className={`size-1.5 rounded-full ${localReady ? "bg-ok" : "border border-danger"}`} />
      {remote !== "unconfigured" && (
        <span
          className={`size-1.5 rounded-full ${remote === "connected" ? "bg-accent2" : "border border-danger"}`}
        />
      )}
    </span>
  );
}

type Hardware = ReturnType<typeof useHardwareStatus>;

function NavItem({
  destination,
  variant,
  pathname,
  hardware,
}: {
  destination: Destination;
  variant: "rail" | "bar";
  pathname: string;
  hardware?: Hardware;
}) {
  const current = isCurrent(destination, pathname);
  const isStatus = !!hardware;
  const label = hardware ? `${destination.label}: ${hardware.description}` : destination.label;
  const base =
    variant === "rail"
      ? "relative flex min-h-16 w-full flex-col items-center justify-center gap-1 px-1 py-2 text-center text-3xs font-medium leading-tight transition-colors"
      : "relative flex min-h-16 min-w-0 flex-1 flex-col items-center justify-start gap-1 px-0.5 pt-2.5 pb-1.5 text-center text-3xs font-medium leading-tight";
  const tone = current
    ? "text-fg"
    : "text-fg-muted hover:text-fg" + (variant === "rail" ? " hover:bg-panel2" : "");
  const marker =
    variant === "rail"
      ? "absolute inset-y-3 left-0 w-[3px] bg-accent"
      : "absolute top-0 h-[3px] w-8 -skew-x-12 bg-accent";
  return (
    <Link
      to={destination.to}
      data-nav-key={destination.key}
      aria-current={current ? "page" : undefined}
      aria-label={label}
      title={isStatus ? label : undefined}
      className={`${base} ${tone}`}
    >
      {current && <span className={marker} aria-hidden="true" />}
      <span className="relative inline-flex">
        <Icon name={destination.icon} size={variant === "rail" ? 19 : 20} />
        {hardware && (
          <span className="absolute -right-2.5 -top-1">
            <StatusDots localReady={hardware.localReady} remote={hardware.remote} />
          </span>
        )}
      </span>
      <span className={isStatus ? "max-w-[8ch]" : ""}>{destination.label}</span>
    </Link>
  );
}

/** The status entry: the same link, carrying live hardware status. */
function StatusNavItem(props: { destination: Destination; variant: "rail" | "bar"; pathname: string }) {
  const hardware = useHardwareStatus();
  return <NavItem {...props} hardware={hardware} />;
}

function NavEntry(props: { destination: Destination; variant: "rail" | "bar"; pathname: string }) {
  return props.destination.placement === "status" ? <StatusNavItem {...props} /> : <NavItem {...props} />;
}

function SettingsGear({ destination, pathname }: { destination: Destination; pathname: string }) {
  const current = isCurrent(destination, pathname);
  return (
    <Link
      to={destination.to}
      data-nav-key={destination.key}
      aria-current={current ? "page" : undefined}
      aria-label={destination.label}
      title={destination.label}
      className={`flex size-11 items-center justify-center rounded-control transition-colors ${
        current ? "bg-panel2 text-fg" : "text-fg-muted hover:bg-panel2 hover:text-fg"
      }`}
    >
      <Icon name={destination.icon} size={19} />
    </Link>
  );
}

const MAIN = NAVIGATION.filter((d) => d.placement === "main");
const STATUS = NAVIGATION.filter((d) => d.placement === "status");
const GEAR = NAVIGATION.filter((d) => d.placement === "gear");

export function Layout() {
  const { pathname } = useLocation();
  const [activityOpen, setActivityOpen] = useState(false);
  const railTrigger = useRef<HTMLButtonElement>(null);
  const barTrigger = useRef<HTMLButtonElement>(null);
  const [trigger, setTrigger] = useState<"rail" | "bar">("rail");
  const [previousPath, setPreviousPath] = useState(pathname);
  if (previousPath !== pathname) {
    setPreviousPath(pathname);
    if (activityOpen) setActivityOpen(false);
  }
  const toggleFrom = useCallback(
    (from: "rail" | "bar") => () => {
      setTrigger(from);
      setActivityOpen((open) => !open);
    },
    [],
  );
  const closeActivity = useCallback(() => setActivityOpen(false), []);

  return (
    <div className="relative flex h-dvh overflow-hidden bg-bg text-fg">
      <a href="#main" className="skip-link">
        Skip to content
      </a>

      <aside
        data-shell="rail"
        className="relative z-20 hidden w-rail shrink-0 flex-col border-r border-edge bg-panel lg:flex"
      >
        <Link
          to={paths.create}
          className="flex h-[68px] shrink-0 items-center justify-center border-b border-edge text-accent"
          aria-label="The Wizard's Brush, Create"
        >
          <BrushMark className="size-9" />
        </Link>
        <nav className="flex min-h-0 flex-1 flex-col py-2" aria-label="Primary">
          {MAIN.map((d) => (
            <NavEntry key={d.key} destination={d} variant="rail" pathname={pathname} />
          ))}
          <div className="mt-auto border-t border-edge pt-1">
            <ActivityButton
              variant="rail"
              open={activityOpen && trigger === "rail"}
              onToggle={toggleFrom("rail")}
              buttonRef={railTrigger}
            />
            {STATUS.map((d) => (
              <NavEntry key={d.key} destination={d} variant="rail" pathname={pathname} />
            ))}
            <div className="flex justify-center border-t border-edge py-2">
              {GEAR.map((d) => (
                <SettingsGear key={d.key} destination={d} pathname={pathname} />
              ))}
            </div>
          </div>
        </nav>
      </aside>

      <div className="flex min-w-0 flex-1 flex-col">
        <header
          data-shell="mobile"
          className="flex h-bar shrink-0 items-center justify-between gap-2 border-b border-edge bg-panel pl-4 pr-2 lg:hidden"
        >
          <Link to={paths.create} className="min-w-0" aria-label="The Wizard's Brush, Create">
            <img
              src="/brand/brush-header-dark.svg"
              alt=""
              width="184"
              className="h-auto w-[184px] max-w-full"
            />
          </Link>
          <div className="flex shrink-0 items-center gap-1">
            <ActivityButton
              variant="bar"
              open={activityOpen && trigger === "bar"}
              onToggle={toggleFrom("bar")}
              buttonRef={barTrigger}
            />
            {GEAR.map((d) => (
              <SettingsGear key={d.key} destination={d} pathname={pathname} />
            ))}
          </div>
        </header>
        <main
          id="main"
          tabIndex={-1}
          className="min-h-0 flex-1 overflow-y-auto pb-[calc(64px+env(safe-area-inset-bottom))] outline-none lg:pb-0"
        >
          <Suspense fallback={<RouteFallback />}>
            <Outlet />
          </Suspense>
        </main>
      </div>

      <nav
        data-shell="mobile"
        className="fixed inset-x-0 bottom-0 z-30 flex border-t border-edge bg-panel/98 pb-[env(safe-area-inset-bottom)] lg:hidden"
        aria-label="Primary"
      >
        {[...MAIN, ...STATUS].map((d) => (
          <NavEntry key={d.key} destination={d} variant="bar" pathname={pathname} />
        ))}
      </nav>

      {activityOpen && (
        <ActivityPopover
          onClose={closeActivity}
          returnFocusTo={trigger === "rail" ? railTrigger : barTrigger}
        />
      )}
      <Toaster />
    </div>
  );
}
