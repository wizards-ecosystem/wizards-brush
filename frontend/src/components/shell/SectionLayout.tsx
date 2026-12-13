import { Suspense } from "react";
import { Link, Outlet, useLocation } from "react-router-dom";
import { Spinner } from "../ui";
import { isTabCurrent, type SectionTab } from "./navigation";

/** Shown while a lazy page loads; invisible for the first few hundred ms. */
export function RouteFallback() {
  return (
    <div
      className="route-pending flex h-full min-h-40 items-center justify-center text-fg-subtle"
      role="status"
    >
      <Spinner />
      <span className="sr-only">Loading</span>
    </div>
  );
}

/** A destination with several views: a tab strip over the current view. */
export function SectionLayout({ label, tabs }: { label: string; tabs: readonly SectionTab[] }) {
  const { pathname } = useLocation();
  return (
    <div className="flex h-full min-h-0 flex-col">
      <nav
        aria-label={label}
        className="flex h-tabs shrink-0 items-stretch overflow-x-auto border-b border-edge bg-panel px-2 sm:px-4 xl:px-6"
      >
        {tabs.map((tab) => (
          <Link
            key={tab.to}
            to={tab.to}
            className="shell-tab"
            aria-current={isTabCurrent(tab, pathname) ? "page" : undefined}
          >
            {tab.label}
          </Link>
        ))}
      </nav>
      <div className="min-h-0 flex-1 overflow-y-auto">
        <Suspense fallback={<RouteFallback />}>
          <Outlet />
        </Suspense>
      </div>
    </div>
  );
}
