import { useEffect } from "react";
import { BackendPanel } from "../components/BackendPanel";
import { PageHeader, fmtBytes } from "../components/ui";
import { useStore } from "../store/useStore";

/** Both compute lanes at a glance, and what the library takes on disk. */
export function SystemOverview() {
  const stats = useStore((s) => s.stats);
  const refreshStats = useStore((s) => s.refreshStats);
  useEffect(() => {
    void refreshStats();
  }, [refreshStats]);

  return (
    <div className="page-shell page-pad mx-auto max-w-6xl">
      <PageHeader
        kicker="Models and hardware"
        title="Overview"
        description="What each compute lane is doing, and where to look when something will not run."
      />
      <div className="mt-8">
        <BackendPanel />
      </div>
      {stats && (
        <dl className="mt-10 grid grid-cols-2 border-y border-edge md:grid-cols-4">
          {[
            ["Images", String(stats.images)],
            ["Videos", String(stats.videos)],
            ["Favorites", String(stats.favorites)],
            ["Disk used", fmtBytes(stats.disk_bytes)],
          ].map(([label, value], index) => (
            <div key={label} className={`px-4 py-3 first:pl-0 ${index > 0 ? "border-l border-edge" : ""}`}>
              <dt className="label mb-0">{label}</dt>
              <dd className="technical mt-1 text-lg">{value}</dd>
            </div>
          ))}
        </dl>
      )}
    </div>
  );
}
