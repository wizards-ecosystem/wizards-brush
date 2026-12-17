import { Link } from "react-router-dom";
import { PageHeader } from "../components/ui";
import { paths } from "../routes/paths";
import { useStore } from "../store/useStore";

export function Dashboard() {
  const specs = useStore((state) => state.specs);
  return (
    <section className="page-pad mx-auto max-w-4xl space-y-4">
      <PageHeader
        kicker="Workspaces"
        title="All processes"
        description="Open a previous generator or finishing tool."
      />
      <Link to={paths.tools} className="text-sm underline">
        Finishing tools
      </Link>
      <ul className="divide-y divide-edge border-y border-edge">
        {specs.map((spec) => (
          <li key={spec.id}>
            <Link to={paths.process(spec.id)} className="block space-y-1 px-2 py-3 hover:bg-panel2">
              <span className="block text-sm font-medium">{spec.title}</span>
              <span className="block text-xs text-fg-muted">{spec.unavailable_reason || spec.subtitle}</span>
            </Link>
          </li>
        ))}
      </ul>
      {!specs.length && (
        <p role="status" className="text-sm text-fg-muted">
          There are no processes available right now.
        </p>
      )}
    </section>
  );
}
