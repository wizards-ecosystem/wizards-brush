import { Link } from "react-router-dom";
import { paths } from "../routes/paths";

const workspaces = [
  { to: paths.create, label: "Conversations", description: "Continue or branch an existing image session." },
  {
    to: paths.characters,
    label: "Characters and references",
    description: "Open saved character profiles, outfits, scenes and styles.",
  },
  {
    to: paths.studio,
    label: "Preset Studio",
    description: "Open a saved preset with its original controls.",
  },
  {
    to: paths.collections,
    label: "Batches, recipes and presets",
    description: "View, reuse or export saved collections.",
  },
  { to: paths.canvas, label: "Canvas", description: "Open your saved layered projects." },
  {
    to: paths.processes,
    label: "All processes and tools",
    description: "Open existing advanced generation and editing forms.",
  },
  {
    to: paths.system,
    label: "Models and hardware",
    description: "Manage models, the queue or a remote session.",
  },
];

export function Workspaces() {
  return (
    <section className="mx-auto max-w-3xl space-y-4 p-4 sm:p-8">
      <h1 className="text-3xl font-semibold">Previous workspaces</h1>
      <p className="text-sm text-fg-muted">
        Your saved work is still here. Open a workspace to continue, or return to the{" "}
        <Link className="underline" to={paths.home}>
          local Studio
        </Link>{" "}
        for a new image or clip.
      </p>
      <ul className="space-y-2">
        {workspaces.map(({ to, label, description }) => (
          <li key={to}>
            <Link
              to={to}
              className="block rounded-panel border border-edge bg-panel p-3 transition-colors hover:bg-panel2"
            >
              <span className="block text-sm font-semibold">{label}</span>
              <span className="text-xs text-fg-muted">{description}</span>
            </Link>
          </li>
        ))}
      </ul>
    </section>
  );
}
