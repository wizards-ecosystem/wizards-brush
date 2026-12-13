import { lazy, type ComponentType } from "react";

/** A page loaded on first visit. Pages export named components, so this picks
 *  the export by name for `React.lazy`, which wants a default. */
export function lazyPage<M extends Record<string, unknown>>(load: () => Promise<M>, name: keyof M & string) {
  return lazy(() => load().then((module) => ({ default: module[name] as ComponentType })));
}
