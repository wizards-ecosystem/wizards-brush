import { useCallback, useEffect, useState } from "react";
import { api } from "../api/client";
import type { AppSettings } from "../api/types";

/** The protected app settings, loaded once per page, with the error kept so a
 *  page can still offer what works without them (the API token form). */
export function useAppSettings() {
  const [data, setData] = useState<AppSettings | null>(null);
  const [loadError, setLoadError] = useState("");

  const load = useCallback(
    () =>
      api.getSettings().then((settings) => {
        setData(settings);
        setLoadError("");
        return settings;
      }),
    [],
  );

  useEffect(() => {
    load().catch((error) => setLoadError(`${error}`));
  }, [load]);

  return { data, setData, load, loadError };
}
