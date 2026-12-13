import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../api/client";
import type { Asset, AssetEvaluations } from "../api/types";
import { useStore } from "../store/useStore";
import { passMayBePending } from "./evaluations";

export type ChecksState =
  { status: "loading" } | { status: "error"; error: string } | { status: "ready"; data: AssetEvaluations };

export interface AssetChecks {
  state: ChecksState;
  /** No pass has landed yet, and one may still be queued for this new image. */
  waiting: boolean;
  rerunning: boolean;
  rerunError: string | null;
  reload: () => void;
  rerun: () => void;
}

const WAIT_POLL_MS = 15_000;

/**
 * An image's stored checks. While a just-saved image waits for its post-save
 * pass, it rereads when the library announces an asset (the pass lands as one)
 * and on a slow timer, and it subscribes to nothing otherwise.
 */
export function useAssetChecks(asset: Pick<Asset, "id" | "kind" | "job_id" | "created_at">): AssetChecks {
  const [state, setState] = useState<ChecksState>({ status: "loading" });
  const [rerunning, setRerunning] = useState(false);
  const [rerunError, setRerunError] = useState<string | null>(null);
  const ticket = useRef(0);
  const isImage = asset.kind === "image";

  const load = useCallback(() => {
    if (!isImage) return;
    const mine = ++ticket.current;
    api.evaluations(asset.id).then(
      (data) => mine === ticket.current && setState({ status: "ready", data }),
      (error) => mine === ticket.current && setState({ status: "error", error: String(error) }),
    );
  }, [asset.id, isImage]);

  const [shownId, setShownId] = useState(asset.id);
  if (shownId !== asset.id) {
    setShownId(asset.id);
    setState({ status: "loading" });
    setRerunning(false);
    setRerunError(null);
  }

  useEffect(() => {
    load();
    const tickets = ticket;
    return () => {
      tickets.current++;
    };
  }, [load]);

  const waiting = state.status === "ready" && !state.data.evaluated && passMayBePending(asset);
  const revision = useStore((s) => (waiting ? s.assetRevision : 0));
  const seen = useRef(revision);
  useEffect(() => {
    if (!waiting) return;
    if (revision !== seen.current) {
      seen.current = revision;
      load();
    }
    const timer = setInterval(load, WAIT_POLL_MS);
    return () => clearInterval(timer);
  }, [waiting, revision, load]);

  const rerun = useCallback(() => {
    const mine = ++ticket.current;
    setRerunning(true);
    setRerunError(null);
    api.runEvaluations(asset.id).then(
      (data) => {
        if (mine !== ticket.current) return;
        setRerunning(false);
        setState({ status: "ready", data });
      },
      (error) => {
        if (mine !== ticket.current) return;
        setRerunning(false);
        setRerunError(String(error));
      },
    );
  }, [asset.id]);

  return { state, waiting, rerunning, rerunError, reload: load, rerun };
}
