import { useEffect, useState } from "react";
import { api } from "./api";
import type { Experiment } from "../types";

// Poll the database-backed job status, even after a page refresh.
export function useExperiments() {
  const [runs, setRuns] = useState<Experiment[]>([]);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);
  useEffect(() => {
    const controller = new AbortController();
    let busy = false;
    async function refresh() {
      if (busy) return;
      busy = true;
      try {
        const data = await api.experiments(controller.signal);
        if (!controller.signal.aborted) { setRuns(data.results); setError(""); }
      } catch (e) {
        if (!controller.signal.aborted) setError(String(e));
      } finally {
        if (!controller.signal.aborted) setLoading(false);
        busy = false;
      }
    }
    void refresh();
    const timer = window.setInterval(refresh, 3000);
    return () => { controller.abort(); window.clearInterval(timer); };
  }, []);
  return {runs, error, loading};
}
