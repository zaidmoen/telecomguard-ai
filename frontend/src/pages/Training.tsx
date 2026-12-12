import { useState } from "react";
import { Link } from "react-router-dom";
import { PageHeading, SectionHeading, InfoNote } from "../components/UI";
import { algorithms } from "../config/models";
import { useWorkspace } from "../state/WorkspaceContext";
import { useExperiments } from "../lib/useExperiments";
import { api } from "../lib/api";
import type { ModelCode } from "../types";

export default function Training() {
  const {selectedDataset, selectedModel, selectModel, apiState} = useWorkspace();
  const {runs, error, loading} = useExperiments();
  const [submitting, setSubmitting] = useState(false);
  const [message, setMessage] = useState("");
  const relevant = runs.filter(run => run.dataset === selectedDataset?.slug);

  async function train(codes: ModelCode[]) {
    if (!selectedDataset) return;
    setSubmitting(true);
    setMessage("");
    try {
      for (const code of codes) {
        const run = await api.createExperiment(selectedDataset.slug, code);
        await api.train(run.id);
      }
      setMessage("Submitted. The worker will process the experiments in order.");
    } catch (e) { setMessage(String(e)); }
    finally { setSubmitting(false); }
  }
  const disabled = submitting || loading || !!error || !selectedDataset || apiState !== "ready" ||
    relevant.some(run => (run.status === "pending" && run.queued) || run.status === "running");

  return <div className="page-enter">
    <PageHeading eyebrow="EXPERIMENT WORKSPACE" title="Training Studio"
      description="Train the five classifiers using the same reproducible evaluation protocol."/>
    <section className="surface-card studio-section">
      <SectionHeading title="01 · Select dataset"/>
      <p>{selectedDataset?.name || "Choose a curated dataset first."} <Link className="text-action" to="/datasets">Dataset library</Link></p>
      <SectionHeading title="02 · Choose classifier"/>
      <div className="model-grid">
        {algorithms.map(model => <button key={model.code} type="button"
          className={`model-option ${selectedModel === model.code ? "model-option-active" : ""}`}
          onClick={() => selectModel(model.code)}>
          <span className={`model-option-badge color-${model.color}`}>{model.short}</span>
          <span className="model-option-info"><strong>{model.label}</strong><small>{model.note}</small></span>
        </button>)}
      </div>
      <SectionHeading title="03 · Evaluation protocol"/>
      <div className="protocol-grid">
        {["70/30 stratified split","5-fold stratified CV","GridSearchCV · F1","Independent test set"].map(item =>
          <div className="protocol-tile" key={item}><strong>{item}</strong></div>)}
      </div>
      <div className="ml-actions">
        <button className="button button-primary" disabled={disabled} onClick={() => void train([selectedModel])}>Train selected model</button>
        <button className="button button-secondary" disabled={disabled} onClick={() => void train(algorithms.map(model => model.code))}>Train all five</button>
      </div>
      {message && <p role="status">{message}</p>}
    </section>
    <section className="surface-card studio-section">
      <SectionHeading title="Experiment history" subtitle="Live status · refreshes every three seconds"/>
      {error && <p role="alert">{error}</p>}
      {loading && <p>Loading experiments…</p>}
      {!loading && !relevant.length && <p>No runs for the selected dataset.</p>}
      <div className="ml-table-wrap"><table className="ml-table"><thead><tr><th>ID</th><th>Algorithm</th><th>Status</th><th>Test F1</th></tr></thead>
      <tbody>{relevant.map(run => <tr key={run.id}><td>#{run.id}</td><td>{run.algorithm}</td>
        <td>{run.status === "pending" ? (run.queued ? "queued" : "not submitted") : run.status}{run.error_message && <small> — {run.error_message}</small>}</td>
        <td>{run.test_results.f1?.toFixed(4) ?? "—"}</td></tr>)}</tbody></table></div>
      <Link className="text-action" to="/comparison">View model comparison</Link>
    </section>
    <InfoNote>Preprocessing and tuning use training folds only. A separate worker processes queued jobs.</InfoNote>
  </div>;
}
