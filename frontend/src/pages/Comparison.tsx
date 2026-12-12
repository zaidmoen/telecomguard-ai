import { useState } from "react";
import { Link } from "react-router-dom";
import { PageHeading, SectionHeading, InfoNote } from "../components/UI";
import { useExperiments } from "../lib/useExperiments";
import { useWorkspace } from "../state/WorkspaceContext";

const fmt = (value?: number) => value === undefined ? "—" : value.toFixed(4);

export default function Comparison() {
  const {runs, error, loading} = useExperiments();
  const {selectedDataset} = useWorkspace();
  const [selected, setSelected] = useState<number | null>(null);
  const completed = runs.filter(run => run.status === "completed" && run.dataset === selectedDataset?.slug);
  // One best CV-ranked experiment per algorithm; never rank by held-out test scores.
  const ranked = [...completed].sort((a,b) =>
    (b.cv_results.search?.[0]?.f1_mean ?? -1) - (a.cv_results.search?.[0]?.f1_mean ?? -1));
  const models = ranked.filter((run, index) => ranked.findIndex(item => item.algorithm === run.algorithm) === index);
  const current = models.find(run => run.id === selected) ?? models[0];
  const metrics = current?.test_results;
  const roc = metrics?.roc;
  const matrix = metrics?.confusion_matrix;

  return <div className="page-enter">
    <PageHeading eyebrow="MODEL EVALUATION" title="Model Comparison"
      description="Compare training cross-validation with independent test metrics."/>
    <section className="surface-card studio-section">
      <SectionHeading title={selectedDataset?.name || "Select a dataset"}
        subtitle={models[0] ? `Best by tuned CV F1: ${models[0].algorithm}` : "No completed experiments yet"}/>
      {error && <p role="alert">{error}</p>}{loading && <p>Loading…</p>}
      <div className="ml-table-wrap"><table className="ml-table">
        <thead><tr><th>Model</th><th>Baseline CV Accuracy ± SD</th><th>Baseline CV F1 ± SD</th><th>Tuned CV F1</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th><th>AUC</th></tr></thead>
        <tbody>{models.map(run => <tr key={run.id}>
          <td><button className="text-action" onClick={() => setSelected(run.id)}>{run.algorithm}</button></td>
          <td>{fmt(run.cv_results.baseline?.accuracy_mean)} ± {fmt(run.cv_results.baseline?.accuracy_std)}</td>
          <td>{fmt(run.cv_results.baseline?.f1_mean)} ± {fmt(run.cv_results.baseline?.f1_std)}</td>
          <td>{fmt(run.cv_results.search?.[0]?.f1_mean)}</td><td>{fmt(run.test_results.accuracy)}</td>
          <td>{fmt(run.test_results.precision)}</td><td>{fmt(run.test_results.recall)}</td>
          <td>{fmt(run.test_results.f1)}</td><td>{fmt(run.test_results.roc?.auc)}</td>
        </tr>)}</tbody>
      </table></div>
      {!models.length && <Link className="text-action" to="/training">Train a model first</Link>}
    </section>
    {current && <section className="surface-card studio-section">
      <SectionHeading title={`Experiment #${current.id} · ${current.algorithm}`} subtitle={`Training rows: ${metrics?.train_rows} · Test rows: ${metrics?.test_rows}`}/>
      <div className="ml-result-grid">
        <div><h3>Confusion matrix</h3>{matrix && <table className="ml-table">
          <thead><tr><th>Actual / Predicted</th><th>0</th><th>1</th></tr></thead><tbody>
          <tr><th>0</th><td>{matrix.tn}</td><td>{matrix.fp}</td></tr>
          <tr><th>1</th><td>{matrix.fn}</td><td>{matrix.tp}</td></tr></tbody></table>}</div>
        <div><h3>ROC curve · AUC {fmt(roc?.auc)}</h3>{roc && <svg viewBox="0 0 280 260" width="100%" role="img" aria-label="Receiver operating characteristic curve">
          <path d="M35 10 V225 H260" fill="none" stroke="currentColor"/>
          <path d="M35 225 L250 10" fill="none" stroke="#94a3b8" strokeDasharray="5 4"/>
          <polyline points={roc.fpr.map((x,i) => `${35+x*215},${225-(roc.tpr[i] ?? 0)*215}`).join(" ")} fill="none" stroke="#0d9488" strokeWidth="2"/>
          <text x="120" y="250" fill="currentColor" fontSize="10">False positive rate</text>
          <text x="8" y="125" transform="rotate(-90 8 125)" fill="currentColor" fontSize="10">True positive rate</text>
          <text x="24" y="237" fill="currentColor" fontSize="10">0</text><text x="247" y="237" fill="currentColor" fontSize="10">1</text>
        </svg>}</div>
      </div>
      <h3>Best hyperparameters</h3><pre className="ml-code">{JSON.stringify(current.best_params,null,2)}</pre>
      <h3>Grid search results (training only)</h3>
      <div className="ml-table-wrap"><table className="ml-table"><thead><tr><th>Rank</th><th>Parameters</th><th>CV accuracy</th><th>CV F1 ± SD</th></tr></thead>
      <tbody>{current.cv_results.search?.map((row,i) => <tr key={i}><td>{row.rank}</td><td>{JSON.stringify(row.params)}</td><td>{fmt(row.accuracy_mean)}</td><td>{fmt(row.f1_mean)} ± {fmt(row.f1_std)}</td></tr>)}</tbody></table></div>
      <h3>Permutation feature importance</h3><p>Decrease in test ROC-AUC after shuffling each raw feature. Negative values are possible; this is not causation.</p>
      {(metrics?.feature_importance ?? []).map(item => <div className="ml-bar-row" key={item.feature}><span>{item.feature}</span>
        <meter min={-1} max={1} value={item.importance}/><strong>{fmt(item.importance)} ± {fmt(item.std)}</strong></div>)}
    </section>}
    <InfoNote>Choose the best classifier using training CV F1, not the test metrics.</InfoNote>
  </div>;
}
