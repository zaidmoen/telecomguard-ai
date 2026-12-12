import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { PageHeading, SectionHeading, InfoNote } from "../components/UI";
import { useWorkspace } from "../state/WorkspaceContext";
import { api } from "../lib/api";
import type { SavedModel, Prediction } from "../types";

export default function Predictions() {
  const {selectedDataset} = useWorkspace();
  const [models, setModels] = useState<SavedModel[]>([]);
  const [id, setId] = useState<number | null>(null);
  const [values, setValues] = useState<Record<string,string>>({});
  const [result, setResult] = useState<Prediction | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const compatible = models.filter(model => model.dataset === selectedDataset?.slug);
  const model = compatible.find(item => item.id === id);
  useEffect(() => {
    const controller = new AbortController();
    void api.models(controller.signal).then(data => setModels(data.results)).catch(e => {
      if (!controller.signal.aborted) setError(String(e));
    });
    return () => controller.abort();
  }, []);
  useEffect(() => {setId(null); setValues({}); setResult(null);}, [selectedDataset?.slug]);
  async function submit() {
    if (!model) return;
    setBusy(true); setError(""); setResult(null);
    try {
      const features: Record<string,string|number> = {};
      for (const [name, field] of Object.entries(model.feature_schema)) {
        const value = values[name];
        if (value === undefined || value.trim() === "") throw new Error(`Enter ${name}.`);
        features[name] = field.type === "number" ? Number(value) : value;
      }
      setResult(await api.predict(model.id, model.dataset, features));
    } catch (e) {setError(String(e));} finally {setBusy(false);}
  }
  return <div className="page-enter">
    <PageHeading eyebrow="INFERENCE WORKSPACE" title="Prediction Lab" description="Predict new customer outcomes with a saved fitted pipeline."/>
    <div className="predictions-layout"><section className="surface-card prediction-form-card">
      <SectionHeading title={selectedDataset?.name || "Select a dataset"}/>
      <Link className="text-action" to="/datasets">Choose dataset</Link>
      <form onSubmit={event => {event.preventDefault(); void submit();}}>
        <label className="prediction-field">Saved model
          <select className="ml-input" value={id ?? ""} disabled={busy} onChange={event => {
            setId(event.target.value ? Number(event.target.value) : null); setValues({}); setResult(null);
          }}><option value="">Select a trained model</option>
            {compatible.map(item => <option key={item.id} value={item.id}>{item.algorithm} · run #{item.experiment_id}</option>)}</select></label>
        {!compatible.length && <p>No compatible models. <Link to="/training">Train one first.</Link></p>}
        {model && <div className="ml-field-grid">{Object.entries(model.feature_schema).map(([name,field]) =>
          <label className="prediction-field" key={name}>{name}
            {field.type === "number" ? <input className="ml-input" required type="number" step="any" disabled={busy} value={values[name] ?? ""}
              onChange={event => setValues(old => ({...old,[name]:event.target.value}))}/> :
              <select className="ml-input" required disabled={busy} value={values[name] ?? ""}
                onChange={event => setValues(old => ({...old,[name]:event.target.value}))}>
                <option value="">Choose value</option>{field.choices.map(choice => <option key={choice}>{choice}</option>)}</select>}
          </label>)}</div>}
        <button className="button button-primary" disabled={!model || busy} type="submit">{busy ? "Predicting…" : "Run prediction"}</button>
      </form>
      {error && <p role="alert">{error}</p>}
    </section><section className="surface-card inference-result">
      <SectionHeading title="Inference result"/>
      {result ? <><h3>{result.class === 1 ? "Churn predicted" : "Retention predicted"}</h3>
        <p>Predicted class: {result.class}</p><p>Churn probability: {(result.churn_probability*100).toFixed(2)}%</p>
        <p>Predicted class probability: {(result.confidence*100).toFixed(2)}%</p></> : <p>Enter features to receive a real prediction.</p>}
    </section></div>
    <InfoNote>The model is not retrained during inference. Probabilities are model estimates, not guarantees.</InfoNote>
  </div>;
}
