import { useEffect, useState } from "react";
import { algorithms } from "../config/models";
import { PageHeading } from "../components/UI";

type Field = { name: string; type: string; default: string | number; options?: string[] };
type Result = { algorithm: string; prediction: number; probability: number; threshold?: number };
const base = (import.meta.env.VITE_API_BASE_URL || "/api/v1").replace(/\/+$/, "");
export default function Predictions() {
  const [fields, setFields] = useState<Field[]>([]);
  const [values, setValues] = useState<Record<string, string | number>>({});
  const [model, setModel] = useState("random_forest");
  const [results, setResults] = useState<Result[]>([]);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [loading, setLoading] = useState(true);
  const reset = (items: Field[]) => Object.fromEntries(items.map(f => [f.name, f.default]));
  useEffect(() => {
    const controller = new AbortController();
    fetch(base + "/predictions/schema/", { signal: controller.signal })
      .then(r => { if (!r.ok) throw new Error("Could not load customer fields."); return r.json(); })
      .then((data: {fields: Field[]}) => { setFields(data.fields); setValues(reset(data.fields)); })
      .catch(e => { if (!controller.signal.aborted) setError(e.message); })
      .finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => controller.abort();
  }, []);
  async function predict() {
    setBusy(true); setError(""); setResults([]);
    try {
      const response = await fetch(base + "/predictions/", {
        method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify({algorithm: model, features: values})
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "Prediction failed.");
      setResults(data.results);
    } catch(e) { setError(e instanceof Error ? e.message : "Prediction failed."); }
    finally { setBusy(false); }
  }
  return <div className="page-enter">
    <PageHeading eyebrow="CUSTOMER ANALYTICS" title="Prediction Lab" description="Enter customer information and estimate churn using trained classifiers." />
    <div className="predictions-layout">
      <section className="surface-card prediction-form-card">
        <h2>Customer profile</h2><p>Telco customer churn dataset</p>
        <form onSubmit={e => {e.preventDefault(); void predict();}}>
          <fieldset disabled={busy || loading} style={{border:0,padding:0,margin:0,minWidth:0}}>
            <div className="prediction-field"><label htmlFor="model">Classifier</label>
              <div className="select-wrap"><select id="model" value={model} onChange={e=>{setModel(e.target.value);setResults([]);}}>
                {algorithms.map(a=><option key={a.code} value={a.code}>{a.label}</option>)}
                <option value="all">Compare all five models</option>
              </select></div>
            </div>
            {loading && <p>Loading customer fields…</p>}
            <div style={{display:"grid",gridTemplateColumns:"repeat(auto-fit,minmax(155px,1fr))",gap:16}}>
              {fields.map(f=><div className="prediction-field" key={f.name}>
                <label htmlFor={f.name}>{f.name.replace(/([a-z])([A-Z])/g,"$1 $2")}</label>
                {f.type==="select" ? <select id={f.name} className="select-wrap" style={{width:"100%",padding:10}} value={values[f.name] ?? ""} onChange={e=>{setValues(v=>({...v,[f.name]:e.target.value}));setResults([]);}}>
                  {f.options?.map(o=><option key={o}>{o}</option>)}
                </select> : <input id={f.name} className="select-wrap" style={{width:"100%",padding:10}} type="number" min="0" step="any" required value={values[f.name] ?? ""} onChange={e=>{setValues(v=>({...v,[f.name]:e.target.value}));setResults([]);}}/>}
              </div>)}
            </div>
            <div style={{display:"flex",gap:12,flexWrap:"wrap",marginTop:20}}>
              <button type="button" className="button" onClick={()=>{setValues(reset(fields));setResults([]);}}>Reset sample values</button>
              <button className="button button-primary" disabled={busy || !fields.length}>{busy?"Running model…":"Predict churn"}</button>
            </div>
          </fieldset>
        </form>
        {error && <p role="alert" style={{color:"#b91c1c",marginTop:16}}>{error}</p>}
      </section>
      <aside className="surface-card inference-result" aria-live="polite">
        <h2>Prediction results</h2>
        {!results.length && <p>{busy?"Training or loading classifier. Please wait.":"Submit a customer profile to see the model output."}</p>}
        {results.map(r=><div key={r.algorithm} style={{padding:"18px 0",borderBottom:"1px solid #dbe2ea"}}>
          <strong>{algorithms.find(a=>a.code===r.algorithm)?.label || r.algorithm}</strong>
          <h2 style={{fontSize:30,margin:"8px 0"}}>{(r.probability*100).toFixed(1)}%</h2>
          <p>Estimated churn probability · {r.prediction?"Churn":"Stay"}{r.threshold!==undefined&&<> · {r.prediction?"at or above":"below"} the {(r.threshold*100).toFixed(0)}% churn threshold</>}</p>
          <progress value={r.probability} max={1} style={{width:"100%"}}/>
        </div>)}
        <p style={{fontSize:13,marginTop:20}}>Predictions are model estimates, not guaranteed outcomes. Change any feature and run again to explore a different scenario.</p>
      </aside>
    </div>
  </div>;
}
