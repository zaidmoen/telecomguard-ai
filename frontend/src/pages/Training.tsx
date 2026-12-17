import { useState } from "react";
import { algorithms } from "../config/models";
import { PageHeading } from "../components/UI";

type Metrics = { accuracy:number; precision:number; recall:number; f1:number; cv_mean:number; cv_f1:number[]; roc:{auc:number}; confusion_matrix:Record<string,number>; best_params:Record<string,unknown> };
const base = (import.meta.env.VITE_API_BASE_URL || "/api/v1").replace(/\/+$/, "");
const percent = (n:number) => (n*100).toFixed(2)+"%";
export default function Training() {
  const [model,setModel] = useState("random_forest");
  const [results,setResults] = useState<Record<string,Metrics>>({});
  const [busy,setBusy] = useState(false);
  const [error,setError] = useState("");
  async function run() {
    setBusy(true);setError("");setResults({});
    try {
      for(const key of model==="all"?algorithms.map(a=>a.code):[model]){
        const response=await fetch(base+"/predictions/metrics/?algorithm="+encodeURIComponent(key));
        if(!response.ok) throw new Error("Evaluation failed: "+key);
        const data:Metrics=await response.json();
        setResults(old=>({...old,[key]:data}));
      }
    }catch(e){setError(e instanceof Error?e.message:"Evaluation failed");}
    finally{setBusy(false);}
  }
  return <div className="page-enter">
    <PageHeading eyebrow="MACHINE LEARNING" title="Training Studio" description="Telco churn · Stratified 70/30 split · 5-fold grid search · Held-out evaluation"/>
    <section className="surface-card" style={{padding:24}}>
      <div className="prediction-field"><label htmlFor="algorithm">Classifier</label><select id="algorithm" className="select-wrap" value={model} disabled={busy} onChange={e=>setModel(e.target.value)}>
      {algorithms.map(a=><option key={a.code} value={a.code}>{a.label}</option>)}<option value="all">All five classifiers</option></select></div>
      <button className="button button-primary" disabled={busy} onClick={()=>void run()}>{busy?"Training / evaluating…":"Train and evaluate"}</button>
      <p>First run may take several minutes. Saved models are reused on subsequent requests.</p>
      {error&&<p role="alert">{error}</p>}
    </section>
    <section className="surface-card" style={{padding:24,marginTop:20,overflowX:"auto"}}>
      <h2>Measured results</h2>
      {!Object.keys(results).length?<p>No results yet.</p>:<table style={{width:"100%",borderCollapse:"collapse",textAlign:"left"}}><thead><tr>{["Model","CV F1","Accuracy","Precision","Recall","Test F1","AUC"].map(x=><th key={x} style={{padding:10}}>{x}</th>)}</tr></thead><tbody>
      {Object.entries(results).map(([key,m])=><tr key={key}><th style={{padding:10}}>{algorithms.find(a=>a.code===key)?.label}</th>{[m.cv_mean,m.accuracy,m.precision,m.recall,m.f1,m.roc.auc].map((v,i)=><td key={i} style={{padding:10}}>{percent(v)}</td>)}</tr>)}
      </tbody></table>}
    </section>
    {Object.entries(results).map(([key,m])=><section key={key} className="surface-card" style={{padding:24,marginTop:16}}>
      <h3>{algorithms.find(a=>a.code===key)?.label}</h3>
      <p>Cross-validation folds: {m.cv_f1.map(percent).join(" · ")}</p>
      <p>Confusion matrix: {Object.entries(m.confusion_matrix).map(([k,v])=>k.toUpperCase()+": "+v).join(" · ")}</p>
      <h4>Selected hyperparameters</h4><pre style={{whiteSpace:"pre-wrap"}}>{JSON.stringify(m.best_params,null,2)}</pre>
    </section>)}
  </div>;
}
