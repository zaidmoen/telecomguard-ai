import { useState } from "react";
import { algorithms } from "../config/models";
import { PageHeading } from "../components/UI";

type Metrics = { accuracy:number; precision:number; recall:number; f1:number; cv_mean:number; cv_f1:number[]; cv_accuracy_mean:number; cv_accuracy_std:number; cv_f1_std:number; feature_importance:{feature:string;importance:number}[]; roc:{auc:number;fpr:number[];tpr:number[]}; confusion_matrix:Record<string,number>; best_params:Record<string,unknown> };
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
      {!busy && Object.keys(results).length===5 && <p><strong>Best model: {algorithms.find(a=>a.code===Object.entries(results).sort((a,b)=>b[1].cv_mean-a[1].cv_mean)[0][0])?.label}</strong> — highest mean training cross-validation F1.</p>}
      {!Object.keys(results).length?<p>No results yet.</p>:<table style={{width:"100%",borderCollapse:"collapse",textAlign:"left"}}><thead><tr>{["Model","CV Accuracy","CV F1","Accuracy","Precision","Recall","Test F1","AUC"].map(x=><th key={x} style={{padding:10}}>{x}</th>)}</tr></thead><tbody>
      {Object.entries(results).map(([key,m])=><tr key={key}><th style={{padding:10}}>{algorithms.find(a=>a.code===key)?.label}</th>{[m.cv_accuracy_mean,m.cv_mean,m.accuracy,m.precision,m.recall,m.f1,m.roc.auc].map((v,i)=><td key={i} style={{padding:10}}>{percent(v)}</td>)}</tr>)}
      </tbody></table>}
    </section>
    {Object.entries(results).map(([key,m])=><section key={key} className="surface-card" style={{padding:24,marginTop:16}}>
      <h3>{algorithms.find(a=>a.code===key)?.label}</h3>
      <p>Cross-validation folds: {m.cv_f1.map(percent).join(" · ")}</p>
      <p>Confusion matrix: {Object.entries(m.confusion_matrix).map(([k,v])=>k.toUpperCase()+": "+v).join(" · ")}</p>
      <p>CV accuracy: {percent(m.cv_accuracy_mean)} ± {percent(m.cv_accuracy_std)} · CV F1: {percent(m.cv_mean)} ± {percent(m.cv_f1_std)}</p>
      <h4>ROC curve (AUC {percent(m.roc.auc)})</h4>
      <svg viewBox="0 0 260 240" style={{width:"100%",maxWidth:340}} role="img" aria-label="ROC curve">
        <path d="M30 10 V210 H230" stroke="currentColor" fill="none"/>
        <path d="M30 210 L230 10" stroke="gray" strokeDasharray="4 4"/>
        <polyline points={m.roc.fpr.map((x,i)=>(30+200*x)+","+(210-200*m.roc.tpr[i])).join(" ")} fill="none" stroke="#2563eb" strokeWidth="2"/>
        <text x="130" y="232" textAnchor="middle" fontSize="10" fill="currentColor">False positive rate</text>
        <text x="12" y="110" transform="rotate(-90 12 110)" textAnchor="middle" fontSize="10" fill="currentColor">True positive rate</text>
      </svg>
      <h4>Feature importance (training-set permutation F1 decrease)</h4>
      {m.feature_importance.slice(0,10).map(f=><div key={f.feature} style={{display:"flex",justifyContent:"space-between",gap:12,padding:"5px 0"}}><span>{f.feature}</span><strong>{f.importance.toFixed(4)}</strong></div>)}
      <p>Larger positive decreases indicate stronger model reliance; they do not establish causation.</p>
      <h4>Selected hyperparameters</h4><pre style={{whiteSpace:"pre-wrap"}}>{JSON.stringify(m.best_params,null,2)}</pre>
    </section>)}
  </div>;
}
