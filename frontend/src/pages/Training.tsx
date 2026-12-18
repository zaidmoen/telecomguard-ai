import { useState } from "react";
import { algorithms } from "../config/models";
import { PageHeading } from "../components/UI";
import { Link } from "react-router-dom";
import "./DataQuality.css";
import "./Training.css";

type Metrics = { accuracy:number; precision:number; recall:number; f1:number; cv_mean:number; cv_f1:number[]; cv_accuracy_mean:number; cv_accuracy_std:number; cv_f1_std:number; feature_importance:{feature:string;importance:number}[]; roc:{auc:number;fpr:number[];tpr:number[]}; confusion_matrix:Record<string,number>; best_params:Record<string,unknown>; threshold?:number; fold_thresholds?:number[] };
const base = (import.meta.env.VITE_API_BASE_URL || "/api/v1").replace(/\/+$/, "");
const percent = (n:number) => (n*100).toFixed(2)+"%";
export default function Training() {
  const [model,setModel] = useState("random_forest");
  const [results,setResults] = useState<Record<string,Metrics>>({});
  const [busy,setBusy] = useState(false);
  const [error,setError] = useState("");
  const [active,setActive] = useState("");
  async function run() {
    setBusy(true);setError("");setResults({});
    try {
      for(const key of model==="all"?algorithms.map(a=>a.code):[model]){
        setActive(key);
        const response=await fetch(base+"/predictions/metrics/?algorithm="+encodeURIComponent(key));
        if(!response.ok) throw new Error("Evaluation failed: "+key);
        const data:Metrics=await response.json();
        setResults(old=>({...old,[key]:data}));
      }
    }catch(e){setError(e instanceof Error?e.message:"Evaluation failed");}
    finally{setBusy(false);setActive("");}
  }
  const descriptions:Record<string,string>={naive_bayes:"Probabilistic baseline",decision_tree:"Interpretable decision rules",random_forest:"Bagged tree ensemble",xgboost:"Gradient-boosted trees",svm:"Maximum-margin classifier"};
  const entries=Object.entries(results);
  const label=(k:string)=>algorithms.find(a=>a.code===k)?.label||k;
  const planned=model==="all"?algorithms.map(a=>a.code):[model];
  return <div className="dq page-enter train-studio">
    <PageHeading eyebrow="EXPERIMENT WORKSPACE" title="Training Studio" description="Configure classifiers, execute the training pipeline and inspect measured experiment results."/>
    <div className="ts-layout"><section className="dq-card"><div className="ts-heading"><span>01</span><div><h2>Select classifiers</h2><p>Choose an individual experiment or evaluate all five models.</p></div></div>
    <div className="ts-models">{algorithms.map(a=><button type="button" key={a.code} disabled={busy} aria-pressed={model===a.code||model==="all"} className={"ts-model "+(model===a.code||model==="all"?"ts-selected":"")} onClick={()=>setModel(a.code)}><span className="ts-radio"/><div><strong>{a.label}</strong><small>{descriptions[a.code]}</small></div></button>)}</div>
    <button className={"ts-all "+(model==="all"?"ts-selected":"")} disabled={busy} aria-pressed={model==="all"} onClick={()=>setModel("all")}>Evaluate all five classifiers <strong>{model==="all"?"Selected":"Select all"}</strong></button></section>
    <section className="dq-card"><div className="ts-heading"><span>02</span><div><h2>Experiment protocol</h2><p>Fixed reproducible configuration</p></div></div><dl className="ts-config">{[["Dataset","Telco Customer Churn"],["Training / test","70% / 30% · stratified"],["Random seed","42"],["Validation","5-fold stratified CV"],["Optimization","Grid / randomized search · F1"],["Imbalance","Class weighting (searched)"],["Decision threshold","Out-of-fold F1 · nested CV"],["Preprocessing","Feature engineering · imputation · encoding · scaling"]].map(([k,v])=><div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl><p>Preprocessing and threshold selection happen within training folds. The held-out test partition is reserved for evaluation.</p><button className="button button-primary ts-run" disabled={busy} onClick={()=>void run()}>{busy?"Running experiment…":"Train or load "+(model==="all"?"all classifiers":label(model))}</button><p>Existing saved models are reused when valid. First execution may take several minutes.</p></section></div>
    <section className="dq-card"><div className="ts-heading"><span>03</span><div><h2>Execution monitor</h2><p aria-live="polite">{busy?entries.length+" of "+planned.length+" completed":entries.length?entries.length+" classifier results returned":"Ready to execute"}</p></div></div>
    <div className="ts-progress" role="progressbar" aria-label="Completed classifier requests" aria-valuemin={0} aria-valuemax={planned.length} aria-valuenow={Math.min(entries.length,planned.length)}><i style={{width:100*Math.min(entries.length,planned.length)/planned.length+"%"}}/></div>
    <div className="ts-jobs">{planned.map(k=><div key={k}><strong>{label(k)}</strong><span className={results[k]?"ts-done":active===k?"ts-running":""}>{results[k]?"Completed":active===k?"Request in progress":"Pending"}</span></div>)}</div>{error&&<p role="alert" className="ts-error">{error}</p>}</section>
    <section className="dq-card"><div className="ts-heading"><span>04</span><div><h2>Experiment results</h2><p>Validation statistics and selected hyperparameters</p></div></div>{!entries.length?<div className="ts-empty">Run an experiment to populate the measured results. No simulated metrics are displayed.</div>:<><div className="dq-scroll"><table><thead><tr>{["Classifier","Threshold","CV Accuracy","CV F1","Test Accuracy","Test F1","ROC AUC"].map(h=><th key={h}>{h}</th>)}</tr></thead><tbody>{entries.map(([k,m])=><tr key={k}><th>{label(k)}</th><td>{(m.threshold??0.5).toFixed(2)}</td>{[m.cv_accuracy_mean,m.cv_mean,m.accuracy,m.f1,m.roc.auc].map((v,i)=><td key={i}>{percent(v)}</td>)}</tr>)}</tbody></table></div><div className="ts-result-grid">{entries.map(([k,m])=><article key={k}><h3>{label(k)}</h3><p>CV F1: {percent(m.cv_mean)} ± {percent(m.cv_f1_std)} · threshold {(m.threshold??0.5).toFixed(2)}</p><div className="ts-folds">{m.cv_f1.map((v,i)=><div key={i}><strong>{percent(v)}</strong><div><i style={{height:100*v+"%"}}/></div><small>Fold {i+1}</small></div>)}</div><h3>Selected hyperparameters</h3><dl className="ts-config">{Object.entries(m.best_params).map(([name,value])=><div key={name}><dt>{name.replace(/^model__(estimator__|classifier__)?/,"")}</dt><dd>{String(value)}</dd></div>)}</dl></article>)}</div><Link className="button button-secondary" to="/comparison">Explore model comparison →</Link></>}</section>
  </div>;
}
