import { useState } from "react";
import { algorithms } from "../config/models";
import { PageHeading } from "../components/UI";
import "./DataQuality.css";
import "./Comparison.css";

type Metrics = { accuracy:number; precision:number; recall:number; f1:number; cv_mean:number; cv_f1:number[]; cv_accuracy_mean:number; cv_accuracy_std:number; cv_f1_std:number; feature_importance:{feature:string;importance:number}[]; roc:{auc:number;fpr:number[];tpr:number[]}; confusion_matrix:Record<string,number>; best_params:Record<string,unknown> };
const base = (import.meta.env.VITE_API_BASE_URL || "/api/v1").replace(/\/+$/, "");
const percent = (n:number) => (n*100).toFixed(2)+"%";
export default function Comparison() {
  const [model,setModel] = useState("all");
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
  const entries=Object.entries(results);
  const colors=["#2563eb","#0f766e","#9333ea","#c2410c","#be185d"];
  const label=(key:string)=>algorithms.find(a=>a.code===key)?.label||key;
  const best=[...entries].sort((a,b)=>b[1].cv_mean-a[1].cv_mean)[0];
  const [detail,setDetail]=useState("");
  const chosen=entries.find(([k])=>k===detail)||best;
  const metrics=["accuracy","precision","recall","f1"] as const;
  return <div className="dq page-enter cmp">
    <PageHeading eyebrow="MODEL EVALUATION" title="Model comparison" description="Compare held-out performance, discrimination and cross-validation stability."/>
    <section className="dq-card cmp-toolbar"><div><h2>Evaluation workspace</h2><p>70/30 stratified split · 5-fold grid search · Saved models reused</p></div><select aria-label="Classifier" value={model} disabled={busy} onChange={e=>setModel(e.target.value)}>{algorithms.map(a=><option key={a.code} value={a.code}>{a.label}</option>)}<option value="all">All five classifiers</option></select><button className="button button-primary" disabled={busy} onClick={()=>void run()}>{busy?"Evaluating…":"Load evaluation"}</button></section>
    {error&&<p role="alert">{error}</p>}{busy&&<p role="status">Loaded {entries.length} of {model==="all"?5:1} classifiers.</p>}
    {!entries.length&&!busy&&<section className="dq-card">Load evaluation to explore measured results.</section>}
    {!!entries.length&&<>
    <div className="dq-kpis">{([["Highest CV F1","cv_mean"],["Highest test accuracy","accuracy"],["Highest test recall","recall"]] as const).map(([title,key])=>{const top=[...entries].sort((a,b)=>b[1][key]-a[1][key])[0];if(!top)return null;return <div className="dq-card" key={key}><small>{title}</small><strong>{percent(top[1][key])}</strong><p>{label(top[0])}</p></div>})}<div className="dq-card"><small>Highest ROC AUC</small><strong>{percent(Math.max(...entries.map(([,m])=>m.roc.auc)))}</strong><p>{label([...entries].sort((a,b)=>b[1].roc.auc-a[1].roc.auc)[0]?.[0]??"")}</p></div></div>
    <section className="dq-card"><h2>Held-out performance</h2><p>Four metrics per classifier · common 0–100% scale</p><div className="cmp-legend">{metrics.map((k,i)=><span key={k}><i style={{background:colors[i]}}/>{k}</span>)}</div><div className="cmp-groups">{entries.map(([key,m])=><div className="cmp-group" key={key}><div className="cmp-bars">{metrics.map((k,i)=><div key={k} style={{height:100*m[k]+"%",background:colors[i]}} title={k+": "+percent(m[k])}><span>{Math.round(100*m[k])}%</span></div>)}</div><small>{label(key)}</small></div>)}</div></section>
    <div className="dq-grid"><section className="dq-card"><h2>ROC curves</h2><p>Discrimination across thresholds</p><svg viewBox="0 0 340 300" role="img" aria-label="Combined ROC curves">{[0,.25,.5,.75,1].map(v=><g key={v}><path d={`M40 ${260-230*v} H310 M${40+270*v} 30 V260`} stroke="#e2e8f0"/><text x="32" y={264-230*v} textAnchor="end" fontSize="10">{v}</text><text x={40+270*v} y="275" textAnchor="middle" fontSize="10">{v}</text></g>)}<path d="M40 260 L310 30" stroke="#94a3b8" strokeDasharray="5 4"/>{entries.map(([k,m],i)=><polyline key={k} points={m.roc.fpr.map((x,j)=>(40+270*x)+","+(260-230*(m.roc.tpr[j]??0))).join(" ")} fill="none" stroke={colors[i]} strokeWidth="2"/>)}<text x="175" y="295" textAnchor="middle" fontSize="11">False positive rate</text><text x="10" y="145" transform="rotate(-90 10 145)" textAnchor="middle" fontSize="11">True positive rate</text></svg><div className="cmp-legend">{entries.map(([k,m],i)=><span key={k}><i style={{background:colors[i]}}/>{label(k)} · {percent(m.roc.auc)}</span>)}</div></section>
    <section className="dq-card"><h2>Cross-validation stability</h2><p>Mean F1 ± one standard deviation · 5 folds</p>{entries.map(([k,m],i)=><div className="cmp-cv" key={k}><div>{label(k)} <strong>{percent(m.cv_mean)} ± {percent(m.cv_f1_std)}</strong></div><svg viewBox="0 0 300 24" role="img" aria-label={label(k)+" mean F1 and standard deviation"}><line x1="0" x2="300" y1="12" y2="12" stroke="#e2e8f0"/><line x1={300*Math.max(0,m.cv_mean-m.cv_f1_std)} x2={300*Math.min(1,m.cv_mean+m.cv_f1_std)} y1="12" y2="12" stroke={colors[i]} strokeWidth="4"/><circle cx={300*m.cv_mean} cy="12" r="5" fill={colors[i]}/></svg></div>)}<div className="dq-axis"><span>0%</span><span>50%</span><span>100%</span></div></section></div>
    <section className="dq-card"><h2>Confusion matrices</h2><p>Actual rows × predicted columns · shared color scale across classifiers</p><div className="cmp-matrices">{entries.map(([k,m])=>{const max=Math.max(1,...entries.flatMap(([,v])=>Object.values(v.confusion_matrix)));return <div key={k}><h3>{label(k)}</h3><div className="cmp-matrix"><span>Actual / Pred.</span><span>Stay</span><span>Churn</span><span>Stay</span>{["tn","fp"].map(x=><b key={x} style={{background:"rgba(37,99,235,"+(.08+.75*(m.confusion_matrix[x]??0)/max)+")"}}>{m.confusion_matrix[x]}</b>)}<span>Churn</span>{["fn","tp"].map(x=><b key={x} style={{background:"rgba(37,99,235,"+(.08+.75*(m.confusion_matrix[x]??0)/max)+")"}}>{m.confusion_matrix[x]}</b>)}</div></div>})}</div></section>
    <section className="dq-card"><h2>Measured results</h2>{entries.length===5&&best&&<p>Selected by training CV F1: <strong>{label(best[0])}</strong>. Test results are not used for model selection.</p>}<div className="dq-scroll"><table><thead><tr>{["Model","CV Accuracy","CV F1","Accuracy","Precision","Recall","Test F1","AUC"].map(x=><th key={x}>{x}</th>)}</tr></thead><tbody>{entries.map(([k,m])=><tr key={k}><th>{label(k)}</th>{[m.cv_accuracy_mean,m.cv_mean,m.accuracy,m.precision,m.recall,m.f1,m.roc.auc].map((v,i)=><td key={i}>{percent(v)}</td>)}</tr>)}</tbody></table></div></section>
    {chosen&&<section className="dq-card"><div className="dq-heading"><div><h2>Feature importance & configuration</h2><p>Training-set permutation F1 decrease; not causal evidence.</p></div><select aria-label="Inspect classifier" value={chosen[0]} onChange={e=>setDetail(e.target.value)}>{entries.map(([k])=><option key={k} value={k}>{label(k)}</option>)}</select></div><div className="dq-grid"><div>{[...chosen[1].feature_importance].sort((a,b)=>Math.abs(b.importance)-Math.abs(a.importance)).slice(0,10).map(f=><div className="cmp-importance" key={f.feature}><span>{f.feature}</span><div className="cmp-diverge"><i style={{width:50*Math.abs(f.importance)/Math.max(.00001,...chosen[1].feature_importance.map(v=>Math.abs(v.importance)))+"%",left:f.importance>=0?"50%":undefined,right:f.importance<0?"50%":undefined,background:f.importance<0?"#c2410c":"#2563eb"}}/></div><strong>{f.importance.toFixed(3)}</strong></div>)}</div><div><h3>Selected hyperparameters</h3><pre style={{whiteSpace:"pre-wrap"}}>{JSON.stringify(chosen[1].best_params,null,2)}</pre><h3>CV fold F1 scores</h3><p>{chosen[1].cv_f1.map(percent).join(" · ")}</p></div></div></section>}
    </>}
  </div>;
}
