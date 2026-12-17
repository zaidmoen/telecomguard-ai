import {useEffect,useState} from "react";
import {Link} from "react-router-dom";
import {Database,Activity,BrainCircuit,GitCompareArrows,ScanLine,ArrowRight} from "lucide-react";
import {PageHeading,StateLabel} from "../components/UI";
import {useWorkspace} from "../state/WorkspaceContext";
import {algorithms} from "../config/models";
import "./DataQuality.css";
type Dataset={rows:number;features:number;churn:number};
const base=(import.meta.env.VITE_API_BASE_URL||"/api/v1").replace(/\/+$/,"");
const stages=[
 {title:"Dataset explorer",description:"Inspect customer records and feature schema.",path:"/datasets",icon:Database},
 {title:"Data quality",description:"Audit missing values, outliers and transformations.",path:"/data-quality",icon:Activity},
 {title:"Training studio",description:"Train or load tuned classification pipelines.",path:"/training",icon:BrainCircuit},
 {title:"Model comparison",description:"Compare validation and held-out performance.",path:"/comparison",icon:GitCompareArrows},
 {title:"Prediction lab",description:"Estimate churn for an individual customer.",path:"/predictions",icon:ScanLine}
];
export default function Overview(){
 const {apiState}=useWorkspace();
 const [data,setData]=useState<Dataset|null>(null),[error,setError]=useState(""),[retry,setRetry]=useState(0);
 useEffect(()=>{const c=new AbortController();setError("");fetch(base+"/dataset-preview/",{signal:c.signal}).then(r=>{if(!r.ok)throw new Error("Dataset statistics unavailable.");return r.json();}).then(setData).catch(e=>{if(!c.signal.aborted)setError(e.message);});return()=>c.abort();},[retry]);
 const rate=data&&data.rows?100*data.churn/data.rows:0;
 return <div className="dq page-enter"><PageHeading eyebrow="TELECOM ANALYTICS" title="Customer churn intelligence" description="Explore customer data, evaluate classification models and estimate churn risk."/>
 <section className="dq-card" style={{borderLeft:"4px solid #2563eb"}}><div className="dq-heading"><div><h2>Telco Customer Churn</h2><p>Active project dataset · Binary classification · Target: Churn</p></div><StateLabel state={apiState} readyLabel="API online"/></div><div style={{display:"flex",gap:10,flexWrap:"wrap"}}><Link className="button button-primary" to="/predictions">Run a prediction <ArrowRight size={16}/></Link><Link className="button button-secondary" to="/comparison">Compare classifiers</Link></div></section>
 {error?<section className="dq-card" role="alert">{error} <button className="button button-secondary" onClick={()=>setRetry(v=>v+1)}>Retry</button></section>:!data?<p role="status">Loading dataset statistics…</p>:<><div className="dq-kpis">{[["Customer records",data.rows.toLocaleString()],["Input features",data.features],["Churn rate",rate.toFixed(2)+"%"],["Supported classifiers",algorithms.length]].map(([k,v])=><div className="dq-card" key={k}><small>{k}</small><strong>{v}</strong></div>)}</div><div className="dq-grid"><section className="dq-card"><h2>Customer distribution</h2><div className="dq-big">{rate.toFixed(2)}% <small>churn</small></div><div className="dq-track dq-balance"><i style={{width:(100-rate)+"%"}}/></div><div className="dq-axis"><span>Stay · {(data.rows-data.churn).toLocaleString()}</span><span>Churn · {data.churn.toLocaleString()}</span></div></section><section className="dq-card"><h2>Experiment protocol</h2><p>70/30 stratified split · 5-fold stratified CV · GridSearchCV with F1 refit</p><p>Training and saved-model loading are available on demand. Open Training Studio to inspect actual execution results.</p><Link className="button button-secondary" to="/training">Open training studio</Link></section></div></>}
 <section className="dq-card"><h2>Machine learning workflow</h2><div style={{display:"grid",gridTemplateColumns:"repeat(auto-fit,minmax(155px,1fr))",gap:12}}>{stages.map((s,i)=><Link key={s.path} to={s.path} style={{display:"block",border:"1px solid #dce4ee",borderRadius:8,padding:16,color:"#17283e",textDecoration:"none"}}><small style={{color:"#245bc5"}}>0{i+1}</small><div style={{margin:"12px 0",color:"#245bc5"}}><s.icon size={24}/></div><strong>{s.title}</strong><p>{s.description}</p><ArrowRight size={16}/></Link>)}</div></section>
 <section className="dq-card"><h2>Supported classifiers</h2><div className="dq-encoding">{algorithms.map(a=><div key={a.code}><strong>{a.label}</strong><small>{a.note}</small></div>)}</div></section></div>;
}
