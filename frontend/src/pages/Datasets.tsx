import {useEffect,useState} from "react";
import {Link} from "react-router-dom";
import {PageHeading} from "../components/UI";
import "./DataQuality.css";
type Column={name:string;type:string;missing:number;unique:number};
type Dataset={rows:number;features:number;columns:Column[];preview:Record<string,string|number|null>[];churn:number};
const base=(import.meta.env.VITE_API_BASE_URL||"/api/v1").replace(/\/+$/,"");
export default function Datasets(){
 const [data,setData]=useState<Dataset|null>(null),[error,setError]=useState(""),[retry,setRetry]=useState(0),[tab,setTab]=useState("preview"),[query,setQuery]=useState("");
 useEffect(()=>{const c=new AbortController();setError("");fetch(base+"/dataset-preview/",{signal:c.signal}).then(r=>{if(!r.ok)throw new Error("Dataset could not be loaded.");return r.json();}).then(setData).catch(e=>{if(!c.signal.aborted)setError(e.message);});return()=>c.abort();},[retry]);
 const cols=data?.columns.filter(c=>c.name.toLowerCase().includes(query.toLowerCase()))||[];
 return <div className="dq page-enter"><PageHeading eyebrow="DATA WORKSPACE" title="Dataset explorer" description="Explore the customer records used by all five churn classifiers." action={<Link className="button button-primary" to="/data-quality">Analyze data quality →</Link>}/>
 {error?<section className="dq-card" role="alert">{error} <button className="button button-secondary" onClick={()=>setRetry(v=>v+1)}>Retry</button></section>:!data?<section className="dq-card" role="status">Loading dataset…</section>:<>
 <section className="dq-card"><div className="dq-heading"><div><h2>Telco Customer Churn</h2><p>Curated dataset · Binary classification · Target: Churn</p></div><span className="counter-chip">Active training dataset</span></div><div className="dq-kpis">{[["Customer records",data.rows.toLocaleString()],["Input features",data.features],["Numeric features",data.columns.filter(c=>c.type==="numeric").length],["Churn rate",(100*data.churn/data.rows).toFixed(1)+"%"]].map(([label,value])=><div key={label}><small>{label}</small><strong>{value}</strong></div>)}</div></section>
 <section className="dq-card"><div className="dq-heading"><div><h2>Explore records</h2><p>First {data.preview.length} records after parsing and identifier exclusion.</p></div><div style={{display:"flex",gap:8}}>{["preview","schema"].map(t=><button key={t} className={"button "+(tab===t?"button-primary":"button-secondary")} onClick={()=>setTab(t)}>{t==="preview"?"Data preview":"Column schema"}</button>)}</div></div>
 <input aria-label="Filter columns" placeholder="Filter columns…" value={query} onChange={e=>setQuery(e.target.value)} style={{border:"1px solid #ccd8e6",borderRadius:8,padding:10,marginBottom:16,width:"min(100%, 320px)"}}/>
 <div className="dq-scroll">{tab==="preview"?<table style={{whiteSpace:"nowrap"}}><thead><tr><th>#</th>{cols.map(c=><th key={c.name}>{c.name}</th>)}</tr></thead><tbody>{data.preview.map((row,i)=><tr key={i}><td>{i+1}</td>{cols.map(c=><td key={c.name}>{row[c.name]===null?"Missing":String(row[c.name])}</td>)}</tr>)}</tbody></table>:<table><thead><tr><th>Column</th><th>Type</th><th>Distinct values</th><th>Missing</th></tr></thead><tbody>{cols.map(c=><tr key={c.name}><td>{c.name}</td><td>{c.type}</td><td>{c.unique}</td><td>{c.missing}</td></tr>)}</tbody></table>}</div></section>
 <section className="dq-card"><h2>Continue your analysis</h2><p>Inspect missing values, outliers and preprocessing before evaluating the classifiers.</p><div style={{display:"flex",gap:10,flexWrap:"wrap"}}><Link className="button button-primary" to="/data-quality">Data quality</Link><Link className="button button-secondary" to="/training">Training studio</Link></div></section>
 </>}</div>;
}
