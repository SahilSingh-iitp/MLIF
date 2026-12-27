"""Local visit-level adapters. Source columns and endpoint codes require release-specific mapping."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.governance import digest,encode,fingerprint
from src.records import LAB,number
from src.targets import PROXY,AD
from src.utils.config import FEATURES
from src.analysis import availability

COHORTS=("ADNI","ADDI","CBR-SANSCOG","CBR-TLSA")
UNITS=dict(zip(FEATURES,["mm3","mm","connectivity","uptake","uptake","uptake","count","count","z","burden",
    "pg/mL","ratio","pg/mL","pg/mL","points","points","points","%","mmHg","mmHg","kg/m²","years",
    "m/s","%","%","%","min","%","count","ratio","syllables/s","ratio","ms","s","s"]))
def template(cohort):
    if cohort not in COHORTS: raise ValueError("Unsupported cohort")
    return dict(cohort=cohort,release="",study="",namespace="",id_column="",visit_date_column="",
        date_format="%Y-%m-%d",label_column="",endpoint="",labels={},missing=[""],
        features={},units_expected=UNITS,authorization_reference="",mapping_version="")

def adapt(source,config):
    c=config
    cohort=c["cohort"]
    if cohort not in COHORTS or c["endpoint"] not in [PROXY,AD]: raise ValueError("Unknown cohort or endpoint")
    required=["release","namespace","id_column","visit_date_column","label_column","authorization_reference","mapping_version"]
    if cohort=="ADDI": required.append("study")
    if any(not isinstance(c.get(k),str) or not c[k].strip() for k in required): raise ValueError("Incomplete provenance or schema mapping")
    if not c["features"] or set(c["features"])-set(FEATURES): raise ValueError("Map supported features only")
    df=pd.read_csv(source,dtype=str,keep_default_na=False)
    if ("origin" in df and df.origin.str.lower().eq("synthetic").any()) or ("cohort" in df and df.cohort.eq("Simulation").any()):
        raise ValueError("Simulation exports cannot be registered as authorized source records")
    keys=[c["id_column"],c["visit_date_column"],c["label_column"]]
    cols=keys+[spec["column"] for spec in c["features"].values()]
    if len(set(cols))!=len(cols) or not set(cols)<=set(df): raise ValueError("Missing or reused source column")
    raw_id=df[keys[0]].str.strip()
    if raw_id.isin(c["missing"]+[""]).any(): raise ValueError("Missing coded participant ID")
    # Only coded IDs should reach this adapter. Do not export the crosswalk.
    pid=raw_id.map(lambda s:fingerprint([c["namespace"],s]))
    dates=pd.to_datetime(df[keys[1]],format=c["date_format"],errors="raise").dt.normalize()
    if dates.isna().any(): raise ValueError("Missing visit date")
    codes=df[keys[2]].str.strip().map(c["labels"])
    states={"stable":0.,"MCI":.5,("AD" if c["endpoint"]==AD else "progression"):1.}
    if not codes.isin(states).all(): raise ValueError("Unmapped or incompatible endpoint. Resolve ambiguous visits before ingestion.")
    data=pd.DataFrame(dict(id=pid,date=dates.dt.strftime("%Y-%m-%d"),month=(dates-dates.groupby(pid).transform("min")).dt.days*12/365.2425,
                           cohort=cohort,cdr=codes.map(states),endpoint=c["endpoint"]))
    for k in FEATURES:
        if k not in c["features"]:
            data[k]=np.nan
            continue
        spec=c["features"][k]
        if spec.get("unit")!=UNITS[k]: raise ValueError("Harmonize units before import for "+k)
        v=df[spec["column"]].str.strip().replace(c["missing"]+spec.get("missing",[])+[""],np.nan)
        if spec.get("date_column"):
            measured=pd.to_datetime(df[spec["date_column"]].where(v.notna()),format=c["date_format"],errors="raise")
            if (v.notna() & (measured.isna() | (measured>dates))).any(): raise ValueError("Missing or future measurement date")
            data[k+"_date"]=measured.dt.strftime("%Y-%m-%d")
        data[k]=v.map(lambda x:number(k,x),na_action="ignore").astype(float)
        if k in LAB: data[k+"_unit"]=np.where(v.notna(),spec["unit"],"")
    if (data.e2+data.e4>2).any(): raise ValueError("Inconsistent allele counts")
    if data.empty or data.duplicated(["id","date"]).any(): raise ValueError("Require one row per participant and date")
    data=data.sort_values(["id","date"]).reset_index(drop=True)
    masks=pd.concat([availability(group) for _,group in data.groupby("id")])
    for name,values in masks.items(): data["available_"+name]=values
    return data

def ingest(source,mapping,out):
    source,mapping,out=map(Path,(source,mapping,out))
    if out.resolve().is_relative_to(source.resolve().parent): raise ValueError("Use a separate processed directory outside the raw folder")
    cfg=json.loads(mapping.read_text(encoding="utf8"))
    df=adapt(source,cfg)
    out.mkdir(parents=True,exist_ok=False)
    path=out/"visits.csv"
    df.to_csv(path,index=False)
    provenance=dict(mapping=cfg,raw_sha256=digest(source),mapping_sha256=digest(mapping),processed_sha256=digest(path),
                    participants=int(df.id.nunique()),visits=len(df))
    provenance["record_sha256"]=fingerprint(provenance)
    (out/"provenance.json").write_text(encode(provenance),encoding="utf8")

def processed(path):
    path=Path(path)
    meta=json.loads((path.parent/"provenance.json").read_text(encoding="utf8"))
    if meta.pop("record_sha256")!=fingerprint(meta): raise ValueError("Provenance mismatch")
    if digest(path)!=meta["processed_sha256"]: raise ValueError("Processed dataset fingerprint mismatch")
    return meta
