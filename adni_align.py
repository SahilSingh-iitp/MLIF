"""Align approved, coded, release-specific tables without creating observations."""
import argparse,json
from pathlib import Path
import pandas as pd
from src.governance import digest,encode

def align(raw,config,interim):
    raw,config,interim=map(Path,(raw,config,interim))
    if interim.resolve().is_relative_to(raw.resolve()): raise ValueError("Separate raw and interim directories")
    specs=json.loads(config.read_text(encoding="utf8"))
    if "clinical" not in specs or set(specs)-{"clinical","biomarker","imaging","genetics"}: raise ValueError("Invalid source tables")
    provenance={"alignment_sha256":digest(config),"tables":{}}
    for domain in ["clinical","biomarker","imaging","genetics"]:
        if domain not in specs: continue
        spec=specs[domain]
        path=(raw/spec["file"]).resolve()
        if not path.is_relative_to(raw.resolve()) or path.suffix.lower()!=".csv": raise ValueError("Expected local raw CSV")
        keys=["coded_id","visit_date"]
        cols=spec["columns"]
        if not set(keys)<=set(cols.values()) or len(set(cols.values()))!=len(cols): raise ValueError("Missing or duplicate alignment fields")
        table=pd.read_csv(path,usecols=list(cols),dtype=str,keep_default_na=False).rename(columns=cols)
        table["coded_id"]=table.coded_id.str.strip()
        table["visit_date"]=pd.to_datetime(table.visit_date,format=spec["format"],errors="raise").dt.strftime("%Y-%m-%d")
        if table.visit_date.isna().any() or table.coded_id.eq("").any() or table.duplicated(keys).any(): raise ValueError("Ambiguous visit keys")
        provenance["tables"][domain]=dict(sha256=digest(path),rows=len(table))
        if domain=="clinical": merged=table
        else:
            if (set(merged)&set(table))-set(keys): raise ValueError("Feature names must be unique")
            if not pd.MultiIndex.from_frame(table[keys]).isin(pd.MultiIndex.from_frame(merged[keys])).all(): raise ValueError("Resolve unmatched source dates before alignment")
            merged=merged.merge(table,how="left",on=keys,validate="one_to_one")
    interim.mkdir(parents=True,exist_ok=False)
    merged.to_csv(interim/"aligned.csv",index=False)
    provenance["aligned_sha256"]=digest(interim/"aligned.csv")
    (interim/"alignment.json").write_text(encode(provenance))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ["raw","config","interim"]: p.add_argument(k)
    a=p.parse_args()
    align(a.raw,a.config,a.interim)
