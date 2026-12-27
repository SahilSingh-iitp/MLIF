"""Frozen, per-cohort validation. No download, calibration or model fitting."""
import argparse,json
from pathlib import Path
from itertools import product
import torch
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from run import validate,prefixes,index_visits,Model,prepare,predict,metrics
from src.analysis import availability
from src.data_pipeline.cohorts import processed,COHORTS
from src.governance import inspect_checkpoint,fingerprint,digest,encode,environment,now,CONFIG
from src.targets import target_metrics
from src.utils.config import GROUPS

def independent(meta,source,df,attestation):
    if not attestation.strip(): raise ValueError("Require independent-cohort review reference")
    mapping=source["mapping"]
    if mapping["cohort"] not in COHORTS or set(df.cohort)!={mapping["cohort"]}: raise ValueError("Cohort mismatch")
    if meta["endpoint"]!=mapping["endpoint"] or set(df.endpoint)!={meta["endpoint"]}:
        raise ValueError("Endpoint mismatch. Never substitute CDR progression for adjudicated AD.")
    training=meta["provenance"]
    if source["processed_sha256"] in [training.get("source_sha256"),training.get("dataset_sha256")]:
        raise ValueError("Training file reused")
    if meta["designation"]=="real" and "participant_keys" not in training: raise ValueError("No participant exclusion list")
    if set(training.get("participant_keys",[])).intersection(fingerprint(str(x)) for x in df.id.unique()):
        raise ValueError("Participant overlap with development dataset")
    if training.get("ingestion",{}).get("raw_sha256")==source["raw_sha256"]: raise ValueError("Raw data reused")

def evaluate_external(folder,path,attestation):
    meta,report=inspect_checkpoint(folder)
    source=processed(path)
    df=pd.read_csv(path,dtype={"id":str})
    independent(meta,source,df,attestation)
    if report["volumes"]: raise ValueError("External adapter accepts only tabular checkpoints")
    df=validate(df)
    samples=index_visits(prefixes(df))
    torch.set_num_threads(2)
    model=Model()
    model.load_state_dict(torch.load(folder/"model.pt",map_location="cpu",weights_only=True))
    model.eval()
    tree=XGBClassifier()
    tree.load_model(folder/"tree.json")
    with np.load(folder/"stats.npz") as stats:
        rows=prepare(samples,(stats["mu"],stats["sd"]),tree)
    return score_landmarks(model,rows,samples,meta,report,source,attestation,df.id.nunique())

def score_landmarks(model,rows,samples,meta,report,source,attestation,count):
    active=np.stack([availability(s[0]).iloc[-1].to_numpy(bool) for s in samples])
    thresholds={k:report.get("target_calibration",{}).get(k,{}).get("q") for k in ["state","conversion"]}
    result=dict(checkpoint=meta["checkpoint"],manifest=meta["manifest_sha256"],designation=meta["designation"],
        endpoint=meta["endpoint"],cohort=source["mapping"]["cohort"],release=source["mapping"]["release"],
        processed_sha256=source["processed_sha256"],mapping_sha256=source["mapping_sha256"],
        independence_review=attestation,participants=count,landmarks=len(samples),
        seed=CONFIG["evaluation_seed"],environment=environment(),generated_utc=now(),ablations={})
    if not active.any(): raise ValueError("No supported landmark inputs")
    for keep in product([1,0],repeat=4):
        if not any(keep): continue
        supported=(active & np.array(keep,dtype=bool)).any(1)
        entry={"supported":int(supported.sum()),"excluded":int((~supported).sum())}
        if supported.any():
            with torch.random.fork_rng():
                torch.manual_seed(CONFIG["evaluation_seed"])
                p,_=predict(model,rows,keep)
            included=[s for s,ok in zip(samples,supported) if ok]
            entry["joint"]=metrics(included,p[supported],report["q"])
            entry["targets"]=target_metrics(included,p[supported],thresholds)
        if all(keep): result["full"]=entry
        else: result["ablations"][" + ".join(g for g,on in zip(GROUPS,keep) if on)]=entry
    return result

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("visits",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--independent-review",required=True)
    args=parser.parse_args()
    result=evaluate_external(args.checkpoint,args.visits,args.independent_review)
    with args.output.open("x",encoding="utf8") as f: f.write(encode(result))
