import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from src.data_pipeline.loader import simulate,prefixes
from src.data_pipeline.validation import validate
from src.data_pipeline.preprocessing import prepare,fit_stats
from src.modules.genomics import train_tree
from src.fusion.trajectory_encoder import Model
from src.uncertainty.monte_carlo import batch,predict
from src.uncertainty.calibration import calibrate
from src.evaluation.ablation import evaluate
from src.evaluation.metrics import metrics
from src.utils.helpers import volumes
from src.governance import CONFIG,dataset_hash,write_manifest,encode,environment,now,digest,fingerprint
from src.targets import PROXY,AD,target_metrics
from src.data_pipeline.cohorts import processed

def index_visits(samples):
    # Never substitute a later landmark when the first one is censored.
    selected={}
    for s in samples:
        history=s[0]
        if "date" in history:
            dates=pd.to_datetime(history.date)
            after=dates>=dates.iloc[0]+pd.DateOffset(months=12)
        else:
            after=history.month>=12
        if after.iloc[-1] and after.sum()==1:
            selected.setdefault(s[0].id.iloc[0],s)
    if not selected: raise ValueError("No eligible index visits at month 12 or later")
    return list(selected.values())

def split_ids(df,rng,external=None):
    ids=rng.permutation(df.id.unique())
    if external:
        test_ids=df.loc[df.cohort==external,"id"].unique()
        ids=ids[~np.isin(ids,test_ids)]
    else:
        test_ids,ids=np.split(ids,[len(ids)//5])
    cal_ids,train_ids=np.split(ids,[len(ids)//4])
    if not min(map(len,(train_ids,cal_ids,test_ids))):
        raise ValueError("Require nonempty training, calibration and test sets.")
    return train_ids,cal_ids,test_ids

def training_stats(training):
    # Count observed training rows once, even when prefixes overlap.
    return fit_stats(pd.concat([s[0] for s in training]).drop_duplicates(["id","month"]))

def crossfit(training,stats):
    from sklearn.model_selection import GroupKFold
    ids=[s[0].id.iloc[0] for s in training]
    rows=[None]*len(training)
    folds=GroupKFold(n_splits=min(5,len(set(ids))))
    for fit,held in folds.split(ids,groups=ids):
        tree=train_tree([training[i] for i in fit])
        encoded=prepare([training[i] for i in held],stats,tree)
        for i,row in zip(held,encoded): rows[i]=row
    return rows

def train(df,out,epochs,root,external,demo,compare=False,source=None,provenance=None,endpoint=PROXY):
    if out.exists() and any(out.iterdir()): raise ValueError("Choose a new checkpoint directory. Existing runs are preserved.")
    if not demo and not source: raise ValueError("Declare training dataset type")
    started=now()
    log=[]
    torch.set_num_threads(2)
    torch.manual_seed(CONFIG["neural_seed"])
    rng=np.random.default_rng(CONFIG["split_seed"])
    df=validate(df)
    train_ids,cal_ids,test_ids=split_ids(df,rng,external)
    def subset(ids): return df[df.id.isin(ids)]
    training=list(prefixes(subset(train_ids)))
    cal=index_visits(prefixes(subset(cal_ids)))
    test=index_visits(prefixes(subset(test_ids)))
    stats=training_stats(training)
    tree=train_tree(training)
    rows=crossfit(training,stats)
    model=Model()
    opt=torch.optim.AdamW(model.parameters(),lr=CONFIG["learning_rate"])
    weight=torch.tensor(1/np.bincount([y for _,y in rows]),dtype=torch.float32)
    for epoch in range(epochs):
        model.train()
        order=rng.permutation(len(rows))
        losses=[]
        size=8 if root else 48
        for start in range(0,len(rows),size):
            idx=order[start:start+size]
            x,l,y=batch([rows[i] for i in idx])
            keep=(torch.rand(4,len(idx),1,1)>CONFIG["modality_dropout"]).float()
            keep[2,keep.sum(0).flatten()==0]=1
            h=model(x,l,keep,volumes([training[i] for i in idx],root))
            loss=torch.nn.functional.cross_entropy(model.head(h),y,weight=weight)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            losses.append(loss.item())
        log.append(dict(epoch=epoch+1,mean_loss=float(np.mean(losses))))
        print(epoch+1,round(np.mean(losses),4),flush=True)
    prob,_=predict(model,prepare(cal,stats,tree),scans=volumes(cal,root))
    q=calibrate(prob,[s[1] for s in cal])
    report=evaluate(model,prepare(test,stats,tree),test,q,volumes(test,root))
    calibration=target_metrics(cal,prob)
    with torch.random.fork_rng():
        torch.manual_seed(CONFIG["evaluation_seed"])
        test_p,_=predict(model,prepare(test,stats,tree),scans=volumes(test,root))
    report["target_calibration"]=calibration
    report["target_test"]=target_metrics(test,test_p,{k:v["q"] for k,v in calibration.items()})
    if compare:
        from src.evaluation.baselines import baselines
        report["baselines"]=baselines(rows,training,prepare(test,stats,tree),test,epochs,root)
    report.update(synthetic=demo,train=len(train_ids),calibration=len(cal),q=q,epochs=epochs,volumes=bool(root))
    report.update(protocol="phase3-grouped",calibration_metrics=metrics(cal,prob,q),
                  training_prefixes=len(training),test_assigned=len(test_ids),calibration_assigned=len(cal_ids))
    out.mkdir(exist_ok=True,parents=True)
    (out/"training.jsonl").write_text("".join(json.dumps(row)+"\n" for row in log))
    tree.save_model(out/"tree.json")
    torch.save(model.state_dict(),out/"model.pt")
    np.savez(out/"stats.npz",mu=stats[0],sd=stats[1])
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    if demo: df.to_csv(out/"demo.csv",index=False)
    config=dict(CONFIG,epochs=epochs,batch_size=size,compare=compare,holdout=external,volume_inputs=bool(root),crossfit=5)
    base=Path(__file__).resolve().parent
    prov=dict(provenance or {},dataset_sha256=dataset_hash(df),started_utc=started,environment=environment(),
              participant_keys=sorted(fingerprint(str(i)) for i in df.id.unique()),
              splits={k:fingerprint(sorted(map(str,v))) for k,v in zip(["train","calibration","test"],[train_ids,cal_ids,test_ids])},
              code={str(f.relative_to(base)):digest(f) for f in [base/"run.py",*sorted((base/"src").rglob("*.py"))]})
    if root and "scan" in df: prov["scan_hashes"]=sorted(digest(Path(root)/name) for name in df.scan.dropna().unique())
    write_manifest(out,source or "simulation",now(),config,prov,endpoint)
    print(report["test"])

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--csv")
    parser.add_argument("--dataset-type",choices=["synthetic","real"])
    parser.add_argument("--legacy-simulation",action="store_true",help="Replay the unbounded Phase 2 generator only for audit comparisons")
    parser.add_argument("--compare",action="store_true")
    parser.add_argument("--scans")
    parser.add_argument("--holdout")
    parser.add_argument("--epochs",type=int,default=12)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    if args.epochs<1: parser.error("Use positive epochs")
    if args.legacy_simulation and (args.csv or not args.out):
        parser.error("Historical simulation requires a separate --out and no --csv")
    endpoint=PROXY
    provenance={}
    synthetic=True
    source="legacy simulation" if args.legacy_simulation else "bounded simulation"
    if args.csv:
        df=pd.read_csv(args.csv,dtype={"id":str})
        if "date" in df:
            dated=pd.to_datetime(df.date,format="%Y-%m-%d",errors="raise")
            if dated.isna().any() or not np.allclose((dated-dated.groupby(df.id).transform("min")).dt.days*12/365.2425,df.month,atol=.02):
                parser.error("Date and elapsed-month columns must agree. Use harmonized dated visits.")
        provenance["source_sha256"]=digest(args.csv)
        if (Path(args.csv).parent/"provenance.json").exists():
            meta=processed(args.csv)
            mapping=meta["mapping"]
            if args.dataset_type=="synthetic": parser.error("Authorized cohort adapters are for real datasets")
            source=mapping["cohort"]
            endpoint=mapping["endpoint"]
            synthetic=False
            provenance["ingestion"]=meta
        else:
            if not args.dataset_type: parser.error("Declare --dataset-type for an unmanaged CSV")
            if args.dataset_type=="real" and (("cohort" in df and df.cohort.eq("Simulation").any()) or ("origin" in df and df.origin.eq("synthetic").any())):
                parser.error("Simulation records cannot be marked real")
            if "endpoint" in df and not df.endpoint.eq(PROXY).all(): parser.error("Adjudicated endpoints require verified ingestion provenance")
            synthetic=args.dataset_type=="synthetic"
            source=args.dataset_type+" CSV"
    else:
        if args.dataset_type=="real": parser.error("Real training requires a CSV")
        df=simulate(legacy=args.legacy_simulation)
    train(df,args.out or Path("models/run-"+now().replace(":","-")),args.epochs,args.scans,args.holdout,synthetic,args.compare,source,provenance,endpoint)
