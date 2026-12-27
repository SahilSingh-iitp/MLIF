"""Offline synthetic stress tests. No participant store or source cohort access."""
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from xgboost import XGBClassifier
from src.governance import inspect_checkpoint,encode,BUILTINS
from src.data_pipeline.preprocessing import prepare
from src.data_pipeline.loader import prefixes
from src.modules.behavioral import drift
from src.fusion.trajectory_encoder import Model
from src.uncertainty.monte_carlo import predict
from src.uncertainty.calibration import calibrate
from src.evaluation.metrics import metrics
from src.utils.config import *
from src.targets import target_metrics

def independent(seed=409,n=160):
    """Continuous burden, random slopes, threshold crossings and non-Gaussian errors."""
    r=np.random.default_rng(seed)
    records=[]
    for i in range(n):
        age=r.uniform(57,84)
        alleles=r.choice([2,3,4],2,p=[.08,.73,.19])
        g=[sum(alleles==4),sum(alleles==2),r.normal(),r.beta(2,4)]
        start=r.beta(2,3)*1.5
        slope=r.lognormal(-1.7,.65)
        offset=r.normal(size=13)*.45
        for t in [0,r.uniform(2,9),12,18,24,30,36]:
            burden=start+slope*t/12
            cdr=0 if burden<.62 else .5 if burden<1.36 else 1
            z=burden+r.laplace(0,.13)
            im=np.array([7100,2.6,.63,1.32,.85,.75])+z*np.array([-850,-.2,-.08,-.13,.27,.23])+r.normal(size=6)*[440,.13,.09,.13,.2,.17]
            if r.random()<.25: im[:]=np.nan
            cl=np.array([.24,.105,14,95,30,29,5,5.8,125,76,25,age+t/12])+z*np.array([.22,-.015,6,42,-4,-5,8,.1,2,1,.6,0])+r.normal(size=12)*[.09,.008,4,24,2,2,4,.6,12,7,4,0]
            cl=np.maximum(cl,0)
            cl[4:6]=np.minimum(30,cl[4:6].round())
            cl[r.random(12)<.16]=np.nan
            b=np.array([1.35,3,4,2,28,92,4,.12,4,.82,460,38,54])+(offset+burden+r.normal(size=13)*.38)*[-.14,1,1,.8,10,-6,2,.05,-.4,-.09,100,7,13]
            b=np.maximum(0,b)
            b[5]=min(b[5],100)
            b[[7,9]]=np.minimum(b[[7,9]],1)
            b[r.random(13)<.06]=np.nan
            records.append([f"LAB-{i}",t,cdr,*im,*g,*cl,*b])
    return pd.DataFrame(records,columns=["id","month","cdr",*FEATURES])

def landmarks(df):
    return [s for s in prefixes(df) if s[0].month.iloc[-1]==12]

def perturb(samples,level,sd,seed):
    r=np.random.default_rng(seed)
    keys=IM+CL[:-1]+BE
    result=[]
    for frame,*tail in samples:
        p=frame.copy()
        if level=="short": p=p.iloc[[0,-1]].copy()
        elif level=="single": p=p.tail(1).copy()
        elif level=="timing": p.iloc[1,p.columns.get_loc("month")]=r.uniform(.5,11.5)
        else:
            scale=np.array([sd[FEATURES.index(k)] for k in keys])
            p[keys]=p[keys].to_numpy(float)+r.normal(size=(len(p),len(keys)))*level*scale
        result.append((p,*tail))
    return result

def features(samples,mode):
    matrix=[]
    for p,*_ in samples:
        x=p[FEATURES].to_numpy(float)
        d=drift(x[:,22:],0)[-1]
        if mode=="Behavioral-only": v=d
        elif mode=="Clinical-only": v=np.r_[x[-1,10:22],x[-1,10:22]-x[0,10:22]]
        else: v=np.r_[x[-1],x[-1]-x[0],d]
        matrix.append(v)
    return np.array(matrix)

def measure(samples,p,q,bounds=None,partial=False):
    y=np.array([s[1] for s in samples])
    result=metrics(samples,p,q)
    sets=(1-p<=q).sum(1)
    abstain=sets!=1
    if bounds is not None: abstain|=(bounds[1]-bounds[0]).max(1)>.35
    result.update(brier=float(np.mean(np.sum((p-np.eye(3)[y])**2,axis=1))),
                  abstention=float(abstain.mean()),workspace_abstention=1. if partial else float(abstain.mean()),
                  threshold=float(q),targets=target_metrics(samples,p,{"state":None,"conversion":None}))
    return result

def controls(df,test):
    ids=np.random.default_rng(7).permutation(sorted(df.id.unique()))
    training=landmarks(df[df.id.isin(ids[96:])])
    cal=landmarks(df[df.id.isin(ids[48:96])])
    result={}
    for name in ["Logistic Regression","Random Forest","XGBoost","Clinical-only","Behavioral-only"]:
        clf=LogisticRegression(max_iter=1500,random_state=7)
        if name=="Random Forest": clf=RandomForestClassifier(n_estimators=100,random_state=7,n_jobs=1)
        if name=="XGBoost": clf=XGBClassifier(n_estimators=50,max_depth=3,random_state=7,n_jobs=1)
        pipe=make_pipeline(SimpleImputer(strategy="median",add_indicator=True),StandardScaler(),clf)
        pipe.fit(features(training,name),[s[1] for s in training])
        q=calibrate(pipe.predict_proba(features(cal,name)),[s[1] for s in cal])
        result[name]=measure(test,pipe.predict_proba(features(test,name)),q)
    return result

def experiment(folder,seed=409,n=160):
    folder=Path(folder)
    meta,report=inspect_checkpoint(folder)
    if not report["synthetic"] or folder.name not in BUILTINS: raise ValueError("Use a registered built-in simulation checkpoint.")
    torch.set_num_threads(2)
    model=Model()
    model.load_state_dict(torch.load(folder/"model.pt",map_location="cpu",weights_only=True))
    model.eval()
    tree=XGBClassifier()
    tree.load_model(folder/"tree.json")
    with np.load(folder/"stats.npz") as s: stats=(s["mu"],s["sd"])
    test=landmarks(independent(seed,n))
    rows=prepare(test,stats,tree)
    with torch.no_grad():
        x=torch.stack([v for v,_ in rows])
        z=model.fusion(x,torch.ones(x.shape[:2],dtype=torch.bool),[1]*4)
        h=model(x,torch.full((len(rows),),3))
        assert z.shape[-1]==272 and h.shape[-1]==96
    def score(data,keep=(1,1,1,1)):
        encoded=rows if data is test else prepare(data,stats,tree)
        with torch.random.fork_rng():
            torch.manual_seed(707)
            p,b=predict(model,encoded,keep)
        return measure(data,p,report["q"],b,not all(keep))
    result=dict(designation="Independent synthetic stress test only",checkpoint=folder.name,
        manifest=meta["manifest_sha256"],seed=seed,generated=n,eligible=len(test),
        shapes=[list(v.shape) for v in (x,z,h)],full=score(test),missing={},noise={},history={})
    for keep in product([1,0],repeat=4):
        if 0<sum(keep)<4:
            name=" + ".join(k for k,v in zip(GROUPS,keep) if v)
            result["missing"][name]=score(test,keep)
    for level in [.1,.25,.5]:
        result["noise"][str(level)]=score(perturb(test,level,stats[1],seed+1))
    for kind in ["short","single","timing"]:
        result["history"][kind]=score(perturb(test,kind,stats[1],seed+2))
    result["controls"]=controls(pd.read_csv(folder/"demo.csv"),test)
    return result
