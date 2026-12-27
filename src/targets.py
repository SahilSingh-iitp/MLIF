"""Factor the existing mutually exclusive likelihood without changing weights."""
import numpy as np
import pandas as pd

PROXY="CDR-progression-v1"
AD="adjudicated-AD-v1"

def separate(prob):
    p=np.asarray(prob,dtype=float)
    if p.shape[-1]!=3: raise ValueError("Expected three joint probabilities")
    m=p[...,1]+p[...,2]
    risk=np.divide(p[...,2],m,out=np.full_like(m,np.nan),where=m>1e-8)
    return np.stack((p[...,0],m,risk),axis=-1)

def label(current,event_within_horizon,complete_followup):
    if current==0: return 0,None
    if current!=.5: return None,None
    if event_within_horizon: return 1,1
    return 1,0 if complete_followup else None

def outcome_window(p,i):
    """Use calendar anniversaries where dated source observations exist."""
    end=p.iloc[i]
    later=p.iloc[i+1:]
    events=later[later.cdr>=1]
    event=events.iloc[0] if len(events) else None
    tail=event if event is not None else p.iloc[-1]
    elapsed=tail.month-end.month
    inside=elapsed<=24
    complete=elapsed>=24
    if "date" in p:
        boundary=pd.Timestamp(end.date)+pd.DateOffset(months=24)
        when=pd.Timestamp(tail.date)
        inside,complete=when<=boundary,when>=boundary
    state,conversion=label(end.cdr,event is not None and inside,complete)
    joint=None if state is None or (state and conversion is None) else 0 if not state else 1+conversion
    return joint,elapsed,event is not None

def target_metrics(samples,p,thresholds=None):
    from sklearn.metrics import f1_score,roc_auc_score
    from src.uncertainty.calibration import calibrate
    y=np.array([s[1] for s in samples])
    values=separate(p)
    result={}
    for key,truth,score,names in [
        ("state",(y>0).astype(int),values[:,1],["stable","MCI"]),
        ("conversion",(y[y>0]==2).astype(int),values[y>0,2],["no_event","event"])]:
        valid=np.isfinite(score)
        t=truth[valid]
        score=score[valid]
        if not len(t):
            result[key]={"n":0,"excluded":len(truth),"q":None}
            continue
        probs=np.stack([1-score,score],1)
        guess=probs.argmax(1)
        conf=probs.max(1)
        bins=np.minimum((conf*10).astype(int),9)
        ece=sum(abs(float((guess[bins==b]==t[bins==b]).sum()-conf[bins==b].sum())) for b in np.unique(bins))/len(t)
        q=calibrate(probs,t) if thresholds is None else thresholds[key]
        result[key]=dict(n=len(t),excluded=len(truth)-len(t),positive=int(t.sum()),q=q,
            auroc={name:float(roc_auc_score(t==i,probs[:,i])) if len(set(t))==2 else None for i,name in enumerate(names)},
            weighted_f1=float(f1_score(t,guess,average="weighted")),ece=ece,
            sensitivity=float(guess[t==1].mean()) if t.any() else None,
            specificity=float((guess[t==0]==0).mean()) if (t==0).any() else None,
            coverage=float((1-probs[np.arange(len(t)),t]<=q).mean()) if q is not None else None,
            mean_set_size=float((1-probs<=q).sum(1).mean()) if q is not None else None)
    return result
