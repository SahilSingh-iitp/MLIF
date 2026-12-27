from itertools import product
import numpy as np
import torch
from src.evaluation.metrics import metrics
from src.uncertainty.monte_carlo import predict
from src.utils.config import GROUPS

def evaluate(model,rows,samples,q,scans=None):
    results={}
    for keep in product([1,0],repeat=4):
        if not any(keep): continue
        name=" + ".join(g for g,k in zip(GROUPS,keep) if k)
        # Pair dropout draws across ablations.
        with torch.random.fork_rng():
            torch.manual_seed(707)
            p,_=predict(model,rows,keep,scans)
        if all(keep): full=p
        score=metrics(samples,p,q)
        results[name]={k:score[k] for k in ["f1","conversion_auc"]}
    sub={}
    for field in ["cohort","sex","age","education","setting"]:
        groups={}
        for i,(frame,*_) in enumerate(samples):
            value=frame.iloc[-1].get(field,"Unknown")
            if field=="age" and np.isfinite(value): value="65+" if value>=65 else "<65"
            if field=="education" and str(value).replace(".","",1).isdigit(): value="12+" if float(value)>=12 else "<12"
            groups.setdefault(str(value),[]).append(i)
        for label,idx in groups.items():
            score=metrics([samples[i] for i in idx],full[idx],q)
            sub[field+" / "+label]={k:score[k] for k in ["n","f1","sensitivity","coverage"]}
    return dict(test=metrics(samples,full,q),ablations=results,groups=sub)
