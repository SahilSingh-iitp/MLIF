import numpy as np
from sklearn.metrics import f1_score,roc_auc_score,confusion_matrix
from src.utils.config import LABELS

def auc(y,p):
    return float(roc_auc_score(y,p)) if len(set(y))==2 else None

def metrics(samples,p,q):
    y=np.array([s[1] for s in samples])
    pred=p.argmax(1)
    confidence=p.max(1)
    bins=[]
    for b in range(10):
        mask=np.minimum((10*confidence).astype(int),9)==b
        if mask.any(): bins.append([int(mask.sum()),float(confidence[mask].mean()),float((pred[mask]==y[mask]).mean())])
    m=y>0
    t=np.array([s[2] for s in samples])[m]
    e=np.array([s[3] for s in samples])[m]
    risk=p[m,2]
    comparable=correct=0
    survival=1.
    km=[[0,1.]]
    for time in np.unique(t[e]):
        survival*=1-((t==time)&e).sum()/(t>=time).sum()
        km.append([float(time),float(survival)])
    for time,event,r in zip(t,e,risk):
        if event:
            other=risk[t>time]
            comparable+=len(other)
            correct+=(other<r).sum()+.5*(other==r).sum()
    return dict(n=len(y),f1=float(f1_score(y,pred,average="weighted")),
        auroc={name:auc(y==i,p[:,i]) for i,name in enumerate(LABELS)},
        conversion_auc=auc(y[m]==2,risk),
        sensitivity=float((pred[y==2]==2).mean()) if (y==2).any() else None,
        specificity=float((pred[y==1]!=2).mean()) if (y==1).any() else None,
        concordance=float(correct/comparable) if comparable else None,km=km,
        reliability=bins,ece=sum(n*abs(a-b) for n,a,b in bins)/len(y),
        confusion=confusion_matrix(y,pred,labels=[0,1,2]).tolist(),
        set_counts=np.bincount((1-p<=q).sum(1),minlength=4).tolist(),
        coverage=float((1-p[np.arange(len(y)),y]<=q).mean()),
        mean_set_size=float((1-p<=q).sum(1).mean()))
