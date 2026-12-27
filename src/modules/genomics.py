import numpy as np
from xgboost import XGBClassifier
from torch import nn

def standardized_prs(dosages,weights,reference):
    """Columns must already match GWAS effect alleles and order."""
    ref=np.asarray(reference)@weights
    if not np.isfinite(ref).all() or ref.std()==0: raise ValueError("Invalid reference")
    return (np.asarray(dosages)@weights-ref.mean())/ref.std()

def train_tree(samples):
    x=np.stack([p.iloc[-1][["e4","e2","prs","rare"]].to_numpy(float) for p,*_ in samples])
    y=np.array([s[1] for s in samples])
    if set(y)!={0,1,2}: raise ValueError("Training needs all three outcomes")
    return XGBClassifier(n_estimators=20,max_depth=2,n_jobs=2,random_state=3).fit(x,y)

def genomic():
    return nn.Sequential(nn.Linear(11,32),nn.GELU(),nn.Linear(32,32))
