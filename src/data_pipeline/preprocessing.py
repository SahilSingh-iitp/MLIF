import numpy as np
import torch
from src.modules.behavioral import drift
from src.utils.config import *

def fit_stats(df):
    return df[FEATURES].mean().fillna(0).values,df[FEATURES].std().replace(0,1).fillna(1).values

def velocity(x,t):
    v=np.full_like(x,np.nan,dtype=float)
    for j in range(x.shape[1]):
        idx=np.where(np.isfinite(x[:,j]))[0]
        v[idx[1:],j]=12*np.diff(x[idx,j])/np.diff(t[idx])
    return v

def encode(p,stats,tree_probs):
    mu,sd=stats
    a=p[FEATURES].to_numpy(float)
    t=p.month.to_numpy(float)
    z=(a-mu)/sd
    def masked(x):
        return np.c_[np.nan_to_num(x).clip(-8,8),np.isfinite(x)]
    im=masked(np.c_[z[:,:6],velocity(z[:,:6],t)])
    g=np.c_[masked(z[:,6:10]),tree_probs]
    c=masked(z[:,10:22])
    b=masked(drift(a[:,22:],sd[22:]*.1))
    return torch.tensor(np.c_[im,g,c,b,t],dtype=torch.float32)

def prepare(samples,stats,tree):
    a=np.concatenate([s[0][GEN].to_numpy(float) for s in samples])
    probs=iter(np.split(tree.predict_proba(a),np.cumsum([len(s[0]) for s in samples])[:-1]))
    return [(encode(p,stats,next(probs)),y) for p,y,*_ in samples]
