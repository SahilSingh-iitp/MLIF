import numpy as np
import torch
from pathlib import Path
import pandas as pd

def volumes(samples,root):
    if root is None: return None
    root=Path(root).resolve()
    indices=[]
    arrays=[]
    for i,(p,*_) in enumerate(samples):
        baseline=None
        if "scan" not in p: continue
        for j,name in enumerate(p.scan):
            if pd.isna(name): continue
            path=(root/name).resolve()
            if not path.is_relative_to(root) or path.suffix!=".npy": raise ValueError("Invalid scan")
            a=np.load(path,allow_pickle=False).astype("float32")
            if a.ndim!=3 or not np.isfinite(a).all(): raise ValueError("Invalid volume")
            if baseline is None: baseline=a
            arrays.append(np.stack([a,a-baseline]))
            indices.append((i,j))
    if arrays: return tuple(map(list,zip(*indices))),torch.from_numpy(np.stack(arrays))
