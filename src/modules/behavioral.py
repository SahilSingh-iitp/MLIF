import numpy as np
from torch import nn

def drift(values,floor):
    out=np.full_like(values,np.nan,dtype=float)
    if len(values)>2:
        sd=values[:2].std(0)
        scale=np.where(sd>0,np.maximum(sd,floor),np.nan)
        out[2:]=(values[2:]-values[:2].mean(0))/scale
    return out

class Drift(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Conv1d(26,48,3,padding=1),nn.GELU(),nn.Conv1d(48,48,1))
    def forward(self,x):
        return super().forward(x.transpose(1,2)).transpose(1,2)
