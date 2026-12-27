import torch
from torch import nn
from src.modules.genomics import genomic
from src.modules.clinical import Clinical
from src.modules.behavioral import Drift
from src.modules.neuroimaging import ResNet18

class Fusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.image=nn.Linear(24,128)
        self.gen=genomic()
        self.clin=Clinical()
        self.beh=Drift()
        self.volume=ResNet18()
    def forward(self,x,valid,keep,scans=None):
        i,g,c,b,t=x.split([24,11,24,26,1],-1)
        img=self.image(i)*i[...,12:].any(-1,keepdim=True)
        if scans is not None:
            idx,volumes=scans
            img[idx]=img[idx]+self.volume(volumes)
        present=c[...,12:].any(-1)
        parts=[img,self.gen(g)*g[...,4:8].any(-1,keepdim=True),
               self.clin(c,t.squeeze(-1),valid & present)*present.unsqueeze(-1),
               self.beh(b)*b[...,13:].any(-1,keepdim=True)]
        return torch.cat([h*m for h,m in zip(parts,keep)],-1)
