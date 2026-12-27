import torch
from torch import nn

def conv(a,b,s=1):
    return nn.Sequential(nn.Conv3d(a,b,3,s,1,bias=False),nn.GroupNorm(4,b))

class Block(nn.Module):
    def __init__(self,a,b,s):
        super().__init__()
        self.body=nn.Sequential(conv(a,b,s),nn.ReLU(),conv(b,b))
        self.skip=nn.Identity() if a==b else nn.Conv3d(a,b,1,s)
    def forward(self,x):
        return torch.relu(self.body(x)+self.skip(x))

class ResNet18(nn.Sequential):
    """Compact 3D backbone. Input channels are scan and change from baseline."""
    def __init__(self):
        layers=[nn.Conv3d(2,16,7,2,3),nn.GroupNorm(4,16),nn.ReLU(),nn.MaxPool3d(3,2,1)]
        a=16
        for b in [16,32,64,128]:
            layers.extend([Block(a,b,1 if a==b else 2),Block(b,b,1)])
            a=b
        super().__init__(*layers,nn.AdaptiveAvgPool3d(1),nn.Flatten(),nn.Linear(128,128))
