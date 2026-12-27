import torch
from torch import nn
from torch.nn.functional import scaled_dot_product_attention

class Clinical(nn.Module):
    def __init__(self):
        super().__init__()
        self.project=nn.Linear(24,64)
        self.qkv=nn.Linear(64,192)
        self.norm=nn.LayerNorm(64)
        self.ff=nn.Sequential(nn.Linear(64,128),nn.GELU(),nn.Linear(128,64))
        self.register_buffer("freq",10000.**(-torch.arange(8)/8))
    def forward(self,x,t,valid):
        b,l,_=x.shape
        h=self.project(x)
        q,k,v=self.qkv(h).reshape(b,l,3,4,16).permute(2,0,3,1,4)
        angle=t[:,None,:,None]*self.freq
        def rotate(z):
            a,c=z.chunk(2,-1)
            return torch.cat([a*angle.cos()-c*angle.sin(),a*angle.sin()+c*angle.cos()],-1)
        z=scaled_dot_product_attention(rotate(q),rotate(k),v,attn_mask=valid[:,None,None,:])
        y=self.norm(h+z.transpose(1,2).reshape(b,l,64))
        return y+self.ff(y)
