import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence,pad_packed_sequence
from src.fusion.feature_fusion import Fusion

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.fusion=Fusion()
        self.rnn=nn.LSTM(272,48,batch_first=True,bidirectional=True)
        self.att=nn.Linear(96,1)
        self.head=nn.Sequential(nn.Dropout(.35),nn.Linear(96,3))
    def forward(self,x,lengths,keep=(1,1,1,1),scans=None):
        valid=torch.arange(x.size(1))[None,:]<lengths[:,None]
        z=self.fusion(x,valid,keep,scans)
        h,_=self.rnn(pack_padded_sequence(z,lengths,batch_first=True,enforce_sorted=False))
        h,_=pad_packed_sequence(h,batch_first=True,total_length=x.size(1))
        w=self.att(h).squeeze(-1).masked_fill(~valid,-torch.inf).softmax(1)
        return (h*w.unsqueeze(-1)).sum(1)
