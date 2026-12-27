import torch
from torch.nn.utils.rnn import pad_sequence

def batch(rows):
    x,y=zip(*rows)
    return pad_sequence(x,batch_first=True),torch.tensor(list(map(len,x))),torch.tensor(y)

@torch.no_grad()
def predict(model,rows,keep=(1,1,1,1),scans=None):
    model.eval()
    x,l,_=batch(rows)
    h=model(x,l,keep,scans)
    masked=torch.nn.functional.dropout(h.expand(50,-1,-1),p=model.head[0].p,training=True)
    draws=model.head[1](masked).softmax(-1)
    return draws.mean(0).numpy(),torch.quantile(draws,torch.tensor([.025,.975]),dim=0).numpy()
