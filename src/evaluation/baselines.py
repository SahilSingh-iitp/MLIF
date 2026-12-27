import numpy as np
import torch
from src.fusion.trajectory_encoder import Model
from src.uncertainty.monte_carlo import predict,batch
from src.evaluation.metrics import metrics
from src.utils.config import GROUPS
from src.utils.helpers import volumes

def baselines(rows,training,test_rows,test,epochs,root):
    results={}
    for i,g in enumerate(GROUPS):
        torch.manual_seed(80+i)
        rng=np.random.default_rng(1)
        model=Model()
        keep=[int(i==j) for j in range(4)]
        opt=torch.optim.AdamW(model.parameters(),lr=.003)
        weight=torch.tensor(1/np.bincount([y for _,y in rows]),dtype=torch.float32)
        path=root if i==0 else None
        for epoch in range(epochs):
            order=rng.permutation(len(rows))
            size=8 if path else 48
            for start in range(0,len(rows),size):
                idx=order[start:start+size]
                x,l,y=batch([rows[j] for j in idx])
                z=model(x,l,keep,volumes([training[j] for j in idx],path))
                loss=torch.nn.functional.cross_entropy(model.head(z),y,weight=weight)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step()
        p,_=predict(model,test_rows,keep,volumes(test,path))
        score=metrics(test,p,1.)
        results[g]={k:score[k] for k in ["f1","conversion_auc","sensitivity","specificity","confusion","reliability","ece","auroc"]}
        print(g,results[g],flush=True)
    return results
