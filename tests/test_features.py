import pandas as pd
import numpy as np
from prepare_visits import behavior
from src.modules.genomics import standardized_prs
from src.utils.helpers import volumes
from src.fusion.trajectory_encoder import Model
import torch

def test_events():
    d=behavior(pd.DataFrame(dict(stage=["W","REM","W","N2"],pause_s=[3,3,None,None],
                                  word=["a","A","b",None],step_length=[1,3,None,None])))
    assert d["waso"]==.5 and d["rem_frag"]==1 and d["lexical"]==2/3
    assert d["pause_ratio"]==.1 and d["step_cv"]==50

def test_prs():
    assert standardized_prs([[2]],np.array([.5]),[[0],[2]])[0]==1

def test_volume_training(tmp_path):
    for i in [0,1]: np.save(tmp_path/f"{i}.npy",np.ones((32,32,32))*i)
    scans=volumes([(pd.DataFrame({"scan":["0.npy","1.npy"]}),0)],tmp_path)
    assert scans[1][1,1].mean()==1
    m=Model()
    out=m(torch.zeros(1,2,86),torch.tensor([2]),scans=scans)
    m.head(out).sum().backward()
    assert m.fusion.volume[0].weight.grad is not None
