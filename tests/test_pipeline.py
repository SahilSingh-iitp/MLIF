import numpy as np
import torch
from src.modules.behavioral import drift
from src.modules.neuroimaging import ResNet18
from src.data_pipeline.loader import simulate,prefixes
from src.data_pipeline.validation import validate
from src.uncertainty.calibration import calibrate,decision
from src.fusion.trajectory_encoder import Model
from src.uncertainty.monte_carlo import predict

def test_labels():
    df=validate(simulate(3))
    assert [s[1] for s in prefixes(df) if len(s[0])==3]==[0,1,2]
    assert not list(prefixes(df[df.id=="S0001"].iloc[:3]))

def test_drift():
    z=drift(np.array([[1.],[3.],[5.]]),.1)
    assert np.isnan(z[:2]).all() and z[2]==3

def test_calibration():
    assert calibrate(np.array([[1,0,0]]),[0])==1
    assert decision(np.array([.8,.1,.1]),np.array([[0,0,0],[1,1,1]]),.3)[1]

def test_missing():
    p,b=predict(Model(),[(torch.zeros(2,86),0),(torch.zeros(1,86),0)])
    assert np.allclose(p.sum(1),1) and b.shape==(2,2,3)

def test_scans():
    assert ResNet18()(torch.randn(2,2,32,32,32)).shape==(2,128)
