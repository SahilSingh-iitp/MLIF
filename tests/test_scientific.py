import pytest
import run
import numpy as np
import torch
from src.modules.behavioral import drift
from src.data_pipeline.preprocessing import encode,velocity
from src.utils.config import FEATURES,BE,IM,GEN,CL
from src.uncertainty.calibration import decision
from src.evaluation.metrics import metrics

def test_person_partition():
    df=run.validate(run.simulate())
    a,b,c=map(set,run.split_ids(df,np.random.default_rng(7)))
    assert (len(a),len(b),len(c))==(144,48,48)
    assert not (a&b or b&c or a&c)
    assert a|b|c==set(df.id)
    df.loc[df.id.isin(c),"cohort"]="external"
    assert set(run.split_ids(df,np.random.default_rng(7),"external")[2])==c

def test_crossfit_groups(monkeypatch):
    tr=list(run.prefixes(run.simulate(18)))
    def train(samples): return {s[0].id.iloc[0] for s in samples}
    def prepare(samples,stats,tree):
        ids=[s[0].id.iloc[0] for s in samples]
        assert not set(ids)&tree
        return ids
    monkeypatch.setattr(run,"train_tree",train)
    monkeypatch.setattr(run,"prepare",prepare)
    assert run.crossfit(tr,None)==[s[0].id.iloc[0] for s in tr]

def test_no_future_in_stats_or_encoded_history():
    df=run.simulate(3)
    a=run.training_stats(list(run.prefixes(df)))
    df.loc[df.cdr>=1,"mmse"]=10000
    b=run.training_stats(list(run.prefixes(df)))
    np.testing.assert_array_equal(a,b)
    p=df[df.id=="S0002"].copy()
    def first(x):
        s=run.index_visits(run.prefixes(x))[0][0]
        return encode(s,a,np.ones((len(s),3)))
    before=first(p)
    p.loc[p.month>12,FEATURES]=-123
    p.loc[p.month>12,"cdr"]=.5
    assert torch.equal(before,first(p.iloc[::-1]))

def test_missing_is_distinct_from_mean():
    df=run.simulate(1).iloc[:1].copy()
    df[FEATURES]=np.nan
    def enc(): return encode(df,(np.zeros(35),np.ones(35)),np.ones((1,3))).unsqueeze(0)
    m=run.Model().eval()
    def fused(): return m.fusion(enc(),torch.ones(1,1,dtype=torch.bool),[1]*4)
    assert torch.count_nonzero(fused())==0
    df[["mmse"]]=0.
    assert torch.count_nonzero(fused()[...,160:224])>0

def test_encoder_width_masks_and_history():
    torch.manual_seed(14)
    m=run.Model().eval()
    x=torch.randn(1,4,86)
    x[0,:,-1]=torch.tensor([0.,2.,10.,18.])
    valid=torch.ones((1,4),dtype=torch.bool)
    z=m.fusion(x,valid,[1]*4)
    assert z.shape==(1,4,272)
    for j,(start,end) in enumerate([(0,128),(128,160),(160,224),(224,272)]):
        alt=m.fusion(x,valid,[i!=j for i in range(4)])
        assert torch.count_nonzero(alt[...,start:end])==0
        assert torch.equal(alt[...,:start],z[...,:start])
        assert torch.equal(alt[...,end:],z[...,end:])
    lengths=torch.tensor([4])
    h=m(x,lengths)
    assert h.shape==(1,96)
    y=x.clone()
    y[0,0,:6]+=4
    assert not torch.allclose(h,m(y,lengths))
    y=x.clone()
    y[0,1,-1]=6
    assert not torch.allclose(h,m(y,lengths))
    assert torch.allclose(h,m(torch.cat([x,torch.zeros(1,2,86)],1),lengths),atol=1e-6)

def test_drift_all_streams():
    x=np.array([[1.,3.,5.,7.]]*len(BE)).T
    x[0,0]=np.nan
    x[0,1]=3.
    z=drift(x,0)
    assert np.isnan(z[:2]).all() and np.isnan(z[:,0:2]).all()
    np.testing.assert_allclose(z[2,2:],3)
    assert velocity(np.array([[1.],[np.nan],[4.]]),np.array([0.,1.,18.]))[2,0]==2

def test_dropout_is_active_in_eval():
    model=run.Model().eval()
    draws=[]
    handle=model.head[1].register_forward_hook(lambda m,a,b:draws.append(b.softmax(-1)))
    p,b=run.predict(model,[(torch.randn(3,86),0)])
    handle.remove()
    assert draws[0].shape==(50,1,3) and draws[0].std(0).max()>0
    np.testing.assert_allclose(p,draws[0].mean(0).numpy())
    assert (b[1]>b[0]).any() and not model.training

def test_conformal_rank_and_set_size():
    p=np.linspace(.01,.99,48)
    probs=np.column_stack([p,1-p,np.zeros(48)])
    q=run.calibrate(probs,[0]*48)
    assert q==pytest.approx(1-p[1])
    samples=[(None,0,10,False)]*48
    score=metrics(samples,probs,q)
    assert score["coverage"]==pytest.approx(47/48)
    assert score["mean_set_size"]>1
    assert sum(score["set_counts"])==48
    assert decision(np.array([.6,.35,.05]),np.zeros((2,3)),q)[1]

def test_consecutive_visits_and_censoring():
    df=run.simulate(2)
    p=df[df.id=="S0001"].iloc[:4].copy()
    p.loc[p.month==18,"cdr"]=0
    with pytest.raises(ValueError): run.index_visits(run.prefixes(p))
    p.loc[p.month==18,"cdr"]=1
    assert run.index_visits(run.prefixes(p))[0][1]==2

def test_reject_blank_aliases():
    df=run.simulate(1)
    df.loc[0,"id"]=" "
    with pytest.raises(ValueError): run.validate(df)

def test_generated_ranges():
    df=run.simulate()
    assert (df.e2+df.e4<=2).all()
    assert df.mmse.dropna().between(0,30).all()
    assert df.efficiency.between(0,100).all()
    assert df.groupby("id").e4.nunique().eq(1).all()
    assert run.simulate(legacy=True).mmse.max()>30
