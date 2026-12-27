from pathlib import Path
import json,shutil
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest
from src.governance import choices,inspect_checkpoint,BUILTINS
from src.targets import AD,PROXY,separate,outcome_window,target_metrics
from src.data_pipeline.cohorts import template,ingest,processed,COHORTS
from external_validation import independent
from src.data_pipeline.loader import simulate

ROOT=Path(__file__).resolve().parents[1]

@pytest.mark.parametrize("name",BUILTINS)
def test_manifests(name):
    folders,default=choices(ROOT)
    assert default=="demo"
    meta,report=inspect_checkpoint(folders[name])
    assert report["synthetic"] and meta["training_participants"]==144
    assert meta["endpoint"]==PROXY and meta["config"]["epochs"]==12
    assert choices(ROOT,folders[name])[1]==name
    assert meta["evaluation"]["f1"]==report["test"]["f1"]

def test_selection(monkeypatch):
    monkeypatch.delenv("MLIF_MODEL",raising=False)
    a=AppTest.from_file("../app/main.py",default_timeout=90).run()
    assert not a.exception and a.radio[0].value=="demo"
    a.radio[0].set_value("bounded").run()
    assert not a.exception and a.session_state["active_model"]=="bounded"
    assert not a.metric

def test_tamper(tmp_path):
    path=tmp_path/"demo"
    shutil.copytree(ROOT/"models/demo",path)
    m=path/"manifest.json"
    original=m.read_bytes()
    m.write_text(m.read_text().replace("synthetic","real"))
    with pytest.raises(ValueError): inspect_checkpoint(path)
    m.write_bytes(original)
    (path/"model.pt").write_bytes(b"bad")
    with pytest.raises(ValueError): inspect_checkpoint(path)

def test_hierarchical_targets():
    out=separate([[.6,.1,.3],[1.,0.,0.]])
    np.testing.assert_allclose(out[0],[.6,.4,.75])
    assert np.isnan(out[1,2])
    cases=[(None,k,None,None) for k in [0,1,2]]
    p=np.array([[.7,.2,.1],[.1,.7,.2],[.4,.1,.5]])
    score=target_metrics(cases,p,{"state":None,"conversion":None})
    assert score["conversion"]["n"]==2 and score["state"]["n"]==3
    assert score["conversion"]["coverage"] is None

def test_calendar_censoring():
    frame=pd.DataFrame(dict(date=["2020-02-29","2022-02-28"],month=[0.,24.01],cdr=[.5,1.]))
    assert outcome_window(frame,0)[0]==2
    frame.loc[1,"date"]="2022-03-01"
    assert outcome_window(frame,0)[0]==1
    frame.loc[1,["date","cdr"]]=["2021-12-31",.5]
    assert outcome_window(frame,0)[0] is None
    frame.loc[0,"cdr"]=0
    assert outcome_window(frame,0)[0]==0

def fixture(tmp_path,cohort):
    # Reuse the existing simulator solely as an in-memory schema fixture.
    raw=tmp_path/"raw"
    raw.mkdir()
    df=simulate(2)[["id","month","cdr","mmse","ptau217"]].copy()
    df["date"]=(pd.Timestamp("2010-01-01")+pd.to_timedelta((df.month*30).astype(int),unit="D")).dt.strftime("%Y-%m-%d")
    df.loc[0,"ptau217"]=-999
    df.to_csv(raw/"simulation.csv",index=False)
    c=template(cohort)
    c.update(release="software-test",study="simulation",namespace="test",id_column="id",visit_date_column="date",
        label_column="cdr",endpoint=PROXY,labels={"0.0":"stable","0.5":"MCI"},authorization_reference="test-only",mapping_version="1",
        features={"mmse":{"column":"mmse","unit":"points"},"ptau217":{"column":"ptau217","unit":"pg/mL","missing":["-999.0"]}})
    mapping=tmp_path/"mapping.json"
    mapping.write_text(json.dumps(c))
    return raw/"simulation.csv",mapping,tmp_path/"processed"

@pytest.mark.parametrize("cohort",COHORTS)
def test_mapping(tmp_path,cohort):
    src,cfg,out=fixture(tmp_path,cohort)
    ingest(src,cfg,out)
    path=out/"visits.csv"
    meta=processed(path)
    df=pd.read_csv(path)
    assert set(df.cohort)=={cohort} and df.id.nunique()==2
    assert not df.id.str.startswith("S").any()
    assert df.groupby("id").month.min().eq(0).all()
    assert "available_Behavior" in df and not df.available_Behavior.any()
    assert df.ptau217.isna().any() and meta["participants"]==2
    path.write_text("changed")
    with pytest.raises(ValueError): processed(path)

def test_mapping_rejects_errors(tmp_path):
    src,cfg,out=fixture(tmp_path,"ADNI")
    spec=json.loads(cfg.read_text())
    spec["features"]["ptau217"]["unit"]="unknown"
    cfg.write_text(json.dumps(spec))
    with pytest.raises(ValueError): ingest(src,cfg,out)
    spec["features"]["ptau217"]["unit"]="pg/mL"
    spec["features"]["ptau217"]["column"]="cdr"
    cfg.write_text(json.dumps(spec))
    with pytest.raises(ValueError): ingest(src,cfg,out)

def test_independence_checks(tmp_path):
    src,cfg,out=fixture(tmp_path,"CBR-TLSA")
    ingest(src,cfg,out)
    path=out/"visits.csv"
    data=pd.read_csv(path)
    meta=processed(path)
    checkpoint,_=inspect_checkpoint(ROOT/"models/demo")
    with pytest.raises(ValueError): independent(checkpoint,meta,data,"")
    checkpoint["endpoint"]=AD
    with pytest.raises(ValueError): independent(checkpoint,meta,data,"test")
    checkpoint["endpoint"]=PROXY
    checkpoint["provenance"]["source_sha256"]=meta["processed_sha256"]
    with pytest.raises(ValueError): independent(checkpoint,meta,data,"test")

def test_calendar_landmark():
    from run import index_visits
    frame=pd.DataFrame(dict(date=["2021-02-01","2022-02-01"],month=[0.,11.99],id=["A","A"]))
    assert len(index_visits([(frame,0,10,False)]))==1

def test_score_engine_only_with_simulator():
    from external_validation import score_landmarks
    from run import Model,prepare,prefixes,index_visits
    from xgboost import XGBClassifier
    import torch
    path=ROOT/"models/bounded"
    meta,report=inspect_checkpoint(path)
    samples=index_visits(prefixes(simulate(12)))
    model=Model()
    model.load_state_dict(torch.load(path/"model.pt",map_location="cpu",weights_only=True))
    tree=XGBClassifier()
    tree.load_model(path/"tree.json")
    with np.load(path/"stats.npz") as stats:
        rows=prepare(samples,(stats["mu"],stats["sd"]),tree)
    source={"mapping":{"cohort":"simulation","release":"software-test"},"processed_sha256":"test","mapping_sha256":"test"}
    result=score_landmarks(model,rows,samples,meta,report,source,"internal synthetic test",12)
    assert len(result["ablations"])==14
    assert result["full"]["targets"]["conversion"]["q"] is None
    assert result["full"]["joint"]["n"]==12
    json.dumps(result,allow_nan=False)
