import json
import numpy as np
import pytest
from io import StringIO
from src.evaluation.laboratory import independent,landmarks,perturb,experiment
from src.records import read_csv,records
from adni_align import align
from streamlit.testing.v1 import AppTest
from datetime import date

def test_independent_generator():
    a=independent(77,24)
    assert a.equals(independent(77,24)) and not a.equals(independent(78,24))
    t=landmarks(a)
    assert len(t)>0 and all(s[0].month.max()==12 for s in t)
    p=perturb(t,.1,np.ones(35),8)
    assert not p[0][0].equals(t[0][0])
    assert p[0][0].isna().equals(t[0][0].isna())
    assert p[0][0].cdr.equals(t[0][0].cdr)

def test_experiment():
    r=experiment("models/bounded",409,30)
    assert r["shapes"][1][-1]==272 and len(r["controls"])==5
    assert len(r["missing"])==14 and len(r["noise"])==3
    assert r["missing"]["Behavior"]["workspace_abstention"]==1
    assert 0<=r["full"]["brier"]<=2
    json.dumps(r,allow_nan=False)

def test_upload():
    with pytest.raises(ValueError): read_csv(StringIO("id,date,baseline,classification\nR1,2020-01-01,2020-01-01,=2+2"))
    with pytest.raises(ValueError): read_csv(StringIO("id,date,baseline,email\nR2,2020-01-01,2020-01-01,x"))

def test_align(tmp_path):
    raw=tmp_path/"raw"
    raw.mkdir()
    df=independent(4,2)
    df["date"]=__import__("pandas").to_datetime(df.month,unit="D",origin="2020-01-01").dt.strftime("%Y-%m-%d")
    specs={}
    for d,k in zip(["clinical","imaging","biomarker","genetics"],["mmse","thickness","gfap","e2"]):
        df[["id","date",k]].to_csv(raw/(d+".csv"),index=False)
        specs[d]=dict(file=d+".csv",columns={"id":"coded_id","date":"visit_date",k:k},format="%Y-%m-%d")
    path=tmp_path/"map.json"
    path.write_text(json.dumps(specs))
    align(raw,path,tmp_path/"interim")
    assert (tmp_path/"interim/alignment.json").exists()

def test_release_workflow(monkeypatch,tmp_path):
    monkeypatch.setenv("MLIF_DB",str(tmp_path/"local.sqlite"))
    monkeypatch.delenv("MLIF_MODEL",raising=False)
    a=AppTest.from_file("../app/main.py",default_timeout=120).run()
    def click(label):
        next(b for b in a.button if b.label==label).click().run()
        assert not a.exception and not a.error
    click("Start New Participant Analysis")
    a.text_input(key="field_id").set_value("TEST19")
    a.date_input(key="field_baseline").set_value(date(2021,1,1))
    for j in range(3):
        if j:
            click("Add visit")
            a.date_input(key="field_date").set_value(date(2021+j,j,2))
        click("Next")
        a.number_input(key="field_mmse").set_value(float(28-j))
        for _ in range(4): click("Next")
        a.number_input(key="field_gait_speed").set_value(1.3-j*.1)
        click("Save visit")
    a.radio[0].set_value("bounded").run()
    click("Check modalities")
    click("Run MLIF Analysis")
    assert len(a.metric)==3
    click("Research Reports")
    assert any("MODEL SENSITIVITY" in t.value and "BEHAVIORAL DRIFT" in t.value for t in a.text)
    click("Participants")
    click("Open participant")
    assert len(a.session_state["visits"])==3
    click("Experimental Validation")
    click("Run synthetic validation")
    assert a.dataframe and len(records())==1
    for page in ["Noise Sensitivity","Uncertainty Analysis","Architecture","Model Checkpoints","Generalization","Missing Modality","Baseline Comparison"]:
        click(page)
    assert not a.exception
