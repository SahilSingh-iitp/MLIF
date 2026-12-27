from io import StringIO
import pytest
from streamlit.testing.v1 import AppTest
from src.analysis import *

P={"id":"R01","baseline":"2020-01-01"}
V=[{"date":f"202{i}-01-01","mmse":28-i,"gait_speed":x} for i,x in enumerate([1.,2.,3.])]

def test_persistence(tmp_path,monkeypatch):
    monkeypatch.setenv("MLIF_DB",str(tmp_path/"test.db"))
    assert save(P,V)==1
    rev,data=records("R01")
    assert len(data["visits"])==3
    data["visits"][1]["mmse"]=22
    assert save(P,data["visits"],rev)==2
    assert records("R01")[1]["visits"][1]["mmse"]==22
    with pytest.raises(ValueError): save(P,V,rev)

def test_roundtrip():
    df=frame(P,V)
    p,visits=read_csv(StringIO(export(df)))
    assert p==P and visits==V
    with pytest.raises(ValueError): read_csv(StringIO(export(df,True)))
    assert df.month.iloc[1]!=12
    assert availability(df).iloc[-1].tolist()==[False,False,True,True]
    assert changes(df,["gait_speed"]).iloc[0]["Drift z"]==3
    assert np.isnan(drift(np.array([[2.],[2.],[3.]]),.1)[-1,0])

@pytest.mark.parametrize("bad",[{"mmse":31},{"ptau217":2,"ptau217_unit":"mg","ptau217_date":"2019-01-01"},
    {"cdr":.7},{"genotype":"22","e4":1},{"date":"bad"},{"bmi":"inf"},{"age":-1}])
def test_invalid(bad):
    with pytest.raises(ValueError): checked(P,[{**V[0],**bad}])

def click(a,name):
    next(x for x in a.button if x.label==name).click().run()
    assert not a.exception
    assert not a.error,[e.value for e in a.error]

def app():
    a=AppTest.from_file("../app/main.py",default_timeout=90).run()
    assert not a.metric and not a.exception and "result" not in a.session_state
    return a

def test_intake(tmp_path,monkeypatch):
    monkeypatch.setenv("MLIF_DB",str(tmp_path/"ui.db"))
    a=app()
    click(a,"Start New Participant Analysis")
    a.text_input(key="field_id").set_value("R01")
    a.date_input(key="field_baseline").set_value(date(2020,1,1))
    click(a,"Next")
    a.number_input(key="field_mmse").set_value(27.)
    for _ in range(4): click(a,"Next")
    click(a,"Save visit")
    assert not a.metric
    click(a,"Check modalities")
    assert not a.metric
    click(a,"Run MLIF Analysis")
    assert len(a.metric)==3
    rev,data=records("R01")
    assert data["result"]["keep"]==["Clinical"]
    assert np.array(data["result"]["bounds"]).shape==(2,1,3)
    assert np.isclose(sum(data["result"]["prob"][0]),1)
    a=app()
    click(a,"Continue Existing Analysis")
    click(a,"Open participant")
    assert a.session_state["result"]==data["result"]
    click(a,"Add visit")
    a.date_input(key="field_date").set_value(date(2021,1,1))
    click(a,"Next")
    a.number_input(key="field_mmse").set_value(22.)
    for _ in range(4): click(a,"Next")
    click(a,"Save visit")
    assert records("R01")[1]["result"] is None
    assert len(records("R01")[1]["visits"])==2
    a.selectbox[0].select("2021-01-01").run()
    click(a,"Edit visit")
    click(a,"Next")
    a.number_input(key="field_mmse").set_value(21.)
    for _ in range(4): click(a,"Next")
    click(a,"Save visit")
    assert records("R01")[1]["visits"][1]["mmse"]==21
    a.selectbox[0].select("2021-01-01").run()
    click(a,"Confirm deletion")
    assert len(records("R01")[1]["visits"])==1
    click(a,"Behavioral drift")
    assert any(t.value=="Behavioral drift" for t in a.title)
    click(a,"Home")
    assert not a.metric and "profile" not in a.session_state

def test_no_support():
    df=frame(P,[{"date":P["baseline"],"age":65,"cadence":90}])
    assert not availability(df).any().any()
    with pytest.raises(ValueError): run_model(df,["Clinical"],None,None,None,{},"")

def test_behavior_only():
    df=frame(P,V)
    from src.fusion.trajectory_encoder import Model
    from src.data_pipeline.preprocessing import fit_stats
    class Tree:
        def predict_proba(self,x): return np.zeros((len(x),3))
    r=run_model(df,["Behavior"],Model(),Tree(),fit_stats(df),{"q":.8},"test")
    prob,bounds=expand(r)
    assert np.isnan(prob[:2]).all() and np.isfinite(prob[2]).all()
    assert r["flag"] and bounds.shape==(2,3,3)

def test_demo(tmp_path,monkeypatch):
    monkeypatch.setenv("MLIF_DB",str(tmp_path/"demo.db"))
    a=app()
    click(a,"Explore Demonstration Dataset")
    a.selectbox[0].select("S0002").run()
    click(a,"Load demonstration")
    click(a,"Check modalities")
    click(a,"Run MLIF Analysis")
    assert len(a.metric)==3 and not records()
    assert a.session_state["result"]["report"]["synthetic"]
    model,rows,scans=a.session_state["engine"]
    x=rows[0][0].unsqueeze(0)
    assert x.shape[-1]==86
    assert model.fusion(x,torch.ones(x.shape[:2],dtype=torch.bool),[1]*4).shape[-1]==272
    for page in ["01_Participant_Profile","02_Biomarker_Analysis","03_Trajectory_Prediction","04_Research_Report","05_Engine","06_Explain"]:
        a.switch_page("pages/"+page+".py").run()
        assert not a.exception and a.title

