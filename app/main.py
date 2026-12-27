from pathlib import Path
import sys,os,json
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import streamlit as st
import pandas as pd
import numpy as np
import torch
from xgboost import XGBClassifier
from src.fusion.trajectory_encoder import Model
from src.data_pipeline.preprocessing import prepare
from src.utils.helpers import volumes
from src.utils.config import *

st.set_page_config(page_title="MLIF · Trajectory lab",layout="wide")
st.markdown("""<style>.block-container{padding-top:2rem;max-width:1250px}
[data-testid=stMetric]{background:#f1f7f6;border-radius:14px;padding:14px}
h1,h2,h3{letter-spacing:-.035em;color:#153d42}</style>""",unsafe_allow_html=True)
@st.cache_resource
def load(path,stamp):
    torch.set_num_threads(2)
    model=Model()
    model.load_state_dict(torch.load(path/"model.pt",map_location="cpu",weights_only=True))
    model.eval()
    tree=XGBClassifier()
    tree.load_model(path/"tree.json")
    with np.load(path/"stats.npz") as s: return model,tree,(s["mu"],s["sd"])

from app.workspace import workspace,clear
from app.laboratory import LAB,INFO,display
from src.records import BANNER,DISCLAIMER,frame
from src.analysis import expand
from src.governance import choices,inspect_checkpoint,legacy_stamp

s=st.session_state
if "route" not in s:
    clear()
    s.route="Home"
folders,default=choices(ROOT,os.getenv("MLIF_MODEL"))
selected=st.sidebar.radio("Checkpoint",list(folders),index=list(folders).index(default),key="checkpoint")
folder=folders[selected]
try:
    meta,report=inspect_checkpoint(folder)
    stamp=legacy_stamp(folder)
    report.update(checkpoint=meta["checkpoint"],endpoint=meta["endpoint"],manifest=meta["manifest_sha256"])
except (OSError,ValueError,KeyError,TypeError) as error:
    st.error(f"Cannot verify {selected}. {error}")
    st.stop()
if s.get("active_model",selected)!=selected:
    if s.demo: clear()
    s.result=None
    s.route="Visits" if s.get("profile") else "Home"
    st.info("Checkpoint changed. Run a new analysis to obtain results. Saved records were preserved.")
s.active_model=selected
st.sidebar.caption("Recommended synthetic candidate · bounded. Original experiment · demo.")
st.caption(f'Checkpoint · {selected} / {meta["designation"]} / {meta["architecture"]} / research only')
with st.sidebar.expander("Checkpoint metadata"):
    st.json({k:meta[k] for k in ["dataset_type","designation","training_participants","config","architecture","training_date","date_basis","endpoint","evaluation","manifest_sha256"]})
root=os.getenv("MLIF_SCANS") if report["volumes"] else None
def home():
    if s.route in LAB or s.route in INFO:
        display(s.route,ROOT,folder,meta)
        return
    if s.route in ["Visits","Behavior","Analysis","Results","Reports"] and not s.get("profile"):
        st.info("Create or open a participant first.")
        return
    if s.route=="Reports":
        if not s.get("result"): st.info("Run an analysis to generate a report."); return
        from src.reporting import research_report
        st.title("Research reports")
        text=research_report(s.context[0],s.result,s.demo,s.engine)
        st.download_button("Download participant report",text,"research-report.txt")
        st.text(text)
        return
    workspace(folder,report,stamp,root,load,folder)
start=st.Page(home,title="Research workspace",default=True)
pages=[st.Page("pages/"+f+".py",title=t) for f,t in zip(
    ["03_Trajectory_Prediction","01_Participant_Profile","02_Biomarker_Analysis","05_Engine","06_Explain","04_Research_Report"],
    ["Trajectory results","Participant summary","Biomarkers & trends","Module engine","Explain estimate","Evaluation"])]
page=st.navigation([start,*pages],position="hidden")
if s.demo or s.route=="Demo": st.warning(BANNER)
st.sidebar.title("MLIF Research Workspace")
def link(label,route,reset=False):
    if st.sidebar.button(label,use_container_width=True):
        if reset: clear()
        s.route=route
        if route=="Intake": s.update(step=0,edit=None,draft={},visit={})
        st.switch_page(start)
link("Home","Home",True)
link("New participant","Intake",True)
link("Participants","Participants",True)
link("Demonstration","Demo",True)
if s.get("profile"):
    st.sidebar.divider()
    st.sidebar.write(s.profile["id"])
link("Longitudinal visits","Visits")
link("Behavioral drift","Behavior")
link("Modality analysis","Analysis")
link("Trajectory Results","Results")
link("Research Reports","Reports")
if s.get("result") and (s.result["stamp"]!=stamp or s.result["report"].get("manifest",meta["manifest_sha256"])!=meta["manifest_sha256"]):
    st.warning("Model changed. Run a new analysis to use this checkpoint.")
    s.result=None
if not s.get("result"):
    for key in ["context","engine","engine_result","tree"]: s.pop(key,None)
if s.get("result"):
    r=s.result
    p=frame(s.profile,s.visits,s.demo).iloc[:r["n"]]
    prob,bounds=expand(r)
    model,tree,stats=load(folder,stamp)
    s.context=(p,prob,bounds,r["report"],stats,r["keep"])
    st.sidebar.divider()
    st.sidebar.caption(f'SAVED ANALYSIS · {len(p)} VISITS' if not s.demo else "DEMO ANALYSIS")
    for item in pages[1:]: st.sidebar.page_link(item)
    if "engine" not in s or s.get("engine_result")!=r:
        samples=[(p,0)]
        s.engine=(model,prepare(samples,stats,tree),volumes(samples,root if "Imaging" in r["keep"] else None))
        s.engine_result=r
        s.tree=tree
    if report["synthetic"] and not s.demo: st.warning("Research observations · model trained on synthetic data only.")
    if page.url_path==pages[-1].url_path and report["synthetic"]: st.warning(BANNER)
with st.sidebar.expander("MLIF Model Laboratory",expanded=s.route in LAB):
    for label in LAB:
        if st.button(label,key="nav-"+label):
            s.route=label
            st.switch_page(start)
with st.sidebar.expander("MLIF Information",expanded=s.route in INFO):
    for label in INFO:
        if st.button(label,key="nav-"+label):
            s.route=label
            st.switch_page(start)
st.sidebar.caption(DISCLAIMER)
if page.url_path==start.url_path or s.get("result"): page.run()
else: st.info("Open a participant and run MLIF Analysis to view results.")

