import streamlit as st
if not st.session_state.get('result') or 'context' not in st.session_state:
    st.info('Run MLIF Analysis first.')
    st.stop()
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from app.components.charts import show,trajectory
from src.utils.config import *
p,prob,bounds,report,stats,keep=st.session_state.context
import json
st.title("Held-out evaluation")
if "target_test" in report:
    with st.expander("Current state and conditional conversion metrics"):
        st.json(report["target_test"])
st.caption("The legacy three-class metrics below score joint outcomes. Conversion AUROC here uses the joint converter score among MCI visits.")
s=report["test"]
st.caption(f'{report["train"]} training · {report["calibration"]} calibration · {s["n"]} test participants. Fixed model run, independent of sidebar filters.')
for col,k in zip(st.columns(4),["f1","sensitivity","specificity","coverage"]):
    col.metric("Weighted F1" if k=="f1" else k.title(),"—" if s[k] is None else f"{s[k]:.1%}")
st.write("Class AUROC",s["auroc"])
st.write("Conversion and calibration",{k:s[k] for k in ["conversion_auc","concordance","ece","mean_set_size"]})
a,b=st.columns(2)
with a:
    st.subheader("Reliability")
    n,x,y=zip(*s["reliability"])
    f=go.Figure(go.Scatter(x=[0,1],y=[0,1],line_dash="dot",showlegend=False))
    f.add_scatter(x=x,y=y,mode="markers",marker_size=np.sqrt(n)*2+7,showlegend=False)
    show(f.update_xaxes(title="Confidence").update_yaxes(title="Accuracy"),270)
with b:
    st.subheader("Conversion-free survival")
    x,y=zip(*s["km"])
    show(go.Figure(go.Scatter(x=x,y=y,line_shape="hv")).update_xaxes(title="Months after MCI index").update_yaxes(range=[0,1]),270)
st.subheader("Modality removal")
ab=pd.DataFrame(report["ablations"]).T
ab["F1 drop"]=s["f1"]-ab.f1
ab["Removed"]=[4-len(k.split(" + ")) for k in ab.index]
st.dataframe(ab.sort_values("Removed"))
st.caption("Behavior alone uses the same trained model with other inputs masked.")
if "baselines" in report:
    st.subheader("Independently trained models")
    st.dataframe(pd.DataFrame(report["baselines"]).T[["f1","conversion_auc","sensitivity","specificity"]])
st.subheader("Subgroup audit")
st.dataframe(pd.DataFrame(report["groups"]).T)
st.download_button("Download evaluation",json.dumps(report,indent=2),"evaluation.json")

