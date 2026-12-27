import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from app.components.charts import show,trajectory
from src.utils.config import *
from src.analysis import summary,availability
from src.targets import separate,AD
def results():
    p,prob,bounds,report,stats,keep=st.session_state.context
    from src.uncertainty.calibration import decision
    s=st.session_state
    st.title("Cognitive trajectory")
    active=availability(p,True if report["volumes"] else None)
    age=p.age.dropna()
    st.write("Last recorded age",float(age.iloc[-1]) if len(age) else "Unavailable")
    st.write("Available · "+", ".join(active.columns[active.any()]))
    st.write("Missing · "+(", ".join(active.columns[~active.any()]) or "None"))
    st.write("Included · "+", ".join(keep))
    scores=separate(prob)
    endpoint="AD" if report.get("endpoint")==AD else "CDR ≥ 1 proxy"
    st.subheader("Current state and conditional 24-month risk")
    for col,label,value in zip(st.columns(3),["Stable now","MCI now","If MCI · "+endpoint],scores[-1]):
        col.metric(label,f"{value:.1%}" if np.isfinite(value) else "Unavailable")
    st.caption("The third estimate is conditional on current MCI. It applies only to that population. Class weighting can distort probabilities.")
    if report.get("endpoint")!=AD: st.caption("This checkpoint estimates observed CDR progression. It cannot establish AD conversion.")
    st.subheader("Joint outcome and uncertainty")
    st.caption("MCI here means current MCI without conversion in 24 months. Converter means current MCI with conversion. Dropout ranges and the set below apply to these joint classes only.")
    st.caption(f"{p.id.iloc[0]}   /   {len(p)} visits   /   Month {p.month.iloc[-1]:.1f}")
    sel,flag=decision(prob[-1],bounds[:,-1],report["q"])
    if len(keep)<4: st.warning("Exploratory ablation. Calibration does not transfer to this subset.")
    if flag or len(keep)<4: st.warning("Insufficient evidence for a single class")
    else: st.info("Leading trajectory · "+LABELS[sel[0]])
    if prob[-1].argmax()==2:
        t=p.month.iloc[-1]
        st.caption(f"Model review window · months {t:g} to {t+24:g}, conditional on MCI at the current visit.")
    for i,col in enumerate(st.columns(3)):
        col.write(f"{LABELS[i]} · {prob[-1,i]:.1%}")
        col.caption(f"Dropout range   {bounds[0,-1,i]:.1%} – {bounds[1,-1,i]:.1%}")
    st.subheader("Estimates by visit")
    trajectory(p.month,prob,bounds)
    st.caption("Each point uses only visits through that month. Bars show the middle 95% of 50 dropout draws. Converter refers to a 24-month window from an MCI visit.")
    st.write("95% target conformal set · "+(", ".join(LABELS[i] for i in sel) or "Empty"))
    st.caption("Calibration used one index visit per participant. Coverage at other visits is unknown. A set with zero or multiple classes, or a dropout range wider than 35 percentage points, triggers abstention.")
    out=pd.DataFrame(prob,columns=LABELS)
    out[["stable_now","mci_now","risk_24m_given_mci"]]=scores
    out["endpoint"]=endpoint
    out["checkpoint"]=report.get("checkpoint",s.get("active_model","historical"))
    out["artifact_fingerprint"]=s.result["stamp"]
    out.insert(0,"month",p.month.values)
    for i,name in enumerate(LABELS):
        out[name+"_low"]=bounds[0,:,i]
        out[name+"_high"]=bounds[1,:,i]
    out["synthetic_model"]=report["synthetic"]
    out["origin"]="synthetic" if s.demo else "research"
    out["id"]=p.id.values
    if "date" in p: out["date"]=p.date.values
    out["modalities"]=", ".join(keep)
    st.download_button("Export visit estimates",out.to_csv(index=False),"trajectory.csv")
    st.subheader("Research summary")
    text=summary(p,s.result,s.demo)
    st.text(text)
    st.download_button("Download research summary",text,"summary.txt")
