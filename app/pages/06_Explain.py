import streamlit as st
if not st.session_state.get('result') or 'context' not in st.session_state:
    st.info('Run MLIF Analysis first.')
    st.stop()
import torch
import pandas as pd
import numpy as np
from src.utils.config import *
from src.uncertainty.monte_carlo import batch,predict
p,prob,bounds,report,stats,keep=st.session_state.context
model,rows,scans=st.session_state.engine
st.title("Explain estimate")
st.caption("The model repeats inference after removing one modality at a time, using identical dropout masks.")
def estimate(groups):
    with torch.random.fork_rng():
        torch.manual_seed(41)
        return predict(model,rows,[int(g in groups) for g in GROUPS],scans)[0][0]
base=estimate(keep)
delta=pd.DataFrame({g:100*(base-estimate(set(keep)-{g})) for g in keep},index=LABELS).T
idx=base.argmax()
name=LABELS[idx]
top=delta[name].abs().idxmax()
change=delta.loc[top,name]
st.subheader(f"{name} has the highest mean probability")
if abs(change)<.1: st.write("No removal shifted that probability by at least 0.1 percentage point.")
else: st.write(f"Removing {top.lower()} {'decreased' if change>0 else 'increased'} the {name} estimate by {abs(change):.1f} percentage points. This was the largest shift among the selected modalities.")
st.bar_chart(delta,stack=False)
st.dataframe(delta.round(2))
st.caption("Values are percentage points with the modality present minus its removal. These changes can overlap and do not measure clinical importance. Removing the only selected modality leaves the model with no input signal.")
from src.data_pipeline.preprocessing import prepare
st.subheader("Feature sensitivity")
st.caption("Each row removes one observed feature across all visits and repeats preprocessing. These differences describe model behavior only. Correlated features and missingness affect the estimates.")
features=[k for group,keys in zip(GROUPS,[IM,GEN,CL,BE]) if group in keep for k in keys if p[k].notna().any()]
if features:
    trials=[(p.assign(**{k:np.nan}),0) for k in features]
    encoded=prepare(trials,stats,st.session_state.tree)
    shifts={}
    for key,row in zip(features,encoded):
        with torch.random.fork_rng():
            torch.manual_seed(41)
            alt=predict(model,[row],[int(g in keep) for g in GROUPS],scans)[0][0]
        shifts[key]=100*(base-alt)
    table=pd.DataFrame(shifts,index=LABELS).T
    st.dataframe(table.loc[table[name].abs().sort_values(ascending=False).index])
st.caption("Missing or excluded modalities, few visits and broad dropout ranges can limit the evidence. Simulation-trained probabilities may not transfer to research data.")

