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
st.title("Module engine")
st.caption("Latest visit · 272 features before temporal fusion")
with torch.no_grad():
    x,l,_=batch(rows)
    z=model.fusion(x,torch.ones(x.shape[:2],dtype=torch.bool),[int(g in keep) for g in GROUPS],scans)
    h,_=model.rnn(z)
    weights=model.att(h).flatten().softmax(0).numpy()
for col,g,part,method in zip(st.columns(4),GROUPS,z[0,-1].split([128,32,64,48]),
    ["Regional features and velocity" + (" + 3D ResNet-18" if scans else ""),
     "XGBoost + learned projection","Rotary attention with visit times","Temporal convolution on drift"]):
    col.metric(g,f"{part.numel()} dims")
    col.caption(method)
    col.bar_chart(part.numpy(),height=135,color="#008476")
st.subheader("Visit attention")
st.bar_chart(pd.DataFrame({"Weight":weights},index=p.month),height=195,color="#5265cf")
st.caption("A bidirectional LSTM processes the observed history. Attention weights describe pooling and do not establish causal effects.")
st.subheader("Feature availability")
st.dataframe(p[FEATURES].notna().set_axis(p.month).T)

