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
from app.components.visualizations import availability
st.title("Participant "+p.id.iloc[0])
for col,key in zip(st.columns(4),["cohort","sex","education","setting"]):
    col.metric(key.title(),str(p.iloc[-1].get(key,"—")))
st.subheader("Available measurements")
availability(p)
st.caption("Share of observed tabular features by visit, before modality exclusions.")
st.dataframe(p.drop(columns=["scan"],errors="ignore"),hide_index=True)

