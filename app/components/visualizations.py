import numpy as np
import plotly.graph_objects as go
import streamlit as st
from app.components.charts import show
from src.utils.config import *

def availability(p):
    z=np.array([p[g].notna().mean(axis=1) for g in [IM,GEN,CL,BE]])
    f=go.Figure(go.Heatmap(z=z,x=[f"M{v:g}" for v in p.month.round(1)],y=GROUPS,
        colorscale=["#edf1f4","#91d5c8","#00685d"],zmin=0,zmax=1,showscale=False,
        xgap=4,ygap=4,texttemplate="%{z:.0%}"))
    show(f,220)
