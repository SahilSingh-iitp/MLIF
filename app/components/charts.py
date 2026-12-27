import plotly.graph_objects as go
import streamlit as st
from src.utils.config import LABELS
COLORS=["#008476","#5265cf","#d46238"]

def show(fig,height=330):
    fig.update_layout(height=height,margin=dict(l=12,r=15,t=18,b=10),hovermode="x unified",
                      legend=dict(orientation="h",y=1.15),plot_bgcolor="white")
    fig.update_yaxes(gridcolor="#e5ecee")
    st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False})

def trajectory(t,p,bounds):
    f=go.Figure()
    for i,(label,color) in enumerate(zip(LABELS,COLORS)):
        f.add_scatter(x=t,y=p[:,i],name=label,line_color=color,mode="lines+markers",
                      error_y=dict(type="data",symmetric=False,array=(bounds[1,:,i]-p[:,i]).clip(0),
                                   arrayminus=(p[:,i]-bounds[0,:,i]).clip(0),thickness=1))
    f.update_yaxes(range=[0,1.02],tickformat=".0%")
    f.update_xaxes(title="Months from baseline")
    show(f,380)
