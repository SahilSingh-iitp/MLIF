import numpy as np
import pandas as pd
from src.targets import outcome_window
from src.utils.config import *

def simulate(n=240,*,legacy=False):
    r=np.random.default_rng(19)
    rows=[]
    for i in range(n):
        k=i%3
        age=r.integers(55,81)
        g=[r.binomial(2,.12+.12*k),r.binomial(2,.1),r.normal(k*.45),r.random()]
        profile=[r.choice(["F","M"]),r.choice([8,12,16]),r.choice(["Rural","Urban"])]
        base=r.normal(0,.25,len(BE))
        for j,t in enumerate([0,5+r.random(),12,18,24,30,36,42,48]):
            d=.08*k+min(k,1)*.55+(k==2)*t/27+r.normal(0,.16)
            im=np.array([6900,2.7,.7,1.4,.8,.7])+d*np.array([-850,-.22,-.11,-.17,.32,.25])+r.normal(size=6)*[330,.12,.08,.12,.23,.2]
            cl=np.array([.2,.1,12,90,29,28,6,5.6,122,78,24,age+t/12])+d*np.array([.25,-.014,7,48,-3,-4,7,.3,4,1,1,0])+r.normal(size=12)*[.1,.007,4,25,2,2,3,.6,11,6,3,0]
            b=np.array([1.3,3,4,2,25,94,4,.13,4,.8,400,35,50])+(base+d+r.normal(0,.32,len(BE)))*[-.17,1,1,.7,12,-6,2,.06,-.4,-.1,130,9,15]
            if r.random()<.36: im[:]=np.nan
            cl[r.random(len(CL))<.13]=np.nan
            event=30+6*((i//3)%3)
            cdr=0 if k==0 else 1 if k==2 and t>=event else .5
            rows.append([f"S{i:04}",t,cdr,"Simulation",*profile,*im,*g,*cl,*b])
    df=pd.DataFrame(rows,columns=["id","month","cdr","cohort","sex","education","setting",*FEATURES])
    if legacy: return df
    # Preserve the old generator only for controlled historical comparisons.
    # Draw two mutually exclusive allele categories per synthetic participant.
    alleles=r.random((n,2))
    p4=(.12+.12*(np.arange(n)%3))[:,None]
    df["e4"]=np.repeat((alleles<p4).sum(1),9)
    df["e2"]=np.repeat(((alleles>=p4)&(alleles<p4+.1)).sum(1),9)
    for k in set(FEATURES)-{"dmn","prs"}: df[k]=df[k].clip(lower=0)
    for k in ["mmse","moca"]: df[k]=df[k].round().clip(upper=30)
    for k in ["pause_ratio","lexical","ab42_40"]: df[k]=df[k].clip(upper=1)
    df["efficiency"]=df.efficiency.clip(upper=100)
    df["adas"]=df.adas.clip(upper=85)
    df["rem_frag"]=df.rem_frag.round()
    return df

def prefixes(df):
    for _,p in df.groupby("id"):
        p=p.sort_values("month")
        for i,row in enumerate(p.itertuples()):
            if row.cdr>=1: break
            y,duration,event=outcome_window(p,i)
            if y is not None: yield p.iloc[:i+1],y,duration,event
