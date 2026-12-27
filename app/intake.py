import streamlit as st
import pandas as pd
from src.records import *

STEPS=["Participant profile","Cognitive assessment","Clinical biomarkers","Genomics","Neuroimaging","Behavior"]
NAMES=dict(zip(FEATURES,["Hippocampal volume (mm³)","Cortical thickness (mm)","Functional connectivity (DMN)","FDG uptake","Amyloid PET","Tau PET",
    "APOE ε4 allele count","APOE ε2 allele count","Polygenic risk score","Rare variant burden",
    "Plasma pTau-217","Aβ42/40","Neurofilament light","GFAP","MMSE","MoCA","ADAS-Cog","HbA1c","Systolic pressure","Diastolic pressure","BMI","Age at visit (years)",
    "Gait velocity (m/s)","Step-length variability (%)","Cadence variability (%)","Stride asymmetry (%)","WASO (min)","Sleep efficiency (%)","REM exits","Pause ratio","Articulation (syllables/s)","Lexical diversity","Response latency (ms)","Symbol-digit time (s)","Trail-making time (s)"]))
NAMES.update(cadence="Cadence (steps/min)",fragmentation="Sleep fragmentation index",brain_volume="Brain volume (mm³)",cdr="CDR")

def put(data,k,x):
    if x is None or x=="": data.pop(k,None)
    else: data[k]=x

def numeric(v,k,label=None):
    x=st.number_input(label or NAMES[k],value=float(v[k]) if k in v else None,format="%.5f",placeholder="Unavailable",key="field_"+k)
    put(v,k,x)

def calendar(v,k,label):
    d=st.date_input(label,value=day(v[k]) if v.get(k) else None,min_value=date(1900,1,1),max_value=date.today(),key="field_"+k)
    put(v,k,d.isoformat() if d else None)

def choice(v,k,label,options):
    opts=list(dict.fromkeys(options+([v[k]] if v.get(k) else [])))
    put(v,k,st.selectbox(label,opts,index=opts.index(v[k]) if k in v else None,placeholder="Unavailable",key="field_"+k))

def grid(v,keys):
    cols=st.columns(2)
    for i,k in enumerate(keys):
        with cols[i%2]: numeric(v,k)

def profile(p,v,locked):
    left,right=st.columns(2)
    with left:
        p["id"]=st.text_input("Participant research ID",p.get("id",""),key="field_id",disabled=locked,max_chars=40,help="Use a coded ID containing a digit. No names or contact details.").strip()
        numeric(v,"age")
        choice(p,"sex","Sex (self-reported)",["Female","Male","Intersex","Self-described","Prefer not to say"])
        numeric(p,"education","Years of education")
    with right:
        choice(p,"setting","Residence classification",["Urban","Rural","Other"])
        put(p,"language",st.text_input("Language preference",p.get("language",""),max_chars=40))
        calendar(p,"enrollment","Study enrollment date")
        calendar(p,"baseline","Baseline assessment date")
        if p.get("baseline"): v["date"]=p["baseline"]

def form_fields(step,p,v,locked):
    if step==0: profile(p,v,locked)
    if step==1:
        grid(v,["mmse","moca","adas","cdr"])
        choice(v,"classification","Existing classification",["Stable","MCI","AD","Other"])
    if step==2:
        st.caption("Use the indicated units and provide the collection date for each recorded value.")
        for k,unit in LAB.items():
            a,b,c=st.columns([3,2,1])
            with a: numeric(v,k)
            with b: calendar(v,k+"_date",NAMES[k]+" date")
            with c: v[k+"_unit"]=st.selectbox(NAMES[k]+" unit",[unit],key="unit_"+k)
    if step==3:
        absent=st.checkbox("Genetic information unavailable")
        choice(v,"genotype","APOE genotype (allele pair)",GENOTYPES)
        for a in "42": choice(v,"carrier"+a,"APOE ε"+a+" carrier",["Yes","No"])
        st.caption("Enter allele counts only if measured. Genotype specifies both counts. Carrier status alone is descriptive.")
        grid(v,GEN)
        if absent:
            for k in GEN+["genotype","carrier2","carrier4"]: v.pop(k,None)
    if step==4:
        st.caption("Pre-extracted features only. This form does not process raw MRI. A one-row CSV overrides the corresponding fields.")
        grid(v,IM+["brain_volume"])
        choice(v,"imaging","Imaging modality",["MRI","fMRI","PET","Multimodal","Other"])
        calendar(v,"scan_date","Scan date")
        st.caption("CSV columns · "+", ".join(IM+["brain_volume"]))
        file=st.file_uploader("Imaging features CSV",type="csv")
        if file:
            if file.size>100000: raise ValueError("Imaging CSV exceeds 100 KB.")
            file.seek(0)
            tab=pd.read_csv(file)
            if len(tab)!=1 or set(tab)-set(IM+["brain_volume"]): raise ValueError("Use one row of supported imaging columns.")
            v.update(tab.iloc[0].dropna().to_dict())
    if step==5:
        st.caption("Observations are associated with the visit date. Cadence and generic fragmentation are recorded separately from the trained features.")
        for label,keys in STREAMS.items():
            st.markdown("**"+label+"**")
            grid(v,keys)

def intake(s,go):
    step=s.step
    p,v=s.draft.copy(),s.visit.copy()
    st.title("Participant intake" if s.edit is None else "Visit editor")
    st.progress((step+1)/6,text=f"Step {step+1} of 6 · {STEPS[step]}")
    st.caption("Leave missing observations blank. Use only coded, authorized research data.")
    if s.edit is not None and s.edit!=0 and step==0:
        interval=st.selectbox("Visit interval",["Custom date","Month 3","Month 6","Month 12","Month 18","Month 24"])
        if interval!="Custom date":
            v["date"]=(pd.Timestamp(p["baseline"])+pd.DateOffset(months=int(interval.split()[1]))).date().isoformat()
            st.write(v["date"])
    try:
        with st.form(f"intake{s.token}_{step}"):
            if s.edit is not None and s.edit!=0 and step==0:
                st.write("Participant",p["id"])
                if interval=="Custom date": calendar(v,"date","Visit date")
                numeric(v,"age")
            else: form_fields(step,p,v,s.edit==0)
            left,right=st.columns(2)
            back=left.form_submit_button("Back",disabled=step==0)
            forward=right.form_submit_button("Next" if step<5 else "Save visit",type="primary")
        if back or forward:
            if not back:
                profile_check(p)
                if step==0 and s.edit is None and p["id"] in records():
                    raise ValueError("ID already saved. Open the existing record or choose another ID.")
                if step==0 and s.edit is not None and any(i!=s.edit and row["date"]==v.get("date") for i,row in enumerate(s.visits)):
                    raise ValueError("A visit already exists on that date.")
                if s.edit not in [None,0] and day(v.get("date"))<=day(p["baseline"]): raise ValueError("Follow-up must be after baseline.")
                if step==3 and v.get("genotype")!=s.visit.get("genotype"):
                    for k in ["e4","e2"]:
                        if v.get(k)==s.visit.get(k): v.pop(k,None)
                v=check_visit(v)
                if "education" in p: p["education"]=number("education",p["education"])
            if step==5 and forward:
                rows=[] if s.edit is None else list(s.visits)
                if s.edit is None or s.edit==-1: rows.append(v)
                else: rows[s.edit]=v
                rows=checked(p,rows)
                rev=save(p,rows,s.rev)
                s.update(profile=p,visits=rows,rev=rev,result=None,notice="Visit saved locally.")
                go("Visits")
            s.update(draft=p,visit=v,step=step+(-1 if back else 1))
            st.rerun()
    except (ValueError,sqlite3.Error) as err: st.error(str(err))
    if st.button("Cancel intake"): go("Visits" if s.edit is not None else "Home")

