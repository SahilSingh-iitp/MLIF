import streamlit as st
from app.intake import intake
from src.analysis import *

s=st.session_state

def go(route):
    s.route=route
    st.rerun()

def clear():
    for key in list(s.keys()):
        if key.startswith(("field_","unit_","sim","trend")): s.pop(key,None)
    for key in ["profile","visits","result","context","engine","engine_result","tree","draft","visit","notice","cutoff","modalities","editing"]:
        s.pop(key,None)
    s.update(demo=False,rev=0,token=s.get("token",0)+1)

def begin(index=None):
    if index is None: clear()
    s.update(step=0,edit=index,draft=s.get("profile",{}),visit={} if index in [None,-1] else s.visits[index],token=s.token+1)
    go("Intake")

def landing():
    st.title("MLIF")
    st.header("Multimodal Longitudinal Intelligence Framework")
    st.write("An uncertainty-guided research framework for studying cognitive decline trajectories through multimodal biomarker fusion and behavioral drift analytics.")
    for col,(label,note,route) in zip(st.columns(2)+st.columns(2),[
        ("Start New Participant Analysis","Create a coded profile and record a baseline.","Intake"),
        ("Continue Existing Analysis","Open a local record or import dated observations.","Participants"),
        ("Explore Demonstration Dataset","Explore synthetic research data in a separate session workspace.","Demo"),
        ("Experimental Validation Lab","Test frozen models on an independent synthetic population.","Experimental Validation")]):
        with col.container(border=True):
            st.write(note)
            if st.button(label,type="primary" if route=="Intake" else "secondary",use_container_width=True):
                if route=="Intake": begin()
                clear()
                go(route)
    st.info(DISCLAIMER)

def participants():
    st.title("Participants")
    ids=records()
    if ids:
        pid=st.selectbox("Saved research ID",ids)
        if st.button("Open participant",type="primary"):
            rev,data=records(pid)
            clear()
            s.update(**data,rev=rev)
            go("Visits")
    else: st.info("No local records yet. Start an intake or import a CSV.")
    st.subheader("Import one participant")
    st.caption("ISO dates · one row per visit · use the same coded ID throughout. Blank means unavailable. Lab values require matching _unit and _date fields.")
    st.download_button("Download blank template",pd.DataFrame(columns=PROFILE+FIELDS).to_csv(index=False),"visits_template.csv")
    file=st.file_uploader("Research visits CSV",type="csv")
    if file and st.button("Validate and save import"):
        file.seek(0)
        p,rows=read_csv(file)
        rev=save(p,rows)
        clear()
        s.update(profile=p,visits=rows,result=None,rev=rev,notice="Imported and saved.")
        go("Visits")

def demo_picker(root):
    st.title("Demonstration dataset")
    if not (root/"demo.csv").exists() or not json.loads((root/"report.json").read_text())["synthetic"]:
        st.info("Select a synthetic checkpoint with a bundled demonstration dataset.")
        return
    df=pd.read_csv(root/"demo.csv")
    st.download_button("Sample CSV",export(df,True),"synthetic.csv")
    pid=st.selectbox("Synthetic participant",df.id.unique(),index=None)
    if st.button("Load demonstration",disabled=not pid):
        clear()
        rows=df[df.id==pid].to_dict("records")
        s.update(profile={"id":pid},visits=rows,demo=True,result=None)
        go("Visits")

def visits(df):
    st.title("Longitudinal visits")
    st.write("Research ID",s.profile["id"])
    if s.get("notice"): st.success(s.pop("notice"))
    if s.get("result"): st.info("Saved results available in the sidebar. Changing observations clears those results.")
    if not s.demo:
        st.caption("Records are stored locally in an unencrypted SQLite database. Use a restricted research workstation.")
        st.dataframe(pd.DataFrame([s.profile]),hide_index=True)
    cols=["month","age","cdr","mmse","moca","adas"] if s.demo else ["date","month","age","cdr","mmse","moca","adas"]
    st.dataframe(df[cols],hide_index=True)
    labels=[f"Month {m:.2f}" for m in df.month] if s.demo else df.date.tolist()
    ix=labels.index(st.selectbox("Visit",labels))
    if s.demo:
        with st.expander("Simulate a visit"):
            edited=st.data_editor(df.iloc[[ix]][FEATURES].T.rename(columns={ix:"Value"}),key=f"sim{s.token}-{ix}")
            if st.button("Apply simulation"):
                new={k:number(k,x) if pd.notna(x) else np.nan for k,x in edited.Value.items()}
                s.visits[ix].update(new)
                s.result=None
                s.notice="Session-only change applied."
                st.rerun()
    else:
        a,b,c=st.columns(3)
        if a.button("Add visit"): begin(-1)
        if b.button("Edit visit"): begin(ix)
        if ix>0:
            with c.popover("Delete visit"):
                st.warning("Permanently remove "+labels[ix]+" and invalidate results?")
                if st.button("Confirm deletion",key="del"+labels[ix]):
                    rows=s.visits[:ix]+s.visits[ix+1:]
                    rev=save(s.profile,rows,s.rev)
                    s.update(visits=rows,rev=rev,result=None,notice="Visit removed.")
                    st.rerun()
        else: c.caption("Baseline anchors this record. Edit it to correct values.")
    st.subheader("Compare observations")
    observed=[k for k in NUM if df[k].notna().any()]
    keys=st.multiselect("Measurements",observed,default=observed[:5])
    if keys: st.dataframe(df[keys].set_axis(labels).T)
    with st.expander("All recorded fields"): st.dataframe(df,hide_index=True)
    st.download_button("Export observations",export(df,s.demo),"synthetic_visits.csv" if s.demo else "observations.csv")
    if st.button("Check modalities",type="primary"): go("Analysis")

def behavior(df):
    st.title("Behavioral drift")
    st.caption("Baseline uses visits 1 and 2. Changes start at visit 3. A missing baseline pair or zero standard deviation prevents a z-score. Percentage change requires a nonzero mean.")
    for tab,(g,keys) in zip(st.tabs(list(STREAMS)),STREAMS.items()):
        with tab:
            st.dataframe(changes(df,keys))
            opts=[k for k in keys if df[k].notna().any()]
            if opts:
                k=st.selectbox("Trend",opts,key="trend"+g)
                z=drift(df[[k]].to_numpy(float),0)
                st.line_chart(df.set_index("month")[[k]])
                if np.isfinite(z).any(): st.line_chart(pd.DataFrame({"Drift z":z[:,0]},index=df.month))
                else: st.info("Insufficient observations or baseline variance for standardized drift.")
            else: st.info("No observations for this stream.")

def analysis(df,folder,report,stamp,root,load):
    st.title("Modality analysis")
    if "scan" in df and df.scan.notna().any() and not root:
        st.warning("Volume files are excluded. A volume-trained checkpoint and MLIF_SCANS directory are required.")
    if df.cdr.ge(1).any(): st.info("Only observations before the first CDR ≥ 1 are eligible.")
    df=df[df.cdr.ge(1).cumsum()==0]
    if df.empty: st.warning("No eligible visits."); return
    labels=[f"Month {m:.2f}" for m in df.month] if s.demo else df.date.tolist()
    cutoff=st.selectbox("Analyze through",labels,index=len(labels)-1)
    df=df.iloc[:labels.index(cutoff)+1]
    active=availability(df,root)
    usable=list(active.columns[active.any()])
    for col,g in zip(st.columns(4),GROUPS):
        col.markdown("**"+g+"**")
        col.write("Available" if g in usable else "Unavailable")
    st.dataframe(active.set_axis(labels[:len(df)]).replace({True:"Available",False:"—"}))
    st.caption("Clinical requires a measurement beyond age. Behavior requires a current observation and two distinct baseline values. Brain volume, cadence, generic fragmentation and carrier-only entries are descriptive.")
    if not usable: st.warning("Record a supported feature or complete the behavioral baseline and follow-up."); return
    keep=st.multiselect("Included modalities",usable,default=usable)
    if not keep or not active[keep].iloc[-1].any():
        st.warning("Select at least one modality with measurements at this visit or change the cutoff.")
        return
    if report["synthetic"]: st.warning("The checkpoint was trained on simulations. Estimates are for software exploration only.")
    if st.button("Run MLIF Analysis",type="primary"):
        with st.spinner("Encoding observations, fusing modalities and estimating uncertainty…"):
            model,tree,stats=load(folder,stamp)
            r=run_model(df,keep,model,tree,stats,report,stamp,root)
            if not s.demo: s.rev=save(s.profile,s.visits,s.rev,r)
            s.result=r
            go("Results")

def workspace(folder,report,stamp,root,load,base):
    try:
        route=s.route
        if route=="Home": landing()
        elif route=="Participants": participants()
        elif route=="Demo": demo_picker(base)
        elif route=="Intake": intake(s,go)
        else:
            df=frame(s.profile,s.visits,s.demo)
            if route=="Visits": visits(df)
            elif route=="Behavior": behavior(df)
            elif route=="Analysis": analysis(df,folder,report,stamp,root,load)
            elif route=="Results":
                if not s.get("result"): st.warning("Run an analysis first."); return
                from app.results import results
                results()
    except (ValueError,OSError,sqlite3.Error,RuntimeError) as err:
        st.error(str(err))
