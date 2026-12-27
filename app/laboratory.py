import json
import pandas as pd
import streamlit as st
from src.evaluation.laboratory import experiment
from src.governance import BUILTINS,inspect_checkpoint,encode

LAB=["Model Checkpoints","Experimental Validation","Generalization","Missing Modality","Noise Sensitivity","Longitudinal Robustness","Behavioral Evaluation","Uncertainty Analysis","Baseline Comparison"]
INFO={"Architecture":"audit/ARCHITECTURE.md","Dataset Information":"DATA_INTEGRATION.md","Scientific Audit":"SCIENTIFIC_AUDIT.md","Documentation":"GUIDE.md"}

def display(route,base,folder,meta):
    st.title(route)
    if route in INFO:
        file=base/INFO[route]
        st.markdown(file.read_text(encoding="utf8"))
        st.download_button("Download document",file.read_bytes(),file.name)
        return
    if route==LAB[0]:
        for name in BUILTINS:
            m,r=inspect_checkpoint(base/"models"/name)
            with st.expander(name+" · "+m["dataset_type"],expanded=name==folder.name):
                st.write(m["architecture"],m["designation"],m["training_participants"],"training participants")
                st.caption(m["date_basis"]+" · "+m["training_date"])
                st.json(dict(training=m["config"],evaluation=r["test"]))
        return
    st.warning("Synthetic stress tests only · no participant records or external validation")
    if folder.name not in BUILTINS or meta["designation"]!="synthetic":
        st.info("Choose a built-in synthetic checkpoint.");return
    st.write("Independent generator · seed 409 · month 12 landmark · frozen MLIF weights")
    key="lab_"+meta["manifest_sha256"]
    if st.button("Run synthetic validation",type="primary"):
        with st.spinner("Running frozen inference, stress tests and training-only comparisons…"):
            st.session_state[key]=experiment(folder)
    data=st.session_state.get(key)
    path=base/"experiments"/(folder.name+".json")
    if not data and path.exists():
        data=json.loads(path.read_text())
        if data["manifest"]!=meta["manifest_sha256"]: data=None
        else: st.caption("Saved release experiment · run again to reproduce")
    if not data: st.info("Run the experiment to populate this view.");return
    st.write(f'{data["eligible"]} eligible landmarks from {data["generated"]} simulated participants')
    rows={"Full MLIF":data["full"]}
    if route in [LAB[1],LAB[8]]: rows.update(data["controls"])
    if route==LAB[3]: rows.update(data["missing"])
    if route==LAB[4]: rows.update({k+" SD":v for k,v in data["noise"].items()})
    if route==LAB[5]: rows.update(data["history"])
    if route==LAB[6]: rows.update({"Behavior mask only":data["missing"]["Behavior"],"Drift logistic":data["controls"]["Behavioral-only"],"Without behavior":data["missing"]["Imaging + Genomics + Clinical"]})
    if route==LAB[7]: rows.update(data["controls"])
    table=pd.DataFrame({name:{**{k:v[k] for k in ["f1","conversion_auc","sensitivity","specificity","brier","ece","coverage","mean_set_size","abstention","workspace_abstention"]},**{k+" AUC":x for k,x in v["auroc"].items()}} for name,v in rows.items()}).T
    st.dataframe(table.round(4))
    if len(rows)>1: st.bar_chart(table[["f1","conversion_auc"]],stack=False)
    st.caption("Joint classes · argmax before abstention. Conversion AUC uses MCI landmarks. Controls use their own calibration sets. Partial input triggers mandatory workspace abstention.")
    with st.expander("Full model details",expanded=route in [LAB[2],LAB[7]]): st.json(data["full"])
    st.download_button("Download experimental validation report",encode(data),folder.name+"-validation.json")
    st.download_button("Export comparison CSV",table.to_csv(),"comparison.csv")
