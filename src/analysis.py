import numpy as np
import torch
from src.records import *
from src.data_pipeline.preprocessing import prepare
from src.uncertainty.monte_carlo import predict
from src.uncertainty.calibration import decision
from src.utils.helpers import volumes
from src.targets import separate,PROXY

def availability(df,root=None):
    d=drift(df[BE].to_numpy(float),0)
    image=df[IM].notna().any(axis=1)
    if root and "scan" in df: image=image|df.scan.notna()
    return pd.DataFrame(dict(zip(GROUPS,[image,df[GEN].notna().any(axis=1),
        df[CL[:-1]].notna().any(axis=1),np.isfinite(d).any(axis=1)])),index=df.index)

def run_model(df,keep,model,tree,stats,report,stamp,root=None):
    if df.empty or df.month.duplicated().any() or not df.month.is_monotonic_increasing: raise ValueError("Check visit chronology.")
    if df.cdr.ge(1).any(): raise ValueError("Choose a cutoff before CDR reaches 1.")
    active=availability(df,root)
    if not keep or not set(keep)<=set(active.columns[active.any()]): raise ValueError("Select available modalities.")
    eligible=active[keep].any(axis=1).to_numpy()
    idx=np.flatnonzero(eligible)
    if idx[-1]!=len(df)-1: raise ValueError("No selected measurements at the cutoff. Choose an earlier visit.")
    samples=[(df.iloc[:i+1],0) for i in idx]
    rows=prepare(samples,stats,tree)
    with torch.random.fork_rng():
        torch.manual_seed(77)
        prob,bounds=predict(model,rows,[int(g in keep) for g in GROUPS],volumes(samples,root if "Imaging" in keep else None))
    if prob.shape!=(len(idx),3) or bounds.shape!=(2,len(idx),3) or not np.isfinite(bounds).all() or not np.isfinite(prob).all():
        raise ValueError("Invalid model output. Check measurements and model artifacts.")
    selected,flag=decision(prob[-1],bounds[:,-1],report["q"])
    scores=separate(prob)
    targets=dict(endpoint=report.get("endpoint",PROXY),stable_now=scores[:,0].tolist(),mci_now=scores[:,1].tolist(),
                 risk_24m_given_mci=[float(v) if np.isfinite(v) else None for v in scores[:,2]])
    return dict(n=len(df),idx=idx.tolist(),keep=keep,prob=prob.tolist(),bounds=bounds.tolist(),targets=targets,
        selected=selected.tolist(),flag=bool(flag or len(keep)<4),report=report,stamp=stamp)

def expand(r):
    p=np.full((r["n"],3),np.nan)
    b=np.full((2,r["n"],3),np.nan)
    p[r["idx"]]=r["prob"]
    b[:,r["idx"]]=r["bounds"]
    return p,b

def summary(df,r,demo):
    last=np.array(r["prob"][-1])
    state=separate(last)
    lines=[BANNER if demo else "Research observations",DISCLAIMER,
        "Synthetic training data" if r["report"]["synthetic"] else "Research checkpoint",
        f'Participant {df.id.iloc[0]} • {len(df)} visits over {df.month.iloc[-1]:.2f} months',
        "Included · "+", ".join(r["keep"]),
        "Excluded or unavailable · "+(", ".join(g for g in GROUPS if g not in r["keep"]) or "None"),
        "Checkpoint · "+r["report"].get("checkpoint","historical")+" / "+r.get("stamp",""),
        f"Current stable {state[0]:.1%} · Current MCI {state[1]:.1%}",
        "Conditional 24-month risk given MCI · "+(f"{state[2]:.1%}" if np.isfinite(state[2]) else "Unavailable"),
        "Outcome · "+r["report"].get("endpoint",PROXY),
        "Joint outcomes · MCI denotes MCI without conversion. Converter denotes MCI with conversion."]
    for i,g in enumerate(LABELS):
        lines.append(f'{g} {last[i]:.1%} (dropout range {r["bounds"][0][-1][i]:.1%} – {r["bounds"][1][-1][i]:.1%})')
    lines.append("Conformal set · "+(", ".join(LABELS[i] for i in r["selected"]) or "Empty"))
    lines.append("Insufficient evidence" if r["flag"] else "Single class under the model threshold")
    lines.append("Calibration may not transfer to this participant or visit. Model estimates are exploratory.")
    lines.append("First and last available measurements")
    for k in NUM:
        a=df[k].dropna()
        if len(a)>1: lines.append(f"{k}   {a.iloc[0]:g} → {a.iloc[-1]:g}   ({a.iloc[-1]-a.iloc[0]:+.4g})")
    return "\n".join(lines)
