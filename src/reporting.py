import numpy as np
import pandas as pd
import torch
from src.analysis import summary,availability
from src.records import STREAMS,changes,FEATURES,GROUPS
from src.uncertainty.monte_carlo import predict

def contributions(engine,keep):
    model,rows,scans=engine
    def estimate(groups):
        with torch.random.fork_rng():
            torch.manual_seed(41)
            return predict(model,rows,[int(g in groups) for g in GROUPS],scans)[0][0]
    base=estimate(keep)
    return base,{g:100*(base-estimate(set(keep)-{g})) for g in keep}

def research_report(p,r,demo,engine):
    lines=[summary(p,r,demo),"","VISIT HISTORY · blank values were unavailable"]
    active=availability(p,True if engine[2] is not None else None)
    for i,(_,row) in enumerate(p.iterrows()):
        lines.append(str(row.get("date",f'Month {row.month:g}')))
        lines.append("Available · "+(", ".join(active.columns[active.iloc[i]]) or "None"))
        lines.append("Unavailable · "+(", ".join(active.columns[~active.iloc[i]]) or "None"))
        for k,v in row.dropna().items():
            if k not in ["scan","id","date"] and not k.endswith(("_date","_unit")):
                unit=row.get(k+"_unit","")
                measured=row.get(k+"_date","")
                lines.append(f"  {k}   {v} "+(str(unit) if pd.notna(unit) else "")+" "+(str(measured) if pd.notna(measured) else ""))
        if pd.notna(row.get("scan_date")): lines.append("Scan date "+str(row.scan_date))
    lines+=["","BEHAVIORAL DRIFT · first two visits, unavailable if missing or constant baseline"]
    for name,keys in STREAMS.items():
        lines.extend([name,changes(p,keys).round(4).to_string(na_rep="—")])
    base,delta=contributions(engine,r["keep"])
    lines+=["","MODEL SENSITIVITY · joint probability point change with input versus removed",
            "Order · Stable / MCI without event / MCI with event"]
    for k,d in delta.items(): lines.append(k+"   "+"   ".join(f"{x:+.2f}" for x in d))
    lines+=["Matched dropout draws isolate each removal. Removing the only input leaves an unsupported reference.",
            "Associations are not causal. Sparse visits and missing inputs can reduce support.",
            "The conformal set concerns joint outcomes. Dropout ranges describe head variation only."]
    return "\n".join(lines)
