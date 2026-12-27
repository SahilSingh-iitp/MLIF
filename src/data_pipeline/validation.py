import numpy as np
import pandas as pd
from src.utils.config import *

def validate(df,training=True):
    df=df.copy()
    for key in ["id","month"]+(["cdr"] if training else []):
        if key not in df or df[key].isna().any(): raise ValueError("Missing "+key)
    df["id"]=df.id.astype(str).str.strip()
    if df.id.eq("").any(): raise ValueError("Empty participant ID")
    for c in FEATURES+["month"]+(["cdr"] if training else []):
        if c not in df: df[c]=np.nan
        df[c]=pd.to_numeric(df[c],errors="raise")
        if np.isinf(df[c]).any(): raise ValueError("Infinite "+c)
    if df.empty or df.duplicated(["id","month"]).any() or (df.month<0).any(): raise ValueError("Require unique nonnegative visit times")
    if training and not df.cdr.isin([0,.5,1,2,3]).all(): raise ValueError("Invalid CDR")
    if df[FEATURES].isna().all(axis=1).any(): raise ValueError("Visit without features")
    return df.sort_values(["id","month"])
