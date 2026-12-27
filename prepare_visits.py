"""Merge visit-level features from pre-segmented recordings and aligned genotype tables."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from src.modules.genomics import standardized_prs
from src.data_pipeline.validation import validate

def behavior(group):
    result={}
    def values(k):
        return group[k].dropna().to_numpy(float) if k in group else np.array([])
    for key in ["gait_speed","latency","symbol","trail"]:
        a=values(key)
        if len(a): result[key]=np.median(a)
    for key,out in [("step_length","step_cv"),("cadence","cadence_cv")]:
        a=values(key)
        if len(a)>1 and a.mean()>0: result[out]=100*a.std()/a.mean()
    left,right=values("left_stride"),values("right_stride")
    if len(left) and len(right) and left.mean()+right.mean()>0:
        result["asymmetry"]=200*abs(left.mean()-right.mean())/(left.mean()+right.mean())
    if "stage" in group:
        stages=group.stage.dropna().to_numpy()
        asleep=np.flatnonzero(stages!="W")
        if len(asleep):
            result["waso"]=.5*(stages[asleep[0]:asleep[-1]+1]=="W").sum()
            result["efficiency"]=100*len(asleep)/len(stages)
            result["rem_frag"]=int(((stages[:-1]=="REM")&(stages[1:]!="REM")).sum())
    pauses=values("pause_s")
    if len(pauses) and 0<=pauses.sum()<60:
        result["pause_ratio"]=pauses.sum()/60
        syllables=values("syllables")
        if len(syllables): result["articulation"]=syllables.sum()/(60-pauses.sum())
    if "word" in group:
        words=group.word.dropna().str.lower()
        if len(words): result["lexical"]=words.nunique()/len(words)
    return result

def merge(df,extra,keys):
    joined=df.merge(extra,on=keys,how="left",validate="many_to_one",suffixes=("","_derived"))
    for col in extra:
        if col+"_derived" in joined:
            joined[col]=joined.pop(col+"_derived").combine_first(joined[col])
    return joined

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("visits",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--events")
    parser.add_argument("--genotypes")
    parser.add_argument("--weights")
    parser.add_argument("--reference")
    args=parser.parse_args()
    def read(f): return pd.read_csv(f,dtype={"id":str})
    df=read(args.visits)
    if args.events:
        features=[dict(id=i,month=t,**behavior(group)) for (i,t),group in read(args.events).groupby(["id","month"])]
        df=merge(df,pd.DataFrame(features),["id","month"])
    if args.genotypes:
        if not args.weights or not args.reference: parser.error("Supply weights and reference")
        weights=read(args.weights)
        keys=weights.variant.tolist()
        if len(set(keys))!=len(keys): parser.error("Duplicate variants")
        geno=read(args.genotypes)
        def dosage(table):
            x=table[keys].to_numpy(float)
            if not np.isfinite(x).all() or (x<0).any() or (x>2).any(): raise ValueError("Invalid dosage")
            return x
        geno["prs"]=standardized_prs(dosage(geno),weights.beta.to_numpy(float),dosage(read(args.reference)))
        df=merge(df,geno[["id","prs"]],["id"])
    validate(df).to_csv(args.output,index=False,mode="x")

if __name__=="__main__": main()
