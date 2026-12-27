import json,os,re,sqlite3
from datetime import date
from pathlib import Path
from contextlib import closing
import numpy as np
import pandas as pd
from src.utils.config import *
from src.modules.behavioral import drift

PROFILE=["id","sex","education","setting","language","enrollment","baseline"]
LAB=dict(zip(CL[:4]+CL[7:11],["pg/mL","ratio","pg/mL","pg/mL","%","mmHg","mmHg","kg/m²"]))
EXTRA=["brain_volume","cadence","fragmentation","cdr"]
NUM=FEATURES+EXTRA
DETAIL=["date","classification","genotype","carrier4","carrier2","imaging","scan_date","scan"]
FIELDS=NUM+DETAIL+[k+s for k in LAB for s in ("_date","_unit")]
RANGES={"age":(0,120),"education":(0,100),"mmse":(0,30),"moca":(0,30),"adas":(0,85),
        "efficiency":(0,100),"pause_ratio":(0,1),"lexical":(0,1),"ab42_40":(0,1),"hba1c":(0,100)}
GENOTYPES=["22","23","24","33","34","44"]
STREAMS={"Gait":BE[:4]+["cadence"],"Sleep":BE[4:7]+["fragmentation"],"Speech":BE[7:10],"Digital":BE[10:]}
DISCLAIMER="MLIF is an experimental research decision-support prototype. It is not a medical diagnostic system. All predictions require expert interpretation."
BANNER="SYNTHETIC DATA — FOR SOFTWARE DEMONSTRATION ONLY"

def day(s):
    try: return date.fromisoformat(str(s))
    except ValueError: raise ValueError("Use valid ISO dates (YYYY-MM-DD).")

def profile_check(p):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{1,39}",p.get("id","")) or not re.search(r"\d",p["id"]):
        raise ValueError("Use a coded ID of 2–40 letters, digits, hyphens or underscores including a digit.")
    if re.fullmatch("S[0-9]{4}",p["id"],re.I): raise ValueError("S#### IDs are reserved for demonstration.")
    if day(p.get("baseline"))>date.today(): raise ValueError("Baseline cannot be in the future.")
    if p.get("enrollment") and day(p["enrollment"])>day(p["baseline"]): raise ValueError("Enrollment follows baseline.")
    if "education" in p: number("education",p["education"])
    for k in ["language","sex","setting"]:
        if k in p and not re.fullmatch(r"[\w /()-]{1,40}",str(p[k])): raise ValueError("Invalid "+k)

def number(k,v):
    try: x=float(v)
    except (TypeError,ValueError): raise ValueError("Expected a number for "+k)
    lo,hi=RANGES.get(k,(-1e10 if k in ["prs","dmn","rare"] else 0,1e10))
    if not np.isfinite(x) or not lo<=x<=hi: raise ValueError(f"Invalid {k} (allowed {lo} to {hi})")
    if k=="cdr" and x not in [0,.5,1,2,3]: raise ValueError("Invalid CDR")
    if k in ["e2","e4"] and x not in [0,1,2]: raise ValueError("Invalid allele count")
    return x

def check_visit(raw):
    v={k:x for k,x in raw.items() if k in FIELDS and x is not None and x!=""}
    d=day(v.get("date"))
    if d>date.today(): raise ValueError("Visit cannot be in the future.")
    for k in NUM:
        if k in v: v[k]=number(k,v[k])
    for k,unit in LAB.items():
        if k in v:
            if v.get(k+"_unit")!=unit: raise ValueError(f"{k} requires {unit}")
            if day(v.get(k+"_date"))>d: raise ValueError(k+" measured after visit")
        else:
            v.pop(k+"_unit",None); v.pop(k+"_date",None)
    if "scan_date" in v and day(v["scan_date"])>d: raise ValueError("Scan follows visit.")
    if "scan" in v and not re.fullmatch(r"[\w-]+\.npy",str(v["scan"])): raise ValueError("Invalid scan filename")
    if "genotype" in v:
        v["genotype"]=str(v["genotype"])
        if v["genotype"] not in GENOTYPES: raise ValueError("Invalid APOE genotype")
    for a in "24":
        k="e"+a
        if "genotype" in v and v.setdefault(k,v["genotype"].count(a))!=v["genotype"].count(a): raise ValueError("Conflicting APOE count")
        status=v.get("carrier"+a)
        if status and (status not in ["Yes","No"] or (k in v and (v[k]>0)!=(status=="Yes"))): raise ValueError("Conflicting carrier status")
    if v.get("e2",0)+v.get("e4",0)>2: raise ValueError("Invalid APOE counts")
    if "sbp" in v and "dbp" in v and v["sbp"]<=v["dbp"]: raise ValueError("Check systolic and diastolic pressure.")
    return v

def checked(p,visits):
    profile_check(p)
    rows=sorted([check_visit(v) for v in visits],key=lambda x:x["date"])
    if not rows or rows[0]["date"]!=p["baseline"]: raise ValueError("Include the baseline visit on the baseline date.")
    if len({v["date"] for v in rows})!=len(rows): raise ValueError("Duplicate visit date.")
    return rows

def frame(p,visits,demo=False):
    rows=visits if demo else checked(p,visits)
    df=pd.DataFrame([{**p,**v} for v in rows])
    if not demo: df["month"]=[(day(v["date"])-day(p["baseline"])).days*12/365.2425 for v in rows]
    for k in NUM:
        if k not in df: df[k]=np.nan
    return df

def read_csv(source):
    if getattr(source,"size",0)>5_000_000: raise ValueError("CSV exceeds 5 MB.")
    df=pd.read_csv(source,dtype=str,keep_default_na=False)
    if df.empty or not {"id","date","baseline"}<=set(df): raise ValueError("Require id, baseline and date.")
    if set(df)-set(PROFILE+FIELDS+["month","origin"]): raise ValueError("Unexpected columns. Use the workspace template.")
    if "origin" in df and not df.origin.eq("research").all(): raise ValueError("Only research records may be imported.")
    p={}
    for k in PROFILE:
        if k in df:
            values=df.loc[df[k]!="",k].unique()
            if len(values)>1: raise ValueError("Import one consistent participant profile.")
            if len(values): p[k]=values[0]
    if len(df)>500: raise ValueError("Maximum 500 visits per upload.")
    for k in ["classification","imaging"]:
        if k in df and not df[k].str.fullmatch(r"[\w /()-]{0,40}").all(): raise ValueError("Invalid descriptive field.")
    return p,checked(p,df.to_dict("records"))

def export(df,demo=False):
    out=df.copy()
    out["origin"]="synthetic" if demo else "research"
    return out.to_csv(index=False)

def changes(df,keys):
    a=df[keys].to_numpy(float)
    mean=a[:2].mean(0) if len(a)>=2 else a[0]
    delta=a[-1]-mean if len(a)>2 else np.full(len(keys),np.nan)
    percent=np.divide(100*delta,mean,out=np.full_like(mean,np.nan),where=mean!=0)
    return pd.DataFrame({"Baseline mean":mean,"Current":a[-1],"Change":delta,"Absolute change":abs(delta),
        "Change %":percent,"Drift z":drift(a,0)[-1],"Observed visits":np.isfinite(a).sum(0)},index=keys)

def database():
    path=Path(os.getenv("MLIF_DB",Path(os.getenv("LOCALAPPDATA",Path.home()))/"MLIF"/"participants.sqlite3"))
    path.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    if path.is_symlink(): raise ValueError("Use a local database file.")
    db=sqlite3.connect(path)
    if os.name!="nt": path.chmod(0o600)
    db.execute("CREATE TABLE IF NOT EXISTS records(id TEXT PRIMARY KEY, rev INTEGER, payload TEXT)")
    return db

def records(pid=None):
    with closing(database()) as db:
        if pid is None: return [r[0] for r in db.execute("SELECT id FROM records ORDER BY id")]
        rev,data=db.execute("SELECT rev,payload FROM records WHERE id=?",(pid,)).fetchone()
        return rev,json.loads(data)

def save(p,visits,rev=0,result=None):
    data=json.dumps(dict(profile=p,visits=checked(p,visits),result=result),allow_nan=False)
    with closing(database()) as db,db:
        if rev: cur=db.execute("UPDATE records SET rev=rev+1,payload=? WHERE id=? AND rev=?",(data,p["id"],rev))
        else: cur=db.execute("INSERT OR IGNORE INTO records VALUES(?,1,?)",(p["id"],data))
        if not cur.rowcount: raise ValueError("ID already exists or another session updated this record. Reload it first.")
    return rev+1
