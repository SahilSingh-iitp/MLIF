import hashlib,json,platform
from datetime import datetime,timezone
from pathlib import Path
from importlib.metadata import version
from src.targets import PROXY,AD
from src.utils.config import FEATURES

ARCH="MLIF-272-BiLSTM-v1"
BUILTINS={"demo":"original Phase 2 simulation","audited":"Phase 2 simulation, corrected training","bounded":"bounded Phase 3 simulation"}
FILES=["report.json","model.pt","stats.npz","tree.json"]
CONFIG=dict(version="4.0",split_seed=7,neural_seed=7,tree_seed=3,simulation_seed=19,
            evaluation_seed=707,app_seed=77,optimizer="AdamW",learning_rate=.003,
            modality_dropout=.18,dropout=.35,mc_passes=50,calibration=.95,
            tree={"depth":2,"estimators":20},baseline_seeds=[80,81,82,83])

def now(): return datetime.now(timezone.utc).isoformat()

def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for buf in iter(lambda:f.read(1048576),b""): h.update(buf)
    return h.hexdigest()

def encode(obj):
    return json.dumps(obj,sort_keys=True,allow_nan=False,indent=2)

def fingerprint(obj):
    return hashlib.sha256(encode(obj).encode()).hexdigest()

def dataset_hash(df):
    return hashlib.sha256(df.sort_values(["id","month"]).to_csv(index=False,lineterminator="\n").encode()).hexdigest()

def environment():
    return dict(python=platform.python_version(),**{k:version(k) for k in ["torch","numpy","pandas","xgboost","scikit-learn"]})

def write_manifest(folder,source,training_date,config,provenance,endpoint=PROXY,date_basis="UTC training completion"):
    report=json.loads((folder/"report.json").read_text())
    files=FILES+(["demo.csv"] if report["synthetic"] else [])
    if (folder/"training.jsonl").exists(): files=files+["training.jsonl"]
    meta=dict(schema=1,checkpoint=folder.name,architecture=ARCH,feature_order=FEATURES,
        dataset_type=source,designation="synthetic" if report["synthetic"] else "real",
        training_participants=report["train"],training_date=training_date,date_basis=date_basis,
        config=config,endpoint=endpoint,provenance=provenance,evaluation=report["test"],
        artifacts={f:digest(folder/f) for f in files})
    meta["manifest_sha256"]=fingerprint(meta)
    (folder/"manifest.json").write_text(encode(meta),encoding="utf8")

def inspect_checkpoint(folder):
    folder=Path(folder)
    meta=json.loads((folder/"manifest.json").read_text(encoding="utf8"))
    checksum=meta.pop("manifest_sha256")
    if fingerprint(meta)!=checksum or meta["schema"]!=1: raise ValueError("Manifest integrity failure")
    if meta["architecture"]!=ARCH or meta["feature_order"]!=FEATURES or meta["endpoint"] not in [PROXY,AD]:
        raise ValueError("Incompatible architecture, schema or endpoint")
    artifacts=meta["artifacts"]
    if not set(FILES)<=set(artifacts) or set(artifacts)-set(FILES+["training.jsonl","demo.csv"]):
        raise ValueError("Invalid artifact list")
    for name,expected in artifacts.items():
        if digest(folder/name)!=expected: raise ValueError("Artifact mismatch "+name)
    report=json.loads((folder/"report.json").read_text())
    if (meta["designation"]!=("synthetic" if report["synthetic"] else "real") or
        meta["training_participants"]!=report["train"] or meta["evaluation"]!=report["test"] or
        meta["config"]["epochs"]!=report["epochs"] or meta["checkpoint"]!=folder.name or
        report["synthetic"]!=("demo.csv" in artifacts)):
        raise ValueError("Inconsistent metadata")
    meta["manifest_sha256"]=checksum
    return meta,report

def choices(root,custom=None):
    folders={key:Path(root)/"models"/key for key in BUILTINS}
    if custom:
        path=Path(custom).resolve()
        for key,p in folders.items():
            if p.resolve()==path: return folders,key
        folders["configured / "+path.name]=path
        return folders,"configured / "+path.name
    return folders,"demo"

def legacy_stamp(folder):
    h=hashlib.sha256()
    for name in FILES: h.update((folder/name).read_bytes())
    return h.hexdigest()
