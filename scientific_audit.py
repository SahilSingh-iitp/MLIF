"""Rebuild the diagnostic figures and probe the Phase 3 checkpoint. Synthetic data only."""
import json,sys
from pathlib import Path
import numpy as np
import torch,pandas as pd,sklearn,xgboost
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from run import simulate,validate,split_ids,index_visits,prefixes,prepare,Model,predict,metrics
from src.utils.config import LABELS
from src.uncertainty.monte_carlo import batch

def charts(scores,out):
    for kind in ["confusion","reliability"]:
        fig,axes=plt.subplots(1,3,figsize=(13,4.5),layout="constrained")
        for ax,(name,s) in zip(axes,scores.items()):
            ax.set_title(name,pad=14)
            if kind=="confusion":
                a=np.array(s["confusion"])
                ax.imshow(a,cmap="Blues",vmin=0,vmax=23)
                for (i,j),v in np.ndenumerate(a):
                    ax.text(j,i,str(v),ha="center",va="center",color="white" if v>=13 else "#15304a",fontsize=15)
                ax.set(xticks=range(3),xticklabels=LABELS,yticks=range(3),yticklabels=LABELS,xlabel="Predicted",ylabel="Observed")
            else:
                n,x,y=np.array(s["reliability"]).T
                ax.plot([0,1],[0,1],"--",color="#8091a0")
                ax.scatter(x,y,s=20+6*n,color="#007c77")
                ax.set(xlim=(0,1.05),ylim=(-.05,1.05),xlabel="Mean top probability",ylabel="Observed accuracy",aspect="equal")
                ax.text(.04,.93,f'ECE {s["ece"]:.3f}',transform=ax.transAxes)
                ax.grid(alpha=.15)
        fig.suptitle(("Confusion matrices" if kind=="confusion" else "Reliability · marker area increases with bin count")+"   /   48 synthetic participants",fontsize=15)
        fig.savefig(out/(kind+".png"),dpi=160)
        plt.close(fig)

def main(legacy=True):
    torch.set_num_threads(2)
    out=Path("audit")
    old=json.loads((out/"phase2.json").read_text())
    if not legacy:
        out=out/"bounded"
        out.mkdir(exist_ok=True)
    folder=Path("models/audited" if legacy else "models/bounded")
    report=json.loads((folder/"report.json").read_text())
    assert report["synthetic"] and report["protocol"]=="phase3-grouped"
    charts({"Phase 2 · fusion":old["test"],"Phase 3 · fusion":report["test"],"Phase 3 · behavior only":report["baselines"]["Behavior"]},out)
    pd.DataFrame(report["ablations"]).T.to_csv(out/"ablations.csv",index_label="retained")
    df=validate(simulate(legacy=legacy))
    pd.testing.assert_frame_equal(df.reset_index(drop=True),pd.read_csv(folder/"demo.csv"))
    train,cal,test=split_ids(df,np.random.default_rng(7))
    rows=index_visits(prefixes(df[df.id.isin(test)]))
    model=Model()
    model.load_state_dict(torch.load(folder/"model.pt",weights_only=True,map_location="cpu"))
    model.eval()
    tree=xgboost.XGBClassifier()
    tree.load_model(folder/"tree.json")
    with np.load(folder/"stats.npz") as s: encoded=prepare(rows,(s["mu"],s["sd"]),tree)
    x,l,y=batch(encoded)
    with torch.no_grad():
        fused=model.fusion(x,torch.arange(x.size(1))[None,:]<l[:,None],[1]*4)
        h=model(x,l)
        changed=x.clone()
        changed[:,0,:12]=0
        delta=(model(changed,l)-h).abs().amax(1)
        altered=x.clone()
        altered[:,1,-1]+=2
        time_delta=(model(altered,l)-h).abs().amax(1)
    trials=[]
    for seed in [707,*range(20)]:
        torch.manual_seed(seed)
        p,b=predict(model,encoded)
        s=metrics(rows,p,report["q"])
        if seed==707:
            assert s==report["test"]
            singleton=(1-p<=report["q"]).sum(1)==1
            wide=(b[1]-b[0]).max(1)>.35
            accepted=singleton & ~wide
            np.savez(out/"synthetic_test.npz",truth=y.numpy(),probability=p,dropout_quantiles=b)
        else: trials.append({k:s[k] for k in ["f1","sensitivity","conversion_auc","coverage","mean_set_size"]})
    stress=pd.DataFrame(trials)
    stress.to_csv(out/"dropout_seeds.csv",index_label="seed")
    data=dict(singletons=int(singleton.sum()),wide=int(wide.sum()),accepted=int(accepted.sum()),
        correct_accepted=int((accepted & (np.load(out/"synthetic_test.npz")["probability"].argmax(1)==y.numpy())).sum()),
        python=sys.version,torch=torch.__version__,sklearn=sklearn.__version__,xgboost=xgboost.__version__,numpy=np.__version__,pandas=pd.__version__,
        rows=len(df),over30=int((df.mmse>30).sum()),invalid_apoe=int((df.e2+df.e4>2).sum()/9),
        efficiency_over100=int((df.efficiency>100).sum()),post_event_train=int((df.id.isin(train)&df.cdr.ge(1)).sum()),
        partition=[len(train),len(cal),len(test)],shapes=[list(t.shape) for t in (x,fused,h)],
        history_responses=int((delta>1e-6).sum()),time_responses=int((time_delta>1e-6).sum()),
        seed_range=stress.agg(["min","max"]).to_dict())
    (out/"diagnostics.json").write_text(json.dumps(data,indent=2))
    print(data)

if __name__=="__main__":
    main()
    main(False)
