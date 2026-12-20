"""Validate the saved experiments and reproduce the report tables and figures."""
import hashlib
import json
import sys
from pathlib import Path
import zipfile
if not __debug__:
    raise RuntimeError("Run without -O so all checks stay enabled.")
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ModuleNotFoundError:
    plt = None
    print("Install matplotlib to regenerate plots. All numeric checks and CSV exports will run.")
import pandas as pd
import numpy as np

root = Path(__file__).resolve().parent
dest = root / "analysis"
dest.mkdir(exist_ok=True)
classes = "airplane automobile bird cat deer dog frog horse ship truck".split()
frames, shifts, perclass = [], [], []
spec = {"A":{"MLP":[32,8,4,1],"CNN":[32,8,4,1]},
        "B":{"ViT-P4":[32,8,4,1],"ViT-P2":[32,4],"ViT-P8":[32,4]}}
roles = ["A","B"] if "--include-vit" in sys.argv else ["A"]
reference = None
for role in roles:
    folder = root/"results"/role
    # A fresh checkout ships one evidence archive per team member.
    archive = root/f"results_{role}.zip"
    if not (folder/"summary.csv").exists() and archive.exists():
        with zipfile.ZipFile(archive) as bundle:
            for entry in bundle.namelist():
                if not (folder/entry).resolve().is_relative_to(folder.resolve()):
                    raise ValueError("Invalid results path")
                if (folder/entry).is_file():
                    raise FileExistsError(f"Back up incomplete {folder} before extracting")
            bundle.extractall(folder)
    meta = json.loads((folder/"protocol.json").read_text())
    cfg = meta["config"]
    assert meta["role"] == role and meta["protocol_id"] == "66b7bbc265ad"
    assert hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()[:12] == meta["protocol_id"]
    ids = np.load(folder/"indices.npz")
    assert np.array_equal(np.sort(np.r_[ids["train"],ids["val"]]),np.arange(50000))
    assert np.array_equal(ids["test"],np.arange(10000))
    digest = hashlib.sha256()
    for key in ["train","val","test","k32","k8","k4","k1"]:
        if key.startswith("k"):
            assert np.array_equal(np.sort(ids[key]),np.arange(1024))
        digest.update(ids[key].astype("<i8").tobytes())
    assert digest.hexdigest() == cfg["split_permutation_sha256"]
    tab = pd.read_csv(folder/"summary.csv")
    expected = {(m,k,s) for m,ks in spec[role].items() for k in ks for s in cfg["seeds"]}
    assert len(tab)==len(expected) and set(zip(tab.model,tab.k,tab.seed))==expected
    base = {}
    for r in tab.sort_values("k",ascending=False).itertuples():
        sub = folder/r.run
        p = pd.read_csv(sub/"predictions.csv")
        hist = pd.read_csv(sub/"history.csv")
        metrics = json.loads((sub/"metrics.json").read_text())
        assert (sub/"examples.png").is_file() and metrics["run"]==r.run
        assert len(hist)==15 and r.best_epoch==hist.val_acc.idxmax()+1
        assert abs(hist.val_acc.max()-r.val_pct)<1e-4
        assert np.array_equal(p.test_index,ids["test"])
        if reference is None:
            reference = p.true
        assert p.true.equals(reference) and p.pred.between(0,9).all()
        ok = p.true.eq(p.pred)
        score = ok.mean()*100
        assert abs(score-r.test_pct)<1e-4 and abs(score-metrics["test_pct"])<1e-4
        key = (r.model,r.seed)
        if r.k==32:
            base[key] = ok
        old = base[key]
        assert abs((old.mean()-ok.mean())*100-r.drop_pp)<1e-4
        shifts.append([r.model,r.k,r.seed,(old & ~ok).sum(),(~old & ok).sum(),(old & ok).sum(),(~old & ~ok).sum()])
        for j,label in enumerate(classes):
            mask = p.true.eq(j)
            perclass.append([r.model,r.k,r.seed,label,100*ok[mask].mean(),100*(old[mask].mean()-ok[mask].mean())])
    frames.append(tab)
df = pd.concat(frames,ignore_index=True)
out = df.groupby(["model","k"]).agg(mean=("test_pct","mean"),sd=("test_pct","std"),drop=("drop_pp","mean"),drop_sd=("drop_pp","std"))
out.to_csv(dest/"accuracy.csv")
pd.DataFrame(shifts,columns=["model","k","seed","lost","gained","both_correct","both_wrong"]).to_csv(dest/"transitions.csv",index=False)
byclass = pd.DataFrame(perclass,columns=["model","k","seed","class","accuracy","drop"])
byclass.to_csv(dest/"class_scores.csv",index=False)
print(out.round(3), "\nTrain and validation seconds:",df.train_val_sec.sum())
if plt is not None:
    plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False})
    fig, ax = plt.subplots(figsize=(8.5,3.2),layout="constrained")
    for model,color,marker in zip(["CNN","MLP","ViT-P4"][:len(roles)+1],["#076e75","#be5126","#584899"],["o","s","^"]):
        t=out.loc[model].loc[[32,8,4,1]]
        ax.errorbar(range(4),t["mean"],yerr=t.sd,color=color,marker=marker,label=model,capsize=5,lw=2)
    ax.set_xticks(range(4),["Original","8 × 8 blocks","4 × 4 blocks","Pixels"])
    ax.set_ylabel("Test accuracy (%)")
    ax.grid(axis="y",alpha=.2)
    ax.legend(frameon=False)
    fig.savefig(dest/"accuracy.png",dpi=220)
    q=byclass.query('model=="CNN" and k==1').groupby("class")["drop"].mean().sort_values()
    print(q)
    fig, ax=plt.subplots(figsize=(8.5,3.45),layout="constrained")
    ax.barh(q.index,q,color="#076e75")
    for i,v in enumerate(q):
        ax.text(v+.4,i,f"{v:.1f}",va="center",fontsize=10)
    ax.set_xlim(0,q.max()+6)
    ax.set_xlabel("CNN accuracy loss under pixel shuffling (percentage points)")
    fig.savefig(dest/"classes.png",dpi=220)
    
# Identify repeatable changes for the qualitative analysis.
a = root/"results"/"A"
pred = {k: np.stack([pd.read_csv(a/f"CNN_k{k}_s{s}"/"predictions.csv").pred.to_numpy()
                     for s in [42,123,456]]) for k in [32,1]}
truth = reference.to_numpy()
mask = ((pred[32]==truth).all(axis=0) & (pred[1]!=truth).all(axis=0)
        & (pred[1]==pred[1][0]).all(axis=0))
cases = pd.DataFrame({"test_index":np.flatnonzero(mask),
                      "true_class":np.array(classes)[truth[mask]],
                      "pixel_prediction":np.array(classes)[pred[1][0,mask]]})
cases.to_csv(dest/"consistent_errors.csv",index=False)

if "B" in roles:
    for k in (32,1):
        pred[k] = np.stack([pd.read_csv(root/"results"/"B"/f"ViT-P4_k{k}_s{s}"/"predictions.csv").pred.to_numpy()
                            for s in cfg["seeds"]])
    mask = (pred[32]==truth).all(0) & (pred[1]!=truth).all(0) & (pred[1]==pred[1][0]).all(0)
    pd.DataFrame({"test_index":np.flatnonzero(mask),"true_class":np.array(classes)[truth[mask]],
                  "pixel_prediction":np.array(classes)[pred[1][0,mask]]}).to_csv(dest/"vit_errors.csv",index=False)
    print("P4 consistent losses with a shared wrong label:",mask.sum())
    print("ViT train and validation seconds:",frames[1].train_val_sec.sum())
