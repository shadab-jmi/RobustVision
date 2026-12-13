"""Regenerate Phase 6 figures and tables from the validated Phase 5 artifacts."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from torchvision.datasets import CIFAR10

from data import CORRUPTIONS
from run_matrix import EXPERIMENTS, SEEDS

OUT = Path("results/phase6")
SHIFT = "gaussian_noise_3"


def save(fig, name, title):
    fig.suptitle(title)
    fig.savefig(OUT / (name + ".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def analyze():
    OUT.mkdir(exist_ok=True)
    tables, logs = [], []
    grid = {("clean", 0)} | {(c, i) for c in CORRUPTIONS for i in range(1, 6)}
    for exp in EXPERIMENTS:
        for seed in SEEDS:
            rid = f"{exp}-seed{seed}"
            frame = pd.read_csv(f"results/phase5/{rid}/evaluation.csv")
            for scaled in (False, True):
                rows = frame[frame.calibrated == scaled]
                if (len(rows) != 76 or set(zip(rows.corruption, rows.severity)) != grid
                        or not rows.run_id.eq(rid).all() or not rows.sample_count.eq(10000).all()):
                    raise ValueError(f"Incomplete condition grid for {rid}")
            tables.append(frame.assign(config=exp))
            log = pd.read_csv(f"checkpoints/colab-import/{rid}/epochs.csv")
            if list(log.epoch) != list(range(1, 21)):
                raise ValueError(f"Incomplete epoch history for {rid}")
            logs.append(log.assign(config=exp))
    df = pd.concat(tables)
    raw = df[~df.calibrated].copy()
    raw["accuracy"] *= 100
    means = raw.groupby(["config", "seed", raw.severity.gt(0)]).accuracy.mean().unstack()
    means.columns = ["clean_pct", "corruption_pct"]
    means["drop_pp"] = means.clean_pct - means.corruption_pct
    summary = means.groupby("config").agg(["mean", "std"])
    summary.to_csv(OUT / "accuracy.csv")
    diffs = {f"{a} minus {b}": means.loc[a] - means.loc[b] for a,b in
             [("C-A","C-S"),("R-A","R-S"),("R-A","C-A"),("R-S","C-S")]}
    pd.concat(diffs).groupby(level=0).agg(["mean","std"]).to_csv(OUT / "paired_differences_pp.csv")
    fig, ax = plt.subplots(layout="constrained")
    summary.xs("mean",axis=1,level=1).iloc[:,:2].plot.bar(
        yerr=summary.xs("std",axis=1,level=1).iloc[:,:2].T.values, ax=ax, rot=0)
    ax.set(ylabel="Accuracy (%)", xlabel="", ylim=(0,100))
    ax.legend(["Clean","Mean corruption"])
    save(fig,"accuracy","Clean and 75 shifted conditions · 3 seeds, sample SD")
    fig, axes = plt.subplots(2,2,figsize=(10,7),layout="constrained")
    epochs = pd.concat(logs)
    for ax, field in zip(axes.flat,["train_loss","validation_nll","train_accuracy","validation_accuracy"]):
        for exp, group in epochs.groupby("config"):
            curve = group.groupby("epoch")[field].mean()
            ax.plot(curve * (100 if "accuracy" in field else 1), label=exp)
        ax.set(xlabel="Epoch",ylabel=field.replace("_"," ") + (" (%)" if "accuracy" in field else " (nats)"))
    axes[0,0].legend()
    save(fig,"training","Mean over 3 seeds · 45,000 training and 5,000 validation images")
    fig, ax = plt.subplots(layout="constrained")
    for exp, group in raw.groupby("config"):
        curve = group.groupby(["seed","severity"]).accuracy.mean().groupby("severity").agg(["mean","std"])
        ax.errorbar(curve.index,curve["mean"],yerr=curve["std"],label=exp)
    ax.legend()
    ax.set(xlabel="Severity (0 = clean)",ylabel="Accuracy (%)")
    save(fig,"severity","Mean ± seed SD · 15 corruptions per severity, 10,000 images each")
    fig, axes = plt.subplots(2,2,figsize=(11,10),layout="constrained")
    for ax,(exp,group) in zip(axes.flat,raw[raw.severity>0].groupby("config")):
        mat = group.pivot_table(index="corruption",columns="severity",values="accuracy")
        im=ax.imshow(mat,aspect="auto",vmin=0,vmax=100)
        ax.set(title=exp,yticks=range(15),yticklabels=mat.index,xticks=range(5),xticklabels=range(1,6),xlabel="Severity")
    fig.colorbar(im,ax=axes,label="Accuracy (%)")
    save(fig,"heatmap","Mean over 3 seeds · 10,000 images per condition")
    cal = df.assign(dataset_group=np.where(df.severity.eq(0),"clean","shift")).groupby(
        ["config","seed","dataset_group","calibrated"])[["ece","nll"]].mean()
    cal.groupby(["config","dataset_group","calibrated"]).agg(["mean","std"]).to_csv(OUT/"calibration.csv")
    fig, axes=plt.subplots(2,2,figsize=(9,7),layout="constrained")
    for row, metric in zip(axes,["ece","nll"]):
        for ax,group in zip(row,["clean","shift"]):
            cal.xs(group,level="dataset_group")[metric].groupby(["config","calibrated"]).mean().unstack().plot.bar(ax=ax,rot=0)
            ax.legend(["Original","Scaled"])
            ax.set(title=group,ylabel="ECE (fraction)" if metric=="ece" else "NLL (nats)",xlabel="")
    save(fig,"calibration","Mean over 3 seeds · clean and full corruption grid")
    diagnostics()


def diagnostics():
    folder=Path("results/phase5/R-S-seed42")
    temp=json.loads((folder/"calibration.json").read_text())["temperature"]
    dataset=CIFAR10("data",train=False)
    names=np.array(dataset.classes)
    fig,axes=plt.subplots(2,3,figsize=(14,8),layout="constrained")
    cases,case_axes=plt.subplots(2,4,figsize=(10,5),layout="constrained")
    for row,condition in enumerate(["clean",SHIFT]):
        with np.load(folder/(condition+".npz")) as f:
            logits,labels=f["logits"].astype(float),f["labels"]
        pred=logits.argmax(1)
        correct=pred==labels
        ax,conf,matrix=axes[row]
        ax.plot([0,1],[0,1],color="gray",ls="--")
        for t,label in [(1,"Original"),(temp,"Scaled")]:
            p=np.exp((logits-logits.max(1,keepdims=True))/t)
            score=(p/p.sum(1,keepdims=True)).max(1)
            bins=np.minimum((score*15).astype(int),14)
            points=[(score[bins==i].mean(),correct[bins==i].mean()) for i in np.unique(bins)]
            ax.plot(*zip(*points),".-",label=label)
            if label=="Original":
                if row==0:
                    clean_pred,clean_score=pred,score
                else:
                    images=np.load("data/CIFAR-10-C/gaussian_noise.npy",mmap_mode="r")[20000:30000]
                    ids=np.flatnonzero((clean_pred==labels)&~correct)
                    for col,i in enumerate(ids[np.argsort(-score[ids])[:4]]):
                        for k,(image,guess,prob) in enumerate([(dataset.data[i],clean_pred[i],clean_score[i]),(images[i],pred[i],score[i])]):
                            panel=case_axes[k,col]
                            panel.imshow(image)
                            panel.axis("off")
                            panel.set_title(f"#{i} true {names[labels[i]]}\n{names[guess]} ({prob:.1%})",fontsize=10)
                conf.bar(["Correct","Incorrect"],[score[correct].mean(),score[~correct].mean()])
        ax.set(xlabel="Mean confidence",ylabel="Bin accuracy",title=condition,xlim=(0,1),ylim=(0,1))
        ax.legend()
        conf.set(title=condition,ylabel="Mean original confidence",ylim=(0,1))
        counts=np.bincount(10*labels.astype(int)+pred,minlength=100).reshape(10,10)
        im=matrix.imshow(counts,vmin=0,vmax=1000)
        matrix.set(xlabel="Predicted",ylabel="True",xticks=range(10),yticks=range(10),xticklabels=names,yticklabels=names)
        matrix.tick_params(axis="x",labelrotation=90)
        fig.colorbar(im,ax=matrix,label="Count")
    save(fig,"diagnostics","ResNet standard · seed 42 · 10,000 images per condition")
    save(cases,"failures","ResNet standard · seed 42 · clean (top) and Gaussian noise 3 (bottom)")


if __name__ == "__main__":
    analyze()
