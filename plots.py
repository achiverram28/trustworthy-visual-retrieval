"""Render paper figures from bundled measurements. Run with python plots.py."""
import os
from zipfile import ZipFile
from io import BytesIO
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA, OUT = ROOT/"data", ROOT/"figures"
OUT.mkdir(exist_ok=True)
os.environ.setdefault("SOURCE_DATE_EPOCH", "1704067200")
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6,
    "axes.edgecolor": "#798490", "axes.labelcolor": "#202d3d", "text.color": "#142536",
    "xtick.color": "#28384b", "ytick.color": "#28384b", "xtick.major.size": 2.5,
    "ytick.major.size": 0, "axes.titlesize": 8.6, "axes.titleweight": "bold",
    "mathtext.fontset": "dejavusans", "legend.frameon": False, "legend.fontsize": 8})
MODELS = {"pplx06": ("PPLX 0.6B", "#146294", "o"),
          "nemotron4": ("Nemotron 4B", "#bc4a1d", "D")}
DOM = {"computer_science": "Computer science", "energy": "Energy",
       "finance_en": "Finance (EN)", "finance_fr": "Finance (FR)",
       "hr": "Human resources", "industrial": "Industrial",
       "pharmaceuticals": "Pharmaceuticals", "physics": "Physics"}
KEY = ["model", "domain", "query_id"]

def save(fig, name):
    for fmt in ("pdf", "png"):
        fig.savefig(OUT/f"{name}.{fmt}", dpi=320, facecolor="white")
    plt.close(fig)

def legend(fig, x=.5, y=.99):
    handles = [Line2D([], [], marker=s, color=c, lw=0, markersize=5, label=n)
               for n,c,s in MODELS.values()]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(x,y),
               ncol=2, handletextpad=.1, columnspacing=1.8, borderaxespad=0)

def pixel_stats(cases):
    """Paired Top-5 minus Spatial. Preserve domain counts in the pooled interval."""
    rows = []
    for model, group in cases.groupby("model"):
        for key, scale in [("coverage",100), ("adj",1000)]:
            field = "top5_minus_spatial_"+key
            assert np.allclose(group[field],group["top5_"+key]-group["spatial_expansion_"+key])
            rng = np.random.default_rng(1234)
            pooled = np.zeros(2000)
            def record(domain, values, means):
                lo,hi = np.quantile(means, [.025,.975])
                rows.append((model,domain,key,len(values),values.mean(),lo,hi))
            for domain,g in group.groupby("domain"):
                a = g[field].to_numpy()*scale
                draws = rng.choice(a,(2000,len(a))).sum(axis=1)
                pooled += draws
                record(domain,a,draws/len(a))
            record("all",group[field]*scale,pooled/len(group))
    return pd.DataFrame(rows, columns=["model","domain","metric","n","mean","lo","hi"])

def pixels():
    stats = pixel_stats(pd.read_csv(DATA/"cases.csv"))
    stats.to_csv(OUT/"pixel_data.csv",index=False)
    fig, axes = plt.subplots(1,2,figsize=(6.35,2.98))
    fig.subplots_adjust(left=.204,right=.914,top=.795,bottom=.115,wspace=.22)
    legend(fig,.56)
    for j,(ax,key,title) in enumerate(zip(axes,["coverage","adj"],
        ["(a)  Evidence coverage (pp)",r"(b)  Adjusted loss ($\times 10^{-3}$)"])):
        ax.set_title(title,pad=6)
        ax.axvline(0,color="#5c6a75",lw=.85)
        ax.set_axisbelow(True)
        ax.grid(axis="x",color="#e4e9ed",lw=.55)
        ax.spines["left"].set_visible(False)
        ax.axhspan(7.5,8.55,color="#eef2f6",zorder=-2)
        ax.set_yticks(range(9), [*DOM.values(),"Pooled"] if not j else [])
        if not j: ax.get_yticklabels()[-1].set_weight("bold")
        ax.set_ylim(8.55,-.58)
        for i,(m,(_,color,shape)) in enumerate(MODELS.items()):
            t = stats[(stats.model==m)&(stats.metric==key)].set_index("domain")
            for k,d in enumerate([*DOM,"all"]):
                if d not in t.index: continue
                r=t.loc[d]
                ax.errorbar(r["mean"],k+(.155 if i else -.155),
                             xerr=[[r["mean"]-r.lo],[r.hi-r["mean"]]],
                             color=color,marker=shape,ms=4.3 if k==8 else 3.6,
                             capsize=1.65,lw=1.1 if k==8 else .85,markeredgewidth=.8)
        if j:
            ax.text(1.045,1.035,"n",transform=ax.transAxes,fontstyle="italic")
            for k,d in enumerate([*DOM,"all"]):
                nums = [stats[(stats.domain==d)&(stats.model==m)&(stats.metric==key)].n.sum() for m in MODELS]
                ax.text(1.035,k,"%d/%d"%tuple(nums),ha="left",va="center",
                        transform=ax.get_yaxis_transform(),fontsize=7.2)
    save(fig,"pixel")

def index_rows():
    d=pd.read_csv(DATA/"index.csv.gz")
    r=pd.read_csv(DATA/"ranking.csv.gz")
    f=d[d.method=="contrast_25"].merge(r[KEY+["n_positions"]],on=KEY,validate="1:1")
    assert len(f)==4838
    f["gap_norm"]=f.gap/f.n_positions
    f["quartile"]=f.groupby(KEY[:2]).gap_norm.transform(lambda v:pd.qcut(v,4,labels=False)+1)
    f["changed"]=f.top1!=f.native_top1
    assert np.array_equal(f.changed, f.top1_changed)
    return d,f

def stability():
    d,f=index_rows()
    fig,axes=plt.subplots(1,2,figsize=(6.35,2.25))
    fig.subplots_adjust(left=.08,right=.986,top=.74,bottom=.214,wspace=.285)
    legend(fig,.51)
    for ax,title in zip(axes,["(a)  Mean nDCG@10 retained","(b)  Top-ranked page changed"]):
        ax.set_title(title,pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis="y",lw=.55,color="#dbe2e7")
        ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
        ax.spines["left"].set_visible(False)
    for i,(m,(_,color,shape)) in enumerate(MODELS.items()):
        a=d[d.model==m].groupby("method").ndcg.mean()
        retention=[a["contrast_"+str(v)]*100/a["native"] for v in (10,25,50)]
        axes[0].plot([10,25,50],retention,marker=shape,color=color,lw=1.55,ms=4.4,
                     ls="--" if i else "-")
        v=f[f.model==m].groupby("quartile").changed.mean()*100
        b=axes[1].bar(v.index+(i-.5)*.375,v,width=.35,color=color)
        axes[1].bar_label(b,fmt="%.1f",fontsize=7.25,padding=1.3)
    axes[0].set(xlim=(7,53),ylim=(91.5,100.5),xticks=[10,25,50],
                yticks=[92,94,96,98,100],xlabel="Visual vectors retained (%)")
    axes[1].set(ylim=(0,53),yticks=[0,10,20,30,40,50],xlabel="Original score gap quartile")
    axes[1].set_xticks([1,2,3,4],["Q1 (low)","Q2","Q3","Q4 (high)"])
    f.groupby(["model","quartile"]).changed.agg(["sum","size","mean"]).to_csv(OUT/"margins_data.csv")
    save(fig,"stability")

def routes():
    """Render the original target panel only. The lower distractor is fixed."""
    with ZipFile(DATA/"pages.zip") as archive:
        pages=json.loads(archive.read("manifest.json"))
    fig,axes=plt.subplots(1,3,figsize=(6.35,1.16))
    fig.subplots_adjust(left=.001,right=.999,top=.79,bottom=.01,wspace=.035)
    for ax,(view,idx,title) in zip(axes,[
        ("graphic",0,"(a)  Holly to Oak"),("graphic",2,"(b)  Oak to Holly"),
        ("explicit",0,"(c)  Explicit route")]):
        row=next(p for p in pages if p["seed"]==0 and p["task"]=="route" and p["view"]==view)
        doc=row["docs"][idx]
        with ZipFile(DATA/"pages.zip") as archive:
            raw=archive.read(doc["file"])
        assert hashlib.sha256(raw).hexdigest()==doc["sha"]
        assert doc["signs"]==[1 if idx==0 else -1,1]
        ax.imshow(np.asarray(Image.open(BytesIO(raw)))[88:405,22:747],interpolation="none")
        ax.set_axis_off()
        ax.set_title(title,pad=3)
    save(fig,"routes")

if __name__=="__main__":
    pixels()
    routes()
    stability()
    print("Wrote three PDF figures, PNG previews and source statistics to figures/")

