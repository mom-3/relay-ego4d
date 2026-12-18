"""Regenerate the paper figures from the public result tables."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import NullLocator

root = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.axisbelow": True, "pdf.fonttype": 42})
def rows(name):
    with (root / "results" / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))

def save(name):
    for ext in ("pdf", "png"):
        plt.savefig(f"{name}.{ext}", dpi=320, bbox_inches="tight", pad_inches=.04)
    plt.close()

fig, ax = plt.subplots(figsize=(7.0, 2.4))
ax.set(xlim=(0, 10), ylim=(0, 4))
ax.axis("off")
def box(x, y, w, h, label, shade="white"):
    ax.add_patch(Rectangle((x,y),w,h,facecolor=shade,edgecolor="black",lw=.85))
    ax.text(x+w/2,y+h/2,label,ha="center",va="center",fontsize=8.5)

def arrow(x,y,u,v):
    ax.annotate("",(u,v),(x,y),arrowprops=dict(arrowstyle="-|>",lw=.9,color="black",
                shrinkA=0,shrinkB=1))

ax.text(0,3.75,"Video encoding",weight="bold")
ax.text(0,1.45,"Token generation",weight="bold")
box(0,2.48,2.15,.91,"Video clip\n8 frames / 6 s")
box(2.72,2.48,2.16,.91,"Writer\nSpatial pooling")
box(5.45,2.48,4.5,.91,"Frame memory\n1,024-d keys and 256-d values","0.94")
arrow(2.15,2.935,2.72,2.935)
arrow(4.88,2.935,5.45,2.935)
box(0,.04,2.15,1.03,"Question and\ngenerated prefix")
box(2.72,.04,2.16,1.03,"Decoder through\nlayer 26 attention")
box(5.45,.04,2.35,1.03,"Memory read\n4 heads × top 16","0.94")
box(8.36,.04,1.59,1.03,"Remaining\nlayers")
arrow(2.15,.555,2.72,.555)
arrow(4.88,.555,5.45,.555)
arrow(7.8,.555,8.36,.555)
arrow(6.625,2.48,6.625,1.07)
ax.text(6.77,1.79,"Selected keys and values",fontsize=8,va="center")
save("reader")

pts = {r["method"]:(float(r["single_prefill_median_ms"]),float(r["accuracy_pct"]))
       for r in rows("HourVideo-unseen")}
fig, ax = plt.subplots(figsize=(7.1, 3.05))
ax.set(xscale="log", xlim=(30, 7300), ylim=(19.3,31.2),
       xlabel="Median time to first token (ms, logarithmic scale)",ylabel="Accuracy (%)")
ax.set_xticks([50,100,200,500,1000,2000,5000], ["50","100","200","500","1,000","2,000","5,000"])
ax.xaxis.set_minor_locator(NullLocator())
ax.grid(axis="y", color="0.89",lw=.55)
ax.axhline(20, color="0.35", lw=.8, ls="--")
ax.text(6500,20.22,"Chance",ha="right",fontsize=8)
baseline = ["rag2","rag4","rag8","rag16","recent768"]
ax.plot(*zip(*(pts[k] for k in baseline)),color="0.22",lw=1.25,marker="o",ms=5,mfc="white")
ax.plot(*pts["rl"],marker="*",ms=15,color="black")
for k,label,x,y in [("rl","Relay",0,11),("rag2","RAG@2",-21,8),("rag4","RAG@4",0,9),
                    ("rag8","RAG@8",0,-9),("rag16","RAG@16",0,9),
                    ("recent768","sliding window atten",-22,-12)]:
    ax.annotate(f"{label}\n{pts[k][1]:.2f}%",pts[k],xytext=(x,y),textcoords="offset points",
                ha="center",va="bottom" if y>0 else "top",fontsize=8.5,
                bbox=dict(fc="white",ec="none",pad=.3))
save("hourvideo-511")

for name,source,measures,xlabel in [
    ("transfer","ego-transfer-8",[("prompt_R1","Evidence ranked first (%)"),("gold_mass","Evidence mass (%)")],"Supervised updates"),
    ("pretrain","Relay-pretrain",[("val/R1","Source clip ranked first (%)"),("val/rec","Reconstruction loss")],"Pretraining updates (thousands)")]:
    fig,axs=plt.subplots(2,1,figsize=(3.5,3.0),sharex=True,layout="constrained")
    data=rows(source)
    for ax,(key,label) in zip(axs,measures):
        ax.set_title(label,fontsize=8.5,loc="left",pad=3)
        ax.grid(axis="y",color=".88",lw=.6)
        ax.tick_params(labelsize=7.5)
        if name=="transfer":
            for init,style in [("Pretrained","k-o"),("Scratch","k--s")]:
                r=[v for v in data if v["init"]==init]
                ax.plot([int(v["step"]) for v in r],[100*float(v[key]) for v in r],
                        style,ms=3,mfc="white" if init=="Scratch" else "black",lw=1,label=init)
        else:
            r=[v for v in data if v[key]]
            ax.plot([int(v["step"])/1000 for v in r],
                    [float(v[key])*(100 if key=="val/R1" else 1) for v in r],"k-",lw=1)
    if name=="transfer":
        axs[0].legend(frameon=False,ncol=2,fontsize=7,loc="lower right")
    axs[1].set_xlabel(xlabel,fontsize=8)
    save(name)
