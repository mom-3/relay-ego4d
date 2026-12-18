"""Render the README comparison from the six matched HourVideo rows."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator

out = Path(__file__).resolve().parents[1] / "results"
with (out / "HourVideo-unseen.csv").open() as f:
    pts = {r["method"]: (float(r["single_prefill_median_ms"]), float(r["accuracy_pct"]))
           for r in csv.DictReader(f) if r["comparison"] == "all6" and r["subset"] == "unseen"}

plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "svg.hashsalt": "relay"})
ink, blue, green, amber = "#26384d", "#315fa5", "#007b61", "#a64915"
fig, ax = plt.subplots(figsize=(12, 6))
fig.subplots_adjust(left=.084, right=.978, bottom=.185, top=.90)
ax.set(xscale="log", xlim=(30, 6800), ylim=(19.5, 31.5))
ax.set_xticks([50,100,200,500,1000,2000,5000], ["50","100","200","500","1,000","2,000","5,000"])
ax.xaxis.set_minor_locator(NullLocator())
ax.set_yticks(range(20,31,2), [f"{y}%" for y in range(20,31,2)])
ax.tick_params(length=0, pad=10, labelsize=13, colors=ink)
ax.spines[:].set_visible(False)
ax.set_axisbelow(True)
ax.grid(axis="y", color="#dce3ea")
ax.set_xlabel("Median time to first token (ms, log scale)", color=ink, fontsize=15, labelpad=14)
ax.set_title("HourVideo Dev accuracy", loc="left", fontsize=18, weight="bold", color=ink, pad=14)
ax.text(1,1.045,"511 questions  /  24 unseen videos",transform=ax.transAxes,ha="right",color="#506177",fontsize=13)
ax.axhline(20, color="#77869a", lw=1.4, ls=(0,(4,4)))
ax.text(6200,20.23,"Random guess",ha="right",color="#55687b",fontsize=12)
rag = ["rag2","rag4","rag8","rag16"]
ax.plot(*zip(*(pts[k] for k in rag)), color=blue, lw=2.6, marker="o", ms=11, mec="white", mew=1.8)
ax.plot(*pts["rl"], marker="*", ms=30, color=green, mec="white", mew=1)
ax.plot(*pts["recent768"], marker="D", ms=12, color=amber, mec="white", mew=1.5)
for k, label, color, offset in [
    ("rl","Relay (ours)",green,20), ("rag2","RAG@2",blue,14),
    ("rag4","RAG@4",blue,14), ("rag8","RAG@8",blue,-15),
    ("rag16","RAG@16",blue,14), ("recent768","Recent 768",amber,-15)]:
    ax.annotate(f"{label}\n{pts[k][1]:.2f}%", pts[k], xytext=(-32 if k=="rag2" else 0,offset),
                textcoords="offset points", ha="center", va="bottom" if offset>0 else "top",
                fontsize=14, weight="bold", color=color, linespacing=1.3, bbox=dict(fc="white",ec="none",pad=1))
for ext in ("svg","pdf","png"):
    fig.savefig(out / f"hourvideo-511.{ext}", dpi=320, metadata={"Date":None} if ext=="svg" else {})
