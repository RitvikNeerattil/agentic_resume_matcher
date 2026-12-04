"""Build report figures from results_summary/ (pass its path as argv[1])."""
import csv, json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path(sys.argv[1])
OUT = Path(__file__).parent / "figures"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
                     "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})
BLUE, ORANGE, GREY = "#2A64A8", "#B85C1E", "#9AA5B1"

# Figure 2: per-resume paired nDCG@5, 14B held-out
rows = list(csv.DictReader(open(R / "rjdfit_14b/paired_resumes.csv")))
s = [float(r["single_ndcg5"]) for r in rows]; o = [float(r["orchestrated_ndcg5"]) for r in rows]
fig, ax = plt.subplots(figsize=(3.25, 2.55))
ax.plot([0, 1], [0, 1], color=GREY, lw=0.8, ls="--", zorder=1)
ax.scatter(s, o, s=16, color=BLUE, edgecolor="white", lw=0.5, zorder=2)
for r, x, y in zip(rows, s, o):
    if r["resume_id"] == "P06":
        ax.scatter([x], [y], s=34, facecolor="none", edgecolor=ORANGE, lw=1.2, zorder=3)
        ax.annotate("P06", (x, y), xytext=(x - 0.27, y + 0.1), fontsize=7, color=ORANGE,
                    arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.6))
ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
ax.set_xlabel("Single-agent nDCG@5"); ax.set_ylabel("Orchestrated nDCG@5")
ax.text(0.97, 0.05, "single better", ha="right", fontsize=7, color="#555")
ax.text(0.03, 0.93, "orchestrated better", ha="left", fontsize=7, color="#555")
fig.tight_layout(pad=0.3); fig.savefig(OUT / "paired_14b.pdf"); plt.close(fig)

# Figure 3: review-weight calibration on dev (trained scorer + 4B reviews)
cal = json.load(open(R / "trained_scorer_2026-11-12/dev_full_review_weight_calibration.json"))
fig, ax = plt.subplots(figsize=(3.25, 2.1))
for arch, color, label, marker in (("orchestrated", ORANGE, "Orchestrated", "o"), ("single", BLUE, "Single agent", "s")):
    g = cal["grid"][arch]
    ax.plot([p["review_weight"] for p in g], [p["dev_ndcg5"] for p in g], color=color, marker=marker, ms=3.5, lw=1.2, label=label)
ax.axhline(0.80, color=GREY, lw=0.8, ls=":")
ax.text(0.6, 0.802, "0.80 target", ha="right", va="bottom", fontsize=7, color="#555")
ax.set_xlabel("Review weight $w$ (0 = shared scorer only)"); ax.set_ylabel("Dev nDCG@5 (10 resumes)")
ax.set_xticks([0, 0.1, 0.25, 0.4, 0.6]); ax.set_ylim(0.72, 0.83)
ax.legend(frameon=False, loc="lower left")
fig.tight_layout(pad=0.3); fig.savefig(OUT / "review_weight.pdf"); plt.close(fig)
print("ok")

# Figure 2 (replaces single panel): per-resume paired nDCG@5, 4B and 14B
fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.45), sharey=True)
for ax, size in zip(axes, ("4b", "14b")):
    rows = list(csv.DictReader(open(R / f"rjdfit_{size}/paired_resumes.csv")))
    s = [float(r["single_ndcg5"]) for r in rows]; o = [float(r["orchestrated_ndcg5"]) for r in rows]
    ax.plot([0, 1], [0, 1], color=GREY, lw=0.8, ls="--", zorder=1)
    ax.scatter(s, o, s=16, color=BLUE, edgecolor="white", lw=0.5, zorder=2)
    marks = {"4b": {"P03": (0.02, 0.17), "P17": (-0.3, 0.1)}, "14b": {"P06": (-0.27, 0.12)}}[size]
    for r, x, y in zip(rows, s, o):
        if r["resume_id"] in marks:
            dx, dy = marks[r["resume_id"]]
            ax.scatter([x], [y], s=34, facecolor="none", edgecolor=ORANGE, lw=1.2, zorder=3)
            ax.annotate(r["resume_id"], (x, y), xytext=(x + dx, y + dy), fontsize=7, color=ORANGE,
                        arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.6))
    ax.set_xlim(-0.03, 1.03); ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("Single-agent nDCG@5")
    ax.set_title(f"Qwen3 {size.upper()}, 28 held-out resumes", fontsize=8)
    ax.text(0.98, 0.33, "single better", ha="right", fontsize=7, color="#555")
    ax.text(0.02, 0.94, "orchestrated better", ha="left", fontsize=7, color="#555")
axes[0].set_ylabel("Orchestrated nDCG@5")
fig.tight_layout(pad=0.3); fig.savefig(OUT / "paired_both.pdf"); plt.close(fig)

# Figure 4: every orchestrated-vs-single comparison against the decision rule
def comp(path, a="orchestrated", b="single"):
    d = {r["architecture"]: r for r in csv.DictReader(open(R / path))}
    return (float(d[a]["median_seconds"]) / float(d[b]["median_seconds"]),
            float(d[a]["ndcg5"]) - float(d[b]["ndcg5"]))
pts = [("Listwise 4B", *comp("rjdfit_4b/comparison.csv")),
       ("Listwise 14B", *comp("rjdfit_14b/comparison.csv")),
       ("Pair review", *comp("pair_review_dev_2026-11-10/comparison.csv")),
       ("Trained + reviews", *comp("trained_scorer_2026-11-12/dev_full_comparison.csv"))]
v = {r["experiment"].split("__")[1]: r for r in csv.DictReader(open(R / "accuracy_dev_2026-11-10/model_comparison.csv"))}
pts.append(("3 voters vs 1", float(v["full"]["median_seconds"]) / float(v["single_ranker"]["median_seconds"]),
            float(v["full"]["ndcg5"]) - float(v["single_ranker"]["ndcg5"])))
fig, ax = plt.subplots(figsize=(3.25, 2.4))
ax.add_patch(plt.Rectangle((0.9, 0.05), 1.1, 0.07, color="#DDEBD5", zorder=0))
ax.text(0.95, 0.105, "decision rule\nsatisfied", fontsize=6.5, color="#3B6B2E", va="top")
ax.axhline(0, color=GREY, lw=0.8); ax.axvline(1, color=GREY, lw=0.8, ls=":")
offsets = [(5, -9), (5, 2), (-5, 4), (-5, -9), (5, 3)]
for (label, x, y), (dx, dy), c in zip(pts, offsets, [BLUE, BLUE, ORANGE, ORANGE, GREY]):
    ax.scatter([x], [y], s=22, color=c, zorder=3)
    ax.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=6.2,
                ha="right" if dx < 0 else "left")
ax.set_xlim(0.9, 5.3); ax.set_ylim(-0.08, 0.12)
ax.set_xlabel("Median time, orchestrated / single"); ax.set_ylabel("nDCG@5, orchestrated $-$ single")
fig.tight_layout(pad=0.3); fig.savefig(OUT / "decision_rule.pdf"); plt.close(fig)
for p in pts: print(p)
