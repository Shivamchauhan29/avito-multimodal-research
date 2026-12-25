"""New regeneration code using archived aggregate tables, not the original plot source."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
out = root / "figures" / "regenerated"
out.mkdir(exist_ok=True)
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 9})

def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))

def interval_plot(rows, labels, low, high, filename, xlabel):
    fig, ax = plt.subplots(figsize=(6, 3))
    for y, r in enumerate(rows):
        gain = float(r["gain"])
        ax.errorbar(gain, y, xerr=[[gain - float(r[low])], [float(r[high]) - gain]],
                    fmt="o", color="#00695f" if gain >= 0 else "#a34a33", capsize=3)
    ax.axvline(0, color="gray", lw=0.8)
    ax.set(yticks=range(len(rows)), yticklabels=labels, xlabel=xlabel)
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(out / filename)
    plt.close(fig)

hold = read(root / "recovered/phase_3_16/Avito_Final_316/results.csv")
primary = [r for r in hold if r["base"] == "no_clip"]
interval_plot(primary, [r["group"] for r in primary], "low", "high",
              "avito_rmse_asymmetry.pdf", "RMSE gain (baseline − CLIP)")

temporal = read(root / "recovered/phase_3_17/temporal_aggregate.csv")
fig, ax = plt.subplots(figsize=(6, 3))
for group in ("all", "zero", "positive"):
    rs = [r for r in temporal if r["group"] == group]
    ax.plot([r["start"][5:] for r in rs], [float(r["gain"]) for r in rs],
            marker="o", label=group)
ax.axhline(0, color="gray", lw=0.8)
ax.set(xlabel="Evaluation window start (2017)", ylabel="RMSE gain")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(out / "avito_temporal_robustness.pdf")
plt.close(fig)

external = []
labels = []
for sample, label in [("PetFinder", "PetFinder"), ("PetFinder_no_shared_text", "PetFinder (no shared text)"),
                      ("Joongna_pilot", "Joongna pilot")]:
    for r in read(root / "results/external" / (sample + "_results.csv")):
        if r["group"] == "all":
            external.append(r)
            labels.append(label)
interval_plot(external, labels, "low95", "high95", "cross_domain_brier_gain.pdf",
              "Brier gain (baseline − CLIP)")
