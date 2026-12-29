"""Render the published aggregates with Matplotlib 3.10.8."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
results = json.loads((root / "results.json").read_text())
plt.rcParams.update({
    "svg.fonttype": "none", "svg.hashsalt": "reference",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.edgecolor": "#b5c4ce",
    "axes.labelcolor": "#233950", "text.color": "#162d45",
    "xtick.color": "#364f63", "ytick.color": "#364f63",
    "font.size": 11, "axes.titleweight": "bold",
})
teal, blue, grey = "#00766d", "#3357ac", "#617585"
details = json.loads((root / "diagnostics.json").read_text())

fig, ax = plt.subplots(figsize=(9, 4.6))
ax.plot([0, 85], [0, 85], "--", color=grey, label="Perfect agreement")
for (key, label, colour) in [("logistic", "Logistic regression", blue),
                             ("boosting", "Gradient boosting", teal)]:
    groups = details[key]
    ax.plot([100*g["predicted"] for g in groups], [100*g["observed"] for g in groups],
            "o-", color=colour, label=label, lw=2)
ax.set(xlabel="Mean predicted decline probability (%)", ylabel="Recorded declines (%)",
       xlim=(-2, 85), ylim=(-2, 85))
ax.legend(frameon=False)

fig.suptitle("Recorded decisions across ten score groups", fontsize=16, fontweight="bold")
fig.tight_layout(pad=1.5)
fig.savefig(root / "figure.svg", metadata={"Date": None})
