"""Generate the validation figures from the CSVs produced by experiments.py."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

HERE = Path(__file__).resolve().parent
COLORS = {"Midterm": "#526479", "Final": "#12766d"}


def main():
    out = HERE / "figures"
    out.mkdir(exist_ok=True)
    scores = pd.read_csv(HERE / "validation_predictions.csv")
    annotated = pd.read_csv(HERE / "stopping_reason_errors.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    ax = axes[0]
    for model, color in COLORS.items():
        precision, recall, _ = precision_recall_curve(scores.label, scores[model.lower()])
        ax.step(recall, precision, where="post", label=model, color=color, linewidth=1.7)
    ax.axhline(scores.label.mean(), color="#a4acb4", linestyle="--", label="Success prevalence")
    ax.set(xlim=(0, 1), ylim=(0.4, 1.03), xlabel="Recall", ylabel="Precision",
           title="Success prediction on validation")
    ax.legend(loc="lower left", frameon=False)

    ax = axes[1]
    y = np.arange(len(annotated))
    for model, offset in zip(COLORS, (-0.17, 0.17)):
        ax.barh(y + offset, annotated[model.lower()] / annotated.n, height=0.3,
                label=model, color=COLORS[model])
    ax.set_yticks(y, [f"{r} (n={n})" for r, n in zip(annotated.reason, annotated.n)])
    ax.invert_yaxis()
    ax.set(xlim=(0, 1), xlabel="Fraction predicted successful", title="Annotated failures at threshold 0.5")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(xmax=1))
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out / "validation_performance.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()
