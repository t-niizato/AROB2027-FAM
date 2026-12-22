"""Render Figure 2 from saved inputs or a specified data directory."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from paper_panels import DATA_LINE_WIDTH, INK, TEAL, make_panels, plot_fit
import numpy as np

from fits import fit_models

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[1] / "data")
parser.add_argument("--out", type=Path, default=Path("work/render"))
args = parser.parse_args()
RESULTS, OUT = args.data, args.out
TRAJECTORY = RESULTS / "snapshot.npz"
BINS = RESULTS / "fit_results.npz"
PARAMS = {"Bayesian-like": ["kappa0"], "Hill": ["K", "h"], "Exponential": ["a"]}


def snapshot(ax):
    with np.load(TRAJECTORY, allow_pickle=False) as data:
        previous, current = data["pos"].copy()
    velocity = current - previous
    speed = np.linalg.norm(velocity, axis=0)
    if current.shape != (2, 300) or not np.all(speed > 0):
        raise ValueError("Expected 300 agents with defined headings")
    ax.quiver(*current, *(velocity / speed), angles="xy", scale_units="xy",
              scale=1 / 6, pivot="middle", units="xy", width=1.0,
              headwidth=3, headlength=3.4, headaxislength=3, color=TEAL)
    # Use data coordinates and equal scaling; the trajectory has no SI unit.
    cx, cy = (current.min(axis=1) + current.max(axis=1)) / 2
    ax.text(cx, cy + 11, rf"$N$ = {current.shape[1]}", ha="center", va="center", color=INK)
    ax.plot([cx - 25, cx + 25], [cy - 5]*2, solid_capstyle="butt", color=INK)
    ax.text(cx, cy - 10, "50 units", ha="center", va="top", color=INK)
    ax.set_aspect("equal")
    ax.margins(0.05)
    ax.axis("off")


def statistics(name, params, beta, prediction):
    n = len(beta)
    k = len(params) + 1  # Include the ML estimate of residual variance.
    rss = np.sum((beta - prediction)**2)
    deviance = n * np.log(max(rss, 1e-15) / n)
    aic = deviance + 2 * k
    return dict(model=name, n_bins=n, k=k, **params, sigma2=rss/n, RSS=rss,
                R2=1 - rss / np.sum((beta - beta.mean())**2), AIC=aic,
                AICc=aic + 2*k*(k+1)/(n-k-1), BIC=deviance + k*np.log(n))


def write_fits(p, concentration, beta, slope, intercept, fits):
    linear = statistics("Linear", dict(slope=slope, intercept=intercept),
                        beta, intercept + slope*p)
    rows = []
    for name, (fn, params, _) in fits.items():
        rows.append(statistics(name, dict(zip(PARAMS[name], params)), beta,
                               fn(concentration, *params)))
    for criterion in ("AIC", "AICc", "BIC"):
        best = min(row[criterion] for row in rows)
        for row in rows:
            row["delta_" + criterion] = row[criterion] - best
    fields = ["model", "n_bins", "k", "slope", "intercept", "kappa0", "K", "h",
              "a", "sigma2", "RSS", "R2", "AIC", "AICc", "BIC",
              "delta_AIC", "delta_AICc", "delta_BIC"]
    with (OUT / "figure2_fits.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows([linear, *rows])


def main():
    with np.load(BINS, allow_pickle=False) as data:
        p, concentration, beta, low, high = (
            data[key] for key in ("polarity", "kappa", "beta", "ci_low", "ci_high"))
    if not np.all(concentration > 0):
        raise ValueError("Log axis requires positive saved concentrations")
    # Reuse Section 3.1 estimation, including the two-parameter Hill curve.
    line, fits = fit_models(p, concentration, beta)
    # Reproduce the original regression's float32 polarity mean across
    # SciPy versions that promote the sample to float64 before averaging.
    slope = line.slope
    intercept = beta.mean() - slope * float(p.mean())

    OUT.mkdir(parents=True, exist_ok=True)
    write_fits(p, concentration, beta, slope, intercept, fits)

    fig, polarity, curves = make_panels()
    snapshot(fig.add_axes([0.06, 108/145, 0.88, 36/145]))
    polarity.set(xlim=(0, 1.03), xlabel=r"Local polarity $P$")
    endpoints = np.array([0.0, 1.0])
    polarity.plot(endpoints, intercept + slope*endpoints, color=TEAL,
                  lw=DATA_LINE_WIDTH, label="Linear fit")
    for ax, x in ((polarity, p), (curves, concentration)):
        ax.errorbar(x, beta, yerr=[beta-low, high-beta], fmt="o", color=INK,
                    elinewidth=0.9, label="FAM (95% CI)", zorder=4)
    polarity.legend(loc="upper left")
    for name, (fn, params, _) in fits.items():
        plot_fit(curves, name, fn, params)
    handles, labels = curves.get_legend_handles_labels()
    curves.legend(handles[-1:] + handles[:-1], labels[-1:] + labels[:-1], loc="lower right")
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"figure2.{ext}")
    plt.close(fig)


if __name__ == "__main__":
    main()
