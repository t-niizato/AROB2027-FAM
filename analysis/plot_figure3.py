"""Render Figure 3 from saved inputs or a specified data directory."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from paper_panels import BLUE, DATA_LINE_WIDTH, INK, ORANGE, TEAL, make_panels, plot_fit

from fits import fit_fam, read_summary

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[1] / "data")
parser.add_argument("--out", type=Path, default=Path("work/render"))
args = parser.parse_args()
RESULTS, OUT = args.data, args.out
LIMIT = 15.0


def draw_examples(ax):
    """Keep the original positions and headings, selecting a common mean."""
    with np.load(RESULTS / "shared_inputs.npz", allow_pickle=False) as data:
        headings = data["neighbor_headings"]
        positions = data["neighbor_positions"] / data["neighbor_radius"].item()
        discrepancy = data["social_discrepancy"]
        kappa = data["kappa_realized"]

    means = np.angle(np.exp(1j * headings).mean(axis=1))
    common = means[np.argmin(abs(means - np.pi / 3))]
    candidates = np.flatnonzero(np.isclose(means, common, atol=1e-9, rtol=0))
    for center, target in zip((-3.8, 0, 3.8), (0.2, 1, 10)):
        i = candidates[np.argmin(abs(kappa[candidates] - target))]
        print(f"trial[{i}]  mean={np.degrees(means[i]):.3f} deg  kappa={kappa[i]:.6f}")
        x0, y0 = positions[i].T
        x0 = x0 + center
        ax.fill(x0, y0, fc="#F4F8F7", ec="#B3C4C2", lw=0.7)
        # Stored discrepancy is the circular mean minus the focal heading.
        initial = means[i] - discrepancy[i]
        for angle, color, style in [(initial, "black", "-"), (means[i], TEAL, (0, (2, 1.4)))]:
            tip = (center + 0.61 * np.cos(angle), 0.61 * np.sin(angle))
            ax.annotate("", xy=tip, xytext=(center, 0), arrowprops=dict(
                arrowstyle="-|>", color=color, lw=1.1, linestyle=style,
                mutation_scale=7, shrinkA=0, shrinkB=0))
        ax.plot(center, 0, "o", color="black", ms=3.4, zorder=4)
        ax.quiver(x0, y0, np.cos(headings[i]), np.sin(headings[i]),
                  angles="xy", scale_units="xy", scale=1.35, pivot="middle",
                  units="xy", width=0.085, headwidth=3.6, color=TEAL)
        ax.text(center, -1.78, rf"$\kappa_s$ = {kappa[i]:.2f}", ha="center", va="center")
    ax.set(xlim=(-5.6, 5.6), ylim=(-2.2, 1.4), aspect="equal")
    ax.axis("off")


def fit_statistics(x, y, fits):
    """Recompute criteria because the reference script omits variance in k."""
    rows = []
    n = len(y)
    for name, fit in fits.items():
        params = fit["params"]
        k = len(params) + 1
        if n <= k + 1:
            raise ValueError("Too few bins for finite AICc")
        residuals = y - fit["func"](x, *params)
        rss = np.sum(residuals**2)
        variance = rss / n
        deviance = n * (1 + np.log(2 * np.pi * variance))
        aic = deviance + 2 * k
        rows.append(dict(model=name, n_bins=n, k=k,
                         **dict(zip(fit["labels"], params)),
                         sigma2=variance, RSS=rss, R2=fit["r2"], AIC=aic,
                         AICc=aic + 2 * k * (k + 1) / (n - k - 1),
                         BIC=deviance + k * np.log(n)))
    for criterion in ("AIC", "AICc", "BIC"):
        best = min(row[criterion] for row in rows)
        for row in rows:
            row[f"delta_{criterion}"] = row[criterion] - best
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = {name: read_summary(RESULTS / f"{stem}_single.npz")
            for name, stem in [("FAM", "fam"), ("SPP", "spp"), ("Boids", "boid")]}
    xf, yf, _ = data["FAM"]
    x, y = xf[xf <= LIMIT], yf[xf <= LIMIT]
    fits = fit_fam(x, y)
    rows = fit_statistics(x, y, fits)
    fields = ["model", "n_bins", "k", "kappa0", "beta_max", "K", "h", "a",
              "sigma2", "RSS", "R2", "AIC", "AICc", "BIC",
              "delta_AIC", "delta_AICc", "delta_BIC"]
    with (OUT / "figure3_fits.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    fig, comparison, curves = make_panels(share_concentration=True)
    draw_examples(fig.add_axes([0, 114/145, 1, 28/145]))
    comparison.yaxis.set_major_locator(plt.MultipleLocator(0.4))

    for name, color, marker in [("FAM", TEAL, "o"), ("SPP", BLUE, "s"), ("Boids", ORANGE, "^")]:
        xs, ys, _ = data[name]
        mask = xs <= LIMIT
        comparison.plot(xs[mask], ys[mask], color=color, marker=marker,
                        mfc="white" if name == "Boids" else color,
                        lw=DATA_LINE_WIDTH, label=name)
    comparison.set(ylim=(0, 1.65))
    comparison.legend(loc="upper right", ncol=3, columnspacing=0.9)

    curves.plot(x, y, "o", color=INK, label="FAM", zorder=4)
    for name, fit in fits.items():
        label = "Hill" if name == "Hill (free upper)" else name
        plot_fit(curves, label, fit["func"], fit["params"])
    curves.legend(loc="lower right")
    fig.savefig(OUT / "figure3.pdf")
    fig.savefig(OUT / "figure3.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
