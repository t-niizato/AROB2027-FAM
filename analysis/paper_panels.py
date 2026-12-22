"""Common single-column layout and concentration curves for AROB Figures 2 and 3."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.font_manager import findfont
import numpy as np

TEAL, BLUE, ORANGE, INK = "#00776B", "#3266A1", "#C45219", "#202934"
MODEL_STYLES = {"Bayesian-like": (BLUE, "--"), "Hill": (TEAL, "-"),
                "Exponential": (ORANGE, "-.")}
DATA_LINE_WIDTH = 1.35


def make_panels(*, share_concentration=False):
    """Place both graphs and panel letters at fixed positions on an 85 x 145 mm page."""
    for font in ("Arial", "Arial:bold", "Arial:italic"):
        findfont(font, fallback_to_default=False)
    plt.style.use(Path(__file__).with_name("paper.mplstyle"))
    fig = plt.figure()
    plots = fig.add_gridspec(2, 1, left=15/85, right=82/85,
                             bottom=13/145, top=103/145, hspace=0.41)
    upper, lower = plots.subplots(sharex=share_concentration)
    for top, label in zip((144, 107, 54), ("(a)", "(b)", "(c)")):
        fig.text(1/85, top/145, label, va="top", fontsize=plt.rcParams["axes.titlesize"],
                 weight=plt.rcParams["axes.titleweight"])
    for ax in (upper, lower):
        ax.set(ylabel=r"Turning gain $\beta$", ylim=(-0.05, 1.05))
        ax.yaxis.set_major_locator(plt.MultipleLocator(0.2))
        ax.yaxis.set_label_coords(-0.165, 0.5)
    lower.set(xscale="log", xlim=(0.1, 17), xlabel=r"Social concentration $\kappa_s$")
    lower.set_xticks([0.1, 0.3, 1, 3, 10], ["0.1", "0.3", "1", "3", "10"])
    return fig, upper, lower


def plot_fit(ax, name, function, parameters):
    """Keep the original curve domain separate from the right-hand padding."""
    grid = np.geomspace(0.1, 15, 400)
    color, style = MODEL_STYLES[name]
    ax.plot(grid, function(grid, *parameters), color=color, ls=style, label=name)
