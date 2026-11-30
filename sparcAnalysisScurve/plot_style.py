"""
The look of the plots in s_curve.py, injection_scurve.py, iron55.py and calibrator_scurve.py:
    set_style()                       # Once, before the first plot
    style_axes(ax, xlabel, ylabel)    # For every plot, after its y scale is set
    style_map(ax)                     # For the maps of the chip
"""
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator

LABEL_SIZE = 17  # The axis labels
TICK_SIZE = 16  # Bigger numbers on all axes


def set_style():
    plt.rcParams.update({"font.size": 13, "text.usetex": True, "font.family": "serif", "text.latex.preamble": r"\usepackage{textcomp}",  # All text typeset by LaTeX, textcomp for the upright \textmu
                         "xtick.direction": "in", "ytick.direction": "in",  # Ticks on the inside
                         "xtick.top": True, "ytick.right": True,  # and on all four sides
                         "xtick.minor.visible": True})  # Minor ticks on the x axis


def style_axes(ax, xlabel, ylabel, top_axis=None, top_label=None):
    """Labels, grid, and ticks on the inside of all four sides. With a top_axis (from twiny or secondary_xaxis) the top ticks belong to that axis"""
    ax.set_xlabel(xlabel, fontsize=LABEL_SIZE)
    ax.set_ylabel(ylabel, fontsize=LABEL_SIZE)
    ax.grid(alpha=0.5)
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    if ax.get_yscale() == "linear":
        ax.yaxis.set_minor_locator(AutoMinorLocator())  # The log axis already has its own minor ticks
    ax.tick_params(which="both", direction="in", right=True, labelsize=TICK_SIZE)
    ax.tick_params(axis="x", which="both", top=top_axis is None)
    if top_axis is not None:
        top_axis.set_xlabel(top_label, fontsize=LABEL_SIZE)
        top_axis.xaxis.set_minor_locator(AutoMinorLocator())
        top_axis.tick_params(axis="x", which="both", direction="in", labelsize=TICK_SIZE)


def style_map(ax):
    """Map of the chip, with the columns on x and the rows on y"""
    ax.minorticks_off()  # The columns and rows are whole numbers
    ax.tick_params(direction="out", top=False, right=False)  # Ticks on the outside, so they do not cover the pixels
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")
