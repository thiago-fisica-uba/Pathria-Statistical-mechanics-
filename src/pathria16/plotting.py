"""Common look of the figures."""

from pathlib import Path

import matplotlib as mpl

FIGURES = Path(__file__).resolve().parents[2] / "figures"

# Okabe-Ito colours, distinguishable with colour-vision deficiency.
BLUE, ORANGE, GREEN, RED, PURPLE, SKY = (
    "#0072B2",
    "#E69F00",
    "#009E73",
    "#D55E00",
    "#CC79A7",
    "#56B4E9",
)


def use_style():
    """Apply the plotting defaults shared by all the notebooks."""
    mpl.rcParams.update(
        {
            "figure.figsize": (6.0, 4.0),
            "figure.dpi": 110,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
            "font.family": "DejaVu Sans",  # shipped with Matplotlib
            "font.size": 11,
            "axes.labelsize": 12,
            "axes.titlesize": 11,
            "axes.prop_cycle": mpl.cycler(color=[BLUE, RED, GREEN, ORANGE, PURPLE, SKY]),
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "legend.frameon": False,
            "legend.fontsize": 9.5,
            "lines.linewidth": 1.4,
            "lines.markersize": 4.5,
            "errorbar.capsize": 2.0,
        }
    )


def save(fig, name):
    """Write fig to figures/<name>.png."""
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png")
