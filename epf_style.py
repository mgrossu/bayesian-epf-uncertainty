"""Shared Matplotlib style and PDF/PNG export for the thesis figures."""
from pathlib import Path

import matplotlib

# Render without a display when running the experiments from the command line.
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TEXTWIDTH = 5.4  # Thesis figure width in inches.
PREVIEW_DPI = 200


def apply():
    """Apply the thesis defaults to subsequently created figures."""
    plt.rcParams.update({
        # Typography and legends
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "legend.frameon": False,
        "legend.handlelength": 1.6,
        "mathtext.fontset": "dejavusans",

        # Lines, axes and grid
        "lines.linewidth": 1.4,
        "lines.markersize": 5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.6,

        # Layout and export
        "figure.constrained_layout.use": True,
        "figure.dpi": 100,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save(path, fig=None):
    """Export the supplied or current figure for LaTeX and preview, then close it."""
    path = Path(path)
    if fig is None:
        fig = plt.gcf()
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=PREVIEW_DPI)
    plt.close(fig)


apply()
