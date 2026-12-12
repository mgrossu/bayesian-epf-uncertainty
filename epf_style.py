"""
epf_style.py -- one plotting style for all figures of the thesis.

Figures are drawn at their final size in the document (the text width of the thesis is
5.4 inches), so that font sizes in the figures equal the font sizes in the PDF.
Every figure is saved twice: as vector PDF (used by LaTeX) and as PNG (preview).
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TEXTWIDTH = 5.4          # inches, \textwidth of the 12pt article class

def apply():
    plt.rcParams.update({
        "font.size": 10, "axes.labelsize": 10, "axes.titlesize": 10,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
        "legend.frameon": False, "legend.handlelength": 1.6,
        "lines.linewidth": 1.4, "lines.markersize": 5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
        "mathtext.fontset": "dejavusans",
        "figure.dpi": 100, "savefig.dpi": 300,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "figure.constrained_layout.use": True,
    })

def save(path, fig=None):
    """Save the current figure as <path>.pdf and <path>.png (any extension is ignored)."""
    base = os.path.splitext(path)[0]
    fig = fig or plt.gcf()
    fig.savefig(base + ".pdf")
    fig.savefig(base + ".png", dpi=200)
    plt.close(fig)

apply()