"""Generate the thesis LaTeX tabular fragments from an experiment directory.

    python make_tables.py results_synth   # Tables 2 and 3
    python make_tables.py results_real    # Tables 4 and 5
    python make_tables.py results_prior   # Table 6
"""
import argparse
import json
from pathlib import Path

import pandas as pd

SINGLE_LAYERS = {
    "L1 point": "1 point",
    "L2 plug-in": "2 plug-in",
    "L3 single PPD": "3 posterior pred.",
}
MIXTURE_LAYER = "L4 mixture PPD"


def _row(*cells):
    return " & ".join(cells) + r" \\"


def _write_table(path, alignment, header, rows):
    lines = [
        rf"\begin{{tabular}}{{{alignment}}}", r"\toprule", _row(*header), r"\midrule",
        *rows, r"\bottomrule", r"\end{tabular}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _number(value, decimals, *, percent=False):
    """Leave metrics that do not apply to a layer blank, rather than showing zero."""
    if pd.isna(value):
        return ""
    if percent:
        value *= 100
    return f"{value:.{decimals}f}"


def _layer_row(model, label, scores):
    return _row(
        model, label,
        _number(scores.cov80, 1, percent=True), _number(scores.cov95, 1, percent=True),
        _number(scores.width80, 2), _number(scores.width95, 2),
        _number(scores.lps, 3), _number(scores.rmse, 2), _number(scores.mae, 2),
    )


def _write_layers(folder, results, settings):
    """Tables 2 and 4: all models at the validation-selected window."""
    selected = results[results.window == settings["window"]]
    singles = selected[selected.layer.isin(SINGLE_LAYERS)].set_index(["model", "layer"])
    rows = []
    # Older saved settings omit the model list; the CSV preserves candidate order.
    for model in singles.index.get_level_values("model").unique():
        name = model + ("$^*$" if model == settings["single_model"] else "")
        for layer, label in SINGLE_LAYERS.items():
            rows.append(_layer_row(name, label, singles.loc[(model, layer)]))
        rows.append(r"\addlinespace")

    mixtures = selected[selected.layer == MIXTURE_LAYER].sort_values("eta", ascending=False)
    for scores in mixtures.itertuples():
        rows.append(_layer_row("mixture", rf"4 BMA, $\eta={scores.eta:g}$", scores))
    header = ["Model", "Layer", r"Cov.\ 80\%", r"Cov.\ 95\%", r"Width 80\%",
              r"Width 95\%", "LPS", "RMSE", "MAE"]
    _write_table(folder / "table_layers.tex", "llrrrrrrr", header, rows)


def _write_window_eta(folder, results):
    """Tables 3 and 5: report the whole test grid in experiment window order."""
    mixtures = results[results.layer == MIXTURE_LAYER]
    windows = mixtures.window.unique()
    scores = mixtures.pivot(index="eta", columns="window", values="lps")
    scores = scores[windows].sort_index(ascending=False)
    rows = [
        _row(f"{eta:g}", *(f"{score:.3f}" for score in values))
        for eta, values in scores.iterrows()
    ]
    _write_table(folder / "table_window_eta.tex", "l" + "r" * len(windows), [r"$\eta$", *windows], rows)


def _write_prior(folder):
    """Table 6: tuned mixture coverage and untempered weight concentration."""
    study = pd.read_csv(folder / "prior_study.csv")
    header = [r"$\lambda_0$", "prior sd", "LPS L2", "LPS L3", "LPS L4",
              r"cov.\ 80\%", r"cov.\ 95\%", "median gap", r"weight $> 0.9$ (\%)", r"top4 (\%)"]
    rows = []
    for prior in study.itertuples():
        rows.append(_row(
            f"{prior.lam0:g}", f"{prior.prior_sd:.1f}",
            f"{prior.lps_L2:.3f}", f"{prior.lps_L3:.3f}", f"{prior.lps_L4:.3f}",
            _number(prior.cov80_L4, 1, percent=True), _number(prior.cov95_L4, 1, percent=True),
            f"{prior.median_gap:.1f}", _number(prior.share_w_gt_09, 0, percent=True),
            _number(prior.picked_top4, 0, percent=True),
        ))
    _write_table(folder / "table_prior.tex", "r" * len(header), header, rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Generate LaTeX tables from a results folder.")
    parser.add_argument("folder", type=Path)
    args = parser.parse_args(argv)
    folder = args.folder
    if (folder / "prior_study.csv").is_file():
        _write_prior(folder)
        print("wrote", folder / "table_prior.tex")
        return

    for filename in ("test_results.csv", "chosen_settings.json"):
        if not (folder / filename).is_file():
            parser.error(f"missing {folder / filename}; run the experiment first")
    results = pd.read_csv(folder / "test_results.csv")
    settings = json.loads((folder / "chosen_settings.json").read_text(encoding="utf-8"))
    _write_layers(folder, results, settings)
    _write_window_eta(folder, results)
    print("wrote tables in", folder, "| window", settings["window"],
          "| validation-chosen single model", settings["single_model"])


if __name__ == "__main__":
    main()
