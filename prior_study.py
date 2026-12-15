"""Reproduce the prior-broadness sensitivity study in Appendix B, Table 6.

    python prior_study.py --csv data/DE.csv [--lam0 0.01,0.1,1] [--outdir results_prior]

The priors are specified in advance, not selected by test performance. Each
uses the same ranked models but retunes the window, eta and single model.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from epf_data import FEATURES, load_hour, split_point
from epf_forecast import mixture_logw
from epf_pipeline import run_pipeline
from epf_select import nested_models, rank_lasso

LEVELS = (0.8, 0.95)
ETAS = (1.0, 0.5, 0.25, 0.1, 0.0)
WINDOWS = {"expanding": None, "rolling 364": 364, "rolling 91": 91}
BURN_IN = 364
SIZES = (2, 4, 7, 11)


def _precisions(value):
    """Parse positive prior precisions with distinct output directory names."""
    try:
        values = [float(item) for item in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated numbers, e.g. 0.01,0.1,1") from exc
    if any(not np.isfinite(v) or v <= 0 for v in values):
        raise argparse.ArgumentTypeError("prior precisions must be finite and positive")
    if len({f"{v:g}" for v in values}) != len(values):
        raise argparse.ArgumentTypeError("prior precisions must have distinct output directory names")
    return values


def _evidence_metrics(forecasts, names):
    """Measure weight concentration at eta=1, independently of the tuned eta."""
    log_evidence = forecasts["log_ev"]
    ordered = np.sort(log_evidence, axis=1)
    gap = ordered[:, -1] - ordered[:, -2]
    weights = np.exp(mixture_logw(forecasts, 1.0))
    winners = np.argmax(log_evidence, axis=1)
    return {
        "median_gap": np.median(gap),
        "share_w_gt_09": np.mean(weights.max(axis=1) > 0.9),
        **{f"picked_{name}": np.mean(winners == i) for i, name in enumerate(names)},
    }


def _run_prior(lam0, X, y, dates, split, models, names, outdir):
    """Retune one prior and summarise the test forecasts already computed by the pipeline."""
    folder = outdir / f"lam0_{lam0:g}"
    result = run_pipeline(
        X, y, dates, models, names, split, BURN_IN, WINDOWS, ETAS, LEVELS,
        folder, title=f"lam0={lam0:g},", unit="EUR/MWh", lam0=lam0,
    )
    window, eta = result["window"], result["eta"]
    forecasts = result["studies"][window]

    # Use the exported comparison to preserve the original CSV rounding.
    comparison = pd.read_csv(folder / "test_layer_comparison.csv")
    plug = comparison.loc[comparison.layer == "L2 plug-in"].iloc[0]
    single = comparison.loc[comparison.layer == "L3 single PPD"].iloc[0]
    mixture = comparison.loc[(comparison.layer == "L4 mixture PPD") & (comparison.eta == eta)].iloc[0]
    return {
        "lam0": lam0,
        "prior_sd": lam0 ** -0.5,  # Conditional coefficient SD in units of sigma.
        "window": window,
        "eta": eta,
        "single": result["sel_name"],
        "lps_L2": plug.lps,
        "lps_L3": single.lps,
        "lps_L4": mixture.lps,
        "cov80_L3": single.cov80,
        "cov80_L4": mixture.cov80,
        "cov95_L3": single.cov95,
        "cov95_L4": mixture.cov95,
        "width80_L4": mixture.width80,
        **_evidence_metrics(forecasts, names),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run the Appendix B prior sensitivity study.")
    parser.add_argument("--csv", required=True)
    parser.add_argument("--hour", type=int, choices=range(24), default=18)
    parser.add_argument("--lam0", type=_precisions, default="0.01,0.1,1", help="comma-separated prior precisions")
    parser.add_argument("--outdir", type=Path, default=Path("results_prior"))
    args = parser.parse_args(argv)

    df = load_hour(args.csv, args.hour)
    X, y = df[FEATURES].to_numpy(), df["y"].to_numpy()
    split = split_point(len(y))
    if split <= BURN_IN:
        parser.error("not enough days for validation after the 364-day initial history")

    # Keep the split and feature ranking fixed across priors (Appendix B).
    order = rank_lasso(X[:split], y[:split])
    models = nested_models(order, SIZES)
    names = [f"top{k}" for k in SIZES]
    rows = [
        _run_prior(lam0, X, y, df.index, split, models, names, args.outdir)
        for lam0 in args.lam0
    ]
    summary = pd.DataFrame(rows)
    summary.to_csv(args.outdir / "prior_study.csv", index=False)
    print(summary.T.to_string(float_format=lambda value: f"{value:.3f}"))


if __name__ == "__main__":
    main()
