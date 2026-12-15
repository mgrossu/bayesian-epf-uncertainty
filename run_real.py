"""Run the German day-ahead experiment from Chapter 3.

    python run_real.py --csv data/DE.csv [--hour 18] [--selector lasso|omp] [--sizes 2,4,7,11]

Ranking and the model-size curve use the training and validation period only.
The shared pipeline selects settings on validation and reports the test grid.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from epf_style import TEXTWIDTH, save
import matplotlib.pyplot as plt

from epf_data import FEATURES, load_hour, split_point
from epf_forecast import run_origin
from epf_pipeline import run_pipeline
from epf_select import nested_models, rank_lasso, rank_omp

LEVELS = (0.8, 0.95)
ETAS = (1.0, 0.5, 0.25, 0.1, 0.0)
WINDOWS = {"expanding": None, "rolling 364": 364, "rolling 91": 91}
BURN_IN = 364
TRAIN_FRAC = 0.8
SIZE_CURVE_WINDOW = 364  # Figure 10 uses a fixed window, independent of tuning.


def _model_sizes(value):
    """Parse comma-separated feature counts without silently truncating models."""
    try:
        sizes = tuple(int(item) for item in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated integers, e.g. 2,4,7,11") from exc
    if any(k < 1 or k > len(FEATURES) for k in sizes):
        raise argparse.ArgumentTypeError(f"model sizes must be between 1 and {len(FEATURES)}")
    if len(set(sizes)) != len(sizes):
        raise argparse.ArgumentTypeError("model sizes must be distinct")
    return sizes


def _model_size_curve(X, y, order, lam0):
    """Score each ranked prefix by mean validation LPS of its Layer 3 forecast."""
    sizes = range(1, len(order) + 1)
    forecasts = run_origin(
        X, y, nested_models(order, sizes), SIZE_CURVE_WINDOW,
        list(range(BURN_IN, len(y))), lam0=lam0,
    )
    return pd.DataFrame({
        "k": sizes,
        "lps": forecasts["logpdf"].mean(axis=0),
        "feature_added": [FEATURES[j] for j in order],
    })


def _plot_price_series(dates, y, split, hour, outdir):
    """Figure 9: mark the first test day on the price series."""
    fig, ax = plt.subplots(figsize=(TEXTWIDTH, 2.6))
    ax.plot(dates[:split], y[:split], lw=0.7, color="tab:blue", label="training + validation (80%)")
    ax.plot(dates[split:], y[split:], lw=0.7, color="tab:red", label="test (20%)")
    ax.axvline(dates[split], color="k", ls="--", lw=1)
    ax.set_ylabel(f"price, hour {hour} (EUR/MWh)")
    ax.legend(loc="upper right")
    save(outdir / "fig_price_series.png", fig)


def _plot_model_size_curve(curve, sizes, selector, outdir):
    """Figure 10: dotted lines mark the candidate sizes, not a fitted optimum."""
    fig, ax = plt.subplots(figsize=(TEXTWIDTH, 3.2))
    ax.plot(curve["k"], curve["lps"], "o-")
    for size in sizes:
        ax.axvline(size, color="gray", ls=":", lw=1)
    ax.set_xticks(curve["k"])
    ax.set_xlabel(f"number of features $k$ (ranked by {selector})")
    ax.set_ylabel("validation log predictive score")
    save(outdir / "fig_model_size_curve.png", fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run the Chapter 3 German electricity price experiment.")
    parser.add_argument("--csv", required=True)
    parser.add_argument("--hour", type=int, choices=range(24), default=18)
    parser.add_argument("--selector", choices=["lasso", "omp"], default="lasso")
    parser.add_argument("--sizes", type=_model_sizes, default="2,4,7,11", help="candidate feature counts")
    parser.add_argument("--outdir", type=Path, default=Path("results_real"))
    parser.add_argument("--lam0", type=float, default=0.01, help="prior precision (prior sd = sigma/sqrt(lam0))")
    args = parser.parse_args(argv)

    df = load_hour(args.csv, args.hour)
    X, y = df[FEATURES].to_numpy(), df["y"].to_numpy()
    dates = df.index
    split = split_point(len(y), TRAIN_FRAC)
    if split <= BURN_IN:
        parser.error("not enough days for validation after the 364-day initial history")
    print(f"hour {args.hour}: {len(y)} days, {dates[0].date()} .. {dates[-1].date()}")
    print(f"train+validation: {dates[0].date()} .. {dates[split-1].date()} ({split} days; "
          f"validation targets {split - BURN_IN} from {dates[BURN_IN].date()})")
    print(f"test (unseen):    {dates[split].date()} .. {dates[-1].date()} ({len(y) - split} days)")

    # Section 3.3: rank once on the pre-test period, then keep the order fixed.
    X_pre, y_pre = X[:split], y[:split]
    rank = rank_lasso if args.selector == "lasso" else rank_omp
    order = rank(X_pre, y_pre)
    if len(order) < max(args.sizes):
        parser.error(f"{args.selector} ranked only {len(order)} features for the requested models")
    ranked_features = [FEATURES[j] for j in order]
    print(f"ranking by {args.selector:<5}: " + " > ".join(ranked_features))

    args.outdir.mkdir(parents=True, exist_ok=True)
    curve = _model_size_curve(X_pre, y_pre, order, args.lam0)
    curve.to_csv(args.outdir / "validation_size_curve.csv", index=False)
    print(f"\nmodel size curve (single-model PPD, validation LPS, window {SIZE_CURVE_WINDOW}):")
    print(curve.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    _plot_model_size_curve(curve, args.sizes, args.selector, args.outdir)
    _plot_price_series(dates, y, split, args.hour, args.outdir)

    model_cols = nested_models(order, args.sizes)
    names = [f"top{k}" for k in args.sizes]
    run_pipeline(
        X, y, dates, model_cols, names, split, BURN_IN, WINDOWS, ETAS, LEVELS,
        args.outdir, title=f"Hour {args.hour},", unit="EUR/MWh", lam0=args.lam0,
    )

    # Keep the shared validation choices and record how the real-data models were built.
    settings_path = args.outdir / "chosen_settings.json"
    settings = json.loads(settings_path.read_text())
    settings.update(lam0=args.lam0, hour=args.hour, selector=args.selector,
                    order=ranked_features, sizes=args.sizes)
    settings_path.write_text(json.dumps(settings, indent=2))


if __name__ == "__main__":
    main()
