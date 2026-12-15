"""Reproduce the additional German test-period diagnostics in Section 3.5.

    python checks_real.py [data/DE.csv]

These checks use the thesis settings; they do not reselect models on test data.
"""
import argparse

import numpy as np

from epf_data import FEATURES, load_hour, split_point
from epf_forecast import mixture_logw, mixture_pit, run_origin
from epf_select import nested_models, rank_lasso

HOUR = 18
SIZES = (2, 4, 7, 11)
TUNED_WINDOW = 91
TUNED_ETA = 0.1
SINGLE_MODEL = "top7"


def _report_evidence(forecasts, window, names):
    """Compare the two highest log evidences and count daily winners."""
    log_evidence = forecasts["log_ev"]
    ordered = np.sort(log_evidence, axis=1)
    gap = ordered[:, -1] - ordered[:, -2]
    low, high = np.percentile(gap, [10, 90])
    winners = np.argmax(log_evidence, axis=1)
    counts = np.bincount(winners, minlength=len(names))
    weights = np.exp(mixture_logw(forecasts, 1.0))
    dominant_share = np.mean(weights.max(axis=1) > 0.9)
    print(f"window {window}: gap best-vs-2nd median {np.median(gap):.1f} "
          f"(10-90%: {low:.1f}-{high:.1f}); share days max weight>0.9 at eta=1: "
          f"{dominant_share:.3f}; best model counts:", dict(zip(names, counts)))


def _variance_components(weights, means, variances):
    """Within- and between-model terms of Eq. (21), one pair per test day."""
    mixture_mean = (weights * means).sum(axis=1)
    within = (weights * variances).sum(axis=1)
    between = (weights * (means - mixture_mean[:, None]) ** 2).sum(axis=1)
    return within, between


def _report_variance(forecasts):
    # The component distributions stay fixed as eta changes. Only the weights vary.
    means = forecasts["point"]
    variances = np.array([[dist.var() for dist in row] for row in forecasts["comps"]])
    for eta in (1.0, TUNED_ETA, 0.0):
        weights = np.exp(mixture_logw(forecasts, eta))
        within, between = _variance_components(weights, means, variances)
        # Average the daily shares, not the ratio of the two period totals.
        share = between / (within + between)
        print(f" eta={eta}: between-model share of predictive variance: "
              f"mean {share.mean():.3f}, median {np.median(share):.3f}, "
              f"90th pct {np.percentile(share, 90):.3f}; mean within {within.mean():.1f}, "
              f"between {between.mean():.1f}; max weight mean {weights.max(axis=1).mean():.2f}")


def _report_pit(forecasts, names):
    """Figure 14: histogram heights relative to uniform and the two tail frequencies combined."""
    single_idx = names.index(SINGLE_MODEL)
    single_pit = np.array([
        row[single_idx].cdf(y) for row, y in zip(forecasts["comps"], forecasts["y"])
    ])
    for label, pit in (("mixture eta=.1", mixture_pit(forecasts, TUNED_ETA)),
                       (SINGLE_MODEL, single_pit)):
        counts, _ = np.histogram(pit, bins=10, range=(0, 1))
        relative_height = counts / len(pit) * 10
        outside = np.mean((pit < 0.1) | (pit > 0.9))
        print(" PIT", label, relative_height.round(2), "share <0.1 or >0.9:", round(outside, 3))


def _report_benchmarks(test):
    """Compare each price with the same delivery hour yesterday and one week ago."""
    y = test["y"].to_numpy()
    daily_error = y - test["p_lag1"].to_numpy()
    weekly_error = y - test["p_lag7"].to_numpy()
    print(f"persistence (yesterday, hour {HOUR}) test MAE", np.abs(daily_error).mean().round(2),
          "RMSE", np.sqrt(np.mean(daily_error ** 2)).round(2))
    print("weekly naive (same weekday last week) MAE", np.abs(weekly_error).mean().round(2))
    print(f"test y: mean {y.mean():.1f} sd {y.std():.1f} min {y.min():.1f} max {y.max():.1f}; "
          f"share of |resid vs lag1|>30: {np.mean(np.abs(daily_error) > 30):.3f}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Check the German test-period results in Section 3.5.")
    parser.add_argument("csv", nargs="?", default="data/DE.csv", help="German EPF benchmark CSV")
    args = parser.parse_args(argv)

    df = load_hour(args.csv, HOUR)
    X, y = df[FEATURES].to_numpy(), df["y"].to_numpy()
    split = split_point(len(y))
    order = rank_lasso(X[:split], y[:split])
    models = nested_models(order, SIZES)
    names = [f"top{k}" for k in SIZES]
    test_steps = list(range(split, len(y)))

    for window in (TUNED_WINDOW, 364):
        forecasts = run_origin(X, y, models, window, test_steps)
        _report_evidence(forecasts, window, names)
        if window == TUNED_WINDOW:
            _report_variance(forecasts)
            _report_pit(forecasts, names)

    _report_benchmarks(df.iloc[split:])
    dates = df.index
    print("dates", dates[0].date(), dates[split-1].date(), dates[split].date(),
          dates[-1].date(), len(y), split)


if __name__ == "__main__":
    main()
