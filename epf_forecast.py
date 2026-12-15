"""
epf_forecast.py -- rolling-origin forecasting engine and evaluation
-------------------------------------------------------------------
run_origin   for every target day s: fit all candidate models on the window
             [s-window, s) (or all past data if window is None), standardising
             features and target using that window only (no look-ahead), and
             store the layer 1-3 forecasts of every model.
mixture_*    layer 4 for any inverse temperature eta, computed from the store.
summarize    one table: every model x layers 1-3, plus the mixture (layer 4).
"""
import numpy as np
from scipy.special import logsumexp

from epf_core import fit_nig, mixture_cdf, mixture_ppf, predictive, tempered_logw


def _standardize_window(X, y, s, window):
    """Fit scaling on the history before s, then apply it to the new features."""
    start = 0 if window is None else max(0, s - window)
    X_train, y_train = X[start:s], y[start:s]
    x_mean, x_scale = X_train.mean(axis=0), X_train.std(axis=0)
    x_scale = np.where(x_scale < 1e-8, 1.0, x_scale)
    y_mean, y_scale = y_train.mean(), max(y_train.std(), 1e-8)

    Z = (X_train - x_mean) / x_scale
    target = (y_train - y_mean) / y_scale
    z_new = (X[s] - x_mean) / x_scale
    return Z, target, z_new, y_mean, y_scale


def run_origin(X, y, model_cols, window, s_values, lam0=0.01):
    """Forecast each step in s_values using the feature subsets in model_cols.

    Rows in the forecast store correspond to origins, columns to models.
    A window of None uses all observations before each forecast step.
    """
    shape = (len(s_values), len(model_cols))
    st = dict(
        s=np.array(s_values), y=y[s_values], K=len(model_cols),
        point=np.empty(shape), log_ev=np.empty(shape),
        logpdf=np.empty(shape), plug_logpdf=np.empty(shape),
        comps=[], plugs=[],
    )
    for i, s in enumerate(s_values):
        Z, target, z_new, y_mean, y_scale = _standardize_window(X, y, s, window)
        comps, plugs = [], []
        for m, cols in enumerate(model_cols):
            design = np.column_stack([np.ones(len(Z)), Z[:, cols]])
            x_new = np.concatenate([[1.0], z_new[cols]])
            fit = fit_nig(design, target, lam0=lam0)
            ppd, plug, point = predictive(fit, x_new, y_mean, y_scale)
            comps.append(ppd)
            plugs.append(plug)
            st["point"][i, m] = point
            st["log_ev"][i, m] = fit["log_ev"]
            st["logpdf"][i, m] = ppd.logpdf(y[s])
            st["plug_logpdf"][i, m] = plug.logpdf(y[s])
        st["comps"].append(comps)
        st["plugs"].append(plugs)
    return st


# ---------------------------------------------------------------- layer 4
def mixture_logw(st, eta):
    """Normalise log weights separately for each forecast origin."""
    return np.array([tempered_logw(row, eta) for row in st["log_ev"]])


def mixture_lps(st, eta):
    """Per-forecast log predictive score of the tempered mixture (logsumexp)."""
    return logsumexp(mixture_logw(st, eta) + st["logpdf"], axis=1)


def mixture_mean(st, eta):
    return (np.exp(mixture_logw(st, eta)) * st["point"]).sum(axis=1)


def mixture_interval(st, eta, level):
    """Central interval from mixture quantiles, not averaged component bounds."""
    weights = np.exp(mixture_logw(st, eta))
    tail = (1 - level) / 2
    lo = np.array([mixture_ppf(tail, comps, w) for comps, w in zip(st["comps"], weights)])
    hi = np.array([mixture_ppf(1 - tail, comps, w) for comps, w in zip(st["comps"], weights)])
    return lo, hi


def mixture_pit(st, eta):
    """Probability integral transform: evaluate each forecast CDF at its observation."""
    weights = np.exp(mixture_logw(st, eta))
    return np.array([
        mixture_cdf(y, comps, w)
        for y, comps, w in zip(st["y"], st["comps"], weights)
    ])


# ------------------------------------------------------------ evaluation
def _point_metrics(y, prediction):
    """Point errors for Layer 1 and the Layer 4 mixture mean (Eq. 24)."""
    error = y - prediction
    return dict(rmse=np.sqrt(np.mean(error ** 2)), mae=np.mean(np.abs(error)))


def _interval_metrics(y, lo, hi, level):
    percent = round(level * 100)
    return {
        f"cov{percent}": float(np.mean((y >= lo) & (y <= hi))),
        f"width{percent}": float(np.mean(hi - lo)),
    }


def summarize(st, etas, levels, model_names):
    """Rows: each model x (L1 point, L2 plug-in, L3 single PPD) and mixture L4 per eta."""
    y = st["y"]
    rows = []
    single_layers = (
        ("L2 plug-in", "plugs", "plug_logpdf"),
        ("L3 single PPD", "comps", "logpdf"),
    )
    for m in range(st["K"]):
        model = model_names[m]
        errors = _point_metrics(y, st["point"][:, m])
        rows.append(dict(model=model, layer="L1 point", eta="", **errors))

        for layer, dist_key, score_key in single_layers:
            lps = st[score_key][:, m].mean()
            row = dict(model=model, layer=layer, eta="", lps=lps)
            for level in levels:
                tail = (1 - level) / 2
                lo = np.array([d[m].ppf(tail) for d in st[dist_key]])
                hi = np.array([d[m].ppf(1 - tail) for d in st[dist_key]])
                row.update(_interval_metrics(y, lo, hi, level))
            rows.append(row)

    for eta in etas:
        errors = _point_metrics(y, mixture_mean(st, eta))
        lps = mixture_lps(st, eta).mean()
        row = dict(model="mixture", layer="L4 mixture PPD", eta=eta, lps=lps, **errors)
        for level in levels:
            lo, hi = mixture_interval(st, eta, level)
            row.update(_interval_metrics(y, lo, hi, level))
        rows.append(row)
    return rows
