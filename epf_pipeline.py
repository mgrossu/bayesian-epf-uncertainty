"""Shared rolling-origin evaluation for both studies (Sections 2.9 and 3.4).

Validation fixes the window, eta and single model for the layer comparison.
Tables 3 and 5 also report the full preset test grid, without retuning.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.text as mtext
import matplotlib.dates as mdates
from epf_style import TEXTWIDTH, save

from epf_forecast import (run_origin, summarize, mixture_lps, mixture_logw,
                          mixture_mean, mixture_interval, mixture_pit)

COLS = ["model", "layer", "eta", "cov80", "cov95", "width80", "width95", "lps", "rmse", "mae"]
FMT = dict(index=False, na_rep="", float_format=lambda v: f"{v:.3f}")


def place_labels(fig, ax, jobs, fontsize=8):
    """Greedy label placement: for every (xy, text, colour) try several positions around the
    point and keep the first one that overlaps neither a marker nor an earlier label."""
    r = fig.canvas.get_renderer()
    k = fig.dpi / 72.0
    pts = np.vstack([ax.transData.transform(c.get_offsets()) for c in ax.collections
                     if len(c.get_offsets())])
    placed, box = [], ax.get_window_extent(r)
    cands = [(6, 4, "left", "bottom"), (6, -4, "left", "top"), (-6, 4, "right", "bottom"),
             (-6, -4, "right", "top"), (0, 8, "center", "bottom"), (0, -8, "center", "top"),
             (9, 0, "left", "center"), (-9, 0, "right", "center"),
             (12, 10, "left", "bottom"), (-12, 10, "right", "bottom"),
             (12, -10, "left", "top"), (-12, -10, "right", "top"),
             (22, 14, "left", "bottom"), (-22, 14, "right", "bottom"),
             (22, -14, "left", "top"), (-22, -14, "right", "top")]
    for xy, text, col in jobs:
        best = None
        for dx, dy, ha, va in cands:
            t = ax.annotate(text, xy, xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                            fontsize=fontsize, color=col,
                            arrowprops=dict(arrowstyle="-", lw=0.5, color="0.45", shrinkA=1, shrinkB=3))
            bb = mtext.Text.get_window_extent(t, r).expanded(1.05, 1.15)    # text box only
            bad = int(((pts[:, 0] > bb.x0 - 6 * k) & (pts[:, 0] < bb.x1 + 6 * k) &
                       (pts[:, 1] > bb.y0 - 6 * k) & (pts[:, 1] < bb.y1 + 6 * k)).sum()) - 1
            bad += 2 * sum(bb.overlaps(o) for o in placed)
            bad += 3 * (bb.x0 < box.x0 + 4 or bb.x1 > box.x1 - 4 or bb.y0 < box.y0 + 8 or bb.y1 > box.y1 - 4)
            if best is None or bad < best[0]:
                if best is not None:
                    best[2].remove()
                best = (bad, bb, t)
            else:
                t.remove()
            if bad <= 0:
                break
        placed.append(best[1])


def _validation_grid(X, y, model_cols, names, val_s, windows, etas, lam0):
    """Fit once per window and reuse the forecasts for every eta."""
    rows = []
    for label, window in windows.items():
        forecasts = run_origin(X, y, model_cols, window, val_s, lam0=lam0)
        for m, name in enumerate(names):
            score = forecasts["logpdf"][:, m].mean()
            rows.append(dict(window=label, model=name, eta="", lps=score))
        for eta in etas:
            score = mixture_lps(forecasts, eta).mean()
            rows.append(dict(window=label, model="mixture", eta=eta, lps=score))
    return pd.DataFrame(rows)


def _choose_settings(grid):
    """Maximise validation LPS, then choose the single model within that window.

    The original grid includes eta=0 (equal weights). Ties keep the first row.
    """
    mixtures = grid[grid.model == "mixture"]
    best = mixtures.loc[mixtures.lps.idxmax()]
    window = best["window"]
    singles = grid[(grid.window == window) & (grid.model != "mixture")]
    single = singles.loc[singles.lps.idxmax(), "model"]
    return window, float(best["eta"]), single


def _evaluate_test(X, y, model_cols, names, test_s, windows, etas, levels, lam0):
    """Report all preset configurations. Test scores never select settings."""
    rows, studies = [], {}
    for label, window in windows.items():
        forecasts = run_origin(X, y, model_cols, window, test_s, lam0=lam0)
        studies[label] = forecasts
        for row in summarize(forecasts, etas, levels, names):
            rows.append(dict(window=label, **row))
    return pd.DataFrame(rows), studies


def _layer_comparison(results, window, eta, single):
    """Compare the selected single model with tuned and equal-weight mixtures."""
    selected = results[results.window == window]
    single_rows = (selected.model == single) & selected.layer.isin(
        ["L1 point", "L2 plug-in", "L3 single PPD"]
    )
    mixture_rows = (selected.layer == "L4 mixture PPD") & selected.eta.isin([eta, 0.0])
    return selected.loc[single_rows | mixture_rows, COLS]


def _print_validation(grid, window, eta, single, etas):
    mix = grid[grid.model == "mixture"]
    print("\nvalidation LPS (mixture) by window and eta:")
    print(mix.pivot(index="window", columns="eta", values="lps").round(3).to_string())
    print("single models, validation LPS:")
    print(grid[grid.model != "mixture"].pivot(index="window", columns="model",
                                              values="lps").round(3).to_string())
    print(f"\nchosen on validation: window = {window}, eta = {eta}")
    if eta == 0.0 or eta == min(e for e in etas if e > 0):
        print("  note: best eta is at the lower edge of the grid (eta=0 = equal-weight reference)")
    print(f"single model chosen on validation (window {window}): {single}")


def _plot_validation(grid, windows, etas, outdir):
    mix = grid[grid.model == "mixture"]
    fig, ax_t = plt.subplots(figsize=(TEXTWIDTH, 3.3))
    xs_eta = np.arange(len(etas))
    for wname in windows:
        d = mix[mix.window == wname].set_index("eta").loc[list(etas)]
        ax_t.plot(xs_eta, d["lps"].values, "o-", label=wname)
    ax_t.set_xticks(xs_eta)
    ax_t.set_xticklabels([str(e) for e in etas])
    ax_t.set_xlabel(r"inverse temperature $\eta$ ($\eta=0$: equal weights)")
    ax_t.set_ylabel("validation log predictive score")
    fig.legend(*ax_t.get_legend_handles_labels(), loc="outside lower center", ncol=3)
    save(outdir / "fig_tuning_eta_window.png", fig)


def _plot_forecasts(stb, index, test_s, names, eta, unit, W_true, model_colors, outdir):
    xs = index[test_s]
    is_date = pd.api.types.is_datetime64_any_dtype(index)
    nrow = 3 if W_true is not None else 2
    fig, ax = plt.subplots(nrow, 1, figsize=(TEXTWIDTH, 2.0 * nrow + 1.4), sharex=True,
                           gridspec_kw=dict(height_ratios=[2.2] + [1] * (nrow - 1)))
    for level, alpha in ((0.95, 0.25), (0.8, 0.45)):
        lo, hi = mixture_interval(stb, eta, level)
        ax[0].fill_between(xs, lo, hi, color="darkorange", alpha=alpha, lw=0,
                           label=f"{round(level * 100)}% interval")
    ax[0].plot(xs, mixture_mean(stb, eta), color="darkorange", lw=1, label="mixture mean")
    ax[0].plot(xs, stb["y"], ".", color="black", ms=2.5, label="observed")
    ax[0].set_ylabel(unit)
    ax[0].legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), columnspacing=1.0,
                 handletextpad=0.5, markerscale=2)
    Wm = np.exp(mixture_logw(stb, eta))
    if model_colors is None:       # sequential palette: no orange (orange = the mixture)
        model_colors = list(plt.cm.viridis(np.linspace(0.05, 0.80, len(names))))
    ax[1].stackplot(xs, Wm.T, labels=names, colors=model_colors, alpha=0.7)
    ax[1].set_ylabel("BMA weight"); ax[1].set_ylim(0, 1)
    ax[1].legend(ncol=len(names), loc="lower center", bbox_to_anchor=(0.5, 1.0), columnspacing=1.0)
    if W_true is not None:
        ax[2].stackplot(xs, W_true[test_s].T, colors=model_colors, alpha=0.7)
        ax[2].set_ylabel("generating\nweight"); ax[2].set_ylim(0, 1)
    if is_date:
        loc = mdates.AutoDateLocator(minticks=4, maxticks=7)
        ax[-1].xaxis.set_major_locator(loc)
        ax[-1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    else:
        ax[-1].set_xlabel("time step")
    save(outdir / "fig_test_forecasts_weights.png", fig)


def _plot_coverage(res, windows, window, eta, single, levels, unit, outdir):
    mixrows = res[res.layer == "L4 mixture PPD"]
    sub = res[(res.window == window) & res.layer.isin(["L2 plug-in", "L3 single PPD"])]
    fig, axs = plt.subplots(len(levels), 1, figsize=(TEXTWIDTH, 2.7 * len(levels) + 0.8))
    label_jobs = []
    for ax_, l in zip(np.atleast_1d(axs), levels):
        c, wd = f"cov{round(l*100)}", f"width{round(l*100)}"
        jobs = []
        for layer, mk in (("L2 plug-in", "s"), ("L3 single PPD", "^")):
            d = sub[sub.layer == layer]
            ax_.scatter(d[wd], (d[c] - l).abs(), marker=mk, s=26, color="tab:blue", label=layer)
            if layer == "L3 single PPD":      # model names once (the L2 point of a model lies next to it)
                for _, r in d.iterrows():
                    lab = r["model"] + ("*" if r["model"] == single else "")
                    jobs.append(((r[wd], abs(r[c] - l)), lab, "black"))
        for wname, mk in zip(windows, ("o", "D", "P", "X", "v")):
            d = mixrows[mixrows.window == wname]
            ax_.scatter(d[wd], (d[c] - l).abs(), marker=mk, s=26, color="darkorange",
                        label=f"L4 mixture, {wname}")
            if wname == window:          # eta labels for the tuned window only
                for _, r in d.iterrows():
                    if r["eta"] in (1.0, eta, 0.0):
                        jobs.append(((r[wd], abs(r[c] - l)), f"\u03b7={r['eta']:g}", "saddlebrown"))
        ax_.set_xlabel(f"mean interval width ({unit})")
        ax_.set_title(f"{round(l*100)}% intervals")
        label_jobs.append((ax_, jobs))
    for a_ in np.atleast_1d(axs):
        a_.set_ylabel("coverage error")
    h, lb = np.atleast_1d(axs)[0].get_legend_handles_labels()
    fig.legend(h, lb, loc="outside lower center", ncol=2)
    for ax_, _ in label_jobs:                  # headroom so labels never sit on the axis
        lo, hi = ax_.get_ylim(); ax_.set_ylim(lo - 0.08 * (hi - lo), hi)
    fig.canvas.draw()                          # fix the layout, then place the labels
    for ax_, jobs in label_jobs:
        place_labels(fig, ax_, jobs)
    save(outdir / "fig_coverage_error_vs_width.png", fig)


def _plot_pit(forecasts, eta, single, single_idx, outdir):
    fig, ax = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.6), sharey=True)
    pit_single = np.array([
        components[single_idx].cdf(y)
        for components, y in zip(forecasts["comps"], forecasts["y"])
    ])
    for axis, pit, label in ((ax[0], mixture_pit(forecasts, eta), rf"Mixture, $\eta={eta}$"),
                             (ax[1], pit_single, f"Single model {single}")):
        axis.hist(pit, bins=10, range=(0, 1), density=True, color="steelblue", alpha=0.85)
        axis.axhline(1, color="red", ls="--", lw=1.2)
        axis.set_title(label)
        axis.set_xlabel("PIT")
    ax[0].set_ylabel("density")
    save(outdir / "fig_pit.png", fig)


def run_pipeline(X, y, index, model_cols, names, n_tv, burn_in, windows, etas, levels,
                 outdir, title="", unit="EUR/MWh", W_true=None, lam0=0.01, model_colors=None):
    """Select settings on validation, report test results, then draw the figures."""
    output = Path(outdir)
    output.mkdir(parents=True, exist_ok=True)
    val_s = list(range(burn_in, n_tv))
    test_s = list(range(n_tv, len(y)))

    # Only pre-test observations are available to the tuning stage.
    grid = _validation_grid(X[:n_tv], y[:n_tv], model_cols, names, val_s, windows, etas, lam0)
    window, eta, single = _choose_settings(grid)
    single_idx = names.index(single)
    _print_validation(grid, window, eta, single, etas)
    grid.to_csv(output / "validation_grid.csv", index=False)
    settings = dict(window=window, eta=eta, single_model=single, levels=levels, models=names)
    with (output / "chosen_settings.json").open("w") as file:
        json.dump(settings, file, indent=2)

    print("\n=== TEST (unseen future), frozen settings ===")
    res, studies = _evaluate_test(X, y, model_cols, names, test_s, windows, etas, levels, lam0)
    comparison = _layer_comparison(res, window, eta, single)
    res.to_csv(output / "test_results.csv", index=False)
    comparison.to_csv(output / "test_layer_comparison.csv", index=False)
    print(f"window = {window} (nominal coverage 80% / 95%; LPS higher = better)")
    print(res[res.window == window][COLS].to_string(**FMT))
    print(f"\nLAYER COMPARISON on test (single model {single} chosen on validation; "
          f"mixture eta={eta} tuned on validation; eta=0 = equal-weight reference):")
    print(comparison.to_string(**FMT))
    print("\nmixture on test, all windows and etas:")
    mixrows = res[res.layer == "L4 mixture PPD"]
    print(mixrows[["window", "eta", "cov80", "cov95", "width80", "width95", "lps"]].to_string(**FMT))

    forecasts = studies[window]
    _plot_validation(grid, windows, etas, output)
    _plot_forecasts(forecasts, index, test_s, names, eta, unit, W_true, model_colors, output)
    _plot_coverage(res, windows, window, eta, single, levels, unit, output)
    _plot_pit(forecasts, eta, single, single_idx, output)
    print(f"\nSaved tables and figures to ./{outdir}/")
    return dict(window=window, eta=eta, sel_name=single, sel_idx=single_idx,
                res=res, grid=grid, studies=studies, test_s=test_s, val_s=val_s)
