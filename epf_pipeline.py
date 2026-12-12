"""
epf_pipeline.py -- the evaluation pipeline shared by the synthetic and real-data runs
--------------------------------------------------------------------------------------
Given a feature matrix, targets and a list of candidate models, it runs exactly the
same procedure on any data set:

  chronological split:  [ train + validation ][ test = unseen future ]

  1. tuning (train+validation, rolling origin): window x eta grid for the mixture,
     chosen by the mean log predictive score (LPS); the single model for the layer
     comparison is chosen on VALIDATION data too (never on test data)
  2. test: ONE run with the frozen settings: every model x layers 1-3, the mixture
     (layer 4) for every eta, tables and figures

The data-specific parts (generating data, loading CSVs, ranking features) live in
run_synthetic.py / run_real.py.
"""
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from epf_style import TEXTWIDTH, save

from epf_forecast import (run_origin, summarize, mixture_lps, mixture_logw,
                          mixture_mean, mixture_interval, mixture_pit)

COLS = ["model", "layer", "eta", "cov80", "cov95", "width80", "width95", "lps", "rmse", "mae"]
FMT = dict(index=False, na_rep="", float_format=lambda v: f"{v:.3f}")


def run_pipeline(X, y, index, model_cols, names, n_tv, burn_in, windows, etas, levels,
                 outdir, title="", unit="EUR/MWh", W_true=None, lam0=0.01):
    os.makedirs(outdir, exist_ok=True)
    out = lambda f: os.path.join(outdir, f)

    def savefig(name):
        save(out(name))

    n = len(y)
    val_s, test_s = list(range(burn_in, n_tv)), list(range(n_tv, n))

    # ----------------------------------------------- 1. tuning on validation
    grid = []
    for wname, w in windows.items():
        stv = run_origin(X, y, model_cols, w, val_s, lam0=lam0)
        for m, nm in enumerate(names):
            grid.append(dict(window=wname, model=nm, eta="", lps=stv["logpdf"][:, m].mean()))
        for eta in etas:
            grid.append(dict(window=wname, model="mixture", eta=eta,
                             lps=mixture_lps(stv, eta).mean()))
    grid = pd.DataFrame(grid)
    grid.to_csv(out("validation_grid.csv"), index=False)
    mix = grid[grid.model == "mixture"]
    best = mix.loc[mix.lps.idxmax()]
    BEST_WINDOW, BEST_ETA = best["window"], float(best["eta"])
    print("\nvalidation LPS (mixture) by window and eta:")
    print(mix.pivot(index="window", columns="eta", values="lps").round(3).to_string())
    print("single models, validation LPS:")
    print(grid[grid.model != "mixture"].pivot(index="window", columns="model",
                                              values="lps").round(3).to_string())
    print(f"\nchosen on validation: window = {BEST_WINDOW}, eta = {BEST_ETA}")
    pos = [e for e in etas if e > 0]
    if BEST_ETA == 0.0 or BEST_ETA == min(pos):
        print("  note: best eta is at the lower edge of the grid (eta=0 = equal-weight reference)")
    gs = grid[(grid.window == BEST_WINDOW) & (grid.model != "mixture")]
    SEL_NAME = gs.loc[gs.lps.idxmax(), "model"]
    SEL_IDX = names.index(SEL_NAME)
    print(f"single model chosen on validation (window {BEST_WINDOW}): {SEL_NAME}")
    json.dump(dict(window=BEST_WINDOW, eta=BEST_ETA, single_model=SEL_NAME, levels=levels,
                   models=names), open(out("chosen_settings.json"), "w"), indent=2)

    fig, ax_t = plt.subplots(figsize=(TEXTWIDTH, 3.3))
    xs_eta = np.arange(len(etas))
    for wname in windows:
        d = mix[mix.window == wname].set_index("eta").loc[list(etas)]
        ax_t.plot(xs_eta, d["lps"].values, "o-", label=wname)
    ax_t.set_xticks(xs_eta); ax_t.set_xticklabels([str(e) for e in etas])
    ax_t.set_xlabel(r"inverse temperature $\eta$ ($\eta=0$: equal weights)")
    ax_t.set_ylabel("validation log predictive score")
    fig.legend(*ax_t.get_legend_handles_labels(), loc="outside lower center", ncol=3)
    savefig("fig_tuning_eta_window.png")

    # ------------------------------------------------------------ 2. test
    print("\n=== TEST (unseen future), frozen settings ===")
    rows, studies = [], {}
    for wname, w in windows.items():
        stt = run_origin(X, y, model_cols, w, test_s, lam0=lam0)
        studies[wname] = stt
        for r in summarize(stt, etas, levels, names):
            rows.append(dict(window=wname, **r))
    res = pd.DataFrame(rows)
    res.to_csv(out("test_results.csv"), index=False)
    print(f"window = {BEST_WINDOW} (nominal coverage 80% / 95%; LPS higher = better)")
    print(res[res.window == BEST_WINDOW][COLS].to_string(**FMT))
    mixrows = res[res.layer == "L4 mixture PPD"]
    cmp_rows = res[(res.window == BEST_WINDOW) & (
        ((res.model == SEL_NAME) & res.layer.isin(["L1 point", "L2 plug-in", "L3 single PPD"])) |
        ((res.layer == "L4 mixture PPD") & res.eta.isin([BEST_ETA, 0.0])))][COLS]
    cmp_rows.to_csv(out("test_layer_comparison.csv"), index=False)
    print(f"\nLAYER COMPARISON on test (single model {SEL_NAME} chosen on validation; "
          f"mixture eta={BEST_ETA} tuned on validation; eta=0 = equal-weight reference):")
    print(cmp_rows.to_string(**FMT))
    print("\nmixture on test, all windows and etas:")
    print(mixrows[["window", "eta", "cov80", "cov95", "width80", "width95", "lps"]].to_string(**FMT))

    # -------------------------------------------------------------- figures
    stb = studies[BEST_WINDOW]
    xs = index[test_s]
    is_date = pd.api.types.is_datetime64_any_dtype(index)
    nrow = 3 if W_true is not None else 2
    fig, ax = plt.subplots(nrow, 1, figsize=(TEXTWIDTH, 2.0 * nrow + 1.4), sharex=True,
                           gridspec_kw=dict(height_ratios=[2.2] + [1] * (nrow - 1)))
    for l, a_ in zip((0.95, 0.8), (0.25, 0.45)):
        lo, hi = mixture_interval(stb, BEST_ETA, l)
        ax[0].fill_between(xs, lo, hi, color="darkorange", alpha=a_, lw=0, label=f"{round(l*100)}% interval")
    ax[0].plot(xs, mixture_mean(stb, BEST_ETA), color="darkorange", lw=1, label="mixture mean")
    ax[0].plot(xs, stb["y"], ".", color="black", ms=2.5, label="observed")
    ax[0].set_ylabel(unit)
    ax[0].legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), columnspacing=1.0,
                 handletextpad=0.5, markerscale=2)
    Wm = np.exp(mixture_logw(stb, BEST_ETA))
    ax[1].stackplot(xs, Wm.T, labels=names, alpha=0.85)
    ax[1].set_ylabel("BMA weight"); ax[1].set_ylim(0, 1)
    ax[1].legend(ncol=len(names), loc="lower center", bbox_to_anchor=(0.5, 1.0), columnspacing=1.0)
    if W_true is not None:
        ax[2].stackplot(xs, W_true[test_s].T, alpha=0.85)
        ax[2].set_ylabel("generating\nweight"); ax[2].set_ylim(0, 1)
    if is_date:
        loc = mdates.AutoDateLocator(minticks=4, maxticks=7)
        ax[-1].xaxis.set_major_locator(loc)
        ax[-1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    else:
        ax[-1].set_xlabel("time step")
    savefig("fig_test_forecasts_weights.png")

    fig, axs = plt.subplots(len(levels), 1, figsize=(TEXTWIDTH, 3.5 * len(levels) + 1.0))
    for ax_, l in zip(np.atleast_1d(axs), levels):
        c, wd = f"cov{round(l*100)}", f"width{round(l*100)}"
        sub = res[(res.window == BEST_WINDOW) & res.layer.isin(["L2 plug-in", "L3 single PPD"])]
        for layer, mk in (("L2 plug-in", "s"), ("L3 single PPD", "^")):
            d = sub[sub.layer == layer]
            ax_.scatter(d[wd], (d[c] - l).abs(), marker=mk, s=26, color="tab:blue", label=layer)
            if layer == "L3 single PPD":      # model names once (the L2 point of a model lies next to it)
                for _, r in d.iterrows():
                    lab = r["model"] + ("*" if r["model"] == SEL_NAME else "")
                    ax_.annotate(lab, (r[wd], abs(r[c] - l)), fontsize=8, xytext=(3, 3),
                                 textcoords="offset points")
        for wname, mk in zip(windows, ("o", "D", "P", "X", "v")):
            d = mixrows[mixrows.window == wname]
            ax_.scatter(d[wd], (d[c] - l).abs(), marker=mk, s=26, color="darkorange",
                        label=f"L4 mixture, {wname}")
            for _, r in d.iterrows():
                if r["eta"] in (1.0, BEST_ETA, 0.0):    # only a few eta labels, to avoid overlap
                    ax_.annotate(f"{r['eta']:g}", (r[wd], abs(r[c] - l)), fontsize=8,
                                 color="saddlebrown", xytext=(3, 2), textcoords="offset points")
        ax_.set_xlabel(f"mean interval width ({unit})")
        ax_.set_title(f"{round(l*100)}% intervals")
    for a_ in np.atleast_1d(axs):
        a_.set_ylabel("coverage error")
    h, lb = np.atleast_1d(axs)[0].get_legend_handles_labels()
    fig.legend(h, lb, loc="outside lower center", ncol=2)
    savefig("fig_coverage_error_vs_width.png")

    fig, ax = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.6), sharey=True)
    pit_single = np.array([stb["comps"][i][SEL_IDX].cdf(stb["y"][i]) for i in range(len(test_s))])
    for a_, pit, ttl in ((ax[0], mixture_pit(stb, BEST_ETA), rf"Mixture, $\eta={BEST_ETA}$"),
                         (ax[1], pit_single, f"Single model {SEL_NAME}")):
        a_.hist(pit, bins=10, range=(0, 1), density=True, color="steelblue", alpha=0.85)
        a_.axhline(1, color="red", ls="--", lw=1.2); a_.set_title(ttl); a_.set_xlabel("PIT")
    ax[0].set_ylabel("density")
    savefig("fig_pit.png")

    print(f"\nSaved tables and figures to ./{outdir}/")
    return dict(window=BEST_WINDOW, eta=BEST_ETA, sel_name=SEL_NAME, sel_idx=SEL_IDX,
                res=res, grid=grid, studies=studies, test_s=test_s, val_s=val_s)
