"""
prior_study.py -- preliminary prior-broadness study (Appendix B)
    python prior_study.py --csv DE.csv [--lam0 0.01,0.1,1] [--outdir results_prior]
Runs the full real-data pipeline (tuning on validation, one test run) for each prior
precision lam0 and collects the main numbers in one table. lam0 = 0.01 is the main result.
"""
import argparse, os, json
import numpy as np, pandas as pd
from epf_data import load_hour, split_point, FEATURES
from epf_select import rank_lasso, nested_models
from epf_forecast import run_origin, mixture_logw
from epf_pipeline import run_pipeline

ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True); ap.add_argument("--hour", type=int, default=18)
ap.add_argument("--lam0", default="0.01,0.1,1"); ap.add_argument("--outdir", default="results_prior")
a = ap.parse_args()
LEVELS, ETAS = (0.8, 0.95), (1.0, 0.5, 0.25, 0.1, 0.0)
WINDOWS = {"expanding": None, "rolling 364": 364, "rolling 91": 91}
BURN_IN, SIZES = 364, (2, 4, 7, 11)
names = [f"top{k}" for k in SIZES]
df = load_hour(a.csv, a.hour); X, y = df[FEATURES].values, df["y"].values
n = len(y); n_tv = split_point(n, 0.8)
cols = nested_models(rank_lasso(X[:n_tv], y[:n_tv]), SIZES)
test_s = list(range(n_tv, n)); rows = []
for l in [float(v) for v in a.lam0.split(",")]:
    d = os.path.join(a.outdir, f"lam0_{l:g}")
    run_pipeline(X, y, df.index, cols, names, n_tv, BURN_IN, WINDOWS, ETAS, LEVELS, d,
                 title=f"lam0={l:g},", unit="EUR/MWh", lam0=l)
    ch = json.load(open(os.path.join(d, "chosen_settings.json")))
    lc = pd.read_csv(os.path.join(d, "test_layer_comparison.csv"))
    w = {"rolling 91": 91, "rolling 364": 364, "expanding": None}[ch["window"]]
    st = run_origin(X, y, cols, w, test_s, lam0=l)
    le = np.sort(st["log_ev"], axis=1)[:, ::-1]
    W1 = np.exp(mixture_logw(st, 1.0))
    pick = np.bincount(np.argmax(st["log_ev"], 1), minlength=len(names)) / len(test_s)
    g = lambda lay, eta=None: lc[(lc.layer == lay) & ((lc.eta == eta) if eta is not None else True)].iloc[0]
    L3, L4 = g("L3 single PPD"), g("L4 mixture PPD", ch["eta"])
    rows.append(dict(lam0=l, prior_sd=l ** -0.5, window=ch["window"], eta=ch["eta"], single=ch["single_model"],
        lps_L2=g("L2 plug-in").lps, lps_L3=L3.lps, lps_L4=L4.lps, cov80_L3=L3.cov80, cov80_L4=L4.cov80,
        cov95_L3=L3.cov95, cov95_L4=L4.cov95, width80_L4=L4.width80,
        median_gap=np.median(le[:, 0] - le[:, 1]), share_w_gt_09=np.mean(W1.max(1) > 0.9),
        **{f"picked_{nm}": pick[i] for i, nm in enumerate(names)}))
t = pd.DataFrame(rows); os.makedirs(a.outdir, exist_ok=True)
t.to_csv(os.path.join(a.outdir, "prior_study.csv"), index=False)
print(t.T.to_string(float_format=lambda v: f"{v:.3f}"))