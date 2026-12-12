import numpy as np, pandas as pd
import sys
from epf_data import load_hour, split_point, FEATURES
from epf_select import rank_lasso, nested_models
from epf_forecast import run_origin, mixture_logw, mixture_pit
CSV = sys.argv[1] if len(sys.argv) > 1 else "data/DE.csv"
df = load_hour(CSV, 18); X, y = df[FEATURES].values, df["y"].values
n = len(y); n_tv = split_point(n, 0.8)
order = rank_lasso(X[:n_tv], y[:n_tv]); cols = nested_models(order, (2,4,7,11)); names=["top2","top4","top7","top11"]
test_s = list(range(n_tv, n))
for w in (91, 364):
    st = run_origin(X, y, cols, w, test_s)
    le = np.sort(st["log_ev"], axis=1)[:, ::-1]
    gap = le[:,0]-le[:,1]
    W1 = np.exp(mixture_logw(st, 1.0))
    print(f"window {w}: gap best-vs-2nd median {np.median(gap):.1f} (10-90%: {np.percentile(gap,10):.1f}-{np.percentile(gap,90):.1f}); share days max weight>0.9 at eta=1: {np.mean(W1.max(1)>0.9):.3f}; best model counts:", dict(zip(names, np.bincount(np.argmax(st['log_ev'],1), minlength=4))))
    if w == 91:
        for eta in (1.0, 0.1, 0.0):
            Wm = np.exp(mixture_logw(st, eta))
            m = np.array([[c.mean() for c in comps] for comps in st["comps"]])
            v = np.array([[c.var() for c in comps] for comps in st["comps"]])
            mb = (Wm*m).sum(1)
            within = (Wm*v).sum(1); between = (Wm*(m-mb[:,None])**2).sum(1)
            share = between/(within+between)
            print(f" eta={eta}: between-model share of predictive variance: mean {share.mean():.3f}, median {np.median(share):.3f}, 90th pct {np.percentile(share,90):.3f}; mean within {within.mean():.1f}, between {between.mean():.1f}; max weight mean {Wm.max(1).mean():.2f}")
        for lab, pit in (("mixture eta=.1", mixture_pit(st, 0.1)), ("top7", np.array([st["comps"][i][2].cdf(st["y"][i]) for i in range(len(test_s))]))):
            h,_ = np.histogram(pit, bins=10, range=(0,1)); print(" PIT", lab, (h/len(pit)*10).round(2), "share <0.1 or >0.9:", round(np.mean((pit<0.1)|(pit>0.9)),3))
yt = y[n_tv:]
print("persistence (yesterday, hour 18) test MAE", np.mean(np.abs(yt - df["p_lag1"].values[n_tv:])).round(2), "RMSE", np.sqrt(np.mean((yt - df["p_lag1"].values[n_tv:])**2)).round(2))
print("weekly naive (same weekday last week) MAE", np.mean(np.abs(yt - df["p_lag7"].values[n_tv:])).round(2))
print("test y: mean %.1f sd %.1f min %.1f max %.1f; share of |resid vs lag1|>30: %.3f"%(yt.mean(),yt.std(),yt.min(),yt.max(), np.mean(np.abs(yt-df['p_lag1'].values[n_tv:])>30)))
print("dates", df.index[0].date(), df.index[n_tv-1].date(), df.index[n_tv].date(), df.index[-1].date(), n, n_tv)