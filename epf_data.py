"""Daily features for one delivery hour of the German EPF benchmark (Sections 3.1–3.3).

The load forecast covers Amprion. The wind and solar forecast covers Amprion,
TenneT and 50Hertz. Both are regional proxies, not national totals.
"""
import pandas as pd

PRICE_LAGS = (1, 2, 3, 7)
FEATURES = [
    *(f"p_lag{lag}" for lag in PRICE_LAGS),
    "p_min_lag1", "p_max_lag1",
    "load", "pv_wind",
    "mon", "sat", "sun",
]


def load_hour(csv_path, hour=18):
    """Return one row per delivery day, with target y followed by the 11 predictors."""
    df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
    df.columns = ["price", "load", "pv_wind"]
    df["date"] = df.index.normalize()
    df["hour"] = df.index.hour
    prices = df.pivot(index="date", columns="hour", values="price")

    # A row shift represents a calendar-day lag only on a continuous daily grid.
    dates = pd.date_range(prices.index.min(), prices.index.max(), freq="D")
    if not prices.index.equals(dates) or len(prices.columns) != 24 or prices.isna().any().any():
        raise ValueError("missing hourly values: the CSV is not a complete 24h grid")

    out = pd.DataFrame(index=prices.index)
    out["y"] = prices[hour]
    for lag in PRICE_LAGS:
        out[f"p_lag{lag}"] = prices[hour].shift(lag)
    out["p_min_lag1"] = prices.min(axis=1).shift(1)
    out["p_max_lag1"] = prices.max(axis=1).shift(1)

    # Day-ahead forecasts refer to the delivery day itself, not the previous day.
    forecasts = df.loc[df["hour"] == hour].set_index("date")
    out["load"] = forecasts["load"]
    out["pv_wind"] = forecasts["pv_wind"]
    weekday = out.index.dayofweek
    out["mon"] = (weekday == 0).astype(float)
    out["sat"] = (weekday == 5).astype(float)
    out["sun"] = (weekday == 6).astype(float)
    return out.dropna()[["y"] + FEATURES]


def split_point(n, frac=0.8):
    """Index where the chronological test part (the unseen future) starts."""
    return int(frac * n)
