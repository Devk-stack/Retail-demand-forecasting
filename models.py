"""Forecasting methods. Each one forecasts 1 to 4 weeks ahead from a given week (the "origin").

`Y` is a products x weeks array of units sold. `o` is the index of the last week the forecaster
is allowed to see. Every method returns an array of shape (products, horizons).
"""

import numpy as np
import pandas as pd
import lightgbm as lgb

HORIZONS = (1, 2, 3, 4)


# ---------- simple baselines ----------

def naive(Y, o, horizons=HORIZONS):
    """Next weeks will look like last week."""
    return np.repeat(Y[:, o:o + 1], len(horizons), axis=1)


def moving_average(Y, o, horizons=HORIZONS, window=4):
    """Average of the last `window` weeks. A common spreadsheet method."""
    return np.repeat(Y[:, o - window + 1:o + 1].mean(axis=1, keepdims=True), len(horizons), axis=1)


def seasonal_naive(Y, o, horizons=HORIZONS):
    """Same week last year."""
    return np.stack([Y[:, o + h - 52] for h in horizons], axis=1)


# ---------- exponential smoothing ----------

def fit_ses_alpha(y, grid=np.linspace(0.05, 0.95, 19)):
    """Pick the smoothing weight that minimises one-week-ahead squared error on history `y`."""
    best_alpha, best_sse = grid[0], np.inf
    for a in grid:
        level, sse = y[0], 0.0
        for v in y[1:]:
            sse += (v - level) ** 2
            level = a * v + (1 - a) * level
        if sse < best_sse:
            best_alpha, best_sse = a, sse
    return best_alpha


def ses(Y, o, alphas, horizons=HORIZONS):
    """Simple exponential smoothing with one weight per product (fitted beforehand)."""
    out = np.empty((Y.shape[0], len(horizons)))
    for i, a in enumerate(alphas):
        level = Y[i, 0]
        for v in Y[i, 1:o + 1]:
            level = a * v + (1 - a) * level
        out[i, :] = level
    return out


# ---------- gradient-boosted trees (one model for all products) ----------

FEATURES = [
    "h", "lag1", "lag2", "lag3", "lag4", "mean4", "mean8", "mean26", "std13", "zero_share13",
    "ly_target", "ly_window", "ly_origin", "week_of_year", "month", "price_rel", "price_change4",
]


def _window_mean(Y, start, stop):
    """Mean of weeks [start, stop); missing (NaN) when the window starts before the data does.

    LightGBM handles NaN natively, which lets the model also train on the first year, where
    last year's values don't exist yet. That first year includes the 2010 holiday peak.
    """
    if start < 0:
        return np.full(Y.shape[0], np.nan)
    return Y[:, start:stop].mean(axis=1)


def make_features(Y, P, weeks, o, horizons=HORIZONS):
    """Features known at week `o` for forecasting week o+h.

    Everything is divided by the product's recent average (`scale`), so one model can learn
    patterns shared by slow and fast sellers. Last year's values give the model the
    holiday-season lift.
    """
    scale = Y[:, o - 12:o + 1].mean(axis=1) + 1.0
    base = {
        "lag1": Y[:, o], "lag2": Y[:, o - 1], "lag3": Y[:, o - 2], "lag4": Y[:, o - 3],
        "mean4": Y[:, o - 3:o + 1].mean(axis=1),
        "mean8": Y[:, o - 7:o + 1].mean(axis=1),
        "mean26": Y[:, o - 25:o + 1].mean(axis=1),
        "std13": Y[:, o - 12:o + 1].std(axis=1),
        "ly_origin": _window_mean(Y, o - 55, o - 51),
    }
    base = {k: v / scale for k, v in base.items()}
    base["zero_share13"] = (Y[:, o - 12:o + 1] == 0).mean(axis=1)
    price_now = P[:, o - 3:o + 1].mean(axis=1)
    base["price_rel"] = price_now / P[:, o - 25:o + 1].mean(axis=1)
    base["price_change4"] = price_now / P[:, o - 7:o - 3].mean(axis=1)

    frames = []
    for h in horizons:
        t = o + h
        f = pd.DataFrame(base)
        f["h"] = h
        f["ly_target"] = _window_mean(Y, t - 52, t - 51) / scale
        f["ly_window"] = _window_mean(Y, t - 53, t - 50) / scale
        f["week_of_year"] = weeks[t].isocalendar().week
        f["month"] = weeks[t].month
        f["scale"] = scale
        f["product"] = np.arange(Y.shape[0])
        f["origin"] = o
        f["target_week"] = t
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


def training_rows(Y, P, weeks, first_origin, last_target):
    """All (product, origin, horizon) rows whose target week is before `last_target`."""
    rows = []
    for o in range(first_origin, last_target):
        hs = [h for h in HORIZONS if o + h < last_target]
        if not hs:
            continue
        f = make_features(Y, P, weeks, o, hs)
        f["y"] = Y[f["product"], f["target_week"]] / f["scale"]
        rows.append(f)
    return pd.concat(rows, ignore_index=True)


def fit_gbm(train: pd.DataFrame, seed: int = 0) -> lgb.LGBMRegressor:
    # Huber loss: big one-off wholesale orders are common in this data, and squared error lets
    # them pull every forecast up. Chosen over squared error and absolute error on the
    # validation quarter (Jun-Sep 2011), before looking at the test quarter.
    model = lgb.LGBMRegressor(
        objective="huber", alpha=1.0, n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=40,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
        random_state=seed, verbose=-1,
    )
    # Weight rows by product scale so the model cares about units, matching how WAPE is scored.
    model.fit(train[FEATURES], train["y"], sample_weight=train["scale"])
    return model


def gbm_forecast(model, Y, P, weeks, o, horizons=HORIZONS):
    f = make_features(Y, P, weeks, o, horizons)
    pred = np.clip(model.predict(f[FEATURES]), 0, None) * f["scale"].to_numpy()
    return pred.reshape(len(horizons), Y.shape[0]).T
