"""Rolling-origin backtest: forecast each week as if it were live, using only data available then."""

import numpy as np
import pandas as pd

from . import models as m

MODEL_NAMES = {
    "naive": "Last week (naive)",
    "ma4": "4-week moving average",
    "seasonal_naive": "Same week last year",
    "ses": "Exponential smoothing",
    "gbm": "LightGBM (global model)",
}


def run_window(Y, P, weeks, start, end, first_train_origin=26):
    # Origins start at week 26 because the longest look-back feature (mean26) needs 26 weeks.
    """Forecast every target week in [start, end) from each origin that can reach it.

    Models are fitted only on data before `start`, then frozen for the whole window, so no
    information from the evaluation weeks leaks into training.
    """
    alphas = [m.fit_ses_alpha(Y[i, :start]) for i in range(Y.shape[0])]
    gbm = m.fit_gbm(m.training_rows(Y, P, weeks, first_train_origin, start))

    out = []
    for o in range(start - 1, end - 1):
        hs = tuple(h for h in m.HORIZONS if o + h < end)
        preds = {
            "naive": m.naive(Y, o, hs),
            "ma4": m.moving_average(Y, o, hs),
            "seasonal_naive": m.seasonal_naive(Y, o, hs),
            "ses": m.ses(Y, o, alphas, hs),
            "gbm": m.gbm_forecast(gbm, Y, P, weeks, o, hs),
        }
        for name, F in preds.items():
            for j, h in enumerate(hs):
                t = o + h
                out.append(pd.DataFrame({
                    "product": np.arange(Y.shape[0]), "origin": o, "h": h, "target_week": t,
                    "model": name, "forecast": F[:, j], "actual": Y[:, t],
                }))
    return pd.concat(out, ignore_index=True), gbm


def wape(df):
    """Weighted absolute percentage error: total absolute error / total units sold."""
    return (df["forecast"] - df["actual"]).abs().sum() / df["actual"].sum()


def bias(df):
    """Positive means the model over-forecasts on average."""
    return (df["forecast"] - df["actual"]).sum() / df["actual"].sum()


def score(fc: pd.DataFrame, by):
    g = fc.groupby(by)
    return pd.DataFrame({"wape": g.apply(wape), "bias": g.apply(bias)}).reset_index()
