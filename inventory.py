"""Turn forecasts into weekly reorder decisions and measure what happens on the shelf.

Policy: every week, after seeing that week's sales, order enough to bring stock on hand plus
stock on order up to a target level. Orders arrive two weeks later (one week of lead time
plus one week until the next review), so the target covers forecast demand for the next two
weeks plus safety stock:

    target = forecast(week+1) + forecast(week+2) + z * sigma

`sigma` is how far off each method's two-week forecasts were for that product in an earlier
validation period, so a method that forecasts better needs less safety stock.
Unmet demand is lost (online gift shop customers buy elsewhere), not backordered.
"""

import numpy as np
import pandas as pd
from scipy.stats import norm


def two_week_sigma(fc_valid: pd.DataFrame) -> pd.DataFrame:
    """Root-mean-square error of the two-week total forecast, per product and method."""
    d = fc_valid[fc_valid["h"].isin([1, 2])]
    two = d.groupby(["model", "product", "origin"]).filter(lambda g: len(g) == 2)
    two = two.groupby(["model", "product", "origin"])[["forecast", "actual"]].sum()
    err = (two["forecast"] - two["actual"]) ** 2
    return np.sqrt(err.groupby(["model", "product"]).mean()).rename("sigma").reset_index()


def simulate(fc_test: pd.DataFrame, sigma: pd.DataFrame, service_level: float = 0.95) -> pd.DataFrame:
    """Run the reorder policy week by week for every product and method."""
    z = norm.ppf(service_level)
    d = fc_test[fc_test["h"].isin([1, 2])]
    two = (
        d.pivot_table(index=["model", "product", "origin"], columns="h", values="forecast")
        .dropna()
        .sum(axis=1)
        .rename("f2")
        .reset_index()
        .merge(sigma, on=["model", "product"])
    )
    two["target"] = two["f2"] + z * two["sigma"]
    demand = fc_test[fc_test["h"] == 1].drop_duplicates(["product", "target_week"])
    demand = demand.set_index(["product", "target_week"])["actual"]

    rows = []
    for (model, product), g in two.groupby(["model", "product"]):
        g = g.sort_values("origin")
        targets = dict(zip(g["origin"], g["target"]))
        origins = list(targets)
        on_hand = targets[origins[0]]          # start with stock at the first target level
        pipeline = {}                          # arrival week -> units
        for o in origins:
            week = o + 1
            if (product, week) not in demand.index:
                break
            on_hand += pipeline.pop(week, 0.0)
            dem = demand[(product, week)]
            sold = min(on_hand, dem)
            on_hand -= sold
            rows.append({"model": model, "product": product, "week": week, "demand": dem,
                         "sold": sold, "end_stock": on_hand})
            # place this week's order at the end of week `week` (decision made at origin o+1)
            nxt = o + 1
            if nxt in targets:
                position = on_hand + sum(pipeline.values())
                order = max(0.0, targets[nxt] - position)
                pipeline[week + 2] = pipeline.get(week + 2, 0.0) + order
    return pd.DataFrame(rows)


def summarise(sim: pd.DataFrame, prices: pd.Series) -> pd.DataFrame:
    sim = sim.assign(stock_value=sim["end_stock"] * sim["product"].map(prices))
    g = sim.groupby("model")
    return pd.DataFrame({
        "fill_rate": g["sold"].sum() / g["demand"].sum(),
        "lost_units": g["demand"].sum() - g["sold"].sum(),
        "avg_stock_units": g.apply(lambda x: x.groupby("week")["end_stock"].sum().mean()),
        "avg_stock_value_gbp": g.apply(lambda x: x.groupby("week")["stock_value"].sum().mean()),
    }).reset_index()
