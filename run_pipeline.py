"""Run the full project: data -> backtests -> accuracy -> inventory simulation -> charts.

Usage:  python run_pipeline.py
Outputs land in outputs/ (CSV tables and PNG charts).
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src import data, backtest, inventory, models, charts
from src.backtest import MODEL_NAMES

OUT = Path(__file__).parent / "outputs"
CHARTS = OUT / "charts"
N_PRODUCTS = 200
TEST_WEEKS = 13      # 5 Sep - 4 Dec 2011, the run-up to Christmas
VALID_WEEKS = 13     # quarter before that, used to size safety stock


def main():
    OUT.mkdir(exist_ok=True)
    CHARTS.mkdir(parents=True, exist_ok=True)

    print("Loading and cleaning transactions...")
    tx = data.load_transactions()
    sales = data.clean_transactions(tx)
    weekly = data.weekly_demand(sales)
    weeks = pd.DatetimeIndex(sorted(weekly["week"].unique()))
    n_weeks = len(weeks)
    test_start = n_weeks - TEST_WEEKS
    valid_start = test_start - VALID_WEEKS

    products = data.select_products(weekly, cutoff=weeks[valid_start], n=N_PRODUCTS)
    w = weekly[weekly["StockCode"].isin(products)]
    Y = w.pivot(index="StockCode", columns="week", values="units").loc[products].to_numpy(float)
    P = (w.pivot(index="StockCode", columns="week", values="price").loc[products]
         .ffill(axis=1).bfill(axis=1).to_numpy(float))
    print(f"{len(tx):,} transaction lines -> {len(sales):,} clean sales lines; "
          f"{n_weeks} weeks x {len(products)} products")

    print("Validation backtest (to size safety stock)...")
    fc_valid, _ = backtest.run_window(Y, P, weeks, valid_start, test_start)
    print("Test backtest...")
    fc_test, gbm = backtest.run_window(Y, P, weeks, test_start, n_weeks)

    for fc in (fc_valid, fc_test):
        fc["StockCode"] = np.array(products)[fc["product"]]
        fc["week"] = weeks[fc["target_week"]]
        fc["model_name"] = fc["model"].map(MODEL_NAMES)

    # ---- accuracy ----
    by_model = backtest.score(fc_test, "model").sort_values("wape")
    by_model["model_name"] = by_model["model"].map(MODEL_NAMES)
    by_h = backtest.score(fc_test, ["model", "h"])
    by_h["model_name"] = by_h["model"].map(MODEL_NAMES)
    by_model.to_csv(OUT / "accuracy_by_model.csv", index=False)
    by_h.to_csv(OUT / "accuracy_by_horizon.csv", index=False)
    print(by_model.to_string(index=False))

    # ---- inventory ----
    sigma = inventory.two_week_sigma(fc_valid)
    sim = inventory.simulate(fc_test, sigma, service_level=0.95)
    avg_price = pd.Series(np.nanmean(P[:, :test_start], axis=1), index=range(len(products)))
    inv = inventory.summarise(sim, avg_price)
    inv["model_name"] = inv["model"].map(MODEL_NAMES)
    inv.to_csv(OUT / "inventory_results.csv", index=False)
    print(inv.to_string(index=False))

    # Sweep the service target to trace each method's stock-vs-fill-rate curve.
    curves = []
    for sl in [0.80, 0.85, 0.90, 0.95, 0.975, 0.99]:
        c = inventory.summarise(inventory.simulate(fc_test, sigma, service_level=sl), avg_price)
        curves.append(c.assign(service_target=sl))
    curves = pd.concat(curves, ignore_index=True)
    curves["model_name"] = curves["model"].map(MODEL_NAMES)
    curves.to_csv(OUT / "inventory_curves.csv", index=False)

    # ---- files for the dashboard ----
    fc_test.to_csv(OUT / "test_forecasts.csv.gz", index=False)
    hist = w[["StockCode", "description", "week", "units", "revenue"]]
    hist.to_csv(OUT / "weekly_history.csv.gz", index=False)
    imp = pd.DataFrame({"feature": models.FEATURES, "importance": gbm.booster_.feature_importance("gain")})
    imp.sort_values("importance", ascending=False).to_csv(OUT / "feature_importance.csv", index=False)

    make_charts(fc_test, by_model, by_h, curves, imp)
    print("Done. See outputs/")


def make_charts(fc, by_model, by_h, curves, imp):
    charts.inventory_tradeoff(curves, CHARTS / "inventory_tradeoff.png")
    charts.forecast_vs_actual(fc, CHARTS / "forecast_vs_actual.png")
    charts.accuracy_and_bias(by_model, CHARTS / "accuracy_by_model.png")
    charts.accuracy_by_horizon(by_h, CHARTS / "accuracy_by_horizon.png")
    charts.feature_importance(imp, CHARTS / "feature_importance.png")


if __name__ == "__main__":
    main()
